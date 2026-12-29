import crypto from "node:crypto";
import fs from "node:fs";
import fsp from "node:fs/promises";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { Storage } from "@google-cloud/storage";
import compression from "compression";
import express from "express";
import multer from "multer";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const DIST_DIR = path.resolve(__dirname, "..", "dist");
const LOCAL_ROOT = path.resolve(__dirname, "..", ".local_submissions");
const PORT = Number(process.env.PORT || 8080);
const FEEDBACK_BUCKET = (process.env.FEEDBACK_BUCKET || "").trim();
const TEAM_FEEDBACK_PIN = (process.env.TEAM_FEEDBACK_PIN || "").trim();

const storage = FEEDBACK_BUCKET ? new Storage() : null;
const bucket = FEEDBACK_BUCKET && storage ? storage.bucket(FEEDBACK_BUCKET) : null;

const ALLOWED_AUDIO_MIMES = new Set([
  "audio/webm",
  "audio/mp4",
  "audio/ogg",
  "audio/wav",
  "audio/mpeg",
  "audio/x-m4a",
  "video/webm",
]);

function mimeToExt(mime = "", origName = "") {
  const m = mime.toLowerCase().split(";")[0].trim();
  if (m === "audio/mp4" || m === "audio/x-m4a") return "m4a";
  if (m === "audio/ogg") return "ogg";
  if (m === "audio/wav") return "wav";
  if (m === "audio/mpeg") return "mp3";
  if (m === "audio/webm" || m === "video/webm") return "webm";
  const extMatch = /\.([a-z0-9]{2,4})$/i.exec(origName);
  return extMatch ? extMatch[1].toLowerCase() : "webm";
}

function sanitizeMatchId(raw) {
  const s = String(raw || "unknown").toLowerCase().trim();
  return /^[a-z0-9-]{1,64}$/.test(s) ? s : null;
}

function sanitizeAuthor(raw) {
  const s = String(raw || "").trim().replace(/\s+/g, " ");
  return s ? s.slice(0, 60) : "Anonymous";
}

function formatStampId() {
  const now = new Date();
  const pad = (n) => String(n).padStart(2, "0");
  const stamp = `${now.getUTCFullYear()}${pad(now.getUTCMonth() + 1)}${pad(now.getUTCDate())}_${pad(now.getUTCHours())}${pad(now.getUTCMinutes())}${pad(now.getUTCSeconds())}`;
  const rnd = crypto.randomBytes(3).toString("hex");
  return `${stamp}_${rnd}`;
}

function sanitizeSessionId(raw) {
  const s = String(raw || "").trim();
  return /^[0-9]{8}_[0-9]{6}_[a-f0-9]{6}$/.test(s) ? s : null;
}

function extractSetNum(key, fallbackSetNum) {
  const m = /(?:^|-)s(\d{1,2})(?:-|$)/i.exec(String(key || ""));
  if (m) return Number(m[1]);
  const n = Number(fallbackSetNum);
  return Number.isFinite(n) && n > 0 ? Math.trunc(n) : null;
}

function formatMmSsTag(sec) {
  const s = Math.max(0, Number(sec) || 0);
  const m = Math.floor(s / 60);
  const r = Math.floor(s % 60);
  return `${String(m).padStart(2, "0")}-${String(r).padStart(2, "0")}`;
}

// Lightweight in-memory IP rate limit: 300 POSTs / hour / IP (supports background auto-upload)
const postBuckets = new Map();
function checkRateLimit(ip) {
  const now = Date.now();
  const windowMs = 60 * 60 * 1000;
  const maxReqs = 300;
  const list = (postBuckets.get(ip) || []).filter((ts) => now - ts < windowMs);
  if (list.length >= maxReqs) {
    postBuckets.set(ip, list);
    return false;
  }
  list.push(now);
  postBuckets.set(ip, list);
  return true;
}

let annotationCountsCache = { ts: 0, data: null };
const ANNOTATION_COUNTS_TTL_MS = 60 * 1000;

function invalidateAnnotationCountsCache() {
  annotationCountsCache = { ts: 0, data: null };
}

function emptyBucket() {
  return { total: 0, clips: 0, markers: 0, lineups: 0, responses: 0, flags: 0 };
}

function addCount(matchRec, setNum, field, delta = 1) {
  if (!delta) return;
  matchRec[field] += delta;
  matchRec.total += delta;
  if (setNum !== null && setNum > 0) {
    const key = String(setNum);
    if (!matchRec.bySet[key]) matchRec.bySet[key] = emptyBucket();
    matchRec.bySet[key][field] += delta;
    matchRec.bySet[key].total += delta;
  }
}

function accumulateSubmissionCounts(byMatch, sub) {
  const matchId = sanitizeMatchId(sub?.matchId);
  if (!matchId) return;
  if (!byMatch[matchId]) {
    byMatch[matchId] = { ...emptyBucket(), submissions: 0, bySet: {} };
  }
  const mRec = byMatch[matchId];
  mRec.submissions += 1;
  const fallbackSet = sub.setNum ?? null;

  if (Array.isArray(sub.clipFiles)) {
    for (const c of sub.clipFiles) {
      const sn = extractSetNum(c?.queueItemId || c?.eventId || "", c?.setNum ?? fallbackSet);
      addCount(mRec, sn, "clips", 1);
    }
  }

  if (Array.isArray(sub.markers)) {
    for (const mk of sub.markers) {
      const sn = extractSetNum(mk?.queueItemId || mk?.eventId || "", mk?.setNum ?? fallbackSet);
      addCount(mRec, sn, "markers", 1);
    }
  }

  const countedLineupKeys = new Set();
  if (sub.lineupSelections && typeof sub.lineupSelections === "object") {
    for (const [k, val] of Object.entries(sub.lineupSelections)) {
      if (val && typeof val === "object" && Object.values(val).some((v) => String(v || "").trim())) {
        countedLineupKeys.add(k);
        addCount(mRec, extractSetNum(k, fallbackSet), "lineups", 1);
      }
    }
  }

  if (sub.queueResponses && typeof sub.queueResponses === "object") {
    for (const [k, val] of Object.entries(sub.queueResponses)) {
      if (countedLineupKeys.has(k)) continue;
      if (
        val &&
        typeof val === "object" &&
        (val.status === "done" || val.action || String(val.note || "").trim())
      ) {
        addCount(mRec, extractSetNum(k, fallbackSet), "responses", 1);
      }
    }
  }

  if (sub.eventFeedback && typeof sub.eventFeedback === "object") {
    const sn = extractSetNum(sub.eventFeedback.eventId || "", fallbackSet);
    addCount(mRec, sn, "flags", 1);
  }
}

async function computeAnnotationCounts() {
  const now = Date.now();
  if (annotationCountsCache.data && now - annotationCountsCache.ts < ANNOTATION_COUNTS_TTL_MS) {
    return annotationCountsCache.data;
  }

  const byMatch = {};
  if (bucket) {
    const [files] = await bucket.getFiles({ prefix: "submissions/", maxResults: 2000 });
    const jsonFiles = files.filter((f) => f.name.endsWith("/submission.json"));
    const batchSize = 20;
    for (let i = 0; i < jsonFiles.length; i += batchSize) {
      const batch = jsonFiles.slice(i, i + batchSize);
      const docs = await Promise.all(
        batch.map(async (f) => {
          try {
            const [buf] = await f.download();
            return JSON.parse(buf.toString("utf-8"));
          } catch {
            return null;
          }
        }),
      );
      for (const doc of docs) {
        if (doc) accumulateSubmissionCounts(byMatch, doc);
      }
    }
  } else if (fs.existsSync(LOCAL_ROOT)) {
    const matchDirs = (await fsp.readdir(LOCAL_ROOT, { withFileTypes: true }))
      .filter((d) => d.isDirectory())
      .map((d) => d.name);
    for (const md of matchDirs) {
      const dirPath = path.join(LOCAL_ROOT, md);
      const subs = await fsp.readdir(dirPath, { withFileTypes: true });
      for (const sd of subs) {
        if (!sd.isDirectory()) continue;
        const sp = path.join(dirPath, sd.name, "submission.json");
        if (!fs.existsSync(sp)) continue;
        try {
          const doc = JSON.parse(await fsp.readFile(sp, "utf-8"));
          accumulateSubmissionCounts(byMatch, doc);
        } catch {
          // skip unreadable record
        }
      }
    }
  }

  const result = {
    ok: true,
    generatedAt: new Date().toISOString(),
    byMatch,
  };
  annotationCountsCache = { ts: now, data: result };
  return result;
}

const upload = multer({
  storage: multer.memoryStorage(),
  limits: {
    files: 20,
    fileSize: 2 * 1024 * 1024, // 2 MB per audio clip
    fieldSize: 256 * 1024,     // 256 KB JSON payload
  },
});

const app = express();
app.set("trust proxy", true);
app.use(compression());

// Unlisted headers on every response
app.use((_req, res, next) => {
  res.setHeader("X-Robots-Tag", "noindex, nofollow");
  res.setHeader("X-Content-Type-Options", "nosniff");
  next();
});

app.get("/api/health", (_req, res) => {
  res.json({
    ok: true,
    mode: bucket ? "gcs" : "local",
    pinRequired: Boolean(TEAM_FEEDBACK_PIN),
  });
});

app.get("/api/annotation-counts", async (_req, res) => {
  try {
    const data = await computeAnnotationCounts();
    res.json(data);
  } catch (err) {
    console.error("GET /api/annotation-counts error:", err);
    res.status(500).json({ error: "Failed to compute annotation counts" });
  }
});

function toSummary(sub) {
  const lineups = sub.lineupSelections && typeof sub.lineupSelections === "object"
    ? Object.keys(sub.lineupSelections).length
    : 0;
  const responses = sub.queueResponses && typeof sub.queueResponses === "object"
    ? Object.keys(sub.queueResponses).length
    : 0;
  const noteStr = String(sub.note || sub.eventFeedback?.note || "").trim();
  return {
    id: sub.submissionId,
    savedAt: sub.savedAt,
    matchId: sub.matchId,
    setNum: sub.setNum ?? null,
    authorName: sub.authorName || "Anonymous",
    source: sub.source || "annotate",
    clipCount: Array.isArray(sub.clipFiles) ? sub.clipFiles.length : 0,
    lineupCount: lineups,
    responseCount: responses,
    notePreview: noteStr.slice(0, 120),
  };
}

app.get("/api/submissions", async (req, res) => {
  try {
    const matchFilter = req.query.matchId ? sanitizeMatchId(req.query.matchId) : null;
    if (req.query.matchId && !matchFilter) {
      res.status(400).json({ error: "Invalid matchId" });
      return;
    }
    const limit = Math.max(1, Math.min(100, Number(req.query.limit || 30) || 30));
    const items = [];

    if (bucket) {
      const prefix = matchFilter ? `submissions/${matchFilter}/` : "submissions/";
      const [files] = await bucket.getFiles({ prefix, maxResults: 500 });
      const jsonFiles = files
        .filter((f) => f.name.endsWith("/submission.json"))
        .sort((a, b) => b.name.localeCompare(a.name))
        .slice(0, limit);
      for (const f of jsonFiles) {
        try {
          const [buf] = await f.download();
          items.push(toSummary(JSON.parse(buf.toString("utf-8"))));
        } catch {
          // skip unreadable record
        }
      }
    } else if (fs.existsSync(LOCAL_ROOT)) {
      const matchDirs = matchFilter
        ? [matchFilter]
        : (await fsp.readdir(LOCAL_ROOT, { withFileTypes: true }))
            .filter((d) => d.isDirectory())
            .map((d) => d.name);
      const foundPaths = [];
      for (const md of matchDirs) {
        const dirPath = path.join(LOCAL_ROOT, md);
        if (!fs.existsSync(dirPath)) continue;
        const subs = await fsp.readdir(dirPath, { withFileTypes: true });
        for (const sd of subs) {
          if (!sd.isDirectory()) continue;
          const sp = path.join(dirPath, sd.name, "submission.json");
          if (fs.existsSync(sp)) foundPaths.push(sp);
        }
      }
      foundPaths.sort((a, b) => path.basename(path.dirname(b)).localeCompare(path.basename(path.dirname(a))));
      for (const sp of foundPaths.slice(0, limit)) {
        try {
          const raw = await fsp.readFile(sp, "utf-8");
          items.push(toSummary(JSON.parse(raw)));
        } catch {
          // skip corrupt file
        }
      }
    }

    items.sort((a, b) => String(b.savedAt).localeCompare(String(a.savedAt)));
    res.json({ ok: true, submissions: items.slice(0, limit) });
  } catch (err) {
    console.error("GET /api/submissions error:", err);
    res.status(500).json({ error: "Failed to list submissions" });
  }
});

app.post(
  "/api/submissions",
  (req, res, next) => {
    if (TEAM_FEEDBACK_PIN) {
      const given = String(req.get("x-team-pin") || "").trim();
      if (given !== TEAM_FEEDBACK_PIN) {
        res.status(401).json({ error: "Invalid or missing team PIN" });
        return;
      }
    }
    const ip = req.ip || req.socket.remoteAddress || "unknown";
    if (!checkRateLimit(ip)) {
      res.status(429).json({ error: "Too many submissions from this IP. Try again later." });
      return;
    }
    next();
  },
  (req, res, next) => {
    upload.array("clips", 20)(req, res, (err) => {
      if (err) {
        res.status(400).json({ error: err.message || "Invalid multipart upload" });
        return;
      }
      next();
    });
  },
  async (req, res) => {
    try {
      const rawPayload = req.body?.payload;
      if (!rawPayload || typeof rawPayload !== "string") {
        res.status(400).json({ error: "Missing payload JSON field" });
        return;
      }
      let payload;
      try {
        payload = JSON.parse(rawPayload);
      } catch {
        res.status(400).json({ error: "Invalid payload JSON" });
        return;
      }

      const matchId = sanitizeMatchId(payload.matchId);
      if (!matchId) {
        res.status(400).json({ error: "Invalid matchId" });
        return;
      }

      const files = Array.isArray(req.files) ? req.files : [];
      let totalBytes = Buffer.byteLength(rawPayload, "utf-8");
      for (const f of files) {
        const baseMime = String(f.mimetype || "").toLowerCase().split(";")[0].trim();
        if (!ALLOWED_AUDIO_MIMES.has(baseMime)) {
          res.status(400).json({ error: `Unsupported audio MIME type: ${baseMime || "unknown"}` });
          return;
        }
        totalBytes += f.size;
      }
      if (totalBytes > 15 * 1024 * 1024) {
        res.status(400).json({ error: "Total submission exceeds 15 MB limit" });
        return;
      }

      const requestedSessionId = sanitizeSessionId(payload.sessionId);
      const submissionId = requestedSessionId || formatStampId();
      const savedAt = new Date().toISOString();
      const incomingAuthor = sanitizeAuthor(payload.authorName);
      const clipsMeta = Array.isArray(payload.clipsMeta) ? payload.clipsMeta : [];

      const gcsPrefix = `submissions/${matchId}/${submissionId}`;
      const localDir = path.join(LOCAL_ROOT, matchId, submissionId);

      // Load existing session submission when auto-uploading incrementally into the same session
      let existing = null;
      if (requestedSessionId) {
        try {
          if (bucket) {
            const subFile = bucket.file(`${gcsPrefix}/submission.json`);
            const [exists] = await subFile.exists();
            if (exists) {
              const [buf] = await subFile.download();
              existing = JSON.parse(buf.toString("utf-8"));
            }
          } else {
            const sp = path.join(localDir, "submission.json");
            if (fs.existsSync(sp)) {
              existing = JSON.parse(await fsp.readFile(sp, "utf-8"));
            }
          }
        } catch {
          existing = null;
        }
      }

      const existingClips = Array.isArray(existing?.clipFiles) ? existing.clipFiles : [];
      const clipNoteUpdates =
        payload.clipNoteUpdates && typeof payload.clipNoteUpdates === "object"
          ? payload.clipNoteUpdates
          : {};
      const mergedClips = existingClips.map((c) => {
        if (c?.clientClipId && Object.prototype.hasOwnProperty.call(clipNoteUpdates, c.clientClipId)) {
          return { ...c, note: String(clipNoteUpdates[c.clientClipId] || "").slice(0, 500) };
        }
        return c;
      });
      const existingClipIds = new Set(mergedClips.map((c) => c?.clientClipId).filter(Boolean));

      if (!bucket && files.length > 0) {
        await fsp.mkdir(path.join(localDir, "clips"), { recursive: true });
      } else if (!bucket) {
        await fsp.mkdir(localDir, { recursive: true });
      }

      let addedClipCount = 0;
      for (let i = 0; i < files.length; i += 1) {
        const f = files[i];
        const meta = clipsMeta[i] || {};
        const clientClipId = meta.clientClipId ? String(meta.clientClipId).slice(0, 64) : null;
        if (clientClipId && existingClipIds.has(clientClipId)) {
          continue;
        }
        const clipNum = mergedClips.length + 1;
        const ext = mimeToExt(f.mimetype, f.originalname);
        const mmssTag = formatMmSsTag(meta.clipTimeSec ?? meta.matchTimeSec ?? 0);
        const relPath = `clips/${String(clipNum).padStart(3, "0")}_${mmssTag}.${ext}`;

        if (bucket) {
          await bucket.file(`${gcsPrefix}/${relPath}`).save(f.buffer, {
            resumable: false,
            contentType: f.mimetype || "audio/webm",
          });
        } else {
          await fsp.writeFile(path.join(localDir, relPath), f.buffer);
        }

        if (clientClipId) existingClipIds.add(clientClipId);
        addedClipCount += 1;
        mergedClips.push({
          clientClipId,
          file: relPath,
          mimeType: f.mimetype || "audio/webm",
          sizeBytes: f.size,
          setNum: meta.setNum ?? payload.setNum ?? null,
          clipTimeSec: Number(meta.clipTimeSec ?? 0),
          matchTimeSec: Number(meta.matchTimeSec ?? 0),
          durationSec: Number(meta.durationSec ?? 0),
          note: String(meta.note || "").slice(0, 500),
          queueItemId: meta.queueItemId || null,
          eventId: meta.eventId || null,
        });
      }

      // Merge markers by clientClipId so retries/note updates stay idempotent
      const existingMarkers = Array.isArray(existing?.markers) ? existing.markers : [];
      const incomingMarkers = Array.isArray(payload.markers) ? payload.markers : [];
      const markerMap = new Map();
      const unnamedMarkers = [];
      for (const mk of [...existingMarkers, ...incomingMarkers]) {
        if (!mk || typeof mk !== "object") continue;
        if (mk.clientClipId) {
          const noteOverride = Object.prototype.hasOwnProperty.call(clipNoteUpdates, mk.clientClipId)
            ? String(clipNoteUpdates[mk.clientClipId] || "").slice(0, 500)
            : mk.note;
          markerMap.set(mk.clientClipId, { ...mk, note: noteOverride });
        } else {
          unnamedMarkers.push(mk);
        }
      }
      const mergedMarkers = [...markerMap.values(), ...unnamedMarkers].slice(0, 200);

      const authorName =
        incomingAuthor !== "Anonymous" || !existing?.authorName
          ? incomingAuthor
          : existing.authorName;

      const mergedLineups = {
        ...(existing?.lineupSelections && typeof existing.lineupSelections === "object"
          ? existing.lineupSelections
          : {}),
        ...(payload.lineupSelections && typeof payload.lineupSelections === "object"
          ? payload.lineupSelections
          : {}),
      };
      const mergedResponses = {
        ...(existing?.queueResponses && typeof existing.queueResponses === "object"
          ? existing.queueResponses
          : {}),
        ...(payload.queueResponses && typeof payload.queueResponses === "object"
          ? payload.queueResponses
          : {}),
      };
      const mergedNote =
        typeof payload.note === "string"
          ? payload.note.slice(0, 4000)
          : String(existing?.note || "").slice(0, 4000);

      const record = {
        schema: "dodgeball-stats-submission",
        version: 1,
        submissionId,
        createdAt: existing?.createdAt || existing?.savedAt || savedAt,
        savedAt,
        matchId,
        setNum: payload.setNum ?? existing?.setNum ?? null,
        authorName,
        source: String(payload.source || existing?.source || "annotate").slice(0, 40),
        note: mergedNote,
        eventFeedback: payload.eventFeedback || existing?.eventFeedback || null,
        lineupSelections: mergedLineups,
        queueResponses: mergedResponses,
        markers: mergedMarkers,
        clipFiles: mergedClips,
      };

      const jsonBuf = Buffer.from(JSON.stringify(record, null, 2) + "\n", "utf-8");
      if (bucket) {
        await bucket.file(`${gcsPrefix}/submission.json`).save(jsonBuf, {
          resumable: false,
          contentType: "application/json",
        });
      } else {
        await fsp.writeFile(path.join(localDir, "submission.json"), jsonBuf);
      }

      invalidateAnnotationCountsCache();

      res.status(existing ? 200 : 201).json({
        ok: true,
        submissionId,
        matchId,
        clipCount: addedClipCount,
        totalClipCount: mergedClips.length,
        savedAt,
      });
    } catch (err) {
      console.error("POST /api/submissions error:", err);
      res.status(500).json({ error: "Failed to save submission" });
    }
  },
);

// Reject unknown API routes as JSON 404 (not SPA index.html)
app.use("/api", (_req, res) => {
  res.status(404).json({ error: "API route not found" });
});

// Serve static SPA assets
app.use(
  "/assets",
  express.static(path.join(DIST_DIR, "assets"), {
    maxAge: "365d",
    immutable: true,
  }),
);
app.use(
  express.static(DIST_DIR, {
    maxAge: "5m",
    index: false,
  }),
);

// SPA fallback (Express 5 compatible)
app.use((req, res, next) => {
  if (req.method !== "GET" && req.method !== "HEAD") return next();
  res.setHeader("Cache-Control", "no-cache");
  res.sendFile(path.join(DIST_DIR, "index.html"));
});

app.listen(PORT, "0.0.0.0", () => {
  console.log(
    `OpenDodgeball Stats v2 listening on :${PORT} | mode=${bucket ? `gcs(${FEEDBACK_BUCKET})` : `local(${LOCAL_ROOT})`} | pin=${TEAM_FEEDBACK_PIN ? "ON" : "OFF"}`,
  );
});
