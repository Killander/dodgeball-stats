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

function formatMmSsTag(sec) {
  const s = Math.max(0, Number(sec) || 0);
  const m = Math.floor(s / 60);
  const r = Math.floor(s % 60);
  return `${String(m).padStart(2, "0")}-${String(r).padStart(2, "0")}`;
}

// Lightweight in-memory IP rate limit: 30 POSTs / hour / IP
const postBuckets = new Map();
function checkRateLimit(ip) {
  const now = Date.now();
  const windowMs = 60 * 60 * 1000;
  const maxReqs = 30;
  const list = (postBuckets.get(ip) || []).filter((ts) => now - ts < windowMs);
  if (list.length >= maxReqs) {
    postBuckets.set(ip, list);
    return false;
  }
  list.push(now);
  postBuckets.set(ip, list);
  return true;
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

      const submissionId = formatStampId();
      const savedAt = new Date().toISOString();
      const authorName = sanitizeAuthor(payload.authorName);
      const clipsMeta = Array.isArray(payload.clipsMeta) ? payload.clipsMeta : [];
      const savedClips = [];

      const gcsPrefix = `submissions/${matchId}/${submissionId}`;
      const localDir = path.join(LOCAL_ROOT, matchId, submissionId);
      if (!bucket && files.length > 0) {
        await fsp.mkdir(path.join(localDir, "clips"), { recursive: true });
      } else if (!bucket) {
        await fsp.mkdir(localDir, { recursive: true });
      }

      for (let i = 0; i < files.length; i += 1) {
        const f = files[i];
        const meta = clipsMeta[i] || {};
        const ext = mimeToExt(f.mimetype, f.originalname);
        const mmssTag = formatMmSsTag(meta.clipTimeSec ?? meta.matchTimeSec ?? 0);
        const relPath = `clips/${String(i + 1).padStart(3, "0")}_${mmssTag}.${ext}`;

        if (bucket) {
          await bucket.file(`${gcsPrefix}/${relPath}`).save(f.buffer, {
            resumable: false,
            contentType: f.mimetype || "audio/webm",
          });
        } else {
          await fsp.writeFile(path.join(localDir, relPath), f.buffer);
        }

        savedClips.push({
          clientClipId: meta.clientClipId ? String(meta.clientClipId).slice(0, 64) : null,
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

      const record = {
        schema: "dodgeball-stats-submission",
        version: 1,
        submissionId,
        savedAt,
        matchId,
        setNum: payload.setNum ?? null,
        authorName,
        source: String(payload.source || "annotate").slice(0, 40),
        note: String(payload.note || "").slice(0, 4000),
        eventFeedback: payload.eventFeedback || null,
        lineupSelections: payload.lineupSelections || {},
        queueResponses: payload.queueResponses || {},
        markers: Array.isArray(payload.markers) ? payload.markers.slice(0, 200) : [],
        clipFiles: savedClips,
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

      res.status(201).json({
        ok: true,
        submissionId,
        matchId,
        clipCount: savedClips.length,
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
