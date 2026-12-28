import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { useSearchParams } from "react-router-dom";
import {
  AlertTriangle,
  Check,
  CheckCircle2,
  ChevronLeft,
  ChevronRight,
  Download,
  Flag,
  FolderOpen,
  Maximize2,
  Mic,
  PanelRightClose,
  PanelRightOpen,
  Play,
  Send,
  Square,
  Trash2,
  Upload,
} from "lucide-react";
import type {
  Catalog,
  MatchData,
  ReviewQueueItem,
  ReviewQueuePayload,
  SubmissionSummary,
  VoiceClipDraft,
} from "../types";
import { fetchSubmissions, loadSavedAuthor, saveAuthor, submitFeedback } from "../lib/api";
import { REACTION_OFFSET_SEC, VoiceClipRecorder } from "../lib/audioRecorder";
import { formatMmSs, formatMmSsPrecise, getVideoUrl, loadCatalog, loadMatch } from "../lib/data";
import { handleDialogBackdropClick } from "../lib/dialog";
import { buildZipBytes } from "../lib/zip";

type SourceMode = "hosted" | "local";
type PanelTab = "queue" | "timeline";

interface AnnotateDraftStorage {
  version: 1;
  savedAt: string;
  dirtyLineups: Record<string, Record<string, string>>;
  queueResponses: Record<string, { status: string; action?: string; note?: string; updatedAt: string }>;
  uploadedLineupSnapshots: Record<string, string>;
  uploadedResponseSnapshots: Record<string, string>;
  sessionNote: string;
  lastSubmittedNote: string;
  queueIdx: number;
}

const DRAFT_STORAGE_PREFIX = "dv_annotate_draft_v1:";

function loadLocalDraft(matchId: string): AnnotateDraftStorage | null {
  try {
    const raw = window.localStorage.getItem(`${DRAFT_STORAGE_PREFIX}${matchId}`);
    if (!raw) return null;
    const parsed = JSON.parse(raw) as Partial<AnnotateDraftStorage>;
    if (parsed.version !== 1) return null;
    return {
      version: 1,
      savedAt: typeof parsed.savedAt === "string" ? parsed.savedAt : "",
      dirtyLineups: parsed.dirtyLineups && typeof parsed.dirtyLineups === "object" ? parsed.dirtyLineups : {},
      queueResponses: parsed.queueResponses && typeof parsed.queueResponses === "object" ? parsed.queueResponses : {},
      uploadedLineupSnapshots:
        parsed.uploadedLineupSnapshots && typeof parsed.uploadedLineupSnapshots === "object"
          ? parsed.uploadedLineupSnapshots
          : {},
      uploadedResponseSnapshots:
        parsed.uploadedResponseSnapshots && typeof parsed.uploadedResponseSnapshots === "object"
          ? parsed.uploadedResponseSnapshots
          : {},
      sessionNote: typeof parsed.sessionNote === "string" ? parsed.sessionNote : "",
      lastSubmittedNote: typeof parsed.lastSubmittedNote === "string" ? parsed.lastSubmittedNote : "",
      queueIdx: typeof parsed.queueIdx === "number" && parsed.queueIdx >= 0 ? parsed.queueIdx : 0,
    };
  } catch {
    return null;
  }
}

function saveLocalDraft(matchId: string, draft: AnnotateDraftStorage): void {
  try {
    window.localStorage.setItem(`${DRAFT_STORAGE_PREFIX}${matchId}`, JSON.stringify(draft));
  } catch {
    // ignore quota / private-mode storage errors
  }
}

const SPEEDS = [0.5, 0.75, 1, 1.5];

function isTextInputTarget(el: EventTarget | null): boolean {
  if (!(el instanceof HTMLElement)) return false;
  const tag = el.tagName;
  return tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT" || el.isContentEditable;
}

export function AnnotatePage() {
  const [searchParams, setSearchParams] = useSearchParams();
  const initialMatchParam = searchParams.get("match") || "wc2026-foam-women-eng";
  const initialSetParam = Number(searchParams.get("set") || "1");

  const [catalog, setCatalog] = useState<Catalog | null>(null);
  const [match, setMatch] = useState<MatchData | null>(null);
  const [selectedMatchId, setSelectedMatchId] = useState(initialMatchParam);
  const [selectedSetNum, setSelectedSetNum] = useState(initialSetParam || 1);
  const [sourceMode, setSourceMode] = useState<SourceMode>("hosted");

  // Local video fallback
  const [localVideoUrl, setLocalVideoUrl] = useState<string | null>(null);
  const [localVideoName, setLocalVideoName] = useState<string>("");

  // Review queue state
  const [queue, setQueue] = useState<ReviewQueuePayload | null>(null);
  const [queueIdx, setQueueIdx] = useState(0);
  const [lineupSelections, setLineupSelections] = useState<Record<string, Record<string, string>>>(
    {},
  );
  const [queueResponses, setQueueResponses] = useState<
    Record<string, { status: string; action?: string; note?: string; updatedAt: string }>
  >({});

  // Recording & timeline
  const [clips, setClips] = useState<VoiceClipDraft[]>([]);
  const [recording, setRecording] = useState(false);
  const [recSec, setRecSec] = useState(0);
  const [micError, setMicError] = useState<string | null>(null);
  const [savedToast, setSavedToast] = useState<string | null>(null);

  // Layout & UI
  const [panelTab, setPanelTab] = useState<PanelTab>("queue");
  const [theater, setTheater] = useState(false);
  const [sideOpen, setSideOpen] = useState(true);
  const [playbackRate, setPlaybackRate] = useState(1);
  const [currentSec, setCurrentSec] = useState(0);
  const [markerInput, setMarkerInput] = useState("");
  const [authorName, setAuthorName] = useState<string>(() => loadSavedAuthor());
  const [sessionNote, setSessionNote] = useState("");

  // Submission & recent drawer
  const [submitting, setSubmitting] = useState(false);
  const [submitError, setSubmitError] = useState<string | null>(null);
  const [recentOpen, setRecentOpen] = useState(false);
  const [recentSubs, setRecentSubs] = useState<SubmissionSummary[]>([]);
  const [loadingSubs, setLoadingSubs] = useState(false);

  // Duplicate-prevention state (tracks only edited/confirmed lineups + uploaded snapshots)
  const [dirtyLineupIds, setDirtyLineupIds] = useState<Set<string>>(() => new Set());
  const [uploadedLineupSnapshots, setUploadedLineupSnapshots] = useState<Record<string, string>>(
    {},
  );
  const [uploadedResponseSnapshots, setUploadedResponseSnapshots] = useState<
    Record<string, string>
  >({});
  const [lastSubmittedNote, setLastSubmittedNote] = useState("");
  const [uploadConfirmOpen, setUploadConfirmOpen] = useState(false);

  const playerWrapRef = useRef<HTMLDivElement | null>(null);
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const confirmDialogRef = useRef<HTMLDialogElement | null>(null);
  const recorderRef = useRef<VoiceClipRecorder | null>(null);
  const timerRef = useRef<number | null>(null);
  const recMetaRef = useRef<{ setNum: number; clipSec: number; matchSec: number; wasPlaying: boolean; queueItemId: string | null } | null>(null);
  const pendingSeekRef = useRef<{ sec: number; autoPlay: boolean } | null>(null);
  const hydratedMatchIdRef = useRef<string | null>(null);

  const flashToast = useCallback((msg: string) => {
    setSavedToast(msg);
  }, []);

  useEffect(() => {
    if (!savedToast) return;
    const t = window.setTimeout(() => setSavedToast(null), 4000);
    return () => window.clearTimeout(t);
  }, [savedToast]);

  // Load catalog initially
  useEffect(() => {
    loadCatalog()
      .then((cat) => {
        setCatalog(cat);
        const found = cat.matches.find((m) => m.id === selectedMatchId) || cat.matches[0];
        if (found && found.id !== selectedMatchId) {
          setSelectedMatchId(found.id);
        }
      })
      .catch((e) => setSubmitError(String(e)));
  }, []);

  useEffect(() => {
    const dialog = confirmDialogRef.current;
    if (!dialog) return;
    if (uploadConfirmOpen && !dialog.open) {
      dialog.showModal();
    } else if (!uploadConfirmOpen && dialog.open) {
      dialog.close("");
    }
  }, [uploadConfirmOpen]);

  // Load hosted match + its review queue whenever selectedMatchId changes
  useEffect(() => {
    if (!catalog || sourceMode !== "hosted") return;
    const entry = catalog.matches.find((m) => m.id === selectedMatchId);
    if (!entry) return;
    let cancelled = false;
    hydratedMatchIdRef.current = null;
    const savedDraft = loadLocalDraft(entry.id);

    const hydrateDraftMeta = (q: ReviewQueuePayload | null) => {
      const pre: Record<string, Record<string, string>> = {};
      if (q) {
        for (const item of q.items) {
          if (item.type === "lineup" && item.slots) {
            const map: Record<string, string> = {};
            for (const sl of item.slots) {
              if (sl.suggestedName) map[sl.slot] = sl.suggestedName;
            }
            if (Object.keys(map).length > 0) pre[item.id] = map;
          }
        }
      }
      const restoredDirtyIds = new Set<string>();
      if (savedDraft) {
        for (const [id, sel] of Object.entries(savedDraft.dirtyLineups)) {
          pre[id] = { ...(pre[id] || {}), ...sel };
          restoredDirtyIds.add(id);
        }
      }
      setLineupSelections(pre);
      setDirtyLineupIds(restoredDirtyIds);
      setQueueResponses(savedDraft?.queueResponses || {});
      setUploadedLineupSnapshots(savedDraft?.uploadedLineupSnapshots || {});
      setUploadedResponseSnapshots(savedDraft?.uploadedResponseSnapshots || {});
      setSessionNote(savedDraft?.sessionNote || "");
      setLastSubmittedNote(savedDraft?.lastSubmittedNote || "");
      const maxIdx = q ? Math.max(0, q.items.length - 1) : 0;
      setQueueIdx(Math.min(savedDraft?.queueIdx || 0, maxIdx));
      hydratedMatchIdRef.current = entry.id;

      if (
        savedDraft &&
        (restoredDirtyIds.size > 0 ||
          Object.keys(savedDraft.queueResponses).length > 0 ||
          savedDraft.sessionNote.trim().length > 0)
      ) {
        flashToast("Restored saved local draft for this match");
      }
    };

    loadMatch(entry.id, entry.dataFile)
      .then((m) => {
        if (cancelled) return;
        setMatch(m);
        if (!m.sets.some((s) => s.setNum === selectedSetNum)) {
          setSelectedSetNum(m.sets[0].setNum);
        }
      })
      .catch((e) => {
        if (!cancelled) setSubmitError(String(e));
      });

    if (entry.queueFile) {
      fetch(entry.queueFile)
        .then((r) => (r.ok ? r.json() : null))
        .then((q: ReviewQueuePayload | null) => {
          if (cancelled) return;
          setQueue(q);
          hydrateDraftMeta(q);
        })
        .catch(() => {
          if (!cancelled) {
            setQueue(null);
            hydrateDraftMeta(null);
          }
        });
    } else {
      setQueue(null);
      hydrateDraftMeta(null);
    }

    return () => {
      cancelled = true;
    };
  }, [catalog, selectedMatchId, sourceMode]);

  // Auto-persist lineup edits, queue responses, and session note in localStorage per match
  useEffect(() => {
    if (sourceMode !== "hosted" || hydratedMatchIdRef.current !== selectedMatchId) return;
    const dirtyLineups: Record<string, Record<string, string>> = {};
    for (const id of dirtyLineupIds) {
      if (lineupSelections[id]) {
        dirtyLineups[id] = lineupSelections[id];
      }
    }
    saveLocalDraft(selectedMatchId, {
      version: 1,
      savedAt: new Date().toISOString(),
      dirtyLineups,
      queueResponses,
      uploadedLineupSnapshots,
      uploadedResponseSnapshots,
      sessionNote,
      lastSubmittedNote,
      queueIdx,
    });
  }, [
    sourceMode,
    selectedMatchId,
    lineupSelections,
    dirtyLineupIds,
    queueResponses,
    uploadedLineupSnapshots,
    uploadedResponseSnapshots,
    sessionNote,
    lastSubmittedNote,
    queueIdx,
  ]);

  useEffect(() => {
    return () => {
      if (timerRef.current !== null) window.clearInterval(timerRef.current);
      recorderRef.current?.dispose();
    };
  }, []);

  const currentSet = useMemo(() => {
    if (!match || sourceMode !== "hosted") return null;
    return match.sets.find((s) => s.setNum === selectedSetNum) || match.sets[0];
  }, [match, selectedSetNum, sourceMode]);

  const videoSrc = useMemo(() => {
    if (sourceMode === "local") return localVideoUrl || "";
    if (!match || !currentSet) return "";
    return getVideoUrl(match.id, currentSet.videoFile, match.videoBaseUrl);
  }, [sourceMode, localVideoUrl, match, currentSet]);

  const activeQueueItem: ReviewQueueItem | null = queue?.items[queueIdx] ?? null;

  const stopRec = useCallback(async () => {
    const rec = recorderRef.current;
    if (!rec || !rec.active) return;
    if (timerRef.current !== null) {
      window.clearInterval(timerRef.current);
      timerRef.current = null;
    }
    setRecording(false);
    const meta = recMetaRef.current;
    recMetaRef.current = null;
    const res = await rec.stop(280);
    if (res && meta) {
      const id = `vc_${Date.now()}_${Math.random().toString(36).slice(2, 6)}`;
      setClips((prev) => [
        ...prev,
        {
          id,
          setNum: meta.setNum,
          clipTimeSec: Math.round(meta.clipSec * 100) / 100,
          matchTimeSec: Math.round(meta.matchSec * 100) / 100,
          durationSec: res.durationSec,
          mmss: formatMmSsPrecise(meta.clipSec),
          note: "",
          queueItemId: meta.queueItemId,
          blob: res.blob,
          objectUrl: res.objectUrl,
          mimeType: res.mimeType,
          ext: res.ext,
          kind: "voice",
        },
      ]);
      flashToast(`Saved voice clip at ${formatMmSsPrecise(meta.clipSec)} (${res.durationSec.toFixed(1)}s)`);
    }
    if (meta?.wasPlaying && videoRef.current) {
      videoRef.current.play().catch(() => {});
    }
  }, [flashToast]);

  const startRec = useCallback(async () => {
    setMicError(null);
    if (!recorderRef.current) recorderRef.current = new VoiceClipRecorder();
    if (recorderRef.current.active) return;
    const v = videoRef.current;
    const wasPlaying = Boolean(v && !v.paused && !v.ended);
    const rawSec = v ? v.currentTime : 0;
    const clipSec = Math.max(0, rawSec - REACTION_OFFSET_SEC);
    const matchSec = sourceMode === "hosted" && currentSet ? currentSet.startSec + clipSec : clipSec;
    if (wasPlaying && v) v.pause();

    recMetaRef.current = {
      setNum: sourceMode === "hosted" && currentSet ? currentSet.setNum : 0,
      clipSec,
      matchSec,
      wasPlaying,
      queueItemId: panelTab === "queue" ? activeQueueItem?.id ?? null : null,
    };

    try {
      await recorderRef.current.start();
      setRecording(true);
      setRecSec(0);
      const t0 = performance.now();
      timerRef.current = window.setInterval(() => {
        setRecSec((performance.now() - t0) / 1000);
      }, 100);
    } catch (err) {
      setMicError(err instanceof Error ? err.message : "Could not access microphone");
      setRecording(false);
      if (wasPlaying && v) v.play().catch(() => {});
      recMetaRef.current = null;
    }
  }, [sourceMode, currentSet, panelTab, activeQueueItem]);

  const jumpToQueueItem = useCallback(
    (item: ReviewQueueItem, autoPlay = true) => {
      if (sourceMode === "hosted" && match) {
        const targetSet = match.sets.find((s) => s.setNum === item.setNum);
        if (targetSet) {
          const clipStart = Math.max(0, item.clipStartSec - targetSet.startSec);
          if (targetSet.setNum !== selectedSetNum) {
            pendingSeekRef.current = { sec: clipStart, autoPlay };
            setSelectedSetNum(targetSet.setNum);
            return;
          }
          if (videoRef.current) {
            videoRef.current.currentTime = clipStart;
            if (autoPlay) videoRef.current.play().catch(() => {});
          }
        }
      } else if (videoRef.current) {
        videoRef.current.currentTime = Math.max(0, item.clipStartSec);
        if (autoPlay) videoRef.current.play().catch(() => {});
      }
    },
    [sourceMode, match, selectedSetNum],
  );

  const toggleFullscreen = useCallback(() => {
    const el = playerWrapRef.current;
    if (!el) return;
    if (document.fullscreenElement) {
      document.exitFullscreen().catch(() => {});
    } else {
      el.requestFullscreen().catch(() => {});
    }
  }, []);

  // Desktop keyboard shortcuts (paused whenever typing in input/textarea/select or dialog open)
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (uploadConfirmOpen || isTextInputTarget(e.target)) return;
      const v = videoRef.current;

      if (e.code === "KeyV") {
        if (!e.repeat) {
          e.preventDefault();
          void startRec();
        }
        return;
      }
      if (e.code === "Space" && v) {
        e.preventDefault();
        e.stopPropagation();
        if (!e.repeat) {
          const active = document.activeElement;
          if (active instanceof HTMLElement && (active.tagName === "VIDEO" || active.tagName === "BUTTON")) {
            active.blur();
          }
          if (v.paused) v.play().catch(() => {});
          else v.pause();
        }
      } else if ((e.code === "KeyJ" || e.code === "ArrowLeft") && v) {
        e.preventDefault();
        v.currentTime = Math.max(0, v.currentTime - (e.shiftKey ? 0.25 : 3));
      } else if ((e.code === "KeyL" || e.code === "ArrowRight") && v) {
        e.preventDefault();
        v.currentTime = Math.min(v.duration || 1e9, v.currentTime + (e.shiftKey ? 0.25 : 3));
      } else if (e.key === "," && v) {
        v.pause();
        v.currentTime = Math.max(0, v.currentTime - 1 / 30);
      } else if (e.key === "." && v) {
        v.pause();
        v.currentTime = Math.min(v.duration || 1e9, v.currentTime + 1 / 30);
      } else if (e.key === "1" || e.key === "2" || e.key === "3" || e.key === "4") {
        const sp = SPEEDS[Number(e.key) - 1];
        setPlaybackRate(sp);
        if (v) v.playbackRate = sp;
      } else if (e.code === "KeyT") {
        setTheater((t) => !t);
      } else if (e.code === "KeyP") {
        setSideOpen((s) => !s);
      } else if (e.code === "KeyF") {
        e.preventDefault();
        toggleFullscreen();
      } else if (e.key === "[" && queue) {
        setQueueIdx((i) => Math.max(0, i - 1));
      } else if (e.key === "]" && queue) {
        setQueueIdx((i) => Math.min(queue.items.length - 1, i + 1));
      } else if (e.code === "KeyG" && activeQueueItem) {
        jumpToQueueItem(activeQueueItem, true);
      }
    };

    const onKeyUp = (e: KeyboardEvent) => {
      if (uploadConfirmOpen || isTextInputTarget(e.target)) return;
      if (e.code === "Space") {
        // Suppress Chromium/Firefox native <video controls> & <button> activation on keyup
        e.preventDefault();
        e.stopPropagation();
        return;
      }
      if (e.code !== "KeyV") return;
      e.preventDefault();
      void stopRec();
    };

    window.addEventListener("keydown", onKeyDown, { capture: true });
    window.addEventListener("keyup", onKeyUp, { capture: true });
    return () => {
      window.removeEventListener("keydown", onKeyDown, { capture: true });
      window.removeEventListener("keyup", onKeyUp, { capture: true });
    };
  }, [uploadConfirmOpen, startRec, stopRec, toggleFullscreen, queue, activeQueueItem, jumpToQueueItem]);

  const addMarker = () => {
    const v = videoRef.current;
    const clipSec = v ? v.currentTime : 0;
    const matchSec = sourceMode === "hosted" && currentSet ? currentSet.startSec + clipSec : clipSec;
    const id = `mk_${Date.now()}`;
    setClips((prev) => [
      ...prev,
      {
        id,
        setNum: sourceMode === "hosted" && currentSet ? currentSet.setNum : 0,
        clipTimeSec: Math.round(clipSec * 100) / 100,
        matchTimeSec: Math.round(matchSec * 100) / 100,
        durationSec: 0,
        mmss: formatMmSsPrecise(clipSec),
        note: markerInput.trim() || "Marker",
        queueItemId: panelTab === "queue" ? activeQueueItem?.id ?? null : null,
        kind: "marker",
      },
    ]);
    setMarkerInput("");
    flashToast(`Dropped marker at ${formatMmSsPrecise(clipSec)}`);
  };

  const removeClip = (id: string) => {
    setClips((prev) => {
      const target = prev.find((c) => c.id === id);
      if (target?.objectUrl) URL.revokeObjectURL(target.objectUrl);
      return prev.filter((c) => c.id !== id);
    });
  };

  const setLineupSlot = (itemId: string, slot: string, value: string) => {
    setDirtyLineupIds((prev) => {
      const next = new Set(prev);
      next.add(itemId);
      return next;
    });
    setLineupSelections((prev) => ({
      ...prev,
      [itemId]: { ...(prev[itemId] || {}), [slot]: value },
    }));
  };

  const markQueueAction = (item: ReviewQueueItem, actionId: string, advance = true) => {
    if (item.type === "lineup") {
      setDirtyLineupIds((prev) => {
        const next = new Set(prev);
        next.add(item.id);
        return next;
      });
    }
    setQueueResponses((prev) => ({
      ...prev,
      [item.id]: {
        status: "done",
        action: actionId,
        note: prev[item.id]?.note || "",
        updatedAt: new Date().toISOString(),
      },
    }));
    if (advance && queue && queueIdx < queue.items.length - 1) {
      const nextItem = queue.items[queueIdx + 1];
      setQueueIdx(queueIdx + 1);
      jumpToQueueItem(nextItem, false);
    }
  };

  const handleLoadLocalVideo = (file: File | null) => {
    if (!file) return;
    if (localVideoUrl) URL.revokeObjectURL(localVideoUrl);
    setLocalVideoUrl(URL.createObjectURL(file));
    setLocalVideoName(file.name);
    setSourceMode("local");
    setQueue(null);
  };

  const handleLoadLocalQueue = async (file: File | null) => {
    if (!file) return;
    try {
      const parsed = JSON.parse(await file.text()) as ReviewQueuePayload;
      setQueue(parsed);
      setQueueIdx(0);
      setPanelTab("queue");
      flashToast(`Loaded queue: ${parsed.items.length} items`);
    } catch {
      setSubmitError("Could not parse Review Queue JSON file.");
    }
  };

  const pendingClips = useMemo(() => clips.filter((c) => !c.uploaded), [clips]);
  const uploadedClips = useMemo(() => clips.filter((c) => c.uploaded), [clips]);

  const pendingLineups = useMemo(() => {
    const out: Record<string, Record<string, string>> = {};
    for (const [id, val] of Object.entries(lineupSelections)) {
      if (!dirtyLineupIds.has(id)) continue;
      if (JSON.stringify(val) !== uploadedLineupSnapshots[id]) {
        out[id] = val;
      }
    }
    return out;
  }, [lineupSelections, dirtyLineupIds, uploadedLineupSnapshots]);

  const pendingResponses = useMemo(() => {
    const out: Record<string, { status: string; action?: string; note?: string; updatedAt: string }> = {};
    for (const [id, val] of Object.entries(queueResponses)) {
      if (JSON.stringify(val) !== uploadedResponseSnapshots[id]) {
        out[id] = val;
      }
    }
    return out;
  }, [queueResponses, uploadedResponseSnapshots]);

  const pendingNote = sessionNote.trim() !== lastSubmittedNote ? sessionNote.trim() : "";
  const pendingCount =
    pendingClips.length +
    Object.keys(pendingLineups).length +
    Object.keys(pendingResponses).length +
    (pendingNote ? 1 : 0);

  const clearUploadedClips = () => {
    setClips((prev) => {
      for (const c of prev) {
        if (c.uploaded && c.objectUrl) URL.revokeObjectURL(c.objectUrl);
      }
      return prev.filter((c) => !c.uploaded);
    });
    flashToast("Cleared uploaded clips from timeline");
  };

  const executeUpload = async () => {
    setSubmitting(true);
    setSubmitError(null);
    saveAuthor(authorName);
    const clipsToSend = pendingClips;
    const clipIds = new Set(clipsToSend.map((c) => c.id));
    const lineupsToSend = pendingLineups;
    const responsesToSend = pendingResponses;
    const noteToSend = pendingNote;

    try {
      const resp = await submitFeedback({
        matchId: sourceMode === "hosted" ? selectedMatchId : "local-video",
        setNum: sourceMode === "hosted" ? selectedSetNum : null,
        authorName,
        source: "annotate",
        note: noteToSend,
        lineupSelections: lineupsToSend,
        queueResponses: responsesToSend,
        clips: clipsToSend,
      });

      setClips((prev) =>
        prev.map((c) => (clipIds.has(c.id) ? { ...c, uploaded: true } : c)),
      );
      setUploadedLineupSnapshots((prev) => {
        const next = { ...prev };
        for (const [id, val] of Object.entries(lineupsToSend)) {
          next[id] = JSON.stringify(val);
        }
        return next;
      });
      setUploadedResponseSnapshots((prev) => {
        const next = { ...prev };
        for (const [id, val] of Object.entries(responsesToSend)) {
          next[id] = JSON.stringify(val);
        }
        return next;
      });
      if (noteToSend !== "" || sessionNote.trim() === "") {
        setLastSubmittedNote(sessionNote.trim());
      }

      flashToast(
        `Uploaded ${resp.clipCount} new clip(s) (${resp.submissionId}) — marked as Uploaded ✓`,
      );
      if (recentOpen) void loadRecent();
    } catch (err) {
      setSubmitError(err instanceof Error ? err.message : "Failed to submit");
    } finally {
      setSubmitting(false);
    }
  };

  const handleSubmit = () => {
    setSubmitError(null);
    if (pendingCount === 0) {
      const hadUploads =
        uploadedClips.length > 0 ||
        Object.keys(uploadedLineupSnapshots).length > 0 ||
        Object.keys(uploadedResponseSnapshots).length > 0;
      setSubmitError(
        hadUploads
          ? "Everything in this session is already uploaded. Record a new clip or update a queue item before submitting again."
          : "Record a voice note, fill in a lineup, or answer at least one queue card before submitting.",
      );
      return;
    }

    if (uploadedClips.length > 0) {
      setUploadConfirmOpen(true);
      return;
    }
    void executeUpload();
  };

  const handleDownloadZip = async () => {
    const entries: { name: string; data: Uint8Array | string }[] = [];
    const manifest = {
      schema: "dodgeball-stats-annotation-backup",
      exportedAt: new Date().toISOString(),
      matchId: sourceMode === "hosted" ? selectedMatchId : localVideoName || "local-video",
      authorName: authorName.trim() || "Anonymous",
      note: sessionNote.trim(),
      lineupSelections,
      queueResponses,
      clips: clips.map((c, idx) => ({
        index: idx + 1,
        kind: c.kind,
        setNum: c.setNum,
        clipTimeSec: c.clipTimeSec,
        matchTimeSec: c.matchTimeSec,
        mmss: c.mmss,
        durationSec: c.durationSec,
        queueItemId: c.queueItemId || null,
        note: c.note,
        file: c.kind === "voice" ? `clips/${String(idx + 1).padStart(3, "0")}_s${c.setNum}.${c.ext || "webm"}` : null,
      })),
    };
    entries.push({ name: "manifest.json", data: JSON.stringify(manifest, null, 2) + "\n" });
    const timelineTxt = clips
      .map(
        (c, i) =>
          `${String(i + 1).padStart(3, "0")} | S${String(c.setNum).padStart(2, "0")} ${c.mmss} (${c.kind}${c.durationSec ? ` ${c.durationSec.toFixed(1)}s` : ""}) ${c.note}`,
      )
      .join("\n");
    entries.push({ name: "timestamps.txt", data: timelineTxt + "\n" });
    for (let i = 0; i < clips.length; i++) {
      const c = clips[i];
      if (c.kind === "voice" && c.blob) {
        const ab = await c.blob.arrayBuffer();
        entries.push({
          name: `clips/${String(i + 1).padStart(3, "0")}_s${c.setNum}.${c.ext || "webm"}`,
          data: new Uint8Array(ab),
        });
      }
    }
    const zipBytes = buildZipBytes(entries);
    const url = URL.createObjectURL(new Blob([zipBytes as BlobPart], { type: "application/zip" }));
    const a = document.createElement("a");
    a.href = url;
    a.download = `${selectedMatchId}_annotations.zip`;
    a.click();
    window.setTimeout(() => URL.revokeObjectURL(url), 5000);
    flashToast("Downloaded local .zip backup");
  };

  const loadRecent = async () => {
    setLoadingSubs(true);
    try {
      const list = await fetchSubmissions(
        sourceMode === "hosted" ? selectedMatchId : undefined,
        20,
      );
      setRecentSubs(list);
    } catch {
      setRecentSubs([]);
    } finally {
      setLoadingSubs(false);
    }
  };

  const doneCount = queue ? queue.items.filter((it) => queueResponses[it.id]?.status === "done").length : 0;
  const activeLineupMap = activeQueueItem ? lineupSelections[activeQueueItem.id] || {} : {};
  const duplicateNames = useMemo(() => {
    const counts = new Map<string, number>();
    for (const val of Object.values(activeLineupMap)) {
      if (!val) continue;
      counts.set(val, (counts.get(val) || 0) + 1);
    }
    return new Set([...counts.entries()].filter(([, c]) => c > 1).map(([k]) => k));
  }, [activeLineupMap]);

  return (
    <div className={`space-y-4 ${theater ? "max-w-none -mx-4 sm:-mx-6 px-3" : ""}`}>
      {savedToast && (
        <div
          role="status"
          className="fixed bottom-5 right-5 z-40 flex items-center gap-2 rounded-xl border border-emerald-500/40 bg-emerald-950/95 px-4 py-3 text-xs font-medium text-emerald-200 shadow-xl"
        >
          <CheckCircle2 className="h-4 w-4 text-emerald-400" aria-hidden="true" />
          <span>{savedToast}</span>
        </div>
      )}

      {/* Top Controls Bar */}
      <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-3 flex flex-wrap items-center justify-between gap-3 text-xs">
        <div className="flex flex-wrap items-center gap-2">
          <div className="inline-flex rounded-lg border border-slate-700 bg-slate-950 p-0.5">
            <button
              type="button"
              onClick={() => setSourceMode("hosted")}
              className={`rounded-md px-2.5 py-1.5 font-semibold ${
                sourceMode === "hosted"
                  ? "bg-amber-400 text-slate-950"
                  : "text-slate-300 hover:text-white"
              }`}
            >
              Hosted WC 2026
            </button>
            <button
              type="button"
              onClick={() => setSourceMode("local")}
              className={`rounded-md px-2.5 py-1.5 font-semibold ${
                sourceMode === "local"
                  ? "bg-amber-400 text-slate-950"
                  : "text-slate-300 hover:text-white"
              }`}
            >
              Local Video File
            </button>
          </div>

          {sourceMode === "hosted" && catalog && (
            <>
              <select
                aria-label="Select match to annotate"
                value={selectedMatchId}
                onChange={(e) => {
                  const nextId = e.target.value;
                  setSelectedMatchId(nextId);
                  setSelectedSetNum(1);
                  setSearchParams({ match: nextId, set: "1" }, { replace: true });
                }}
                className="rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1.5 text-slate-100"
              >
                <optgroup label="Tracked Matches">
                  {catalog.matches
                    .filter((m) => m.reviewStatus !== "film-only")
                    .map((m) => (
                      <option key={m.id} value={m.id}>
                        {m.title} ({m.division})
                      </option>
                    ))}
                </optgroup>
                {[...new Set(catalog.matches.filter((m) => m.reviewStatus === "film-only").map((m) => m.division))].map(
                  (div) => (
                    <optgroup key={div} label={`Raw Film — ${div}`}>
                      {catalog.matches
                        .filter((m) => m.reviewStatus === "film-only" && m.division === div)
                        .map((m) => (
                          <option key={m.id} value={m.id}>
                            {m.title} [Raw]
                          </option>
                        ))}
                    </optgroup>
                  ),
                )}
              </select>

              {match && (
                <select
                  aria-label="Select set to annotate"
                  value={selectedSetNum}
                  onChange={(e) => {
                    const sn = Number(e.target.value);
                    setSelectedSetNum(sn);
                    setSearchParams({ match: selectedMatchId, set: String(sn) }, { replace: true });
                  }}
                  className="rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1.5 text-slate-100 font-mono"
                >
                  {match.sets.map((s) => (
                    <option key={s.setNum} value={s.setNum}>
                      {s.label ? s.label : `Set ${String(s.setNum).padStart(2, "0")} (H${s.half})`}
                    </option>
                  ))}
                </select>
              )}
            </>
          )}

          {sourceMode === "local" && (
            <div className="flex flex-wrap items-center gap-2">
              <label className="inline-flex cursor-pointer items-center gap-1.5 rounded-lg border border-slate-700 bg-slate-800 px-2.5 py-1.5 text-slate-200 hover:bg-slate-700">
                <FolderOpen className="h-3.5 w-3.5 text-amber-400" aria-hidden="true" />
                <span>{localVideoName ? localVideoName.slice(0, 24) : "Pick Video (.mp4)"}</span>
                <input
                  type="file"
                  accept="video/*"
                  className="sr-only"
                  onChange={(e) => handleLoadLocalVideo(e.target.files?.[0] || null)}
                />
              </label>
              <label className="inline-flex cursor-pointer items-center gap-1.5 rounded-lg border border-slate-700 bg-slate-800 px-2.5 py-1.5 text-slate-200 hover:bg-slate-700">
                <Upload className="h-3.5 w-3.5 text-sky-400" aria-hidden="true" />
                <span>Load Queue JSON</span>
                <input
                  type="file"
                  accept="application/json,.json"
                  className="sr-only"
                  onChange={(e) => void handleLoadLocalQueue(e.target.files?.[0] || null)}
                />
              </label>
            </div>
          )}
        </div>

        <div className="flex items-center gap-1.5">
          <button
            type="button"
            onClick={() => setTheater((t) => !t)}
            className={`rounded-lg border px-2.5 py-1.5 font-medium ${
              theater
                ? "border-amber-400 bg-amber-400/15 text-amber-200"
                : "border-slate-700 bg-slate-800 text-slate-300 hover:text-white"
            }`}
          >
            Theater (T)
          </button>
          <button
            type="button"
            onClick={() => setSideOpen((s) => !s)}
            className="inline-flex items-center gap-1 rounded-lg border border-slate-700 bg-slate-800 px-2.5 py-1.5 text-slate-300 hover:text-white"
          >
            {sideOpen ? (
              <PanelRightClose className="h-3.5 w-3.5" aria-hidden="true" />
            ) : (
              <PanelRightOpen className="h-3.5 w-3.5" aria-hidden="true" />
            )}
            <span className="hidden sm:inline">{sideOpen ? "Hide Panel" : "Show Panel"}</span>
          </button>
          <button
            type="button"
            onClick={toggleFullscreen}
            aria-label="Toggle fullscreen video"
            className="inline-flex items-center gap-1 rounded-lg border border-slate-700 bg-slate-800 px-2.5 py-1.5 text-slate-300 hover:text-white"
          >
            <Maximize2 className="h-3.5 w-3.5" aria-hidden="true" />
          </button>
        </div>
      </div>

      {/* Main Split: Video + Queue/Timeline Panel */}
      <div className={`grid gap-4 items-start ${sideOpen ? (theater ? "lg:grid-cols-12" : "xl:grid-cols-12") : "grid-cols-1"}`}>
        {/* Left: Video + Big Voice Controls */}
        <div className={sideOpen ? (theater ? "lg:col-span-8 space-y-3" : "xl:col-span-7 space-y-3") : "space-y-3"}>
          <div
            ref={playerWrapRef}
            className="relative rounded-2xl border border-slate-800 bg-black overflow-hidden shadow-2xl"
          >
            {/* Fullscreen-visible REC HUD */}
            {recording && (
              <div className="pointer-events-none absolute top-3 left-3 z-20 inline-flex items-center gap-2 rounded-full bg-rose-600/95 px-3 py-1.5 font-mono text-xs font-bold text-white shadow-lg">
                <span className="h-2.5 w-2.5 rounded-full bg-white animate-pulse" />
                REC {recSec.toFixed(1)}s
              </div>
            )}

            <div className="aspect-video bg-slate-950 flex items-center justify-center">
              {videoSrc ? (
                <video
                  key={videoSrc}
                  ref={videoRef}
                  src={videoSrc}
                  controls
                  playsInline
                  preload="metadata"
                  onLoadedMetadata={() => {
                    const v = videoRef.current;
                    if (!v) return;
                    v.playbackRate = playbackRate;
                    if (pendingSeekRef.current) {
                      v.currentTime = pendingSeekRef.current.sec;
                      if (pendingSeekRef.current.autoPlay) v.play().catch(() => {});
                      pendingSeekRef.current = null;
                    }
                  }}
                  onTimeUpdate={(e) => setCurrentSec(e.currentTarget.currentTime)}
                  className="h-full w-full object-contain"
                />
              ) : (
                <div className="p-8 text-center text-sm text-slate-400">
                  {sourceMode === "local"
                    ? "Pick a local video file (.mp4 / .webm) to start annotating."
                    : "Loading hosted match video..."}
                </div>
              )}
            </div>

            {/* Hold-to-Record + Quick Marker Strip */}
            <div className="border-t border-slate-800 bg-slate-900/95 p-3 space-y-2.5">
              <div className="flex flex-wrap items-center gap-2">
                <button
                  type="button"
                  onPointerDown={(e) => {
                    e.preventDefault();
                    void startRec();
                  }}
                  onPointerUp={() => void stopRec()}
                  onPointerLeave={() => {
                    if (recording) void stopRec();
                  }}
                  onPointerCancel={() => {
                    if (recording) void stopRec();
                  }}
                  disabled={!videoSrc}
                  className={`flex-1 min-w-[200px] inline-flex items-center justify-center gap-2 rounded-xl px-4 py-3 text-sm font-bold select-none touch-none transition-colors disabled:opacity-40 ${
                    recording
                      ? "bg-rose-600 text-white shadow-lg shadow-rose-600/30"
                      : "bg-amber-400 text-slate-950 hover:bg-amber-300"
                  }`}
                >
                  {recording ? (
                    <>
                      <Square className="h-4 w-4 fill-current" aria-hidden="true" />
                      Release to Save ({recSec.toFixed(1)}s)
                    </>
                  ) : (
                    <>
                      <Mic className="h-4 w-4" aria-hidden="true" />
                      Hold to Record Voice (or Hold V)
                    </>
                  )}
                </button>

                <div className="flex items-center gap-1 rounded-lg border border-slate-700 bg-slate-950 p-1">
                  {SPEEDS.map((sp) => (
                    <button
                      key={sp}
                      type="button"
                      onClick={() => {
                        setPlaybackRate(sp);
                        if (videoRef.current) videoRef.current.playbackRate = sp;
                      }}
                      className={`px-2 py-1 rounded text-[11px] font-mono ${
                        playbackRate === sp
                          ? "bg-amber-400 text-slate-950 font-bold"
                          : "text-slate-400 hover:text-white"
                      }`}
                    >
                      {sp}x
                    </button>
                  ))}
                </div>
              </div>

              <div className="flex flex-wrap items-center gap-2 text-xs">
                <span className="font-mono text-slate-400">
                  Clip {formatMmSsPrecise(currentSec)}
                  {currentSet ? ` · Match ${formatMmSs(currentSet.startSec + currentSec)}` : ""}
                </span>
                <input
                  type="text"
                  value={markerInput}
                  onChange={(e) => setMarkerInput(e.target.value)}
                  onKeyDown={(e) => {
                    if (e.key === "Enter") {
                      e.preventDefault();
                      addMarker();
                    }
                  }}
                  placeholder="Optional text marker note..."
                  className="flex-1 min-w-[160px] rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1.5 text-slate-100 placeholder:text-slate-500"
                />
                <button
                  type="button"
                  onClick={addMarker}
                  disabled={!videoSrc}
                  className="inline-flex items-center gap-1 rounded-lg border border-slate-700 bg-slate-800 px-3 py-1.5 font-medium text-slate-200 hover:bg-slate-700 disabled:opacity-40"
                >
                  <Flag className="h-3.5 w-3.5 text-sky-400" aria-hidden="true" />
                  Add Marker
                </button>
              </div>
              {micError && <p className="text-xs text-rose-300">{micError}</p>}
              <p className="text-[11px] text-slate-500">
                Shortcuts: <kbd className="text-slate-300">Hold V</kbd> record (auto-pauses) ·{" "}
                <kbd className="text-slate-300">Space</kbd> play/pause ·{" "}
                <kbd className="text-slate-300">J/L</kbd> ±3s ·{" "}
                <kbd className="text-slate-300">, / .</kbd> frame step ·{" "}
                <kbd className="text-slate-300">[ / ]</kbd> prev/next item ·{" "}
                <kbd className="text-slate-300">G</kbd> jump &amp; play
              </p>
            </div>
          </div>

          {/* Submit & Backup Footer */}
          <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4 space-y-3">
            <div className="grid gap-3 sm:grid-cols-2">
              <label className="text-xs space-y-1">
                <span className="text-slate-300 font-medium block">Your Name (optional)</span>
                <input
                  type="text"
                  value={authorName}
                  onChange={(e) => setAuthorName(e.target.value)}
                  placeholder="e.g., Gustav, Emmy, Adnan"
                  maxLength={60}
                  className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-white placeholder:text-slate-500"
                />
              </label>
              <label className="text-xs space-y-1">
                <span className="text-slate-300 font-medium block">Overall Session Note</span>
                <input
                  type="text"
                  value={sessionNote}
                  onChange={(e) => setSessionNote(e.target.value)}
                  placeholder="Any general comments or fixes..."
                  className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-white placeholder:text-slate-500"
                />
              </label>
            </div>

            <div className="flex flex-wrap items-center justify-between gap-3">
              <div className="text-xs font-mono text-slate-400">
                {pendingClips.length} new · {uploadedClips.length} uploaded ·{" "}
                {Object.keys(pendingLineups).length} lineup(s) · {doneCount} queue done
              </div>

              <div className="flex flex-wrap items-center gap-2">
                {uploadedClips.length > 0 && (
                  <button
                    type="button"
                    onClick={clearUploadedClips}
                    className="inline-flex items-center gap-1 rounded-lg border border-emerald-500/35 bg-emerald-950/40 px-3 py-2 text-xs font-medium text-emerald-200 hover:bg-emerald-900/50"
                  >
                    <Trash2 className="h-3.5 w-3.5" aria-hidden="true" />
                    Clear uploaded ({uploadedClips.length})
                  </button>
                )}
                <button
                  type="button"
                  onClick={() => {
                    const next = !recentOpen;
                    setRecentOpen(next);
                    if (next) void loadRecent();
                  }}
                  className="rounded-lg border border-slate-700 bg-slate-800 px-3 py-2 text-xs font-medium text-slate-200 hover:bg-slate-700"
                >
                  Recent Submissions
                </button>
                <button
                  type="button"
                  onClick={() => void handleDownloadZip()}
                  className="inline-flex items-center gap-1.5 rounded-lg border border-slate-700 bg-slate-800 px-3 py-2 text-xs font-medium text-slate-200 hover:bg-slate-700"
                >
                  <Download className="h-3.5 w-3.5" aria-hidden="true" />
                  Backup .zip
                </button>
                <button
                  type="button"
                  onClick={handleSubmit}
                  disabled={submitting || recording}
                  className="inline-flex items-center gap-1.5 rounded-lg bg-emerald-500 px-4 py-2 text-xs font-bold text-slate-950 hover:bg-emerald-400 disabled:opacity-50"
                >
                  <Send className="h-3.5 w-3.5" aria-hidden="true" />
                  {submitting
                    ? "Uploading..."
                    : uploadedClips.length > 0 && pendingClips.length > 0
                      ? `Submit ${pendingClips.length} New`
                      : "Submit to Team Queue"}
                </button>
              </div>
            </div>

            {submitError && (
              <div className="rounded-lg border border-rose-500/40 bg-rose-950/50 px-3 py-2 text-xs text-rose-200">
                {submitError}
              </div>
            )}

            {recentOpen && (
              <div className="rounded-lg border border-slate-800 bg-slate-950/70 p-3 space-y-2 text-xs">
                <div className="flex items-center justify-between">
                  <span className="font-semibold text-slate-200">Recent Team Submissions</span>
                  <button
                    type="button"
                    onClick={() => void loadRecent()}
                    className="text-sky-300 hover:text-sky-200"
                  >
                    Refresh
                  </button>
                </div>
                {loadingSubs ? (
                  <p className="text-slate-400">Loading...</p>
                ) : recentSubs.length === 0 ? (
                  <p className="text-slate-500">No submissions yet for this match.</p>
                ) : (
                  <div className="space-y-1.5 max-h-40 overflow-y-auto thin-scroll">
                    {recentSubs.map((s) => (
                      <div
                        key={s.id}
                        className="flex flex-wrap items-center justify-between gap-2 rounded bg-slate-900 px-2.5 py-1.5"
                      >
                        <div className="min-w-0">
                          <span className="font-semibold text-white">{s.authorName}</span>
                          <span className="text-slate-500 mx-1.5">·</span>
                          <span className="font-mono text-slate-400">{s.source}</span>
                          {s.notePreview && (
                            <span className="ml-2 text-slate-300 truncate">{s.notePreview}</span>
                          )}
                        </div>
                        <span className="font-mono text-[11px] text-slate-400">
                          {s.clipCount}c · {s.lineupCount}l · {s.responseCount}f
                        </span>
                      </div>
                    ))}
                  </div>
                )}
              </div>
            )}
          </div>
        </div>

        {/* Right: Guided Review Queue OR Voice Timeline */}
        {sideOpen && (
          <aside className={`${theater ? "lg:col-span-4" : "xl:col-span-5"} rounded-2xl border border-slate-800 bg-slate-900/70 flex flex-col xl:max-h-[820px]`}>
            <div className="p-3 border-b border-slate-800 flex items-center gap-2">
              <button
                type="button"
                onClick={() => setPanelTab("queue")}
                className={`flex-1 rounded-lg px-3 py-2 text-xs font-semibold transition-colors ${
                  panelTab === "queue"
                    ? "bg-amber-400/15 border border-amber-400/40 text-amber-200"
                    : "border border-transparent text-slate-400 hover:bg-slate-800 hover:text-white"
                }`}
              >
                Review Queue ({doneCount}/{queue?.items.length ?? 0})
              </button>
              <button
                type="button"
                onClick={() => setPanelTab("timeline")}
                className={`flex-1 rounded-lg px-3 py-2 text-xs font-semibold transition-colors ${
                  panelTab === "timeline"
                    ? "bg-amber-400/15 border border-amber-400/40 text-amber-200"
                    : "border border-transparent text-slate-400 hover:bg-slate-800 hover:text-white"
                }`}
              >
                Voice Timeline ({clips.length})
              </button>
            </div>

            {panelTab === "queue" ? (
              queue && activeQueueItem ? (
                <div className="flex-1 overflow-y-auto p-4 space-y-4 thin-scroll">
                  {/* Card Pager */}
                  <div className="flex items-center justify-between gap-2 text-xs">
                    <button
                      type="button"
                      disabled={queueIdx <= 0}
                      onClick={() => setQueueIdx((i) => Math.max(0, i - 1))}
                      className="inline-flex items-center gap-1 rounded-lg border border-slate-700 bg-slate-800 px-2.5 py-1.5 text-slate-200 disabled:opacity-40"
                    >
                      <ChevronLeft className="h-3.5 w-3.5" aria-hidden="true" /> Prev
                    </button>
                    <span className="font-mono text-slate-300">
                      Item {queueIdx + 1} / {queue.items.length}
                    </span>
                    <button
                      type="button"
                      disabled={queueIdx >= queue.items.length - 1}
                      onClick={() => setQueueIdx((i) => Math.min(queue.items.length - 1, i + 1))}
                      className="inline-flex items-center gap-1 rounded-lg border border-slate-700 bg-slate-800 px-2.5 py-1.5 text-slate-200 disabled:opacity-40"
                    >
                      Next <ChevronRight className="h-3.5 w-3.5" aria-hidden="true" />
                    </button>
                  </div>

                  {/* Active Item Card */}
                  <div className="rounded-xl border border-slate-700 bg-slate-950/70 p-3.5 space-y-3">
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <span
                        className={`rounded-full border px-2 py-0.5 text-[10px] font-semibold uppercase tracking-wide ${
                          activeQueueItem.priority === "high"
                            ? "border-rose-500/40 bg-rose-500/15 text-rose-300"
                            : "border-amber-500/40 bg-amber-500/15 text-amber-300"
                        }`}
                      >
                        {activeQueueItem.category}
                      </span>

                      <label className="inline-flex items-center gap-1.5 text-xs text-slate-300 cursor-pointer">
                        <input
                          type="checkbox"
                          checked={queueResponses[activeQueueItem.id]?.status === "done"}
                          onChange={(e) => {
                            const checked = e.target.checked;
                            setQueueResponses((prev) => ({
                              ...prev,
                              [activeQueueItem.id]: {
                                status: checked ? "done" : "pending",
                                action: prev[activeQueueItem.id]?.action || "manual",
                                note: prev[activeQueueItem.id]?.note || "",
                                updatedAt: new Date().toISOString(),
                              },
                            }));
                          }}
                          className="accent-emerald-400"
                        />
                        Done
                      </label>
                    </div>

                    <div>
                      <h2 className="text-sm font-bold text-white">{activeQueueItem.title}</h2>
                      <p className="text-xs text-slate-300 mt-1 leading-relaxed">
                        {activeQueueItem.question}
                      </p>
                    </div>

                    <button
                      type="button"
                      onClick={() => jumpToQueueItem(activeQueueItem, true)}
                      disabled={!videoSrc}
                      className="w-full inline-flex items-center justify-center gap-1.5 rounded-lg border border-sky-500/40 bg-sky-950/50 px-3 py-2 text-xs font-semibold text-sky-200 hover:bg-sky-900/60 disabled:opacity-40"
                    >
                      <Play className="h-3.5 w-3.5" aria-hidden="true" />
                      Jump &amp; Play Set {String(activeQueueItem.setNum).padStart(2, "0")}
                    </button>

                    {/* Pre-Set Lineup 1..6 Clicker */}
                    {activeQueueItem.type === "lineup" && activeQueueItem.slots && (
                      <div className="space-y-3 pt-1">
                        {activeQueueItem.imageDataUrl && (
                          <img
                            src={activeQueueItem.imageDataUrl}
                            alt={`Set ${activeQueueItem.setNum} rush-line starting positions numbered 1 to 6`}
                            className="w-full rounded-lg border border-slate-700"
                          />
                        )}
                        {duplicateNames.size > 0 && (
                          <div className="flex items-center gap-2 rounded-lg border border-amber-500/40 bg-amber-950/40 px-2.5 py-1.5 text-[11px] text-amber-200">
                            <AlertTriangle className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
                            <span>Duplicate player selected: {[...duplicateNames].join(", ")}</span>
                          </div>
                        )}
                        <div className="grid grid-cols-2 gap-2 text-xs">
                          {activeQueueItem.slots.map((sl) => (
                            <label key={sl.slot} className="space-y-1">
                              <span className="font-mono text-[11px] text-amber-300 block">
                                Box {sl.boxNumber} ({sl.slot})
                              </span>
                              <select
                                value={activeLineupMap[sl.slot] || ""}
                                onChange={(e) =>
                                  setLineupSlot(activeQueueItem.id, sl.slot, e.target.value)
                                }
                                className="w-full rounded-lg border border-slate-700 bg-slate-900 px-2 py-1.5 text-slate-100"
                              >
                                <option value="">— Select Player —</option>
                                {queue.roster.map((r) => (
                                  <option key={`${r.jersey}-${r.name}`} value={r.name}>
                                    #{r.jersey} {r.name}
                                  </option>
                                ))}
                              </select>
                            </label>
                          ))}
                        </div>
                        <button
                          type="button"
                          onClick={() => markQueueAction(activeQueueItem, "confirm_lineup", true)}
                          className="w-full inline-flex items-center justify-center gap-1.5 rounded-lg bg-emerald-500 px-3 py-2 text-xs font-bold text-slate-950 hover:bg-emerald-400"
                        >
                          <Check className="h-4 w-4" aria-hidden="true" />
                          Confirm Lineup &amp; Next
                        </button>
                      </div>
                    )}

                    {/* Quick Action Buttons */}
                    {activeQueueItem.quickActions && activeQueueItem.quickActions.length > 0 && (
                      <div className="flex flex-wrap gap-1.5 pt-1">
                        {activeQueueItem.quickActions.map((qa) => (
                          <button
                            key={qa.id}
                            type="button"
                            onClick={() => markQueueAction(activeQueueItem, qa.id, true)}
                            className={`rounded-lg border px-2.5 py-1.5 text-xs font-medium transition-colors ${
                              queueResponses[activeQueueItem.id]?.action === qa.id
                                ? "border-emerald-400 bg-emerald-500/20 text-emerald-200"
                                : "border-slate-700 bg-slate-800 text-slate-200 hover:bg-slate-700"
                            }`}
                          >
                            {qa.label}
                          </button>
                        ))}
                      </div>
                    )}

                    <label className="block text-xs space-y-1">
                      <span className="text-slate-400">Card Note (or hold V to record)</span>
                      <input
                        type="text"
                        value={queueResponses[activeQueueItem.id]?.note || ""}
                        onChange={(e) => {
                          const val = e.target.value;
                          setQueueResponses((prev) => ({
                            ...prev,
                            [activeQueueItem.id]: {
                              status: prev[activeQueueItem.id]?.status || "pending",
                              action: prev[activeQueueItem.id]?.action,
                              note: val,
                              updatedAt: new Date().toISOString(),
                            },
                          }));
                        }}
                        placeholder="Optional written answer..."
                        className="w-full rounded-lg border border-slate-700 bg-slate-900 px-2.5 py-1.5 text-slate-100 placeholder:text-slate-500"
                      />
                    </label>
                  </div>

                  {/* Compact Queue Index */}
                  <div className="space-y-1">
                    <div className="text-[11px] font-semibold uppercase tracking-wide text-slate-500">
                      Jump to item
                    </div>
                    <div className="max-h-48 overflow-y-auto space-y-1 thin-scroll">
                      {queue.items.map((it, idx) => {
                        const isDone = queueResponses[it.id]?.status === "done";
                        const isSel = idx === queueIdx;
                        return (
                          <button
                            key={it.id}
                            type="button"
                            onClick={() => setQueueIdx(idx)}
                            className={`w-full text-left flex items-center justify-between gap-2 rounded-lg px-2.5 py-1.5 text-xs ${
                              isSel
                                ? "bg-amber-400/15 text-amber-200 border border-amber-400/40"
                                : "hover:bg-slate-800/70 text-slate-300 border border-transparent"
                            }`}
                          >
                            <span className="truncate">
                              {idx + 1}. {it.type === "lineup" ? "📋" : "⚑"} S{it.setNum} ·{" "}
                              {it.category}
                            </span>
                            {isDone && (
                              <CheckCircle2
                                className="h-3.5 w-3.5 text-emerald-400 shrink-0"
                                aria-hidden="true"
                              />
                            )}
                          </button>
                        );
                      })}
                    </div>
                  </div>
                </div>
              ) : (
                <div className="p-8 text-center text-xs text-slate-400">
                  No Review Queue loaded for this video. You can still record timestamped voice
                  notes and markers using the <strong>Voice Timeline</strong> tab.
                </div>
              )
            ) : (
              <div className="flex-1 overflow-y-auto divide-y divide-slate-800/70 thin-scroll">
                {uploadedClips.length > 0 && (
                  <div className="px-3 py-2 bg-emerald-950/20 flex items-center justify-between gap-2 text-[11px]">
                    <span className="text-emerald-300 font-medium">
                      {uploadedClips.length} clip(s) uploaded this session
                    </span>
                    <button
                      type="button"
                      onClick={clearUploadedClips}
                      className="font-semibold text-emerald-200 hover:text-white underline"
                    >
                      Clear uploaded ({uploadedClips.length})
                    </button>
                  </div>
                )}
                {clips.length === 0 ? (
                  <div className="p-8 text-center text-xs text-slate-400">
                    No voice clips or markers recorded yet. Press &amp; hold{" "}
                    <kbd className="rounded bg-slate-800 px-1.5 py-0.5 font-mono text-amber-300">
                      V
                    </kbd>{" "}
                    (or the big yellow button) while watching.
                  </div>
                ) : (
                  clips.map((c, idx) => (
                    <div
                      key={c.id}
                      className={`p-3 space-y-2 text-xs ${c.uploaded ? "bg-emerald-950/10" : ""}`}
                    >
                      <div className="flex items-center justify-between gap-2">
                        <div className="flex items-center gap-2 min-w-0">
                          <button
                            type="button"
                            onClick={() => {
                              if (sourceMode === "hosted" && c.setNum && c.setNum !== selectedSetNum) {
                                pendingSeekRef.current = { sec: c.clipTimeSec, autoPlay: true };
                                setSelectedSetNum(c.setNum);
                              } else if (videoRef.current) {
                                videoRef.current.currentTime = c.clipTimeSec;
                                videoRef.current.play().catch(() => {});
                              }
                            }}
                            className="font-mono text-amber-300 hover:text-amber-200 font-semibold truncate"
                          >
                            #{idx + 1} · S{String(c.setNum).padStart(2, "0")} {c.mmss}
                            {c.kind === "voice" ? ` (${c.durationSec.toFixed(1)}s)` : " [marker]"}
                          </button>
                          {c.uploaded && (
                            <span className="inline-flex items-center gap-1 rounded-full border border-emerald-500/40 bg-emerald-500/15 px-2 py-0.5 text-[10px] font-semibold text-emerald-300 shrink-0">
                              <CheckCircle2 className="h-3 w-3" aria-hidden="true" />
                              Uploaded ✓
                            </span>
                          )}
                        </div>
                        <button
                          type="button"
                          onClick={() => removeClip(c.id)}
                          aria-label={`Remove clip ${idx + 1}`}
                          className="text-slate-500 hover:text-rose-400 shrink-0"
                        >
                          <Trash2 className="h-3.5 w-3.5" aria-hidden="true" />
                        </button>
                      </div>
                      {c.objectUrl && <audio src={c.objectUrl} controls className="h-8 w-full" />}
                      <input
                        type="text"
                        value={c.note}
                        onChange={(e) =>
                          setClips((prev) =>
                            prev.map((x) => (x.id === c.id ? { ...x, note: e.target.value } : x)),
                          )
                        }
                        placeholder="Optional note for this clip..."
                        className="w-full rounded border border-slate-700 bg-slate-950 px-2 py-1 text-slate-200 placeholder:text-slate-500"
                      />
                    </div>
                  ))
                )}
              </div>
            )}
          </aside>
        )}
      </div>

      {/* Duplicate-Prevention Confirmation Dialog */}
      <dialog
        ref={confirmDialogRef}
        id="upload-new-only-dialog"
        closedby="any"
        aria-labelledby="upload-confirm-title"
        onClick={(e) => handleDialogBackdropClick(e, () => setUploadConfirmOpen(false))}
        onClose={(e) => {
          e.currentTarget.returnValue = "";
          setUploadConfirmOpen(false);
        }}
        className="m-auto w-[min(92vw,460px)] rounded-2xl border border-slate-700 bg-slate-900 p-0 text-slate-100 shadow-2xl"
      >
        <div className="p-5 space-y-4">
          <div className="space-y-1.5">
            <h2 id="upload-confirm-title" className="text-base font-bold text-white">
              Upload New Items Only?
            </h2>
            <p className="text-xs leading-relaxed text-slate-300">
              <strong>{uploadedClips.length}</strong> clip(s) were already uploaded earlier in this
              session. Submitting now will upload <strong>ONLY</strong> your{" "}
              <strong>{pendingClips.length}</strong> new clip(s)/marker(s)
              {Object.keys(pendingLineups).length > 0
                ? `, ${Object.keys(pendingLineups).length} updated lineup(s)`
                : ""}
              {Object.keys(pendingResponses).length > 0
                ? `, ${Object.keys(pendingResponses).length} queue response(s)`
                : ""}
              {pendingNote ? ", and your updated session note" : ""} so nothing is duplicated.
            </p>
          </div>
          <div className="flex items-center justify-end gap-2">
            <button
              type="button"
              onClick={() => setUploadConfirmOpen(false)}
              className="rounded-lg border border-slate-700 bg-slate-800 px-3.5 py-2 text-xs font-medium text-slate-200 hover:bg-slate-700"
            >
              Cancel
            </button>
            <button
              type="button"
              autoFocus
              onClick={() => {
                setUploadConfirmOpen(false);
                void executeUpload();
              }}
              className="rounded-lg bg-emerald-500 px-4 py-2 text-xs font-bold text-slate-950 hover:bg-emerald-400"
            >
              Send Only New
            </button>
          </div>
        </div>
      </dialog>
    </div>
  );
}
