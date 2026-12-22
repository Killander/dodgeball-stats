import { useCallback, useEffect, useRef, useState } from "react";
import { CheckCircle2, Mic, RotateCcw, Send, Square, X } from "lucide-react";
import { loadSavedAuthor, saveAuthor, submitFeedback } from "../lib/api";
import { VoiceClipRecorder } from "../lib/audioRecorder";
import { handleDialogBackdropClick } from "../lib/dialog";
import { formatMmSsPrecise } from "../lib/data";
import type { ThrowEvent, VoiceClipDraft } from "../types";

const ISSUE_CATEGORIES = [
  "Wrong Thrower",
  "Wrong Target",
  "Wrong Outcome",
  "Missed Throw/Hit",
  "Lineup Issue",
  "Other",
];

interface QuickFeedbackDialogProps {
  open: boolean;
  onClose: () => void;
  matchId: string;
  matchTitle: string;
  setNum: number;
  clipTimeSec: number;
  matchTimeSec: number;
  event?: ThrowEvent | null;
  onSubmitted?: (submissionId: string) => void;
}

export function QuickFeedbackDialog({
  open,
  onClose,
  matchId,
  matchTitle,
  setNum,
  clipTimeSec,
  matchTimeSec,
  event,
  onSubmitted,
}: QuickFeedbackDialogProps) {
  const dialogRef = useRef<HTMLDialogElement | null>(null);
  const recorderRef = useRef<VoiceClipRecorder | null>(null);
  const timerRef = useRef<number | null>(null);

  const [authorName, setAuthorName] = useState<string>(() => loadSavedAuthor());
  const [categories, setCategories] = useState<string[]>([]);
  const [note, setNote] = useState("");
  const [recording, setRecording] = useState(false);
  const [recSec, setRecSec] = useState(0);
  const [clip, setClip] = useState<VoiceClipDraft | null>(null);
  const [micError, setMicError] = useState<string | null>(null);
  const [submitting, setSubmitting] = useState(false);
  const [submitError, setSubmitError] = useState<string | null>(null);
  const [successId, setSuccessId] = useState<string | null>(null);

  const cleanupClip = useCallback((existing: VoiceClipDraft | null) => {
    if (existing?.objectUrl) URL.revokeObjectURL(existing.objectUrl);
  }, []);

  useEffect(() => {
    const dialog = dialogRef.current;
    if (!dialog) return;
    if (open && !dialog.open) {
      setCategories([]);
      setNote("");
      setMicError(null);
      setSubmitError(null);
      setSuccessId(null);
      setRecSec(0);
      setClip((prev) => {
        cleanupClip(prev);
        return null;
      });
      dialog.showModal();
    } else if (!open && dialog.open) {
      dialog.close("");
    }
  }, [open, cleanupClip]);

  useEffect(() => {
    return () => {
      if (timerRef.current !== null) window.clearInterval(timerRef.current);
      recorderRef.current?.dispose();
    };
  }, []);

  const stopRecording = useCallback(async () => {
    const rec = recorderRef.current;
    if (!rec || !rec.active) return;
    if (timerRef.current !== null) {
      window.clearInterval(timerRef.current);
      timerRef.current = null;
    }
    setRecording(false);
    const res = await rec.stop(220);
    if (res) {
      setClip((prev) => {
        cleanupClip(prev);
        return {
          id: `fr_${Date.now()}`,
          setNum,
          clipTimeSec,
          matchTimeSec,
          durationSec: res.durationSec,
          mmss: formatMmSsPrecise(clipTimeSec),
          note: "",
          eventId: event?.id ?? null,
          blob: res.blob,
          objectUrl: res.objectUrl,
          mimeType: res.mimeType,
          ext: res.ext,
          kind: "voice",
        };
      });
    }
  }, [setNum, clipTimeSec, matchTimeSec, event, cleanupClip]);

  const startRecording = useCallback(async () => {
    setMicError(null);
    setSuccessId(null);
    try {
      if (!recorderRef.current) recorderRef.current = new VoiceClipRecorder();
      if (recorderRef.current.active) return;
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
    }
  }, []);

  // Support Hold V while modal is open (ignored when typing inside an input/textarea)
  useEffect(() => {
    if (!open) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.code !== "KeyV" || e.repeat) return;
      const tag = (e.target as HTMLElement | null)?.tagName;
      if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") return;
      e.preventDefault();
      void startRecording();
    };
    const onKeyUp = (e: KeyboardEvent) => {
      if (e.code !== "KeyV") return;
      const tag = (e.target as HTMLElement | null)?.tagName;
      if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") return;
      e.preventDefault();
      void stopRecording();
    };
    window.addEventListener("keydown", onKeyDown);
    window.addEventListener("keyup", onKeyUp);
    return () => {
      window.removeEventListener("keydown", onKeyDown);
      window.removeEventListener("keyup", onKeyUp);
    };
  }, [open, startRecording, stopRecording]);

  const toggleCategory = (cat: string) => {
    setCategories((prev) => (prev.includes(cat) ? prev.filter((c) => c !== cat) : [...prev, cat]));
  };

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!note.trim() && !clip && categories.length === 0) {
      setSubmitError("Pick a category, type a short note, or record a voice clip first.");
      return;
    }
    setSubmitting(true);
    setSubmitError(null);
    saveAuthor(authorName);
    try {
      const resp = await submitFeedback({
        matchId,
        setNum,
        authorName,
        source: "film-room",
        note: note.trim(),
        eventFeedback: {
          eventId: event?.id ?? null,
          clipTimeSec,
          matchTimeSec,
          categories,
          aiSummary: event
            ? `${event.throwerName} -> ${event.targetName || "?"} [${event.result}]`
            : "Timestamp note",
          note: note.trim(),
        },
        clips: clip ? [{ ...clip, note: note.trim() }] : [],
      });
      setSuccessId(resp.submissionId);
      onSubmitted?.(resp.submissionId);
    } catch (err) {
      setSubmitError(err instanceof Error ? err.message : "Failed to submit feedback");
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <dialog
      ref={dialogRef}
      id="quick-feedback-dialog"
      closedby="any"
      aria-labelledby="quick-feedback-title"
      onClick={(e) => handleDialogBackdropClick(e, onClose)}
      onClose={(e) => {
        e.currentTarget.returnValue = "";
        void stopRecording();
        onClose();
      }}
      className="m-auto w-[min(94vw,540px)] max-h-[90dvh] overflow-y-auto rounded-2xl border border-slate-700 bg-slate-900 p-0 text-slate-100 shadow-2xl"
    >
      <div className="flex items-start justify-between gap-3 border-b border-slate-800 px-5 py-4">
        <div>
          <h1 id="quick-feedback-title" className="text-base font-bold text-white">
            Flag Play / Voice Note
          </h1>
          <p className="text-xs text-slate-400 mt-0.5 font-mono">
            {matchTitle} · Set {String(setNum).padStart(2, "0")} · {formatMmSsPrecise(clipTimeSec)}
          </p>
        </div>
        <form method="dialog">
          <button
            type="submit"
            aria-label="Close feedback dialog"
            className="inline-flex h-8 w-8 items-center justify-center rounded-lg border border-slate-700 bg-slate-800 text-slate-300 hover:bg-slate-700 hover:text-white"
          >
            <X className="h-4 w-4" aria-hidden="true" />
          </button>
        </form>
      </div>

      <form onSubmit={handleSubmit} className="space-y-4 p-5">
        {event && (
          <div className="rounded-xl border border-slate-800 bg-slate-950/70 px-3.5 py-2.5 text-xs">
            <span className="text-slate-400">AI Logged: </span>
            <span className="font-semibold text-white">{event.throwerName}</span>
            <span className="text-slate-500"> → </span>
            <span className="text-slate-200">{event.targetName || "?"}</span>
            <span className="ml-2 inline-flex rounded border border-amber-500/40 bg-amber-500/15 px-1.5 py-0.5 font-semibold text-amber-200">
              {event.result}
            </span>
          </div>
        )}

        <div>
          <label htmlFor="qf-author" className="block text-xs font-medium text-slate-300 mb-1">
            Your Name (optional)
          </label>
          <input
            id="qf-author"
            type="text"
            autoFocus
            value={authorName}
            onChange={(e) => setAuthorName(e.target.value)}
            placeholder="e.g., Gustav, Emmy, Adnan"
            maxLength={60}
            className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-white placeholder:text-slate-500"
          />
        </div>

        <div>
          <div className="text-xs font-medium text-slate-300 mb-1.5">What looks wrong?</div>
          <div className="flex flex-wrap gap-1.5">
            {ISSUE_CATEGORIES.map((cat) => {
              const active = categories.includes(cat);
              return (
                <button
                  key={cat}
                  type="button"
                  onClick={() => toggleCategory(cat)}
                  className={`rounded-full border px-2.5 py-1 text-xs font-medium transition-colors ${
                    active
                      ? "border-amber-400 bg-amber-400/20 text-amber-200"
                      : "border-slate-700 bg-slate-800/70 text-slate-300 hover:border-slate-600"
                  }`}
                >
                  {cat}
                </button>
              );
            })}
          </div>
        </div>

        <div className="space-y-2 rounded-xl border border-slate-800 bg-slate-950/60 p-3.5">
          <div className="flex items-center justify-between gap-2">
            <span className="text-xs font-medium text-slate-200">
              Voice Note (press &amp; hold button or key <kbd className="rounded bg-slate-800 px-1.5 py-0.5 font-mono text-[11px] text-amber-300">V</kbd>)
            </span>
            {recording && (
              <span className="inline-flex items-center gap-1.5 font-mono text-xs text-rose-400">
                <span className="h-2 w-2 rounded-full bg-rose-500 animate-pulse" />
                REC {recSec.toFixed(1)}s
              </span>
            )}
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <button
              type="button"
              onPointerDown={(e) => {
                e.preventDefault();
                void startRecording();
              }}
              onPointerUp={() => void stopRecording()}
              onPointerLeave={() => {
                if (recording) void stopRecording();
              }}
              onPointerCancel={() => {
                if (recording) void stopRecording();
              }}
              className={`inline-flex flex-1 min-w-[180px] items-center justify-center gap-2 rounded-xl px-4 py-3 text-sm font-semibold select-none touch-none transition-colors ${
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
                  {clip ? "Hold to Re-record" : "Hold to Record Voice Note"}
                </>
              )}
            </button>

            {clip && !recording && (
              <button
                type="button"
                onClick={() =>
                  setClip((prev) => {
                    cleanupClip(prev);
                    return null;
                  })
                }
                aria-label="Discard recorded voice clip"
                className="inline-flex items-center gap-1 rounded-lg border border-slate-700 bg-slate-800 px-3 py-3 text-xs text-slate-300 hover:bg-slate-700"
              >
                <RotateCcw className="h-3.5 w-3.5" aria-hidden="true" />
                Clear
              </button>
            )}
          </div>

          {clip?.objectUrl && (
            <div className="pt-1 flex items-center gap-2">
              <audio src={clip.objectUrl} controls className="h-8 w-full" />
              <span className="text-[11px] font-mono text-slate-400 shrink-0">
                {clip.durationSec.toFixed(1)}s
              </span>
            </div>
          )}

          {micError && <p className="text-xs text-rose-300">{micError}</p>}
        </div>

        <div>
          <label htmlFor="qf-note" className="block text-xs font-medium text-slate-300 mb-1">
            Short Note (optional)
          </label>
          <textarea
            id="qf-note"
            rows={3}
            value={note}
            onChange={(e) => setNote(e.target.value)}
            placeholder="e.g., #96 Olsson threw this, and it was a block rather than a hit."
            className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-white placeholder:text-slate-500"
          />
        </div>

        {submitError && (
          <div className="rounded-lg border border-rose-500/40 bg-rose-950/50 px-3 py-2 text-xs text-rose-200">
            {submitError}
          </div>
        )}

        {successId && (
          <div className="flex items-center gap-2 rounded-lg border border-emerald-500/40 bg-emerald-950/50 px-3 py-2 text-xs text-emerald-200">
            <CheckCircle2 className="h-4 w-4 shrink-0 text-emerald-400" aria-hidden="true" />
            <span>
              Saved to team queue (<code className="font-mono">{successId}</code>).
            </span>
          </div>
        )}

        <div className="flex items-center justify-end gap-2 pt-1">
          <button
            type="button"
            onClick={onClose}
            className="rounded-lg border border-slate-700 bg-slate-800 px-3.5 py-2 text-xs font-medium text-slate-200 hover:bg-slate-700"
          >
            {successId ? "Done" : "Cancel"}
          </button>
          {!successId && (
            <button
              type="submit"
              disabled={submitting || recording}
              className="inline-flex items-center gap-1.5 rounded-lg bg-emerald-500 px-4 py-2 text-xs font-bold text-slate-950 hover:bg-emerald-400 disabled:opacity-50"
            >
              <Send className="h-3.5 w-3.5" aria-hidden="true" />
              {submitting ? "Submitting..." : "Submit Feedback"}
            </button>
          )}
        </div>
      </form>
    </dialog>
  );
}
