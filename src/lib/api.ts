import type {
  AnnotationCountsResponse,
  MatchAnnotationCounts,
  SubmissionSummary,
  VoiceClipDraft,
} from "../types";

export interface SubmitPayloadInput {
  sessionId?: string | null;
  matchId: string;
  setNum: number | null;
  authorName: string;
  source: "film-room" | "annotate";
  note?: string;
  eventFeedback?: {
    eventId?: string | null;
    clipTimeSec?: number;
    matchTimeSec?: number;
    categories?: string[];
    aiSummary?: string;
    note?: string;
  } | null;
  lineupSelections?: Record<string, Record<string, string>>;
  queueResponses?: Record<string, { status: string; action?: string; note?: string; updatedAt: string }>;
  clipNoteUpdates?: Record<string, string>;
  clips?: VoiceClipDraft[];
}

export interface SubmitResponse {
  ok: boolean;
  submissionId: string;
  matchId: string;
  clipCount: number;
  totalClipCount?: number;
  savedAt: string;
}

const AUTHOR_KEY = "od_feedback_author";

export function loadSavedAuthor(): string {
  try {
    return localStorage.getItem(AUTHOR_KEY) || "";
  } catch {
    return "";
  }
}

export function saveAuthor(name: string): void {
  try {
    localStorage.setItem(AUTHOR_KEY, name.trim().slice(0, 60));
  } catch {
    // ignore storage failures
  }
}

export async function submitFeedback(input: SubmitPayloadInput): Promise<SubmitResponse> {
  const voiceClips = (input.clips || []).filter((c) => c.kind === "voice" && c.blob);
  const markers = (input.clips || [])
    .filter((c) => c.kind === "marker")
    .map((m) => ({
      clientClipId: m.id,
      setNum: m.setNum,
      clipTimeSec: m.clipTimeSec,
      matchTimeSec: m.matchTimeSec,
      mmss: m.mmss,
      note: m.note,
      queueItemId: m.queueItemId || null,
      eventId: m.eventId || null,
    }));

  const clipsMeta = voiceClips.map((c) => ({
    clientClipId: c.id,
    setNum: c.setNum,
    clipTimeSec: c.clipTimeSec,
    matchTimeSec: c.matchTimeSec,
    durationSec: c.durationSec,
    note: c.note,
    queueItemId: c.queueItemId || null,
    eventId: c.eventId || null,
  }));

  const payload = {
    sessionId: input.sessionId || null,
    matchId: input.matchId,
    setNum: input.setNum,
    authorName: input.authorName.trim() || "Anonymous",
    source: input.source,
    note: input.note,
    eventFeedback: input.eventFeedback || null,
    lineupSelections: input.lineupSelections || {},
    queueResponses: input.queueResponses || {},
    clipNoteUpdates: input.clipNoteUpdates || {},
    markers,
    clipsMeta,
  };

  const form = new FormData();
  form.append("payload", JSON.stringify(payload));
  voiceClips.forEach((c, idx) => {
    const ext = c.ext || "webm";
    form.append("clips", c.blob!, `clip_${String(idx + 1).padStart(3, "0")}.${ext}`);
  });

  const res = await fetch("/api/submissions", {
    method: "POST",
    body: form,
  });
  const body = (await res.json().catch(() => ({}))) as Partial<SubmitResponse> & { error?: string };
  if (!res.ok || !body.ok) {
    throw new Error(body.error || `Submission failed (HTTP ${res.status})`);
  }
  return body as SubmitResponse;
}

export async function fetchSubmissions(matchId?: string, limit = 20): Promise<SubmissionSummary[]> {
  const qs = new URLSearchParams();
  if (matchId) qs.set("matchId", matchId);
  qs.set("limit", String(limit));
  const res = await fetch(`/api/submissions?${qs.toString()}`);
  if (!res.ok) throw new Error(`Failed to fetch submissions (${res.status})`);
  const data = (await res.json()) as { submissions?: SubmissionSummary[] };
  return data.submissions || [];
}

export async function fetchAnnotationCounts(): Promise<Record<string, MatchAnnotationCounts>> {
  const res = await fetch("/api/annotation-counts");
  if (!res.ok) throw new Error(`Failed to fetch annotation counts (${res.status})`);
  const data = (await res.json()) as Partial<AnnotationCountsResponse>;
  return data.byMatch || {};
}
