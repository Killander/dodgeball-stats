export type EventResult = "Hit" | "Block" | "Catch" | "Miss";

export type ReviewStatus = "verified" | "auto-draft" | "film-only";

export interface TeamInfo {
  id: string;
  name: string;
  short: string;
  primaryHex: string;
  accentHex: string;
}

export interface PlayerInfo {
  id: string;
  name: string;
  jersey: string;
  teamId: string;
  divisions?: string[];
}

export interface TournamentInfo {
  id: string;
  name: string;
  location: string;
  dates: string;
}

export interface TeamStatSummary {
  throws: number;
  hits: number;
  blocksMade: number;
  catchesMade: number;
  misses: number;
  hitRate: number;
}

export interface MatchCatalogEntry {
  id: string;
  tournamentId: string;
  title: string;
  division: string;
  date: string;
  venue: string;
  courtName: string;
  reviewStatus: ReviewStatus;
  officialResult?: string;
  officialScore?: string;
  teamAId: string;
  teamBId: string;
  setsCount: number;
  totalThrows: number;
  viterbiMatched?: number;
  viterbiTotal?: number;
  sweNearOcrCoverage?: number;
  swedenBallShare?: number | null;
  teamTotals: Record<string, TeamStatSummary>;
  originalVideoUrl: string;
  videoBaseUrl?: string;
  dataFile: string;
  queueFile?: string;
  validation?: {
    sets: number[];
    set1ThrowF1: number;
    set1HitF1: number;
    set1OutcomeAcc: number;
    set1ThrowerIdAcc: number;
    set5ThrowF1: number;
    set5ThrowerIdAcc: number;
  };
}

export interface Catalog {
  generatedAt: string;
  pipelineVersion: string;
  focusTeamId?: string;
  tournaments: TournamentInfo[];
  teams: TeamInfo[];
  players: PlayerInfo[];
  matches: MatchCatalogEntry[];
}

export interface MomentumPoint {
  clipSec: number;
  matchSec: number;
  teamA: number;
  teamB: number;
  kind: string;
}

export interface LineupPlayer {
  playerId: string;
  name: string;
  jersey: string;
  slot?: string;
}

export interface PlayerSetStint {
  courtTimeSec: number;
  setDurationSec: number;
  survivalPct: number;
  survived: boolean;
  reentries: number;
  stints: [number, number][];
  side: "near" | "far";
}

export interface SetData {
  setNum: number;
  half: number;
  startSec: number;
  rushSec: number;
  endSec: number;
  durationSec: number;
  playDurationSec?: number;
  nearTeamId: string;
  farTeamId: string;
  winnerTeamId?: string | null;
  swedenBallShare?: number | null;
  videoFile: string;
  label?: string;
  notes: string;
  nearLineup: LineupPlayer[];
  farLineup?: LineupPlayer[];
  playerStints?: Record<string, PlayerSetStint>;
  teamStats: Record<string, TeamStatSummary>;
  viterbiHitsCount: number;
  unmatchedViterbiCount: number;
  momentum: MomentumPoint[];
}

export interface ThrowEvent {
  id: string;
  matchId: string;
  setNum: number;
  half: number;
  timeSec: number;
  clipTimeSec: number;
  endClipTimeSec: number;
  teamId: string;
  defTeamId: string;
  isNearThrow: boolean;
  throwerName: string;
  throwerPlayerId: string | null;
  targetName: string;
  targetPlayerId: string | null;
  result: EventResult;
  isBlock: boolean;
  isMultiBallSync?: boolean;
  multiBallGroupSize?: number;
  peakSpeedMps: number;
  startCourtM: [number, number];
  endCourtM: [number, number];
  normStartM: [number, number];
  normEndM: [number, number];
  notes: string;
  humanVerified?: boolean;
}

export interface MatchData {
  id: string;
  tournamentId: string;
  title: string;
  division: string;
  date: string;
  venue: string;
  courtName: string;
  reviewStatus: ReviewStatus;
  officialResult?: string;
  officialScore?: string;
  viterbiMatched?: number;
  viterbiTotal?: number;
  sweNearOcrCoverage?: number;
  swedenBallShare?: number | null;
  queueFile?: string;
  focusTeamId?: string;
  teamAId: string;
  teamBId: string;
  originalVideoUrl: string;
  videoBaseUrl?: string;
  pipelineVersion: string;
  court: {
    lengthM: number;
    widthM: number;
    attackLineOffsetM: number;
  };
  teamTotals: Record<string, TeamStatSummary>;
  sets: SetData[];
  events: ThrowEvent[];
}

export interface AggregatedPlayerRow {
  playerId: string;
  name: string;
  jersey: string;
  teamId: string;
  matchesTracked: number;
  setsTracked: number;
  throws: number;
  hits: number;
  hitRate: number;
  blocksAgainst: number;
  caughtOut: number;
  misses: number;
  avgSpeedMps: number;
  peakSpeedMps: number;
  targetedCount: number;
  hitAgainstCount: number;
  courtTimeSec: number;
  totalSetDurationSec: number;
  avgCourtTimeSec: number;
  survivalPct: number;
  survivedSets: number;
  reentries: number;
}

export interface ReviewRosterEntry {
  jersey: string;
  name: string;
}

export interface LineupSlotPayload {
  slot: string;
  boxNumber: number;
  suggestedName: string;
  suggestedJersey: string;
  confidence: string;
}

export interface ReviewQuickAction {
  id: string;
  label: string;
}

export interface ReviewQueueItem {
  id: string;
  type: "lineup" | "unmatched_hit" | "ambiguous_id" | "far_crossover" | "borderline_outcome" | string;
  category: string;
  priority: "high" | "medium" | "low" | string;
  setNum: number;
  half: number;
  side?: "near" | "far";
  team?: string;
  timeSec: number;
  clipStartSec: number;
  clipEndSec: number;
  eventId?: string | null;
  title: string;
  question: string;
  imageDataUrl?: string;
  slots?: LineupSlotPayload[];
  preFilled?: boolean;
  aiGuess?: {
    team?: string;
    victimTeam?: string;
    thrower?: string;
    throwerSlot?: string;
    target?: string;
    targetSlot?: string;
    state?: string;
    result?: string;
    candidates?: string[];
  };
  quickActions?: ReviewQuickAction[];
}

export interface ReviewQueuePayload {
  schema: string;
  version: number;
  matchId: string;
  matchTitle: string;
  focusTeam: string;
  videoHint: string;
  generatedAt: string;
  roster: ReviewRosterEntry[];
  opponentRoster?: ReviewRosterEntry[];
  summary: {
    totalItems: number;
    lineupsNeedingInput: number;
    lineupsPreFilled: number;
    unmatchedHits: number;
    ambiguousIds: number;
    farCrossovers: number;
    borderlineOutcomes: number;
  };
  items: ReviewQueueItem[];
}

export interface VoiceClipDraft {
  id: string;
  setNum: number;
  clipTimeSec: number;
  matchTimeSec: number;
  durationSec: number;
  mmss: string;
  note: string;
  queueItemId?: string | null;
  eventId?: string | null;
  blob?: Blob;
  objectUrl?: string;
  mimeType?: string;
  ext?: string;
  kind: "voice" | "marker";
  uploaded?: boolean;
}

export interface SubmissionSummary {
  id: string;
  savedAt: string;
  matchId: string;
  setNum: number | null;
  authorName: string;
  source: string;
  clipCount: number;
  lineupCount: number;
  responseCount: number;
  notePreview: string;
}

export interface AnnotationCountBucket {
  total: number;
  clips: number;
  markers: number;
  lineups: number;
  responses: number;
  flags: number;
}

export interface MatchAnnotationCounts extends AnnotationCountBucket {
  submissions: number;
  bySet: Record<string, AnnotationCountBucket>;
}

export interface AnnotationCountsResponse {
  ok: boolean;
  generatedAt: string;
  byMatch: Record<string, MatchAnnotationCounts>;
}
