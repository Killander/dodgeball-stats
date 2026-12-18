export type EventResult = "Hit" | "Block" | "Catch" | "Miss";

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
  teamAId: string;
  teamBId: string;
  setsCount: number;
  totalThrows: number;
  teamTotals: Record<string, TeamStatSummary>;
  originalVideoUrl: string;
  dataFile: string;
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
  videoFile: string;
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
  focusTeamId?: string;
  teamAId: string;
  teamBId: string;
  originalVideoUrl: string;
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
