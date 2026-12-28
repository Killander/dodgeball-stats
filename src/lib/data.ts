import type {
  AggregatedPlayerRow,
  Catalog,
  EventResult,
  MatchData,
  PlayerInfo,
  TeamInfo,
  ThrowEvent,
} from "../types";

let catalogCache: Catalog | null = null;
const matchCache = new Map<string, MatchData>();

export async function loadCatalog(): Promise<Catalog> {
  if (catalogCache) return catalogCache;
  const res = await fetch("/data/catalog.json");
  if (!res.ok) throw new Error(`Failed to load catalog (${res.status})`);
  catalogCache = (await res.json()) as Catalog;
  return catalogCache;
}

export async function loadMatch(matchId: string, dataFile?: string): Promise<MatchData> {
  const existing = matchCache.get(matchId);
  if (existing) return existing;
  const url = dataFile || `/data/matches/${matchId}.json`;
  const res = await fetch(url);
  if (!res.ok) throw new Error(`Failed to load match ${matchId} (${res.status})`);
  const data = (await res.json()) as MatchData;
  matchCache.set(matchId, data);
  return data;
}

export function getStatsMatches(catalog: Catalog) {
  return catalog.matches.filter((m) => m.reviewStatus !== "film-only");
}

export async function loadAllMatches(catalog: Catalog): Promise<MatchData[]> {
  return Promise.all(getStatsMatches(catalog).map((m) => loadMatch(m.id, m.dataFile)));
}

export function getVideoUrl(
  matchId: string,
  videoFile: string,
  overrideBaseUrl?: string,
): string {
  const base = (overrideBaseUrl || import.meta.env.VITE_VIDEO_BASE_URL || "")
    .trim()
    .replace(/\/+$/, "");
  if (base) return `${base}/${matchId}/${videoFile}`;
  return `/videos/${matchId}/${videoFile}`;
}

export function formatMmSs(sec: number): string {
  const s = Math.max(0, sec);
  const m = Math.floor(s / 60);
  const r = Math.floor(s % 60);
  return `${String(m).padStart(2, "0")}:${String(r).padStart(2, "0")}`;
}

export function formatMmSsPrecise(sec: number): string {
  const s = Math.max(0, sec);
  const m = Math.floor(s / 60);
  const r = s % 60;
  return `${String(m).padStart(2, "0")}:${r < 10 ? "0" : ""}${r.toFixed(1)}`;
}

export function formatPct(val: number): string {
  return `${(val * 100).toFixed(1)}%`;
}

export function formatDurationMmSs(sec: number): string {
  const s = Math.max(0, Math.round(sec));
  const m = Math.floor(s / 60);
  const r = s % 60;
  return `${String(m).padStart(2, "0")}:${String(r).padStart(2, "0")}`;
}

export const RESULT_META: Record<
  EventResult,
  { badge: string; dot: string; stroke: string; label: string }
> = {
  Hit: {
    badge: "bg-emerald-500/15 text-emerald-300 border-emerald-500/40",
    dot: "#34d399",
    stroke: "#10b981",
    label: "Hit",
  },
  Catch: {
    badge: "bg-cyan-500/15 text-cyan-300 border-cyan-500/40",
    dot: "#22d3ee",
    stroke: "#06b6d4",
    label: "Catch",
  },
  Block: {
    badge: "bg-amber-500/15 text-amber-300 border-amber-500/40",
    dot: "#fbbf24",
    stroke: "#f59e0b",
    label: "Block",
  },
  Miss: {
    badge: "bg-slate-700/40 text-slate-300 border-slate-600/50",
    dot: "#94a3b8",
    stroke: "#64748b",
    label: "Miss",
  },
};

export function getTeamMap(catalog: Catalog): Map<string, TeamInfo> {
  return new Map(catalog.teams.map((t) => [t.id, t]));
}

export function getPlayerMap(catalog: Catalog): Map<string, PlayerInfo> {
  return new Map(catalog.players.map((p) => [p.id, p]));
}

/** Aggregate per-player near-court statistics across any subset of matches/sets/events. */
export function aggregatePlayers(
  players: PlayerInfo[],
  matches: MatchData[],
  filteredEvents: ThrowEvent[],
  filterMatchId: string,
  filterSetNum: number | null,
  filterHalf: number | null,
  filterTeamId: string,
): AggregatedPlayerRow[] {
  const rows = new Map<string, AggregatedPlayerRow>();
  const matchSets = new Map<string, Set<string>>();
  const trackedSetKeys = new Map<string, Set<string>>();
  const speedSums = new Map<string, { sum: number; count: number }>();

  for (const p of players) {
    if (filterTeamId !== "all" && p.teamId !== filterTeamId) continue;
    rows.set(p.id, {
      playerId: p.id,
      name: p.name,
      jersey: p.jersey,
      teamId: p.teamId,
      matchesTracked: 0,
      setsTracked: 0,
      throws: 0,
      hits: 0,
      hitRate: 0,
      blocksAgainst: 0,
      caughtOut: 0,
      misses: 0,
      avgSpeedMps: 0,
      peakSpeedMps: 0,
      targetedCount: 0,
      hitAgainstCount: 0,
      courtTimeSec: 0,
      totalSetDurationSec: 0,
      avgCourtTimeSec: 0,
      survivalPct: 0,
      survivedSets: 0,
      reentries: 0,
    });
    matchSets.set(p.id, new Set());
    trackedSetKeys.set(p.id, new Set());
    speedSums.set(p.id, { sum: 0, count: 0 });
  }

  for (const m of matches) {
    if (filterMatchId !== "all" && m.id !== filterMatchId) continue;
    for (const s of m.sets) {
      if (filterSetNum !== null && s.setNum !== filterSetNum) continue;
      if (filterHalf !== null && s.half !== filterHalf) continue;
      const lineups = [...s.nearLineup, ...(s.farLineup ?? [])];
      for (const lp of lineups) {
        if (!rows.has(lp.playerId)) continue;
        matchSets.get(lp.playerId)!.add(m.id);
        trackedSetKeys.get(lp.playerId)!.add(`${m.id}#${s.setNum}`);
      }
      if (s.playerStints) {
        for (const [pid, st] of Object.entries(s.playerStints)) {
          const r = rows.get(pid);
          if (!r) continue;
          r.courtTimeSec += st.courtTimeSec;
          r.totalSetDurationSec += st.setDurationSec;
          if (st.survived) r.survivedSets += 1;
          r.reentries += st.reentries;
        }
      }
    }
  }

  for (const ev of filteredEvents) {
    if (ev.throwerPlayerId && rows.has(ev.throwerPlayerId)) {
      const r = rows.get(ev.throwerPlayerId)!;
      r.throws += 1;
      if (ev.result === "Hit") r.hits += 1;
      else if (ev.result === "Block") r.blocksAgainst += 1;
      else if (ev.result === "Catch") r.caughtOut += 1;
      else r.misses += 1;

      // Filter outlier perspective spikes > 52 m/s from speed averages
      if (ev.peakSpeedMps > 5 && ev.peakSpeedMps <= 52) {
        const sp = speedSums.get(ev.throwerPlayerId)!;
        sp.sum += ev.peakSpeedMps;
        sp.count += 1;
        if (ev.peakSpeedMps > r.peakSpeedMps) r.peakSpeedMps = ev.peakSpeedMps;
      }
    }
    if (ev.targetPlayerId && rows.has(ev.targetPlayerId)) {
      const t = rows.get(ev.targetPlayerId)!;
      t.targetedCount += 1;
      if (ev.result === "Hit") t.hitAgainstCount += 1;
    }
  }

  const result: AggregatedPlayerRow[] = [];
  for (const r of rows.values()) {
    r.matchesTracked = matchSets.get(r.playerId)?.size || 0;
    r.setsTracked = trackedSetKeys.get(r.playerId)?.size || 0;
    if (r.setsTracked === 0 && r.throws === 0 && r.targetedCount === 0) continue;
    r.hitRate = r.throws > 0 ? r.hits / r.throws : 0;
    r.courtTimeSec = Math.round(r.courtTimeSec * 10) / 10;
    r.totalSetDurationSec = Math.round(r.totalSetDurationSec * 10) / 10;
    r.avgCourtTimeSec = r.setsTracked > 0 ? Math.round((r.courtTimeSec / r.setsTracked) * 10) / 10 : 0;
    r.survivalPct = r.totalSetDurationSec > 0 ? r.courtTimeSec / r.totalSetDurationSec : 0;
    const sp = speedSums.get(r.playerId)!;
    r.avgSpeedMps = sp.count > 0 ? Math.round((sp.sum / sp.count) * 10) / 10 : 0;
    result.push(r);
  }
  return result.sort((a, b) => b.hits - a.hits || b.throws - a.throws || a.name.localeCompare(b.name));
}

export interface TeamAggregate {
  teamId: string;
  throws: number;
  hits: number;
  hitRate: number;
  blocksMade: number;
  catchesMade: number;
  misses: number;
  avgSpeedMps: number;
  peakSpeedMps: number;
}

export function aggregateTeams(teamIds: string[], events: ThrowEvent[]): Record<string, TeamAggregate> {
  const out: Record<string, TeamAggregate> = {};
  const speeds: Record<string, { sum: number; count: number }> = {};
  for (const tid of teamIds) {
    out[tid] = {
      teamId: tid,
      throws: 0,
      hits: 0,
      hitRate: 0,
      blocksMade: 0,
      catchesMade: 0,
      misses: 0,
      avgSpeedMps: 0,
      peakSpeedMps: 0,
    };
    speeds[tid] = { sum: 0, count: 0 };
  }
  for (const ev of events) {
    const att = out[ev.teamId];
    const def = out[ev.defTeamId];
    if (att) {
      att.throws += 1;
      if (ev.result === "Hit") att.hits += 1;
      else if (ev.result === "Miss") att.misses += 1;
      if (ev.peakSpeedMps > 5 && ev.peakSpeedMps <= 52) {
        speeds[ev.teamId].sum += ev.peakSpeedMps;
        speeds[ev.teamId].count += 1;
        if (ev.peakSpeedMps > att.peakSpeedMps) att.peakSpeedMps = ev.peakSpeedMps;
      }
    }
    if (def) {
      if (ev.result === "Block") def.blocksMade += 1;
      else if (ev.result === "Catch") {
        def.catchesMade += 1;
        if (ev.isBlock) def.blocksMade += 1;
      }
    }
  }
  for (const tid of teamIds) {
    const row = out[tid];
    row.hitRate = row.throws > 0 ? row.hits / row.throws : 0;
    const sp = speeds[tid];
    row.avgSpeedMps = sp.count > 0 ? Math.round((sp.sum / sp.count) * 10) / 10 : 0;
  }
  return out;
}
