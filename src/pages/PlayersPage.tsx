import { useEffect, useMemo, useState } from "react";
import { Link, useNavigate, useParams } from "react-router-dom";
import { ArrowLeft, Film, Play, Search } from "lucide-react";
import type { Catalog, MatchData, ThrowEvent } from "../types";
import {
  aggregatePlayers,
  formatMmSs,
  formatPct,
  getTeamMap,
  loadAllMatches,
  loadCatalog,
  RESULT_META,
} from "../lib/data";
import { SortableTable, type ColumnDef } from "../components/SortableTable";
import { CourtShotMap } from "../components/CourtShotMap";

interface MatchSplitRow {
  matchId: string;
  title: string;
  date: string;
  division: string;
  setsTracked: number;
  throws: number;
  hits: number;
  hitRate: number;
  blocksAgainst: number;
  caughtOut: number;
  peakSpeedMps: number;
}

interface SetSplitRow {
  matchId: string;
  matchTitle: string;
  setNum: number;
  half: number;
  throws: number;
  hits: number;
  hitRate: number;
  blocksAgainst: number;
  caughtOut: number;
  targeted: number;
  hitAgainst: number;
}

export function PlayersPage() {
  const { playerId } = useParams<{ playerId?: string }>();
  const navigate = useNavigate();

  const [catalog, setCatalog] = useState<Catalog | null>(null);
  const [matches, setMatches] = useState<MatchData[]>([]);
  const [error, setError] = useState<string | null>(null);
  const [teamTab, setTeamTab] = useState<string>("all");
  const [search, setSearch] = useState<string>("");
  const [eventMode, setEventMode] = useState<"thrown" | "targeted">("thrown");

  useEffect(() => {
    loadCatalog()
      .then(async (cat) => {
        setCatalog(cat);
        const ms = await loadAllMatches(cat);
        setMatches(ms);
      })
      .catch((e) => setError(String(e)));
  }, []);

  const allEvents = useMemo(() => matches.flatMap((m) => m.events), [matches]);

  const allPlayerStats = useMemo(() => {
    if (!catalog) return [];
    return aggregatePlayers(catalog.players, matches, allEvents, "all", null, null, "all");
  }, [catalog, matches, allEvents]);

  if (error) {
    return <div className="p-6 rounded-xl border border-red-800 bg-red-950/40 text-red-200">{error}</div>;
  }
  if (!catalog || matches.length === 0) {
    return <div className="py-16 text-center text-slate-400">Loading player profiles...</div>;
  }

  const teamMap = getTeamMap(catalog);

  // --- DIRECTORY VIEW (/players) ---
  if (!playerId) {
    const q = search.trim().toLowerCase();
    const visible = allPlayerStats.filter((p) => {
      if (teamTab !== "all" && p.teamId !== teamTab) return false;
      if (q && !`${p.name} ${p.jersey}`.toLowerCase().includes(q)) return false;
      return true;
    });

    return (
      <div className="space-y-6">
        <div className="flex flex-wrap items-end justify-between gap-4">
          <div>
            <h1 className="text-2xl font-bold text-white">Players</h1>
            <p className="text-sm text-slate-400 mt-0.5">
              Select any player to view overall career totals, per-match splits, per-set logs, shot
              map, and video clips.
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-2">
            <div className="inline-flex rounded-lg border border-slate-800 bg-slate-900 p-1 text-xs">
              <button
                type="button"
                onClick={() => setTeamTab("all")}
                className={`px-3 py-1 rounded-md font-medium ${
                  teamTab === "all" ? "bg-amber-400 text-slate-950" : "text-slate-300 hover:text-white"
                }`}
              >
                All ({allPlayerStats.length})
              </button>
              {catalog.teams.map((t) => (
                <button
                  key={t.id}
                  type="button"
                  onClick={() => setTeamTab(t.id)}
                  className={`px-3 py-1 rounded-md font-medium ${
                    teamTab === t.id ? "bg-amber-400 text-slate-950" : "text-slate-300 hover:text-white"
                  }`}
                >
                  {t.name}
                </button>
              ))}
            </div>
            <div className="relative text-xs">
              <Search
                className="h-3.5 w-3.5 text-slate-500 absolute left-2.5 top-1/2 -translate-y-1/2"
                aria-hidden="true"
              />
              <input
                type="search"
                value={search}
                onChange={(e) => setSearch(e.target.value)}
                placeholder="Search player..."
                className="rounded-lg border border-slate-700 bg-slate-950 pl-8 pr-3 py-1.5 text-slate-100 placeholder:text-slate-500"
              />
            </div>
          </div>
        </div>

        <div className="grid sm:grid-cols-2 lg:grid-cols-3 gap-4">
          {visible.map((p) => {
            const tm = teamMap.get(p.teamId)!;
            return (
              <Link
                key={p.playerId}
                to={`/players/${p.playerId}`}
                className="group rounded-xl border border-slate-800 bg-slate-900/60 p-4 hover:border-amber-400/50 hover:bg-slate-900 transition-colors space-y-3"
              >
                <div className="flex items-center justify-between">
                  <div className="flex items-center gap-3">
                    <span
                      className="inline-flex h-10 w-10 items-center justify-center rounded-xl font-mono text-sm font-extrabold text-slate-950"
                      style={{ backgroundColor: tm.primaryHex }}
                    >
                      #{p.jersey || "?"}
                    </span>
                    <div>
                      <div className="font-bold text-white group-hover:text-amber-300 transition-colors">
                        {p.name}
                      </div>
                      <div className="text-xs text-slate-400">
                        {tm.name} · {p.matchesTracked} {p.matchesTracked === 1 ? "match" : "matches"}{" "}
                        · {p.setsTracked} near {p.setsTracked === 1 ? "set" : "sets"}
                      </div>
                    </div>
                  </div>
                </div>

                <div className="grid grid-cols-4 gap-2 text-center text-xs">
                  <div className="rounded-lg bg-slate-950 p-2">
                    <div className="text-[10px] text-slate-400">Throws</div>
                    <div className="font-mono font-bold text-white">{p.throws}</div>
                  </div>
                  <div className="rounded-lg bg-slate-950 p-2">
                    <div className="text-[10px] text-slate-400">Hits</div>
                    <div className="font-mono font-bold text-emerald-400">{p.hits}</div>
                  </div>
                  <div className="rounded-lg bg-slate-950 p-2">
                    <div className="text-[10px] text-slate-400">Hit %</div>
                    <div className="font-mono font-bold text-amber-300">{formatPct(p.hitRate)}</div>
                  </div>
                  <div className="rounded-lg bg-slate-950 p-2">
                    <div className="text-[10px] text-slate-400">Peak</div>
                    <div className="font-mono font-bold text-slate-200">
                      {p.peakSpeedMps > 0 ? `${p.peakSpeedMps.toFixed(0)}` : "—"}
                    </div>
                  </div>
                </div>
              </Link>
            );
          })}
        </div>
      </div>
    );
  }

  // --- PLAYER PROFILE VIEW (/players/:playerId) ---
  const player = catalog.players.find((p) => p.id === playerId);
  const career = allPlayerStats.find((p) => p.playerId === playerId);
  if (!player || !career) {
    return (
      <div className="space-y-4">
        <Link to="/players" className="inline-flex items-center gap-1.5 text-sm text-amber-300">
          <ArrowLeft className="h-4 w-4" aria-hidden="true" /> Back to Players
        </Link>
        <div className="p-6 rounded-xl border border-slate-800 bg-slate-900 text-slate-300">
          Player not found.
        </div>
      </div>
    );
  }

  const team = teamMap.get(player.teamId)!;
  const thrownEvents = allEvents.filter((e) => e.throwerPlayerId === player.id);
  const targetedEvents = allEvents.filter((e) => e.targetPlayerId === player.id);
  const activeLog = eventMode === "thrown" ? thrownEvents : targetedEvents;

  // Per-match splits (scales automatically to N matches!)
  const matchSplits: MatchSplitRow[] = matches
    .map((m) => {
      const mSets = m.sets.filter((s) => s.nearLineup.some((lp) => lp.playerId === player.id));
      const mThrows = m.events.filter((e) => e.throwerPlayerId === player.id);
      if (mSets.length === 0 && mThrows.length === 0) return null;
      const hits = mThrows.filter((e) => e.result === "Hit").length;
      const blocksAgainst = mThrows.filter((e) => e.result === "Block").length;
      const caughtOut = mThrows.filter((e) => e.result === "Catch").length;
      const validSpeeds = mThrows
        .map((e) => e.peakSpeedMps)
        .filter((v) => v > 5 && v <= 52);
      return {
        matchId: m.id,
        title: m.title,
        date: m.date,
        division: m.division,
        setsTracked: mSets.length,
        throws: mThrows.length,
        hits,
        hitRate: mThrows.length > 0 ? hits / mThrows.length : 0,
        blocksAgainst,
        caughtOut,
        peakSpeedMps: validSpeeds.length ? Math.max(...validSpeeds) : 0,
      };
    })
    .filter((x): x is MatchSplitRow => x !== null);

  // Per-set splits across all matches
  const setSplits: SetSplitRow[] = [];
  for (const m of matches) {
    for (const s of m.sets) {
      const inLineup = s.nearLineup.some((lp) => lp.playerId === player.id);
      const sThrows = m.events.filter((e) => e.setNum === s.setNum && e.throwerPlayerId === player.id);
      const sTargets = m.events.filter((e) => e.setNum === s.setNum && e.targetPlayerId === player.id);
      if (!inLineup && sThrows.length === 0 && sTargets.length === 0) continue;
      const hits = sThrows.filter((e) => e.result === "Hit").length;
      setSplits.push({
        matchId: m.id,
        matchTitle: m.title,
        setNum: s.setNum,
        half: s.half,
        throws: sThrows.length,
        hits,
        hitRate: sThrows.length > 0 ? hits / sThrows.length : 0,
        blocksAgainst: sThrows.filter((e) => e.result === "Block").length,
        caughtOut: sThrows.filter((e) => e.result === "Catch").length,
        targeted: sTargets.length,
        hitAgainst: sTargets.filter((e) => e.result === "Hit").length,
      });
    }
  }

  const firstTrackedSet = setSplits[0];

  const matchCols: ColumnDef<MatchSplitRow>[] = [
    {
      key: "match",
      label: "Match",
      sortable: true,
      type: "string",
      isRowHeader: true,
      sortValue: (r) => r.title,
      render: (r) => (
        <div>
          <div className="font-semibold text-white">{r.title}</div>
          <div className="text-xs font-mono text-slate-400">
            {r.date} · {r.division}
          </div>
        </div>
      ),
    },
    {
      key: "sets",
      label: "Near Sets",
      align: "right",
      sortable: true,
      type: "number",
      sortValue: (r) => r.setsTracked,
      render: (r) => <span className="font-mono text-slate-300">{r.setsTracked}</span>,
    },
    {
      key: "throws",
      label: "Throws",
      align: "right",
      sortable: true,
      type: "number",
      sortValue: (r) => r.throws,
      render: (r) => <span className="font-mono font-semibold text-white">{r.throws}</span>,
    },
    {
      key: "hits",
      label: "Hits",
      align: "right",
      sortable: true,
      type: "number",
      sortValue: (r) => r.hits,
      render: (r) => <span className="font-mono font-bold text-emerald-400">{r.hits}</span>,
    },
    {
      key: "hitRate",
      label: "Hit %",
      align: "right",
      sortable: true,
      type: "number",
      sortValue: (r) => r.hitRate,
      render: (r) => <span className="font-mono text-amber-300">{formatPct(r.hitRate)}</span>,
    },
    {
      key: "blk",
      label: "Blocked",
      align: "right",
      sortable: true,
      type: "number",
      sortValue: (r) => r.blocksAgainst,
      render: (r) => <span className="font-mono text-slate-300">{r.blocksAgainst}</span>,
    },
    {
      key: "cat",
      label: "Caught Out",
      align: "right",
      sortable: true,
      type: "number",
      sortValue: (r) => r.caughtOut,
      render: (r) => <span className="font-mono text-cyan-300">{r.caughtOut}</span>,
    },
    {
      key: "peak",
      label: "Peak m/s",
      align: "right",
      sortable: true,
      type: "number",
      sortValue: (r) => r.peakSpeedMps,
      render: (r) => (
        <span className="font-mono text-slate-200">
          {r.peakSpeedMps > 0 ? r.peakSpeedMps.toFixed(1) : "—"}
        </span>
      ),
    },
  ];

  const setCols: ColumnDef<SetSplitRow>[] = [
    {
      key: "set",
      label: "Set",
      sortable: true,
      type: "number",
      isRowHeader: true,
      sortValue: (r) => r.setNum,
      render: (r) => (
        <span className="font-mono text-white">
          Set {String(r.setNum).padStart(2, "0")}{" "}
          <span className="text-xs text-slate-400">· {r.matchTitle}</span>
        </span>
      ),
    },
    {
      key: "throws",
      label: "Throws",
      align: "right",
      sortable: true,
      type: "number",
      sortValue: (r) => r.throws,
      render: (r) => <span className="font-mono text-white">{r.throws}</span>,
    },
    {
      key: "hits",
      label: "Hits",
      align: "right",
      sortable: true,
      type: "number",
      sortValue: (r) => r.hits,
      render: (r) => <span className="font-mono font-bold text-emerald-400">{r.hits}</span>,
    },
    {
      key: "hitRate",
      label: "Hit %",
      align: "right",
      sortable: true,
      type: "number",
      sortValue: (r) => r.hitRate,
      render: (r) => <span className="font-mono text-amber-300">{formatPct(r.hitRate)}</span>,
    },
    {
      key: "targeted",
      label: "Targeted",
      align: "right",
      sortable: true,
      type: "number",
      sortValue: (r) => r.targeted,
      render: (r) => <span className="font-mono text-slate-300">{r.targeted}</span>,
    },
    {
      key: "hitAgainst",
      label: "Eliminated",
      align: "right",
      sortable: true,
      type: "number",
      sortValue: (r) => r.hitAgainst,
      render: (r) => <span className="font-mono text-rose-300">{r.hitAgainst}</span>,
    },
    {
      key: "watch",
      label: "Film",
      align: "right",
      render: (r) => (
        <Link
          to={`/film?match=${r.matchId}&set=${r.setNum}&player=${player.id}`}
          onClick={(e) => e.stopPropagation()}
          className="inline-flex items-center gap-1 text-xs font-semibold text-amber-300 hover:text-amber-200"
        >
          <Film className="h-3.5 w-3.5" aria-hidden="true" /> Watch
        </Link>
      ),
    },
  ];

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <Link
          to="/players"
          className="inline-flex items-center gap-1.5 text-xs font-medium text-slate-400 hover:text-amber-300"
        >
          <ArrowLeft className="h-3.5 w-3.5" aria-hidden="true" /> All Players
        </Link>

        {/* Quick Player Switcher */}
        <select
          aria-label="Switch player profile"
          value={player.id}
          onChange={(e) => navigate(`/players/${e.target.value}`)}
          className="rounded-lg border border-slate-700 bg-slate-900 px-3 py-1.5 text-xs text-slate-100"
        >
          {catalog.players.map((p) => (
            <option key={p.id} value={p.id}>
              {teamMap.get(p.teamId)?.short} #{p.jersey || "?"} {p.name}
            </option>
          ))}
        </select>
      </div>

      {/* Player Hero Header */}
      <section className="rounded-2xl border border-slate-800 bg-gradient-to-br from-slate-900 to-slate-950 p-5 sm:p-6 flex flex-wrap items-center justify-between gap-4">
        <div className="flex items-center gap-4">
          <div
            className="h-14 w-14 rounded-2xl flex items-center justify-center font-mono text-xl font-extrabold text-slate-950 shadow-lg"
            style={{ backgroundColor: team.primaryHex }}
          >
            #{player.jersey || "?"}
          </div>
          <div>
            <div className="text-xs font-mono text-amber-300 uppercase tracking-wider">
              {team.name} · {career.matchesTracked}{" "}
              {career.matchesTracked === 1 ? "Match" : "Matches"} · {career.setsTracked} Near-Court{" "}
              {career.setsTracked === 1 ? "Set" : "Sets"}
            </div>
            <h1 className="text-2xl sm:text-3xl font-extrabold text-white">{player.name}</h1>
          </div>
        </div>

        {firstTrackedSet && (
          <Link
            to={`/film?match=${firstTrackedSet.matchId}&set=${firstTrackedSet.setNum}&player=${player.id}`}
            className="inline-flex items-center gap-2 rounded-lg bg-amber-400 px-4 py-2 text-sm font-semibold text-slate-950 hover:bg-amber-300 transition-colors"
          >
            <Film className="h-4 w-4" aria-hidden="true" />
            Watch {player.name}&apos;s Film
          </Link>
        )}
      </section>

      {/* Overall Career KPIs */}
      <section className="grid grid-cols-2 sm:grid-cols-4 lg:grid-cols-7 gap-3">
        {[
          { k: "Throws", v: career.throws, cls: "text-white" },
          { k: "Hits", v: career.hits, cls: "text-emerald-400" },
          { k: "Hit Rate", v: formatPct(career.hitRate), cls: "text-amber-300" },
          { k: "Avg Speed", v: career.avgSpeedMps ? `${career.avgSpeedMps} m/s` : "—", cls: "text-slate-100" },
          { k: "Peak Speed", v: career.peakSpeedMps ? `${career.peakSpeedMps} m/s` : "—", cls: "text-amber-200" },
          { k: "Blocked Ag.", v: career.blocksAgainst, cls: "text-slate-200" },
          { k: "Caught Out", v: career.caughtOut, cls: "text-cyan-300" },
        ].map((c) => (
          <div key={c.k} className="rounded-xl border border-slate-800 bg-slate-900/60 p-3.5">
            <div className="text-[11px] text-slate-400">{c.k}</div>
            <div className={`mt-1 text-xl font-bold font-mono ${c.cls}`}>{c.v}</div>
          </div>
        ))}
      </section>

      {/* Per-Match Breakdown */}
      <section className="space-y-3">
        <h2 className="text-lg font-bold text-white">Overall & Per-Match Breakdown</h2>
        <SortableTable
          caption={`${player.name} statistics per match`}
          rows={matchSplits}
          rowKey={(r) => r.matchId}
          columns={matchCols}
          defaultSortKey="throws"
        />
      </section>

      {/* Player's Personal 2D Shot Map */}
      {thrownEvents.length > 0 && (
        <CourtShotMap
          events={thrownEvents}
          title={`${player.name} — 2D Throw & Impact Map (${thrownEvents.length} throws)`}
          onSelectEvent={(ev) =>
            navigate(
              `/film?match=${ev.matchId}&set=${ev.setNum}&t=${Math.max(0, ev.clipTimeSec - 2).toFixed(1)}&player=${player.id}`,
            )
          }
        />
      )}

      {/* Per-Set Splits */}
      <section className="space-y-3">
        <h2 className="text-lg font-bold text-white">Per-Set Breakdown ({setSplits.length} sets)</h2>
        <SortableTable
          caption={`${player.name} statistics per set`}
          rows={setSplits}
          rowKey={(r) => `${r.matchId}-${r.setNum}`}
          columns={setCols}
          defaultSortKey="set"
          defaultSortDir="ascending"
          onRowClick={(r) =>
            navigate(`/film?match=${r.matchId}&set=${r.setNum}&player=${player.id}`)
          }
        />
      </section>

      {/* Clickable Play-by-Play Event Log */}
      <section className="rounded-2xl border border-slate-800 bg-slate-900/60 overflow-hidden">
        <div className="p-4 border-b border-slate-800 flex flex-wrap items-center justify-between gap-3">
          <h2 className="font-bold text-white">
            Video Play Log ({activeLog.length} plays)
          </h2>
          <div className="inline-flex rounded-lg border border-slate-700 bg-slate-950 p-0.5 text-xs">
            <button
              type="button"
              onClick={() => setEventMode("thrown")}
              className={`px-3 py-1.5 rounded-md font-medium ${
                eventMode === "thrown"
                  ? "bg-amber-400 text-slate-950 font-semibold"
                  : "text-slate-300 hover:text-white"
              }`}
            >
              Throws by {player.name} ({thrownEvents.length})
            </button>
            <button
              type="button"
              onClick={() => setEventMode("targeted")}
              className={`px-3 py-1.5 rounded-md font-medium ${
                eventMode === "targeted"
                  ? "bg-amber-400 text-slate-950 font-semibold"
                  : "text-slate-300 hover:text-white"
              }`}
            >
              Thrown at {player.name} ({targetedEvents.length})
            </button>
          </div>
        </div>

        <div className="divide-y divide-slate-800/70 max-h-[420px] overflow-y-auto thin-scroll">
          {activeLog.length === 0 ? (
            <div className="p-8 text-center text-sm text-slate-400">No plays in this view.</div>
          ) : (
            activeLog.map((ev: ThrowEvent) => {
              const meta = RESULT_META[ev.result];
              return (
                <button
                  key={ev.id}
                  type="button"
                  onClick={() =>
                    navigate(
                      `/film?match=${ev.matchId}&set=${ev.setNum}&t=${Math.max(0, ev.clipTimeSec - 2).toFixed(1)}&player=${player.id}`,
                    )
                  }
                  className="w-full px-4 py-3 text-left flex items-center justify-between gap-4 hover:bg-slate-800/60 transition-colors"
                >
                  <div className="flex flex-wrap items-center gap-2.5 text-xs sm:text-sm">
                    <span className="font-mono text-slate-400">
                      Set {String(ev.setNum).padStart(2, "0")} · {formatMmSs(ev.timeSec)}
                    </span>
                    <span className="font-semibold text-white">{ev.throwerName}</span>
                    <span className="text-slate-500">-&gt;</span>
                    <span className="text-slate-300">{ev.targetName || "?"}</span>
                    <span className="font-mono text-xs text-slate-500">
                      ({ev.peakSpeedMps.toFixed(0)} m/s)
                    </span>
                  </div>
                  <div className="flex items-center gap-2 shrink-0">
                    <span
                      className={`rounded-md border px-2 py-0.5 text-xs font-semibold ${meta.badge}`}
                    >
                      {ev.result}
                    </span>
                    <Play className="h-3.5 w-3.5 text-amber-400" aria-hidden="true" />
                  </div>
                </button>
              );
            })
          )}
        </div>
      </section>
    </div>
  );
}
