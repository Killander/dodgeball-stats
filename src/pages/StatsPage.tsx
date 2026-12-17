import { useEffect, useMemo, useState } from "react";
import { Link, useNavigate, useSearchParams } from "react-router-dom";
import { Film, Info, RotateCcw, Search } from "lucide-react";
import type { AggregatedPlayerRow, Catalog, EventResult, MatchData, SetData } from "../types";
import {
  aggregatePlayers,
  aggregateTeams,
  formatPct,
  getTeamMap,
  loadAllMatches,
  loadCatalog,
} from "../lib/data";
import { SortableTable, type ColumnDef } from "../components/SortableTable";
import { CourtShotMap } from "../components/CourtShotMap";

interface SetRow {
  matchId: string;
  matchTitle: string;
  set: SetData;
  teamAId: string;
  teamBId: string;
}

export function StatsPage() {
  const [searchParams] = useSearchParams();
  const navigate = useNavigate();

  const [catalog, setCatalog] = useState<Catalog | null>(null);
  const [matches, setMatches] = useState<MatchData[]>([]);
  const [error, setError] = useState<string | null>(null);

  const [matchFilter, setMatchFilter] = useState<string>(searchParams.get("match") || "all");
  const [halfFilter, setHalfFilter] = useState<string>("all");
  const [setFilter, setSetFilter] = useState<string>("all");
  const [teamFilter, setTeamFilter] = useState<string>("all");
  const [resultFilter, setResultFilter] = useState<string>("all");
  const [query, setQuery] = useState<string>("");

  useEffect(() => {
    loadCatalog()
      .then(async (cat) => {
        setCatalog(cat);
        const ms = await loadAllMatches(cat);
        setMatches(ms);
      })
      .catch((e) => setError(String(e)));
  }, []);

  const availableSets = useMemo(() => {
    const src = matchFilter === "all" ? matches : matches.filter((m) => m.id === matchFilter);
    const nums = new Set<number>();
    for (const m of src) {
      for (const s of m.sets) {
        if (halfFilter !== "all" && s.half !== Number(halfFilter)) continue;
        nums.add(s.setNum);
      }
    }
    return [...nums].sort((a, b) => a - b);
  }, [matches, matchFilter, halfFilter]);

  const filteredEvents = useMemo(() => {
    const q = query.trim().toLowerCase();
    return matches.flatMap((m) => {
      if (matchFilter !== "all" && m.id !== matchFilter) return [];
      return m.events.filter((ev) => {
        if (halfFilter !== "all" && ev.half !== Number(halfFilter)) return false;
        if (setFilter !== "all" && ev.setNum !== Number(setFilter)) return false;
        if (teamFilter !== "all" && ev.teamId !== teamFilter) return false;
        if (resultFilter !== "all" && ev.result !== resultFilter) return false;
        if (q) {
          const hay = `${ev.throwerName} ${ev.targetName} ${ev.result}`.toLowerCase();
          if (!hay.includes(q)) return false;
        }
        return true;
      });
    });
  }, [matches, matchFilter, halfFilter, setFilter, teamFilter, resultFilter, query]);

  const playerRows = useMemo(() => {
    if (!catalog) return [];
    const base = aggregatePlayers(
      catalog.players,
      matches,
      filteredEvents,
      matchFilter,
      setFilter === "all" ? null : Number(setFilter),
      halfFilter === "all" ? null : Number(halfFilter),
      teamFilter,
    );
    const q = query.trim().toLowerCase();
    if (!q) return base;
    return base.filter(
      (r) => r.name.toLowerCase().includes(q) || r.jersey.toLowerCase().includes(q),
    );
  }, [catalog, matches, filteredEvents, matchFilter, setFilter, halfFilter, teamFilter, query]);

  const setRows = useMemo<SetRow[]>(() => {
    const out: SetRow[] = [];
    for (const m of matches) {
      if (matchFilter !== "all" && m.id !== matchFilter) continue;
      for (const s of m.sets) {
        if (halfFilter !== "all" && s.half !== Number(halfFilter)) continue;
        if (setFilter !== "all" && s.setNum !== Number(setFilter)) continue;
        out.push({ matchId: m.id, matchTitle: m.title, set: s, teamAId: m.teamAId, teamBId: m.teamBId });
      }
    }
    return out;
  }, [matches, matchFilter, halfFilter, setFilter]);

  if (error) {
    return <div className="p-6 rounded-xl border border-red-800 bg-red-950/40 text-red-200">{error}</div>;
  }
  if (!catalog || matches.length === 0) {
    return <div className="py-16 text-center text-slate-400">Loading statistics...</div>;
  }

  const teamMap = getTeamMap(catalog);
  const teamIds = catalog.teams.map((t) => t.id);
  const teamAggs = aggregateTeams(teamIds, filteredEvents);

  const hasFilters =
    matchFilter !== "all" ||
    halfFilter !== "all" ||
    setFilter !== "all" ||
    teamFilter !== "all" ||
    resultFilter !== "all" ||
    query.trim() !== "";

  const playerColumns: ColumnDef<AggregatedPlayerRow>[] = [
    {
      key: "player",
      label: "Player",
      sortable: true,
      type: "string",
      isRowHeader: true,
      sortValue: (r) => r.name,
      render: (r) => {
        const tm = teamMap.get(r.teamId)!;
        return (
          <div className="flex items-center gap-2">
            <span
              className="inline-flex h-6 w-7 items-center justify-center rounded font-mono text-[11px] font-bold text-slate-950"
              style={{ backgroundColor: tm.primaryHex }}
            >
              {r.jersey || "?"}
            </span>
            <div>
              <span className="font-semibold text-white">{r.name}</span>
              <span className="ml-2 text-xs text-slate-400">{tm.short}</span>
            </div>
          </div>
        );
      },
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
      render: (r) => <span className="font-mono text-white font-semibold">{r.throws}</span>,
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
      key: "blocksAgainst",
      label: "Blocked",
      align: "right",
      sortable: true,
      type: "number",
      sortValue: (r) => r.blocksAgainst,
      render: (r) => <span className="font-mono text-slate-300">{r.blocksAgainst}</span>,
    },
    {
      key: "caughtOut",
      label: "Caught Out",
      align: "right",
      sortable: true,
      type: "number",
      sortValue: (r) => r.caughtOut,
      render: (r) => <span className="font-mono text-cyan-300">{r.caughtOut}</span>,
    },
    {
      key: "avgSpeed",
      label: "Avg m/s",
      align: "right",
      sortable: true,
      type: "number",
      sortValue: (r) => r.avgSpeedMps,
      render: (r) => (
        <span className="font-mono text-slate-300">
          {r.avgSpeedMps > 0 ? r.avgSpeedMps.toFixed(1) : "—"}
        </span>
      ),
    },
    {
      key: "peakSpeed",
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
    {
      key: "action",
      label: "Profile",
      align: "right",
      render: (r) => (
        <Link
          to={`/players/${r.playerId}`}
          onClick={(e) => e.stopPropagation()}
          className="text-xs font-semibold text-amber-300 hover:text-amber-200"
        >
          View -&gt;
        </Link>
      ),
    },
  ];

  const setColumns: ColumnDef<SetRow>[] = [
    {
      key: "set",
      label: "Set",
      sortable: true,
      type: "number",
      isRowHeader: true,
      sortValue: (r) => r.set.setNum,
      render: (r) => (
        <span className="font-mono font-semibold text-white">
          Set {String(r.set.setNum).padStart(2, "0")}{" "}
          <span className="text-xs text-slate-400">(H{r.set.half})</span>
        </span>
      ),
    },
    {
      key: "near",
      label: "Near Side (OCR)",
      sortable: true,
      type: "string",
      sortValue: (r) => teamMap.get(r.set.nearTeamId)?.name || "",
      render: (r) => {
        const nt = teamMap.get(r.set.nearTeamId)!;
        return (
          <span className="inline-flex items-center gap-1.5 text-slate-200">
            <span className="h-2 w-2 rounded-full" style={{ backgroundColor: nt.primaryHex }} />
            {nt.name}
          </span>
        );
      },
    },
    {
      key: "dur",
      label: "Duration",
      align: "right",
      sortable: true,
      type: "number",
      sortValue: (r) => r.set.durationSec,
      render: (r) => <span className="font-mono text-slate-300">{r.set.durationSec} s</span>,
    },
    {
      key: "swe",
      label: matches.length === 1 ? `${teamMap.get(matches[0].teamAId)?.name ?? "Team A"} (H/Th)` : "Team A (H/Th)",
      align: "right",
      sortable: true,
      type: "number",
      sortValue: (r) => r.set.teamStats[r.teamAId]?.hits || 0,
      render: (r) => {
        const s = r.set.teamStats[r.teamAId];
        const t = teamMap.get(r.teamAId);
        if (!s) return <span className="text-slate-500">—</span>;
        return (
          <span className="font-mono text-slate-200">
            {matches.length > 1 && t && <span className="text-slate-400 mr-1">{t.short}</span>}
            <strong className="text-emerald-400">{s.hits}</strong>/{s.throws} ({formatPct(s.hitRate)})
          </span>
        );
      },
    },
    {
      key: "eng",
      label: matches.length === 1 ? `${teamMap.get(matches[0].teamBId)?.name ?? "Team B"} (H/Th)` : "Team B (H/Th)",
      align: "right",
      sortable: true,
      type: "number",
      sortValue: (r) => r.set.teamStats[r.teamBId]?.hits || 0,
      render: (r) => {
        const s = r.set.teamStats[r.teamBId];
        const t = teamMap.get(r.teamBId);
        if (!s) return <span className="text-slate-500">—</span>;
        return (
          <span className="font-mono text-slate-200">
            {matches.length > 1 && t && <span className="text-slate-400 mr-1">{t.short}</span>}
            <strong className="text-emerald-400">{s.hits}</strong>/{s.throws} ({formatPct(s.hitRate)})
          </span>
        );
      },
    },
    {
      key: "bc",
      label: "Blocks / Catches",
      align: "right",
      render: (r) => {
        const sA = r.set.teamStats[r.teamAId];
        const sB = r.set.teamStats[r.teamBId];
        const b = (sA?.blocksMade ?? 0) + (sB?.blocksMade ?? 0);
        const c = (sA?.catchesMade ?? 0) + (sB?.catchesMade ?? 0);
        return (
          <span className="font-mono text-slate-300">
            {b} / {c}
          </span>
        );
      },
    },
    {
      key: "watch",
      label: "Film",
      align: "right",
      render: (r) => (
        <Link
          to={`/film?match=${r.matchId}&set=${r.set.setNum}`}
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
      <div className="flex flex-wrap items-end justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold text-white">Statistics & Leaderboards</h1>
          <p className="text-sm text-slate-400 mt-0.5">
            Filter across matches, halves, sets, teams, and outcomes. Click any player or shot to
            inspect.
          </p>
        </div>
        {hasFilters && (
          <button
            type="button"
            onClick={() => {
              setMatchFilter("all");
              setHalfFilter("all");
              setSetFilter("all");
              setTeamFilter("all");
              setResultFilter("all");
              setQuery("");
            }}
            className="inline-flex items-center gap-1.5 rounded-lg border border-slate-700 bg-slate-800 px-3 py-1.5 text-xs font-medium text-slate-200 hover:bg-slate-700"
          >
            <RotateCcw className="h-3.5 w-3.5" aria-hidden="true" /> Reset Filters
          </button>
        )}
      </div>

      {/* Filter Bar */}
      <section
        aria-label="Statistics filters"
        className="rounded-xl border border-slate-800 bg-slate-900/60 p-4 grid grid-cols-2 md:grid-cols-3 lg:grid-cols-6 gap-3 text-xs"
      >
        <label className="space-y-1">
          <span className="text-slate-400 font-medium block">Match</span>
          <select
            value={matchFilter}
            onChange={(e) => {
              setMatchFilter(e.target.value);
              setSetFilter("all");
            }}
            className="w-full rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-2 text-slate-100"
          >
            <option value="all">All Matches ({matches.length})</option>
            {catalog.matches.map((m) => (
              <option key={m.id} value={m.id}>
                {m.title} ({m.date})
              </option>
            ))}
          </select>
        </label>

        <label className="space-y-1">
          <span className="text-slate-400 font-medium block">Half</span>
          <select
            value={halfFilter}
            onChange={(e) => {
              setHalfFilter(e.target.value);
              setSetFilter("all");
            }}
            className="w-full rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-2 text-slate-100"
          >
            <option value="all">Both Halves</option>
            <option value="1">{matches.length === 1 ? "Half 1 (ENG near)" : "Half 1"}</option>
            <option value="2">{matches.length === 1 ? "Half 2 (SWE near)" : "Half 2"}</option>
          </select>
        </label>

        <label className="space-y-1">
          <span className="text-slate-400 font-medium block">Set</span>
          <select
            value={setFilter}
            onChange={(e) => setSetFilter(e.target.value)}
            className="w-full rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-2 text-slate-100"
          >
            <option value="all">All Sets ({availableSets.length})</option>
            {availableSets.map((sn) => (
              <option key={sn} value={String(sn)}>
                Set {String(sn).padStart(2, "0")}
              </option>
            ))}
          </select>
        </label>

        <label className="space-y-1">
          <span className="text-slate-400 font-medium block">Team</span>
          <select
            value={teamFilter}
            onChange={(e) => setTeamFilter(e.target.value)}
            className="w-full rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-2 text-slate-100"
          >
            <option value="all">All Teams</option>
            {catalog.teams.map((t) => (
              <option key={t.id} value={t.id}>
                {t.name}
              </option>
            ))}
          </select>
        </label>

        <label className="space-y-1">
          <span className="text-slate-400 font-medium block">Outcome</span>
          <select
            value={resultFilter}
            onChange={(e) => setResultFilter(e.target.value)}
            className="w-full rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-2 text-slate-100"
          >
            <option value="all">All Outcomes</option>
            {(["Hit", "Block", "Catch", "Miss"] as EventResult[]).map((r) => (
              <option key={r} value={r}>
                {r}
              </option>
            ))}
          </select>
        </label>

        <label className="space-y-1">
          <span className="text-slate-400 font-medium block">Player Search</span>
          <div className="relative">
            <Search
              className="h-3.5 w-3.5 text-slate-500 absolute left-2.5 top-1/2 -translate-y-1/2"
              aria-hidden="true"
            />
            <input
              type="search"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              placeholder="Name or #jersey..."
              className="w-full rounded-lg border border-slate-700 bg-slate-950 pl-8 pr-2.5 py-2 text-slate-100 placeholder:text-slate-500"
            />
          </div>
        </label>
      </section>

      {/* Filtered Team Totals */}
      <section className="grid md:grid-cols-2 gap-4">
        {catalog.teams
          .filter((t) => teamFilter === "all" || t.id === teamFilter)
          .map((t) => {
            const agg = teamAggs[t.id];
            return (
              <div key={t.id} className="rounded-xl border border-slate-800 bg-slate-900/60 p-4">
                <div className="flex items-center justify-between mb-3">
                  <div className="flex items-center gap-2">
                    <span className="h-3 w-3 rounded-full" style={{ backgroundColor: t.primaryHex }} />
                    <h2 className="font-bold text-white">{t.name}</h2>
                  </div>
                  <span className="font-mono text-xs text-slate-400">
                    Avg {agg.avgSpeedMps > 0 ? `${agg.avgSpeedMps.toFixed(1)} m/s` : "—"} · Peak{" "}
                    {agg.peakSpeedMps > 0 ? `${agg.peakSpeedMps.toFixed(1)} m/s` : "—"}
                  </span>
                </div>
                <div className="grid grid-cols-5 gap-2 text-center">
                  {[
                    { k: "Throws", v: agg.throws, cls: "text-white" },
                    { k: "Hits", v: agg.hits, cls: "text-emerald-400" },
                    { k: "Hit %", v: formatPct(agg.hitRate), cls: "text-amber-300" },
                    { k: "Blocks", v: agg.blocksMade, cls: "text-amber-200" },
                    { k: "Catches", v: agg.catchesMade, cls: "text-cyan-300" },
                  ].map((item) => (
                    <div key={item.k} className="rounded-lg bg-slate-950/80 p-2">
                      <div className="text-[11px] text-slate-400">{item.k}</div>
                      <div className={`font-mono font-bold text-sm sm:text-base ${item.cls}`}>
                        {item.v}
                      </div>
                    </div>
                  ))}
                </div>
              </div>
            );
          })}
      </section>

      {/* Coverage Transparency Callout */}
      <div className="rounded-xl border border-sky-500/25 bg-sky-500/5 px-4 py-3 flex items-start gap-3 text-xs text-sky-200/90">
        <Info className="h-4 w-4 text-sky-400 shrink-0 mt-0.5" aria-hidden="true" />
        <p>
          <strong>Near-court individual tracking:</strong> Team totals above include <em>all 11 sets</em>{" "}
          (both halves). Individual player rows below reflect sets where that team played on the{" "}
          <strong>near camera side</strong> and was verified via RapidOCR jersey tracking (Sweden: 8
          Half-2 sets; England: 3 Half-1 sets).
        </p>
      </div>

      {/* Player Leaderboard */}
      <section className="space-y-3">
        <h2 className="text-lg font-bold text-white">
          Player Leaderboard ({playerRows.length} tracked players)
        </h2>
        <SortableTable
          caption="Individual player statistics (near-court tracked sets)"
          rows={playerRows}
          rowKey={(r) => r.playerId}
          columns={playerColumns}
          defaultSortKey="hits"
          defaultSortDir="descending"
          onRowClick={(r) => navigate(`/players/${r.playerId}`)}
        />
      </section>

      {/* 2D Court Shot Map */}
      <CourtShotMap
        events={filteredEvents}
        title={`2D Court Shot Map (${filteredEvents.length} filtered throws)`}
        onSelectEvent={(ev) =>
          navigate(
            `/film?match=${ev.matchId}&set=${ev.setNum}&t=${Math.max(0, ev.clipTimeSec - 2).toFixed(1)}`,
          )
        }
      />

      {/* Per-Set Breakdown */}
      <section className="space-y-3">
        <h2 className="text-lg font-bold text-white">Per-Set Breakdown ({setRows.length} sets)</h2>
        <SortableTable
          caption="Per-set match breakdown"
          rows={setRows}
          rowKey={(r) => `${r.matchId}-${r.set.setNum}`}
          columns={setColumns}
          defaultSortKey="set"
          defaultSortDir="ascending"
          onRowClick={(r) => navigate(`/film?match=${r.matchId}&set=${r.set.setNum}`)}
        />
      </section>
    </div>
  );
}
