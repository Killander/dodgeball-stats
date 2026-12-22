import { useEffect, useMemo, useState } from "react";
import { Link, useNavigate, useSearchParams } from "react-router-dom";
import {
  CheckCircle2,
  ChevronDown,
  Clock,
  Film,
  HelpCircle,
  Info,
  Mic,
  RotateCcw,
  Search,
} from "lucide-react";
import type {
  AggregatedPlayerRow,
  Catalog,
  EventResult,
  MatchData,
  SetData,
  ThrowEvent,
} from "../types";
import {
  aggregatePlayers,
  aggregateTeams,
  formatDurationMmSs,
  formatPct,
  getTeamMap,
  loadAllMatches,
  loadCatalog,
} from "../lib/data";
import { SortableTable, type ColumnDef } from "../components/SortableTable";
import { CourtShotMap } from "../components/CourtShotMap";
import { MethodologyDialog } from "../components/MethodologyDialog";

interface SetRow {
  matchId: string;
  matchTitle: string;
  matchDivision: string;
  set: SetData;
  teamAId: string;
  teamBId: string;
}

function laneOfEvent(ev: ThrowEvent): "Left" | "Center" | "Right" {
  const y = ev.normStartM[1];
  if (y < 3.0) return "Left";
  if (y <= 6.0) return "Center";
  return "Right";
}

export function StatsPage() {
  const [searchParams] = useSearchParams();
  const navigate = useNavigate();

  const [catalog, setCatalog] = useState<Catalog | null>(null);
  const [matches, setMatches] = useState<MatchData[]>([]);
  const [error, setError] = useState<string | null>(null);
  const [showMethod, setShowMethod] = useState(false);

  const [showOpponents, setShowOpponents] = useState<boolean>(false);
  const [divisionFilter, setDivisionFilter] = useState<string>("all");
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

  const focusTeamId = catalog?.focusTeamId || "sweden";
  const effectiveTeamFilter = showOpponents ? teamFilter : focusTeamId;

  const divisions = useMemo(() => {
    const s = new Set<string>();
    for (const m of catalog?.matches || []) s.add(m.division);
    return [...s].sort();
  }, [catalog]);

  const scopedMatches = useMemo(() => {
    return matches.filter((m) => {
      if (divisionFilter !== "all" && m.division !== divisionFilter) return false;
      if (matchFilter !== "all" && m.id !== matchFilter) return false;
      return true;
    });
  }, [matches, divisionFilter, matchFilter]);

  const availableSets = useMemo(() => {
    const nums = new Set<number>();
    for (const m of scopedMatches) {
      for (const s of m.sets) {
        if (halfFilter !== "all" && s.half !== Number(halfFilter)) continue;
        nums.add(s.setNum);
      }
    }
    return [...nums].sort((a, b) => a - b);
  }, [scopedMatches, halfFilter]);

  const contextEvents = useMemo(() => {
    const q = query.trim().toLowerCase();
    return scopedMatches.flatMap((m) =>
      m.events.filter((ev) => {
        if (halfFilter !== "all" && ev.half !== Number(halfFilter)) return false;
        if (setFilter !== "all" && ev.setNum !== Number(setFilter)) return false;
        if (resultFilter !== "all" && ev.result !== resultFilter) return false;
        if (q) {
          const hay = `${ev.throwerName} ${ev.targetName} ${ev.result}`.toLowerCase();
          if (!hay.includes(q)) return false;
        }
        return true;
      }),
    );
  }, [scopedMatches, halfFilter, setFilter, resultFilter, query]);

  const filteredEvents = useMemo(() => {
    if (effectiveTeamFilter === "all") return contextEvents;
    return contextEvents.filter((ev) => ev.teamId === effectiveTeamFilter);
  }, [contextEvents, effectiveTeamFilter]);

  const playerRows = useMemo(() => {
    if (!catalog) return [];
    const base = aggregatePlayers(
      catalog.players,
      scopedMatches,
      contextEvents,
      "all",
      setFilter === "all" ? null : Number(setFilter),
      halfFilter === "all" ? null : Number(halfFilter),
      effectiveTeamFilter,
    );
    const q = query.trim().toLowerCase();
    if (!q) return base;
    return base.filter(
      (r) => r.name.toLowerCase().includes(q) || r.jersey.toLowerCase().includes(q),
    );
  }, [catalog, scopedMatches, contextEvents, setFilter, halfFilter, effectiveTeamFilter, query]);

  const setRows = useMemo<SetRow[]>(() => {
    const out: SetRow[] = [];
    for (const m of scopedMatches) {
      for (const s of m.sets) {
        if (halfFilter !== "all" && s.half !== Number(halfFilter)) continue;
        if (setFilter !== "all" && s.setNum !== Number(setFilter)) continue;
        out.push({
          matchId: m.id,
          matchTitle: m.title,
          matchDivision: m.division,
          set: s,
          teamAId: m.teamAId,
          teamBId: m.teamBId,
        });
      }
    }
    return out;
  }, [scopedMatches, halfFilter, setFilter]);

  // Coach Insights computed cleanly from filteredEvents + setRows + playerRows
  const syncStats = useMemo(() => {
    const single = { throws: 0, hits: 0 };
    const sync = { throws: 0, hits: 0 };
    for (const ev of filteredEvents) {
      const bucket = ev.isMultiBallSync ? sync : single;
      bucket.throws += 1;
      if (ev.result === "Hit") bucket.hits += 1;
    }
    return {
      single: { ...single, hitRate: single.throws > 0 ? single.hits / single.throws : 0 },
      sync: { ...sync, hitRate: sync.throws > 0 ? sync.hits / sync.throws : 0 },
    };
  }, [filteredEvents]);

  const laneStats = useMemo(() => {
    const lanes: Record<"Left" | "Center" | "Right", { throws: number; hits: number }> = {
      Left: { throws: 0, hits: 0 },
      Center: { throws: 0, hits: 0 },
      Right: { throws: 0, hits: 0 },
    };
    for (const ev of filteredEvents) {
      const l = laneOfEvent(ev);
      lanes[l].throws += 1;
      if (ev.result === "Hit") lanes[l].hits += 1;
    }
    return (["Left", "Center", "Right"] as const).map((name) => ({
      name,
      range: name === "Left" ? "0–3 m" : name === "Center" ? "3–6 m" : "6–9 m",
      throws: lanes[name].throws,
      hits: lanes[name].hits,
      hitRate: lanes[name].throws > 0 ? lanes[name].hits / lanes[name].throws : 0,
    }));
  }, [filteredEvents]);

  const ballAndSurvival = useMemo(() => {
    const shares = setRows
      .map((r) => r.set.swedenBallShare)
      .filter((v): v is number => typeof v === "number");
    const avgShare = shares.length > 0 ? shares.reduce((a, b) => a + b, 0) / shares.length : null;
    const totCourt = playerRows.reduce((acc, r) => acc + r.courtTimeSec, 0);
    const totDur = playerRows.reduce((acc, r) => acc + r.totalSetDurationSec, 0);
    const avgSurv = totDur > 0 ? totCourt / totDur : null;
    const setsWon = setRows.filter((r) => r.set.winnerTeamId === focusTeamId).length;
    return { avgShare, avgSurv, setsWon, setsTotal: setRows.length };
  }, [setRows, playerRows, focusTeamId]);

  if (error) {
    return (
      <div className="p-6 rounded-xl border border-red-800 bg-red-950/40 text-red-200">{error}</div>
    );
  }
  if (!catalog || matches.length === 0) {
    return <div className="py-16 text-center text-slate-400">Loading statistics...</div>;
  }

  const teamMap = getTeamMap(catalog);
  const focusTeam = teamMap.get(focusTeamId) || catalog.teams[0];
  const opponentTeams = catalog.teams.filter((t) => t.id !== focusTeamId);
  const teamIds = catalog.teams.map((t) => t.id);
  const teamAggs = aggregateTeams(teamIds, contextEvents);

  const hasFilters =
    divisionFilter !== "all" ||
    matchFilter !== "all" ||
    halfFilter !== "all" ||
    setFilter !== "all" ||
    (showOpponents && teamFilter !== "all") ||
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
        const tm = teamMap.get(r.teamId) || focusTeam;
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
              {showOpponents && <span className="ml-2 text-xs text-slate-400">{tm.short}</span>}
            </div>
          </div>
        );
      },
    },
    {
      key: "sets",
      label: "Sets",
      align: "right",
      sortable: true,
      type: "number",
      sortValue: (r) => r.setsTracked,
      render: (r) => <span className="font-mono text-slate-300">{r.setsTracked}</span>,
    },
    {
      key: "courtTime",
      label: "Court Time",
      align: "right",
      sortable: true,
      type: "number",
      sortValue: (r) => r.courtTimeSec,
      render: (r) => (
        <span className="font-mono text-sky-300 font-semibold">
          {r.courtTimeSec > 0 ? formatDurationMmSs(r.courtTimeSec) : "—"}
        </span>
      ),
    },
    {
      key: "survivalPct",
      label: "Survival %",
      align: "right",
      sortable: true,
      type: "number",
      sortValue: (r) => r.survivalPct,
      render: (r) => (
        <span className="font-mono text-sky-200">
          {r.totalSetDurationSec > 0 ? formatPct(r.survivalPct) : "—"}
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
          View →
        </Link>
      ),
    },
  ];

  const setColumns: ColumnDef<SetRow>[] = [
    ...(matchFilter === "all"
      ? [
          {
            key: "match",
            label: "Match",
            sortable: true,
            type: "string" as const,
            sortValue: (r: SetRow) => `${r.matchDivision} ${r.matchTitle}`,
            render: (r: SetRow) => (
              <div className="min-w-[140px]">
                <div className="text-xs font-semibold text-slate-100">{r.matchTitle}</div>
                <div className="text-[11px] font-mono text-slate-400">{r.matchDivision}</div>
              </div>
            ),
          },
        ]
      : []),
    {
      key: "set",
      label: "Set",
      sortable: true,
      type: "number",
      isRowHeader: true,
      sortValue: (r) => r.set.setNum,
      render: (r) => (
        <span className="font-mono font-semibold text-white">
          S{String(r.set.setNum).padStart(2, "0")}{" "}
          <span className="text-xs text-slate-400">(H{r.set.half})</span>
        </span>
      ),
    },
    {
      key: "side",
      label: `${focusTeam.short} Side`,
      sortable: true,
      type: "string",
      sortValue: (r) => (r.set.nearTeamId === focusTeamId ? "Near" : "Far"),
      render: (r) => {
        const isNear = r.set.nearTeamId === focusTeamId;
        const farVerified = (r.set.farLineup?.length ?? 0) > 0;
        return (
          <span className="text-xs font-mono text-slate-300">
            {isNear ? "Near (OCR)" : farVerified ? "Far (Verified)" : "Far (Unmapped)"}
          </span>
        );
      },
    },
    {
      key: "dur",
      label: "Play Time",
      align: "right",
      sortable: true,
      type: "number",
      sortValue: (r) => r.set.playDurationSec ?? r.set.durationSec,
      render: (r) => (
        <span className="font-mono text-slate-300">
          {formatDurationMmSs(r.set.playDurationSec ?? r.set.durationSec)}
        </span>
      ),
    },
    {
      key: "ballShare",
      label: "Ball %",
      align: "right",
      sortable: true,
      type: "number",
      sortValue: (r) => r.set.swedenBallShare ?? 0,
      render: (r) => (
        <span className="font-mono text-cyan-200">
          {typeof r.set.swedenBallShare === "number" ? formatPct(r.set.swedenBallShare) : "—"}
        </span>
      ),
    },
    {
      key: "focus",
      label: `${focusTeam.short} (H/Th)`,
      align: "right",
      sortable: true,
      type: "number",
      sortValue: (r) => r.set.teamStats[focusTeamId]?.hits || 0,
      render: (r) => {
        const s = r.set.teamStats[focusTeamId];
        if (!s) return <span className="text-slate-500">—</span>;
        return (
          <span className="font-mono text-slate-200">
            <strong className="text-emerald-400">{s.hits}</strong>/{s.throws} ({formatPct(s.hitRate)})
          </span>
        );
      },
    },
    {
      key: "focusDef",
      label: `${focusTeam.short} B/C`,
      align: "right",
      render: (r) => {
        const s = r.set.teamStats[focusTeamId];
        return (
          <span className="font-mono text-slate-300">
            {s?.blocksMade ?? 0} / {s?.catchesMade ?? 0}
          </span>
        );
      },
    },
    {
      key: "actions",
      label: "Open",
      align: "right",
      render: (r) => (
        <div className="inline-flex items-center gap-2">
          <Link
            to={`/film?match=${r.matchId}&set=${r.set.setNum}`}
            onClick={(e) => e.stopPropagation()}
            className="inline-flex items-center gap-1 text-xs font-semibold text-amber-300 hover:text-amber-200"
          >
            <Film className="h-3.5 w-3.5" aria-hidden="true" /> Film
          </Link>
          <Link
            to={`/annotate?match=${r.matchId}&set=${r.set.setNum}`}
            onClick={(e) => e.stopPropagation()}
            className="inline-flex items-center gap-1 text-xs font-semibold text-sky-300 hover:text-sky-200"
          >
            <Mic className="h-3.5 w-3.5" aria-hidden="true" /> Annotate
          </Link>
        </div>
      ),
    },
  ];

  const focusAgg = teamAggs[focusTeamId];
  const maxLaneHitRate = Math.max(0.01, ...laneStats.map((l) => l.hitRate));

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-end justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold text-white">
            {showOpponents ? "WC 2026 Statistics (All Teams)" : `Team ${focusTeam.name} Statistics`}
          </h1>
          <p className="text-sm text-slate-400 mt-0.5">
            {catalog.matches.length} Tier A Foam matches ·{" "}
            {catalog.matches.reduce((a, m) => a + m.setsCount, 0)} sets ·{" "}
            {catalog.matches.reduce((a, m) => a + m.totalThrows, 0)} tracked throws. Click any match,
            player, or shot to inspect.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            onClick={() => setShowMethod(true)}
            className="inline-flex items-center gap-1.5 rounded-lg border border-sky-500/35 bg-sky-500/10 px-3 py-1.5 text-xs font-medium text-sky-200 hover:bg-sky-500/20"
          >
            <HelpCircle className="h-3.5 w-3.5" aria-hidden="true" />
            How metrics are calculated
          </button>

          {opponentTeams.length > 0 && (
            <button
              type="button"
              aria-expanded={showOpponents}
              onClick={() => {
                setShowOpponents((v) => {
                  const next = !v;
                  if (!next) setTeamFilter("all");
                  return next;
                });
              }}
              className={`inline-flex items-center gap-1.5 rounded-lg border px-3 py-1.5 text-xs font-medium transition-colors ${
                showOpponents
                  ? "border-amber-400/50 bg-amber-400/15 text-amber-200"
                  : "border-slate-700 bg-slate-900 text-slate-300 hover:bg-slate-800 hover:text-white"
              }`}
            >
              <span>{showOpponents ? "Hide Opponents" : "Show Opponents"}</span>
              <ChevronDown
                className={`h-3.5 w-3.5 transition-transform ${showOpponents ? "rotate-180" : ""}`}
                aria-hidden="true"
              />
            </button>
          )}

          {hasFilters && (
            <button
              type="button"
              onClick={() => {
                setDivisionFilter("all");
                setMatchFilter("all");
                setHalfFilter("all");
                setSetFilter("all");
                setTeamFilter("all");
                setResultFilter("all");
                setQuery("");
              }}
              className="inline-flex items-center gap-1.5 rounded-lg border border-slate-700 bg-slate-800 px-3 py-1.5 text-xs font-medium text-slate-200 hover:bg-slate-700"
            >
              <RotateCcw className="h-3.5 w-3.5" aria-hidden="true" /> Reset
            </button>
          )}
        </div>
      </div>

      {/* Matches Overview Strip */}
      <section aria-label="Indexed WC 2026 matches" className="space-y-2.5">
        <div className="flex items-center justify-between text-xs text-slate-400">
          <span className="font-semibold uppercase tracking-wide">
            Matches ({catalog.matches.length})
          </span>
          <span>Click Filter to slice stats, or jump straight to Film / Annotate</span>
        </div>
        <div className="flex gap-3 overflow-x-auto pb-2 thin-scroll">
          {catalog.matches.map((m) => {
            const selected = matchFilter === m.id;
            const isVerified = m.reviewStatus === "verified";
            const swe = m.teamTotals[focusTeamId];
            return (
              <div
                key={m.id}
                className={`min-w-[260px] max-w-[280px] shrink-0 rounded-xl border p-3.5 flex flex-col justify-between gap-3 transition-colors ${
                  selected
                    ? "border-amber-400 bg-amber-400/10"
                    : "border-slate-800 bg-slate-900/70 hover:border-slate-700"
                }`}
              >
                <div className="space-y-1.5">
                  <div className="flex items-center justify-between gap-2">
                    <span className="text-[11px] font-mono text-slate-400">
                      {m.division} · {m.courtName}
                    </span>
                    <span
                      className={`inline-flex items-center gap-1 rounded-full border px-2 py-0.5 text-[10px] font-semibold ${
                        isVerified
                          ? "border-emerald-500/40 bg-emerald-500/15 text-emerald-300"
                          : "border-amber-500/40 bg-amber-500/15 text-amber-300"
                      }`}
                    >
                      {isVerified ? (
                        <CheckCircle2 className="h-3 w-3" aria-hidden="true" />
                      ) : (
                        <Clock className="h-3 w-3" aria-hidden="true" />
                      )}
                      {isVerified ? "Verified" : "Auto-Draft"}
                    </span>
                  </div>
                  <div className="flex items-baseline justify-between gap-2">
                    <h2 className="font-bold text-sm text-white truncate">{m.title}</h2>
                    {m.officialScore && (
                      <span
                        className={`text-[11px] font-mono font-bold shrink-0 ${
                          m.officialResult === "W" ? "text-emerald-400" : "text-slate-400"
                        }`}
                      >
                        {m.officialResult} {m.officialScore}
                      </span>
                    )}
                  </div>
                  <div className="text-[11px] font-mono text-slate-400">
                    {m.setsCount} sets · {m.totalThrows} throws · SWE{" "}
                    <strong className="text-emerald-400">{swe?.hits ?? 0}</strong>/
                    {swe?.throws ?? 0} H
                  </div>
                </div>

                <div className="flex items-center gap-1.5 text-[11px] font-semibold">
                  <button
                    type="button"
                    onClick={() => {
                      setMatchFilter(selected ? "all" : m.id);
                      setSetFilter("all");
                    }}
                    className={`flex-1 rounded-lg border px-2 py-1.5 transition-colors ${
                      selected
                        ? "border-amber-400 bg-amber-400 text-slate-950"
                        : "border-slate-700 bg-slate-800 text-slate-200 hover:bg-slate-700"
                    }`}
                  >
                    {selected ? "Filtered" : "Filter"}
                  </button>
                  <Link
                    to={`/film?match=${m.id}`}
                    className="inline-flex items-center justify-center gap-1 rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1.5 text-slate-200 hover:border-amber-400/60 hover:text-amber-200"
                  >
                    <Film className="h-3 w-3" aria-hidden="true" /> Film
                  </Link>
                  <Link
                    to={`/annotate?match=${m.id}`}
                    className="inline-flex items-center justify-center gap-1 rounded-lg border border-sky-500/35 bg-sky-950/50 px-2.5 py-1.5 text-sky-200 hover:bg-sky-900/60"
                  >
                    <Mic className="h-3 w-3" aria-hidden="true" /> Fix
                  </Link>
                </div>
              </div>
            );
          })}
        </div>
      </section>

      {/* Filter Bar */}
      <section
        aria-label="Statistics filters"
        className={`rounded-xl border border-slate-800 bg-slate-900/60 p-4 grid grid-cols-2 md:grid-cols-3 ${
          showOpponents ? "lg:grid-cols-7" : "lg:grid-cols-6"
        } gap-3 text-xs`}
      >
        <label className="space-y-1">
          <span className="text-slate-400 font-medium block">Division</span>
          <select
            value={divisionFilter}
            onChange={(e) => {
              setDivisionFilter(e.target.value);
              setMatchFilter("all");
              setSetFilter("all");
            }}
            className="w-full rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-2 text-slate-100"
          >
            <option value="all">All Divisions</option>
            {divisions.map((d) => (
              <option key={d} value={d}>
                {d}
              </option>
            ))}
          </select>
        </label>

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
            {catalog.matches
              .filter((m) => divisionFilter === "all" || m.division === divisionFilter)
              .map((m) => (
                <option key={m.id} value={m.id}>
                  {m.title} ({m.division})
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
            <option value="1">Half 1 (SWE far)</option>
            <option value="2">Half 2 (SWE near)</option>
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

        {showOpponents && (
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
        )}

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

      {/* Team Summary Cards */}
      <section className={`grid gap-4 ${showOpponents ? "md:grid-cols-2 lg:grid-cols-3" : "grid-cols-1"}`}>
        {(showOpponents
          ? catalog.teams.filter(
              (t) => (teamFilter === "all" || t.id === teamFilter) && (teamAggs[t.id]?.throws ?? 0) > 0,
            )
          : [focusTeam]
        ).map((t) => {
          const agg = t.id === focusTeamId ? focusAgg : teamAggs[t.id];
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

      {/* Coach Insights Panel: Multi-Ball Sync, Court-Lane Heatmap, Ball Control & Survival */}
      <section aria-label="Coach insights" className="grid gap-4 md:grid-cols-3">
        <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-4 space-y-3">
          <div className="flex items-center justify-between">
            <h2 className="text-sm font-bold text-white">Single vs. Multi-Ball Sync</h2>
            <span className="text-[11px] font-mono text-slate-400">≤ 0.7 s</span>
          </div>
          <div className="grid grid-cols-2 gap-2.5 text-center">
            <div className="rounded-lg bg-slate-950/80 p-2.5">
              <div className="text-[11px] text-slate-400">Single Throws</div>
              <div className="font-mono text-lg font-bold text-white">
                {formatPct(syncStats.single.hitRate)}
              </div>
              <div className="text-[11px] font-mono text-slate-400">
                {syncStats.single.hits}/{syncStats.single.throws} H
              </div>
            </div>
            <div className="rounded-lg bg-slate-950/80 p-2.5">
              <div className="text-[11px] text-slate-400">Multi-Ball (2+)</div>
              <div className="font-mono text-lg font-bold text-amber-300">
                {formatPct(syncStats.sync.hitRate)}
              </div>
              <div className="text-[11px] font-mono text-slate-400">
                {syncStats.sync.hits}/{syncStats.sync.throws} H
              </div>
            </div>
          </div>
        </div>

        <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-4 space-y-3">
          <div className="flex items-center justify-between">
            <h2 className="text-sm font-bold text-white">Court-Lane Hit Heatmap</h2>
            <span className="text-[11px] font-mono text-slate-400">9 m width</span>
          </div>
          <div className="space-y-2">
            {laneStats.map((lane) => (
              <div key={lane.name} className="space-y-1">
                <div className="flex items-center justify-between text-xs">
                  <span className="text-slate-200 font-medium">
                    {lane.name}{" "}
                    <span className="text-[11px] font-mono text-slate-500">({lane.range})</span>
                  </span>
                  <span className="font-mono text-slate-300">
                    <strong className="text-emerald-400">{lane.hits}</strong>/{lane.throws} (
                    {formatPct(lane.hitRate)})
                  </span>
                </div>
                <div className="h-2 rounded-full bg-slate-950 overflow-hidden">
                  <div
                    className="h-full rounded-full bg-gradient-to-r from-amber-500 to-emerald-400 transition-all"
                    style={{ width: `${Math.max(4, (lane.hitRate / maxLaneHitRate) * 100)}%` }}
                  />
                </div>
              </div>
            ))}
          </div>
        </div>

        <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-4 flex flex-col justify-between gap-3">
          <div className="flex items-center justify-between">
            <h2 className="text-sm font-bold text-white">Ball Control &amp; Survival</h2>
            <button
              type="button"
              onClick={() => setShowMethod(true)}
              aria-label="Explain ball control and survival metrics"
              className="text-sky-300 hover:text-sky-200"
            >
              <HelpCircle className="h-4 w-4" aria-hidden="true" />
            </button>
          </div>
          <div className="grid grid-cols-2 gap-2.5 text-center">
            <div className="rounded-lg bg-slate-950/80 p-2.5">
              <div className="text-[11px] text-slate-400">SWE Ball Share</div>
              <div className="font-mono text-lg font-bold text-cyan-300">
                {ballAndSurvival.avgShare !== null ? formatPct(ballAndSurvival.avgShare) : "—"}
              </div>
              <div className="text-[11px] font-mono text-slate-500">
                {ballAndSurvival.setsWon}/{ballAndSurvival.setsTotal} sets won*
              </div>
            </div>
            <div className="rounded-lg bg-slate-950/80 p-2.5">
              <div className="text-[11px] text-slate-400">Avg Survival</div>
              <div className="font-mono text-lg font-bold text-sky-300">
                {ballAndSurvival.avgSurv !== null ? formatPct(ballAndSurvival.avgSurv) : "—"}
              </div>
              <div className="text-[11px] font-mono text-slate-500">tracked stints</div>
            </div>
          </div>
        </div>
      </section>

      {/* Transparency Callout */}
      <div className="rounded-xl border border-sky-500/25 bg-sky-500/5 px-4 py-3 flex items-start gap-3 text-xs text-sky-200/90">
        <Info className="h-4 w-4 text-sky-400 shrink-0 mt-0.5" aria-hidden="true" />
        <p>
          <strong>Data Maturity:</strong> <strong>Sweden vs. England (Foam Men)</strong> is{" "}
          <strong>Verified</strong> against voice annotations. The 6 newer matches are{" "}
          <strong>Auto-Draft</strong> (near-court Sweden IDs auto-read; Half-1 far-side Sweden
          players still need lineup clicks on the{" "}
          <Link to="/annotate" className="underline text-amber-300 hover:text-amber-200">
            Annotate
          </Link>{" "}
          page). *Set winners reflect AI-tracked end-of-set headcounts.
        </p>
      </div>

      {/* Player Leaderboard */}
      <section className="space-y-3">
        <h2 className="text-lg font-bold text-white">
          {showOpponents ? "Player Leaderboard" : `${focusTeam.name} Player Leaderboard`} (
          {playerRows.length} tracked)
        </h2>
        <SortableTable
          caption="Individual player statistics including Time on Court and Survival %"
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
        title={`${showOpponents ? "2D Court Shot Map" : `${focusTeam.name} 2D Court Shot Map`} (${filteredEvents.length} throws)`}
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

      <MethodologyDialog open={showMethod} onClose={() => setShowMethod(false)} />
    </div>
  );
}
