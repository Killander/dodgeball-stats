import { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import {
  ArrowRight,
  BarChart3,
  CheckCircle2,
  ChevronDown,
  Clock,
  ExternalLink,
  Film,
  ShieldCheck,
  Users,
  Zap,
} from "lucide-react";
import type { Catalog, MatchData } from "../types";
import {
  aggregatePlayers,
  formatDurationMmSs,
  formatPct,
  getStatsMatches,
  getTeamMap,
  loadAllMatches,
  loadCatalog,
} from "../lib/data";

export function OverviewPage() {
  const [catalog, setCatalog] = useState<Catalog | null>(null);
  const [matches, setMatches] = useState<MatchData[]>([]);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    loadCatalog()
      .then(async (cat) => {
        setCatalog(cat);
        const ms = await loadAllMatches(cat);
        setMatches(ms);
      })
      .catch((e) => setError(String(e)));
  }, []);

  if (error) {
    return <div className="p-6 rounded-xl border border-red-800 bg-red-950/40 text-red-200">{error}</div>;
  }
  if (!catalog || matches.length === 0) {
    return <div className="py-16 text-center text-slate-400">Loading WC 2026 dataset...</div>;
  }

  const teamMap = getTeamMap(catalog);
  const focusTeamId = catalog.focusTeamId || "sweden";
  const focusTeam = teamMap.get(focusTeamId) || catalog.teams[0];

  const allEvents = matches.flatMap((m) => m.events);
  const totalSets = matches.reduce((acc, m) => acc + m.sets.length, 0);

  // Focus team (Sweden) KPI totals
  const focusThrows = allEvents.filter((e) => e.teamId === focusTeamId);
  const focusHits = focusThrows.filter((e) => e.result === "Hit").length;
  const focusBlocks = allEvents.filter(
    (e) => e.defTeamId === focusTeamId && (e.result === "Block" || (e.result === "Catch" && e.isBlock)),
  ).length;
  const focusCatches = allEvents.filter(
    (e) => e.defTeamId === focusTeamId && e.result === "Catch",
  ).length;

  const focusPlayersAll = aggregatePlayers(
    catalog.players,
    matches,
    allEvents,
    "all",
    null,
    null,
    focusTeamId,
  );
  const topPlayers = focusPlayersAll.slice(0, 6);

  return (
    <div className="space-y-8">
      {/* Hero Banner */}
      <section className="relative overflow-hidden rounded-2xl border border-slate-800 bg-gradient-to-br from-slate-900 via-slate-900 to-court-900/60 p-6 sm:p-8">
        <div className="max-w-3xl space-y-4">
          <div className="inline-flex items-center gap-2 rounded-full border border-amber-400/30 bg-amber-400/10 px-3 py-1 text-xs font-mono text-amber-300">
            <ShieldCheck className="h-3.5 w-3.5" aria-hidden="true" />
            <span>Team {focusTeam.name} · 100% Local CV · {catalog.pipelineVersion}</span>
          </div>
          <h1 className="text-2xl sm:text-4xl font-extrabold tracking-tight text-white">
            Team {focusTeam.name} — WC 2026 Analytics
          </h1>
          <p className="text-slate-300 text-sm sm:text-base leading-relaxed">
            Automated ballistics, WDBF player-conservation tracking, court survival time, and
            jersey-OCR attribution from match footage. Watch every set with live CV overlays synced
            to the play-by-play feed, or inspect cross-match Swedish player statistics.
          </p>
          <div className="flex flex-wrap items-center gap-3 pt-1">
            <Link
              to="/film?match=wc2026-swe-eng&set=1"
              className="inline-flex items-center gap-2 rounded-lg bg-amber-400 px-4 py-2.5 text-sm font-semibold text-slate-950 hover:bg-amber-300 transition-colors"
            >
              <Film className="h-4 w-4" aria-hidden="true" />
              Open Film Room
            </Link>
            <Link
              to="/stats"
              className="inline-flex items-center gap-2 rounded-lg border border-slate-700 bg-slate-800/80 px-4 py-2.5 text-sm font-semibold text-slate-100 hover:bg-slate-700 transition-colors"
            >
              <BarChart3 className="h-4 w-4" aria-hidden="true" />
              Explore Statistics
            </Link>
            <Link
              to="/players"
              className="inline-flex items-center gap-2 rounded-lg border border-slate-700 bg-slate-900/80 px-4 py-2.5 text-sm font-semibold text-slate-200 hover:bg-slate-800 transition-colors"
            >
              <Users className="h-4 w-4" aria-hidden="true" />
              {focusTeam.name} Players
            </Link>
          </div>
        </div>
      </section>

      {/* Sweden Global KPI Strip */}
      <section className="grid grid-cols-2 lg:grid-cols-5 gap-3 sm:gap-4" aria-label="Team Sweden summary">
        {[
          { label: "Matches Indexed", value: String(matches.length), sub: `${totalSets} sets played` },
          { label: `${focusTeam.name} Throws`, value: String(focusThrows.length), sub: "All 11 sets" },
          {
            label: `${focusTeam.name} Hits`,
            value: String(focusHits),
            sub: `${formatPct(focusHits / Math.max(1, focusThrows.length))} hit rate`,
          },
          {
            label: "Blocks / Catches",
            value: `${focusBlocks} / ${focusCatches}`,
            sub: `${focusTeam.name} defense`,
          },
          {
            label: `${focusTeam.name} Players`,
            value: String(focusPlayersAll.length),
            sub: "Tracked with OCR & survival",
          },
        ].map((kpi) => (
          <div key={kpi.label} className="rounded-xl border border-slate-800 bg-slate-900/60 p-4">
            <div className="text-xs font-medium text-slate-400">{kpi.label}</div>
            <div className="mt-1 text-2xl font-bold font-mono text-white">{kpi.value}</div>
            <div className="mt-0.5 text-xs text-slate-500">{kpi.sub}</div>
          </div>
        ))}
      </section>

      {/* Match Cards */}
      <section className="space-y-4">
        <div className="flex items-center justify-between">
          <h2 className="text-lg font-bold text-white">Indexed Matches</h2>
          <span className="text-xs font-mono text-slate-500">
            Schema ready for multi-match career rollups
          </span>
        </div>

        <div className="grid gap-4">
          {getStatsMatches(catalog).map((m) => {
            const teamA = teamMap.get(m.teamAId)!;
            const teamB = teamMap.get(m.teamBId)!;
            const primary = m.teamAId === focusTeamId ? teamA : teamB;
            const opponent = m.teamAId === focusTeamId ? teamB : teamA;
            const stPrimary = m.teamTotals[primary.id];
            const stOpp = m.teamTotals[opponent.id];
            const matchDetail = matches.find((md) => md.id === m.id);
            const trackedPrimarySets =
              matchDetail?.sets.filter(
                (s) =>
                  s.nearTeamId === primary.id ||
                  (s.farTeamId === primary.id && (s.farLineup?.length ?? 0) > 0),
              ).length ?? 0;
            const trackedOppSets =
              matchDetail?.sets.filter((s) => s.nearTeamId === opponent.id).length ?? 0;

            return (
              <article
                key={m.id}
                className="rounded-2xl border border-slate-800 bg-slate-900/60 p-5 sm:p-6 space-y-4"
              >
                <div className="flex flex-wrap items-start justify-between gap-4">
                  <div>
                    <div className="flex flex-wrap items-center gap-2 text-xs font-mono text-slate-400">
                      <span className="rounded bg-slate-800 px-2 py-0.5 text-amber-300">
                        {m.division}
                      </span>
                      <span>{m.date}</span>
                      <span>·</span>
                      <span>{m.venue}</span>
                      <span>·</span>
                      <span>{m.setsCount} sets</span>
                    </div>
                    <h3 className="mt-2 text-xl sm:text-2xl font-bold text-white">{m.title}</h3>
                  </div>

                  <div className="flex flex-wrap items-center gap-2">
                    <Link
                      to={`/film?match=${m.id}&set=1`}
                      className="inline-flex items-center gap-1.5 rounded-lg bg-amber-400/15 border border-amber-400/40 px-3 py-2 text-xs font-semibold text-amber-300 hover:bg-amber-400/25 transition-colors"
                    >
                      <Film className="h-3.5 w-3.5" aria-hidden="true" />
                      Watch Overlays
                    </Link>
                    <Link
                      to={`/stats?match=${m.id}`}
                      className="inline-flex items-center gap-1.5 rounded-lg border border-slate-700 bg-slate-800 px-3 py-2 text-xs font-semibold text-slate-200 hover:bg-slate-700 transition-colors"
                    >
                      <BarChart3 className="h-3.5 w-3.5" aria-hidden="true" />
                      Match Stats
                    </Link>
                    <a
                      href={m.originalVideoUrl}
                      target="_blank"
                      rel="noreferrer"
                      className="inline-flex items-center gap-1.5 rounded-lg border border-slate-700/80 px-3 py-2 text-xs font-medium text-slate-300 hover:text-white hover:bg-slate-800 transition-colors"
                    >
                      <ExternalLink className="h-3.5 w-3.5" aria-hidden="true" />
                      Original (Drive)
                    </a>
                  </div>
                </div>

                {/* Primary team (Sweden) stats upfront */}
                <div className="rounded-xl border border-slate-800 bg-slate-950/70 p-4 space-y-3">
                  <div className="flex items-center justify-between">
                    <div className="flex items-center gap-2.5">
                      <span
                        className="h-3 w-3 rounded-full"
                        style={{ backgroundColor: primary.primaryHex }}
                      />
                      <span className="font-bold text-base text-white">{primary.name}</span>
                    </div>
                    <span className="text-[11px] font-mono text-slate-400">
                      Individual tracking: {trackedPrimarySets}/{m.setsCount} sets
                    </span>
                  </div>
                  <div className="grid grid-cols-4 gap-2 text-center">
                    <div className="rounded-lg bg-slate-900 p-2.5">
                      <div className="text-[11px] text-slate-400">Throws</div>
                      <div className="font-mono font-bold text-white">{stPrimary.throws}</div>
                    </div>
                    <div className="rounded-lg bg-slate-900 p-2.5">
                      <div className="text-[11px] text-slate-400">Hits</div>
                      <div className="font-mono font-bold text-emerald-400">{stPrimary.hits}</div>
                    </div>
                    <div className="rounded-lg bg-slate-900 p-2.5">
                      <div className="text-[11px] text-slate-400">Hit %</div>
                      <div className="font-mono font-bold text-amber-300">
                        {formatPct(stPrimary.hitRate)}
                      </div>
                    </div>
                    <div className="rounded-lg bg-slate-900 p-2.5">
                      <div className="text-[11px] text-slate-400">Blk / Cat</div>
                      <div className="font-mono font-bold text-cyan-300">
                        {stPrimary.blocksMade}/{stPrimary.catchesMade}
                      </div>
                    </div>
                  </div>
                </div>

                {/* Foldable Opponent (England) stats */}
                <details className="group rounded-xl border border-slate-800/80 bg-slate-950/40">
                  <summary className="cursor-pointer list-none px-4 py-2.5 flex items-center justify-between text-xs font-medium text-slate-400 hover:text-slate-200 transition-colors select-none">
                    <span className="inline-flex items-center gap-2">
                      <span
                        className="h-2.5 w-2.5 rounded-full"
                        style={{ backgroundColor: opponent.primaryHex }}
                      />
                      Show opponent stats ({opponent.name})
                    </span>
                    <ChevronDown
                      className="h-4 w-4 text-slate-500 transition-transform group-open:rotate-180"
                      aria-hidden="true"
                    />
                  </summary>
                  <div className="px-4 pb-4 pt-1 border-t border-slate-800/60 space-y-2.5">
                    <div className="flex items-center justify-between text-[11px] font-mono text-slate-400">
                      <span>{opponent.name} full-match totals</span>
                      <span>Near-court OCR: {trackedOppSets} sets</span>
                    </div>
                    <div className="grid grid-cols-4 gap-2 text-center">
                      <div className="rounded-lg bg-slate-900 p-2">
                        <div className="text-[11px] text-slate-400">Throws</div>
                        <div className="font-mono font-bold text-white">{stOpp.throws}</div>
                      </div>
                      <div className="rounded-lg bg-slate-900 p-2">
                        <div className="text-[11px] text-slate-400">Hits</div>
                        <div className="font-mono font-bold text-emerald-400">{stOpp.hits}</div>
                      </div>
                      <div className="rounded-lg bg-slate-900 p-2">
                        <div className="text-[11px] text-slate-400">Hit %</div>
                        <div className="font-mono font-bold text-amber-300">
                          {formatPct(stOpp.hitRate)}
                        </div>
                      </div>
                      <div className="rounded-lg bg-slate-900 p-2">
                        <div className="text-[11px] text-slate-400">Blk / Cat</div>
                        <div className="font-mono font-bold text-cyan-300">
                          {stOpp.blocksMade}/{stOpp.catchesMade}
                        </div>
                      </div>
                    </div>
                  </div>
                </details>

                {/* Validation badge */}
                {m.validation && (
                  <div className="flex flex-wrap items-center gap-x-5 gap-y-2 rounded-xl border border-emerald-500/20 bg-emerald-500/5 px-4 py-2.5 text-xs text-emerald-200/90">
                    <span className="inline-flex items-center gap-1.5 font-semibold text-emerald-300">
                      <CheckCircle2 className="h-4 w-4" aria-hidden="true" />
                      Ground-Truth Validated (Sets {m.validation.sets.join(" & ")})
                    </span>
                    <span className="font-mono">
                      Set 1: {(m.validation.set1ThrowF1 * 100).toFixed(0)}% Throw F1 ·{" "}
                      {(m.validation.set1HitF1 * 100).toFixed(0)}% Hit F1 ·{" "}
                      {(m.validation.set1ThrowerIdAcc * 100).toFixed(0)}% Thrower IDs
                    </span>
                    <span className="font-mono">
                      Set 5: {(m.validation.set5ThrowF1 * 100).toFixed(0)}% Throw F1 ·{" "}
                      {(m.validation.set5ThrowerIdAcc * 100).toFixed(0)}% Thrower IDs
                    </span>
                  </div>
                )}
              </article>
            );
          })}
        </div>
      </section>

      {/* Sweden Top Performers Preview */}
      <section className="space-y-4">
        <div className="flex items-center justify-between">
          <div>
            <h2 className="text-lg font-bold text-white">Team {focusTeam.name} Players</h2>
            <p className="text-xs text-slate-400">
              Click any player for career breakdown, court survival, shot map, and clickable film reel.
            </p>
          </div>
          <Link
            to="/players"
            className="inline-flex items-center gap-1 text-xs font-semibold text-amber-300 hover:text-amber-200"
          >
            All {focusPlayersAll.length} {focusTeam.name} players{" "}
            <ArrowRight className="h-3.5 w-3.5" aria-hidden="true" />
          </Link>
        </div>

        <div className="grid sm:grid-cols-2 lg:grid-cols-3 gap-3">
          {topPlayers.map((p) => {
            const team = teamMap.get(p.teamId)!;
            return (
              <Link
                key={p.playerId}
                to={`/players/${p.playerId}`}
                className="group rounded-xl border border-slate-800 bg-slate-900/60 p-4 hover:border-amber-400/50 hover:bg-slate-900 transition-colors"
              >
                <div className="flex items-center justify-between">
                  <div className="flex items-center gap-2.5">
                    <span
                      className="inline-flex h-8 w-8 items-center justify-center rounded-lg font-mono text-xs font-bold text-slate-950"
                      style={{ backgroundColor: team.primaryHex }}
                    >
                      #{p.jersey || "?"}
                    </span>
                    <div>
                      <div className="font-semibold text-white group-hover:text-amber-300 transition-colors">
                        {p.name}
                      </div>
                      <div className="text-[11px] text-slate-400">
                        {p.setsTracked} tracked {p.setsTracked === 1 ? "set" : "sets"}
                      </div>
                    </div>
                  </div>
                  <div className="text-right font-mono">
                    <div className="text-sm font-bold text-emerald-400">
                      {p.hits}/{p.throws} H
                    </div>
                    <div className="text-[11px] text-slate-400">{formatPct(p.hitRate)}</div>
                  </div>
                </div>
                <div className="mt-3 pt-2.5 border-t border-slate-800/80 flex items-center justify-between text-[11px] text-slate-400 font-mono">
                  <span className="inline-flex items-center gap-1 text-sky-300">
                    <Clock className="h-3 w-3" aria-hidden="true" />
                    {formatDurationMmSs(p.courtTimeSec)} ({formatPct(p.survivalPct)} alive)
                  </span>
                  <span className="inline-flex items-center gap-1">
                    <Zap className="h-3 w-3 text-amber-400" aria-hidden="true" />
                    {p.peakSpeedMps > 0 ? `${p.peakSpeedMps.toFixed(0)} m/s` : "—"}
                  </span>
                </div>
              </Link>
            );
          })}
        </div>
      </section>
    </div>
  );
}
