import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { Link, useSearchParams } from "react-router-dom";
import {
  ExternalLink,
  FastForward,
  Film,
  ListVideo,
  Pause,
  Play,
  Rewind,
  RotateCcw,
} from "lucide-react";
import type { Catalog, EventResult, MatchData, ThrowEvent } from "../types";
import {
  formatMmSs,
  formatMmSsPrecise,
  getTeamMap,
  getVideoUrl,
  loadCatalog,
  loadMatch,
  RESULT_META,
} from "../lib/data";
import { MomentumChart } from "../components/MomentumChart";

const SPEEDS = [0.5, 0.75, 1, 1.25, 1.5];

export function FilmRoomPage() {
  const [searchParams, setSearchParams] = useSearchParams();
  const [catalog, setCatalog] = useState<Catalog | null>(null);
  const [match, setMatch] = useState<MatchData | null>(null);
  const [error, setError] = useState<string | null>(null);

  const matchIdParam = searchParams.get("match") || "wc2026-swe-eng";
  const setParam = Number(searchParams.get("set") || "1");
  const initialTimeParam = searchParams.get("t");
  const initialPlayerParam = searchParams.get("player") || "all";
  const initialResultParam = searchParams.get("result") || "all";

  const [selectedSetNum, setSelectedSetNum] = useState<number>(setParam || 1);
  const [teamFilter, setTeamFilter] = useState<string>("all");
  const [playerFilter, setPlayerFilter] = useState<string>(initialPlayerParam);
  const [resultFilter, setResultFilter] = useState<string>(initialResultParam);

  const [currentClipSec, setCurrentClipSec] = useState(0);
  const [playbackRate, setPlaybackRate] = useState(1);
  const [videoError, setVideoError] = useState(false);
  const [reelMode, setReelMode] = useState(false);
  const [reelIndex, setReelIndex] = useState(0);

  const videoRef = useRef<HTMLVideoElement | null>(null);
  const pendingSeekRef = useRef<number | null>(
    initialTimeParam !== null && !Number.isNaN(Number(initialTimeParam))
      ? Math.max(0, Number(initialTimeParam))
      : null,
  );

  // Sync URL query params into state when navigating from Stats / Players / ShotMap
  useEffect(() => {
    const spSet = Number(searchParams.get("set") || "0");
    const isChangingSet = spSet > 0 && spSet !== selectedSetNum;
    if (isChangingSet) setSelectedSetNum(spSet);
    const spPlayer = searchParams.get("player");
    if (spPlayer) setPlayerFilter(spPlayer);
    const spResult = searchParams.get("result");
    if (spResult) setResultFilter(spResult);
    const spT = searchParams.get("t");
    if (spT !== null && !Number.isNaN(Number(spT))) {
      const target = Math.max(0, Number(spT));
      if (!isChangingSet && videoRef.current && videoRef.current.readyState >= 1) {
        videoRef.current.currentTime = target;
        videoRef.current.play().catch(() => {});
      } else {
        pendingSeekRef.current = target;
      }
    }
  }, [searchParams, selectedSetNum]);

  useEffect(() => {
    loadCatalog()
      .then(async (cat) => {
        setCatalog(cat);
        const entry = cat.matches.find((m) => m.id === matchIdParam) || cat.matches[0];
        const m = await loadMatch(entry.id, entry.dataFile);
        setMatch(m);
        if (!m.sets.some((s) => s.setNum === selectedSetNum)) {
          setSelectedSetNum(m.sets[0].setNum);
        }
      })
      .catch((e) => setError(String(e)));
  }, [matchIdParam]);

  const currentSet = useMemo(() => {
    if (!match) return null;
    return match.sets.find((s) => s.setNum === selectedSetNum) || match.sets[0];
  }, [match, selectedSetNum]);

  const setEvents = useMemo(() => {
    if (!match || !currentSet) return [];
    return match.events.filter((e) => e.setNum === currentSet.setNum);
  }, [match, currentSet]);

  const filteredEvents = useMemo(() => {
    return setEvents.filter((ev) => {
      if (teamFilter !== "all" && ev.teamId !== teamFilter) return false;
      if (resultFilter !== "all" && ev.result !== resultFilter) return false;
      if (playerFilter !== "all") {
        const hitThrower = ev.throwerPlayerId === playerFilter;
        const hitTarget = ev.targetPlayerId === playerFilter;
        if (!hitThrower && !hitTarget) return false;
      }
      return true;
    });
  }, [setEvents, teamFilter, resultFilter, playerFilter]);

  const seekAndPlay = useCallback((clipSec: number) => {
    const v = videoRef.current;
    const t = Math.max(0, clipSec);
    if (v) {
      v.currentTime = t;
      v.play().catch(() => {});
    } else {
      pendingSeekRef.current = t;
    }
  }, []);

  const handleSelectSet = (sn: number) => {
    setReelMode(false);
    setVideoError(false);
    setSelectedSetNum(sn);
    setCurrentClipSec(0);
    const next = new URLSearchParams(searchParams);
    next.set("set", String(sn));
    next.delete("t");
    const nextSet = match?.sets.find((s) => s.setNum === sn);
    const nextLineup = nextSet ? [...nextSet.nearLineup, ...(nextSet.farLineup ?? [])] : [];
    if (
      playerFilter !== "all" &&
      nextSet &&
      !nextLineup.some((lp) => lp.playerId === playerFilter)
    ) {
      setPlayerFilter("all");
      next.delete("player");
    }
    setSearchParams(next, { replace: true });
  };

  // Auto-step Filtered Highlight Reel
  useEffect(() => {
    if (!reelMode || filteredEvents.length === 0) return;
    const ev = filteredEvents[reelIndex];
    if (!ev) {
      setReelMode(false);
      return;
    }
    if (currentClipSec >= ev.endClipTimeSec + 1.6) {
      const nextIdx = reelIndex + 1;
      if (nextIdx < filteredEvents.length) {
        setReelIndex(nextIdx);
        seekAndPlay(Math.max(0, filteredEvents[nextIdx].clipTimeSec - 1.8));
      } else {
        setReelMode(false);
        videoRef.current?.pause();
      }
    }
  }, [reelMode, reelIndex, currentClipSec, filteredEvents, seekAndPlay]);

  const startReel = () => {
    if (filteredEvents.length === 0) return;
    if (reelMode) {
      setReelMode(false);
      return;
    }
    setReelIndex(0);
    setReelMode(true);
    seekAndPlay(Math.max(0, filteredEvents[0].clipTimeSec - 1.8));
  };

  if (error) {
    return <div className="p-6 rounded-xl border border-red-800 bg-red-950/40 text-red-200">{error}</div>;
  }
  if (!catalog || !match || !currentSet) {
    return <div className="py-16 text-center text-slate-400">Loading Film Room...</div>;
  }

  const teamMap = getTeamMap(catalog);
  const teamA = teamMap.get(match.teamAId)!;
  const teamB = teamMap.get(match.teamBId)!;
  const nearTeam = teamMap.get(currentSet.nearTeamId)!;
  const videoSrc = getVideoUrl(match.id, currentSet.videoFile);

  // Active event highlight based on video playhead
  const activeEventId =
    filteredEvents.find(
      (ev) => currentClipSec >= ev.clipTimeSec - 0.6 && currentClipSec <= ev.endClipTimeSec + 2.0,
    )?.id ?? null;

  return (
    <div className="space-y-5">
      {/* Header + Set Selector */}
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div>
          <div className="flex items-center gap-2 text-xs font-mono text-slate-400">
            <span>{match.division}</span>
            <span>·</span>
            <span>{match.date}</span>
            <span>·</span>
            <span>{match.venue}</span>
          </div>
          <h1 className="text-2xl font-bold text-white mt-0.5">{match.title} — Film Room</h1>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <a
            href={match.originalVideoUrl}
            target="_blank"
            rel="noreferrer"
            className="inline-flex items-center gap-1.5 rounded-lg border border-slate-700 bg-slate-900 px-3 py-2 text-xs font-medium text-slate-200 hover:bg-slate-800 transition-colors"
          >
            <ExternalLink className="h-3.5 w-3.5 text-amber-400" aria-hidden="true" />
            Original Un-Annotated Video (Google Drive)
          </a>
        </div>
      </div>

      {/* Horizontal Set Picker */}
      <div
        role="navigation"
        aria-label="Select set"
        className="flex items-center gap-2 overflow-x-auto pb-1.5 thin-scroll"
      >
        {match.sets.map((s) => {
          const active = s.setNum === currentSet.setNum;
          const nt = teamMap.get(s.nearTeamId)!;
          const stA = s.teamStats[match.teamAId];
          const stB = s.teamStats[match.teamBId];
          return (
            <button
              key={s.setNum}
              type="button"
              onClick={() => handleSelectSet(s.setNum)}
              aria-current={active ? "true" : undefined}
              className={`shrink-0 rounded-xl border px-3 py-2 text-left transition-colors ${
                active
                  ? "border-amber-400 bg-amber-400/15 text-white"
                  : "border-slate-800 bg-slate-900/70 text-slate-300 hover:border-slate-700 hover:bg-slate-900"
              }`}
            >
              <div className="flex items-center justify-between gap-3 text-xs font-bold">
                <span>Set {String(s.setNum).padStart(2, "0")}</span>
                <span className="font-mono text-[10px] text-slate-400">H{s.half}</span>
              </div>
              <div className="mt-0.5 text-[11px] font-mono text-slate-400">
                {nt.short} near · {stA.hits}-{stB.hits} H
              </div>
            </button>
          );
        })}
      </div>

      {/* Main Split: Video + Synced Event Feed */}
      <div className="grid xl:grid-cols-12 gap-5 items-start">
        {/* Left: Video Player + Controls + Momentum Chart */}
        <div className="xl:col-span-8 space-y-4">
          <div className="rounded-2xl border border-slate-800 bg-black overflow-hidden shadow-2xl">
            <div className="relative aspect-video bg-slate-950">
              {videoError ? (
                <div className="absolute inset-0 flex flex-col items-center justify-center p-6 text-center space-y-3">
                  <Film className="h-10 w-10 text-slate-600" aria-hidden="true" />
                  <div className="text-sm font-semibold text-slate-200">
                    Overlay video not available yet for Set {String(currentSet.setNum).padStart(2, "0")}
                  </div>
                  <p className="text-xs text-slate-400 max-w-md">
                    Expected <code className="text-amber-300">{videoSrc}</code>. If running in
                    production, configure <code className="text-amber-300">VITE_VIDEO_BASE_URL</code>{" "}
                    to your GCP Cloud Storage bucket or watch the original video on Google Drive.
                  </p>
                  <button
                    type="button"
                    onClick={() => setVideoError(false)}
                    className="inline-flex items-center gap-1.5 rounded-lg border border-slate-700 bg-slate-800 px-3 py-1.5 text-xs text-slate-200 hover:bg-slate-700"
                  >
                    <RotateCcw className="h-3.5 w-3.5" aria-hidden="true" /> Retry
                  </button>
                </div>
              ) : (
                <video
                  key={videoSrc}
                  ref={videoRef}
                  src={videoSrc}
                  controls
                  playsInline
                  preload="metadata"
                  onError={() => setVideoError(true)}
                  onLoadedMetadata={() => {
                    const v = videoRef.current;
                    if (!v) return;
                    v.playbackRate = playbackRate;
                    if (pendingSeekRef.current !== null) {
                      v.currentTime = pendingSeekRef.current;
                      pendingSeekRef.current = null;
                      v.play().catch(() => {});
                    }
                  }}
                  onTimeUpdate={(e) => setCurrentClipSec(e.currentTarget.currentTime)}
                  className="h-full w-full object-contain"
                />
              )}
            </div>

            {/* Film Room Toolbar */}
            <div className="border-t border-slate-800 bg-slate-900/95 px-4 py-2.5 flex flex-wrap items-center justify-between gap-3 text-xs">
              <div className="flex flex-wrap items-center gap-2">
                <button
                  type="button"
                  onClick={() => seekAndPlay(currentClipSec - 2)}
                  className="inline-flex items-center gap-1 rounded-md border border-slate-700 bg-slate-800 px-2.5 py-1.5 text-slate-200 hover:bg-slate-700"
                >
                  <Rewind className="h-3.5 w-3.5" aria-hidden="true" /> -2s
                </button>
                <button
                  type="button"
                  onClick={() => seekAndPlay(currentClipSec + 2)}
                  className="inline-flex items-center gap-1 rounded-md border border-slate-700 bg-slate-800 px-2.5 py-1.5 text-slate-200 hover:bg-slate-700"
                >
                  +2s <FastForward className="h-3.5 w-3.5" aria-hidden="true" />
                </button>
                <div className="inline-flex items-center rounded-md border border-slate-700 bg-slate-950 p-0.5">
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

              <div className="flex items-center gap-3">
                <span className="font-mono text-slate-400">
                  Clip {formatMmSsPrecise(currentClipSec)} · Match{" "}
                  {formatMmSs(currentSet.startSec + currentClipSec)}
                </span>
                <button
                  type="button"
                  onClick={startReel}
                  disabled={filteredEvents.length === 0}
                  className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 font-semibold transition-colors disabled:opacity-40 ${
                    reelMode
                      ? "bg-emerald-500 text-slate-950 hover:bg-emerald-400"
                      : "bg-amber-400/15 border border-amber-400/40 text-amber-300 hover:bg-amber-400/25"
                  }`}
                >
                  {reelMode ? (
                    <>
                      <Pause className="h-3.5 w-3.5" aria-hidden="true" /> Stop Reel ({reelIndex + 1}/
                      {filteredEvents.length})
                    </>
                  ) : (
                    <>
                      <ListVideo className="h-3.5 w-3.5" aria-hidden="true" /> Play Filtered Reel (
                      {filteredEvents.length})
                    </>
                  )}
                </button>
              </div>
            </div>
          </div>

          {/* Live Momentum Chart */}
          <MomentumChart
            setData={currentSet}
            teamA={teamA}
            teamB={teamB}
            currentClipSec={currentClipSec}
            onSeekClip={seekAndPlay}
          />

          {/* Verified Starting Lineups (Near OCR + Optional Verified Far) */}
          <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-3.5 space-y-2.5 text-xs">
            <div className="flex flex-wrap items-center gap-2">
              <span className="font-semibold text-slate-300 mr-1">
                {nearTeam.name} Near Lineup (OCR):
              </span>
              {currentSet.nearLineup.map((lp) => (
                <Link
                  key={lp.playerId}
                  to={`/players/${lp.playerId}`}
                  className="inline-flex items-center gap-1.5 rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1 text-slate-200 hover:border-amber-400/60 hover:text-amber-200 transition-colors"
                >
                  <span className="font-mono text-amber-400">#{lp.jersey}</span>
                  <span>{lp.name}</span>
                </Link>
              ))}
            </div>
            {(currentSet.farLineup?.length ?? 0) > 0 && (
              <div className="flex flex-wrap items-center gap-2 pt-2 border-t border-slate-800/80">
                <span className="font-semibold text-slate-300 mr-1">
                  {teamMap.get(currentSet.farTeamId)?.name} Far Lineup (Verified):
                </span>
                {currentSet.farLineup!.map((lp) => (
                  <Link
                    key={lp.playerId}
                    to={`/players/${lp.playerId}`}
                    className="inline-flex items-center gap-1.5 rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1 text-slate-200 hover:border-amber-400/60 hover:text-amber-200 transition-colors"
                  >
                    <span className="font-mono text-amber-400">#{lp.jersey}</span>
                    <span>{lp.name}</span>
                  </Link>
                ))}
              </div>
            )}
          </div>
        </div>

        {/* Right: Synced Filterable Play-by-Play Feed */}
        <aside className="xl:col-span-4 rounded-2xl border border-slate-800 bg-slate-900/60 flex flex-col xl:max-h-[760px]">
          <div className="p-4 border-b border-slate-800 space-y-3">
            <div className="flex items-center justify-between">
              <h2 className="font-semibold text-white text-sm">
                Set {String(currentSet.setNum).padStart(2, "0")} Plays ({filteredEvents.length}/
                {setEvents.length})
              </h2>
              {(teamFilter !== "all" || playerFilter !== "all" || resultFilter !== "all") && (
                <button
                  type="button"
                  onClick={() => {
                    setTeamFilter("all");
                    setPlayerFilter("all");
                    setResultFilter("all");
                  }}
                  className="text-xs text-amber-300 hover:text-amber-200"
                >
                  Clear filters
                </button>
              )}
            </div>

            <div className="grid grid-cols-3 gap-2 text-xs">
              <select
                aria-label="Filter by team"
                value={teamFilter}
                onChange={(e) => setTeamFilter(e.target.value)}
                className="rounded-lg border border-slate-700 bg-slate-950 px-2 py-1.5 text-slate-200"
              >
                <option value="all">All Teams</option>
                <option value={teamA.id}>{teamA.name}</option>
                <option value={teamB.id}>{teamB.name}</option>
              </select>

              <select
                aria-label="Filter by result"
                value={resultFilter}
                onChange={(e) => setResultFilter(e.target.value)}
                className="rounded-lg border border-slate-700 bg-slate-950 px-2 py-1.5 text-slate-200"
              >
                <option value="all">All Results</option>
                {(["Hit", "Block", "Catch", "Miss"] as EventResult[]).map((r) => (
                  <option key={r} value={r}>
                    {r}
                  </option>
                ))}
              </select>

              <select
                aria-label="Filter by tracked player"
                value={playerFilter}
                onChange={(e) => setPlayerFilter(e.target.value)}
                className="rounded-lg border border-slate-700 bg-slate-950 px-2 py-1.5 text-slate-200"
              >
                <option value="all">All Players</option>
                {[...currentSet.nearLineup, ...(currentSet.farLineup ?? [])].map((lp) => (
                  <option key={lp.playerId} value={lp.playerId}>
                    #{lp.jersey} {lp.name}
                  </option>
                ))}
              </select>
            </div>
          </div>

          <div className="flex-1 overflow-y-auto divide-y divide-slate-800/70 thin-scroll">
            {filteredEvents.length === 0 ? (
              <div className="p-8 text-center text-xs text-slate-400">
                No throws match these filters in Set {currentSet.setNum}.
              </div>
            ) : (
              filteredEvents.map((ev: ThrowEvent, idx: number) => {
                const isActive = ev.id === activeEventId || (reelMode && idx === reelIndex);
                const team = teamMap.get(ev.teamId)!;
                const meta = RESULT_META[ev.result];
                return (
                  <button
                    key={ev.id}
                    type="button"
                    onClick={() => {
                      setReelMode(false);
                      seekAndPlay(Math.max(0, ev.clipTimeSec - 2.0));
                    }}
                    className={`w-full text-left px-4 py-3 flex items-center justify-between gap-3 transition-colors ${
                      isActive
                        ? "bg-amber-400/15 border-l-2 border-amber-400"
                        : "hover:bg-slate-800/60 border-l-2 border-transparent"
                    }`}
                  >
                    <div className="min-w-0 space-y-0.5">
                      <div className="flex items-center gap-2 text-xs">
                        <span
                          className="h-2 w-2 rounded-full shrink-0"
                          style={{ backgroundColor: team.primaryHex }}
                        />
                        <span className="font-mono text-slate-400">{formatMmSs(ev.timeSec)}</span>
                        <span className="font-semibold text-white truncate">
                          {ev.throwerName}
                        </span>
                        <span className="text-slate-500">-&gt;</span>
                        <span className="text-slate-300 truncate">{ev.targetName || "?"}</span>
                      </div>
                      <div className="flex items-center gap-2 text-[11px] font-mono text-slate-500 pl-4">
                        <span>clip {formatMmSsPrecise(ev.clipTimeSec)}</span>
                        <span>·</span>
                        <span>{ev.peakSpeedMps.toFixed(0)} m/s</span>
                      </div>
                    </div>

                    <div className="flex items-center gap-2 shrink-0">
                      <span
                        className={`rounded-md border px-2 py-0.5 text-[11px] font-semibold ${meta.badge}`}
                      >
                        {ev.result}
                      </span>
                      <Play className="h-3.5 w-3.5 text-slate-500" aria-hidden="true" />
                    </div>
                  </button>
                );
              })
            )}
          </div>
        </aside>
      </div>
    </div>
  );
}
