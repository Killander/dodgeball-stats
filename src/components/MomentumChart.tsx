import type { SetData, TeamInfo } from "../types";
import { formatMmSs } from "../lib/data";

interface MomentumChartProps {
  setData: SetData;
  teamA: TeamInfo;
  teamB: TeamInfo;
  currentClipSec: number;
  onSeekClip: (clipSec: number) => void;
}

export function MomentumChart({
  setData,
  teamA,
  teamB,
  currentClipSec,
  onSeekClip,
}: MomentumChartProps) {
  const pts = setData.momentum;
  const maxT = Math.max(setData.durationSec, pts[pts.length - 1]?.clipSec || 60, 1);

  const W = 720;
  const H = 132;
  const padL = 34;
  const padR = 14;
  const padT = 14;
  const padB = 24;
  const plotW = W - padL - padR;
  const plotH = H - padT - padB;

  const xOf = (t: number) => padL + (Math.min(Math.max(0, t), maxT) / maxT) * plotW;
  const yOf = (n: number) => padT + ((6 - n) / 6) * plotH;

  // Build step-after polyline path
  function stepPath(getter: (p: (typeof pts)[number]) => number): string {
    if (!pts.length) return "";
    const parts: string[] = [`M ${xOf(pts[0].clipSec)} ${yOf(getter(pts[0]))}`];
    for (let i = 1; i < pts.length; i++) {
      const prevY = yOf(getter(pts[i - 1]));
      const curX = xOf(pts[i].clipSec);
      const curY = yOf(getter(pts[i]));
      parts.push(`L ${curX} ${prevY} L ${curX} ${curY}`);
    }
    return parts.join(" ");
  }

  const playX = xOf(currentClipSec);

  return (
    <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-3.5">
      <div className="flex flex-wrap items-center justify-between gap-2 mb-2 text-xs">
        <span className="font-semibold text-slate-200">
          Set {String(setData.setNum).padStart(2, "0")} Headcount Momentum (6v6 -&gt; Finish)
        </span>
        <div className="flex items-center gap-4 text-slate-300">
          <span className="inline-flex items-center gap-1.5">
            <span className="h-2 w-4 rounded-sm inline-block" style={{ backgroundColor: teamA.primaryHex }} />
            {teamA.name}
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span className="h-2 w-4 rounded-sm inline-block" style={{ backgroundColor: teamB.primaryHex }} />
            {teamB.name}
          </span>
        </div>
      </div>

      <svg
        viewBox={`0 0 ${W} ${H}`}
        className="w-full h-auto cursor-pointer select-none"
        role="img"
        aria-label={`Set ${setData.setNum} active player count chart`}
        onClick={(e) => {
          const rect = e.currentTarget.getBoundingClientRect();
          const frac = ((e.clientX - rect.left) / rect.width) * W;
          const t = ((frac - padL) / plotW) * maxT;
          if (t >= 0 && t <= maxT) onSeekClip(Math.max(0, t - 2.0));
        }}
      >
        {[0, 2, 4, 6].map((n) => (
          <g key={n}>
            <line
              x1={padL}
              y1={yOf(n)}
              x2={W - padR}
              y2={yOf(n)}
              stroke="#1e293b"
              strokeWidth={1}
            />
            <text
              x={padL - 8}
              y={yOf(n) + 4}
              fill="#64748b"
              fontSize={10}
              textAnchor="end"
              fontFamily="monospace"
            >
              {n}
            </text>
          </g>
        ))}

        {/* Team step lines */}
        <path d={stepPath((p) => p.teamA)} fill="none" stroke={teamA.primaryHex} strokeWidth={2.4} />
        <path
          d={stepPath((p) => p.teamB)}
          fill="none"
          stroke={teamB.primaryHex}
          strokeWidth={2.2}
          strokeDasharray="5 3"
        />

        {/* Transition markers placed on the team(s) whose active headcount changed */}
        {pts.map((p, i) => {
          if (i === 0 || p.kind === "Start" || p.kind === "End") return null;
          const prev = pts[i - 1];
          const color = p.kind === "Catch" ? "#22d3ee" : "#34d399";
          const aChanged = p.teamA !== prev.teamA;
          const bChanged = p.teamB !== prev.teamB;
          return (
            <g key={i}>
              {(aChanged || !bChanged) && (
                <circle
                  cx={xOf(p.clipSec)}
                  cy={yOf(p.teamA)}
                  r={3.4}
                  fill={color}
                  stroke="#020617"
                  strokeWidth={1}
                />
              )}
              {bChanged && (
                <circle
                  cx={xOf(p.clipSec)}
                  cy={yOf(p.teamB)}
                  r={3.4}
                  fill={color}
                  stroke="#020617"
                  strokeWidth={1}
                />
              )}
            </g>
          );
        })}

        {/* Live playhead */}
        <line x1={playX} y1={padT} x2={playX} y2={H - padB} stroke="#f59e0b" strokeWidth={1.6} />

        {/* Time ticks */}
        {[0, 0.25, 0.5, 0.75, 1].map((f) => {
          const t = f * maxT;
          return (
            <text
              key={f}
              x={xOf(t)}
              y={H - 6}
              fill="#64748b"
              fontSize={10}
              textAnchor={f === 0 ? "start" : f === 1 ? "end" : "middle"}
              fontFamily="monospace"
            >
              {formatMmSs(t)}
            </text>
          );
        })}
      </svg>
    </div>
  );
}
