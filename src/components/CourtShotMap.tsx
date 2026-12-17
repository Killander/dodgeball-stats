import { useState } from "react";
import type { ThrowEvent } from "../types";
import { formatMmSs, RESULT_META } from "../lib/data";

interface CourtShotMapProps {
  events: ThrowEvent[];
  lengthM?: number;
  widthM?: number;
  attackLineOffsetM?: number;
  onSelectEvent?: (ev: ThrowEvent) => void;
  title?: string;
}

export function CourtShotMap({
  events,
  lengthM = 18,
  widthM = 9,
  attackLineOffsetM = 3,
  onSelectEvent,
  title = "2D Court Shot Map",
}: CourtShotMapProps) {
  const [normalized, setNormalized] = useState(true);
  const [showMisses, setShowMisses] = useState(true);
  const [hovered, setHovered] = useState<ThrowEvent | null>(null);

  const visibleEvents = showMisses ? events : events.filter((e) => e.result !== "Miss");

  // SVG coordinate system: horizontal court (X = 0..18 m, Y = 0..9 m) with margin
  const padX = 2.0;
  const padY = 1.6;
  const vbW = lengthM + padX * 2;
  const vbH = widthM + padY * 2;

  const toSvg = (xm: number, ym: number): [number, number] => [xm + padX, ym + padY];

  return (
    <section className="rounded-xl border border-slate-800 bg-slate-900/60 p-4 sm:p-5">
      <div className="flex flex-wrap items-center justify-between gap-3 mb-4">
        <div>
          <h3 className="text-base font-semibold text-slate-100">{title}</h3>
          <p className="text-xs text-slate-400 mt-0.5">
            {normalized
              ? "Attack-normalized (all throws launch from left half -> defend right half). Click any shot to open Film Room."
              : "Physical Bangkok Court 2 coordinates (Far half left, Near half right). Click any shot to open Film Room."}
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2 text-xs">
          <button
            type="button"
            onClick={() => setNormalized((v) => !v)}
            className="px-2.5 py-1.5 rounded-lg border border-slate-700 bg-slate-800/80 text-slate-200 hover:bg-slate-700 transition-colors"
          >
            {normalized ? "View: Normalized L->R" : "View: Physical Court"}
          </button>
          <button
            type="button"
            onClick={() => setShowMisses((v) => !v)}
            className={`px-2.5 py-1.5 rounded-lg border transition-colors ${
              showMisses
                ? "border-slate-700 bg-slate-800/80 text-slate-200"
                : "border-amber-500/40 bg-amber-500/10 text-amber-300"
            }`}
          >
            {showMisses ? "Showing All Throws" : "Highlights Only (H/B/C)"}
          </button>
        </div>
      </div>

      <div className="relative">
        <div className="mx-auto max-w-4xl">
          <svg
            viewBox={`0 0 ${vbW} ${vbH}`}
            className="w-full h-auto max-h-[430px] rounded-lg bg-slate-950 border border-slate-800 select-none"
            role="img"
            aria-label={`${title} showing ${visibleEvents.length} throws`}
          >
          {/* Arena floor */}
          <rect x={0} y={0} width={vbW} height={vbH} fill="#0b1120" />
          {/* Painted WDBF blue court */}
          <rect
            x={padX}
            y={padY}
            width={lengthM}
            height={widthM}
            fill="#1e3a6e"
            stroke="#e2e8f0"
            strokeWidth={0.12}
          />
          {/* Neutral zone tint */}
          <rect
            x={padX + lengthM / 2 - attackLineOffsetM}
            y={padY}
            width={attackLineOffsetM * 2}
            height={widthM}
            fill="#254a8a"
            opacity={0.45}
          />
          {/* Attack lines */}
          <line
            x1={padX + lengthM / 2 - attackLineOffsetM}
            y1={padY}
            x2={padX + lengthM / 2 - attackLineOffsetM}
            y2={padY + widthM}
            stroke="#f59e0b"
            strokeWidth={0.08}
            strokeDasharray="0.35 0.25"
          />
          <line
            x1={padX + lengthM / 2 + attackLineOffsetM}
            y1={padY}
            x2={padX + lengthM / 2 + attackLineOffsetM}
            y2={padY + widthM}
            stroke="#f59e0b"
            strokeWidth={0.08}
            strokeDasharray="0.35 0.25"
          />
          {/* Center line */}
          <line
            x1={padX + lengthM / 2}
            y1={padY}
            x2={padX + lengthM / 2}
            y2={padY + widthM}
            stroke="#38bdf8"
            strokeWidth={0.12}
          />
          {/* Labels */}
          <text x={padX + 0.5} y={padY - 0.55} fill="#94a3b8" fontSize={0.52} fontFamily="monospace">
            {normalized ? "ATTACKING HALF (RELEASE)" : "FAR HALF (0 m)"}
          </text>
          <text
            x={padX + lengthM - 0.5}
            y={padY - 0.55}
            fill="#94a3b8"
            fontSize={0.52}
            fontFamily="monospace"
            textAnchor="end"
          >
            {normalized ? "DEFENDING HALF (IMPACT)" : "NEAR HALF (18 m)"}
          </text>

          {/* Throw vectors: misses underneath, hits/blocks/catches on top */}
          {[...visibleEvents]
            .sort((a, b) => (a.result === "Miss" ? -1 : 1) - (b.result === "Miss" ? -1 : 1))
            .map((ev) => {
              const sM = normalized ? ev.normStartM : ev.startCourtM;
              const eM = normalized ? ev.normEndM : ev.endCourtM;
              const [x1, y1] = toSvg(sM[0], sM[1]);
              const [x2, y2] = toSvg(eM[0], eM[1]);
              const meta = RESULT_META[ev.result];
              const isHov = hovered?.id === ev.id;
              const isMiss = ev.result === "Miss";
              return (
                <g
                  key={ev.id}
                  onMouseEnter={() => setHovered(ev)}
                  onMouseLeave={() => setHovered((cur) => (cur?.id === ev.id ? null : cur))}
                  onClick={() => onSelectEvent?.(ev)}
                  className={onSelectEvent ? "cursor-pointer" : undefined}
                >
                  <line
                    x1={x1}
                    y1={y1}
                    x2={x2}
                    y2={y2}
                    stroke={meta.stroke}
                    strokeWidth={isHov ? 0.18 : isMiss ? 0.05 : 0.1}
                    opacity={isHov ? 1 : isMiss ? 0.3 : 0.78}
                  />
                  <circle
                    cx={x1}
                    cy={y1}
                    r={isHov ? 0.2 : 0.11}
                    fill={meta.dot}
                    opacity={isHov ? 1 : isMiss ? 0.35 : 0.8}
                  />
                  <circle
                    cx={x2}
                    cy={y2}
                    r={isHov ? 0.34 : isMiss ? 0.16 : 0.25}
                    fill={meta.dot}
                    stroke="#020617"
                    strokeWidth={0.06}
                    opacity={isHov ? 1 : isMiss ? 0.55 : 0.95}
                  />
                </g>
              );
            })}
          </svg>
        </div>

        {/* Legend + Hover inspector */}
        <div className="mt-3 flex flex-wrap items-center justify-between gap-3 text-xs">
          <div className="flex flex-wrap items-center gap-4 text-slate-300">
            {(["Hit", "Catch", "Block", "Miss"] as const).map((r) => (
              <span key={r} className="inline-flex items-center gap-1.5">
                <span
                  className="h-2.5 w-2.5 rounded-full inline-block"
                  style={{ backgroundColor: RESULT_META[r].dot }}
                />
                {r} ({events.filter((e) => e.result === r).length})
              </span>
            ))}
          </div>

          <div className="min-h-[1.25rem] font-mono text-slate-300">
            {hovered ? (
              <span>
                Set {String(hovered.setNum).padStart(2, "0")} · {formatMmSs(hovered.timeSec)} ·{" "}
                <strong className="text-white">{hovered.throwerName}</strong> -&gt;{" "}
                {hovered.targetName || "?"} ·{" "}
                <span style={{ color: RESULT_META[hovered.result].dot }}>{hovered.result}</span> (
                {hovered.peakSpeedMps.toFixed(0)} m/s)
              </span>
            ) : (
              <span className="text-slate-500">Hover a vector for play details · Click to watch</span>
            )}
          </div>
        </div>
      </div>
    </section>
  );
}
