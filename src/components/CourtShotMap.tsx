import { useId, useMemo, useState } from "react";
import type { ThrowEvent } from "../types";
import { formatMmSs, formatPct, RESULT_META } from "../lib/data";

interface CourtShotMapProps {
  events: ThrowEvent[];
  lengthM?: number;
  widthM?: number;
  attackLineOffsetM?: number;
  onSelectEvent?: (ev: ThrowEvent) => void;
  title?: string;
  defaultView?: "auto" | "heatmap" | "arrows";
}

interface ZoneCell {
  id: string;
  col: number;
  row: number;
  depthLabel: string;
  laneLabel: string;
  x: number;
  y: number;
  w: number;
  h: number;
  throws: number;
  hits: number;
  blocks: number;
  catches: number;
  misses: number;
  hitRate: number;
}

const LANE_LABELS = ["Left", "Center", "Right"] as const;
const RELEASE_DEPTH_LABELS = ["Back", "Mid", "Attack"] as const;
const IMPACT_DEPTH_LABELS = ["Attack", "Mid", "Back"] as const;

function zoneFill(cell: ZoneCell, maxHitRate: number): { fill: string; opacity: number } {
  if (cell.throws === 0) return { fill: "#0f172a", opacity: 0.45 };
  if (cell.hits === 0 || maxHitRate <= 0) return { fill: "#1e293b", opacity: 0.72 };
  const ratio = cell.hitRate / maxHitRate;
  if (ratio >= 0.85) return { fill: "#10b981", opacity: 0.82 };
  if (ratio >= 0.6) return { fill: "#059669", opacity: 0.72 };
  if (ratio >= 0.35) return { fill: "#d97706", opacity: 0.7 };
  return { fill: "#92400e", opacity: 0.68 };
}

export function CourtShotMap({
  events,
  lengthM = 18,
  widthM = 9,
  attackLineOffsetM = 3,
  onSelectEvent,
  title = "2D Court Shot Map",
  defaultView = "auto",
}: CourtShotMapProps) {
  const clipId = useId();
  const [viewMode, setViewMode] = useState<"heatmap" | "arrows">(() =>
    defaultView === "heatmap" || (defaultView === "auto" && events.length > 80)
      ? "heatmap"
      : "arrows",
  );
  const [heatmapBasis, setHeatmapBasis] = useState<"release" | "impact">("release");
  const [normalized, setNormalized] = useState(true);
  const [showMisses, setShowMisses] = useState(() => events.length <= 60);
  const [hovered, setHovered] = useState<ThrowEvent | null>(null);
  const [hoveredCell, setHoveredCell] = useState<ZoneCell | null>(null);

  const visibleEvents = showMisses ? events : events.filter((e) => e.result !== "Miss");

  // SVG coordinate system: horizontal court (X = 0..18 m, Y = 0..9 m) with margin
  const padX = 2.0;
  const padY = 1.65;
  const vbW = lengthM + padX * 2;
  const vbH = widthM + padY * 2;
  const halfLen = lengthM / 2;

  const toSvg = (xm: number, ym: number): [number, number] => [xm + padX, ym + padY];

  const { cells, maxHitRate } = useMemo(() => {
    const xMin = heatmapBasis === "release" ? 0 : halfLen;
    const xMax = heatmapBasis === "release" ? halfLen : lengthM;
    const cellW = halfLen / 3;
    const cellH = widthM / 3;
    const depthLabels = heatmapBasis === "release" ? RELEASE_DEPTH_LABELS : IMPACT_DEPTH_LABELS;

    const grid: ZoneCell[] = [];
    for (let col = 0; col < 3; col += 1) {
      for (let row = 0; row < 3; row += 1) {
        grid.push({
          id: `${heatmapBasis}-${col}-${row}`,
          col,
          row,
          depthLabel: depthLabels[col],
          laneLabel: LANE_LABELS[row],
          x: xMin + col * cellW,
          y: row * cellH,
          w: cellW,
          h: cellH,
          throws: 0,
          hits: 0,
          blocks: 0,
          catches: 0,
          misses: 0,
          hitRate: 0,
        });
      }
    }

    for (const ev of events) {
      const pt = heatmapBasis === "release" ? ev.normStartM : ev.normEndM;
      const cx = Math.max(xMin, Math.min(xMax - 0.001, pt[0]));
      const cy = Math.max(0, Math.min(widthM - 0.001, pt[1]));
      const col = Math.min(2, Math.max(0, Math.floor((cx - xMin) / cellW)));
      const row = Math.min(2, Math.max(0, Math.floor(cy / cellH)));
      const cell = grid[col * 3 + row];
      cell.throws += 1;
      if (ev.result === "Hit") cell.hits += 1;
      else if (ev.result === "Block") cell.blocks += 1;
      else if (ev.result === "Catch") cell.catches += 1;
      else cell.misses += 1;
    }

    let maxRate = 0;
    for (const cell of grid) {
      cell.hitRate = cell.throws > 0 ? cell.hits / cell.throws : 0;
      if (cell.throws > 0 && cell.hitRate > maxRate) maxRate = cell.hitRate;
    }
    return { cells: grid, maxHitRate: maxRate };
  }, [events, heatmapBasis, halfLen, lengthM, widthM]);

  return (
    <section className="rounded-xl border border-slate-800 bg-slate-900/60 p-4 sm:p-5">
      <div className="flex flex-wrap items-center justify-between gap-3 mb-4">
        <div>
          <h3 className="text-base font-semibold text-slate-100">{title}</h3>
          <p className="text-xs text-slate-400 mt-0.5">
            {viewMode === "heatmap"
              ? heatmapBasis === "release"
                ? "Attack-normalized 3×3 release zones (where throws launch from). Hover a zone for full breakdown."
                : "Attack-normalized 3×3 impact zones (where throws land). Hover a zone for full breakdown."
              : normalized
                ? "Attack-normalized (all throws launch from left half -> defend right half). Click any shot to open Film Room."
                : "Physical court coordinates (Far half left, Near half right). Click any shot to open Film Room."}
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2 text-xs">
          {/* Primary mode toggle */}
          <div className="inline-flex rounded-lg border border-slate-700 bg-slate-950 p-0.5">
            <button
              type="button"
              onClick={() => {
                setViewMode("heatmap");
                setHovered(null);
              }}
              className={`px-2.5 py-1.5 rounded-md font-semibold transition-colors ${
                viewMode === "heatmap"
                  ? "bg-amber-400 text-slate-950"
                  : "text-slate-300 hover:text-white"
              }`}
            >
              Zone Heatmap
            </button>
            <button
              type="button"
              onClick={() => {
                setViewMode("arrows");
                setHoveredCell(null);
              }}
              className={`px-2.5 py-1.5 rounded-md font-semibold transition-colors ${
                viewMode === "arrows"
                  ? "bg-amber-400 text-slate-950"
                  : "text-slate-300 hover:text-white"
              }`}
            >
              Individual Arrows
            </button>
          </div>

          {viewMode === "heatmap" ? (
            <div className="inline-flex rounded-lg border border-slate-700 bg-slate-950 p-0.5">
              <button
                type="button"
                onClick={() => setHeatmapBasis("release")}
                className={`px-2.5 py-1.5 rounded-md font-medium transition-colors ${
                  heatmapBasis === "release"
                    ? "bg-slate-700 text-white"
                    : "text-slate-400 hover:text-white"
                }`}
              >
                Release Zones
              </button>
              <button
                type="button"
                onClick={() => setHeatmapBasis("impact")}
                className={`px-2.5 py-1.5 rounded-md font-medium transition-colors ${
                  heatmapBasis === "impact"
                    ? "bg-slate-700 text-white"
                    : "text-slate-400 hover:text-white"
                }`}
              >
                Impact Zones
              </button>
            </div>
          ) : (
            <>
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
            </>
          )}
        </div>
      </div>

      {viewMode === "arrows" && visibleEvents.length > 150 && (
        <div className="mb-3 rounded-lg border border-amber-500/30 bg-amber-500/10 px-3 py-2 text-xs text-amber-200">
          Showing {visibleEvents.length} throws — filter by Match, Set, or Player, or switch to{" "}
          <strong>Zone Heatmap</strong> for a cleaner view.
        </div>
      )}

      <div className="relative">
        <div className="mx-auto max-w-4xl">
          <svg
            viewBox={`0 0 ${vbW} ${vbH}`}
            className="w-full h-auto max-h-[450px] rounded-lg bg-slate-950 border border-slate-800 select-none"
            role="img"
            aria-label={`${title} (${viewMode === "heatmap" ? `${heatmapBasis} zone heatmap` : `${visibleEvents.length} arrows`})`}
          >
            <defs>
              <clipPath id={clipId}>
                <rect x={padX - 0.6} y={padY - 0.3} width={lengthM + 1.2} height={widthM + 0.6} />
              </clipPath>
            </defs>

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
              x={padX + halfLen - attackLineOffsetM}
              y={padY}
              width={attackLineOffsetM * 2}
              height={widthM}
              fill="#254a8a"
              opacity={0.45}
            />

            {/* Inactive half dimming in heatmap mode */}
            {viewMode === "heatmap" && (
              <rect
                x={heatmapBasis === "release" ? padX + halfLen : padX}
                y={padY}
                width={halfLen}
                height={widthM}
                fill="#020617"
                opacity={0.55}
              />
            )}

            {/* Attack lines */}
            <line
              x1={padX + halfLen - attackLineOffsetM}
              y1={padY}
              x2={padX + halfLen - attackLineOffsetM}
              y2={padY + widthM}
              stroke="#f59e0b"
              strokeWidth={0.08}
              strokeDasharray="0.35 0.25"
            />
            <line
              x1={padX + halfLen + attackLineOffsetM}
              y1={padY}
              x2={padX + halfLen + attackLineOffsetM}
              y2={padY + widthM}
              stroke="#f59e0b"
              strokeWidth={0.08}
              strokeDasharray="0.35 0.25"
            />
            {/* Center line */}
            <line
              x1={padX + halfLen}
              y1={padY}
              x2={padX + halfLen}
              y2={padY + widthM}
              stroke="#38bdf8"
              strokeWidth={0.12}
            />

            {/* Top labels */}
            <text x={padX + 0.35} y={padY - 0.65} fill="#94a3b8" fontSize={0.5} fontFamily="monospace">
              {viewMode === "heatmap"
                ? heatmapBasis === "release"
                  ? "ATTACKING HALF · RELEASE ZONES"
                  : "ATTACKING HALF"
                : normalized
                  ? "ATTACKING HALF (RELEASE)"
                  : "FAR HALF (0 m)"}
            </text>
            <text
              x={padX + lengthM - 0.35}
              y={padY - 0.65}
              fill="#94a3b8"
              fontSize={0.5}
              fontFamily="monospace"
              textAnchor="end"
            >
              {viewMode === "heatmap"
                ? heatmapBasis === "impact"
                  ? "DEFENDING HALF · IMPACT ZONES"
                  : "DEFENDING HALF"
                : normalized
                  ? "DEFENDING HALF (IMPACT)"
                  : "NEAR HALF (18 m)"}
            </text>

            {/* Heatmap Mode: 3x3 tactical grid on active half */}
            {viewMode === "heatmap" ? (
              <g>
                {cells.map((cell) => {
                  const [sx, sy] = toSvg(cell.x, cell.y);
                  const { fill, opacity } = zoneFill(cell, maxHitRate);
                  const isHov = hoveredCell?.id === cell.id;
                  const cx = sx + cell.w / 2;
                  const cy = sy + cell.h / 2;
                  return (
                    <g
                      key={cell.id}
                      onMouseEnter={() => setHoveredCell(cell)}
                      onMouseLeave={() => setHoveredCell((cur) => (cur?.id === cell.id ? null : cur))}
                      className="cursor-default"
                    >
                      <rect
                        x={sx + 0.08}
                        y={sy + 0.08}
                        width={cell.w - 0.16}
                        height={cell.h - 0.16}
                        rx={0.18}
                        fill={fill}
                        fillOpacity={opacity}
                        stroke={isHov ? "#fef08a" : "#e2e8f0"}
                        strokeOpacity={isHov ? 1 : 0.32}
                        strokeWidth={isHov ? 0.14 : 0.05}
                      />
                      <text
                        x={cx}
                        y={cy - 0.15}
                        fill={cell.throws > 0 ? "#ffffff" : "#64748b"}
                        fontSize={0.78}
                        fontWeight={700}
                        fontFamily="monospace"
                        textAnchor="middle"
                      >
                        {cell.throws > 0 ? formatPct(cell.hitRate) : "—"}
                      </text>
                      <text
                        x={cx}
                        y={cy + 0.52}
                        fill={cell.throws > 0 ? "#e2e8f0" : "#475569"}
                        fontSize={0.44}
                        fontFamily="monospace"
                        textAnchor="middle"
                      >
                        {cell.hits}/{cell.throws} H
                      </text>
                    </g>
                  );
                })}

                {/* Side lane labels */}
                {LANE_LABELS.map((lane, row) => (
                  <text
                    key={lane}
                    x={heatmapBasis === "release" ? padX - 0.3 : padX + lengthM + 0.3}
                    y={padY + (row + 0.5) * (widthM / 3) + 0.16}
                    fill="#94a3b8"
                    fontSize={0.42}
                    fontFamily="monospace"
                    textAnchor={heatmapBasis === "release" ? "end" : "start"}
                  >
                    {lane[0]}
                  </text>
                ))}

                {/* Bottom depth labels */}
                {(heatmapBasis === "release" ? RELEASE_DEPTH_LABELS : IMPACT_DEPTH_LABELS).map(
                  (depth, col) => {
                    const baseX = heatmapBasis === "release" ? 0 : halfLen;
                    return (
                      <text
                        key={depth}
                        x={padX + baseX + (col + 0.5) * (halfLen / 3)}
                        y={padY + widthM + 0.78}
                        fill="#94a3b8"
                        fontSize={0.44}
                        fontFamily="monospace"
                        textAnchor="middle"
                      >
                        {depth}
                      </text>
                    );
                  },
                )}

                {/* Subtle directional hint on inactive half */}
                <text
                  x={padX + (heatmapBasis === "release" ? halfLen + halfLen / 2 : halfLen / 2)}
                  y={padY + widthM / 2 + 0.18}
                  fill="#94a3b8"
                  fillOpacity={0.55}
                  fontSize={0.55}
                  fontFamily="monospace"
                  textAnchor="middle"
                >
                  {heatmapBasis === "release" ? "TARGET HALF →" : "← LAUNCH HALF"}
                </text>
              </g>
            ) : (
              /* Individual Arrows Mode: clipped so out-of-bounds dots never overlap headers */
              <g clipPath={`url(#${clipId})`}>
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
                          opacity={isHov ? 1 : isMiss ? 0.28 : 0.78}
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
              </g>
            )}
          </svg>
        </div>

        {/* Legend + Hover inspector */}
        <div className="mt-3 flex flex-wrap items-center justify-between gap-3 text-xs">
          {viewMode === "heatmap" ? (
            <div className="flex flex-wrap items-center gap-3 text-slate-300">
              <span className="inline-flex items-center gap-1.5">
                <span className="h-2.5 w-2.5 rounded-sm bg-slate-800 border border-slate-600 inline-block" />
                0 hits
              </span>
              <span className="inline-flex items-center gap-1.5">
                <span className="h-2.5 w-2.5 rounded-sm bg-amber-800 inline-block" />
                Low Hit %
              </span>
              <span className="inline-flex items-center gap-1.5">
                <span className="h-2.5 w-2.5 rounded-sm bg-amber-600 inline-block" />
                Mid Hit %
              </span>
              <span className="inline-flex items-center gap-1.5">
                <span className="h-2.5 w-2.5 rounded-sm bg-emerald-500 inline-block" />
                High Hit %
              </span>
              <span className="text-slate-500 font-mono">
                ({events.length} throws total)
              </span>
            </div>
          ) : (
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
          )}

          <div className="min-h-[1.25rem] font-mono text-slate-300">
            {viewMode === "heatmap" ? (
              hoveredCell ? (
                <span>
                  <strong className="text-white">
                    {hoveredCell.laneLabel} {hoveredCell.depthLabel}
                  </strong>{" "}
                  · {hoveredCell.throws} th ·{" "}
                  <span className="text-emerald-400">
                    {hoveredCell.hits} H ({formatPct(hoveredCell.hitRate)})
                  </span>{" "}
                  · {hoveredCell.blocks} B · {hoveredCell.catches} C · {hoveredCell.misses} M
                </span>
              ) : (
                <span className="text-slate-500">
                  Hover a zone for throws, hits, blocks, catches &amp; misses
                </span>
              )
            ) : hovered ? (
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
