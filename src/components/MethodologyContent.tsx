import { Link } from "react-router-dom";
import { Film, Mic } from "lucide-react";

export function MethodologyContent() {
  return (
    <div className="space-y-5 text-sm leading-relaxed text-slate-300">
      <div className="space-y-1">
        <h2 className="text-xl font-bold text-white">How Stats Work (Methodology &amp; Caveats)</h2>
        <p className="text-xs text-slate-400">
          Plain-English definitions for DodgeballVision v2.4 metrics shown across WC 2026 stats.
        </p>
      </div>

      <section className="space-y-2 rounded-xl border border-sky-500/30 bg-sky-950/20 p-5">
        <h3 className="text-sm font-semibold text-sky-300">Court Time &amp; Survival %</h3>
        <p>
          The clock starts at the opening rush and stops when the set ends. The AI tracks each
          player&apos;s court position on every sampled frame and sums the time they stay inside the
          painted court boundaries.
        </p>
        <ul className="list-disc pl-5 space-y-1.5 text-slate-300">
          <li>
            <strong>Blink merging:</strong> Brief tracking dropouts (≤ 8 s, e.g. when a player is
            hidden behind a teammate) are merged so they do not falsely look like an exit.
          </li>
          <li>
            <strong>Re-entries:</strong> A player can only start a second stint if a teammate catch
            (or a later tracked throw) corroborates them coming back onto the court.
          </li>
          <li>
            <strong>Survival %:</strong>{" "}
            <code className="text-sky-200">active court time / total set duration</code>.{" "}
            <strong>Survived</strong> means still active inside the final 8 s without being the
            final hit player.
          </li>
          <li className="text-amber-200/90">
            <strong>Caveat:</strong> Because this measures when a player physically steps off the
            court rather than the millisecond of impact, court time typically runs ~2–4 s high per
            elimination.
          </li>
        </ul>
      </section>

      <section className="rounded-xl border border-slate-800 bg-slate-900/60 p-5 space-y-2">
        <h3 className="text-sm font-semibold text-white">
          Throws, Hits, Blocks, Catches &amp; WDBF Viterbi
        </h3>
        <p>
          A fine-tuned YOLO11 ball detector paired with 3-tier ByteTrack + motion proposals tracks
          all foam balls at 30–60 fps (green detector on Court 2, dark-navy detector on Courts 1
          &amp; 3). Ballistic arcs crossing the centerline are matched to the releasing player and
          target defender.
        </p>
        <p>
          Outcomes are cross-checked against <strong>WDBF headcount conservation (Viterbi)</strong>:
          active player counts per team can only decrease on hits or increase by one on catches.
          Deflections off a held ball use rebound angle and impact height to separate{" "}
          <strong>Block</strong> vs. <strong>Hit</strong> vs. <strong>Miss</strong>.
        </p>
      </section>

      <section className="grid gap-3 md:grid-cols-3">
        <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-4">
          <h3 className="text-xs font-semibold uppercase tracking-wide text-amber-300">
            Multi-Ball Sync
          </h3>
          <p className="mt-1.5 text-xs text-slate-300 leading-relaxed">
            Flags throws by the same team launched within <strong>≤ 0.7 s</strong> of each other in
            the same set, comparing hit % for single vs. synchronized throws.
          </p>
        </div>
        <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-4">
          <h3 className="text-xs font-semibold uppercase tracking-wide text-emerald-300">
            Court-Lane &amp; Zone Heatmaps
          </h3>
          <p className="mt-1.5 text-xs text-slate-300 leading-relaxed">
            Attack-normalized positions split across the 9 m court width:{" "}
            <strong>Left (0–3 m)</strong>, <strong>Center (3–6 m)</strong>, and{" "}
            <strong>Right (6–9 m)</strong>, and into Back / Mid / Attack depth bands (3 m each) in
            the Shot Map tab.
          </p>
        </div>
        <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-4">
          <h3 className="text-xs font-semibold uppercase tracking-wide text-cyan-300">
            Ball Control Share (Paused)
          </h3>
          <p className="mt-1.5 text-xs text-slate-300 leading-relaxed">
            Temporarily hidden while we calibrate near-court vs. far-court perspective bias (near
            balls appear ~3× larger in pixels than far balls, skewing raw counts toward the near
            side).
          </p>
        </div>
      </section>

      <section className="space-y-3 rounded-xl border border-slate-800 bg-slate-900/60 p-5">
        <h3 className="text-sm font-semibold text-white">Review Status Badges</h3>
        <div className="space-y-2.5 text-xs leading-relaxed">
          <p>
            <span className="inline-flex items-center rounded-full border border-emerald-500/40 bg-emerald-500/15 px-2 py-0.5 font-semibold text-emerald-300 mr-2">
              Verified
            </span>
            Benchmark-checked against timestamped human voice annotations (currently{" "}
            <strong>Sweden vs. England, Foam Men</strong>).
          </p>
          <p>
            <span className="inline-flex items-center rounded-full border border-amber-500/40 bg-amber-500/15 px-2 py-0.5 font-semibold text-amber-300 mr-2">
              Auto-Draft
            </span>
            First automated AI pass with zero manual editing yet. Near-court Sweden jerseys are
            auto-read via RapidOCR + local VLM fallback (~83–100% coverage).{" "}
            <strong>Half-1 far-side Sweden players</strong> remain unnamed until someone confirms
            their 1–6 rush-lineup card on the <strong>Annotate</strong> page. 30 fps frame-doubled
            courts (when enabled) have lower fast-throw recall until tuned on human-annotated sets.
          </p>
        </div>
      </section>

      <section className="space-y-2 rounded-xl border border-slate-800 bg-slate-900/60 p-5">
        <h3 className="text-sm font-semibold text-white">How to Flag Mistakes or Improve Data</h3>
        <p className="text-xs text-slate-300 leading-relaxed">
          Spot a misattributed player, missed hit, or wrong outcome? You can submit timestamped
          corrections directly from two places:
        </p>
        <div className="flex flex-wrap gap-3 pt-1 text-xs">
          <Link
            to="/film"
            className="inline-flex items-center gap-1.5 rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 font-semibold text-amber-300 hover:border-amber-400/60 hover:text-amber-200"
          >
            <Film className="h-3.5 w-3.5" aria-hidden="true" />
            Film Room → &ldquo;Flag / Fix This Moment&rdquo;
          </Link>
          <Link
            to="/annotate"
            className="inline-flex items-center gap-1.5 rounded-lg border border-sky-500/35 bg-sky-950/40 px-3 py-2 font-semibold text-sky-200 hover:bg-sky-900/50"
          >
            <Mic className="h-3.5 w-3.5" aria-hidden="true" />
            Annotate → Voice notes &amp; far-side lineups
          </Link>
        </div>
      </section>
    </div>
  );
}
