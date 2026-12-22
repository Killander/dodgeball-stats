import { useEffect, useRef } from "react";
import { X } from "lucide-react";
import { handleDialogBackdropClick } from "../lib/dialog";

interface MethodologyDialogProps {
  open: boolean;
  onClose: () => void;
}

export function MethodologyDialog({ open, onClose }: MethodologyDialogProps) {
  const ref = useRef<HTMLDialogElement | null>(null);

  useEffect(() => {
    const dialog = ref.current;
    if (!dialog) return;
    if (open && !dialog.open) {
      dialog.showModal();
    } else if (!open && dialog.open) {
      dialog.close("");
    }
  }, [open]);

  return (
    <dialog
      ref={ref}
      id="methodology-dialog"
      closedby="any"
      aria-labelledby="methodology-title"
      onClick={(e) => handleDialogBackdropClick(e, onClose)}
      onClose={(e) => {
        e.currentTarget.returnValue = "";
        onClose();
      }}
      className="m-auto w-[min(92vw,720px)] max-h-[88dvh] overflow-y-auto rounded-2xl border border-slate-700 bg-slate-900 p-0 text-slate-100 shadow-2xl"
    >
      <div className="sticky top-0 z-10 flex items-center justify-between gap-4 border-b border-slate-800 bg-slate-900/95 px-5 py-4 backdrop-blur-sm">
        <div>
          <h1 id="methodology-title" className="text-lg font-bold text-white">
            How Stats Work (Methodology & Caveats)
          </h1>
          <p className="text-xs text-slate-400 mt-0.5">
            Plain-English definitions for DodgeballVision v2.4 metrics
          </p>
        </div>
        <form method="dialog">
          <button
            type="submit"
            autoFocus
            aria-label="Close methodology dialog"
            className="inline-flex h-9 w-9 items-center justify-center rounded-lg border border-slate-700 bg-slate-800 text-slate-300 hover:bg-slate-700 hover:text-white transition-colors"
          >
            <X className="h-4 w-4" aria-hidden="true" />
          </button>
        </form>
      </div>

      <div className="space-y-5 p-5 text-sm leading-relaxed text-slate-300">
        <section className="space-y-2 rounded-xl border border-sky-500/30 bg-sky-950/20 p-4">
          <h2 className="text-sm font-semibold text-sky-300">
            Court Time & Survival %
          </h2>
          <p>
            The clock starts at the opening rush and stops when the set ends. The AI tracks each
            player&apos;s court position on every sampled frame and sums the time they stay inside
            the painted court boundaries.
          </p>
          <ul className="list-disc pl-5 space-y-1 text-slate-300">
            <li>
              <strong>Blink merging:</strong> Brief tracking dropouts (≤ 8 s, e.g. when a player is
              hidden behind a teammate) are merged so they do not falsely look like an exit.
            </li>
            <li>
              <strong>Re-entries:</strong> A player can only start a second stint if a teammate
              catch (or a later tracked throw) corroborates them coming back onto the court.
            </li>
            <li>
              <strong>Survival %:</strong> <code className="text-sky-200">active court time / total set duration</code>.{" "}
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

        <section className="space-y-2">
          <h2 className="text-sm font-semibold text-white">
            Throws, Hits, Blocks, Catches & WDBF Viterbi
          </h2>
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

        <section className="grid gap-3 sm:grid-cols-3">
          <div className="rounded-xl border border-slate-800 bg-slate-950/60 p-3.5">
            <h3 className="text-xs font-semibold uppercase tracking-wide text-amber-300">
              Multi-Ball Sync
            </h3>
            <p className="mt-1.5 text-xs text-slate-300">
              Flags throws by the same team launched within <strong>≤ 0.7 s</strong> of each other
              in the same set, comparing hit % for single vs. synchronized throws.
            </p>
          </div>
          <div className="rounded-xl border border-slate-800 bg-slate-950/60 p-3.5">
            <h3 className="text-xs font-semibold uppercase tracking-wide text-emerald-300">
              Court-Lane Heatmap
            </h3>
            <p className="mt-1.5 text-xs text-slate-300">
              Attack-normalized release positions split across the 9 m court width:{" "}
              <strong>Left (0–3 m)</strong>, <strong>Center (3–6 m)</strong>, and{" "}
              <strong>Right (6–9 m)</strong>.
            </p>
          </div>
          <div className="rounded-xl border border-slate-800 bg-slate-950/60 p-3.5">
            <h3 className="text-xs font-semibold uppercase tracking-wide text-cyan-300">
              Ball Control Share
            </h3>
            <p className="mt-1.5 text-xs text-slate-300">
              Mean fraction of detected balls located on Sweden&apos;s half across 1 s court samples
              during live play (ignoring balls mid-flight).
            </p>
          </div>
        </section>

        <section className="space-y-2 rounded-xl border border-slate-800 bg-slate-950/60 p-4">
          <h2 className="text-sm font-semibold text-white">Review Status Badges</h2>
          <div className="space-y-2 text-xs">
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
              <strong>Half-1 far-side Sweden players</strong> remain unnamed until someone clicks
              their 1–6 rush-lineup card on the <strong>Annotate</strong> page. Court 3 source
              videos are 30 fps frame-doubled, so fast cross-court throws have lower recall until
              tuned on human-annotated sets.
            </p>
          </div>
        </section>
      </div>
    </dialog>
  );
}
