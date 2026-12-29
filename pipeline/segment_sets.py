#!/usr/bin/env python3
"""Auto set-segmenter for DodgeballVision v2.

Scans a full match video at ~1 fps with batched YOLO ball detection, projects ball centers
into 2D court meters, counts balls sitting on the centerline (|x_m - L/2| <= 1.35 m), and
detects every opening rush (plateau >= 3 centerline balls lasting >= 2 s -> sharp scatter
drop to <= 1 staying low >= 8 s). Automatically identifies halftime (longest gap >= 180 s
near midpoint -> flips half 1 -> 2 and swaps near_team <-> far_team) and optionally infers
which half Sweden starts on in Half 1 via yellow HSV jersey pixel density.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from ultralytics import YOLO

from court import CourtGeometry


def load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for path in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    ):
        if Path(path).exists():
            return ImageFont.truetype(path, size=size)
    return ImageFont.load_default()


def detect_sweden_side_yellow(frame_1080: np.ndarray, court: CourtGeometry) -> Tuple[str, float, float]:
    """Compare yellow jersey pixel share in near half (x > L/2) vs far half (x < L/2)."""
    hsv = cv2.cvtColor(frame_1080, cv2.COLOR_BGR2HSV)
    yellow = ((hsv[:, :, 0] >= 18) & (hsv[:, :, 0] <= 36) & (hsv[:, :, 1] >= 100) & (hsv[:, :, 2] >= 110)).astype(np.uint8)
    L, W = court.length_m, court.width_m

    def region_score(x0: float, x1: float) -> float:
        pts = np.array([court.m_to_px1080(x, y) for x, y in ((x0, 0.2), (x1, 0.2), (x1, W - 0.2), (x0, W - 0.2))], dtype=np.int32)
        mask = np.zeros((1080, 1920), dtype=np.uint8)
        cv2.fillPoly(mask, [pts], 255)
        # Also include standing torso zone above the baseline (~140 px above far, ~110 px above near)
        pts_up = pts.copy()
        pts_up[:, 1] = np.clip(pts_up[:, 1] - (130 if x0 == 0 else 160), 0, 1079)
        hull = cv2.convexHull(np.vstack([pts, pts_up]))
        cv2.fillPoly(mask, [hull], 255)
        area = max(1, int(cv2.countNonZero(mask)))
        hits = int(cv2.countNonZero(cv2.bitwise_and(yellow * 255, mask)))
        return hits / float(area)

    far_score = region_score(0.0, L / 2.0 - 0.5)
    near_score = region_score(L / 2.0 + 0.5, L)
    return ("near" if near_score >= far_score else "far"), round(near_score, 5), round(far_score, 5)


def extract_centerline_series(
    video_path: Path,
    court: CourtGeometry,
    model_path: Path,
    sample_fps: float = 1.0,
    imgsz: int = 960,
    conf: float = 0.20,
    batch_size: int = 16,
) -> Tuple[List[float], List[int], List[List[Tuple[float, float]]], float, float]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open {video_path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 60.0)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    dur_sec = total_frames / fps
    step_f = max(1, int(round(fps / sample_fps)))

    model = YOLO(str(model_path))
    half_L = court.length_m / 2.0
    times: List[float] = []
    counts: List[int] = []
    balls_px: List[List[Tuple[float, float]]] = []

    buf_f: List[np.ndarray] = []
    buf_t: List[float] = []
    t0 = time.time()

    def flush() -> None:
        if not buf_f:
            return
        results = model.predict(buf_f, imgsz=imgsz, conf=conf, verbose=False)
        for ts, res in zip(buf_t, results):
            n_cl = 0
            c_pts: List[Tuple[float, float]] = []
            if res.boxes is not None and len(res.boxes) > 0:
                xyxy = res.boxes.xyxy.cpu().numpy()
                for b in xyxy:
                    cx = float((b[0] + b[2]) * 0.5)
                    cy = float((b[1] + b[3]) * 0.5)
                    xm, ym = court.px1080_to_m(cx, cy)
                    if abs(xm - half_L) <= 1.35 and -0.5 <= ym <= court.width_m + 0.5:
                        n_cl += 1
                        c_pts.append((cx, cy))
            times.append(round(ts, 2))
            counts.append(n_cl)
            balls_px.append(c_pts)
        buf_f.clear()
        buf_t.clear()

    # Fast sequential grab() loop avoids random-seek overhead on long VP9/H264 streams
    fidx = 0
    while fidx < total_frames:
        if fidx % step_f == 0:
            ok, frm = cap.read()
            if not ok or frm is None:
                break
            im1080 = frm if (frm.shape[1] == 1920 and frm.shape[0] == 1080) else cv2.resize(frm, (1920, 1080), interpolation=cv2.INTER_AREA)
            buf_f.append(im1080)
            buf_t.append(fidx / fps)
            if len(buf_f) >= batch_size:
                flush()
        else:
            if not cap.grab():
                break
        fidx += 1
    flush()
    cap.release()
    print(f"Scanned {len(times)} samples ({dur_sec:.1f}s video) in {time.time() - t0:.1f}s")
    return times, counts, balls_px, fps, dur_sec


def detect_sets_from_series(
    times: List[float],
    counts: List[int],
    dur_sec: float,
    near_h1: str,
    far_h1: str,
) -> List[dict]:
    n = len(times)
    if n < 20:
        return []

    # 1) Identify candidate plateaus where >= 3 centerline balls sit for >= 2 consecutive samples
    plateaus: List[Tuple[int, int, int]] = []  # (i_start, i_end, peak_balls)
    i = 0
    while i < n:
        if counts[i] >= 3:
            j = i
            peak = counts[i]
            gap_ok = 0
            while j + 1 < n:
                if counts[j + 1] >= 3:
                    j += 1
                    peak = max(peak, counts[j])
                    gap_ok = 0
                elif counts[j + 1] == 2 and gap_ok == 0 and j + 2 < n and counts[j + 2] >= 3:
                    # Allow single 1-frame occlusion dip inside a centerline setup plateau
                    j += 2
                    peak = max(peak, counts[j])
                    gap_ok = 1
                else:
                    break
            if (j - i + 1) >= 2:
                plateaus.append((i, j, peak))
            i = j + 1
        else:
            i += 1

    # 2) Keep plateaus followed by a sharp opening-rush scatter drop (<= 1 ball within 4 s, staying low >= 8 s)
    rushes: List[dict] = []
    for i0, i1, peak in plateaus:
        t_p_start, t_p_end = times[i0], times[i1]
        # Look up to 5 s after plateau end for drop to <= 1 ball
        drop_idx = None
        for k in range(i1 + 1, min(n, i1 + 6)):
            if counts[k] <= 1:
                drop_idx = k
                break
        if drop_idx is None:
            continue
        # Verify balls stay off centerline (<= 1 in at least 7 of next 8 samples, and <= 2 always in first 6 s)
        post_win = counts[drop_idx : min(n, drop_idx + 8)]
        if len(post_win) < 5:
            continue
        n_low = sum(1 for c in post_win if c <= 1)
        if n_low < max(4, len(post_win) - 1):
            continue
        if any(c >= 3 for c in post_win[:5]):
            continue

        # Exact rush second = first drop second minus 0.5..1 s (scatter moment)
        rush_sec = int(round(times[drop_idx]))
        rushes.append(
            {
                "plateau_start": int(round(t_p_start)),
                "plateau_end": int(round(t_p_end)),
                "rush_sec": rush_sec,
                "peak_center_balls": int(peak),
                "plateau_len_s": int(round(t_p_end - t_p_start + 1)),
            }
        )

    # 3) Deduplicate candidates closer than 35 s (keep the later valid rush, e.g., after false start / reset)
    dedup: List[dict] = []
    for cand in rushes:
        if dedup and (cand["rush_sec"] - dedup[-1]["rush_sec"]) < 35:
            dedup[-1] = cand
        else:
            dedup.append(cand)

    if not dedup:
        return []

    # 4) Find halftime boundary: longest inter-rush gap >= 330 s (or longest gap >= 180 s outside play) near middle
    halftime_split_idx = None
    if len(dedup) >= 3:
        best_gap = 0
        for k in range(1, len(dedup)):
            # Use gap from previous set's estimated end (plateau_start of next setup - 4)
            # Approximate as inter-rush gap weighted for central position
            gap = dedup[k]["plateau_start"] - dedup[k - 1]["rush_sec"]
            frac = k / float(len(dedup))
            if 0.20 <= frac <= 0.85 and gap >= 360 and gap > best_gap:
                best_gap = gap
                halftime_split_idx = k

    # 5) Compute start/init/end seconds for each set
    sets_out: List[dict] = []
    for idx, r in enumerate(dedup):
        rush_s = r["rush_sec"]
        init_s = max(0, rush_s - 4)
        start_s = max(0, rush_s - 6)

        if idx + 1 < len(dedup):
            nxt = dedup[idx + 1]
            # Look for the earliest sustained rise (>= 3 balls) after rush_s + 20 s and before nxt plateau_start
            raw_end = nxt["plateau_start"] - 4
            # If long gap (halftime / timeout / stoppage), end when balls return to centerline or cap at 340 s
            if (nxt["rush_sec"] - rush_s) > 360:
                cap_end = min(raw_end, rush_s + 340)
                # Search forward from rush+25..cap_end for first sustained >= 3 centerline balls (next setup)
                t_found = None
                for k in range(len(times)):
                    if times[k] < rush_s + 25:
                        continue
                    if times[k] > cap_end:
                        break
                    if counts[k] >= 3 and k + 1 < n and counts[k + 1] >= 3:
                        t_found = int(round(times[k])) - 4
                        break
                end_s = t_found if t_found is not None else min(raw_end, rush_s + 230)
            else:
                end_s = raw_end
        else:
            # Last set of video: cap at 300 s or end of video - 2 s
            end_s = int(min(dur_sec - 2.0, rush_s + 240))
            for k in range(len(times)):
                if times[k] < rush_s + 25:
                    continue
                if counts[k] >= 3 and k + 1 < n and counts[k + 1] >= 3:
                    end_s = int(round(times[k])) - 4
                    break

        end_s = max(rush_s + 15, min(int(dur_sec - 1), end_s))
        half = 2 if (halftime_split_idx is not None and idx >= halftime_split_idx) else 1
        near_t = near_h1 if half == 1 else far_h1
        far_t = far_h1 if half == 1 else near_h1
        conf_lbl = "high" if (r["peak_center_balls"] >= 4 and r["plateau_len_s"] >= 3) else "med"
        sets_out.append(
            {
                "set_num": idx + 1,
                "half": half,
                "start_sec": start_s,
                "init_sec": init_s,
                "rush_sec": rush_s,
                "end_sec": end_s,
                "duration_sec": end_s - start_s,
                "near_team": near_t,
                "far_team": far_t,
                "peak_center_balls": r["peak_center_balls"],
                "plateau_len_s": r["plateau_len_s"],
                "confidence": conf_lbl,
                "notes": f"auto_rush(peak={r['peak_center_balls']}, plat={r['plateau_len_s']}s)",
            }
        )
    return sets_out


def render_qa_sheet(video_path: Path, sets_list: List[dict], times: List[float], balls_px: List[List[Tuple[float, float]]], title: str, out_path: Path) -> None:
    if not sets_list:
        return
    cap = cv2.VideoCapture(str(video_path))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 60.0)
    tw, th, cols, pad, bh = 640, 360, 4, 6, 44
    rows = math.ceil(len(sets_list) / cols)
    canvas = Image.new("RGB", (cols * tw + (cols + 1) * pad, bh + pad + rows * (th + pad)), (16, 20, 26))
    draw = ImageDraw.Draw(canvas)
    draw.rectangle([0, 0, canvas.width, bh], fill=(12, 28, 52))
    draw.text((8, 10), f"{title} — {len(sets_list)} detected sets (init_sec frame + centerline balls)", fill=(255, 220, 80), font=load_font(20))
    f_lbl = load_font(14)

    t_arr = np.array(times)
    for idx, s in enumerate(sets_list):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(s["init_sec"] * fps)))
        ok, frm = cap.read()
        if not ok or frm is None:
            continue
        vis = cv2.resize(frm, (tw, th), interpolation=cv2.INTER_AREA)
        img = Image.fromarray(cv2.cvtColor(vis, cv2.COLOR_BGR2RGB))
        dr = ImageDraw.Draw(img)
        ti = int(np.argmin(np.abs(t_arr - s["init_sec"])))
        sx, sy = tw / 1920.0, th / 1080.0
        for bx, by in balls_px[ti]:
            dr.ellipse([bx * sx - 5, by * sy - 5, bx * sx + 5, by * sy + 5], outline=(40, 255, 90), width=2)
        mm_s, ss_s = divmod(s["rush_sec"], 60)
        mm_e, ss_e = divmod(s["end_sec"], 60)
        bar = f"S{s['set_num']:02d} H{s['half']} | rush {mm_s:02d}:{ss_s:02d} -> {mm_e:02d}:{ss_e:02d} ({s['duration_sec']}s) | near={s['near_team']} | pk={s['peak_center_balls']}"
        dr.rectangle([0, 0, tw, 24], fill=(0, 0, 0))
        dr.text((5, 4), bar, fill=(255, 235, 130) if s["half"] == 1 else (130, 225, 255), font=f_lbl)
        ri, ci = divmod(idx, cols)
        canvas.paste(img, (pad + ci * (tw + pad), bh + pad + ri * (th + pad)))
    cap.release()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, format="JPEG", quality=86)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--court", required=True)
    ap.add_argument("--ball-model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--qa-sheet", required=True)
    ap.add_argument("--opponent", default="Opponent")
    ap.add_argument("--division", default="Foam")
    ap.add_argument("--near-h1", default="")
    ap.add_argument("--far-h1", default="")
    ap.add_argument("--auto-sweden-side", action="store_true")
    ap.add_argument("--sample-fps", type=float, default=1.0)
    ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--conf", type=float, default=0.20)
    args = ap.parse_args()

    vpath = Path(args.video)
    court = CourtGeometry.from_json(args.court)
    times, counts, balls_px, fps, dur_sec = extract_centerline_series(
        vpath, court, Path(args.ball_model), sample_fps=args.sample_fps, imgsz=args.imgsz, conf=args.conf
    )

    near_h1 = args.near_h1 or args.opponent
    far_h1 = args.far_h1 or "Sweden"
    prelim = detect_sets_from_series(times, counts, dur_sec, near_h1, far_h1)

    if args.auto_sweden_side and prelim:
        cap = cv2.VideoCapture(str(vpath))
        sides: List[str] = []
        scores: List[Tuple[float, float]] = []
        for s in prelim:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(s["init_sec"] * fps)))
            ok, frm = cap.read()
            if ok and frm is not None:
                im1080 = frm if (frm.shape[1] == 1920 and frm.shape[0] == 1080) else cv2.resize(frm, (1920, 1080), interpolation=cv2.INTER_AREA)
                sd, ns, fs = detect_sweden_side_yellow(im1080, court)
                sides.append(sd)
                scores.append((ns, fs))
            else:
                sides.append("far")
                scores.append((0.0, 0.0))
        cap.release()

        # Optimal 1D halftime changepoint split: H1 has Sweden on one side, H2 swaps sides
        n_s = len(sides)
        best_acc = -1
        best_cfg = (sides[0], n_s)  # (h1_swe_side, split_idx)
        for h1_side in ("near", "far"):
            h2_side = "far" if h1_side == "near" else "near"
            for split_i in range(1, n_s + 1):
                acc = sum(1 for k in range(split_i) if sides[k] == h1_side) + sum(
                    1 for k in range(split_i, n_s) if sides[k] == h2_side
                )
                if acc > best_acc:
                    best_acc = acc
                    best_cfg = (h1_side, split_i)
        swe_h1_side, split_idx = best_cfg
        print(f"Auto Sweden side per set: {sides}")
        print(f"Optimal halftime split: H1=Sweden {swe_h1_side} (sets 1..{split_idx}), H2=swapped (sets {split_idx+1}..{n_s}) [agree {best_acc}/{n_s}]")
        if swe_h1_side == "near":
            near_h1, far_h1 = "Sweden", args.opponent
        else:
            near_h1, far_h1 = args.opponent, "Sweden"
        for idx, s in enumerate(prelim):
            s["half"] = 1 if idx < split_idx else 2
            s["near_team"] = near_h1 if s["half"] == 1 else far_h1
            s["far_team"] = far_h1 if s["half"] == 1 else near_h1
            s["auto_swe_side_raw"] = sides[idx]
            s["auto_yellow_scores"] = list(scores[idx])

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(prelim, indent=2) + "\n")
    render_qa_sheet(vpath, prelim, times, balls_px, f"{args.division}: Sweden vs {args.opponent}", Path(args.qa_sheet))
    print(f"Detected {len(prelim)} sets -> {args.out} & {args.qa_sheet}")
    for s in prelim:
        print(f"  S{s['set_num']:02d} H{s['half']} {s['start_sec']:4d}..{s['end_sec']:4d}s (rush={s['rush_sec']:4d}s, dur={s['duration_sec']:3d}s) near={s['near_team']} pk={s['peak_center_balls']} ({s['confidence']})")


if __name__ == "__main__":
    main()
