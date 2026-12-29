"""Bootstrap a zero-leakage multi-gym YOLO foam-ball dataset (Kungsholmen + Bangkok Court 2).

Uses TWO held-out Bangkok Court 2 matches (Hong Kong vs Nepal, Singapore vs Wales) that share
the exact same royal-blue floor, camera truss, and green WDBF foam balls as Sweden vs England,
with ZERO frames from Sweden vs England (and zero frames from Kungsholmen Set 1).

Combines freshly bootstrapped Bangkok frames with the cleaned Kungsholmen balls_v1 dataset
into v2/datasets/balls_v2_multigym/ so ONE unified YOLO11s model works across both gyms!
"""
from __future__ import annotations

import argparse
import random
import shutil
import subprocess
from pathlib import Path
from typing import List, Tuple

import cv2
import imageio_ffmpeg
import numpy as np

from court import CourtGeometry
from paths import get_videos_dir

_VIDEOS_DIR = get_videos_dir()
BANGKOK_SOURCES = [
    (
        "hk_nep",
        str(_VIDEOS_DIR / "Dodgeball Live" / "Foam" / "Men" / "Hong Kong vs Nepal [Foam Men] [cV1o1ogTDTY].mp4"),
        [(180, 1050), (1400, 2400)],
    ),
    (
        "sgp_wal",
        str(_VIDEOS_DIR / "Dodgeball Live" / "Foam" / "Men" / "Singapore vs Wales [Foam Men].mp4"),
        [(200, 1150), (1500, 2650)],
    ),
]


def grab_triplet_ffmpeg(ff: str, video_path: str, t_sec: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Fast keyframe-seeking grab of 5 consecutive 1080p frames (returns f0, f2, f4)."""
    cmd = [
        ff, "-ss", f"{t_sec:.3f}", "-i", video_path,
        "-frames:v", "5", "-f", "rawvideo", "-pix_fmt", "bgr24", "-v", "error", "-",
    ]
    raw = subprocess.check_output(cmd)
    fb = 1920 * 1080 * 3
    if len(raw) < 5 * fb:
        return None
    f0 = np.frombuffer(raw[0:fb], dtype=np.uint8).reshape((1080, 1920, 3)).copy()
    f2 = np.frombuffer(raw[2 * fb : 3 * fb], dtype=np.uint8).reshape((1080, 1920, 3)).copy()
    f4 = np.frombuffer(raw[4 * fb : 5 * fb], dtype=np.uint8).reshape((1080, 1920, 3)).copy()
    return f0, f2, f4


def compute_median_bg_ffmpeg(ff: str, video_path: str, t_min: float, t_max: float, n: int = 29) -> np.ndarray:
    ts = np.linspace(t_min, t_max, n)
    stack = []
    fb = 1920 * 1080 * 3
    for t in ts:
        cmd = [
            ff, "-ss", f"{t:.2f}", "-i", video_path,
            "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "bgr24", "-v", "error", "-",
        ]
        raw = subprocess.check_output(cmd)
        if len(raw) == fb:
            stack.append(np.frombuffer(raw, dtype=np.uint8).reshape((1080, 1920, 3)).copy())
    return np.median(np.stack(stack, axis=0), axis=0).astype(np.uint8)


def build_court2_roi_mask(court: CourtGeometry) -> np.ndarray:
    """Mask covering Bangkok Court 2 + sidelines + upper airspace, excluding adjacent Court 1."""
    # Expanded floor polygon in meters: X in [-1.8, 20.0], Y in [-1.6, 11.2]
    pts_m = [(-1.8, -1.6), (-1.8, 11.2), (20.0, 11.2), (20.0, -1.6)]
    poly = [court.m_to_px1080(xm, ym) for xm, ym in pts_m]
    # Also lift the far edge upward by 210px for high lobbed/flying balls above the court!
    air_poly = [
        (poly[0][0], max(0.0, poly[0][1] - 160.0)),
        (poly[1][0], max(0.0, poly[1][1] - 200.0)),
        (poly[2][0] + 80.0, min(1079.0, poly[2][1] + 40.0)),
        (poly[3][0] - 80.0, min(1079.0, poly[3][1] + 40.0)),
    ]
    all_pts = np.array(poly + air_poly, dtype=np.float32)
    hull = cv2.convexHull(all_pts).astype(np.int32)
    mask = np.zeros((1080, 1920), dtype=np.uint8)
    cv2.fillPoly(mask, [hull], 255)
    return mask


def detect_bangkok_green_balls(
    frame: np.ndarray,
    bg: np.ndarray,
    roi_mask: np.ndarray,
    prev_gray: np.ndarray,
    next_gray: np.ndarray,
) -> List[Tuple[int, int, int, int, str]]:
    """Detect static + fast-flying green foam balls on Bangkok Court 2."""
    H, W = frame.shape[:2]
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]

    # Static background difference removes all stationary arena signs/bags/markers
    bg_diff = np.max(cv2.absdiff(frame, bg), axis=2)

    # Green foam balls on royal-blue floor (blue floor has H in [100..122], green balls H in [38..84])
    green_strong = (h >= 38) & (h <= 84) & (s >= 55) & (v >= 40) & (v <= 240) & (bg_diff > 20)
    mask = cv2.bitwise_and((green_strong.astype(np.uint8) * 255), roi_mask)

    k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    k5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k3)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k5)

    boxes: List[Tuple[int, int, int, int, str]] = []
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < 36 or area > 3200:
            continue
        x, y, bw, bh = cv2.boundingRect(cnt)
        cy = y + bh * 0.5
        # Bangkok Court 2 perspective diameter: y=260 -> ~13px, y=450 -> ~18px, y=950 -> ~32px
        exp_d = max(9.0, 6.0 + 0.028 * cy)
        if bw < exp_d * 0.42 or bh < exp_d * 0.42:
            continue
        if bw > exp_d * 2.5 or bh > exp_d * 2.5:
            # Split touching balls on centerline if roughly 2x1
            if bw > exp_d * 1.65 and bw < exp_d * 2.8 and bh < exp_d * 1.55:
                hw = bw // 2
                boxes.append((x, y, x + hw, y + bh, "static"))
                boxes.append((x + hw, y, x + bw, y + bh, "static"))
            continue
        aspect = bw / max(1.0, float(bh))
        if not (0.45 <= aspect <= 2.3):
            continue
        perim = cv2.arcLength(cnt, True)
        circ = 4.0 * np.pi * area / (perim * perim + 1e-6)
        if circ < 0.36:
            continue
        pad = max(2, int(round(0.14 * max(bw, bh))))
        boxes.append((max(0, x - pad), max(0, y - pad), min(W - 1, x + bw + pad), min(H - 1, y + bh + pad), "static"))

    # 3-frame motion difference for fast motion-blurred flying balls!
    curr_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    d1 = cv2.absdiff(curr_gray, prev_gray)
    d2 = cv2.absdiff(curr_gray, next_gray)
    motion = cv2.bitwise_and((d1 > 14).astype(np.uint8) * 255, (d2 > 14).astype(np.uint8) * 255)
    green_loose = (h >= 34) & (h <= 88) & (s >= 35) & (v >= 40) & (bg_diff > 18)
    m_green = cv2.bitwise_and(motion, (green_loose.astype(np.uint8) * 255))
    m_green = cv2.bitwise_and(m_green, roi_mask)
    m_green = cv2.morphologyEx(m_green, cv2.MORPH_CLOSE, k5)

    cnts, _ = cv2.findContours(m_green, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for cnt in cnts:
        area = cv2.contourArea(cnt)
        if area < 28 or area > 3200:
            continue
        x, y, bw, bh = cv2.boundingRect(cnt)
        cy = y + bh * 0.5
        exp_d = max(9.0, 6.0 + 0.028 * cy)
        if max(bw, bh) < exp_d * 0.48 or max(bw, bh) > exp_d * 3.4:
            continue
        cx, cy_b = x + bw * 0.5, y + bh * 0.5
        if any(bx1 - 6 <= cx <= bx2 + 6 and by1 - 6 <= cy_b <= by2 + 6 for bx1, by1, bx2, by2, _ in boxes):
            continue
        pad = max(3, int(round(0.16 * max(bw, bh))))
        boxes.append((max(0, x - pad), max(0, y - pad), min(W - 1, x + bw + pad), min(H - 1, y + bh + pad), "flying"))

    return boxes


def build_multigym_dataset(
    court_json: str | Path,
    v1_dir: str | Path,
    out_dir: str | Path,
    samples_per_video: int = 240,
    seed: int = 123,
) -> None:
    rng = random.Random(seed)
    ff = imageio_ffmpeg.get_ffmpeg_exe()
    court = CourtGeometry.from_json(court_json)
    roi_mask = build_court2_roi_mask(court)

    out = Path(out_dir)
    if out.exists():
        shutil.rmtree(out)
    for split in ("train", "val"):
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)
    qa_dir = out / "qa"
    qa_dir.mkdir(parents=True, exist_ok=True)

    # 1. Copy cleaned Kungsholmen balls_v1 dataset into balls_v2_multigym
    v1 = Path(v1_dir)
    v1_count = 0
    for split in ("train", "val"):
        for img_p in sorted((v1 / "images" / split).glob("*.jpg")):
            lbl_p = v1 / "labels" / split / (img_p.stem + ".txt")
            shutil.copy2(img_p, out / "images" / split / f"kh_{img_p.name}")
            if lbl_p.exists():
                shutil.copy2(lbl_p, out / "labels" / split / f"kh_{lbl_p.name}")
            v1_count += 1
    print(f"Copied {v1_count} cleaned Kungsholmen frames from {v1}")

    # 2. Bootstrap Bangkok Court 2 frames from held-out matches
    kept = 0
    tot_static = 0
    tot_flying = 0
    qa_tiles = []

    for tag, vpath, intervals in BANGKOK_SOURCES:
        print(f"\nProcessing Bangkok source [{tag}]: {Path(vpath).name}")
        bg = compute_median_bg_ffmpeg(ff, vpath, intervals[0][0], intervals[-1][1], n=25)
        sample_ts: List[float] = []
        per_int = samples_per_video // len(intervals)
        for t0, t1 in intervals:
            for _ in range(per_int):
                sample_ts.append(rng.uniform(t0, t1))
        sample_ts.sort()

        src_kept = 0
        for t_sec in sample_ts:
            trip = grab_triplet_ffmpeg(ff, vpath, t_sec)
            if trip is None:
                continue
            f0, f2, f4 = trip
            g0 = cv2.cvtColor(f0, cv2.COLOR_BGR2GRAY)
            g4 = cv2.cvtColor(f4, cv2.COLOR_BGR2GRAY)
            boxes = detect_bangkok_green_balls(f2, bg, roi_mask, g0, g4)
            if not (2 <= len(boxes) <= 9):
                continue

            split = "val" if (kept % 6 == 0) else "train"
            stem = f"bkk_{tag}_{kept:04d}_t{int(t_sec):04d}"
            cv2.imwrite(str(out / "images" / split / f"{stem}.jpg"), f2, [int(cv2.IMWRITE_JPEG_QUALITY), 92])

            H, W = f2.shape[:2]
            lines = []
            for x1, y1, x2, y2, kind in boxes:
                xc = ((x1 + x2) * 0.5) / W
                yc = ((y1 + y2) * 0.5) / H
                bw = (x2 - x1) / W
                bh = (y2 - y1) / H
                lines.append(f"0 {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")
                if kind == "static":
                    tot_static += 1
                else:
                    tot_flying += 1
            (out / "labels" / split / f"{stem}.txt").write_text("\n".join(lines) + "\n")

            if len(qa_tiles) < 16 and src_kept % max(1, (samples_per_video // 12)) == 0:
                vis = f2.copy()
                # Draw ROI contour lightly in cyan
                rc, _ = cv2.findContours(roi_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(vis, rc, -1, (255, 220, 0), 2)
                for x1, y1, x2, y2, kind in boxes:
                    col = (0, 255, 0) if kind == "static" else (0, 165, 255)
                    cv2.rectangle(vis, (x1, y1), (x2, y2), col, 3)
                cv2.putText(vis, f"{stem} n={len(boxes)}", (16, 48), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 0, 0), 5)
                cv2.putText(vis, f"{stem} n={len(boxes)}", (16, 48), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 255, 255), 2)
                qa_tiles.append(cv2.resize(vis, (640, 360)))

            kept += 1
            src_kept += 1
        print(f"  -> Kept {src_kept} Bangkok frames from {tag}")

    yaml_text = (
        f"path: {out.resolve()}\n"
        f"train: images/train\n"
        f"val: images/val\n"
        f"names:\n"
        f"  0: dodgeball\n"
    )
    (out / "data.yaml").write_text(yaml_text)

    if qa_tiles:
        while len(qa_tiles) % 4 != 0:
            qa_tiles.append(np.zeros_like(qa_tiles[0]))
        rows = [np.hstack(qa_tiles[i : i + 4]) for i in range(0, len(qa_tiles), 4)]
        cv2.imwrite(str(qa_dir / "bangkok_bootstrap_qa.jpg"), np.vstack(rows), [int(cv2.IMWRITE_JPEG_QUALITY), 88])

    print(
        f"\nBuilt multi-gym dataset {out}:\n"
        f"  Kungsholmen frames: {v1_count}\n"
        f"  Bangkok frames:     {kept} ({tot_static} static + {tot_flying} flying boxes)\n"
        f"  QA sheet:           {qa_dir / 'bangkok_bootstrap_qa.jpg'}"
    )


if __name__ == "__main__":
    _v2 = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser()
    ap.add_argument("--court", default=str(_v2 / "configs" / "bangkok_court2.json"))
    ap.add_argument("--v1-dir", default=str(_v2 / "datasets" / "balls_v1"))
    ap.add_argument("--out", default=str(_v2 / "datasets" / "balls_v2_multigym"))
    ap.add_argument("--samples-per-video", type=int, default=260)
    args = ap.parse_args()
    build_multigym_dataset(args.court, args.v1_dir, args.out, samples_per_video=args.samples_per_video)
