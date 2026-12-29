"""Bootstrap a YOLO foam-ball detection dataset from HELD-OUT sets in part1.mp4.

Strictly avoids Set 1 (01:06-03:12) so Kungsholmen_vs_Göteborg_set1.mp4 remains
a clean, zero-leakage test set!

Strategy:
  1. Sample active play windows from held-out sets in PXL_20260426_093957757_part1.mp4:
     - Kungsholmen_vs_Göteborg Set 2 (03:45-06:30) and Set 3 (08:10-13:40)
     - Match 2 Set 1 (27:10-30:40), Set 2 (31:15-34:20), Set 3 (35:05-37:20)
  2. Detect green foam balls using HSV color + morphology + circularity/area filters
     combined with 3-frame temporal motion difference (captures fast blurred flying balls
     that drop in saturation during high-speed motion!).
  3. Restrict search to the active court + airspace ROI (excludes benches/mats/sideline spare balls
     if desired, or keeps all balls visible in the arena).
  4. Save YOLO-format dataset (images resized to 1920x1080 so training at imgsz=1600/1280 is fast
     and disk-light) plus QA contact sheets for visual inspection before training.
"""
from __future__ import annotations

import argparse
import os
import random
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np


# Held-out active intervals in PXL_20260426_093957757_part1.mp4 (seconds)
# Set 1 is 66s..192s -> EXCLUDED completely!
HELDOUT_INTERVALS_SEC = [
    (225, 400),    # Match 1 Set 2
    (490, 820),    # Match 1 Set 3
    (1630, 1840),  # Match 2 Set 1
    (1875, 2060),  # Match 2 Set 2
    (2105, 2240),  # Match 2 Set 3
]


def compute_median_background(video_path: str | Path, num_frames: int = 35) -> np.ndarray:
    """Compute a clean 1920x1080 static median background across the held-out intervals."""
    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 60.0
    ts = np.linspace(HELDOUT_INTERVALS_SEC[0][0], HELDOUT_INTERVALS_SEC[-1][1], num_frames)
    stack = []
    for t in ts:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(t * fps)))
        ret, fr = cap.read()
        if ret:
            stack.append(cv2.resize(fr, (1920, 1080), interpolation=cv2.INTER_AREA))
    cap.release()
    return np.median(np.stack(stack, axis=0), axis=0).astype(np.uint8)


def detect_green_balls_frame(
    frame_1080: np.ndarray,
    bg_1080: np.ndarray | None = None,
    prev_gray: np.ndarray | None = None,
    next_gray: np.ndarray | None = None,
) -> List[Tuple[int, int, int, int, str]]:
    """Detect green foam balls in a 1920x1080 frame.

    Returns list of (x1, y1, x2, y2, kind) where kind is 'static' or 'flying'.
    """
    H, W = frame_1080.shape[:2]
    hsv = cv2.cvtColor(frame_1080, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]

    # Note: Teal jerseys are around H in [80..102], while the foam balls are forest/kelly green
    # around H in [38..72]! Separate cleanly on hue and saturation.
    green_strong = (h >= 36) & (h <= 74) & (s >= 65) & (v >= 40) & (v <= 235)
    if bg_1080 is not None:
        # Remove static green background clutter (outdoor trees through windows, static signs, etc.)
        bg_diff = np.max(cv2.absdiff(frame_1080, bg_1080), axis=2)
        green_strong = green_strong & (bg_diff > 22)
    mask = (green_strong.astype(np.uint8) * 255)

    # Still mask spectator bench mats in bottom-right corner
    mask[760:1080, 1180:1920] = 0

    kernel3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    kernel5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel3)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel5)

    boxes: List[Tuple[int, int, int, int, str]] = []

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for cnt in contours:
        area = cv2.contourArea(cnt)
        # In 1080p: far ball ~12x12 (area ~100), mid ball ~20x20 (area ~300), near ball ~48x48 (area ~1800)
        if area < 45 or area > 4500:
            continue
        x, y, bw, bh = cv2.boundingRect(cnt)
        # Perspective-aware expected ball diameter in 1080p:
        # y=200 -> ~14px, y=310 (center) -> ~20px, y=900 (near) -> ~48px
        cy = y + bh * 0.5
        exp_d = max(10.0, 8.0 + 0.042 * cy)
        if bw < exp_d * 0.45 or bh < exp_d * 0.45:
            continue
        if bw > exp_d * 2.6 or bh > exp_d * 2.6:
            # Could be two touching balls on the center line; split if wide
            if bw > exp_d * 1.65 and bw < exp_d * 2.8 and bh < exp_d * 1.5:
                half_w = bw // 2
                boxes.append((x, y, x + half_w, y + bh, "static"))
                boxes.append((x + half_w, y, x + bw, y + bh, "static"))
            continue

        aspect = bw / max(1.0, float(bh))
        if not (0.45 <= aspect <= 2.2):
            continue

        perim = cv2.arcLength(cnt, True)
        circ = 4 * np.pi * area / (perim * perim + 1e-6)
        if circ < 0.35:
            continue

        pad = max(2, int(round(0.12 * max(bw, bh))))
        boxes.append((max(0, x - pad), max(0, y - pad), min(W - 1, x + bw + pad), min(H - 1, y + bh + pad), "static"))

    # Also catch fast-moving motion-blurred balls via 3-frame difference + looser green check
    if prev_gray is not None and next_gray is not None:
        curr_gray = cv2.cvtColor(frame_1080, cv2.COLOR_BGR2GRAY)
        d1 = cv2.absdiff(curr_gray, prev_gray)
        d2 = cv2.absdiff(curr_gray, next_gray)
        motion = cv2.bitwise_and((d1 > 16).astype(np.uint8) * 255, (d2 > 16).astype(np.uint8) * 255)
        green_loose = (h >= 34) & (h <= 78) & (s >= 42) & (v >= 45)
        m_green = cv2.bitwise_and(motion, green_loose.astype(np.uint8) * 255)
        if bg_1080 is not None:
            bg_diff = np.max(cv2.absdiff(frame_1080, bg_1080), axis=2)
            m_green = cv2.bitwise_and(m_green, (bg_diff > 22).astype(np.uint8) * 255)
        m_green[760:1080, 1180:1920] = 0
        m_green = cv2.morphologyEx(m_green, cv2.MORPH_CLOSE, kernel5)

        cnts, _ = cv2.findContours(m_green, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in cnts:
            area = cv2.contourArea(cnt)
            if area < 35 or area > 4000:
                continue
            x, y, bw, bh = cv2.boundingRect(cnt)
            cy = y + bh * 0.5
            exp_d = max(10.0, 8.0 + 0.042 * cy)
            if max(bw, bh) < exp_d * 0.5 or max(bw, bh) > exp_d * 3.2:
                continue
            # Check overlap with already-found static boxes
            cx, cy_b = x + bw * 0.5, y + bh * 0.5
            dup = False
            for bx1, by1, bx2, by2, _ in boxes:
                if bx1 - 6 <= cx <= bx2 + 6 and by1 - 6 <= cy_b <= by2 + 6:
                    dup = True
                    break
            if not dup:
                pad = max(3, int(round(0.15 * max(bw, bh))))
                boxes.append((max(0, x - pad), max(0, y - pad), min(W - 1, x + bw + pad), min(H - 1, y + bh + pad), "flying"))

    return boxes


def build_dataset(
    video_path: str | Path,
    out_dir: str | Path,
    num_samples: int = 360,
    seed: int = 42,
) -> None:
    rng = random.Random(seed)
    out = Path(out_dir)
    for split in ("train", "val"):
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)
    qa_dir = out / "qa"
    qa_dir.mkdir(parents=True, exist_ok=True)

    bg_1080 = compute_median_background(video_path, num_frames=35)
    print("Computed static median background for clutter removal.")

    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 60.0

    # Sample timestamps across all held-out intervals
    sample_times: List[float] = []
    per_int = num_samples // len(HELDOUT_INTERVALS_SEC)
    for t0, t1 in HELDOUT_INTERVALS_SEC:
        for _ in range(per_int):
            sample_times.append(rng.uniform(t0, t1))
    sample_times.sort()

    kept = 0
    total_static = 0
    total_flying = 0
    qa_tiles = []

    for idx, t_sec in enumerate(sample_times):
        f_mid = int(round(t_sec * fps))
        cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, f_mid - 2))
        ret0, f0 = cap.read()
        ret1, _ = cap.read()
        ret2, f2 = cap.read()
        ret3, _ = cap.read()
        ret4, f4 = cap.read()
        if not (ret0 and ret2 and ret4):
            continue

        im0 = cv2.resize(f0, (1920, 1080), interpolation=cv2.INTER_AREA)
        im2 = cv2.resize(f2, (1920, 1080), interpolation=cv2.INTER_AREA)
        im4 = cv2.resize(f4, (1920, 1080), interpolation=cv2.INTER_AREA)

        g0 = cv2.cvtColor(im0, cv2.COLOR_BGR2GRAY)
        g4 = cv2.cvtColor(im4, cv2.COLOR_BGR2GRAY)
        boxes = detect_green_balls_frame(im2, bg_1080=bg_1080, prev_gray=g0, next_gray=g4)

        # Keep frames with 2..10 detected balls (typical active dodgeball frame has 3..6 visible balls)
        if not (2 <= len(boxes) <= 10):
            continue

        split = "val" if (kept % 6 == 0) else "train"
        stem = f"ball_{kept:04d}_t{int(t_sec):04d}"
        cv2.imwrite(str(out / "images" / split / f"{stem}.jpg"), im2, [int(cv2.IMWRITE_JPEG_QUALITY), 92])

        H, W = im2.shape[:2]
        lines = []
        for x1, y1, x2, y2, kind in boxes:
            xc = ((x1 + x2) * 0.5) / W
            yc = ((y1 + y2) * 0.5) / H
            bw = (x2 - x1) / W
            bh = (y2 - y1) / H
            lines.append(f"0 {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")
            if kind == "static":
                total_static += 1
            else:
                total_flying += 1
        (out / "labels" / split / f"{stem}.txt").write_text("\n".join(lines) + "\n")

        if len(qa_tiles) < 16 and kept % max(1, (num_samples // 24)) == 0:
            vis = im2.copy()
            for x1, y1, x2, y2, kind in boxes:
                col = (0, 255, 0) if kind == "static" else (0, 165, 255)
                cv2.rectangle(vis, (x1, y1), (x2, y2), col, 3)
            cv2.putText(vis, f"{stem} n={len(boxes)}", (16, 48), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (0, 0, 0), 5)
            cv2.putText(vis, f"{stem} n={len(boxes)}", (16, 48), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (0, 255, 255), 2)
            qa_tiles.append(cv2.resize(vis, (640, 360)))

        kept += 1

    cap.release()

    # Write data.yaml for Ultralytics
    yaml_text = (
        f"path: {out.resolve()}\n"
        f"train: images/train\n"
        f"val: images/val\n"
        f"names:\n"
        f"  0: dodgeball\n"
    )
    (out / "data.yaml").write_text(yaml_text)

    # Save QA contact sheet (4x4)
    if qa_tiles:
        while len(qa_tiles) % 4 != 0:
            qa_tiles.append(np.zeros_like(qa_tiles[0]))
        rows = [np.hstack(qa_tiles[i : i + 4]) for i in range(0, len(qa_tiles), 4)]
        cv2.imwrite(str(qa_dir / "bootstrap_qa_sheet.jpg"), np.vstack(rows), [int(cv2.IMWRITE_JPEG_QUALITY), 88])

    print(
        f"Bootstrapped {kept} frames ({total_static} static + {total_flying} flying ball boxes) "
        f"into {out} (QA sheet: {qa_dir / 'bootstrap_qa_sheet.jpg'})"
    )


if __name__ == "__main__":
    _v2 = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--out", default=str(_v2 / "datasets" / "balls_v1"))
    ap.add_argument("--samples", type=int, default=420)
    args = ap.parse_args()
    build_dataset(args.video, args.out, num_samples=args.samples)
