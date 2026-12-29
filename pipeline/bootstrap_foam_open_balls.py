"""Bootstrap a zero-leakage multi-gym green-ball YOLO dataset (v3: Kungsholmen + Bangkok + Foam Open 2026 Sat C1).

Strictly HOLDS OUT:
  - Foam Open 2026 Finals (_PQqdPWEzv8, a2HMtWKN_Ag)
  - Kungsholmen Set 1
  - Bangkok Sweden vs. England

Intentionally EXCLUDES Saturday Court 2 (d8gaQmt705U, u8gnetTECbs):
  - Court 2 uses red/orange WDBF foam balls. Naive HSV bootstrapping produced ~70% false positives
    on bare skin and red jerseys, and mixing red/orange balls into a single green-ball class risks
    hurting precision on Bangkok England (red jerseys) and Kungsholmen (red jerseys + hardwood).

Source (Saturday prelims, Court 1 green WDBF foam balls):
  - __dS4YRQL94, split across two static intervals ([600..8800], [11500..25500]) around the ~18px
    mid-day horizontal camera shift. Bootstrapped via frozen v2_multigym YOLO (high-conf >= 0.40,
    plus 0.18..0.40 verified by green HSV OR 3-frame motion) with perspective size/aspect filters
    to reject bright-green jerseys while preserving them as hard negatives.

Merges all existing balls_v2_multigym frames (756) with the new Court 1 frames (~83/17 train/val)
into v2/datasets/balls_v3_multigym/ and renders:
  - v2/debug/foam_open_bootstrap_qa.jpg      (16 tiles, 4x4 @ 640x360)
  - v2/debug/foam_open_bootstrap_qa_zoom.jpg (4 tiles,  2x2 @ 960x540)
for mandatory visual inspection BEFORE training.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import random
import shutil
import subprocess
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np
from ultralytics import YOLO

import imageio_ffmpeg
from paths import get_videos_dir

FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()

FOAM_OPEN_DIR = get_videos_dir() / "2026-04 Foam Open 2026 (YouTube)"
C1_VIDEO = FOAM_OPEN_DIR / "Foam Open 2026 ｜ Saturday ｜ Court 1 ｜ Whole Day [__dS4YRQL94].mp4"

# Expanded court + airspace ROI polygon (1920x1080)
C1_ROI_POLY = np.array([[600, 40], [1340, 40], [1890, 1060], [50, 1060]], dtype=np.int32)


def make_poly_mask(poly: np.ndarray) -> np.ndarray:
    mask = np.zeros((1080, 1920), dtype=np.uint8)
    cv2.fillPoly(mask, [poly], 255)
    return mask


def grab_triplet_ffmpeg(
    video_path: Path, t_sec: float
) -> Tuple[float, np.ndarray, np.ndarray, np.ndarray] | None:
    """Fast keyframe-seeking grab of 5 consecutive 1080p frames (returns t_sec, f0, f2, f4)."""
    cmd = [
        FFMPEG, "-ss", f"{t_sec:.3f}", "-i", str(video_path),
        "-frames:v", "5", "-f", "rawvideo", "-pix_fmt", "bgr24", "-v", "error", "-",
    ]
    try:
        raw = subprocess.check_output(cmd)
    except subprocess.CalledProcessError:
        return None
    fb = 1920 * 1080 * 3
    if len(raw) < 5 * fb:
        return None
    f0 = np.frombuffer(raw[0:fb], dtype=np.uint8).reshape((1080, 1920, 3)).copy()
    f2 = np.frombuffer(raw[2 * fb : 3 * fb], dtype=np.uint8).reshape((1080, 1920, 3)).copy()
    f4 = np.frombuffer(raw[4 * fb : 5 * fb], dtype=np.uint8).reshape((1080, 1920, 3)).copy()
    return t_sec, f0, f2, f4


def c1_exp_d(cy: float) -> float:
    """Measured Court 1 green ball diameter vs image Y."""
    return max(10.0, 8.0 + 0.025 * cy)


def detect_c1_green_balls_yolo(
    model: YOLO,
    frame: np.ndarray,
    prev_gray: np.ndarray,
    next_gray: np.ndarray,
    roi_mask: np.ndarray,
) -> Tuple[List[Tuple[int, int, int, int, str]], bool]:
    """Bootstrap Court 1 green balls via v2_multigym YOLO + size/aspect + green-HSV/motion guard.

    Returns (boxes, has_merged_or_ambiguous_double).
    """
    H, W = frame.shape[:2]
    res = model.predict(frame, imgsz=1280, conf=0.18, verbose=False)[0]
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    green_mask = (h >= 34) & (h <= 88) & (s >= 32) & (v >= 40) & (v <= 245)

    curr_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    d1 = cv2.absdiff(curr_gray, prev_gray)
    d2 = cv2.absdiff(curr_gray, next_gray)
    motion_mask = (d1 > 12) & (d2 > 12)

    boxes: List[Tuple[int, int, int, int, str]] = []
    has_merged = False

    for b in res.boxes:
        x1, y1, x2, y2 = [int(round(val)) for val in b.xyxy[0].tolist()]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(W - 1, x2), min(H - 1, y2)
        bw, bh = x2 - x1, y2 - y1
        if bw < 6 or bh < 6:
            continue
        cx, cy = (x1 + x2) * 0.5, (y1 + y2) * 0.5
        if roi_mask[int(cy), int(cx)] == 0:
            continue
        conf = float(b.conf[0])
        exp_d = c1_exp_d(cy)

        # Reject bright-green shirts and oversized false positives cleanly while keeping them as hard negatives
        if max(bw, bh) > exp_d * 2.4 or bh > exp_d * 1.80:
            continue
        if min(bw, bh) < exp_d * 0.42:
            continue
        # Detect merged 2-ball centerline boxes (skip frame rather than poisoning detector labels)
        if bw > exp_d * 1.65:
            has_merged = True
            continue
        aspect = bw / max(1.0, float(bh))
        if not (0.52 <= aspect <= 1.60):
            continue

        if conf >= 0.40:
            boxes.append((x1, y1, x2, y2, "hi"))
        else:
            g_frac = float(np.mean(green_mask[y1:y2, x1:x2]))
            m_frac = float(np.mean(motion_mask[y1:y2, x1:x2]))
            if g_frac >= 0.25 or m_frac >= 0.15:
                boxes.append((x1, y1, x2, y2, "lo"))

    return boxes, has_merged


def frame_motion_energy(
    f0: np.ndarray, f2: np.ndarray, f4: np.ndarray, roi_mask: np.ndarray
) -> float:
    """Rough active-play gate so we skip empty court / lunch breaks."""
    g0 = cv2.cvtColor(f0, cv2.COLOR_BGR2GRAY)
    g2 = cv2.cvtColor(f2, cv2.COLOR_BGR2GRAY)
    g4 = cv2.cvtColor(f4, cv2.COLOR_BGR2GRAY)
    m = ((cv2.absdiff(g2, g0) > 12) & (cv2.absdiff(g2, g4) > 12)) & (roi_mask > 0)
    return float(np.mean(m))


def draw_qa_tile(
    frame: np.ndarray,
    boxes: List[Tuple[int, int, int, int, str]],
    label: str,
    size: Tuple[int, int] = (640, 360),
) -> np.ndarray:
    vis = frame.copy()
    for x1, y1, x2, y2, kind in boxes:
        col = (0, 255, 0) if kind == "hi" else (0, 165, 255)
        cv2.rectangle(vis, (x1, y1), (x2, y2), col, 3)
    cv2.putText(vis, label, (16, 46), cv2.FONT_HERSHEY_SIMPLEX, 1.05, (0, 0, 0), 5)
    cv2.putText(vis, label, (16, 46), cv2.FONT_HERSHEY_SIMPLEX, 1.05, (0, 255, 255), 2)
    return cv2.resize(vis, size)


def write_sample(
    out: Path,
    split: str,
    stem: str,
    frame: np.ndarray,
    boxes: List[Tuple[int, int, int, int, str]],
) -> Tuple[int, int]:
    cv2.imwrite(str(out / "images" / split / f"{stem}.jpg"), frame, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    H, W = frame.shape[:2]
    lines = []
    n_hi = n_lo = 0
    for x1, y1, x2, y2, kind in boxes:
        xc = ((x1 + x2) * 0.5) / W
        yc = ((y1 + y2) * 0.5) / H
        bw = (x2 - x1) / W
        bh = (y2 - y1) / H
        lines.append(f"0 {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")
        if kind == "hi":
            n_hi += 1
        else:
            n_lo += 1
    (out / "labels" / split / f"{stem}.txt").write_text("\n".join(lines) + "\n")
    return n_hi, n_lo


def main() -> None:
    v2 = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser()
    ap.add_argument("--v2-dir", default=str(v2 / "datasets/balls_v2_multigym"))
    ap.add_argument("--v2-model", default=str(v2 / "runs/dodgeball_yolo11s_1280_v2_multigym/weights/best.pt"))
    ap.add_argument("--out", default=str(v2 / "datasets/balls_v3_multigym"))
    ap.add_argument("--qa-out", default=str(v2 / "debug/foam_open_bootstrap_qa.jpg"))
    ap.add_argument("--qa-zoom-out", default=str(v2 / "debug/foam_open_bootstrap_qa_zoom.jpg"))
    ap.add_argument("--per-interval", type=int, default=130)
    ap.add_argument("--max-cands-per-interval", type=int, default=1100)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    out = Path(args.out)
    if out.exists():
        shutil.rmtree(out)
    for split in ("train", "val"):
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)

    # 1. Copy all existing balls_v2_multigym frames unchanged (zero-leakage Kungsholmen + Bangkok split)
    v2_dir = Path(args.v2_dir)
    v2_count = 0
    for split in ("train", "val"):
        for img_p in sorted((v2_dir / "images" / split).glob("*.jpg")):
            lbl_p = v2_dir / "labels" / split / (img_p.stem + ".txt")
            shutil.copy2(img_p, out / "images" / split / img_p.name)
            if lbl_p.exists():
                shutil.copy2(lbl_p, out / "labels" / split / lbl_p.name)
            v2_count += 1
    print(f"Copied {v2_count} existing frames from {v2_dir}", flush=True)

    model = YOLO(args.v2_model)
    c1_roi = make_poly_mask(C1_ROI_POLY)

    # Split around ~18px horizontal camera shift between t=9000s and t=13200s
    c1_intervals = [
        (600.0, 8800.0, args.per_interval),
        (11500.0, 25500.0, args.per_interval),
    ]

    total_new = 0
    c1_hi_tot = c1_lo_tot = 0
    saved_records: List[Tuple[str, str, str, List[Tuple[int, int, int, int, str]]]] = []

    print(f"\nBootstrapping Court 1 (green balls only): {C1_VIDEO.name}", flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        for iv_idx, (t0, t1, target_n) in enumerate(c1_intervals):
            cand_ts = [rng.uniform(t0, t1) for _ in range(args.max_cands_per_interval)]
            iv_kept = 0
            iv_checked = 0
            for start in range(0, len(cand_ts), args.batch_size):
                if iv_kept >= target_n:
                    break
                batch_ts = cand_ts[start : start + args.batch_size]
                results = list(pool.map(lambda t: grab_triplet_ffmpeg(C1_VIDEO, t), batch_ts))
                for item in results:
                    if iv_kept >= target_n:
                        break
                    iv_checked += 1
                    if item is None:
                        continue
                    t_sec, f0, f2, f4 = item
                    if frame_motion_energy(f0, f2, f4, c1_roi) < 0.004:
                        continue
                    g0 = cv2.cvtColor(f0, cv2.COLOR_BGR2GRAY)
                    g4 = cv2.cvtColor(f4, cv2.COLOR_BGR2GRAY)
                    boxes, has_merged = detect_c1_green_balls_yolo(model, f2, g0, g4, c1_roi)
                    n_hi = sum(1 for _, _, _, _, k in boxes if k == "hi")
                    if has_merged or not (4 <= len(boxes) <= 9) or n_hi < 3:
                        continue
                    split = "val" if (total_new % 6 == 0) else "train"
                    stem = f"fo26_c1_{total_new:04d}_t{int(t_sec):05d}"
                    hi, lo = write_sample(out, split, stem, f2, boxes)
                    c1_hi_tot += hi
                    c1_lo_tot += lo
                    saved_records.append((split, stem, f"C1 iv{iv_idx} t={int(t_sec)}s n={len(boxes)} ({hi}h/{lo}l)", boxes))
                    iv_kept += 1
                    total_new += 1
                print(
                    f"  iv{iv_idx} [{t0:.0f}..{t1:.0f}]: checked={iv_checked} kept={iv_kept}/{target_n}",
                    flush=True,
                )
            print(f"  -> interval {iv_idx} done: kept {iv_kept}/{target_n} from {iv_checked} checked", flush=True)

    yaml_text = (
        f"path: {out.resolve()}\n"
        f"train: images/train\n"
        f"val: images/val\n"
        f"names:\n"
        f"  0: dodgeball\n"
    )
    (out / "data.yaml").write_text(yaml_text)

    # Render 16-tile (4x4 @ 640x360) and 4-tile zoom (2x2 @ 960x540) QA sheets evenly across saved records
    qa_out = Path(args.qa_out)
    qa_zoom_out = Path(args.qa_zoom_out)
    qa_out.parent.mkdir(parents=True, exist_ok=True)
    if saved_records:
        idxs16 = np.linspace(0, len(saved_records) - 1, min(16, len(saved_records)), dtype=int).tolist()
        tiles16 = []
        for i in idxs16:
            split, stem, lbl, boxes = saved_records[i]
            img = cv2.imread(str(out / "images" / split / f"{stem}.jpg"))
            tiles16.append(draw_qa_tile(img, boxes, lbl, size=(640, 360)))
        while len(tiles16) < 16:
            tiles16.append(np.zeros((360, 640, 3), dtype=np.uint8))
        rows16 = [np.hstack(tiles16[i : i + 4]) for i in range(0, 16, 4)]
        cv2.imwrite(str(qa_out), np.vstack(rows16), [int(cv2.IMWRITE_JPEG_QUALITY), 88])

        idxs4 = np.linspace(0, len(saved_records) - 1, min(4, len(saved_records)), dtype=int).tolist()
        tiles4 = []
        for i in idxs4:
            split, stem, lbl, boxes = saved_records[i]
            img = cv2.imread(str(out / "images" / split / f"{stem}.jpg"))
            tiles4.append(draw_qa_tile(img, boxes, lbl, size=(960, 540)))
        while len(tiles4) < 4:
            tiles4.append(np.zeros((540, 960, 3), dtype=np.uint8))
        rows4 = [np.hstack(tiles4[i : i + 2]) for i in range(0, 4, 2)]
        cv2.imwrite(str(qa_zoom_out), np.vstack(rows4), [int(cv2.IMWRITE_JPEG_QUALITY), 92])

    n_tr = len(list((out / "images/train").glob("*.jpg")))
    n_va = len(list((out / "images/val").glob("*.jpg")))
    print(
        f"\nBuilt {out}:\n"
        f"  Existing v2 frames: {v2_count}\n"
        f"  New Foam Open C1:   {total_new} ({c1_hi_tot} hi + {c1_lo_tot} lo boxes)\n"
        f"  Total train/val:    {n_tr} / {n_va} ({n_tr + n_va})\n"
        f"  QA sheet (4x4):     {qa_out}\n"
        f"  QA zoom (2x2):      {qa_zoom_out}"
    )


if __name__ == "__main__":
    main()
