#!/usr/bin/env python3
"""Bootstrap zero-leakage pink/crimson cloth-ball YOLO dataset v2 (Ct 1 + Show Court).

Fixes the two weaknesses found in v1 zero-shot QA on held-out `France vs Sweden [Cloth Mixed]`:
  1. Adds exact non-Sweden Ct 1 (E10/E9 endline 1080p60 h264) matches so the detector sees
     the real Ct 1 camera geometry, left-side pink referees, and bench/bag clutter.
  2. On red-free Ct 1 matches (`Egypt vs Saudi`, `Belgium vs Czechia`, `Czechia vs Japan`),
     disables `person_interior` suppression inside the Ct 1 court trapezoid so held balls
     against white/black/navy jerseys & hands are actually labeled positive!
  3. On red/orange-jersey Ct 1 matches (`Burkina Faso vs Poland`, `Australia vs Netherlands`,
     `Italy vs Spain`), keeps strict `person_interior` suppression and adds up to 15 zero-box
     background hard-negative frames to kill jersey/referee/shoe false positives.

Strictly ZERO frames from `France vs Sweden [Cloth Mixed]` (or any Sweden match).
"""
from __future__ import annotations

import random
import shutil
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from ultralytics import YOLO

from paths import get_pipeline_dir, get_videos_dir

V2_DIR = get_pipeline_dir()
OTHERS_CLOTH = get_videos_dir() / "Dodgeball Live" / "Others" / "Cloth"
COCO_MODEL = V2_DIR / "models" / "yolo11l.pt"
DATASET_DIR = V2_DIR / "datasets" / "balls_bangkok_cloth_pink_v2"
DEBUG_DIR = V2_DIR / "debug" / "wc2026_audit"

# Tight Ct 1 trapezoid ROI covering both y_far=480 and y_far=543 shifts plus airborne throws,
# while excluding left-side pink referees and right-side benches/bags (making them negatives).
CT1_COURT_ROI = [
    (560, 410),
    (1360, 410),
    (1915, 970),
    (1915, 1065),
    (5, 1065),
    (5, 970),
]

SHOW_COURT_ROI = [
    (30, 175),
    (1890, 175),
    (1890, 845),
    (1675, 845),
    (1675, 1020),
    (30, 1020),
]

# Tuple: (tag, relative_path, target_pos_frames, use_person_mask, max_zero_box_neg, roi_poly)
SOURCES = [
    # 1) Ct 1 red-free jersey matches (allow held-ball labeling!)
    ("ct1_egy_ksa", "Men/Egypt vs Saudi Arabia [Cloth Men].mp4", 70, False, 0, CT1_COURT_ROI),
    ("ct1_bel_cze", "Women/Belgium vs Czechia [Cloth Women].mp4", 70, False, 0, CT1_COURT_ROI),
    ("ct1_cze_jpn", "Women/Czechia vs Japan [Cloth Women].mp4", 70, False, 0, CT1_COURT_ROI),
    # 2) Ct 1 red/orange-jersey hard-negative matches (strict person mask + zero-box negatives)
    ("ct1_bfa_pol", "Men/Burkina Faso vs Poland [Cloth Men].mp4", 45, True, 5, CT1_COURT_ROI),
    ("ct1_aus_ned", "Men/Australia vs Netherlands [Cloth Men].mp4", 45, True, 5, CT1_COURT_ROI),
    ("ct1_ita_esp", "Women/Italy vs Spain [Cloth Women].mp4", 50, True, 5, CT1_COURT_ROI),
    # 3) Show-court generalization subset
    ("sc_aus_fra", "Women/Australia vs France [Cloth Women Ro16].mp4", 40, True, 0, SHOW_COURT_ROI),
    ("sc_ita_jpn", "Women/Italy vs Japan [Cloth Women Bronze].mp4", 40, True, 0, SHOW_COURT_ROI),
    ("sc_mas_nir", "Men/Malaysia vs Northern Ireland [Cloth Men Bronze].mp4", 40, True, 0, SHOW_COURT_ROI),
]


def to_1080(frame: np.ndarray) -> np.ndarray:
    if frame.shape[1] == 1920 and frame.shape[0] == 1080:
        return frame
    return cv2.resize(frame, (1920, 1080), interpolation=cv2.INTER_AREA)


def load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for p in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    ):
        if Path(p).exists():
            return ImageFont.truetype(p, size=size)
    return ImageFont.load_default()


def compute_median_bg(video_path: Path, n: int = 25) -> np.ndarray:
    cap = cv2.VideoCapture(str(video_path))
    tot = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    stack = []
    for fidx in np.linspace(int(tot * 0.08), int(tot * 0.92), n, dtype=int):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(fidx))
        ok, frm = cap.read()
        if ok and frm is not None:
            stack.append(to_1080(frm))
    cap.release()
    if not stack:
        raise RuntimeError(f"Could not read frames for median bg: {video_path}")
    return np.median(np.stack(stack, axis=0), axis=0).astype(np.uint8)


def pink_mask_strict(hsv: np.ndarray) -> np.ndarray:
    h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    hue_ok = (h >= 166) | (h <= 2)
    return (hue_ok & (s >= 182) & (v >= 85)).astype(np.uint8)


def pink_mask_motion(hsv: np.ndarray) -> np.ndarray:
    h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    hue_ok = (h >= 163) | (h <= 4)
    return (hue_ok & (s >= 140) & (v >= 75)).astype(np.uint8)


def iou_xyxy(a: Tuple[float, float, float, float], b: Tuple[float, float, float, float]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0:
        return 0.0
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / max(1e-6, ua)


def detect_pink_balls_frame(
    coco_model: YOLO,
    f_prev: np.ndarray,
    f_cur: np.ndarray,
    f_next: np.ndarray,
    bg_1080: np.ndarray,
    roi_mask: np.ndarray,
    use_person_mask: bool,
) -> List[Tuple[float, float, float, float, str]]:
    h_img, w_img = f_cur.shape[:2]
    hsv = cv2.cvtColor(f_cur, cv2.COLOR_BGR2HSV)
    bg_diff = np.max(cv2.absdiff(f_cur, bg_1080), axis=2)

    g_prev = cv2.cvtColor(f_prev, cv2.COLOR_BGR2GRAY)
    g_cur = cv2.cvtColor(f_cur, cv2.COLOR_BGR2GRAY)
    g_next = cv2.cvtColor(f_next, cv2.COLOR_BGR2GRAY)
    mot_diff = np.maximum(cv2.absdiff(g_cur, g_prev), cv2.absdiff(g_cur, g_next))

    coco_conf = 0.10 if not use_person_mask else 0.14
    res = coco_model.predict(f_cur, imgsz=1280, conf=coco_conf, classes=[0, 32], verbose=False)[0]
    person_interior = np.zeros((h_img, w_img), dtype=np.uint8)
    boxes_out: List[Tuple[float, float, float, float, str]] = []

    coco_balls: List[Tuple[float, float, float, float, float]] = []
    if res.boxes is not None and len(res.boxes) > 0:
        xyxy = res.boxes.xyxy.cpu().numpy()
        confs = res.boxes.conf.cpu().numpy()
        clss = res.boxes.cls.cpu().numpy().astype(int)
        for b, cf, cls_id in zip(xyxy, confs, clss):
            x1, y1, x2, y2 = float(b[0]), float(b[1]), float(b[2]), float(b[3])
            bw, bh = x2 - x1, y2 - y1
            if use_person_mask and cls_id == 0 and bw >= 16 and bh >= 30:
                px = bw * 0.10
                py = bh * 0.10
                cv2.rectangle(
                    person_interior,
                    (int(max(0, x1 + px)), int(max(0, y1 + py))),
                    (int(min(w_img - 1, x2 - px)), int(min(h_img - 1, y2 - py))),
                    255,
                    -1,
                )
            elif cls_id == 32:
                coco_balls.append((x1, y1, x2, y2, float(cf)))

    # 1) COCO sports ball verified by crimson-pink HSV + bg_diff
    for x1, y1, x2, y2, cf in coco_balls:
        bw, bh = x2 - x1, y2 - y1
        cx, cy = int(round((x1 + x2) * 0.5)), int(round((y1 + y2) * 0.5))
        if not (0 <= cx < w_img and 0 <= cy < h_img) or roi_mask[cy, cx] == 0:
            continue
        if not (9.0 <= bw <= 52.0 and 9.0 <= bh <= 52.0):
            continue
        if not (0.5 <= bw / max(1.0, bh) <= 2.0):
            continue
        ix1, iy1 = max(0, int(x1)), max(0, int(y1))
        ix2, iy2 = min(w_img, int(x2)), min(h_img, int(y2))
        crop_m = pink_mask_motion(hsv[iy1:iy2, ix1:ix2])
        crop_bg = bg_diff[iy1:iy2, ix1:ix2]
        if crop_m.size == 0:
            continue
        pink_frac_thr = 0.22 if not use_person_mask else 0.25
        bg_thr = 12.0 if not use_person_mask else 14.0
        if float(np.mean(crop_m)) >= pink_frac_thr and float(np.percentile(crop_bg, 80)) >= bg_thr:
            boxes_out.append((x1, y1, x2, y2, "coco"))

    free_mask = (roi_mask > 0) & (person_interior == 0)

    # 2) Static & held crimson-pink blobs (unmasked on red-free Ct 1 sources!)
    m_stat = pink_mask_strict(hsv) & (bg_diff >= 15) & free_mask
    m_stat = cv2.morphologyEx(m_stat.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    m_stat = cv2.morphologyEx(m_stat, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    num, _, stats, _ = cv2.connectedComponentsWithStats(m_stat)
    for i in range(1, num):
        x, y, bw, bh, area = stats[i]
        if not (70 <= area <= 1400):
            continue
        cy = y + bh * 0.5
        exp_d = max(12.0, 9.0 + 0.025 * cy)
        if not (0.55 * exp_d <= max(bw, bh) <= 2.2 * exp_d):
            continue
        aspect = bw / max(1.0, bh)
        if not (0.55 <= aspect <= 1.85):
            continue
        fill = area / max(1.0, bw * bh)
        if fill < 0.44:
            continue
        pad = max(4, int(round(max(bw, bh) * 0.45)))
        rx1, ry1 = max(0, x - pad), max(0, y - pad)
        rx2, ry2 = min(w_img, x + bw + pad), min(h_img, y + bh + pad)
        outer = pink_mask_motion(hsv[ry1:ry2, rx1:rx2]).copy()
        outer[y - ry1 : y - ry1 + bh, x - rx1 : x - rx1 + bw] = 0
        ring_area = max(1, (rx2 - rx1) * (ry2 - ry1) - bw * bh)
        if float(np.sum(outer)) / ring_area > 0.14:
            continue
        cand = (float(x - 2), float(y - 2), float(x + bw + 2), float(y + bh + 2))
        if all(iou_xyxy(cand, (b[0], b[1], b[2], b[3])) < 0.25 for b in boxes_out):
            boxes_out.append((*cand, "hsv"))

    # 3) Motion-blurred airborne crimson-pink blobs
    m_mot = pink_mask_motion(hsv) & (mot_diff >= 16) & (bg_diff >= 13) & free_mask
    m_mot = cv2.morphologyEx(m_mot.astype(np.uint8), cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    m_mot = cv2.morphologyEx(m_mot, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    num, _, stats, _ = cv2.connectedComponentsWithStats(m_mot)
    for i in range(1, num):
        x, y, bw, bh, area = stats[i]
        if not (55 <= area <= 1900):
            continue
        aspect = max(bw, bh) / max(1.0, min(bw, bh))
        if aspect > 3.3:
            continue
        if max(bw, bh) > 74 or min(bw, bh) < 7:
            continue
        fill = area / max(1.0, bw * bh)
        if fill < 0.36:
            continue
        pad = max(4, int(round(max(bw, bh) * 0.40)))
        rx1, ry1 = max(0, x - pad), max(0, y - pad)
        rx2, ry2 = min(w_img, x + bw + pad), min(h_img, y + bh + pad)
        outer = pink_mask_motion(hsv[ry1:ry2, rx1:rx2]).copy()
        outer[y - ry1 : y - ry1 + bh, x - rx1 : x - rx1 + bw] = 0
        ring_area = max(1, (rx2 - rx1) * (ry2 - ry1) - bw * bh)
        if float(np.sum(outer)) / ring_area > 0.18:
            continue
        cand = (float(x - 2), float(y - 2), float(x + bw + 2), float(y + bh + 2))
        if all(iou_xyxy(cand, (b[0], b[1], b[2], b[3])) < 0.25 for b in boxes_out):
            boxes_out.append((*cand, "mot"))

    return boxes_out


def write_qa_sheets(records: List[Tuple[str, np.ndarray, List[Tuple[float, float, float, float, str]]]]) -> None:
    DEBUG_DIR.mkdir(parents=True, exist_ok=True)
    font = load_font(18)
    # Show predominantly Ct 1 red-free & hard-neg frames so we visually verify held balls + pink refs
    ct1_recs = [r for r in records if r[0].startswith("ct1_") and len(r[2]) > 0]
    neg_recs = [r for r in records if len(r[2]) == 0]
    rng = random.Random(2026)
    picks = rng.sample(ct1_recs, min(14, len(ct1_recs))) + rng.sample(neg_recs, min(2, len(neg_recs)))
    if len(picks) < 16:
        rem = [r for r in records if r not in picks]
        picks += rng.sample(rem, min(16 - len(picks), len(rem)))

    cols, rows = 4, 4
    tw, th = 480, 270
    sheet = Image.new("RGB", (cols * tw, rows * th), (15, 23, 42))
    draw = ImageDraw.Draw(sheet)
    col_map = {"coco": (56, 189, 248), "hsv": (52, 211, 153), "mot": (250, 204, 21)}

    for idx, (tag, frm, boxes) in enumerate(picks):
        vis = frm.copy()
        # Draw Ct 1 ROI outline lightly on Ct 1 frames for visual verification
        if tag.startswith("ct1_"):
            cv2.polylines(vis, [np.array(CT1_COURT_ROI, dtype=np.int32)], True, (180, 180, 255), 2)
        for x1, y1, x2, y2, src in boxes:
            bgr = col_map[src][::-1]
            cv2.rectangle(vis, (int(x1), int(y1)), (int(x2), int(y2)), bgr, 3)
        im = Image.fromarray(cv2.cvtColor(cv2.resize(vis, (tw, th)), cv2.COLOR_BGR2RGB))
        r, c = divmod(idx, cols)
        sheet.paste(im, (c * tw, r * th))
        draw.rectangle([c * tw, r * th, c * tw + tw, r * th + 24], fill=(0, 0, 0))
        draw.text((c * tw + 6, r * th + 3), f"{tag} ({len(boxes)}b)", fill=(255, 230, 120), font=font)
    qa_path = DEBUG_DIR / "cloth_pink_v2_bootstrap_qa.jpg"
    sheet.save(qa_path, quality=90)

    # 2x2 zoom sheet focused on red-free Ct 1 held/in-play detections
    held_picks = [r for r in picks if r[0].startswith(("ct1_egy", "ct1_bel", "ct1_cze")) and len(r[2]) > 0][:4]
    zoom = Image.new("RGB", (1280, 720), (15, 23, 42))
    zdraw = ImageDraw.Draw(zoom)
    for idx, (tag, frm, boxes) in enumerate(held_picks):
        vis = frm.copy()
        for x1, y1, x2, y2, src in boxes:
            bgr = col_map[src][::-1]
            cv2.rectangle(vis, (int(x1), int(y1)), (int(x2), int(y2)), bgr, 2)
        xs = [b[0] for b in boxes] + [b[2] for b in boxes]
        ys = [b[1] for b in boxes] + [b[3] for b in boxes]
        cx = int((min(xs) + max(xs)) * 0.5)
        cy = int((min(ys) + max(ys)) * 0.5)
        cw, ch = 640, 360
        x0 = max(0, min(1920 - cw, cx - cw // 2))
        y0 = max(0, min(1080 - ch, cy - ch // 2))
        crop = vis[y0 : y0 + ch, x0 : x0 + cw]
        r, c = divmod(idx, 2)
        zoom.paste(Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)), (c * 640, r * 360))
        zdraw.rectangle([c * 640, r * 360, c * 640 + 420, r * 360 + 26], fill=(0, 0, 0))
        zdraw.text((c * 640 + 6, r * 360 + 3), f"{tag} (coco=blu hsv=grn mot=yel)", fill=(255, 255, 255), font=font)
    zoom_path = DEBUG_DIR / "cloth_pink_v2_bootstrap_qa_zoom.jpg"
    zoom.save(zoom_path, quality=92)
    print(f"Saved QA sheets: {qa_path} & {zoom_path}")


def main() -> None:
    if DATASET_DIR.exists():
        shutil.rmtree(DATASET_DIR)
    for split in ("train", "val"):
        (DATASET_DIR / "images" / split).mkdir(parents=True, exist_ok=True)
        (DATASET_DIR / "labels" / split).mkdir(parents=True, exist_ok=True)

    coco = YOLO(str(COCO_MODEL))
    rng = random.Random(42)
    kept: List[Tuple[str, np.ndarray, List[Tuple[float, float, float, float, str]]]] = []
    counts_by_src = {"coco": 0, "hsv": 0, "mot": 0}
    zero_box_total = 0

    for tag, rel, target_n, use_pmask, max_zero, roi_poly in SOURCES:
        vp = OTHERS_CLOTH / rel
        if not vp.exists():
            print(f"WARN missing {vp}, skipping")
            continue
        print(f"\n=== Source [{tag}] (pmask={use_pmask}): {rel} (target {target_n} pos, {max_zero} neg) ===", flush=True)
        bg = compute_median_bg(vp, n=25)
        roi_mask = np.zeros((1080, 1920), dtype=np.uint8)
        cv2.fillPoly(roi_mask, [np.array(roi_poly, dtype=np.int32)], 255)

        cap = cv2.VideoCapture(str(vp))
        tot = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cand_indices = np.linspace(int(tot * 0.08), int(tot * 0.92), int(target_n * 1.9), dtype=int)
        src_pos = 0
        src_neg = 0
        for fidx in cand_indices:
            if src_pos >= target_n and src_neg >= max_zero:
                break
            fidx = int(fidx)
            if fidx < 4 or fidx >= tot - 4:
                continue
            cap.set(cv2.CAP_PROP_POS_FRAMES, fidx - 2)
            ok0, im0 = cap.read()
            cap.read()
            ok1, im1 = cap.read()
            cap.read()
            ok2, im2 = cap.read()
            if not (ok0 and ok1 and ok2 and im0 is not None and im1 is not None and im2 is not None):
                continue
            f_prev, f_cur, f_next = to_1080(im0), to_1080(im1), to_1080(im2)
            boxes = detect_pink_balls_frame(coco, f_prev, f_cur, f_next, bg, roi_mask, use_pmask)
            if len(boxes) == 0:
                if src_neg < max_zero:
                    kept.append((f"{tag}_neg_{fidx}", f_cur, []))
                    src_neg += 1
                    zero_box_total += 1
                continue
            if not (1 <= len(boxes) <= 6) or src_pos >= target_n:
                continue
            for b in boxes:
                counts_by_src[b[4]] += 1
            kept.append((f"{tag}_{fidx}", f_cur, boxes))
            src_pos += 1
        cap.release()
        print(f"  Kept {src_pos}/{target_n} pos + {src_neg}/{max_zero} neg from {tag}", flush=True)

    rng.shuffle(kept)
    n_val = max(1, int(round(len(kept) * 0.15)))
    for i, (name, frm, boxes) in enumerate(kept):
        split = "val" if i < n_val else "train"
        cv2.imwrite(str(DATASET_DIR / "images" / split / f"{name}.jpg"), frm, [cv2.IMWRITE_JPEG_QUALITY, 94])
        lines = []
        for x1, y1, x2, y2, _ in boxes:
            cx = max(0.0, min(1.0, ((x1 + x2) * 0.5) / 1920.0))
            cy = max(0.0, min(1.0, ((y1 + y2) * 0.5) / 1080.0))
            bw = max(0.002, min(1.0, (x2 - x1) / 1920.0))
            bh = max(0.002, min(1.0, (y2 - y1) / 1080.0))
            lines.append(f"0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
        (DATASET_DIR / "labels" / split / f"{name}.txt").write_text(("\n".join(lines) + "\n") if lines else "")

    yaml_text = (
        f"path: {DATASET_DIR}\n"
        f"train: images/train\n"
        f"val: images/val\n"
        f"nc: 1\n"
        f"names: ['dodgeball']\n"
    )
    (DATASET_DIR / "data.yaml").write_text(yaml_text)
    tot_boxes = sum(counts_by_src.values())
    pos_frames = len(kept) - zero_box_total
    print(
        f"\nBuilt {DATASET_DIR}: {len(kept)} frames ({len(kept)-n_val} train / {n_val} val, {zero_box_total} zero-box neg), "
        f"{tot_boxes} boxes ({tot_boxes/max(1,pos_frames):.2f}/pos_f) | sources={counts_by_src}"
    )
    write_qa_sheets(kept)


if __name__ == "__main__":
    main()
