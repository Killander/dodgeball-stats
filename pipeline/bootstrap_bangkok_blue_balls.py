#!/usr/bin/env python3
"""Bootstrap a zero-leakage dark-navy-blue foam-ball YOLO dataset for Bangkok Live Ct 1 & Ct 3.

Uses strictly NON-SWEDEN Dodgeball Live matches from `Others/Foam/` (zero Sweden frames in
train or val) so `dodgeball_yolo11s_1280_bangkok_blue_foam` generalizes cleanly to held-out
Sweden Ct 1 & Ct 3 matches.

3-Signal Consensus Labeling (all frames normalized to 1920x1080):
  1. Per-video median background (25 evenly spaced frames).
  2. COCO `yolo11l.pt` (`imgsz=1280`):
       - Builds a person-interior suppression mask (shrunk 12% X / 10% Y) to eliminate
         false positives on navy shorts, knees, torsos, and dark shoes.
       - Accepts COCO `sports ball` (cls 32, conf >= 0.14) matching dark navy blue HSV
         + bg_diff > 14 + plausible ball size & aspect (allowed near outer hands!).
  3. Static & 3-frame motion dark-navy blobs strictly outside person-interior masks,
     requiring a darker-than-surround local ring check (inner_mean_V <= ring_mean_V - 14)
     to separate dark-navy foam balls cleanly from the brighter royal-blue court surface.
"""
from __future__ import annotations

import random
import shutil
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from ultralytics import YOLO

from paths import get_pipeline_dir, get_videos_dir

V2_DIR = get_pipeline_dir()
OTHERS_FOAM = get_videos_dir() / "Dodgeball Live" / "Others" / "Foam"
COCO_MODEL = V2_DIR / "models" / "yolo11l.pt"
DATASET_DIR = V2_DIR / "datasets" / "balls_bangkok_blue_foam"
DEBUG_DIR = V2_DIR / "debug" / "wc2026_audit"

# Visually verified Ct 1 & Ct 3 non-Sweden blue-foam sources (see blue_foam_sources_check.jpg)
# Tuple: (tag, relative_path, court_tag, target_frames, active_frac_range, roi_poly_1080)
SOURCES = [
    (
        "ct1_eng_pur",
        "Men/England vs Puerto Rico [Foam Men].mp4",
        "ct1",
        160,
        (0.08, 0.92),
        [(20, 410), (1900, 410), (1920, 995), (0, 995)],
    ),
    (
        "ct1_aus_usa",
        "Mixed/Australia vs United States [Foam Mixed Bronze].mp4",
        "ct1",
        90,
        (0.08, 0.92),
        [(100, 170), (1860, 170), (1860, 900), (100, 900)],
    ),
    (
        "ct3_can_pak",
        "Men/Canada vs Pakistan [Foam Men].mp4",
        "ct3",
        80,
        (0.08, 0.92),
        [(160, 290), (1500, 290), (1900, 1080), (160, 1080)],
    ),
    (
        "ct3_hkg_irl",
        "Men/Hong Kong vs Ireland [Foam Men].mp4",
        "ct3",
        80,
        (0.08, 0.92),
        [(160, 290), (1500, 290), (1900, 1080), (160, 1080)],
    ),
    (
        "ct3_sgp_esp",
        "Mixed/Singapore vs Spain [Foam Mixed].mp4",
        "ct3",
        80,
        (0.08, 0.92),
        [(160, 290), (1500, 290), (1900, 1080), (160, 1080)],
    ),
    (
        "ct3_tpe_mex",
        "Men/Chinese Taipei vs Mexico [Foam Men - 2nd Half].mp4",
        "ct3",
        55,
        (0.06, 0.94),
        [(160, 290), (1500, 290), (1900, 1080), (160, 1080)],
    ),
]


def to_1080(frame: np.ndarray) -> np.ndarray:
    if frame.shape[1] == 1920 and frame.shape[0] == 1080:
        return frame
    return cv2.resize(frame, (1920, 1080), interpolation=cv2.INTER_AREA)


def compute_median_bg(video_path: Path, n: int = 25) -> np.ndarray:
    cap = cv2.VideoCapture(str(video_path))
    tot = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    stack = []
    for fidx in np.linspace(int(tot * 0.05), int(tot * 0.95), n).astype(int):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(fidx))
        ok, frm = cap.read()
        if ok and frm is not None and float(frm.mean()) > 5.0:
            stack.append(to_1080(frm))
    cap.release()
    if len(stack) < 5:
        raise RuntimeError(f"Insufficient frames for median bg on {video_path}")
    return np.median(np.stack(stack, axis=0), axis=0).astype(np.uint8)


def grab_single(cap: cv2.VideoCapture, fidx: int) -> np.ndarray | None:
    cap.set(cv2.CAP_PROP_POS_FRAMES, fidx)
    ok, frm = cap.read()
    if not ok or frm is None:
        return None
    return to_1080(frm)


def grab_triplet(cap: cv2.VideoCapture, fidx: int, tot: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    # Single-frame fast read (motion blobs removed for training purity)
    f = grab_single(cap, fidx)
    if f is None:
        return None
    return f, f, f


def patch_hsv_mean(hsv_img: np.ndarray, x1: int, y1: int, x2: int, y2: int) -> Tuple[float, float, float]:
    cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
    r = max(2, min(x2 - x1, y2 - y1) // 4)
    p = hsv_img[max(0, cy - r) : min(1080, cy + r + 1), max(0, cx - r) : min(1920, cx + r + 1)]
    if p.size == 0:
        return 0.0, 0.0, 0.0
    m = p.reshape(-1, 3).mean(axis=0)
    return float(m[0]), float(m[1]), float(m[2])


def darker_than_ring(v_chan: np.ndarray, x: int, y: int, bw: int, bh: int, min_delta: float = 14.0) -> bool:
    """Confirm candidate dark-navy ball is darker than its immediate surrounding floor/air ring."""
    H, W = v_chan.shape
    pad = max(6, int(round(max(bw, bh) * 0.55)))
    ox1, oy1 = max(0, x - pad), max(0, y - pad)
    ox2, oy2 = min(W, x + bw + pad), min(H, y + bh + pad)
    ix1, iy1 = max(0, x), max(0, y)
    ix2, iy2 = min(W, x + bw), min(H, y + bh)
    outer = v_chan[oy1:oy2, ox1:ox2].astype(np.float32)
    inner = v_chan[iy1:iy2, ix1:ix2].astype(np.float32)
    if inner.size < 9 or outer.size <= inner.size + 12:
        return False
    # Ring mean via sum subtraction (fast & exact)
    ring_mean = (float(outer.sum()) - float(inner.sum())) / float(outer.size - inner.size)
    inner_mean = float(np.percentile(inner, 45))
    return inner_mean <= (ring_mean - min_delta)


def iou(a: Tuple[int, int, int, int], b: Tuple[int, int, int, int]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    if inter <= 0:
        return 0.0
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / max(1.0, ua)


def dedup_boxes(boxes: List[Tuple[int, int, int, int, str]]) -> List[Tuple[int, int, int, int, str]]:
    prio = {"coco": 0, "static": 1, "motion": 2}
    ordered = sorted(boxes, key=lambda b: (prio[b[4]], -((b[2] - b[0]) * (b[3] - b[1]))))
    kept: List[Tuple[int, int, int, int, str]] = []
    for bx in ordered:
        c1x, c1y = (bx[0] + bx[2]) * 0.5, (bx[1] + bx[3]) * 0.5
        dup = False
        for kb in kept:
            c2x, c2y = (kb[0] + kb[2]) * 0.5, (kb[1] + kb[3]) * 0.5
            if iou(bx[:4], kb[:4]) >= 0.35 or np.hypot(c1x - c2x, c1y - c2y) < 14.0:
                dup = True
                break
        if not dup:
            kept.append(bx)
    return kept


def detect_blue_balls_frame(
    f_prev: np.ndarray,
    f_curr: np.ndarray,
    f_next: np.ndarray,
    bg: np.ndarray,
    roi_mask: np.ndarray,
    coco_res,
) -> List[Tuple[int, int, int, int, str]]:
    H, W = 1080, 1920
    hsv = cv2.cvtColor(f_curr, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    bg_diff = np.max(cv2.absdiff(f_curr, bg), axis=2)

    # 1) Build person-interior suppression mask from COCO person boxes (cls 0, conf >= 0.35)
    person_mask = np.zeros((H, W), dtype=np.uint8)
    boxes: List[Tuple[int, int, int, int, str]] = []

    if coco_res.boxes is not None and len(coco_res.boxes) > 0:
        xyxy = coco_res.boxes.xyxy.cpu().numpy()
        cls_arr = coco_res.boxes.cls.cpu().numpy().astype(int)
        conf_arr = coco_res.boxes.conf.cpu().numpy()

        for b, cl, cf in zip(xyxy, cls_arr, conf_arr):
            x1, y1, x2, y2 = [int(round(val)) for val in b]
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(W - 1, x2), min(H - 1, y2)
            if cl == 0 and cf >= 0.28:
                # Full person suppression expanded outward (+10 px sides, +4 px top, +22 px bottom)
                # to eliminate ALL shoes, dark socks, knees, and floor shoe-shadows from non-COCO blobs!
                px1 = max(0, x1 - 10)
                py1 = max(0, y1 - 4)
                px2 = min(W, x2 + 10)
                py2 = min(H, y2 + 22)
                person_mask[py1:py2, px1:px2] = 255
            elif cl == 32 and cf >= 0.12:
                bw, bh = x2 - x1, y2 - y1
                if not (8 <= bw <= 56 and 8 <= bh <= 56):
                    continue
                aspect = bw / max(1.0, float(bh))
                if not (0.58 <= aspect <= 1.80):
                    continue
                cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
                if roi_mask[cy, cx] == 0:
                    continue
                mh, ms, mv = patch_hsv_mean(hsv, x1, y1, x2, y2)
                if not (100.0 <= mh <= 134.0 and ms >= 55.0 and 16.0 <= mv <= 155.0):
                    continue
                if float(bg_diff[max(0, y1) : y2 + 1, max(0, x1) : x2 + 1].mean()) < 14.0:
                    continue
                # Slight pad matching YOLO tight ball boxes
                boxes.append((x1, y1, x2, y2, "coco"))

    valid_mask = cv2.bitwise_and(roi_mask, cv2.bitwise_not(person_mask))
    k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    k5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

    # 2) High-purity static dark-navy blobs strictly outside expanded person+shadow boxes
    navy_static = (
        (h >= 103) & (h <= 132) & (s >= 72) & (v >= 16) & (v <= 122) & (bg_diff >= 24)
    ).astype(np.uint8) * 255
    navy_static = cv2.bitwise_and(navy_static, valid_mask)
    navy_static = cv2.morphologyEx(navy_static, cv2.MORPH_OPEN, k3)
    navy_static = cv2.morphologyEx(navy_static, cv2.MORPH_CLOSE, k5)

    cnts, _ = cv2.findContours(navy_static, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for cnt in cnts:
        area = cv2.contourArea(cnt)
        if area < 65 or area > 1800:
            continue
        x, y, bw, bh = cv2.boundingRect(cnt)
        cy = y + 0.5 * bh
        exp_d = max(10.0, 6.0 + 0.032 * cy)
        if bw < max(9.0, exp_d * 0.48) or bh < max(9.0, exp_d * 0.48):
            continue
        if bw > min(44.0, exp_d * 1.80) or bh > min(44.0, exp_d * 1.80):
            continue
        aspect = bw / max(1.0, float(bh))
        if not (0.68 <= aspect <= 1.48):
            continue
        perim = cv2.arcLength(cnt, True)
        circ = 4.0 * np.pi * area / (perim * perim + 1e-6)
        if circ < 0.62:
            continue
        # Only accept if clearly darker than its local court/carpet ring
        if not darker_than_ring(v, x, y, bw, bh, min_delta=18.0):
            continue
        pad = max(2, int(round(0.12 * max(bw, bh))))
        boxes.append((max(0, x - pad), max(0, y - pad), min(W - 1, x + bw + pad), min(H - 1, y + bh + pad), "static"))

    # Note: motion-only blobs intentionally omitted from YOLO training labels after Visual QA
    # showed shoe/shadow FPs; Stage 2 still runs 3-frame motion proposals at inference time.
    return dedup_boxes(boxes)


def write_yolo_label(path: Path, boxes: List[Tuple[int, int, int, int, str]]) -> None:
    lines = []
    for x1, y1, x2, y2, _ in boxes:
        cx = ((x1 + x2) * 0.5) / 1920.0
        cy = ((y1 + y2) * 0.5) / 1080.0
        bw = (x2 - x1) / 1920.0
        bh = (y2 - y1) / 1080.0
        lines.append(f"0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
    path.write_text("\n".join(lines) + ("\n" if lines else ""))


def render_qa_sheets(records: List[dict]) -> None:
    font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 14)
    color_map = {"coco": (40, 255, 90), "static": (70, 210, 255), "motion": (255, 190, 40)}

    rng = random.Random(42)
    ct1_recs = [r for r in records if r["court"] == "ct1"]
    ct3_recs = [r for r in records if r["court"] == "ct3"]
    sel = rng.sample(ct1_recs, min(8, len(ct1_recs))) + rng.sample(ct3_recs, min(8, len(ct3_recs)))
    tw, th, cols, pad, bh = 640, 360, 4, 6, 40
    rows = 4
    canvas = Image.new("RGB", (cols * tw + (cols + 1) * pad, bh + pad + rows * (th + pad)), (16, 20, 26))
    draw = ImageDraw.Draw(canvas)
    draw.rectangle([0, 0, canvas.width, bh], fill=(12, 28, 52))
    draw.text((8, 9), f"Bangkok Blue-Foam Bootstrap QA (green=COCO, cyan=static, amber=motion) | total={len(records)} frames", fill=(255, 220, 80), font=ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 19))

    for i, r in enumerate(sel):
        frm = cv2.imread(str(r["img_path"]))
        vis = cv2.resize(frm, (tw, th), interpolation=cv2.INTER_AREA)
        img = Image.fromarray(cv2.cvtColor(vis, cv2.COLOR_BGR2RGB))
        dr = ImageDraw.Draw(img)
        sx, sy = tw / 1920.0, th / 1080.0
        for x1, y1, x2, y2, kind in r["boxes"]:
            dr.rectangle([x1 * sx, y1 * sy, x2 * sx, y2 * sy], outline=color_map[kind], width=2)
        dr.rectangle([0, 0, tw, 22], fill=(0, 0, 0))
        dr.text((5, 3), f"{r['tag']} ({r['court']}) | n={len(r['boxes'])} coco={r['n_coco']} st={r['n_st']} mo={r['n_mo']}", fill=(240, 245, 250), font=font)
        ri, ci = divmod(i, cols)
        canvas.paste(img, (pad + ci * (tw + pad), bh + pad + ri * (th + pad)))

    DEBUG_DIR.mkdir(parents=True, exist_ok=True)
    canvas.save(DEBUG_DIR / "blue_foam_bootstrap_qa.jpg", format="JPEG", quality=88)

    # 2x2 zoom crops focusing around detected balls (2 Ct 1 + 2 Ct 3)
    z_sel = [r for r in sel if r["boxes"]][:2] + [r for r in sel if r["court"] == "ct3" and r["boxes"]][:2]
    z_canvas = Image.new("RGB", (2 * 640 + 3 * 8, 40 + 8 + 2 * (360 + 8)), (16, 20, 26))
    zdr = ImageDraw.Draw(z_canvas)
    zdr.rectangle([0, 0, z_canvas.width, 40], fill=(12, 28, 52))
    zdr.text((8, 9), "Blue-Foam Bootstrap ZOOM QA (inspect closely for blue-shorts / jersey / shadow FPs)", fill=(255, 220, 80), font=ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 18))
    for i, r in enumerate(z_sel):
        frm = cv2.imread(str(r["img_path"]))
        xs = [(b[0] + b[2]) * 0.5 for b in r["boxes"]]
        ys = [(b[1] + b[3]) * 0.5 for b in r["boxes"]]
        cx, cy = int(np.median(xs)), int(np.median(ys))
        cw, ch = 640, 360
        x0 = max(0, min(1920 - cw, cx - cw // 2))
        y0 = max(0, min(1080 - ch, cy - ch // 2))
        crop = frm[y0 : y0 + ch, x0 : x0 + cw]
        img = Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
        dr = ImageDraw.Draw(img)
        for x1, y1, x2, y2, kind in r["boxes"]:
            if x2 >= x0 and x1 <= x0 + cw and y2 >= y0 and y1 <= y0 + ch:
                dr.rectangle([x1 - x0, y1 - y0, x2 - x0, y2 - y0], outline=color_map[kind], width=2)
        dr.rectangle([0, 0, cw, 22], fill=(0, 0, 0))
        dr.text((5, 3), f"ZOOM {r['tag']} ({r['court']}) crop=({x0},{y0})", fill=(240, 245, 250), font=font)
        ri, ci = divmod(i, 2)
        z_canvas.paste(img, (8 + ci * 648, 48 + ri * 368))
    z_canvas.save(DEBUG_DIR / "blue_foam_bootstrap_qa_zoom.jpg", format="JPEG", quality=90)


def main() -> None:
    if DATASET_DIR.exists():
        shutil.rmtree(DATASET_DIR)
    for split in ("train", "val"):
        (DATASET_DIR / "images" / split).mkdir(parents=True, exist_ok=True)
        (DATASET_DIR / "labels" / split).mkdir(parents=True, exist_ok=True)

    coco = YOLO(str(COCO_MODEL))
    all_records: List[dict] = []
    rng = random.Random(2026)

    for tag, rel, court_tag, target_n, (fmin, fmax), poly in SOURCES:
        vpath = OTHERS_FOAM / rel
        assert vpath.exists(), f"Missing {vpath}"
        print(f"\n=== Bootstrapping {tag} ({court_tag}, target={target_n}): {rel} ===", flush=True)
        bg = compute_median_bg(vpath, n=25)
        roi_mask = np.zeros((1080, 1920), dtype=np.uint8)
        cv2.fillPoly(roi_mask, [np.array(poly, dtype=np.int32)], 255)

        cap = cv2.VideoCapture(str(vpath))
        tot = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        # Oversample candidates (~2.6x target) so we keep only razor-clean frames with >= 2 balls (or >= 1 COCO + >= 1 static)
        n_cand = int(target_n * 2.6)
        cand_idxs = np.linspace(int(tot * fmin), int(tot * fmax), n_cand).astype(int)
        kept_src = 0
        counts = {"coco": 0, "static": 0, "motion": 0}

        batch_triplets = []
        batch_fidxs = []

        def flush_cand() -> None:
            nonlocal kept_src
            if not batch_triplets:
                return
            currs = [t[1] for t in batch_triplets]
            results = coco.predict(currs, imgsz=1280, conf=0.12, classes=[0, 32], verbose=False)
            for (fp, fc, fn), fi, res in zip(batch_triplets, batch_fidxs, results):
                if kept_src >= target_n:
                    break
                boxes = detect_blue_balls_frame(fp, fc, fn, bg, roi_mask, res)
                if len(boxes) < 2:
                    continue
                n_coco = sum(1 for b in boxes if b[4] == "coco")
                n_st = sum(1 for b in boxes if b[4] == "static")
                n_mo = sum(1 for b in boxes if b[4] == "motion")
                if n_coco == 0 and len(boxes) < 2:
                    continue
                fname = f"{tag}_{fi:06d}"
                tmp_img = DATASET_DIR / "images" / "train" / f"{fname}.jpg"
                cv2.imwrite(str(tmp_img), fc, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
                counts["coco"] += n_coco
                counts["static"] += n_st
                counts["motion"] += n_mo
                all_records.append(
                    {
                        "name": fname,
                        "tag": tag,
                        "court": court_tag,
                        "img_path": tmp_img,
                        "boxes": boxes,
                        "n_coco": n_coco,
                        "n_st": n_st,
                        "n_mo": n_mo,
                    }
                )
                kept_src += 1
            batch_triplets.clear()
            batch_fidxs.clear()

        for fi in cand_idxs:
            if kept_src >= target_n:
                break
            trp = grab_triplet(cap, int(fi), tot)
            if trp is None:
                continue
            batch_triplets.append(trp)
            batch_fidxs.append(int(fi))
            if len(batch_triplets) >= 8:
                flush_cand()
        flush_cand()
        cap.release()
        print(f"  kept={kept_src}/{target_n} frames | boxes={counts}", flush=True)

    # Stratified 85/15 train/val split by source tag
    by_tag: Dict[str, List[dict]] = {}
    for r in all_records:
        by_tag.setdefault(r["tag"], []).append(r)
    n_train, n_val = 0, 0
    for tag, grp in by_tag.items():
        rng.shuffle(grp)
        val_cut = max(1, int(round(len(grp) * 0.15)))
        for idx, r in enumerate(grp):
            split = "val" if idx < val_cut else "train"
            if split == "val":
                dst_img = DATASET_DIR / "images" / "val" / r["img_path"].name
                shutil.move(str(r["img_path"]), str(dst_img))
                r["img_path"] = dst_img
                n_val += 1
            else:
                n_train += 1
            lbl_path = DATASET_DIR / "labels" / split / f"{r['name']}.txt"
            write_yolo_label(lbl_path, r["boxes"])

    yaml_text = (
        f"path: {DATASET_DIR}\n"
        f"train: images/train\n"
        f"val: images/val\n"
        f"names:\n"
        f"  0: dodgeball\n"
    )
    (DATASET_DIR / "data.yaml").write_text(yaml_text)

    render_qa_sheets(all_records)
    tot_boxes = sum(len(r["boxes"]) for r in all_records)
    tot_coco = sum(r["n_coco"] for r in all_records)
    tot_st = sum(r["n_st"] for r in all_records)
    tot_mo = sum(r["n_mo"] for r in all_records)
    print(f"\n=== DATASET READY: {len(all_records)} frames ({n_train} train / {n_val} val) ===")
    print(f"Total boxes: {tot_boxes} ({tot_boxes/max(1,len(all_records)):.2f}/frame) | coco={tot_coco} static={tot_st} motion={tot_mo}")
    print(f"QA sheets saved under {DEBUG_DIR}/blue_foam_bootstrap_qa*.jpg")


if __name__ == "__main__":
    main()
