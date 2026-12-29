#!/usr/bin/env python3
"""Bootstrap zero-leakage airborne + static dark-navy-blue foam-ball YOLO dataset (v2).

Uses deterministic YOLO-Anchored Ballistic Track Propagation across the SAME 6 strictly
non-Sweden `Others/Foam/` Ct 1 & Ct 3 matches (zero Sweden frames!):
  - Tighter 2-frame-interval COCO person masking (conf=0.20, union over |cu-u| <= 2)
  - Every harvested airborne ball MUST belong to a moving ballistic track anchored by
    `blue_v1` YOLO (>= 1 detection with conf >= 0.28 OR >= 2 with conf >= 0.18).
  - Interior/adjacent missed frames (`air_miss`) additionally require straight local
    direction consistency (cos >= 0.85) and zero overlap with any person box.
"""
from __future__ import annotations

import json
import random
import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.optimize import linear_sum_assignment
from ultralytics import YOLO

from paths import get_pipeline_dir, get_videos_dir

V2_DIR = get_pipeline_dir()
OTHERS_FOAM = get_videos_dir() / "Dodgeball Live" / "Others" / "Foam"
COCO_MODEL = V2_DIR / "models" / "yolo11l.pt"
BLUE_V1_MODEL = V2_DIR / "runs" / "dodgeball_yolo11s_1280_bangkok_blue_foam" / "weights" / "best.pt"
V1_DATASET_DIR = V2_DIR / "datasets" / "balls_bangkok_blue_foam"
OUT_DATASET_DIR = V2_DIR / "datasets" / "balls_bangkok_blue_foam_v2"
DEBUG_DIR = V2_DIR / "debug" / "wc2026_audit"

# (tag, rel_path, court_tag, target_frames, roi_poly_1080, x_bounds_1080)
SOURCES = [
    (
        "ct1_eng_pur",
        "Men/England vs Puerto Rico [Foam Men].mp4",
        "ct1",
        65,
        [(20, 150), (1900, 150), (1920, 995), (0, 995)],
        (100, 1820),
    ),
    (
        "ct1_aus_usa",
        "Mixed/Australia vs United States [Foam Mixed Bronze].mp4",
        "ct1",
        65,
        [(80, 150), (1860, 150), (1860, 920), (80, 920)],
        (100, 1820),
    ),
    (
        "ct3_can_pak",
        "Men/Canada vs Pakistan [Foam Men].mp4",
        "ct3",
        60,
        [(120, 140), (1780, 140), (1900, 1080), (120, 1080)],
        (140, 1780),
    ),
    (
        "ct3_hkg_irl",
        "Men/Hong Kong vs Ireland [Foam Men].mp4",
        "ct3",
        60,
        [(120, 140), (1780, 140), (1900, 1080), (120, 1080)],
        (140, 1780),
    ),
    (
        "ct3_sgp_esp",
        "Mixed/Singapore vs Spain [Foam Mixed].mp4",
        "ct3",
        60,
        [(120, 140), (1780, 140), (1900, 1080), (120, 1080)],
        (140, 1780),
    ),
    (
        "ct3_tpe_mex",
        "Men/Chinese Taipei vs Mexico [Foam Men - 2nd Half].mp4",
        "ct3",
        60,
        [(120, 140), (1780, 140), (1900, 1080), (120, 1080)],
        (140, 1780),
    ),
]


@dataclass
class BlobTrack:
    tid: int
    x: float
    y: float
    vx: float = 0.0
    vy: float = 0.0
    last_u: int = 0
    missed: int = 0
    # (unique_idx, src_fidx, cx_1080, cy_1080, x1, y1, x2, y2)
    points: List[Tuple[int, int, float, float, int, int, int, int]] = field(default_factory=list)

    def predict(self, steps: int = 1) -> Tuple[float, float]:
        return self.x + self.vx * steps, self.y + self.vy * steps

    def update(self, u_idx: int, fi: int, cx: float, cy: float, x1: int, y1: int, x2: int, y2: int) -> None:
        du = max(1, u_idx - self.last_u)
        ovx, ovy = (cx - self.x) / du, (cy - self.y) / du
        if len(self.points) == 1:
            self.vx, self.vy = ovx, ovy
        else:
            self.vx = 0.65 * ovx + 0.35 * self.vx
            self.vy = 0.65 * ovy + 0.35 * self.vy
        self.x, self.y = cx, cy
        self.last_u = u_idx
        self.missed = 0
        self.points.append((u_idx, fi, cx, cy, x1, y1, x2, y2))


def link_blobs(
    blobs_per_u: Dict[int, List[Tuple[float, float, int, int, int, int]]],
    fidxs: List[int],
    is_low_fps: bool,
) -> List[BlobTrack]:
    max_missed = 3
    max_pred_err = 48.0
    max_jump_new = 95.0 * (2.0 if is_low_fps else 1.0)
    next_id = 1
    active: List[BlobTrack] = []
    finished: List[BlobTrack] = []

    for u_idx in range(len(fidxs)):
        dets = blobs_per_u.get(u_idx, [])
        matched_tr, matched_d = set(), set()
        if active and dets:
            BIG = 1e6
            cost = np.full((len(active), len(dets)), BIG, dtype=np.float64)
            for ti, tr in enumerate(active):
                du = max(1, u_idx - tr.last_u)
                if len(tr.points) >= 2:
                    px, py = tr.predict(du)
                    spd = float(np.hypot(tr.vx, tr.vy))
                    gate = max_pred_err + 18.0 * (du - 1) + 0.30 * spd * du
                else:
                    px, py = tr.x, tr.y
                    gate = max_jump_new * du
                for dj, (cx, cy, *_rest) in enumerate(dets):
                    d = float(np.hypot(cx - px, cy - py))
                    if d <= gate:
                        cost[ti, dj] = d
            ri, ci = linear_sum_assignment(cost)
            for r, c in zip(ri, ci):
                if cost[r, c] < BIG / 2:
                    cx, cy, x1, y1, x2, y2 = dets[c]
                    active[r].update(u_idx, fidxs[u_idx], cx, cy, x1, y1, x2, y2)
                    matched_tr.add(r)
                    matched_d.add(c)

        still = []
        for ti, tr in enumerate(active):
            if ti not in matched_tr:
                tr.missed += 1
                if tr.missed > max_missed:
                    if len(tr.points) >= 4:
                        finished.append(tr)
                    continue
            still.append(tr)
        active = still

        for dj, (cx, cy, x1, y1, x2, y2) in enumerate(dets):
            if dj not in matched_d:
                tr = BlobTrack(tid=next_id, x=cx, y=cy, last_u=u_idx)
                tr.points.append((u_idx, fidxs[u_idx], cx, cy, x1, y1, x2, y2))
                active.append(tr)
                next_id += 1

    for tr in active:
        if len(tr.points) >= 4:
            finished.append(tr)
    return finished


def iou(a: Tuple[int, int, int, int], b: Tuple[int, int, int, int]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    if inter <= 0:
        return 0.0
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / max(1.0, ua)


def pad_airborne_box(x1: int, y1: int, x2: int, y2: int) -> Tuple[int, int, int, int]:
    cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
    bw = max(x2 - x1 + 6, 20)
    bh = max(y2 - y1 + 6, 20)
    nx1 = max(0, int(round(cx - bw * 0.5)))
    ny1 = max(0, int(round(cy - bh * 0.5)))
    nx2 = min(1919, int(round(cx + bw * 0.5)))
    ny2 = min(1079, int(round(cy + bh * 0.5)))
    return nx1, ny1, nx2, ny2


def union_box(a: Tuple[int, int, int, int], b: Tuple[int, int, int, int]) -> Tuple[int, int, int, int]:
    return (
        max(0, min(a[0], b[0])),
        max(0, min(a[1], b[1])),
        min(1919, max(a[2], b[2])),
        min(1079, max(a[3], b[3])),
    )


def write_yolo_label(path: Path, boxes: List[Tuple[int, int, int, int, str]]) -> None:
    lines = []
    for x1, y1, x2, y2, _ in boxes:
        cx = ((x1 + x2) * 0.5) / 1920.0
        cy = ((y1 + y2) * 0.5) / 1080.0
        bw = (x2 - x1) / 1920.0
        bh = (y2 - y1) / 1080.0
        lines.append(f"0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
    path.write_text("\n".join(lines) + ("\n" if lines else ""))


def copy_v1_dataset() -> Tuple[int, int]:
    if OUT_DATASET_DIR.exists():
        shutil.rmtree(OUT_DATASET_DIR)
    counts = {"train": 0, "val": 0}
    for split in ("train", "val"):
        (OUT_DATASET_DIR / "images" / split).mkdir(parents=True, exist_ok=True)
        (OUT_DATASET_DIR / "labels" / split).mkdir(parents=True, exist_ok=True)
        for img_p in sorted((V1_DATASET_DIR / "images" / split).glob("*.jpg")):
            lbl_p = V1_DATASET_DIR / "labels" / split / f"{img_p.stem}.txt"
            shutil.copy2(img_p, OUT_DATASET_DIR / "images" / split / img_p.name)
            if lbl_p.exists():
                shutil.copy2(lbl_p, OUT_DATASET_DIR / "labels" / split / lbl_p.name)
            counts[split] += 1
    return counts["train"], counts["val"]


def load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for p in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    ):
        if Path(p).exists():
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def render_qa_sheets(records: List[dict]) -> None:
    DEBUG_DIR.mkdir(parents=True, exist_ok=True)
    font = load_font(14)
    title_font = load_font(19)
    small_font = load_font(12)
    rng = random.Random(77)

    ct3_recs = [r for r in records if r["court"] == "ct3" and r["air_boxes"]]
    ct1_recs = [r for r in records if r["court"] == "ct1" and r["air_boxes"]]
    # Show mix of air_miss and air_weak in QA sheets
    def _sample_balanced(pool: List[dict], k: int) -> List[dict]:
        ms = [r for r in pool if not r["is_weak"]]
        wk = [r for r in pool if r["is_weak"]]
        pick_ms = rng.sample(ms, min(len(ms), (k + 1) // 2))
        pick_wk = rng.sample(wk, min(len(wk), k - len(pick_ms)))
        picked_names = {r["name"] for r in pick_ms + pick_wk}
        rem = [r for r in pool if r["name"] not in picked_names]
        extra = rng.sample(rem, min(len(rem), k - len(pick_ms) - len(pick_wk)))
        return pick_ms + pick_wk + extra

    sel = _sample_balanced(ct3_recs, 10) + _sample_balanced(ct1_recs, 6)

    tw, th, cols, rows, pad, bh = 640, 360, 4, 4, 6, 40
    canvas = Image.new("RGB", (cols * tw + (cols + 1) * pad, bh + pad + rows * (th + pad)), (16, 20, 26))
    dr = ImageDraw.Draw(canvas)
    dr.rectangle([0, 0, canvas.width, bh], fill=(12, 28, 52))
    dr.text(
        (8, 9),
        f"Blue-Foam v2 YOLO-Anchored QA (green=v1, magenta=miss, cyan=weak) | new_frames={len(records)}",
        fill=(255, 220, 80),
        font=title_font,
    )

    for i, r in enumerate(sel):
        frm = cv2.imread(str(r["img_path"]))
        if frm is None:
            continue
        vis = cv2.resize(frm, (tw, th), interpolation=cv2.INTER_AREA)
        img = Image.fromarray(cv2.cvtColor(vis, cv2.COLOR_BGR2RGB))
        idr = ImageDraw.Draw(img)
        sx, sy = tw / 1920.0, th / 1080.0
        for x1, y1, x2, y2, kind in r["all_boxes"]:
            if kind == "v1":
                col = (50, 255, 80)
            elif kind == "air_miss":
                col = (255, 60, 220)
            else:
                col = (60, 230, 255)
            idr.rectangle([x1 * sx, y1 * sy, x2 * sx, y2 * sy], outline=col, width=2)
        idr.rectangle([0, 0, tw, 22], fill=(0, 0, 0))
        idr.text(
            (5, 3),
            f"{r['tag']} ({r['court']}) | air={len(r['air_boxes'])} v1={len(r['v1_boxes'])} {'WK' if r['is_weak'] else 'MS'}",
            fill=(240, 245, 250),
            font=font,
        )
        ri, ci = divmod(i, cols)
        canvas.paste(img, (pad + ci * (tw + pad), bh + pad + ri * (th + pad)))

    canvas.save(DEBUG_DIR / "blue_foam_v2_airborne_qa.jpg", format="JPEG", quality=88)

    # Zoomed 4x4 crops (240x180) centered on harvested airborne boxes (10 Ct 3 + 6 Ct 1)
    cw, ch = 240, 180
    z_canvas = Image.new("RGB", (cols * cw + (cols + 1) * 6, bh + 6 + rows * (ch + 6)), (16, 20, 26))
    zdr = ImageDraw.Draw(z_canvas)
    zdr.rectangle([0, 0, z_canvas.width, bh], fill=(12, 28, 52))
    zdr.text(
        (8, 9),
        f"YOLO-Anchored Airborne Crops (10 Ct3 + 6 Ct1, ms=miss wk=weak) | total={len(records)}",
        fill=(255, 220, 80),
        font=load_font(16),
    )
    for i, r in enumerate(sel):
        frm = cv2.imread(str(r["img_path"]))
        if frm is None:
            continue
        bx1, by1, bx2, by2, kind = r["primary_box"]
        cx, cy = int(round(0.5 * (bx1 + bx2))), int(round(0.5 * (by1 + by2)))
        x0 = max(0, min(1920 - cw, cx - cw // 2))
        y0 = max(0, min(1080 - ch, cy - ch // 2))
        crop = frm[y0 : y0 + ch, x0 : x0 + cw]
        img = Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
        idr = ImageDraw.Draw(img)
        col = (255, 70, 220) if kind == "air_miss" else (60, 255, 90)
        idr.rectangle([bx1 - x0, by1 - y0, bx2 - x0, by2 - y0], outline=col, width=1)
        idr.rectangle([0, 0, cw, 20], fill=(0, 0, 0))
        tag_short = r["tag"][4:]
        wk = "wk" if kind == "air_weak" else "ms"
        idr.text((4, 2), f"{r['court'].upper()} {tag_short} {wk} ({cx},{cy})", fill=(255, 240, 140), font=small_font)
        ri, ci = divmod(i, cols)
        z_canvas.paste(img, (6 + ci * (cw + 6), bh + 6 + ri * (ch + 6)))

    z_canvas.save(DEBUG_DIR / "blue_foam_v2_airborne_crops.jpg", format="JPEG", quality=92)


def harvest_source(
    tag: str,
    rel_path: str,
    court_tag: str,
    target_n: int,
    roi_poly: List[Tuple[int, int]],
    x_bounds: Tuple[int, int],
    coco: YOLO,
    blue_v1: YOLO,
    rng: random.Random,
) -> Tuple[List[dict], dict]:
    vpath = OTHERS_FOAM / rel_path
    assert vpath.exists(), f"Missing video: {vpath}"
    max_weak_only = int(target_n * 0.60)

    roi_1080 = np.zeros((1080, 1920), dtype=np.uint8)
    cv2.fillPoly(roi_1080, [np.array(roi_poly, dtype=np.int32)], 255)
    roi_540 = cv2.resize(roi_1080, (960, 540), interpolation=cv2.INTER_NEAREST)
    roi_area_540 = float(cv2.countNonZero(roi_540))
    kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))

    cap = cv2.VideoCapture(str(vpath))
    fps = cap.get(cv2.CAP_PROP_FPS) or 60.0
    tot_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    n_bursts = 80
    burst_starts = list(np.linspace(int(tot_frames * 0.08), int(tot_frames * 0.92) - int(4.0 * fps), n_bursts).astype(int))
    rng.shuffle(burst_starts)

    burst_len_f = int(round(3.5 * fps))
    x_lo, x_hi = x_bounds
    collected: List[dict] = []
    weak_only_count = 0
    miss_count = 0
    cand_tracks_tot = 0
    anchored_tracks_tot = 0
    t0 = time.time()
    bursts_done = 0

    for b_start in burst_starts:
        if len(collected) >= target_n:
            break
        bursts_done += 1
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(b_start))
        uniq_1080: List[np.ndarray] = []
        uniq_540: List[np.ndarray] = []
        fidxs: List[int] = []
        prev_sub: Optional[np.ndarray] = None
        read_n = 0
        for offset in range(burst_len_f):
            ok, fr = cap.read()
            if not ok or fr is None:
                break
            read_n += 1
            sh = max(1, fr.shape[0] // 135)
            sw = max(1, fr.shape[1] // 240)
            sub = fr[::sh, ::sw]
            if prev_sub is not None and float(np.mean(cv2.absdiff(sub, prev_sub))) < 0.15:
                continue
            prev_sub = sub
            im1080 = fr if (fr.shape[1] == 1920 and fr.shape[0] == 1080) else cv2.resize(fr, (1920, 1080), interpolation=cv2.INTER_LINEAR)
            im540 = cv2.resize(im1080, (960, 540), interpolation=cv2.INTER_LINEAR)
            uniq_1080.append(im1080)
            uniq_540.append(im540)
            fidxs.append(int(b_start + offset))

        if len(uniq_1080) < 12:
            continue
        eff_fps = fps * len(uniq_1080) / max(1, read_n)
        is_low_fps = eff_fps < 42.0
        ring_step = 1 if is_low_fps else 2
        fps_to_60 = eff_fps / 60.0

        # Tighter COCO person masking every 2nd unique frame at conf=0.20
        coco_u_idxs = list(range(0, len(uniq_1080), 2))
        if coco_u_idxs[-1] != len(uniq_1080) - 1:
            coco_u_idxs.append(len(uniq_1080) - 1)
        person_boxes_540: Dict[int, List[Tuple[int, int, int, int]]] = {}
        coco_imgs = [uniq_1080[u] for u in coco_u_idxs]
        for ci0 in range(0, len(coco_imgs), 16):
            batch = coco_imgs[ci0 : ci0 + 16]
            c_res = coco.predict(batch, imgsz=960, conf=0.20, classes=[0], verbose=False)
            for u_idx, res in zip(coco_u_idxs[ci0 : ci0 + 16], c_res):
                pboxes = []
                if res.boxes is not None and len(res.boxes) > 0:
                    for b in res.boxes.xyxy.cpu().numpy():
                        x1 = max(0, int(round((b[0] - 12) * 0.5)))
                        y1 = max(0, int(round((b[1] - 10) * 0.5)))
                        x2 = min(960, int(round((b[2] + 12) * 0.5)))
                        y2 = min(540, int(round((b[3] + 24) * 0.5)))
                        pboxes.append((x1, y1, x2, y2))
                person_boxes_540[u_idx] = pboxes

        # Precompute union person boxes within |cu - u| <= 2
        union_pboxes_540: Dict[int, List[Tuple[int, int, int, int]]] = {}
        for u in range(len(uniq_540)):
            ub: List[Tuple[int, int, int, int]] = []
            for cu in range(max(0, u - 2), min(len(uniq_540), u + 3)):
                if cu in person_boxes_540:
                    ub.extend(person_boxes_540[cu])
            union_pboxes_540[u] = ub

        # 3-frame motion blobs strictly outside union person boxes
        blobs_per_u: Dict[int, List[Tuple[float, float, int, int, int, int]]] = {}
        for u in range(ring_step, len(uniq_540) - ring_step):
            d1 = cv2.absdiff(uniq_540[u], uniq_540[u - ring_step])
            d2 = cv2.absdiff(uniq_540[u], uniq_540[u + ring_step])
            diff = np.max(cv2.min(d1, d2), axis=2)
            _, mask = cv2.threshold(diff, 16, 255, cv2.THRESH_BINARY)
            mask = cv2.bitwise_and(mask, roi_540)
            if roi_area_540 > 0 and (cv2.countNonZero(mask) / roi_area_540) > 0.22:
                continue
            for x1, y1, x2, y2 in union_pboxes_540[u]:
                mask[y1:y2, x1:x2] = 0
            if roi_area_540 > 0 and (cv2.countNonZero(mask) / roi_area_540) > 0.075:
                continue
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kern)
            mask = cv2.dilate(mask, kern, iterations=1)
            nl, _, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
            props = []
            for lb in range(1, nl):
                area = int(stats[lb, cv2.CC_STAT_AREA])
                bw = int(stats[lb, cv2.CC_STAT_WIDTH])
                bh = int(stats[lb, cv2.CC_STAT_HEIGHT])
                if not (6 <= area <= 480 and 3 <= bw <= 42 and 3 <= bh <= 42):
                    continue
                if max(bw, bh) / max(1, min(bw, bh)) > 4.2:
                    continue
                if area / float(max(1, bw * bh)) < 0.25:
                    continue
                lx, ly = int(stats[lb, cv2.CC_STAT_LEFT]), int(stats[lb, cv2.CC_STAT_TOP])
                cx1080 = float(centroids[lb][0]) * 2.0
                cy1080 = float(centroids[lb][1]) * 2.0
                props.append((cx1080, cy1080, lx * 2, ly * 2, (lx + bw) * 2, (ly + bh) * 2))
            if len(props) <= 18:
                blobs_per_u[u] = props

        tracks = link_blobs(blobs_per_u, fidxs, is_low_fps=is_low_fps)
        min_len = 4 if is_low_fps else 5

        cand_tracks: List[BlobTrack] = []
        for tr in tracks:
            pts = tr.points
            if len(pts) < min_len:
                continue
            p0, p1 = pts[0], pts[-1]
            disp = float(np.hypot(p1[2] - p0[2], p1[3] - p0[3]))
            if disp < 90.0:
                continue
            step_dists = [
                float(np.hypot(pts[k][2] - pts[k - 1][2], pts[k][3] - pts[k - 1][3]))
                for k in range(1, len(pts))
            ]
            arc_len = sum(step_dists)
            if (disp / max(1.0, arc_len)) < 0.85:
                continue
            step_spds_60 = [
                (step_dists[k - 1] / max(1, pts[k][0] - pts[k - 1][0])) * fps_to_60
                for k in range(1, len(pts))
            ]
            med_spd = float(np.median(step_spds_60))
            if not (6.0 <= med_spd <= 72.0):
                continue
            if max(step_spds_60) < 10.0:
                continue
            open_pts = sum(1 for pt in pts if pt[3] >= 140.0 and x_lo <= pt[2] <= x_hi)
            if open_pts < 2:
                continue
            cand_tracks.append(tr)

        if not cand_tracks:
            continue
        cand_tracks_tot += len(cand_tracks)

        # Run blue_v1 YOLO (conf=0.14) on all unique frames touched by candidate tracks
        touched_u = sorted({pt[0] for tr in cand_tracks for pt in tr.points})
        v1_dets_by_u: Dict[int, List[Tuple[int, int, int, int, float]]] = {}
        t_imgs = [uniq_1080[u] for u in touched_u]
        for ci0 in range(0, len(t_imgs), 16):
            batch_u = touched_u[ci0 : ci0 + 16]
            v1_res = blue_v1.predict(t_imgs[ci0 : ci0 + 16], imgsz=1280, conf=0.14, verbose=False)
            for u_idx, res in zip(batch_u, v1_res):
                dets = []
                if res.boxes is not None and len(res.boxes) > 0:
                    for b, cf in zip(res.boxes.xyxy.cpu().numpy(), res.boxes.conf.cpu().numpy()):
                        x1, y1, x2, y2 = [int(round(v)) for v in b]
                        dets.append((max(0, x1), max(0, y1), min(1919, x2), min(1079, y2), float(cf)))
                v1_dets_by_u[u_idx] = dets

        # Verify each track against YOLO anchor gate and collect clean flying points
        burst_cands: Dict[int, List[Tuple[Tuple[int, int, int, int, str], Optional[int]]]] = {}
        for tr in cand_tracks:
            pts = tr.points
            n_pts = len(pts)
            pt_v1_conf = [0.0] * n_pts
            pt_v1_idx: List[Optional[int]] = [None] * n_pts
            pt_v1_box: List[Optional[Tuple[int, int, int, int]]] = [None] * n_pts

            for k, (u_idx, _fi, cx, cy, x1, y1, x2, y2) in enumerate(pts):
                ab = pad_airborne_box(x1, y1, x2, y2)
                best_vi = None
                best_cf = 0.0
                for vi, (vx1, vy1, vx2, vy2, vcf) in enumerate(v1_dets_by_u.get(u_idx, [])):
                    dist = float(np.hypot(cx - 0.5 * (vx1 + vx2), cy - 0.5 * (vy1 + vy2)))
                    if dist < 28.0 or iou(ab, (vx1, vy1, vx2, vy2)) >= 0.15:
                        if vcf > best_cf:
                            best_cf = vcf
                            best_vi = vi
                if best_vi is not None:
                    d = v1_dets_by_u[u_idx][best_vi]
                    pt_v1_conf[k] = best_cf
                    pt_v1_idx[k] = best_vi
                    pt_v1_box[k] = d[:4]

            # ANCHOR GATE: strictly discard unanchored tracks
            n_hi = sum(1 for c in pt_v1_conf if c >= 0.28)
            n_mid = sum(1 for c in pt_v1_conf if c >= 0.18)
            if not (n_hi >= 1 or n_mid >= 2):
                continue
            anchored_tracks_tot += 1
            anchored_ks = [k for k, c in enumerate(pt_v1_conf) if c >= 0.18]
            min_ak, max_ak = min(anchored_ks), max(anchored_ks)

            track_miss_picks: List[Tuple[int, Tuple[int, int, int, int, str], Optional[int]]] = []
            track_weak_picks: List[Tuple[int, Tuple[int, int, int, int, str], Optional[int]]] = []

            for k, (u_idx, _fi, cx, cy, x1, y1, x2, y2) in enumerate(pts):
                is_interior = 1 <= k <= n_pts - 2
                cf = pt_v1_conf[k]
                if not (is_interior or (0.14 <= cf < 0.55)):
                    continue
                if not (cy >= 140.0 and x_lo <= cx <= x_hi):
                    continue
                # Local speed >= 7.0 px/f @60fps
                local_spds = []
                if k > 0:
                    du_p = max(1, u_idx - pts[k - 1][0])
                    local_spds.append((float(np.hypot(cx - pts[k - 1][2], cy - pts[k - 1][3])) / du_p) * fps_to_60)
                if k < n_pts - 1:
                    du_n = max(1, pts[k + 1][0] - u_idx)
                    local_spds.append((float(np.hypot(pts[k + 1][2] - cx, pts[k + 1][3] - cy)) / du_n) * fps_to_60)
                if not local_spds or max(local_spds) < 7.0:
                    continue
                # Must NOT sit inside any union person box
                cx540, cy540 = cx * 0.5, cy * 0.5
                if any(px1 <= cx540 <= px2 and py1 <= cy540 <= py2 for px1, py1, px2, py2 in union_pboxes_540[u_idx]):
                    continue

                ab = pad_airborne_box(x1, y1, x2, y2)
                if cf < 0.18:
                    if not is_interior:
                        continue
                    between_or_near = (min_ak < k < max_ak) or (min(abs(k - ak) for ak in anchored_ks) <= 3)
                    if not between_or_near:
                        continue
                    v1x, v1y = cx - pts[k - 1][2], cy - pts[k - 1][3]
                    v2x, v2y = pts[k + 1][2] - cx, pts[k + 1][3] - cy
                    n1, n2 = float(np.hypot(v1x, v1y)), float(np.hypot(v2x, v2y))
                    if n1 < 1e-3 or n2 < 1e-3:
                        continue
                    cos_ang = (v1x * v2x + v1y * v2y) / (n1 * n2)
                    if cos_ang < 0.85:
                        continue
                    track_miss_picks.append((u_idx, (ab[0], ab[1], ab[2], ab[3], "air_miss"), None))
                elif 0.14 <= cf < 0.55 and pt_v1_box[k] is not None:
                    ub = union_box(ab, pt_v1_box[k])
                    track_weak_picks.append((u_idx, (ub[0], ub[1], ub[2], ub[3], "air_weak"), pt_v1_idx[k]))

            # Sample up to 3 frames per anchored track (preferring air_miss first)
            rng.shuffle(track_miss_picks)
            rng.shuffle(track_weak_picks)
            chosen_tr = (track_miss_picks + track_weak_picks)[:3]
            for u_idx, box_t, drop_vi in chosen_tr:
                burst_cands.setdefault(u_idx, []).append((box_t, drop_vi))

        if not burst_cands:
            continue

        # Prefer frames containing air_miss, cap at 6 frames per burst
        miss_u = [u for u, lst in burst_cands.items() if any(b[0][4] == "air_miss" for b in lst)]
        weak_u = [u for u in burst_cands.keys() if u not in miss_u]
        rng.shuffle(miss_u)
        rng.shuffle(weak_u)
        picked_u = (miss_u + weak_u)[:6]

        for u_idx in picked_u:
            if len(collected) >= target_n:
                break
            entries = burst_cands[u_idx]
            has_miss = any(b[0][4] == "air_miss" for b in entries)
            if not has_miss and weak_only_count >= max_weak_only:
                continue

            drop_v1: Set[int] = {vi for _b, vi in entries if vi is not None}
            air_boxes: List[Tuple[int, int, int, int, str]] = []
            for b_t, _vi in entries:
                # Deduplicate near-identical airborne boxes on the same frame
                if not any(iou(b_t[:4], ex[:4]) >= 0.35 for ex in air_boxes):
                    air_boxes.append(b_t)

            # Keep all stationary/other v1 boxes with conf >= 0.25 as union labels
            v1_kept: List[Tuple[int, int, int, int, str]] = []
            for vi, (vx1, vy1, vx2, vy2, vcf) in enumerate(v1_dets_by_u.get(u_idx, [])):
                if vi in drop_v1 or vcf < 0.25:
                    continue
                if any(iou((vx1, vy1, vx2, vy2), ab[:4]) >= 0.35 for ab in air_boxes):
                    continue
                v1_kept.append((vx1, vy1, vx2, vy2, "v1"))

            is_weak_only = not has_miss
            if is_weak_only:
                weak_only_count += 1
            else:
                miss_count += 1

            primary_box = next((b for b in air_boxes if b[4] == "air_miss"), air_boxes[0])
            fi = fidxs[u_idx]
            fname = f"air_{tag}_{fi:06d}"
            tmp_img = OUT_DATASET_DIR / "images" / "train" / f"{fname}.jpg"
            cv2.imwrite(str(tmp_img), uniq_1080[u_idx], [int(cv2.IMWRITE_JPEG_QUALITY), 92])
            collected.append(
                {
                    "name": fname,
                    "tag": tag,
                    "court": court_tag,
                    "img_path": tmp_img,
                    "primary_box": primary_box,
                    "air_boxes": air_boxes,
                    "v1_boxes": v1_kept,
                    "all_boxes": v1_kept + air_boxes,
                    "is_weak": is_weak_only,
                }
            )

    cap.release()
    elapsed = time.time() - t0
    stat = {
        "court": court_tag,
        "bursts_done": bursts_done,
        "cand_tracks": cand_tracks_tot,
        "anchored_tracks": anchored_tracks_tot,
        "harvested": len(collected),
        "target": target_n,
        "miss_frames": miss_count,
        "weak_only_frames": weak_only_count,
        "air_boxes": sum(len(r["air_boxes"]) for r in collected),
        "v1_union_boxes": sum(len(r["v1_boxes"]) for r in collected),
        "elapsed_sec": round(elapsed, 1),
    }
    print(
        f"  {tag:14s} ({court_tag}): bursts={bursts_done}/{n_bursts} tracks={anchored_tracks_tot}/{cand_tracks_tot} "
        f"-> frames={len(collected)}/{target_n} (miss={miss_count}, weak_only={weak_only_count}) in {elapsed:.1f}s",
        flush=True,
    )
    return collected, stat


def main() -> None:
    t_start = time.time()
    v1_tr, v1_va = copy_v1_dataset()
    print(f"Copied v1 dataset: {v1_tr} train + {v1_va} val = {v1_tr + v1_va} frames", flush=True)

    coco = YOLO(str(COCO_MODEL))
    blue_v1 = YOLO(str(BLUE_V1_MODEL))
    rng = random.Random(2026)

    new_records: List[dict] = []
    per_source: Dict[str, dict] = {}
    for tag, rel, court_tag, target_n, poly, xb in SOURCES:
        recs, stat = harvest_source(tag, rel, court_tag, target_n, poly, xb, coco, blue_v1, rng)
        new_records.extend(recs)
        per_source[tag] = stat

    # Stratified 85/15 train/val split for new airborne frames
    by_tag: Dict[str, List[dict]] = {}
    for r in new_records:
        by_tag.setdefault(r["tag"], []).append(r)
    n_tr, n_va = 0, 0
    for tag, grp in by_tag.items():
        rng.shuffle(grp)
        val_cut = max(1, int(round(len(grp) * 0.15)))
        for idx, r in enumerate(grp):
            split = "val" if idx < val_cut else "train"
            if split == "val":
                dst = OUT_DATASET_DIR / "images" / "val" / r["img_path"].name
                shutil.move(str(r["img_path"]), str(dst))
                r["img_path"] = dst
                n_va += 1
            else:
                n_tr += 1
            write_yolo_label(OUT_DATASET_DIR / "labels" / split / f"{r['name']}.txt", r["all_boxes"])

    yaml_text = (
        f"path: {OUT_DATASET_DIR}\n"
        f"train: images/train\n"
        f"val: images/val\n"
        f"names:\n"
        f"  0: dodgeball\n"
    )
    (OUT_DATASET_DIR / "data.yaml").write_text(yaml_text)
    render_qa_sheets(new_records)

    miss_tot = sum(1 for r in new_records if not r["is_weak"])
    weak_tot = sum(1 for r in new_records if r["is_weak"])
    ct3_tot = sum(1 for r in new_records if r["court"] == "ct3")
    ct1_tot = sum(1 for r in new_records if r["court"] == "ct1")
    summary = {
        "method": "yolo_anchored_ballistic_propagation",
        "v1_frames": v1_tr + v1_va,
        "new_frames": len(new_records),
        "new_ct3": ct3_tot,
        "new_ct1": ct1_tot,
        "new_miss_frames": miss_tot,
        "new_weak_only_frames": weak_tot,
        "miss_pct": round(100.0 * miss_tot / max(1, len(new_records)), 1),
        "new_train": n_tr,
        "new_val": n_va,
        "dataset_total": v1_tr + v1_va + len(new_records),
        "dataset_train": v1_tr + n_tr,
        "dataset_val": v1_va + n_va,
        "new_air_boxes": sum(len(r["air_boxes"]) for r in new_records),
        "v1_union_boxes": sum(len(r["v1_boxes"]) for r in new_records),
        "per_source": per_source,
        "elapsed_sec": round(time.time() - t_start, 1),
    }
    DEBUG_DIR.mkdir(parents=True, exist_ok=True)
    (DEBUG_DIR / "blue_foam_v2_anchor_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"\n=== BLUE-FOAM V2 ANCHORED DATASET READY in {summary['elapsed_sec']:.1f}s ===")
    print(json.dumps(summary, indent=2))
    print(f"QA sheets: {DEBUG_DIR}/blue_foam_v2_airborne_qa.jpg & blue_foam_v2_airborne_crops.jpg")


if __name__ == "__main__":
    main()
