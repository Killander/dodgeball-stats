#!/usr/bin/env python3
"""Step 1A: Zero-shot v2_multigym green-ball detection check on Tier A WC 2026 Foam courts."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from ultralytics import YOLO

from paths import get_pipeline_dir, get_videos_dir

V2_DIR = get_pipeline_dir()
LIVE_DIR = get_videos_dir() / "Dodgeball Live" / "Sweden"
MODEL_PATH = V2_DIR / "runs" / "dodgeball_yolo11s_1280_v2_multigym" / "weights" / "best.pt"
OUT_JSON = V2_DIR / "outputs" / "tier_a_foam_zeroshot.json"
OUT_DEBUG = V2_DIR / "debug" / "wc2026_audit"

VIDEOS = [
    ("ct1_eng_w", "Ct 1", "Foam Women vs England", "England vs Sweden [Foam Women].mp4"),
    ("ct2_hkg_x", "Ct 2", "Foam Mixed vs Hong Kong", "Hong Kong vs Sweden [Foam Mixed].mp4"),
    ("ct3_ind_x", "Ct 3", "Foam Mixed vs India", "India vs Sweden [Foam Mixed].mp4"),
    ("ct3_ita_w", "Ct 3", "Foam Women vs Italy", "Italy vs Sweden [Foam Women].mp4"),
    ("ct3_jpn_x", "Ct 3", "Foam Mixed vs Japan", "Japan vs Sweden [Foam Mixed].mp4"),
    ("ct3_pur_m", "Ct 3", "Foam Men vs Puerto Rico", "Puerto Rico vs Sweden [Foam Men].mp4"),
]

PCTS = [0.15, 0.30, 0.45, 0.60, 0.75, 0.85]


def load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for path in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    ):
        if Path(path).exists():
            return ImageFont.truetype(path, size=size)
    return ImageFont.load_default()


def read_frame_retry(cap: cv2.VideoCapture, target: int, total: int) -> tuple[np.ndarray, int]:
    step = max(1, int(total * 0.01))
    for off in (0, step, -step, 2 * step, -2 * step):
        idx = max(0, min(total - 1, target + off))
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, frm = cap.read()
        if ok and frm is not None and frm.size > 0 and float(frm.mean()) > 4.0:
            return frm, idx
    raise RuntimeError(f"Could not read frame near {target}")


def annotate_frame(frame: np.ndarray, boxes_xyxy: np.ndarray, confs: np.ndarray, title: str, tw: int = 960, th: int = 540) -> Image.Image:
    h, w = frame.shape[:2]
    vis = cv2.resize(frame, (tw, th), interpolation=cv2.INTER_AREA)
    sx, sy = tw / w, th / h
    rgb = cv2.cvtColor(vis, cv2.COLOR_BGR2RGB)
    img = Image.fromarray(rgb)
    draw = ImageDraw.Draw(img)
    f_box = load_font(13)
    f_hdr = load_font(17)

    for (x1, y1, x2, y2), cf in zip(boxes_xyxy, confs):
        rx1, ry1, rx2, ry2 = x1 * sx, y1 * sy, x2 * sx, y2 * sy
        color = (40, 255, 90) if cf >= 0.25 else (255, 195, 30)
        draw.rectangle([rx1, ry1, rx2, ry2], outline=color, width=3)
        lbl = f"{cf:.2f}"
        draw.rectangle([rx1, max(0, ry1 - 16), rx1 + 42, max(16, ry1)], fill=(0, 0, 0))
        draw.text((rx1 + 3, max(0, ry1 - 15)), lbl, fill=color, font=f_box)

    draw.rectangle([0, 0, tw, 28], fill=(12, 20, 32))
    draw.text((8, 5), title, fill=(255, 225, 110), font=f_hdr)
    return img


def save_grid(rows: list[list[Image.Image]], banner: str, out_path: Path, tw: int = 960, th: int = 540) -> None:
    cols = max(len(r) for r in rows)
    pad = 8
    bh = 44
    W = cols * tw + (cols + 1) * pad
    H = bh + pad + len(rows) * (th + pad)
    canvas = Image.new("RGB", (W, H), (16, 20, 26))
    draw = ImageDraw.Draw(canvas)
    draw.rectangle([0, 0, W, bh], fill=(12, 28, 52))
    draw.text((pad, 10), banner, fill=(255, 220, 80), font=load_font(22))
    for ri, r in enumerate(rows):
        for ci, tile in enumerate(r):
            canvas.paste(tile, (pad + ci * (tw + pad), bh + pad + ri * (th + pad)))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, format="JPEG", quality=88)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(MODEL_PATH))
    ap.add_argument("--out-prefix", default="tier_a_foam")
    ap.add_argument("--only", default="", help="Comma-separated slugs to test (e.g. ct1_eng_w,ct3_ind_x)")
    args = ap.parse_args()

    model_path = Path(args.model)
    out_json = V2_DIR / "outputs" / f"{args.out_prefix}_zeroshot.json"
    only_set = {x.strip() for x in args.only.split(",") if x.strip()}
    selected_videos = [v for v in VIDEOS if not only_set or v[0] in only_set]

    model = YOLO(str(model_path))
    report = {"model": str(model_path), "imgsz": 1280, "conf_floor": 0.14, "hi_thresh": 0.25, "videos": []}
    tiles_by_slug: dict[str, list[Image.Image]] = {}

    for slug, ct, label, fname in selected_videos:
        vpath = LIVE_DIR / fname
        cap = cv2.VideoCapture(str(vpath))
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        frames = []
        frame_infos = []
        for pct in PCTS:
            frm, fidx = read_frame_retry(cap, int(total * pct), total)
            frames.append(frm)
            frame_infos.append((pct, fidx, fidx / fps if fps > 0 else 0.0))
        cap.release()

        results = model.predict(frames, imgsz=1280, conf=0.14, verbose=False)
        per_frame = []
        tiles = []
        hi_counts, lo_counts = [], []
        for (pct, fidx, tsec), frm, res in zip(frame_infos, frames, results):
            if res.boxes is not None and len(res.boxes) > 0:
                xyxy = res.boxes.xyxy.cpu().numpy()
                confs = res.boxes.conf.cpu().numpy()
            else:
                xyxy = np.zeros((0, 4), dtype=np.float32)
                confs = np.zeros((0,), dtype=np.float32)
            n_hi = int(np.sum(confs >= 0.25))
            n_lo = int(np.sum((confs >= 0.14) & (confs < 0.25)))
            hi_counts.append(n_hi)
            lo_counts.append(n_lo)
            mm, ss = divmod(int(round(tsec)), 60)
            per_frame.append({"pct": pct, "frame": fidx, "t_sec": round(tsec, 1), "hi": n_hi, "lo": n_lo, "confs": [round(float(c), 3) for c in confs]})
            tiles.append(annotate_frame(frm, xyxy, confs, f"{ct} | {label} ({w}x{h}) | {int(pct*100)}% ({mm:02d}:{ss:02d}) | hi={n_hi} lo={n_lo}"))

        summary = {
            "slug": slug,
            "court": ct,
            "label": label,
            "file": fname,
            "width": w,
            "height": h,
            "fps": round(fps, 3),
            "mean_hi": round(float(np.mean(hi_counts)), 2),
            "mean_lo": round(float(np.mean(lo_counts)), 2),
            "min_hi": int(np.min(hi_counts)),
            "max_hi": int(np.max(hi_counts)),
            "frames": per_frame,
        }
        report["videos"].append(summary)
        tiles_by_slug[slug] = tiles
        print(f"{slug:10s} ({ct}, {w}x{h}): mean_hi={summary['mean_hi']:.2f} (min={summary['min_hi']}, max={summary['max_hi']}), mean_lo={summary['mean_lo']:.2f}")

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2) + "\n")

    sel_4 = [0, 1, 3, 4]
    sel_3 = [0, 2, 4]
    sheet_12_slugs = [s for s in ("ct1_eng_w", "ct2_hkg_x") if s in tiles_by_slug]
    if sheet_12_slugs:
        rows_12 = []
        for s in sheet_12_slugs:
            rows_12.append([tiles_by_slug[s][i] for i in sel_4[:2]])
            rows_12.append([tiles_by_slug[s][i] for i in sel_4[2:]])
        p12_name = f"{args.out_prefix}_zeroshot_ct1.jpg" if sheet_12_slugs == ["ct1_eng_w"] else f"{args.out_prefix}_zeroshot_ct1_ct2.jpg"
        save_grid(rows_12, f"Zero-Shot {model_path.parent.parent.name} — {', '.join(sheet_12_slugs)} [green >= 0.25, amber 0.14-0.25]", OUT_DEBUG / p12_name)

    sheet_3_slugs = [s for s in ("ct3_ind_x", "ct3_ita_w", "ct3_jpn_x", "ct3_pur_m") if s in tiles_by_slug]
    if sheet_3_slugs:
        rows_3 = [[tiles_by_slug[s][i] for i in sel_3] for s in sheet_3_slugs]
        save_grid(rows_3, f"Zero-Shot {model_path.parent.parent.name} — Live Ct 3 [green >= 0.25, amber 0.14-0.25]", OUT_DEBUG / f"{args.out_prefix}_zeroshot_ct3.jpg")
    print(f"Saved {out_json} and contact sheets.")


if __name__ == "__main__":
    main()
