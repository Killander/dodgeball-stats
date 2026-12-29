#!/usr/bin/env python3
"""Scan only long inter-set gaps (>= 235 s) or video tails (>= 180 s) with relaxed thresholds
to propose missed 6v6 opening rushes for visual QA before merging into sets.json.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from ultralytics import YOLO

from court import CourtGeometry
from paths import get_pipeline_dir, get_videos_dir
from segment_sets import detect_sweden_side_yellow

V2_DIR = get_pipeline_dir()
LIVE_DIR = get_videos_dir() / "Dodgeball Live" / "Sweden"
BLUE_MODEL = V2_DIR / "runs" / "dodgeball_yolo11s_1280_bangkok_blue_foam" / "weights" / "best.pt"
QA_PATH = V2_DIR / "debug" / "wc2026_audit" / "sets_qa" / "gap_fill_qa.jpg"
CAND_JSON = V2_DIR / "debug" / "wc2026_audit" / "sets_qa" / "gap_fill_candidates.json"

TARGETS = [
    ("ct1_foam_women_eng", "England vs Sweden [Foam Women].mp4", "wc2026_ct1_foam_women_eng_court.json", "wc2026_ct1_foam_women_eng_sets.json", "England"),
    ("ct3_foam_women_ita", "Italy vs Sweden [Foam Women].mp4", "wc2026_ct3_foam_women_ita_court.json", "wc2026_ct3_foam_women_ita_sets.json", "Italy"),
    ("ct3_foam_mixed_jpn", "Japan vs Sweden [Foam Mixed].mp4", "wc2026_ct3_foam_mixed_jpn_court.json", "wc2026_ct3_foam_mixed_jpn_sets.json", "Japan"),
]


def load_font(sz: int):
    for p in ("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf"):
        if Path(p).exists():
            return ImageFont.truetype(p, sz)
    return ImageFont.load_default()


def scan_gap(cap: cv2.VideoCapture, fps: float, court: CourtGeometry, model: YOLO, t0: float, t1: float) -> Tuple[List[float], List[int], List[List[Tuple[float, float]]]]:
    half_L = court.length_m / 2.0
    times, counts, balls_px = [], [], []
    buf_f, buf_t = [], []

    def flush():
        if not buf_f:
            return
        res_list = model.predict(buf_f, imgsz=1280, conf=0.14, verbose=False)
        for ts, res in zip(buf_t, res_list):
            n_cl = 0
            pts = []
            if res.boxes is not None and len(res.boxes) > 0:
                for b in res.boxes.xyxy.cpu().numpy():
                    cx, cy = float((b[0] + b[2]) * 0.5), float((b[1] + b[3]) * 0.5)
                    xm, ym = court.px1080_to_m(cx, cy)
                    if abs(xm - half_L) <= 1.45 and -0.5 <= ym <= court.width_m + 0.5:
                        n_cl += 1
                        pts.append((cx, cy))
            times.append(round(ts, 1))
            counts.append(n_cl)
            balls_px.append(pts)
        buf_f.clear()
        buf_t.clear()

    step_f = max(1, int(round(fps)))
    start_f = int(round(t0 * fps))
    end_f = int(round(t1 * fps))
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_f)
    fi = start_f
    while fi <= end_f:
        if (fi - start_f) % step_f == 0:
            ok, frm = cap.read()
            if not ok or frm is None:
                break
            im = frm if (frm.shape[1] == 1920 and frm.shape[0] == 1080) else cv2.resize(frm, (1920, 1080), interpolation=cv2.INTER_AREA)
            buf_f.append(im)
            buf_t.append(fi / fps)
            if len(buf_f) >= 16:
                flush()
        else:
            if not cap.grab():
                break
        fi += 1
    flush()
    return times, counts, balls_px


def find_relaxed_rushes(times: List[float], counts: List[int]) -> List[dict]:
    n = len(times)
    cands = []
    i = 0
    while i < n:
        if counts[i] >= 2:
            j = i
            pk = counts[i]
            while j + 1 < n and counts[j + 1] >= 2:
                j += 1
                pk = max(pk, counts[j])
            if (j - i + 1) >= 2:
                # Look for sharp drop to <= 1 within 5 s staying low >= 6 s (at least 5 of 6)
                drop = None
                for k in range(j + 1, min(n, j + 6)):
                    if counts[k] <= 1:
                        drop = k
                        break
                if drop is not None:
                    win = counts[drop : min(n, drop + 7)]
                    if len(win) >= 5 and sum(1 for c in win if c <= 1) >= len(win) - 1 and not any(c >= 3 for c in win[:5]):
                        cands.append({"rush_sec": int(round(times[drop])), "peak": int(pk), "plat_len": j - i + 1})
                        i = drop + 8
                        continue
            i = j + 1
        else:
            i += 1
    # Deduplicate within 35 s keeping later rush
    dedup = []
    for c in cands:
        if dedup and c["rush_sec"] - dedup[-1]["rush_sec"] < 35:
            dedup[-1] = c
        else:
            dedup.append(c)
    return dedup


def main() -> None:
    model = YOLO(str(BLUE_MODEL))
    all_cands = []
    tiles = []
    f_lbl = load_font(14)

    for slug, vname, court_fn, sets_fn, opp in TARGETS:
        vpath = LIVE_DIR / vname
        court = CourtGeometry.from_json(V2_DIR / "configs" / court_fn)
        sets_data = json.loads((V2_DIR / "configs" / sets_fn).read_text())
        cap = cv2.VideoCapture(str(vpath))
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 60.0)
        dur = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) / fps

        # Identify gaps >= 235 s between consecutive rush_sec, plus head >= 180 s and tail >= 180 s
        gaps = []
        if sets_data and sets_data[0]["rush_sec"] >= 240:
            gaps.append(("head", 5.0, max(10.0, sets_data[0]["rush_sec"] - 15.0)))
        for idx in range(len(sets_data) - 1):
            a = sets_data[idx]
            b = sets_data[idx + 1]
            dt = b["rush_sec"] - a["rush_sec"]
            if dt >= 235:
                gaps.append((f"S{a['set_num']:02d}->S{b['set_num']:02d}", float(a["rush_sec"] + 35), float(b["rush_sec"] - 15)))
        if sets_data and (dur - sets_data[-1]["rush_sec"]) >= 210:
            gaps.append(("tail", float(sets_data[-1]["rush_sec"] + 35), float(dur - 5)))

        print(f"\n=== {slug} (dur={dur:.0f}s): scanning {len(gaps)} gap(s) ===")
        for label, g0, g1 in gaps:
            print(f"  gap {label}: {g0:.0f}..{g1:.0f}s ({g1-g0:.0f}s)", flush=True)
            times, counts, balls_px = scan_gap(cap, fps, court, model, g0, g1)
            rushes = find_relaxed_rushes(times, counts)
            t_arr = np.array(times) if times else np.array([0.0])
            for ri, rc in enumerate(rushes):
                init_s = max(0, rc["rush_sec"] - 4)
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(init_s * fps)))
                ok, frm = cap.read()
                if not ok or frm is None:
                    continue
                im1080 = frm if (frm.shape[1] == 1920 and frm.shape[0] == 1080) else cv2.resize(frm, (1920, 1080), interpolation=cv2.INTER_AREA)
                swe_side, ns, fs = detect_sweden_side_yellow(im1080, court)
                cid = f"{slug}_{len(all_cands)+1:02d}"
                entry = {
                    "cid": cid,
                    "slug": slug,
                    "sets_fn": sets_fn,
                    "opponent": opp,
                    "gap": label,
                    "rush_sec": rc["rush_sec"],
                    "init_sec": init_s,
                    "peak": rc["peak"],
                    "plat_len": rc["plat_len"],
                    "swe_side": swe_side,
                    "yellow_scores": [ns, fs],
                }
                all_cands.append(entry)
                print(f"    CAND {cid}: rush={rc['rush_sec']}s ({rc['rush_sec']//60:02d}:{rc['rush_sec']%60:02d}) pk={rc['peak']} plat={rc['plat_len']}s swe={swe_side}")

                tw, th = 640, 360
                vis = cv2.resize(im1080, (tw, th), interpolation=cv2.INTER_AREA)
                img = Image.fromarray(cv2.cvtColor(vis, cv2.COLOR_BGR2RGB))
                dr = ImageDraw.Draw(img)
                ti = int(np.argmin(np.abs(t_arr - init_s)))
                sx, sy = tw / 1920.0, th / 1080.0
                for bx, by in balls_px[ti]:
                    dr.ellipse([bx * sx - 5, by * sy - 5, bx * sx + 5, by * sy + 5], outline=(40, 255, 90), width=2)
                mm, ss = divmod(rc["rush_sec"], 60)
                dr.rectangle([0, 0, tw, 24], fill=(0, 0, 0))
                dr.text((5, 4), f"{cid} [{label}] rush {mm:02d}:{ss:02d} ({rc['rush_sec']}s) pk={rc['peak']} swe={swe_side}", fill=(255, 225, 100), font=f_lbl)
                tiles.append(img)
        cap.release()

    CAND_JSON.parent.mkdir(parents=True, exist_ok=True)
    CAND_JSON.write_text(json.dumps(all_cands, indent=2) + "\n")
    if tiles:
        tw, th, cols, pad, bh = 640, 360, 4, 6, 44
        rows = math.ceil(len(tiles) / cols)
        canvas = Image.new("RGB", (cols * tw + (cols + 1) * pad, bh + pad + rows * (th + pad)), (16, 20, 26))
        dr = ImageDraw.Draw(canvas)
        dr.rectangle([0, 0, canvas.width, bh], fill=(12, 28, 52))
        dr.text((8, 10), f"Gap-Fill Opening Rush Candidates ({len(tiles)} found across England/Italy/Japan — inspect before merging!)", fill=(255, 220, 80), font=load_font(20))
        for i, img in enumerate(tiles):
            r, c = divmod(i, cols)
            canvas.paste(img, (pad + c * (tw + pad), bh + pad + r * (th + pad)))
        canvas.save(QA_PATH, format="JPEG", quality=88)
        print(f"\nSaved {QA_PATH} and {CAND_JSON} ({len(all_cands)} candidates)")
    else:
        print("\nNo gap-fill candidates found.")


if __name__ == "__main__":
    main()
