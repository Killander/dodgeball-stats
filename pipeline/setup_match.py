"""One-time match setup helper for DodgeballVision v2.

Usage:
  1) Interactive court calibration (click FL -> FR -> NR -> NL corners on Frame 1):
       python setup_match.py --video match.mp4 --court-out configs/my_court.json --interactive
  2) Non-interactive grid export (for AI-assisted corner reading without a display):
       python setup_match.py --video match.mp4 --export-grid debug/my_grid.jpg
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np

from court import CourtGeometry


def export_calibration_grid(video_path: str | Path, out_jpg: str | Path, sec: float = 1.0) -> None:
    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 60.0
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(sec * fps)))
    ret, frame = cap.read()
    cap.release()
    assert ret, f"Could not read frame at {sec}s from {video_path}"

    h, w = frame.shape[:2]
    grid = frame.copy()
    step = 200 if w >= 3000 else 100
    for x in range(0, w, step):
        cv2.line(grid, (x, 0), (x, h), (0, 255, 255), 2 if x % (step * 2) == 0 else 1)
        cv2.putText(grid, str(x), (x + 4, 48), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 0, 0), 4)
        cv2.putText(grid, str(x), (x + 4, 48), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 255, 255), 2)
    for y in range(0, h, step):
        cv2.line(grid, (0, y), (w, y), (0, 255, 255), 2 if y % (step * 2) == 0 else 1)
        cv2.putText(grid, str(y), (8, y + 36), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 0, 0), 4)
        cv2.putText(grid, str(y), (8, y + 36), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 255, 255), 2)

    Path(out_jpg).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_jpg), cv2.resize(grid, (1920, 1080)), [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    print(f"Exported coordinate grid ({w}x{h} source coords) to {out_jpg}")


def interactive_calibrate(
    video_path: str | Path,
    court_out: str | Path,
    sec: float = 1.0,
    length_m: float = 16.0,
    width_m: float = 8.0,
) -> None:
    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 60.0
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(sec * fps)))
    ret, frame = cap.read()
    cap.release()
    assert ret, f"Could not read frame at {sec}s from {video_path}"

    h, w = frame.shape[:2]
    disp_w, disp_h = 1600, int(round(1600 * h / w))
    sx, sy = w / disp_w, h / disp_h
    labels = ["FL (Far-Left)", "FR (Far-Right)", "NR (Near-Right)", "NL (Near-Left)"]
    clicks: List[Tuple[float, float]] = []

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN and len(clicks) < 4:
            clicks.append((x * sx, y * sy))

    win = "DodgeballVision Setup: Click FL -> FR -> NR -> NL (r=reset, q=cancel)"
    cv2.namedWindow(win)
    cv2.setMouseCallback(win, on_mouse)

    while True:
        vis = cv2.resize(frame, (disp_w, disp_h))
        prompt = f"Click corner {len(clicks) + 1}/4: {labels[len(clicks)]}" if len(clicks) < 4 else "Press ENTER to save or 'r' to reset"
        cv2.putText(vis, prompt, (20, 42), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 4)
        cv2.putText(vis, prompt, (20, 42), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2)
        for idx, (cx, cy) in enumerate(clicks):
            px, py = int(cx / sx), int(cy / sy)
            cv2.circle(vis, (px, py), 8, (0, 0, 255), -1)
            cv2.putText(vis, labels[idx][:2], (px + 10, py - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        if len(clicks) == 4:
            pts = np.array([(int(cx / sx), int(cy / sy)) for cx, cy in clicks], dtype=np.int32)
            cv2.polylines(vis, [pts], True, (0, 255, 0), 2)
        cv2.imshow(win, vis)
        key = cv2.waitKey(30) & 0xFF
        if key == ord("q"):
            break
        if key == ord("r"):
            clicks.clear()
        if key in (13, 10, 32) and len(clicks) == 4:
            court = CourtGeometry(
                corners_px={"FL": clicks[0], "FR": clicks[1], "NR": clicks[2], "NL": clicks[3]},
                length_m=length_m,
                width_m=width_m,
                image_width=w,
                image_height=h,
            )
            court.to_json(court_out)
            print(f"Saved calibrated court to {court_out}")
            break
    cv2.destroyAllWindows()


def verify_court_overlay(
    video_path: str | Path,
    court_json: str | Path,
    out_jpg: str | Path,
    sec: float = 1.0,
) -> None:
    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 60.0
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(sec * fps)))
    ret, frame = cap.read()
    cap.release()
    assert ret, f"Could not read frame at {sec}s from {video_path}"

    court = CourtGeometry.from_json(court_json)
    vis = court.draw_overlay(frame, draw_grid=True)
    fl = np.array(court.m_to_px1080(0.0, 0.0))
    fr = np.array(court.m_to_px1080(0.0, court.width_m))
    far_ppm_1080 = float(np.linalg.norm(fr - fl)) / max(1.0, court.width_m)
    banner = (
        f"{Path(court_json).name} | {court.length_m:.0f}x{court.width_m:.0f}m | "
        f"far_ppm_1080={far_ppm_1080:.1f} px/m | out_side={court.out_side}"
    )
    cv2.rectangle(vis, (0, 0), (vis.shape[1], 56), (12, 20, 32), -1)
    cv2.putText(vis, banner, (18, 39), cv2.FONT_HERSHEY_SIMPLEX, 1.15, (0, 235, 255), 3)
    Path(out_jpg).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_jpg), cv2.resize(vis, (1920, 1080)), [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    print(f"Saved court verification overlay to {out_jpg} (far_ppm_1080={far_ppm_1080:.1f} px/m)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--sec", type=float, default=1.0)
    ap.add_argument("--export-grid", default=None)
    ap.add_argument("--court-out", default=None)
    ap.add_argument("--verify-court", default=None)
    ap.add_argument("--verify-out", default=None)
    ap.add_argument("--interactive", action="store_true")
    ap.add_argument("--length-m", type=float, default=16.0)
    ap.add_argument("--width-m", type=float, default=8.0)
    args = ap.parse_args()

    if args.export_grid:
        export_calibration_grid(args.video, args.export_grid, sec=args.sec)
    if args.verify_court and args.verify_out:
        verify_court_overlay(args.video, args.verify_court, args.verify_out, sec=args.sec)
    if args.interactive and args.court_out:
        interactive_calibrate(args.video, args.court_out, sec=args.sec, length_m=args.length_m, width_m=args.width_m)
