"""Render an annotated 1080p H.264 verification video for DodgeballVision v2.

Overlays:
  - Calibrated court perimeter, center line, and attack lines
  - Tracked players with persistent roster names (dimmed when OUT)
  - Tracked foam balls + trailing flight arcs
  - Live 2D top-down court minimap (top-right)
  - Live scoreboard & running Hit/Miss ratios (top-left)
  - Highlighted THROW -> HIT / MISS banner when events occur
"""
from __future__ import annotations

import argparse
import json
import subprocess
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

import cv2
import imageio_ffmpeg
import numpy as np

from court import CourtGeometry


def _ascii_label(text: str) -> str:
    """Fold Swedish/Latin diacritics to ASCII so OpenCV Hershey fonts never render '??'."""
    if not text:
        return ""
    table = str.maketrans({
        "Ö": "O", "ö": "o",
        "Ä": "A", "ä": "a",
        "Å": "A", "å": "a",
        "É": "E", "é": "e",
        "Ü": "U", "ü": "u",
    })
    return text.translate(table).encode("ascii", "ignore").decode("ascii")


def render_verification_video(
    video_path: str | Path,
    court_json: str | Path,
    players_json: str | Path,
    balls_json: str | Path,
    events_json: str | Path,
    out_mp4: str | Path,
    out_fps: int = 30,
    out_w: int = 1920,
    out_h: int = 1080,
    start_sec: float = 0.0,
    end_sec: float | None = None,
) -> None:
    court = CourtGeometry.from_json(court_json)
    pdata = json.loads(Path(players_json).read_text())
    bdata = json.loads(Path(balls_json).read_text())
    edata = json.loads(Path(events_json).read_text())

    events = edata["events"]
    near_team = edata.get("near_team") or pdata.get("near_team") or "Red"
    far_team = edata.get("far_team") or pdata.get("far_team") or "Teal"

    # Index player states per frame
    player_frames: Dict[str, Dict[int, dict]] = {}
    player_meta: Dict[str, dict] = {}
    for pid, info in pdata["players"].items():
        player_meta[pid] = {"name": info["name"], "team": info["team"], "pid": pid}
        player_frames[pid] = {h["f"]: h for h in info["history"]}

    # Index ball detections and trails per frame (1080p coords); hide short motion-only noise tracks
    balls_by_frame: Dict[int, List[tuple]] = defaultdict(list)
    for tr in bdata["tracks"]:
        pts = tr["points"]
        if not pts:
            continue
        has_yolo = any(len(p) >= 7 and p[6] >= 0.14 for p in pts)
        if not has_yolo:
            disp = float(np.hypot(pts[-1][2] - pts[0][2], pts[-1][3] - pts[0][3]))
            if len(pts) < 9 or disp < 150.0:
                continue
        for k, pt in enumerate(pts):
            f = int(pt[0])
            trail = [(p[2], p[3]) for p in pts[max(0, k - 12) : k + 1]]
            balls_by_frame[f].append((tr["tid"], pt[2], pt[3], pt[4], pt[5], trail))

    cap = cv2.VideoCapture(str(video_path))
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 60.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    start_f = int(round(start_sec * src_fps))
    end_f = min(total_frames, int(round(end_sec * src_fps))) if end_sec is not None else total_frames
    step = max(1, int(round(src_fps / out_fps)))
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_f)

    Path(out_mp4).parent.mkdir(parents=True, exist_ok=True)
    ffmpeg_bin = imageio_ffmpeg.get_ffmpeg_exe()
    cmd = [
        ffmpeg_bin,
        "-y",
        "-f", "rawvideo",
        "-vcodec", "rawvideo",
        "-s", f"{out_w}x{out_h}",
        "-pix_fmt", "bgr24",
        "-r", str(src_fps / step),
        "-i", "-",
        "-an",
        "-vcodec", "libx264",
        "-pix_fmt", "yuv420p",
        "-preset", "fast",
        "-crf", "24",
        "-movflags", "+faststart",
        str(out_mp4),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.DEVNULL)

    # Pre-scale court lines to 1080p
    sx, sy = out_w / court.image_width, out_h / court.image_height

    def m2px_out(xm: float, ym: float):
        x, y = court.m_to_px(xm, ym)
        return int(round(x * sx)), int(round(y * sy))

    L, W = court.length_m, court.width_m
    ao = court.attack_line_offset_m
    poly_pts = np.array([m2px_out(0, 0), m2px_out(0, W), m2px_out(L, W), m2px_out(L, 0)], dtype=np.int32)

    t0 = time.time()
    written = 0
    fidx = start_f
    last_state: Dict[str, dict] = {}

    while fidx < end_f:
        if (fidx - start_f) % step != 0:
            if not cap.grab():
                break
            fidx += 1
            continue
        ret, frame = cap.read()
        if not ret:
            break

        t_sec = fidx / src_fps
        vis = frame if (frame.shape[1] == out_w and frame.shape[0] == out_h) else cv2.resize(frame, (out_w, out_h), interpolation=cv2.INTER_LINEAR)

        # 1. Court lines (subtle overlay)
        cv2.polylines(vis, [poly_pts], True, (0, 220, 0), 2, cv2.LINE_AA)
        cv2.line(vis, m2px_out(L / 2, 0), m2px_out(L / 2, W), (255, 255, 0), 2, cv2.LINE_AA)
        cv2.line(vis, m2px_out(L / 2 - ao, 0), m2px_out(L / 2 - ao, W), (0, 165, 255), 1, cv2.LINE_AA)
        cv2.line(vis, m2px_out(L / 2 + ao, 0), m2px_out(L / 2 + ao, W), (0, 165, 255), 1, cv2.LINE_AA)

        # 2. Players
        minimap_players = []
        for pid, meta in player_meta.items():
            st = (
                player_frames[pid].get(fidx)
                or player_frames[pid].get(fidx - 1)
                or player_frames[pid].get(fidx + 1)
                or player_frames[pid].get(fidx - 2)
                or player_frames[pid].get(fidx + 2)
            )
            if st is not None:
                last_state[pid] = st
            st = last_state.get(pid)
            if st is None or st.get("bbox") is None:
                continue
            # Hide ghost box if player hasn't been seen recently (>0.6s)
            if not st.get("seen", True) and abs(fidx - st.get("f", fidx)) > int(0.6 * src_fps):
                continue

            is_out = st["status"] == "out"
            col_active = (50, 200, 255) if meta["team"].lower() == "sweden" else ((240, 240, 240) if meta["team"].lower() == "england" else ((50, 60, 245) if meta["team"] == near_team else (235, 210, 40)))
            minimap_players.append(
                {
                    "x_m": st["x_m"],
                    "y_m": st["y_m"],
                    "team": "Red" if meta["team"] == near_team else "Teal",
                    "color_bgr": col_active,
                    "status": st["status"],
                    "short": _ascii_label(meta["name"])[:4],
                }
            )

            bx1 = int(round(st["bbox"][0] * sx))
            by1 = int(round(st["bbox"][1] * sy))
            bx2 = int(round(st["bbox"][2] * sx))
            by2 = int(round(st["bbox"][3] * sy))
            disp_name = _ascii_label(meta["name"])
            if is_out:
                col = (130, 130, 130)
                thick = 1
                label = f"{disp_name} [OUT]"
            else:
                col = col_active
                thick = 2
                label = disp_name

            cv2.rectangle(vis, (bx1, by1), (bx2, by2), col, thick)
            (tw, th_t), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
            ly = max(th_t + 6, by1 - 6)
            cv2.rectangle(vis, (bx1, ly - th_t - 4), (bx1 + tw + 8, ly + 4), (20, 20, 20), -1)
            cv2.putText(vis, label, (bx1 + 4, ly), cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 2, cv2.LINE_AA)

        # 3. Balls + Trails
        b_list = balls_by_frame.get(fidx) or balls_by_frame.get(fidx - 1) or []
        minimap_balls = []
        for tid, cx, cy, bw, bh, trail in b_list:
            if len(trail) >= 2:
                pts_arr = np.array([(int(round(x)), int(round(y))) for x, y in trail], dtype=np.int32)
                cv2.polylines(vis, [pts_arr], False, (80, 255, 80), 2, cv2.LINE_AA)
            r = max(8, int(round(max(bw, bh) * 0.55)))
            cv2.circle(vis, (int(round(cx)), int(round(cy))), r, (0, 255, 0), 2, cv2.LINE_AA)
            xm, ym = court.px1080_to_m(cx, cy)
            if -1.0 <= xm <= L + 1.0 and -2.0 <= ym <= W + 2.0:
                minimap_balls.append({"x_m": xm, "y_m": ym})

        # 4. Highlight recent/active throw events (show arc + banner for 2.2s)
        n_throws = n_hits = n_blks = n_cats = 0
        f_throws = f_hits = f_blks = f_cats = 0
        recent_banner = None
        for ev in events:
            if ev["time_sec"] <= t_sec:
                res_s = ev.get("result", "Hit" if ev.get("is_hit") else "Miss")
                if ev["team"] == near_team:
                    n_throws += 1
                    if res_s == "Hit": n_hits += 1
                    elif res_s == "Catch":
                        f_cats += 1
                        if ev.get("is_block"): f_blks += 1
                    elif res_s == "Block": f_blks += 1
                else:
                    f_throws += 1
                    if res_s == "Hit": f_hits += 1
                    elif res_s == "Catch":
                        n_cats += 1
                        if ev.get("is_block"): n_blks += 1
                    elif res_s == "Block": n_blks += 1
                if t_sec - ev["time_sec"] <= 2.2:
                    recent_banner = ev
                    p0 = (int(ev["start_px"][0]), int(ev["start_px"][1]))
                    p1 = (int(ev["end_px"][0]), int(ev["end_px"][1]))
                    acol = {"Hit": (0, 255, 100), "Catch": (255, 230, 0), "Block": (0, 165, 255)}.get(res_s, (200, 200, 200))
                    cv2.arrowedLine(vis, p0, p1, acol, 3, cv2.LINE_AA, tipLength=0.06)

        # 5. Top-left Scoreboard HUD
        hud = vis.copy()
        cv2.rectangle(hud, (16, 16), (650, 148), (15, 18, 22), -1)
        cv2.addWeighted(hud, 0.78, vis, 0.22, 0, vis)
        cv2.rectangle(vis, (16, 16), (650, 148), (90, 90, 90), 1)
        mmss = f"{int(t_sec // 60):02d}:{t_sec % 60:05.2f}"
        cv2.putText(vis, f"DodgeballVision v2.3 {mmss}", (30, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (240, 240, 240), 2, cv2.LINE_AA)
        n_pct = (100.0 * n_hits / n_throws) if n_throws else 0.0
        f_pct = (100.0 * f_hits / f_throws) if f_throws else 0.0
        nc = (50, 210, 255) if near_team.lower() == "sweden" else ((240, 240, 240) if near_team.lower() == "england" else (80, 90, 255))
        fc = (50, 210, 255) if far_team.lower() == "sweden" else ((240, 240, 240) if far_team.lower() == "england" else (235, 210, 60))
        cv2.putText(vis, f"{_ascii_label(near_team)[:7]:7s}: {n_hits:2d}/{n_throws:2d} H ({n_pct:4.1f}%) | Blk:{n_blks} Cat:{n_cats}", (30, 88), cv2.FONT_HERSHEY_SIMPLEX, 0.62, nc, 2, cv2.LINE_AA)
        cv2.putText(vis, f"{_ascii_label(far_team)[:7]:7s}: {f_hits:2d}/{f_throws:2d} H ({f_pct:4.1f}%) | Blk:{f_blks} Cat:{f_cats}", (30, 124), cv2.FONT_HERSHEY_SIMPLEX, 0.62, fc, 2, cv2.LINE_AA)

        # 6. Event Callout Banner (bottom-left)
        if recent_banner is not None:
            res_s = recent_banner.get("result", "Hit" if recent_banner.get("is_hit") else "Miss")
            bcol = {"Hit": (0, 220, 80), "Catch": (255, 230, 0), "Block": (0, 165, 255)}.get(res_s, (175, 175, 175))
            tag = {"Hit": "HIT!", "Catch": "CATCH!", "Block": "BLOCK"}.get(res_s, "MISS")
            txt = _ascii_label(f"{tag:6s} {recent_banner['team']} {recent_banner['thrower']} -> {recent_banner['target'] or '?'}  ({recent_banner['peak_speed_mps']:.0f} m/s)")
            cv2.rectangle(vis, (16, out_h - 76), (800, out_h - 18), (18, 22, 26), -1)
            cv2.rectangle(vis, (16, out_h - 76), (800, out_h - 18), bcol, 2)
            cv2.putText(vis, txt, (32, out_h - 38), cv2.FONT_HERSHEY_SIMPLEX, 0.78, bcol, 2, cv2.LINE_AA)

        # 7. Top-right 2D Court Minimap
        mm = court.render_minimap(width_px=220, height_px=380, players=minimap_players, balls=minimap_balls)
        mh, mw = mm.shape[:2]
        vis[16 : 16 + mh, out_w - 16 - mw : out_w - 16] = mm
        cv2.rectangle(vis, (out_w - 16 - mw, 16), (out_w - 16, 16 + mh), (120, 120, 120), 1)

        proc.stdin.write(vis.tobytes())
        written += 1
        fidx += 1

    cap.release()
    proc.stdin.close()
    proc.wait()
    print(f"Rendered {written} frames to {out_mp4} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    _v2 = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--court", default=str(_v2 / "configs" / "kungsholmen_court.json"))
    ap.add_argument("--players", default=str(_v2 / "outputs" / "set1_players.json"))
    ap.add_argument("--balls", default=str(_v2 / "outputs" / "set1_balls.json"))
    ap.add_argument("--events", default=str(_v2 / "outputs" / "set1_events.json"))
    ap.add_argument("--out", default=str(_v2 / "outputs" / "set1_verified.mp4"))
    args = ap.parse_args()

    render_verification_video(args.video, args.court, args.players, args.balls, args.events, args.out)
