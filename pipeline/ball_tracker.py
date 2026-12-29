"""Stage 2: 60 FPS Multi-Ball Detector (Fine-Tuned YOLO) + Kalman Tracker + Throw Detector.

Tracks up to 6 foam balls simultaneously in 1080p image coordinates at 60 fps,
bridges brief occlusions with a constant-velocity Kalman predictor, and extracts
cross-court Throw arcs attributed to the exact active player who released the ball.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment
from ultralytics import YOLO

from court import CourtGeometry


@dataclass
class BallTrack:
    tid: int
    x: float
    y: float
    vx: float = 0.0
    vy: float = 0.0
    last_frame: int = 0
    missed: int = 0
    # History of (frame_idx, t_sec, x_1080, y_1080, w_1080, h_1080, conf)
    points: List[Tuple[int, float, float, float, float, float, float]] = field(default_factory=list)

    def predict(self, steps: int = 1, fps_scale: float = 1.0) -> Tuple[float, float]:
        # Mild damping for long misses, slight gravity (+y in image)
        step60 = steps * fps_scale
        px = self.x + self.vx * steps
        py = self.y + self.vy * steps + 0.35 * (step60 ** 2)
        return px, py

    def update(self, frame_idx: int, t_sec: float, x: float, y: float, w: float, h: float, conf: float) -> None:
        df = max(1, frame_idx - self.last_frame)
        obs_vx = (x - self.x) / df
        obs_vy = (y - self.y) / df
        if len(self.points) == 1:
            self.vx, self.vy = obs_vx, obs_vy
        else:
            alpha = 0.65 if df <= 2 else 0.5
            self.vx = alpha * obs_vx + (1.0 - alpha) * self.vx
            self.vy = alpha * obs_vy + (1.0 - alpha) * self.vy
        self.x, self.y = x, y
        self.last_frame = frame_idx
        self.missed = 0
        self.points.append((frame_idx, t_sec, x, y, w, h, conf))


class MultiBallTracker:
    """Kalman-predicted Hungarian tracker tailored for fast 60fps foam dodgeballs."""

    def __init__(
        self,
        max_missed: int = 7,
        max_jump_new: float = 95.0,
        max_pred_err: float = 58.0,
        high_conf: float = 0.25,
        low_conf: float = 0.14,
        fps_scale: float = 1.0,
    ) -> None:
        self.max_missed = max_missed
        self.max_jump_new = max_jump_new
        self.max_pred_err = max_pred_err
        self.high_conf = high_conf
        self.low_conf = low_conf
        self.fps_scale = fps_scale
        self.next_id = 1
        self.active: List[BallTrack] = []
        self.finished: List[BallTrack] = []

    def update(self, frame_idx: int, t_sec: float, dets: List[Tuple[float, float, float, float, float]]) -> None:
        """Three-tier ByteTrack association: high-conf YOLO -> low-conf blurred YOLO -> motion blobs."""
        high_yolo = [d for d in dets if d[4] >= self.high_conf]
        low_yolo = [d for d in dets if self.low_conf <= d[4] < self.high_conf]
        motion_dets = [d for d in dets if d[4] < self.low_conf]

        matched_tr = set()
        matched_high = set()
        matched_motion = set()

        def _match_subset(track_indices: List[int], sub_dets: List[Tuple[float, float, float, float, float]], pred_err: float) -> Tuple[set, set]:
            m_tr, m_det = set(), set()
            if not track_indices or not sub_dets:
                return m_tr, m_det
            BIG = 1e6
            cost = np.full((len(track_indices), len(sub_dets)), BIG, dtype=np.float64)
            for row_i, ti in enumerate(track_indices):
                tr = self.active[ti]
                df = max(1, frame_idx - tr.last_frame)
                if len(tr.points) >= 2:
                    px, py = tr.predict(df, fps_scale=self.fps_scale)
                    spd = float(np.hypot(tr.vx, tr.vy))
                    vel_pad = 0.35 if spd >= 12.0 else 0.25
                    gate = pred_err + 18.0 * (df - 1) + vel_pad * spd * df
                else:
                    px, py = tr.x, tr.y
                    gate = self.max_jump_new * (df * self.fps_scale)
                for j, (cx, cy, bw, bh, cf) in enumerate(sub_dets):
                    d = float(np.hypot(cx - px, cy - py))
                    if d <= gate:
                        cost[row_i, j] = d
            r_ind, c_ind = linear_sum_assignment(cost)
            for r, c in zip(r_ind, c_ind):
                if cost[r, c] < BIG / 2:
                    ti = track_indices[r]
                    cx, cy, bw, bh, cf = sub_dets[c]
                    self.active[ti].update(frame_idx, t_sec, cx, cy, bw, bh, cf)
                    m_tr.add(ti)
                    m_det.add(c)
            return m_tr, m_det

        # Pass 1: High-conf YOLO detections exclusively
        all_tr_idxs = list(range(len(self.active)))
        m_tr1, matched_high = _match_subset(all_tr_idxs, high_yolo, self.max_pred_err)
        matched_tr |= m_tr1

        # Pass 2: Low-conf motion-blurred YOLO detections ONLY bridge already-active tracks (no spawning)
        unmatched_tr_idxs = [i for i in all_tr_idxs if i not in matched_tr]
        if unmatched_tr_idxs and low_yolo:
            m_tr2, _ = _match_subset(unmatched_tr_idxs, low_yolo, self.max_pred_err)
            matched_tr |= m_tr2

        # Pass 3: Motion-blob proposals ONLY for tracks YOLO still missed
        unmatched_tr_idxs = [i for i in all_tr_idxs if i not in matched_tr]
        if unmatched_tr_idxs and motion_dets:
            m_tr3, matched_motion = _match_subset(unmatched_tr_idxs, motion_dets, self.max_pred_err)
            matched_tr |= m_tr3

        # Age unmatched tracks
        still_active: List[BallTrack] = []
        for i, tr in enumerate(self.active):
            if i not in matched_tr:
                tr.missed += 1
                if tr.missed > self.max_missed:
                    if len(tr.points) >= 3:
                        self.finished.append(tr)
                    continue
            still_active.append(tr)
        self.active = still_active

        # Spawn new tracks from unmatched high-conf YOLO always; from motion blobs only when scene is clean
        for j, (cx, cy, bw, bh, cf) in enumerate(high_yolo):
            if j not in matched_high:
                tr = BallTrack(tid=self.next_id, x=cx, y=cy, last_frame=frame_idx)
                tr.points.append((frame_idx, t_sec, cx, cy, bw, bh, cf))
                self.active.append(tr)
                self.next_id += 1

        if len(motion_dets) <= 18:
            for j, (cx, cy, bw, bh, cf) in enumerate(motion_dets):
                if j not in matched_motion:
                    tr = BallTrack(tid=self.next_id, x=cx, y=cy, last_frame=frame_idx)
                    tr.points.append((frame_idx, t_sec, cx, cy, bw, bh, cf))
                    self.active.append(tr)
                    self.next_id += 1

    def finalize(self) -> List[BallTrack]:
        for tr in self.active:
            if len(tr.points) >= 3:
                self.finished.append(tr)
        self.active = []
        return self.finished


def _build_player_box_index(
    players_json: Optional[str | Path], court: Optional[CourtGeometry]
) -> Optional[Tuple[Dict[str, np.ndarray], Dict[str, List[Optional[Tuple[int, int, int, int]]]]]]:
    """Pre-index tracked player bboxes in 960x540 coordinates for fast motion-blob body suppression."""
    if not players_json or not Path(players_json).exists() or court is None:
        return None
    pdata = json.loads(Path(players_json).read_text())
    sx, sy = court.scale_to_1080_x * 0.5, court.scale_to_1080_y * 0.5
    frames_map: Dict[str, np.ndarray] = {}
    boxes_map: Dict[str, List[Optional[Tuple[int, int, int, int]]]] = {}
    for pid, pinfo in pdata.get("players", {}).items():
        hist = pinfo.get("history", [])
        if not hist:
            continue
        frames_map[pid] = np.array([int(h["f"]) for h in hist], dtype=np.int32)
        b_list: List[Optional[Tuple[int, int, int, int]]] = []
        for h in hist:
            bb = h.get("bbox")
            if bb is None:
                b_list.append(None)
            else:
                b_list.append(
                    (
                        max(0, int(round(bb[0] * sx)) - 2),
                        max(0, int(round(bb[1] * sy)) - 2),
                        min(960, int(round(bb[2] * sx)) + 2),
                        min(540, int(round(bb[3] * sy)) + 2),
                    )
                )
        boxes_map[pid] = b_list
    return frames_map, boxes_map


def _extract_motion_ball_proposals(
    im_prev_540: np.ndarray,
    im_curr_540: np.ndarray,
    im_next_540: np.ndarray,
    frame_idx: int,
    motion_mask_540: Optional[np.ndarray],
    motion_roi_area: float,
    existing_dets: List[Tuple[float, float, float, float, float]],
    player_index: Optional[Tuple[Dict[str, np.ndarray], Dict[str, List[Optional[Tuple[int, int, int, int]]]]]],
    kernel: np.ndarray,
    diff_thresh: int = 18,
) -> List[Tuple[float, float, float, float, float]]:
    """Fast 960x540 3-frame temporal difference detector for fast motion-blurred dodgeballs."""
    d1 = cv2.absdiff(im_curr_540, im_prev_540)
    d2 = cv2.absdiff(im_curr_540, im_next_540)
    dmin = cv2.min(d1, d2)
    b_ch, g_ch, r_ch = cv2.split(dmin)
    diff = cv2.max(cv2.max(b_ch, g_ch), r_ch)

    _, mask = cv2.threshold(diff, diff_thresh, 255, cv2.THRESH_BINARY)
    if motion_mask_540 is not None:
        mask = cv2.bitwise_and(mask, motion_mask_540)

    # Catastrophic whole-frame scene-cut or camera pan guard before player suppression
    if motion_roi_area > 0 and (cv2.countNonZero(mask) / motion_roi_area) > 0.22:
        return []

    # Suppress active player bodies (plus shiny-floor reflection strip directly beneath feet)
    if player_index is not None:
        frames_map, boxes_map = player_index
        for pid, farr in frames_map.items():
            idx = int(np.searchsorted(farr, frame_idx))
            if idx >= len(farr):
                idx = len(farr) - 1
            elif idx > 0 and abs(int(farr[idx - 1]) - frame_idx) < abs(int(farr[idx]) - frame_idx):
                idx -= 1
            if abs(int(farr[idx]) - frame_idx) <= 6:
                bb = boxes_map[pid][idx]
                if bb is not None:
                    mask[bb[1] : bb[3], bb[0] : bb[2]] = 0

    # Post-player-mask flicker/pan guard (allows untracked refs/coaches whose blobs fail area<=520)
    if motion_roi_area > 0 and (cv2.countNonZero(mask) / motion_roi_area) > 0.075:
        return []

    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.dilate(mask, kernel, iterations=1)

    num_l, _, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
    proposals: List[Tuple[float, float, float, float, float]] = []
    for lb in range(1, num_l):
        area = int(stats[lb, cv2.CC_STAT_AREA])
        bw = int(stats[lb, cv2.CC_STAT_WIDTH])
        bh = int(stats[lb, cv2.CC_STAT_HEIGHT])
        if not (7 <= area <= 520 and 3 <= bw <= 40 and 3 <= bh <= 40):
            continue
        if max(bw, bh) / max(1, min(bw, bh)) > 4.2:
            continue
        if (area / float(max(1, bw * bh))) < 0.25:
            continue
        cx, cy = float(centroids[lb][0]) * 2.0, float(centroids[lb][1]) * 2.0
        # Skip if YOLO already detected a ball right here
        if any(np.hypot(cx - ex, cy - ey) < 28.0 for ex, ey, _, _, _ in existing_dets):
            continue
        proposals.append((cx, cy, float(bw) * 2.0, float(bh) * 2.0, 0.12))

    # If too many simultaneous motion blobs fired (e.g. tripod bump/pan), skip frame
    if len(proposals) > 18:
        return []
    return proposals


def detect_and_track_balls(
    video_path: str | Path,
    model_path: str | Path,
    out_json: str | Path,
    imgsz: int = 1280,
    conf: float = 0.25,
    batch_size: int = 8,
    start_sec: float = 0.0,
    end_sec: Optional[float] = None,
    court_json: Optional[str | Path] = None,
    players_json: Optional[str | Path] = None,
    enable_motion_proposals: Optional[bool] = None,
) -> dict:
    model = YOLO(str(model_path))
    court = CourtGeometry.from_json(court_json) if court_json else None
    # Measure far-baseline scale: wide multi-court arenas (<65 px/m) need adjacent-court ROI masking,
    # low-conf blurred-ball bridging, and temporal motion proposals; single-court close-ups do not.
    far_ppm = 999.0
    if court is not None:
        fl = np.array(court.m_to_px1080(0.0, 0.0))
        fr = np.array(court.m_to_px1080(0.0, court.width_m))
        far_ppm = float(np.linalg.norm(fr - fl)) / max(1.0, court.width_m)
    is_wide_arena = (court is not None) and (far_ppm < 65.0)
    roi_mask = court.court_airspace_mask_1080() if is_wide_arena else None
    if enable_motion_proposals is None:
        enable_motion_proposals = is_wide_arena
        if court is not None:
            print(f"Stage 2 motion proposals: {'ON' if enable_motion_proposals else 'OFF'} (auto, far_ppm={far_ppm:.1f} px/m)")
    # Tight inner-court mask for motion-only blobs excludes behind-baseline ball retrievers, sidelines, and benches
    motion_mask_1080 = (
        court.court_airspace_mask_1080(x_pad=0.15, y_pad=0.25, air_lift_px=195.0, near_pad_px=0.0, near_bottom_pad_px=0.0)
        if (court and enable_motion_proposals)
        else roi_mask
    )
    motion_mask_540 = (
        cv2.resize(motion_mask_1080, (960, 540), interpolation=cv2.INTER_NEAREST)
        if motion_mask_1080 is not None
        else None
    )
    motion_roi_area = float(cv2.countNonZero(motion_mask_540)) if motion_mask_540 is not None else float(960 * 540)
    player_index = _build_player_box_index(players_json, court) if enable_motion_proposals else None
    motion_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))

    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 60.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    start_f = int(round(start_sec * fps))
    end_f = min(total_frames, int(round(end_sec * fps))) if end_sec is not None else total_frames
    if start_f > 0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_f)

    # Low-conf blurred-ball bridging (0.14..0.25) is only needed on wide/elevated courts (far_ppm < 65 px/m)
    low_conf = min(conf, 0.14) if enable_motion_proposals else conf
    fps_scale = 1.0 if fps >= 50.0 else (60.0 / max(1.0, fps))
    tracker = MultiBallTracker(high_conf=conf, low_conf=low_conf, fps_scale=fps_scale)
    t0 = time.time()
    fidx = start_f
    buf_frames: List[np.ndarray] = []
    buf_indices: List[int] = []
    buf_frames_540: List[np.ndarray] = []
    # Rolling 5-frame ring buffer of 960x540 frames for fast 3-frame temporal differencing
    # (uses t-2, t, t+2 at true 60 fps and t-1, t, t+1 at 30 fps / frame-doubled Ct 3)
    ring_frames_540: List[np.ndarray] = []
    ring_indices: List[int] = []
    ring_yolo_dets: List[List[Tuple[float, float, float, float, float]]] = []
    processed = 0
    total_read = 0
    skipped_dups = 0
    prev_unique_sub: Optional[np.ndarray] = None
    total_yolo_dets = 0
    total_motion_dets = 0
    last_emitted_fi = -1

    def process_ring_center(center_idx: int) -> None:
        nonlocal total_motion_dets, last_emitted_fi
        fi = ring_indices[center_idx]
        if fi <= last_emitted_fi:
            return
        last_emitted_fi = fi
        t_sec = fi / fps
        dets = list(ring_yolo_dets[center_idx])
        df_l = (ring_indices[center_idx] - ring_indices[center_idx - 1]) if center_idx >= 1 else 1
        df_r = (ring_indices[center_idx + 1] - ring_indices[center_idx]) if center_idx + 1 < len(ring_frames_540) else 1
        ring_step = 1 if (fps <= 36.0 or (df_l >= 2 and df_r >= 2)) else 2
        if enable_motion_proposals and center_idx >= ring_step and center_idx + ring_step < len(ring_frames_540):
            m_props = _extract_motion_ball_proposals(
                ring_frames_540[center_idx - ring_step],
                ring_frames_540[center_idx],
                ring_frames_540[center_idx + ring_step],
                fi,
                motion_mask_540,
                motion_roi_area,
                dets,
                player_index,
                motion_kernel,
            )
            total_motion_dets += len(m_props)
            dets.extend(m_props)
        tracker.update(fi, t_sec, dets)

    def flush_batch() -> None:
        nonlocal processed, total_yolo_dets
        if not buf_frames:
            return
        results = model.predict(buf_frames, imgsz=imgsz, conf=low_conf, verbose=False)
        for im540, fi, res in zip(buf_frames_540, buf_indices, results):
            dets: List[Tuple[float, float, float, float, float]] = []
            if res.boxes is not None and len(res.boxes) > 0:
                xyxy = res.boxes.xyxy.cpu().numpy()
                confs = res.boxes.conf.cpu().numpy()
                for b, cf in zip(xyxy, confs):
                    cx = float((b[0] + b[2]) * 0.5)
                    cy = float((b[1] + b[3]) * 0.5)
                    bw = float(b[2] - b[0])
                    bh = float(b[3] - b[1])
                    if roi_mask is not None:
                        ix, iy = int(np.clip(round(cx), 0, 1919)), int(np.clip(round(cy), 0, 1079))
                        if roi_mask[iy, ix] == 0:
                            continue
                    dets.append((cx, cy, bw, bh, float(cf)))
            total_yolo_dets += len(dets)
            ring_frames_540.append(im540)
            ring_indices.append(fi)
            ring_yolo_dets.append(dets)
            if len(ring_frames_540) >= 5:
                process_ring_center(len(ring_frames_540) - 3)
                if len(ring_frames_540) > 4:
                    ring_frames_540.pop(0)
                    ring_indices.pop(0)
                    ring_yolo_dets.pop(0)
            elif len(ring_frames_540) <= 2:
                process_ring_center(len(ring_frames_540) - 1)
            processed += 1
        buf_frames.clear()
        buf_indices.clear()
        buf_frames_540.clear()

    while fidx < end_f:
        ret, frame = cap.read()
        if not ret:
            break
        total_read += 1
        sh = max(1, frame.shape[0] // 135)
        sw = max(1, frame.shape[1] // 240)
        sub = frame[::sh, ::sw]
        if prev_unique_sub is not None and float(np.mean(cv2.absdiff(sub, prev_unique_sub))) < 0.15:
            skipped_dups += 1
            fidx += 1
            continue
        prev_unique_sub = sub
        im1080 = frame if (frame.shape[1] == 1920 and frame.shape[0] == 1080) else cv2.resize(frame, (1920, 1080), interpolation=cv2.INTER_LINEAR)
        im540 = cv2.resize(im1080, (960, 540), interpolation=cv2.INTER_LINEAR)
        buf_frames.append(im1080)
        buf_indices.append(fidx)
        buf_frames_540.append(im540)
        if len(buf_frames) >= batch_size:
            flush_batch()
            if processed % 600 == 0:
                el = time.time() - t0
                print(
                    f"  Ball tracking frame {fidx}/{end_f} ({fidx/fps:.1f}s) | {processed/el:.1f} uniq fps | "
                    f"skipped_dups={skipped_dups} | active={len(tracker.active)} finished={len(tracker.finished)} | "
                    f"yolo={total_yolo_dets} motion={total_motion_dets}"
                )
        fidx += 1

    flush_batch()
    # Emit final trailing frames (YOLO only)
    for rem_idx in range(len(ring_frames_540)):
        process_ring_center(rem_idx)
    cap.release()
    tracks = tracker.finalize()
    el = time.time() - t0
    effective_fps = round(fps * processed / max(1, total_read), 2)
    print(
        f"Ball tracking complete in {el:.1f}s ({processed} unique / {total_read} read frames, "
        f"skipped_dups={skipped_dups}, effective_fps={effective_fps:.2f}, {processed/max(1e-3, el):.1f} uniq/s). "
        f"Total tracks={len(tracks)} (yolo_dets={total_yolo_dets}, motion_dets={total_motion_dets})"
    )

    payload = {
        "meta": {
            "video_path": str(video_path),
            "model_path": str(model_path),
            "fps": fps,
            "effective_fps": effective_fps,
            "skipped_duplicate_frames": skipped_dups,
            "start_frame": start_f,
            "end_frame": fidx,
            "coord_space": "1920x1080",
        },
        "tracks": [
            {
                "tid": tr.tid,
                "points": [
                    [int(f), round(t, 4), round(x, 1), round(y, 1), round(w, 1), round(h, 1), round(cf, 3)]
                    for (f, t, x, y, w, h, cf) in tr.points
                ],
            }
            for tr in tracks
        ],
    }
    Path(out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(out_json).write_text(json.dumps(payload))
    return payload


if __name__ == "__main__":
    import argparse

    _v2 = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", default=str(_v2 / "outputs" / "set1_balls.json"))
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--start-sec", type=float, default=0.0)
    ap.add_argument("--end-sec", type=float, default=None)
    ap.add_argument("--court", default=None)
    ap.add_argument("--players", default=None)
    ap.add_argument("--no-motion", action="store_true")
    ap.add_argument("--force-motion", action="store_true")
    args = ap.parse_args()

    motion_opt = False if args.no_motion else (True if args.force_motion else None)
    detect_and_track_balls(
        args.video,
        args.model,
        args.out,
        imgsz=args.imgsz,
        conf=args.conf,
        batch_size=args.batch,
        start_sec=args.start_sec,
        end_sec=args.end_sec,
        court_json=args.court,
        players_json=args.players,
        enable_motion_proposals=motion_opt,
    )
