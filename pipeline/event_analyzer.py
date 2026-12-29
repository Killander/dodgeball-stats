"""Stage 3 (v5): Gym-Agnostic Peak-Cone Throw Extractor + WDBF Conservation Viterbi Classifier.

Classifies Throws into:
  - Hit   (target eliminated via WDBF player-conservation Viterbi + walkoff timing)
  - Catch (thrower eliminated + catching team +1, or full-6-player team catch)
  - Block (non-hit/catch impact at defender with held-ball / deflection / stop / rebound evidence)
  - Miss  (everything else)

Gym-agnostic geometry:
  - Uses `court.signed_centerline_px1080(x, y)` (positive = Near half, negative = Far half) so
    tilted courts like Bangkok Court 2 and horizontal-centerline courts like Kungsholmen work
    identically with zero hardcoded pixel bands.
  - Supports arbitrary team names (`near_team`, `far_team`), `out_side` (`left`/`right`), and
    source resolutions (`4K`, `1080p`).
"""
from __future__ import annotations

import csv
import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment

from court import CourtGeometry


@dataclass
class FlightSegment:
    track_tid: int
    points: List[Tuple[int, float, float, float, float, float, float]]  # (f, t, x, y, w, h, conf)
    start_t: float
    end_t: float
    peak_speed_pxf: float
    peak_speed_mps: float
    disp_px: float
    start_px: Tuple[float, float]
    end_px: Tuple[float, float]
    deflected: bool = False
    stopped: bool = False


class PlayerLookup:
    """Fast frame-indexed lookup of tracked player states in 1080p & court meters."""

    def __init__(self, players_json: dict) -> None:
        self.meta = players_json["meta"]
        self.exit_events = players_json.get("exit_events", [])
        self.reentry_events = players_json.get("reentry_events", [])
        self.headcount_history = players_json.get("headcount_history", {})
        self.players: Dict[str, dict] = players_json["players"]
        self.near_team = players_json.get("near_team")
        self.far_team = players_json.get("far_team")
        if not self.near_team or not self.far_team:
            # Backward-compatible fallback for older set1_players.json
            teams = list({p["team"] for p in self.players.values()})
            if "Red" in teams and "Teal" in teams:
                self.near_team, self.far_team = "Red", "Teal"
            else:
                self.near_team, self.far_team = teams[0], teams[1]

        self._frames: Dict[str, np.ndarray] = {}
        for pid, pdata in self.players.items():
            self._frames[pid] = np.array([h["f"] for h in pdata["history"]], dtype=np.int32)

    def state_at(self, pid: str, frame_idx: int) -> Optional[dict]:
        frames = self._frames[pid]
        if len(frames) == 0:
            return None
        idx = int(np.searchsorted(frames, frame_idx))
        if idx == 0:
            return self.players[pid]["history"][0]
        if idx >= len(frames):
            return self.players[pid]["history"][-1]
        if abs(frames[idx] - frame_idx) < abs(frames[idx - 1] - frame_idx):
            return self.players[pid]["history"][idx]
        return self.players[pid]["history"][idx - 1]

    def court_players_at(
        self,
        frame_idx: int,
        court: CourtGeometry,
        team: Optional[str] = None,
        allow_recent_sec: float = 0.0,
    ) -> List[Tuple[str, dict, dict]]:
        fps = self.meta.get("fps", 60.0)
        max_df = int(round(allow_recent_sec * fps))
        out = []
        for pid, pdata in self.players.items():
            if team is not None and pdata["team"] != team:
                continue
            st = self.state_at(pid, frame_idx)
            if st is None or st["bbox"] is None:
                continue
            if court.out_depth(st["y_m"]) <= 0.85:
                out.append((pid, pdata, st))
            elif max_df > 0:
                st_prev = self.state_at(pid, max(0, frame_idx - max_df))
                if st_prev is not None and st_prev["bbox"] is not None and court.out_depth(st_prev["y_m"]) <= 0.85:
                    out.append((pid, pdata, st_prev))
        return out

    def wrist_speed_near(self, pid: str, frame_idx: int, court: CourtGeometry, window_frames: int = 14) -> float:
        frames = self._frames[pid]
        hist = self.players[pid]["history"]
        if len(frames) < 2:
            return 0.0
        i0 = max(0, int(np.searchsorted(frames, frame_idx - window_frames)))
        i1 = min(len(frames) - 1, int(np.searchsorted(frames, frame_idx + window_frames)))
        sx, sy = court.scale_to_1080_x, court.scale_to_1080_y
        best = 0.0
        for k in range(i0 + 1, i1 + 1):
            df = max(1, hist[k]["f"] - hist[k - 1]["f"])
            for key in ("rw", "lw"):
                p1, p2 = hist[k - 1].get(key), hist[k].get(key)
                if p1 and p2 and p1[2] > 0.3 and p2[2] > 0.3:
                    spd = float(np.hypot((p2[0] - p1[0]) * sx, (p2[1] - p1[1]) * sy)) / df
                    if spd > best:
                        best = spd
        return best


def _local_px_per_m_1080(court: CourtGeometry, x_1080: float, y_1080: float) -> float:
    xm, ym = court.px1080_to_m(x_1080, y_1080)
    xm = float(np.clip(xm, -1.0, court.length_m + 1.0))
    ym = float(np.clip(ym, -1.0, court.width_m + 1.0))
    p0 = court.m_to_px1080(xm, ym)
    p1 = court.m_to_px1080(xm, ym + 1.0)
    return max(12.0, float(np.hypot(p1[0] - p0[0], p1[1] - p0[1])))


def _segment_ballistic_flights(
    tracks: List[dict],
    court: CourtGeometry,
    fps: float,
    set_start_sec: float = 5.5,
    eff_fps: Optional[float] = None,
) -> List[FlightSegment]:
    """Peak-cone ballistic extraction: isolates straight high-speed flights cleanly from curved wind-ups."""
    segments: List[FlightSegment] = []
    eff = eff_fps if (eff_fps and eff_fps > 0) else fps
    is_low_fps = eff < 42.0
    fps_to_60 = fps / 60.0
    max_df = int(round(0.11 * fps)) if is_low_fps else 4
    min_pts = 3 if is_low_fps else 4
    sparse_pts_lim = 4 if is_low_fps else 5
    max_step_lim = 140.0 * (60.0 / eff) if is_low_fps else 140.0
    min_mot_pts = 5 if is_low_fps else 9

    for tr in tracks:
        pts = tr["points"]
        if len(pts) < min_pts:
            continue

        vels = []
        for k in range(1, len(pts)):
            df = max(1, pts[k][0] - pts[k - 1][0])
            vx = (pts[k][2] - pts[k - 1][2]) / df
            vy = (pts[k][3] - pts[k - 1][3]) / df
            raw_spd = float(np.hypot(vx, vy))
            spd_px = raw_spd * fps_to_60
            mid_x = 0.5 * (pts[k][2] + pts[k - 1][2])
            mid_y = 0.5 * (pts[k][3] + pts[k - 1][3])
            ppm = _local_px_per_m_1080(court, mid_x, mid_y)
            spd_mps = (raw_spd * fps) / ppm
            ux, uy = (vx / raw_spd, vy / raw_spd) if raw_spd > 1e-3 else (0.0, 0.0)
            vels.append((vx, vy, spd_px, spd_mps, ux, uy, df))

        n_steps = len(vels)
        used_step = [False] * n_steps

        order = sorted(range(n_steps), key=lambda k: vels[k][2], reverse=True)
        for k_peak in order:
            if used_step[k_peak]:
                continue
            peak_spd = vels[k_peak][2]
            if peak_spd < 11.5:
                break

            ref_u = np.array([vels[k_peak][4], vels[k_peak][5]])
            i0 = k_peak
            while i0 > 0 and not used_step[i0 - 1]:
                _, _, spd, mps, ux, uy, df = vels[i0 - 1]
                if df > max_df:
                    break
                cos_a = float(ux * ref_u[0] + uy * ref_u[1])
                if spd >= 6.0 and cos_a >= 0.64:
                    i0 -= 1
                else:
                    break

            i1 = k_peak + 1
            deflected = False
            stopped = False
            while i1 < n_steps and not used_step[i1]:
                _, _, spd, mps, ux, uy, df = vels[i1]
                if df > max_df:
                    break
                cos_a = float(ux * ref_u[0] + uy * ref_u[1])
                if spd >= 5.8 and cos_a >= 0.62:
                    ref_u = 0.85 * ref_u + 0.15 * np.array([ux, uy])
                    ref_u /= np.linalg.norm(ref_u) + 1e-6
                    i1 += 1
                else:
                    if spd >= 7.0 and cos_a < 0.35:
                        deflected = True
                    elif spd < 5.0:
                        stopped = True
                    break

            for m in range(i0, i1):
                used_step[m] = True

            seg_pts = pts[i0 : i1 + 1]
            if len(seg_pts) < min_pts:
                continue
            start_t = seg_pts[0][1]
            end_t = seg_pts[-1][1]
            if start_t < set_start_sec:
                continue

            p0 = np.array([seg_pts[0][2], seg_pts[0][3]])
            p1 = np.array([seg_pts[-1][2], seg_pts[-1][3]])
            disp_px = float(np.linalg.norm(p1 - p0))
            if disp_px < 68.0:
                continue

            seg_pxf = [vels[m][2] for m in range(i0, i1)]
            seg_mps = [vels[m][3] for m in range(i0, i1)]
            peak_pxf = float(np.percentile(seg_pxf, 90)) if seg_pxf else 0.0
            peak_mps = float(np.percentile(seg_mps, 90)) if seg_mps else 0.0
            if peak_pxf < 11.5:
                continue

            if max(seg_pxf) > 78.0 and len(seg_pts) < 6:
                continue
            # Reject sparse 4-5 point tracker jumps with physically impossible foam-ball speed (>55 m/s) or teleport jump
            if len(seg_pts) <= sparse_pts_lim:
                max_step = max(
                    (float(np.hypot(seg_pts[k][2] - seg_pts[k - 1][2], seg_pts[k][3] - seg_pts[k - 1][3])) for k in range(1, len(seg_pts))),
                    default=0.0,
                )
                if peak_mps > 55.0 or max_step > max_step_lim:
                    continue

            # Motion-dominated segments (<= 1 YOLO confirmation; motion blobs have conf=0.12, low-YOLO >= 0.14)
            n_yolo = sum(1 for pt in seg_pts if pt[6] >= 0.14)
            if n_yolo <= 1:
                arc_len = sum(
                    float(np.hypot(seg_pts[k][2] - seg_pts[k - 1][2], seg_pts[k][3] - seg_pts[k - 1][3]))
                    for k in range(1, len(seg_pts))
                )
                straightness = disp_px / max(1.0, arc_len)
                if len(seg_pts) < min_mot_pts or disp_px < 180.0 or peak_pxf < 13.5 or peak_mps > 65.0 or straightness < 0.94:
                    continue

            segments.append(
                FlightSegment(
                    track_tid=tr["tid"],
                    points=seg_pts,
                    start_t=start_t,
                    end_t=end_t,
                    peak_speed_pxf=round(peak_pxf, 1),
                    peak_speed_mps=round(peak_mps, 1),
                    disp_px=round(disp_px, 1),
                    start_px=(float(p0[0]), float(p0[1])),
                    end_px=(float(p1[0]), float(p1[1])),
                    deflected=deflected,
                    stopped=stopped,
                )
            )

    segments.sort(key=lambda s: s.start_t)
    return segments


def _merge_collinear_segments(segments: List[FlightSegment]) -> List[FlightSegment]:
    if not segments:
        return []
    merged: List[FlightSegment] = []
    used = [False] * len(segments)
    for i, s1 in enumerate(segments):
        if used[i]:
            continue
        cur = s1
        used[i] = True
        changed = True
        while changed:
            changed = False
            # Never stitch onto a stopped flight; only bridge a minor 1-frame deflection if straight continuation
            if cur.stopped:
                break
            for j in range(i + 1, len(segments)):
                if used[j]:
                    continue
                s2 = segments[j]
                dt = s2.start_t - cur.end_t
                if not (-0.05 <= dt <= 0.30):
                    continue
                if cur.deflected and dt > 0.12:
                    continue
                p_end = np.array(cur.end_px)
                p_prev = np.array([cur.points[-2][2], cur.points[-2][3]])
                dt_step = max(1e-3, cur.points[-1][1] - cur.points[-2][1])
                v_end = (p_end - p_prev) / dt_step
                # Guard against stitching a slow post-impact roll onto a fast flight
                if (dt > 0.08 or cur.deflected) and len(s2.points) >= 2:
                    s2_dt = max(1e-3, s2.points[1][1] - s2.points[0][1])
                    s2_v0 = float(np.hypot(s2.points[1][2] - s2.points[0][2], s2.points[1][3] - s2.points[0][3])) / s2_dt
                    cur_v_end = float(np.linalg.norm(v_end))
                    if cur_v_end > 1e-3 and s2_v0 < 0.40 * cur_v_end:
                        continue
                pred = p_end + v_end * max(0.0, dt)
                err = float(np.linalg.norm(np.array(s2.start_px) - pred))
                d1 = np.array(cur.end_px) - np.array(cur.start_px)
                d2 = np.array(s2.end_px) - np.array(s2.start_px)
                cos_d = float(np.dot(d1, d2) / (np.linalg.norm(d1) * np.linalg.norm(d2) + 1e-6))
                min_cos = 0.94 if cur.deflected else 0.72
                if err < 145.0 and cos_d > min_cos:
                    pts = sorted(cur.points + s2.points, key=lambda x: x[0])
                    p0 = np.array([pts[0][2], pts[0][3]])
                    p1 = np.array([pts[-1][2], pts[-1][3]])
                    cur = FlightSegment(
                        track_tid=cur.track_tid,
                        points=pts,
                        start_t=pts[0][1],
                        end_t=pts[-1][1],
                        peak_speed_pxf=max(cur.peak_speed_pxf, s2.peak_speed_pxf),
                        peak_speed_mps=max(cur.peak_speed_mps, s2.peak_speed_mps),
                        disp_px=round(float(np.linalg.norm(p1 - p0)), 1),
                        start_px=(float(p0[0]), float(p0[1])),
                        end_px=(float(p1[0]), float(p1[1])),
                        deflected=s2.deflected,
                        stopped=s2.stopped,
                    )
                    used[j] = True
                    changed = True
        merged.append(cur)
    return merged


def _bbox_1080(bbox_src: List[float], court: CourtGeometry) -> Tuple[float, float, float, float]:
    sx, sy = court.scale_to_1080_x, court.scale_to_1080_y
    return bbox_src[0] * sx, bbox_src[1] * sy, bbox_src[2] * sx, bbox_src[3] * sy


def _dist_point_to_box(px: float, py: float, box: Tuple[float, float, float, float]) -> float:
    x1, y1, x2, y2 = box
    dx = max(x1 - px, 0.0, px - x2)
    dy = max(y1 - py, 0.0, py - y2)
    return float(np.hypot(dx, dy))


def _min_dist_traj_to_box(
    pts: List[Tuple[int, float, float, float, float, float, float]],
    box: Tuple[float, float, float, float],
) -> float:
    best_d = 1e9
    for pt in pts:
        d = _dist_point_to_box(pt[2], pt[3], box)
        if d < best_d:
            best_d = d
    if len(pts) >= 2:
        df = max(1, pts[-1][0] - pts[-2][0])
        vx = (pts[-1][2] - pts[-2][2]) / df
        vy = (pts[-1][3] - pts[-2][3]) / df
        for step in range(1, 8):
            d = _dist_point_to_box(pts[-1][2] + vx * step, pts[-1][3] + vy * step, box)
            if d < best_d:
                best_d = d
    return best_d


def decode_wdbf_headcounts_viterbi(
    headcount_history: Dict[str, List[List[float]]],
    near_team: str,
    far_team: str,
    start_sec: float,
    end_sec: float,
    pause_windows: Optional[List[Tuple[float, float]]] = None,
) -> Tuple[List[dict], List[dict]]:
    """Decode true team active counts (N_near, N_far) using WDBF player-conservation Viterbi."""
    n_arr = headcount_history.get(near_team, [])
    f_arr = headcount_history.get(far_team, [])
    if not n_arr or not f_arr:
        return [], []

    n_ts = np.array([x[1] for x in n_arr])
    n_ns = np.clip(np.array([x[2] for x in n_arr]), 0, 6)
    f_ts = np.array([x[1] for x in f_arr])
    f_ns = np.clip(np.array([x[2] for x in f_arr]), 0, 6)

    secs = np.arange(start_sec, end_sec - 2.0, 1.0)
    if len(secs) < 4:
        return [], []
    obs_n, obs_f = [], []
    for s in secs:
        mn = (n_ts >= s - 1.2) & (n_ts <= s + 1.2)
        mf = (f_ts >= s - 1.2) & (f_ts <= s + 1.2)
        obs_n.append(float(np.percentile(n_ns[mn], 55)) if np.any(mn) else 6.0)
        obs_f.append(float(np.percentile(f_ns[mf], 60)) if np.any(mf) else 6.0)

    # Conservation-of-mass set-end guard: during live play total players (N_near + N_far) cannot surge upward.
    # Truncate post-set reset walk-on frames (final 16s) so players walking back on court don't skew Viterbi.
    tot_obs = [on + of for on, of in zip(obs_n, obs_f)]
    cut_k = len(secs)
    tail_start = max(6, len(secs) - 16)
    for k in range(tail_start, len(secs) - 1):
        base_tot = float(np.median(tot_obs[max(0, k - 5) : k]))
        if tot_obs[k] >= base_tot + 3.0 and tot_obs[k + 1] >= base_tot + 3.0:
            cut_k = max(4, k - 1)
            break
    secs = secs[:cut_k]
    obs_n = obs_n[:cut_k]
    obs_f = obs_f[:cut_k]

    T = len(secs)
    INF = 1e9
    dp = np.full((T, 49), INF, dtype=np.float64)
    parent = np.full((T, 49), -1, dtype=np.int32)
    trans_type = np.full((T, 49), 0, dtype=np.int32)
    dp[0, 6 * 7 + 6] = 0.0

    PEN_HIT_NEAR = 6.0
    PEN_HIT_FAR = 6.0
    PEN_CATCH = 9.0

    def emit_cost(nr: int, nf: int, o_n: float, o_f: float) -> float:
        def one(true_n: int, obs_n: float, team_far: bool) -> float:
            diff = obs_n - true_n
            if diff >= 0:
                return diff * 2.4
            return abs(diff) * (1.15 if team_far else 1.50)

        return one(nr, o_n, False) + one(nf, o_f, True)

    for k in range(1, T):
        sec_k = float(secs[k])
        in_pause = bool(pause_windows and any(p0 - 2.0 <= sec_k <= p1 + 2.0 for p0, p1 in pause_windows))
        on_k, of_k = obs_n[k], obs_f[k]
        for prev_s in range(49):
            base = dp[k - 1, prev_s]
            if base >= INF / 2:
                continue
            r, t = divmod(prev_s, 7)
            if in_pause:
                # Freeze headcounts during known referee timeouts / dead-ball pauses
                if base < dp[k, prev_s]:
                    dp[k, prev_s] = base
                    parent[k, prev_s] = prev_s
                    trans_type[k, prev_s] = 0
                continue
            cands = [(r, t, 0.0, 0)]
            if r > 0:
                cands.append((r - 1, t, PEN_HIT_NEAR, 1))
            if t > 0:
                cands.append((r, t - 1, PEN_HIT_FAR, 2))
            if t > 0 and r < 6:
                cands.append((r + 1, t - 1, PEN_CATCH, 3))
            if r > 0 and t < 6:
                cands.append((r - 1, t + 1, PEN_CATCH, 4))
            if r > 0 and t > 0:
                cands.append((r - 1, t - 1, PEN_HIT_NEAR + PEN_HIT_FAR + 1.5, 5))

            for nr, nt, pen, kind in cands:
                ns = nr * 7 + nt
                c = base + pen + emit_cost(nr, nt, on_k, of_k)
                if c < dp[k, ns]:
                    dp[k, ns] = c
                    parent[k, ns] = prev_s
                    trans_type[k, ns] = kind

    cur_s = int(np.argmin(dp[T - 1]))
    path = [0] * T
    kinds = [0] * T
    for k in range(T - 1, -1, -1):
        path[k] = cur_s
        kinds[k] = int(trans_type[k, cur_s])
        cur_s = int(parent[k, cur_s]) if k > 0 else -1

    hit_elims: List[dict] = []
    catch_elims: List[dict] = []
    for k in range(1, T):
        if kinds[k] == 0:
            continue
        sec = float(secs[k])
        pr, pt = divmod(path[k - 1], 7)
        nr, nt = divmod(path[k], 7)
        if kinds[k] == 1:
            hit_elims.append({"time_sec": sec, "victim_team": near_team, "attacker_team": far_team, "state": f"({pr},{pt})->({nr},{nt})"})
        elif kinds[k] == 2:
            hit_elims.append({"time_sec": sec, "victim_team": far_team, "attacker_team": near_team, "state": f"({pr},{pt})->({nr},{nt})"})
        elif kinds[k] == 3:
            catch_elims.append({"time_sec": sec, "catcher_team": near_team, "victim_team": far_team, "state": f"({pr},{pt})->({nr},{nt})"})
        elif kinds[k] == 4:
            catch_elims.append({"time_sec": sec, "catcher_team": far_team, "victim_team": near_team, "state": f"({pr},{pt})->({nr},{nt})"})
        elif kinds[k] == 5:
            hit_elims.append({"time_sec": sec, "victim_team": near_team, "attacker_team": far_team, "state": f"({pr},{pt})->({nr},{pt})"})
            hit_elims.append({"time_sec": sec, "victim_team": far_team, "attacker_team": near_team, "state": f"({nr},{pt})->({nr},{nt})"})

    count_timeline = [(float(secs[k]), int(path[k] // 7), int(path[k] % 7)) for k in range(T)]
    return hit_elims, catch_elims, count_timeline


def _detect_pre_impact_floor_bounce(
    track_points: List[Tuple[int, float, float, float, float, float, float]],
    start_f: int,
    end_f: int,
    def_boxes: Dict[str, Tuple[float, float, float, float]],
    court: CourtGeometry,
    is_near_throw: bool,
    eff_fps: Optional[float] = None,
    fps: float = 60.0,
) -> bool:
    """Detect a Newtonian floor bounce (downward->upward vy flip keeping forward direction) BEFORE or AT defender feet."""
    is_low_fps = bool(eff_fps and eff_fps < 42.0)
    k_step = 1 if is_low_fps else 2
    min_sub = 4 if is_low_fps else 5
    max_df_b = 10 if is_low_fps else 8
    fps_to_60 = fps / 60.0

    sub_all = [p for p in track_points if start_f <= p[0] <= end_f + 8]
    # Prefer YOLO-confirmed detections when available so 1-2 motion-blob spikes at impact cannot spoof a floor bounce
    sub_yolo = [p for p in sub_all if p[6] >= 0.22]
    sub = sub_yolo if len(sub_yolo) >= min_sub else sub_all
    if len(sub) < min_sub or not def_boxes:
        return False

    boxes = list(def_boxes.values())
    # Find FIRST time ball reaches defender proximity (<= 15 px); any bounce AFTER first contact is post-hit/block
    t_first_contact = None
    t_closest = sub[-1][1]
    best_d_overall = 1e9
    for p in sub:
        d = min(_dist_point_to_box(p[2], p[3], b) for b in boxes)
        if d <= 15.0 and t_first_contact is None:
            t_first_contact = p[1]
        if d < best_d_overall:
            best_d_overall = d
            t_closest = p[1]
    t_ref_contact = t_first_contact if t_first_contact is not None else t_closest

    for k in range(k_step, len(sub) - k_step):
        df1 = max(1, sub[k][0] - sub[k - k_step][0])
        df2 = max(1, sub[k + k_step][0] - sub[k][0])
        if df1 > max_df_b or df2 > max_df_b:
            continue
        vx1 = ((sub[k][2] - sub[k - k_step][2]) / df1) * fps_to_60
        vy1 = ((sub[k][3] - sub[k - k_step][3]) / df1) * fps_to_60
        vx2 = ((sub[k + k_step][2] - sub[k][2]) / df2) * fps_to_60
        vy2 = ((sub[k + k_step][3] - sub[k][3]) / df2) * fps_to_60

        # Sharp vertical reversal from downward (+y) to upward (-y)
        if not (vy1 >= 4.5 and vy2 <= -1.0 and (vy1 - vy2) >= 8.5):
            continue
        # Floor normal force preserves forward horizontal direction (blocks reverse or strongly deflect 2D velocity)
        if not ((vx1 * vx2 > 0) or (abs(vx1) < 4.0 and abs(vx2) < 4.0)):
            continue
        sp1 = float(np.hypot(vx1, vy1))
        sp2 = float(np.hypot(vx2, vy2))
        if sp1 > 1.0 and sp2 > 1.0:
            cos_v = (vx1 * vx2 + vy1 * vy2) / (sp1 * sp2)
            # Reject near-180 degree reversals (classic block rebound off a held ball!)
            if cos_v < -0.70:
                continue

        xb, yb = sub[k][2], sub[k][3]
        tb = sub[k][1]
        # Ignore bounces occurring AFTER first impact with the defender
        if tb > t_ref_contact + 0.03:
            continue

        min_d = 999.0
        rel_y = 1.0
        for bx1, by1, bx2, by2 in boxes:
            d = _dist_point_to_box(xb, yb, (bx1, by1, bx2, by2))
            if d < min_d:
                min_d = d
                rel_y = (yb - by1) / max(1.0, by2 - by1)

        # Case 1: Bounced at foot/floor height right at defender's lower legs
        if rel_y >= 0.68:
            return True
        # Case 2: Bounced clearly in front of the defender (on the floor in defending half) before arrival
        sd_b = court.signed_centerline_px1080(xb, yb)
        in_def_half = (sd_b < 0.0) if is_near_throw else (sd_b > 0.0)
        if in_def_half and min_d >= 20.0 and tb < t_ref_contact - 0.03 and rel_y >= -0.15:
            return True

    return False


def analyze_events(
    court_json: str | Path,
    players_json_path: str | Path,
    balls_json_path: str | Path,
    out_json_path: str | Path,
    set_start_sec: float = 5.5,
    pause_windows: Optional[List[Tuple[float, float]]] = None,
) -> dict:
    court = CourtGeometry.from_json(court_json)
    players_data = json.loads(Path(players_json_path).read_text())
    balls_data = json.loads(Path(balls_json_path).read_text())

    fps = balls_data["meta"]["fps"]
    eff_fps = float(balls_data["meta"].get("effective_fps", 0.0) or 0.0)
    if eff_fps <= 0.0:
        sample_dfs = [
            tr["points"][i][0] - tr["points"][i - 1][0]
            for tr in balls_data["tracks"][:400]
            for i in range(1, len(tr["points"]))
            if tr["points"][i][0] > tr["points"][i - 1][0]
        ]
        if sample_dfs:
            med_df = float(np.median(sample_dfs))
            eff_fps = fps / max(1.0, med_df) if med_df >= 1.8 else fps
        else:
            eff_fps = fps
    is_low_fps = eff_fps < 42.0
    k_off = 2 if is_low_fps else 3
    far_depth_px = abs(court.signed_centerline_px1080(*court.m_to_px1080(0.0, court.width_m / 2.0)))
    far_scale = float(np.clip(far_depth_px / 115.0, 0.45, 1.0))

    start_sec = float(players_data["meta"].get("start_sec", 0.0))
    end_sec = float(players_data["meta"].get("end_sec", players_data["meta"]["total_frames"] / fps))
    plookup = PlayerLookup(players_data)
    near_team = plookup.near_team
    far_team = plookup.far_team

    raw_segs = _segment_ballistic_flights(balls_data["tracks"], court, fps=fps, set_start_sec=set_start_sec, eff_fps=eff_fps)
    segs = _merge_collinear_segments(raw_segs)

    balls_by_frame: Dict[int, List[Tuple[int, float, float]]] = defaultdict(list)
    tracks_by_tid: Dict[int, List[Tuple[int, float, float, float, float, float, float]]] = {}
    for tr in balls_data["tracks"]:
        tid = tr["tid"]
        tracks_by_tid[tid] = tr["points"]
        for pt in tr["points"]:
            balls_by_frame[int(pt[0])].append((tid, pt[2], pt[3]))

    # Court pixel extents in 1080p for court-edge checks
    c_pts = [court.m_to_px1080(x, y) for x in (0.0, court.length_m) for y in (0.0, court.width_m)]
    min_cx = min(p[0] for p in c_pts)
    max_cx = max(p[0] for p in c_pts)
    min_cy = min(p[1] for p in c_pts)
    max_cy = max(p[1] for p in c_pts)

    accepted_throws: List[dict] = []

    for seg in segs:
        if pause_windows and any(p0 <= seg.start_t <= p1 for p0, p1 in pause_windows):
            continue
        start_f = seg.points[0][0]
        end_f = seg.points[-1][0]

        if len(seg.points) >= 2:
            df0 = max(1, seg.points[1][0] - seg.points[0][0])
            vx0 = (seg.points[1][2] - seg.points[0][2]) / df0
            vy0 = (seg.points[1][3] - seg.points[0][3]) / df0
        else:
            vx0, vy0 = 0.0, 0.0
        back_pts = [(seg.start_px[0] - vx0 * s, seg.start_px[1] - vy0 * s) for s in (0, 2, 4, 6)]

        near_players = plookup.court_players_at(start_f, court, team=near_team, allow_recent_sec=1.0)
        far_players = plookup.court_players_at(start_f, court, team=far_team, allow_recent_sec=1.5)
        near_defs = plookup.court_players_at(end_f, court, team=near_team, allow_recent_sec=1.0)
        far_defs = plookup.court_players_at(end_f, court, team=far_team, allow_recent_sec=1.5)

        def best_origin(team_players, max_px):
            best = None
            best_score = 1e9
            best_d = 1e9
            for pid, pdata, st in team_players:
                box = _bbox_1080(st["bbox"], court)
                ubox = (box[0] - 8, box[1] - 8, box[2] + 8, box[1] + 0.78 * (box[3] - box[1]))
                d = min(_dist_point_to_box(bx, by, ubox) for bx, by in back_pts)
                if d <= max_px:
                    wspd = plookup.wrist_speed_near(pid, start_f, court, window_frames=14)
                    sc = d - min(35.0, wspd * 2.5)
                    if sc < best_score:
                        best_score = sc
                        best_d = d
                        best = (pid, pdata["name"], box)
            return best, best_d

        near_orig, near_od = best_origin(near_players, max_px=155.0)
        far_orig, far_od = best_origin(far_players, max_px=145.0)

        def min_dist_pt_to_team(px_pt, team_list):
            if not team_list:
                return 999.0
            return min(_dist_point_to_box(px_pt[0], px_pt[1], _bbox_1080(st["bbox"], court)) for _, _, st in team_list)

        def min_dist_traj_to_team(pts_list, team_list):
            if not team_list:
                return 999.0
            return min(_min_dist_traj_to_box(pts_list, _bbox_1080(st["bbox"], court)) for _, _, st in team_list)

        d_start_to_far = min_dist_pt_to_team(seg.start_px, far_defs)
        d_traj_to_far = min_dist_traj_to_team(seg.points, far_defs)
        d_start_to_near = min_dist_pt_to_team(seg.start_px, near_defs)
        d_traj_to_near = min_dist_traj_to_team(seg.points, near_defs)

        # Signed distance to center line in 1080p (+ = Near side, - = Far side)
        sd_start = court.signed_centerline_px1080(*seg.start_px)
        sd_end = court.signed_centerline_px1080(*seg.end_px)
        d_sd = sd_end - sd_start  # negative = Near->Far, positive = Far->Near

        dx = seg.end_px[0] - seg.start_px[0]
        dy = seg.end_px[1] - seg.start_px[1]

        # Near -> Far throw criteria (generalized via signed_centerline_px1080 + far_scale!)
        reaches_far_court = (
            (sd_end <= -100.0 * far_scale and seg.disp_px >= 100.0 and (d_start_to_far - d_traj_to_far) >= 55.0)
            or (sd_end <= -68.0 * far_scale and (seg.peak_speed_pxf >= 18.0 or seg.disp_px >= 130.0))
            or (sd_end <= -25.0 * far_scale and (seg.disp_px >= 240.0 or (seg.peak_speed_pxf >= 18.0 and seg.disp_px >= 95.0)))
            or (
                sd_start >= 15.0
                and sd_end <= 0.0
                and d_sd <= -45.0 * far_scale
                and seg.peak_speed_pxf >= 19.0
                and seg.disp_px >= 85.0
                and (d_start_to_far - d_traj_to_far) >= 120.0
            )
        )
        is_near_throw = (
            near_orig is not None
            and reaches_far_court
            and (d_start_to_far - d_traj_to_far) > 35.0
            and (d_sd < -22.0 or seg.disp_px >= 220.0)
        )

        # Far -> Near throw criteria (generalized via signed_centerline_px1080 + far_scale!)
        is_far_throw = (
            far_orig is not None
            and sd_start < -35.0 * far_scale
            and (sd_end > -30.0 * far_scale or (sd_end > -48.0 * far_scale and d_sd >= 75.0 * far_scale and d_traj_to_near <= 45.0))
            and d_sd > max(28.0, 42.0 * far_scale)
            and ((d_start_to_near - d_traj_to_near) >= 20.0 or (sd_start < -50.0 * far_scale and sd_end > 20.0 and d_sd >= 120.0 and far_od <= 60.0))
            and seg.disp_px >= 115.0
        )
        # Do not attribute a ball starting right in a near player's hands to the far team
        if is_far_throw and near_orig is not None and near_od < far_od * 0.5 and sd_start > -55.0 * far_scale:
            is_far_throw = False

        if is_near_throw and is_far_throw:
            if d_sd > 35.0:
                is_near_throw = False
            else:
                is_far_throw = False

        if not is_near_throw and not is_far_throw:
            continue

        team = near_team if is_near_throw else far_team
        orig_info, orig_dist = (near_orig, near_od) if is_near_throw else (far_orig, far_od)
        def_team_list = far_defs if is_near_throw else near_defs
        same_team_list = near_defs if is_near_throw else far_defs

        # Reject post-impact rebound of an immediately preceding opposite-team throw (must start right at impact spot)
        is_rebound = False
        for prev in accepted_throws:
            if prev["team"] != team:
                dt_rev = seg.start_t - prev["end_t"]
                d_rev = float(np.hypot(seg.start_px[0] - prev["end_px"][0], seg.start_px[1] - prev["end_px"][1]))
                same_tid = (seg.track_tid == prev.get("track_tid"))
                if (same_tid and -0.05 <= dt_rev <= 0.35) or (-0.05 <= dt_rev <= 0.28 and d_rev < 95.0):
                    is_rebound = True
                    break
        if is_rebound:
            continue

        # Reject lateral teammate pass
        end_to_teammate = min(
            (_dist_point_to_box(seg.end_px[0], seg.end_px[1], _bbox_1080(st["bbox"], court)) for pid, _, st in same_team_list if pid != orig_info[0]),
            default=999.0,
        )
        traj_to_opp = d_traj_to_far if is_near_throw else d_traj_to_near
        if end_to_teammate < 45.0 and traj_to_opp > 150.0 and seg.disp_px < 350.0:
            continue

        # Deduplicate same-thrower double trigger within 0.55s
        if any(prev["thrower_id"] == orig_info[0] and abs(seg.start_t - prev["time_sec"]) < 0.55 for prev in accepted_throws):
            continue

        best_target_id, best_target_name, best_target_dist = "", "", 1e9
        best_end_id, best_end_dist = "", 1e9
        target_dists: Dict[str, float] = {}
        end_dists: Dict[str, float] = {}
        def_boxes: Dict[str, Tuple[float, float, float, float]] = {}
        for pid, pdata, st in def_team_list:
            box = _bbox_1080(st["bbox"], court)
            def_boxes[pid] = box
            d_t = _min_dist_traj_to_box(seg.points, box)
            d_end = _dist_point_to_box(seg.end_px[0], seg.end_px[1], box)
            target_dists[pid] = round(d_t, 1)
            end_dists[pid] = round(d_end, 1)
            if d_t < best_target_dist:
                best_target_dist = d_t
                best_target_id = pid
                best_target_name = pdata["name"]
            if d_end < best_end_dist:
                best_end_dist = d_end
                best_end_id = pid

        # Block physics feature 1: Was defender holding a second ball right before impact?
        ex, ey = seg.end_px
        defender_held_frames = 0
        if best_end_id and best_end_id in def_boxes:
            bx1, by1, bx2, by2 = def_boxes[best_end_id]
            ebox = (bx1 - 24.0, by1 - 16.0, bx2 + 24.0, by2 + 12.0)
            if is_low_fps:
                for ff in range(end_f - 18, end_f + 1):
                    for b_tid, bx, by in balls_by_frame.get(ff, []):
                        if ff >= end_f - 2 and np.hypot(bx - ex, by - ey) < 35.0:
                            continue
                        if ebox[0] <= bx <= ebox[2] and ebox[1] <= by <= ebox[3]:
                            defender_held_frames += 2
                            break
            else:
                for ff in range(end_f - 18, end_f + 1, 2):
                    for b_tid, bx, by in balls_by_frame.get(ff, []):
                        if ff >= end_f - 2 and np.hypot(bx - ex, by - ey) < 35.0:
                            continue
                        if ebox[0] <= bx <= ebox[2] and ebox[1] <= by <= ebox[3]:
                            defender_held_frames += 1
                            break

        # Block physics feature 2: Rebound leaving impact spot against throw direction (~1.05m in far court)
        u_th = np.array([dx, dy]) / (np.hypot(dx, dy) + 1e-6)
        far_ppm_1080 = _local_px_per_m_1080(court, ex, ey)
        reb_rad = float(np.clip(far_ppm_1080 * 1.05, 42.0, 85.0)) if is_near_throw else 85.0
        has_rebound = False
        for tr_b in balls_data["tracks"]:
            bpts = tr_b["points"]
            same_tr = (tr_b["tid"] == seg.track_tid)
            # A different ball track that already existed well before impact is another ball (e.g., defender's held ball), not a rebound
            if not same_tr and bpts and bpts[0][0] < end_f - 4:
                continue
            min_rn = 20.0 if (same_tr or far_ppm_1080 >= 80.0) else 30.0
            for k_b, bpt in enumerate(bpts):
                if end_f <= bpt[0] <= end_f + 16 and np.hypot(bpt[2] - ex, bpt[3] - ey) < reb_rad:
                    if k_b + k_off < len(bpts):
                        rv = np.array([bpts[k_b + k_off][2] - bpt[2], bpts[k_b + k_off][3] - bpt[3]])
                        rn = float(np.linalg.norm(rv))
                        if rn > min_rn and float(np.dot(rv / rn, u_th)) < 0.25:
                            has_rebound = True
                            break
            if has_rebound:
                break

        near_edge = (ex < max(45.0, min_cx - 40.0) or ex > min(1865.0, max_cx + 380.0) or ey > min(1035.0, max_cy - 60.0) or ey < max(50.0, min_cy - 115.0))

        # Impact height relative to closest end defender box + post-end deflection angle & speed ratio
        end_rel_y = 0.5
        if best_end_id and best_end_id in def_boxes:
            bx1, by1, bx2, by2 = def_boxes[best_end_id]
            end_rel_y = (ey - by1) / max(1.0, by2 - by1)

        post_ang = 0.0
        post_spd_ratio = 1.0
        tr_pts = tracks_by_tid.get(seg.track_tid, [])
        for k_p, pt in enumerate(tr_pts):
            if pt[0] >= end_f and np.hypot(pt[2] - ex, pt[3] - ey) < 25.0:
                if k_p + k_off < len(tr_pts):
                    df_p = max(1, tr_pts[k_p + k_off][0] - pt[0])
                    vpost = (np.array([tr_pts[k_p + k_off][2] - pt[2], tr_pts[k_p + k_off][3] - pt[3]]) / df_p) * (fps / 60.0)
                    sp_p = float(np.linalg.norm(vpost))
                    if sp_p > 1.0:
                        post_ang = float(np.degrees(np.arccos(np.clip(np.dot(vpost / sp_p, u_th), -1.0, 1.0))))
                    post_spd_ratio = sp_p / max(1.0, seg.peak_speed_pxf)
                break

        is_floor_bounce = _detect_pre_impact_floor_bounce(
            tr_pts, start_f, end_f, def_boxes, court, is_near_throw, eff_fps=eff_fps, fps=fps
        )

        accepted_throws.append(
            {
                "track_tid": seg.track_tid,
                "time_sec": round(seg.start_t, 2),
                "end_t": round(seg.end_t, 2),
                "start_frame": start_f,
                "end_frame": end_f,
                "team": team,
                "thrower_id": orig_info[0],
                "thrower": orig_info[1],
                "thrower_dist_px": round(orig_dist, 1),
                "target_id": best_target_id,
                "target": best_target_name,
                "target_dist_px": round(best_target_dist, 1),
                "best_end_dist_px": round(best_end_dist, 1),
                "end_rel_y": round(end_rel_y, 2),
                "post_ang": round(post_ang, 1),
                "post_spd_ratio": round(post_spd_ratio, 2),
                "is_floor_bounce": is_floor_bounce,
                "target_dists": target_dists,
                "end_dists": end_dists,
                "defender_held_frames": defender_held_frames,
                "has_rebound": has_rebound,
                "near_edge": near_edge,
                "peak_speed_pxf": seg.peak_speed_pxf,
                "peak_speed_mps": seg.peak_speed_mps,
                "disp_px": seg.disp_px,
                "deflected": seg.deflected,
                "stopped": seg.stopped,
                "start_px": [round(seg.start_px[0], 1), round(seg.start_px[1], 1)],
                "end_px": [round(seg.end_px[0], 1), round(seg.end_px[1], 1)],
                "is_hit": False,
                "is_catch": False,
                "is_block": False,
                "result": "Miss",
                "notes": "floor_bounce" if is_floor_bounce else "",
            }
        )

    # --- HIT, CATCH & BLOCK CLASSIFICATION ---
    viterbi_start = max(start_sec + 1.0, set_start_sec - 1.5)
    viterbi_res = decode_wdbf_headcounts_viterbi(
        plookup.headcount_history, near_team, far_team, start_sec=viterbi_start, end_sec=end_sec,
        pause_windows=pause_windows,
    )
    if len(viterbi_res) == 3:
        hit_elims, catch_elims, count_timeline = viterbi_res
    else:
        hit_elims, catch_elims = viterbi_res
        count_timeline = []

    def _alive_at(t_query: float, side_idx: int) -> int:
        if not count_timeline:
            return 6
        best = min(count_timeline, key=lambda x: abs(x[0] - t_query))
        return best[1] if side_idx == 0 else best[2]

    print("Viterbi decoded HIT eliminations:")
    for h in hit_elims:
        print(f"  t={h['time_sec']:6.1f}s victim={h['victim_team']:8s} attacker={h['attacker_team']:8s} {h['state']}")
    print("Viterbi decoded CATCH eliminations:")
    for c in catch_elims:
        print(f"  t={c['time_sec']:6.1f}s catcher={c['catcher_team']:8s} victim={c['victim_team']:8s} {c['state']}")

    # 1) Match Viterbi CATCH eliminations (prefer most recent non-bounced throw by caught team)
    valid_catches = [c for c in catch_elims if c["time_sec"] <= end_sec - 5.5]
    for c_ev in valid_catches:
        t_c = c_ev["time_sec"]
        throw_team = c_ev["victim_team"]
        best_idx, best_cost = None, 1e9
        for idx, th in enumerate(accepted_throws):
            if th["team"] != throw_team or th["is_catch"] or th["is_hit"] or th["is_floor_bounce"]:
                continue
            dt = t_c - th["end_t"]
            if not (0.8 <= dt <= 12.0):
                continue
            later_same_team = sum(
                1
                for other in accepted_throws
                if other["team"] == throw_team and th["end_t"] + 0.3 < other["time_sec"] < t_c - 0.5
            )
            d_end = th["best_end_dist_px"]
            cost_c = (
                min(d_end, 180.0)
                + abs(dt - 2.8) * 10.0
                + later_same_team * 55.0
                + (80.0 if th["near_edge"] else 0.0)
                - (30.0 if (th["deflected"] or th["stopped"] or th["has_rebound"]) else 0.0)
            )
            if cost_c < best_cost:
                best_cost = cost_c
                best_idx = idx
        if best_idx is not None and best_cost < 350.0:
            th = accepted_throws[best_idx]
            th["is_catch"] = True
            th["result"] = "Catch"
            if th["deflected"] or th["has_rebound"]:
                th["is_block"] = True
            th["notes"] = f"viterbi_catch(t={t_c:.1f}s,dt={t_c - th['end_t']:.1f}s,d_end={th['best_end_dist_px']:.0f})"

    # 2) Match Viterbi HIT eliminations via optimal bipartite assignment (reject floor bounces & line-fault mismatches)
    valid_hits = [h for h in hit_elims if h["time_sec"] <= end_sec - 8.5]

    # Fix 3: Corroborated near-court crossed_to_out_queue exit fallback when sideline/retriever inflation masks Viterbi
    for ex in plookup.exit_events:
        if ex.get("team") != near_team or ex.get("note") != "crossed_to_out_queue":
            continue
        c_sec = float(ex.get("crossed_sec", 9e9))
        if c_sec > end_sec - 8.5:
            continue
        w_sec = float(ex.get("walkoff_start_sec") or c_sec)
        already_covered = any(
            ev.get("victim_team") == near_team
            and min(abs(ev["time_sec"] - c_sec), abs(ev["time_sec"] - w_sec)) <= 8.0
            for ev in (valid_hits + valid_catches)
        )
        if already_covered:
            continue
        corroborated = any(
            th["team"] == far_team
            and not th["is_catch"]
            and not th["is_floor_bounce"]
            and th["target_dists"].get(ex["pid"], 999.0) <= 25.0
            and (0.25 <= (w_sec - th["end_t"]) <= 6.0 or 0.5 <= (c_sec - th["end_t"]) <= 8.0)
            for th in accepted_throws
        )
        if corroborated:
            synth = {
                "time_sec": round(c_sec, 2),
                "victim_team": near_team,
                "attacker_team": far_team,
                "state": "exit_corroborated",
            }
            hit_elims.append(synth)
            valid_hits.append(synth)
    hit_elims.sort(key=lambda x: x["time_sec"])
    valid_hits.sort(key=lambda x: x["time_sec"])

    unmatched_hits: List[dict] = []

    for att_team in (near_team, far_team):
        team_elims = [h for h in valid_hits if h["attacker_team"] == att_team]
        team_throw_idxs = [
            i
            for i, th in enumerate(accepted_throws)
            if th["team"] == att_team and not th["is_catch"] and not th["is_floor_bounce"]
        ]
        if not team_elims:
            continue
        if not team_throw_idxs:
            unmatched_hits.extend(team_elims)
            continue

        BIG = 1e6
        cost = np.full((len(team_elims), len(team_throw_idxs)), BIG, dtype=np.float64)
        for ei, h in enumerate(team_elims):
            t_elim = h["time_sec"]
            vic_team = h["victim_team"]
            vic_exit = None
            best_ex_dt = 99.0
            for ex in plookup.exit_events:
                if ex["team"] == vic_team:
                    edt = abs(ex["crossed_sec"] - t_elim)
                    if edt <= 9.0 and edt < best_ex_dt:
                        best_ex_dt = edt
                        vic_exit = ex
            # Prefer actual walkoff start timing when a Stage 1 exit is corroborated (avoids delayed/early headcount bins)
            t_ref = t_elim
            vic_ws = 0.0
            vic_cs = t_elim
            if vic_exit is not None and vic_exit.get("walkoff_start_sec", 0) > 0:
                ws = float(vic_exit["walkoff_start_sec"])
                cs = float(vic_exit.get("crossed_sec", ws + 2.0))
                vic_ws, vic_cs = ws, cs
                if ws <= t_elim + 2.0:
                    t_ref = min(t_elim, ws + 1.5)
                elif ws <= t_elim + 4.5:
                    # Viterbi 1s percentile bin occasionally fires 1-4s ahead of physical walkoff start
                    t_ref = min(cs, ws + 1.0)
            for ti, th_idx in enumerate(team_throw_idxs):
                th = accepted_throws[th_idx]
                if vic_exit is not None and vic_ws > t_elim + 2.0 and th["end_t"] > vic_cs - 0.5:
                    continue
                dt = t_ref - th["end_t"]
                if not (0.25 <= dt <= 14.0):
                    continue
                if vic_exit is not None and vic_exit["pid"] in th["target_dists"]:
                    d_vic = th["target_dists"][vic_exit["pid"]]
                    d_end_vic = th["end_dists"].get(vic_exit["pid"], 200.0)
                    if vic_team == near_team:
                        # Near-court IDs are reliable enough to reject line-fault walk-offs far from the ball
                        d_px = 0.65 * d_vic + 0.35 * th["target_dist_px"]
                        d_end = min(d_end_vic, th["best_end_dist_px"] + 40.0)
                        if d_vic > 85.0 and not (th["deflected"] or th["stopped"] or th["has_rebound"]):
                            continue
                    else:
                        d_px = min(th["target_dist_px"], d_vic)
                        d_end = min(d_end_vic, th["best_end_dist_px"])
                else:
                    d_px = th["target_dist_px"]
                    d_end = min(th["end_dists"].values()) if th["end_dists"] else 200.0
                if d_px > 75.0:
                    continue
                # Fast sideline step-out (0.25..0.8s) requires direct impact (d_end<=20) and pays a soft penalty
                if dt < 0.8 and d_end > 20.0:
                    continue
                # Ball sailing far off screen with zero kinematic contact is almost always a miss/line-fault coincidence
                edge_pen = 160.0 if (th["near_edge"] and th["best_end_dist_px"] > 125.0 and not th["deflected"] and not th["stopped"] and not th["has_rebound"]) else 0.0
                c = (
                    d_px * 1.2
                    + min(d_end, 260.0) * 0.50
                    + abs(dt - 3.5) * 9.0
                    + edge_pen
                    + (55.0 if dt < 0.8 else 0.0)
                    - (45.0 if th["deflected"] else 0.0)
                    - (25.0 if th["stopped"] else 0.0)
                )
                if c < 380.0:
                    cost[ei, ti] = c

        r_ind, c_ind = linear_sum_assignment(cost)
        matched_e = set()
        for ei, ti in zip(r_ind, c_ind):
            if cost[ei, ti] < BIG / 2:
                matched_e.add(ei)
                h = team_elims[ei]
                th = accepted_throws[team_throw_idxs[ti]]
                th["is_hit"] = True
                th["result"] = "Hit"
                th["notes"] = f"viterbi_hit(elim={h['time_sec']:.1f}s,dt={h['time_sec'] - th['end_t']:.1f}s,dpx={th['target_dist_px']:.0f})"
        for ei, h in enumerate(team_elims):
            if ei not in matched_e:
                unmatched_hits.append(h)

    # 2b) Full-6-player team Catch check
    for h in list(unmatched_hits):
        att_full = (h["attacker_team"] == near_team and h["state"].startswith("(6,")) or (
            h["attacker_team"] == far_team and ",6)->" in h["state"]
        )
        if not att_full:
            continue
        t_elim = h["time_sec"]
        vic_team = h["victim_team"]
        vic_exit = None
        for ex in plookup.exit_events:
            if ex["team"] == vic_team and abs(ex["crossed_sec"] - t_elim) <= 9.0:
                vic_exit = ex
                break
        best_idx, best_cost = None, 1e9
        for idx, th in enumerate(accepted_throws):
            if th["team"] != vic_team or th["is_hit"] or th["is_catch"] or th["is_floor_bounce"]:
                continue
            # WDBF rule: on a Catch, the THROWER is eliminated (reject line-fault exit by a different near teammate)
            if vic_team == near_team and vic_exit is not None and vic_exit["pid"] != th["thrower_id"]:
                continue
            dt = t_elim - th["end_t"]
            if not (0.8 <= dt <= 12.0) or th["near_edge"]:
                continue
            if th["best_end_dist_px"] <= 55.0:
                c = th["best_end_dist_px"] + abs(dt - 3.5) * 10.0
                if c < best_cost:
                    best_cost = c
                    best_idx = idx
        if best_idx is not None:
            th = accepted_throws[best_idx]
            th["is_catch"] = True
            th["result"] = "Catch"
            th["notes"] = f"fullteam_catch(elim={t_elim:.1f}s,dt={t_elim - th['end_t']:.1f}s,d_end={th['best_end_dist_px']:.0f})"
            unmatched_hits.remove(h)

    # 2c) Set-ending final Hit check: when a team is down to 1 surviving player and the set ends right after an incoming throw
    for side_idx, (vic_team, att_team) in enumerate(((near_team, far_team), (far_team, near_team))):
        late_att = [
            th
            for th in accepted_throws
            if th["team"] == att_team
            and not th["is_hit"]
            and not th["is_catch"]
            and not th["is_floor_bounce"]
            and (end_sec - 12.5) <= th["time_sec"] <= (end_sec - 1.5)
            and th["target_dist_px"] <= 70.0
            and _alive_at(th["time_sec"], side_idx) == 1
        ]
        if late_att:
            cand = max(late_att, key=lambda th: th["time_sec"])
            any_throw_after = any(
                o["time_sec"] > cand["end_t"] + 1.0 for o in accepted_throws
            )
            if not any_throw_after:
                cand["is_hit"] = True
                cand["result"] = "Hit"
                cand["notes"] = f"set_end_hit(alive=1,dpx={cand['target_dist_px']:.0f})"

    # 3) BLOCK classification on remaining non-Hit, non-Catch throws (require body height + true kinematic contact)
    for th in accepted_throws:
        if th["is_hit"] or th["is_catch"] or th["is_floor_bounce"]:
            continue
        d_end = th["best_end_dist_px"]
        rel_y = th["end_rel_y"]
        hold = th["defender_held_frames"]
        ang = th["post_ang"]
        sp_r = th["post_spd_ratio"]

        in_body_height = (0.06 <= rel_y <= 0.95)
        strong_far_block = (th["team"] == near_team and hold >= 8 and th["stopped"] and ang >= 35.0 and d_end <= 55.0)
        kinematic_hit = (
            th["deflected"]
            or th["has_rebound"]
            or (th["stopped"] and (ang >= 40.0 or (ang >= 20.0 and sp_r <= 0.28) or (hold >= 5 and sp_r <= 0.25)))
            or (hold >= 5 and ((ang >= 40.0 and sp_r <= 0.35) or (ang >= 20.0 and sp_r <= 0.28)))
        )
        if not th["near_edge"] and ((d_end <= 35.0 and in_body_height and kinematic_hit) or strong_far_block):
            th["is_block"] = True
            th["result"] = "Block"
            th["notes"] = (
                f"block_phys(d_end={d_end:.0f},ry={rel_y:.2f},hold={hold},"
                f"defl={int(th['deflected'])},stop={int(th['stopped'])},reb={int(th['has_rebound'])},ang={ang:.0f})"
            )

    # Summarize per-player & per-team stats
    player_stats: Dict[str, dict] = {}
    for pid, pdata in plookup.players.items():
        player_stats[pdata["name"]] = {
            "pid": pid,
            "name": pdata["name"],
            "team": pdata["team"],
            "throws": 0,
            "hits": 0,
            "blocks_against": 0,
            "caught_out": 0,
            "misses": 0,
            "hit_rate": 0.0,
        }
    team_stats = {
        near_team: {"throws": 0, "hits": 0, "blocks_made": 0, "catches_made": 0, "misses": 0, "hit_rate": 0.0},
        far_team: {"throws": 0, "hits": 0, "blocks_made": 0, "catches_made": 0, "misses": 0, "hit_rate": 0.0},
    }
    for th in accepted_throws:
        ps = player_stats[th["thrower"]]
        ts = team_stats[th["team"]]
        def_team = far_team if th["team"] == near_team else near_team
        ps["throws"] += 1
        ts["throws"] += 1
        if th["result"] == "Hit":
            ps["hits"] += 1
            ts["hits"] += 1
        elif th["result"] == "Catch":
            ps["caught_out"] += 1
            team_stats[def_team]["catches_made"] += 1
            if th["is_block"]:
                team_stats[def_team]["blocks_made"] += 1
        elif th["result"] == "Block":
            ps["blocks_against"] += 1
            team_stats[def_team]["blocks_made"] += 1
        else:
            ps["misses"] += 1
            ts["misses"] += 1

    for d in list(player_stats.values()) + list(team_stats.values()):
        d["hit_rate"] = round(d["hits"] / d["throws"], 3) if d["throws"] > 0 else 0.0

    output = {
        "near_team": near_team,
        "far_team": far_team,
        "events": accepted_throws,
        "viterbi_hits": hit_elims,
        "viterbi_catches": catch_elims,
        "unmatched_viterbi_hits": unmatched_hits,
        "team_stats": team_stats,
        "player_stats": list(player_stats.values()),
    }
    Path(out_json_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_json_path).write_text(json.dumps(output, indent=2) + "\n")

    csv_path = Path(out_json_path).with_suffix(".csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["Time_Sec", "MM:SS", "Team", "Thrower", "Target", "Result", "Peak_Speed_mps", "Notes"])
        for th in accepted_throws:
            t = th["time_sec"]
            mmss = f"{int(t // 60):02d}:{int(t % 60):02d}"
            w.writerow([f"{t:.2f}", mmss, th["team"], th["thrower"], th["target"], th["result"], th["peak_speed_mps"], th["notes"]])

    return output


if __name__ == "__main__":
    import argparse

    _v2 = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser()
    ap.add_argument("--court", default=str(_v2 / "configs" / "kungsholmen_court.json"))
    ap.add_argument("--players", default=str(_v2 / "outputs" / "set1_players.json"))
    ap.add_argument("--balls", default=str(_v2 / "outputs" / "set1_balls.json"))
    ap.add_argument("--out", default=str(_v2 / "outputs" / "set1_events.json"))
    ap.add_argument("--set-start", type=float, default=5.5)
    args = ap.parse_args()

    res = analyze_events(args.court, args.players, args.balls, args.out, set_start_sec=args.set_start)
    print(f"\nDetected {len(res['events'])} throws.")
    for team, st in res["team_stats"].items():
        print(f"  {team:8s}: {st['hits']}/{st['throws']} hits ({st['hit_rate']*100:.1f}%) | Blk:{st['blocks_made']} Cat:{st['catches_made']}")
