"""Stage 1 (v3): Gym-Agnostic YOLO11-pose + Neural ReID Fixed-Roster Tracker & Court-Exit Detector.

Supports:
  - Any court orientation and Out-Queue side (`out_side = "left" | "right"` via `court.out_depth`).
  - Any two teams and jersey colors (`red`, `teal`, `yellow`, `white`, `blue`) configured in roster JSON.
  - Any source resolution (4K, 1080p, etc.) and optional `--start-sec` / `--end-sec` sub-window.
  - Strict two-pool (IN vs. OUT) tracking + MobileNetV3-Small CUDA ReID + raw in-court headcount logging.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
import torchvision.models as tv_models
from scipy.optimize import linear_sum_assignment
from ultralytics import YOLO

from court import CourtGeometry


KP_L_SHOULDER, KP_R_SHOULDER = 5, 6
KP_L_WRIST, KP_R_WRIST = 9, 10
KP_L_HIP, KP_R_HIP = 11, 12
KP_L_ANKLE, KP_R_ANKLE = 15, 16


class NeuralReID:
    """Lightweight MobileNetV3-Small CUDA feature extractor for player appearance ReID."""

    def __init__(self) -> None:
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        weights = tv_models.MobileNet_V3_Small_Weights.DEFAULT
        net = tv_models.mobilenet_v3_small(weights=weights)
        net.classifier = torch.nn.Identity()
        self.net = net.to(self.device).eval()
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=self.device).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=self.device).view(1, 3, 1, 1)

    @torch.no_grad()
    def extract_batch(self, frame_bgr: np.ndarray, bboxes: np.ndarray) -> List[np.ndarray]:
        H, W = frame_bgr.shape[:2]
        crops = []
        valid = []
        for idx, bbox in enumerate(bboxes):
            x1, y1, x2, y2 = [int(round(v)) for v in bbox]
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(W, x2), min(H, y2)
            if x2 - x1 < 8 or y2 - y1 < 16:
                continue
            crop = frame_bgr[y1:y2, x1:x2]
            cw = crop.shape[1]
            mx = max(0, int(cw * 0.12))
            if cw - 2 * mx >= 6:
                crop = crop[:, mx : cw - mx]
            crop = cv2.resize(crop, (64, 128), interpolation=cv2.INTER_AREA)
            crops.append(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
            valid.append(idx)

        out = [np.zeros(576, dtype=np.float32) for _ in range(len(bboxes))]
        if not crops:
            return out
        arr = np.stack(crops, axis=0).astype(np.float32) / 255.0
        t = torch.from_numpy(arr).permute(0, 3, 1, 2).to(self.device)
        t = (t - self.mean) / self.std
        feats = self.net(t)
        feats = torch.nn.functional.normalize(feats, p=2, dim=1).cpu().numpy()
        for idx, f in zip(valid, feats):
            out[idx] = f.astype(np.float32)
        return out


@dataclass
class Detection:
    bbox: np.ndarray
    conf: float
    kpts: np.ndarray
    foot_px: Tuple[float, float]
    court_xy: Tuple[float, float]
    team: str
    appearance: np.ndarray
    rel_height: float


@dataclass
class PlayerTrack:
    pid: str
    name: str
    team: str
    jersey: str
    x_m: float = 0.0
    y_m: float = 0.0
    vx_m: float = 0.0
    vy_m: float = 0.0
    bbox: Optional[np.ndarray] = None
    kpts: Optional[np.ndarray] = None
    last_seen_frame: int = -999
    gallery_feat: Optional[np.ndarray] = None
    ema_feat: Optional[np.ndarray] = None
    ref_height: float = 1.0
    status: str = "in"
    out_order: int = 0
    out_streak: int = 0
    missing_frames: int = 0
    history: List[dict] = field(default_factory=list)


def _foot_point(bbox: np.ndarray, kpts: np.ndarray) -> Tuple[float, float]:
    la, ra = kpts[KP_L_ANKLE], kpts[KP_R_ANKLE]
    if la[2] > 0.30 and ra[2] > 0.30:
        return float((la[0] + ra[0]) * 0.5), float(max(la[1], ra[1]) * 0.65 + min(la[1], ra[1]) * 0.35)
    if la[2] > 0.30:
        return float(la[0]), float(la[1])
    if ra[2] > 0.30:
        return float(ra[0]), float(ra[1])
    return float((bbox[0] + bbox[2]) * 0.5), float(bbox[3])


def _color_fraction(hsv: np.ndarray, color_name: str) -> float:
    h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    n = float(hsv.shape[0] * hsv.shape[1]) + 1e-6
    cn = color_name.lower()
    if cn == "red":
        mask = ((h <= 12) | (h >= 164)) & (s >= 60) & (v >= 50)
    elif cn == "teal":
        mask = (h >= 70) & (h <= 112) & (s >= 30) & (v >= 55)
    elif cn == "yellow":
        mask = (h >= 14) & (h <= 36) & (s >= 75) & (v >= 90)
    elif cn == "white":
        # Covers neutral white and warm stadium white (rejects red retrievers S>=120 and yellow H>=16)
        mask = ((s <= 60) & (v >= 135)) | (((h <= 15) | (h >= 145)) & (s <= 115) & (v >= 140))
    elif cn == "blue":
        mask = (h >= 95) & (h <= 135) & (s >= 60) & (v >= 50)
    elif cn in ("black", "navy", "dark"):
        mask = (v <= 85) | ((h >= 95) & (h <= 140) & (v <= 115))
    else:
        return 0.0
    return float(np.sum(mask)) / n


def _torso_hsv(frame_bgr: np.ndarray, bbox: np.ndarray, kpts: np.ndarray) -> Optional[np.ndarray]:
    H, W = frame_bgr.shape[:2]
    ls, rs = kpts[KP_L_SHOULDER], kpts[KP_R_SHOULDER]
    lh, rh = kpts[KP_L_HIP], kpts[KP_R_HIP]
    pts = [p[:2] for p in (ls, rs, lh, rh) if p[2] > 0.25]
    if len(pts) >= 3:
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        x1, x2 = int(max(0, min(xs) - 3)), int(min(W, max(xs) + 3))
        y1, y2 = int(max(0, min(ys) - 2)), int(min(H, max(ys) + 2))
    else:
        bx1, by1, bx2, by2 = bbox
        bh, bw = by2 - by1, bx2 - bx1
        x1, x2 = int(max(0, bx1 + 0.20 * bw)), int(min(W, bx2 - 0.20 * bw))
        y1, y2 = int(max(0, by1 + 0.16 * bh)), int(min(H, by1 + 0.55 * bh))
    if x2 - x1 < 4 or y2 - y1 < 4:
        return None
    return cv2.cvtColor(frame_bgr[y1:y2, x1:x2], cv2.COLOR_BGR2HSV)


def _infer_jersey_color(team_name: str, team_cfg: dict) -> str:
    if "jersey_color" in team_cfg:
        return str(team_cfg["jersey_color"]).lower()
    tn = team_name.lower()
    if "swed" in tn or "yellow" in tn:
        return "yellow"
    if "engl" in tn or "white" in tn:
        return "white"
    if "teal" in tn or "blue" in tn:
        return "teal"
    return "red"


def _classify_court_aware_team(
    frame_bgr: np.ndarray,
    bbox: np.ndarray,
    kpts: np.ndarray,
    x_m: float,
    y_m: float,
    court: CourtGeometry,
    near_team: str,
    near_color: str,
    far_team: str,
    far_color: str,
) -> str:
    hsv = _torso_hsv(frame_bgr, bbox, kpts)
    near_f = _color_fraction(hsv, near_color) if hsv is not None else 0.0
    far_f = _color_fraction(hsv, far_color) if hsv is not None else 0.0

    L = court.length_m
    half_x = L / 2.0
    od = court.out_depth(y_m)
    nod = court.non_out_depth(y_m)

    # Strictly inside active court width
    in_width = (nod <= 0.85) and (od <= 0.50)

    # Far half belongs to far_team
    if in_width and -1.6 <= x_m <= half_x + 0.35:
        if near_f >= 0.18 and near_f > far_f * 1.5:
            return near_team
        # Strictly inside painted boundary lines (no refs or ball retrievers legally inside)
        strictly_inside = (x_m >= -0.15) and (od <= -0.20) and (nod <= -0.20)
        if strictly_inside:
            min_f = 0.08 if far_color in ("yellow", "white") else 0.0
            if far_f >= min_f or (x_m >= 0.35 and od <= -0.45 and nod <= -0.45):
                return far_team
            return "Other"
        # Near/behind far baseline or sidelines: require clear jersey color match (rejects red retrievers & refs)
        min_edge_f = 0.18 if far_color in ("yellow", "white") else 0.06
        if x_m >= -0.90 and far_f >= min_edge_f and far_f >= near_f:
            return far_team
        return "Other"

    # Near half belongs to near_team
    if in_width and half_x - 0.35 <= x_m <= L + 1.25:
        red_f = _color_fraction(hsv, "red") if (hsv is not None and "red" not in (near_color, far_color)) else 0.0
        # Behind the near baseline (ball retrievers / coaches zone): require strong jersey match & reject bright red retrievers
        if x_m > L - 0.10:
            if red_f >= 0.20:
                return "Other"
            min_back_f = 0.18 if near_color in ("yellow", "white") else 0.10
            if near_f >= min_back_f and near_f >= far_f:
                return near_team
            return "Other"
        if red_f >= 0.35 and near_f < 0.18:
            return "Other"
        if near_f >= 0.08 and near_f >= far_f:
            return near_team
        # Strictly inside court (not near sideline refs or behind baseline): accept near_team even if turned sideways
        if od < -0.3 and nod < 0.3 and x_m <= L - 0.10 and far_f < 0.12 and red_f < 0.22:
            return near_team
        return "Other"

    # Out Queue (od > 0.50): require unambiguous jersey color so referees/coaches in dark/red shirts are rejected
    if od > 0.50 and -1.5 <= x_m <= L + 1.6:
        if near_f >= 0.14 and near_f > far_f * 1.5:
            return near_team
        if far_f >= 0.10 and far_f > near_f * 1.5:
            return far_team
    return "Other"


def _extract_appearance(frame_bgr: np.ndarray, bbox: np.ndarray) -> np.ndarray:
    H, W = frame_bgr.shape[:2]
    x1, y1, x2, y2 = [int(round(v)) for v in bbox]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(W, x2), min(H, y2)
    if x2 - x1 < 6 or y2 - y1 < 12:
        return np.zeros(96, dtype=np.float32)

    crop = frame_bgr[y1:y2, x1:x2]
    cw = crop.shape[1]
    mx = max(0, int(cw * 0.15))
    if cw - 2 * mx >= 4:
        crop = crop[:, mx : cw - mx]

    crop = cv2.resize(crop, (32, 64), interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB)
    bands = [(0, 12, 1.3), (12, 30, 0.5), (30, 48, 1.3), (48, 64, 1.5)]
    feats = []
    for r0, r1, weight in bands:
        sub = lab[r0:r1, :, :]
        h_l = cv2.calcHist([sub], [0], None, [8], [0, 256]).flatten()
        h_a = cv2.calcHist([sub], [1], None, [8], [0, 256]).flatten()
        h_b = cv2.calcHist([sub], [2], None, [8], [0, 256]).flatten()
        band_f = np.concatenate([h_l, h_a, h_b]).astype(np.float32)
        band_f /= np.linalg.norm(band_f) + 1e-6
        feats.append(band_f * weight)
    vec = np.concatenate(feats)
    vec /= np.linalg.norm(vec) + 1e-6
    return vec


def _cosine_dist(a: np.ndarray, b: np.ndarray) -> float:
    return float(1.0 - np.clip(np.dot(a, b), -1.0, 1.0))


class RosterPlayerTracker:
    """Two-pool (IN vs. OUT) fixed-roster tracker supporting any gym, camera side, and team colors."""

    def __init__(
        self,
        court: CourtGeometry,
        roster_cfg: dict,
        model_name: str = "yolo11m-pose.pt",
        imgsz: int = 1600,
        conf: float = 0.20,
    ) -> None:
        self.court = court
        self.roster_cfg = roster_cfg
        self.model = YOLO(model_name)
        self.reid = NeuralReID()
        self.imgsz = imgsz
        self.conf = conf

        # Auto-enable hybrid far-court zoom detector when far baseline is small in 1080p-normalized pixels (<65 px/m)
        fl = np.array(court.m_to_px1080(0.0, 0.0))
        fr = np.array(court.m_to_px1080(0.0, court.width_m))
        far_ppm = float(np.linalg.norm(fr - fl)) / max(1.0, court.width_m)
        self.far_det_model: Optional[YOLO] = None
        self.far_crop_box: Optional[Tuple[int, int, int, int]] = None
        if far_ppm < 65.0:
            far_pt = Path(model_name).parent / "yolo11l.pt"
            self.far_det_model = YOLO(str(far_pt) if far_pt.exists() else "yolo11l.pt")
            pts = [court.m_to_px(x, y) for x in (-2.2, court.length_m / 2.0 + 1.5) for y in (-2.5, court.width_m + 1.5)]
            cx1 = max(0, int(min(p[0] for p in pts)) - 40)
            cy1 = max(0, int(min(p[1] for p in pts)) - 110)
            cx2 = min(court.image_width, int(max(p[0] for p in pts)) + 40)
            cy2 = min(court.image_height, int(max(p[1] for p in pts)) + 40)
            self.far_crop_box = (cx1, cy1, cx2, cy2)
            print(f"Enabled hybrid YOLO11l far-court zoom crop ({cx1},{cy1})..({cx2},{cy2}) [far_ppm={far_ppm:.1f}]")

        # Resolve near_team and far_team from roster_cfg
        self.near_team = ""
        self.far_team = ""
        self.team_colors: Dict[str, str] = {}
        for tname, tdata in roster_cfg["teams"].items():
            self.team_colors[tname] = _infer_jersey_color(tname, tdata)
            if tdata["side"] == "near":
                self.near_team = tname
            else:
                self.far_team = tname
        self.team_names = (self.near_team, self.far_team)

        self.players: Dict[str, PlayerTrack] = {}
        self.exit_events: List[dict] = []
        self.reentry_events: List[dict] = []
        self.headcount_history: Dict[str, List[list]] = {self.near_team: [], self.far_team: []}
        self._out_counter = 0
        self._unmatched_reentry_streak: Dict[str, int] = {self.near_team: 0, self.far_team: 0}

        for team_name, tdata in roster_cfg["teams"].items():
            for p in tdata["players"]:
                self.players[p["id"]] = PlayerTrack(
                    pid=p["id"],
                    name=p["name"],
                    team=team_name,
                    jersey=str(p.get("jersey", "")),
                )

    def _merge_and_build_detections(
        self, frame_bgr: np.ndarray, res, fres=None
    ) -> List[Detection]:
        if res.boxes is not None and len(res.boxes) > 0:
            boxes = res.boxes.xyxy.cpu().numpy()
            confs = res.boxes.conf.cpu().numpy()
            kpts_all = res.keypoints.data.cpu().numpy() if res.keypoints is not None else np.zeros((len(boxes), 17, 3))
        else:
            boxes = np.empty((0, 4), dtype=np.float32)
            confs = np.empty((0,), dtype=np.float32)
            kpts_all = np.empty((0, 17, 3), dtype=np.float32)

        if fres is not None and self.far_crop_box is not None and fres.boxes is not None and len(fres.boxes) > 0:
            cx1, cy1, cx2, cy2 = self.far_crop_box
            fboxes = fres.boxes.xyxy.cpu().numpy() + np.array([cx1, cy1, cx1, cy1], dtype=np.float32)
            fconfs = fres.boxes.conf.cpu().numpy()
            half_x = self.court.length_m * 0.5
            add_b, add_c = [], []
            for fb, fc in zip(fboxes, fconfs):
                # Never accept truncated near-court players chopped at the bottom of the far zoom crop
                if fb[3] >= cy2 - 8.0:
                    continue
                fx_m, _ = self.court.px_to_m(float((fb[0] + fb[2]) * 0.5), float(fb[3]))
                if fx_m > half_x + 0.6:
                    continue
                dup = False
                if len(boxes) > 0:
                    ix1 = np.maximum(boxes[:, 0], fb[0])
                    iy1 = np.maximum(boxes[:, 1], fb[1])
                    ix2 = np.minimum(boxes[:, 2], fb[2])
                    iy2 = np.minimum(boxes[:, 3], fb[3])
                    inter = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)
                    a_b = np.maximum(1.0, (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1]))
                    a_f = max(1.0, float((fb[2] - fb[0]) * (fb[3] - fb[1])))
                    ious = inter / (a_b + a_f - inter + 1e-6)
                    ioas = inter / a_f
                    if float(np.max(ious)) >= 0.35 or float(np.max(ioas)) >= 0.55:
                        dup = True
                if not dup:
                    add_b.append(fb)
                    add_c.append(fc)
            if add_b:
                ab = np.stack(add_b, axis=0)
                ac = np.array(add_c, dtype=np.float32)
                ak = np.zeros((len(add_b), 17, 3), dtype=np.float32)
                boxes = np.concatenate([boxes, ab], axis=0) if len(boxes) > 0 else ab
                confs = np.concatenate([confs, ac], axis=0) if len(confs) > 0 else ac
                kpts_all = np.concatenate([kpts_all, ak], axis=0) if len(kpts_all) > 0 else ak

        if len(boxes) == 0:
            return []

        cand_indices = []
        cand_meta = []
        for idx, (bbox, cf, kpts) in enumerate(zip(boxes, confs, kpts_all)):
            fx, fy = _foot_point(bbox, kpts)
            x_m, y_m = self.court.px_to_m(fx, fy)
            if not self.court.is_in_arena(x_m, y_m):
                continue
            team = _classify_court_aware_team(
                frame_bgr, bbox, kpts, x_m, y_m, self.court,
                self.near_team, self.team_colors[self.near_team],
                self.far_team, self.team_colors[self.far_team],
            )
            if team == "Other":
                continue
            cand_indices.append(idx)
            cand_meta.append((bbox, float(cf), kpts, (fx, fy), (x_m, y_m), team))

        if not cand_indices:
            return []

        reid_vecs = self.reid.extract_batch(frame_bgr, boxes[cand_indices])
        dets: List[Detection] = []
        for (bbox, cf, kpts, foot_px, (x_m, y_m), team), rvec in zip(cand_meta, reid_vecs):
            lab_app = _extract_appearance(frame_bgr, bbox)
            app = np.concatenate([rvec * 0.85, lab_app * 0.52]).astype(np.float32)
            app /= np.linalg.norm(app) + 1e-6

            p_m0 = self.court.m_to_px(x_m, y_m)
            p_m1 = self.court.m_to_px(x_m, y_m + 1.0)
            px_per_m = max(14.0, float(np.hypot(p_m1[0] - p_m0[0], p_m1[1] - p_m0[1])))
            rel_h = float(bbox[3] - bbox[1]) / px_per_m

            dets.append(
                Detection(
                    bbox=bbox, conf=cf, kpts=kpts, foot_px=foot_px,
                    court_xy=(x_m, y_m), team=team, appearance=app, rel_height=rel_h,
                )
            )
        return dets

    def detect_frames_batch(self, frames_bgr: List[np.ndarray]) -> List[List[Detection]]:
        if not frames_bgr:
            return []
        res_list = self.model.predict(
            frames_bgr, imgsz=self.imgsz, conf=self.conf, classes=[0], verbose=False
        )
        if self.far_det_model is not None and self.far_crop_box is not None:
            cx1, cy1, cx2, cy2 = self.far_crop_box
            crops = [fr[cy1:cy2, cx1:cx2] for fr in frames_bgr]
            fres_list = self.far_det_model.predict(
                crops, imgsz=896, conf=0.22, classes=[0], verbose=False
            )
        else:
            fres_list = [None] * len(frames_bgr)
        return [
            self._merge_and_build_detections(fr, r, fr_r)
            for fr, r, fr_r in zip(frames_bgr, res_list, fres_list)
        ]

    def detect_frame(self, frame_bgr: np.ndarray) -> List[Detection]:
        return self.detect_frames_batch([frame_bgr])[0]

    def find_and_initialize_roster(
        self, cap: cv2.VideoCapture, fps: float, start_sec: float = 0.0, search_window_sec: float = 4.5
    ) -> int:
        half_x = self.court.length_m / 2.0
        start_f = int(round(start_sec * fps))
        step_f = max(1, int(round(0.25 * fps)))
        n_steps = max(1, int(round(search_window_sec / 0.25)))
        best_frame_idx = start_f
        best_score = -1e9
        best_split = ([], [])

        # Seek ONCE to start_f, then read sequentially (avoids repeated slow H.264 seeks on long videos)
        if start_f > 0:
            cap.set(cv2.CAP_PROP_POS_FRAMES, start_f)
        cur_f = start_f
        for k in range(n_steps):
            target_f = start_f + k * step_f
            while cur_f < target_f:
                if not cap.grab():
                    break
                cur_f += 1
            ret, frame = cap.read()
            if not ret:
                break
            fidx = cur_f
            cur_f += 1
            dets = self.detect_frame(frame)
            L = self.court.length_m
            near_raw = self._nms_team_dets([d for d in dets if d.team == self.near_team], iou_thresh=0.50)
            far_raw = self._nms_team_dets([d for d in dets if d.team == self.far_team], iou_thresh=0.50)
            near_d = [
                d for d in near_raw
                if half_x <= d.court_xy[0] <= L + 0.75
                and self.court.out_depth(d.court_xy[1]) <= 0.45
                and self.court.non_out_depth(d.court_xy[1]) <= 0.65
            ]
            far_d = [
                d for d in far_raw
                if -1.15 <= d.court_xy[0] <= half_x
                and self.court.out_depth(d.court_xy[1]) <= 0.45
                and self.court.non_out_depth(d.court_xy[1]) <= 0.65
            ]

            def _edge_penalty(d: Detection) -> float:
                xm, ym = d.court_xy
                return (
                    max(0.0, self.court.out_depth(ym))
                    + max(0.0, self.court.non_out_depth(ym))
                    + max(0.0, -xm)
                    + max(0.0, xm - L)
                )

            if len(near_d) > 6:
                near_d = sorted(near_d, key=_edge_penalty)[:6]
            if len(far_d) > 6:
                far_d = sorted(far_d, key=_edge_penalty)[:6]
            score = (100 if len(near_d) == 6 else -abs(6 - len(near_d)) * 10) + (100 if len(far_d) == 6 else -abs(6 - len(far_d)) * 10)
            if score > best_score:
                best_score = score
                best_frame_idx = fidx
                best_split = (near_d, far_d)
            if len(near_d) == 6 and len(far_d) == 6:
                break

        near_d, far_d = best_split
        print(
            f"Selected init frame {best_frame_idx} ({best_frame_idx / fps:.2f}s): "
            f"{self.near_team}={len(near_d)}, {self.far_team}={len(far_d)}"
        )

        for team_name, team_dets in ((self.near_team, near_d), (self.far_team, far_d)):
            team_dets.sort(key=lambda d: d.court_xy[1])
            roster_list = sorted(self.roster_cfg["teams"][team_name]["players"], key=lambda p: p["init_order_lr"])
            for pcfg, det in zip(roster_list, team_dets):
                tr = self.players[pcfg["id"]]
                tr.x_m, tr.y_m = det.court_xy
                tr.bbox = det.bbox.copy()
                tr.kpts = det.kpts.copy()
                tr.last_seen_frame = best_frame_idx
                tr.gallery_feat = det.appearance.copy()
                tr.ema_feat = det.appearance.copy()
                tr.ref_height = det.rel_height
                tr.status = "in"
                print(
                    f"  Init {tr.pid} ({tr.team:8s} {tr.name:12s}): "
                    f"court=({tr.x_m:5.2f}m, {tr.y_m:5.2f}m) px={det.foot_px[0]:.0f},{det.foot_px[1]:.0f}"
                )
        return best_frame_idx

    def _match_pool(
        self,
        tracks: List[PlayerTrack],
        dets: List[Detection],
        frame_idx: int,
        dt_sec: float,
        step_frames: int,
        max_base_dist: float = 1.6,
        max_out_jump: Optional[float] = None,
    ) -> Tuple[Dict[str, Detection], List[Detection]]:
        if not tracks or not dets:
            return {}, list(dets)

        BIG = 1e6
        cost = np.full((len(tracks), len(dets)), BIG, dtype=np.float64)
        for i, tr in enumerate(tracks):
            age_sec = max(dt_sec, (frame_idx - tr.last_seen_frame) * (dt_sec / max(1, step_frames)))
            pred_dt = min(age_sec, 0.30)
            px_m = tr.x_m + tr.vx_m * pred_dt
            py_m = tr.y_m + tr.vy_m * pred_dt
            # Prevent stale tracks from teleporting 6m across the court to steal a teammate's body
            base_max_dist = min(3.4, max_base_dist + 2.6 * min(age_sec, 0.8))

            for j, det in enumerate(dets):
                dist = float(np.hypot(det.court_xy[0] - px_m, det.court_xy[1] - py_m))
                if max_out_jump is not None and self.court.out_depth(det.court_xy[1]) > 0.50:
                    if dist > max_out_jump or self.court.out_depth(tr.y_m) < -1.2 or age_sec > 0.35:
                        continue
                app_d = _cosine_dist(tr.ema_feat, det.appearance) if tr.ema_feat is not None else 0.3
                gal_d = _cosine_dist(tr.gallery_feat, det.appearance) if tr.gallery_feat is not None else 0.3
                if dist > base_max_dist:
                    # Only permit longer recovery jumps if gallery ReID is strongly confident
                    if not (age_sec > 0.6 and dist <= 4.5 and gal_d <= 0.34):
                        continue
                h_d = abs(det.rel_height - tr.ref_height) / max(0.5, tr.ref_height)
                if age_sec <= 0.2:
                    cost[i, j] = dist * 1.0 + (0.5 * app_d + 0.5 * gal_d) * 1.4 + h_d * 0.35
                else:
                    cost[i, j] = dist * 0.65 + (0.35 * app_d + 0.65 * gal_d) * 2.6 + h_d * 0.5

        r_ind, c_ind = linear_sum_assignment(cost)
        assigned: Dict[str, Detection] = {}
        used_dets = set()
        for r, c in zip(r_ind, c_ind):
            if cost[r, c] < BIG / 2:
                assigned[tracks[r].pid] = dets[c]
                used_dets.add(c)
        return assigned, [d for j, d in enumerate(dets) if j not in used_dets]

    def _apply_match(
        self, tr: PlayerTrack, det: Detection, frame_idx: int, dt_sec: float, step_frames: int, isolated: bool = True
    ) -> None:
        age_s = max(dt_sec, (frame_idx - tr.last_seen_frame) * (dt_sec / max(1, step_frames)))
        if age_s < 0.5:
            new_vx = (det.court_xy[0] - tr.x_m) / age_s
            new_vy = (det.court_xy[1] - tr.y_m) / age_s
            tr.vx_m = 0.5 * tr.vx_m + 0.5 * float(np.clip(new_vx, -7.0, 7.0))
            tr.vy_m = 0.5 * tr.vy_m + 0.5 * float(np.clip(new_vy, -7.0, 7.0))
        else:
            tr.vx_m = 0.0
            tr.vy_m = 0.0
        tr.x_m, tr.y_m = det.court_xy
        tr.bbox = det.bbox.copy()
        tr.kpts = det.kpts.copy()
        tr.last_seen_frame = frame_idx
        tr.missing_frames = 0
        if isolated and tr.ema_feat is not None and det.conf > 0.58:
            tr.ema_feat = 0.94 * tr.ema_feat + 0.06 * det.appearance
            tr.ema_feat /= np.linalg.norm(tr.ema_feat) + 1e-6

    @staticmethod
    def _nms_team_dets(dets: List[Detection], iou_thresh: float = 0.50) -> List[Detection]:
        if len(dets) <= 1:
            return dets
        order = sorted(range(len(dets)), key=lambda i: dets[i].conf, reverse=True)
        keep: List[Detection] = []
        for idx in order:
            b = dets[idx].bbox
            area_b = max(1.0, float((b[2] - b[0]) * (b[3] - b[1])))
            dup = False
            for kd in keep:
                kb = kd.bbox
                ix1, iy1 = max(b[0], kb[0]), max(b[1], kb[1])
                ix2, iy2 = min(b[2], kb[2]), min(b[3], kb[3])
                inter = max(0.0, float(ix2 - ix1)) * max(0.0, float(iy2 - iy1))
                area_k = max(1.0, float((kb[2] - kb[0]) * (kb[3] - kb[1])))
                if inter / (area_b + area_k - inter + 1e-6) >= iou_thresh:
                    dup = True
                    break
            if not dup:
                keep.append(dets[idx])
        return keep

    def update(
        self,
        frame_bgr: np.ndarray,
        frame_idx: int,
        t_sec: float,
        dt_sec: float,
        step_frames: int,
        dets: Optional[List[Detection]] = None,
    ) -> None:
        if dets is None:
            dets = self.detect_frame(frame_bgr)
        L = self.court.length_m
        half_x = L / 2.0
        fps_eff = 1.0 / max(1e-4, dt_sec)

        out_confirm_steps = max(4, int(round(2.0 * fps_eff)))
        reentry_confirm_steps = max(5, int(round(2.2 * fps_eff)))
        med_win = max(5, int(round(1.5 * fps_eff)))

        for team_name in self.team_names:
            side = self.roster_cfg["teams"][team_name]["side"]
            in_tracks = [p for p in self.players.values() if p.team == team_name and p.status == "in"]
            out_tracks = [p for p in self.players.values() if p.team == team_name and p.status == "out"]

            team_dets = self._nms_team_dets([d for d in dets if d.team == team_name], iou_thresh=0.50)

            def _is_in_zone(d: Detection) -> bool:
                xm, ym = d.court_xy
                od = self.court.out_depth(ym)
                nod = self.court.non_out_depth(ym)
                if nod > 0.70:
                    return False
                # Allow mild homography tilt along the in-court sideline (<=0.62m), but strictly reject out-of-bounds corner spectators behind baseline
                if side == "near":
                    od_lim = 0.62 if xm <= L + 0.25 else 0.40
                    return od <= od_lim and (half_x - 1.5) <= xm <= (L + 0.85)
                od_lim = 0.62 if xm >= -0.25 else 0.40
                return od <= od_lim and -1.35 <= xm <= (half_x + 1.5)

            in_zone_dets = [d for d in team_dets if _is_in_zone(d)]
            out_zone_dets = [d for d in team_dets if not _is_in_zone(d)]

            raw_in_count = len(in_zone_dets)
            self.headcount_history[team_name].append([frame_idx, round(t_sec, 3), raw_in_count])
            recent_counts = [h[2] for h in self.headcount_history[team_name][-med_win:]]
            recent_med_in = float(np.median(recent_counts)) if recent_counts else float(raw_in_count)

            assigned_out, leftover_out_dets = self._match_pool(
                out_tracks, out_zone_dets, frame_idx, dt_sec, step_frames, max_base_dist=1.4
            )
            for pid, det in assigned_out.items():
                self._apply_match(self.players[pid], det, frame_idx, dt_sec, step_frames, isolated=False)

            in_candidates = in_zone_dets + leftover_out_dets
            assigned_in, leftover_in_dets = self._match_pool(
                in_tracks, in_candidates, frame_idx, dt_sec, step_frames, max_base_dist=1.8, max_out_jump=1.1
            )
            for pid, det in assigned_in.items():
                min_peer = min(
                    (
                        float(np.hypot(det.court_xy[0] - odet.court_xy[0], det.court_xy[1] - odet.court_xy[1]))
                        for opid, odet in assigned_in.items()
                        if opid != pid
                    ),
                    default=9.9,
                )
                self._apply_match(self.players[pid], det, frame_idx, dt_sec, step_frames, isolated=(min_peer >= 1.2))

            # IN -> OUT (sideline out-queue, back-baseline walk-off, or sustained disappearance)
            for tr in in_tracks:
                if tr.pid in assigned_in:
                    is_outside = (
                        self.court.out_depth(tr.y_m) >= 1.05
                        or (side == "near" and tr.x_m >= L + 0.80)
                        or (side == "far" and tr.x_m <= -1.35)
                    )
                    if is_outside:
                        tr.out_streak += 1
                        if tr.out_streak >= out_confirm_steps:
                            note = "crossed_to_out_queue" if self.court.out_depth(tr.y_m) >= 1.05 else "exited_back_baseline"
                            self._mark_player_out(tr, t_sec, out_confirm_steps * dt_sec, note=note)
                    else:
                        tr.out_streak = max(0, tr.out_streak - 2)
                else:
                    tr.missing_frames += 1
                    near_edge_exit = (
                        self.court.out_depth(tr.y_m) > 0.15
                        or (side == "near" and tr.x_m >= L - 0.5)
                        or (side == "far" and tr.x_m <= 0.5)
                    )
                    if recent_med_in < len(in_tracks):
                        if near_edge_exit and tr.missing_frames >= int(round(3.0 * fps_eff)):
                            self._mark_player_out(tr, t_sec, 3.0, note="vanished_near_boundary")
                        elif tr.missing_frames >= int(round(5.5 * fps_eff)):
                            self._mark_player_out(tr, t_sec, 5.5, note="vanished_from_court")

            # OUT -> IN (Catch re-entry: require unambiguous isolated person strictly inside active court)
            extra_inside = []
            for d in leftover_in_dets:
                xm, ym = d.court_xy
                if self.court.out_depth(ym) >= -0.70 or self.court.non_out_depth(ym) >= -0.20:
                    continue
                if not (0.2 <= xm <= L - 0.2):
                    continue
                min_d_in = min(
                    (float(np.hypot(xm - odet.court_xy[0], ym - odet.court_xy[1])) for odet in assigned_in.values()),
                    default=9.9,
                )
                if min_d_in >= 0.85:
                    extra_inside.append(d)

            if out_tracks and extra_inside and raw_in_count > len(in_tracks) and recent_med_in > len(in_tracks):
                self._unmatched_reentry_streak[team_name] += 1
                if self._unmatched_reentry_streak[team_name] >= reentry_confirm_steps:
                    det = extra_inside[0]
                    out_sorted = sorted(out_tracks, key=lambda p: p.out_order)
                    best_tr = min(
                        out_sorted,
                        key=lambda p: (_cosine_dist(p.gallery_feat, det.appearance) if p.gallery_feat is not None else 0.5)
                        + 0.15 * out_sorted.index(p),
                    )
                    best_tr.status = "in"
                    best_tr.out_streak = 0
                    self._apply_match(best_tr, det, frame_idx, dt_sec, step_frames, isolated=True)
                    self.reentry_events.append(
                        {"pid": best_tr.pid, "name": best_tr.name, "team": team_name, "reentry_sec": round(t_sec - reentry_confirm_steps * dt_sec, 2)}
                    )
                    self._unmatched_reentry_streak[team_name] = 0
            else:
                self._unmatched_reentry_streak[team_name] = max(0, self._unmatched_reentry_streak[team_name] - 2)

            matched_all = set(assigned_in.keys()) | set(assigned_out.keys())
            for tr in [p for p in self.players.values() if p.team == team_name]:
                seen = tr.pid in matched_all
                rw = tr.kpts[KP_R_WRIST].tolist() if (seen and tr.kpts is not None) else None
                lw = tr.kpts[KP_L_WRIST].tolist() if (seen and tr.kpts is not None) else None
                tr.history.append(
                    {
                        "f": frame_idx,
                        "t": round(t_sec, 3),
                        "seen": seen,
                        "x_m": round(tr.x_m, 3),
                        "y_m": round(tr.y_m, 3),
                        "status": tr.status,
                        "bbox": [round(float(v), 1) for v in tr.bbox] if tr.bbox is not None else None,
                        "rw": [round(float(v), 1) for v in rw] if rw is not None else None,
                        "lw": [round(float(v), 1) for v in lw] if lw is not None else None,
                    }
                )

    def _mark_player_out(self, tr: PlayerTrack, t_sec: float, delay_sec: float, note: str = "") -> None:
        self._out_counter += 1
        tr.status = "out"
        tr.out_order = self._out_counter
        tr.out_streak = 0
        exit_t = self._backtrack_exit_start(tr, t_sec)
        self.exit_events.append(
            {
                "pid": tr.pid, "name": tr.name, "team": tr.team,
                "crossed_sec": round(t_sec - delay_sec, 2),
                "walkoff_start_sec": round(exit_t, 2),
                "confirmed_sec": round(t_sec, 2),
                "exit_x_m": round(tr.x_m, 2), "exit_y_m": round(tr.y_m, 2),
                "note": note,
            }
        )

    def _backtrack_exit_start(self, tr: PlayerTrack, confirmed_t: float) -> float:
        recent = [h for h in tr.history if confirmed_t - 6.0 <= h["t"] <= confirmed_t and h["seen"]]
        if len(recent) < 5:
            return confirmed_t - 2.0
        cross_idx = len(recent) - 1
        for k in range(len(recent) - 1, -1, -1):
            if self.court.out_depth(recent[k]["y_m"]) < 0.1:
                cross_idx = k
                break
        start_idx = cross_idx
        for k in range(cross_idx, 0, -1):
            d_od = self.court.out_depth(recent[k]["y_m"]) - self.court.out_depth(recent[k - 1]["y_m"])
            dt = max(1e-3, recent[k]["t"] - recent[k - 1]["t"])
            if d_od / dt > 0.35:
                start_idx = k - 1
            elif cross_idx - k > 5:
                break
        return recent[start_idx]["t"]

    def save_tracks(self, out_path: str | Path, meta: dict) -> None:
        payload = {
            "meta": meta,
            "near_team": self.near_team,
            "far_team": self.far_team,
            "exit_events": self.exit_events,
            "reentry_events": self.reentry_events,
            "headcount_history": self.headcount_history,
            "players": {
                pid: {"pid": tr.pid, "name": tr.name, "team": tr.team, "jersey": tr.jersey, "history": tr.history}
                for pid, tr in self.players.items()
            },
        }
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        Path(out_path).write_text(json.dumps(payload))


def run_player_tracking(
    video_path: str | Path,
    court_json: str | Path,
    roster_json: str | Path,
    out_json: str | Path,
    step_frames: int = 2,
    model_name: str = "yolo11m-pose.pt",
    imgsz: int = 1600,
    start_sec: float = 0.0,
    end_sec: Optional[float] = None,
) -> dict:
    court = CourtGeometry.from_json(court_json)
    roster_cfg = json.loads(Path(roster_json).read_text())

    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 60.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    end_f = min(total_frames, int(round(end_sec * fps))) if end_sec is not None else total_frames

    tracker = RosterPlayerTracker(court, roster_cfg, model_name=model_name, imgsz=imgsz)
    init_frame = tracker.find_and_initialize_roster(cap, fps, start_sec=start_sec, search_window_sec=4.5)

    cap.set(cv2.CAP_PROP_POS_FRAMES, init_frame)
    t0 = time.time()
    processed = 0
    dt_sec = step_frames / fps

    fidx = init_frame
    batch_size = 8
    buf_frames: List[np.ndarray] = []
    buf_meta: List[Tuple[int, float]] = []

    def flush_batch() -> None:
        nonlocal processed
        if not buf_frames:
            return
        batch_dets = tracker.detect_frames_batch(buf_frames)
        for fr, (fi, ts), dets in zip(buf_frames, buf_meta, batch_dets):
            tracker.update(fr, fi, ts, dt_sec, step_frames, dets=dets)
            processed += 1
            if processed % 400 == 0:
                elapsed = time.time() - t0
                in_n = sum(1 for p in tracker.players.values() if p.team == tracker.near_team and p.status == "in")
                in_f = sum(1 for p in tracker.players.values() if p.team == tracker.far_team and p.status == "in")
                print(
                    f"  Frame {fi}/{end_f} ({ts:.1f}s) | {processed / elapsed:.1f} fps | "
                    f"Active {tracker.near_team}={in_n} {tracker.far_team}={in_f} | "
                    f"exits={len(tracker.exit_events)} reentries={len(tracker.reentry_events)}"
                )
        buf_frames.clear()
        buf_meta.clear()

    while fidx < end_f:
        if (fidx - init_frame) % step_frames != 0:
            if not cap.grab():
                break
            fidx += 1
            continue
        ret, frame = cap.read()
        if not ret:
            break
        buf_frames.append(frame)
        buf_meta.append((fidx, fidx / fps))
        if len(buf_frames) >= batch_size:
            flush_batch()
        fidx += 1
    flush_batch()

    cap.release()
    elapsed = time.time() - t0
    print(f"\nPlayer tracking finished in {elapsed:.1f}s ({processed} processed frames).")
    meta = {
        "video_path": str(video_path),
        "fps": fps,
        "total_frames": end_f,
        "start_frame": init_frame,
        "end_frame": end_f,
        "start_sec": round(init_frame / fps, 3),
        "end_sec": round(end_f / fps, 3),
        "step_frames": step_frames,
        "init_frame": init_frame,
    }
    tracker.save_tracks(out_json, meta)
    return {"exit_events": tracker.exit_events, "reentry_events": tracker.reentry_events}
