"""Court geometry, homography, and coordinate conversion for DodgeballVision v2.

Court coordinate system (top-down meters):
  X in [0, length_m]: along court length
      X = 0.0        -> Far endline (Far / Teal team baseline)
      X = length_m/2 -> Center line (ball start line)
      X = length_m   -> Near endline (Near / Red team baseline)
  Y in [0, width_m]: across court width (left to right from camera's perspective)
      Y = 0.0        -> Left sideline (far from refs/wall)
      Y = width_m    -> Right sideline (referee & Out-Queue side)
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np


@dataclass
class CourtGeometry:
    """Projective homography between source image pixels and 2D court meters."""

    corners_px: Dict[str, Tuple[float, float]]  # FL, FR, NR, NL
    length_m: float = 18.0
    width_m: float = 9.0
    attack_line_offset_m: float = 3.0
    image_width: int = 3840
    image_height: int = 2160
    out_side: str = "right"  # "right" (Y > width_m) or "left" (Y < 0)

    def __post_init__(self) -> None:
        src = np.array(
            [
                self.corners_px["FL"],
                self.corners_px["FR"],
                self.corners_px["NR"],
                self.corners_px["NL"],
            ],
            dtype=np.float64,
        )
        dst = np.array(
            [
                [0.0, 0.0],
                [0.0, self.width_m],
                [self.length_m, self.width_m],
                [self.length_m, 0.0],
            ],
            dtype=np.float64,
        )
        self.H_px_to_m, _ = cv2.findHomography(src, dst)
        self.H_m_to_px, _ = cv2.findHomography(dst, src)
        self.court_poly_px = src.astype(np.int32)
        self.scale_to_1080_x = 1920.0 / float(self.image_width)
        self.scale_to_1080_y = 1080.0 / float(self.image_height)

    @classmethod
    def from_json(cls, path: str | Path) -> "CourtGeometry":
        data = json.loads(Path(path).read_text())
        corners = {k: (float(v[0]), float(v[1])) for k, v in data["corners_px"].items()}
        return cls(
            corners_px=corners,
            length_m=float(data.get("length_m", 18.0)),
            width_m=float(data.get("width_m", 9.0)),
            attack_line_offset_m=float(data.get("attack_line_offset_m", 3.0)),
            image_width=int(data.get("image_width", 3840)),
            image_height=int(data.get("image_height", 2160)),
            out_side=str(data.get("out_side", "right")),
        )

    def to_json(self, path: str | Path) -> None:
        payload = {
            "corners_px": {k: [round(v[0], 2), round(v[1], 2)] for k, v in self.corners_px.items()},
            "length_m": self.length_m,
            "width_m": self.width_m,
            "attack_line_offset_m": self.attack_line_offset_m,
            "image_width": self.image_width,
            "image_height": self.image_height,
            "out_side": self.out_side,
        }
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(payload, indent=2) + "\n")

    def out_depth(self, y_m: float) -> float:
        """Signed distance (meters) past the Out-Queue sideline (> 0 = outside into Out Queue, <= 0 = inside court)."""
        if self.out_side == "left":
            return -y_m
        return y_m - self.width_m

    def non_out_depth(self, y_m: float) -> float:
        """Signed distance (meters) past the non-Out-Queue sideline (> 0 = outside)."""
        if self.out_side == "left":
            return y_m - self.width_m
        return -y_m

    def is_in_arena(self, x_m: float, y_m: float) -> bool:
        """Extended arena bounds (court + Out Queue, excluding far-away spectators/other courts)."""
        return (
            -1.85 <= x_m <= self.length_m + 1.6
            and self.non_out_depth(y_m) <= 1.2
            and self.out_depth(y_m) <= 5.2
        )

    def court_airspace_mask_1080(
        self,
        x_pad: float = 2.0,
        y_pad: float = 1.8,
        air_lift_px: float = 220.0,
        near_pad_px: float = 80.0,
        near_bottom_pad_px: float = 40.0,
    ) -> np.ndarray:
        """Return a binary 1080p mask covering the court, immediate sidelines, and upper airspace.

        Excludes adjacent courts (e.g., Bangkok Court 1 at top-left) and distant spectator areas.
        Guards against projective horizon wrap-around when near-side padding crosses behind the camera.
        """
        mid_y = self.m_to_px1080(self.length_m / 2.0, self.width_m / 2.0)[1]

        def _safe_near_proj(ym: float) -> Tuple[Tuple[float, float], bool]:
            for cand_x in (self.length_m + x_pad, self.length_m + 0.5, self.length_m + 0.15, self.length_m):
                v = self.H_m_to_px @ np.array([cand_x, ym, 1.0], dtype=np.float64)
                if v[2] > 0.15:
                    y1080 = (v[1] / v[2]) * self.scale_to_1080_y
                    if y1080 > mid_y + 40.0:
                        x1080 = (v[0] / v[2]) * self.scale_to_1080_x
                        return (float(x1080), float(y1080)), (cand_x < self.length_m + x_pad)
            fallback = self.m_to_px1080(self.length_m, ym)
            return fallback, True

        p_fl = self.m_to_px1080(-x_pad, -y_pad)
        p_fr = self.m_to_px1080(-x_pad, self.width_m + y_pad)
        p_nr, nr_clipped = _safe_near_proj(self.width_m + y_pad)
        p_nl, nl_clipped = _safe_near_proj(-y_pad)
        poly = [p_fl, p_fr, p_nr, p_nl]

        air_poly = [
            (poly[0][0], max(0.0, poly[0][1] - air_lift_px)),
            (poly[1][0], max(0.0, poly[1][1] - air_lift_px)),
            (min(1919.0, poly[2][0] + near_pad_px), min(1079.0, poly[2][1] + near_bottom_pad_px)),
            (max(0.0, poly[3][0] - near_pad_px), min(1079.0, poly[3][1] + near_bottom_pad_px)),
        ]
        if (nr_clipped or nl_clipped) and x_pad >= 1.0:
            px_nl = self.m_to_px1080(self.length_m, 0.0)[0]
            px_nr = self.m_to_px1080(self.length_m, self.width_m)[0]
            air_poly.append((max(0.0, px_nl - near_pad_px), 1079.0))
            air_poly.append((min(1919.0, px_nr + near_pad_px), 1079.0))

        hull = cv2.convexHull(np.array(poly + air_poly, dtype=np.float32)).astype(np.int32)
        mask = np.zeros((1080, 1920), dtype=np.uint8)
        cv2.fillPoly(mask, [hull], 255)
        return mask

    def px1080_to_m(self, x_1080: float, y_1080: float) -> Tuple[float, float]:
        return self.px_to_m(x_1080 / self.scale_to_1080_x, y_1080 / self.scale_to_1080_y)

    def m_to_px1080(self, x_m: float, y_m: float) -> Tuple[float, float]:
        x, y = self.m_to_px(x_m, y_m)
        return x * self.scale_to_1080_x, y * self.scale_to_1080_y

    def signed_centerline_px1080(self, x_1080: float, y_1080: float) -> float:
        """Signed perpendicular pixel distance (1080p) from the court center line.

        Positive = Near team's half; Negative = Far team's half.
        """
        cl_l = np.array(self.m_to_px1080(self.length_m / 2.0, 0.0))
        cl_r = np.array(self.m_to_px1080(self.length_m / 2.0, self.width_m))
        p_near = np.array(self.m_to_px1080(self.length_m, self.width_m / 2.0))
        v = cl_r - cl_l
        n = np.array([-v[1], v[0]])
        n /= np.linalg.norm(n) + 1e-6
        # Orient normal to point toward Near half
        if float(np.dot(p_near - cl_l, n)) < 0:
            n = -n
        return float(np.dot(np.array([x_1080, y_1080]) - cl_l, n))

    def px_to_m(self, x: float, y: float) -> Tuple[float, float]:
        pt = np.array([[[x, y]]], dtype=np.float64)
        out = cv2.perspectiveTransform(pt, self.H_px_to_m)[0, 0]
        return float(out[0]), float(out[1])

    def px_to_m_batch(self, pts: np.ndarray) -> np.ndarray:
        """Transform Nx2 pixel points to Nx2 court meter points."""
        if len(pts) == 0:
            return np.empty((0, 2), dtype=np.float64)
        arr = np.asarray(pts, dtype=np.float64).reshape(-1, 1, 2)
        return cv2.perspectiveTransform(arr, self.H_px_to_m).reshape(-1, 2)

    def m_to_px(self, x_m: float, y_m: float) -> Tuple[float, float]:
        pt = np.array([[[x_m, y_m]]], dtype=np.float64)
        out = cv2.perspectiveTransform(pt, self.H_m_to_px)[0, 0]
        return float(out[0]), float(out[1])

    def is_in_court(
        self,
        x_m: float,
        y_m: float,
        x_margin: float = 0.6,
        y_margin_left: float = 0.6,
        y_margin_right: float = 0.45,
    ) -> bool:
        """Check whether a floor coordinate (meters) is inside the active court."""
        return (
            -x_margin <= x_m <= self.length_m + x_margin
            and -y_margin_left <= y_m <= self.width_m + y_margin_right
        )

    def is_in_out_zone(self, x_m: float, y_m: float) -> bool:
        """Check whether a player has stepped into the right-sideline Out Queue."""
        return -1.0 <= x_m <= self.length_m + 1.5 and self.width_m + 0.55 <= y_m <= self.width_m + 4.5

    def court_half(self, x_m: float) -> str:
        """Return 'far' (Teal) or 'near' (Red) based on center line."""
        return "far" if x_m < self.length_m / 2.0 else "near"

    def draw_overlay(self, frame: np.ndarray, draw_grid: bool = True) -> np.ndarray:
        """Draw projected court boundaries, center line, attack lines, and out zone."""
        vis = frame.copy()
        L, W = self.length_m, self.width_m

        def line_m(p1, p2, color, thickness=3):
            a = tuple(int(round(v)) for v in self.m_to_px(*p1))
            b = tuple(int(round(v)) for v in self.m_to_px(*p2))
            cv2.line(vis, a, b, color, thickness, cv2.LINE_AA)

        if draw_grid:
            for xm in range(1, int(L)):
                line_m((xm, 0), (xm, W), (180, 180, 180), 1)
            for ym in range(1, int(W)):
                line_m((0, ym), (L, ym), (180, 180, 180), 1)

        # Outer court perimeter (bright green)
        line_m((0, 0), (0, W), (0, 255, 0), 4)
        line_m((0, W), (L, W), (0, 255, 0), 4)
        line_m((L, W), (L, 0), (0, 255, 0), 4)
        line_m((L, 0), (0, 0), (0, 255, 0), 4)

        # Center line (cyan)
        line_m((L / 2, 0), (L / 2, W), (255, 255, 0), 4)

        # Attack lines (orange)
        ao = self.attack_line_offset_m
        line_m((L / 2 - ao, 0), (L / 2 - ao, W), (0, 165, 255), 3)
        line_m((L / 2 + ao, 0), (L / 2 + ao, W), (0, 165, 255), 3)

        # Out-queue zone on configured sideline (magenta)
        if self.out_side == "left":
            line_m((0, -0.55), (L, -0.55), (255, 0, 255), 2)
            line_m((0, -3.2), (L, -3.2), (255, 0, 255), 2)
        else:
            line_m((0, W + 0.55), (L, W + 0.55), (255, 0, 255), 2)
            line_m((0, W + 3.0), (L, W + 3.0), (255, 0, 255), 2)

        for name, (px, py) in self.corners_px.items():
            cv2.circle(vis, (int(px), int(py)), 14, (0, 0, 255), -1)
            cv2.putText(
                vis,
                name,
                (int(px) + 18, int(py) - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.4,
                (0, 0, 0),
                6,
            )
            cv2.putText(
                vis,
                name,
                (int(px) + 18, int(py) - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.4,
                (0, 0, 255),
                3,
            )

        return vis

    def render_minimap(
        self,
        width_px: int = 240,
        height_px: int = 440,
        margin_px: int = 24,
        players: List[dict] | None = None,
        balls: List[dict] | None = None,
    ) -> np.ndarray:
        """Render a clean 2D top-down court minimap."""
        img = np.full((height_px, width_px, 3), 30, dtype=np.uint8)
        # Map X in [-1, L+1] -> vertical, Y covers court + out-queue side
        x_min, x_max = -1.0, self.length_m + 1.0
        if self.out_side == "left":
            y_min, y_max = -3.5, self.width_m + 1.0
        else:
            y_min, y_max = -1.0, self.width_m + 3.5

        def to_map(xm: float, ym: float) -> Tuple[int, int]:
            u = int(margin_px + (ym - y_min) / (y_max - y_min) * (width_px - 2 * margin_px))
            v = int(margin_px + (xm - x_min) / (x_max - x_min) * (height_px - 2 * margin_px))
            return u, v

        # Court floor fill
        p1 = to_map(0, 0)
        p2 = to_map(self.length_m, self.width_m)
        cv2.rectangle(img, p1, p2, (70, 55, 45), -1)
        cv2.rectangle(img, p1, p2, (0, 230, 0), 2)

        # Out zone fill
        if self.out_side == "left":
            o1 = to_map(0, -3.0)
            o2 = to_map(self.length_m, -0.55)
        else:
            o1 = to_map(0, self.width_m + 0.55)
            o2 = to_map(self.length_m, self.width_m + 3.0)
        cv2.rectangle(img, o1, o2, (55, 35, 55), -1)
        cv2.rectangle(img, o1, o2, (200, 80, 200), 1)

        # Center & attack lines
        cv2.line(img, to_map(self.length_m / 2, 0), to_map(self.length_m / 2, self.width_m), (255, 255, 0), 2)
        ao = self.attack_line_offset_m
        cv2.line(img, to_map(self.length_m / 2 - ao, 0), to_map(self.length_m / 2 - ao, self.width_m), (0, 165, 255), 1)
        cv2.line(img, to_map(self.length_m / 2 + ao, 0), to_map(self.length_m / 2 + ao, self.width_m), (0, 165, 255), 1)

        if players:
            for p in players:
                u, v = to_map(p["x_m"], p["y_m"])
                col = p.get("color_bgr") or ((0, 60, 255) if p["team"] == "Red" else (230, 210, 40))
                if p.get("status") == "out":
                    col = (120, 120, 120)
                cv2.circle(img, (u, v), 6, col, -1)
                cv2.circle(img, (u, v), 6, (255, 255, 255), 1)
                cv2.putText(img, p["short"], (u + 7, v + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (240, 240, 240), 1)

        if balls:
            for b in balls:
                u, v = to_map(b["x_m"], b["y_m"])
                cv2.circle(img, (u, v), 4, (50, 255, 50), -1)

        return img
