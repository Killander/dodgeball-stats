#!/usr/bin/env python3
"""Phase 0 Audit: Sweden WC 2026 Bangkok archive, camera-angle & roster audit.

Read-only inspection of all 24 Sweden WC 2026 MP4 files (21 unique matches:
14 Foam + 7 Cloth), cross-referenced against official schedules/scores and all
5 Team Sweden rosters in Sweden-Dodgeball-WC2026.

Uses OpenCV (bundled FFmpeg) + Pillow only — does NOT invoke ffmpeg/ffprobe.
"""
from __future__ import annotations

import json
import math
import re
import unicodedata
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import os
from paths import get_pipeline_dir, get_videos_dir

WC_ROOT = get_videos_dir()
LIVE_SWEDEN_DIR = WC_ROOT / "Dodgeball Live" / "Sweden"

WC2026_REPO = Path(os.environ.get("WC2026_REPO_DIR", str(Path(__file__).resolve().parent.parent.parent / "Sweden-Dodgeball-WC2026")))
SCORES_TS = WC2026_REPO / "src" / "content" / "swedenScores.ts"
SITE_TS = WC2026_REPO / "src" / "content" / "site.ts"

V2_DIR = get_pipeline_dir()
BANGKOK_ROSTERS_JSON = V2_DIR / "configs" / "bangkok_rosters.json"
OUT_ROSTERS_JSON = V2_DIR / "configs" / "wc2026_sweden_rosters.json"
OUT_AUDIT_JSON = V2_DIR / "outputs" / "wc2026_sweden_audit.json"
OUT_AUDIT_MD = V2_DIR / "outputs" / "wc2026_sweden_audit.md"
OUT_DEBUG_DIR = V2_DIR / "debug" / "wc2026_audit"


def nfc(s: str) -> str:
    return unicodedata.normalize("NFC", s)


def normalize_country(name: str) -> str:
    s = nfc(name).strip().lower()
    s = s.replace("\u2019", "'").replace("`", "'")
    aliases = {
        "hong kong, china": "hong kong",
        "chinese taipei": "chinese taipei",
        "cote d'ivoire": "côte d'ivoire",
    }
    return aliases.get(s, s)


def ascii_fold(name: str) -> str:
    nfkd = unicodedata.normalize("NFKD", name)
    return "".join(c for c in nfkd if not unicodedata.combining(c))


def load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    ]
    for path in candidates:
        if Path(path).exists():
            return ImageFont.truetype(path, size=size)
    return ImageFont.load_default()


def format_duration(sec: float) -> str:
    sec_i = int(round(sec))
    h, rem = divmod(sec_i, 3600)
    m, s = divmod(rem, 60)
    if h > 0:
        return f"{h}:{m:02d}:{s:02d}"
    return f"{m}:{s:02d}"


def format_size(size_bytes: int) -> str:
    gb = size_bytes / (1000**3)
    if gb >= 1.0:
        return f"{gb:.2f} GB"
    mb = size_bytes / (1000**2)
    return f"{mb:.1f} MB"


def decode_fourcc(val: float) -> str:
    ival = int(val)
    chars = [chr((ival >> (8 * i)) & 0xFF) for i in range(4)]
    s = "".join(c if 32 <= ord(c) < 127 else "?" for c in chars)
    return s.strip() or "unknown"


# ---------------------------------------------------------------------------
# Parse official matches & scores from swedenScores.ts
# ---------------------------------------------------------------------------
def parse_sweden_scores(ts_path: Path) -> list[dict[str, Any]]:
    text = ts_path.read_text(encoding="utf-8")
    # Split blocks starting inside `swedenTeamScores: SwedenTeamScore[] = [`
    idx = text.find("export const swedenTeamScores")
    if idx < 0:
        raise RuntimeError(f"Could not find swedenTeamScores in {ts_path}")
    body = text[idx:]

    divisions: list[dict[str, Any]] = []
    # Match each division object block by its `id:` header and `matches: [...]`
    div_pattern = re.compile(
        r"id:\s*'([^']+)',\s*"
        r"division:\s*'([^']+)',\s*"
        r"pool:\s*'([^']+)',.*?"
        r"matches:\s*\[(.*?)\],\s*"
        r"aiStatus:",
        re.DOTALL,
    )
    match_obj_re = re.compile(r"\{([^{}]+)\}")
    field_re = re.compile(r"(\w+):\s*(?:'((?:\\'|[^'])*)'|\"((?:\\\"|[^\"])*)\"|(\d+))")

    for dm in div_pattern.finditer(body):
        div_id, div_label, pool, matches_block = dm.groups()
        fmt = "Foam" if div_id.startswith("foam-") else "Cloth"
        matches: list[dict[str, Any]] = []
        for mm in match_obj_re.finditer(matches_block):
            raw = mm.group(1)
            entry: dict[str, Any] = {
                "division_id": div_id,
                "division_label": div_label,
                "format": fmt,
                "pool": pool,
            }
            for fm in field_re.finditer(raw):
                k = fm.group(1)
                v_sq, v_dq, v_num = fm.group(2), fm.group(3), fm.group(4)
                if v_num is not None:
                    entry[k] = int(v_num)
                elif v_sq is not None:
                    entry[k] = v_sq.replace("\\'", "'")
                elif v_dq is not None:
                    entry[k] = v_dq.replace('\\"', '"')
            matches.append(entry)
        divisions.append(
            {
                "division_id": div_id,
                "division_label": div_label,
                "format": fmt,
                "pool": pool,
                "matches": matches,
            }
        )

    if len(divisions) != 5:
        raise RuntimeError(f"Expected 5 divisions in swedenScores.ts, got {len(divisions)}")
    return divisions


# ---------------------------------------------------------------------------
# Parse Sweden's 5 WC 2026 rosters from site.ts
# ---------------------------------------------------------------------------
def parse_sweden_rosters(site_ts: Path, bangkok_rosters_path: Path) -> dict[str, Any]:
    text = site_ts.read_text(encoding="utf-8")
    start = text.find("export const teams: Team[] = [")
    if start < 0:
        raise RuntimeError(f"Could not find teams export in {site_ts}")
    end = text.find("\nexport type DelegationStaffMember", start)
    if end < 0:
        end = text.find("\n];", start) + 3
    block = text[start:end]

    # Parse top-level team objects inside the array
    team_re = re.compile(
        r"\{\s*"
        r"format:\s*'([^']+)',\s*"
        r"division:\s*(?:'([^']+)'|\"([^\"]+)\"),\s*"
        r"coaches:\s*\[(.*?)\],\s*"
        r"players:\s*\[(.*?)\],\s*"
        r"\},?",
        re.DOTALL,
    )
    entry_re = re.compile(r"\{([^{}]+)\}")
    field_re = re.compile(r"(\w+):\s*(?:'((?:\\'|[^'])*)'|\"((?:\\\"|[^\"])*)\"|(\d+))")

    def parse_entries(sub: str) -> list[dict[str, Any]]:
        out = []
        for em in entry_re.finditer(sub):
            d: dict[str, Any] = {}
            for fm in field_re.finditer(em.group(1)):
                k = fm.group(1)
                if fm.group(4) is not None:
                    d[k] = int(fm.group(4))
                elif fm.group(2) is not None:
                    d[k] = fm.group(2).replace("\\'", "'")
                elif fm.group(3) is not None:
                    d[k] = fm.group(3).replace('\\"', '"')
            if d:
                out.append(d)
        return out

    def extract_surname(full_name: str) -> str:
        # Remove parenthetical nicknames like "Tim Åberg (Waffox)"
        cleaned = re.sub(r"\s*\([^)]*\)", "", full_name).strip()
        parts = cleaned.split()
        if len(parts) == 1:
            return parts[0]
        return parts[-1]

    divisions_out: dict[str, Any] = {}
    for tm in team_re.finditer(block):
        fmt = tm.group(1)
        div_raw = tm.group(2) or tm.group(3)
        div_slug = div_raw.lower().replace("'s", "")
        div_id = f"{fmt.lower()}-{div_slug}"
        coaches_raw = parse_entries(tm.group(4))
        players_raw = parse_entries(tm.group(5))

        players = []
        by_jersey: dict[str, str] = {}
        missing_jersey = []
        single_token_names = []
        for p in players_raw:
            full_name = nfc(p["name"])
            jersey = str(p["number"]) if "number" in p else ""
            if not jersey:
                missing_jersey.append(full_name)
            surname = extract_surname(full_name)
            if len(re.sub(r"\s*\([^)]*\)", "", full_name).strip().split()) == 1:
                single_token_names.append(full_name)
            role = p.get("role", "Player")
            rec = {
                "name": full_name,
                "surname": surname,
                "surname_ascii": ascii_fold(surname),
                "jersey": jersey,
                "role": role,
            }
            players.append(rec)
            if jersey:
                by_jersey[jersey] = surname

        # Sort by numeric jersey for readability
        players.sort(key=lambda r: int(r["jersey"]) if r["jersey"].isdigit() else 999)
        by_jersey_sorted = dict(
            sorted(by_jersey.items(), key=lambda kv: int(kv[0]) if kv[0].isdigit() else 999)
        )
        divisions_out[div_id] = {
            "division_label": f"{fmt} / {div_raw}",
            "format": fmt,
            "coaches": [
                {"name": nfc(c["name"]), "role": c.get("role", "Coach")} for c in coaches_raw
            ],
            "player_count": len(players),
            "missing_jersey": missing_jersey,
            "single_token_names": single_token_names,
            "players": players,
            "by_jersey": by_jersey_sorted,
        }

    if len(divisions_out) != 5:
        raise RuntimeError(f"Expected 5 rosters in site.ts, got {len(divisions_out)}: {list(divisions_out)}")

    # Cross-check foam-men against bangkok_rosters.json
    cross_check: dict[str, Any] = {}
    if bangkok_rosters_path.exists():
        b_data = json.loads(bangkok_rosters_path.read_text(encoding="utf-8"))
        b_swe = b_data.get("sweden_squad", {})
        s_swe = divisions_out["foam-men"]["by_jersey"]
        diffs = []
        only_in_bangkok = sorted(set(b_swe.keys()) - set(s_swe.keys()), key=int)
        only_in_site = sorted(set(s_swe.keys()) - set(b_swe.keys()), key=int)
        for j in sorted(set(b_swe.keys()) & set(s_swe.keys()), key=int):
            b_val = b_swe[j]
            s_val = s_swe[j]
            s_ascii = ascii_fold(s_val)
            if ascii_fold(b_val).lower() != s_ascii.lower():
                diffs.append(
                    {
                        "jersey": j,
                        "bangkok_rosters": b_val,
                        "site_ts_surname": s_val,
                        "site_ts_full": next(
                            p["name"] for p in divisions_out["foam-men"]["players"] if p["jersey"] == j
                        ),
                    }
                )
        cross_check = {
            "compared_against": str(bangkok_rosters_path),
            "bangkok_count": len(b_swe),
            "site_ts_count": len(s_swe),
            "only_in_bangkok_rosters": only_in_bangkok,
            "only_in_site_ts": only_in_site,
            "surname_differences": diffs,
        }

    return {
        "source": str(site_ts),
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "note": "Exact names preserved from Sweden-Dodgeball-WC2026 site.ts. Note: Cloth squads use first names/nicknames in site.ts.",
        "divisions": divisions_out,
        "foam_men_cross_check": cross_check,
    }


# ---------------------------------------------------------------------------
# Map video filename -> canonical (division_id, opponent, source, part_order)
# ---------------------------------------------------------------------------
def parse_video_filename(path: Path, source: str) -> dict[str, Any]:
    stem = nfc(path.stem)

    # Division mapping
    div_id: str | None = None
    opponent_raw: str | None = None
    part_order = 1
    part_label: str | None = None

    # Pattern A: own camera / dated filename:
    # "2026-12-07 Foam VM Men Sweden vs England 11:30 - 12:40"
    m_dated = re.match(
        r"^\d{4}-\d{2}-\d{2}\s+(Foam|Cloth)\s+VM\s+(Men|Women|Mixed)\s+Sweden\s+vs\s+(.+?)\s+\d{2}:\d{2}\s*-\s*\d{2}:\d{2}$",
        stem,
        re.IGNORECASE,
    )
    if m_dated:
        fmt, gender, opp = m_dated.groups()
        div_id = f"{fmt.lower()}-{gender.lower()}"
        opponent_raw = opp.strip()
        return {
            "division_id": div_id,
            "opponent_raw": opponent_raw,
            "part_order": 1,
            "part_label": None,
        }

    # Pattern B: "Japan vs Sweden - Cloth Mixed [Part 1]"
    m_dash = re.match(
        r"^(.+?)\s+vs\s+(.+?)\s+-\s+(Foam|Cloth)\s+(Men|Women|Mixed)\s*\[(.+?)\]$",
        stem,
        re.IGNORECASE,
    )
    if m_dash:
        t1, t2, fmt, gender, tag = m_dash.groups()
        div_id = f"{fmt.lower()}-{gender.lower()}"
        opponent_raw = t2.strip() if t1.strip().lower() == "sweden" else t1.strip()
        part_label = tag.strip()
        if "part 1" in tag.lower():
            part_order = 1
        elif "pt.2" in tag.lower() or "part 2" in tag.lower():
            part_order = 2
        elif "end" in tag.lower():
            part_order = 3
        return {
            "division_id": div_id,
            "opponent_raw": opponent_raw,
            "part_order": part_order,
            "part_label": part_label,
        }

    # Pattern C: "Argentina vs Sweden [Cloth Men]" or "Japan vs Sweden [Cloth Mixed - Pt.2]"
    m_brk = re.match(
        r"^(.+?)\s+vs\s+(.+?)\s*\[(Foam|Cloth)\s+(Men|Women|Mixed)(?:\s*-\s*(.+?))?\]$",
        stem,
        re.IGNORECASE,
    )
    if m_brk:
        t1, t2, fmt, gender, tag = m_brk.groups()
        div_id = f"{fmt.lower()}-{gender.lower()}"
        opponent_raw = t2.strip() if t1.strip().lower() == "sweden" else t1.strip()
        if tag:
            part_label = tag.strip()
            tl = tag.lower()
            if "pt.1" in tl or "part 1" in tl:
                part_order = 1
            elif "pt.2" in tl or "part 2" in tl:
                part_order = 2
            elif "end" in tl or "pt.3" in tl or "part 3" in tl:
                part_order = 3
        return {
            "division_id": div_id,
            "opponent_raw": opponent_raw,
            "part_order": part_order,
            "part_label": part_label,
        }

    raise ValueError(f"Unmatched video filename format ({source}): {path.name}")


# ---------------------------------------------------------------------------
# Fast OpenCV probing & static-camera heuristic
# ---------------------------------------------------------------------------
def read_frame_with_retry(cap: cv2.VideoCapture, target_idx: int, total_frames: int) -> tuple[np.ndarray | None, int]:
    offsets = [0]
    step = max(1, int(total_frames * 0.01))
    for k in (1, -1, 2, -2, 3, -3):
        offsets.append(k * step)

    for off in offsets:
        idx = max(0, min(total_frames - 1, target_idx + off))
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, frame = cap.read()
        if ok and frame is not None and frame.size > 0 and float(frame.mean()) > 4.0:
            return frame, idx
    return None, target_idx


def compare_top_band(img_a: np.ndarray, img_b: np.ndarray) -> dict[str, Any]:
    """Compare top 20% background/banner band between two frames to flag panning/cuts."""
    w_cmp = 640
    h_a = max(2, int(round(img_a.shape[0] * w_cmp / img_a.shape[1])))
    h_b = max(2, int(round(img_b.shape[0] * w_cmp / img_b.shape[1])))
    ra = cv2.resize(img_a, (w_cmp, h_a), interpolation=cv2.INTER_AREA)
    rb = cv2.resize(img_b, (w_cmp, h_b), interpolation=cv2.INTER_AREA)

    band_h = max(20, int(h_a * 0.22))
    ga = cv2.cvtColor(ra[:band_h], cv2.COLOR_BGR2GRAY)
    gb = cv2.cvtColor(rb[:band_h], cv2.COLOR_BGR2GRAY)

    # Mean absolute diff & Pearson normalized correlation
    mad = float(np.mean(np.abs(ga.astype(np.float32) - gb.astype(np.float32))))
    fa = ga.astype(np.float32).ravel()
    fb = gb.astype(np.float32).ravel()
    if fa.std() < 1e-3 or fb.std() < 1e-3:
        ncc = 0.0
    else:
        ncc = float(np.corrcoef(fa, fb)[0, 1])

    # ORB feature shift (in 640-wide coords and scaled to 1080p-wide = 1920 px)
    orb = cv2.ORB_create(nfeatures=600)
    kp1, des1 = orb.detectAndCompute(ga, None)
    kp2, des2 = orb.detectAndCompute(gb, None)

    n_matches = 0
    inliers = 0
    med_dx_1920 = None
    med_dy_1920 = None
    med_shift_1920 = None
    scale_1920 = 1920.0 / w_cmp

    if des1 is not None and des2 is not None and len(kp1) >= 8 and len(kp2) >= 8:
        bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
        matches = bf.match(des1, des2)
        matches = [m for m in matches if m.distance < 48]
        n_matches = len(matches)
        if n_matches >= 6:
            pts1 = np.float32([kp1[m.queryIdx].pt for m in matches])
            pts2 = np.float32([kp2[m.trainIdx].pt for m in matches])
            diffs = pts2 - pts1
            dx = float(np.median(diffs[:, 0]))
            dy = float(np.median(diffs[:, 1]))
            # Count inliers within 3 px of median translation
            dists = np.linalg.norm(diffs - np.array([dx, dy]), axis=1)
            inliers = int(np.sum(dists <= 3.0))
            med_dx_1920 = round(dx * scale_1920, 1)
            med_dy_1920 = round(dy * scale_1920, 1)
            med_shift_1920 = round(math.hypot(dx, dy) * scale_1920, 1)

    return {
        "ncc": round(ncc, 3),
        "mad": round(mad, 1),
        "orb_matches": n_matches,
        "orb_inliers": inliers,
        "dx_1920": med_dx_1920,
        "dy_1920": med_dy_1920,
        "shift_1920": med_shift_1920,
    }


def classify_stability(pair_20_75: dict[str, Any], pair_20_50: dict[str, Any], pair_50_75: dict[str, Any]) -> tuple[str, float | None, float]:
    pairs = [pair_20_75, pair_20_50, pair_50_75]
    shifts = [p["shift_1920"] for p in pairs if p["shift_1920"] is not None]
    max_shift = max(shifts) if shifts else None
    min_ncc = min(p["ncc"] for p in pairs)
    # Classify heuristically (still verified visually in Step 4!)
    if max_shift is not None and max_shift > 35.0:
        label = "SHIFT/PAN?"
    elif min_ncc < 0.72:
        label = "SCENE/PAN?"
    elif max_shift is not None and max_shift > 12.0:
        label = "SLIGHT SHIFT"
    elif min_ncc < 0.85:
        label = "LOW NCC?"
    else:
        label = "STATIC"
    return label, max_shift, round(min_ncc, 3)


def probe_video(path: Path) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"cv2.VideoCapture failed to open: {path}")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fourcc = decode_fourcc(cap.get(cv2.CAP_PROP_FOURCC))
    duration_sec = frame_count / fps if fps > 0 else 0.0
    size_bytes = path.stat().st_size

    frames: dict[str, np.ndarray] = {}
    actual_idxs: dict[str, int] = {}
    for pct, key in ((0.20, "f20"), (0.50, "f50"), (0.75, "f75")):
        target = int(frame_count * pct)
        frm, got = read_frame_with_retry(cap, target, frame_count)
        if frm is None:
            cap.release()
            raise RuntimeError(f"Failed to seek/read {key} frame in {path}")
        frames[key] = frm
        actual_idxs[key] = got

    cap.release()

    p20_75 = compare_top_band(frames["f20"], frames["f75"])
    p20_50 = compare_top_band(frames["f20"], frames["f50"])
    p50_75 = compare_top_band(frames["f50"], frames["f75"])
    stability_label, max_shift, min_ncc = classify_stability(p20_75, p20_50, p50_75)

    meta = {
        "path": str(path),
        "filename": nfc(path.name),
        "size_bytes": size_bytes,
        "size_human": format_size(size_bytes),
        "width": width,
        "height": height,
        "fps": round(fps, 3),
        "frame_count": frame_count,
        "duration_sec": round(duration_sec, 2),
        "duration_human": format_duration(duration_sec),
        "fourcc": fourcc,
        "sampled_frames": actual_idxs,
        "camera_heuristic": {
            "label": stability_label,
            "max_shift_px_1920": max_shift,
            "min_ncc_top_band": min_ncc,
            "pair_20_75": p20_75,
            "pair_20_50": p20_50,
            "pair_50_75": p50_75,
        },
    }
    return meta, frames


# ---------------------------------------------------------------------------
# Contact sheet rendering helpers (PIL for crisp Unicode text)
# ---------------------------------------------------------------------------
def bgr_to_pil_fit(img: np.ndarray, w: int, h: int) -> Image.Image:
    resized = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
    return Image.fromarray(rgb)


def render_pair_sheet(
    records: list[dict[str, Any]],
    frame_map: dict[str, dict[str, np.ndarray]],
    title: str,
    out_path: Path,
    cell_w: int = 640,
    cell_h: int = 360,
) -> None:
    font_title = load_font(22)
    font_row = load_font(16)
    font_tag = load_font(13)

    header_h = 46
    row_label_h = 30
    pad = 8
    cols_w = cell_w * 2 + pad * 3
    total_h = header_h + pad + len(records) * (row_label_h + cell_h + pad)

    canvas = Image.new("RGB", (cols_w, total_h), (18, 22, 28))
    draw = ImageDraw.Draw(canvas)
    draw.rectangle([0, 0, cols_w, header_h], fill=(12, 28, 52))
    draw.text((pad, 10), title, fill=(255, 220, 80), font=font_title)

    y = header_h + pad
    for rec in records:
        src_tag = "Live" if rec["source"] == "dodgeball_live" else "OwnCam"
        ct = f"Ct {rec['match']['court']}" if rec.get("match") else "Ct ?"
        part = f" [{rec['part_label']}]" if rec.get("part_label") else ""
        heur = rec["camera_heuristic"]
        shift_str = f"{heur['max_shift_px_1920']}px" if heur["max_shift_px_1920"] is not None else "n/a"
        label = (
            f"[{ct} | {src_tag}] {rec['match']['division_label']} vs {rec['match']['opponent']}{part}"
            f"  |  {rec['width']}x{rec['height']} @ {rec['fps']:.2f}fps  |  {rec['duration_human']}  |  {rec['size_human']}"
            f"  |  {heur['label']} (ncc={heur['min_ncc_top_band']}, sh={shift_str})"
        )
        bar_color = (60, 26, 26) if heur["label"] in ("SHIFT/PAN?", "SCENE/PAN?") else (28, 36, 48)
        draw.rectangle([pad, y, cols_w - pad, y + row_label_h], fill=bar_color)
        draw.text((pad + 8, y + 6), label, fill=(240, 244, 248), font=font_row)
        y += row_label_h

        imgs = frame_map[rec["path"]]
        for ci, (fkey, ftxt) in enumerate((("f20", "20%"), ("f75", "75%"))):
            x = pad + ci * (cell_w + pad)
            tile = bgr_to_pil_fit(imgs[fkey], cell_w, cell_h)
            canvas.paste(tile, (x, y))
            draw.rectangle([x + 6, y + 6, x + 56, y + 26], fill=(0, 0, 0))
            draw.text((x + 12, y + 8), ftxt, fill=(255, 220, 80), font=font_tag)
        y += cell_h + pad

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, format="JPEG", quality=86)


def render_courts_sheet(
    records: list[dict[str, Any]],
    frame_map: dict[str, dict[str, np.ndarray]],
    out_path: Path,
    cell_w: int = 960,
    cell_h: int = 540,
    cols: int = 3,
) -> None:
    # One representative 50% frame per distinct (source, court)
    by_key: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        by_key[(rec["source"], int(rec["match"]["court"]))].append(rec)

    keys = sorted(by_key.keys(), key=lambda k: (0 if k[0] == "dodgeball_live" else 1, k[1]))
    font_title = load_font(26)
    font_lbl = load_font(19)
    header_h = 54
    lbl_h = 36
    pad = 10
    rows = math.ceil(len(keys) / cols)
    total_w = cols * cell_w + (cols + 1) * pad
    total_h = header_h + pad + rows * (lbl_h + cell_h + pad)

    canvas = Image.new("RGB", (total_w, total_h), (18, 22, 28))
    draw = ImageDraw.Draw(canvas)
    draw.rectangle([0, 0, total_w, header_h], fill=(12, 28, 52))
    draw.text(
        (pad, 12),
        f"WC 2026 Bangkok — Representative 50% Frame per Distinct (Source, Court) [{len(keys)} total]",
        fill=(255, 220, 80),
        font=font_title,
    )

    for idx, key in enumerate(keys):
        src, ct = key
        grp = by_key[key]
        rep = grp[0]
        # Prefer a non-part-3 / longer clip for representation
        grp_sorted = sorted(grp, key=lambda r: (0 if r["pipeline_status"] == "done_v2.3" else 1, -r["duration_sec"]))
        rep = grp_sorted[0]
        fmts = sorted({r["match"]["format"] for r in grp})
        src_lbl = "Live" if src == "dodgeball_live" else "OwnCam"
        r_i, c_i = divmod(idx, cols)
        x = pad + c_i * (cell_w + pad)
        y = header_h + pad + r_i * (lbl_h + cell_h + pad)
        draw.rectangle([x, y, x + cell_w, y + lbl_h], fill=(28, 38, 54))
        header_txt = (
            f"{src_lbl} Ct {ct} ({'/'.join(fmts)})  |  {len(grp)} file(s)"
            f"  |  {rep['match']['division_label']} vs {rep['match']['opponent']} ({rep['width']}x{rep['height']}@{rep['fps']:.0f})"
        )
        draw.text((x + 8, y + 7), header_txt, fill=(242, 246, 250), font=font_lbl)
        tile = bgr_to_pil_fit(frame_map[rep["path"]]["f50"], cell_w, cell_h)
        canvas.paste(tile, (x, y + lbl_h))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, format="JPEG", quality=88)


def render_same_court_sheet(
    records: list[dict[str, Any]],
    frame_map: dict[str, dict[str, np.ndarray]],
    out_path: Path,
    cell_w: int = 600,
    cell_h: int = 338,
) -> None:
    by_court: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        if rec["source"] == "dodgeball_live":
            by_court[int(rec["match"]["court"])].append(rec)

    multi_courts = sorted([ct for ct, grp in by_court.items() if len(grp) >= 2])
    if not multi_courts:
        return
    max_cols = max(len(by_court[ct]) for ct in multi_courts)
    font_title = load_font(24)
    font_hdr = load_font(18)
    font_sub = load_font(14)

    header_h = 50
    row_hdr_h = 30
    sub_h = 24
    pad = 8
    total_w = max_cols * cell_w + (max_cols + 1) * pad
    total_h = header_h + pad + len(multi_courts) * (row_hdr_h + sub_h + cell_h + pad)

    canvas = Image.new("RGB", (total_w, total_h), (18, 22, 28))
    draw = ImageDraw.Draw(canvas)
    draw.rectangle([0, 0, total_w, header_h], fill=(12, 28, 52))
    draw.text(
        (pad, 11),
        "Cross-Match / Cross-Day Camera Framing Reuse Check (Dodgeball Live Courts with >= 2 Files, 50% frame)",
        fill=(255, 220, 80),
        font=font_title,
    )

    y = header_h + pad
    for ct in multi_courts:
        grp = sorted(by_court[ct], key=lambda r: (r["match"]["date"], r["match"]["timeBkk"], r["part_order"]))
        # Compare all frames in group against grp[0]
        base_f = frame_map[grp[0]["path"]]["f50"]
        draw.rectangle([pad, y, total_w - pad, y + row_hdr_h], fill=(32, 46, 68))
        fmts = "/".join(sorted({r["match"]["format"] for r in grp}))
        draw.text((pad + 8, y + 5), f"Dodgeball Live — Court {ct} ({fmts}) — {len(grp)} files", fill=(255, 220, 80), font=font_hdr)
        y += row_hdr_h

        for ci, rec in enumerate(grp):
            x = pad + ci * (cell_w + pad)
            if ci == 0:
                cmp_txt = "REF"
            else:
                cmp_d = compare_top_band(base_f, frame_map[rec["path"]]["f50"])
                sh = f"{cmp_d['shift_1920']}px" if cmp_d["shift_1920"] is not None else "n/a"
                cmp_txt = f"ncc={cmp_d['ncc']}, sh={sh}"
            part = f" [{rec['part_label']}]" if rec.get("part_label") else ""
            sub = f"{rec['match']['date']} {rec['match']['timeBkk']} | {rec['match']['division_label']} vs {rec['match']['opponent']}{part} | {cmp_txt}"
            draw.rectangle([x, y, x + cell_w, y + sub_h], fill=(24, 30, 38))
            draw.text((x + 6, y + 4), sub, fill=(230, 236, 242), font=font_sub)
            tile = bgr_to_pil_fit(frame_map[rec["path"]]["f50"], cell_w, cell_h)
            canvas.paste(tile, (x, y + sub_h))

        y += sub_h + cell_h + pad

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, format="JPEG", quality=86)


# ---------------------------------------------------------------------------
# Markdown report generator
# ---------------------------------------------------------------------------
def build_markdown(audit: dict[str, Any], rosters: dict[str, Any]) -> str:
    lines: list[str] = []
    s = audit["summary"]
    lines.append("# Sweden WC 2026 Bangkok — Phase 0 Video, Court & Roster Audit")
    lines.append("")
    lines.append(f"- **Generated:** `{audit['generated_at']}`")
    lines.append(f"- **Files probed:** `{s['total_files']}/{s['total_files']}` (`{s['failed_files']}` errors), total size `{s['total_size_human']}`")
    lines.append(f"- **Unique Sweden matches on disk:** **`{s['unique_matches_on_disk']}`** (`{s['foam_matches']}` Foam + `{s['cloth_matches']}` Cloth) out of `{s['total_official_sweden_matches']}` total played (`{s['missing_matches']}` not on disk)")
    lines.append(f"- **Unique `(source, court)` clusters:** `{len(audit['court_clusters'])}` (`{s['live_courts_count']}` Dodgeball Live courts + `{s['owncam_courts_count']}` Own Camera courts)")
    lines.append(f"- **Already processed (v2.3):** `foam-men / England` (`2026-12-07`, Live Ct 2)")
    lines.append("")

    # Contact sheets
    lines.append("## Visual QA Contact Sheets")
    lines.append("")
    for name, rel in (
        ("All distinct `(source, court)` views (50% frame)", "debug/wc2026_audit/contact_courts.jpg"),
        ("Cross-match / cross-day framing reuse check", "debug/wc2026_audit/contact_same_court_check.jpg"),
        ("All Foam files (20% vs 75%)", "debug/wc2026_audit/contact_foam.jpg"),
        ("All Cloth files (20% vs 75%)", "debug/wc2026_audit/contact_cloth.jpg"),
    ):
        lines.append(f"- [{name}]({rel})")
    lines.append("")

    # Media distribution
    lines.append("## Media Specs Distribution")
    lines.append("")
    lines.append("| Resolution | FPS | FourCC | File Count |")
    lines.append("| :--- | :---: | :---: | :---: |")
    for row in audit["media_distribution"]:
        lines.append(f"| `{row['resolution']}` | `{row['fps']}` | `{row['fourcc']}` | {row['count']} |")
    lines.append("")

    # By division
    lines.append("## Coverage by Division")
    lines.append("")
    lines.append("| Division | Played | On Disk | Missing | Video Files | Roster Size |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: |")
    for d in audit["division_summary"]:
        r_info = rosters["divisions"].get(d["division_id"], {})
        lines.append(
            f"| {d['division_label']} | {d['played']} | **{d['on_disk']}** | {d['missing']} | {d['files']} | {r_info.get('player_count', '?')} |"
        )
    lines.append("")

    # Court clustering
    lines.append("## Court Clusters (`(source, court)`)")
    lines.append("")
    lines.append("| Source | Court | Format(s) | Files | Unique Matches | Days | Heuristic Notes |")
    lines.append("| :--- | :---: | :--- | :---: | :---: | :--- | :--- |")
    for c in audit["court_clusters"]:
        src_lbl = "Dodgeball Live" if c["source"] == "dodgeball_live" else "Own Camera"
        lines.append(
            f"| {src_lbl} | Ct {c['court']} | {', '.join(c['formats'])} | {c['file_count']} | {c['match_count']} | {', '.join(c['dates'])} | {', '.join(c['stability_labels'])} |"
        )
    lines.append("")

    # Full file table
    lines.append("## Complete Video File Inventory (24 Files)")
    lines.append("")
    lines.append("| # | Source | Ct | Division | Opponent | Part | Date & Time | Score | WxH @ FPS | Codec | Dur | Size | Heuristic (top band) |")
    lines.append("| :---: | :--- | :---: | :--- | :--- | :---: | :--- | :---: | :--- | :---: | :---: | :---: | :--- |")
    for i, f in enumerate(audit["files"], 1):
        m = f["match"]
        src_lbl = "Live" if f["source"] == "dodgeball_live" else "OwnCam"
        part = f.get("part_label") or "—"
        h = f["camera_heuristic"]
        sh = f"{h['max_shift_px_1920']} px" if h["max_shift_px_1920"] is not None else "n/a"
        status_mark = " *(v2.3 done)*" if f["pipeline_status"] == "done_v2.3" else ""
        lines.append(
            f"| {i} | {src_lbl} | {m['court']} | {m['division_label']} | {m['opponent']}{status_mark} | {part} | {m['date']} {m['timeBkk']} | {m['result']} {m.get('score','')} | `{f['width']}x{f['height']}` @ `{f['fps']}` | `{f['fourcc']}` | {f['duration_human']} | {f['size_human']} | `{h['label']}` (ncc {h['min_ncc_top_band']}, sh {sh}) |"
        )
    lines.append("")

    # Duplicate / Split files
    lines.append("## Duplicate & Split Recordings")
    lines.append("")
    lines.append("- **Duplicate (2 sources for same match):** `foam-men / Australia` (`2026-12-09 11:30`, Ct 7) — both `Dodgeball Live` and `OwnCam` (large file).")
    lines.append("- **Split (3 files for same match):** `cloth-mixed / Japan` (`2026-12-08 18:30`, Ct 8) — `Part 1`, `Pt.2`, `End`.")
    lines.append("")

    # Missing matches
    lines.append(f"## Missing Sweden WC Matches (Not on Disk — {len(audit['missing_matches'])})")
    lines.append("")
    lines.append("| Division | Opponent | Date & Time | Court | Stage | Score |")
    lines.append("| :--- | :--- | :--- | :---: | :--- | :---: |")
    for m in audit["missing_matches"]:
        lines.append(
            f"| {m['division_label']} | {m['opponent']} | {m['date']} {m['timeBkk']} | Ct {m['court']} | {m.get('stage', 'Pool')} | {m['result']} {m.get('score','')} |"
        )
    lines.append("")

    # Roster summary
    lines.append("## Team Sweden Roster Check (`wc2026_sweden_rosters.json`)")
    lines.append("")
    lines.append("| Division | Players | Missing Jerseys | Coaches | Naming Notes |")
    lines.append("| :--- | :---: | :---: | :---: | :--- |")
    for div_id in ("foam-men", "foam-women", "foam-mixed", "cloth-men", "cloth-mixed"):
        r = rosters["divisions"][div_id]
        notes = []
        if r["single_token_names"]:
            notes.append(f"{len(r['single_token_names'])} single-name/nickname entries in `site.ts`")
        if r["missing_jersey"]:
            notes.append("missing jerseys")
        lines.append(
            f"| {r['division_label']} | {r['player_count']} | {len(r['missing_jersey'])} | {len(r['coaches'])} | {'; '.join(notes) if notes else 'Full names + jerseys'} |"
        )
    xc = rosters.get("foam_men_cross_check", {})
    if xc:
        lines.append("")
        lines.append(
            f"- **`foam-men` cross-check vs `bangkok_rosters.json`:** `{xc['site_ts_count']}` vs `{xc['bangkok_count']}` players; "
            f"only in `bangkok_rosters`: `{xc['only_in_bangkok_rosters']}`; only in `site.ts`: `{xc['only_in_site_ts']}`; "
            f"surname differences: `{xc['surname_differences']}`."
        )
    lines.append("")
    lines.append("## Visual Inspection Findings")
    lines.append("")
    lines.append("*(Pending Step 4 visual review of contact sheets.)*")
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    print("=== Phase 0: Sweden WC 2026 Archive, Camera-Angle & Roster Audit ===")

    # 1. Parse official matches & rosters
    divisions = parse_sweden_scores(SCORES_TS)
    match_lookup: dict[tuple[str, str], dict[str, Any]] = {}
    all_official_matches: list[dict[str, Any]] = []
    for d in divisions:
        for m in d["matches"]:
            key = (m["division_id"], normalize_country(m["opponent"]))
            if key in match_lookup:
                # Track duplicate opponent (e.g. foam-women vs Australia Pool + R16)
                match_lookup.setdefault((key[0], key[1] + "#dup"), m)
            else:
                match_lookup[key] = m
            all_official_matches.append(m)
    print(f"Parsed {len(divisions)} divisions and {len(all_official_matches)} official Sweden WC matches.")

    rosters = parse_sweden_rosters(SITE_TS, BANGKOK_ROSTERS_JSON)
    OUT_ROSTERS_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_ROSTERS_JSON.write_text(json.dumps(rosters, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {OUT_ROSTERS_JSON} ({len(rosters['divisions'])} squads).")

    # 2. Discover all 24 Sweden MP4 files
    live_files = sorted(LIVE_SWEDEN_DIR.glob("*.mp4"))
    own_files = sorted(WC_ROOT.glob("*.mp4"))
    discovered: list[tuple[Path, str]] = [(p, "dodgeball_live") for p in live_files] + [
        (p, "own_camera") for p in own_files
    ]
    print(f"Discovered {len(live_files)} Dodgeball Live + {len(own_files)} own-camera = {len(discovered)} files.")

    # 3. Map & probe each video
    records: list[dict[str, Any]] = []
    frame_map: dict[str, dict[str, np.ndarray]] = {}
    failed: list[dict[str, str]] = []
    covered_match_keys: set[tuple[str, str, str, str]] = set()

    for idx, (path, source) in enumerate(discovered, 1):
        parsed = parse_video_filename(path, source)
        opp_norm = normalize_country(parsed["opponent_raw"])
        mkey = (parsed["division_id"], opp_norm)
        match_obj = match_lookup.get(mkey)
        if match_obj is None:
            raise RuntimeError(f"No official match found for {path.name} -> {mkey}")

        print(f"[{idx:02d}/{len(discovered)}] Probing {source}: {path.name} ...", flush=True)
        try:
            meta, frames = probe_video(path)
        except Exception as exc:
            failed.append({"path": str(path), "error": str(exc)})
            print(f"  ERROR: {exc}", flush=True)
            continue

        pipeline_status = (
            "done_v2.3"
            if (parsed["division_id"] == "foam-men" and opp_norm == "england")
            else "pending"
        )
        rec = {
            **meta,
            "source": source,
            "division_id": parsed["division_id"],
            "part_order": parsed["part_order"],
            "part_label": parsed["part_label"],
            "pipeline_status": pipeline_status,
            "match": match_obj,
        }
        records.append(rec)
        frame_map[str(path)] = frames
        covered_match_keys.add(
            (match_obj["division_id"], match_obj["opponent"], match_obj["date"], match_obj["timeBkk"])
        )

    # Sort records nicely by format, court, date, time, part_order
    records.sort(
        key=lambda r: (
            0 if r["match"]["format"] == "Foam" else 1,
            0 if r["source"] == "dodgeball_live" else 1,
            int(r["match"]["court"]),
            r["match"]["date"],
            r["match"]["timeBkk"],
            r["part_order"],
        )
    )

    # 4. Identify missing matches & group summaries
    missing_matches = [
        m
        for m in all_official_matches
        if (m["division_id"], m["opponent"], m["date"], m["timeBkk"]) not in covered_match_keys
    ]

    unique_on_disk = sorted(covered_match_keys)
    foam_matches = sum(1 for k in unique_on_disk if k[0].startswith("foam-"))
    cloth_matches = sum(1 for k in unique_on_disk if k[0].startswith("cloth-"))

    # Division summary
    div_summary = []
    for d in divisions:
        did = d["division_id"]
        played = len(d["matches"])
        on_disk = sum(1 for k in unique_on_disk if k[0] == did)
        files_n = sum(1 for r in records if r["division_id"] == did)
        div_summary.append(
            {
                "division_id": did,
                "division_label": d["division_label"],
                "played": played,
                "on_disk": on_disk,
                "missing": played - on_disk,
                "files": files_n,
            }
        )

    # Court clusters
    clusters_raw: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
    for r in records:
        clusters_raw[(r["source"], int(r["match"]["court"]))].append(r)

    court_clusters = []
    for (src, ct), grp in sorted(clusters_raw.items(), key=lambda kv: (0 if kv[0][0] == "dodgeball_live" else 1, kv[0][1])):
        uniq_m = {(r["division_id"], r["match"]["opponent"], r["match"]["date"]) for r in grp}
        court_clusters.append(
            {
                "source": src,
                "court": ct,
                "formats": sorted({r["match"]["format"] for r in grp}),
                "file_count": len(grp),
                "match_count": len(uniq_m),
                "dates": sorted({r["match"]["date"] for r in grp}),
                "stability_labels": sorted({r["camera_heuristic"]["label"] for r in grp}),
                "files": [r["filename"] for r in grp],
            }
        )

    # Media distribution
    media_ctr = Counter((f"{r['width']}x{r['height']}", r["fps"], r["fourcc"]) for r in records)
    media_dist = [
        {"resolution": k[0], "fps": k[1], "fourcc": k[2], "count": v}
        for k, v in sorted(media_ctr.items(), key=lambda kv: (-kv[1], kv[0]))
    ]

    total_bytes = sum(r["size_bytes"] for r in records)

    # 5. Generate contact sheets
    OUT_DEBUG_DIR.mkdir(parents=True, exist_ok=True)
    foam_recs = [r for r in records if r["match"]["format"] == "Foam"]
    cloth_recs = [r for r in records if r["match"]["format"] == "Cloth"]

    render_pair_sheet(
        foam_recs,
        frame_map,
        f"WC 2026 Sweden — Foam Video Files ({len(foam_recs)} files / {foam_matches} unique matches) [20% vs 75%]",
        OUT_DEBUG_DIR / "contact_foam.jpg",
    )
    render_pair_sheet(
        cloth_recs,
        frame_map,
        f"WC 2026 Sweden — Cloth Video Files ({len(cloth_recs)} files / {cloth_matches} unique matches) [20% vs 75%]",
        OUT_DEBUG_DIR / "contact_cloth.jpg",
    )
    render_courts_sheet(records, frame_map, OUT_DEBUG_DIR / "contact_courts.jpg")
    render_same_court_sheet(records, frame_map, OUT_DEBUG_DIR / "contact_same_court_check.jpg")

    audit = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "summary": {
            "total_files": len(discovered),
            "probed_files": len(records),
            "failed_files": len(failed),
            "total_size_bytes": total_bytes,
            "total_size_human": format_size(total_bytes),
            "total_official_sweden_matches": len(all_official_matches),
            "unique_matches_on_disk": len(unique_on_disk),
            "foam_matches": foam_matches,
            "cloth_matches": cloth_matches,
            "missing_matches": len(missing_matches),
            "live_courts_count": sum(1 for c in court_clusters if c["source"] == "dodgeball_live"),
            "owncam_courts_count": sum(1 for c in court_clusters if c["source"] == "own_camera"),
        },
        "failed": failed,
        "media_distribution": media_dist,
        "division_summary": div_summary,
        "court_clusters": court_clusters,
        "files": records,
        "missing_matches": missing_matches,
        "contact_sheets": [
            str(OUT_DEBUG_DIR / "contact_courts.jpg"),
            str(OUT_DEBUG_DIR / "contact_same_court_check.jpg"),
            str(OUT_DEBUG_DIR / "contact_foam.jpg"),
            str(OUT_DEBUG_DIR / "contact_cloth.jpg"),
        ],
    }

    OUT_AUDIT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_AUDIT_JSON.write_text(json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8")
    OUT_AUDIT_MD.write_text(build_markdown(audit, rosters), encoding="utf-8")

    print("\n=== DONE ===")
    print(json.dumps(audit["summary"], indent=2))
    print(f"Wrote: {OUT_AUDIT_JSON}")
    print(f"Wrote: {OUT_AUDIT_MD}")
    print(f"Wrote: {OUT_ROSTERS_JSON}")
    for cs in audit["contact_sheets"]:
        p = Path(cs)
        print(f"Sheet: {p} ({format_size(p.stat().st_size) if p.exists() else 'MISSING'})")


if __name__ == "__main__":
    main()
