#!/usr/bin/env python3
"""Local Ollama VLM jersey-ID fallback for unresolved Sweden near-court slots.

Runs after Stage 1b RapidOCR across Tier A Foam/Cloth matches. For any set where
`near_team == "Sweden"` and one or more slots N1..N6 still lack a jersey/name,
extracts up to 4 clean non-overlapping upper-torso crops per unresolved slot and
asks local `qwen3-vl:8b` to match strictly against the remaining unassigned
`(jersey, surname)` players on that squad.

Uses conservative bijective Hungarian acceptance (requires vote >= 1.3: either
>= 2 agreeing medium/high crops, or 1 high-confidence crop matching BOTH jersey
and surname) and always unloads Ollama VRAM via keep_alive=0 + `ollama stop`.
"""
from __future__ import annotations

import argparse
import base64
import json
import re
import subprocess
import time
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from event_analyzer import analyze_events
from paths import resolve_manifest_entry
from run_wc2026_match import aggregate_match_dir

V2_DIR = Path(__file__).resolve().parent
ROSTERS_WC2026 = V2_DIR / "configs" / "wc2026_sweden_rosters.json"
OLLAMA_CHAT_URL = "http://127.0.0.1:11434/api/chat"


def _norm_ascii(s: str) -> str:
    rep = {"ö": "o", "ä": "a", "å": "a", "ø": "o", "é": "e", "Ö": "O", "Ä": "A", "Å": "A"}
    return "".join(rep.get(ch, ch) for ch in s).upper().strip()


def _box_iou(a: List[float], b: List[float]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    ua = max(1.0, (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)
    return inter / ua


def _is_unresolved_slot(pinfo: dict) -> bool:
    j = str(pinfo.get("jersey", "")).strip()
    nm = str(pinfo.get("name", "")).strip().upper()
    return (not j) or nm.startswith(("SWE-", "ENG-", "HKG-", "IND-", "ITA-", "JPN-", "PUR-"))


def unload_ollama(model: str) -> None:
    try:
        req = urllib.request.Request(
            OLLAMA_CHAT_URL,
            data=json.dumps({"model": model, "keep_alive": 0, "messages": []}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=20) as resp:
            resp.read()
    except Exception:
        pass
    try:
        subprocess.run(["ollama", "stop", model], check=False, timeout=20, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except Exception:
        pass


def query_vlm_jersey(
    crop_bgr: np.ndarray,
    candidates: List[Tuple[str, str]],
    model: str,
    keep_alive: str | int = "5m",
) -> Tuple[str, str, str]:
    ok, buf = cv2.imencode(".jpg", crop_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    if not ok:
        return "", "", "unknown"
    b64 = base64.b64encode(buf.tobytes()).decode("ascii")
    cand_lines = ", ".join(f"#{j} {sname}" for j, sname in candidates)
    prompt = (
        "This image shows 1 or 2 cropped back-of-jersey views (side by side if 2) of the SAME Team Sweden dodgeball player (yellow jersey). "
        f"The ONLY possible players this can be are: {cand_lines}. "
        "Read any visible jersey number and/or surname on the shirt. "
        "If unreadable or uncertain, return jersey='', surname='', confidence='unknown'. "
        "Otherwise return jersey (digits only, or '' if hidden), surname (exact match from the list, or '' if hidden), "
        "and confidence ('high', 'medium', 'low', or 'unknown')."
    )
    payload = {
        "model": model,
        "stream": False,
        "keep_alive": keep_alive,
        "format": {
            "type": "object",
            "properties": {
                "jersey": {"type": "string"},
                "surname": {"type": "string"},
                "confidence": {"type": "string"},
            },
            "required": ["jersey", "surname", "confidence"],
        },
        "options": {"num_ctx": 2048, "temperature": 0.0, "num_predict": 128},
        "messages": [{"role": "user", "content": prompt, "images": [b64]}],
    }
    req = urllib.request.Request(
        OLLAMA_CHAT_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        out = json.loads(resp.read().decode("utf-8"))
    parsed = json.loads(out.get("message", {}).get("content", "{}"))
    j_raw = str(parsed.get("jersey", "")).strip()
    m_j = re.search(r"\d{1,2}", j_raw)
    j_clean = str(int(m_j.group(0))) if m_j else ""
    s_clean = str(parsed.get("surname", "")).strip()
    conf = str(parsed.get("confidence", "unknown")).strip().lower()
    return j_clean, s_clean, conf


def select_clean_frames(
    pdata: dict,
    slot_pid: str,
    max_crops: int = 4,
    min_spacing_sec: float = 3.0,
) -> List[Tuple[int, List[float]]]:
    all_pids = list(pdata.get("players", {}).keys())
    hist = pdata["players"][slot_pid].get("history", [])
    scored: List[Tuple[float, float, int, List[float]]] = []
    for k, h in enumerate(hist):
        if not h.get("seen") or h.get("status") != "in" or not h.get("bbox"):
            continue
        bb = h["bbox"]
        bw, bh = bb[2] - bb[0], bb[3] - bb[1]
        if bh < 80 or bw < 26:
            continue
        max_ov = 0.0
        for opid in all_pids:
            if opid == slot_pid:
                continue
            oh_list = pdata["players"][opid].get("history", [])
            if k >= len(oh_list):
                continue
            oh = oh_list[k]
            if not oh.get("seen") or oh.get("status") != "in" or not oh.get("bbox"):
                continue
            ov = _box_iou(bb, oh["bbox"])
            if ov > max_ov:
                max_ov = ov
        if max_ov >= 0.15:
            continue
        # Score taller, wider, cleanly isolated crops highest
        score = float(bh) * (1.0 - max_ov)
        scored.append((score, float(h["t"]), int(h["f"]), bb))

    scored.sort(key=lambda x: x[0], reverse=True)
    picked: List[Tuple[float, int, List[float]]] = []
    for _sc, ts, fi, bb in scored:
        if all(abs(ts - pts) >= min_spacing_sec for pts, _, _ in picked):
            picked.append((ts, fi, bb))
            if len(picked) >= max_crops:
                break
    return [(fi, bb) for _ts, fi, bb in picked]


def extract_torso_crop(frame: np.ndarray, bb: List[float]) -> Optional[np.ndarray]:
    H, W = frame.shape[:2]
    bx1, by1, bx2, by2 = bb
    bw, bh = bx2 - bx1, by2 - by1
    cx1 = max(0, int(round(bx1 + 0.05 * bw)))
    cx2 = min(W, int(round(bx2 - 0.05 * bw)))
    cy1 = max(0, int(round(by1 + 0.10 * bh)))
    cy2 = min(H, int(round(by1 + 0.62 * bh)))
    if cx2 - cx1 < 16 or cy2 - cy1 < 18:
        return None
    crop = frame[cy1:cy2, cx1:cx2]
    scale = max(2.0, 180.0 / max(1.0, float(crop.shape[0])))
    if scale > 1.01:
        crop = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    return crop


def run_fallback(
    manifest_path: Path,
    model: str,
    match_filter: str = "",
    sets_filter: Optional[set[int]] = None,
) -> dict:
    manifest = json.loads(manifest_path.read_text())
    swe_rosters = json.loads(ROSTERS_WC2026.read_text())

    stats = {"sets_checked": 0, "slots_unresolved": 0, "slots_resolved": 0, "vlm_calls": 0, "vlm_errors": 0, "matches_updated": []}

    # Collect pending work first so we keep Ollama loaded cleanly across one batch pass
    work_items = []
    for raw_m in manifest:
        m = resolve_manifest_entry(raw_m)
        if m.get("status") == "done_v2.3":
            continue
        if match_filter and m["match_id"] != match_filter:
            continue
        div_id = m["division"]
        squad = swe_rosters.get("divisions", {}).get(div_id, {}).get("by_jersey", {})
        if not squad:
            continue
        out_dir = Path(m["outputs_dir"])
        sets_cfg = json.loads(Path(m["sets_json"]).read_text())
        for s in sets_cfg:
            sn = int(s["set_num"])
            if sets_filter and sn not in sets_filter:
                continue
            if s.get("near_team") != "Sweden":
                continue
            players_p = out_dir / f"set{sn:02d}_players.json"
            if not players_p.exists():
                continue
            pdata = json.loads(players_p.read_text())
            near_pids = sorted(pid for pid in pdata.get("players", {}) if pid.startswith("N"))
            assigned_j = {
                str(int(str(pdata["players"][pid]["jersey"]).strip()))
                for pid in near_pids
                if str(pdata["players"][pid].get("jersey", "")).strip().isdigit()
            }
            unresolved = [pid for pid in near_pids if _is_unresolved_slot(pdata["players"][pid])]
            if not unresolved:
                continue
            candidates = sorted(
                (
                    (str(int(j)) if str(j).isdigit() else str(j), str(nm))
                    for j, nm in squad.items()
                    if (str(int(j)) if str(j).isdigit() else str(j)) not in assigned_j
                ),
                key=lambda x: int(x[0]) if x[0].isdigit() else 999,
            )
            if not candidates:
                continue
            stats["sets_checked"] += 1
            stats["slots_unresolved"] += len(unresolved)
            work_items.append((m, s, sets_cfg, out_dir, players_p, pdata, unresolved, candidates))

    if not work_items:
        print("vlm_jersey_fallback: no unresolved Sweden near-court slots found.")
        return stats

    print(f"vlm_jersey_fallback: {len(work_items)} sets ({stats['slots_unresolved']} unresolved slots) queued for {model}", flush=True)
    modified_matches: Dict[str, Tuple[dict, List[dict], Path]] = {}
    t0 = time.time()

    try:
        total_slots = sum(len(w[6]) for w in work_items)
        done_slots = 0
        for m, s, sets_cfg, out_dir, players_p, pdata, unresolved, candidates in work_items:
            sn = int(s["set_num"])
            div_id = m["division"]
            cand_j_to_idx = {j: idx for idx, (j, _nm) in enumerate(candidates)}
            cand_s_to_idx = {_norm_ascii(nm): idx for idx, (_j, nm) in enumerate(candidates)}
            # Foam alias for #94 Albin Browall Lindskog
            if div_id.startswith("foam-") and "94" in cand_j_to_idx:
                cand_s_to_idx["BROWALL"] = cand_j_to_idx["94"]
                cand_s_to_idx["LINDSKOG"] = cand_j_to_idx["94"]

            cap = cv2.VideoCapture(str(m["video_path"]))
            votes = np.zeros((len(unresolved), len(candidates)), dtype=np.float64)
            crop_logs: Dict[str, List[str]] = {pid: [] for pid in unresolved}

            for ui, pid in enumerate(unresolved):
                done_slots += 1
                picks = select_clean_frames(pdata, pid, max_crops=4, min_spacing_sec=3.0)
                crops_info: List[Tuple[int, np.ndarray]] = []
                for fi, bb in picks:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
                    ok, frm = cap.read()
                    if not ok or frm is None:
                        continue
                    crop = extract_torso_crop(frm, bb)
                    if crop is not None:
                        crops_info.append((fi, crop))

                # Pack up to 4 crops into up to 2 independent side-by-side strips ([0|1], [2|3])
                strips: List[Tuple[str, np.ndarray]] = []
                for g0 in range(0, len(crops_info), 2):
                    grp = crops_info[g0 : g0 + 2]
                    if len(grp) == 1:
                        strips.append((f"f{grp[0][0]}", grp[0][1]))
                    else:
                        (f_a, c_a), (f_b, c_b) = grp
                        h_max = max(c_a.shape[0], c_b.shape[0])
                        def _pad_h(im: np.ndarray, th: int) -> np.ndarray:
                            if im.shape[0] == th:
                                return im
                            out = np.zeros((th, im.shape[1], 3), dtype=np.uint8)
                            out[: im.shape[0], : im.shape[1]] = im
                            return out
                        div = np.full((h_max, 4, 3), (220, 220, 220), dtype=np.uint8)
                        strips.append((f"f{f_a}+f{f_b}", np.concatenate([_pad_h(c_a, h_max), div, _pad_h(c_b, h_max)], axis=1)))

                for si, (lbl_f, strip_img) in enumerate(strips):
                    is_very_last = (done_slots == total_slots and si == len(strips) - 1)
                    stats["vlm_calls"] += 1
                    try:
                        jc, sc, conf = query_vlm_jersey(strip_img, candidates, model=model, keep_alive=(0 if is_very_last else "5m"))
                    except Exception as exc:
                        stats["vlm_errors"] += 1
                        crop_logs[pid].append(f"{lbl_f}:ERR({exc})")
                        continue
                    j_idx = cand_j_to_idx.get(jc) if jc else None
                    s_norm = _norm_ascii(sc)
                    s_idx = None
                    if s_norm:
                        if s_norm in cand_s_to_idx:
                            s_idx = cand_s_to_idx[s_norm]
                        else:
                            for key_s, idx_s in cand_s_to_idx.items():
                                if len(key_s) >= 4 and (key_s in s_norm or s_norm in key_s):
                                    s_idx = idx_s
                                    break
                    crop_logs[pid].append(f"{lbl_f}:#{jc}/{sc}({conf})")
                    if conf == "high":
                        if j_idx is not None and s_idx is not None and j_idx == s_idx:
                            votes[ui, j_idx] += 1.3
                        elif j_idx is not None:
                            votes[ui, j_idx] += 1.0
                        elif s_idx is not None:
                            votes[ui, s_idx] += 1.0
                    elif conf == "medium":
                        if j_idx is not None and (s_idx is None or s_idx == j_idx):
                            votes[ui, j_idx] += 0.65
                        elif s_idx is not None and j_idx is None:
                            votes[ui, s_idx] += 0.65
            cap.release()

            r_ind, c_ind = linear_sum_assignment(-votes)
            accepted: List[Tuple[str, str, str, float]] = []
            for ri, ci in zip(r_ind, c_ind):
                sc_val = float(votes[ri, ci])
                if sc_val >= 1.3:
                    pid = unresolved[ri]
                    jc, sname = candidates[ci]
                    pdata["players"][pid]["jersey"] = jc
                    pdata["players"][pid]["name"] = sname
                    accepted.append((pid, jc, sname, sc_val))

            for pid in unresolved:
                print(f"  [{m['match_id']} S{sn:02d}] {pid}: {', '.join(crop_logs[pid]) or 'no_clean_crops'}", flush=True)

            if accepted:
                acc_map = {pid: (jc, sname) for pid, jc, sname, _ in accepted}
                for ex in pdata.get("exit_events", []):
                    if ex.get("team") == "Sweden" and ex.get("pid") in acc_map:
                        ex["name"] = acc_map[ex["pid"]][1]
                for re_ev in pdata.get("reentry_events", []):
                    if re_ev.get("team") == "Sweden" and re_ev.get("pid") in acc_map:
                        re_ev["name"] = acc_map[re_ev["pid"]][1]
                players_p.write_text(json.dumps(pdata))
                stats["slots_resolved"] += len(accepted)
                print(
                    f"  -> ACCEPTED [{m['match_id']} S{sn:02d}]: "
                    + ", ".join(f"{pid}=#{jc} {snm}({v:.2f})" for pid, jc, snm, v in accepted),
                    flush=True,
                )

                # Re-run Stage 3 so event thrower/target names pick up the resolved IDs
                balls_p = out_dir / f"set{sn:02d}_balls.json"
                events_p = out_dir / f"set{sn:02d}_events.json"
                if balls_p.exists():
                    analyze_events(m["court_json"], players_p, balls_p, events_p, set_start_sec=float(s["rush_sec"]))
                # Delete stale rendered MP4 so Phase C re-renders with updated names
                mp4_p = out_dir / f"set{sn:02d}_verified.mp4"
                if mp4_p.exists():
                    mp4_p.unlink()
                modified_matches[m["match_id"]] = (m, sets_cfg, out_dir)
    finally:
        unload_ollama(model)

    for mid, (m, sets_cfg, out_dir) in modified_matches.items():
        aggregate_match_dir(m, sets_cfg, out_dir)
        stats["matches_updated"].append(mid)

    stats["elapsed_sec"] = round(time.time() - t0, 1)
    print(f"\nvlm_jersey_fallback done in {stats['elapsed_sec']:.1f}s: {json.dumps(stats)}", flush=True)
    return stats


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--model", default="qwen3-vl:8b-instruct")
    ap.add_argument("--match", default="")
    ap.add_argument("--sets", default="")
    args = ap.parse_args()
    sets_filter = {int(x.strip()) for x in args.sets.split(",") if x.strip()} if args.sets else None
    run_fallback(Path(args.manifest), args.model, match_filter=args.match, sets_filter=sets_filter)


if __name__ == "__main__":
    main()
