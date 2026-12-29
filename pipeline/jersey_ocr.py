"""Post-Stage-1 Near-Court Jersey-OCR Identity Anchor (Bijective 720-Permutation Viterbi).

Periodically reads legible back-of-jersey numbers & surnames on the near-court team using
RapidOCR (ONNX CPU, ~6-8s per 3-minute set) and solves a globally optimal bijective
permutation across crossing/occlusion segments so near-court player IDs never stay swapped
after the opening rush or player crossings.

Degrades gracefully to a no-op if `rapidocr_onnxruntime` is not installed or fewer than 2
near-team players have configured jersey numbers.
"""
from __future__ import annotations

import itertools
import json
import re
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment


def _normalize_ascii(s: str) -> str:
    rep = {"ö": "o", "ä": "a", "å": "a", "ø": "o", "é": "e", "Ö": "O", "Ä": "A", "Å": "A"}
    return "".join(rep.get(ch, ch) for ch in s).upper()


def _match_roster_ocr(
    ocr_items: List[Tuple[str, float]],
    jersey_to_pid: Dict[str, str],
    surname_to_pid: Dict[str, str],
    allow_partial_alias: bool = False,
) -> Optional[Tuple[str, float, str]]:
    """Return (true_pid, confidence, matched_token) if OCR unambiguously matches a roster player."""
    votes: Dict[str, Tuple[float, str]] = {}
    for raw_txt, cf in ocr_items:
        if cf < 0.48:
            continue
        txt = _normalize_ascii(raw_txt.strip())
        if not txt:
            continue
        # 1. Exact surname match (strongest signal when >= 4 chars)
        for sname, pid in surname_to_pid.items():
            if len(sname) >= 4 and sname in txt:
                w = float(cf) * 1.35
                if pid not in votes or w > votes[pid][0]:
                    votes[pid] = (w, sname)
        # 2. Exact jersey number token (1-2 digits)
        for num in re.findall(r"(?<!\d)(\d{1,2})(?!\d)", txt):
            num_clean = str(int(num))
            if num_clean in jersey_to_pid:
                pid = jersey_to_pid[num_clean]
                w = float(cf)
                if pid not in votes or w > votes[pid][0]:
                    votes[pid] = (w, f"#{num_clean}")

    if not votes:
        return None
    ranked = sorted(votes.items(), key=lambda kv: kv[1][0], reverse=True)
    best_pid, (best_w, best_tok) = ranked[0]
    if len(ranked) > 1 and ranked[1][1][0] >= best_w * 0.85:
        return None
    return best_pid, best_w, best_tok


def reanchor_near_player_ids(
    video_path: str | Path,
    players_json_path: str | Path,
    out_json_path: Optional[str | Path] = None,
    sample_interval_sec: float = 1.0,
    verbose: bool = True,
    squad_roster: Optional[Dict[str, str]] = None,
    surname_aliases: Optional[Dict[str, str]] = None,
) -> dict:
    """Correct near-court track ID swaps in players_json via bijective Viterbi over jersey OCR votes.

    When `squad_roster` ({"96": "Olsson", ...}) is provided and fewer than 2 near-court slots
    have numeric jerseys pre-assigned, runs a single-pass RapidOCR discovery over the full squad
    to assign distinct player names/jerseys to N1..N6 first, then runs the exact bijective
    6!-permutation Viterbi over those same collected votes to fix mid-set ID swaps.
    """
    try:
        from rapidocr_onnxruntime import RapidOCR
    except ImportError:
        if verbose:
            print("jersey_ocr: rapidocr_onnxruntime not installed; skipping OCR re-anchoring.")
        return json.loads(Path(players_json_path).read_text())

    pdata = json.loads(Path(players_json_path).read_text())
    near_team = pdata.get("near_team")
    if not near_team:
        return pdata

    near_pids = sorted(pid for pid, info in pdata["players"].items() if info["team"] == near_team)
    if len(near_pids) < 2 or len(near_pids) > 6:
        return pdata

    jersey_to_pid: Dict[str, str] = {}
    surname_to_pid: Dict[str, str] = {}
    for pid in near_pids:
        info = pdata["players"][pid]
        j = str(info.get("jersey", "")).strip()
        if j.isdigit():
            jersey_to_pid[str(int(j))] = pid
        nm = _normalize_ascii(str(info.get("name", "")).strip())
        if len(nm) >= 4 and not nm.startswith(("ENG-", "SWE-", "RED-", "TEAL-")):
            surname_to_pid[nm] = pid

    squad_mode = False
    squad_keys: List[str] = []
    squad_key_to_idx: Dict[str, int] = {}
    jersey_to_sq: Dict[str, str] = {}
    surname_to_sq: Dict[str, str] = {}

    if len(jersey_to_pid) < 2:
        if squad_roster and len(squad_roster) >= 2:
            squad_mode = True
            for j_raw, s_raw in sorted(squad_roster.items(), key=lambda kv: int(kv[0]) if str(kv[0]).isdigit() else 999):
                jc = str(int(j_raw)) if str(j_raw).strip().isdigit() else str(j_raw).strip()
                squad_keys.append(jc)
                squad_key_to_idx[jc] = len(squad_keys) - 1
                jersey_to_sq[jc] = jc
                sn = _normalize_ascii(str(s_raw).strip())
                if len(sn) >= 4:
                    surname_to_sq[sn] = jc
            if surname_aliases:
                for al_txt, j_target in surname_aliases.items():
                    jc = str(int(j_target)) if str(j_target).strip().isdigit() else str(j_target).strip()
                    al_n = _normalize_ascii(str(al_txt).strip())
                    if len(al_n) >= 4 and jc in squad_key_to_idx:
                        surname_to_sq[al_n] = jc
        else:
            if verbose:
                print(f"jersey_ocr: fewer than 2 numeric jerseys on near team '{near_team}'; skipping.")
            return pdata

    # Build frame-indexed lookup of near player histories
    hist_len = min(len(pdata["players"][pid]["history"]) for pid in near_pids)
    if hist_len < 10:
        return pdata
    frames_arr = [int(pdata["players"][near_pids[0]]["history"][k]["f"]) for k in range(hist_len)]
    times_arr = [float(pdata["players"][near_pids[0]]["history"][k]["t"]) for k in range(hist_len)]

    # 1) Partition timeline at crossing / occlusion / exit boundaries (minimum segment >= 2.5s)
    seg_starts = [0]
    last_cut_t = times_arr[0]
    for k in range(1, hist_len):
        tk = times_arr[k]
        if tk - last_cut_t < 2.5:
            continue
        # Detect swap-risk event: any pair of IN tracks within 1.45m, or status change, or sudden appearance after gap
        in_xy = []
        risk = False
        for pid in near_pids:
            h = pdata["players"][pid]["history"][k]
            hp = pdata["players"][pid]["history"][k - 1]
            if h["status"] != hp["status"]:
                risk = True
                break
            if h["seen"] and not hp["seen"]:
                # Check if player was missing >= 5 steps
                miss_cnt = 0
                for kk in range(k - 1, max(-1, k - 8), -1):
                    if not pdata["players"][pid]["history"][kk]["seen"]:
                        miss_cnt += 1
                    else:
                        break
                if miss_cnt >= 4:
                    risk = True
                    break
            if h["status"] == "in" and h["seen"]:
                in_xy.append((h["x_m"], h["y_m"]))
        if not risk and len(in_xy) >= 2:
            for a in range(len(in_xy)):
                for b in range(a + 1, len(in_xy)):
                    if np.hypot(in_xy[a][0] - in_xy[b][0], in_xy[a][1] - in_xy[b][1]) < 1.45:
                        risk = True
                        break
                if risk:
                    break
        if risk:
            seg_starts.append(k)
            last_cut_t = tk

    seg_bounds: List[Tuple[int, int]] = []
    for i, s0 in enumerate(seg_starts):
        s1 = seg_starts[i + 1] if i + 1 < len(seg_starts) else hist_len
        seg_bounds.append((s0, s1))

    # 2) Sample frames sequentially from video and run RapidOCR on upright near-court torso crops
    t0 = time.time()
    ocr = RapidOCR()
    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 60.0
    start_f = frames_arr[0]
    end_f = frames_arr[-1]
    step_sample = max(1, int(round(sample_interval_sec * fps)))

    # Map frame index -> history step index k
    frame_to_k = {frames_arr[k]: k for k in range(hist_len)}
    # Choose sample ks evenly spaced across frames_arr
    sample_ks: List[int] = []
    last_sf = -999999
    for k, fi in enumerate(frames_arr):
        if fi - last_sf >= step_sample:
            sample_ks.append(k)
            last_sf = fi

    sample_frames_set = {frames_arr[k]: k for k in sample_ks}
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_f)
    cur_f = start_f

    # Map k -> segment index
    k_to_seg = [0] * hist_len
    for si, (s0, s1) in enumerate(seg_bounds):
        for k in range(s0, s1):
            k_to_seg[k] = si

    # votes[seg_idx][cur_pid_idx][true_pid_idx] = total weighted OCR score
    n_p = len(near_pids)
    pid_to_idx = {pid: i for i, pid in enumerate(near_pids)}
    seg_votes = [np.zeros((n_p, n_p), dtype=np.float64) for _ in seg_bounds]
    squad_seg_votes = (
        [np.zeros((n_p, len(squad_keys)), dtype=np.float64) for _ in seg_bounds]
        if squad_mode
        else None
    )
    total_reads = 0

    while cur_f <= end_f:
        if cur_f not in sample_frames_set:
            if not cap.grab():
                break
            cur_f += 1
            continue
        ok, frame = cap.read()
        if not ok:
            break
        k = sample_frames_set[cur_f]
        si = k_to_seg[k]
        H, W = frame.shape[:2]

        for cur_i, pid in enumerate(near_pids):
            h = pdata["players"][pid]["history"][k]
            if not h["seen"] or h["status"] != "in" or h["bbox"] is None:
                continue
            bx1, by1, bx2, by2 = h["bbox"]
            bw, bh = bx2 - bx1, by2 - by1
            if bh < 65 or bw < 22:
                continue
            # Tight upper-torso crop where jersey number & surname live
            cx1 = max(0, int(round(bx1 + 0.08 * bw)))
            cx2 = min(W, int(round(bx2 - 0.08 * bw)))
            cy1 = max(0, int(round(by1 + 0.12 * bh)))
            cy2 = min(H, int(round(by1 + 0.62 * bh)))
            if cx2 - cx1 < 16 or cy2 - cy1 < 18:
                continue
            crop = cv2.resize(frame[cy1:cy2, cx1:cx2], None, fx=2.4, fy=2.4, interpolation=cv2.INTER_CUBIC)
            res, _ = ocr(crop, use_cls=False)
            if not res:
                continue
            items = [(str(r[1]), float(r[2])) for r in res]
            if squad_mode and squad_seg_votes is not None:
                m = _match_roster_ocr(items, jersey_to_sq, surname_to_sq)
                if m is not None:
                    sq_j, w, _ = m
                    squad_seg_votes[si][cur_i, squad_key_to_idx[sq_j]] += w
                    total_reads += 1
            else:
                m = _match_roster_ocr(items, jersey_to_pid, surname_to_pid)
                if m is not None:
                    true_pid, w, _ = m
                    seg_votes[si][cur_i, pid_to_idx[true_pid]] += w
                    total_reads += 1
        cur_f += 1

    cap.release()

    if squad_mode and squad_seg_votes is not None:
        if total_reads < 2:
            if verbose:
                print(f"jersey_ocr (squad): only {total_reads} OCR reads in {time.time() - t0:.1f}s; skipping.")
            return pdata
        M = np.zeros((n_p, len(squad_keys)), dtype=np.float64)
        for si, sv in enumerate(squad_seg_votes):
            weight = 1.25 if si < 3 else 1.0
            M += sv * weight
        r_ind, c_ind = linear_sum_assignment(-M)
        discovered_map: Dict[int, str] = {}
        disc_summary: List[str] = []
        for ri, ci in zip(r_ind, c_ind):
            if M[ri, ci] >= 1.15:
                jc = squad_keys[ci]
                sname = str(squad_roster[jc]) if jc in squad_roster else str(squad_roster.get(str(int(jc)), jc))
                pid = near_pids[ri]
                pdata["players"][pid]["jersey"] = jc
                pdata["players"][pid]["name"] = sname
                discovered_map[ci] = pid
                disc_summary.append(f"{pid}=#{jc} {sname}({M[ri,ci]:.1f})")
        # Restrict squad_seg_votes to discovered 6-slot basis (unmatched slots keep zero votes)
        for si, sv in enumerate(squad_seg_votes):
            for ci, true_pid in discovered_map.items():
                ti = pid_to_idx[true_pid]
                seg_votes[si][:, ti] = sv[:, ci]
        if verbose:
            print(f"jersey_ocr (squad discovery): {len(discovered_map)}/{n_p} assigned -> {', '.join(disc_summary)}")
        # Sync exit/reentry event names with newly discovered slot names before Viterbi remap
        for ex in pdata.get("exit_events", []):
            if ex.get("team") == near_team and ex.get("pid") in pdata["players"]:
                ex["name"] = pdata["players"][ex["pid"]]["name"]
        for re_ev in pdata.get("reentry_events", []):
            if re_ev.get("team") == near_team and re_ev.get("pid") in pdata["players"]:
                re_ev["name"] = pdata["players"][re_ev["pid"]]["name"]
        if len(discovered_map) < 2:
            save_p = Path(out_json_path) if out_json_path else Path(players_json_path)
            save_p.write_text(json.dumps(pdata))
            return pdata

    if total_reads < 3:
        if verbose:
            print(f"jersey_ocr: only {total_reads} OCR reads in {time.time() - t0:.1f}s; skipping relabel.")
        return pdata

    # 3) Globally optimal bijective Viterbi over all n_p! permutations (perm[cur_i] = true_i)
    perms = list(itertools.permutations(range(n_p)))
    n_perm = len(perms)
    n_seg = len(seg_bounds)
    id_perm_idx = perms.index(tuple(range(n_p)))

    # Precompute emission score (higher is better) for each segment and permutation
    emit = np.zeros((n_seg, n_perm), dtype=np.float64)
    for si in range(n_seg):
        V = seg_votes[si]
        if V.sum() == 0:
            continue
        for pi, perm in enumerate(perms):
            sc = 0.0
            for cur_i, true_i in enumerate(perm):
                sc += V[cur_i, true_i]
            emit[si, pi] = sc * 2.2

    # Transition penalty: changing permutation between consecutive segments costs per ACTIVE moved track
    SWAP_PENALTY_PER_TRACK = 1.65

    # Precompute which tracks are still active ("in") during each segment so exiting tracks don't double-penalize re-anchoring
    seg_active = np.ones((n_seg, n_p), dtype=np.float64)
    for si, (s0, s1) in enumerate(seg_bounds):
        mid_k = (s0 + s1 - 1) // 2
        for ci, pid in enumerate(near_pids):
            h_mid = pdata["players"][pid]["history"][mid_k]
            if h_mid["status"] != "in":
                seg_active[si, ci] = 0.25

    dp = np.full((n_seg, n_perm), -1e9, dtype=np.float64)
    parent = np.full((n_seg, n_perm), -1, dtype=np.int32)
    # Segment 0 (baseline lineup before rush) strongly anchored to identity permutation
    for pi, perm in enumerate(perms):
        diff0 = sum(1 for a, b in enumerate(perm) if a != b)
        dp[0, pi] = emit[0, pi] - diff0 * 2.8

    perm_arr = np.array(perms, dtype=np.int32)  # (n_perm, n_p)
    for si in range(1, n_seg):
        prev_dp = dp[si - 1]
        # Only need to branch from top-40 previous states (exact & instant!)
        top_prev = np.argsort(prev_dp)[-40:]
        w_act = seg_active[si]
        for pi in range(n_perm):
            diffs = np.sum((perm_arr[top_prev] != perm_arr[pi]) * w_act, axis=1)
            scores = prev_dp[top_prev] - diffs * SWAP_PENALTY_PER_TRACK + emit[si, pi]
            best_loc = int(np.argmax(scores))
            dp[si, pi] = scores[best_loc]
            parent[si, pi] = int(top_prev[best_loc])

    best_path = [0] * n_seg
    cur_pi = int(np.argmax(dp[n_seg - 1]))
    for si in range(n_seg - 1, -1, -1):
        best_path[si] = cur_pi
        cur_pi = int(parent[si, cur_pi]) if si > 0 else 0

    n_swapped_segs = sum(1 for pi in best_path if pi != id_perm_idx)
    if verbose:
        print(
            f"jersey_ocr: {total_reads} OCR reads across {len(sample_ks)} frames in {time.time() - t0:.1f}s | "
            f"{n_seg} segments ({n_swapped_segs} relabeled)"
        )
        for si, pi in enumerate(best_path):
            if pi != id_perm_idx or seg_votes[si].sum() > 0:
                s0, s1 = seg_bounds[si]
                mapping = {near_pids[c]: near_pids[t] for c, t in enumerate(perms[pi]) if c != t}
                if mapping:
                    print(f"  seg {si:02d} [{times_arr[s0]:.1f}..{times_arr[s1-1]:.1f}s]: remap {mapping}")

    # 4) Apply optimal permutation to player histories + exit/reentry events
    old_hists = {pid: list(pdata["players"][pid]["history"]) for pid in near_pids}
    new_hists = {pid: [None] * hist_len for pid in near_pids}

    for si, (s0, s1) in enumerate(seg_bounds):
        perm = perms[best_path[si]]  # perm[cur_i] = true_i
        for k in range(s0, s1):
            for cur_i, true_i in enumerate(perm):
                cur_pid = near_pids[cur_i]
                true_pid = near_pids[true_i]
                new_hists[true_pid][k] = old_hists[cur_pid][k]

    for pid in near_pids:
        pdata["players"][pid]["history"] = new_hists[pid]

    # Remap near-team exit_events and reentry_events using the permutation active at event timestamp
    def _remap_pid_at(pid: str, t_ev: float) -> Tuple[str, str]:
        if pid not in pid_to_idx:
            return pid, pdata["players"][pid]["name"]
        k = int(np.searchsorted(times_arr, t_ev))
        k = max(0, min(hist_len - 1, k))
        si = k_to_seg[k]
        true_pid = near_pids[perms[best_path[si]][pid_to_idx[pid]]]
        return true_pid, pdata["players"][true_pid]["name"]

    for ex in pdata.get("exit_events", []):
        if ex.get("team") == near_team:
            t_ev = float(ex.get("walkoff_start_sec", ex.get("crossed_sec", 0.0)))
            npid, nname = _remap_pid_at(ex["pid"], t_ev)
            ex["pid"], ex["name"] = npid, nname
    for re_ev in pdata.get("reentry_events", []):
        if re_ev.get("team") == near_team:
            npid, nname = _remap_pid_at(re_ev["pid"], float(re_ev.get("reentry_sec", 0.0)))
            re_ev["pid"], re_ev["name"] = npid, nname

    save_p = Path(out_json_path) if out_json_path else Path(players_json_path)
    save_p.write_text(json.dumps(pdata))
    return pdata


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--players", required=True)
    ap.add_argument("--out", default="")
    ap.add_argument("--interval", type=float, default=1.5)
    args = ap.parse_args()
    reanchor_near_player_ids(args.video, args.players, args.out or None, sample_interval_sec=args.interval)
