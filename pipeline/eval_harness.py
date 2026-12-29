"""Evaluation harness comparing predicted throw/hit events against ground truth.

Supports:
  - Set 1 full ground truth (GROUND_TRUTH_SET_1.csv + time offset)
  - 15-second clip ground truth (evaluation_ground_truth.md, subset of Set 1)

Metrics reported (MVP v1 = Throws + Hits -> Hit/Miss ratio):
  - Throw Detection: Precision, Recall, F1 (matched within time_tol_sec & same throwing team)
  - Hit Detection: Precision, Recall, F1 (matched within time_tol_sec & same throwing team)
  - Thrower Attribution accuracy (among matched throws)
  - Team Hit/Miss Ratio comparison (Predicted vs. Ground Truth)
"""
from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple


@dataclass
class ThrowEvent:
    time_sec: float
    team: str          # "Red" or "Teal"
    thrower: str       # Player name or ID
    target: str        # Player name or ID (may be empty)
    is_hit: bool       # True if throw resulted in a Hit (target out)
    is_catch: bool = False
    is_block: bool = False
    raw_result: str = ""
    confidence: float = 1.0
    notes: str = ""


def _parse_mmss(ts: str) -> float:
    parts = ts.strip().split(":")
    if len(parts) == 2:
        return int(parts[0]) * 60 + float(parts[1])
    return float(ts)


def _norm_team(team: str) -> str:
    t = team.strip().lower()
    if t in ("red", "near", "kungsholmen"):
        return "Red"
    if t in ("blue", "teal", "far", "göteborg", "goteborg"):
        return "Teal"
    return team.strip()


def _norm_name(name: str) -> str:
    n = name.strip().lower()
    # Strip trailing jersey annotations like "Wiechel #87" -> "wiechel"
    if "#" in n:
        n = n.split("#", 1)[0].strip()
    aliases = {
        "kajsa": "cajsa",
        "cajsa": "cajsa",
        "carl johan": "cj",
        "sjöberg": "cj",
        "sjoberg": "cj",
        "lundgren": "cajsa",
        "ludvig": "wiechel",
        "jonathan": "bridger",
        "adnan": "khan",
        "trooper": "johansson",
    }
    return aliases.get(n, n)


def load_v2_ground_truth(csv_path: str | Path) -> List[ThrowEvent]:
    """Load structured v2 ground truth CSV (Time_Sec,Team,Thrower,Target,Result,Notes)."""
    events: List[ThrowEvent] = []
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            res = row["Result"].strip()
            if not res or res.lower() == "end set":
                continue
            rl = res.lower()
            events.append(
                ThrowEvent(
                    time_sec=float(row["Time_Sec"]),
                    team=_norm_team(row["Team"]),
                    thrower=row["Thrower"].strip(),
                    target=row["Target"].strip(),
                    is_hit=(rl == "hit"),
                    is_catch=(rl == "catch"),
                    is_block=(rl == "block"),
                    raw_result=res,
                    notes=row.get("Notes", "").strip(),
                )
            )
    return events


def load_set1_ground_truth(
    csv_path: str | Path,
    offset_sec: float = 5.0,
    min_sec: Optional[float] = None,
    max_sec: Optional[float] = None,
) -> List[ThrowEvent]:
    """Load Set 1 ground truth throws.

    Note on Catch rows in GROUND_TRUTH_SET_1.csv:
      At 00:44 there are two rows for one throw:
        - Blue Darko -> Red CJ (Block, "Resulted in catch by Olsson")
        - Red Olsson -> Blue Darko (Catch, "Caught Darko's throw after CJ block")
      We skip the synthetic 'Catch' action row because it is NOT a throw —
      the throw is already counted on the Block row above it.
    """
    events: List[ThrowEvent] = []
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            res = row["Result"].strip()
            if res in ("End Set", "Catch", ""):
                continue
            t = _parse_mmss(row["Timestamp"]) + offset_sec
            if min_sec is not None and t < min_sec:
                continue
            if max_sec is not None and t > max_sec:
                continue
            notes_str = row.get("Notes", "").strip()
            is_catch = "resulted in catch" in notes_str.lower()
            is_block = (res.lower() == "block")
            events.append(
                ThrowEvent(
                    time_sec=t,
                    team=_norm_team(row["Team"]),
                    thrower=row["Thrower"].strip(),
                    target=row["Target"].strip(),
                    is_hit=(res.lower() == "hit"),
                    is_catch=is_catch,
                    is_block=is_block,
                    raw_result="Catch" if is_catch else res,
                    notes=notes_str,
                )
            )
    return events


def load_predictions_json(path: str | Path) -> List[ThrowEvent]:
    data = json.loads(Path(path).read_text())
    items = data["events"] if isinstance(data, dict) and "events" in data else data
    out: List[ThrowEvent] = []
    for item in items:
        res_s = str(item.get("result", "Hit" if item.get("is_hit") else "Miss"))
        out.append(
            ThrowEvent(
                time_sec=float(item["time_sec"]),
                team=_norm_team(item["team"]),
                thrower=str(item.get("thrower", "")),
                target=str(item.get("target", "")),
                is_hit=bool(item.get("is_hit", res_s.lower() == "hit")),
                is_catch=bool(item.get("is_catch", res_s.lower() == "catch")),
                is_block=bool(item.get("is_block", res_s.lower() == "block")),
                raw_result=res_s,
                confidence=float(item.get("confidence", 1.0)),
                notes=str(item.get("notes", "")),
            )
        )
    return out


def match_events(
    gt: List[ThrowEvent],
    pred: List[ThrowEvent],
    time_tol_sec: float = 2.5,
    require_same_team: bool = True,
) -> Tuple[List[Tuple[ThrowEvent, ThrowEvent]], List[ThrowEvent], List[ThrowEvent]]:
    """Optimal bipartite matching (minimum time delta) between GT and predicted events."""
    from scipy.optimize import linear_sum_assignment
    import numpy as np

    if not gt or not pred:
        return [], list(gt), list(pred)

    BIG = 1e6
    cost = np.full((len(gt), len(pred)), BIG, dtype=np.float64)
    for i, g in enumerate(gt):
        for j, p in enumerate(pred):
            if require_same_team and g.team != p.team:
                continue
            dt = abs(g.time_sec - p.time_sec)
            if dt <= time_tol_sec:
                # Slight bonus if thrower matches too
                bonus = -0.05 if _norm_name(g.thrower) == _norm_name(p.thrower) else 0.0
                cost[i, j] = dt + bonus

    row_ind, col_ind = linear_sum_assignment(cost)
    matched: List[Tuple[ThrowEvent, ThrowEvent]] = []
    matched_g = set()
    matched_p = set()
    for r, c in zip(row_ind, col_ind):
        if cost[r, c] < BIG / 2:
            matched.append((gt[r], pred[c]))
            matched_g.add(r)
            matched_p.add(c)

    unmatched_gt = [g for i, g in enumerate(gt) if i not in matched_g]
    unmatched_pred = [p for j, p in enumerate(pred) if j not in matched_p]
    return matched, unmatched_gt, unmatched_pred


def _prf(tp: int, fp: int, fn: int) -> Tuple[float, float, float]:
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
    return prec, rec, f1


def evaluate(
    gt: List[ThrowEvent],
    pred: List[ThrowEvent],
    time_tol_sec: float = 2.5,
    verbose: bool = True,
    near_team_hint: str = "",
) -> dict:
    matched, fn_throws, fp_throws = match_events(gt, pred, time_tol_sec=time_tol_sec)
    t_prec, t_rec, t_f1 = _prf(len(matched), len(fp_throws), len(fn_throws))

    # Hit, Catch, and Block matching
    gt_hits = [e for e in gt if e.is_hit]
    pred_hits = [e for e in pred if e.is_hit]
    hit_matched, hit_fn, hit_fp = match_events(gt_hits, pred_hits, time_tol_sec=time_tol_sec + 1.0)
    h_prec, h_rec, h_f1 = _prf(len(hit_matched), len(hit_fp), len(hit_fn))

    gt_catches = [e for e in gt if e.is_catch]
    pred_catches = [e for e in pred if e.is_catch]
    c_matched, c_fn, c_fp = match_events(gt_catches, pred_catches, time_tol_sec=time_tol_sec + 1.0)
    c_prec, c_rec, c_f1 = _prf(len(c_matched), len(c_fp), len(c_fn))

    gt_blocks = [e for e in gt if e.is_block]
    pred_blocks = [e for e in pred if e.is_block]
    b_matched, b_fn, b_fp = match_events(gt_blocks, pred_blocks, time_tol_sec=time_tol_sec + 1.0)
    b_prec, b_rec, b_f1 = _prf(len(b_matched), len(b_fp), len(b_fn))

    # Thrower accuracy among matched throws (exact name match, primarily meaningful for near team)
    near_team_label = near_team_hint or ("Red" if any(g.team == "Red" for g in gt) else ("Sweden" if any(g.team == "Sweden" for g in gt) else ""))
    red_matched = [(g, p) for g, p in matched if g.team == near_team_label]
    red_thrower_ok = sum(1 for g, p in red_matched if _norm_name(g.thrower) == _norm_name(p.thrower))
    all_thrower_ok = sum(1 for g, p in matched if _norm_name(g.thrower) == _norm_name(p.thrower))

    # Exact outcome accuracy on matched throws (supports ambiguous "Block/Miss")
    matched_outcome_ok = 0
    for g, p in matched:
        gr = g.raw_result.lower()
        pr = p.raw_result.lower()
        if gr == pr or (gr == "block/miss" and pr in ("block", "miss")):
            matched_outcome_ok += 1

    gt_hit_ratio = len(gt_hits) / len(gt) if gt else 0.0
    pred_hit_ratio = len(pred_hits) / len(pred) if pred else 0.0

    report = {
        "gt_throws": len(gt),
        "pred_throws": len(pred),
        "throw_tp": len(matched),
        "throw_fp": len(fp_throws),
        "throw_fn": len(fn_throws),
        "throw_precision": round(t_prec, 3),
        "throw_recall": round(t_rec, 3),
        "throw_f1": round(t_f1, 3),
        "gt_hits": len(gt_hits),
        "pred_hits": len(pred_hits),
        "hit_precision": round(h_prec, 3),
        "hit_recall": round(h_rec, 3),
        "hit_f1": round(h_f1, 3),
        "gt_catches": len(gt_catches),
        "pred_catches": len(pred_catches),
        "catch_precision": round(c_prec, 3),
        "catch_recall": round(c_rec, 3),
        "catch_f1": round(c_f1, 3),
        "gt_blocks": len(gt_blocks),
        "pred_blocks": len(pred_blocks),
        "block_precision": round(b_prec, 3),
        "block_recall": round(b_rec, 3),
        "block_f1": round(b_f1, 3),
        "red_thrower_acc": round(red_thrower_ok / len(red_matched), 3) if red_matched else 0.0,
        "all_thrower_acc": round(all_thrower_ok / len(matched), 3) if matched else 0.0,
        "matched_outcome_ok": matched_outcome_ok,
        "matched_outcome_acc": round(matched_outcome_ok / len(matched), 3) if matched else 0.0,
        "gt_hit_rate": round(gt_hit_ratio, 3),
        "pred_hit_rate": round(pred_hit_ratio, 3),
    }

    if verbose:
        print("=" * 76)
        print("DODGEBALLVISION V2 EVALUATION REPORT (THROWS / HITS / BLOCKS / CATCHES)")
        print("=" * 76)
        print(
            f"THROWS : GT={len(gt):2d} | Pred={len(pred):2d} | "
            f"TP={len(matched):2d} FP={len(fp_throws):2d} FN={len(fn_throws):2d} | "
            f"P={t_prec:.2f} R={t_rec:.2f} F1={t_f1:.2f}"
        )
        print(
            f"HITS   : GT={len(gt_hits):2d} | Pred={len(pred_hits):2d} | "
            f"TP={len(hit_matched):2d} FP={len(hit_fp):2d} FN={len(hit_fn):2d} | "
            f"P={h_prec:.2f} R={h_rec:.2f} F1={h_f1:.2f}"
        )
        print(
            f"BLOCKS : GT={len(gt_blocks):2d} | Pred={len(pred_blocks):2d} | "
            f"TP={len(b_matched):2d} FP={len(b_fp):2d} FN={len(b_fn):2d} | "
            f"P={b_prec:.2f} R={b_rec:.2f} F1={b_f1:.2f}"
        )
        print(
            f"CATCHES: GT={len(gt_catches):2d} | Pred={len(pred_catches):2d} | "
            f"TP={len(c_matched):2d} FP={len(c_fp):2d} FN={len(c_fn):2d} | "
            f"P={c_prec:.2f} R={c_rec:.2f} F1={c_f1:.2f}"
        )
        print(
            f"RATIO  : GT Hit Rate = {len(gt_hits)}/{len(gt)} ({gt_hit_ratio*100:.1f}%) | "
            f"Pred Hit Rate = {len(pred_hits)}/{len(pred)} ({pred_hit_ratio*100:.1f}%)"
        )
        if red_matched:
            print(
                f"{near_team_label.upper():6s} : {red_thrower_ok}/{len(red_matched)} "
                f"({red_thrower_ok/len(red_matched)*100:.1f}%) thrower matches on {near_team_label} | "
                f"Matched outcomes: {matched_outcome_ok}/{len(matched)} ({matched_outcome_ok/len(matched)*100:.1f}%)"
            )
        print("-" * 76)
        print("MATCHED THROWS:")
        for g, p in sorted(matched, key=lambda x: x[0].time_sec):
            gr, pr = g.raw_result.lower(), p.raw_result.lower()
            ok = (gr == pr) or (gr == "block/miss" and pr in ("block", "miss"))
            tag = "OK" if ok else f"MISMATCH(GT={g.raw_result},P={p.raw_result})"
            print(
                f"  GT {g.time_sec:6.1f}s [{g.team:4s} {g.thrower:11s}->{g.target:11s} ({g.raw_result:5s})] "
                f"<-> P {p.time_sec:6.1f}s [{p.team:4s} {p.thrower:11s}->{p.target:11s} ({p.raw_result:5s})] {tag}"
            )
        if fn_throws:
            print("MISSED GT THROWS (FN):")
            for g in sorted(fn_throws, key=lambda x: x.time_sec):
                print(f"  FN {g.time_sec:6.1f}s [{g.team:4s} {g.thrower:11s}->{g.target:11s} ({g.raw_result})]")
        if fp_throws:
            print("FALSE POSITIVE THROWS (FP):")
            for p in sorted(fp_throws, key=lambda x: x.time_sec):
                print(f"  FP {p.time_sec:6.1f}s [{p.team:4s} {p.thrower:11s}->{p.target:11s} ({p.raw_result})] {p.notes}")
        print("=" * 76)

    return report


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--gt", required=True)
    ap.add_argument("--offset", type=float, default=5.0)
    ap.add_argument("--pred", required=True)
    ap.add_argument("--tol", type=float, default=2.5)
    args = ap.parse_args()

    if "Time_Sec" in Path(args.gt).read_text(encoding="utf-8").splitlines()[0]:
        gt_ev = load_v2_ground_truth(args.gt)
    else:
        gt_ev = load_set1_ground_truth(args.gt, offset_sec=args.offset)
    pred_raw = json.loads(Path(args.pred).read_text(encoding="utf-8"))
    near_hint = pred_raw.get("near_team", "") if isinstance(pred_raw, dict) else ""
    pred_ev = load_predictions_json(args.pred)
    evaluate(gt_ev, pred_ev, time_tol_sec=args.tol, verbose=True, near_team_hint=near_hint)
