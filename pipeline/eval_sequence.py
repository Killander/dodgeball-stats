"""Sequence-level evaluation harness for DodgeballVision v2.

Compares predicted event JSON (`*_events.json`) against untimestamped ordered
play-by-play CSVs (such as Gus's transcripts) or timestamped GT CSVs using:
  1. Aggregate count & Hit Rate % comparison (per team and overall)
  2. Needleman-Wunsch dynamic-programming alignment over (team, outcome)
     plus outcome-only alignment when team side names are unmapped.
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Tuple


OUTCOME_NORM = {
    "hit": "Hit",
    "miss": "Miss",
    "block": "Block",
    "catch": "Catch",
    "block/miss": "Block",
    "dodge": "Miss",
}


def norm_outcome(raw: str) -> Optional[str]:
    s = (raw or "").strip().lower()
    if s in OUTCOME_NORM:
        return OUTCOME_NORM[s]
    if "catch" in s:
        return "Catch"
    if "block" in s:
        return "Block"
    if "hit" in s:
        return "Hit"
    if "miss" in s or "dodge" in s:
        return "Miss"
    return None


def load_gt_sequence(csv_path: Path, team_map: Optional[Dict[str, str]] = None) -> List[dict]:
    events: List[dict] = []
    with csv_path.open("r", encoding="utf-8") as f:
        r = csv.DictReader(f)
        fields = set(r.fieldnames or [])
        is_gus = "event_type" in fields
        for idx, row in enumerate(r, 1):
            if is_gus:
                if row.get("event_type") != "Throw":
                    continue
                out = norm_outcome(row.get("outcome", ""))
                if not out:
                    continue
                team_raw = row.get("team", "").strip()
                team = team_map.get(team_raw, team_raw) if team_map else team_raw
                events.append({
                    "idx": idx,
                    "time_sec": float(row["timestamp_sec"]) if row.get("timestamp_sec") else None,
                    "team": team,
                    "thrower": row.get("thrower_canonical") or row.get("thrower_raw", ""),
                    "target": row.get("target_canonical") or row.get("target_raw", ""),
                    "outcome": out,
                })
            else:
                out = norm_outcome(row.get("Result", ""))
                if not out:
                    continue
                team_raw = row.get("Team", "").strip()
                team = team_map.get(team_raw, team_raw) if team_map else team_raw
                t_val = row.get("Time_Sec", "").strip()
                events.append({
                    "idx": idx,
                    "time_sec": float(t_val) if t_val else None,
                    "team": team,
                    "thrower": row.get("Thrower", "").strip(),
                    "target": row.get("Target", "").strip(),
                    "outcome": out,
                })
    return events


def load_pred_sequence(json_path: Path, team_map: Optional[Dict[str, str]] = None) -> List[dict]:
    data = json.loads(json_path.read_text(encoding="utf-8"))
    raw_list = data.get("events", data) if isinstance(data, dict) else data
    events: List[dict] = []
    for idx, ev in enumerate(raw_list, 1):
        out = norm_outcome(ev.get("result") or ev.get("outcome") or ("hit" if ev.get("is_hit") else "miss"))
        if not out:
            continue
        team_raw = str(ev.get("throwing_team") or ev.get("team") or "").strip()
        team = team_map.get(team_raw, team_raw) if team_map else team_raw
        events.append({
            "idx": idx,
            "time_sec": ev.get("time_sec"),
            "team": team,
            "thrower": str(ev.get("thrower_name") or ev.get("thrower") or ""),
            "target": str(ev.get("target_name") or ev.get("target") or ""),
            "outcome": out,
        })
    return events


def needleman_wunsch(
    gt: List[dict],
    pred: List[dict],
    use_team: bool = True,
    match_score: int = 3,
    partial_team_score: int = 1,
    mismatch_score: int = -2,
    gap_score: int = -2,
) -> List[Tuple[Optional[dict], Optional[dict]]]:
    n, m = len(gt), len(pred)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    bt = [[0] * (m + 1) for _ in range(n + 1)]  # 1=diag, 2=up(gap pred), 3=left(gap gt)

    for i in range(1, n + 1):
        dp[i][0] = i * gap_score
        bt[i][0] = 2
    for j in range(1, m + 1):
        dp[0][j] = j * gap_score
        bt[0][j] = 3

    for i in range(1, n + 1):
        gi = gt[i - 1]
        for j in range(1, m + 1):
            pj = pred[j - 1]
            same_out = gi["outcome"] == pj["outcome"]
            same_team = (not use_team) or (gi["team"].lower() == pj["team"].lower())
            if same_team and same_out:
                sc = match_score
            elif use_team and same_team and not same_out:
                sc = partial_team_score
            elif use_team and (not same_team) and same_out:
                sc = -1
            else:
                sc = mismatch_score

            d_sc = dp[i - 1][j - 1] + sc
            u_sc = dp[i - 1][j] + gap_score
            l_sc = dp[i][j - 1] + gap_score
            if d_sc >= u_sc and d_sc >= l_sc:
                dp[i][j] = d_sc
                bt[i][j] = 1
            elif u_sc >= l_sc:
                dp[i][j] = u_sc
                bt[i][j] = 2
            else:
                dp[i][j] = l_sc
                bt[i][j] = 3

    aligned: List[Tuple[Optional[dict], Optional[dict]]] = []
    i, j = n, m
    while i > 0 or j > 0:
        move = bt[i][j]
        if move == 1:
            aligned.append((gt[i - 1], pred[j - 1]))
            i -= 1
            j -= 1
        elif move == 2:
            aligned.append((gt[i - 1], None))
            i -= 1
        else:
            aligned.append((None, pred[j - 1]))
            j -= 1
    aligned.reverse()
    return aligned


def summarize_counts(events: List[dict]) -> dict:
    c = Counter(e["outcome"] for e in events)
    total = len(events)
    hits = c["Hit"]
    by_team: dict[str, dict] = {}
    teams = sorted({e["team"] for e in events if e["team"]})
    for t in teams:
        sub = [e for e in events if e["team"] == t]
        tc = Counter(e["outcome"] for e in sub)
        tt = len(sub)
        by_team[t] = {
            "throws": tt,
            "hits": tc["Hit"],
            "misses": tc["Miss"],
            "blocks": tc["Block"],
            "catches": tc["Catch"],
            "hit_rate_pct": round(100.0 * tc["Hit"] / tt, 1) if tt else 0.0,
        }
    return {
        "throws": total,
        "hits": hits,
        "misses": c["Miss"],
        "blocks": c["Block"],
        "catches": c["Catch"],
        "hit_rate_pct": round(100.0 * hits / total, 1) if total else 0.0,
        "by_team": by_team,
    }


def evaluate_sequence(
    gt: List[dict],
    pred: List[dict],
    use_team: bool = True,
    max_diffs: int = 30,
) -> dict:
    gt_has_teams = all(bool(e["team"]) for e in gt)
    effective_use_team = use_team and gt_has_teams

    aligned = needleman_wunsch(gt, pred, use_team=effective_use_team)

    exact_matches = 0
    paired = 0
    fn = 0
    fp = 0
    diffs = []
    for g, p in aligned:
        if g is not None and p is not None:
            paired += 1
            same_out = g["outcome"] == p["outcome"]
            same_team = (not effective_use_team) or (g["team"].lower() == p["team"].lower())
            if same_out and same_team:
                exact_matches += 1
            else:
                diffs.append(("MISMATCH", g, p))
        elif g is not None:
            fn += 1
            diffs.append(("MISS_GT", g, None))
        else:
            fp += 1
            diffs.append(("EXTRA_PRED", None, p))

    n_gt, n_pred = len(gt), len(pred)
    # Throw-sequence alignment metrics (paired / predicted, paired / gt)
    seq_prec = paired / n_pred if n_pred else 0.0
    seq_rec = paired / n_gt if n_gt else 0.0
    seq_f1 = (2 * seq_prec * seq_rec / (seq_prec + seq_rec)) if (seq_prec + seq_rec) else 0.0

    # Exact (team+)outcome match metrics
    ex_prec = exact_matches / n_pred if n_pred else 0.0
    ex_rec = exact_matches / n_gt if n_gt else 0.0
    ex_f1 = (2 * ex_prec * ex_rec / (ex_prec + ex_rec)) if (ex_prec + ex_rec) else 0.0
    out_match_pct = (100.0 * exact_matches / paired) if paired else 0.0

    return {
        "mode": "team+outcome" if effective_use_team else "outcome-only",
        "gt_summary": summarize_counts(gt),
        "pred_summary": summarize_counts(pred),
        "alignment": {
            "gt_throws": n_gt,
            "pred_throws": n_pred,
            "paired_throws": paired,
            "exact_matches": exact_matches,
            "unmatched_gt": fn,
            "extra_pred": fp,
            "throw_seq_precision": round(seq_prec, 4),
            "throw_seq_recall": round(seq_rec, 4),
            "throw_seq_f1": round(seq_f1, 4),
            "exact_precision": round(ex_prec, 4),
            "exact_recall": round(ex_rec, 4),
            "exact_f1": round(ex_f1, 4),
            "outcome_match_pct": round(out_match_pct, 1),
        },
        "diffs": diffs[:max_diffs],
    }


def _parse_team_map(spec: Optional[str]) -> Optional[Dict[str, str]]:
    if not spec:
        return None
    out: Dict[str, str] = {}
    for pair in spec.split(","):
        if "=" in pair:
            k, v = pair.split("=", 1)
            out[k.strip()] = v.strip()
    return out or None


def main() -> None:
    ap = argparse.ArgumentParser(description="Sequence-level DodgeballVision evaluator")
    ap.add_argument("--gt", required=True, help="Ground-truth CSV (Gus parsed CSV or bangkok_setXX_gt.csv)")
    ap.add_argument("--pred", required=True, help="Predicted *_events.json")
    ap.add_argument("--outcome-only", action="store_true", help="Ignore team names during DP alignment")
    ap.add_argument("--team-map", default=None, help="Optional comma-separated k=v team rename map")
    ap.add_argument("--out-json", default=None, help="Optional output JSON path")
    ap.add_argument("--max-diffs", type=int, default=25)
    args = ap.parse_args()

    tmap = _parse_team_map(args.team_map)
    gt = load_gt_sequence(Path(args.gt), team_map=tmap)
    pred = load_pred_sequence(Path(args.pred), team_map=tmap)
    res = evaluate_sequence(gt, pred, use_team=not args.outcome_only, max_diffs=args.max_diffs)

    gs, ps, al = res["gt_summary"], res["pred_summary"], res["alignment"]
    print(f"=== Sequence Evaluation ({res['mode']}) ===")
    print(f"GT   : throws={gs['throws']} hits={gs['hits']} miss={gs['misses']} blk={gs['blocks']} cat={gs['catches']} hit%={gs['hit_rate_pct']:.1f}%")
    print(f"PRED : throws={ps['throws']} hits={ps['hits']} miss={ps['misses']} blk={ps['blocks']} cat={ps['catches']} hit%={ps['hit_rate_pct']:.1f}%")
    if gs["by_team"]:
        print("GT by team  :", gs["by_team"])
    if ps["by_team"]:
        print("PRED by team:", ps["by_team"])
    print(
        f"Throw-Seq Alignment: paired={al['paired_throws']}/{al['gt_throws']} (pred {al['pred_throws']}) | "
        f"P={al['throw_seq_precision']:.3f} R={al['throw_seq_recall']:.3f} F1={al['throw_seq_f1']:.3f}"
    )
    print(
        f"Exact Match ({res['mode']}): {al['exact_matches']}/{al['paired_throws']} ({al['outcome_match_pct']:.1f}%) | "
        f"P={al['exact_precision']:.3f} R={al['exact_recall']:.3f} F1={al['exact_f1']:.3f}"
    )
    if res["diffs"]:
        print(f"\nAligned Diffs (showing up to {args.max_diffs}):")
        for kind, g, p in res["diffs"]:
            g_str = f"GT[{g['idx']}:{g['team']}:{g['outcome']} {g['thrower']}->{g['target']}]" if g else "GT[—]"
            p_str = f"PR[{p['idx']}:{p['team']}:{p['outcome']} {p['thrower']}->{p['target']}]" if p else "PR[—]"
            print(f"  {kind:10s} | {g_str:45s} | {p_str}")

    if args.out_json:
        serial = {
            **res,
            "diffs": [{"kind": k, "gt": g, "pred": p} for k, g, p in res["diffs"]],
        }
        Path(args.out_json).write_text(json.dumps(serial, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
