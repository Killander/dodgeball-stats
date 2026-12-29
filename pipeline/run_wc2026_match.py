#!/usr/bin/env python3
"""Generalized multi-match runner for WDBF WC 2026 Bangkok Tier A Foam (and future Cloth) matches.

Reads a match manifest JSON, runs Stage 1 (Player Pose + Neural ReID), Stage 1b (Squad-level
RapidOCR discovery + bijective Viterbi re-anchoring whenever Sweden is on the near court),
Stage 2 (match-specific YOLO ball model + 3-tier ByteTrack + motion proposals), Stage 3
(Peak-Cone Throw + WDBF Conservation Viterbi), and optional Stage 4 (1080p overlay MP4 render).
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path
from typing import Dict, List

from ball_tracker import detect_and_track_balls
from event_analyzer import analyze_events
from jersey_ocr import reanchor_near_player_ids
from paths import resolve_manifest_entry
from player_tracker import run_player_tracking
from render_debug_video import render_verification_video

V2_DIR = Path(__file__).resolve().parent
DEFAULT_MANIFEST = V2_DIR / "configs" / "wc2026_tier_a_foam_manifest.json"
ROSTERS_WC2026 = V2_DIR / "configs" / "wc2026_sweden_rosters.json"


def build_dynamic_set_roster(match_entry: dict, set_info: dict, out_path: Path) -> Path:
    sn = int(set_info["set_num"])
    near_team = set_info["near_team"]
    far_team = set_info["far_team"]
    opp = match_entry["team_b"]
    opp_col = match_entry.get("opponent_jersey_color", "white")
    opp_bgr = match_entry.get("opponent_color_bgr", [240, 240, 240])

    def team_style(t: str) -> tuple[str, list[int], str]:
        if t == "Sweden":
            return "yellow", [40, 210, 255], "SWE"
        return opp_col, opp_bgr, opp.upper()[:3].replace(" ", "")

    nc, nbgr, npref = team_style(near_team)
    fc, fbgr, fpref = team_style(far_team)

    cfg = {
        "video_name": f"{match_entry['match_id']}_set{sn:02d}",
        "init_frame_sec": set_info["init_sec"],
        "set_start_sec": set_info["rush_sec"],
        "teams": {
            near_team: {
                "side": "near",
                "jersey_color": nc,
                "color_bgr": nbgr,
                "players": [
                    {"id": f"N{i+1}", "name": f"{npref}-N{i+1}", "jersey": "", "init_order_lr": i}
                    for i in range(6)
                ],
            },
            far_team: {
                "side": "far",
                "jersey_color": fc,
                "color_bgr": fbgr,
                "players": [
                    {"id": f"F{i+1}", "name": f"{fpref}-F{i+1}", "jersey": "", "init_order_lr": i}
                    for i in range(6)
                ],
            },
        },
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(cfg, indent=2) + "\n")
    return out_path


def aggregate_match_dir(match_entry: dict, sets_cfg: List[dict], out_dir: Path) -> dict:
    team_a = match_entry["team_a"]
    team_b = match_entry["team_b"]
    team_tot = {
        team_a: {"throws": 0, "hits": 0, "blocks_made": 0, "catches_made": 0, "misses": 0},
        team_b: {"throws": 0, "hits": 0, "blocks_made": 0, "catches_made": 0, "misses": 0},
    }
    player_tot: Dict[tuple[str, str], dict] = {}
    per_set = []
    all_events = []
    tot_vh = 0
    tot_um = 0
    swe_near_sets = 0
    swe_ocr_named_slots = 0

    for s in sets_cfg:
        sn = int(s["set_num"])
        ev_p = out_dir / f"set{sn:02d}_events.json"
        if not ev_p.exists():
            continue
        ed = json.loads(ev_p.read_text())
        p_p = out_dir / f"set{sn:02d}_players.json"
        if s["near_team"] == "Sweden" and p_p.exists():
            swe_near_sets += 1
            pd = json.loads(p_p.read_text())
            for pid, pinfo in pd.get("players", {}).items():
                if pid.startswith("N") and str(pinfo.get("jersey", "")).strip():
                    swe_ocr_named_slots += 1

        vh = len(ed.get("viterbi_hits", []))
        um = len(ed.get("unmatched_viterbi_hits", []))
        tot_vh += vh
        tot_um += um

        row = {
            "set_num": sn,
            "half": s["half"],
            "near_team": s["near_team"],
            "duration_sec": s["duration_sec"],
            "viterbi_hits": vh,
            "viterbi_matched": vh - um,
        }
        for t in (team_a, team_b):
            st = ed.get("team_stats", {}).get(t, {})
            for k in ("throws", "hits", "blocks_made", "catches_made", "misses"):
                team_tot[t][k] += int(st.get(k, 0))
            row[f"{t}_throws"] = int(st.get("throws", 0))
            row[f"{t}_hits"] = int(st.get("hits", 0))
            row[f"{t}_blocks"] = int(st.get("blocks_made", 0))
            row[f"{t}_catches"] = int(st.get("catches_made", 0))
        per_set.append(row)

        for ps in ed.get("player_stats", []):
            key = (ps["team"], ps["name"])
            if key not in player_tot:
                player_tot[key] = {
                    "team": ps["team"], "name": ps["name"], "sets_played": 0,
                    "throws": 0, "hits": 0, "blocks_against": 0, "caught_out": 0, "misses": 0,
                }
            player_tot[key]["sets_played"] += 1
            for k in ("throws", "hits", "blocks_against", "caught_out", "misses"):
                player_tot[key][k] += int(ps.get(k, 0))

        for ev in ed.get("events", []):
            ec = dict(ev)
            ec["set_num"] = sn
            ec["half"] = s["half"]
            all_events.append(ec)

    for t in (team_a, team_b):
        th = team_tot[t]["throws"]
        team_tot[t]["hit_rate"] = round(team_tot[t]["hits"] / th, 3) if th > 0 else 0.0

    plist = []
    for p in player_tot.values():
        p["hit_rate"] = round(p["hits"] / p["throws"], 3) if p["throws"] > 0 else 0.0
        plist.append(p)
    plist.sort(key=lambda x: (x["team"], -x["throws"], -x["hits"]))

    v_ratio = round((tot_vh - tot_um) / tot_vh, 3) if tot_vh > 0 else 0.0
    ocr_cov = round(swe_ocr_named_slots / max(1, swe_near_sets * 6), 3) if swe_near_sets > 0 else 0.0

    summary = {
        "match_id": match_entry["match_id"],
        "match": f"{match_entry['tournament']} — {match_entry['division_label']}: {team_a} vs {team_b}",
        "sets_processed": [r["set_num"] for r in per_set],
        "sets_total_in_cfg": len(sets_cfg),
        "team_totals": team_tot,
        "viterbi_hits": tot_vh,
        "viterbi_matched": tot_vh - tot_um,
        "viterbi_match_ratio": v_ratio,
        "sweden_near_sets": swe_near_sets,
        "sweden_ocr_named_slots": swe_ocr_named_slots,
        "sweden_ocr_coverage": ocr_cov,
        "per_set": per_set,
        "player_totals": plist,
        "total_events": len(all_events),
    }
    (out_dir / "match_summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    with (out_dir / "all_events.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["Set", "Half", "Time_Sec", "MM:SS", "Team", "Thrower", "Target", "Result", "Peak_Speed_mps", "Notes"])
        for ev in all_events:
            t = ev["time_sec"]
            mmss = f"{int(t // 60):02d}:{int(t % 60):02d}"
            w.writerow([ev["set_num"], ev["half"], f"{t:.2f}", mmss, ev["team"], ev["thrower"], ev["target"], ev["result"], ev["peak_speed_mps"], ev["notes"]])

    # Compact MATCH_REPORT.md
    lines = [
        f"# {summary['match']}",
        "",
        f"- **Sets processed:** `{len(per_set)}/{len(sets_cfg)}` | **Total events:** `{len(all_events)}`",
        f"- **Viterbi matched:** `{tot_vh - tot_um}/{tot_vh}` (`{v_ratio*100:.1f}%`)",
        f"- **Auto-OCR Sweden near-court IDs:** `{swe_ocr_named_slots}/{swe_near_sets*6}` (`{ocr_cov*100:.1f}%`)",
        "",
        "| Team | Throws | Hits | Hit Rate | Blocks Made | Catches Made |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for t in (team_a, team_b):
        st = team_tot[t]
        lines.append(f"| **{t}** | {st['throws']} | {st['hits']} | {st['hit_rate']*100:.1f}% | {st['blocks_made']} | {st['catches_made']} |")
    (out_dir / "MATCH_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return summary


def run_single_match(
    match_entry: dict,
    swe_rosters: dict,
    target_set_nums: set[int] | None,
    pose_model: str,
    jersey_ocr: bool,
    skip_existing: bool,
    render: bool,
    analyze_only: bool,
) -> dict:
    match_entry = resolve_manifest_entry(match_entry)
    mid = match_entry["match_id"]
    out_dir = Path(match_entry["outputs_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    sets_cfg = json.loads(Path(match_entry["sets_json"]).read_text())
    video_path = match_entry["video_path"]
    court_json = match_entry["court_json"]
    ball_model = match_entry["ball_model"]
    div_id = match_entry["division"]
    swe_squad = swe_rosters.get("divisions", {}).get(div_id, {}).get("by_jersey", {})
    if div_id.startswith("foam-"):
        aliases = {"BROWALL": "94", "LINDSKOG": "94"}
    elif div_id == "cloth-mixed":
        aliases = {
            "CHEGINI": "52", "EMILIA": "52",
            "ERIKSSON": "72", "LINA": "72",
            "UGGLA": "86", "SIGRID": "86",
            "PICASSO": "2", "SANTI": "2",
        }
    else:
        aliases = None

    print(f"\n{'='*76}")
    print(f"MATCH: {mid} ({match_entry['division_label']}: {match_entry['team_a']} vs {match_entry['team_b']})")
    print(f"Video: {Path(video_path).name} | Sets: {len(sets_cfg)} | Ball Model: {Path(ball_model).parent.parent.name}")
    print(f"{'='*76}", flush=True)

    for s in sets_cfg:
        sn = int(s["set_num"])
        if target_set_nums and sn not in target_set_nums:
            continue
        t_s = time.time()
        roster_p = out_dir / f"set{sn:02d}_roster.json"
        players_p = out_dir / f"set{sn:02d}_players.json"
        balls_p = out_dir / f"set{sn:02d}_balls.json"
        events_p = out_dir / f"set{sn:02d}_events.json"
        mp4_p = out_dir / f"set{sn:02d}_verified.mp4"

        if not roster_p.exists() or not skip_existing:
            build_dynamic_set_roster(match_entry, s, roster_p)

        print(f"\n--- [{mid}] Set {sn:02d} (H{s['half']}, {s['start_sec']}..{s['end_sec']}s, near={s['near_team']}) ---", flush=True)

        if not analyze_only:
            if not (skip_existing and players_p.exists()):
                run_player_tracking(
                    video_path, court_json, roster_p, players_p,
                    step_frames=2, model_name=pose_model, imgsz=1600,
                    start_sec=float(s["start_sec"]), end_sec=float(s["end_sec"]),
                )
                if jersey_ocr and s["near_team"] == "Sweden" and swe_squad:
                    reanchor_near_player_ids(
                        video_path, players_p, players_p,
                        sample_interval_sec=1.0, verbose=True,
                        squad_roster=swe_squad, surname_aliases=aliases,
                    )
            else:
                print("  Stage 1: skipped (exists)")

            if not (skip_existing and balls_p.exists()):
                detect_and_track_balls(
                    video_path, ball_model, balls_p,
                    imgsz=1280, conf=0.25, batch_size=8,
                    start_sec=float(s["start_sec"]), end_sec=float(s["end_sec"]),
                    court_json=court_json, players_json=players_p if players_p.exists() else None,
                )
            else:
                print("  Stage 2: skipped (exists)")

        if not (skip_existing and events_p.exists() and not analyze_only):
            res = analyze_events(court_json, players_p, balls_p, events_p, set_start_sec=float(s["rush_sec"]))
            ta, tb = match_entry["team_a"], match_entry["team_b"]
            sa, sb = res["team_stats"].get(ta, {}), res["team_stats"].get(tb, {})
            vh = len(res.get("viterbi_hits", []))
            um = len(res.get("unmatched_viterbi_hits", []))
            print(
                f"  Stage 3: {ta} {sa.get('hits',0)}/{sa.get('throws',0)}H B:{sa.get('blocks_made',0)} C:{sa.get('catches_made',0)} | "
                f"{tb} {sb.get('hits',0)}/{sb.get('throws',0)}H B:{sb.get('blocks_made',0)} C:{sb.get('catches_made',0)} | "
                f"Viterbi {vh-um}/{vh}",
                flush=True,
            )
        else:
            print("  Stage 3: skipped (exists)")

        if render:
            if not (skip_existing and mp4_p.exists()):
                render_verification_video(
                    video_path, court_json, players_p, balls_p, events_p, mp4_p,
                    start_sec=float(s["start_sec"]), end_sec=float(s["end_sec"]),
                )
            else:
                print("  Stage 4 render: skipped (exists)")

        print(f"  Set {sn:02d} done in {time.time() - t_s:.1f}s", flush=True)

    summary = aggregate_match_dir(match_entry, sets_cfg, out_dir)
    print(f"\n>>> Match {mid} summary: {summary['team_totals']} | Viterbi {summary['viterbi_matched']}/{summary['viterbi_hits']} | OCR SWE {summary['sweden_ocr_coverage']*100:.1f}%", flush=True)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default=str(DEFAULT_MANIFEST))
    ap.add_argument("--match", default="all_new", help="Match ID or 'all_new' (skips done_v2.3)")
    ap.add_argument("--sets", default="all", help="Comma-separated set numbers or 'all'")
    ap.add_argument("--pose-model", default=str(V2_DIR / "models" / "yolo11m-pose.pt"))
    ap.add_argument("--jersey-ocr", action="store_true")
    ap.add_argument("--skip-existing", action="store_true")
    ap.add_argument("--render", action="store_true")
    ap.add_argument("--analyze-only", action="store_true")
    args = ap.parse_args()

    manifest = json.loads(Path(args.manifest).read_text())
    swe_rosters = json.loads(ROSTERS_WC2026.read_text())
    target_sets = None if args.sets.lower() == "all" else {int(x.strip()) for x in args.sets.split(",") if x.strip()}

    if args.match == "all_new":
        selected = [m for m in manifest if m.get("status") != "done_v2.3"]
    else:
        selected = [m for m in manifest if m["match_id"] == args.match]
        if not selected:
            raise SystemExit(f"Match ID not found in manifest: {args.match}")

    t_all = time.time()
    for m in selected:
        run_single_match(
            m, swe_rosters, target_sets, args.pose_model,
            args.jersey_ocr, args.skip_existing, args.render, args.analyze_only,
        )
    print(f"\n=== ALL SELECTED MATCHES FINISHED in {(time.time() - t_all)/60.0:.1f} min ===")


if __name__ == "__main__":
    main()
