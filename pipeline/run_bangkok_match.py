"""Multi-set match runner & box-score aggregator for WDBF WC 2026 Bangkok: Sweden vs England.

Runs DodgeballVision v2 cleanly across selected sets (or all 12 sets) of the 48.7-minute match:
  1. Generates per-set roster configs with exact side swap (Half 1: England near / Sweden far;
     Half 2: Sweden near / England far) and verified near-side player names & jerseys.
  2. Extracts fast lossless stream-copied set clips (-c copy) if desired or runs direct windowed
     tracking with Stage 1 (Player/Pose + Neural ReID), Stage 2 (Multi-gym 60fps Ball Tracker),
     and Stage 3 (Throw + Hit / Block / Catch classifier with pause_windows for timeouts).
  3. Aggregates per-set and full-match team & per-player box scores to JSON + CSV.
"""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import time
from collections import defaultdict
from pathlib import Path
from typing import List

import imageio_ffmpeg

from ball_tracker import detect_and_track_balls
from event_analyzer import analyze_events
from jersey_ocr import reanchor_near_player_ids
from player_tracker import run_player_tracking
from render_debug_video import render_verification_video


def build_set_roster(set_info: dict, rosters_cfg: dict, out_path: Path) -> Path:
    snum = str(set_info["set_num"])
    near_team = set_info["near_team"]
    far_team = set_info["far_team"]

    near_lineup = rosters_cfg["set_near_lineups"].get(snum, [])
    if len(near_lineup) != 6:
        near_lineup = [{"name": f"{near_team[:3].upper()}-{i+1}", "jersey": ""} for i in range(6)]
    far_prefix = "SWE" if far_team == "Sweden" else "ENG"
    far_lineup = [{"name": f"{far_prefix}-F{i+1}", "jersey": ""} for i in range(6)]

    def team_color(t: str) -> tuple[str, list[int]]:
        if t == "Sweden":
            return "yellow", [40, 210, 255]
        return "white", [240, 240, 240]

    nc, nbgr = team_color(near_team)
    fc, fbgr = team_color(far_team)

    cfg = {
        "video_name": f"bangkok_swe_eng_set{snum}",
        "init_frame_sec": set_info["init_sec"],
        "set_start_sec": set_info["rush_sec"],
        "teams": {
            near_team: {
                "side": "near",
                "jersey_color": nc,
                "color_bgr": nbgr,
                "players": [
                    {"id": f"N{i+1}", "name": p["name"], "jersey": p.get("jersey", ""), "init_order_lr": i}
                    for i, p in enumerate(near_lineup)
                ],
            },
            far_team: {
                "side": "far",
                "jersey_color": fc,
                "color_bgr": fbgr,
                "players": [
                    {"id": f"F{i+1}", "name": p["name"], "jersey": p.get("jersey", ""), "init_order_lr": i}
                    for i, p in enumerate(far_lineup)
                ],
            },
        },
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(cfg, indent=2) + "\n")
    return out_path


def aggregate_match(out_dir: Path, sets_cfg: list[dict], run_set_nums: list[int]) -> dict:
    team_tot = {
        "Sweden": {"throws": 0, "hits": 0, "blocks_made": 0, "catches_made": 0, "misses": 0},
        "England": {"throws": 0, "hits": 0, "blocks_made": 0, "catches_made": 0, "misses": 0},
    }
    player_tot: dict[tuple[str, str], dict] = {}
    per_set_rows = []
    all_events = []

    for s in sets_cfg:
        sn = s["set_num"]
        ev_p = out_dir / f"set{sn:02d}_events.json"
        if not ev_p.exists():
            continue
        ed = json.loads(ev_p.read_text())
        row = {"set_num": sn, "half": s["half"], "near_team": s["near_team"], "duration_sec": s["duration_sec"]}
        for t in ("Sweden", "England"):
            st = ed["team_stats"].get(t, {})
            for k in ("throws", "hits", "blocks_made", "catches_made", "misses"):
                team_tot[t][k] += int(st.get(k, 0))
            row[f"{t}_throws"] = int(st.get("throws", 0))
            row[f"{t}_hits"] = int(st.get("hits", 0))
            row[f"{t}_blocks"] = int(st.get("blocks_made", 0))
            row[f"{t}_catches"] = int(st.get("catches_made", 0))
        per_set_rows.append(row)

        for ps in ed["player_stats"]:
            key = (ps["team"], ps["name"])
            if key not in player_tot:
                player_tot[key] = {
                    "team": ps["team"], "name": ps["name"], "sets_played": 0,
                    "throws": 0, "hits": 0, "blocks_against": 0, "caught_out": 0, "misses": 0,
                }
            player_tot[key]["sets_played"] += 1
            for k in ("throws", "hits", "blocks_against", "caught_out", "misses"):
                player_tot[key][k] += int(ps.get(k, 0))

        for ev in ed["events"]:
            ev_copy = dict(ev)
            ev_copy["set_num"] = sn
            ev_copy["half"] = s["half"]
            all_events.append(ev_copy)

    for t in ("Sweden", "England"):
        th = team_tot[t]["throws"]
        team_tot[t]["hit_rate"] = round(team_tot[t]["hits"] / th, 3) if th > 0 else 0.0

    plist = []
    for p in player_tot.values():
        p["hit_rate"] = round(p["hits"] / p["throws"], 3) if p["throws"] > 0 else 0.0
        plist.append(p)
    plist.sort(key=lambda x: (x["team"], -x["throws"], -x["hits"]))

    summary = {
        "match": "WDBF WC 2026 Bangkok — Foam Men: Sweden vs England",
        "sets_processed": [r["set_num"] for r in per_set_rows],
        "team_totals": team_tot,
        "per_set": per_set_rows,
        "player_totals": plist,
        "total_events": len(all_events),
    }
    (out_dir / "match_summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    with open(out_dir / "all_events.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["Set", "Half", "Time_Sec", "MM:SS", "Team", "Thrower", "Target", "Result", "Peak_Speed_mps", "Notes"])
        for ev in all_events:
            t = ev["time_sec"]
            mmss = f"{int(t // 60):02d}:{int(t % 60):02d}"
            w.writerow([ev["set_num"], ev["half"], f"{t:.2f}", mmss, ev["team"], ev["thrower"], ev["target"], ev["result"], ev["peak_speed_mps"], ev["notes"]])

    return summary


def main() -> None:
    v2 = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", default="all", help="Comma-separated set numbers (e.g. '5' or '1,5,8') or 'all'")
    ap.add_argument("--ball-model", default=str(v2 / "runs/dodgeball_yolo11s_1280_v2_multigym/weights/best.pt"))
    ap.add_argument("--pose-model", default=str(v2 / "models/yolo11m-pose.pt"))
    ap.add_argument("--out-dir", default=str(v2 / "outputs/bangkok_swe_eng"))
    ap.add_argument("--render-sets", default="", help="Comma-separated set numbers to render 1080p annotated videos")
    ap.add_argument("--skip-existing", action="store_true", help="Skip Stage 1/2 if players/balls JSON already exists")
    ap.add_argument("--analyze-only", action="store_true", help="Only re-run Stage 3 & aggregation")
    ap.add_argument("--jersey-ocr", action="store_true", help="Run RapidOCR jersey re-anchoring on near-court players")
    args = ap.parse_args()

    sets_cfg = json.loads((v2 / "configs/bangkok_swe_eng_sets.json").read_text())
    rosters_cfg = json.loads((v2 / "configs/bangkok_rosters.json").read_text())
    video_path = rosters_cfg["video_path"]
    court_json = rosters_cfg["court_json"]
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.sets.lower() == "all":
        target_sets = [s["set_num"] for s in sets_cfg]
    else:
        target_sets = [int(x.strip()) for x in args.sets.split(",") if x.strip()]
    render_set_nums = {int(x.strip()) for x in args.render_sets.split(",") if x.strip()}

    t_all = time.time()
    for s in sets_cfg:
        sn = s["set_num"]
        if sn not in target_sets:
            continue
        print(f"\n{'='*72}\nBANGKOK SET {sn:02d} (Half {s['half']} | Near={s['near_team']} Far={s['far_team']} | {s['start_sec']}s..{s['end_sec']}s)\n{'='*72}")
        roster_p = build_set_roster(s, rosters_cfg, out_dir / f"set{sn:02d}_roster.json")
        players_p = out_dir / f"set{sn:02d}_players.json"
        balls_p = out_dir / f"set{sn:02d}_balls.json"
        events_p = out_dir / f"set{sn:02d}_events.json"

        if not args.analyze_only:
            if not (args.skip_existing and players_p.exists()):
                run_player_tracking(
                    video_path, court_json, roster_p, players_p,
                    step_frames=3, model_name=args.pose_model, imgsz=1600,
                    start_sec=s["start_sec"], end_sec=s["end_sec"],
                )
                if args.jersey_ocr:
                    reanchor_near_player_ids(video_path, players_p)
            if not (args.skip_existing and balls_p.exists()):
                detect_and_track_balls(
                    video_path, args.ball_model, balls_p,
                    imgsz=1280, conf=0.25, batch_size=8,
                    start_sec=s["start_sec"], end_sec=s["end_sec"],
                    court_json=court_json,
                    players_json=players_p,
                )

        pauses = [tuple(s["timeout_sec"])] if "timeout_sec" in s else None
        res = analyze_events(
            court_json, players_p, balls_p, events_p,
            set_start_sec=s["rush_sec"],
            pause_windows=pauses,
        )
        for t in ("Sweden", "England"):
            st = res["team_stats"][t]
            print(
                f"  Set {sn:02d} {t:8s}: {st['hits']:2d} Hits / {st['throws']:2d} Throws "
                f"({st['hit_rate']*100:5.1f}%) | Blk:{st['blocks_made']:2d} | Cat:{st['catches_made']:2d}"
            )

        if sn in render_set_nums:
            render_verification_video(
                video_path, court_json, players_p, balls_p, events_p,
                out_dir / f"set{sn:02d}_verified.mp4",
                start_sec=s["start_sec"], end_sec=s["end_sec"],
            )

    summary = aggregate_match(out_dir, sets_cfg, target_sets)
    print(f"\n{'='*72}\nMATCH SUMMARY ({len(summary['sets_processed'])} sets processed in {time.time() - t_all:.1f}s)\n{'='*72}")
    for t in ("Sweden", "England"):
        st = summary["team_totals"][t]
        print(
            f"  {t:8s}: {st['hits']:3d} Hits / {st['throws']:3d} Throws ({st['hit_rate']*100:5.1f}%) | "
            f"Blocks Made: {st['blocks_made']:2d} | Catches Made: {st['catches_made']:2d}"
        )


if __name__ == "__main__":
    main()
