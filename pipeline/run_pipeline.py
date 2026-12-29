"""Unified CLI runner for DodgeballVision v2.

Runs Stage 1 (Player/Pose + Neural ReID), Stage 2 (60fps Custom YOLO Foam-Ball Tracker),
Stage 3 (Peak-Cone Throw Extractor + WDBF Conservation Viterbi Hit Classifier), optional
ground-truth evaluation, and optional annotated 1080p verification video rendering.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from ball_tracker import detect_and_track_balls
from eval_harness import evaluate, load_predictions_json, load_set1_ground_truth, load_v2_ground_truth
from event_analyzer import analyze_events
from jersey_ocr import reanchor_near_player_ids
from player_tracker import run_player_tracking
from render_debug_video import render_verification_video


def main() -> None:
    v2 = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser(description="DodgeballVision v2 End-to-End Pipeline")
    ap.add_argument("--video", required=True, help="Path to set video (.mp4)")
    ap.add_argument("--court", default=str(v2 / "configs/kungsholmen_court.json"))
    ap.add_argument("--roster", default=str(v2 / "configs/set1_roster.json"))
    ap.add_argument("--ball-model", default=str(v2 / "runs/dodgeball_yolo11s_1280_v2_multigym/weights/best.pt"))
    ap.add_argument("--pose-model", default=str(v2 / "models/yolo11m-pose.pt"))
    ap.add_argument("--out-dir", default=str(v2 / "outputs"))
    ap.add_argument("--prefix", default=None, help="Output filename prefix (defaults to video stem)")
    ap.add_argument("--start-sec", type=float, default=0.0, help="Window start in seconds")
    ap.add_argument("--end-sec", type=float, default=None, help="Window end in seconds")
    ap.add_argument("--set-start", type=float, default=5.5, help="Absolute seconds when throws can begin")
    ap.add_argument("--skip-players", action="store_true")
    ap.add_argument("--skip-balls", action="store_true")
    ap.add_argument("--jersey-ocr", action="store_true", help="Run RapidOCR jersey re-anchoring on near-court players")
    ap.add_argument("--render", action="store_true", help="Render annotated 1080p H.264 verification video")
    ap.add_argument("--gt-csv", default=None, help="Optional ground-truth CSV to benchmark against")
    ap.add_argument("--gt-offset", type=float, default=5.0)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    prefix = args.prefix or Path(args.video).stem

    players_json = out_dir / f"{prefix}_players.json"
    balls_json = out_dir / f"{prefix}_balls.json"
    events_json = out_dir / f"{prefix}_events.json"
    verified_mp4 = out_dir / f"{prefix}_verified.mp4"

    if not args.skip_players:
        print("\n=== Stage 1: Player Pose + Neural ReID Tracking ===")
        run_player_tracking(
            args.video, args.court, args.roster, players_json,
            step_frames=2, model_name=args.pose_model, imgsz=1600,
            start_sec=args.start_sec, end_sec=args.end_sec,
        )
        if args.jersey_ocr:
            print("\n=== Stage 1b: Near-Court Jersey-OCR Identity Anchor ===")
            reanchor_near_player_ids(args.video, players_json)

    if not args.skip_balls:
        print("\n=== Stage 2: 60fps Hybrid YOLO + Motion Foam-Ball Tracking ===")
        detect_and_track_balls(
            args.video, args.ball_model, balls_json,
            imgsz=1280, conf=0.25, batch_size=8,
            start_sec=args.start_sec, end_sec=args.end_sec,
            court_json=args.court,
            players_json=players_json if players_json.exists() else None,
        )

    print("\n=== Stage 3: Throw Extraction & WDBF Conservation Classifier (Hits/Blocks/Catches) ===")
    res = analyze_events(args.court, players_json, balls_json, events_json, set_start_sec=args.set_start)
    print(f"\nSaved event log: {events_json} and {events_json.with_suffix('.csv')}")
    print("\n--- TEAM SUMMARY ---")
    for team, st in res["team_stats"].items():
        print(
            f"  {team:8s}: {st['hits']:2d} Hits / {st['throws']:2d} Throws ({st['hit_rate']*100:5.1f}% Hit Rate) | "
            f"Blocks Made: {st['blocks_made']:2d} | Catches Made: {st['catches_made']:2d}"
        )
    print("\n--- PLAYER SUMMARY ---")
    for ps in sorted(res["player_stats"], key=lambda x: (x["team"], -x["throws"], -x["hits"])):
        if ps["throws"] > 0:
            print(
                f"  {ps['team']:8s} {ps['name']:14s}: "
                f"{ps['hits']:2d} H / {ps['throws']:2d} T ({ps['hit_rate']*100:5.1f}%) | "
                f"Blocked: {ps['blocks_against']} | Caught: {ps['caught_out']}"
            )

    if args.gt_csv:
        if "Time_Sec" in Path(args.gt_csv).read_text(encoding="utf-8").splitlines()[0]:
            gt_ev = load_v2_ground_truth(args.gt_csv)
        else:
            gt_ev = load_set1_ground_truth(args.gt_csv, offset_sec=args.gt_offset)
        pred_ev = load_predictions_json(events_json)
        evaluate(gt_ev, pred_ev, time_tol_sec=2.5, verbose=True)

    if args.render:
        print("\n=== Stage 4: Rendering Annotated Verification Video ===")
        render_verification_video(
            args.video, args.court, players_json, balls_json, events_json, verified_mp4,
            start_sec=args.start_sec, end_sec=args.end_sec,
        )


if __name__ == "__main__":
    main()
