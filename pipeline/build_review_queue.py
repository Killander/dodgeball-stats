"""Build a portable Human-in-the-Loop Review Queue JSON for a DodgeballVision v2.3 match.

Generates:
  1. Pre-set focus-team (Sweden) lineup cards with zoomed, numbered (1..6) rush-line crops
     embedded as base64 JPEGs (empty dropdowns for unverified far-court sets, pre-filled for
     OCR-verified near-court sets).
  2. High-signal flagged uncertain moments:
     - All `unmatched_viterbi_hits` (confirmed player walk-offs with no matched throw)
     - Ambiguous thrower/target identities on Hit/Catch events (e.g., defender ties)
     - Borderline Miss outcomes with rebound/deflection right on a defender
     - Far-side focus-team Hit/Catch plays with prior track crossovers (for Half-1 verification)

Output is a single portable JSON file ready to load in Video Voice Annotator (Linux or Windows).

Usage:
  python3 pipeline/build_review_queue.py
"""
from __future__ import annotations

import base64
import json
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

V2_DIR = Path(__file__).resolve().parent


def fmt_mmss(sec: float) -> str:
    s = max(0, int(sec))
    return f"{s // 60:02d}:{s % 60:02d}"


def detect_side_crossovers(players_json: dict, side_prefix: str, dist_m: float = 1.15) -> dict[str, list[float]]:
    """Return earliest timestamp when each track on `side_prefix` crossed within `dist_m` of a teammate."""
    tracks = {
        pid: p.get("history", [])
        for pid, p in players_json.get("players", {}).items()
        if pid.startswith(side_prefix)
    }
    # Index by frame
    by_frame: dict[int, list[tuple[str, float, float, float]]] = {}
    for pid, hist in tracks.items():
        for h in hist:
            if h.get("status") != "in" or "x_m" not in h or "y_m" not in h:
                continue
            f = int(h["f"])
            by_frame.setdefault(f, []).append((pid, float(h["t"]), float(h["x_m"]), float(h["y_m"])))

    crossings: dict[str, list[float]] = {pid: [] for pid in tracks}
    for _f, pts in sorted(by_frame.items()):
        n = len(pts)
        for i in range(n):
            p1, t1, x1, y1 = pts[i]
            for j in range(i + 1, n):
                p2, _t2, x2, y2 = pts[j]
                if ((x1 - x2) ** 2 + (y1 - y2) ** 2) ** 0.5 <= dist_m:
                    if not crossings[p1] or t1 - crossings[p1][-1] > 4.0:
                        crossings[p1].append(t1)
                    if not crossings[p2] or t1 - crossings[p2][-1] > 4.0:
                        crossings[p2].append(t1)
    return crossings


def render_lineup_crop_data_url(
    cap: cv2.VideoCapture,
    init_frame: int,
    slot_boxes: list[tuple[str, list[float], str]],
    is_far: bool,
    save_debug_path: Path | None = None,
) -> str:
    """Grab `init_frame`, zoom cleanly onto the 6 players, draw crisp 1..6 badges, return base64 JPEG URL."""
    cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, init_frame))
    ok, frame = cap.read()
    if not ok or frame is None:
        return ""
    fh, fw = frame.shape[:2]

    valid_boxes = [b for _slot, b, _lbl in slot_boxes if b and len(b) == 4]
    if valid_boxes:
        x1 = min(b[0] for b in valid_boxes)
        y1 = min(b[1] for b in valid_boxes)
        x2 = max(b[2] for b in valid_boxes)
        y2 = max(b[3] for b in valid_boxes)
        pad_x = 130 if is_far else 150
        pad_top = 85 if is_far else 110
        pad_bot = 65 if is_far else 80
        cx1 = max(0, int(x1 - pad_x))
        cy1 = max(0, int(y1 - pad_top))
        cx2 = min(fw, int(x2 + pad_x))
        cy2 = min(fh, int(y2 + pad_bot))
    else:
        cx1, cy1, cx2, cy2 = 0, 0, fw, fh

    crop = frame[cy1:cy2, cx1:cx2].copy()
    ch, cw = crop.shape[:2]
    # Upscale far-court crops cleanly so players are large and readable
    target_w = 1040
    scale = target_w / max(1, cw)
    if is_far:
        scale = min(2.4, max(1.6, scale))
    else:
        scale = min(1.25, max(0.85, scale))
    out_w = int(round(cw * scale))
    out_h = int(round(ch * scale))
    vis = cv2.resize(crop, (out_w, out_h), interpolation=cv2.INTER_CUBIC if scale > 1.0 else cv2.INTER_AREA)

    # Sort slot boxes left-to-right by center X so badge numbers 1..6 always go left-to-right visually
    for idx, (slot, b, suggested) in enumerate(slot_boxes, start=1):
        if not b or len(b) != 4:
            continue
        bx1 = int(round((b[0] - cx1) * scale))
        by1 = int(round((b[1] - cy1) * scale))
        bx2 = int(round((b[2] - cx1) * scale))
        by2 = int(round((b[3] - cy1) * scale))

        color = (0, 215, 255)  # bright Sweden gold/amber in BGR
        cv2.rectangle(vis, (bx1, by1), (bx2, by2), color, 2, cv2.LINE_AA)

        # Alternating vertical offset slightly if two players are super close horizontally
        badge_y = max(30, by1 - (34 if idx % 2 == 1 else 14))
        badge_x = max(8, (bx1 + bx2) // 2 - 14)
        tag = f"{idx}" if not suggested else f"{idx}:{suggested}"
        (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.62, 2)
        bg_x1 = max(2, min(out_w - tw - 12, badge_x - 4))
        bg_y1 = max(2, badge_y - th - 6)
        cv2.rectangle(vis, (bg_x1, bg_y1), (bg_x1 + tw + 10, bg_y1 + th + 10), (15, 23, 42), -1)
        cv2.rectangle(vis, (bg_x1, bg_y1), (bg_x1 + tw + 10, bg_y1 + th + 10), color, 2)
        cv2.putText(
            vis,
            tag,
            (bg_x1 + 5, bg_y1 + th + 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.62,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

    if save_debug_path is not None:
        save_debug_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(save_debug_path), vis, [int(cv2.IMWRITE_JPEG_QUALITY), 88])

    ok_enc, buf = cv2.imencode(".jpg", vis, [int(cv2.IMWRITE_JPEG_QUALITY), 84])
    if not ok_enc:
        return ""
    b64 = base64.b64encode(buf.tobytes()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def build_review_queue(
    match_id: str,
    match_title: str,
    video_path: Path,
    sets_cfg: list[dict],
    out_v2: Path,
    squad_map: dict[str, str],
    opp_roster_map: dict[str, str] | None = None,
    near_lineups_cfg: dict[str, list[dict]] | None = None,
    out_path: Path | None = None,
    focus_team: str = "Sweden",
) -> Path:
    roster = [
        {"jersey": str(j), "name": name}
        for j, name in sorted(squad_map.items(), key=lambda kv: int(kv[0]) if str(kv[0]).isdigit() else 999)
    ]
    opp_map = opp_roster_map or {}
    opp_roster = [
        {"jersey": str(j), "name": name}
        for j, name in sorted(opp_map.items(), key=lambda kv: int(kv[0]) if str(kv[0]).isdigit() else 999)
    ]
    near_lineups_cfg = near_lineups_cfg or {}

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open source video: {video_path}")

    items: list[dict] = []
    preview_dir = out_v2 / "review_previews"

    for s in sets_cfg:
        sn = int(s["set_num"])
        sn_key = str(sn)
        half = int(s["half"])
        ev_file = out_v2 / f"set{sn:02d}_events.json"
        pl_file = out_v2 / f"set{sn:02d}_players.json"
        if not ev_file.exists() or not pl_file.exists():
            continue
        ed = json.loads(ev_file.read_text())
        pd = json.loads(pl_file.read_text())
        init_frame = int(pd.get("meta", {}).get("init_frame", int(float(s["start_sec"]) * 60)))
        start_s = float(s["start_sec"])
        rush_s = float(s["rush_sec"])

        swe_is_near = s["near_team"] == focus_team
        side_prefix = "N" if swe_is_near else "F"
        side_label = "near" if swe_is_near else "far"

        slot_entries = []
        near_cfg_by_name = {
            p["name"].lower(): p for p in near_lineups_cfg.get(sn_key, [])
        }
        for pid, pdata in pd.get("players", {}).items():
            if not pid.startswith(side_prefix):
                continue
            h0 = pdata["history"][0] if pdata.get("history") else {}
            bbox = h0.get("bbox")
            cx = (bbox[0] + bbox[2]) / 2.0 if bbox and len(bbox) == 4 else 0.0
            nm = str(pdata.get("name", ""))
            is_placeholder = nm.upper().startswith(("SWE-", "ENG-", "HKG-", "IND-", "ITA-", "JPN-", "PUR-", "HON-", "PUE-"))
            is_known = swe_is_near and bool(nm) and not is_placeholder
            jersey = ""
            if is_known:
                jersey = str(pdata.get("jersey") or near_cfg_by_name.get(nm.lower(), {}).get("jersey", ""))
            slot_entries.append((cx, pid, bbox, nm if is_known else "", jersey))

        slot_entries.sort(key=lambda x: x[0])

        crop_boxes = [(pid, bbox, nm) for _cx, pid, bbox, nm, _j in slot_entries]
        img_url = render_lineup_crop_data_url(
            cap,
            init_frame,
            crop_boxes,
            is_far=not swe_is_near,
            save_debug_path=preview_dir / f"set{sn:02d}_lineup.jpg",
        )

        slots_payload = []
        for idx_s, (_cx, pid, _bbox, nm, jersey) in enumerate(slot_entries, start=1):
            slots_payload.append(
                {
                    "slot": pid,
                    "boxNumber": idx_s,
                    "suggestedName": nm,
                    "suggestedJersey": jersey,
                    "confidence": "ocr_verified" if nm else "unknown",
                }
            )

        items.append(
            {
                "id": f"lineup-s{sn:02d}",
                "type": "lineup",
                "category": "Pre-Set Lineup",
                "priority": "high" if not swe_is_near else "low",
                "setNum": sn,
                "half": half,
                "side": side_label,
                "team": focus_team,
                "timeSec": round(start_s, 2),
                "clipStartSec": round(max(0.0, start_s - 1.0), 2),
                "clipEndSec": round(rush_s + 5.0, 2),
                "title": f"Set {sn:02d} — {focus_team} Starting Lineup ({'Far Side — Needs IDs' if not swe_is_near else 'Near Side — OCR Pre-filled'})",
                "question": (
                    f"Pick the 6 {focus_team} players matching boxes 1–6 (left to right). "
                    f"Click Jump & Play to watch the opening rush ({fmt_mmss(start_s)}–{fmt_mmss(rush_s + 4)}) if needed."
                    if not swe_is_near
                    else f"OCR pre-filled {focus_team}'s 6 near-court starters. Glance-check boxes 1–6 and click Confirm, or fix any swap."
                ),
                "imageDataUrl": img_url,
                "slots": slots_payload,
                "preFilled": bool(swe_is_near),
            }
        )

        # 2) Unmatched Viterbi eliminations (all 19 — highest priority!)
        for u_idx, uh in enumerate(ed.get("unmatched_viterbi_hits", []), start=1):
            t_uh = float(uh["time_sec"])
            v_team = uh.get("victim_team", "?")
            a_team = uh.get("attacker_team", "?")
            st_str = uh.get("state", "")
            items.append(
                {
                    "id": f"flag-s{sn:02d}-uh{u_idx:02d}",
                    "type": "unmatched_hit",
                    "category": "Unmatched Out",
                    "priority": "high",
                    "setNum": sn,
                    "half": half,
                    "timeSec": round(t_uh, 2),
                    "clipStartSec": round(max(start_s, t_uh - 6.0), 2),
                    "clipEndSec": round(t_uh + 4.0, 2),
                    "eventId": None,
                    "title": f"Set {sn:02d} ({fmt_mmss(t_uh)}) — Unmatched {v_team} Out {st_str}",
                    "question": (
                        f"Player count dropped ({v_team} lost a player {st_str}) around {fmt_mmss(t_uh)}, "
                        f"but no tracked throw matched it. Hold V to say who threw and who got out (or click False Alarm if nobody was out)."
                    ),
                    "aiGuess": {
                        "team": a_team,
                        "victimTeam": v_team,
                        "state": st_str,
                        "result": "Hit",
                    },
                    "quickActions": [
                        {"id": "voice_needed", "label": "Use Voice / Note"},
                        {"id": "false_alarm", "label": "False Alarm (Nobody Out)"},
                    ],
                }
            )

        # 3) Uncertain / ambiguous event flags
        crossovers = detect_side_crossovers(pd, "F") if not swe_is_near else {}
        pid_to_name = {pid: pdata.get("name", pid) for pid, pdata in pd.get("players", {}).items()}

        for ev_idx, ev in enumerate(ed["events"], start=1):
            ev_id = f"{match_id}-s{sn:02d}-e{ev_idx:02d}"
            t_ev = float(ev["time_sec"])
            res = ev["result"]
            tdists = ev.get("target_dists") or {}
            close_targets = [
                pid_to_name.get(k, k)
                for k, v in sorted(tdists.items(), key=lambda kv: kv[1])
                if float(v) <= 20.0
            ]

            flag_type = None
            category = ""
            priority = "medium"
            title = ""
            question = ""
            quick_actions = []

            if res in ("Hit", "Catch"):
                if float(ev.get("thrower_dist_px", 0.0)) > 20.0:
                    flag_type = "ambiguous_id"
                    category = "Ambiguous Thrower"
                    title = f"Set {sn:02d} ({fmt_mmss(t_ev)}) — Verify Thrower on {res}"
                    question = (
                        f"AI logged {ev['thrower']} -> {ev.get('target') or '?'} [{res}], "
                        f"but release was {ev['thrower_dist_px']:.0f} px from the matched player. "
                        f"Confirm or hold V to name the actual thrower."
                    )
                    quick_actions = [
                        {"id": "confirm_ai", "label": "AI Correct"},
                        {"id": "change_miss", "label": "Not a Hit (Miss)"},
                        {"id": "change_block", "label": "Was a Block"},
                    ]
                elif len(close_targets) >= 2 and ev["team"] != focus_team and swe_is_near:
                    flag_type = "ambiguous_id"
                    category = "Ambiguous Target"
                    alt = [c for c in close_targets if c != ev.get("target")]
                    title = f"Set {sn:02d} ({fmt_mmss(t_ev)}) — Who Got Out ({'/'.join(close_targets[:2])})?"
                    question = (
                        f"AI logged {ev['thrower']} -> {ev.get('target')} [{res}], but multiple {focus_team} "
                        f"players were right at impact ({', '.join(close_targets[:3])}). Confirm or pick who got hit."
                    )
                    quick_actions = [{"id": "confirm_ai", "label": f"Confirm {ev.get('target')}"}]
                    for c in alt[:2]:
                        quick_actions.append({"id": f"set_target:{c}", "label": f"Target was {c}"})
                    quick_actions.append({"id": "change_block", "label": "Was a Block"})
                elif not swe_is_near and ev["team"] == focus_team:
                    # Half 1 Sweden far-side Hit/Catch: check if thrower slot crossed paths earlier
                    slot = ev.get("thrower_id") or ""
                    had_cross = any(ct < t_ev for ct in crossovers.get(slot, []))
                    if had_cross:
                        flag_type = "far_crossover"
                        category = "Far-Side ID Check"
                        title = f"Set {sn:02d} ({fmt_mmss(t_ev)}) — Confirm Far-Side {focus_team} {res}"
                        question = (
                            f"Half-1 far-side {focus_team} {res} (tracked as slot {slot} -> {ev.get('target')}). "
                            f"Far tracks crossed paths earlier in the set — hold V or note which {focus_team} player threw this {res}."
                        )
                        quick_actions = [
                            {"id": "confirm_ai", "label": f"Keep Slot {slot}"},
                            {"id": "change_block", "label": "Was a Block"},
                            {"id": "change_miss", "label": "Was a Miss"},
                        ]
            elif res == "Miss":
                if float(ev.get("best_end_dist_px", 999.0)) <= 12.0 and (ev.get("deflected") or ev.get("has_rebound")):
                    flag_type = "borderline_outcome"
                    category = "Borderline Outcome"
                    title = f"Set {sn:02d} ({fmt_mmss(t_ev)}) — Miss or Block/Hit?"
                    question = (
                        f"AI called Miss on {ev['thrower']} -> {ev.get('target') or '?'}, "
                        f"but the ball deflected/rebounded right on the defender ({ev['best_end_dist_px']:.0f} px). "
                        f"Was it a Miss, Block, or Hit?"
                    )
                    quick_actions = [
                        {"id": "confirm_ai", "label": "Confirm Miss"},
                        {"id": "change_block", "label": "Change -> Block"},
                        {"id": "change_hit", "label": "Change -> Hit"},
                    ]

            if flag_type:
                items.append(
                    {
                        "id": f"flag-s{sn:02d}-e{ev_idx:02d}",
                        "type": flag_type,
                        "category": category,
                        "priority": priority,
                        "setNum": sn,
                        "half": half,
                        "timeSec": round(t_ev, 2),
                        "clipStartSec": round(max(start_s, t_ev - 2.8), 2),
                        "clipEndSec": round(float(ev.get("end_t", t_ev + 0.5)) + 2.5, 2),
                        "eventId": ev_id,
                        "title": title,
                        "question": question,
                        "aiGuess": {
                            "team": ev["team"],
                            "thrower": ev["thrower"],
                            "throwerSlot": ev.get("thrower_id"),
                            "target": ev.get("target") or "",
                            "targetSlot": ev.get("target_id"),
                            "result": res,
                            "candidates": close_targets[:3],
                        },
                        "quickActions": quick_actions,
                    }
                )

    cap.release()

    queue_payload = {
        "schema": "dodgeball-review-queue",
        "version": 1,
        "matchId": match_id,
        "matchTitle": match_title,
        "focusTeam": focus_team,
        "videoHint": video_path.name,
        "generatedAt": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "roster": roster,
        "opponentRoster": opp_roster,
        "summary": {
            "totalItems": len(items),
            "lineupsNeedingInput": sum(1 for x in items if x["type"] == "lineup" and not x["preFilled"]),
            "lineupsPreFilled": sum(1 for x in items if x["type"] == "lineup" and x["preFilled"]),
            "unmatchedHits": sum(1 for x in items if x["type"] == "unmatched_hit"),
            "ambiguousIds": sum(1 for x in items if x["type"] == "ambiguous_id"),
            "farCrossovers": sum(1 for x in items if x["type"] == "far_crossover"),
            "borderlineOutcomes": sum(1 for x in items if x["type"] == "borderline_outcome"),
        },
        "items": items,
    }

    dest = out_path or (out_v2 / f"{match_id}_review_queue.json")
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(queue_payload, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {dest} ({dest.stat().st_size / 1e6:.2f} MB)")
    print("Summary:", json.dumps(queue_payload["summary"], indent=2))
    return dest


def build_bangkok_review_queue(focus_team: str = "Sweden") -> Path:
    out_v2 = V2_DIR / "outputs" / "bangkok_swe_eng"
    sets_cfg = json.loads((V2_DIR / "configs" / "bangkok_swe_eng_sets.json").read_text())
    rosters_cfg = json.loads((V2_DIR / "configs" / "bangkok_rosters.json").read_text())
    return build_review_queue(
        match_id="wc2026-swe-eng",
        match_title=rosters_cfg["match_name"],
        video_path=Path(rosters_cfg["video_path"]),
        sets_cfg=sets_cfg,
        out_v2=out_v2,
        squad_map=rosters_cfg.get("sweden_squad", {}),
        opp_roster_map=rosters_cfg.get("england_verified_jerseys", {}),
        near_lineups_cfg=rosters_cfg.get("set_near_lineups", {}),
        out_path=out_v2 / "wc2026_swe_eng_review_queue.json",
        focus_team=focus_team,
    )


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--match-id", default="")
    ap.add_argument("--match-title", default="")
    ap.add_argument("--video", default="")
    ap.add_argument("--sets", default="")
    ap.add_argument("--outputs", default="")
    ap.add_argument("--division", default="foam-men")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    if not args.match_id:
        build_bangkok_review_queue()
    else:
        wc_rosters = json.loads((V2_DIR / "configs" / "wc2026_sweden_rosters.json").read_text())
        sq = wc_rosters["divisions"][args.division]["by_jersey"]
        build_review_queue(
            match_id=args.match_id,
            match_title=args.match_title or args.match_id,
            video_path=Path(args.video),
            sets_cfg=json.loads(Path(args.sets).read_text()),
            out_v2=Path(args.outputs),
            squad_map=sq,
            out_path=Path(args.out) if args.out else Path(args.outputs) / "review_queue.json",
        )
