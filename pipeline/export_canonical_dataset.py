#!/usr/bin/env python3
"""Canonical raw-data exporter for DodgeballVision WC 2026 Sweden outputs.

Exports one or more processed match directories into:
  - outputs/canonical/wc2026_sweden.sqlite (6 indexed relational tables)
  - outputs/canonical/csv/{matches,sets,players,events,player_stints,court_samples}.csv
  - outputs/canonical/wc2026_sweden.json (compact summary + matches/sets/players/events/stints)
  - outputs/canonical/SCHEMA.md (column reference + ready-to-run coach SQL queries)
"""
from __future__ import annotations

import argparse
import bisect
import csv
import json
import re
import sqlite3
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

V2_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(V2_DIR))
from court import CourtGeometry  # noqa: E402
from event_analyzer import decode_wdbf_headcounts_viterbi  # noqa: E402
from paths import get_outputs_dir, get_pipeline_dir, resolve_manifest_entry  # noqa: E402

OUT_DEFAULT = get_outputs_dir() / "canonical"
ROSTERS_WC2026 = V2_DIR / "configs" / "wc2026_sweden_rosters.json"
AUDIT_JSON = get_outputs_dir() / "wc2026_sweden_audit.json"

DEFAULT_MANIFEST = [
    {
        "match_id": "wc2026-foam-men-eng",
        "legacy_ev_prefix": "wc2026-swe-eng",
        "tournament": "WDBF WC 2026 Bangkok",
        "division": "foam-men",
        "ruleset": "foam",
        "team_a": "Sweden",
        "team_b": "England",
        "opponent_match_key": "England",
        "outputs_dir": str(V2_DIR / "outputs" / "bangkok_swe_eng"),
        "sets_json": str(V2_DIR / "configs" / "bangkok_swe_eng_sets.json"),
        "court_json": str(V2_DIR / "configs" / "bangkok_court2.json"),
        "rosters_json": str(V2_DIR / "configs" / "bangkok_rosters.json"),
        "pipeline_version": "DodgeballVision v2.3",
    }
]


def slugify(text: str) -> str:
    s = text.lower().strip()
    s = s.replace("ö", "o").replace("ä", "a").replace("å", "a").replace("'", "")
    return re.sub(r"[^a-z0-9]+", "-", s).strip("-")


def canonical_pid(team: str, jersey: str, name: str) -> str:
    prefix = slugify(team)[:3] or "tm"
    j = str(jersey).strip() if jersey else "00"
    return f"{prefix}-{j}-{slugify(name)}"


def build_player_pos_lookup(players_json: dict) -> dict[str, tuple[list[float], list[tuple[float, float]]]]:
    lookup: dict[str, tuple[list[float], list[tuple[float, float]]]] = {}
    for pid, pdata in players_json.get("players", {}).items():
        ts: list[float] = []
        pts: list[tuple[float, float]] = []
        for h in pdata.get("history", []):
            if "x_m" in h and "y_m" in h and "t" in h:
                ts.append(float(h["t"]))
                pts.append((float(h["x_m"]), float(h["y_m"])))
        if ts:
            lookup[pid] = (ts, pts)
    return lookup


def lookup_player_ground_m(
    lookup: dict[str, tuple[list[float], list[tuple[float, float]]]],
    pid: str | None,
    t_sec: float,
    max_dt: float = 1.5,
) -> tuple[float, float] | None:
    if not pid or pid not in lookup:
        return None
    ts, pts = lookup[pid]
    idx = bisect.bisect_left(ts, t_sec)
    best_i = None
    best_dt = max_dt + 1.0
    for cand in (idx - 1, idx):
        if 0 <= cand < len(ts):
            dt = abs(ts[cand] - t_sec)
            if dt < best_dt:
                best_dt = dt
                best_i = cand
    if best_i is None or best_dt > max_dt:
        return None
    return pts[best_i]


def build_ball_speed_index(balls_json: dict, court: CourtGeometry) -> tuple[dict[int, list[tuple[float, float, float]]], float]:
    """Bucket ball detections per integer second: sec -> [(x_m, y_m, speed_mps)]."""
    fps = float(balls_json.get("meta", {}).get("fps", 60.0))
    by_sec: dict[int, list[tuple[float, float, float]]] = defaultdict(list)
    # Keep at most 1 observation per (track_tid, integer_sec) nearest integer center
    for tr in balls_json.get("tracks", []):
        pts = tr.get("points", [])
        if len(pts) < 2:
            continue
        best_for_sec: dict[int, tuple[float, float, float, float]] = {}
        for k in range(len(pts)):
            f_i, t_s, x, y = int(pts[k][0]), float(pts[k][1]), float(pts[k][2]), float(pts[k][3])
            sec_k = int(round(t_s))
            dist_c = abs(t_s - sec_k)
            if sec_k in best_for_sec and dist_c >= best_for_sec[sec_k][0]:
                continue
            # Estimate local speed in m/s using neighbor point
            nb = k + 1 if k + 1 < len(pts) else k - 1
            dt = abs(float(pts[nb][1]) - t_s)
            if dt <= 1e-4:
                dt = max(1, abs(int(pts[nb][0]) - f_i)) / max(1.0, fps)
            xm, ym = court.px1080_to_m(x, y)
            xnb, ynb = court.px1080_to_m(float(pts[nb][2]), float(pts[nb][3]))
            spd_mps = float(np.hypot(xm - xnb, ym - ynb)) / max(1e-3, dt)
            best_for_sec[sec_k] = (dist_c, xm, ym, spd_mps)
        for sec_k, (_, xm, ym, spd) in best_for_sec.items():
            by_sec[sec_k].append((xm, ym, spd))
    return by_sec, fps


def build_alive_timeline(
    set_info: dict,
    ed: dict,
    players_json: dict,
) -> list[tuple[float, int, int]]:
    """Return sorted (t_sec, alive_near, alive_far) step series across the set."""
    rush_t = float(set_info.get("rush_sec", set_info["start_sec"]))
    end_t = float(set_info["end_sec"])
    near_team = set_info["near_team"]
    far_team = set_info["far_team"]

    hh = players_json.get("headcount_history", {})
    if hh:
        res = decode_wdbf_headcounts_viterbi(hh, near_team, far_team, start_sec=rush_t, end_sec=end_t)
        if len(res) == 3 and res[2]:
            return res[2]

    # Fallback from viterbi_hits/viterbi_catches state strings
    state_re = re.compile(r"\((\d+),(\d+)\)->\((\d+),(\d+)\)")
    pts = [(rush_t, 6, 6)]
    trans = []
    for ev in list(ed.get("viterbi_hits", [])) + list(ed.get("viterbi_catches", [])):
        m = state_re.search(ev.get("state", ""))
        if m:
            trans.append((float(ev["time_sec"]), int(m.group(3)), int(m.group(4))))
    trans.sort(key=lambda x: x[0])
    pts.extend(trans)
    return pts


def alive_at(timeline: list[tuple[float, int, int]], t_sec: float) -> tuple[int, int]:
    cur_n, cur_f = 6, 6
    for ts, an, af in timeline:
        if ts <= t_sec:
            cur_n, cur_f = an, af
        else:
            break
    return cur_n, cur_f


def compute_player_stints_rows(
    match_id: str,
    set_id: str,
    set_info: dict,
    ed: dict,
    players_json: dict,
    side_prefix: str,
    team_name: str,
    slot_to_player: dict[str, dict],
) -> list[dict]:
    """Reuse blink-merged active-stint computation (<= 8 s blink merge, catch/throw validated)."""
    sn = int(set_info["set_num"])
    rush_t = float(set_info["rush_sec"])
    end_t = float(set_info["end_sec"])
    dur = max(1.0, end_t - rush_t)

    catch_times = [
        float(e["time_sec"]) - rush_t
        for e in ed["events"]
        if e.get("result") == "Catch" and e.get("team") != team_name
    ]
    for c in ed.get("viterbi_catches", []):
        if c.get("catcher_team") == team_name:
            catch_times.append(float(c["time_sec"]) - rush_t)

    set_end_victim = None
    for e in ed["events"]:
        if "set_end_hit" in e.get("notes", "") and e.get("team") != team_name:
            set_end_victim = e.get("target_id")

    exit_reason_by_pid = {
        ex.get("pid"): ex.get("note", "exit")
        for ex in players_json.get("exit_events", [])
        if ex.get("team") == team_name
    }

    rows: list[dict] = []
    for pid in sorted(players_json.get("players", {}).keys()):
        if not pid.startswith(side_prefix):
            continue
        pobj = slot_to_player.get(pid)
        if pobj:
            canon_id, pname = pobj["player_id"], pobj["name"]
        else:
            raw_nm = players_json["players"][pid].get("name", pid)
            canon_id, pname = canonical_pid(team_name, players_json["players"][pid].get("jersey", ""), raw_nm), raw_nm

        hist = [h for h in players_json["players"][pid].get("history", []) if rush_t <= float(h["t"]) <= end_t]
        raw: list[list[float]] = []
        cur: float | None = None
        last_t = 0.0
        for h in hist:
            t_rel = float(h["t"]) - rush_t
            if h.get("status") == "in":
                if cur is None:
                    cur = t_rel
                last_t = t_rel
            else:
                if cur is not None:
                    raw.append([max(0.0, cur), min(dur, last_t)])
                    cur = None
        if cur is not None:
            raw.append([max(0.0, cur), min(dur, last_t)])

        merged: list[list[float]] = []
        for a, b in raw:
            if merged and (a - merged[-1][1]) <= 8.0:
                merged[-1][1] = b
            else:
                merged.append([a, b])

        throws_rel = [float(e["time_sec"]) - rush_t for e in ed["events"] if e.get("thrower_id") == pid]
        valid: list[list[float]] = []
        for idx, (a, b) in enumerate(merged):
            if idx == 0:
                valid.append([0.0, b])
            else:
                has_catch = any(0.0 <= (a - ct) <= 28.0 for ct in catch_times)
                has_throw = any(a - 2.0 <= tt <= b + 2.0 for tt in throws_rel)
                if has_catch or has_throw:
                    valid.append([a, b])

        if valid and throws_rel:
            max_th = max(throws_rel)
            if max_th > valid[-1][1]:
                valid[-1][1] = min(dur, max_th + 3.0)

        entry_sec = round(valid[0][0], 1) if valid else 0.0
        exit_sec = round(valid[-1][1], 1) if valid else 0.0
        court_sec = round(min(dur, sum(b - a for a, b in valid)), 1)
        survived = 1 if (valid and valid[-1][1] >= dur - 8.0 and pid != set_end_victim) else 0
        reentered = 1 if len(valid) > 1 else 0
        if survived:
            ex_reason = "survived"
        elif pid == set_end_victim:
            ex_reason = "set_end_hit"
        else:
            ex_reason = exit_reason_by_pid.get(pid, "eliminated")

        rows.append(
            {
                "stint_id": f"{set_id}-{pid}",
                "match_id": match_id,
                "set_id": set_id,
                "set_num": sn,
                "team": team_name,
                "side": "near" if side_prefix == "N" else "far",
                "slot_id": pid,
                "player_id": canon_id,
                "player_name": pname,
                "entry_sec": entry_sec,
                "exit_sec": exit_sec,
                "duration_sec": court_sec,
                "set_duration_sec": round(dur, 1),
                "survival_pct": round(court_sec / dur, 4),
                "survived": survived,
                "reentered": reentered,
                "exit_reason": ex_reason,
            }
        )
    return rows


def annotate_multi_ball_sync(events: list[dict], window_sec: float = 0.7) -> None:
    """Flag synchronized same-team throws within <= window_sec of each other in the same set."""
    by_team: dict[str, list[dict]] = defaultdict(list)
    for ev in events:
        by_team[ev["team"]].append(ev)

    for grp_evs in by_team.values():
        grp_evs.sort(key=lambda e: e["time_sec"])
        n = len(grp_evs)
        i = 0
        while i < n:
            j = i
            while j + 1 < n and (grp_evs[j + 1]["time_sec"] - grp_evs[j]["time_sec"]) <= window_sec:
                j += 1
            size = j - i + 1
            for k in range(i, j + 1):
                grp_evs[k]["is_multi_ball_sync"] = 1 if size >= 2 else 0
                grp_evs[k]["multi_ball_group_size"] = size
            i = j + 1


def compute_confidence(ev: dict, ov: dict, human_added: bool) -> float:
    if ov or human_added:
        return 1.0
    notes = str(ev.get("notes", ""))
    if "viterbi_hit" in notes or "viterbi_catch" in notes or "set_end_hit" in notes:
        return 0.90
    if ev.get("result") == "Block":
        return 0.78
    if ev.get("is_floor_bounce"):
        return 0.85
    if ev.get("near_edge"):
        return 0.65
    return 0.82


PLACEHOLDER_PREFIXES = (
    "SWE-", "ENG-", "HKG-", "IND-", "ITA-", "JPN-", "PUR-", "FRA-",
    "HON-", "PUE-", "RED-", "TEAL-", "UNKNOWN",
)

GLOBAL_SWE_DIV_ORDER = ("foam-men", "foam-women", "foam-mixed", "cloth-mixed", "cloth-men")
GLOBAL_SWE_ALIASES = {
    "browall": "94",
    "lindskog": "94",
    "emilia": "52",
    "lina": "72",
    "sigrid": "86",
    "cj": "78",
    "picasso": "2",
    "santi": "2",
}


def build_global_sweden_roster(swe_rosters: dict) -> tuple[dict[str, dict], dict[str, str]]:
    """Build jersey -> canonical Sweden player info (Foam full surnames win over Cloth first names)."""
    by_jersey: dict[str, dict] = {}
    alias_to_jersey: dict[str, str] = dict(GLOBAL_SWE_ALIASES)
    divs = swe_rosters.get("divisions", {})
    for div_id in GLOBAL_SWE_DIV_ORDER:
        for p in divs.get(div_id, {}).get("players", []):
            j = str(int(p["jersey"])) if str(p["jersey"]).isdigit() else str(p["jersey"]).strip()
            if j not in by_jersey:
                by_jersey[j] = {
                    "jersey": j,
                    "name": p["name"],
                    "surname": p["surname"],
                    "surname_ascii": p.get("surname_ascii", p["surname"]),
                    "divisions": [div_id],
                }
            elif div_id not in by_jersey[j]["divisions"]:
                by_jersey[j]["divisions"].append(div_id)
            for tok in (p["name"], p["surname"], p.get("surname_ascii", p["surname"])):
                if tok:
                    alias_to_jersey.setdefault(str(tok).strip().lower(), j)
    return by_jersey, alias_to_jersey


def process_match(entry: dict, audit_lookup: dict[tuple[str, str], dict], swe_rosters: dict) -> dict:
    entry = resolve_manifest_entry(entry, base_dir=get_pipeline_dir())
    match_id = entry["match_id"]
    legacy_prefix = entry.get("legacy_ev_prefix", match_id)
    out_dir = Path(entry["outputs_dir"])
    sets_cfg = json.loads(Path(entry["sets_json"]).read_text())
    court = CourtGeometry.from_json(entry["court_json"])
    rosters_cfg = (
        json.loads(Path(entry["rosters_json"]).read_text())
        if entry.get("rosters_json") and Path(entry["rosters_json"]).exists()
        else {}
    )

    ov_path = out_dir / "review_overrides.json"
    overrides = json.loads(ov_path.read_text()) if ov_path.exists() else {}
    far_lineups_cfg = overrides.get("set_far_lineups", {})
    near_lineups_ov = overrides.get("set_near_lineups", {})
    event_overrides = overrides.get("event_overrides", {})
    added_by_set = overrides.get("added_events_by_set", {})

    audit_meta = audit_lookup.get((entry["division"], entry["opponent_match_key"].lower()), {})
    swe_by_jersey, swe_alias_to_jersey = build_global_sweden_roster(swe_rosters)

    players_map: dict[str, dict] = {}

    def reg_player(team: str, name: str, jersey: str = "") -> dict:
        nm = str(name).strip()
        is_swe = 1 if team == "Sweden" else 0
        surname = nm
        full_name = nm
        j = str(int(jersey)) if str(jersey).strip().isdigit() else str(jersey).strip()
        div_str = entry["division"]
        if is_swe:
            p_info = None
            if j and j in swe_by_jersey:
                p_info = swe_by_jersey[j]
            elif nm.lower() in swe_alias_to_jersey:
                p_info = swe_by_jersey.get(swe_alias_to_jersey[nm.lower()])
            else:
                for tok in nm.lower().split():
                    if tok in swe_alias_to_jersey:
                        p_info = swe_by_jersey.get(swe_alias_to_jersey[tok])
                        break
            if p_info is not None:
                j = p_info["jersey"]
                full_name = p_info["name"]
                surname = p_info["surname"]
                div_str = ",".join(p_info["divisions"])
        pid = canonical_pid(team, j, nm if not is_swe else surname)
        if pid not in players_map:
            players_map[pid] = {
                "player_id": pid,
                "team": team,
                "division": div_str,
                "name": full_name if is_swe else nm,
                "surname": surname,
                "jersey": j,
                "is_sweden": is_swe,
            }
        return players_map[pid]

    set_rows: list[dict] = []
    event_rows: list[dict] = []
    stint_rows: list[dict] = []
    sample_rows: list[dict] = []

    n_verified_lineup_sets = 0
    n_overridden_events = 0

    for s in sets_cfg:
        sn = int(s["set_num"])
        sn_key = str(sn)
        set_id = f"{match_id}-s{sn:02d}"
        ev_path = out_dir / f"set{sn:02d}_events.json"
        if not ev_path.exists():
            continue
        ed = json.loads(ev_path.read_text())
        p_path = out_dir / f"set{sn:02d}_players.json"
        players_json = json.loads(p_path.read_text()) if p_path.exists() else {}
        b_path = out_dir / f"set{sn:02d}_balls.json"
        balls_json = json.loads(b_path.read_text()) if b_path.exists() else {}

        near_team = s["near_team"]
        far_team = s["far_team"]
        pos_lookup = build_player_pos_lookup(players_json) if players_json else {}
        alive_tl = build_alive_timeline(s, ed, players_json) if players_json else [(float(s["rush_sec"]), 6, 6)]

        # Resolve Near & Far slot -> player
        near_src = near_lineups_ov.get(sn_key) or rosters_cfg.get("set_near_lineups", {}).get(sn_key, [])
        near_slot_map: dict[str, dict] = {}
        for idx_p, p in enumerate(near_src, 1):
            if p.get("name"):
                slot = p.get("slot") or f"N{idx_p}"
                near_slot_map[slot] = reg_player(near_team, p["name"], str(p.get("jersey", "")))
        for slot_id, pdata in players_json.get("players", {}).items():
            if slot_id.startswith("N") and pdata.get("name"):
                near_slot_map[slot_id] = reg_player(near_team, pdata["name"], str(pdata.get("jersey", "")))

        far_slot_map: dict[str, dict] = {}
        far_verified = False
        for idx_p, p in enumerate(far_lineups_cfg.get(sn_key, []), 1):
            nm = (p.get("name") or "").strip()
            if nm and not nm.upper().startswith(PLACEHOLDER_PREFIXES):
                slot = p.get("slot") or f"F{idx_p}"
                far_slot_map[slot] = reg_player(far_team, nm, str(p.get("jersey", "")))
                far_verified = True
        if far_verified:
            n_verified_lineup_sets += 1

        # Events
        set_events_raw = list(ed.get("events", [])) + list(added_by_set.get(sn_key, []))
        cur_set_events: list[dict] = []
        set_human_ov = 0

        for idx_e, ev in enumerate(set_events_raw, 1):
            legacy_id = f"{legacy_prefix}-s{sn:02d}-e{idx_e:02d}"
            ev_id = f"{set_id}-e{idx_e:02d}"
            ov = event_overrides.get(legacy_id) or event_overrides.get(ev_id) or {}
            if ov.get("delete"):
                continue
            human_added = bool(ev.get("human_added"))
            if ov or human_added:
                set_human_ov += 1
                n_overridden_events += 1

            att_team = ov.get("team", ev["team"])
            def_team = far_team if att_team == near_team else near_team
            is_near = att_team == near_team

            thrower_slot = ev.get("thrower_id")
            target_slot = ev.get("target_id")
            thrower_raw = ov.get("thrower", ev.get("thrower", ""))
            target_raw = ov.get("target", ev.get("target", ""))

            # Resolve thrower
            th_p = None
            if thrower_raw and not str(thrower_raw).upper().startswith(PLACEHOLDER_PREFIXES):
                th_p = reg_player(att_team, thrower_raw)
            elif is_near and thrower_slot in near_slot_map:
                th_p = near_slot_map[thrower_slot]
            elif not is_near and thrower_slot in far_slot_map:
                th_p = far_slot_map[thrower_slot]
            th_id = th_p["player_id"] if th_p else ""
            th_nm = th_p["surname"] if th_p else str(thrower_raw)

            # Resolve target
            tg_p = None
            if target_raw and not str(target_raw).upper().startswith(PLACEHOLDER_PREFIXES):
                tg_p = reg_player(def_team, target_raw)
            elif not is_near and target_slot in near_slot_map:
                tg_p = near_slot_map[target_slot]
            elif is_near and target_slot in far_slot_map:
                tg_p = far_slot_map[target_slot]
            tg_id = tg_p["player_id"] if tg_p else ""
            tg_nm = tg_p["surname"] if tg_p else str(target_raw)

            t_sec = float(ev["time_sec"])
            end_t = float(ev.get("end_t", t_sec + 0.4))
            res_str = ov.get("result", ev.get("result", "Miss"))
            is_block = 1 if bool(ov.get("isBlock", ev.get("is_block", res_str == "Block"))) else 0
            is_fb = 1 if bool(ev.get("is_floor_bounce", False)) else 0

            # Ground-plane coordinates (zero 3D height parallax)
            sg = lookup_player_ground_m(pos_lookup, thrower_slot, t_sec)
            if sg is not None:
                sx_m, sy_m = sg
            elif "start_px" in ev:
                sx_m, sy_m = court.px1080_to_m(float(ev["start_px"][0]), float(ev["start_px"][1]))
            else:
                sx_m, sy_m = (14.0 if is_near else 4.0), 4.5

            use_tg = res_str in ("Hit", "Block", "Catch") or float(ev.get("target_dist_px", 999.0)) <= 55.0
            eg = lookup_player_ground_m(pos_lookup, target_slot, end_t) if use_tg else None
            if eg is not None:
                ex_m, ey_m = eg
            elif "end_px" in ev:
                ex_m, ey_m = court.px1080_to_m(float(ev["end_px"][0]), float(ev["end_px"][1]))
            else:
                ex_m, ey_m = (4.0 if is_near else 14.0), 4.5

            sx_m = round(max(-1.0, min(court.length_m + 1.0, sx_m)), 2)
            sy_m = round(max(-0.8, min(court.width_m + 0.8, sy_m)), 2)
            ex_m = round(max(-1.0, min(court.length_m + 1.0, ex_m)), 2)
            ey_m = round(max(-0.8, min(court.width_m + 0.8, ey_m)), 2)

            # Normalize attacking direction: throwing team always on x in [0, L/2] attacking toward x > L/2
            if is_near:
                nsx = round(court.length_m - sx_m, 2)
                nsy = round(court.width_m - sy_m, 2)
            else:
                nsx = sx_m
                nsy = sy_m

            an, af = alive_at(alive_tl, t_sec)
            a_att, a_def = (an, af) if is_near else (af, an)

            cur_set_events.append(
                {
                    "event_id": ev_id,
                    "match_id": match_id,
                    "set_id": set_id,
                    "set_num": sn,
                    "time_sec": round(t_sec, 2),
                    "clip_sec": round(max(0.0, t_sec - float(s["start_sec"])), 2),
                    "end_t": round(end_t, 2),
                    "team": att_team,
                    "thrower_id": th_id,
                    "thrower_name": th_nm,
                    "target_id": tg_id,
                    "target_name": tg_nm,
                    "result": res_str,
                    "is_block": is_block,
                    "is_floor_bounce": is_fb,
                    "peak_speed_mps": round(float(ev.get("peak_speed_mps", 0.0)), 1),
                    "start_x_m": sx_m,
                    "start_y_m": sy_m,
                    "end_x_m": ex_m,
                    "end_y_m": ey_m,
                    "norm_start_x_m": nsx,
                    "norm_start_y_m": nsy,
                    "is_multi_ball_sync": 0,
                    "multi_ball_group_size": 1,
                    "alive_throwing_team": a_att,
                    "alive_defending_team": a_def,
                    "confidence": round(compute_confidence(ev, ov, human_added), 2),
                    "verified_by_human": 1 if (ov or human_added) else 0,
                    "notes": ov.get("notes", ev.get("notes", "")),
                }
            )

        annotate_multi_ball_sync(cur_set_events, window_sec=0.7)
        event_rows.extend(cur_set_events)

        # Player stints (12 per set)
        stint_rows.extend(compute_player_stints_rows(match_id, set_id, s, ed, players_json, "N", near_team, near_slot_map))
        stint_rows.extend(compute_player_stints_rows(match_id, set_id, s, ed, players_json, "F", far_team, far_slot_map))

        # 1 Hz court samples (rush_sec .. end_sec)
        rush_s = float(s["rush_sec"])
        end_s = float(s["end_sec"])
        ball_idx, _ = build_ball_speed_index(balls_json, court) if balls_json else ({}, 60.0)
        ev_intervals = [(float(e["time_sec"]), float(e["end_t"])) for e in cur_set_events]

        for t_int in range(int(round(rush_s)), int(round(end_s)) + 1):
            t_f = float(t_int)
            an, af = alive_at(alive_tl, t_f)
            in_ev = any(a - 0.1 <= t_f <= b + 0.1 for a, b in ev_intervals)
            b_near, b_far, b_fly = 0, 0, 0
            for xm, ym, spd in ball_idx.get(t_int, []):
                if not (-1.2 <= xm <= court.length_m + 1.2 and -1.0 <= ym <= court.width_m + 1.0):
                    continue
                if spd >= 6.0 or (in_ev and spd >= 3.5):
                    b_fly += 1
                elif xm > court.length_m / 2.0:
                    b_near += 1
                else:
                    b_far += 1
            b_tot = b_near + b_far + b_fly
            b_ctrl = b_near + b_far
            swe_balls = b_near if near_team == "Sweden" else b_far
            swe_share = round(swe_balls / b_ctrl, 3) if b_ctrl > 0 else None

            near_pos, far_pos = [], []
            for slot_id, pdata in players_json.get("players", {}).items():
                st = lookup_player_ground_m(pos_lookup, slot_id, t_f, max_dt=0.8)
                if st is None:
                    continue
                pt_obj = [slot_id, round(st[0], 2), round(st[1], 2)]
                if slot_id.startswith("N"):
                    near_pos.append(pt_obj)
                else:
                    far_pos.append(pt_obj)

            sample_rows.append(
                {
                    "match_id": match_id,
                    "set_id": set_id,
                    "set_num": sn,
                    "t_sec": round(t_f, 1),
                    "clip_sec": round(max(0.0, t_f - float(s["start_sec"])), 1),
                    "alive_near": an,
                    "alive_far": af,
                    "balls_near_court": b_near,
                    "balls_far_court": b_far,
                    "balls_in_flight": b_fly,
                    "balls_total_detected": b_tot,
                    "sweden_ball_share": swe_share,
                    "near_positions_json": json.dumps(near_pos, separators=(",", ":")),
                    "far_positions_json": json.dumps(far_pos, separators=(",", ":")),
                }
            )

        # Winner & Viterbi match ratio
        fin_an, fin_af = alive_tl[-1][1], alive_tl[-1][2]
        # Account for set_end_hit
        for e in cur_set_events:
            if "set_end_hit" in e["notes"]:
                if e["team"] == near_team:
                    fin_af = max(0, fin_af - 1)
                else:
                    fin_an = max(0, fin_an - 1)
        if fin_an > fin_af:
            winner = near_team
        elif fin_af > fin_an:
            winner = far_team
        else:
            winner = "Draw"

        vh = len(ed.get("viterbi_hits", []))
        um = len(ed.get("unmatched_viterbi_hits", []))
        v_ratio = round((vh - um) / vh, 3) if vh > 0 else 1.0
        rev_lvl = "partial_reviewed" if (far_verified or set_human_ov > 0) else "auto_raw"

        set_rows.append(
            {
                "set_id": set_id,
                "match_id": match_id,
                "set_num": sn,
                "half": int(s["half"]),
                "near_team": near_team,
                "far_team": far_team,
                "start_sec": float(s["start_sec"]),
                "init_sec": float(s.get("init_sec", s["start_sec"] + 2.0)),
                "rush_sec": rush_s,
                "end_sec": end_s,
                "duration_sec": int(s["duration_sec"]),
                "winner_team": winner,
                "final_alive_near": fin_an,
                "final_alive_far": fin_af,
                "review_level": rev_lvl,
                "viterbi_matched_ratio": v_ratio,
            }
        )

    m_rev_level = "partial_reviewed" if (n_verified_lineup_sets > 0 or n_overridden_events > 0) else "auto_raw"
    match_row = {
        "match_id": match_id,
        "tournament": entry["tournament"],
        "division": entry["division"],
        "ruleset": entry["ruleset"],
        "date": audit_meta.get("date", ""),
        "time_bkk": audit_meta.get("timeBkk", ""),
        "court": f"Ct {audit_meta.get('court', '')}".strip(),
        "video_source": audit_meta.get("source", "dodgeball_live"),
        "video_filename": audit_meta.get("filename", ""),
        "team_a": entry["team_a"],
        "team_b": entry["team_b"],
        "official_result": audit_meta.get("result", ""),
        "official_score": audit_meta.get("score", ""),
        "sets_processed": len(set_rows),
        "pipeline_version": entry["pipeline_version"],
        "review_level": m_rev_level,
    }
    return {
        "match": match_row,
        "sets": set_rows,
        "players": list(players_map.values()),
        "events": event_rows,
        "player_stints": stint_rows,
        "court_samples": sample_rows,
    }


SCHEMA_MD = """# Canonical Raw Dataset Schema — `wc2026_sweden.sqlite` / `csv/`

Built by `export_canonical_dataset.py` from DodgeballVision v2.3+ outputs. Designed so coaches and analysts can build arbitrary team analytics, on/off splits, heatmaps, and ball-control models directly in SQL, Python, or Excel without re-running computer vision.

## Tables

### 1. `matches`
One row per processed match.
- `match_id` (PK), `tournament`, `division`, `ruleset` (`foam`/`cloth`), `date` (`YYYY-MM-DD`), `time_bkk` (`HH:MM`), `court`, `video_source`, `video_filename`, `team_a`, `team_b`, `official_result` (`W`/`L`/`D`), `official_score`, `sets_processed`, `pipeline_version`, `review_level` (`auto_raw` / `lineups_verified` / `partial_reviewed` / `full_reviewed`).

### 2. `sets`
One row per played set.
- `set_id` (PK), `match_id` (FK), `set_num`, `half`, `near_team`, `far_team`, `start_sec`, `init_sec`, `rush_sec`, `end_sec`, `duration_sec`, `winner_team`, `final_alive_near`, `final_alive_far`, `review_level`, `viterbi_matched_ratio`.

### 3. `players`
Canonical player registry across matches.
- `player_id` (PK), `team`, `division`, `name`, `surname`, `jersey`, `is_sweden` (`1`/`0`).

### 4. `events`
One row per throw attempt, with ground-plane foot-homography coordinates (zero 3D shoulder-height parallax).
- `event_id` (PK), `match_id`, `set_id`, `set_num`, `time_sec`, `clip_sec`, `end_t`, `team`, `thrower_id`, `thrower_name`, `target_id`, `target_name`, `result` (`Hit`/`Miss`/`Block`/`Catch`), `is_block` (`1`/`0`), `is_floor_bounce` (`1`/`0`), `peak_speed_mps`, `start_x_m`, `start_y_m`, `end_x_m`, `end_y_m`.
- `norm_start_x_m`, `norm_start_y_m`: Attacking-direction normalized origin (`x in [0, 9]` attacking toward `x in [9, 18]`; `y in [0, 3]` Left Wing, `[3, 6]` Middle, `[6, 9]` Right Wing).
- `is_multi_ball_sync` (`1` if another same-team throw starts within `<= 0.7 s`), `multi_ball_group_size`, `alive_throwing_team`, `alive_defending_team`, `confidence` (`0..1`), `verified_by_human` (`1`/`0`), `notes`.

### 5. `player_stints`
Blink-merged (`<= 8 s` gap) active court-time & survival record per player-slot per set (`12` rows per set).
- `stint_id` (PK), `match_id`, `set_id`, `set_num`, `team`, `side` (`near`/`far`), `slot_id` (`N1..N6`/`F1..F6`), `player_id`, `player_name`, `entry_sec`, `exit_sec`, `duration_sec`, `set_duration_sec`, `survival_pct`, `survived` (`1`/`0`), `reentered` (`1`/`0`), `exit_reason`.

### 6. `court_samples` (`1 Hz` snapshots from `rush_sec` to `end_sec`)
Enables ball-control studies, possession timelines, and positioning heatmaps with zero extra CV.
- `match_id`, `set_id`, `set_num`, `t_sec`, `clip_sec`, `alive_near`, `alive_far`, `balls_near_court`, `balls_far_court`, `balls_in_flight` (speed `>= 6.0 m/s`), `balls_total_detected`, `sweden_ball_share` (`balls_sweden / (balls_near + balls_far)`), `near_positions_json`, `far_positions_json`.
  - *Perspective caveat:* On angled cameras, near-court balls are larger and less occluded than far-court balls (causing raw near-side share to skew ~60–75% even in balanced play; compare `Sweden` Half 1 [far] vs Half 2 [near] carefully or adjust for side bias when analyzing ball control).

---

## Ready-to-Run Coach SQL Queries

### A. Single vs. Multi-Ball Hit Rate (Emmy)
```sql
SELECT team, is_multi_ball_sync,
       COUNT(*) AS throws,
       SUM(CASE WHEN result = 'Hit' THEN 1 ELSE 0 END) AS hits,
       ROUND(100.0 * SUM(CASE WHEN result = 'Hit' THEN 1 ELSE 0 END) / COUNT(*), 1) AS hit_pct
FROM events
GROUP BY team, is_multi_ball_sync;
```

### B. Ball Control % vs. Set Winner (Edmund)
```sql
SELECT s.set_num, s.winner_team,
       ROUND(100.0 * AVG(c.sweden_ball_share), 1) AS sweden_ball_ctrl_pct
FROM sets s
JOIN court_samples c ON c.set_id = s.set_id
WHERE c.sweden_ball_share IS NOT NULL
GROUP BY s.set_id
ORDER BY s.set_num;
```

### C. Hit-Origin Zone Heatmap: Left / Middle / Right Wing (Edmund)
```sql
SELECT team,
       CASE
         WHEN norm_start_y_m < 3.0 THEN 'Left Wing'
         WHEN norm_start_y_m < 6.0 THEN 'Middle'
         ELSE 'Right Wing'
       END AS lane,
       COUNT(*) AS throws,
       SUM(CASE WHEN result = 'Hit' THEN 1 ELSE 0 END) AS hits,
       ROUND(100.0 * SUM(CASE WHEN result = 'Hit' THEN 1 ELSE 0 END) / COUNT(*), 1) AS hit_pct
FROM events
GROUP BY team, lane
ORDER BY team, lane;
```

### D. Player On/Off Set Win Rate (Edmund — meaningful once >= 3 matches indexed)
```sql
SELECT p.name, p.jersey,
       COUNT(DISTINCT ps.set_id) AS sets_played,
       SUM(CASE WHEN s.winner_team = 'Sweden' THEN 1 ELSE 0 END) AS sets_won,
       ROUND(100.0 * SUM(CASE WHEN s.winner_team = 'Sweden' THEN 1 ELSE 0 END) / COUNT(DISTINCT ps.set_id), 1) AS win_pct
FROM player_stints ps
JOIN players p ON p.player_id = ps.player_id
JOIN sets s ON s.set_id = ps.set_id
WHERE p.is_sweden = 1
GROUP BY p.player_id
ORDER BY sets_played DESC, win_pct DESC;
```
"""


def write_outputs(all_data: dict[str, list[dict]], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_dir = out_dir / "csv"
    csv_dir.mkdir(parents=True, exist_ok=True)

    table_schemas = {
        "matches": [
            "match_id", "tournament", "division", "ruleset", "date", "time_bkk", "court",
            "video_source", "video_filename", "team_a", "team_b", "official_result",
            "official_score", "sets_processed", "pipeline_version", "review_level",
        ],
        "sets": [
            "set_id", "match_id", "set_num", "half", "near_team", "far_team", "start_sec",
            "init_sec", "rush_sec", "end_sec", "duration_sec", "winner_team",
            "final_alive_near", "final_alive_far", "review_level", "viterbi_matched_ratio",
        ],
        "players": ["player_id", "team", "division", "name", "surname", "jersey", "is_sweden"],
        "events": [
            "event_id", "match_id", "set_id", "set_num", "time_sec", "clip_sec", "end_t",
            "team", "thrower_id", "thrower_name", "target_id", "target_name", "result",
            "is_block", "is_floor_bounce", "peak_speed_mps", "start_x_m", "start_y_m",
            "end_x_m", "end_y_m", "norm_start_x_m", "norm_start_y_m",
            "is_multi_ball_sync", "multi_ball_group_size",
            "alive_throwing_team", "alive_defending_team", "confidence",
            "verified_by_human", "notes",
        ],
        "player_stints": [
            "stint_id", "match_id", "set_id", "set_num", "team", "side", "slot_id",
            "player_id", "player_name", "entry_sec", "exit_sec", "duration_sec",
            "set_duration_sec", "survival_pct", "survived", "reentered", "exit_reason",
        ],
        "court_samples": [
            "match_id", "set_id", "set_num", "t_sec", "clip_sec", "alive_near", "alive_far",
            "balls_near_court", "balls_far_court", "balls_in_flight",
            "balls_total_detected", "sweden_ball_share",
            "near_positions_json", "far_positions_json",
        ],
    }

    # 1) CSVs
    for tbl, cols in table_schemas.items():
        with (csv_dir / f"{tbl}.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=cols)
            w.writeheader()
            for row in all_data[tbl]:
                w.writerow({c: row.get(c) for c in cols})

    # 2) SQLite
    db_path = out_dir / "wc2026_sweden.sqlite"
    if db_path.exists():
        db_path.unlink()
    conn = sqlite3.connect(str(db_path))
    cur = conn.cursor()
    cur.execute("CREATE TABLE matches (match_id TEXT PRIMARY KEY, tournament TEXT, division TEXT, ruleset TEXT, date TEXT, time_bkk TEXT, court TEXT, video_source TEXT, video_filename TEXT, team_a TEXT, team_b TEXT, official_result TEXT, official_score TEXT, sets_processed INTEGER, pipeline_version TEXT, review_level TEXT)")
    cur.execute("CREATE TABLE sets (set_id TEXT PRIMARY KEY, match_id TEXT, set_num INTEGER, half INTEGER, near_team TEXT, far_team TEXT, start_sec REAL, init_sec REAL, rush_sec REAL, end_sec REAL, duration_sec INTEGER, winner_team TEXT, final_alive_near INTEGER, final_alive_far INTEGER, review_level TEXT, viterbi_matched_ratio REAL)")
    cur.execute("CREATE TABLE players (player_id TEXT PRIMARY KEY, team TEXT, division TEXT, name TEXT, surname TEXT, jersey TEXT, is_sweden INTEGER)")
    cur.execute("CREATE TABLE events (event_id TEXT PRIMARY KEY, match_id TEXT, set_id TEXT, set_num INTEGER, time_sec REAL, clip_sec REAL, end_t REAL, team TEXT, thrower_id TEXT, thrower_name TEXT, target_id TEXT, target_name TEXT, result TEXT, is_block INTEGER, is_floor_bounce INTEGER, peak_speed_mps REAL, start_x_m REAL, start_y_m REAL, end_x_m REAL, end_y_m REAL, norm_start_x_m REAL, norm_start_y_m REAL, is_multi_ball_sync INTEGER, multi_ball_group_size INTEGER, alive_throwing_team INTEGER, alive_defending_team INTEGER, confidence REAL, verified_by_human INTEGER, notes TEXT)")
    cur.execute("CREATE TABLE player_stints (stint_id TEXT PRIMARY KEY, match_id TEXT, set_id TEXT, set_num INTEGER, team TEXT, side TEXT, slot_id TEXT, player_id TEXT, player_name TEXT, entry_sec REAL, exit_sec REAL, duration_sec REAL, set_duration_sec REAL, survival_pct REAL, survived INTEGER, reentered INTEGER, exit_reason TEXT)")
    cur.execute("CREATE TABLE court_samples (match_id TEXT, set_id TEXT, set_num INTEGER, t_sec REAL, clip_sec REAL, alive_near INTEGER, alive_far INTEGER, balls_near_court INTEGER, balls_far_court INTEGER, balls_in_flight INTEGER, balls_total_detected INTEGER, sweden_ball_share REAL, near_positions_json TEXT, far_positions_json TEXT)")

    for tbl, cols in table_schemas.items():
        placeholders = ",".join("?" for _ in cols)
        sql = f"INSERT INTO {tbl} ({','.join(cols)}) VALUES ({placeholders})"
        cur.executemany(sql, [[row.get(c) for c in cols] for row in all_data[tbl]])

    cur.execute("CREATE INDEX idx_events_match_set ON events(match_id, set_num)")
    cur.execute("CREATE INDEX idx_events_team_res ON events(team, result)")
    cur.execute("CREATE INDEX idx_events_thrower ON events(thrower_id)")
    cur.execute("CREATE INDEX idx_stints_player ON player_stints(player_id)")
    cur.execute("CREATE INDEX idx_samples_set_t ON court_samples(set_id, t_sec)")
    conn.commit()
    conn.close()

    # 3) Compact JSON (court_samples kept in SQLite + csv/court_samples.csv)
    json_payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "schema_version": "1.0",
        "counts": {tbl: len(rows) for tbl, rows in all_data.items()},
        "matches": all_data["matches"],
        "sets": all_data["sets"],
        "players": all_data["players"],
        "events": all_data["events"],
        "player_stints": all_data["player_stints"],
    }
    (out_dir / "wc2026_sweden.json").write_text(json.dumps(json_payload, indent=2) + "\n", encoding="utf-8")

    # 4) SCHEMA.md
    (out_dir / "SCHEMA.md").write_text(SCHEMA_MD.strip() + "\n", encoding="utf-8")

    print(f"Exported canonical dataset to {out_dir}:")
    for tbl, rows in all_data.items():
        print(f"  {tbl:14s}: {len(rows)} rows")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--manifest",
        action="append",
        default=[],
        help="JSON list of match entries (repeatable or comma-separated). Defaults to Foam + Cloth Tier A manifests.",
    )
    ap.add_argument("--out-dir", default=str(OUT_DEFAULT))
    args = ap.parse_args()

    manifest_paths: list[Path] = []
    for raw in args.manifest:
        for part in str(raw).split(","):
            part = part.strip()
            if part:
                manifest_paths.append(Path(part))
    if not manifest_paths:
        for name in ("wc2026_tier_a_foam_manifest.json", "wc2026_tier_a_cloth_manifest.json"):
            p = V2_DIR / "configs" / name
            if p.exists():
                manifest_paths.append(p)

    manifest: list[dict] = []
    if manifest_paths:
        for mp in manifest_paths:
            manifest.extend(json.loads(mp.read_text()))
    else:
        manifest = list(DEFAULT_MANIFEST)
    swe_rosters = json.loads(ROSTERS_WC2026.read_text()) if ROSTERS_WC2026.exists() else {}
    audit_lookup: dict[tuple[str, str], dict] = {}
    if AUDIT_JSON.exists():
        audit = json.loads(AUDIT_JSON.read_text())
        for f in audit.get("files", []):
            m = f.get("match", {})
            key = (f["division_id"], m.get("opponent", "").lower())
            if key not in audit_lookup or f.get("source") == "dodgeball_live":
                audit_lookup[key] = {**m, "source": f.get("source"), "filename": f.get("filename")}

    all_data: dict[str, list[dict]] = {
        "matches": [],
        "sets": [],
        "players": [],
        "events": [],
        "player_stints": [],
        "court_samples": [],
    }
    seen_players: dict[str, dict] = {}

    for entry in manifest:
        res = process_match(entry, audit_lookup, swe_rosters)
        all_data["matches"].append(res["match"])
        all_data["sets"].extend(res["sets"])
        for p in res["players"]:
            seen_players[p["player_id"]] = p
        all_data["events"].extend(res["events"])
        all_data["player_stints"].extend(res["player_stints"])
        all_data["court_samples"].extend(res["court_samples"])

    all_data["players"] = sorted(seen_players.values(), key=lambda p: (p["team"], int(p["jersey"]) if str(p["jersey"]).isdigit() else 999, p["name"]))
    write_outputs(all_data, Path(args.out_dir))


if __name__ == "__main__":
    main()
