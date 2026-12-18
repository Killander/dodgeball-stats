"""Export DodgeballVision v2.3 match outputs into canonical static JSON for the web showcase.

Usage:
  /home/ckillander/Projects/Dodgeball/DodgeballVision/ai_venv/bin/python scripts/export_from_v2.py
"""
from __future__ import annotations

import bisect
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

V2_DIR = Path("/home/ckillander/Projects/Dodgeball/DodgeballVision/v2")
sys.path.insert(0, str(V2_DIR))
from court import CourtGeometry  # noqa: E402

REPO_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_DIR / "public" / "data"


def slugify(text: str) -> str:
    s = text.lower().strip()
    s = s.replace("ö", "o").replace("ä", "a").replace("å", "a").replace("'", "")
    s = re.sub(r"[^a-z0-9]+", "-", s).strip("-")
    return s


def canonical_player_id(team_id: str, jersey: str, name: str) -> str:
    prefix = team_id[:3]
    j = jersey.strip() if jersey else "00"
    return f"{prefix}-{j}-{slugify(name)}"


def build_player_pos_lookup(players_json: dict) -> dict[str, tuple[list[float], list[tuple[float, float]]]]:
    """Build sorted (times, [(x_m, y_m)]) arrays per track pid for O(log N) ground-plane lookup."""
    lookup: dict[str, tuple[list[float], list[tuple[float, float]]]] = {}
    for pid, pdata in players_json.get("players", {}).items():
        hist = pdata.get("history", [])
        if not hist:
            continue
        ts: list[float] = []
        pts: list[tuple[float, float]] = []
        for h in hist:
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


def build_momentum_timeline(
    set_info: dict,
    events: list[dict],
    viterbi_hits: list[dict],
    viterbi_catches: list[dict],
    team_a_name: str,
    team_b_name: str,
) -> list[dict]:
    """Build a clean (teamA, teamB) active-player step series across the set."""
    start_s = float(set_info["start_sec"])
    end_s = float(set_info["end_sec"])
    near_name = set_info["near_team"]
    far_name = set_info["far_team"]

    transitions: list[tuple[float, str, int, int]] = []
    state_re = re.compile(r"\((\d+),(\d+)\)->\((\d+),(\d+)\)")

    for h in viterbi_hits:
        m = state_re.search(h.get("state", ""))
        if not m:
            continue
        nr, nf = int(m.group(3)), int(m.group(4))
        ta = nr if near_name == team_a_name else nf
        tb = nr if near_name == team_b_name else nf
        transitions.append((float(h["time_sec"]), "Hit", ta, tb))

    for c in viterbi_catches:
        m = state_re.search(c.get("state", ""))
        if not m:
            continue
        nr, nf = int(m.group(3)), int(m.group(4))
        ta = nr if near_name == team_a_name else nf
        tb = nr if near_name == team_b_name else nf
        transitions.append((float(c["time_sec"]), "Catch", ta, tb))

    # Also capture set-ending final Hit (1 -> 0) if present in events
    for ev in events:
        if "set_end_hit" in ev.get("notes", ""):
            t_ev = float(ev["end_t"])
            last_a = transitions[-1][2] if transitions else 6
            last_b = transitions[-1][3] if transitions else 6
            if ev["team"] == team_a_name:
                last_b = max(0, last_b - 1)
            else:
                last_a = max(0, last_a - 1)
            transitions.append((t_ev, "SetEndHit", last_a, last_b))

    transitions.sort(key=lambda x: x[0])

    pts = [{"clipSec": 0.0, "matchSec": round(start_s, 1), "teamA": 6, "teamB": 6, "kind": "Start"}]
    cur_a, cur_b = 6, 6
    for t_s, kind, na, nb in transitions:
        clip_s = round(max(0.0, t_s - start_s), 2)
        pts.append({"clipSec": clip_s, "matchSec": round(t_s, 1), "teamA": na, "teamB": nb, "kind": kind})
        cur_a, cur_b = na, nb
    pts.append({"clipSec": round(end_s - start_s, 1), "matchSec": round(end_s, 1), "teamA": cur_a, "teamB": cur_b, "kind": "End"})
    return pts


def compute_player_stints_for_side(
    set_info: dict,
    ed: dict,
    players_json: dict,
    side_prefix: str,
    team_name: str,
    slot_to_player: dict[str, dict],
) -> dict[str, dict]:
    """Compute accurate active Time on Court and survival metrics for one side ('N' or 'F')."""
    rush_t = float(set_info["rush_sec"])
    end_t = float(set_info["end_sec"])
    dur = max(1.0, end_t - rush_t)

    # Catch times by this team (allowing an eliminated teammate to re-enter)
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

    out: dict[str, dict] = {}
    for pid, pdata in players_json.get("players", {}).items():
        if not pid.startswith(side_prefix):
            continue
        pobj = slot_to_player.get(pid)
        if not pobj:
            continue

        hist = [h for h in pdata.get("history", []) if rush_t <= float(h["t"]) <= end_t]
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

        # Merge brief <= 8s tracker blinks (e.g. player momentarily occluded behind teammate/baseline)
        merged: list[list[float]] = []
        for a, b in raw:
            if merged and (a - merged[-1][1]) <= 8.0:
                merged[-1][1] = b
            else:
                merged.append([a, b])

        throws_rel = [
            float(e["time_sec"]) - rush_t
            for e in ed["events"]
            if e.get("thrower_id") == pid
        ]

        valid: list[list[float]] = []
        for idx, (a, b) in enumerate(merged):
            if idx == 0:
                # Opening stint always starts at rush (t=0)
                valid.append([0.0, b])
            else:
                has_catch = any(0.0 <= (a - ct) <= 28.0 for ct in catch_times)
                has_throw = any(a - 2.0 <= tt <= b + 2.0 for tt in throws_rel)
                if has_catch or has_throw:
                    valid.append([a, b])

        # If a player threw after their last tracked 'in' frame, extend to cover that throw
        if valid and throws_rel:
            max_th = max(throws_rel)
            if max_th > valid[-1][1]:
                valid[-1][1] = min(dur, max_th + 3.0)

        court_sec = round(min(dur, sum(b - a for a, b in valid)), 1)
        survived = bool(valid and valid[-1][1] >= dur - 8.0 and pid != set_end_victim)
        out[pobj["id"]] = {
            "courtTimeSec": court_sec,
            "setDurationSec": round(dur, 1),
            "survivalPct": round(court_sec / dur, 3),
            "survived": survived,
            "reentries": max(0, len(valid) - 1),
            "stints": [[round(a, 1), round(b, 1)] for a, b in valid],
            "side": "near" if side_prefix == "N" else "far",
        }
    return out


def export_bangkok_swe_eng() -> None:
    out_v2 = V2_DIR / "outputs" / "bangkok_swe_eng"
    sets_cfg = json.loads((V2_DIR / "configs" / "bangkok_swe_eng_sets.json").read_text())
    rosters_cfg = json.loads((V2_DIR / "configs" / "bangkok_rosters.json").read_text())
    court = CourtGeometry.from_json(V2_DIR / "configs" / "bangkok_court2.json")

    overrides_path = out_v2 / "review_overrides.json"
    overrides = json.loads(overrides_path.read_text()) if overrides_path.exists() else {}
    far_lineups_cfg: dict[str, list[dict]] = overrides.get("set_far_lineups", {})
    near_lineups_override: dict[str, list[dict]] = overrides.get("set_near_lineups", {})
    event_overrides: dict[str, dict] = overrides.get("event_overrides", {})
    added_events_by_set: dict[str, list[dict]] = overrides.get("added_events_by_set", {})

    match_id = "wc2026-swe-eng"
    team_name_to_id = {"Sweden": "sweden", "England": "england"}

    # Build canonical player registry from full rosters + verified near/far lineups
    players_by_key: dict[tuple[str, str], dict] = {}  # (team_id, name_lower) -> player dict

    def register_player(tid: str, name: str, jersey: str = "") -> dict:
        key = (tid, name.lower())
        if key not in players_by_key:
            pid = canonical_player_id(tid, jersey, name)
            players_by_key[key] = {
                "id": pid,
                "name": name,
                "jersey": jersey,
                "teamId": tid,
            }
        elif jersey and not players_by_key[key]["jersey"]:
            players_by_key[key]["jersey"] = jersey
        return players_by_key[key]

    # Seed jersey lookup from official team rosters in bangkok_rosters.json
    roster_jersey_lookup: dict[tuple[str, str], str] = {}
    for tname, tid in team_name_to_id.items():
        for entry in rosters_cfg.get("rosters", {}).get(tname, []):
            if isinstance(entry, dict) and entry.get("name"):
                roster_jersey_lookup[(tid, entry["name"].lower())] = str(entry.get("jersey", ""))

    for s in sets_cfg:
        sn = str(s["set_num"])
        near_tid = team_name_to_id[s["near_team"]]
        far_tid = team_name_to_id[s["far_team"]]
        near_src = near_lineups_override.get(sn) or rosters_cfg["set_near_lineups"].get(sn, [])
        for p in near_src:
            if p.get("name"):
                j = p.get("jersey") or roster_jersey_lookup.get((near_tid, p["name"].lower()), "")
                register_player(near_tid, p["name"], str(j))
        for p in far_lineups_cfg.get(sn, []):
            if p.get("name") and not str(p["name"]).upper().startswith(("SWE-F", "ENG-F", "UNKNOWN")):
                j = p.get("jersey") or roster_jersey_lookup.get((far_tid, p["name"].lower()), "")
                register_player(far_tid, p["name"], str(j))

    exported_sets = []
    exported_events = []
    team_totals = {
        "sweden": {"throws": 0, "hits": 0, "blocksMade": 0, "catchesMade": 0, "misses": 0},
        "england": {"throws": 0, "hits": 0, "blocksMade": 0, "catchesMade": 0, "misses": 0},
    }

    for s in sets_cfg:
        sn = int(s["set_num"])
        sn_key = str(sn)
        ed = json.loads((out_v2 / f"set{sn:02d}_events.json").read_text())
        players_path = out_v2 / f"set{sn:02d}_players.json"
        players_json = json.loads(players_path.read_text()) if players_path.exists() else {}
        pos_lookup = build_player_pos_lookup(players_json) if players_json else {}

        near_id = team_name_to_id[s["near_team"]]
        far_id = team_name_to_id[s["far_team"]]
        start_s = float(s["start_sec"])

        # Near lineup (slot N1..N6 -> canonical player)
        near_src = near_lineups_override.get(sn_key) or rosters_cfg["set_near_lineups"].get(sn_key, [])
        near_lineup = []
        near_slot_map: dict[str, dict] = {}
        for idx_p, p in enumerate(near_src, 1):
            pobj = players_by_key[(near_id, p["name"].lower())]
            slot = p.get("slot") or f"N{idx_p}"
            near_slot_map[slot] = pobj
            near_lineup.append({"playerId": pobj["id"], "name": pobj["name"], "jersey": pobj["jersey"], "slot": slot})
        # Also match by player name from setXX_players.json in case slot order differs
        for pid, pdata in players_json.get("players", {}).items():
            if pid.startswith("N"):
                pobj = players_by_key.get((near_id, str(pdata.get("name", "")).lower()))
                if pobj:
                    near_slot_map[pid] = pobj

        # Optional verified Far lineup (slot F1..F6 -> canonical player)
        far_lineup = []
        far_slot_map: dict[str, dict] = {}
        for idx_p, p in enumerate(far_lineups_cfg.get(sn_key, []), 1):
            nm = (p.get("name") or "").strip()
            if not nm or nm.upper().startswith(("SWE-F", "ENG-F", "UNKNOWN")):
                continue
            pobj = players_by_key.get((far_id, nm.lower()))
            if not pobj:
                continue
            slot = p.get("slot") or f"F{idx_p}"
            far_slot_map[slot] = pobj
            far_lineup.append({"playerId": pobj["id"], "name": pobj["name"], "jersey": pobj["jersey"], "slot": slot})

        # Merge events + optional human-reviewed additions & overrides
        set_events_raw = list(ed["events"]) + list(added_events_by_set.get(sn_key, []))
        set_team_counts = {
            "sweden": {"throws": 0, "hits": 0, "blocksMade": 0, "catchesMade": 0, "misses": 0},
            "england": {"throws": 0, "hits": 0, "blocksMade": 0, "catchesMade": 0, "misses": 0},
        }

        for idx, ev in enumerate(set_events_raw, 1):
            ev_id = f"{match_id}-s{sn:02d}-e{idx:02d}"
            ov = event_overrides.get(ev_id, {})
            if ov.get("delete"):
                continue

            att_id = team_name_to_id[ov.get("team", ev["team"])]
            def_id = "england" if att_id == "sweden" else "sweden"
            is_near_throw = (att_id == near_id)

            thrower_name = ov.get("thrower", ev["thrower"])
            target_name = ov.get("target", ev.get("target") or "")
            thrower_slot = ev.get("thrower_id")
            target_slot = ev.get("target_id")

            # Resolve canonical thrower ID (near OCR OR verified far slot OR explicit override name)
            thrower_pid = None
            pobj = players_by_key.get((att_id, str(thrower_name).lower()))
            if pobj:
                thrower_pid = pobj["id"]
                thrower_name = pobj["name"]
            elif not is_near_throw and thrower_slot in far_slot_map:
                pobj = far_slot_map[thrower_slot]
                thrower_pid = pobj["id"]
                thrower_name = pobj["name"]

            # Resolve canonical target ID
            target_pid = None
            pobj_t = players_by_key.get((def_id, str(target_name).lower()))
            if pobj_t:
                target_pid = pobj_t["id"]
                target_name = pobj_t["name"]
            elif is_near_throw and target_slot in far_slot_map:
                pobj_t = far_slot_map[target_slot]
                target_pid = pobj_t["id"]
                target_name = pobj_t["name"]

            # Ground-plane court coordinates: prefer tracked player foot homography (zero 3D height parallax)
            t_sec = float(ev["time_sec"])
            end_t = float(ev.get("end_t", t_sec + 0.4))
            res_str = ov.get("result", ev.get("result", "Miss"))
            is_block = bool(ov.get("isBlock", ev.get("is_block", res_str == "Block")))

            s_ground = lookup_player_ground_m(pos_lookup, thrower_slot, t_sec)
            if s_ground is not None:
                sx_m, sy_m = s_ground
            elif "start_px" in ev:
                sx_m, sy_m = court.px1080_to_m(float(ev["start_px"][0]), float(ev["start_px"][1]))
            else:
                sx_m, sy_m = (14.0 if is_near_throw else 4.0), 4.5

            use_target_ground = (
                res_str in ("Hit", "Block", "Catch")
                or float(ev.get("target_dist_px", 999.0)) <= 55.0
            )
            e_ground = (
                lookup_player_ground_m(pos_lookup, target_slot, end_t)
                if use_target_ground
                else None
            )
            if e_ground is not None:
                ex_m, ey_m = e_ground
            elif "end_px" in ev:
                ex_m, ey_m = court.px1080_to_m(float(ev["end_px"][0]), float(ev["end_px"][1]))
            else:
                ex_m, ey_m = (4.0 if is_near_throw else 14.0), 4.5

            sx_m = round(max(-1.0, min(court.length_m + 1.0, sx_m)), 2)
            sy_m = round(max(-0.8, min(court.width_m + 0.8, sy_m)), 2)
            ex_m = round(max(-1.0, min(court.length_m + 1.0, ex_m)), 2)
            ey_m = round(max(-0.8, min(court.width_m + 0.8, ey_m)), 2)

            if is_near_throw:
                norm_s = [round(court.length_m - sx_m, 2), round(court.width_m - sy_m, 2)]
                norm_e = [round(court.length_m - ex_m, 2), round(court.width_m - ey_m, 2)]
            else:
                norm_s = [sx_m, sy_m]
                norm_e = [ex_m, ey_m]

            set_team_counts[att_id]["throws"] += 1
            if res_str == "Hit":
                set_team_counts[att_id]["hits"] += 1
            elif res_str == "Block":
                set_team_counts[def_id]["blocksMade"] += 1
            elif res_str == "Catch":
                set_team_counts[def_id]["catchesMade"] += 1
                if is_block:
                    set_team_counts[def_id]["blocksMade"] += 1
            else:
                set_team_counts[att_id]["misses"] += 1

            exported_events.append(
                {
                    "id": ev_id,
                    "matchId": match_id,
                    "setNum": sn,
                    "half": int(s["half"]),
                    "timeSec": round(t_sec, 2),
                    "clipTimeSec": round(max(0.0, t_sec - start_s), 2),
                    "endClipTimeSec": round(max(0.0, end_t - start_s), 2),
                    "teamId": att_id,
                    "defTeamId": def_id,
                    "isNearThrow": is_near_throw,
                    "throwerName": thrower_name,
                    "throwerPlayerId": thrower_pid,
                    "targetName": target_name,
                    "targetPlayerId": target_pid,
                    "result": res_str,
                    "isBlock": is_block,
                    "peakSpeedMps": round(float(ev.get("peak_speed_mps", 0.0)), 1),
                    "startCourtM": [sx_m, sy_m],
                    "endCourtM": [ex_m, ey_m],
                    "normStartM": norm_s,
                    "normEndM": norm_e,
                    "notes": ov.get("notes", ev.get("notes", "")),
                    "humanVerified": bool(ov or ev.get("human_added")),
                }
            )

        set_team_stats = {}
        for tid, st in set_team_counts.items():
            set_team_stats[tid] = {
                **st,
                "hitRate": round(st["hits"] / st["throws"], 3) if st["throws"] > 0 else 0.0,
            }
            for k in ("throws", "hits", "blocksMade", "catchesMade", "misses"):
                team_totals[tid][k] += st[k]

        # Compute accurate Time on Court & Survival metrics for Near (and Far if lineup verified)
        player_stints = compute_player_stints_for_side(
            s, ed, players_json, "N", s["near_team"], near_slot_map
        )
        if far_slot_map:
            far_stints = compute_player_stints_for_side(
                s, ed, players_json, "F", s["far_team"], far_slot_map
            )
            player_stints.update(far_stints)

        momentum = build_momentum_timeline(
            s, set_events_raw, ed.get("viterbi_hits", []), ed.get("viterbi_catches", []), "Sweden", "England"
        )
        play_dur = round(max(1.0, float(s["end_sec"]) - float(s["rush_sec"])), 1)
        exported_sets.append(
            {
                "setNum": sn,
                "half": int(s["half"]),
                "startSec": start_s,
                "rushSec": float(s["rush_sec"]),
                "endSec": float(s["end_sec"]),
                "durationSec": int(s["duration_sec"]),
                "playDurationSec": play_dur,
                "nearTeamId": near_id,
                "farTeamId": far_id,
                "videoFile": f"set{sn:02d}_verified.mp4",
                "notes": s.get("notes", ""),
                "nearLineup": near_lineup,
                "farLineup": far_lineup,
                "playerStints": player_stints,
                "teamStats": set_team_stats,
                "viterbiHitsCount": len(ed.get("viterbi_hits", [])),
                "unmatchedViterbiCount": len(ed.get("unmatched_viterbi_hits", [])),
                "momentum": momentum,
            }
        )

    for tid, tot in team_totals.items():
        tot["hitRate"] = round(tot["hits"] / tot["throws"], 3) if tot["throws"] > 0 else 0.0

    # Canonical sorted player list
    players_list = sorted(
        players_by_key.values(),
        key=lambda p: (p["teamId"], int(p["jersey"]) if p["jersey"].isdigit() else 999, p["name"]),
    )

    match_payload = {
        "id": match_id,
        "tournamentId": "wc2026-bangkok",
        "title": "Sweden vs. England",
        "division": "Foam Men",
        "date": "2026-12-07",
        "venue": "Court 2 — Union Hall, Bangkok",
        "focusTeamId": "sweden",
        "teamAId": "sweden",
        "teamBId": "england",
        "originalVideoUrl": "https://drive.google.com/drive/search?q=2026-12-07%20Foam%20VM%20Men%20Sweden%20vs%20England",
        "pipelineVersion": "DodgeballVision v2.3",
        "court": {
            "lengthM": court.length_m,
            "widthM": court.width_m,
            "attackLineOffsetM": court.attack_line_offset_m,
        },
        "teamTotals": team_totals,
        "sets": exported_sets,
        "events": exported_events,
    }

    catalog = {
        "generatedAt": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "pipelineVersion": "DodgeballVision v2.3",
        "focusTeamId": "sweden",
        "tournaments": [
            {
                "id": "wc2026-bangkok",
                "name": "WDBF World Championship 2026",
                "location": "Union Hall, Bangkok, Thailand",
                "dates": "2026-12-07 to 2026-12-12",
            }
        ],
        "teams": [
            {"id": "sweden", "name": "Sweden", "short": "SWE", "primaryHex": "#facc15", "accentHex": "#005293"},
            {"id": "england", "name": "England", "short": "ENG", "primaryHex": "#f8fafc", "accentHex": "#dc2626"},
        ],
        "players": players_list,
        "matches": [
            {
                "id": match_id,
                "tournamentId": "wc2026-bangkok",
                "title": "Sweden vs. England",
                "division": "Foam Men",
                "date": "2026-12-07",
                "venue": "Court 2 — Union Hall, Bangkok",
                "teamAId": "sweden",
                "teamBId": "england",
                "setsCount": len(exported_sets),
                "totalThrows": len(exported_events),
                "teamTotals": team_totals,
                "originalVideoUrl": match_payload["originalVideoUrl"],
                "dataFile": f"/data/matches/{match_id}.json",
                "validation": {
                    "sets": [1, 5],
                    "set1ThrowF1": 0.98,
                    "set1HitF1": 1.00,
                    "set1OutcomeAcc": 1.00,
                    "set1ThrowerIdAcc": 1.00,
                    "set5ThrowF1": 0.95,
                    "set5ThrowerIdAcc": 1.00,
                },
            }
        ],
    }

    (DATA_DIR / "matches").mkdir(parents=True, exist_ok=True)
    (DATA_DIR / "catalog.json").write_text(json.dumps(catalog, indent=2) + "\n", encoding="utf-8")
    (DATA_DIR / "matches" / f"{match_id}.json").write_text(json.dumps(match_payload, indent=2) + "\n", encoding="utf-8")
    print(
        f"Exported {len(exported_sets)} sets, {len(exported_events)} events, "
        f"{len(players_list)} canonical players to {DATA_DIR}"
    )


if __name__ == "__main__":
    export_bangkok_swe_eng()
