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


def export_bangkok_swe_eng() -> None:
    out_v2 = V2_DIR / "outputs" / "bangkok_swe_eng"
    sets_cfg = json.loads((V2_DIR / "configs" / "bangkok_swe_eng_sets.json").read_text())
    rosters_cfg = json.loads((V2_DIR / "configs" / "bangkok_rosters.json").read_text())
    court = CourtGeometry.from_json(V2_DIR / "configs" / "bangkok_court2.json")

    match_id = "wc2026-swe-eng"
    team_name_to_id = {"Sweden": "sweden", "England": "england"}

    # Build canonical player registry from all verified near-court lineups
    players_by_key: dict[tuple[str, str], dict] = {}  # (team_id, name_lower) -> player dict
    for s in sets_cfg:
        sn = str(s["set_num"])
        tid = team_name_to_id[s["near_team"]]
        for p in rosters_cfg["set_near_lineups"].get(sn, []):
            key = (tid, p["name"].lower())
            if key not in players_by_key:
                pid = canonical_player_id(tid, p.get("jersey", ""), p["name"])
                players_by_key[key] = {
                    "id": pid,
                    "name": p["name"],
                    "jersey": p.get("jersey", ""),
                    "teamId": tid,
                }

    exported_sets = []
    exported_events = []
    team_totals = {
        "sweden": {"throws": 0, "hits": 0, "blocksMade": 0, "catchesMade": 0, "misses": 0},
        "england": {"throws": 0, "hits": 0, "blocksMade": 0, "catchesMade": 0, "misses": 0},
    }

    for s in sets_cfg:
        sn = int(s["set_num"])
        ed = json.loads((out_v2 / f"set{sn:02d}_events.json").read_text())
        players_path = out_v2 / f"set{sn:02d}_players.json"
        pos_lookup = (
            build_player_pos_lookup(json.loads(players_path.read_text()))
            if players_path.exists()
            else {}
        )
        near_id = team_name_to_id[s["near_team"]]
        far_id = team_name_to_id[s["far_team"]]
        start_s = float(s["start_sec"])

        near_lineup = []
        for p in rosters_cfg["set_near_lineups"].get(str(sn), []):
            pobj = players_by_key[(near_id, p["name"].lower())]
            near_lineup.append({"playerId": pobj["id"], "name": pobj["name"], "jersey": pobj["jersey"]})

        set_events_raw = ed["events"]
        for idx, ev in enumerate(set_events_raw, 1):
            att_id = team_name_to_id[ev["team"]]
            def_id = "england" if att_id == "sweden" else "sweden"
            is_near_throw = (att_id == near_id)

            thrower_pid = None
            if is_near_throw:
                pobj = players_by_key.get((att_id, ev["thrower"].lower()))
                if pobj:
                    thrower_pid = pobj["id"]

            target_pid = None
            if not is_near_throw and ev.get("target"):
                pobj = players_by_key.get((def_id, ev["target"].lower()))
                if pobj:
                    target_pid = pobj["id"]

            # Ground-plane court coordinates: prefer tracked player foot homography (zero 3D height parallax)
            t_sec = float(ev["time_sec"])
            end_t = float(ev.get("end_t", t_sec + 0.4))
            res_str = ev.get("result", "Miss")

            s_ground = lookup_player_ground_m(pos_lookup, ev.get("thrower_id"), t_sec)
            if s_ground is not None:
                sx_m, sy_m = s_ground
            else:
                sx_m, sy_m = court.px1080_to_m(float(ev["start_px"][0]), float(ev["start_px"][1]))

            use_target_ground = (
                res_str in ("Hit", "Block", "Catch")
                or float(ev.get("target_dist_px", 999.0)) <= 55.0
            )
            e_ground = (
                lookup_player_ground_m(pos_lookup, ev.get("target_id"), end_t)
                if use_target_ground
                else None
            )
            if e_ground is not None:
                ex_m, ey_m = e_ground
            else:
                ex_m, ey_m = court.px1080_to_m(float(ev["end_px"][0]), float(ev["end_px"][1]))

            sx_m = round(max(-1.0, min(court.length_m + 1.0, sx_m)), 2)
            sy_m = round(max(-0.8, min(court.width_m + 0.8, sy_m)), 2)
            ex_m = round(max(-1.0, min(court.length_m + 1.0, ex_m)), 2)
            ey_m = round(max(-0.8, min(court.width_m + 0.8, ey_m)), 2)

            # Attack-normalized coordinates: always throwing from left half (x=0..9) toward right half (x=9..18)
            if is_near_throw:
                # Near is x=9..18 throwing toward x=0..9 -> flip both axes so attack is always L->R
                norm_s = [round(court.length_m - sx_m, 2), round(court.width_m - sy_m, 2)]
                norm_e = [round(court.length_m - ex_m, 2), round(court.width_m - ey_m, 2)]
            else:
                norm_s = [sx_m, sy_m]
                norm_e = [ex_m, ey_m]

            exported_events.append(
                {
                    "id": f"{match_id}-s{sn:02d}-e{idx:02d}",
                    "matchId": match_id,
                    "setNum": sn,
                    "half": int(s["half"]),
                    "timeSec": round(t_sec, 2),
                    "clipTimeSec": round(max(0.0, t_sec - start_s), 2),
                    "endClipTimeSec": round(max(0.0, end_t - start_s), 2),
                    "teamId": att_id,
                    "defTeamId": def_id,
                    "isNearThrow": is_near_throw,
                    "throwerName": ev["thrower"],
                    "throwerPlayerId": thrower_pid,
                    "targetName": ev.get("target") or "",
                    "targetPlayerId": target_pid,
                    "result": res_str,
                    "isBlock": bool(ev.get("is_block", res_str == "Block")),
                    "peakSpeedMps": round(float(ev.get("peak_speed_mps", 0.0)), 1),
                    "startCourtM": [sx_m, sy_m],
                    "endCourtM": [ex_m, ey_m],
                    "normStartM": norm_s,
                    "normEndM": norm_e,
                    "notes": ev.get("notes", ""),
                }
            )

        set_team_stats = {}
        for tname, tid in team_name_to_id.items():
            st = ed["team_stats"][tname]
            set_team_stats[tid] = {
                "throws": int(st["throws"]),
                "hits": int(st["hits"]),
                "blocksMade": int(st["blocks_made"]),
                "catchesMade": int(st["catches_made"]),
                "misses": int(st["misses"]),
                "hitRate": round(float(st["hit_rate"]), 3),
            }
            team_totals[tid]["throws"] += int(st["throws"])
            team_totals[tid]["hits"] += int(st["hits"])
            team_totals[tid]["blocksMade"] += int(st["blocks_made"])
            team_totals[tid]["catchesMade"] += int(st["catches_made"])
            team_totals[tid]["misses"] += int(st["misses"])

        momentum = build_momentum_timeline(
            s, set_events_raw, ed.get("viterbi_hits", []), ed.get("viterbi_catches", []), "Sweden", "England"
        )
        exported_sets.append(
            {
                "setNum": sn,
                "half": int(s["half"]),
                "startSec": start_s,
                "rushSec": float(s["rush_sec"]),
                "endSec": float(s["end_sec"]),
                "durationSec": int(s["duration_sec"]),
                "nearTeamId": near_id,
                "farTeamId": far_id,
                "videoFile": f"set{sn:02d}_verified.mp4",
                "notes": s.get("notes", ""),
                "nearLineup": near_lineup,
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
