"""Export all 7 WDBF WC 2026 Bangkok Tier A Foam matches + Review Queues into static JSON.

Reads DodgeballVision outputs via `wc2026_tier_a_foam_manifest.json`, merges verified
Sweden players across divisions under canonical IDs (`swe-<jersey>-<surname>`), pulls
per-set `winner_team` and `sweden_ball_share` from `wc2026_sweden.sqlite`, flags
synchronized multi-ball throws (`<= 0.7 s`), and copies per-match `review_queue.json`
files into `public/data/queues/<matchId>.json`.

Usage:
  python3 scripts/export_from_v2.py
  DODGEBALL_OUTPUTS_DIR=/path/to/outputs python3 scripts/export_from_v2.py
"""
from __future__ import annotations

import argparse
import bisect
import json
import re
import sqlite3
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

REPO_DIR = Path(__file__).resolve().parent.parent
PIPELINE_DIR = REPO_DIR / "pipeline"
sys.path.insert(0, str(PIPELINE_DIR))
from court import CourtGeometry  # noqa: E402
from paths import get_outputs_dir, get_pipeline_dir, resolve_manifest_entry  # noqa: E402

V2_DIR = get_pipeline_dir()
DATA_DIR = REPO_DIR / "public" / "data"
MANIFEST_PATHS = (
    PIPELINE_DIR / "configs" / "wc2026_tier_a_foam_manifest.json",
    PIPELINE_DIR / "configs" / "wc2026_tier_a_cloth_manifest.json",
)
ROSTERS_WC2026 = PIPELINE_DIR / "configs" / "wc2026_sweden_rosters.json"
SQLITE_PATH = get_outputs_dir(V2_DIR) / "canonical" / "wc2026_sweden.sqlite"

PUBLISHED_MATCH_IDS = (
    "wc2026-swe-eng",
    "wc2026-foam-men-pur",
    "wc2026-foam-women-eng",
    "wc2026-foam-mixed-hkg",
    "wc2026-foam-mixed-tpe",
    "wc2026-cloth-mixed-fra",
)

RAW_FILM_MANIFEST = REPO_DIR / "scripts" / "raw_film_matches.json"

TEAM_STYLES = {
    "sweden": {"name": "Sweden", "short": "SWE", "primaryHex": "#facc15", "accentHex": "#005293"},
    "england": {"name": "England", "short": "ENG", "primaryHex": "#f8fafc", "accentHex": "#dc2626"},
    "hong-kong": {"name": "Hong Kong", "short": "HKG", "primaryHex": "#ef4444", "accentHex": "#ffffff"},
    "france": {"name": "France", "short": "FRA", "primaryHex": "#2563eb", "accentHex": "#ef4444"},
    "australia": {"name": "Australia", "short": "AUS", "primaryHex": "#eab308", "accentHex": "#15803d"},
    "argentina": {"name": "Argentina", "short": "ARG", "primaryHex": "#38bdf8", "accentHex": "#ffffff"},
    "austria": {"name": "Austria", "short": "AUT", "primaryHex": "#ef4444", "accentHex": "#ffffff"},
    "chinese-taipei": {"name": "Chinese Taipei", "short": "TPE", "primaryHex": "#2563eb", "accentHex": "#ef4444"},
    "cote-d-ivoire": {"name": "Côte d'Ivoire", "short": "CIV", "primaryHex": "#f97316", "accentHex": "#16a34a"},
    "germany": {"name": "Germany", "short": "GER", "primaryHex": "#f8fafc", "accentHex": "#1e293b"},
    "india": {"name": "India", "short": "IND", "primaryHex": "#fb923c", "accentHex": "#2563eb"},
    "ireland": {"name": "Ireland", "short": "IRL", "primaryHex": "#16a34a", "accentHex": "#f97316"},
    "italy": {"name": "Italy", "short": "ITA", "primaryHex": "#3b82f6", "accentHex": "#16a34a"},
    "japan": {"name": "Japan", "short": "JPN", "primaryHex": "#e2e8f0", "accentHex": "#dc2626"},
    "malaysia": {"name": "Malaysia", "short": "MAS", "primaryHex": "#facc15", "accentHex": "#1e293b"},
    "new-zealand": {"name": "New Zealand", "short": "NZL", "primaryHex": "#94a3b8", "accentHex": "#0f172a"},
    "puerto-rico": {"name": "Puerto Rico", "short": "PUR", "primaryHex": "#38bdf8", "accentHex": "#dc2626"},
    "singapore": {"name": "Singapore", "short": "SGP", "primaryHex": "#ef4444", "accentHex": "#ffffff"},
    "south-africa": {"name": "South Africa", "short": "RSA", "primaryHex": "#16a34a", "accentHex": "#facc15"},
    "united-states": {"name": "United States", "short": "USA", "primaryHex": "#2563eb", "accentHex": "#dc2626"},
    "venezuela": {"name": "Venezuela", "short": "VEN", "primaryHex": "#991b1b", "accentHex": "#facc15"},
    "wales": {"name": "Wales", "short": "WAL", "primaryHex": "#dc2626", "accentHex": "#16a34a"},
}

PLACEHOLDER_PREFIXES = (
    "SWE-", "ENG-", "HKG-", "FRA-", "IND-", "ITA-", "JPN-", "PUR-",
    "HON-", "PUE-", "RED-", "TEAL-", "UNKNOWN",
)


def slugify(text: str) -> str:
    s = text.lower().strip()
    s = s.replace("ö", "o").replace("ä", "a").replace("å", "a").replace("é", "e").replace("'", "")
    return re.sub(r"[^a-z0-9]+", "-", s).strip("-")


def is_placeholder(name: str) -> bool:
    nm = str(name or "").strip().upper()
    return (not nm) or nm.startswith(PLACEHOLDER_PREFIXES)


def canonical_player_id(team_id: str, jersey: str, name: str) -> str:
    prefix = team_id[:3]
    j = str(jersey).strip() if str(jersey).strip() else "00"
    return f"{prefix}-{j}-{slugify(name)}"


def build_player_pos_lookup(players_json: dict) -> dict[str, tuple[list[float], list[tuple[float, float]]]]:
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
    start_s = float(set_info["start_sec"])
    end_s = float(set_info["end_sec"])
    near_name = set_info["near_team"]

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

    for ev in events:
        if "set_end_hit" in str(ev.get("notes", "")):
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
        if "set_end_hit" in str(e.get("notes", "")) and e.get("team") != team_name:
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


def annotate_multi_ball_sync(events: list[dict], window_sec: float = 0.7) -> None:
    by_set_team: dict[tuple[int, str], list[dict]] = defaultdict(list)
    for ev in events:
        by_set_team[(ev["setNum"], ev["teamId"])].append(ev)

    for grp in by_set_team.values():
        grp.sort(key=lambda e: e["timeSec"])
        n = len(grp)
        i = 0
        while i < n:
            j = i
            while j + 1 < n and (grp[j + 1]["timeSec"] - grp[j]["timeSec"]) <= window_sec:
                j += 1
            size = j - i + 1
            for k in range(i, j + 1):
                grp[k]["isMultiBallSync"] = size >= 2
                grp[k]["multiBallGroupSize"] = size
            i = j + 1


def load_sqlite_meta() -> tuple[dict, dict, dict]:
    """Return (matches_meta, sets_winner, sets_ball_share) keyed by manifest match_id."""
    matches_meta: dict[str, dict] = {}
    sets_winner: dict[tuple[str, int], str] = {}
    sets_ball_share: dict[tuple[str, int], float] = {}
    if not SQLITE_PATH.exists():
        return matches_meta, sets_winner, sets_ball_share
    conn = sqlite3.connect(str(SQLITE_PATH))
    cur = conn.cursor()
    for mid, court_s, date_s, off_res, off_score in cur.execute(
        "SELECT match_id, court, date, official_result, official_score FROM matches"
    ):
        matches_meta[mid] = {
            "court": court_s or "Ct ?",
            "date": date_s or "2026-12-07",
            "officialResult": off_res or "",
            "officialScore": off_score or "",
        }
    for mid, sn, winner in cur.execute("SELECT match_id, set_num, winner_team FROM sets"):
        if winner:
            sets_winner[(mid, int(sn))] = winner
    for mid, sn, bshare in cur.execute(
        "SELECT match_id, set_num, ROUND(AVG(sweden_ball_share), 3) FROM court_samples GROUP BY match_id, set_num"
    ):
        if bshare is not None:
            sets_ball_share[(mid, int(sn))] = float(bshare)
    conn.close()
    return matches_meta, sets_winner, sets_ball_share


def export_all_matches(only_ids: set[str] | None = None) -> None:
    manifest: list[dict] = []
    for mp in MANIFEST_PATHS:
        if mp.exists():
            manifest.extend(json.loads(mp.read_text(encoding="utf-8")))
    wc_rosters = json.loads(ROSTERS_WC2026.read_text(encoding="utf-8"))
    sqlite_matches, sqlite_winners, sqlite_ball_shares = load_sqlite_meta()

    # Build canonical Sweden jersey -> canonical player record across ALL Foam & Cloth divisions.
    # Foam divisions run first so full surnames (#52 Chegini, #72 Eriksson, #86 Uggla, #78 Sjöberg) win.
    swe_by_jersey: dict[str, dict] = {}
    swe_surname_to_jersey: dict[str, str] = {
        "browall": "94",
        "lindskog": "94",
        "emilia": "52",
        "lina": "72",
        "sigrid": "86",
        "cj": "78",
        "picasso": "2",
        "santi": "2",
    }
    for div_id in ("foam-men", "foam-women", "foam-mixed", "cloth-mixed", "cloth-men"):
        div_info = wc_rosters.get("divisions", {}).get(div_id, {})
        lbl = (
            div_info.get("division_label", div_id)
            .replace("Foam / ", "Foam ")
            .replace("Cloth / ", "Cloth ")
        )
        for p in div_info.get("players", []):
            j = str(int(p["jersey"])) if str(p["jersey"]).isdigit() else str(p["jersey"]).strip()
            sname = str(p["surname"])
            sname_ascii = str(p.get("surname_ascii", sname))
            if j not in swe_by_jersey:
                swe_by_jersey[j] = {
                    "id": canonical_player_id("sweden", j, sname),
                    "name": sname,
                    "jersey": j,
                    "teamId": "sweden",
                    "divisions": [lbl],
                }
            else:
                if lbl not in swe_by_jersey[j]["divisions"]:
                    swe_by_jersey[j]["divisions"].append(lbl)
            swe_surname_to_jersey.setdefault(sname.lower(), j)
            swe_surname_to_jersey.setdefault(sname_ascii.lower(), j)
            swe_surname_to_jersey.setdefault(str(p.get("name", "")).strip().lower(), j)

    # Global verified players catalog (zero placeholder IDs!)
    catalog_players: dict[str, dict] = {p["id"]: p for p in swe_by_jersey.values()}
    used_teams: set[str] = set()
    catalog_matches: list[dict] = []

    (DATA_DIR / "matches").mkdir(parents=True, exist_ok=True)
    (DATA_DIR / "queues").mkdir(parents=True, exist_ok=True)

    tot_sets_all = 0
    tot_events_all = 0
    exported_web_mids: set[str] = set()

    for raw_entry in manifest:
        entry = resolve_manifest_entry(raw_entry, base_dir=V2_DIR)
        manifest_mid = entry["match_id"]
        # Preserve legacy URL/GCS folder for verified Sweden vs England baseline
        web_mid = entry.get("legacy_ev_prefix", manifest_mid)
        if only_ids is not None and web_mid not in only_ids:
            continue
        exported_web_mids.add(web_mid)
        is_verified = entry.get("status") == "done_v2.3"
        review_status = "verified" if is_verified else "auto-draft"

        out_dir = Path(entry["outputs_dir"])
        sets_cfg = json.loads(Path(entry["sets_json"]).read_text(encoding="utf-8"))
        court = CourtGeometry.from_json(entry["court_json"])
        rosters_cfg = (
            json.loads(Path(entry["rosters_json"]).read_text(encoding="utf-8"))
            if entry.get("rosters_json") and Path(entry["rosters_json"]).exists()
            else {}
        )

        team_a_name = entry["team_a"]
        team_b_name = entry["team_b"]
        team_a_id = slugify(team_a_name)
        team_b_id = slugify(team_b_name)
        used_teams.add(team_a_id)
        used_teams.add(team_b_id)
        team_name_to_id = {team_a_name: team_a_id, team_b_name: team_b_id}

        overrides_path = out_dir / "review_overrides.json"
        overrides = json.loads(overrides_path.read_text(encoding="utf-8")) if overrides_path.exists() else {}
        far_lineups_cfg: dict[str, list[dict]] = overrides.get("set_far_lineups", {})
        near_lineups_override: dict[str, list[dict]] = overrides.get("set_near_lineups", {})
        event_overrides: dict[str, dict] = overrides.get("event_overrides", {})
        added_events_by_set: dict[str, list[dict]] = overrides.get("added_events_by_set", {})

        # Resolve per-match player lookup (Sweden merges globally by jersey; opponents stay scoped)
        match_players_by_key: dict[tuple[str, str], dict] = {}
        div_id = entry["division"]
        div_swe_by_surname: dict[str, dict] = {}
        for p in wc_rosters.get("divisions", {}).get(div_id, {}).get("players", []):
            j = str(int(p["jersey"])) if str(p["jersey"]).isdigit() else str(p["jersey"]).strip()
            pobj = swe_by_jersey[j]
            for alias_tok in (p["surname"], p.get("surname_ascii", p["surname"]), p.get("name", ""), pobj["name"]):
                al = str(alias_tok or "").strip().lower()
                if al:
                    div_swe_by_surname[al] = pobj
                    match_players_by_key[("sweden", al)] = pobj
            if j == "94":
                div_swe_by_surname["browall"] = pobj
                match_players_by_key[("sweden", "browall")] = pobj
            if j == "2":
                div_swe_by_surname["picasso"] = pobj
                match_players_by_key[("sweden", "picasso")] = pobj

        opp_jersey_lookup: dict[str, str] = {}
        for r_item in rosters_cfg.get("rosters", {}).get(team_b_name, []):
            if isinstance(r_item, dict) and r_item.get("name"):
                opp_jersey_lookup[r_item["name"].lower()] = str(r_item.get("jersey", ""))

        def resolve_verified_player(tid: str, name: str, jersey: str = "") -> dict | None:
            nm = str(name or "").strip()
            if is_placeholder(nm):
                return None
            j_clean = str(int(jersey)) if str(jersey).strip().isdigit() else str(jersey).strip()
            if tid == "sweden":
                if j_clean and j_clean in swe_by_jersey:
                    return swe_by_jersey[j_clean]
                nm_lc = nm.lower()
                if nm_lc in div_swe_by_surname:
                    return div_swe_by_surname[nm_lc]
                if nm_lc in swe_surname_to_jersey:
                    return swe_by_jersey[swe_surname_to_jersey[nm_lc]]
                # Match surname token for full names
                for tok in nm_lc.split():
                    if tok in div_swe_by_surname:
                        return div_swe_by_surname[tok]
                return None
            # Opponent player (only add verified/named opponents)
            key = (tid, nm.lower())
            if key not in match_players_by_key:
                j_use = j_clean or opp_jersey_lookup.get(nm.lower(), "")
                pid = canonical_player_id(tid, j_use, nm)
                pobj = {"id": pid, "name": nm, "jersey": j_use, "teamId": tid}
                match_players_by_key[key] = pobj
                catalog_players[pid] = pobj
            return match_players_by_key[key]

        exported_sets = []
        exported_events = []
        team_totals = {
            team_a_id: {"throws": 0, "hits": 0, "blocksMade": 0, "catchesMade": 0, "misses": 0},
            team_b_id: {"throws": 0, "hits": 0, "blocksMade": 0, "catchesMade": 0, "misses": 0},
        }
        v_matched_tot = 0
        v_total_tot = 0
        swe_near_total = 0
        swe_near_named = 0
        set_ball_shares: list[float] = []

        for s in sets_cfg:
            sn = int(s["set_num"])
            sn_key = str(sn)
            ev_path = out_dir / f"set{sn:02d}_events.json"
            if not ev_path.exists():
                continue
            ed = json.loads(ev_path.read_text(encoding="utf-8"))
            players_path = out_dir / f"set{sn:02d}_players.json"
            players_json = json.loads(players_path.read_text(encoding="utf-8")) if players_path.exists() else {}
            pos_lookup = build_player_pos_lookup(players_json) if players_json else {}

            near_id = team_name_to_id[s["near_team"]]
            far_id = team_name_to_id[s["far_team"]]
            start_s = float(s["start_sec"])

            # Near lineup
            near_slot_map: dict[str, dict] = {}
            near_lineup = []
            near_ov_src = near_lineups_override.get(sn_key) or rosters_cfg.get("set_near_lineups", {}).get(sn_key, [])
            if near_ov_src:
                for idx_p, p in enumerate(near_ov_src, 1):
                    pobj = resolve_verified_player(near_id, p.get("name", ""), str(p.get("jersey", "")))
                    slot = p.get("slot") or f"N{idx_p}"
                    if pobj:
                        near_slot_map[slot] = pobj
                        near_lineup.append({"playerId": pobj["id"], "name": pobj["name"], "jersey": pobj["jersey"], "slot": slot})
            else:
                for pid in sorted(k for k in players_json.get("players", {}) if k.startswith("N")):
                    pdata = players_json["players"][pid]
                    pobj = resolve_verified_player(near_id, pdata.get("name", ""), str(pdata.get("jersey", "")))
                    if pobj:
                        near_slot_map[pid] = pobj
                        near_lineup.append({"playerId": pobj["id"], "name": pobj["name"], "jersey": pobj["jersey"], "slot": pid})
                    else:
                        near_lineup.append({"playerId": "", "name": pdata.get("name", pid), "jersey": "", "slot": pid})

            # Sync slot_map by exact name in players_json if override list existed
            for pid, pdata in players_json.get("players", {}).items():
                if pid.startswith("N") and pid not in near_slot_map:
                    pobj = resolve_verified_player(near_id, pdata.get("name", ""), str(pdata.get("jersey", "")))
                    if pobj:
                        near_slot_map[pid] = pobj

            if near_id == "sweden":
                swe_near_total += 6
                swe_near_named += sum(1 for lp in near_lineup if lp.get("playerId"))

            # Far lineup (only if verified override exists)
            far_lineup = []
            far_slot_map: dict[str, dict] = {}
            for idx_p, p in enumerate(far_lineups_cfg.get(sn_key, []), 1):
                pobj = resolve_verified_player(far_id, p.get("name", ""), str(p.get("jersey", "")))
                if not pobj:
                    continue
                slot = p.get("slot") or f"F{idx_p}"
                far_slot_map[slot] = pobj
                far_lineup.append({"playerId": pobj["id"], "name": pobj["name"], "jersey": pobj["jersey"], "slot": slot})

            set_events_raw = list(ed["events"]) + list(added_events_by_set.get(sn_key, []))
            set_team_counts = {
                team_a_id: {"throws": 0, "hits": 0, "blocksMade": 0, "catchesMade": 0, "misses": 0},
                team_b_id: {"throws": 0, "hits": 0, "blocksMade": 0, "catchesMade": 0, "misses": 0},
            }

            set_exported_events = []
            for idx, ev in enumerate(set_events_raw, 1):
                ev_id = f"{web_mid}-s{sn:02d}-e{idx:02d}"
                ov = event_overrides.get(ev_id, {})
                if ov.get("delete"):
                    continue

                att_id = team_name_to_id[ov.get("team", ev["team"])]
                def_id = team_b_id if att_id == team_a_id else team_a_id
                is_near_throw = att_id == near_id

                thrower_name = ov.get("thrower", ev["thrower"])
                target_name = ov.get("target", ev.get("target") or "")
                thrower_slot = ev.get("thrower_id")
                target_slot = ev.get("target_id")

                pobj = resolve_verified_player(att_id, thrower_name)
                if not pobj and not is_near_throw and thrower_slot in far_slot_map:
                    pobj = far_slot_map[thrower_slot]
                if not pobj and is_near_throw and thrower_slot in near_slot_map:
                    pobj = near_slot_map[thrower_slot]
                thrower_pid = pobj["id"] if pobj else None
                if pobj:
                    thrower_name = pobj["name"]

                pobj_t = resolve_verified_player(def_id, target_name)
                if not pobj_t and is_near_throw and target_slot in far_slot_map:
                    pobj_t = far_slot_map[target_slot]
                if not pobj_t and not is_near_throw and target_slot in near_slot_map:
                    pobj_t = near_slot_map[target_slot]
                target_pid = pobj_t["id"] if pobj_t else None
                if pobj_t:
                    target_name = pobj_t["name"]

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

                use_target_ground = res_str in ("Hit", "Block", "Catch") or float(ev.get("target_dist_px", 999.0)) <= 55.0
                e_ground = lookup_player_ground_m(pos_lookup, target_slot, end_t) if use_target_ground else None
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

                set_exported_events.append(
                    {
                        "id": ev_id,
                        "matchId": web_mid,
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

            annotate_multi_ball_sync(set_exported_events)
            exported_events.extend(set_exported_events)

            set_team_stats = {}
            for tid, st in set_team_counts.items():
                set_team_stats[tid] = {
                    **st,
                    "hitRate": round(st["hits"] / st["throws"], 3) if st["throws"] > 0 else 0.0,
                }
                for k in ("throws", "hits", "blocksMade", "catchesMade", "misses"):
                    team_totals[tid][k] += st[k]

            player_stints = compute_player_stints_for_side(s, ed, players_json, "N", s["near_team"], near_slot_map)
            if far_slot_map:
                player_stints.update(compute_player_stints_for_side(s, ed, players_json, "F", s["far_team"], far_slot_map))

            momentum = build_momentum_timeline(
                s, set_events_raw, ed.get("viterbi_hits", []), ed.get("viterbi_catches", []), team_a_name, team_b_name
            )
            vh = len(ed.get("viterbi_hits", []))
            um = len(ed.get("unmatched_viterbi_hits", []))
            v_total_tot += vh
            v_matched_tot += vh - um

            w_name = sqlite_winners.get((manifest_mid, sn), "")
            winner_tid = team_name_to_id.get(w_name) if w_name else ("draw" if w_name == "Draw" else None)
            if w_name == "Draw":
                winner_tid = "draw"
            bshare = sqlite_ball_shares.get((manifest_mid, sn))
            if bshare is not None:
                set_ball_shares.append(bshare)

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
                    "winnerTeamId": winner_tid,
                    "swedenBallShare": bshare,
                    "videoFile": f"set{sn:02d}_verified.mp4",
                    "notes": s.get("notes", ""),
                    "nearLineup": near_lineup,
                    "farLineup": far_lineup,
                    "playerStints": player_stints,
                    "teamStats": set_team_stats,
                    "viterbiHitsCount": vh,
                    "unmatchedViterbiCount": um,
                    "momentum": momentum,
                }
            )

        for tid, tot in team_totals.items():
            tot["hitRate"] = round(tot["hits"] / tot["throws"], 3) if tot["throws"] > 0 else 0.0

        # Export per-match review queue JSON
        queue_file_rel = None
        src_q = (
            out_dir / "wc2026_swe_eng_review_queue.json"
            if is_verified
            else out_dir / "review_queue.json"
        )
        if src_q.exists():
            q_payload = json.loads(src_q.read_text(encoding="utf-8"))
            q_payload["matchId"] = web_mid
            dst_q = DATA_DIR / "queues" / f"{web_mid}.json"
            dst_q.write_text(json.dumps(q_payload, separators=(",", ":")) + "\n", encoding="utf-8")
            queue_file_rel = f"/data/queues/{web_mid}.json"

        meta_sq = sqlite_matches.get(manifest_mid, {})
        court_name = meta_sq.get("court", "Ct ?")
        match_date = meta_sq.get("date", "2026-12-07")
        avg_ball_share = round(sum(set_ball_shares) / len(set_ball_shares), 3) if set_ball_shares else None
        ocr_cov = round(swe_near_named / swe_near_total, 3) if swe_near_total > 0 else 0.0

        v_query = Path(entry["video_path"]).stem.replace(" ", "%20")
        orig_url = f"https://drive.google.com/drive/search?q={v_query}"

        match_payload = {
            "id": web_mid,
            "tournamentId": "wc2026-bangkok",
            "title": f"{team_a_name} vs. {team_b_name}",
            "division": entry["division_label"],
            "date": match_date,
            "venue": f"{court_name} — Union Hall, Bangkok",
            "courtName": court_name,
            "reviewStatus": review_status,
            "officialResult": meta_sq.get("officialResult", ""),
            "officialScore": meta_sq.get("officialScore", ""),
            "viterbiMatched": v_matched_tot,
            "viterbiTotal": v_total_tot,
            "sweNearOcrCoverage": ocr_cov,
            "swedenBallShare": avg_ball_share,
            "queueFile": queue_file_rel,
            "focusTeamId": "sweden",
            "teamAId": team_a_id,
            "teamBId": team_b_id,
            "originalVideoUrl": orig_url,
            "pipelineVersion": entry.get("pipeline_version", "DodgeballVision v2.4"),
            "court": {
                "lengthM": court.length_m,
                "widthM": court.width_m,
                "attackLineOffsetM": court.attack_line_offset_m,
            },
            "teamTotals": team_totals,
            "sets": exported_sets,
            "events": exported_events,
        }
        (DATA_DIR / "matches" / f"{web_mid}.json").write_text(
            json.dumps(match_payload, indent=2) + "\n", encoding="utf-8"
        )

        cat_entry = {
            "id": web_mid,
            "tournamentId": "wc2026-bangkok",
            "title": f"{team_a_name} vs. {team_b_name}",
            "division": entry["division_label"],
            "date": match_date,
            "venue": f"{court_name} — Union Hall, Bangkok",
            "courtName": court_name,
            "reviewStatus": review_status,
            "officialResult": meta_sq.get("officialResult", ""),
            "officialScore": meta_sq.get("officialScore", ""),
            "teamAId": team_a_id,
            "teamBId": team_b_id,
            "setsCount": len(exported_sets),
            "totalThrows": len(exported_events),
            "viterbiMatched": v_matched_tot,
            "viterbiTotal": v_total_tot,
            "sweNearOcrCoverage": ocr_cov,
            "swedenBallShare": avg_ball_share,
            "teamTotals": team_totals,
            "originalVideoUrl": orig_url,
            "dataFile": f"/data/matches/{web_mid}.json",
            "queueFile": queue_file_rel,
        }
        if is_verified:
            cat_entry["validation"] = {
                "sets": [1, 5],
                "set1ThrowF1": 0.98,
                "set1HitF1": 1.00,
                "set1OutcomeAcc": 1.00,
                "set1ThrowerIdAcc": 1.00,
                "set5ThrowF1": 0.95,
                "set5ThrowerIdAcc": 1.00,
            }
        catalog_matches.append(cat_entry)
        tot_sets_all += len(exported_sets)
        tot_events_all += len(exported_events)
        print(
            f"  {web_mid:24s} [{review_status:10s}] {court_name} | sets={len(exported_sets):2d} "
            f"events={len(exported_events):3d} viterbi={v_matched_tot}/{v_total_tot} "
            f"swe_id={ocr_cov*100:.1f}% ball_share={avg_ball_share} queue={'yes' if queue_file_rel else 'no'}"
        )

    # Export raw film-only matches (hosted on Cloudflare R2, no AI overlay or stats yet)
    if RAW_FILM_MANIFEST.exists():
        raw_entries = json.loads(RAW_FILM_MANIFEST.read_text(encoding="utf-8"))
        empty_stat = {"throws": 0, "hits": 0, "blocksMade": 0, "catchesMade": 0, "misses": 0, "hitRate": 0.0}
        for raw in raw_entries:
            raw_mid = raw["id"]
            if raw_mid in exported_web_mids:
                continue
            exported_web_mids.add(raw_mid)
            ta_name = raw.get("teamA", "Sweden")
            tb_name = raw.get("teamB", "Opponent")
            ta_id = slugify(ta_name)
            tb_id = slugify(tb_name)
            used_teams.add(ta_id)
            used_teams.add(tb_id)
            court_name = raw.get("courtName") or "WC 2026"
            vbase = (raw.get("videoBaseUrl") or "").strip().rstrip("/")
            parts = raw.get("parts") or [{"label": "Full Match", "videoFile": "full_match.mp4", "durationSec": 0}]
            raw_sets = []
            for idx_p, pt in enumerate(parts, 1):
                dur_s = int(pt.get("durationSec", 0))
                raw_sets.append(
                    {
                        "setNum": idx_p,
                        "half": 1,
                        "startSec": 0.0,
                        "rushSec": 0.0,
                        "endSec": float(dur_s),
                        "durationSec": dur_s,
                        "playDurationSec": float(dur_s),
                        "nearTeamId": ta_id,
                        "farTeamId": tb_id,
                        "videoFile": pt["videoFile"],
                        "label": pt.get("label", "Full Match"),
                        "notes": "",
                        "nearLineup": [],
                        "farLineup": [],
                        "teamStats": {ta_id: dict(empty_stat), tb_id: dict(empty_stat)},
                        "viterbiHitsCount": 0,
                        "unmatchedViterbiCount": 0,
                        "momentum": [],
                    }
                )
            raw_totals = {ta_id: dict(empty_stat), tb_id: dict(empty_stat)}
            raw_payload = {
                "id": raw_mid,
                "tournamentId": "wc2026-bangkok",
                "title": raw["title"],
                "division": raw["division"],
                "date": raw.get("date", "2026-12-07"),
                "venue": f"{court_name} — Union Hall, Bangkok",
                "courtName": court_name,
                "reviewStatus": "film-only",
                "officialResult": raw.get("officialResult", ""),
                "officialScore": raw.get("officialScore", ""),
                "focusTeamId": "sweden",
                "teamAId": ta_id,
                "teamBId": tb_id,
                "originalVideoUrl": "",
                "videoBaseUrl": vbase or None,
                "pipelineVersion": "Raw Film",
                "court": {"lengthM": 18.0, "widthM": 9.0, "attackLineOffsetM": 3.0},
                "teamTotals": raw_totals,
                "sets": raw_sets,
                "events": [],
            }
            (DATA_DIR / "matches" / f"{raw_mid}.json").write_text(
                json.dumps(raw_payload, indent=2) + "\n", encoding="utf-8"
            )
            cat_raw = {
                "id": raw_mid,
                "tournamentId": "wc2026-bangkok",
                "title": raw["title"],
                "division": raw["division"],
                "date": raw.get("date", "2026-12-07"),
                "venue": f"{court_name} — Union Hall, Bangkok",
                "courtName": court_name,
                "reviewStatus": "film-only",
                "officialResult": raw.get("officialResult", ""),
                "officialScore": raw.get("officialScore", ""),
                "teamAId": ta_id,
                "teamBId": tb_id,
                "setsCount": 0,
                "totalThrows": 0,
                "teamTotals": raw_totals,
                "originalVideoUrl": "",
                "videoBaseUrl": vbase or None,
                "dataFile": f"/data/matches/{raw_mid}.json",
            }
            catalog_matches.append(cat_raw)
            print(f"  {raw_mid:24s} [film-only ] {court_name} | parts={len(raw_sets)} base={vbase or 'default'}")

    # Prune stale match/queue JSON files for hidden matches (reversible with --all)
    for subdir in ("matches", "queues"):
        for stale in (DATA_DIR / subdir).glob("*.json"):
            if stale.stem not in exported_web_mids:
                stale.unlink()
                print(f"  pruned stale {subdir}/{stale.name}")

    teams_list = [
        {"id": tid, **TEAM_STYLES.get(tid, {"name": tid.title(), "short": tid[:3].upper(), "primaryHex": "#cbd5e1", "accentHex": "#334155"})}
        for tid in sorted(used_teams, key=lambda x: (0 if x == "sweden" else 1, x))
    ]
    players_list = sorted(
        catalog_players.values(),
        key=lambda p: (0 if p["teamId"] == "sweden" else 1, p["teamId"], int(p["jersey"]) if str(p["jersey"]).isdigit() else 999, p["name"]),
    )

    catalog = {
        "generatedAt": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "pipelineVersion": "DodgeballVision v2.4",
        "focusTeamId": "sweden",
        "tournaments": [
            {
                "id": "wc2026-bangkok",
                "name": "WDBF World Championship 2026",
                "location": "Union Hall, Bangkok, Thailand",
                "dates": "2026-12-07 to 2026-12-12",
            }
        ],
        "teams": teams_list,
        "players": players_list,
        "matches": catalog_matches,
    }
    (DATA_DIR / "catalog.json").write_text(json.dumps(catalog, indent=2) + "\n", encoding="utf-8")
    print(
        f"\nExported {len(catalog_matches)} matches, {tot_sets_all} sets, {tot_events_all} events, "
        f"{len(players_list)} verified players, {len(teams_list)} teams to {DATA_DIR}"
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Export WC 2026 DodgeballVision outputs to public/data.")
    group = ap.add_mutually_exclusive_group()
    group.add_argument("--all", action="store_true", help="Export all matches in the manifest.")
    group.add_argument("--only", help="Comma-separated web match IDs to export.")
    args = ap.parse_args()
    if args.all:
        only_ids = None
    elif args.only:
        only_ids = {s.strip() for s in args.only.split(",") if s.strip()}
    else:
        only_ids = set(PUBLISHED_MATCH_IDS)
    export_all_matches(only_ids=only_ids)
