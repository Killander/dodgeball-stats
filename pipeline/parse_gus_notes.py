"""Parse Gus's verbatim play-by-play dodgeball transcript into structured ground-truth artifacts.

Outputs under v2/ground_truth/gus_play_by_play/:
  - parsed_all.json
  - parsed_all.csv
  - games/<section_slug>__<game_slug>.csv
  - summary_stats.json
  - CATALOG.md
"""
from __future__ import annotations

import csv
import json
import re
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import List, Optional, Tuple


from paths import get_videos_dir

BASE_DIR = Path(__file__).resolve().parent / "ground_truth" / "gus_play_by_play"
RAW_PATH = BASE_DIR / "gus_play_by_play_raw.txt"
GAMES_DIR = BASE_DIR / "games"
VIDEO_DIR = get_videos_dir() / "2026-04 Foam Open 2026 (YouTube)"

SECTION_META = {
    "STOCKHOLM APR 2026, FOAM CAMP, SAT MIXED (POST LUNCH), COURT 1 (YouTube)": {
        "slug": "stockholm_apr2026_foam_camp_court1",
        "youtube_urls": [],
        "local_files": [],
        "status": "NOT FOUND (likely unlisted YouTube video — request link from Gus)",
    },
    "FOAM OPEN 2026, FINALS, GDA VS SUPER TROOPERS": {
        "slug": "foam_open_2026_finals",
        "youtube_urls": [
            "https://www.youtube.com/watch?v=_PQqdPWEzv8",
            "https://www.youtube.com/watch?v=a2HMtWKN_Ag",
        ],
        "local_files": [
            str(VIDEO_DIR / "Foam Open 2026 ｜ Final ｜ GDA vs Super Troopers ｜ Angle 1 ｜ First Half [_PQqdPWEzv8].mp4"),
            str(VIDEO_DIR / "Foam Open 2026 ｜ Final ｜ GDA vs Super Troopers [a2HMtWKN_Ag].mp4"),
        ],
        "status": "FOUND & DOWNLOADED",
    },
    "FOAM OPEN 2026, SATURDAY, COURT 1": {
        "slug": "foam_open_2026_sat_court1",
        "youtube_urls": ["https://www.youtube.com/watch?v=__dS4YRQL94"],
        "local_files": [
            str(VIDEO_DIR / "Foam Open 2026 ｜ Saturday ｜ Court 1 ｜ Whole Day [__dS4YRQL94].mp4"),
        ],
        "status": "FOUND & DOWNLOADING/DOWNLOADED",
    },
    "FOAM OPEN 2026, SATURDAY, COURT 2": {
        "slug": "foam_open_2026_sat_court2",
        "youtube_urls": [
            "https://www.youtube.com/watch?v=d8gaQmt705U",
            "https://www.youtube.com/watch?v=u8gnetTECbs",
        ],
        "local_files": [
            str(VIDEO_DIR / "Foam Open 2026 ｜ Saturday ｜ Court 2 ｜ Part 1 [d8gaQmt705U].mp4"),
            str(VIDEO_DIR / "Foam Open 2026 ｜ Saturday ｜ Court 2 ｜ Part 2 [u8gnetTECbs].mp4"),
        ],
        "status": "FOUND & DOWNLOADING/DOWNLOADED",
    },
    "FOAM CAMP LUND, SATURDAY, GOPRO": {
        "slug": "foam_camp_lund_sat_gopro",
        "youtube_urls": [],
        "local_files": [],
        "status": "NOT FOUND (likely private GoPro files / unlisted Drive — request link from Gus)",
    },
}

PLAYER_ALIASES = {
    "paulas": "Paula S",
    "paula s": "Paula S",
    "paulab": "Paula B",
    "paula b": "Paula B",
    "carol": "Carol",
    "carole": "Carol",
    "christoffer": "Christoffer Killander",
    "christofferk": "Christoffer Killander",
    "killander": "Christoffer Killander",
    "jon": "Jonathan",
    "jonathan": "Jonathan",
    "fredrik": "Fredrik Jonsby",
    "fredrik jonsby": "Fredrik Jonsby",
    "jonsby": "Fredrik Jonsby",
    "tasha": "Tamara Tasha Matic",
    "tamara": "Tamara Tasha Matic",
    "bostrom": "Boström",
    "ludvig": "Ludvig",
}


def canonical_player(raw: str) -> str:
    s = raw.strip()
    if not s:
        return ""
    # Handle "they" / "the Quickstart" / compound targets separately
    low = s.lower()
    if low in PLAYER_ALIASES:
        return PLAYER_ALIASES[low]
    return s


def canonical_players_field(raw: str) -> str:
    if not raw:
        return ""
    parts = [p.strip() for p in re.split(r"\s+and\s+", raw.strip()) if p.strip()]
    return "; ".join(canonical_player(p) for p in parts)


def slugify(text: str) -> str:
    s = re.sub(r"\([^)]*\)", "", text).strip().lower()
    s = re.sub(r"[^a-z0-9]+", "_", s).strip("_")
    return s or "game"


def parse_mmss_digits(tok: str) -> Optional[float]:
    """Convert bare 3-4 digit MMSS markers (e.g. '329' -> 209.0, '4142' -> 2502.0)."""
    if not re.fullmatch(r"\d{3,4}", tok):
        return None
    val = int(tok)
    mm, ss = divmod(val, 100)
    if ss >= 60:
        return None
    return float(mm * 60 + ss)


def fmt_mmss(sec: Optional[float]) -> str:
    if sec is None:
        return ""
    s = int(round(sec))
    h, r = divmod(s, 3600)
    m, sec_i = divmod(r, 60)
    if h > 0:
        return f"{h}:{m:02d}:{sec_i:02d}"
    return f"{m:02d}:{sec_i:02d}"


def split_multi_events(line: str) -> List[str]:
    """Split lines where another event immediately follows a parenthetical coach comment."""
    # Pattern: <event1> (<comment>) <event2> [(<comment2>)]
    # Repeatedly split on ') ' followed by a capitalized actor + verb.
    pieces: List[str] = []
    cur = line.strip()
    split_re = re.compile(
        r"^(.*?\([^)]*\))\s+((?:[A-Z][A-Za-z0-9' ]+?)\s+(?:threw|hit|missed|dodged|blocked|caught|got|stepped)\b.*)$"
    )
    while True:
        m = split_re.match(cur)
        if not m:
            break
        pieces.append(m.group(1).strip())
        cur = m.group(2).strip()
    pieces.append(cur)
    return pieces


def extract_comment_and_ts(clause: str) -> Tuple[str, str, Optional[float]]:
    """Strip parenthetical comments from clause and pull any embedded MMSS timestamp."""
    comments = re.findall(r"\(([^)]*)\)", clause)
    cleaned = re.sub(r"\s*\([^)]*\)", "", clause).strip()
    comment_str = " | ".join(c.strip() for c in comments if c.strip())
    ts_sec: Optional[float] = None
    if comment_str:
        # Look for exact numeric tokens that look like Gus's MMSS markers:
        # e.g. "(1011)", "(1915)", "... 554, ...", "... 735", "... 833", "... 1238", "... 1444", "... 1501", "... 2829", "... 4142"
        for tok in re.findall(r"(?<![A-Za-z0-9:])(\d{3,4})(?![A-Za-z0-9:])", comment_str):
            cand = parse_mmss_digits(tok)
            if cand is not None and 180 <= cand <= 3600:
                ts_sec = cand
                break
    return cleaned, comment_str, ts_sec


@dataclass
class ParsedEvent:
    global_index: int
    raw_line_num: int
    section: str
    section_slug: str
    game: str
    game_slug: str
    event_index_in_game: int
    timestamp_sec: Optional[float]
    timestamp_mmss: str
    event_type: str        # Throw | Dodge | Block | Catch | HitVictim | LineFault | Unparsed
    outcome: str           # Hit | Miss | Block | Catch | LineFault | LinkedDodge | StandaloneDodge | ...
    linked_to_prev_throw: bool
    thrower_raw: str
    thrower_canonical: str
    target_raw: str
    target_canonical: str
    defender_raw: str
    defender_canonical: str
    coach_comment: str
    raw_clause: str


# Regexes for throw clauses
RE_THREW_AT_OUTCOME = re.compile(
    r"^(?P<actor>.+?)\s+threw\s+(?:at|on)\s+(?P<target>.+?)\s+and\s+(?P<rest>(?:missed|hit|got\s+blocked|ball\s+got\s+blocked|got\s+caught|ball\s+got\s+caught|caught|.+?\s+(?:blocked|caught|dodged))\b.*)$",
    re.IGNORECASE,
)
RE_THREW_SIMPLE = re.compile(
    r"^(?P<actor>.+?)\s+threw\s+and\s+(?P<rest>.+)$",
    re.IGNORECASE,
)
RE_THREW_BALL_AND = re.compile(
    r"^(?P<actor>.+?)\s+threw\s+a\s+ball\s+and\s+(?P<rest>.+)$",
    re.IGNORECASE,
)
RE_HIT_SHORT = re.compile(r"^(?P<actor>[A-Z][A-Za-z0-9 ]+?)\s+hit\s+(?P<target>[A-Z][A-Za-z0-9 ]+)$")
RE_MISS_SHORT = re.compile(r"^(?P<actor>[A-Z][A-Za-z0-9 ]+?)\s+missed$")

RE_DODGED = re.compile(r"^(?P<actor>.+?)\s+dodged(?:\s+it)?$", re.IGNORECASE)
RE_BLOCKED = re.compile(r"^(?P<actor>.+?)\s+blocked(?:\s+(?P<obj>.+))?$", re.IGNORECASE)
RE_CAUGHT = re.compile(r"^(?P<actor>.+?)\s+caught\s+(?:(?P<obj>.+'s\s+ball|a\s+ball|the\s+ball|one\s+ball|ball|it)\b.*)$", re.IGNORECASE)
RE_GOT_HIT = re.compile(r"^(?P<actor>.+?)\s+got\s+hit(?:\s+out)?$", re.IGNORECASE)
RE_LINE_FAULT = re.compile(
    r"^(?P<actor>.+?)\s+(?:stepped\s+(?:on|over)\s+the\s+(?:middle\s+)?line|got\s+out\s+by\s+stepping\s+(?:on|over)\s+the\s+(?:middle\s+)?line).*$",
    re.IGNORECASE,
)
RE_CAUGHT_ONE_HIT_BY = re.compile(
    r"^(?P<actor>.+?)\s+caught\s+one\s+ball\s+but\s+hit\s+out\s+by\s+(?P<throwers>.+)$",
    re.IGNORECASE,
)


def parse_throw_rest(target_raw: str, rest: str) -> Tuple[str, str, str]:
    """Return (outcome, final_target_raw, defender_raw)."""
    r = rest.strip().rstrip(".")
    rl = r.lower()

    if rl == "missed" or rl.startswith("missed "):
        m_on = re.match(r"missed\s+on\s+(.+)$", r, re.IGNORECASE)
        if m_on and not target_raw:
            return "Miss", m_on.group(1).strip(), ""
        return "Miss", target_raw, ""

    if rl == "hit" or rl == "hit both":
        return "Hit", target_raw, ""

    if rl.startswith("hit "):
        # e.g. "hit Augustine and Adnan", "hit Emmanuel and Killander", "hit Tim and Dmitri"
        extra = r[4:].strip()
        return "Hit", extra, ""

    if rl in ("got blocked", "ball got blocked"):
        return "Block", target_raw, target_raw

    m_blk = re.match(r"^(?P<def>.+?)\s+blocked(?:\s+it|\s+the\s+ball)?$", r, re.IGNORECASE)
    if m_blk:
        defender = m_blk.group("def").strip()
        return "Block", target_raw or defender, defender

    if rl in ("got caught", "ball got caught", "caught it", "caught the ball", "caught a ball"):
        return "Catch", target_raw, target_raw

    m_cat = re.match(r"^(?P<def>.+?)\s+caught(?:\s+it|\s+the\s+ball|\s+a\s+ball)?$", r, re.IGNORECASE)
    if m_cat:
        defender = m_cat.group("def").strip()
        return "Catch", target_raw or defender, defender

    m_dod = re.match(r"^(?P<def>.+?)\s+dodged(?:\s+it)?$", r, re.IGNORECASE)
    if m_dod:
        defender = m_dod.group("def").strip()
        return "Miss", target_raw or defender, defender

    return "UnknownThrow", target_raw, ""


def is_header_or_rule(line: str) -> bool:
    s = line.strip()
    if not s:
        return True
    if set(s) <= {"=", "-"} and len(s) >= 3:
        return True
    if s in ("DODGEBALL GAME NOTES: FULL PLAY BY PLAY", "Notes in brackets are coach comments."):
        return True
    return False


def main() -> None:
    GAMES_DIR.mkdir(parents=True, exist_ok=True)
    raw_lines = RAW_PATH.read_text(encoding="utf-8").splitlines()

    events: List[ParsedEvent] = []
    unparsed: List[Tuple[int, str]] = []
    section_headers: List[str] = []
    game_time_ranges: dict[str, str] = {}

    cur_section = ""
    cur_section_slug = ""
    cur_game = ""
    cur_game_slug = ""
    game_event_idx = 0
    pending_ts: Optional[float] = None
    last_throw_event: Optional[ParsedEvent] = None

    i = 0
    while i < len(raw_lines):
        line_num = i + 1
        line = raw_lines[i].strip()

        # Section banner: ==== \n TITLE \n ====
        if line.startswith("====") and i + 2 < len(raw_lines) and raw_lines[i + 2].strip().startswith("===="):
            cur_section = raw_lines[i + 1].strip()
            meta = SECTION_META.get(cur_section, {"slug": slugify(cur_section)})
            cur_section_slug = meta["slug"]
            section_headers.append(cur_section)
            cur_game = ""
            cur_game_slug = ""
            last_throw_event = None
            i += 3
            continue

        # Game header: TITLE \n -----
        if i + 1 < len(raw_lines):
            nxt = raw_lines[i + 1].strip()
            if nxt.startswith("---") and set(nxt) == {"-"} and len(nxt) >= 5 and line and not is_header_or_rule(line):
                cur_game = line
                cur_game_slug = slugify(cur_game)
                game_event_idx = 0
                last_throw_event = None
                tm = re.search(r"\(([\d:]+\s+to\s+[\d:]+)\)", cur_game)
                if tm:
                    game_time_ranges[f"{cur_section_slug}__{cur_game_slug}"] = tm.group(1)
                i += 2
                continue

        if is_header_or_rule(line):
            i += 1
            continue

        # Bare timestamp line (e.g. "329")
        if re.fullmatch(r"\d{3,4}", line):
            pending_ts = parse_mmss_digits(line)
            i += 1
            continue

        for clause in split_multi_events(line):
            cleaned, comment, embedded_ts = extract_comment_and_ts(clause)
            ts = embedded_ts if embedded_ts is not None else pending_ts
            pending_ts = None

            ev_type = "Unparsed"
            outcome = ""
            linked = False
            thrower = target = defender = ""

            m = RE_THREW_AT_OUTCOME.match(cleaned)
            if m:
                thrower = m.group("actor").strip()
                tgt = m.group("target").strip()
                outcome, target, defender = parse_throw_rest(tgt, m.group("rest"))
                ev_type = "Throw"
            elif (m := RE_THREW_SIMPLE.match(cleaned)) or (m := RE_THREW_BALL_AND.match(cleaned)):
                thrower = m.group("actor").strip()
                outcome, target, defender = parse_throw_rest("", m.group("rest"))
                ev_type = "Throw"
            elif (m := RE_HIT_SHORT.match(cleaned)):
                ev_type, outcome = "Throw", "Hit"
                thrower, target = m.group("actor").strip(), m.group("target").strip()
            elif (m := RE_MISS_SHORT.match(cleaned)):
                ev_type, outcome = "Throw", "Miss"
                thrower = m.group("actor").strip()
            elif (m := RE_CAUGHT_ONE_HIT_BY.match(cleaned)):
                ev_type, outcome = "Catch", "CatchThenHit"
                defender = m.group("actor").strip()
                target = defender
                thrower = m.group("throwers").strip()
            elif (m := RE_DODGED.match(cleaned)):
                actor = m.group("actor").strip()
                ev_type = "Dodge"
                target = actor
                defender = actor
                if last_throw_event and last_throw_event.outcome == "Miss":
                    actor_c = canonical_player(actor)
                    tgt_c = last_throw_event.target_canonical
                    if not tgt_c or actor_c == tgt_c or actor.lower() in last_throw_event.target_raw.lower():
                        linked = True
                        outcome = "LinkedDodge"
                        if not last_throw_event.target_raw:
                            last_throw_event.target_raw = actor
                            last_throw_event.target_canonical = actor_c
                    else:
                        outcome = "StandaloneDodge"
                else:
                    outcome = "StandaloneDodge"
            elif (m := RE_BLOCKED.match(cleaned)):
                ev_type, outcome = "Block", "Block"
                defender = m.group("actor").strip()
                obj = (m.group("obj") or "").strip()
                if obj.lower().endswith("'s ball"):
                    thrower = obj[:-7].strip()
                target = defender
            elif (m := RE_CAUGHT.match(cleaned)):
                ev_type, outcome = "Catch", "Catch"
                defender = m.group("actor").strip()
                obj = (m.group("obj") or "").strip()
                if obj.lower().endswith("'s ball"):
                    thrower = obj[:-7].strip()
                target = defender
            elif (m := RE_GOT_HIT.match(cleaned)):
                ev_type, outcome = "HitVictim", "GotHit"
                target = m.group("actor").strip()
            elif (m := RE_LINE_FAULT.match(cleaned)):
                ev_type, outcome = "LineFault", "LineFault"
                target = m.group("actor").strip()
            else:
                unparsed.append((line_num, clause))

            game_event_idx += 1
            ev = ParsedEvent(
                global_index=len(events) + 1,
                raw_line_num=line_num,
                section=cur_section,
                section_slug=cur_section_slug,
                game=cur_game,
                game_slug=cur_game_slug,
                event_index_in_game=game_event_idx,
                timestamp_sec=ts,
                timestamp_mmss=fmt_mmss(ts),
                event_type=ev_type,
                outcome=outcome,
                linked_to_prev_throw=linked,
                thrower_raw=thrower,
                thrower_canonical=canonical_players_field(thrower),
                target_raw=target,
                target_canonical=canonical_players_field(target),
                defender_raw=defender,
                defender_canonical=canonical_players_field(defender),
                coach_comment=comment,
                raw_clause=clause,
            )
            events.append(ev)
            if ev_type == "Throw":
                last_throw_event = ev

        i += 1

    # Write parsed_all.json & parsed_all.csv
    (BASE_DIR / "parsed_all.json").write_text(
        json.dumps([asdict(e) for e in events], indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    fieldnames = list(asdict(events[0]).keys()) if events else []
    with (BASE_DIR / "parsed_all.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for e in events:
            w.writerow(asdict(e))

    # Group by (section_slug, game_slug) and write per-game CSVs
    by_game: dict[Tuple[str, str], List[ParsedEvent]] = defaultdict(list)
    for e in events:
        by_game[(e.section_slug, e.game_slug)].append(e)

    # Clear any stale game csvs
    for old in GAMES_DIR.glob("*.csv"):
        old.unlink()

    game_summaries = []
    player_stats: dict[str, Counter] = defaultdict(Counter)
    section_counts: dict[str, Counter] = defaultdict(Counter)

    for (sec_slug, game_slug), gevs in by_game.items():
        csv_path = GAMES_DIR / f"{sec_slug}__{game_slug}.csv"
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames)
            w.writeheader()
            for e in gevs:
                w.writerow(asdict(e))

        c = Counter()
        timestamps = []
        for e in gevs:
            c["total_clauses"] += 1
            if e.coach_comment:
                c["coach_comments"] += 1
            if e.timestamp_sec is not None:
                timestamps.append(e.timestamp_mmss)
            if e.event_type == "Throw":
                c["throws"] += 1
                c[f"throw_{e.outcome.lower()}"] += 1
                section_counts[sec_slug]["throws"] += 1
                section_counts[sec_slug][f"throw_{e.outcome.lower()}"] += 1
                for th in [p.strip() for p in e.thrower_canonical.split(";") if p.strip()]:
                    player_stats[th]["throws"] += 1
                    player_stats[th][f"throw_{e.outcome.lower()}"] += 1
                if e.outcome == "Hit":
                    for tg in [p.strip() for p in e.target_canonical.split(";") if p.strip()]:
                        player_stats[tg]["hits_taken"] += 1
                if e.outcome == "Block" and e.defender_canonical and e.defender_canonical.lower() != "they":
                    player_stats[e.defender_canonical]["blocks_made"] += 1
                if e.outcome == "Catch" and e.defender_canonical and e.defender_canonical.lower() != "they":
                    player_stats[e.defender_canonical]["catches_made"] += 1
            elif e.event_type == "Dodge":
                c["dodges"] += 1
                if e.linked_to_prev_throw:
                    c["linked_dodges"] += 1
                if e.defender_canonical:
                    player_stats[e.defender_canonical]["dodges"] += 1
            elif e.event_type == "Block":
                c["standalone_blocks"] += 1
                if e.defender_canonical:
                    player_stats[e.defender_canonical]["blocks_made"] += 1
            elif e.event_type == "Catch":
                c["standalone_catches"] += 1
                if e.defender_canonical:
                    player_stats[e.defender_canonical]["catches_made"] += 1
            elif e.event_type == "HitVictim":
                c["standalone_got_hit"] += 1
                if e.target_canonical:
                    player_stats[e.target_canonical]["hits_taken"] += 1
            elif e.event_type == "LineFault":
                c["line_faults"] += 1
                if e.target_canonical:
                    player_stats[e.target_canonical]["line_faults"] += 1
            elif e.event_type == "Unparsed":
                c["unparsed"] += 1

        game_key = f"{sec_slug}__{game_slug}"
        throws = c["throws"]
        hits = c["throw_hit"]
        game_summaries.append({
            "section": gevs[0].section,
            "section_slug": sec_slug,
            "game": gevs[0].game,
            "game_slug": game_slug,
            "csv_file": str(csv_path.relative_to(BASE_DIR)),
            "header_time_range": game_time_ranges.get(game_key, ""),
            "embedded_timestamps": timestamps,
            "counts": dict(c),
            "hit_rate_pct": round(100.0 * hits / throws, 1) if throws else 0.0,
        })

    total_clauses = len(events)
    parsed_clauses = total_clauses - len(unparsed)
    parse_rate = 100.0 * parsed_clauses / total_clauses if total_clauses else 0.0

    summary = {
        "raw_lines": len(raw_lines),
        "total_clauses": total_clauses,
        "parsed_clauses": parsed_clauses,
        "unparsed_count": len(unparsed),
        "parse_rate_pct": round(parse_rate, 3),
        "unparsed_samples": [{"line_num": ln, "text": txt} for ln, txt in unparsed],
        "sections": {k: dict(v) for k, v in section_counts.items()},
        "games": game_summaries,
        "top_players_by_throws": [
            {"player": name, **dict(st)}
            for name, st in sorted(player_stats.items(), key=lambda kv: (-kv[1]["throws"], kv[0]))
        ],
    }
    (BASE_DIR / "summary_stats.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    # Write CATALOG.md
    md = [
        "# Gus Play-by-Play Transcript Catalog",
        "",
        f"- **Raw transcript:** `gus_play_by_play_raw.txt` ({len(raw_lines)} lines)",
        f"- **Parsed clauses:** {parsed_clauses} / {total_clauses} (**{parse_rate:.2f}%**)",
        f"- **Unparsed clauses:** {len(unparsed)}",
        f"- **Total games parsed:** {len(game_summaries)}",
        "",
        "## Video Sources",
        "",
        "| Section | Status | YouTube URL(s) | Local File(s) |",
        "| :--- | :--- | :--- | :--- |",
    ]
    for sec_title in section_headers:
        meta = SECTION_META.get(sec_title, {"slug": slugify(sec_title), "youtube_urls": [], "local_files": [], "status": "UNKNOWN"})
        urls = ", ".join(meta["youtube_urls"]) if meta["youtube_urls"] else "—"
        files = ", ".join(f"`{Path(p).name}`" for p in meta["local_files"]) if meta["local_files"] else "—"
        md.append(f"| {sec_title} | {meta['status']} | {urls} | {files} |")

    md.extend([
        "",
        "## Parsed Games",
        "",
        "| Section | Game | Throws | Hits | Miss | Blk | Cat | Hit% | Linked Dodges | Line Faults | Comments | Timestamp Anchors | CSV |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- | :--- |",
    ])
    for gs in game_summaries:
        cnt = gs["counts"]
        ts_list = ([gs["header_time_range"]] if gs["header_time_range"] else []) + gs["embedded_timestamps"]
        ts_str = ", ".join(ts_list) if ts_list else "—"
        md.append(
            f"| `{gs['section_slug']}` | {gs['game']} | {cnt.get('throws', 0)} | "
            f"{cnt.get('throw_hit', 0)} | {cnt.get('throw_miss', 0)} | {cnt.get('throw_block', 0)} | "
            f"{cnt.get('throw_catch', 0)} | {gs['hit_rate_pct']:.1f}% | {cnt.get('linked_dodges', 0)} | "
            f"{cnt.get('line_faults', 0)} | {cnt.get('coach_comments', 0)} | {ts_str} | `{gs['csv_file']}` |"
        )

    (BASE_DIR / "CATALOG.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    print(f"Raw lines: {len(raw_lines)}")
    print(f"Total clauses: {total_clauses}, Parsed: {parsed_clauses} ({parse_rate:.2f}%), Unparsed: {len(unparsed)}")
    print(f"Games: {len(game_summaries)}")
    tot_throws = sum(gs["counts"].get("throws", 0) for gs in game_summaries)
    tot_hits = sum(gs["counts"].get("throw_hit", 0) for gs in game_summaries)
    tot_miss = sum(gs["counts"].get("throw_miss", 0) for gs in game_summaries)
    tot_blk = sum(gs["counts"].get("throw_block", 0) for gs in game_summaries)
    tot_cat = sum(gs["counts"].get("throw_catch", 0) for gs in game_summaries)
    print(f"Totals -> Throws={tot_throws}, Hits={tot_hits}, Miss={tot_miss}, Block={tot_blk}, Catch={tot_cat}")
    if unparsed:
        print("\nUnparsed lines:")
        for ln, txt in unparsed[:40]:
            print(f"  L{ln}: {txt}")
    assert parse_rate >= 99.0, f"Parse rate {parse_rate:.2f}% < 99.0%!"


if __name__ == "__main__":
    main()
