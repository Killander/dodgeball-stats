"""Apply a human Review Bundle (.zip or review_responses.json) exported from Video Voice Annotator.

Workflow:
  1. Reads `review_responses.json` (and any `clips/*.webm` audio answers) from the exported ZIP.
  2. Optionally transcribes raw audio clips locally via faster-whisper (reusing video-voice-annotator).
  3. Writes canonical `review_overrides.json` into the match output directory:
       - `set_far_lineups`: verified Half-1 far-side lineups (e.g., Sweden Sets 1, 2, 4 -> F1..F6)
       - `set_near_lineups`: any edited near-side lineups
       - `event_overrides`: deterministic quick-action corrections (target swap, Hit/Block/Miss/Catch)
       - `voice_notes`: transcribed voice answers & notes indexed by item/set/time for surgical review
  4. Writes a human-readable `review_voice_summary.md` of all voice/text notes.
  5. With `--export`, re-runs `dodgeball-stats/scripts/export_from_v2.py` so the website picks up
     full-match (all 11 sets) player stats and Time on Court immediately.

Usage:
  python3 pipeline/apply_review_bundle.py path/to/review_bundle.zip --export
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

V2_DIR = Path(__file__).resolve().parent
REPO_DIR = V2_DIR.parent
VVA_DIR = Path(os.environ.get("VVA_DIR", str(REPO_DIR.parent / "video-voice-annotator")))
STATS_EXPORTER = REPO_DIR / "scripts" / "export_from_v2.py"


def transcribe_bundle_clips(
    zf: zipfile.ZipFile,
    manifest: dict,
    clip_ids_needed: set[str],
    model_name: str = "small",
    language: str = "en",
) -> dict[str, str]:
    """Transcribe referenced audio clips inside a review bundle ZIP using local faster-whisper."""
    if not clip_ids_needed:
        return {}
    clip_map = {c["id"]: c.get("clipFile") for c in manifest.get("clips", []) if c.get("clipFile")}
    targets = {cid: clip_map[cid] for cid in clip_ids_needed if cid in clip_map}
    if not targets:
        return {}

    sys.path.insert(0, str(VVA_DIR))
    from server import load_faster_whisper, transcribe_audio_file  # type: ignore

    model, dev, ctype = load_faster_whisper(model_name, "auto", "auto")
    print(f"Loaded faster-whisper ({model_name} on {dev}/{ctype}) for {len(targets)} review clip(s)...")
    prompt = (
        "Dodgeball match review: Sweden vs England. Swedish players: Gustav Olsson, Ludvig Wiechel, Jonathan Bridger, "
        "Michael Trooper Johansson, William Bostrom, Adnan Khan, Viktor Hammarstrom, Carl Johan Sjoberg, Joel Modin, "
        "Jonas Lundholm, Christoffer Killander, Tim Aberg, Albin Browall. England players: Skinner, Holmes, "
        "O'Regan, Zareh, Adejunmobi, Wiehl, Gillingham. Hit, block, catch, miss, disarm, out."
    )

    out: dict[str, str] = {}
    with tempfile.TemporaryDirectory(prefix="db_review_clips_") as tmp:
        tmp_dir = Path(tmp)
        for cid, arc_name in targets.items():
            raw = zf.read(arc_name)
            p = tmp_dir / Path(arc_name).name
            p.write_bytes(raw)
            text, _lang = transcribe_audio_file(model, p, language=language, prompt=prompt, beam_size=3)
            out[cid] = text
            print(f"  [{cid}] -> {text!r}")
    return out


def build_overrides_from_responses(
    resp: dict,
    transcripts: dict[str, str],
) -> tuple[dict, list[str]]:
    set_far_lineups: dict[str, list[dict]] = {}
    set_near_lineups: dict[str, list[dict]] = {}
    event_overrides: dict[str, dict] = {}
    voice_notes: list[dict] = []
    md_lines = [
        f"# Review Bundle Summary — {resp.get('matchTitle') or resp.get('matchId')}",
        "",
        f"- Exported: `{resp.get('exportedAt', '')}`",
        f"- Resolved: `{resp.get('counts', {}).get('done', 0)}/{resp.get('counts', {}).get('total', 0)}`",
        "",
    ]

    # 1) Apply verified lineups
    for sn_str, entry in sorted(resp.get("lineups", {}).items(), key=lambda kv: int(kv[0])):
        slots = [
            {
                "slot": s["slot"],
                "name": s.get("name", "").strip(),
                "jersey": str(s.get("jersey", "")).strip(),
            }
            for s in entry.get("slots", [])
            if s.get("name", "").strip()
        ]
        if not slots:
            continue
        if entry.get("side") == "far":
            set_far_lineups[sn_str] = slots
        elif entry.get("side") == "near" and entry.get("resolved"):
            set_near_lineups[sn_str] = slots

        # Collect any voice/text note on lineup
        note_parts = []
        if entry.get("note"):
            note_parts.append(entry["note"].strip())
        for cid in entry.get("clipIds", []):
            tr = transcripts.get(cid, "").strip()
            if tr:
                note_parts.append(f"[voice:{cid}] {tr}")
        for c in entry.get("nearbyClips", []):
            cid = c["id"]
            tr = transcripts.get(cid) or c.get("rawTranscript", "")
            if tr and not tr.startswith("[Audio clip"):
                note_parts.append(f"[voice:{c.get('timeSec', 0):.1f}s] {tr.strip()}")
        if note_parts:
            voice_notes.append({"itemId": entry.get("itemId"), "setNum": entry.get("setNum"), "notes": note_parts})

    # 2) Apply deterministic flag actions & collect voice answers
    md_lines.append("## Flagged Moments & Voice Notes")
    md_lines.append("")
    for fl in resp.get("flags", []):
        ev_id = fl.get("eventId")
        action = (fl.get("action") or "").strip()
        note = (fl.get("note") or "").strip()
        clip_texts = []
        seen_cids = set()
        for c in list(fl.get("nearbyClips", [])) + list(fl.get("clips", [])):
            cid = c["id"]
            if cid in seen_cids:
                continue
            seen_cids.add(cid)
            tr = transcripts.get(cid) or c.get("rawTranscript", "")
            if tr and not tr.startswith("[Audio clip"):
                clip_texts.append(f"@{c.get('timeSec', 0):.1f}s: {tr.strip()}")

        if ev_id and action:
            ov: dict = {}
            if action.startswith("set_target:"):
                ov["target"] = action.split(":", 1)[1].strip()
            elif action.startswith("set_thrower:"):
                ov["thrower"] = action.split(":", 1)[1].strip()
            elif action == "change_block":
                ov["result"] = "Block"
                ov["isBlock"] = True
            elif action == "change_hit":
                ov["result"] = "Hit"
                ov["isBlock"] = False
            elif action == "change_miss":
                ov["result"] = "Miss"
                ov["isBlock"] = False
            elif action == "change_catch":
                ov["result"] = "Catch"

            if ov:
                ov["notes"] = f"human_review({action})" + (f": {note}" if note else "")
                event_overrides[ev_id] = ov

        if note or clip_texts or (fl.get("type") == "unmatched_hit" and action != "false_alarm"):
            rec = {
                "id": fl["id"],
                "type": fl["type"],
                "setNum": fl["setNum"],
                "timeSec": fl["timeSec"],
                "eventId": ev_id,
                "action": action,
                "note": note,
                "voiceTranscripts": clip_texts,
                "aiGuess": fl.get("aiGuess", {}),
            }
            voice_notes.append(rec)
            md_lines.append(
                f"- **Set {int(fl['setNum']):02d} ({fl['timeSec']:.1f}s)** `{fl['type']}` "
                f"(`{ev_id or 'unmatched'}`) — action=`{action or 'none'}`"
                + (f" | note: *{note}*" if note else "")
                + (f" | voice: `{' / '.join(clip_texts)}`" if clip_texts else "")
            )

    overrides = {
        "matchId": resp.get("matchId", "wc2026-swe-eng"),
        "appliedFromExportedAt": resp.get("exportedAt", ""),
        "set_far_lineups": set_far_lineups,
        "set_near_lineups": set_near_lineups,
        "event_overrides": event_overrides,
        "added_events_by_set": {},
        "voice_notes": voice_notes,
    }
    return overrides, md_lines


def main() -> None:
    ap = argparse.ArgumentParser(description="Apply a Video Voice Annotator Review Bundle to DodgeballVision outputs.")
    ap.add_argument("bundle", help="Path to *_review_bundle.zip or review_responses.json")
    ap.add_argument(
        "--out-dir",
        default=str(V2_DIR / "outputs" / "bangkok_swe_eng"),
        help="Match output directory where review_overrides.json is written",
    )
    ap.add_argument("--no-whisper", action="store_true", help="Skip Whisper transcription of .webm voice clips")
    ap.add_argument("--model", default="small", help="faster-whisper model for voice notes")
    ap.add_argument("--language", default="en", help="Whisper language (en, sv, or auto)")
    ap.add_argument("--export", action="store_true", help="Re-run dodgeball-stats export_from_v2.py after applying")
    args = ap.parse_args()

    bundle_path = Path(args.bundle).resolve()
    out_dir = Path(args.out_dir).resolve()
    transcripts: dict[str, str] = {}

    if bundle_path.suffix.lower() == ".zip":
        with zipfile.ZipFile(bundle_path, "r") as zf:
            if "review_responses.json" not in zf.namelist():
                raise SystemExit(f"No review_responses.json inside {bundle_path}")
            resp = json.loads(zf.read("review_responses.json").decode("utf-8"))
            manifest = (
                json.loads(zf.read("manifest.json").decode("utf-8"))
                if "manifest.json" in zf.namelist()
                else {}
            )
            if not args.no_whisper:
                needed: set[str] = set()
                for entry in resp.get("lineups", {}).values():
                    needed.update(entry.get("clipIds", []))
                    for c in entry.get("nearbyClips", []):
                        needed.add(c["id"])
                for fl in resp.get("flags", []):
                    for c in list(fl.get("nearbyClips", [])) + list(fl.get("clips", [])):
                        raw_t = c.get("rawTranscript", "")
                        if not raw_t or raw_t.startswith("[Audio clip"):
                            needed.add(c["id"])
                transcripts = transcribe_bundle_clips(
                    zf, manifest, needed, model_name=args.model, language=args.language
                )
    else:
        resp = json.loads(bundle_path.read_text(encoding="utf-8"))

    overrides, md_lines = build_overrides_from_responses(resp, transcripts)
    out_dir.mkdir(parents=True, exist_ok=True)
    ov_path = out_dir / "review_overrides.json"
    md_path = out_dir / "review_voice_summary.md"
    ov_path.write_text(json.dumps(overrides, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    print(
        f"Wrote {ov_path}: {len(overrides['set_far_lineups'])} far lineups, "
        f"{len(overrides['event_overrides'])} event overrides, "
        f"{len(overrides['voice_notes'])} voice/text notes."
    )
    print(f"Summary written to {md_path}")

    if args.export:
        print(f"Re-running {STATS_EXPORTER}...")
        subprocess.run([sys.executable, str(STATS_EXPORTER)], check=True)


if __name__ == "__main__":
    main()
