#!/usr/bin/env python3
"""Pull team feedback JSON + voice clips from GCS into DodgeballVision's local inbox.

Usage:
  python3 scripts/pull_submissions.py
  python3 scripts/pull_submissions.py --dest /custom/inbox
"""
from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

DEFAULT_BUCKET = "gs://opendodgeball-stats-feedback/submissions/"
DEFAULT_DEST = Path("/home/ckillander/Projects/Dodgeball/DodgeballVision/v2/feedback_inbox")
DEFAULT_PROJECT = "opendodgeball-stats"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bucket", default=DEFAULT_BUCKET)
    ap.add_argument("--dest", default=str(DEFAULT_DEST))
    ap.add_argument("--project", default=DEFAULT_PROJECT)
    args = ap.parse_args()

    dest = Path(args.dest)
    dest.mkdir(parents=True, exist_ok=True)
    cmd = ["gcloud", "storage", "rsync", "-r", f"--project={args.project}", args.bucket, str(dest)]
    print("Running:", " ".join(cmd))
    subprocess.run(cmd, check=True)

    subs = sorted(dest.rglob("submission.json"))
    print(f"\nPulled {len(subs)} total submission(s) into {dest}:")
    for sp in subs:
        try:
            d = json.loads(sp.read_text(encoding="utf-8"))
        except Exception:
            continue
        clips = len(d.get("clipFiles", []))
        lineups = len(d.get("lineupSelections", {}) or {})
        resps = len(d.get("queueResponses", {}) or {})
        note = str(d.get("note", "") or (d.get("eventFeedback") or {}).get("note", "")).strip().replace("\n", " ")[:60]
        print(
            f"  {d.get('savedAt', '')[:19]} | {d.get('matchId', '?'):22s} | "
            f"{d.get('authorName', '?'):14s} | {d.get('source', '?'):10s} | "
            f"clips={clips:2d} lineups={lineups:2d} flags={resps:2d} | {note}"
        )


if __name__ == "__main__":
    main()
