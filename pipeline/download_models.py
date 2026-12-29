#!/usr/bin/env python3
"""Download custom-trained DodgeballVision YOLO11 ball detector weights from Cloudflare R2.

Weights are hosted on R2 (not committed to Git) so retraining never bloats repo history.
Verifies SHA256 checksums against pipeline/models.json and places each weight at its
expected path under pipeline/runs/<run_name>/weights/best.pt.

Usage:
  python pipeline/download_models.py
  python pipeline/download_models.py --check
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import urllib.request
from pathlib import Path

PIPELINE_DIR = Path(__file__).resolve().parent
MANIFEST_PATH = PIPELINE_DIR / "models.json"
USER_AGENT = "opendodgeball-stats/2.4"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def download_file(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".pt.part")
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req) as resp, tmp.open("wb") as out:
        while True:
            buf = resp.read(1024 * 1024)
            if not buf:
                break
            out.write(buf)
    tmp.replace(dest)


def main() -> None:
    ap = argparse.ArgumentParser(description="Download DodgeballVision custom YOLO weights.")
    ap.add_argument("--check", action="store_true", help="Only verify remote URLs / local hashes without downloading.")
    ap.add_argument("--dest-root", default=str(PIPELINE_DIR), help="Root directory for runs/<run>/weights/best.pt.")
    args = ap.parse_args()

    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    root = Path(args.dest_root)
    ok_all = True

    for m in manifest.get("models", []):
        dst = root / m["local_rel_path"]
        expected_sha = m["sha256"]
        if args.check:
            req = urllib.request.Request(m["url"], method="HEAD", headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req) as resp:
                remote_ok = resp.status == 200 and int(resp.headers.get("Content-Length", "0")) == m["size_bytes"]
            local_ok = dst.exists() and sha256_file(dst) == expected_sha
            print(f"  {m['id']:24s} | remote={'OK' if remote_ok else 'FAIL'} | local={'OK' if local_ok else 'missing'}")
            ok_all = ok_all and remote_ok
            continue

        if dst.exists() and sha256_file(dst) == expected_sha:
            print(f"  SKIP {m['id']} (already present and SHA256 verified: {dst})")
            continue

        print(f"  Downloading {m['id']} ({m['size_bytes']/1e6:.1f} MB) -> {dst} ...")
        download_file(m["url"], dst)
        got = sha256_file(dst)
        if got != expected_sha:
            dst.unlink(missing_ok=True)
            raise RuntimeError(f"SHA256 mismatch for {m['id']}: got {got}, expected {expected_sha}")
        print(f"  OK   {m['id']} (SHA256 verified)")

    if not ok_all:
        sys.exit(1)


if __name__ == "__main__":
    main()
