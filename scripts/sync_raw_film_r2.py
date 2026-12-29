#!/usr/bin/env python3
"""Prepare (faststart remux or 1080p NVENC transcode) and upload raw Dodgeball Live matches to R2."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import imageio_ffmpeg

REPO_DIR = Path(__file__).resolve().parent.parent
MANIFEST_PATH = REPO_DIR / "scripts" / "raw_film_matches.json"
SRC_DIR = Path(os.environ.get("DODGEBALL_VIDEOS_DIR", str(REPO_DIR / "pipeline" / "videos" / "Dodgeball Live" / "Sweden")))
CACHE_DIR = Path(os.environ.get("DODGEBALL_CACHE_DIR", str(REPO_DIR / "pipeline" / "r2_web_cache")))
R2_BUCKET = os.environ.get("R2_BUCKET", "r2-dodgeball:opendodgeball-stats-videos")


def list_r2_existing() -> dict[str, int]:
    proc = subprocess.run(
        ["rclone", "lsjson", "-R", "--files-only", R2_BUCKET],
        capture_output=True, text=True, check=True,
    )
    items = json.loads(proc.stdout or "[]")
    return {it["Path"]: int(it.get("Size", 0)) for it in items}


def prepare_part(ffmpeg: str, src: Path, dst: Path, transcode1080: bool) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if transcode1080:
        cmd_nvenc = [
            ffmpeg, "-y", "-v", "warning",
            "-i", str(src),
            "-vf", "scale=1920:1080:flags=lanczos",
            "-c:v", "h264_nvenc", "-preset", "p5", "-rc", "vbr", "-cq", "23",
            "-b:v", "3500k", "-maxrate", "4500k", "-bufsize", "9000k",
            "-pix_fmt", "yuv420p",
            "-c:a", "copy",
            "-movflags", "+faststart",
            str(dst),
        ]
        res = subprocess.run(cmd_nvenc, capture_output=True, text=True)
        if res.returncode != 0:
            print(f"    NVENC failed ({res.stderr.strip()[:120]}), falling back to libx264...", flush=True)
            cmd_cpu = [
                ffmpeg, "-y", "-v", "warning",
                "-i", str(src),
                "-vf", "scale=1920:1080:flags=lanczos",
                "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
                "-maxrate", "4500k", "-bufsize", "9000k",
                "-pix_fmt", "yuv420p",
                "-c:a", "copy",
                "-movflags", "+faststart",
                str(dst),
            ]
            subprocess.run(cmd_cpu, check=True)
    else:
        cmd_copy = [
            ffmpeg, "-y", "-v", "warning",
            "-i", str(src),
            "-c", "copy",
            "-movflags", "+faststart",
            str(dst),
        ]
        subprocess.run(cmd_copy, check=True)


def main() -> None:
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    entries = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    existing = list_r2_existing()
    print(f"Existing R2 objects: {len(existing)}", flush=True)

    t0_all = time.time()
    uploaded = 0
    skipped = 0

    for idx, entry in enumerate(entries, 1):
        mid = entry["id"]
        for pt in entry["parts"]:
            vf = pt["videoFile"]
            r2_rel = f"{mid}/{vf}"
            if existing.get(r2_rel, 0) > 1_000_000:
                print(f"[{idx:02d}/{len(entries)}] SKIP {r2_rel} (already on R2: {existing[r2_rel]/1e9:.2f} GB)", flush=True)
                skipped += 1
                continue

            src = SRC_DIR / pt["sourceFile"]
            if not src.exists():
                raise FileNotFoundError(f"Missing source video: {src}")

            dst = CACHE_DIR / mid / vf
            is_tx = bool(pt.get("transcode1080", False))
            mode = "NVENC 1080p H.264" if is_tx else "faststart remux"
            t0 = time.time()
            print(f"[{idx:02d}/{len(entries)}] {r2_rel} ({mode}, src={src.stat().st_size/1e9:.2f} GB)...", flush=True)
            prepare_part(ffmpeg, src, dst, is_tx)
            t1 = time.time()
            out_gb = dst.stat().st_size / 1e9
            print(f"    prepared {out_gb:.2f} GB in {t1 - t0:.1f}s -> uploading to R2...", flush=True)

            subprocess.run(
                [
                    "rclone", "copyto",
                    "--s3-disable-checksum",
                    "--s3-upload-concurrency", "4",
                    str(dst), f"{R2_BUCKET}/{r2_rel}",
                ],
                check=True,
            )
            t2 = time.time()
            print(f"    uploaded in {t2 - t1:.1f}s ({out_gb * 1000 / max(0.1, t2 - t1):.1f} MB/s)", flush=True)
            dst.unlink(missing_ok=True)
            try:
                dst.parent.rmdir()
            except OSError:
                pass
            uploaded += 1

    print(f"\nDone in {(time.time() - t0_all)/60:.1f} min | uploaded={uploaded} skipped={skipped}", flush=True)
    subprocess.run(["rclone", "size", R2_BUCKET], check=True)


if __name__ == "__main__":
    main()
