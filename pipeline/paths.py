"""Portable path resolution for the DodgeballVision pipeline inside the monorepo.

All manifest configs store relative paths (`configs/...`, `runs/...`, `outputs/...`,
`videos/...`). Environment variables allow overriding locations without editing files:

  DODGEBALL_PIPELINE_DIR  Base directory for configs/runs/outputs (default: `pipeline/`)
  DODGEBALL_OUTPUTS_DIR   Root directory for per-match outputs (default: `<pipeline>/outputs`)
  DODGEBALL_VIDEOS_DIR    Root directory for raw match MP4s (default: `<pipeline>/videos`)
  DODGEBALL_MODELS_DIR    Root directory for YOLO weights/runs (default: `<pipeline>`)
  DODGEBALL_FEEDBACK_DIR  Local GCS feedback inbox (default: `<pipeline>/feedback_inbox`)
"""
from __future__ import annotations

import os
from pathlib import Path

PIPELINE_DIR = Path(__file__).resolve().parent
REPO_DIR = PIPELINE_DIR.parent


def get_pipeline_dir() -> Path:
    env = os.environ.get("DODGEBALL_PIPELINE_DIR", "").strip()
    return Path(env).expanduser().resolve() if env else PIPELINE_DIR


def get_outputs_dir(base_dir: Path | None = None) -> Path:
    env = os.environ.get("DODGEBALL_OUTPUTS_DIR", "").strip()
    if env:
        return Path(env).expanduser().resolve()
    return (base_dir or get_pipeline_dir()) / "outputs"


def get_videos_dir(base_dir: Path | None = None) -> Path:
    env = os.environ.get("DODGEBALL_VIDEOS_DIR", "").strip()
    if env:
        return Path(env).expanduser().resolve()
    return (base_dir or get_pipeline_dir()) / "videos"


def get_models_dir(base_dir: Path | None = None) -> Path:
    env = os.environ.get("DODGEBALL_MODELS_DIR", "").strip()
    if env:
        return Path(env).expanduser().resolve()
    return base_dir or get_pipeline_dir()


def get_feedback_dir(base_dir: Path | None = None) -> Path:
    env = os.environ.get("DODGEBALL_FEEDBACK_DIR", "").strip()
    if env:
        return Path(env).expanduser().resolve()
    return (base_dir or get_pipeline_dir()) / "feedback_inbox"


def resolve_path(raw: str | Path, kind: str = "pipeline", base_dir: Path | None = None) -> Path:
    """Resolve a relative manifest path cleanly using env-var roots."""
    p = Path(raw)
    if p.is_absolute():
        return p
    root = base_dir or get_pipeline_dir()
    parts = p.parts

    if kind == "video":
        vroot = get_videos_dir(root)
        # Strip leading `videos/` prefix when DODGEBALL_VIDEOS_DIR points directly to the video library
        if parts and parts[0] == "videos":
            cand = vroot.joinpath(*parts[1:])
            if cand.exists() or os.environ.get("DODGEBALL_VIDEOS_DIR"):
                return cand
        return vroot / p

    if kind == "outputs":
        oroot = get_outputs_dir(root)
        if parts and parts[0] == "outputs":
            return oroot.joinpath(*parts[1:])
        return oroot / p

    if kind == "model":
        return get_models_dir(root) / p

    # Configs always live inside the repo's pipeline/configs even if outputs are pointed elsewhere
    if kind == "config":
        cand = root / p
        if cand.exists():
            return cand
        return PIPELINE_DIR / p

    return root / p


def resolve_manifest_entry(entry: dict, base_dir: Path | None = None) -> dict:
    """Return a copy of a manifest entry with all path fields resolved to absolute strings."""
    out = dict(entry)
    for key, kind in (
        ("video_path", "video"),
        ("court_json", "config"),
        ("sets_json", "config"),
        ("rosters_json", "config"),
        ("ball_model", "model"),
        ("outputs_dir", "outputs"),
    ):
        if out.get(key):
            out[key] = str(resolve_path(out[key], kind=kind, base_dir=base_dir))
    return out
