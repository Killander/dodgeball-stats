# OpenDodgeball Stats & DodgeballVision (`dodgeball-stats`)

Interactive dodgeball film room, match statistics dashboard, voice/review annotation workspace, and the **DodgeballVision v2.4** computer-vision pipeline for **Team Sweden — WDBF World Championship 2026 (Bangkok)**.

Live deployment: https://dodgeball-stats-266941426246.europe-north1.run.app/

---

> ### Important Note for Collaborators & AI Assistants
>
> **This repository is primarily managed and modified by AI agents on behalf of teammates who may not have a software development background.** While Chris (the repository maintainer) is a developer, teammates such as Gustav and Adnan have less programming experience and may interact with this codebase through an AI assistant.
>
> **If you are an AI agent reading this repository:**
> - **Communicate in plain language** (English or Swedish) and avoid assuming deep developer knowledge. Explain *what* a change does and *why* before running commands.
> - **Ask for explicit confirmation before risky or external actions:** deploying to Google Cloud Run, uploading/deleting files in Cloudflare R2 or Google Cloud Storage, changing GCP billing/infrastructure, force-pushing Git branches, or deleting match data.
> - **Verify changes locally first** (`npm run typecheck && npm run build` for web changes; dry-runs or single-set runs for pipeline changes) and prefer working on a feature branch before touching `main`.
> - **Never commit secrets, credentials, or large binary files** (`.mp4`, `.pt`, `.sqlite`, `.webm`, `.env`, API tokens).
> - Read [`AGENTS.md`](AGENTS.md) for full repository rules, file locations, and safe workflows.

---

## What Is in This Monorepo

| Path | Purpose |
| :--- | :--- |
| `src/` | React 18 + TypeScript + Tailwind + Vite web app (**Stats**, **Film Room**, **Annotate**) |
| `server/` | Express 5 backend serving the built SPA + `POST /api/submissions` (writes feedback & audio clips to GCS) |
| `public/data/` | Static exported JSON powering the website (`catalog.json`, `matches/*.json`, `queues/*.json` — 30 WC 2026 Sweden matches: 6 AI-tracked + 24 raw film-only) |
| `pipeline/` | **DodgeballVision v2.4** Python CV pipeline (YOLO11 pose + ReID, custom YOLO11s ball trackers, WDBF Viterbi hit/catch analyzer, RapidOCR + Ollama VLM jersey ID, canonical SQLite/CSV export) |
| `pipeline/configs/` | Court homography calibrations, verified set timestamps, Sweden WC 2026 rosters, and Foam/Cloth match manifests |
| `pipeline/models.json` | Manifest + SHA256 hashes for custom YOLO11s ball detector weights hosted on Cloudflare R2 |
| `scripts/` | Data export (`export_from_v2.py`), feedback pull (`pull_submissions.py`), R2 raw film sync (`sync_raw_film_r2.py`), and Cloud Run deploy (`deploy_gcp_v2.sh`) |
| `killswitch/` | GCP Cloud Function auto-stop guardrail triggered if billing exceeds `500 SEK` |

---

## 1. Web App Quick Start (No GPU Needed)

Requires **Node.js 20+**.

```bash
npm install
npm run dev
# Opens http://localhost:5173
```

Verify types and production build before committing:

```bash
npm run typecheck && npm run build
```

- **Local overlay video playback:** During `npm run dev` / `npm run preview`, `vite.config.ts` serves `/videos/<matchId>/setXX_verified.mp4` with HTTP `206` byte-range support from `pipeline/outputs/` (override with `DODGEBALL_OUTPUTS_DIR=/path/to/outputs`).
- **Cloud video streaming:** Production builds stream all overlay clips and raw match videos directly from Cloudflare R2 (`VITE_VIDEO_BASE_URL`, zero egress fees).

---

## 2. DodgeballVision CV Pipeline Quick Start (Local GPU)

Requires **Python 3.11+**, an **NVIDIA GPU** (tested on RTX 3080 10 GB VRAM, CUDA 12.x), and optionally **Ollama** for VLM jersey fallback.

### Install Dependencies

```bash
python3 -m venv .venv
source .venv/bin/activate

# 1) Install CUDA-enabled PyTorch (check https://pytorch.org for your CUDA version)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124

# 2) Install pipeline packages
pip install -r pipeline/requirements.txt
```

### Download Custom YOLO11s Ball Detector Weights

Model weights (`~58 MB` total across 3 models) are hosted on Cloudflare R2 rather than committed to Git:

```bash
python3 pipeline/download_models.py
```

This downloads and SHA256-verifies:
- `dodgeball_yolo11s_1280_v2_multigym` — Green WDBF foam balls (Bangkok Ct 2 + Swedish gyms)
- `dodgeball_yolo11s_1280_bangkok_blue_foam_v2` — Blue WDBF foam balls (Bangkok Ct 1 / Ct 3 / Ct 4)
- `dodgeball_yolo11s_1280_bangkok_cloth_pink_v2` — Pink WDBF cloth balls (Bangkok Ct 1)

Base COCO/Pose weights (`yolo11m-pose.pt`, `yolo11l.pt`) are downloaded automatically by Ultralytics on first run.

### Optional: Local VLM Fallback for Hard Jerseys

```bash
ollama pull qwen3-vl:8b-instruct
```

### Run a Match End-to-End

Place raw match MP4s in `pipeline/videos/` (or set `DODGEBALL_VIDEOS_DIR=/path/to/videos`), then run:

```bash
# Run all stages + render 1080p overlay clips for a manifest match
python3 pipeline/run_wc2026_match.py \
  --manifest pipeline/configs/wc2026_tier_a_foam_manifest.json \
  --match wc2026-foam-mixed-tpe \
  --jersey-ocr --skip-existing --render

# Optional VLM pass for any unresolved Sweden near-court jerseys
python3 pipeline/vlm_jersey_fallback.py \
  --manifest pipeline/configs/wc2026_tier_a_foam_manifest.json \
  --match wc2026-foam-mixed-tpe

# Export canonical SQLite + CSV dataset (see pipeline/outputs/canonical/SCHEMA.md)
python3 pipeline/export_canonical_dataset.py

# Export static JSON for the website (public/data/)
python3 scripts/export_from_v2.py
```

### Portable Path Environment Variables

All pipeline configs use relative paths. Override any directory via environment variables without editing config files:

| Variable | Default | Purpose |
| :--- | :--- | :--- |
| `DODGEBALL_PIPELINE_DIR` | `pipeline/` | Base directory for outputs/models (useful when outputs live outside the repo) |
| `DODGEBALL_OUTPUTS_DIR` | `<pipeline>/outputs` | Root folder for per-match JSONs, rendered MP4s, and canonical SQLite |
| `DODGEBALL_VIDEOS_DIR` | `<pipeline>/videos` | Root folder for raw tournament MP4 recordings |
| `DODGEBALL_MODELS_DIR` | `<pipeline>` | Root folder containing `runs/<model>/weights/best.pt` |
| `DODGEBALL_FEEDBACK_DIR` | `<pipeline>/feedback_inbox` | Local destination for `scripts/pull_submissions.py` |

---

## 3. Team Feedback & Hosting Architecture

- **Frontend + API:** Google Cloud Run (`europe-north1`, project `opendodgeball-stats`, scales to `0` when idle). Docker builds exclude `pipeline/` and `killswitch/` via `.dockerignore`.
- **Video Hosting:** Cloudflare R2 (`opendodgeball-stats-videos`, WEUR, `0 SEK` egress).
- **Feedback Storage:** Google Cloud Storage (`gs://opendodgeball-stats-feedback/submissions/`). Pull locally with `python3 scripts/pull_submissions.py`.
- **Cost Guardrail:** Billing alerts at `50 SEK` and `100 SEK`, plus an automated killswitch (`killswitch/`) that stops the Cloud Run service if monthly spend exceeds `500 SEK`.
- **Deploy (maintainer only, requires GCP auth):** `./scripts/deploy_gcp_v2.sh`
