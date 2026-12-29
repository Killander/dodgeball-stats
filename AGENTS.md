# AGENTS.md — OpenDodgeball Stats & DodgeballVision

Instructions for AI coding agents working in this repository.

## 1. Collaborator Safety & Communication

This repository is shared with dodgeball teammates (including Gustav and Adnan) who may not have software engineering backgrounds, in addition to Chris (the maintainer).

- **Use plain, concrete language** (English or Swedish matching the user). Avoid unexplained jargon.
- **Explain consequences before running external or destructive actions** and wait for explicit confirmation before:
  - Deploying to Cloud Run (`scripts/deploy_gcp_v2.sh`) or modifying GCP resources.
  - Uploading, modifying, or deleting objects in Cloudflare R2 (`rclone`) or GCS (`gcloud storage`).
  - Running `git push` (especially to `main`), deleting branches, or deleting match output directories.
- **Work safely:** Make edits on a branch when doing non-trivial changes, and run local verification before claiming work is done.
- **Be honest about uncertainty:** Flag when CV accuracy, player IDs, or set boundaries need human visual review rather than guessing.

## 2. Repository Map

- `src/pages/` — Top-level pages: `StatsPage.tsx` (Overview / Players / Matches / Methodology tabs), `FilmRoomPage.tsx`, `AnnotatePage.tsx`.
- `src/components/` — Reusable UI (`CourtShotMap.tsx`, `TopNav.tsx`, `VideoPlayer.tsx`, `ReviewQueuePanel.tsx`, etc.).
- `src/lib/` — Data loaders (`data.ts`), stat aggregation (`stats.ts`), and browser audio recording/export helpers.
- `server/index.mjs` — Express 5 server serving `dist/` and `POST /api/submissions` (uploads voice clips & JSON to GCS `FEEDBACK_BUCKET`).
- `public/data/` — Generated static JSON (`catalog.json`, `matches/*.json`, `queues/*.json`). Regenerate via `scripts/export_from_v2.py` rather than hand-editing.
- `scripts/` — `export_from_v2.py` (pipeline → web JSON), `pull_submissions.py` (GCS → local inbox), `sync_raw_film_r2.py` (local MP4s → R2), `raw_film_matches.json` (film-only catalog), `deploy_gcp_v2.sh`.
- `pipeline/` — DodgeballVision v2.4 Python CV stack:
  - `run_wc2026_match.py` — Multi-match orchestrator (Stages 1–4).
  - `player_tracker.py`, `jersey_ocr.py`, `vlm_jersey_fallback.py` — Stage 1 player tracking & Sweden jersey ID.
  - `ball_tracker.py` — Stage 2 YOLO11s + motion ball tracking.
  - `event_analyzer.py` — Stage 3 throw extraction & WDBF Viterbi hit/catch/block classifier.
  - `render_debug_video.py` — Stage 4 1080p overlay MP4 renderer.
  - `export_canonical_dataset.py` — Exports 6-table SQLite/CSV dataset (schema in `pipeline/outputs/canonical/SCHEMA.md`).
  - `paths.py` — Env-var path resolution (`DODGEBALL_PIPELINE_DIR`, `DODGEBALL_OUTPUTS_DIR`, `DODGEBALL_VIDEOS_DIR`, `DODGEBALL_MODELS_DIR`, `DODGEBALL_FEEDBACK_DIR`).
  - `models.json` & `download_models.py` — R2 model registry & SHA256 downloader.
  - `configs/` — Court calibrations, set timestamps, `wc2026_sweden_rosters.json`, and match manifests (`wc2026_tier_a_foam_manifest.json`, `wc2026_tier_a_cloth_manifest.json`).
- `killswitch/` — GCP `500 SEK` billing killswitch Cloud Function.

## 3. Hard Guardrails

- **Never commit large binaries or secrets:** `.mp4`, `.webm`, `.pt`, `.sqlite`, `.env`, API tokens, or service-account JSON keys stay out of Git (`.gitignore` enforces this; double-check `git status` before every commit).
- **Keep Docker images lean:** `.dockerignore` excludes `pipeline/` and `killswitch/`. Keep them excluded so Cloud Run builds only contain the web app (`src/`, `server/`, `public/`).
- **Never hardcode personal filesystem paths** (e.g., `/home/<user>/...`). Use `pipeline/paths.py` or environment variables.
- **Cloudflare R2 HTTP header quirk:** Cloudflare rejects Python's default `urllib` user-agent with `HTTP 403`. Always pass a custom `User-Agent` header (e.g., `opendodgeball-stats/2.4`) when fetching from `*.r2.dev` in Python.
- **GCP CLI safety:** Always pass `--project=opendodgeball-stats --quiet` when invoking `gcloud`.
- **FFmpeg in Python:** Use `imageio_ffmpeg.get_ffmpeg_exe()` instead of assuming `ffmpeg` is on `$PATH`.

## 4. Verification Commands

- **Web app (run after any `src/` or `server/` edit):**
  ```bash
  npm run typecheck && npm run build
  ```
- **Verify R2 model weights availability:**
  ```bash
  python3 pipeline/download_models.py --check
  ```
- **Re-export web JSON from pipeline outputs:**
  ```bash
  python3 scripts/export_from_v2.py
  # Or with external outputs:
  DODGEBALL_PIPELINE_DIR=/path/to/pipeline python3 scripts/export_from_v2.py
  ```
