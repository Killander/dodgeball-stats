# OpenDodgeball Stats — WC 2026 Analytics Showcase

Static web application showcasing **DodgeballVision v2.3** computer-vision analytics for the **2026 WDBF World Championship (Bangkok)**.

- **Overview (`/`):** Tournament summary, indexed match cards with ground-truth validation scores, and top near-court tracked players.
- **Film Room (`/film`):** Pre-rendered v2.3 overlay MP4s (`-movflags +faststart`) synced to a clickable play-by-play feed, live 6v6 headcount momentum chart, `-2s / +2s` scrub & speed controls, **Play Filtered Reel** auto-stepper, and a direct link to Google Drive for the original un-annotated video.
- **Statistics (`/stats`):** Cascading filters (Match, Half, Set, Team, Outcome, Player Search), team comparison cards, accessible sortable Player Leaderboard & Per-Set Breakdown tables, and an interactive **2D Court Shot Map** (`18 m x 9 m`) where clicking any shot opens that play in the Film Room.
- **Player Profiles (`/players` & `/players/:playerId`):** Cross-match career totals, per-match breakdown, per-set splits, personal 2D Shot Map, and clickable Thrown / Targeted video play logs. Designed so adding future matches automatically aggregates career + per-game stats with zero backend.

## Local Development

```bash
npm install
npm run dev
```

Open [http://localhost:5173](http://localhost:5173).

During `npm run dev` and `npm run preview`, `localVideoRangePlugin` in [`vite.config.ts`](vite.config.ts) serves `/videos/wc2026-swe-eng/setXX_verified.mp4` with HTTP `206 Partial Content` byte-range support directly from `/home/ckillander/Projects/Dodgeball/DodgeballVision/v2/outputs/bangkok_swe_eng/` (override with `LOCAL_WC2026_VIDEOS=/path/to/dir`). Overlay MP4s are **never** bundled into `dist/` or committed to Git.

## Regenerating Data / Adding Future Matches

1. Run DodgeballVision v2.3 on a match (analysis + `--render-sets`).
2. Add the new match entry to [`scripts/export_from_v2.py`](scripts/export_from_v2.py) using canonical player IDs (`<team3>-<jersey>-<slug>`).
3. Re-export static JSON into `public/data/`:
   ```bash
   npm run export-data
   ```
4. To swap the Google Drive search fallback for a direct Drive file share link, update `originalVideoUrl` in [`scripts/export_from_v2.py`](scripts/export_from_v2.py) and re-run `npm run export-data`.

Every player appearing across multiple matches in `public/data/catalog.json` and `public/data/matches/*.json` automatically rolls up into overall career totals and per-match splits on `/players/:playerId`.

## Deploying Privately on GCP

Recommended split keeps static hosting free and video streaming cheap with instant byte-range seeking:

1. **Overlay MP4s (`770.1 MB` across all 11 sets) -> Google Cloud Storage (GCS) bucket**
2. **Static Web App (`dist/`, `< 1 MB`) -> Firebase Hosting** (already configured in [`firebase.json`](firebase.json))

### Step 1: Upload Overlay MP4s to GCS

```bash
# Example using your existing GCP project (or create a dedicated project)
export GCP_PROJECT="sweden-dodgeball-wc2026"
export VIDEO_BUCKET="opendodgeball-stats-videos"

# Create bucket (europe-north1 for low latency in Sweden; or us-central1 for Always Free 100 GB/mo egress)
gcloud storage buckets create "gs://${VIDEO_BUCKET}" \
  --project="${GCP_PROJECT}" \
  --location=europe-north1 \
  --uniform-bucket-level-access

# Allow browser byte-range GET/HEAD requests
gcloud storage buckets update "gs://${VIDEO_BUCKET}" --cors-file=gcs-cors.json

# Allow unlisted direct object reads (keep bucket name unlisted while private)
gcloud storage buckets add-iam-policy-binding "gs://${VIDEO_BUCKET}" \
  --member=allUsers \
  --role=roles/storage.objectViewer

# Upload all 11 faststart overlay clips
gcloud storage cp \
  /home/ckillander/Projects/Dodgeball/DodgeballVision/v2/outputs/bangkok_swe_eng/set*_verified.mp4 \
  "gs://${VIDEO_BUCKET}/wc2026-swe-eng/"
```

### Step 2: Build & Deploy Static App to Firebase Hosting

```bash
VITE_VIDEO_BASE_URL="https://storage.googleapis.com/${VIDEO_BUCKET}" npm run build
npx firebase-tools deploy --only hosting
```

When ready to go public later, attach a custom domain (`stats.swedenopendodgeball.com` or `stats.opendodgeball.com`) in Firebase Hosting with zero code changes.

### Estimated Monthly GCP Cost (Private Showcase)

| Component | Usage (1 match, 11 sets) | Estimated Monthly Cost |
| :--- | :--- | :--- |
| **Firebase Hosting** (`dist/` `~560 KB`) | Spark free tier (`10 GB` storage, `360 MB/day` transfer) | **0 SEK** (€0 / \$0) |
| **GCS Storage** (`0.77 GB` Standard, `europe-north1`) | ~\$0.020/GB-month | **~0.16 SEK** (€0.014 / \$0.015) |
| **GCS Egress** (`europe-north1` -> internet) | ~\$0.12/GB (~1.30 SEK/GB). Viewing 20 GB/month (~30 full match replays): | **~26 SEK** (€2.20 / \$2.40) |
| **Alternative (`us-central1` Always Free)** | Up to `5 GB` storage + `100 GB/mo` North America/global free tier (subject to GCP free-tier eligibility) | **~0 SEK** (€0 / \$0) |

> **Cost note:** Keeping the site private/unlisted for team and coaching review will typically stay under **5–30 SEK/month** even in `europe-north1`. If you later open it publicly to high traffic, moving the MP4 bucket behind **Cloudflare R2** (`0 SEK` egress) only requires changing `VITE_VIDEO_BASE_URL` and rebuilding.

## Scripts

- `npm run dev` — Local Vite dev server with HTTP 206 local MP4 streaming
- `npm run typecheck` — Strict TypeScript check (`tsc --noEmit`)
- `npm run build` — Production build (`dist/`, ~560 KB)
- `npm run preview` — Preview production build with local MP4 range server
- `npm run export-data` — Re-export canonical JSON from DodgeballVision v2.3 outputs
