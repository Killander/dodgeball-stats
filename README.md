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

## Production Deployment (GCP Cloud Run + GCS)

- **Live Unlisted URL:** `https://dodgeball-stats-266941426246.europe-north1.run.app`
- **GCP Project:** `opendodgeball-stats` (`266941426246`, `europe-north1`, linked to `Dodgeball Billing Account`)
- **Overlay Video Bucket:** `gs://opendodgeball-stats-videos` (`770.1 MB` across all 11 sets, `europe-north1`, CORS via [`gcs-cors.json`](gcs-cors.json))
- **Static SPA Container:** Lightweight `nginx:1.27-alpine` image (`48.8 MB`, [`Dockerfile`](Dockerfile) + [`nginx.conf`](nginx.conf)) serving `dist/` with gzip, SPA rewrites, and `X-Robots-Tag: noindex, nofollow` + [`public/robots.txt`](public/robots.txt) while unlisted.

### Redeploying the App

```bash
./scripts/deploy_gcp.sh
```

### Uploading Additional Match Overlay Videos

```bash
gcloud storage cp \
  --cache-control="public, max-age=86400" \
  --content-type="video/mp4" \
  /path/to/set*_verified.mp4 \
  "gs://opendodgeball-stats-videos/<match-id>/"
```

When ready to go public later, remove `X-Robots-Tag: noindex, nofollow` from [`nginx.conf`](nginx.conf), update [`public/robots.txt`](public/robots.txt), and map a custom domain (`stats.swedenopendodgeball.com` or `stats.opendodgeball.com`) to the Cloud Run service.

### Estimated Monthly GCP Cost (Private Unlisted Showcase)

| Component | Usage (1 match, 11 sets) | Estimated Monthly Cost |
| :--- | :--- | :--- |
| **Cloud Run** (`--min-instances=0`, `48.8 MB` image) | Free tier (`2 million` req/mo, `180000` vCPU-s/mo, `0.5 GB` Artifact Registry) | **0 SEK** (€0 / \$0) |
| **GCS Storage** (`0.77 GB` Standard, `europe-north1`) | ~\$0.020/GB-month | **~0.16 SEK** (€0.014 / \$0.015) |
| **GCS Egress** (`europe-north1` -> Sweden/Europe) | ~\$0.12/GB (~`1.30 SEK`/GB, ~`1 SEK` per full 11-set watchthrough) | **~5–26 SEK** (€0.45–€2.20 / \$0.50–\$2.40) |

> **Cost note:** Private team/coaching review stays under **5–30 SEK/month**. If you later open it publicly to high video traffic, moving the MP4 bucket to **Cloudflare R2** (`0 SEK` egress) only requires changing `VIDEO_BASE_URL` in [`scripts/deploy_gcp.sh`](scripts/deploy_gcp.sh) and redeploying.

## Scripts

- `npm run dev` — Local Vite dev server with HTTP 206 local MP4 streaming
- `npm run typecheck` — Strict TypeScript check (`tsc --noEmit`)
- `npm run build` — Production build (`dist/`, ~560 KB)
- `npm run preview` — Preview production build with local MP4 range server
- `npm run export-data` — Re-export canonical JSON from DodgeballVision v2.3 outputs
