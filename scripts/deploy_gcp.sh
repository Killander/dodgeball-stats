#!/usr/bin/env bash
# Rebuild and redeploy OpenDodgeball Stats (nginx SPA) to Cloud Run on GCP.
set -euo pipefail

PROJECT_ID="${GCP_PROJECT:-opendodgeball-stats}"
REGION="${GCP_REGION:-europe-north1}"
SERVICE="${CLOUD_RUN_SERVICE:-dodgeball-stats}"
BUCKET="${VIDEO_BUCKET:-opendodgeball-stats-videos}"
IMAGE="${REGION}-docker.pkg.dev/${PROJECT_ID}/dodgeball-stats/app:latest"
VIDEO_BASE_URL="https://storage.googleapis.com/${BUCKET}"

cd "$(dirname "$0")/.."

echo "Building image with VITE_VIDEO_BASE_URL=${VIDEO_BASE_URL}..."
docker build \
  --build-arg "VITE_VIDEO_BASE_URL=${VIDEO_BASE_URL}" \
  -t "${IMAGE}" \
  .

echo "Pushing ${IMAGE}..."
docker push "${IMAGE}"

echo "Deploying Cloud Run service ${SERVICE} (${PROJECT_ID}, ${REGION})..."
gcloud run deploy "${SERVICE}" \
  --project="${PROJECT_ID}" \
  --region="${REGION}" \
  --image="${IMAGE}" \
  --allow-unauthenticated \
  --port=8080 \
  --cpu=1 \
  --memory=256Mi \
  --min-instances=0 \
  --max-instances=2

URL=$(gcloud run services describe "${SERVICE}" --project="${PROJECT_ID}" --region="${REGION}" --format="value(status.url)")
echo "Live URL: ${URL}"
