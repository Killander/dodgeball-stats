#!/usr/bin/env bash
# Rebuild and deploy OpenDodgeball Stats v2 (Node SPA + GCS feedback API) to Cloud Run.
# Leaves v1 Cloud Run service `dodgeball-stats` completely untouched.
set -euo pipefail

PROJECT_ID="${GCP_PROJECT:-opendodgeball-stats}"
REGION="${GCP_REGION:-europe-north1}"
SERVICE="${CLOUD_RUN_SERVICE:-dodgeball-stats-v2}"
VIDEO_BUCKET="${VIDEO_BUCKET:-opendodgeball-stats-videos}"
FEEDBACK_BUCKET="${FEEDBACK_BUCKET:-opendodgeball-stats-feedback}"
IMAGE="${REGION}-docker.pkg.dev/${PROJECT_ID}/dodgeball-stats/app-v2:latest"
VIDEO_BASE_URL="https://storage.googleapis.com/${VIDEO_BUCKET}"

cd "$(dirname "$0")/.."

echo "Building image ${IMAGE} with VITE_VIDEO_BASE_URL=${VIDEO_BASE_URL}..."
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
  --memory=512Mi \
  --min-instances=0 \
  --max-instances=2 \
  --set-env-vars="FEEDBACK_BUCKET=${FEEDBACK_BUCKET}"

URL=$(gcloud run services describe "${SERVICE}" --project="${PROJECT_ID}" --region="${REGION}" --format="value(status.url)")
echo "Live v2 URL: ${URL}"
