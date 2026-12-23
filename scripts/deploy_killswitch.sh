#!/usr/bin/env bash
# Build and deploy the authenticated Cloud Run budget kill switch handler
# (Option A: Reversible Soft Lock for gs://opendodgeball-stats-videos, v1, and v2).
set -euo pipefail

PROJECT_ID="${GCP_PROJECT:-opendodgeball-stats}"
REGION="${GCP_REGION:-europe-north1}"
SERVICE="${KILLSWITCH_SERVICE:-budget-killswitch}"
RUNNER_SA="${KILLSWITCH_SA:-budget-killswitch-sa@${PROJECT_ID}.iam.gserviceaccount.com}"
VIDEO_BUCKET="${VIDEO_BUCKET:-opendodgeball-stats-videos}"
CLOUD_RUN_SERVICES="${CLOUD_RUN_SERVICES:-dodgeball-stats|dodgeball-stats-v2}"
THRESHOLD_AMOUNT="${THRESHOLD_AMOUNT:-500}"
EXPECTED_CURRENCY="${EXPECTED_CURRENCY:-SEK}"
IMAGE="${REGION}-docker.pkg.dev/${PROJECT_ID}/dodgeball-stats/budget-killswitch:latest"

cd "$(dirname "$0")/.."

echo "Building ${IMAGE}..."
docker build -t "${IMAGE}" ./killswitch

echo "Pushing ${IMAGE}..."
docker push "${IMAGE}"

echo "Deploying Cloud Run service ${SERVICE} (${PROJECT_ID}, ${REGION})..."
gcloud run deploy "${SERVICE}" \
  --project="${PROJECT_ID}" \
  --region="${REGION}" \
  --image="${IMAGE}" \
  --no-allow-unauthenticated \
  --service-account="${RUNNER_SA}" \
  --port=8080 \
  --cpu=1 \
  --memory=256Mi \
  --min-instances=0 \
  --max-instances=1 \
  --set-env-vars="PROJECT_ID=${PROJECT_ID},REGION=${REGION},VIDEO_BUCKET=${VIDEO_BUCKET},CLOUD_RUN_SERVICES=${CLOUD_RUN_SERVICES},THRESHOLD_AMOUNT=${THRESHOLD_AMOUNT},EXPECTED_CURRENCY=${EXPECTED_CURRENCY}" \
  --quiet

URL=$(gcloud run services describe "${SERVICE}" --project="${PROJECT_ID}" --region="${REGION}" --format="value(status.url)" --quiet)
echo "Kill switch service URL: ${URL}"
