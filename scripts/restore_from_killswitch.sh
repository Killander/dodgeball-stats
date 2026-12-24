#!/usr/bin/env bash
# Restore public access to gs://opendodgeball-stats-videos and dodgeball-stats
# after the 500 SEK budget soft-lock kill switch has fired.
#
# WARNING: If cumulative monthly spend on opendodgeball-stats is still >= 500 SEK
# in the current calendar month, raise THRESHOLD_AMOUNT on the budget-killswitch
# Cloud Run service (or pause/adjust the "OpenDodgeball Stats Kill Switch (500 SEK)"
# budget) BEFORE running this script — otherwise the next periodic budget Pub/Sub
# message will immediately re-lock public access.
set -euo pipefail

PROJECT_ID="${GCP_PROJECT:-opendodgeball-stats}"
REGION="${GCP_REGION:-europe-north1}"
VIDEO_BUCKET="${VIDEO_BUCKET:-opendodgeball-stats-videos}"
SERVICE="${CLOUD_RUN_SERVICE:-dodgeball-stats}"

echo "Restoring public read on gs://${VIDEO_BUCKET}..."
gcloud storage buckets add-iam-policy-binding "gs://${VIDEO_BUCKET}" \
  --project="${PROJECT_ID}" \
  --member=allUsers \
  --role=roles/storage.objectViewer \
  --quiet

echo "Restoring public invoker on ${SERVICE}..."
gcloud run services add-iam-policy-binding "${SERVICE}" \
  --project="${PROJECT_ID}" \
  --region="${REGION}" \
  --member=allUsers \
  --role=roles/run.invoker \
  --quiet

URL=$(gcloud run services describe "${SERVICE}" --project="${PROJECT_ID}" --region="${REGION}" --format="value(status.url)" --quiet)

echo "Checking HTTP status..."
echo "${SERVICE} (${URL}): $(curl -s -o /dev/null -w '%{http_code}' "${URL}")"
