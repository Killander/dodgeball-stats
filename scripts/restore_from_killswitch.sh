#!/usr/bin/env bash
# Restore public access to gs://opendodgeball-stats-videos, dodgeball-stats (v1),
# and dodgeball-stats-v2 after the 500 SEK budget soft-lock kill switch has fired.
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
V1_SERVICE="${V1_SERVICE:-dodgeball-stats}"
V2_SERVICE="${V2_SERVICE:-dodgeball-stats-v2}"

echo "Restoring public read on gs://${VIDEO_BUCKET}..."
gcloud storage buckets add-iam-policy-binding "gs://${VIDEO_BUCKET}" \
  --project="${PROJECT_ID}" \
  --member=allUsers \
  --role=roles/storage.objectViewer \
  --quiet

echo "Restoring public invoker on ${V1_SERVICE}..."
gcloud run services add-iam-policy-binding "${V1_SERVICE}" \
  --project="${PROJECT_ID}" \
  --region="${REGION}" \
  --member=allUsers \
  --role=roles/run.invoker \
  --quiet

echo "Restoring public invoker on ${V2_SERVICE}..."
gcloud run services add-iam-policy-binding "${V2_SERVICE}" \
  --project="${PROJECT_ID}" \
  --region="${REGION}" \
  --member=allUsers \
  --role=roles/run.invoker \
  --quiet

V1_URL=$(gcloud run services describe "${V1_SERVICE}" --project="${PROJECT_ID}" --region="${REGION}" --format="value(status.url)" --quiet)
V2_URL=$(gcloud run services describe "${V2_SERVICE}" --project="${PROJECT_ID}" --region="${REGION}" --format="value(status.url)" --quiet)

echo "Checking HTTP statuses..."
echo "${V1_SERVICE} (${V1_URL}): $(curl -s -o /dev/null -w '%{http_code}' "${V1_URL}")"
echo "${V2_SERVICE} (${V2_URL}): $(curl -s -o /dev/null -w '%{http_code}' "${V2_URL}")"
