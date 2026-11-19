#!/usr/bin/env bash
# Google Cloud Run alternative. Storage is EPHEMERAL: all users' data is lost when the instance recycles.
# Fine for a demo (each new user gets sample_docs); use Fly.io / a VM / pgvector for real persistence.
set -euo pipefail
SVC="${1:-docqa}"; REGION="${2:-asia-south1}"; ADMIN="${DOCQA_ADMIN_TOKEN:-$(openssl rand -hex 16)}"
gcloud run deploy "$SVC" --source . --region "$REGION" --allow-unauthenticated \
  --max-instances 1 --concurrency 20 --memory 512Mi \
  --set-env-vars "DOCQA_ADMIN_TOKEN=$ADMIN,DOCQA_DATA=/tmp/data,DOCQA_BOOTSTRAP_DIR=/app/sample_docs,DOCQA_LLM=${DOCQA_LLM:-extractive}${ANTHROPIC_API_KEY:+,ANTHROPIC_API_KEY=$ANTHROPIC_API_KEY}"
echo "ADMIN TOKEN: $ADMIN"
