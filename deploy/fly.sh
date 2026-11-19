#!/usr/bin/env bash
# One-time setup + deploy to Fly.io (multi-user mode). Requires flyctl (fly auth login).
# SINGLE machine only: every user's SQLite files live on one volume.
set -euo pipefail
APP="${1:?usage: deploy/fly.sh <app-name> [region]}"; REGION="${2:-sin}"
sed -i.bak "s/docqa-CHANGE-ME/$APP/; s/primary_region = .*/primary_region = \"$REGION\"/" fly.toml && rm -f fly.toml.bak
fly apps create "$APP" || true
fly volumes create docqa_data --size 1 --region "$REGION" --app "$APP" -y || true
ADMIN="${DOCQA_ADMIN_TOKEN:-$(openssl rand -hex 16)}"
fly secrets set DOCQA_ADMIN_TOKEN="$ADMIN" --app "$APP"
[ -n "${ANTHROPIC_API_KEY:-}" ] && fly secrets set ANTHROPIC_API_KEY="$ANTHROPIC_API_KEY" --app "$APP"
fly deploy --app "$APP" --ha=false
echo; echo "URL:         https://$APP.fly.dev"; echo "ADMIN TOKEN: $ADMIN  (keep private)"
echo "Create a user:  curl -s -X POST https://$APP.fly.dev/api/admin/users -H 'X-Admin-Token: $ADMIN' -d '{\"name\":\"Alice\"}'"
echo "(returns that user's personal token once; they paste it into the web UI)"
