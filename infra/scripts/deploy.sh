#!/usr/bin/env bash
set -euo pipefail

# Pull SHA-tagged images, bring up the production stack, smoke-test /health, and roll back on failure.
COMPOSE_FILE="${COMPOSE_FILE:-/opt/claimgraph/infra/docker-compose.prod.yml}"
STATE_FILE="/opt/claimgraph/.last_good_sha"
NEW_SHA="${1:?Usage: deploy.sh <git-sha>}"
PREV_SHA=""

if [[ -f "$STATE_FILE" ]]; then
  PREV_SHA="$(cat "$STATE_FILE")"
fi

export IMAGE_TAG="$NEW_SHA"

echo "Deploying ClaimGraph SHA=$NEW_SHA..."
docker compose -f "$COMPOSE_FILE" pull
docker compose -f "$COMPOSE_FILE" up -d --remove-orphans

for i in $(seq 1 12); do
  if curl -fsS http://127.0.0.1:8000/health >/dev/null; then
    echo "Health check passed for SHA=$NEW_SHA"
    echo "$NEW_SHA" > "$STATE_FILE"
    exit 0
  fi
  sleep 5
done

echo "Health check failed for SHA=$NEW_SHA"
if [[ -n "$PREV_SHA" ]]; then
  echo "Rolling back to previous SHA=$PREV_SHA..."
  export IMAGE_TAG="$PREV_SHA"
  docker compose -f "$COMPOSE_FILE" up -d --remove-orphans
fi
exit 1
