#!/usr/bin/env bash
set -euo pipefail

TARGET="${TARGET:-http://127.0.0.1:8000}"
USERS="${USERS:-8}"
SPAWN_RATE="${SPAWN_RATE:-2}"
DURATION="${DURATION:-60s}"

locust -f loadtest/locustfile.py --headless \
  -H "$TARGET" \
  -u "$USERS" \
  -r "$SPAWN_RATE" \
  --run-time "$DURATION" \
  --csv=loadtest/results \
  --csv-full-history
