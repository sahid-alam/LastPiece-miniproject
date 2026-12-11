#!/usr/bin/env bash
# Start the LastPiece demo shop: the Python API (port 8410) and the Next.js
# site (port 3000). Ctrl+C stops both.
#
#   ./run_demo.sh             real catalogue if data/processed/ is present
#   ./run_demo.sh synthetic   302 fake items, no model or dataset needed
#   ./run_demo.sh --prod      build the site first (faster pages; use for the presentation)
#
# Needs: .venv with requirements.txt installed, Node 20+ (npm install in web/ once).
set -euo pipefail
cd "$(dirname "$0")"

MODE="auto"; PROD=0
for arg in "$@"; do
  case "$arg" in
    synthetic) MODE="synthetic" ;;
    --prod) PROD=1 ;;
    *) echo "unknown option: $arg" >&2; exit 2 ;;
  esac
done

export NEXT_TELEMETRY_DISABLED=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
API_PORT="${LASTPIECE_API_PORT:-8410}"
export LASTPIECE_API_URL="http://127.0.0.1:${API_PORT}"

[ -d web/node_modules ] || (cd web && npm install)

DATA_MODE="$MODE" .venv/bin/uvicorn api.server:app --host 127.0.0.1 --port "$API_PORT" --workers 1 &
API_PID=$!
trap 'kill $API_PID 2>/dev/null' EXIT INT TERM

echo "Loading the catalogue and FashionCLIP (about 30-60 s)..."
until curl -sf "http://127.0.0.1:${API_PORT}/api/stats" >/dev/null; do
  kill -0 $API_PID 2>/dev/null || { echo "The API failed to start; see the log above." >&2; exit 1; }
  sleep 1
done
LAN_IP="$(ipconfig getifaddr en0 2>/dev/null || hostname -I 2>/dev/null | awk '{print $1}' || true)"
echo "API ready. Shop: http://localhost:3000"
[ -n "$LAN_IP" ] && echo "On a phone on the same Wi-Fi (use --prod): http://${LAN_IP}:3000"

cd web
if [ "$PROD" = 1 ]; then
  npx next build && npx next start -p 3000
else
  npx next dev -p 3000
fi
