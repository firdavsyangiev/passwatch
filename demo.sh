#!/usr/bin/env bash
# Starts the API, the dashboard and a simulated service with one command. Ctrl+C stops all of it.
set -euo pipefail
cd "$(dirname "$0")"

API_PORT="${API_PORT:-8010}"
WEB_PORT="${WEB_PORT:-3010}"
PAGE="http://localhost:$WEB_PORT"

PYTHON=""
for p in python3.13 python3.12 python3.11 python3.10 python3; do
  if command -v "$p" >/dev/null && "$p" -c 'import sys; sys.exit(sys.version_info < (3, 10))'; then PYTHON="$p"; break; fi
done
[ -n "$PYTHON" ] || { echo "Python 3.10 or newer is needed: https://www.python.org/downloads/"; exit 1; }
command -v node >/dev/null && node -e 'const [a, b] = process.versions.node.split(".").map(Number); process.exit(a > 20 || (a === 20 && b >= 9) ? 0 : 1)' ||
  { echo "Node 20.9 or newer is needed: https://nodejs.org"; exit 1; }
for port in "$API_PORT" "$WEB_PORT"; do
  if "$PYTHON" -c "import socket, sys; s = socket.socket(); s.settimeout(1); sys.exit(s.connect_ex(('127.0.0.1', $port)))"; then
    echo "Port $port is in use. Try: API_PORT=8020 WEB_PORT=3020 ./demo.sh"; exit 1
  fi
done

if [ ! -x .venv/bin/passwatch ] || [ ! -x .venv/bin/uvicorn ]; then
  echo "First run: installing the Python part..."
  "$PYTHON" -m venv .venv
  .venv/bin/pip install -q --disable-pip-version-check -e ./api -e ./vision > .venv/install.log 2>&1 ||
    { cat .venv/install.log; exit 1; }
fi
[ -d dashboard/node_modules ] || { echo "First run: installing the dashboard..."; (cd dashboard && npm ci --silent); }

pids=()
stop() { trap - EXIT INT TERM; for p in ${pids[@]+"${pids[@]}"}; do kill "$p" 2>/dev/null || true; done; wait 2>/dev/null || true; }
trap stop EXIT
trap 'exit 0' INT TERM

export PASSWATCH_TOKEN="demo-$RANDOM$RANDOM" PASSWATCH_ORIGINS="$PAGE" PASSWATCH_DB="${PASSWATCH_DB:-demo.db}"
.venv/bin/uvicorn --factory passwatch_api.app:create_app --port "$API_PORT" --log-level warning & pids+=($!)
(cd dashboard && NEXT_PUBLIC_API_URL="http://localhost:$API_PORT" exec node node_modules/next/dist/bin/next dev -p "$WEB_PORT" >/dev/null) & pids+=($!)

for _ in $(seq 60); do curl -fs "http://localhost:$API_PORT/api/board" >/dev/null 2>&1 && curl -fs "$PAGE" >/dev/null 2>&1 && break; sleep 1; done
curl -fs "$PAGE" >/dev/null || { echo "The dashboard did not start."; exit 1; }

echo
echo "Open $PAGE"
echo "The dishes are simulated: yellow after 25 seconds, red after 45. Ctrl+C stops everything."
echo
if [ -z "${NO_OPEN:-}" ] && command -v open >/dev/null; then open "$PAGE"; fi
.venv/bin/passwatch demo --api "http://localhost:$API_PORT" --duration "${SECONDS_TO_PLAY:-600}" & pids+=($!)
wait $!
