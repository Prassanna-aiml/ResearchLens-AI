#!/usr/bin/env bash
set -euo pipefail

root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
python="$root/backend/researchai/bin/python"
backend_port="${RESEARCHLENS_BACKEND_PORT:-8000}"
frontend_port="${RESEARCHLENS_FRONTEND_PORT:-5173}"
backend_pid=""
frontend_pid=""

fail() {
  printf 'ResearchLens AI: %s\n' "$*" >&2
  exit 1
}

[[ -x "$python" ]] || fail "The backend/researchai Python environment is missing."
if [[ "${1:-}" == "--check-providers" && "$#" == 1 ]]; then
  cd "$root/backend"
  exec "$python" -m app.core.provider_readiness
fi
[[ "$#" == 0 ]] || fail "Usage: scripts/start-local.sh [--check-providers]"

for command in node npm curl lsof; do
  command -v "$command" >/dev/null || fail "Required command missing: $command"
done
[[ -f "$root/frontend/node_modules/vite/bin/vite.js" ]] ||
  fail "Frontend dependencies are missing. Run npm ci from frontend/."
for port in "$backend_port" "$frontend_port"; do
  [[ "$port" =~ ^[1-9][0-9]{3,4}$ ]] && ((port >= 1024 && port <= 65535)) ||
    fail "Local ports must be integers from 1024 to 65535."
  if lsof -nP -iTCP:"$port" -sTCP:LISTEN >/dev/null 2>&1; then
    fail "Port $port is in use. Choose another local port or stop its owner."
  fi
done
[[ "$backend_port" != "$frontend_port" ]] || fail "Choose distinct backend and frontend ports."

(
  cd "$root/backend"
  "$python" -m app.core.provider_readiness --config-only
) || exit 1

is_ours() {
  [[ -n "$1" ]] && jobs -pr | grep -Fxq -- "$1"
}

cleanup() {
  local pid
  for pid in "$frontend_pid" "$backend_pid"; do
    if is_ours "$pid"; then
      kill -TERM "$pid" 2>/dev/null || true
    fi
  done
  for pid in "$frontend_pid" "$backend_pid"; do
    if [[ -n "$pid" ]]; then
      wait "$pid" 2>/dev/null || true
    fi
  done
}

trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

wait_ready() {
  local pid="$1" url="$2" service="$3" deadline=$((SECONDS + 45))
  while ((SECONDS < deadline)); do
    is_ours "$pid" || fail "$service exited during startup."
    if curl --noproxy '*' -fs --max-time 2 -o /dev/null "$url"; then
      is_ours "$pid" || fail "$service exited during startup."
      return
    fi
    sleep 1
  done
  fail "$service did not become ready. Review the service output above."
}

(
  cd "$root/frontend"
  npm run build -- --logLevel warn
) || fail "The frontend build failed."

backend_url="http://127.0.0.1:$backend_port"
frontend_url="http://127.0.0.1:$frontend_port"
(
  cd "$root/backend"
  exec "$python" -m uvicorn app.main:app --host 127.0.0.1 --port "$backend_port" \
    --no-access-log --timeout-graceful-shutdown 15
) &
backend_pid=$!
wait_ready "$backend_pid" "$backend_url/api/v1/ready" "Backend"

(
  cd "$root/frontend"
  export BACKEND_PROXY_TARGET="$backend_url"
  exec node ./node_modules/vite/bin/vite.js preview --host 127.0.0.1 --port "$frontend_port" --strictPort
) &
frontend_pid=$!
wait_ready "$frontend_pid" "$frontend_url/" "Frontend"
wait_ready "$frontend_pid" "$frontend_url/api/v1/ready" "Frontend API proxy"

printf '\nResearchLens AI is ready at %s\nPress Ctrl+C to stop the local services.\n' "$frontend_url"
while is_ours "$backend_pid" && is_ours "$frontend_pid"; do
  sleep 1
done
fail "A local service exited. The other service is shutting down."
