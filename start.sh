#!/usr/bin/env bash
set -Eeuo pipefail

ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
BACKEND_DIR="$ROOT_DIR/backend"
FRONTEND_DIR="$ROOT_DIR/frontend"
LOG_DIR="$ROOT_DIR/data/logs"

BACKEND_HOST="${BACKEND_HOST:-127.0.0.1}"
BACKEND_PORT="${BACKEND_PORT:-8000}"
FRONTEND_HOST="${FRONTEND_HOST:-127.0.0.1}"
FRONTEND_PORT="${FRONTEND_PORT:-5173}"
MCP_HOST="${MCP_HOST:-127.0.0.1}"
MCP_PORT="${MCP_PORT:-8001}"

WITH_MCP=0
STOP_DB_ON_EXIT=0
FORCE_SYNC=0

usage() {
  cat <<EOF
Usage: ./start.sh [OPTIONS]

Starts all required ResearchLoop services:
  1. PostgreSQL + pgvector (Docker Compose)
  2. Alembic database migrations
  3. FastAPI backend (http://$BACKEND_HOST:$BACKEND_PORT)
  4. React + Vite frontend (http://$FRONTEND_HOST:$FRONTEND_PORT)
  5. Optional MCP v2 HTTP server (--with-mcp)

Options:
  --with-mcp          Also start the MCP v2 server (streamable-http transport)
  --stop-db-on-exit   Stop the PostgreSQL Docker container when exiting
  --sync              Force uv sync and bun install before starting
  -h, --help          Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --with-mcp)
      WITH_MCP=1
      shift
      ;;
    --stop-db-on-exit)
      STOP_DB_ON_EXIT=1
      shift
      ;;
    --sync)
      FORCE_SYNC=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Error: unknown option '$1'" >&2
      usage
      exit 1
      ;;
  esac
done

log() {
  printf '[researchloop] %s\n' "$*"
}

fail() {
  printf '[researchloop] ERROR: %s\n' "$*" >&2
  exit 1
}

for cmd in docker uv bun; do
  command -v "$cmd" >/dev/null 2>&1 || fail "Missing required tool '$cmd' in PATH."
done

docker compose version >/dev/null 2>&1 || fail "'docker compose' plugin is required."

if [[ ! -f "$ROOT_DIR/.env" ]]; then
  fail "Missing $ROOT_DIR/.env. Copy .env.example to .env and set GEMINI_API_KEY first."
fi

# Read Compose-relevant non-secret defaults safely without sourcing arbitrary shell code.
read_env_var() {
  local key="$1"
  local default_val="$2"
  local line
  line="$(grep -E "^${key}=" "$ROOT_DIR/.env" | tail -n 1 || true)"
  if [[ -n "$line" ]]; then
    local val="${line#*=}"
    val="${val%\"}"
    val="${val#\"}"
    val="${val%\'}"
    val="${val#\'}"
    printf '%s' "${val:-$default_val}"
  else
    printf '%s' "$default_val"
  fi
}

PG_USER="$(read_env_var POSTGRES_USER researchloop)"
PG_DB="$(read_env_var POSTGRES_DB researchloop)"
PG_PORT="$(read_env_var POSTGRES_PORT 5432)"
GEMINI_VAL="$(read_env_var GEMINI_API_KEY "")"

if [[ -z "$GEMINI_VAL" ]]; then
  log "WARNING: GEMINI_API_KEY in .env is empty; cached runs work, live LLM calls will fail."
fi

mkdir -p "$LOG_DIR"

BACKEND_PID=""
FRONTEND_PID=""
MCP_PID=""
CLEANED_UP=0

terminate_pid() {
  local pid="$1"
  local name="$2"
  if [[ -n "$pid" ]] && kill -0 "$pid" 2>/dev/null; then
    log "Stopping $name (pid $pid)..."
    kill -TERM "$pid" 2>/dev/null || true
    for _ in $(seq 1 20); do
      if ! kill -0 "$pid" 2>/dev/null; then
        return 0
      fi
      sleep 0.2
    done
    kill -KILL "$pid" 2>/dev/null || true
  fi
}

cleanup() {
  if [[ "$CLEANED_UP" -eq 1 ]]; then
    return
  fi
  CLEANED_UP=1
  trap - INT TERM EXIT
  terminate_pid "$MCP_PID" "MCP server"
  terminate_pid "$FRONTEND_PID" "Vite frontend"
  terminate_pid "$BACKEND_PID" "FastAPI backend"
  if [[ "$STOP_DB_ON_EXIT" -eq 1 ]]; then
    log "Stopping PostgreSQL container..."
    (cd "$ROOT_DIR" && docker compose stop postgres >/dev/null 2>&1 || true)
  fi
  log "Shutdown complete."
}

trap cleanup INT TERM EXIT

python_exec() {
  if [[ -x "$BACKEND_DIR/.venv/bin/python" ]]; then
    "$BACKEND_DIR/.venv/bin/python" "$@"
  elif command -v python3 >/dev/null 2>&1; then
    python3 "$@"
  else
    fail "Python runtime not found for port/health checks."
  fi
}

port_in_use() {
  local host="$1"
  local port="$2"
  python_exec - "$host" "$port" <<'PY'
import socket
import sys

host = sys.argv[1]
port = int(sys.argv[2])
with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
    sock.settimeout(0.5)
    in_use = sock.connect_ex((host, port)) == 0
sys.exit(0 if in_use else 1)
PY
}

wait_http_ok() {
  local url="$1"
  local pid="$2"
  for _ in $(seq 1 60); do
    if ! kill -0 "$pid" 2>/dev/null; then
      return 1
    fi
    if python_exec - "$url" <<'PY' >/dev/null 2>&1
import sys
import urllib.request

with urllib.request.urlopen(sys.argv[1], timeout=1) as resp:
    sys.exit(0 if resp.status == 200 else 1)
PY
    then
      return 0
    fi
    sleep 0.5
  done
  return 1
}

wait_port_open() {
  local host="$1"
  local port="$2"
  local pid="$3"
  for _ in $(seq 1 60); do
    if ! kill -0 "$pid" 2>/dev/null; then
      return 1
    fi
    if port_in_use "$host" "$port"; then
      return 0
    fi
    sleep 0.25
  done
  return 1
}

log "Starting PostgreSQL + pgvector via Docker Compose..."
(cd "$ROOT_DIR" && docker compose up -d postgres)

log "Waiting for PostgreSQL readiness ($PG_DB as $PG_USER on port $PG_PORT)..."
pg_ready=0
for _ in $(seq 1 30); do
  if (cd "$ROOT_DIR" && docker compose exec -T postgres pg_isready -U "$PG_USER" -d "$PG_DB" >/dev/null 2>&1); then
    pg_ready=1
    break
  fi
  sleep 1
done
[[ "$pg_ready" -eq 1 ]] || fail "PostgreSQL did not become ready within 30 seconds."

if [[ "$FORCE_SYNC" -eq 1 || ! -d "$BACKEND_DIR/.venv" ]]; then
  log "Installing Python backend dependencies (uv sync --frozen)..."
  (cd "$BACKEND_DIR" && uv sync --frozen)
fi

if [[ "$FORCE_SYNC" -eq 1 || ! -d "$FRONTEND_DIR/node_modules" ]]; then
  log "Installing frontend dependencies (bun install --frozen-lockfile)..."
  (cd "$FRONTEND_DIR" && bun install --frozen-lockfile)
fi

if port_in_use "$BACKEND_HOST" "$BACKEND_PORT"; then
  fail "Port $BACKEND_PORT on $BACKEND_HOST is already in use. Stop the conflicting process first."
fi
if port_in_use "$FRONTEND_HOST" "$FRONTEND_PORT"; then
  fail "Port $FRONTEND_PORT on $FRONTEND_HOST is already in use. Stop the conflicting process first."
fi
if [[ "$WITH_MCP" -eq 1 ]] && port_in_use "$MCP_HOST" "$MCP_PORT"; then
  fail "Port $MCP_PORT on $MCP_HOST is already in use. Stop the conflicting process first."
fi

log "Applying database migrations (alembic upgrade head)..."
(cd "$BACKEND_DIR" && uv run alembic upgrade head)

log "Starting FastAPI backend on http://$BACKEND_HOST:$BACKEND_PORT ..."
(
  cd "$BACKEND_DIR"
  exec uv run uvicorn app.main:app --reload --host "$BACKEND_HOST" --port "$BACKEND_PORT"
) >"$LOG_DIR/backend.log" 2>&1 &
BACKEND_PID="$!"

if ! wait_http_ok "http://$BACKEND_HOST:$BACKEND_PORT/health" "$BACKEND_PID"; then
  tail -n 30 "$LOG_DIR/backend.log" >&2 || true
  fail "FastAPI backend failed health check. See $LOG_DIR/backend.log"
fi

log "Starting Vite frontend on http://$FRONTEND_HOST:$FRONTEND_PORT ..."
(
  cd "$FRONTEND_DIR"
  exec bun run dev --host "$FRONTEND_HOST" --port "$FRONTEND_PORT"
) >"$LOG_DIR/frontend.log" 2>&1 &
FRONTEND_PID="$!"

if ! wait_port_open "$FRONTEND_HOST" "$FRONTEND_PORT" "$FRONTEND_PID"; then
  tail -n 30 "$LOG_DIR/frontend.log" >&2 || true
  fail "Vite frontend failed to start. See $LOG_DIR/frontend.log"
fi

if [[ "$WITH_MCP" -eq 1 ]]; then
  log "Starting MCP v2 server (http://$MCP_HOST:$MCP_PORT/mcp)..."
  (
    cd "$BACKEND_DIR"
    exec uv run python -m app.mcp_server --transport streamable-http --host "$MCP_HOST" --port "$MCP_PORT"
  ) >"$LOG_DIR/mcp.log" 2>&1 &
  MCP_PID="$!"

  if ! wait_port_open "$MCP_HOST" "$MCP_PORT" "$MCP_PID"; then
    tail -n 30 "$LOG_DIR/mcp.log" >&2 || true
    fail "MCP server failed to start. See $LOG_DIR/mcp.log"
  fi
fi

cat <<EOF

ResearchLoop is running:
  Frontend UI   : http://$FRONTEND_HOST:$FRONTEND_PORT
  Backend API   : http://$BACKEND_HOST:$BACKEND_PORT
  Swagger Docs  : http://$BACKEND_HOST:$BACKEND_PORT/docs
  Health Check  : http://$BACKEND_HOST:$BACKEND_PORT/health
  PostgreSQL    : 127.0.0.1:$PG_PORT ($PG_DB)
  Logs          : $LOG_DIR/{backend,frontend,mcp}.log
EOF
if [[ "$WITH_MCP" -eq 1 ]]; then
  printf '  MCP v2 HTTP   : http://%s:%s/mcp\n' "$MCP_HOST" "$MCP_PORT"
fi
printf '\nPress Ctrl+C to stop app services (Docker Postgres keeps running unless --stop-db-on-exit was passed).\n'

# Monitor child processes and exit cleanly if either primary server terminates unexpectedly.
while true; do
  if ! kill -0 "$BACKEND_PID" 2>/dev/null; then
    log "FastAPI backend exited unexpectedly. Last log lines:"
    tail -n 20 "$LOG_DIR/backend.log" >&2 || true
    exit 1
  fi
  if ! kill -0 "$FRONTEND_PID" 2>/dev/null; then
    log "Vite frontend exited unexpectedly. Last log lines:"
    tail -n 20 "$LOG_DIR/frontend.log" >&2 || true
    exit 1
  fi
  if [[ -n "$MCP_PID" ]] && ! kill -0 "$MCP_PID" 2>/dev/null; then
    log "MCP server exited unexpectedly. Last log lines:"
    tail -n 20 "$LOG_DIR/mcp.log" >&2 || true
    exit 1
  fi
  sleep 1
done
