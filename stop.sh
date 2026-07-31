#!/usr/bin/env bash
# =============================================================================
#  DeepSeek-V4-Flash-0731 · DSpark · stop vLLM on all nodes
# =============================================================================
#  Stops the vLLM DSpark containers on head + worker using docker compose.
#  Same project name and compose wiring as start.sh — safe to run after it.
#
#  Usage:
#     ./stop.sh              stop head + worker
#     ./stop.sh --force      kill containers immediately (docker rm)
#     ./stop.sh status       just print container / API status, no stop
#     ./stop.sh logs [-w] [N]  tail head logs (add -w for worker, N lines)
# =============================================================================
set -euo pipefail

# -----------------------------------------------------------------------------
#  CONFIG — must match start.sh
# -----------------------------------------------------------------------------
HEAD_IP="10.0.0.1"
WORKER_SSH="zurih@10.0.0.2"
WORKER_DIR="/home/zurih/dspark-recipe"

PROJECT="deepseek-v4-flash"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RECIPE_DIR="${RECIPE_DIR:-$SCRIPT_DIR/dspark-recipe}"
ENV_FILE="$RECIPE_DIR/.env.dspark"
VLLM_PORT=8888
API_URL="http://127.0.0.1:${VLLM_PORT}/v1/models"

if [ -t 1 ]; then
  C_INFO="\033[1;34m"; C_OK="\033[1;32m"; C_WARN="\033[1;33m"
  C_ERR="\033[1;31m"; C_END="\033[0m"
else
  C_INFO=""; C_OK=""; C_WARN=""; C_ERR=""; C_END=""
fi
info() { printf "${C_INFO}[stop]${C_END} %s\n" "$*"; }
ok()   { printf "${C_OK}[  ok  ]${C_END} %s\n" "$*"; }
warn() { printf "${C_WARN}[ warn ]${C_END} %s\n" "$*" >&2; }
die()  { printf "${C_ERR}[ fail ]${C_END} %s\n" "$*" >&2; exit 1; }

# --- helpers ----------------------------------------------------------------
compose_down_local() {
  COMPOSE_DISABLE_ENV_FILE=1 docker compose \
    -p "$PROJECT" \
    --env-file "$ENV_FILE" \
    -f "$RECIPE_DIR/docker-compose.dspark.yml" \
    down --remove-orphans >/dev/null 2>&1 || true
}

compose_down_worker() {
  ssh "$WORKER_SSH" \
    "cd '$WORKER_DIR' && COMPOSE_DISABLE_ENV_FILE=1 docker compose \
      -p '$PROJECT' \
      --env-file .env.dspark \
      -f docker-compose.dspark.yml \
      down --remove-orphans >/dev/null 2>&1" 2>/dev/null || true
}

force_remove_local() {
  docker ps --filter "label=com.docker.compose.project=$PROJECT" \
    --format '{{.ID}}' 2>/dev/null | while read -r cid; do
    docker rm -f "$cid" >/dev/null 2>&1 || true
  done
  # Also catch containers that may lack labels (manual docker run).
  for pattern in "${PROJECT}-vllm-dspark-1" "${PROJECT}-vllm-dspark-head-1"; do
    docker rm -f "$pattern" >/dev/null 2>&1 || true
  done
}

force_remove_worker() {
  ssh "$WORKER_SSH" \
    "docker ps --filter 'label=com.docker.compose.project=$PROJECT' \
      --format '{{.ID}}' 2>/dev/null | while read cid; do \
        docker rm -f \"\$cid\" >/dev/null 2>&1; \
      done; \
      for p in '${PROJECT}-vllm-dspark-1' '${PROJECT}-vllm-dspark-worker-1'; do \
        docker rm -f \"\$p\" >/dev/null 2>&1; \
      done" 2>/dev/null || true
}

print_status() {
  echo "== head =="
  docker ps -a --filter "label=com.docker.compose.project=$PROJECT" \
    --format 'table {{.Names}}\t{{.Status}}\t{{.Ports}}' 2>/dev/null \
    || echo "(no containers found)"
  echo

  echo "== worker ($WORKER_SSH) =="
  ssh "$WORKER_SSH" \
    "docker ps -a --filter 'label=com.docker.compose.project=$PROJECT' \
      --format 'table {{.Names}}\t{{.Status}}\t{{.Ports}}' 2>/dev/null \
      || echo '(no containers found)'" 2>/dev/null \
    || echo "(cannot reach worker)"
  echo

  echo "== API =="
  curl -fsS --max-time 3 "$API_URL" 2>/dev/null \
    | head -c 400 \
    || echo "(not responding)"
}

tail_logs() {
  local lines=100 worker=0
  while [ $# -gt 0 ]; do
    case "$1" in
      -w|--worker) worker=1 ;;
      *) [[ "$1" =~ ^[0-9]+$ ]] && lines="$1" ;;
    esac
    shift
  done
  if [ "$worker" = "1" ]; then
    ssh "$WORKER_SSH" \
      "cd '$WORKER_DIR' && docker compose -p '$PROJECT' \
        --env-file .env.dspark \
        -f docker-compose.dspark.yml logs --tail=$lines" 2>/dev/null \
      || ssh "$WORKER_SSH" \
          "docker logs --tail=$lines '$PROJECT-vllm-dspark-1' 2>&1" \
      || warn "cannot read worker logs"
  else
    docker logs --tail="$lines" "$PROJECT-vllm-dspark-1" 2>&1 \
      || COMPOSE_DISABLE_ENV_FILE=1 docker compose \
           -p "$PROJECT" \
           --env-file "$ENV_FILE" \
           -f "$RECIPE_DIR/docker-compose.dspark.yml" \
           logs --tail="$lines" 2>/dev/null \
      || warn "no head containers to log"
  fi
}

# --- commands ---------------------------------------------------------------
cmd_stop() {
  local force=0
  [ "${1:-}" = "--force" ] && force=1

  if [ "$force" = "1" ]; then
    info "Force-stopping head containers..."
    force_remove_local
    info "Force-stopping worker containers..."
    force_remove_worker
    ok "Force-killed all containers on both nodes."
  else
    info "Stopping head..."
    compose_down_local
    ok "Head stopped."
    info "Stopping worker..."
    compose_down_worker
    ok "Worker stopped."
  fi

  echo
  print_status
}

cmd_status() {
  print_status
}

cmd_logs() {
  tail_logs "$@"
}

# --- dispatch ---------------------------------------------------------------
CMD="stop"
FORCE=0
while [ $# -gt 0 ]; do
  case "$1" in
    --force|-f) FORCE=1; shift ;;
    status)     CMD="status"; shift ;;
    logs)       CMD="logs"; shift; break ;;
    -h|--help)
      echo "Usage: ./stop.sh [--force] | status | logs [-w] [N]"
      exit 0 ;;
    *) die "unknown argument: $1" ;;
  esac
done

case "$CMD" in
  stop)   cmd_stop "$([ "$FORCE" = "1" ] && echo --force)" ;;
  status) cmd_status ;;
  logs)   cmd_logs "$@" ;;
esac
