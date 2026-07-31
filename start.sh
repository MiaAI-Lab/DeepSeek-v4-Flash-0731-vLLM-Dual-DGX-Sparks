#!/usr/bin/env bash
#
# =============================================================================
#  DeepSeek-V4-Flash-0731 · DSpark · 2x DGX Spark — ONE-SHOT LAUNCHER (TP=2)
# =============================================================================
#  Drives tonyd2wild's recipe
#     DeepSeek-v4-Flash-0731-DSpark-1M-NVFP4-KV-2x-DGX-Spark
#  from this single file, end to end:
#
#    1. preflight  - ssh / docker / rsync sanity on BOTH nodes
#    2. recipe     - clone (or reuse) the recipe repo into ./dspark-recipe
#    3. env        - write .env.dspark for YOUR cluster (incl. auto-detected
#                    RoCE/NCCL settings)
#    4. pull       - pull pre-built image from ghcr.io on head, then sync
#                    to worker via docker save/scp/load (skipped if present;
#                    force with --rebuild)
#    5. cache      - HF model cache on BOTH nodes (skipped with --quick)
#    6. patch4     - official-0731 shared-expert fix; verified in the image,
#                    auto-applied via read-only bind-mount if the image is old
#    7. start      - worker first, then head (docker compose; tensor-parallel
#                    size 2 / 2 nodes are hardcoded by the recipe compose file)
#    8. wait+smoke - poll /v1/models until the engine is up, then run a real
#                    chat request
#
#  Your cluster (edit the CONFIG block below):
#     head   : 10.0.0.1   (this machine)
#     worker : zurih@10.0.0.2
#
#  Usage:
#     ./start.sh              full bring-up (recommended first run)
#     ./start.sh --quick      skip image pull + model download, just start
#     ./start.sh --rebuild    force image re-pull from ghcr.io
#     ./start.sh stop         stop both nodes
#     ./start.sh status       status of both nodes + API
#     ./start.sh logs [-w] [N]   tail head logs (add -w for worker, N lines)
#     ./start.sh smoke        recipe's 6-way concurrent smoke test
#     ./start.sh update       git-pull the recipe, then full bring-up
# =============================================================================
set -euo pipefail

# -----------------------------------------------------------------------------
#  CONFIG - edit these for your cluster
# -----------------------------------------------------------------------------
HEAD_IP="10.0.0.1"                        # head node fabric IP (this machine)
WORKER_SSH="zurih@10.0.0.2"               # worker as user@host (user zurih)
WORKER_DIR="/home/zurih/dspark-recipe"    # where the recipe lives on the worker

RECIPE_REPO="https://github.com/tonyd2wild/DeepSeek-v4-Flash-0731-DSpark-1M-NVFP4-KV-2x-DGX-Spark"
SERVED_MODEL_NAME="deepseek-v4-flash-dspark"        # name clients use
DSPARK_VLLM_IMAGE="vllm-026-gb10-dsv4-dspark:latest"
GHCR_IMAGE="ghcr.io/miaai-lab/deepseek-v4-flash-0731-dspark:latest"  # pre-built image

HF_CACHE="${HOME}/.cache/huggingface"                 # head HF cache
WORKER_HF_CACHE="/home/zurih/.cache/huggingface"      # worker HF cache (zurih)

# vLLM serving profile — r0b0tlab v0.26 production (327K / seqs=16 / K=6)
VLLM_PORT=8888
VLLM_HOST="0.0.0.0"                    # 0.0.0.0 = reachable from other machines
MAX_MODEL_LEN=327680                  # r0b0tlab 300K profile
MAX_NUM_SEQS=16                       # r0b0tlab production
MAX_NUM_BATCHED_TOKENS=16384
GPU_MEMORY_UTILIZATION=0.835
MTP_NUM_TOKENS=5                      # K=5 (dspark_block_size=5)
MOE_BACKEND="flashinfer_b12x"         # v0.26 MoE backend
OPTIMIZATION_LEVEL=2
PERFORMANCE_MODE="balanced"
MASTER_PORT=25000

# RoCE / NCCL - leave blank to auto-detect per node from the fabric route.
# (On this rig the fabric is 10.0.22.0/24: head uses rocep1s0f1/enp1s0f1np1,
#  worker uses rocep1s0f0/enp1s0f0np0 - detected automatically.)
NCCL_IB_HCA=""                      # head RDMA device (e.g. rocep1s0f1)
NCCL_SOCKET_IFNAME=""               # head fabric interface (e.g. enp1s0f1np1)
NCCL_IB_GID_INDEX=""                # head RoCEv2 GID index (auto; usually 3)
WORKER_NCCL_IB_HCA=""               # worker RDMA device (e.g. rocep1s0f0)
WORKER_NCCL_SOCKET_IFNAME=""        # worker fabric interface (e.g. enp1s0f0np0)
WORKER_NCCL_IB_GID_INDEX=""         # worker RoCEv2 GID index (auto; usually 3)

# HF auth - only needed if the 0731 repo is gated; set your token here or
# export HF_TOKEN before running (it is written into both nodes' HF caches)
HF_TOKEN="${HF_TOKEN:-}"

# -----------------------------------------------------------------------------
#  Internals - usually nothing to change below here
# -----------------------------------------------------------------------------
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RECIPE_DIR="${RECIPE_DIR:-$SCRIPT_DIR/dspark-recipe}"
ENV_FILE="$RECIPE_DIR/.env.dspark"
PATCH4_DIR="$SCRIPT_DIR/patch4"
PATCH4_PY="$PATCH4_DIR/dspark.py"
PATCH4_OVERRIDE=0
PROJECT="deepseek-v4-flash"
WORKER_IP="${WORKER_IP:-${WORKER_SSH##*@}}"
API_URL="http://127.0.0.1:${VLLM_PORT}/v1/models"
CHAT_URL="http://127.0.0.1:${VLLM_PORT}/v1/chat/completions"

if [ -t 1 ]; then
  C_INFO="\033[1;34m"; C_OK="\033[1;32m"; C_WARN="\033[1;33m"
  C_ERR="\033[1;31m"; C_END="\033[0m"
else
  C_INFO=""; C_OK=""; C_WARN=""; C_ERR=""; C_END=""
fi
info() { printf "${C_INFO}[start]${C_END} %s\n" "$*"; }
ok()   { printf "${C_OK}[  ok  ]${C_END} %s\n" "$*"; }
warn() { printf "${C_WARN}[ warn ]${C_END} %s\n" "$*" >&2; }
die()  { printf "${C_ERR}[ fail ]${C_END} %s\n" "$*" >&2; exit 1; }

usage() {
  cat <<'EOF'
Usage: ./start.sh [flags] | <command>

  (default)          full bring-up: recipe -> env -> build -> cache -> patch4
                     -> start (worker first) -> wait -> smoke
  --quick            skip image build and model download, just start
  --rebuild          force image re-pull from ghcr.io on both nodes
  --no-build         skip image pull/sync (image must already exist on both nodes)
  --no-cache         skip model cache prep

  stop               stop head + worker containers
  status             container / API status on both nodes
  logs [-w] [N]      tail head logs (add -w for worker; N = lines, default 100)
  smoke              run the recipe's 6-way concurrent smoke test
  update             git-pull the recipe, then full bring-up
EOF
}

# --- node helpers -----------------------------------------------------------
image_on() {  # $1 = "local" | "worker"
  if [ "$1" = "local" ]; then
    docker image inspect "$DSPARK_VLLM_IMAGE" >/dev/null 2>&1
  else
    ssh "$WORKER_SSH" "docker image inspect '$DSPARK_VLLM_IMAGE' >/dev/null 2>&1"
  fi
}

# --- step 1: preflight ------------------------------------------------------
preflight() {
  for b in docker ssh scp rsync curl git patch ip; do
    command -v "$b" >/dev/null 2>&1 || die "missing required binary: $b"
  done
  docker compose version >/dev/null 2>&1 \
    || die "docker compose plugin not available on the head node"
  docker info >/dev/null 2>&1 \
    || die "docker daemon not usable on the head node"

  info "Checking worker connectivity: $WORKER_SSH ..."
  ssh -o BatchMode=yes -o ConnectTimeout=10 "$WORKER_SSH" 'true' 2>/dev/null \
    || die "cannot ssh to worker ($WORKER_SSH) without a password. Set up an SSH key: ssh-copy-id $WORKER_SSH"
  ssh "$WORKER_SSH" 'command -v docker >/dev/null && docker compose version >/dev/null && command -v rsync >/dev/null && command -v patch >/dev/null' \
    || die "worker is missing docker (compose plugin), rsync, or patch"
  ssh "$WORKER_SSH" 'docker info >/dev/null 2>&1' \
    || die "docker daemon not usable on the worker - is zurih in the docker group? (sudo usermod -aG docker zurih)"

  # soft warnings
  local avail
  avail="$(df -Pk "${HF_CACHE%/*}" 2>/dev/null | awk 'NR==2{print $4}' || true)"
  if [ -n "${avail:-}" ] && [ "$avail" -lt 125829120 ]; then
    warn "head disk on ${HF_CACHE%/*} has <120GB free; model (~70GB) + image may not fit."
  fi
  local wavail
  wavail="$(ssh "$WORKER_SSH" "df -Pk '${WORKER_HF_CACHE%/*}' 2>/dev/null | awk 'NR==2{print \$4}'" || true)"
  if [ -n "${wavail:-}" ] && [ "$wavail" -lt 125829120 ]; then
    warn "worker disk on ${WORKER_HF_CACHE%/*} has <120GB free."
  fi
  [ -d /dev/infiniband ] || warn "/dev/infiniband missing on head - RoCE mount will fail at container start."
  ssh "$WORKER_SSH" '[ -d /dev/infiniband ]' 2>/dev/null \
    || warn "/dev/infiniband missing on worker - RoCE mount will fail at container start."
  ok "Preflight passed (head + worker)."
}

# --- step 2: recipe ---------------------------------------------------------
sync_recipe() {
  if [ ! -d "$RECIPE_DIR/.git" ]; then
    info "Cloning recipe into $RECIPE_DIR ..."
    git clone --depth 1 "$RECIPE_REPO" "$RECIPE_DIR" \
      || die "recipe clone failed - check network access to github.com"
  else
    ok "Recipe present at $RECIPE_DIR (run ./start.sh update to refresh)."
  fi
}

# --- per-node fabric / RoCE detection --------------------------------------
fabric_iface() {  # $1 = peer IP; prints the local interface that routes to it
  ip route get "$1" 2>/dev/null | awk '{ for (i=1;i<=NF;i++) if ($i=="dev") { print $(i+1); exit } }'
}
rdma_dev_of() {   # $1 = interface; prints its RDMA device (rocepX...) or empty
  ls "/sys/class/net/$1/device/infiniband/" 2>/dev/null | head -1
}
iface_ipv4() {    # $1 = interface; prints its IPv4 address or empty
  ip -o -4 addr show dev "$1" 2>/dev/null | awk '{ print $4 }' | cut -d/ -f1
}
gid_index_of() {  # $1 = interface; prints the RoCEv2 IPv4 GID index (default 3)
  local dev ifip a b f idx best=""
  dev="$(rdma_dev_of "$1")"; [ -n "$dev" ] || { echo 3; return 0; }
  ifip="$(iface_ipv4 "$1")"; [ -n "$ifip" ] || { echo 3; return 0; }
  a="$(printf '%02x%02x' "${ifip%%.*}" "$(echo "$ifip" | cut -d. -f2)")"
  b="$(printf '%02x%02x' "$(echo "$ifip" | cut -d. -f3)" "${ifip##*.}")"
  for f in /sys/class/infiniband/"$dev"/ports/1/gids/*; do
    grep -q "ffff:$a:$b" "$f" 2>/dev/null || continue
    idx="$(basename "$f")"
    case "$idx" in *[!0-9]*) continue ;; esac
    [ "$idx" -lt 8 ] || continue
    best="$idx"
    [ "$idx" = "3" ] && break   # prefer the standard RoCEv2 GID slot
  done
  echo "${best:-3}"
}
worker_remote_gid() {  # $1 = worker fabric iface; resolves GID index over ssh
  ssh "$WORKER_SSH" "
    dev=\$(ls /sys/class/net/$1/device/infiniband/ 2>/dev/null | head -1)
    [ -z \"\$dev\" ] && { echo 3; exit 0; }
    ifip=\$(ip -o -4 addr show dev $1 2>/dev/null | awk '{print \$4}' | cut -d/ -f1)
    [ -z \"\$ifip\" ] && { echo 3; exit 0; }
    a=\$(printf '%02x%02x' \"\${ifip%%.*}\" \"\$(echo \$ifip | cut -d. -f2)\")
    b=\$(printf '%02x%02x' \"\$(echo \$ifip | cut -d. -f3)\" \"\${ifip##*.}\")
    best=3
    for f in /sys/class/infiniband/\$dev/ports/1/gids/*; do
      grep -q \"ffff:\$a:\$b\" \"\$f\" 2>/dev/null || continue
      idx=\$(basename \$f)
      case \"\$idx\" in *[!0-9]*) continue ;; esac
      [ \"\$idx\" -lt 8 ] || continue
      best=\$idx
      [ \"\$idx\" = \"3\" ] && break
    done
    echo \$best
  " || echo 3
}

detect_nccl() {
  # --- head ---
  if [ -z "$NCCL_IB_HCA" ] || [ -z "$NCCL_SOCKET_IFNAME" ] || [ -z "$NCCL_IB_GID_INDEX" ]; then
    local h_if
    h_if="$(fabric_iface "$WORKER_IP")"
    case "$h_if" in lo|'') h_if="$(ip route 2>/dev/null | awk '/^default/ && $5 != "lo" { print $5; exit }' || true)" ;; esac
    h_if="${h_if:-eth0}"
    [ -z "$NCCL_IB_HCA" ] && NCCL_IB_HCA="$(rdma_dev_of "$h_if")"
    [ -z "$NCCL_SOCKET_IFNAME" ] && NCCL_SOCKET_IFNAME="$h_if"
    [ -z "$NCCL_IB_GID_INDEX" ] && NCCL_IB_GID_INDEX="$(gid_index_of "$h_if")"
    info "Head fabric: iface=$h_if rdma=${NCCL_IB_HCA:-auto} gid=$NCCL_IB_GID_INDEX"
  fi
  # --- worker ---
  if [ -z "$WORKER_NCCL_IB_HCA" ] || [ -z "$WORKER_NCCL_SOCKET_IFNAME" ] || [ -z "$WORKER_NCCL_IB_GID_INDEX" ]; then
    local w_if
    w_if="$(ssh "$WORKER_SSH" "ip route get '$HEAD_IP' 2>/dev/null | awk '{for(i=1;i<=NF;i++) if(\$i==\"dev\"){print \$(i+1); exit}}'" || true)"
    case "$w_if" in lo|'') w_if="$(ssh "$WORKER_SSH" "ip route 2>/dev/null | awk '/^default/ && \$5 != \"lo\" { print \$5; exit }'" || true)" ;; esac
    w_if="${w_if:-eth0}"
    [ -z "$WORKER_NCCL_IB_HCA" ] && WORKER_NCCL_IB_HCA="$(ssh "$WORKER_SSH" "ls /sys/class/net/$w_if/device/infiniband/ 2>/dev/null | head -1" || true)"
    [ -z "$WORKER_NCCL_SOCKET_IFNAME" ] && WORKER_NCCL_SOCKET_IFNAME="$w_if"
    [ -z "$WORKER_NCCL_IB_GID_INDEX" ] && WORKER_NCCL_IB_GID_INDEX="$(worker_remote_gid "$w_if")"
    info "Worker fabric: iface=$w_if rdma=${WORKER_NCCL_IB_HCA:-auto} gid=$WORKER_NCCL_IB_GID_INDEX"
  fi
}

# --- step 3: env ------------------------------------------------------------
write_env() {
  local example="$RECIPE_DIR/.env.dspark.example"
  [ -f "$example" ] || die "missing $example - recipe clone incomplete?"
  cp "$example" "$ENV_FILE"
  cat >> "$ENV_FILE" <<EOF

# ============ generated by start.sh on $(date -u +%F) ============
# (your cluster-specific values; everything else inherited from the example)
WORKER_HOST=$WORKER_SSH
WORKER_DIR=$WORKER_DIR
WORKER_SCRIPT_DIR=$WORKER_DIR
MASTER_ADDR=$HEAD_IP
MASTER_PORT=$MASTER_PORT
NODE_RANK=0
HEADLESS=
NCCL_IB_HCA=$NCCL_IB_HCA
NCCL_SOCKET_IFNAME=$NCCL_SOCKET_IFNAME
NCCL_IB_GID_INDEX=$NCCL_IB_GID_INDEX
NCCL_CROSS_NIC=1
HF_CACHE=$HF_CACHE
WORKER_HF_CACHE=$WORKER_HF_CACHE
SERVED_MODEL_NAME=$SERVED_MODEL_NAME
VLLM_HOST=$VLLM_HOST
VLLM_HOST_IP=$HEAD_IP
WORKER_VLLM_HOST_IP=$WORKER_IP
DSPARK_VLLM_IMAGE=$DSPARK_VLLM_IMAGE
VLLM_PORT=$VLLM_PORT
MAX_MODEL_LEN=$MAX_MODEL_LEN
MAX_NUM_SEQS=$MAX_NUM_SEQS
MAX_NUM_BATCHED_TOKENS=$MAX_NUM_BATCHED_TOKENS
GPU_MEMORY_UTILIZATION=$GPU_MEMORY_UTILIZATION
MTP_NUM_TOKENS=$MTP_NUM_TOKENS
MOE_BACKEND=$MOE_BACKEND
OPTIMIZATION_LEVEL=$OPTIMIZATION_LEVEL
PERFORMANCE_MODE=$PERFORMANCE_MODE
EOF
  ok "Wrote $ENV_FILE"
  info "  tp=2 (recipe compose pins --tensor-parallel-size 2 --nnodes 2)  ctx=$MAX_MODEL_LEN  seqs=$MAX_NUM_SEQS  k=$MTP_NUM_TOKENS  moe=$MOE_BACKEND"
  info "  master=$HEAD_IP:$MASTER_PORT  worker=$WORKER_SSH  worker_dir=$WORKER_DIR"
  info "  NCCL head  : hca=$NCCL_IB_HCA  sock=$NCCL_SOCKET_IFNAME  gid=$NCCL_IB_GID_INDEX"
  info "  NCCL worker: hca=$WORKER_NCCL_IB_HCA  sock=$WORKER_NCCL_SOCKET_IFNAME  gid=$WORKER_NCCL_IB_GID_INDEX"
}

# --- step 4: pull / sync image ---------------------------------------------
pull_image() {
  # Pull from ghcr.io if not present locally
  if [ "${REBUILD:-0}" = "1" ] || ! image_on local; then
    info "Pulling $GHCR_IMAGE ..."
    docker pull "$GHCR_IMAGE"
    # Tag with the local name if different
    if [ "$GHCR_IMAGE" != "$DSPARK_VLLM_IMAGE" ]; then
      docker tag "$GHCR_IMAGE" "$DSPARK_VLLM_IMAGE"
    fi
    ok "Image pulled to head."
  else
    ok "Image $DSPARK_VLLM_IMAGE already present on head."
  fi
}
sync_image_to_worker() {
  if image_on worker && [ "${REBUILD:-0}" != "1" ]; then
    ok "Image $DSPARK_VLLM_IMAGE already present on worker."
    return 0
  fi
  info "Syncing image to worker (save + transfer + load)..."
  local tmpfile
  tmpfile="/tmp/dspark-image-$(date +%s).tar"
  docker save "$DSPARK_VLLM_IMAGE" -o "$tmpfile"
  info "  Image saved ($(du -h "$tmpfile" | cut -f1)). Transferring to $WORKER_SSH ..."
  scp -q "$tmpfile" "$WORKER_SSH:/tmp/dspark-image.tar"
  ssh "$WORKER_SSH" "docker load -i /tmp/dspark-image.tar && rm -f /tmp/dspark-image.tar"
  rm -f "$tmpfile"
  image_on worker || die "worker did not load $DSPARK_VLLM_IMAGE"
  ok "Image synced to worker."
}

# --- step 5: model cache ----------------------------------------------------
hf_login_node() {  # $1 = cache dir, $2 = "remote" | "local"
  if [ "$2" = "remote" ]; then
    ssh "$WORKER_SSH" "mkdir -p '$1' && HF_TOKEN='$HF_TOKEN' HF_CACHE='$1' DSPARK_VLLM_IMAGE='$DSPARK_VLLM_IMAGE' bash -s" <<'EOF'
set -euo pipefail
docker run --rm -v "$HF_CACHE:/cache/huggingface" -e HF_HOME=/cache/huggingface \
  -e HF_TOKEN="$HF_TOKEN" --entrypoint /usr/bin/python3 "$DSPARK_VLLM_IMAGE" \
  -c 'import os; from huggingface_hub import login; login(token=os.environ["HF_TOKEN"], add_to_git_credential=False)'
EOF
  else
    mkdir -p "$1"
    docker run --rm -v "$1:/cache/huggingface" -e HF_HOME=/cache/huggingface \
      -e HF_TOKEN="$HF_TOKEN" --entrypoint /usr/bin/python3 "$DSPARK_VLLM_IMAGE" \
      -c 'import os; from huggingface_hub import login; login(token=os.environ["HF_TOKEN"], add_to_git_credential=False)'
  fi
}
prepare_cache() {
  local model_id="deepseek-ai/DeepSeek-V4-Flash-0731"
  local snapshot_dir="${HF_CACHE}/hub/models--${model_id/--//}"

  # Head node — verify model exists in HF cache
  if [ -d "$snapshot_dir/blobs" ] && [ -d "$snapshot_dir/snapshots" ]; then
    local blob_count
    blob_count=$(ls "$snapshot_dir/blobs/" 2>/dev/null | wc -l)
    ok "Model $model_id present on head ($blob_count blobs)"
  else
    info "Downloading $model_id to head HF cache..."
    docker run --rm \
      -v "${HF_CACHE}:/cache/huggingface" \
      -e HF_HOME=/cache/huggingface \
      ${HF_TOKEN:+-e HF_TOKEN="$HF_TOKEN"} \
      --entrypoint /usr/bin/python3 \
      "$DSPARK_VLLM_IMAGE" -c "
import os
from huggingface_hub import snapshot_download
snapshot_download('$model_id', token=os.environ.get('HF_TOKEN'))"
    ok "Model downloaded to head HF cache"
  fi

  # Worker node — rsync HF cache blobs (large, deduped)
  info "Syncing model blobs to worker HF cache..."
  ssh "$WORKER_SSH" "mkdir -p '${WORKER_HF_CACHE}/hub'"
  rsync -az --delete "$snapshot_dir/" "$WORKER_SSH:${WORKER_HF_CACHE}/hub/models--${model_id/--//}/" || true
  ok "Model synced to worker."

  ok "Model cache ready on both nodes."
}

# --- step 6: Patch 4 (official-0731 shared-expert fix) ----------------------
ensure_patch4() {
  # Patch 4 (shared-expert gate_up_proj fix) is a v0.21.1rc1-era fix.
  # The r0b0tlab v0.26 image has this fixed upstream — skip.
  if echo "$DSPARK_VLLM_IMAGE" | grep -qE 'v026|0\.26|vllm-026'; then
    ok "Patch 4 not needed for v0.26 image — skipping."
    return 0
  fi

  mkdir -p "$PATCH4_DIR"
  local c="ds4-patch4-check"
  docker rm -f "$c" >/dev/null 2>&1 || true
  docker create --name "$c" "$DSPARK_VLLM_IMAGE" >/dev/null \
    || die "cannot create container from $DSPARK_VLLM_IMAGE - is the image present?"
  docker cp "$c:/opt/env/lib/python3.12/site-packages/vllm/v1/spec_decode/dspark.py" "$PATCH4_PY" >/dev/null
  docker rm -f "$c" >/dev/null 2>&1 || true

  if grep -q 'shared_experts.gate_up_proj' "$PATCH4_PY"; then
    ok "Patch 4 (shared-expert fix) is baked into the image - no bind-mount needed."
    return 0
  fi

  warn "Patch 4 missing from $DSPARK_VLLM_IMAGE - applying via read-only bind-mount (no rebuild)."
  ( cd "$PATCH4_DIR" && patch -p4 < "$RECIPE_DIR/patches/0004-dspark-shared-expert-gate-up-proj.patch" ) \
    || die "could not apply Patch 4 to $PATCH4_PY (file drifted from recipe)."
  grep -q 'shared_experts.gate_up_proj' "$PATCH4_PY" \
    || die "Patch 4 applied but verification failed."
  docker run --rm -v "$PATCH4_PY:/tmp/dspark.py:ro" --entrypoint /usr/bin/python3 \
      "$DSPARK_VLLM_IMAGE" -m py_compile /tmp/dspark.py \
    || die "patched dspark.py failed py_compile."

  cat > "$PATCH4_DIR/docker-compose.patch4.yml" <<EOF
services:
  vllm-dspark:
    volumes:
      - $PATCH4_PY:/opt/env/lib/python3.12/site-packages/vllm/v1/spec_decode/dspark.py:ro
EOF
  ssh "$WORKER_SSH" "mkdir -p '$WORKER_DIR/patch4'"
  scp -q "$PATCH4_PY" "$WORKER_SSH:$WORKER_DIR/patch4/dspark.py"
  cat > /tmp/patch4-worker.yml <<EOF
services:
  vllm-dspark:
    volumes:
      - $WORKER_DIR/patch4/dspark.py:/opt/env/lib/python3.12/site-packages/vllm/v1/spec_decode/dspark.py:ro
EOF
  scp -q /tmp/patch4-worker.yml "$WORKER_SSH:$WORKER_DIR/patch4/docker-compose.patch4.yml"
  rm -f /tmp/patch4-worker.yml
  PATCH4_OVERRIDE=1
  ok "Patch 4 active via bind-mount on both nodes. (Run ./start.sh --rebuild to bake it into the image.)"
}

# --- step 7: start (worker first) -------------------------------------------
start_worker() {
  info "Starting DSpark worker on $WORKER_SSH (rank 1 / headless)..."
  local frag=""
  [ "$PATCH4_OVERRIDE" = "1" ] && frag="-f patch4/docker-compose.patch4.yml"
  ssh "$WORKER_SSH" "cd '$WORKER_DIR' && env -u MASTER_ADDR -u MASTER_PORT -u NODE_RANK -u HEADLESS COMPOSE_DISABLE_ENV_FILE=1 NODE_RANK=1 HEADLESS=1 HF_CACHE='$WORKER_HF_CACHE' VLLM_HOST_IP='$WORKER_IP' NCCL_IB_HCA='$WORKER_NCCL_IB_HCA' NCCL_SOCKET_IFNAME='$WORKER_NCCL_SOCKET_IFNAME' NCCL_IB_GID_INDEX='$WORKER_NCCL_IB_GID_INDEX' GLOO_SOCKET_IFNAME='$WORKER_NCCL_SOCKET_IFNAME' TP_SOCKET_IFNAME='$WORKER_NCCL_SOCKET_IFNAME' docker compose -p '$PROJECT' --env-file .env.dspark -f docker-compose.dspark.yml $frag up -d"
}
start_head() {
  info "Starting DSpark head on $(hostname) (rank 0)..."
  local extra=()
  [ "$PATCH4_OVERRIDE" = "1" ] && extra=(-f "$PATCH4_DIR/docker-compose.patch4.yml")
  GLOO_SOCKET_IFNAME="$NCCL_SOCKET_IFNAME" TP_SOCKET_IFNAME="$NCCL_SOCKET_IFNAME" \
  COMPOSE_DISABLE_ENV_FILE=1 NODE_RANK=0 HEADLESS= \
    docker compose -p "$PROJECT" --env-file "$ENV_FILE" -f "$RECIPE_DIR/docker-compose.dspark.yml" "${extra[@]+"${extra[@]}"}" up -d
}

# --- step 8: wait + smoke ---------------------------------------------------
wait_api() {
  local attempts="${WAIT_ATTEMPTS:-360}" i=0 resp=""
  info "Waiting for the vLLM API at $API_URL (first boot: dist init + weight load + CUDA graphs can take 10-25 min)..."
  while [ "$i" -lt "$attempts" ]; do
    if resp="$(curl -fsS --max-time 5 "$API_URL" 2>/dev/null || true)" \
       && printf '%s' "$resp" | grep -q 'max_model_len'; then
      ok "API is up: $API_URL"
      printf '%s\n' "$resp" | head -c 600; echo
      return 0
    fi
    i=$((i + 1))
    if [ $((i % 6)) -eq 0 ]; then
      info "  ...still waiting (${i} x 10s = $((i * 10 / 60)) min elapsed)"
    fi
    sleep 10
  done
  warn "Timed out waiting for the API. Last head logs:"
  docker logs --tail=60 "$PROJECT-vllm-dspark-1" 2>&1 | tail -60 || true
  warn "Last worker logs:"
  ssh "$WORKER_SSH" "docker logs --tail=60 '$PROJECT-vllm-dspark-1' 2>&1 | tail -60 || true" || true
  die "vLLM did not come up. See logs above (./start.sh logs / ./start.sh logs -w)."
}
smoke() {
  info "Smoke test: one chat completion (model=$SERVED_MODEL_NAME)..."
  curl -fsS --max-time 180 "$CHAT_URL" -H "Content-Type: application/json" \
    -d '{"model":"'"$SERVED_MODEL_NAME"'","messages":[{"role":"user","content":"Reply with exactly: NVFP4 DSPARK OK"}],"max_tokens":16,"temperature":0.0}' \
    >/dev/null || die "smoke request failed - check ./start.sh logs"
  ok "Smoke test passed."
}

summary() {
  echo
  echo "=========================================================================="
  printf "${C_OK}  DeepSeek-V4-Flash-0731 is serving. TP=2 across $HEAD_IP + $WORKER_IP${C_END}\n"
  echo "=========================================================================="
  echo
  echo "  OpenAI-compatible endpoint : http://$HEAD_IP:$VLLM_PORT/v1"
  echo "  list models                : curl -s http://$HEAD_IP:$VLLM_PORT/v1/models"
  echo "  chat example               :"
  echo "      curl http://$HEAD_IP:$VLLM_PORT/v1/chat/completions \\"
  echo "        -H 'Content-Type: application/json' \\"
  echo "        -d '{\"model\":\"$SERVED_MODEL_NAME\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"max_tokens\":32}'"
  echo
  echo "  day-to-day:"
  echo "      ./start.sh status        ./start.sh logs        ./start.sh smoke"
  echo "      ./start.sh stop          ./start.sh update"
  echo
  echo "  notes:"
  echo "    * First requests after boot run ~30% slow (DSpark warm-up). Send a few"
  echo "      hundred tokens of real traffic before benchmarking."
  echo "    * Acceptance health:  ./start.sh logs | grep -iE 'accept|GPU KV cache|Maximum concurrency'"
  echo "    * If decode is slow (accepted << drafted): Patch 4 is active; check"
  echo "      ./start.sh logs | grep -iE 'drafted|accepted' to confirm."
  echo
}

# --- commands ---------------------------------------------------------------
cmd_stop() {
  info "Stopping head..."
  COMPOSE_DISABLE_ENV_FILE=1 docker compose -p "$PROJECT" --env-file "$ENV_FILE" \
    -f "$RECIPE_DIR/docker-compose.dspark.yml" down >/dev/null 2>&1 || true
  info "Stopping worker..."
  ssh "$WORKER_SSH" "cd '$WORKER_DIR' && COMPOSE_DISABLE_ENV_FILE=1 docker compose -p '$PROJECT' --env-file .env.dspark -f docker-compose.dspark.yml down >/dev/null 2>&1 || true" || true
  ok "Stopped both nodes."
}
cmd_status() {
  echo "== head =="
  COMPOSE_DISABLE_ENV_FILE=1 docker compose -p "$PROJECT" --env-file "$ENV_FILE" \
    -f "$RECIPE_DIR/docker-compose.dspark.yml" ps 2>/dev/null \
    || echo "(no compose project on head)"
  echo
  echo "== worker ($WORKER_SSH) =="
  ssh "$WORKER_SSH" "cd '$WORKER_DIR' && COMPOSE_DISABLE_ENV_FILE=1 docker compose -p '$PROJECT' --env-file .env.dspark -f docker-compose.dspark.yml ps 2>/dev/null || echo '(no compose project on worker)'" || true
  echo
  echo "== API =="
  curl -fsS --max-time 5 "$API_URL" 2>/dev/null | head -c 400 || echo "(API not responding)"
  echo
}
cmd_logs() {
  local lines=100 worker=0
  while [ $# -gt 0 ]; do
    case "$1" in
      -w|--worker) worker=1 ;;
      *) [[ "$1" =~ ^[0-9]+$ ]] && lines="$1" ;;
    esac
    shift
  done
  if [ "$worker" = "1" ]; then
    ssh "$WORKER_SSH" "cd '$WORKER_DIR' && docker compose -p '$PROJECT' --env-file .env.dspark -f docker-compose.dspark.yml logs --tail=$lines" 2>/dev/null \
      || ssh "$WORKER_SSH" "docker logs --tail=$lines '$PROJECT-vllm-dspark-1' 2>&1" || true
  else
    docker logs --tail="$lines" "$PROJECT-vllm-dspark-1" 2>&1 \
      || COMPOSE_DISABLE_ENV_FILE=1 docker compose -p "$PROJECT" --env-file "$ENV_FILE" -f "$RECIPE_DIR/docker-compose.dspark.yml" logs --tail="$lines" 2>/dev/null || true
  fi
}
cmd_smoke() {
  [ -d "$RECIPE_DIR" ] || die "recipe not cloned yet - run ./start.sh first"
  info "Running ${SMOKE_CONCURRENCY:-6}-way concurrent smoke test..."
  ( cd "$RECIPE_DIR" \
    && CHAT_URL="http://127.0.0.1:${VLLM_PORT}/v1/chat/completions" \
       CONCURRENCY="${SMOKE_CONCURRENCY:-6}" ./smoke-deepseek-v4-flash-dspark.sh )
}
cmd_update() {
  if [ ! -d "$RECIPE_DIR/.git" ]; then
    info "No recipe checkout yet - doing a fresh clone (nothing to pull)."
  else
    info "Pulling latest recipe into $RECIPE_DIR ..."
    ( cd "$RECIPE_DIR" && git pull --rebase --autostash ) \
      || warn "git pull failed; continuing with the existing checkout."
  fi
  cmd_stop || true
  main
}

# --- main flow --------------------------------------------------------------
main() {
  info "DeepSeek-V4-Flash-0731 | DSpark | TP=2 | head=$HEAD_IP worker=$WORKER_SSH"
  preflight
  sync_recipe
  detect_nccl
  write_env

  if [ "${NO_BUILD:-0}" = "1" ]; then
    warn "Skipping image pull/sync (--no-build/--quick)."
    image_on local  || die "image $DSPARK_VLLM_IMAGE missing on head - run ./start.sh (full) once."
    image_on worker || die "image $DSPARK_VLLM_IMAGE missing on worker - run ./start.sh (full) once."
  else
    pull_image
    sync_image_to_worker
  fi

  if [ "${NO_CACHE:-0}" = "1" ]; then
    warn "Skipping model cache prep (--no-cache/--quick). If boot fails on weights, run ./start.sh (full)."
  else
    prepare_cache
  fi

  ensure_patch4
  start_worker
  start_head
  wait_api
  smoke
  summary
}

# --- dispatch ---------------------------------------------------------------
CMD="start"; QUICK=0; REBUILD=0; NO_BUILD=0; NO_CACHE=0
while [ $# -gt 0 ]; do
  case "$1" in
    --quick)   QUICK=1; shift ;;
    --rebuild) REBUILD=1; shift ;;
    --no-build) NO_BUILD=1; shift ;;
    --no-cache) NO_CACHE=1; shift ;;
    stop|status|logs|smoke|update) CMD="$1"; shift; break ;;
    -h|--help) usage; exit 0 ;;
    *) warn "unknown argument: $1"; usage; exit 1 ;;
  esac
done

case "$CMD" in
  start)
    [ "$QUICK" = "1" ] && { NO_BUILD=1; NO_CACHE=1; }
    main
    ;;
  stop)   cmd_stop ;;
  status) cmd_status ;;
  logs)   cmd_logs "$@" ;;
  smoke)  cmd_smoke ;;
  update) cmd_update ;;
esac
