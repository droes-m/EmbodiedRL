#!/usr/bin/env bash
# 1-command Google Colab Pro launcher using `google-colab-cli` from your local macOS terminal.
# Features:
#   - Live local log capture (`runs/<name>_colab.log`) so logs are always inspectable locally
#   - Preemption/Ctrl+C rescue trap: downloads latest checkpoint tarball BEFORE stopping VM
#   - Guaranteed `colab stop` in cleanup trap so zero idle Compute Units are ever burned
#   - Fast cold-start (`--reuse` reuses an existing warm session; forwards `HF_TOKEN` if set)
#
# Examples:
#   ./scripts/run_colab_cli.sh --skip-tests                             # 1-step L4 dry-run (~0.1 CUs)
#   ./scripts/run_colab_cli.sh --skip-tests --use-vllm                  # 1-step L4 + FP8 vLLM dry-run
#   ./scripts/run_colab_cli.sh --full --skip-tests --use-vllm           # 60-step L4 + vLLM (~3.2 CUs!)
#   ./scripts/run_colab_cli.sh --full --gpu A100 --skip-tests --use-vllm # 60-step A100 (~35 min, ~7 CUs!)

set -euo pipefail

GPU="L4"
MODEL="Qwen/Qwen3-4B"
STEPS="60"
GROUP_SIZE="8"
TURNS="3"
REWARD_MODE="shaped"
DRY_RUN="1"
USE_VLLM="0"
VLLM_QUANT="auto"
RUN_TESTS="1"
REUSE="0"
KEEP_ALIVE="0"
RUN_NAME="colab_3d_t3_curr"
SESSION="embodied_cli"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --full) DRY_RUN="0"; shift ;;
    --dry-run) DRY_RUN="1"; shift ;;
    --gpu) GPU="$2"; shift 2 ;;
    --model) MODEL="$2"; shift 2 ;;
    --steps) STEPS="$2"; shift 2 ;;
    --group-size) GROUP_SIZE="$2"; shift 2 ;;
    --turns) TURNS="$2"; shift 2 ;;
    --reward-mode) REWARD_MODE="$2"; shift 2 ;;
    --use-vllm) USE_VLLM="1"; shift ;;
    --vllm-quant) VLLM_QUANT="$2"; shift 2 ;;
    --skip-tests) RUN_TESTS="0"; shift ;;
    --reuse) REUSE="1"; shift ;;
    --keep-alive) KEEP_ALIVE="1"; shift ;;
    --name) RUN_NAME="$2"; shift 2 ;;
    --session) SESSION="$2"; shift 2 ;;
    -h|--help)
      sed -n '2,15p' "$0"
      exit 0
      ;;
    *) echo "Unknown flag: $1" >&2; exit 1 ;;
  esac
done

COLAB_BIN="$(command -v colab || echo "$HOME/.local/bin/colab")"
if [[ ! -x "$COLAB_BIN" ]]; then
  echo "Error: google-colab-cli not found. Install with: uv tool install google-colab-cli" >&2
  exit 1
fi

REPO_ROOT="$(git rev-parse --show-toplevel)"
cd "$REPO_ROOT"
mkdir -p runs

SRC_TAR="/tmp/embodied_rl_src.tar.gz"
OUT_TAR="/tmp/embodied_run_out.tar.gz"
LIVE_LOG="runs/${RUN_NAME}_colab.log"
rm -f "$SRC_TAR" "$OUT_TAR"
git archive --format=tar.gz -o "$SRC_TAR" HEAD

DOWNLOADED=0
SYNC_PID=""

download_artifacts() {
  if [[ "$DOWNLOADED" == "1" ]]; then
    return 0
  fi
  echo "=== Downloading run artifacts & 3D GIFs to local ./runs/ ==="
  if "$COLAB_BIN" download -s "$SESSION" /content/embodied_run_out.tar.gz "$OUT_TAR" 2>/dev/null; then
    tar -xzf "$OUT_TAR" -C runs/
    rm -f "$OUT_TAR"
    DOWNLOADED=1
    echo "Saved run into ./runs/ — inspect in local dashboard: http://127.0.0.1:8768"
  fi
}

sync_live_dashboard() {
  local tmp_sync="/tmp/embodied_live_sync_${SESSION}.tar.gz"
  while true; do
    sleep 15
    if "$COLAB_BIN" download -s "$SESSION" /content/embodied_live_sync.tar.gz "$tmp_sync" >/dev/null 2>&1; then
      tar -xzf "$tmp_sync" -C runs/ 2>/dev/null || true
      rm -f "$tmp_sync"
    fi
  done
}

cleanup() {
  echo ""
  if [[ -n "$SYNC_PID" ]]; then
    kill "$SYNC_PID" 2>/dev/null || true
    wait "$SYNC_PID" 2>/dev/null || true
  fi
  # Rescue any periodic checkpoint tarball BEFORE releasing the VM
  download_artifacts || true
  if [[ "$KEEP_ALIVE" == "0" ]]; then
    echo "[CU Guard] Stopping Colab session '$SESSION'..."
    "$COLAB_BIN" stop -s "$SESSION" || true
  else
    echo "[Notice] --keep-alive set: leaving '$SESSION' running (remember: colab stop -s $SESSION)"
  fi
  "$COLAB_BIN" usage || true
}
trap cleanup EXIT INT TERM

if [[ "$REUSE" == "1" ]] && "$COLAB_BIN" status -s "$SESSION" >/dev/null 2>&1; then
  echo "=== Reusing warm Colab session '$SESSION' ==="
else
  echo "=== Provisioning Colab $GPU (session=$SESSION, dry_run=$DRY_RUN, model=$MODEL, vllm=$USE_VLLM/$VLLM_QUANT) ==="
  "$COLAB_BIN" new -s "$SESSION" --gpu "$GPU"
fi

echo "=== Uploading clean repo archive ($(du -h "$SRC_TAR" | awk '{print $1}')) ==="
"$COLAB_BIN" upload -s "$SESSION" "$SRC_TAR" /content/embodied_rl_src.tar.gz

ENV_ARGS=(
  --env "EMBODIED_MODEL=$MODEL"
  --env "EMBODIED_RUN_NAME=$RUN_NAME"
  --env "EMBODIED_STEPS=$STEPS"
  --env "EMBODIED_GROUP_SIZE=$GROUP_SIZE"
  --env "EMBODIED_TURNS=$TURNS"
  --env "EMBODIED_REWARD_MODE=$REWARD_MODE"
  --env "EMBODIED_DRY_RUN=$DRY_RUN"
  --env "EMBODIED_USE_VLLM=$USE_VLLM"
  --env "EMBODIED_VLLM_QUANT=$VLLM_QUANT"
  --env "EMBODIED_RUN_TESTS=$RUN_TESTS"
)
if [[ -n "${HF_TOKEN:-}" ]]; then
  ENV_ARGS+=(--env "HF_TOKEN=$HF_TOKEN")
fi

echo "=== Starting 15s live dashboard sync -> http://127.0.0.1:8768 ==="
sync_live_dashboard &
SYNC_PID=$!

echo "=== Executing remote job on $GPU (live log: $LIVE_LOG) ==="
"$COLAB_BIN" exec -s "$SESSION" \
  --timeout 0 \
  "${ENV_ARGS[@]}" \
  -f scripts/colab_remote_job.py | tee "$LIVE_LOG"

download_artifacts
