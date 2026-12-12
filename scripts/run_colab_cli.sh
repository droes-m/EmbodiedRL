#!/usr/bin/env bash
# 1-command Google Colab Pro launcher using `google-colab-cli` from your local macOS terminal.
# Automatically provisions GPU, uploads repo, runs Linux seccomp/EGL tests + CUDA training,
# downloads results & 3D GIFs directly into local ./runs/ (for your live dashboard), and
# GUARANTEES `colab stop` via trap so zero idle Compute Units are ever burned.
#
# Examples:
#   ./scripts/run_colab_cli.sh                     # Safe 1-step L4 dry-run (~0.2 CUs, ~4 min)
#   ./scripts/run_colab_cli.sh --full              # 60-step L4 run with Qwen/Qwen3-4B BF16 (~5 CUs)
#   ./scripts/run_colab_cli.sh --full --gpu A100 --model Qwen/Qwen3.5-4B --use-vllm

set -euo pipefail

GPU="L4"
MODEL="Qwen/Qwen3-4B"
STEPS="60"
GROUP_SIZE="8"
TURNS="3"
REWARD_MODE="shaped"
DRY_RUN="1"
USE_VLLM="0"
RUN_TESTS="1"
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
    --skip-tests) RUN_TESTS="0"; shift ;;
    --name) RUN_NAME="$2"; shift 2 ;;
    --session) SESSION="$2"; shift 2 ;;
    -h|--help)
      sed -n '2,12p' "$0"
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

SRC_TAR="/tmp/embodied_rl_src.tar.gz"
OUT_TAR="/tmp/embodied_run_out.tar.gz"
rm -f "$SRC_TAR" "$OUT_TAR"
git archive --format=tar.gz -o "$SRC_TAR" HEAD

cleanup() {
  echo ""
  echo "[CU Guard] Stopping Colab session '$SESSION'..."
  "$COLAB_BIN" stop -s "$SESSION" || true
  "$COLAB_BIN" usage || true
}
trap cleanup EXIT INT TERM

echo "=== Provisioning Colab $GPU (session=$SESSION, dry_run=$DRY_RUN, model=$MODEL) ==="
"$COLAB_BIN" new -s "$SESSION" --gpu "$GPU"

echo "=== Uploading clean repo archive ($(du -h "$SRC_TAR" | awk '{print $1}')) ==="
"$COLAB_BIN" upload -s "$SESSION" "$SRC_TAR" /content/embodied_rl_src.tar.gz

echo "=== Executing remote job on $GPU ==="
"$COLAB_BIN" exec -s "$SESSION" \
  --timeout 0 \
  --env "EMBODIED_MODEL=$MODEL" \
  --env "EMBODIED_RUN_NAME=$RUN_NAME" \
  --env "EMBODIED_STEPS=$STEPS" \
  --env "EMBODIED_GROUP_SIZE=$GROUP_SIZE" \
  --env "EMBODIED_TURNS=$TURNS" \
  --env "EMBODIED_REWARD_MODE=$REWARD_MODE" \
  --env "EMBODIED_DRY_RUN=$DRY_RUN" \
  --env "EMBODIED_USE_VLLM=$USE_VLLM" \
  --env "EMBODIED_RUN_TESTS=$RUN_TESTS" \
  -f scripts/colab_remote_job.py

echo "=== Downloading run artifacts & 3D GIFs to local ./runs/ ==="
mkdir -p runs
"$COLAB_BIN" download -s "$SESSION" /content/embodied_run_out.tar.gz "$OUT_TAR"
tar -xzf "$OUT_TAR" -C runs/
rm -f "$OUT_TAR"
echo "Done! Inspect results & 3D GIFs in your local dashboard: http://127.0.0.1:8768"
