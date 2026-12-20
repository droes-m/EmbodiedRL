#!/usr/bin/env bash
# 1-command Google Colab Pro L4 runner for Gate B1 Week 2 (google-colab-cli 0.8.1+ syntax).
#
# Safety guarantees:
#   - Uses verified `colab new -s`, `colab upload -s`, `colab exec -s --timeout ... -f`,
#     `colab download -s`, and `colab stop -s` syntax matching `scripts/run_colab_cli.sh`.
#   - Hard wall-clock runtime guard (`--max-runtime`, default 1800s = 30 min) enforced both in
#     `colab exec --timeout` AND inside `scripts/colab_b1_smoke_job.py` per-stage timeouts.
#   - Always rescues diagnostic reports (`b1_smoke_reports.tar.gz`) before stopping the VM,
#     even on remote failure.
#   - Explicit CU Guard stop verification (retries once; fails loudly if stop fails — never silent!).
#
# Usage:
#   caffeinate -i ./scripts/run_b1_colab_smoke.sh --probe-only   # V-JEPA 2.1 5-intervention probe only
#   caffeinate -i ./scripts/run_b1_colab_smoke.sh                # Full Week 2 probe + B1.1 & B1.2 smoke

set -euo pipefail

GPU="L4"
SESSION="embodied_b1"
RUN_TESTS="1"
RUN_SMOKE="1"
SMOKE_VARIANTS="b1.1 b1.2"
PROBE_MODES="full repeat_last repeat_first shuffle_frames reverse_frames"
MAX_RUNTIME_S="1800"
COLAB_BIN="${COLAB_BIN:-colab}"
OUT_DIR="runs/b1"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --gpu) GPU="$2"; shift 2 ;;
    --session) SESSION="$2"; shift 2 ;;
    --skip-tests) RUN_TESTS="0"; shift ;;
    --probe-only) RUN_SMOKE="0"; shift ;;
    --variants) SMOKE_VARIANTS="$2"; shift 2 ;;
    --modes) PROBE_MODES="$2"; shift 2 ;;
    --max-runtime) MAX_RUNTIME_S="$2"; shift 2 ;;
    --out-dir) OUT_DIR="$2"; shift 2 ;;
    --colab-bin) COLAB_BIN="$2"; shift 2 ;;
    *) echo "Unknown arg: $1" >&2; exit 1 ;;
  esac
done

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO_ROOT"

if ! command -v "$COLAB_BIN" >/dev/null 2>&1; then
  echo "Error: '$COLAB_BIN' CLI not found. Install with: uv tool install google-colab-cli" >&2
  exit 1
fi

# shellcheck source=scripts/_check_colab_account.sh
source "$REPO_ROOT/scripts/_check_colab_account.sh"
_load_and_verify_colab_account "$REPO_ROOT" "$COLAB_BIN"

mkdir -p "$OUT_DIR"
LOG_FILE="$OUT_DIR/colab_b1_smoke.log"
TARBALL="/tmp/embodied_rl_b1_src_${SESSION}_$$.tar.gz"
OUT_TAR="/tmp/b1_smoke_reports_${SESSION}_$$.tar.gz"
SESSION_ACTIVE="0"
REPORTS_DOWNLOADED="0"

download_reports() {
  if [[ "$SESSION_ACTIVE" != "1" || "$REPORTS_DOWNLOADED" == "1" ]]; then
    return 0
  fi
  echo "=== Downloading Gate B1 reports -> $OUT_DIR/ ==="
  if "$COLAB_BIN" download -s "$SESSION" /content/b1_smoke_reports.tar.gz "$OUT_TAR"; then
    tar -xzf "$OUT_TAR" -C "$OUT_DIR" || return 1
    rm -f "$OUT_TAR"
    REPORTS_DOWNLOADED="1"
    echo "Extracted reports into $OUT_DIR/b1_smoke_reports/"
  else
    echo "[ERROR] Failed to retrieve Gate B1 reports." >&2
    return 1
  fi
}

cleanup() {
  local orig_rc=$?
  set +e
  rm -f "$TARBALL" "$OUT_TAR"
  if [[ "$SESSION_ACTIVE" == "1" ]]; then
    download_reports
    echo ""
    echo "[CU Guard] Stopping Colab session '$SESSION'..."
    local stop_ok=0
    for stop_try in 1 2; do
      if "$COLAB_BIN" stop -s "$SESSION"; then
        stop_ok=1
        break
      fi
      echo "[CU Guard] Stop attempt $stop_try failed; retrying in 3s..." >&2
      sleep 3
    done
    if [[ "$stop_ok" != "1" ]]; then
      echo "[CU GUARD ERROR] FAILED TO STOP COLAB SESSION '$SESSION'! Run manually: $COLAB_BIN stop -s $SESSION" >&2
      "$COLAB_BIN" usage >&2 || true
      exit 99
    fi
    SESSION_ACTIVE="0"
    echo "[CU Guard] Verified session '$SESSION' stopped."
    "$COLAB_BIN" usage || true
  fi
  exit "$orig_rc"
}
trap cleanup EXIT INT TERM

# Create clean source archive with explicit repo-relative paths (no leading `./`)
rm -f "$TARBALL"
COPYFILE_DISABLE=1 tar -czf "$TARBALL" \
  --exclude=".git" \
  --exclude=".venv" \
  --exclude="__pycache__" \
  --exclude=".pytest_cache" \
  --exclude="runs" \
  --exclude="data" \
  --exclude="*.pyc" \
  --exclude="*.safetensors" \
  pyproject.toml RESEARCH.md configs scripts src tests

echo "=== Provisioning Colab $GPU (session=$SESSION, tests=$RUN_TESTS, smoke=$RUN_SMOKE, max_runtime=${MAX_RUNTIME_S}s) ==="
PROV_OK=0
for attempt in 1 2 3 4 5; do
  if "$COLAB_BIN" new -s "$SESSION" --gpu "$GPU"; then
    PROV_OK=1
    SESSION_ACTIVE="1"
    break
  fi
  if [[ "$attempt" -lt 5 ]]; then
    echo "[Retry $attempt/5] Colab $GPU allocation failed; retrying in 20s..." >&2
    sleep 20
  fi
done
if [[ "$PROV_OK" != "1" ]]; then
  echo "[ERROR] Could not allocate Colab $GPU after 5 attempts." >&2
  exit 1
fi
sleep 5

echo "=== Uploading repo archive ($(du -h "$TARBALL" | awk '{print $1}')) ==="
"$COLAB_BIN" upload -s "$SESSION" "$TARBALL" /content/embodied_rl_src.tar.gz

ENV_ARGS=(
  --env "B1_RUN_TESTS=$RUN_TESTS"
  --env "B1_RUN_SMOKE=$RUN_SMOKE"
  --env "B1_SMOKE_VARIANTS=$SMOKE_VARIANTS"
  --env "B1_PROBE_MODES=$PROBE_MODES"
  --env "B1_MAX_RUNTIME_S=$MAX_RUNTIME_S"
)
# The CLI stores --env values in its history. Never include credentials here.

# Add 60s buffer to outer CLI timeout so inner Python runtime guard packs reports cleanly first
EXEC_TIMEOUT=$((MAX_RUNTIME_S + 60))
echo "=== Executing Gate B1 Week 2 job on $GPU (timeout=${EXEC_TIMEOUT}s, log: $LOG_FILE) ==="

EXEC_OK=0
for exec_attempt in 1 2; do
  : > "$LOG_FILE"
  set +e
  "$COLAB_BIN" exec -s "$SESSION" \
    --timeout "$EXEC_TIMEOUT" \
    "${ENV_ARGS[@]}" \
    -f scripts/colab_b1_smoke_job.py 2>&1 | tee "$LOG_FILE"
  EXEC_RC="${PIPESTATUS[0]}"
  set -e
  if [[ "$EXEC_RC" -eq 0 ]]; then
    EXEC_OK=1
    break
  fi
  if [[ "$exec_attempt" -eq 1 ]] && { [[ ! -s "$LOG_FILE" ]] || { grep -q "Connection was lost" "$LOG_FILE" && ! grep -q "\[remote-b1\]" "$LOG_FILE"; }; }; then
    echo "[Retry] Initial colab exec handshake dropped before remote job started; retrying once in 6s..." >&2
    sleep 6
    continue
  fi
  exit "$EXEC_RC"
done
if [[ "$EXEC_OK" != "1" ]]; then
  exit 1
fi

download_reports
