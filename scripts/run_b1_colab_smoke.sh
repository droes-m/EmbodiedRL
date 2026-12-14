#!/usr/bin/env bash
# 1-command Google Colab Pro L4 runner for Gate B1 Week 2:
#   - Runs all Gate B1 unit tests (including PyTorch CUDA tests!)
#   - Collects 70 ms dev split (384x384 RGB)
#   - Encodes frozen V-JEPA 2.1 (full + repeat_last) in isolated process
#   - Runs V-JEPA 2.1 motion/speed/rotation/action probes
#   - Runs B1.1 & B1.2 Technical Coupling Smoke Tests on pristine Qwen3-4B
#   - Downloads reports to ./runs/b1/ and ALWAYS stops Colab VM via CU Guard trap.
#
# Usage:
#   caffeinate -i ./scripts/run_b1_colab_smoke.sh              # Full Week 2 L4 verification (~2-4 CU)
#   caffeinate -i ./scripts/run_b1_colab_smoke.sh --probe-only # V-JEPA 2.1 70 ms probe only (~1 CU)

set -euo pipefail

GPU="L4"
SESSION="embodied_b1"
RUN_TESTS="1"
RUN_SMOKE="1"
SMOKE_VARIANTS="b1.1 b1.2"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --gpu) GPU="$2"; shift 2 ;;
    --session) SESSION="$2"; shift 2 ;;
    --skip-tests) RUN_TESTS="0"; shift ;;
    --probe-only) RUN_SMOKE="0"; shift ;;
    --variants) SMOKE_VARIANTS="$2"; shift 2 ;;
    *) echo "Unknown arg: $1" >&2; exit 1 ;;
  esac
done

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO_ROOT"

if ! command -v colab >/dev/null 2>&1; then
  echo "Error: 'colab' CLI not found. Install with: uv tool install google-colab-cli" >&2
  exit 1
fi

cleanup() {
  echo ""
  echo "[CU Guard] Stopping Colab session '$SESSION'..."
  colab sessions stop "$SESSION" >/dev/null 2>&1 || true
  colab usage || true
}
trap cleanup EXIT

TARBALL="/tmp/embodied_rl_b1_src.tar.gz"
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
  .

echo "=== Provisioning Colab $GPU (session=$SESSION, tests=$RUN_TESTS, smoke=$RUN_SMOKE) ==="
colab sessions stop "$SESSION" >/dev/null 2>&1 || true
for attempt in 1 2 3 4 5; do
  if colab sessions create "$SESSION" --gpu "$GPU"; then
    break
  fi
  if [[ "$attempt" -eq 5 ]]; then
    echo "[ERROR] Could not allocate Colab $GPU after 5 attempts." >&2
    exit 1
  fi
  echo "[Retry $attempt/5] Waiting 20s before retrying allocation..."
  sleep 20
done
sleep 3

echo "=== Uploading repo archive ($(du -h "$TARBALL" | awk '{print $1}')) ==="
colab files upload "$TARBALL" /content/embodied_rl_src.tar.gz -s "$SESSION"

mkdir -p runs/b1
LOG_FILE="runs/b1/colab_b1_smoke.log"
echo "=== Executing Gate B1 Week 2 job on $GPU (log: $LOG_FILE) ==="

RUNNER_PY="/tmp/b1_smoke_runner.py"
cat > "$RUNNER_PY" <<EOF
import os, runpy
os.environ["B1_RUN_TESTS"] = "$RUN_TESTS"
os.environ["B1_RUN_SMOKE"] = "$RUN_SMOKE"
os.environ["B1_SMOKE_VARIANTS"] = "$SMOKE_VARIANTS"
import subprocess
subprocess.run(["tar", "-xzf", "/content/embodied_rl_src.tar.gz", "-C", "/content", "scripts/colab_b1_smoke_job.py"], check=True)
runpy.run_path("/content/scripts/colab_b1_smoke_job.py", run_name="__main__")
EOF

colab exec --session "$SESSION" --file "$RUNNER_PY" 2>&1 | tee "$LOG_FILE"

echo ""
echo "=== Downloading Gate B1 Week 2 reports -> ./runs/b1/ ==="
if colab files download /content/b1_smoke_reports.tar.gz /tmp/b1_smoke_reports.tar.gz -s "$SESSION"; then
  tar -xzf /tmp/b1_smoke_reports.tar.gz -C runs/b1/
  echo "Extracted reports into runs/b1/b1_smoke_reports/"
fi
