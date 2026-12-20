#!/usr/bin/env bash
# 1-command Google Colab Pro launcher using `google-colab-cli` from your local macOS terminal.
#
# Modes:
#   Default (attached): Streams live logs, syncs local dashboard every 15s, downloads artifacts & stops VM on exit.
#   --detach          : Starts training in the background on the Colab VM and exits immediately (safe to close lid!).
#   --detach --drive  : Mounts Google Drive, mirrors every checkpoint + final archive to Drive, AND auto-unassigns
#                       the Colab VM upon completion (0 idle Compute Units burned overnight!).
#   --status          : Checks a detached session's status/log, syncs dashboard, prints CU usage (does NOT stop VM).
#   --tail            : Polls a detached session every 15s (live log + dashboard sync). Ctrl+C leaves VM running.
#   --fetch           : Downloads final tarball + remote log from a detached session into ./runs/ and stops the VM.
#
# Examples:
#   ./scripts/run_colab_cli.sh --skip-tests --use-vllm                                   # 1-step L4 dry-run (~0.1 CUs)
#   ./scripts/run_colab_cli.sh --full --skip-tests --use-vllm --steps 40 --name run1     # Attached 40-step L4 run
#   ./scripts/run_colab_cli.sh --full --skip-tests --use-vllm --steps 40 --name run1 --detach --drive
#   ./scripts/run_colab_cli.sh --status --session embodied_cli                           # Check detached run
#   ./scripts/run_colab_cli.sh --tail --session embodied_cli                             # Follow detached run
#   ./scripts/run_colab_cli.sh --fetch --session embodied_cli                            # Download & stop VM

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
DETACH="0"
USE_DRIVE="0"
AUTO_STOP="auto"
DRIVE_DIR="/content/drive/MyDrive/EmbodiedRL_runs"
ACTION="run"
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
    --detach) DETACH="1"; shift ;;
    --drive) USE_DRIVE="1"; shift ;;
    --drive-dir) DRIVE_DIR="$2"; USE_DRIVE="1"; shift 2 ;;
    --no-auto-stop) AUTO_STOP="0"; shift ;;
    --status) ACTION="status"; shift ;;
    --tail) ACTION="tail"; shift ;;
    --fetch) ACTION="fetch"; shift ;;
    --name) RUN_NAME="$2"; shift 2 ;;
    --session) SESSION="$2"; shift 2 ;;
    -h|--help)
      sed -n '2,20p' "$0"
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

# shellcheck source=scripts/_check_colab_account.sh
source "$REPO_ROOT/scripts/_check_colab_account.sh"
_load_and_verify_colab_account "$REPO_ROOT" "$COLAB_BIN"

LIVE_LOG="runs/${RUN_NAME}_colab.log"
OUT_TAR="/tmp/embodied_run_out_${SESSION}.tar.gz"
TMP_SYNC="/tmp/embodied_live_sync_${SESSION}.tar.gz"
TMP_STATUS="/tmp/embodied_remote_status_${SESSION}.txt"
TMP_LOG="/tmp/embodied_remote_log_${SESSION}.log"

pull_live_sync_once() {
  if "$COLAB_BIN" download -s "$SESSION" /content/embodied_live_sync.tar.gz "$TMP_SYNC" >/dev/null 2>&1; then
    tar -xzf "$TMP_SYNC" -C runs/ 2>/dev/null || true
    rm -f "$TMP_SYNC"
    return 0
  fi
  return 1
}

pull_remote_status_and_log() {
  local status_line="(status file not written yet)"
  if "$COLAB_BIN" download -s "$SESSION" /content/embodied_remote.status "$TMP_STATUS" >/dev/null 2>&1; then
    status_line="$(cat "$TMP_STATUS")"
    rm -f "$TMP_STATUS"
  fi
  echo "Remote status: $status_line"
  if "$COLAB_BIN" download -s "$SESSION" /content/embodied_remote.log "$TMP_LOG" >/dev/null 2>&1; then
    cp "$TMP_LOG" "$LIVE_LOG"
    rm -f "$TMP_LOG"
    echo "--- Last 25 lines ($LIVE_LOG) ---"
    tail -n 25 "$LIVE_LOG"
  else
    echo "(Remote log /content/embodied_remote.log not available yet)"
  fi
}

# ── Detached management actions: --status / --tail / --fetch ───────────────────
if [[ "$ACTION" == "status" ]]; then
  echo "=== Colab Session '$SESSION' Status ==="
  "$COLAB_BIN" status -s "$SESSION" || true
  if pull_live_sync_once; then
    echo "[Dashboard] Synced latest metrics & GIFs into ./runs/ (http://127.0.0.1:8768)"
  fi
  pull_remote_status_and_log
  echo ""
  "$COLAB_BIN" usage || true
  exit 0
fi

if [[ "$ACTION" == "tail" ]]; then
  echo "=== Following detached Colab session '$SESSION' (Ctrl+C exits monitor ONLY; VM keeps running) ==="
  trap 'echo ""; echo "[tail] Detached monitor stopped. Remote VM keeps running (use --fetch to download & stop)."; exit 0' INT TERM
  LAST_LINES=0
  while true; do
    pull_live_sync_once || true
    if "$COLAB_BIN" download -s "$SESSION" /content/embodied_remote.log "$TMP_LOG" >/dev/null 2>&1; then
      cp "$TMP_LOG" "$LIVE_LOG"
      rm -f "$TMP_LOG"
      CUR_LINES="$(wc -l < "$LIVE_LOG" | tr -d ' ')"
      if [[ "$CUR_LINES" -gt "$LAST_LINES" ]]; then
        sed -n "$((LAST_LINES + 1)),${CUR_LINES}p" "$LIVE_LOG"
        LAST_LINES="$CUR_LINES"
      fi
    fi
    if "$COLAB_BIN" download -s "$SESSION" /content/embodied_remote.status "$TMP_STATUS" >/dev/null 2>&1; then
      ST="$(cat "$TMP_STATUS")"
      rm -f "$TMP_STATUS"
      if [[ "$ST" == DONE* || "$ST" == FAILED* ]]; then
        echo ""
        echo "=== Remote job finished: $ST ==="
        echo "Run: ./scripts/run_colab_cli.sh --fetch --session $SESSION --name $RUN_NAME"
        exit 0
      fi
    fi
    sleep 15
  done
fi

if [[ "$ACTION" == "fetch" ]]; then
  echo "=== Fetching artifacts from Colab session '$SESSION' ==="
  if "$COLAB_BIN" download -s "$SESSION" /content/embodied_remote.log "$TMP_LOG" >/dev/null 2>&1; then
    cp "$TMP_LOG" "$LIVE_LOG"
    rm -f "$TMP_LOG"
    echo "Saved remote log -> $LIVE_LOG"
  fi
  if "$COLAB_BIN" download -s "$SESSION" /content/embodied_run_out.tar.gz "$OUT_TAR" 2>/dev/null; then
    tar -xzf "$OUT_TAR" -C runs/
    rm -f "$OUT_TAR"
    echo "Saved run archive into ./runs/ — inspect in local dashboard: http://127.0.0.1:8768"
  elif pull_live_sync_once; then
    echo "Downloaded live-sync metrics/GIFs into ./runs/ (full archive not present yet)."
  else
    echo "Warning: No run archive found on '$SESSION' (if --drive was used, check Google Drive)."
  fi
  if [[ "$KEEP_ALIVE" == "0" ]]; then
    echo "[CU Guard] Stopping Colab session '$SESSION'..."
    "$COLAB_BIN" stop -s "$SESSION" || true
  fi
  "$COLAB_BIN" usage || true
  exit 0
fi

# ── Standard / Detached launch ────────────────────────────────────────────────
SRC_TAR="/tmp/embodied_rl_src.tar.gz"
rm -f "$SRC_TAR" "$OUT_TAR"
git archive --format=tar.gz -o "$SRC_TAR" HEAD

DOWNLOADED=0
SYNC_PID=""
DETACH_LAUNCHED=0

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
  while true; do
    sleep 15
    pull_live_sync_once || true
  done
}

cleanup() {
  echo ""
  if [[ -n "$SYNC_PID" ]]; then
    kill "$SYNC_PID" 2>/dev/null || true
    wait "$SYNC_PID" 2>/dev/null || true
  fi
  if [[ "$DETACH" == "1" && "$DETACH_LAUNCHED" == "1" ]]; then
    # Remote worker started cleanly; intentionally leave VM running!
    return 0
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
  echo "=== Provisioning Colab $GPU (session=$SESSION, dry_run=$DRY_RUN, model=$MODEL, vllm=$USE_VLLM/$VLLM_QUANT, detach=$DETACH, drive=$USE_DRIVE) ==="
  PROV_OK=0
  for attempt in 1 2 3 4 5; do
    if "$COLAB_BIN" new -s "$SESSION" --gpu "$GPU"; then
      PROV_OK=1
      break
    fi
    if [[ "$attempt" -lt 5 ]]; then
      echo "[Retry $attempt/5] Colab $GPU temporarily unavailable (e.g. HTTP 503); retrying in 25s..." >&2
      sleep 25
    fi
  done
  if [[ "$PROV_OK" != "1" ]]; then
    echo "Failed to allocate Colab $GPU after 5 attempts." >&2
    exit 1
  fi
  # Give the freshly allocated Jupyter kernel a brief moment to stabilize its iopub channel
  sleep 3
fi

if [[ "$USE_DRIVE" == "1" ]]; then
  echo "=== Mounting Google Drive on '$SESSION' (artifacts -> $DRIVE_DIR/$RUN_NAME/) ==="
  "$COLAB_BIN" drivemount -s "$SESSION" /content/drive
fi

echo "=== Uploading clean repo archive ($(du -h "$SRC_TAR" | awk '{print $1}')) ==="
"$COLAB_BIN" upload -s "$SESSION" "$SRC_TAR" /content/embodied_rl_src.tar.gz

ENABLE_AUTO_UNASSIGN="0"
if [[ "$DETACH" == "1" && "$USE_DRIVE" == "1" && "$AUTO_STOP" != "0" ]]; then
  ENABLE_AUTO_UNASSIGN="1"
fi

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
  --env "EMBODIED_AUTO_UNASSIGN=$ENABLE_AUTO_UNASSIGN"
)
if [[ "$USE_DRIVE" == "1" ]]; then
  ENV_ARGS+=(--env "EMBODIED_DRIVE_DIR=$DRIVE_DIR")
fi
if [[ -n "${HF_TOKEN:-}" ]]; then
  ENV_ARGS+=(--env "HF_TOKEN=$HF_TOKEN")
fi

if [[ "$DETACH" == "1" ]]; then
  echo "=== Launching DETACHED remote job on $GPU (session=$SESSION) ==="
  "$COLAB_BIN" exec -s "$SESSION" \
    --timeout 120 \
    "${ENV_ARGS[@]}" \
    -f scripts/colab_detach_launcher.py
  DETACH_LAUNCHED=1
  echo ""
  echo "=================================================================="
  echo "Detached job is RUNNING on Colab $GPU (session='$SESSION')."
  echo "You can safely close your laptop lid now!"
  if [[ "$ENABLE_AUTO_UNASSIGN" == "1" ]]; then
    echo "Google Drive backup: $DRIVE_DIR/$RUN_NAME/"
    echo "Auto-shutdown: ENABLED (VM will self-terminate after Drive sync -> 0 idle CUs)."
  else
    echo "Reminder: No Google Drive backup enabled, so VM stays alive after completion."
    echo "Fetch results & stop VM when done:"
    echo "  ./scripts/run_colab_cli.sh --fetch --session $SESSION --name $RUN_NAME"
  fi
  echo "Useful commands anytime:"
  echo "  ./scripts/run_colab_cli.sh --status --session $SESSION --name $RUN_NAME"
  echo "  ./scripts/run_colab_cli.sh --tail --session $SESSION --name $RUN_NAME"
  echo "=================================================================="
  exit 0
fi

echo "=== Starting 15s live dashboard sync -> http://127.0.0.1:8768 ==="
sync_live_dashboard &
SYNC_PID=$!

echo "=== Executing remote job on $GPU (live log: $LIVE_LOG) ==="
EXEC_OK=0
for exec_attempt in 1 2; do
  : > "$LIVE_LOG"
  set +e
  "$COLAB_BIN" exec -s "$SESSION" \
    --timeout 0 \
    "${ENV_ARGS[@]}" \
    -f scripts/colab_remote_job.py | tee "$LIVE_LOG"
  EXEC_RC="${PIPESTATUS[0]}"
  set -e
  if [[ "$EXEC_RC" -eq 0 ]]; then
    EXEC_OK=1
    break
  fi
  if [[ "$exec_attempt" -eq 1 && ! -s "$LIVE_LOG" ]]; then
    echo "[Retry] Initial colab exec handshake dropped before output; retrying once in 5s..." >&2
    sleep 5
    continue
  fi
  exit "$EXEC_RC"
done
if [[ "$EXEC_OK" != "1" ]]; then
  exit 1
fi

download_artifacts
