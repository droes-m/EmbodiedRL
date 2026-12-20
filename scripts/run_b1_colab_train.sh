#!/usr/bin/env bash
# Google Colab Pro L4 runner for Gate B1 Week 3 (`encode_benchmark`, `train`, `eval_semantic`).
#
# Supports BOTH interactive foreground runs AND lid-closed `--detach` runs!
# When `--detach` + `--drive-cache` are set:
#   - Mounts Google Drive via `colab drivemount`, starts `colab_b1_train_job.py` in a detached background
#     session on Colab, and exits locally so you can safely close your laptop lid!
#   - Automatically mirrors checkpoints + reports to Google Drive and calls `runtime.unassign()` when done (0 idle CUs).
#
# Usage:
#   # Lid-closed detached training run (safe to close laptop lid right after launch!):
#   ./scripts/run_b1_colab_train.sh --detach --phase train --variant b1.1 --n-pairs 250 --seed 101 \
#     --drive-cache /content/drive/MyDrive/EmbodiedRL_B1 --max-runtime 3600
#
#   # Check progress / tail logs / fetch reports anytime later:
#   ./scripts/run_b1_colab_train.sh --status --session embodied_b1_w3
#   ./scripts/run_b1_colab_train.sh --tail --session embodied_b1_w3
#   ./scripts/run_b1_colab_train.sh --fetch --session embodied_b1_w3 --out-dir runs/b1/week3

set -euo pipefail

GPU="L4"
SESSION="embodied_b1_w3"
PHASE="encode_benchmark"
VARIANT="b1.1"
CLIP_MODE="full"
ACTION_LOSS="bce"
INTERMEDIATE_VAL_PAIRS=""
TRAIN_EVAL_PAIRS=""
SOURCE_TRAIN_RUN_NAME=""
N_PAIRS="250"
SEED="101"
MAX_EPOCHS="3"
RUN_TESTS="1"
TRAIN_ENCODE_MODES="full repeat_last repeat_first"
VAL_ENCODE_MODES="full repeat_last repeat_first shuffle_frames reverse_frames"
DRIVE_CACHE=""
MAX_RUNTIME_S="3600"
COLAB_BIN="${COLAB_BIN:-colab}"
OUT_DIR="runs/b1/week3"
CU_PHASE="week3"
CU_LEDGER_FILE="${CU_LEDGER_FILE:-runs/b1/cu_ledger.jsonl}"
DETACH="0"
AUTO_STOP="1"
RUN_SEMANTIC_EVAL="0"
STRICT_KV_PARITY="0"
RUN_BASELINES="0"
USE_DRIVEMOUNT="0"
RCLONE_CONF="${B1_LOCAL_RCLONE_CONF:-}"
RCLONE_REMOTE_NAME="${B1_RCLONE_REMOTE_NAME:-embodied_gdrive}"
MODE="run"  # run | status | tail | fetch

while [[ $# -gt 0 ]]; do
  case "$1" in
    --gpu) GPU="$2"; shift 2 ;;
    --session) SESSION="$2"; shift 2 ;;
    --phase) PHASE="$2"; shift 2 ;;
    --variant) VARIANT="$2"; shift 2 ;;
    --clip-mode) CLIP_MODE="$2"; shift 2 ;;
    --action-loss) ACTION_LOSS="$2"; shift 2 ;;
    --intermediate-val-pairs) INTERMEDIATE_VAL_PAIRS="$2"; shift 2 ;;
    --train-eval-pairs) TRAIN_EVAL_PAIRS="$2"; shift 2 ;;
    --source-run-name) SOURCE_TRAIN_RUN_NAME="$2"; shift 2 ;;
    --n-pairs) N_PAIRS="$2"; shift 2 ;;
    --seed) SEED="$2"; shift 2 ;;
    --max-epochs) MAX_EPOCHS="$2"; shift 2 ;;
    --skip-tests) RUN_TESTS="0"; shift ;;
    --train-encode-modes) TRAIN_ENCODE_MODES="$2"; shift 2 ;;
    --val-encode-modes) VAL_ENCODE_MODES="$2"; shift 2 ;;
    --drive-cache) DRIVE_CACHE="$2"; shift 2 ;;
    --max-runtime) MAX_RUNTIME_S="$2"; shift 2 ;;
    --out-dir) OUT_DIR="$2"; shift 2 ;;
    --cu-phase) CU_PHASE="$2"; shift 2 ;;
    --colab-bin) COLAB_BIN="$2"; shift 2 ;;
    --detach) DETACH="1"; shift ;;
    --no-auto-stop) AUTO_STOP="0"; shift ;;
    --run-semantic-eval) RUN_SEMANTIC_EVAL="1"; shift ;;
    --strict-kv-parity) STRICT_KV_PARITY="1"; shift ;;
    --run-baselines) RUN_BASELINES="1"; shift ;;
    --use-drivemount) USE_DRIVEMOUNT="1"; shift ;;
    --rclone-conf) RCLONE_CONF="$2"; shift 2 ;;
    --status) MODE="status"; shift ;;
    --tail) MODE="tail"; shift ;;
    --fetch) MODE="fetch"; shift ;;
    *) echo "Unknown arg: $1" >&2; exit 1 ;;
  esac
done

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO_ROOT"

if ! command -v "$COLAB_BIN" >/dev/null 2>&1; then
  echo "Error: '$COLAB_BIN' CLI not found." >&2
  exit 1
fi

# shellcheck source=scripts/_check_colab_account.sh
source "$REPO_ROOT/scripts/_check_colab_account.sh"
_load_and_verify_colab_account "$REPO_ROOT" "$COLAB_BIN"

# ── Detached inspection / fetch helpers (use `colab download`, avoiding kernel websocket contention) ──
if [[ "$MODE" == "status" ]]; then
  echo "=== Colab Session '$SESSION' Status ==="
  "$COLAB_BIN" status -s "$SESSION" || true
  TMP_ST="/tmp/b1_status_${SESSION}_$$.txt"
  TMP_PID="/tmp/b1_pid_${SESSION}_$$.txt"
  TMP_LOG="/tmp/b1_log_${SESSION}_$$.log"
  if "$COLAB_BIN" download -s "$SESSION" /content/b1_train_remote.status "$TMP_ST" >/dev/null 2>&1; then
    echo "Remote status: $(cat "$TMP_ST")"
    rm -f "$TMP_ST"
  else
    echo "Remote status: (not available — session may already have auto-unassigned after Drive sync)"
  fi
  if "$COLAB_BIN" download -s "$SESSION" /content/b1_train_remote.pid "$TMP_PID" >/dev/null 2>&1; then
    echo "Remote pid: $(cat "$TMP_PID")"
    rm -f "$TMP_PID"
  fi
  if "$COLAB_BIN" download -s "$SESSION" /content/b1_train_remote.log "$TMP_LOG" >/dev/null 2>&1; then
    echo "--- Last 25 lines (/content/b1_train_remote.log) ---"
    tail -n 25 "$TMP_LOG"
    rm -f "$TMP_LOG"
  fi
  "$COLAB_BIN" usage || true
  exit 0
fi

if [[ "$MODE" == "tail" ]]; then
  TMP_LOG="/tmp/b1_tail_${SESSION}_$$.log"
  if "$COLAB_BIN" download -s "$SESSION" /content/b1_train_remote.log "$TMP_LOG" >/dev/null 2>&1; then
    tail -n 60 "$TMP_LOG"
    rm -f "$TMP_LOG"
  else
    echo "No remote log available on session '$SESSION' (check Google Drive if already finished)."
  fi
  exit 0
fi

if [[ "$MODE" == "fetch" ]]; then
  FETCH_DIR="${OUT_DIR}/fetched_${SESSION}"
  mkdir -p "$FETCH_DIR"
  OUT_TAR="/tmp/b1_fetch_${SESSION}_$$.tar.gz"
  if "$COLAB_BIN" download -s "$SESSION" /content/b1_train_reports.tar.gz "$OUT_TAR"; then
    tar -xzf "$OUT_TAR" -C "$FETCH_DIR"
    rm -f "$OUT_TAR"
    echo "Extracted reports into $FETCH_DIR/b1_train_reports/"
  else
    echo "[WARN] Could not download /content/b1_train_reports.tar.gz (if --drive-cache was used, check Google Drive)." >&2
  fi
  if [[ "$AUTO_STOP" == "1" ]]; then
    echo "[CU Guard] Stopping Colab session '$SESSION'..."
    "$COLAB_BIN" stop -s "$SESSION" || true
  fi
  "$COLAB_BIN" usage || true
  exit 0
fi

case "$PHASE" in
  encode_benchmark|train|gate_p|eval_semantic) ;;
  *) echo "Invalid --phase '$PHASE' (expected: encode_benchmark, train, gate_p, eval_semantic)" >&2; exit 1 ;;
esac

LOSS_TAG=""
if [[ "$ACTION_LOSS" == "rank" ]]; then
  LOSS_TAG="_rank"
fi
RUN_NAME="${VARIANT}${LOSS_TAG}_${CLIP_MODE}_p${N_PAIRS}_s${SEED}"
RUN_OUT_DIR="${OUT_DIR}/${PHASE}_${RUN_NAME}"
mkdir -p "$RUN_OUT_DIR" "runs/b1"

TARBALL="/tmp/embodied_rl_b1_w3_${SESSION}_$$.tar.gz"
LOG_FILE="${RUN_OUT_DIR}/colab_b1_train.log"
OUT_TAR="/tmp/b1_train_reports_${SESSION}_$$.tar.gz"
SESSION_ACTIVE="0"
REPORTS_DOWNLOADED="0"
DETACH_LAUNCHED="0"

_read_cu_balance() {
  local val
  val="$("$COLAB_BIN" usage 2>/dev/null | awk '/Current balance:/ {print $3}' | head -n 1 || true)"
  if [[ "$val" =~ ^[0-9]+(\.[0-9]+)?$ ]]; then
    echo "$val"
  fi
}

CU_BEFORE="$(_read_cu_balance)"
T_START_EPOCH="$(date +%s)"

download_reports() {
  if [[ "$SESSION_ACTIVE" != "1" || "$REPORTS_DOWNLOADED" == "1" ]]; then
    return 0
  fi
  echo "=== Downloading Gate B1 Week 3 reports -> $RUN_OUT_DIR/ ==="
  if "$COLAB_BIN" download -s "$SESSION" /content/b1_train_reports.tar.gz "$OUT_TAR"; then
    tar -xzf "$OUT_TAR" -C "$RUN_OUT_DIR" || return 1
    rm -f "$OUT_TAR"
    REPORTS_DOWNLOADED="1"
    echo "Extracted reports into $RUN_OUT_DIR/b1_train_reports/"
  else
    echo "[ERROR] Failed to retrieve Gate B1 Week 3 reports." >&2
    return 1
  fi
}

cleanup() {
  local orig_rc=$?
  set +e
  rm -f "$TARBALL" "$OUT_TAR"
  if [[ "$DETACH" == "1" && "$DETACH_LAUNCHED" == "1" ]]; then
    # Remote worker is confirmed alive in background; intentionally leave VM running!
    exit "$orig_rc"
  fi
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
      sleep 3
    done
    if [[ "$stop_ok" != "1" ]]; then
      echo "[CU GUARD ERROR] FAILED TO STOP COLAB SESSION '$SESSION'! Run manually: $COLAB_BIN stop -s $SESSION" >&2
      "$COLAB_BIN" usage >&2 || true
      exit 99
    fi
    SESSION_ACTIVE="0"
    echo "[CU Guard] Verified session '$SESSION' stopped."
    local cu_after
    cu_after="$(_read_cu_balance)"
    local t_end
    t_end="$(date +%s)"
    local elapsed=$((t_end - T_START_EPOCH))
    if [[ "$CU_BEFORE" =~ ^[0-9]+(\.[0-9]+)?$ && "$cu_after" =~ ^[0-9]+(\.[0-9]+)?$ ]]; then
      local cu_spent
      cu_spent="$(awk -v b="$CU_BEFORE" -v a="$cu_after" 'BEGIN { d = b - a; if (d < 0) d = 0; printf "%.3f", d }')"
      mkdir -p "$(dirname "$CU_LEDGER_FILE")"
      printf '{"timestamp":%s,"phase":"%s","job":"%s","variant":"%s","gpu":"%s","elapsed_s":%s,"cu_before":%s,"cu_after":%s,"cu_spent":%s}\n' \
        "$t_end" "$CU_PHASE" "$PHASE" "$VARIANT" "$GPU" "$elapsed" "$CU_BEFORE" "$cu_after" "$cu_spent" \
        >> "$CU_LEDGER_FILE"
      echo "[CU Guard] Logged spend: ${cu_spent} CU (${CU_BEFORE} -> ${cu_after}) into $CU_LEDGER_FILE"
    fi
    "$COLAB_BIN" usage || true
  fi
  exit "$orig_rc"
}
trap cleanup EXIT INT TERM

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
  pyproject.toml RESEARCH.md configs notebooks/gate_b1_week3.ipynb scripts src tests

echo "=== Provisioning Colab $GPU (session=$SESSION, phase=$PHASE, variant=$VARIANT, n_pairs=$N_PAIRS, detach=$DETACH, max_runtime=${MAX_RUNTIME_S}s) ==="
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

RCLONE_REMOTE=""
RCLONE_REMOTE_CONF_PATH=""
if [[ -n "$DRIVE_CACHE" ]]; then
  if [[ -z "$RCLONE_CONF" && -f "$REPO_ROOT/.embodied_rclone.conf" ]]; then
    RCLONE_CONF="$REPO_ROOT/.embodied_rclone.conf"
  fi
  if [[ "$USE_DRIVEMOUNT" != "1" && -n "$RCLONE_CONF" && -f "$RCLONE_CONF" ]]; then
    if [[ "$DRIVE_CACHE" == /content/drive/MyDrive/* ]]; then
      RCLONE_SUBPATH="${DRIVE_CACHE#/content/drive/MyDrive/}"
      RCLONE_REMOTE="${RCLONE_REMOTE_NAME}:${RCLONE_SUBPATH}"
    elif [[ "$DRIVE_CACHE" == *:* ]]; then
      RCLONE_REMOTE="${DRIVE_CACHE#rclone:}"
    else
      RCLONE_REMOTE="${RCLONE_REMOTE_NAME}:${DRIVE_CACHE#/}"
    fi
    RCLONE_REMOTE_CONF_PATH="/tmp/.embodied_rclone.conf"
    echo "=== Using persistent rclone Google Drive sync ($RCLONE_REMOTE, ZERO browser popups!) ==="
    "$COLAB_BIN" upload -s "$SESSION" "$RCLONE_CONF" "$RCLONE_REMOTE_CONF_PATH"
  else
    echo "=== Mounting Google Drive on Colab VM (/content/drive) ==="
    DM_OK=0
    for dm_try in 1 2 3; do
      if "$COLAB_BIN" drivemount -s "$SESSION" /content/drive; then
        DM_OK=1
        break
      fi
      if [[ "$dm_try" -lt 3 ]]; then
        echo "[Retry $dm_try/3] colab drivemount dropped/failed; retrying in 8s..." >&2
        sleep 8
      fi
    done
    if [[ "$DM_OK" != "1" ]]; then
      echo "[ERROR] Failed to mount Google Drive on Colab VM after 3 attempts." >&2
      exit 1
    fi
  fi
fi

echo "=== Uploading repo archive ($(du -h "$TARBALL" | awk '{print $1}')) ==="
"$COLAB_BIN" upload -s "$SESSION" "$TARBALL" /content/embodied_rl_src.tar.gz

ENABLE_AUTO_UNASSIGN="0"
if [[ "$DETACH" == "1" && -n "$DRIVE_CACHE" && "$AUTO_STOP" == "1" ]]; then
  ENABLE_AUTO_UNASSIGN="1"
fi

ENV_ARGS=(
  --env "B1_PHASE=$PHASE"
  --env "B1_VARIANT=$VARIANT"
  --env "B1_CLIP_MODE=$CLIP_MODE"
  --env "B1_ACTION_LOSS=$ACTION_LOSS"
  --env "B1_INTERMEDIATE_VAL_PAIRS=$INTERMEDIATE_VAL_PAIRS"
  --env "B1_TRAIN_EVAL_PAIRS=$TRAIN_EVAL_PAIRS"
  --env "B1_SOURCE_TRAIN_RUN_NAME=${SOURCE_TRAIN_RUN_NAME:-$RUN_NAME}"
  --env "B1_N_PAIRS=$N_PAIRS"
  --env "B1_SEED=$SEED"
  --env "B1_MAX_EPOCHS=$MAX_EPOCHS"
  --env "B1_RUN_TESTS=$RUN_TESTS"
  --env "B1_TRAIN_ENCODE_MODES=$TRAIN_ENCODE_MODES"
  --env "B1_VAL_ENCODE_MODES=$VAL_ENCODE_MODES"
  --env "B1_DRIVE_CACHE_DIR=$DRIVE_CACHE"
  --env "B1_RCLONE_REMOTE=$RCLONE_REMOTE"
  --env "B1_RCLONE_CONF=$RCLONE_REMOTE_CONF_PATH"
  --env "B1_DRIVE_GUARD_SHA256=${DRIVE_GUARD_SHA256:-}"
  --env "B1_RUN_NAME=$RUN_NAME"
  --env "B1_MAX_RUNTIME_S=$MAX_RUNTIME_S"
  --env "B1_AUTO_UNASSIGN=$ENABLE_AUTO_UNASSIGN"
  --env "B1_RUN_SEMANTIC_EVAL=$RUN_SEMANTIC_EVAL"
  --env "B1_STRICT_KV_PARITY=$STRICT_KV_PARITY"
  --env "B1_RUN_BASELINES=$RUN_BASELINES"
)

if [[ "$DETACH" == "1" ]]; then
  echo "=== Launching DETACHED Gate B1 Week 3 job on $GPU (session=$SESSION, kernel=BUSY for Colab Pro background execution) ==="
  LAUNCH_OK=0
  for launch_attempt in 1 2; do
    : > "$LOG_FILE"
    set +e
    # Use a short 15s idle timeout: launcher prints confirmation, then stays silent in proc.wait()
    # so `colab exec` disconnects cleanly while the remote Jupyter kernel remains BUSY (preventing idle kill!).
    "$COLAB_BIN" exec -s "$SESSION" \
      --timeout 15 \
      "${ENV_ARGS[@]}" \
      -f scripts/colab_b1_detach_launcher.py 2>&1 | tee "$LOG_FILE"
    LAUNCH_RC="${PIPESTATUS[0]}"
    set -e
    if grep -q "\[detach-b1\] Gate B1 worker running in background:" "$LOG_FILE"; then
      LAUNCH_OK=1
      break
    fi
    if [[ "$launch_attempt" -eq 1 ]] && { [[ ! -s "$LOG_FILE" ]] || { grep -q "Connection was lost" "$LOG_FILE" && ! grep -q "\[detach-b1\]" "$LOG_FILE"; }; }; then
      echo "[Retry] Initial colab exec handshake dropped before detached worker started; retrying once in 6s..." >&2
      sleep 6
      continue
    fi
    exit "${LAUNCH_RC:-1}"
  done
  if [[ "$LAUNCH_OK" != "1" ]]; then
    exit 1
  fi
  DETACH_LAUNCHED="1"
  echo ""
  echo "=================================================================="
  echo "Detached Gate B1 job is RUNNING on Colab $GPU (session='$SESSION')."
  echo "You can safely close your laptop lid now!"
  if [[ "$ENABLE_AUTO_UNASSIGN" == "1" ]]; then
    echo "Google Drive sync: $DRIVE_CACHE/runs_b1/$RUN_NAME/"
    echo "Auto-shutdown: ENABLED (VM self-terminates after verified Drive sync -> 0 idle CUs)."
  else
    echo "Reminder: No Drive auto-shutdown active; fetch & stop when done:"
    echo "  ./scripts/run_b1_colab_train.sh --fetch --session $SESSION"
  fi
  echo "Check anytime:"
  echo "  ./scripts/run_b1_colab_train.sh --status --session $SESSION"
  echo "  ./scripts/run_b1_colab_train.sh --tail --session $SESSION"
  echo "=================================================================="
  exit 0
fi

# Foreground mode: live Popen streaming keeps iopub active continuously
EXEC_TIMEOUT=$((MAX_RUNTIME_S + 120))
echo "=== Executing Gate B1 Week 3 job on $GPU (timeout=${EXEC_TIMEOUT}s, log: $LOG_FILE) ==="

EXEC_OK=0
for exec_attempt in 1 2; do
  : > "$LOG_FILE"
  set +e
  "$COLAB_BIN" exec -s "$SESSION" \
    --timeout "$EXEC_TIMEOUT" \
    "${ENV_ARGS[@]}" \
    -f scripts/colab_b1_train_job.py 2>&1 | tee "$LOG_FILE"
  EXEC_RC="${PIPESTATUS[0]}"
  set -e
  if [[ "$EXEC_RC" -eq 0 ]]; then
    EXEC_OK=1
    break
  fi
  if [[ "$exec_attempt" -eq 1 ]] && { [[ ! -s "$LOG_FILE" ]] || { grep -q "Connection was lost" "$LOG_FILE" && ! grep -q "\[remote-b1-w3\]" "$LOG_FILE"; }; }; then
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
