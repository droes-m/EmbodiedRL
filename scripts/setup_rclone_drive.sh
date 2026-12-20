#!/usr/bin/env bash
# One-time setup for persistent, zero-popup Google Drive sync on Colab via rclone.
# Stores the OAuth refresh token in gitignored .embodied_rclone.conf (chmod 600)
# and verifies it against EmbodiedRL_B1/.drive_owner_guard.json + .embodied_account.

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RCLONE_CONF="$REPO_ROOT/.embodied_rclone.conf"
ACCOUNT_FILE="$REPO_ROOT/.embodied_account"
REMOTE_NAME="embodied_gdrive"
DRIVE_SUBDIR="EmbodiedRL_B1"

if ! command -v rclone >/dev/null 2>&1; then
  if command -v brew >/dev/null 2>&1; then
    echo "[setup-rclone] Installing rclone via Homebrew..."
    brew install rclone
  else
    echo "[setup-rclone ERROR] rclone not found and Homebrew is unavailable. Install rclone from https://rclone.org/install/" >&2
    exit 1
  fi
fi

EXPECTED_EMAIL=""
EXPECTED_GUARD_SHA=""
if [[ -f "$ACCOUNT_FILE" ]]; then
  # shellcheck disable=SC1090
  source "$ACCOUNT_FILE"
  EXPECTED_EMAIL="${EXPECTED_GOOGLE_EMAIL:-}"
  EXPECTED_GUARD_SHA="${DRIVE_GUARD_SHA256:-}"
fi

echo "=================================================================="
echo "One-time rclone Google Drive setup for EmbodiedRL"
if [[ -n "$EXPECTED_EMAIL" ]]; then
  echo "  -> Log in ONLY with personal Google account: $EXPECTED_EMAIL"
fi
echo "  -> Config will be saved (chmod 600, gitignored) to:"
echo "     $RCLONE_CONF"
echo "=================================================================="

rm -f "$RCLONE_CONF"
touch "$RCLONE_CONF"
chmod 600 "$RCLONE_CONF"

# Launch interactive local OAuth once; rclone prints the localhost URL and saves the refresh token.
rclone --config "$RCLONE_CONF" config create "$REMOTE_NAME" drive scope=drive

chmod 600 "$RCLONE_CONF"

echo ""
echo "[setup-rclone] Verifying Google Drive owner guard ($REMOTE_NAME:$DRIVE_SUBDIR/.drive_owner_guard.json)..."
GUARD_TMP="$(mktemp /tmp/embodied_rclone_guard.XXXXXX)"
trap 'rm -f "$GUARD_TMP"' EXIT

if ! rclone --config "$RCLONE_CONF" cat "${REMOTE_NAME}:${DRIVE_SUBDIR}/.drive_owner_guard.json" > "$GUARD_TMP"; then
  echo "[setup-rclone ERROR] Could not read '${DRIVE_SUBDIR}/.drive_owner_guard.json' from Google Drive!" >&2
  echo "You likely authenticated with the wrong Google account. Removing $RCLONE_CONF..." >&2
  rm -f "$RCLONE_CONF"
  exit 1
fi

ACTUAL_SHA="$(python3 -c 'import json, sys; print(str(json.load(open(sys.argv[1])).get("owner_sha256", "")).strip().lower())' "$GUARD_TMP" 2>/dev/null || true)"
EXPECTED_LOWER="$(printf '%s' "$EXPECTED_GUARD_SHA" | tr '[:upper:]' '[:lower:]')"
if [[ -n "$EXPECTED_LOWER" && "$ACTUAL_SHA" != "$EXPECTED_LOWER" ]]; then
  echo "[setup-rclone ERROR] Drive owner guard owner_sha256 mismatch!" >&2
  echo "  Expected: $EXPECTED_LOWER" >&2
  echo "  Actual:   $ACTUAL_SHA" >&2
  echo "Wrong Google Drive account detected! Removing $RCLONE_CONF..." >&2
  rm -f "$RCLONE_CONF"
  exit 1
fi

echo "[setup-rclone] SUCCESS! Verified Drive owner guard (sha256=${ACTUAL_SHA:0:12}...)."
echo "[setup-rclone] Quick test listing ${REMOTE_NAME}:${DRIVE_SUBDIR}:"
rclone --config "$RCLONE_CONF" lsf "${REMOTE_NAME}:${DRIVE_SUBDIR}"
echo ""
echo "Done! From now on, ./scripts/run_b1_colab_train.sh will automatically use"
echo ".embodied_rclone.conf with ZERO browser popups!"
