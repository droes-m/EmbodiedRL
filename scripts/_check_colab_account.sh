#!/usr/bin/env bash
# Shared Google account guard for Colab CLI launchers.
# Reads gitignored `.embodied_account` (if present) and verifies `colab whoami`
# matches EXPECTED_GOOGLE_EMAIL BEFORE provisioning any VM or mounting Drive.

_load_and_verify_colab_account() {
  local repo_root="$1"
  local colab_bin="$2"
  local acct_file="${EMBODIED_ACCOUNT_FILE:-$repo_root/.embodied_account}"

  if [[ -z "${EXPECTED_GOOGLE_EMAIL+x}" && -f "$acct_file" ]]; then
    # shellcheck disable=SC1090
    source "$acct_file"
  fi

  EXPECTED_GOOGLE_EMAIL="${EXPECTED_GOOGLE_EMAIL:-}"
  DRIVE_GUARD_SHA256="${DRIVE_GUARD_SHA256:-}"

  if [[ -z "$EXPECTED_GOOGLE_EMAIL" ]]; then
    return 0
  fi

  local whoami_out actual_email expected_lc actual_lc
  if ! whoami_out="$("$colab_bin" whoami 2>&1)"; then
    echo "[ACCOUNT GUARD ERROR] Failed to verify active Colab Google account via '$colab_bin whoami':" >&2
    echo "$whoami_out" >&2
    echo "Refusing to provision or touch Colab until account is verified." >&2
    exit 1
  fi

  actual_email="$(printf '%s\n' "$whoami_out" | awk '/^[[:space:]]*Email:/ {print $2; exit}')"
  expected_lc="$(printf '%s' "$EXPECTED_GOOGLE_EMAIL" | tr '[:upper:]' '[:lower:]')"
  actual_lc="$(printf '%s' "$actual_email" | tr '[:upper:]' '[:lower:]')"

  if [[ -z "$actual_lc" || "$actual_lc" != "$expected_lc" ]]; then
    echo "==================================================================" >&2
    echo "[ACCOUNT GUARD ERROR] WRONG GOOGLE ACCOUNT FOR COLAB!" >&2
    echo "  Active Colab account : ${actual_email:-<unknown>}" >&2
    echo "  Expected personal    : $EXPECTED_GOOGLE_EMAIL" >&2
    echo "  Fix: run 'colab logout' and sign in with $EXPECTED_GOOGLE_EMAIL." >&2
    echo "==================================================================" >&2
    exit 1
  fi

  echo "[Account Guard] Verified Colab Google account: $actual_email"
}
