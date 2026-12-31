#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

MAX_RETRIES=8
DELAY=30
FAST_FAIL_SEC=20
MAX_FAST_FAILS=2
RUN_ARGS=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --max-retries) MAX_RETRIES="$2"; shift 2 ;;
    --delay) DELAY="$2"; shift 2 ;;
    -h|--help)
      echo "Usage: $0 [--max-retries N] [--delay SEC] [args pour run_colab.sh...]"
      echo "Ex:    $0 --gpu T4 --config configs/isaac.json --cleanup-local"
      exit 0
      ;;
    *) RUN_ARGS+=("$1"); shift ;;
  esac
done

if [[ ${#RUN_ARGS[@]} -eq 0 ]]; then
  echo "Erreur: passe les arguments pour run_colab.sh (ex: --gpu T4 --config configs/isaac.json)" >&2
  exit 1
fi

STOPPED=0
on_signal() {
  STOPPED=1
  echo ""
  echo "[retry] interruption recue, arret de la boucle."
  exit 130
}
trap on_signal INT TERM

LAUNCHER=(./ColabScript/run_colab.sh)
if command -v caffeinate >/dev/null 2>&1; then
  LAUNCHER=(caffeinate -i ./ColabScript/run_colab.sh)
fi

fast_fails=0
for ((attempt=1; attempt<=MAX_RETRIES; attempt++)); do
  echo ""
  echo "=== [retry] Tentative ${attempt}/${MAX_RETRIES} ($(date '+%Y-%m-%d %H:%M:%S')) ==="
  t0=$SECONDS
  set +e
  "${LAUNCHER[@]}" "${RUN_ARGS[@]}"
  rc=$?
  set -e
  elapsed=$((SECONDS - t0))

  if [[ "$STOPPED" -eq 1 ]]; then
    exit 130
  fi
  if [[ "$rc" -eq 0 ]]; then
    echo "=== [retry] Termine avec succes (tentative ${attempt}/${MAX_RETRIES}, ${elapsed}s). ==="
    exit 0
  fi

  echo "[retry] echec (rc=${rc}) apres ${elapsed}s."
  if (( elapsed < FAST_FAIL_SEC )); then
    fast_fails=$((fast_fails + 1))
    if (( fast_fails >= MAX_FAST_FAILS )); then
      echo "[retry] ${fast_fails} echecs rapides (<${FAST_FAIL_SEC}s) -> probable erreur de config/git/auth, arret." >&2
      exit "$rc"
    fi
  else
    fast_fails=0
  fi

  if (( attempt < MAX_RETRIES )); then
    echo "[retry] nouvelle tentative dans ${DELAY}s (Ctrl+C pour arreter)..."
    sleep "$DELAY"
  fi
done

echo "[retry] Nombre max de tentatives atteint (${MAX_RETRIES})." >&2
exit 1
