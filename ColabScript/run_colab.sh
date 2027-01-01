#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

GPU="T4"
SESSION="exp-option1"
MODULE="scripts.run_exp"
ALLOW_DIRTY=0
INSTALL_MAMBA=0
EXP_ARGS=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --gpu) GPU="$2"; shift 2 ;;
    --session) SESSION="$2"; shift 2 ;;
    --module) MODULE="$2"; shift 2 ;;
    --allow-dirty) ALLOW_DIRTY=1; shift ;;
    --install-mamba) INSTALL_MAMBA=1; shift ;;
    -h|--help)
      echo "Usage: $0 [--gpu T4|L4|A100] [--session NAME] [--module scripts.run_exp|scripts.option2] [--install-mamba] [--allow-dirty] --config <path.json> [args...]"
      exit 0
      ;;
    *) EXP_ARGS+=("$1"); shift ;;
  esac
done

if [[ ${#EXP_ARGS[@]} -eq 0 ]]; then
  echo "Erreur: passe au moins --config <path.json>" >&2
  exit 1
fi

if [[ "$ALLOW_DIRTY" -eq 0 ]]; then
  if [[ -n "$(git status --porcelain -- src scripts configs 2>/dev/null)" ]]; then
    echo "Erreur: modifications non commitees dans src/, scripts/ ou configs/. Commit+push avant Colab (ou --allow-dirty)." >&2
    exit 1
  fi
  if git rev-parse --abbrev-ref '@{u}' >/dev/null 2>&1; then
    UNPUSHED="$(git rev-list '@{u}..HEAD')"
    if [[ -n "$UNPUSHED" ]]; then
      echo "Erreur: commits locaux non pushes. Lance 'git push' avant Colab (ou --allow-dirty)." >&2
      exit 1
    fi
  fi
fi

LOGNAME="run_${SESSION}_$(date +%Y%m%d_%H%M%S).log"
mkdir -p logs
REMOTE_LOG="/content/drive/MyDrive/MVA/RecVis_Project_D_SSv2/logs/_run_logs/${LOGNAME}"
REMOTE_ARGS="$(printf '%q ' "${EXP_ARGS[@]}")"

cleanup() {
  local rc=$?
  trap - EXIT INT TERM
  echo "[cleanup] arret de la session Colab '${SESSION}'..."
  colab stop -s "$SESSION" || true
  exit "$rc"
}
trap cleanup EXIT INT TERM

echo "[colab] new session=${SESSION} gpu=${GPU}"
colab new -s "$SESSION" --gpu "$GPU"
colab drivemount -s "$SESSION"

echo "[colab] clone du depot..."
colab ssh -s "$SESSION" -- "rm -rf /content/JEPA-DINOv3-Motion && git clone --depth 1 https://github.com/Isaac-KD/JEPA-DINOv3-Motion.git /content/JEPA-DINOv3-Motion"

if [[ "$INSTALL_MAMBA" -eq 1 ]]; then
  echo "[colab] installation mamba-ssm (fallback auto si pas de wheel)..."
  colab ssh -s "$SESSION" -- "cd /content/JEPA-DINOv3-Motion && python3 -u scripts/install_mamba_colab.py"
fi

echo "[colab] lancement: python3 -u -m ${MODULE} ${REMOTE_ARGS}"
colab ssh -s "$SESSION" -- "set -o pipefail; cd /content/JEPA-DINOv3-Motion && mkdir -p /content/drive/MyDrive/MVA/RecVis_Project_D_SSv2/logs/_run_logs && python3 -u -m ${MODULE} ${REMOTE_ARGS} 2>&1 | tee ${REMOTE_LOG}" 2>&1 | tee "logs/${LOGNAME}"
