#!/usr/bin/env bash
set -e
cd "$(dirname "$0")/.."

cleanup() {
  local rc=$?
  trap - EXIT INT TERM
  colab log -s probe -o run.ipynb 2>/dev/null || true
  colab stop -s probe || true
  exit "$rc"
}
trap cleanup EXIT INT TERM

colab new -s probe --gpu T4
colab drivemount -s probe
colab ssh -s probe -- "git clone --depth 1 https://github.com/Isaac-KD/JEPA-DINOv3-Motion.git /content/JEPA-DINOv3-Motion && mkdir -p /content/ssv2_features_pooled/features/vitl/train /content/ssv2_features_pooled/features/vitl/val && cp /content/drive/MyDrive/MVA/RecVis_Project_D_SSv2/ssv2_features_pooled/features/vitl/train/vjepa_clip.npy /content/drive/MyDrive/MVA/RecVis_Project_D_SSv2/ssv2_features_pooled/features/vitl/train/label.npy /content/ssv2_features_pooled/features/vitl/train/ && cp /content/drive/MyDrive/MVA/RecVis_Project_D_SSv2/ssv2_features_pooled/features/vitl/val/vjepa_clip.npy /content/drive/MyDrive/MVA/RecVis_Project_D_SSv2/ssv2_features_pooled/features/vitl/val/label.npy /content/ssv2_features_pooled/features/vitl/val/"
colab exec -s probe -f NoteBooks/step2.ipynb --timeout 0
