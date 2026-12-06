#!/bin/bash
# Train HWM's high-level world model over a frozen level-1 DINO-WM run (train_level2.py).
#
#   scripts/train_level2.sh L1_RUN_DIR L1_EPOCH OUT_DIR NGPU [extra train_level2.py args...]
#
# Paper settings by default: 500 epochs, global batch 128, teacher-forced L1, 75M ViT.
# On one 46 GB L40S pass --micro_batch 64 (gradients accumulate to 128). Rerunning the
# same command resumes from OUT_DIR/checkpoints/level2_latest.pt.
#
# Plan with the SAME level-1 checkpoint (L1_EPOCH): level 1's proprio embedding is part
# of the latent the upper level predicts.
#
# Needs: the ami_jepa conda env active; AMI_JEPA_ROOT (default ~/amilabs/research/ami_jepa);
# DATASET_DIR with $DATASET_DIR/hjepa/pusht_noise_{train,val}.h5.
set -euo pipefail
L1=$(realpath "$1"); EPOCH=$2; OUT=$(realpath -m "$3"); NGPU=$4; shift 4
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
: "${DATASET_DIR:?set DATASET_DIR (needs \$DATASET_DIR/hjepa/pusht_noise_train.h5)}"
export WANDB_MODE=${WANDB_MODE:-disabled} PYTHONUNBUFFERED=1
mkdir -p "$OUT"
AMI=${AMI_JEPA_ROOT:-$HOME/amilabs/research/ami_jepa}
echo "ami_jepa $(git -C "$AMI" rev-parse HEAD) PushT_HWM $(git -C "$HERE" rev-parse HEAD) level1 $L1 epoch $EPOCH" | tee -a "$OUT/commits.txt"
if [ "$NGPU" -gt 1 ]; then
  LAUNCH=(torchrun --standalone --nproc_per_node="$NGPU")
else
  LAUNCH=(python)
fi
exec "${LAUNCH[@]}" "$HERE/train_level2.py" --l1_run "$L1" --l1_epoch "$EPOCH" --out "$OUT" "$@"
