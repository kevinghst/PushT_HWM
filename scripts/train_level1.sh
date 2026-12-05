#!/bin/bash
# Train the lower-level world model (DINO-WM) on Push-T with ami_jepa's train.py.
#
#   scripts/train_level1.sh RUN_DIR NGPU EPOCHS [extra hydra overrides...]
#
# Same model as the paper's DINO-WM baseline: frozen DINOv2 ViT-S/14 patch features,
# ViT predictor (window 3), 10-dim action chunks (frameskip 5), teacher-forced L1 loss
# (hwm_objectives.LatentL1), DINO-WM's learning rates, global batch 256 in bf16
# (fp32 at batch 256 does not fit a 46 GB L40S). With NGPU > 1 the global batch stays
# 256, split across ranks (torchrun, one node).
#
# Checkpoints: RUN_DIR/outputs/run/checkpoints/model_{latest,<epoch>}.pth, one per epoch;
# eval_pusht.py --run RUN_DIR reads that layout. Rerunning the same command with the same
# RUN_DIR resumes from model_latest.pth.
#
# Needs: the ami_jepa conda env active; AMI_JEPA_ROOT (default ~/amilabs/research/ami_jepa);
# DATASET_DIR with $DATASET_DIR/hjepa/pusht_noise_{train,val}.h5 (ami_jepa README,
# "Data and eval tasks"); NUM_WORKERS loader workers (default 24, total across ranks / NGPU).
set -euo pipefail
RUN=$(realpath -m "$1"); NGPU=$2; EPOCHS=$3; shift 3
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
AMI_JEPA=${AMI_JEPA_ROOT:-$HOME/amilabs/research/ami_jepa}
: "${DATASET_DIR:?set DATASET_DIR (needs \$DATASET_DIR/hjepa/pusht_noise_train.h5)}"
WORKERS=${NUM_WORKERS:-24}
[ "$NGPU" -gt 1 ] && WORKERS=$(( WORKERS / NGPU > 4 ? WORKERS / NGPU : 4 ))

cd "$AMI_JEPA"
export PYTHONPATH=$AMI_JEPA:$HERE${PYTHONPATH:+:$PYTHONPATH}
export WANDB_MODE=${WANDB_MODE:-disabled}
mkdir -p "$RUN"
echo "ami_jepa $(git rev-parse HEAD) PushT_HWM $(git -C "$HERE" rev-parse HEAD)" | tee -a "$RUN/commits.txt"

if [ "$NGPU" -gt 1 ]; then
  LAUNCH=(torchrun --standalone --nproc_per_node="$NGPU")
else
  LAUNCH=(python)
fi
"${LAUNCH[@]}" train.py env=pusht_h5 encoder=dinov2_dinowm has_decoder=false \
  objective._target_=hwm_objectives.LatentL1 \
  training.batch_size=256 training.mixed_precision=bf16 training.epochs="$EPOCHS" \
  env.num_workers="$WORKERS" \
  hydra.run.dir="$RUN/outputs/run" "$@"
