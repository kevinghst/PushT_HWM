#!/bin/bash
# Train the HWM upper-level (level-2) world model on Push-T (train_level2.py) over the
# frozen level 1 named in config_level2.yaml (default ~/hwm_runs/level1_8gpu, epoch 100).
#
#   scripts/train_level2.sh RUN_DIR NGPU [key=value overrides...]
#
# Global batch train.batch_size (128) is split across the NGPU ranks (torchrun, one node).
# Checkpoints: RUN_DIR/checkpoints/{latest,epoch_<E>}.pt; rerunning the same command with
# the same RUN_DIR resumes from latest.pt (with the config it started with).
# Needs the ami_jepa conda env active, AMI_JEPA_ROOT (default ~/amilabs/research/ami_jepa)
# and DATASET_DIR (with $DATASET_DIR/hjepa/pusht_noise_{train,val}.h5).
set -euo pipefail
RUN=$(realpath -m "$1"); NGPU=$2; shift 2
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
AMI_JEPA=${AMI_JEPA_ROOT:-$HOME/amilabs/research/ami_jepa}
: "${DATASET_DIR:?set DATASET_DIR (needs \$DATASET_DIR/hjepa/pusht_noise_train.h5)}"
export PYTHONPATH=$AMI_JEPA:$HERE${PYTHONPATH:+:$PYTHONPATH}
mkdir -p "$RUN"
echo "$(date -Is) ami_jepa $(git -C "$AMI_JEPA" rev-parse HEAD) PushT_HWM $(git -C "$HERE" rev-parse HEAD)" | tee -a "$RUN/commits.txt"
if [ "$NGPU" -gt 1 ]; then
  LAUNCH=(torchrun --standalone --nproc_per_node="$NGPU")
else
  LAUNCH=(python)
fi
cd "$AMI_JEPA"
exec "${LAUNCH[@]}" "$HERE/train_level2.py" --out "$RUN" "$@"
