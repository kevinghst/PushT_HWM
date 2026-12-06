#!/bin/bash
#SBATCH --job-name=hwm_eval
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --partition=scaling
#SBATCH --account=scaling
#SBATCH --qos=critical
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=180G
#SBATCH --time=20:00:00
#SBATCH --output=%x_%j.log
# One Push-T planning eval (eval_pusht.py) on one H200:
#   sbatch scripts/eval_pusht_1gpu.sbatch RUN_DIR CONFIG TASKS OUT_DIR SEED [key=value ...]
# e.g. the paper's flat d = 75 check on the 8-GPU level-1 run:
#   sbatch scripts/eval_pusht_1gpu.sbatch ~/hwm_runs/level1_8gpu config_flat_paper_d75.yaml \
#     ~/datasets/hjepa/tasks/pusht_goal_offset_75_val.pkl ~/hwm_runs/level1_8gpu/eval/flat_d75_s42 42 row_chunk=1500
# DINO-WM rollouts are large: all n_tasks x num_samples rows at once do not fit (88 GB for one
# tensor at 50 x 300), so pass row_chunk: 3000 for d = 25 (peak ~120 GB of 140); 1500 for d = 75
# (horizon 15: 3000 rows run out of memory).
set -euo pipefail
RUN=$1; CONFIG=$2; TASKS=$3; OUT=$4; SEED=$5; shift 5
source "$HOME/miniconda3/etc/profile.d/conda.sh"; conda activate ami_jepa
export DATASET_DIR=${DATASET_DIR:-$HOME/datasets}
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
HERE=$HOME/PushT_HWM
echo "$(date -Is) job $SLURM_JOB_ID on $(hostname); PushT_HWM $(git -C "$HERE" rev-parse HEAD)" \
  "ami_jepa $(git -C "${AMI_JEPA_ROOT:-$HOME/amilabs/research/ami_jepa}" rev-parse HEAD)"
cd "$HERE"
python eval_pusht.py --run "$RUN" --config "$CONFIG" --tasks "$TASKS" --out "$OUT" --seed "$SEED" "$@"
echo "$(date -Is) done"
