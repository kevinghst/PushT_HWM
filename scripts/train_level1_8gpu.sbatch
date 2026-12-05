#!/bin/bash
#SBATCH --job-name=hwm_l1_8gpu
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --partition=scaling
#SBATCH --account=scaling
#SBATCH --qos=critical
#SBATCH --gres=gpu:8
#SBATCH --cpus-per-task=128
#SBATCH --mem=1000G
#SBATCH --time=3-00:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=%x_%j.log
# DINO-WM lower level on one 8-GPU H200 node, toward the paper's 100 epochs. Same run as
# train_level1_1gpu.sbatch (global batch 256 = 32 per rank, bf16, DINO-WM LRs, L1 loss)
# except GPU count and epochs. Submit from the run dir:
#   mkdir -p ~/hwm_runs/level1_8gpu && cd ~/hwm_runs/level1_8gpu
#   sbatch ~/PushT_HWM/scripts/train_level1_8gpu.sbatch
# Extra arguments go to train.py as hydra overrides; EPOCHS (default 100) and NUM_WORKERS
# (loader workers across all ranks, default 96 = 12 per rank) come from the environment.
# Preemption (critical can still be preempted by lerun and similar) requeues the job; it, or a
# resubmission from the same dir, resumes from the last epoch's model_latest.pth.
source "$HOME/miniconda3/etc/profile.d/conda.sh"; conda activate ami_jepa
export DATASET_DIR=${DATASET_DIR:-$HOME/datasets}
export NUM_WORKERS=${NUM_WORKERS:-96}
export HYDRA_FULL_ERROR=1
echo "$(date -Is) job $SLURM_JOB_ID (restart ${SLURM_RESTART_COUNT:-0}) on $(hostname)"
exec "$HOME/PushT_HWM/scripts/train_level1.sh" "$SLURM_SUBMIT_DIR" 8 "${EPOCHS:-100}" "$@"
