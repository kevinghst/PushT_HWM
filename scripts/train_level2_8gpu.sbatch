#!/bin/bash
#SBATCH --job-name=hwm_l2_8gpu
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --partition=scaling
#SBATCH --account=scaling
#SBATCH --qos=critical
#SBATCH --gres=gpu:8
#SBATCH --cpus-per-task=128
#SBATCH --mem=1000G
#SBATCH --time=2-00:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=%x_%j.log
# HWM upper level (level 2) on one 8-GPU H200 node over the frozen 8-GPU level 1
# (config_level2.yaml: paper's 75M predictor, 500 epochs of one segment per episode,
# global batch 128 = 16 per rank, bf16, L1). Submit from the run dir:
#   mkdir -p ~/hwm_runs/level2_8gpu && cd ~/hwm_runs/level2_8gpu
#   sbatch ~/PushT_HWM/scripts/train_level2_8gpu.sbatch [key=value overrides...]
# Preemption requeues the job; it, or a resubmission from the same dir, resumes from
# checkpoints/latest.pt (written every 10 epochs).
source "$HOME/miniconda3/etc/profile.d/conda.sh"; conda activate ami_jepa
export DATASET_DIR=${DATASET_DIR:-$HOME/datasets}
export HYDRA_FULL_ERROR=1
echo "$(date -Is) job $SLURM_JOB_ID (restart ${SLURM_RESTART_COUNT:-0}) on $(hostname)"
exec "$HOME/PushT_HWM/scripts/train_level2.sh" "$SLURM_SUBMIT_DIR" 8 "$@"
