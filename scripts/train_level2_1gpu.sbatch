#!/bin/bash
#SBATCH --job-name=hwm_l2_1gpu
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --partition=main
#SBATCH --account=open_research
#SBATCH --qos=normal
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:1
#SBATCH --mem=128G
#SBATCH --time=48:00:00
#SBATCH --output=%x_%j.log
# HWM upper level on 1 L40S (~1.5 s/step, 146 steps/epoch: ~30 h for 500 epochs).
# Submit from the output dir:  sbatch ~/PushT_HWM/scripts/train_level2_1gpu.sbatch L1_RUN_DIR L1_EPOCH
# Resubmitting the same way resumes.
source "$HOME/miniforge3/etc/profile.d/conda.sh"; conda activate ami_jepa
export DATASET_DIR=${DATASET_DIR:-$HOME/datasets}
exec "$HOME/PushT_HWM/scripts/train_level2.sh" "$1" "$2" "$SLURM_SUBMIT_DIR" 1 --micro_batch 64 --workers 12
