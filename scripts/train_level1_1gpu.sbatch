#!/bin/bash
#SBATCH --job-name=hwm_l1_1gpu
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --partition=main
#SBATCH --account=open_research
#SBATCH --qos=normal
#SBATCH --cpus-per-task=32
#SBATCH --gres=gpu:1
#SBATCH --mem=160G
#SBATCH --time=36:00:00
#SBATCH --output=%x_%j.log
# DINO-WM lower level, 1 L40S, 10 epochs (~2.5 h each). Submit from the run dir:
#   mkdir -p ~/hwm_runs/level1_1gpu && cd ~/hwm_runs/level1_1gpu
#   sbatch ~/PushT_HWM/scripts/train_level1_1gpu.sbatch
# Resubmitting the same way resumes from the last epoch's checkpoint.
source "$HOME/miniforge3/etc/profile.d/conda.sh"; conda activate ami_jepa
export DATASET_DIR=${DATASET_DIR:-$HOME/datasets}
exec "$HOME/PushT_HWM/scripts/train_level1.sh" "$SLURM_SUBMIT_DIR" 1 10
