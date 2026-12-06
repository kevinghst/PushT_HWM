#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --partition=main
#SBATCH --account=open_research
#SBATCH --qos=normal
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:1
#SBATCH --mem=96G
#SBATCH --time=24:00:00
#SBATCH --output=%x_%j.log
# One Push-T planning eval (eval_pusht.py) on one GPU. Submit from the folder that should
# hold the results; NAME becomes the output subfolder:
#   sbatch -J NAME ~/PushT_HWM/scripts/eval_pusht.sbatch --run RUN_DIR --config CFG [eval_pusht args...]
source "$HOME/miniforge3/etc/profile.d/conda.sh"; conda activate ami_jepa
export DATASET_DIR=${DATASET_DIR:-$HOME/datasets} WANDB_MODE=disabled PYTHONUNBUFFERED=1
cd "$HOME/PushT_HWM"
echo "PushT_HWM $(git rev-parse HEAD) $(git status --porcelain | wc -l) uncommitted; host $(hostname)"
exec python eval_pusht.py --out "$SLURM_SUBMIT_DIR/$SLURM_JOB_NAME" "$@"
