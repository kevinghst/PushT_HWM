#!/bin/bash
#SBATCH --job-name=hwm_eval_pack
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --partition=scaling
#SBATCH --account=scaling
#SBATCH --qos=critical
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=64
#SBATCH --mem=720G
#SBATCH --time=20:00:00
#SBATCH --output=%x_%j.log
# Several Push-T evals in one job, one per GPU, in parallel: the critical QOS runs at most
# 2 jobs per user, so separate one-GPU jobs would run one after another.
#   sbatch --gres=gpu:N scripts/eval_pusht_pack.sbatch EVALS_FILE
# EVALS_FILE: one eval per line, eval_pusht_1gpu.sbatch's arguments
# (RUN_DIR CONFIG TASKS OUT_DIR SEED [key=value ...]); '#' lines are skipped. Line i runs
# on GPU i mod N (more lines than GPUs queue up on their GPU), its log in OUT_DIR.log.
set -uo pipefail
HERE=$HOME/PushT_HWM
NGPU=$(nvidia-smi -L | wc -l)
mapfile -t EVALS < <(grep -v -e '^\s*#' -e '^\s*$' "$1")
echo "$(date -Is) job $SLURM_JOB_ID on $(hostname): ${#EVALS[@]} evals on $NGPU GPUs"
for g in $(seq 0 $((NGPU - 1))); do
  (
    for i in $(seq "$g" "$NGPU" $((${#EVALS[@]} - 1))); do
      eval "A=(${EVALS[$i]})"  # expand ~ and $HOME in the file's paths
      echo "$(date -Is) GPU $g: ${A[3]}"
      CUDA_VISIBLE_DEVICES=$g bash "$HERE/scripts/eval_pusht_1gpu.sbatch" "${A[@]}" > "${A[3]}.log" 2>&1
      echo "$(date -Is) GPU $g: ${A[3]} exit $?"
    done
  ) &
done
wait
echo "$(date -Is) all done"
