#!/bin/bash
#SBATCH --job-name=el_q06_lr1e-4
#SBATCH -p defq
#SBATCH --nodelist=node206
#SBATCH --gres=gpu:A40:1
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=64
#SBATCH -t 44:00:00
#SBATCH --output=jobs/delvlm_%x_%j.out
# Learning-rate test at 0.6B: q06-el-hydra (r1, job 28682) again with ONE change, --lr 1e-4 instead of 2e-5.
# Same node, one GPU, batch layout and seeds as r1, so the data order and the sampled operating points are the same.
# Why: docs/elastic_training_literature.md. Pass (against r1): KL at w_d 0.5 below 0.604 with a paired 95% interval that
# excludes zero, and the full model within 1 average point of 54.60 / 52.35 / 49.21.
#   sbatch lr_test_das6.sh [LR] [NAME]
set -eo pipefail
cd /home/skalra/QueryAwareVLM
export NPROC=1
LR=${1:-1e-4}; NAME=${2:-q06-el-hydra-lr$LR}
CK=/var/scratch/skalra/qavlm/checkpoints
[ -e "$CK/$NAME" ] && { echo "ERROR: $CK/$NAME exists"; exit 7; }
ARGS="--sampler hydra --per_device_batch 8 --epochs 0.5 --lr $LR"
echo "== smoke: 12 steps (covers the per-width log at step 10) and save"
bash delvlm/scripts/elastic_das6.sh elastic q06-sft-m3-reord q06-sft-dense576 smoke_$SLURM_JOB_ID $ARGS --max_steps 12 --limit 2048
[ -f "$CK/smoke_$SLURM_JOB_ID/delvlm_config.json" ] && rm -rf "$CK/smoke_$SLURM_JOB_ID"
echo "== smoke OK, full run"
bash delvlm/scripts/elastic_das6.sh elastic q06-sft-m3-reord q06-sft-dense576 "$NAME" $ARGS
