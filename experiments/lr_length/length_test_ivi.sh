#!/bin/bash
#SBATCH --job-name=el_q06_2ep
#SBATCH --partition=all6000
#SBATCH --account=all6000users
#SBATCH --gres=gpu:rtx_6000:1
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=90G
#SBATCH -t 4-00:00:00
#SBATCH --output=/home/skalra/QueryAwareVLM/jobs/delvlm_%x_%j.out
# Length test at 0.6B: q06-el-hydra (r1) for 2 epochs instead of 0.5. The learning rate is read when the job STARTS from
# experiments/lr_length/LR (written after the learning-rate test); without that file it is r1's 2e-5, and the run is then
# a pure length comparison with r1. One GPU, batch layout and seeds as r1.
set -eo pipefail
cd /home/skalra/QueryAwareVLM
LR=2e-5; [ -s experiments/lr_length/LR ] && LR=$(tr -d '[:space:]' < experiments/lr_length/LR)
echo "learning rate $LR"
NPROC=1 bash delvlm/scripts/elastic_ivi.sh q06-sft-m3-reord q06-sft-dense576 "q06-el-hydra-2ep-lr$LR" \
  --sampler hydra --per_device_batch 8 --epochs 2 --lr "$LR"
