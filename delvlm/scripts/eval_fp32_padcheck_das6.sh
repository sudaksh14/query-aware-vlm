#!/bin/bash
#SBATCH --job-name=delvlm_padfp32
#SBATCH -p defq
#SBATCH --exclude=node205
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH -t 02:00:00
#SBATCH --output=jobs/delvlm_padfp32_%j.out
# Is the 5% bs1-vs-bs8 disagreement of smoke 28686 (bf16) numerical or a padding bug? Same 100 docs/task in fp32.
# A padding bug survives fp32; bf16 near-ties shrink sharply. Env delvlm-eval = torch 2.8.0+cu126 -> cuda12.6.
set -eo pipefail
CKPT=${1:-/var/scratch/skalra/qavlm/checkpoints/q06-align}
S=/home/skalra/QueryAwareVLM/delvlm/scripts
export TASKS=mme,pope,scienceqa_img,textvqa_val EVAL_LIMIT=100 EXTRA_ARGS=dtype=float32
for bs in 1 8; do BS=$bs TAG=fp32_bs$bs bash $S/eval_das6.sh "$CKPT" 144 1.0 1.0; done
source /var/scratch/skalra/minimonda3/etc/profile.d/conda.sh; conda activate /var/scratch/skalra/envs/delvlm-eval
L=/var/scratch/skalra/qavlm/eval_logs/$(basename "$CKPT")
echo "== fp32 bs1 vs bs8"; python $S/compare_samples.py $L/fp32_bs1 $L/fp32_bs8
echo "== bf16 bs1 vs bs8 (smoke 28686)"; python $S/compare_samples.py $L/smoke_bs1_w1.0 $L/smoke_bs8_w1.0
