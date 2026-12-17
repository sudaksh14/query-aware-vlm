#!/bin/bash
#SBATCH --job-name=qavlm_wbench
#SBATCH -p defq
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH -t 03:00:00
#SBATCH --output=jobs/microbench_%j.out
# Stage 0, task 2 on a GPU proxy (the Orin Nano is not reachable from the cluster).
# Submit with the GPU type and node, e.g.
#   sbatch --nodelist=node207 --gres=gpu:A10:1 --cpus-per-task=64 --exclude=node205 run_microbench_das6.sh A10
#   sbatch --nodelist=node206 --gres=gpu:A40:1 --cpus-per-task=64 --exclude=node205 run_microbench_das6.sh A40
# Stack: env delvlm = torch 2.8.0+cu126  ->  module cuda12.6/toolkit/12.6
type module >/dev/null 2>&1 || source /etc/profile.d/modules.sh
module load cuda12.6/toolkit/12.6
source /var/scratch/skalra/minimonda3/etc/profile.d/conda.sh
conda activate /var/scratch/skalra/envs/delvlm
python -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)" || exit 4
export HF_HOME=/var/scratch/skalra/.cache/huggingface
export HF_HUB_OFFLINE=1
TAG=${1:-gpu}
OUT=/home/skalra/QueryAwareVLM/results/stage0/microbench_${TAG}_${SLURM_JOB_ID}.jsonl
mkdir -p "$(dirname "$OUT")"
nvidia-smi --query-gpu=name,clocks.max.sm,memory.total --format=csv
cd /home/skalra/QueryAwareVLM/experiments/stage0
SCRIPT=${SCRIPT:-width_microbench.py}
python "$SCRIPT" --out "$OUT" "${@:2}"   # extra args, e.g. --models google/gemma-3-1b-it; SCRIPT=width_microbench_v2.py for v2
echo "done $(date) -> $OUT"
