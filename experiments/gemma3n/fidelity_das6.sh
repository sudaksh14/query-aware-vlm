#!/bin/bash
#SBATCH --job-name=g3n_fid
#SBATCH -p defq
#SBATCH --nodelist=node206
#SBATCH --gres=gpu:A40:1
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=64
#SBATCH -t 12:00:00
#SBATCH --output=jobs/g3n_fid_%j.out
# Gemma 3n E4B/E2B phase-asymmetric width fidelity, inference only (nested_fidelity.py). A40: E4B is 15.7 GB, E2B
# 10.9 GB (--verify holds both). Env delvlm-eval = torch 2.8.0+cu126 -> cuda12.6.
type module >/dev/null 2>&1 || source /etc/profile.d/modules.sh
module load cuda12.6/toolkit/12.6
source /var/scratch/skalra/minimonda3/etc/profile.d/conda.sh
conda activate /var/scratch/skalra/envs/delvlm-eval
python -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)" || exit 4
set -eo pipefail
export HF_HOME=/var/scratch/skalra/.cache/huggingface HF_DATASETS_CACHE=/var/scratch/skalra/.cache/huggingface/datasets
export TOKENIZERS_PARALLELISM=false
cd /home/skalra/QueryAwareVLM/experiments/gemma3n
echo "start $(date) $(hostname)"
python nested_fidelity.py --out /var/scratch/skalra/qavlm/eval_logs/gemma3n-E4B/fidelity --verify "$@"
echo "G3N DONE $(date)"
