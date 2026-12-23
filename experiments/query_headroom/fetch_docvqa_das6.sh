#!/bin/bash
#SBATCH --job-name=fetch_docvqa
#SBATCH -p fatq
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH -t 6:00:00
#SBATCH --output=jobs/%x_%j.out
# CPU only: caches lmms-lab/DocVQA (config DocVQA) in the format lmms-eval reads (env delvlm-eval, datasets 2.16.1).
source /var/scratch/skalra/minimonda3/etc/profile.d/conda.sh
conda activate /var/scratch/skalra/envs/delvlm-eval
export HF_HOME=/var/scratch/skalra/.cache/huggingface HF_DATASETS_CACHE=/var/scratch/skalra/.cache/huggingface/datasets
python - <<'P'
import sys, time
from datasets import load_dataset
for k in range(3):
    try:
        d = load_dataset("lmms-lab/DocVQA", "DocVQA", token=True)
        print("OK", {s: len(v) for s, v in d.items()}); sys.exit(0)
    except Exception as e:
        print("retry", k, type(e).__name__, e, flush=True); time.sleep(60)
sys.exit(1)
P
