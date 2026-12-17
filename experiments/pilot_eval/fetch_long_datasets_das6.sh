#!/bin/bash
#SBATCH --job-name=fetch_longds
#SBATCH -p fatq
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH -t 12:00:00
#SBATCH --output=jobs/fetch_longds_%j.out
# CPU only. Caches the long-answer benchmarks' HF datasets (plan, evaluation protocol: COCO captions, NoCaps,
# ChartQA, MathVista, MMMU) in the shared HF cache, with the delvlm-eval env's datasets 2.16.1, i.e. the format
# lmms-eval 0.1.2 reads. No GPU, so no CUDA module.
source /var/scratch/skalra/minimonda3/etc/profile.d/conda.sh
conda activate /var/scratch/skalra/envs/delvlm-eval
export HF_HOME=/var/scratch/skalra/.cache/huggingface HF_DATASETS_CACHE=/var/scratch/skalra/.cache/huggingface/datasets
echo "start $(date) $(hostname)"
python - <<'EOF'
import time
from datasets import load_dataset
for path, name in [("lmms-lab/COCO-Caption2017", None), ("lmms-lab/NoCaps", None), ("lmms-lab/ChartQA", None),
                   ("AI4Math/MathVista", None), ("lmms-lab/MMMU", None)]:
    t = time.time()
    for attempt in range(3):
        try:
            ds = load_dataset(path, name, token=True)
            print(f"OK {path}: " + ", ".join(f"{k}={len(v)}" for k, v in ds.items()) + f" ({time.time() - t:.0f} s)", flush=True)
            break
        except Exception as e:
            print(f"retry {attempt} {path}: {type(e).__name__}: {e}", flush=True)
            time.sleep(60)
    else:
        print(f"FAILED {path}", flush=True)
EOF
echo "done $(date)"
