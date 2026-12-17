#!/bin/bash
#SBATCH --job-name=delvlm_fidelity
#SBATCH -p defq
#SBATCH --exclude=node205
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=64
#SBATCH -t 12:00:00
#SBATCH --output=jobs/delvlm_fidelity_%j.out
# Decode fidelity of the width axis (delvlm/fidelity.py): full-width prefill + narrow decode vs narrow in both phases,
# against the same checkpoint at full width, on detailed descriptions of COCO val2017 images.
#   sbatch fidelity_das6.sh CKPT N [N ...]       (CKPT relative to the checkpoints dir; one run per N, in sequence)
# Env vars: N_IMAGES (default 1000), BS (8), POINTS, TAG (output subdir, default fidelity), FID_ARGS (more flags, e.g.
# --tf_only), TESTS=1 (run the metric and width-equivalence unit tests first). Output: eval_logs/<CKPT>/<TAG>/N<N>/{samples.jsonl,summary.json}; a finished N is skipped.
# Env delvlm-eval = torch 2.8.0+cu126 -> cuda12.6.
type module >/dev/null 2>&1 || source /etc/profile.d/modules.sh
module load cuda12.6/toolkit/12.6
source /var/scratch/skalra/minimonda3/etc/profile.d/conda.sh
conda activate /var/scratch/skalra/envs/delvlm-eval
python -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)" || exit 4
set -eo pipefail
export HF_HOME=/var/scratch/skalra/.cache/huggingface HF_DATASETS_CACHE=/var/scratch/skalra/.cache/huggingface/datasets
export TOKENIZERS_PARALLELISM=false
cd /home/skalra/QueryAwareVLM/delvlm
export PYTHONPATH=$PWD
CKPT=${1:?checkpoint}; shift
echo "start $(date) node=$(hostname) $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1) ckpt=$CKPT N=$*"
[ "${TESTS:-0}" = 1 ] && python -m pytest -q tests/test_fidelity_metrics.py tests/test_width_equivalence.py
for N in "$@"; do
  OUT=/var/scratch/skalra/qavlm/eval_logs/$CKPT/${TAG:-fidelity}/N$N
  if [ -f "$OUT/summary.json" ]; then echo "skip N=$N (done)"; continue; fi
  python -m delvlm.fidelity --ckpt /var/scratch/skalra/qavlm/checkpoints/$CKPT --n_vis "$N" --out "$OUT" \
    --n_images "${N_IMAGES:-1000}" --bs "${BS:-8}" ${POINTS:+--points $POINTS} ${FID_ARGS:-}
done
echo "FIDELITY DONE $(date)"
