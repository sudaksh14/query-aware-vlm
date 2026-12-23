#!/bin/bash
#SBATCH --job-name=g3n_prep
#SBATCH -p fatq
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH -t 03:00:00
#SBATCH --output=jobs/g3n_prep_%j.out
# CPU only: unit tests, download of Gemma 3n E4B-it / E2B-it (gated; token in $HF_HOME/token), then a 2-image
# end-to-end run on the real weights with --verify, so the GPU job (fidelity_das6.sh) starts from a checked setup.
source /var/scratch/skalra/minimonda3/etc/profile.d/conda.sh
conda activate /var/scratch/skalra/envs/delvlm-eval
set -eo pipefail
export HF_HOME=/var/scratch/skalra/.cache/huggingface HF_DATASETS_CACHE=/var/scratch/skalra/.cache/huggingface/datasets
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=32
cd /home/skalra/QueryAwareVLM/experiments/gemma3n
# independent, so in parallel
python -m pytest -q test_nested.py & T=$!
for m in google/gemma-3n-E4B-it google/gemma-3n-E2B-it; do huggingface-cli download $m > /dev/null & D="$D $!"; done
wait $T; for p in $D; do wait $p; done
echo "tests and downloads OK $(date)"
python nested_fidelity.py --out /var/scratch/skalra/qavlm/eval_logs/_smoke/g3n --n_images 2 --bs 2 --max_new 24 --verify
echo "PREP DONE $(date)"
