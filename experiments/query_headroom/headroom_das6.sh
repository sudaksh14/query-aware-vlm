#!/bin/bash
#SBATCH --job-name=headroom
#SBATCH -p fatq
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH -t 1:00:00
#SBATCH --output=jobs/delvlm_%x_%j.out
# CPU only: visual-token headroom for a query-aware controller, from finished per-question evaluations.
#   [TASKS=gqa,...] [TAG=_x] sbatch headroom_das6.sh RUN [OTHER]   names under eval_logs/; output results/query_headroom/
source /var/scratch/skalra/minimonda3/etc/profile.d/conda.sh
conda activate /var/scratch/skalra/envs/${ENVN:-delvlm-eval}
set -eo pipefail
cd /home/skalra/QueryAwareVLM/experiments/query_headroom
E=/var/scratch/skalra/qavlm/eval_logs; OUT=/var/scratch/skalra/qavlm/results/query_headroom; mkdir -p $OUT
python -m pytest -q test_token_headroom.py
python token_headroom.py --run $E/$1 ${2:+--other $E/$2} ${TASKS:+--tasks $TASKS} --out $OUT/$1${2:+__from_$2}${TAG:-}.json
