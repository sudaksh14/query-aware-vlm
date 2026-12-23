#!/bin/bash
#SBATCH --job-name=delvlm_stagetest
#SBATCH -p fatq
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH -t 00:30:00
#SBATCH --output=jobs/delvlm_stagetest_%j.out
# Full unit-test suite of a staging tree on CPU, one process per test file in parallel: sbatch stagetest_cpu_das6.sh DIR
source /var/scratch/skalra/minimonda3/etc/profile.d/conda.sh
export HF_HOME=/var/scratch/skalra/.cache/huggingface HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=8
cd "${1:?staging delvlm dir}" && export PYTHONPATH=$PWD || exit 2
conda activate /var/scratch/skalra/envs/delvlm-eval   # torch 2.8.0, transformers 4.57.6; also has lmms-eval
L=$(mktemp -d); trap 'rm -rf "$L"' EXIT
for t in tests/test_*.py; do ( python -m pytest -q -p no:cacheprovider "$t" > "$L/$(basename $t)" 2>&1; echo $? > "$L/$(basename $t).rc" ) & done; wait
rc=0
for r in "$L"/*.rc; do f=${r%.rc}; echo "$(basename $f) rc=$(cat $r): $(tail -1 $f)"; [ "$(cat $r)" = 0 ] || { rc=1; tail -40 $f; }; done
echo "STAGETEST rc=$rc $(date)"; exit $rc
