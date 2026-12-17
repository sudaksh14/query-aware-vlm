#!/bin/bash
#SBATCH --job-name=longans_check
#SBATCH -p fatq
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=64
#SBATCH -t 4:00:00
#SBATCH --output=jobs/longans_check_%j.out
# CPU only (GPU nodes busy with the short-answer sweep): plumbing check of the long-answer task group.
# 1. extractor unit tests; 2. lmms-eval on q06-sft-m3 at (576, 1), fp32 on CPU, a few docs per task: the tasks load
# through --include_path, prompts render, extraction and aggregation run. Accuracy and timing here mean nothing.
source /var/scratch/skalra/minimonda3/etc/profile.d/conda.sh
conda activate /var/scratch/skalra/envs/delvlm-eval
set -o pipefail
export HF_HOME=/var/scratch/skalra/.cache/huggingface HF_DATASETS_CACHE=/var/scratch/skalra/.cache/huggingface/datasets
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=32
[ -x /var/scratch/skalra/envs/openjdk/bin/java ] && export PATH=/var/scratch/skalra/envs/openjdk/bin:$PATH
cd /home/skalra/QueryAwareVLM/delvlm
export PYTHONPATH=$PWD
echo "start $(date) $(hostname)"
python -m pytest -q tests/test_longans_extract.py || exit 3
OUT=/var/scratch/skalra/qavlm/eval_logs/_smoke/q06-sft-m3/longans_cpu_${SLURM_JOB_ID}
mkdir -p $OUT
python -m delvlm.eval_lmms --model delvlm \
  --model_args "pretrained=/var/scratch/skalra/qavlm/checkpoints/q06-sft-m3,n_vis=576,device=cpu,dtype=float32,max_new_tokens=512" \
  --include_path delvlm/lmms_tasks --tasks "${TASKS:-chartqa_cot,mathvista_testmini_cot,mmmu_val_cot,coco2017_cap_val,nocaps_val}" \
  --batch_size 1 --limit ${LIMIT:-4} --log_samples --log_samples_suffix cpu_check --output_path $OUT
rc=$?; ls $OUT/*/results.json >/dev/null 2>&1 || rc=5   # lmms-eval exits 0 on errors
echo "done rc=$rc $(date)"; exit $rc
