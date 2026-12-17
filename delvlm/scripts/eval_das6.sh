#!/bin/bash
#SBATCH --job-name=delvlm_eval
#SBATCH -p defq
#SBATCH --exclude=node205
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH -t 12:00:00
#SBATCH --output=jobs/delvlm_eval_%j.out
# Scores one DelVLM checkpoint at one operating point with lmms-eval (delvlm/eval_lmms.py).
#   sbatch eval_das6.sh CKPT [N=576] [W_P=1.0] [W_D=W_P]
# Env vars: EXTRA_ARGS (more model_args, e.g. dtype=float32), TASKS (default FlexLLaVA's five), BS (default 1; >1 = left-padded batches), EVAL_LIMIT (subsample;
# not comparable to published numbers), TAG (output subdir, default N<N>_wp<W_P>_wd<W_D>_bs<BS>).
# On node207 (1 x A10) add -c 64 at submission (the job then holds the whole node).
# Env delvlm-eval = torch 2.8.0+cu126 -> cuda12.6.
type module >/dev/null 2>&1 || source /etc/profile.d/modules.sh
module load cuda12.6/toolkit/12.6
source /var/scratch/skalra/minimonda3/etc/profile.d/conda.sh
conda activate /var/scratch/skalra/envs/delvlm-eval
python -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)" || exit 4
set -eo pipefail
CKPT=${1:?checkpoint dir}; N=${2:-576}; WP=${3:-1.0}; WD=${4:-$WP}
TASKS=${TASKS:-mme,pope,scienceqa_img,textvqa_val,gqa}
BS=${BS:-1}
TAG=${TAG:-N${N}_wp${WP}_wd${WD}_bs${BS}}
LIMIT_ARG=""
[ -n "$EVAL_LIMIT" ] && LIMIT_ARG="--limit $EVAL_LIMIT" && echo "WARNING: --limit $EVAL_LIMIT (subsample)"
export HF_HOME=/var/scratch/skalra/.cache/huggingface HF_DATASETS_CACHE=/var/scratch/skalra/.cache/huggingface/datasets
export TOKENIZERS_PARALLELISM=false
cd /home/skalra/QueryAwareVLM/delvlm
export PYTHONPATH=$PWD
OUT=/var/scratch/skalra/qavlm/eval_logs/$(basename "$CKPT")/$TAG
mkdir -p "$OUT"
echo "ckpt=$CKPT N=$N w_p=$WP w_d=$WD bs=$BS tasks=$TASKS node=$(hostname) $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
python -m delvlm.eval_lmms --model delvlm \
  --model_args "pretrained=$CKPT,n_vis=$N,prefill_width=$WP,decode_width=$WD${EXTRA_ARGS:+,$EXTRA_ARGS}" \
  --tasks "$TASKS" --batch_size "$BS" $LIMIT_ARG --log_samples --log_samples_suffix "$TAG" --output_path "$OUT"
echo "EVAL DONE $(date) -> $OUT"
