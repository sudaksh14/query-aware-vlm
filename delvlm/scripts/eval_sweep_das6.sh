#!/bin/bash
#SBATCH --job-name=delvlm_evsweep
#SBATCH -p defq
#SBATCH --exclude=node205
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH -t 48:00:00
#SBATCH --output=jobs/delvlm_evsweep_%j.out
# Scores a list of operating points with lmms-eval (delvlm/eval_lmms.py), one lane per GPU of the node.
#   sbatch --nodelist=node208 --gres=gpu:A10:2 -c 64 eval_sweep_das6.sh LIST
# LIST lines: CKPT N W_P W_D [EXTRA_ARGS]   (CKPT relative to the checkpoints dir; blank lines and '#' skipped)
# Several jobs can drain the same LIST: a point is claimed atomically (mkdir <out>.claim) and a point with a
# <out>.done marker is skipped, so a resubmission resumes. A failed point leaves <out>.failed; remove it and its
# .claim to retry. Env vars as eval_das6.sh: TASKS, BS (default 1), EVAL_LIMIT; GROUP (task-set name, e.g. longans:
# outputs then go to eval_logs/<ckpt>/<GROUP>/<tag>; unset = the short-answer group's eval_logs/<ckpt>/<tag>).
# Our own lmms-eval tasks (delvlm/lmms_tasks: chartqa_cot, mathvista_testmini_cot, mmmu_val_cot) are always included.
# Env delvlm-eval = torch 2.8.0+cu126 -> cuda12.6.
type module >/dev/null 2>&1 || source /etc/profile.d/modules.sh
module load cuda12.6/toolkit/12.6
source /var/scratch/skalra/minimonda3/etc/profile.d/conda.sh
conda activate /var/scratch/skalra/envs/delvlm-eval
python -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)" || exit 4
LIST=$(readlink -f "${1:?list file}")
TASKS=${TASKS:-mme,pope,scienceqa_img,textvqa_val,gqa}
BS=${BS:-1}
LIMIT_ARG=""
[ -n "$EVAL_LIMIT" ] && LIMIT_ARG="--limit $EVAL_LIMIT" && echo "WARNING: --limit $EVAL_LIMIT (subsample)"
export HF_HOME=/var/scratch/skalra/.cache/huggingface HF_DATASETS_CACHE=/var/scratch/skalra/.cache/huggingface/datasets
export TOKENIZERS_PARALLELISM=false
# Java for pycocoevalcap's METEOR (COCO / NoCaps): the compute nodes have none; own env, see fetch_java_das6.sh
[ -x /var/scratch/skalra/envs/openjdk/bin/java ] && export PATH=/var/scratch/skalra/envs/openjdk/bin:$PATH
cd /home/skalra/QueryAwareVLM/delvlm
export PYTHONPATH=$PWD
CK=/var/scratch/skalra/qavlm/checkpoints
TASK_DIR=$PWD/delvlm/lmms_tasks
EV=${EV_ROOT:-/var/scratch/skalra/qavlm/eval_logs}   # EV_ROOT: e.g. a smoke dir, so subsampled runs never mark real points done
NGPU=$(nvidia-smi -L | wc -l)
echo "start $(date) node=$(hostname) gpus=$NGPU list=$LIST group=${GROUP:-short} tasks=$TASKS bs=$BS"

lane() {
  local gpu=$1 ck n wp wd extra tag out
  while read -r ck n wp wd extra; do
    [[ -z "$ck" || "$ck" == \#* ]] && continue
    tag=N${n}_wp${wp}_wd${wd}_bs${BS}${extra:+_${extra//[=,]/-}}
    out=$EV/$ck/${GROUP:+$GROUP/}$tag
    mkdir -p "$(dirname "$out")"
    [ -e "$out.done" ] && continue
    mkdir "$out.claim" 2>/dev/null || continue
    echo "[gpu$gpu] $(date +%F_%T) start $ck $tag"
    mkdir -p "$out"
    if CUDA_VISIBLE_DEVICES=$gpu python -m delvlm.eval_lmms --model delvlm \
        --model_args "pretrained=$CK/$ck,n_vis=$n,prefill_width=$wp,decode_width=$wd${extra:+,$extra}" \
        --include_path "$TASK_DIR" --tasks "$TASKS" --batch_size "$BS" $LIMIT_ARG --log_samples --log_samples_suffix "$tag" \
        --output_path "$out" < /dev/null > "$out/eval.log" 2>&1 \
        && [ -n "$(find "$out" -name results.json -newer "$out.claim" 2>/dev/null)" ]; then  # lmms-eval exits 0 on errors
      touch "$out.done"; echo "[gpu$gpu] $(date +%F_%T) done  $ck $tag"
    else
      touch "$out.failed"; echo "[gpu$gpu] $(date +%F_%T) FAIL  $ck $tag (see $out/eval.log)"
    fi
  done < "$LIST"
}
for g in $(seq 0 $((NGPU - 1))); do lane "$g" & sleep 20; done
wait
echo "SWEEP DONE $(date)"
