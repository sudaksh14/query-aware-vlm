#!/bin/bash
#SBATCH --job-name=delvlm_elastic
#SBATCH --partition=all6000
#SBATCH --account=all6000users
#SBATCH --gres=gpu:rtx_6000:1
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=90G
#SBATCH -t 2-00:00:00
#SBATCH --output=/home/skalra/QueryAwareVLM/jobs/delvlm_%x_%j.out
# IvI all6000 twin of elastic_das6.sh (mode elastic, same arguments). Default 1 x RTX 6000 Ada (48 GB), i.e. half of the
# user's association cap (2 jobs, 2 GPUs, 32 CPUs, 190 GB). For 2 GPUs: NPROC=2 sbatch --gres=gpu:rtx_6000:2 -c 32 --mem=180G.
# NPROC changes which operating points are drawn (one stream per rank): use the same NPROC as the run compared with.
#   sbatch --job-name=el_x elastic_ivi.sh INIT TEACHER NAME [train_elastic args]
# Missing init / teacher checkpoints are fetched from DAS-6; the final checkpoint and trainer_state.json (loss curves) are
# copied there at the end. A 2-step smoke (with save) runs first. torch 2.8.0+cu126, no CUDA module on IvI.
set -eo pipefail
source ~/miniconda3/etc/profile.d/conda.sh
conda activate prune_llm
python -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)" || exit 4
export HF_HOME=/home/skalra/.cache/huggingface TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True NCCL_ASYNC_ERROR_HANDLING=1
INIT=${1:?init}; TEACHER=${2:?teacher}; NAME=${3:?name}; shift 3
NPROC=${NPROC:-1}
CK=/home/skalra/QueryAwareVLM/checkpoints
DAS6_CK=/var/scratch/skalra/qavlm/checkpoints
D=/home/skalra/datasets/LLaVA-Finetune; JSON=llava_v1_5_mix665k.json
echo "start $(date) host=$(hostname) init=$INIT teacher=$TEACHER name=$NAME nproc=$NPROC args=$*"
nvidia-smi --query-gpu=name,memory.total --format=csv
[ -e "$CK/$NAME" ] && { echo "ERROR: $CK/$NAME exists"; exit 7; }
timeout 30 ssh -o BatchMode=yes das6 true || { echo "ERROR: DAS-6 unreachable from $(hostname)"; exit 5; }
for c in "$INIT" "$TEACHER"; do
  [ -f "$CK/$c/delvlm_config.json" ] && continue
  echo "fetching $c from DAS-6"; mkdir -p "$CK/$c"
  ssh -o BatchMode=yes das6 "tar -cf - -C $DAS6_CK/$c --exclude='checkpoint-*' ." | tar -xf - -C "$CK/$c"
done
python - "$D" "$JSON" <<'PY'
import json, os, sys
root, js = sys.argv[1], sys.argv[2]
imgs = sorted({r["image"] for r in json.load(open(os.path.join(root, js))) if "image" in r})
miss = [p for p in imgs if not os.path.exists(os.path.join(root, p))]
print(f"data check: {len(imgs)} images referenced, {len(miss)} missing", miss[:5])
# The loader skips unreadable images (data.py), as every DAS-6 run did: ocr_vqa/images/689852649.jpg is missing
# from both copies (DAS-6 and IvI have the same 207566 ocr_vqa files). Fail only on a real gap.
sys.exit(1 if len(miss) > 10 else 0)
PY
python -c "from huggingface_hub import snapshot_download as s; s('openai/clip-vit-large-patch14-336')"
cd /home/skalra/QueryAwareVLM/delvlm
export PYTHONPATH=$PWD
PORT=$((20000 + SLURM_JOB_ID % 20000))
run() { torchrun --nproc_per_node $NPROC --master_port $PORT -m delvlm.train_elastic --init "$CK/$INIT" --teacher "$CK/$TEACHER" \
  --data_json $D/$JSON --image_root $D "$@"; }
echo "== smoke: 2 steps, save"; date
SM=$CK/smoke_$SLURM_JOB_ID
run --output_dir "$SM" --workers 4 --save_steps 100000 "$@" --max_steps 2 --limit 512
ls "$SM/delvlm_config.json" && rm -rf "$SM"
echo "== smoke OK, full run"; date
run --output_dir "$CK/$NAME" --workers 8 --save_steps 500 "$@"
cp "$(ls -td "$CK/$NAME"/checkpoint-*/ | head -1)trainer_state.json" "$CK/$NAME/"
echo "train done $(date) -> $CK/$NAME; copying to DAS-6"
ssh -o BatchMode=yes das6 "mkdir -p $DAS6_CK/$NAME"
tar -cf - -C "$CK/$NAME" --exclude='checkpoint-*' . | ssh -o BatchMode=yes das6 "tar -xf - -C $DAS6_CK/$NAME"
ssh -o BatchMode=yes das6 "ls -la $DAS6_CK/$NAME"
echo "done $(date)"
