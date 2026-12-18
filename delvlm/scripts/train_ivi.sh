#!/bin/bash
#SBATCH --job-name=delvlm_train
#SBATCH --partition=all6000
#SBATCH --account=all6000users
#SBATCH --gres=gpu:rtx_6000:2
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=180G
#SBATCH -t 3-00:00:00
#SBATCH --output=/home/skalra/QueryAwareVLM/jobs/delvlm_%x_%j.out
# IvI all6000 twin of train_das6.sh (same arguments): DDP via torchrun, 2 x RTX 6000 Ada (48 GB), 16 samples/GPU;
# train.py keeps the global batch through accumulation (align 256, SFT 128), so runs compare with DAS-6 / hipster.
# IvI rules: --account all6000users; the association caps a user at 2 jobs, 2 GPUs, 32 CPUs, 190 GB, so this asks
# for exactly that; --mem is required (the default is 100 MB); no CUDA modules (the torch cu126 wheels bundle CUDA).
#   EXTRA=--unfreeze_vision sbatch --job-name=sft_q17_m3 train_ivi.sh sft Qwen/Qwen3-1.7B q17-sft-m3 q17-align 576,144,36 one
# Data: the LLaVA-Finetune copy in ~/datasets (no local scratch on ivi-cn032: TmpDisk=0); every image of the JSON is
# checked to exist first. Models: ~/.cache/huggingface (downloaded on first use). Checkpoints: ~/QueryAwareVLM/checkpoints.
# IvI reaches DAS-6 (key ~/.ssh/id_ed25519_das6, host alias das6; ~220 MB/s from ivi-cn032, 2026-12-17): a missing
# init checkpoint is fetched from DAS-6, and the final checkpoint (no checkpoint-N/) is copied there at the end.
# Data missing on IvI goes to /nvmestore/skalra (local to ivi-cn032) via a CPU-only all6000 job.
# Before the full run, a 2-step smoke (with save) on 512 samples fails a broken setup in minutes.
set -eo pipefail
source ~/miniconda3/etc/profile.d/conda.sh
conda activate prune_llm   # torch 2.8.0+cu126, transformers 4.57.6 (= DAS-6 env delvlm)
python -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)" || exit 4
export HF_HOME=/home/skalra/.cache/huggingface TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True NCCL_ASYNC_ERROR_HANDLING=1
STAGE=$1; LLM=$2; NAME=$3; INIT=${4:-}; LEVELS=${5:-576}; SAMPLING=${6:-all}
PDB=${PDB:-16}; NPROC=${NPROC:-2}
CK=/home/skalra/QueryAwareVLM/checkpoints
DAS6_CK=/var/scratch/skalra/qavlm/checkpoints
if [ "$STAGE" = align ]; then D=/home/skalra/datasets/LLaVA-Pretrain; JSON=blip_laion_cc_sbu_558k.json
else D=/home/skalra/datasets/LLaVA-Finetune; JSON=llava_v1_5_mix665k.json; fi
echo "start $(date) host=$(hostname) stage=$STAGE llm=$LLM name=$NAME init=$INIT levels=$LEVELS sampling=$SAMPLING pdb=$PDB extra=${EXTRA:-}"
nvidia-smi --query-gpu=name,memory.total --format=csv
timeout 30 ssh -o BatchMode=yes das6 true || { echo "ERROR: DAS-6 unreachable from $(hostname)"; exit 5; }
if [ -n "$INIT" ] && [ ! -f "$CK/$INIT/delvlm_config.json" ]; then
  mkdir -p "$CK/$INIT"; ssh -o BatchMode=yes das6 "tar -cf - -C $DAS6_CK/$INIT --exclude='checkpoint-*' ." | tar -xf - -C "$CK/$INIT"
fi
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
python -c "from huggingface_hub import snapshot_download as s; [s(m) for m in ['$LLM', 'openai/clip-vit-large-patch14-336']]"
cd /home/skalra/QueryAwareVLM/delvlm
export PYTHONPATH=$PWD
PORT=$((20000 + SLURM_JOB_ID % 20000))
echo "== smoke: 2 steps, save"; date
SM=$CK/smoke_$SLURM_JOB_ID
torchrun --nproc_per_node $NPROC --master_port $PORT -m delvlm.train --stage "$STAGE" --llm "$LLM" \
  --data_json $D/$JSON --image_root $D --output_dir "$SM" ${INIT:+--init $CK/$INIT} --token_levels "$LEVELS" \
  --token_sampling "$SAMPLING" --per_device_batch "$PDB" --max_steps 2 --limit 512 --workers 4 --save_steps 100000 ${EXTRA:-}
ls "$SM/delvlm_config.json" && rm -rf "$SM"
echo "== smoke OK, full run"; date
torchrun --nproc_per_node $NPROC --master_port $PORT -m delvlm.train --stage "$STAGE" --llm "$LLM" \
  --data_json $D/$JSON --image_root $D --output_dir "$CK/$NAME" ${INIT:+--init $CK/$INIT} --token_levels "$LEVELS" \
  --token_sampling "$SAMPLING" --per_device_batch "$PDB" --workers 8 --save_steps 500 ${EXTRA:-}
echo "train done $(date) -> $CK/$NAME; copying the final checkpoint to DAS-6 $DAS6_CK/$NAME"
ssh -o BatchMode=yes das6 "mkdir -p $DAS6_CK/$NAME"
tar -cf - -C "$CK/$NAME" --exclude='checkpoint-*' . | ssh -o BatchMode=yes das6 "tar -xf - -C $DAS6_CK/$NAME"
ssh -o BatchMode=yes das6 "ls -la $DAS6_CK/$NAME"
echo "done $(date)"
