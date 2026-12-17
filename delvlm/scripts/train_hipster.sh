#!/bin/bash
#SBATCH --job-name=delvlm_train
#SBATCH --partition=capacity
#SBATCH --gres=gpu:l4:4
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=64
#SBATCH -t 60:00:00
#SBATCH --output=jobs/delvlm_%x_%j.out
# Hipster twin of train_das6.sh (same arguments): DDP via torchrun on one capacity node, 4 x L4 (24 GB), 16 CPUs per
# GPU, 8 samples per GPU; train.py keeps the global batch (accumulation), so runs compare with the DAS-6 ones.
# (performance, 2 x RTX 6000 Ada: --partition=performance --gres=gpu:rtx_6000_ada:2 -c 64 + NPROC=2 PDB=16; its queue
# was ~3.5 weeks on 2026-12-09 against ~2.5 days here.) No --exclusive, no --mem (hipster fair use).
# Before the run: missing HF model snapshots are fetched from DAS-6's cache, and a 2-step smoke run (with save and the
# DAS-6 copy) runs on the streamed data, so a broken setup fails in minutes, not at the end.
#   sbatch --job-name=align_q17 train_hipster.sh align Qwen/Qwen3-1.7B q17-align
#   sbatch --job-name=sft_q06_m3one train_hipster.sh sft Qwen/Qwen3-0.6B q06-sft-m3one q06-align 576,144,36,9 one
# Data: streamed from DAS-6 over SSH into this node's /local_scratch (removed on exit), as FlexLLaVA's hipster jobs.
#   DAS-6 sshd throttles bursts (~8-9 connections): at most 5 parallel streams here, each retried.
# Checkpoints: /scratch/skalra/qavlm/checkpoints (wiped every few weeks). The final checkpoint (no checkpoint-N/
# trainer state) is copied to DAS-6 /var/scratch/skalra/qavlm/checkpoints at the end, where evals run.
# Env my_env = torch 2.8.0+cu128 -> module cuda/12.9.1.
module load cuda/12.9.1
eval "$(conda shell.bash hook)"
conda activate my_env
python -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)" || exit 4
set -eo pipefail
export HF_HOME=/home/skalra/flexllava_saves/cache/huggingface HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True NCCL_ASYNC_ERROR_HANDLING=1
STAGE=$1; LLM=$2; NAME=$3; INIT=${4:-}; LEVELS=${5:-576}; SAMPLING=${6:-all}
PDB=${PDB:-8}; NPROC=${NPROC:-4}
DAS6=fs2.das6.science.uva.nl
CK=/scratch/skalra/qavlm/checkpoints
DAS6_CK=/var/scratch/skalra/qavlm/checkpoints
LOCAL=/local_scratch/$USER/delvlm_$SLURM_JOB_ID
mkdir -p "$CK" "$LOCAL"
trap 'rm -rf "$LOCAL"' EXIT
fetch_model() {  # HF snapshot from DAS-6's cache if hipster's cache lacks it
  local d=models--${1//\//--}
  [ -d "$HF_HOME/hub/$d/snapshots" ] && return 0
  echo "fetching $1 from DAS-6 HF cache"; mkdir -p "$HF_HOME/hub"
  ssh -o BatchMode=yes $DAS6 "tar -cf - -C /var/scratch/skalra/.cache/huggingface/hub $d" | tar -xf - -C "$HF_HOME/hub"
}
echo "start $(date) host=$(hostname) stage=$STAGE llm=$LLM name=$NAME init=$INIT levels=$LEVELS sampling=$SAMPLING pdb=$PDB"
nvidia-smi --query-gpu=name,memory.total --format=csv
timeout 20 ssh -o BatchMode=yes -o ConnectTimeout=10 $DAS6 true || { echo "ERROR: DAS-6 unreachable from $(hostname)"; exit 5; }
fetch_model "$LLM"; fetch_model openai/clip-vit-large-patch14-336
case "${EXTRA:-}" in *mobilenetv5*)  # MobileNetV5 backend (Gemma 3n): weights + timm >= 1.0.16 in the env
  fetch_model timm/mobilenetv5_300m.gemma3n
  python -c "import timm,sys; sys.exit(0 if 'mobilenetv5_300m' in timm.list_models('mobilenetv5*') else 1)" \
    || { echo "ERROR: timm with mobilenetv5 missing in $CONDA_PREFIX"; exit 6; } ;;
esac
(cd /home/skalra/QueryAwareVLM/delvlm && PYTHONPATH=$PWD python -c "import delvlm.train, delvlm.ssa; print('delvlm import OK')")

stream() {  # stream <das6 dir> <entries...> -> $LOCAL/<basename of dir>, 3 attempts
  local src=$1; shift
  local dst=$LOCAL/$(basename "$src"); mkdir -p "$dst"
  for a in 1 2 3; do
    ssh -o BatchMode=yes $DAS6 "tar -cf - -C $src $*" | tar -xf - -C "$dst" && return 0
    echo "stream $src ($*) attempt $a failed; retrying"; sleep $((30 * a))
  done
  return 1
}
if [ "$STAGE" = align ]; then
  SRC=/var/scratch/skalra/flexllava/data/LLaVA-Pretrain; JSON=blip_laion_cc_sbu_558k.json; NEED=35
  mapfile -t ITEMS < <(ssh -o BatchMode=yes $DAS6 "find $SRC -mindepth 1 -maxdepth 1 -type d -printf '%f\n'" | sort)
  NPAR=4
else
  SRC=/var/scratch/skalra/flexllava/data/LLaVA-Finetune; JSON=llava_v1_5_mix665k.json; NEED=75
  ITEMS=(coco gqa ocr_vqa textvqa vg); NPAR=5
fi
AVAIL=$(df --output=avail -BG "$LOCAL" | tail -1 | tr -dc '0-9')
[ "$AVAIL" -ge "$NEED" ] || { echo "ERROR: $AVAIL GB free on /local_scratch, need $NEED"; exit 6; }
echo "streaming ${#ITEMS[@]} entries of $SRC in $NPAR streams ..."; date
PIDS=()
for i in $(seq 0 $((NPAR - 1))); do
  CH=(); for ((j=i; j<${#ITEMS[@]}; j+=NPAR)); do CH+=("${ITEMS[$j]}"); done
  [ ${#CH[@]} -gt 0 ] && { stream $SRC "${CH[@]}" & PIDS+=($!); }
done
for p in "${PIDS[@]}"; do wait $p; done
stream $SRC $JSON
echo "data ready: $(du -sh $LOCAL | cut -f1), $(find $LOCAL -type f | wc -l) files"; date
D=$LOCAL/$(basename $SRC)

if [ -n "$INIT" ] && [ ! -f "$CK/$INIT/delvlm_config.json" ]; then  # init checkpoint from DAS-6 (final files only)
  mkdir -p "$CK/$INIT"
  ssh -o BatchMode=yes $DAS6 "tar -cf - -C $DAS6_CK/$INIT --exclude='checkpoint-*' ." | tar -xf - -C "$CK/$INIT"
fi
cd /home/skalra/QueryAwareVLM/delvlm
export PYTHONPATH=$PWD
PORT=$((20000 + SLURM_JOB_ID % 20000))
echo "== smoke: 2 steps, save, copy to DAS-6"
SM=$CK/smoke_$SLURM_JOB_ID
torchrun --nproc_per_node $NPROC --master_port $PORT -m delvlm.train   --stage "$STAGE" --llm "$LLM" --data_json $D/$JSON --image_root $D   --output_dir "$SM" ${INIT:+--init $CK/$INIT} --token_levels "$LEVELS" --token_sampling "$SAMPLING"   --per_device_batch "$PDB" --max_steps 2 --limit 512 --workers 4 --save_steps 100000 ${EXTRA:-}
ssh -o BatchMode=yes $DAS6 "mkdir -p $DAS6_CK/smoke_$SLURM_JOB_ID"
tar -cf - -C "$SM" --exclude='checkpoint-*' . | ssh -o BatchMode=yes $DAS6 "tar -xf - -C $DAS6_CK/smoke_$SLURM_JOB_ID"
ssh -o BatchMode=yes $DAS6 "ls $DAS6_CK/smoke_$SLURM_JOB_ID/delvlm_config.json && rm -rf $DAS6_CK/smoke_$SLURM_JOB_ID"
rm -rf "$SM"
echo "== smoke OK, full run"; date
torchrun --nproc_per_node $NPROC --master_port $PORT -m delvlm.train \
  --stage "$STAGE" --llm "$LLM" --data_json $D/$JSON --image_root $D \
  --output_dir "$CK/$NAME" ${INIT:+--init $CK/$INIT} --token_levels "$LEVELS" --token_sampling "$SAMPLING" \
  --per_device_batch "$PDB" --workers 8 --save_steps 500 ${EXTRA:-}
echo "train done $(date) -> $CK/$NAME; copying the final checkpoint to DAS-6 $DAS6_CK/$NAME"
ssh -o BatchMode=yes $DAS6 "mkdir -p $DAS6_CK/$NAME"
tar -cf - -C "$CK/$NAME" --exclude='checkpoint-*' . | ssh -o BatchMode=yes $DAS6 "tar -xf - -C $DAS6_CK/$NAME"
ssh -o BatchMode=yes $DAS6 "ls -la $DAS6_CK/$NAME"
echo "done $(date)"
