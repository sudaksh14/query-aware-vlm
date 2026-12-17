#!/bin/bash
#SBATCH --job-name=delvlm_elastic
#SBATCH -p defq
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=64
#SBATCH -t 48:00:00
#SBATCH --output=jobs/delvlm_%x_%j.out
# Width x token elastic pilot runs (0.6B), and the importance-reorder step before them.
#   reorder : sbatch --nodelist=node207 --gres=gpu:A10:1 elastic_das6.sh reorder <src_ckpt> <out_name>
#   elastic : NPROC=2 sbatch --nodelist=node205 --gres=gpu:A40:2 elastic_das6.sh elastic <init> <teacher> <out_name> [args]
# Checkpoint names are relative to /var/scratch/skalra/qavlm/checkpoints. Env delvlm = torch 2.8.0+cu126 -> cuda12.6.
type module >/dev/null 2>&1 || source /etc/profile.d/modules.sh
module load cuda12.6/toolkit/12.6
source /var/scratch/skalra/minimonda3/etc/profile.d/conda.sh
conda activate /var/scratch/skalra/envs/delvlm
python -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)" || exit 4
set -eo pipefail
export HF_HOME=/var/scratch/skalra/.cache/huggingface HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd /home/skalra/QueryAwareVLM/delvlm
export PYTHONPATH=$PWD
D=/var/scratch/skalra/flexllava/data
CK=/var/scratch/skalra/qavlm/checkpoints
DATA="--data_json $D/LLaVA-Finetune/llava_v1_5_mix665k.json --image_root $D/LLaVA-Finetune"
MODE=$1; shift
echo "start $(date) mode=$MODE args=$*"; nvidia-smi --query-gpu=name,memory.total --format=csv
if [ "$MODE" = reorder ]; then
  python -m delvlm.reorder --ckpt "$CK/$1" --out "$CK/$2" $DATA --n_calib 1024 --batch 8 ${@:3}
else
  INIT=$1; TEACHER=$2; NAME=$3; shift 3
  torchrun --nproc_per_node ${NPROC:-2} -m delvlm.train_elastic --init "$CK/$INIT" --teacher "$CK/$TEACHER" $DATA \
    --output_dir "$CK/$NAME" --workers 8 --save_steps 500 "$@"
fi
echo "done $(date)"
