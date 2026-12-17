#!/bin/bash
#SBATCH --job-name=delvlm_train
#SBATCH -p defq
#SBATCH --nodelist=node205
#SBATCH --gres=gpu:A40:2
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=64
#SBATCH -t 40:00:00
#SBATCH --output=jobs/delvlm_%x_%j.out
# Real training runs on node205 (2 x A40, DDP via torchrun, one process per GPU). Single-GPU runs: NPROC=1 and
#   sbatch --nodelist=node206 --gres=gpu:A40:1 ... (the 1-GPU node, keeps node205 free).
#   sbatch --job-name=align_q06 train_das6.sh align Qwen/Qwen3-0.6B q06-align
#   sbatch --job-name=sft_q06_dense --dependency=afterok:<align> train_das6.sh sft Qwen/Qwen3-0.6B q06-sft-dense576 q06-align 576 all
#   sbatch --job-name=sft_q06_m3 --dependency=afterok:<align> train_das6.sh sft Qwen/Qwen3-0.6B q06-sft-m3 q06-align 576,144,36,9 all
# Env delvlm = torch 2.8.0+cu126 -> module cuda12.6/toolkit/12.6.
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
STAGE=$1; LLM=$2; NAME=$3; INIT=${4:-}; LEVELS=${5:-576}; SAMPLING=${6:-all}
PDB=${PDB:-16}
if [ "$STAGE" = align ]; then
  DATA="--data_json $D/LLaVA-Pretrain/blip_laion_cc_sbu_558k.json --image_root $D/LLaVA-Pretrain"
else
  DATA="--data_json $D/LLaVA-Finetune/llava_v1_5_mix665k.json --image_root $D/LLaVA-Finetune"
fi
echo "start $(date) stage=$STAGE llm=$LLM name=$NAME init=$INIT levels=$LEVELS sampling=$SAMPLING pdb=$PDB"
nvidia-smi --query-gpu=name,memory.total --format=csv
torchrun --nproc_per_node ${NPROC:-2} -m delvlm.train --stage "$STAGE" --llm "$LLM" $DATA \
  --output_dir "$CK/$NAME" ${INIT:+--init $CK/$INIT} --token_levels "$LEVELS" --token_sampling "$SAMPLING" \
  --per_device_batch "$PDB" --workers 8 --save_steps 500 ${EXTRA:-}
echo "done $(date) -> $CK/$NAME"
