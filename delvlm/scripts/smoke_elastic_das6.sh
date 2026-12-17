#!/bin/bash
#SBATCH --job-name=delvlm_smoke_el
#SBATCH -p defq
#SBATCH --nodelist=node208
#SBATCH --gres=gpu:A10:2
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=64
#SBATCH -t 01:30:00
#SBATCH --output=jobs/delvlm_smoke_elastic_%j.out
# Smoke of the elastic stage: unit tests, importance reordering, 8 steps per sampler (nemotron, hydra, sandwich).
# Uses the smoke SFT checkpoint of job 28661 as student and teacher (mechanics only). Env delvlm -> cuda12.6.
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
SRC=/var/scratch/skalra/qavlm/checkpoints/smoke_28661/sft
OUT=/var/scratch/skalra/qavlm/checkpoints/smoke_el_$SLURM_JOB_ID
DATA="--data_json $D/LLaVA-Finetune/llava_v1_5_mix665k.json --image_root $D/LLaVA-Finetune"
echo "== unit tests"; python -m pytest -q tests
echo "== reorder"; python -m delvlm.reorder --ckpt $SRC --out $OUT/reordered $DATA --n_calib 32 --batch 4
for S in nemotron hydra sandwich; do  # sandwich repeats the batch 4x in one forward
  echo "== elastic $S"
  torchrun --nproc_per_node 2 -m delvlm.train_elastic --init $OUT/reordered --teacher $SRC $DATA \
    --output_dir $OUT/$S --sampler $S --per_device_batch $([ $S = sandwich ] && echo 2 || echo 4) --global_batch 16 --max_steps 8 --limit 1000 \
    --save_steps 100000 --stage_a_frac 0.5
done
ls $OUT/*
echo "SMOKE ELASTIC OK $(date)"
