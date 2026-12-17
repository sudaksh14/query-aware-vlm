#!/bin/bash
#SBATCH --job-name=ssa_cost
#SBATCH -p defq
#SBATCH --nodelist=node208
#SBATCH --gres=gpu:A10:2
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=64
#SBATCH -t 02:00:00
#SBATCH --output=jobs/ssa_cost_%j.out
# E1.6 cost study. (1) experiments/stage0/ssa_overhead.py on one A10: unmerged vs merged LoRA latency, switch cost,
# drift, memory; encoder training cost of frozen CLIP vs SSA vs unfrozen CLIP (shared pass, and M3's own per-scale
# re-encoding). (2) end to end: 10 SFT steps from q06-align, identical settings (2 x A10 DDP, 4 per GPU, global 16)
# for each of ARMS (default "m3 m3full m3ssa": frozen CLIP, M3's published unfrozen-CLIP recipe, M3+SSA).
#   sbatch ssa_cost_das6.sh [DELVLM_TREE]   (default: the staging tree)
# Env delvlm = torch 2.8.0+cu126 -> cuda12.6.
type module >/dev/null 2>&1 || source /etc/profile.d/modules.sh
module load cuda12.6/toolkit/12.6
source /var/scratch/skalra/minimonda3/etc/profile.d/conda.sh
conda activate /var/scratch/skalra/envs/delvlm
python -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)" || exit 4
set -eo pipefail
export HF_HOME=/var/scratch/skalra/.cache/huggingface HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
TREE=${1:-/home/skalra/QueryAwareVLM_staging/delvlm}
R=/home/skalra/QueryAwareVLM/results/stage0
mkdir -p $R
if [ -z "${SKIP_BENCH:-}" ]; then
echo "== (1) ssa_overhead on $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1), code $TREE"
CUDA_VISIBLE_DEVICES=0 python /home/skalra/QueryAwareVLM/experiments/stage0/ssa_overhead.py --delvlm "$TREE" \
  --out $R/ssa_overhead_A10_${SLURM_JOB_ID}.jsonl ${BENCH_ARGS:-}
fi
cd "$TREE"; export PYTHONPATH=$PWD
D=/var/scratch/skalra/flexllava/data
CK=/var/scratch/skalra/qavlm/checkpoints
for arm in ${ARMS:-m3 m3full m3ssa}; do
  echo "== (2) $arm: 10 SFT steps"
  X=""; [ $arm = m3ssa ] && X="--ssa"; [ $arm = m3full ] && X="--unfreeze_vision"
  torchrun --nproc_per_node 2 -m delvlm.train --stage sft --llm Qwen/Qwen3-0.6B --init $CK/q06-align \
    --data_json $D/LLaVA-Finetune/llava_v1_5_mix665k.json --image_root $D/LLaVA-Finetune \
    --output_dir $CK/ssa_cost_${arm}_$SLURM_JOB_ID --token_levels 576,144,36,9 --token_sampling all $X \
    --per_device_batch 4 --global_batch 16 --max_steps 10 --limit 2000 --save_steps 100000 --workers 8 2>&1 \
    | grep -E "train_runtime|trainable_params|Error|error|Traceback|OutOfMemory" || true
  python - $CK/ssa_cost_${arm}_$SLURM_JOB_ID <<'EOF'
import sys, os
d = sys.argv[1]
print("saved:", sorted(os.listdir(d)) if os.path.isdir(d) else "MISSING")
EOF
  rm -rf $CK/ssa_cost_${arm}_$SLURM_JOB_ID
done
nvidia-smi --query-gpu=name,memory.used --format=csv
echo "SSA COST DONE $(date)"
