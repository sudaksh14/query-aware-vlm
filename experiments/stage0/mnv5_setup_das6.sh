#!/bin/bash
#SBATCH --job-name=mnv5_setup
#SBATCH -p defq
#SBATCH --nodelist=node207
#SBATCH --gres=gpu:A10:1
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=64
#SBATCH -t 01:00:00
#SBATCH --output=jobs/mnv5_setup_%j.out
# MobileNetV5 (Gemma 3n encoder) backend for DelVLM, before its pilot:
#   1. timm >= 1.0.16 in env delvlm (pip --no-deps: torch/torchvision/hf_hub/safetensors are already there)
#   2. weights timm/mobilenetv5_300m.gemma3n into the shared HF cache (gated: Gemma licence; needs the HF token)
#   3. the staged test suite (tests/test_vision.py checks the split MSFA against timm bit for bit)
#   4. vision_encoder_bench.py on the A10: CLIP-336 vs MobileNetV5-300M at 256/512/768, eager and CUDA graph
#   sbatch experiments/stage0/mnv5_setup_das6.sh [DELVLM_TREE]   (default: the staging tree)
# Env delvlm = torch 2.8.0+cu126 -> cuda12.6.
type module >/dev/null 2>&1 || source /etc/profile.d/modules.sh
module load cuda12.6/toolkit/12.6
source /var/scratch/skalra/minimonda3/etc/profile.d/conda.sh
conda activate /var/scratch/skalra/envs/delvlm
python -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)" || exit 4
set -eo pipefail
export HF_HOME=/var/scratch/skalra/.cache/huggingface TOKENIZERS_PARALLELISM=false
TREE=${1:-/home/skalra/QueryAwareVLM_staging/delvlm}
R=/home/skalra/QueryAwareVLM/results/stage0
mkdir -p $R
has_mnv5() { python -c "import timm,sys; sys.exit(0 if 'mobilenetv5_300m' in timm.list_models('mobilenetv5*') else 1)" 2>/dev/null; }
echo "== 1. timm"
has_mnv5 || pip install -q --no-deps "timm>=1.0.16"
python -c "import timm; print('timm', timm.__version__)"
echo "== 2. weights"
python - <<'EOF'
import timm, torch
m = timm.create_model("mobilenetv5_300m.gemma3n", pretrained=True, num_classes=0)
print("loaded mobilenetv5_300m.gemma3n:", sum(p.numel() for p in m.parameters()) / 1e6, "M params,",
      timm.data.resolve_model_data_config(m))
EOF
echo "== 3. tests ($TREE)"
(cd "$TREE" && HF_HUB_OFFLINE=1 python -m pytest -q tests 2>&1 | tail -15; exit ${PIPESTATUS[0]})
echo "== 4. encoder bench on $(nvidia-smi --query-gpu=name --format=csv,noheader)"
HF_HUB_OFFLINE=1 python /home/skalra/QueryAwareVLM/experiments/stage0/vision_encoder_bench.py \
  --out $R/vision_encoder_A10_${SLURM_JOB_ID}.jsonl
echo "MNV5 SETUP DONE $(date)"
