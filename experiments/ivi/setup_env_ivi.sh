#!/bin/bash
#SBATCH --job-name=env_prune_llm
#SBATCH -p all
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=16G
#SBATCH -t 01:00:00
#SBATCH --output=/home/skalra/qavlm_setup/env_prune_llm_%j.out
# Rebuild conda env prune_llm (unused by any project, user 2026-12-10) as the DelVLM training env for IvI all6000
# (RTX 6000 Ada, 48 GB; training jobs there need -A all6000users): Python 3.11 and the package versions of DAS-6 env
# delvlm, incl. timm for MobileNetV5. An env build is non-training work, so it runs on partition all (user 2026-12-10).
# No CUDA modules on IvI: torch cu126 wheels bundle the CUDA runtime (driver on the node).
#   sbatch setup_env_ivi.sh
set -eo pipefail
source ~/miniconda3/etc/profile.d/conda.sh
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
conda env remove -y -n prune_llm || true  # already gone after the first (OOM-killed) attempt
conda create -y -q -n prune_llm python=3.11
conda activate prune_llm
pip install -q torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu126
pip install -q transformers==4.57.6 tokenizers==0.22.2 accelerate==1.16.0 huggingface_hub==0.36.2 \
  safetensors==0.8.0 timm==1.0.31 peft==0.22.0 datasets==5.0.1 deepspeed==0.16.9 sentencepiece==0.2.3 \
  einops==0.8.2 pillow numpy pytest
python - <<'PY'
import torch, transformers, timm, accelerate
assert torch.cuda.is_available(), "torch does not see the GPU"
x = torch.randn(256, 256, device="cuda", dtype=torch.bfloat16)
print("torch", torch.__version__, "cuda", torch.version.cuda, torch.cuda.get_device_name(0),
      "bf16", torch.cuda.is_bf16_supported(), "| transformers", transformers.__version__, "| timm", timm.__version__,
      "mobilenetv5:", "mobilenetv5_300m" in timm.list_models("mobilenetv5*"), "| accelerate", accelerate.__version__)
print("matmul ok", float((x @ x).float().abs().mean()))
PY
echo "ENV DONE $(date)"
