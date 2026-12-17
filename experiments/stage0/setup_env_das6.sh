#!/bin/bash
#SBATCH --job-name=qavlm_env
#SBATCH -p fatq
#SBATCH --nodelist=node201
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH -t 04:00:00
#SBATCH --output=jobs/setup_env_%j.out
# Stage 0, task 1 (CPU node): create the conda env for the doubly elastic VLM and fetch the backbones.
# Env stack: torch 2.8.0 + cu126 (GPU jobs load cuda12.6/toolkit/12.6), transformers 4.57 (Qwen3 needs >= 4.51,
# Gemma 3 >= 4.50). The FlexLLaVA env `matryoshka-mm` (torch 2.1, transformers 4.44) predates Qwen3, so this is a
# new stack and gets its own env (one env per software stack).
set -uo pipefail
ENV=/var/scratch/skalra/envs/delvlm
export HF_HOME=/var/scratch/skalra/.cache/huggingface
export PIP_CACHE_DIR=/var/scratch/skalra/.cache/pip
source /var/scratch/skalra/minimonda3/etc/profile.d/conda.sh

echo "start $(date) on $(hostname)"
curl -sS -m 20 -o /dev/null -w "pypi http %{http_code}\n" https://pypi.org/simple/ || echo "NO INTERNET from $(hostname)"

if [ ! -x "$ENV/bin/python" ]; then
  conda create -y -p "$ENV" python=3.11 || exit 2
fi
conda activate "$ENV" || exit 3
python -m pip install -U pip
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu126 || exit 5
python -m pip install "transformers==4.57.*" "accelerate>=1.5" "peft>=0.17" "datasets>=3" "deepspeed==0.16.*" \
    sentencepiece einops timm safetensors "huggingface_hub[cli]" pyyaml pandas scipy tqdm shortuuid || exit 6
# flash-attn: prebuilt wheel only (no compile on the CPU node); training falls back to SDPA if it fails.
python -m pip install flash-attn==2.8.3 --no-build-isolation --only-binary=:all: || echo "flash-attn wheel not available, using sdpa"
python - <<'EOF'
import torch, transformers, accelerate, peft, deepspeed
print("torch", torch.__version__, "cuda build", torch.version.cuda)
print("transformers", transformers.__version__, "accelerate", accelerate.__version__, "peft", peft.__version__, "deepspeed", deepspeed.__version__)
EOF
python -m pip freeze > /home/skalra/QueryAwareVLM/experiments/stage0/delvlm_freeze.txt

# Backbones (weights cached for later stages; the microbenchmark itself only needs configs).
for m in Qwen/Qwen3-0.6B Qwen/Qwen3-1.7B google/gemma-3-1b-it google/gemma-3-270m; do
  echo "== download $m"
  huggingface-cli download "$m" --exclude "*.gguf" "original/*" >/dev/null && echo "ok $m" || echo "FAILED $m (gated model without accepted licence or token?)"
done

# Record the configs the plan relies on (heads, KV heads, head_dim, FFN, layers, vocab, tied embeddings).
python - <<'EOF' | tee /home/skalra/QueryAwareVLM/experiments/stage0/backbone_configs.txt
from transformers import AutoConfig
for m in ["Qwen/Qwen3-0.6B","Qwen/Qwen3-1.7B","google/gemma-3-1b-it","google/gemma-3-270m"]:
    try:
        c = AutoConfig.from_pretrained(m)
        c = getattr(c, "text_config", c)
        keys = ["model_type","hidden_size","num_hidden_layers","num_attention_heads","num_key_value_heads","head_dim",
                "intermediate_size","vocab_size","tie_word_embeddings","max_position_embeddings","sliding_window"]
        print(m, {k: getattr(c, k, None) for k in keys})
    except Exception as e:
        print(m, "ERROR", repr(e)[:200])
EOF
echo "done $(date)"
