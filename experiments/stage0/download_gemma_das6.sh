#!/bin/bash
#SBATCH --job-name=qavlm_gemma_dl
#SBATCH -p fatq
#SBATCH --nodelist=node201
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH -t 01:00:00
#SBATCH --output=jobs/download_gemma_%j.out
# Gemma 3 backbones (gated; HF token in $HF_HOME/token). CPU only.
set -uo pipefail
export HF_HOME=/var/scratch/skalra/.cache/huggingface
source /var/scratch/skalra/minimonda3/etc/profile.d/conda.sh
conda activate /var/scratch/skalra/envs/delvlm || exit 3
huggingface-cli whoami || exit 5
rc=0
for m in google/gemma-3-1b-it google/gemma-3-270m; do
  huggingface-cli download "$m" --exclude "*.gguf" "original/*" >/dev/null && echo "ok $m" || { echo "FAILED $m"; rc=6; }
done
python - <<'EOF' | tee -a /home/skalra/QueryAwareVLM/experiments/stage0/backbone_configs.txt
from transformers import AutoConfig
for m in ["google/gemma-3-1b-it", "google/gemma-3-270m"]:
    c = AutoConfig.from_pretrained(m); c = getattr(c, "text_config", c)
    keys = ["model_type","hidden_size","num_hidden_layers","num_attention_heads","num_key_value_heads","head_dim",
            "intermediate_size","vocab_size","tie_word_embeddings","max_position_embeddings","sliding_window"]
    print(m, {k: getattr(c, k, None) for k in keys})
EOF
exit $rc
