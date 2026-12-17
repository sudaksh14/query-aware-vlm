#!/bin/bash
#SBATCH --job-name=delvlm_smoke
#SBATCH -p defq
#SBATCH --nodelist=node208
#SBATCH --gres=gpu:A10:2
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=64
#SBATCH -t 01:30:00
#SBATCH --output=jobs/delvlm_smoke_%j.out
# Smoke test of the Qwen3 port before any real run: unit tests (width equivalence), tokenisation dump,
# 20 align steps then 10 M3-ladder SFT steps on 2 GPUs (DDP). Env delvlm = torch 2.8.0+cu126 -> cuda12.6.
type module >/dev/null 2>&1 || source /etc/profile.d/modules.sh
module load cuda12.6/toolkit/12.6
source /var/scratch/skalra/minimonda3/etc/profile.d/conda.sh
conda activate /var/scratch/skalra/envs/delvlm
python -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)" || exit 4
set -eo pipefail
export HF_HOME=/var/scratch/skalra/.cache/huggingface HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd /home/skalra/QueryAwareVLM/delvlm
export PYTHONPATH=$PWD
D=/var/scratch/skalra/flexllava/data
OUT=/var/scratch/skalra/qavlm/checkpoints/smoke_$SLURM_JOB_ID
python -m pip show pytest >/dev/null 2>&1 || python -m pip install -q pytest

echo "== unit tests"; python -m pytest -q tests
echo "== tokenisation"
python - <<EOF
from transformers import AutoTokenizer
from delvlm.data import LlavaJsonDataset
tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")
for js, root, tpl in [("$D/LLaVA-Pretrain/blip_laion_cc_sbu_558k.json", "$D/LLaVA-Pretrain", "plain"),
                      ("$D/LLaVA-Finetune/llava_v1_5_mix665k.json", "$D/LLaVA-Finetune", "qwen3")]:
    ds = LlavaJsonDataset(js, root, tok, template=tpl, limit=3)
    ex = ds[0]; ids, lab = ex["input_ids"].tolist(), ex["labels"].tolist()
    print("---", tpl, "len", len(ids), "pix", tuple(ex["pixel_values"].shape), "final_start", ex["final_answer_start"])
    print(repr(tok.decode([i for i in ids if i >= 0])))
    print("LOSS ON:", repr(tok.decode([l for l in lab if l >= 0])))
ref = tok.apply_chat_template([{"role":"user","content":"Q?"}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
print("chat template at inference:", repr(ref))
EOF
echo "== align (20 steps)"
torchrun --nproc_per_node 2 -m delvlm.train --stage align --llm Qwen/Qwen3-0.6B \
  --data_json $D/LLaVA-Pretrain/blip_laion_cc_sbu_558k.json --image_root $D/LLaVA-Pretrain \
  --output_dir $OUT/align --per_device_batch 8 --global_batch 32 --max_steps 20 --limit 2000 --save_steps 100000
echo "== sft, M3 ladder all scales (10 steps)"
torchrun --nproc_per_node 2 -m delvlm.train --stage sft --llm Qwen/Qwen3-0.6B --init $OUT/align \
  --data_json $D/LLaVA-Finetune/llava_v1_5_mix665k.json --image_root $D/LLaVA-Finetune \
  --output_dir $OUT/sft --token_levels 576,144,36,9 --token_sampling all \
  --per_device_batch 4 --global_batch 16 --max_steps 10 --limit 2000 --save_steps 100000
ls -la $OUT/align $OUT/sft
nvidia-smi --query-gpu=name,memory.used --format=csv
echo "SMOKE OK $(date)"
