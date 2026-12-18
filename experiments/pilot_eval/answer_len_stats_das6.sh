#!/bin/bash
# CPU job (fatq): token-length distribution of the FINAL assistant answer in LLaVA-665K (Qwen3 tokenizer, +1 for
# <|im_end|>). The elastic stage runs only those tokens at decode width, so this is the narrow-decode supervision.
#SBATCH -J ans_len
#SBATCH -p fatq
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH -c 16
#SBATCH -t 00:40:00
#SBATCH -o jobs/ans_len_%j.out
eval "$(conda shell.bash hook)"
conda activate /var/scratch/skalra/envs/delvlm
export HF_HOME=/var/scratch/skalra/.cache/huggingface HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=true
python - "$@" <<'EOF'
import json, collections, numpy as np
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")
d = json.load(open("/var/scratch/skalra/flexllava/data/LLaVA-Finetune/llava_v1_5_mix665k.json"))
fin, allans, src = [], [], collections.defaultdict(list)
texts = []
for ex in d:
    gpt = [c["value"] for c in ex["conversations"] if c["from"] == "gpt"]
    texts.append(gpt)
flat = [t for g in texts for t in g]
lens = [len(x) + 1 for x in tok(flat, add_special_tokens=False)["input_ids"]]
i = 0
for ex, g in zip(d, texts):
    L = lens[i:i + len(g)]; i += len(g)
    fin.append(L[-1]); allans.extend(L)
    s = ex.get("id", "")
    key = "text-only" if "image" not in ex else ex["image"].split("/")[0]
    src[key].append(L[-1])
fin = np.array(fin); allans = np.array(allans)
def show(name, a):
    q = np.percentile(a, [10, 25, 50, 75, 90])
    print(f"{name}: n={len(a)} mean={a.mean():.1f} pct10/25/50/75/90={q.tolist()} "
          f"<=2: {np.mean(a<=2):.1%}  <=4: {np.mean(a<=4):.1%}  >=16: {np.mean(a>=16):.1%}  >=64: {np.mean(a>=64):.1%}")
show("final answer", fin)
show("all answers", allans)
# share of supervised tokens that are narrow (final answer) vs all answer tokens
print(f"final-answer tokens / all answer tokens = {fin.sum()/allans.sum():.1%}")
# narrow-path supervised logits beyond the first (first answer token is predicted at the prefill position)
print(f"narrow-decode supervised logits per sample (final len - 1): mean {(fin-1).mean():.1f}, "
      f"share of samples with 0: {np.mean(fin-1==0):.1%}")
for k, v in sorted(src.items(), key=lambda kv: -len(kv[1])):
    show(f"  source {k}", np.array(v))
EOF
