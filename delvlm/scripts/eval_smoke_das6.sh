#!/bin/bash
#SBATCH --job-name=delvlm_evalsmoke
#SBATCH -p defq
#SBATCH --exclude=node205
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH -t 03:00:00
#SBATCH --output=jobs/delvlm_evalsmoke_%j.out
# Eval-wrapper smoke test: unit tests on GPU, then 100 samples per task from a real checkpoint at
# batch 1, left-padded batch 8, and decode width 0.5. Passes if batch 1 and batch 8 agree on >= 98% of answers (bf16 near-ties).
#   sbatch eval_smoke_das6.sh [CKPT]   (default: the Qwen3-0.6B alignment checkpoint)
# Env delvlm-eval = torch 2.8.0+cu126 -> cuda12.6.
type module >/dev/null 2>&1 || source /etc/profile.d/modules.sh
module load cuda12.6/toolkit/12.6
source /var/scratch/skalra/minimonda3/etc/profile.d/conda.sh
conda activate /var/scratch/skalra/envs/delvlm-eval
python -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)" || exit 4
set -eo pipefail
CKPT=${1:-/var/scratch/skalra/qavlm/checkpoints/q06-align}
S=/home/skalra/QueryAwareVLM/delvlm/scripts
cd /home/skalra/QueryAwareVLM/delvlm
PYTHONPATH=$PWD python -m pytest -q tests
export TASKS=mme,pope,scienceqa_img,textvqa_val EVAL_LIMIT=100
for cfg in "1 1.0" "8 1.0" "1 0.5"; do
  set -- $cfg
  BS=$1 TAG=smoke_bs$1_w$2 bash $S/eval_das6.sh "$CKPT" 144 1.0 "$2"
done
python - "$CKPT" <<'EOF'
import glob, json, os, sys
root = f"/var/scratch/skalra/qavlm/eval_logs/{os.path.basename(sys.argv[1])}"
def load(tag):
    out = {}
    for f in glob.glob(f"{root}/{tag}/*/*.json"):
        if os.path.basename(f) == "results.json":
            continue
        d = json.load(open(f))
        out[os.path.basename(f)[:-5]] = {x["doc_id"]: x["filtered_resps"] for x in d["logs"]}
    return out
a, b, n = load("smoke_bs1_w1.0"), load("smoke_bs8_w1.0"), load("smoke_bs1_w0.5")
bad = tot = 0
for t in sorted(a):
    diff = [k for k in a[t] if a[t][k] != b[t].get(k)]
    narrow = sum(a[t][k] != n.get(t, {}).get(k) for k in a[t])
    bad += len(diff); tot += len(a[t])
    print(f"{t}: {len(a[t])} docs, bs1 vs bs8 differ on {len(diff)}; w=0.5 differs from w=1 on {narrow}")
    for k in diff[:3]:
        print("   ", k, a[t][k], "|", b[t].get(k))
for tag in ("smoke_bs1_w1.0", "smoke_bs8_w1.0", "smoke_bs1_w0.5"):
    for f in glob.glob(f"{root}/{tag}/*/results.json"):
        r = json.load(open(f))["results"]
        print(tag, {t: {k: v for k, v in m.items() if not k.endswith(",efficiency") and "stderr" not in k and k != "alias"}
                    for t, m in r.items()})
# bf16 batched kernels may flip near-ties; the padding bug flips most padded answers
print("EVAL SMOKE", "OK" if tot and bad <= 0.02 * tot else "MISMATCH", f"({bad}/{tot} answers differ bs1 vs bs8)")
EOF
