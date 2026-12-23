#!/bin/bash
#SBATCH --job-name=el_q17
#SBATCH -p defq
#SBATCH --nodelist=node205
#SBATCH --gres=gpu:A40:2
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=64
#SBATCH -t 120:00:00
#SBATCH --output=jobs/delvlm_%x_%j.out
# 1.7B elastic stage: gate (pick_teacher.py), then delvlm/scripts/elastic_das6.sh (env delvlm = torch cu126 -> cuda12.6).
#   sbatch --dependency=afterok:<stage-1 evals> elastic_q17_das6.sh q17-el-hydra [extra train_elastic args]
#   TEACHER=<ckpt> skips the gate (smoke run).
# Recipe (docs/results_2026-12-23.md): HydraLLM sampler, CE + 0.2 KD, heads + FFN together, widths {0.25, 0.5, 0.75, 1},
# w_p = 1 only, N {576, 144, 36}, 0.5 epoch, from the importance-reordered q17-sft-m3.
cd /home/skalra/QueryAwareVLM || exit 2
NAME=${1:?output name}; shift
if [ -z "$TEACHER" ]; then
  TEACHER=$(/var/scratch/skalra/envs/delvlm/bin/python experiments/main_q17/pick_teacher.py) || { echo "GATE: no training"; exit 3; }
fi
echo "GATE: teacher = $TEACHER"
NPROC=2 bash delvlm/scripts/elastic_das6.sh elastic q17-sft-m3-reord "$TEACHER" "$NAME" --sampler hydra \
  --levels 576,144,36 --widths 0.25,0.5,0.75,1.0 --p_uniform_narrow 0 --per_device_batch 8 --epochs 0.5 "$@"
