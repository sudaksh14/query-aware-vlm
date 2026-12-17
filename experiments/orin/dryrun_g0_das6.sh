#!/bin/bash
#SBATCH --job-name=g0_dryrun
#SBATCH -p defq
#SBATCH --exclude=node205
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH -t 01:00:00
#SBATCH --output=jobs/g0_dryrun_%j.out
# Dry run of the Orin G0 package on a cluster GPU (QUICK, NOPOWER), from the same layout deploy_orin.sh pushes.
# Catches script errors before the board session; timings are the A10's, not the Orin's.
# Env delvlm = torch 2.8.0+cu126 -> cuda12.6 (transformers 4.57; the board has 4.51.1).
type module >/dev/null 2>&1 || source /etc/profile.d/modules.sh
module load cuda12.6/toolkit/12.6
source /var/scratch/skalra/minimonda3/etc/profile.d/conda.sh
conda activate /var/scratch/skalra/envs/delvlm
python -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)" || exit 4
R=/home/skalra/QueryAwareVLM
T=/var/scratch/skalra/qavlm/g0_dryrun_$SLURM_JOB_ID
mkdir -p $T/stage0 $T/delvlm
cp -r $R/experiments/orin/{run_g0_orin.sh,g0_memfit.py,summarize_g0.py,configs} $T/
cp $R/experiments/stage0/{width_microbench.py,width_microbench_v2.py,width_microbench_v3.py,ssa_overhead.py} $T/stage0/
cp $R/delvlm/delvlm/ssa.py $T/delvlm/
cd $T && QUICK=1 NOPOWER=1 VENV=/nonexistent bash run_g0_orin.sh
echo "--- full-model list check (Gemma 4.57 path), N=576 only"
python stage0/width_microbench_v3.py --models configs/gemma-3-1b-it configs/Qwen3-0.6B --widths 0.5 1.0 --vis 576 \
  --dtype float16 --out $T/results/gemma_check.jsonl | grep -c decode_ms
ls -R $T/results | head; echo "DRYRUN DONE"
