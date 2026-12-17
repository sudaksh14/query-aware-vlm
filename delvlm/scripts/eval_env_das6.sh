#!/bin/bash
#SBATCH --job-name=delvlm_evalenv
#SBATCH -p fatq
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH -t 02:00:00
#SBATCH --output=jobs/delvlm_evalenv_%j.out
# CPU job: builds the eval env and runs the CPU unit tests in it.
# Env /var/scratch/skalra/envs/delvlm-eval = clone of delvlm (torch 2.8.0+cu126, transformers 4.57) plus FlexLLaVA's
# pinned lmms-eval 0.1.2 (editable, unmodified). datasets / numpy / pandas / pyarrow / fsspec are pinned to the
# matryoshka-mm versions that produced the FlexLLaVA numbers and the HF dataset cache (datasets 5 cannot read it).
source /var/scratch/skalra/minimonda3/etc/profile.d/conda.sh
set -eo pipefail
ENV=/var/scratch/skalra/envs/delvlm-eval
if [ ! -d "$ENV" ]; then
  conda create -y -q -p "$ENV" --clone /var/scratch/skalra/envs/delvlm
fi
conda activate "$ENV"
CON=$(mktemp)
cat > "$CON" <<EOF
torch==2.8.0
transformers==4.57.6
accelerate==1.16.0
datasets==2.16.1
numpy==1.26.4
pandas==2.3.3
pyarrow==24.0.0
fsspec==2023.10.0
EOF
pip install -q -c "$CON" datasets==2.16.1 numpy==1.26.4 pandas==2.3.3 pyarrow==24.0.0 pyarrow-hotfix fsspec==2023.10.0 pytest
pip install -q -c "$CON" -e /home/skalra/FlexLLaVA/lmms-eval
pip list 2>/dev/null | grep -i -E "^(torch |transformers |accelerate|datasets|numpy|pandas|pyarrow |fsspec|lmms)"
cd /home/skalra/QueryAwareVLM/delvlm
export PYTHONPATH=$PWD
python -c "import delvlm.eval_lmms as e; from lmms_eval.api.registry import get_model; print('registered:', get_model('delvlm'))"
python -m pytest -q tests
echo "EVALENV OK $(date)"
