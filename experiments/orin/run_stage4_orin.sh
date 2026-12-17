#!/bin/bash
# Stage 4 without trained checkpoints, on the Jetson Orin Nano Super (runs ON the board from ~/qavlm_s4;
# deploy_orin.sh SUITE=stage4 copies and starts it). Random weights: every number here is independent of training,
# except that a real request's answer length n comes from the trained model (requests here force n).
#   bash run_stage4_orin.sh                    # MAXN_SUPER: all phases; 15W: lut + e2e breakdown/energy
#   PHASES="equiv lut" MODES=MAXN_SUPER bash run_stage4_orin.sh
# Phases: equiv (runtime == HF + delvlm sliced reference, fp32), lut (1.7B prefix layout, 1.7B HF layout, 0.6B),
# e2e (resident VLM: E4.1 breakdown, E2.11 uniform-narrow TTFT, E4.2 switching, E4.4 LUT validation, energy windows),
# batch (E4.3, B = 1..32 until OOM), altmem (memory fit of OverFill / two models / copy per width vs ours).
set -u
cd "$(dirname "$0")"
VENV=${VENV:-$HOME/mednest-venv}
# shellcheck disable=SC1091
[ -f "$VENV/bin/activate" ] && source "$VENV/bin/activate"
OUT=results/$(date +%Y%m%d_%H%M%S)${TAG:+_$TAG}
mkdir -p "$OUT"
declare -A ID=([15W]=0 [25W]=1 [MAXN_SUPER]=2 [7W]=3)
MODES=${MODES:-"MAXN_SUPER 15W"}
{
  echo "date: $(date -Is)"; cat /etc/nv_tegra_release 2>/dev/null
  python -c "import torch, transformers; print('torch', torch.__version__, 'cuda', torch.version.cuda, torch.cuda.get_device_name(0), '| transformers', transformers.__version__)"
  nvpmodel -q 2>/dev/null; free -m; df -h ~ | tail -1; echo "modes=$MODES phases=${PHASES:-default}"
} 2>&1 | tee "$OUT/env.txt"
python -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)" || { echo "CUDA not available"; exit 4; }

phase() {  # phase <mode> <name> <cmd...>
  local mode=$1 name=$2; shift 2
  local t0; t0=$(date +%s.%N)
  echo "== $mode / $name  $(date +%T)"
  "$@" > "$OUT/${mode}_${name}.log" 2>&1
  local rc=$?
  echo "{\"mode\": \"$mode\", \"phase\": \"$name\", \"start\": $t0, \"end\": $(date +%s.%N), \"rc\": $rc}" >> "$OUT/phases.jsonl"
  [ $rc -eq 0 ] || echo "   $name exited $rc (see $OUT/${mode}_${name}.log)"
  return $rc
}

for mode in $MODES; do
  if [ "$mode" = MAXN_SUPER ]; then DEF="equiv lut e2e batch altmem"; else DEF="lut e2e"; fi
  want() { case " ${PHASES:-$DEF} " in *" $1 "*) return 0;; *) return 1;; esac; }
  sudo -n nvpmodel -m "${ID[$mode]}" > "$OUT/nvpmodel_$mode.txt" 2>&1 || { echo "cannot switch to $mode"; continue; }
  sleep 20
  nvpmodel -q >> "$OUT/nvpmodel_$mode.txt" 2>&1
  tegrastats --interval 100 --logfile "$OUT/tegrastats_$mode.log" &
  TS=$!
  sleep 2
  phase "$mode" idle sleep 15
  want equiv && phase "$mode" equiv python test_runtime_equiv.py
  if want lut; then
    phase "$mode" lut_q17 python stage4_bench.py lut --llm configs/Qwen3-1.7B --vis 576 256 144 64 36 16 9 4 \
      --out "$OUT/lut_${mode}.jsonl"
    if [ "$mode" = MAXN_SUPER ]; then
      phase "$mode" lut_q17_hf python stage4_bench.py lut --llm configs/Qwen3-1.7B --layout hf --vis 576 36 \
        --out "$OUT/lut_${mode}.jsonl"
      phase "$mode" lut_q06 python stage4_bench.py lut --llm configs/Qwen3-0.6B --vis 576 144 36 9 \
        --out "$OUT/lut_${mode}.jsonl"
    fi
  fi
  if want e2e; then
    if [ "$mode" = MAXN_SUPER ]; then P=breakdown,switch,lutval,energy; else P=breakdown,energy; fi
    phase "$mode" e2e python stage4_bench.py e2e --parts $P --out "$OUT/e2e_${mode}.jsonl"
  fi
  if want batch; then
    for B in 1 2 4 8 16 32; do
      phase "$mode" batch_$B python stage4_bench.py batch --batch $B --vis 576 144 --answers 64 \
        --out "$OUT/batch_${mode}.jsonl" || break
    done
  fi
  if want batch_hf; then  # same with the HF weight layout (strided o/down slices): kernel choice at B > 1
    for B in 1 2 4; do
      phase "$mode" batch_hf_$B python stage4_bench.py batch --layout hf --batch $B --vis 576 144 --answers 64 \
        --out "$OUT/batch_${mode}.jsonl" || break
    done
  fi
  if want altmem; then
    for v in ours overfill_shared overfill_own two_models copy_per_width; do
      phase "$mode" altmem_$v python stage4_bench.py altmem --variant $v --out "$OUT/altmem_${mode}.jsonl"
    done
  fi
  kill $TS 2>/dev/null; wait $TS 2>/dev/null
done
python summarize_stage4.py "$OUT" | tee "$OUT/summary.txt"
echo "STAGE4 RUN DONE $(date -Is) -> $OUT"
