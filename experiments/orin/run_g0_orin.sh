#!/bin/bash
# G0 on the Jetson Orin Nano Super (runs ON the board, from ~/qavlm_g0; deploy_orin.sh copies and starts it).
#   bash run_g0_orin.sh                      # full: MODES="MAXN_SUPER 15W", 3 backbones x 4 widths x 4 budgets
#   QUICK=1 bash run_g0_orin.sh              # ~15 min: Qwen3-1.7B, widths 0.5/1.0, N=576, MAXN_SUPER only
# Per power mode: (1) decode/prefill per width and budget, one CUDA-graph replay each (width_microbench_v3: sliced
# heads/FFN, hidden kept = our kernel shapes); (2) CLIP-L/336 frozen vs SSA unmerged vs merged, switch cost
# (ssa_overhead --infer_only); (3) the whole VLM resident: memory fit, TTFT per budget, decode (g0_memfit).
# tegrastats runs alongside; phases.jsonl holds each phase's time window, so summarize_g0.py can average VDD_IN per
# phase. Random weights from bundled configs (no download): timings equal the trained model's.
# Env: ~/mednest-venv (torch 2.8.0 / CUDA 12.6 on JetPack 6.2.1, transformers 4.51.1), the FlexSLM/MedNest venv.
set -u
cd "$(dirname "$0")"
VENV=${VENV:-$HOME/mednest-venv}
# shellcheck disable=SC1091
[ -f "$VENV/bin/activate" ] && source "$VENV/bin/activate"   # else: the caller's active env (dry runs)
# NOPOWER=1: no nvpmodel / tegrastats (dry run on a cluster GPU); the mode label is then "gpu".
OUT=results/$(date +%Y%m%d_%H%M%S)${TAG:+_$TAG}
mkdir -p "$OUT"
declare -A ID=([15W]=0 [25W]=1 [MAXN_SUPER]=2 [7W]=3)  # from MedNest's preflight on this board (nvpmodel -p)
if [ -n "${QUICK:-}" ]; then
  MODES=${MODES:-MAXN_SUPER}; MODELS="configs/Qwen3-1.7B"; WIDTHS="0.5 1.0"; VIS="576"
else
  MODES=${MODES:-"MAXN_SUPER 15W"}; MODELS=${MODELS:-"configs/Qwen3-1.7B configs/Qwen3-0.6B configs/gemma-3-1b-it"}
  WIDTHS="0.25 0.5 0.75 1.0"; VIS="9 36 144 576"
fi
{
  echo "date: $(date -Is)"; cat /etc/nv_tegra_release 2>/dev/null
  python -c "import torch, transformers; print('torch', torch.__version__, 'cuda', torch.version.cuda, torch.cuda.get_device_name(0), '| transformers', transformers.__version__)"
  nvpmodel -q 2>/dev/null; free -m; df -h ~ | tail -1
  echo "modes=$MODES models=$MODELS widths=$WIDTHS vis=$VIS"
} 2>&1 | tee "$OUT/env.txt"
python -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)" || { echo "CUDA not available"; exit 4; }

want() { case " ${PHASES:-decode clip memfit venc} " in *" $1 "*) return 0;; *) return 1;; esac; }  # PHASES subset
phase() {  # phase <mode> <name> <cmd...>: time window into phases.jsonl, output into <mode>_<name>.log
  local mode=$1 name=$2; shift 2
  local t0; t0=$(date +%s.%N)
  echo "== $mode / $name  $(date +%T)"
  "$@" > "$OUT/${mode}_${name}.log" 2>&1
  local rc=$?
  echo "{\"mode\": \"$mode\", \"phase\": \"$name\", \"start\": $t0, \"end\": $(date +%s.%N), \"rc\": $rc}" >> "$OUT/phases.jsonl"
  [ $rc -eq 0 ] || echo "   $name exited $rc (see $OUT/${mode}_${name}.log)"
}

[ -n "${NOPOWER:-}" ] && MODES=gpu
for mode in $MODES; do
  if [ -n "${NOPOWER:-}" ]; then
    :
  elif ! sudo -n nvpmodel -m "${ID[$mode]}" > "$OUT/nvpmodel_$mode.txt" 2>&1; then
    echo "cannot switch to $mode (passwordless sudo nvpmodel?); skipping"; continue
  fi
  TS=""
  if [ -z "${NOPOWER:-}" ]; then
    sleep 20  # clocks settle
    nvpmodel -q >> "$OUT/nvpmodel_$mode.txt" 2>&1
    tegrastats --interval 200 --logfile "$OUT/tegrastats_$mode.log" &
    TS=$!
    sleep 2
  fi
  phase "$mode" idle sleep 10  # idle power floor for net energy
  # shellcheck disable=SC2086
  want decode && phase "$mode" decode python stage0/width_microbench_v3.py --models $MODELS --widths $WIDTHS --vis $VIS \
    --dtype float16 --out "$OUT/microbench_$mode.jsonl"
  want clip && phase "$mode" clip python stage0/ssa_overhead.py --vision configs/clip-vit-large-patch14-336 --random_init \
    --infer_only --delvlm . --out "$OUT/ssa_$mode.jsonl"
  want memfit && for v in ${MEMFIT:-none unmerged merged inplace}; do  # one process each: trained/frozen CLIP, SSA unmerged, SSA merged + base copy
    phase "$mode" memfit_$v python g0_memfit.py --ssa $v --out "$OUT/memfit_${mode}_$v.jsonl"
  done
  # vision encoders: CLIP-336 vs MobileNetV5-300M (Gemma 3n) at 256/512/768, needs timm >= 1.0.16
  if want venc && python -c "import timm,sys; sys.exit(0 if 'mobilenetv5_300m' in timm.list_models('mobilenetv5*') else 1)" 2>/dev/null; then
    phase "$mode" venc python stage0/vision_encoder_bench.py --clip_config configs/clip-vit-large-patch14-336 \
      --out "$OUT/venc_$mode.jsonl"
  else
    echo "[g0] timm with mobilenetv5 missing: venc phase skipped"
  fi
  [ -n "$TS" ] && { kill $TS 2>/dev/null; wait $TS 2>/dev/null; }
done
python summarize_g0.py "$OUT" | tee "$OUT/summary.txt"
echo "G0 RUN DONE $(date -Is) -> $OUT"
