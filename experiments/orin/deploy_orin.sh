#!/bin/bash
# From this Windows box (Git Bash), repo root as cwd:
#   bash experiments/orin/deploy_orin.sh check     # reachability, sudo nvpmodel, venv versions, free memory/disk
#   bash experiments/orin/deploy_orin.sh push      # copy the G0 package to ~/qavlm_g0 on the board
#   bash experiments/orin/deploy_orin.sh run       # push, then start run_g0_orin.sh detached (QUICK=1 / MODES=... pass through)
#   bash experiments/orin/deploy_orin.sh status    # tail the run log
#   bash experiments/orin/deploy_orin.sh fetch     # copy ~/qavlm_g0/results back to results/orin/
# Board: JETSON, default: the first that answers of jetson@10.113.206.56 (office) and jetson@192.168.0.101 (home), same board, key ~/.ssh/id_ed25519_jetson. The board is on the local network
# only; the cluster cannot reach it.
set -euo pipefail
KEY=${KEY:-$HOME/.ssh/id_ed25519_jetson}
if [ -z "${JETSON:-}" ]; then  # one board, two networks: office first, then home
  for h in jetson@10.113.206.56 jetson@192.168.0.101; do
    ssh -i "$KEY" -o ConnectTimeout=5 -o BatchMode=yes "$h" true 2>/dev/null && { JETSON=$h; break; }
  done
  [ -n "${JETSON:-}" ] || { echo "board unreachable at 10.113.206.56 (office) and 192.168.0.101 (home)"; exit 2; }
fi
J=$JETSON
SSH="ssh -i $KEY -o ConnectTimeout=10 -o BatchMode=yes $J"
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
case "${1:-check}" in
  check)
    $SSH 'hostname; cat /etc/nv_tegra_release; nvpmodel -q; sudo -n nvpmodel -q >/dev/null && echo "sudo nvpmodel: OK" || echo "sudo nvpmodel: NEEDS PASSWORD";
          source ~/mednest-venv/bin/activate && python -c "import torch, transformers; print(torch.__version__, torch.cuda.is_available(), transformers.__version__)";
          python -c "import timm; print(\"timm\", timm.__version__, \"mobilenetv5:\", \"mobilenetv5_300m\" in timm.list_models(\"mobilenetv5*\"))" || echo "timm: MISSING (venc phase will be skipped; pip install \"timm>=1.0.16\" --no-deps)";
          free -m | head -2; df -h ~ | tail -1; which tegrastats' ;;
  push|run)
    if [ "${SUITE:-g0}" = stage4 ]; then  # Stage 4 without checkpoints: runtime, LUT, e2e, batch, memory alternatives
      T=$(mktemp -d); mkdir -p "$T/delvlm"
      cp -r "$ROOT/experiments/orin/"{elastic_runtime.py,test_runtime_equiv.py,stage4_bench.py,run_stage4_orin.sh,summarize_stage4.py,configs} "$T/"
      cp "$ROOT/delvlm/delvlm/elastic.py" "$T/delvlm/"
      tar -C "$T" -cf - . | $SSH 'mkdir -p ~/qavlm_s4 && tar -xf - -C ~/qavlm_s4 && ls ~/qavlm_s4'
      rm -rf "$T"
      [ "$1" = run ] && $SSH "cd ~/qavlm_s4 && MODES='${MODES:-}' TAG='${TAG:-}' PHASES='${PHASES:-}' nohup bash run_stage4_orin.sh > run_\$(date +%Y%m%d_%H%M%S).log 2>&1 < /dev/null & echo started"
      exit 0
    fi
    T=$(mktemp -d)
    mkdir -p "$T/stage0" "$T/delvlm"
    cp -r "$ROOT/experiments/orin/"{run_g0_orin.sh,g0_memfit.py,summarize_g0.py,configs} "$T/"
    cp "$ROOT/experiments/stage0/"{width_microbench.py,width_microbench_v2.py,width_microbench_v3.py,ssa_overhead.py,vision_encoder_bench.py} "$T/stage0/"
    cp "$ROOT/delvlm/delvlm/ssa.py" "$T/delvlm/"
    tar -C "$T" -cf - . | $SSH 'mkdir -p ~/qavlm_g0 && tar -xf - -C ~/qavlm_g0 && ls -R ~/qavlm_g0 | head -30'
    rm -rf "$T"
    if [ "$1" = run ]; then
      $SSH "cd ~/qavlm_g0 && QUICK='${QUICK:-}' MODES='${MODES:-}' TAG='${TAG:-}' PHASES='${PHASES:-}' MEMFIT='${MEMFIT:-}' MODELS='${MODELS:-}' nohup bash run_g0_orin.sh > run_\$(date +%Y%m%d_%H%M%S).log 2>&1 < /dev/null & echo started"
    fi ;;
  status)
    [ "${SUITE:-g0}" = stage4 ] && { $SSH 'cd ~/qavlm_s4 && tail -n 25 $(ls -t run_*.log | head -1)'; exit 0; }
    $SSH 'cd ~/qavlm_g0 && tail -n 25 $(ls -t run_*.log | head -1)' ;;
  fetch)
    [ "${SUITE:-g0}" = stage4 ] && { mkdir -p "$ROOT/results/orin_stage4"; $SSH 'tar -C ~/qavlm_s4 -cf - results run_*.log' | tar -xf - -C "$ROOT/results/orin_stage4"; exit 0; }
    mkdir -p "$ROOT/results/orin"
    $SSH 'tar -C ~/qavlm_g0 -cf - results run_*.log' | tar -xf - -C "$ROOT/results/orin"
    ls -R "$ROOT/results/orin" | head -30 ;;
  *) echo "usage: $0 check|push|run|status|fetch"; exit 1 ;;
esac
