#!/bin/bash
#SBATCH --job-name=ckpt_to_das6
#SBATCH --partition=all6000
#SBATCH --account=all6000users
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH -t 02:00:00
#SBATCH --output=/home/skalra/QueryAwareVLM/jobs/ckpt_to_das6_%j.out
# CPU only, no GPU. Copies a finished IvI checkpoint (final files, no checkpoint-N/) to DAS-6, where evals run.
#   sbatch --dependency=afterok:<train job> copy_ckpt_to_das6.sh <name>
# For jobs submitted before train_ivi.sh did this itself (337402, sft_q17_m3).
set -eo pipefail
NAME=${1:?checkpoint name}
SRC=/home/skalra/QueryAwareVLM/checkpoints/$NAME
DST=/var/scratch/skalra/qavlm/checkpoints/$NAME
[ -f "$SRC/delvlm_config.json" ] || { echo "ERROR: $SRC incomplete"; exit 3; }
ssh -o BatchMode=yes das6 "mkdir -p $DST"
tar -cf - -C "$SRC" --exclude='checkpoint-*' . | ssh -o BatchMode=yes das6 "tar -xf - -C $DST"
( cd "$SRC" && find . -path ./checkpoint-\* -prune -o -type f -printf "%p %s\n" | sort ) > $HOME/QueryAwareVLM/jobs/.src_$$.txt
ssh -o BatchMode=yes das6 "cd $DST && find . -type f -printf '%p %s\n' | sort" > $HOME/QueryAwareVLM/jobs/.dst_$$.txt
diff $HOME/QueryAwareVLM/jobs/.src_$$.txt $HOME/QueryAwareVLM/jobs/.dst_$$.txt && echo "copy verified ($(wc -l < $HOME/QueryAwareVLM/jobs/.src_$$.txt) files) -> das6:$DST"
rm -f $HOME/QueryAwareVLM/jobs/.src_$$.txt $HOME/QueryAwareVLM/jobs/.dst_$$.txt
