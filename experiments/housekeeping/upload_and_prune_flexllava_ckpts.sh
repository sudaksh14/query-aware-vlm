#!/bin/bash
#SBATCH --job-name=flex_ckpt_prune
#SBATCH -p fatq
#SBATCH --nodelist=node201
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH -t 12:00:00
#SBATCH --output=/var/scratch/skalra/qavlm/jobs/flex_ckpt_prune_%j.out
# User request 2026-12-08: keep only the required FlexLLaVA checkpoint (the M3 ladder), delete the rest; no upload for
# M3/MQT; upload the FINAL parcel checkpoints (the Stage-2 finetunes) to SURFdrive first.
#  1. UPLOAD then delete (only if every file outside checkpoint-N/ is verified on the share by size):
#       elastic-finetune-tinyllama-parcel-exact-{lora,nolora,m3recipe}
#  2. DELETE without upload: mqt-finetune-tinyllama-{4tok,ladder}, elastic-pretrain-tinyllama-parcel-exact-{lora,nolora}
#  KEEP: baseline-tinyllama-ladder-finetune (M3 ladder: padding check 28656, harness re-scoring)
# Upload logic = FlexLLaVA/scripts/upload_surfdrive.sh (same share, same layout, checkpoint-N/ optimizer states skipped).
set -uo pipefail
SRC=/var/scratch/skalra/flexllava/checkpoints
DAV=https://surfdrive.surf.nl/public.php/webdav
eval "$(grep -m1 '^TOKEN=' /home/skalra/FlexLLaVA/scripts/upload_surfdrive.sh)"
export TOKEN DAV SRC
remote_size() { curl -s -u "$TOKEN:" -X PROPFIND -H "Depth: 0" "$DAV/$1" | grep -o '<d:getcontentlength>[0-9]*' | grep -o '[0-9]*$' || echo -1; }
upload() {
  f="$1"; rel="${f#$SRC/}"; sz=$(stat -c%s "$f")
  [ "$(remote_size "$rel")" = "$sz" ] && { echo "SKIP $rel"; return 0; }
  for i in 1 2 3; do
    code=$(curl -s -o /dev/null -w "%{http_code}" -u "$TOKEN:" -T "$f" "$DAV/$rel")
    [[ $code == 20* ]] && [ "$(remote_size "$rel")" = "$sz" ] && { echo "OK $rel ($sz)"; return 0; }
    echo "RETRY $i $rel code=$code"; sleep 10
  done
  echo "FAIL $rel"
}
export -f remote_size upload
echo "start $(date)"
cd "$SRC"
for d in elastic-finetune-tinyllama-parcel-exact-lora elastic-finetune-tinyllama-parcel-exact-nolora \
         elastic-finetune-tinyllama-parcel-exact-m3recipe; do
  [ -d "$d" ] || { echo "ABSENT $d"; continue; }
  find "$d" -type d -not -path '*/checkpoint-*' | sort | while read -r x; do curl -s -o /dev/null -u "$TOKEN:" -X MKCOL "$DAV/$x"; done
  res=$(find "$d" -type f -not -path '*/checkpoint-*' -print0 | xargs -0 -P 4 -I{} bash -c 'upload "{}"')
  echo "$res"
  n=$(find "$d" -type f -not -path '*/checkpoint-*' | wc -l)
  ok=$(find "$d" -type f -not -path '*/checkpoint-*' | while read -r f; do rel="${f#$SRC/}"; [ "$(remote_size "$rel")" = "$(stat -c%s "$f")" ] && echo y; done | wc -l)
  if [ "$n" -gt 0 ] && [ "$ok" -eq "$n" ]; then
    echo "VERIFIED $d ($ok/$n files on SURFdrive) -> delete"; rm -rf -- "$SRC/$d" && echo "DELETED $d"
  else
    echo "NOT VERIFIED $d ($ok/$n) -> KEEP"
  fi
done
for d in mqt-finetune-tinyllama-4tok mqt-finetune-tinyllama-ladder \
         elastic-pretrain-tinyllama-parcel-exact-lora elastic-pretrain-tinyllama-parcel-exact-nolora; do
  [ -d "$d" ] && rm -rf -- "$SRC/$d" && echo "DELETED (no upload, per user) $d"
done
echo "remaining:"; ls "$SRC"; du -sh "$SRC"
echo "done $(date)"
