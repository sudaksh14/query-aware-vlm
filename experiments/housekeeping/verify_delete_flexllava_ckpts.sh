#!/bin/bash
#SBATCH --job-name=flex_ckpt_cleanup
#SBATCH -p fatq
#SBATCH --nodelist=node201
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH -t 06:00:00
#SBATCH --output=/var/scratch/skalra/qavlm/jobs/flex_ckpt_cleanup_%j.out
# Delete FlexLLaVA checkpoint folders on DAS-6 that are fully on SURFdrive (user request 2026-12-08).
# A folder is deleted only if EVERY file outside checkpoint-N/ exists on the SURFdrive share with the same byte size
# (same WebDAV share and layout as FlexLLaVA/scripts/upload_surfdrive.sh). checkpoint-N/ (optimizer states) is never
# uploaded by that script, so it is deleted together with a verified folder. Unverified folders are left untouched.
#   MODE=verify (default): report only.   MODE=delete: report, then delete verified folders.
set -uo pipefail
MODE=${MODE:-verify}
SRC=/var/scratch/skalra/flexllava/checkpoints
DAV=https://surfdrive.surf.nl/public.php/webdav
eval "$(grep -m1 '^TOKEN=' /home/skalra/FlexLLaVA/scripts/upload_surfdrive.sh)"   # share token, not printed
export TOKEN DAV SRC
check() {  # prints "OK path" or "MISS path local remote"
  f="$1"; rel="${f#$SRC/}"; sz=$(stat -c%s "$f")
  r=$(curl -s -u "$TOKEN:" -X PROPFIND -H "Depth: 0" "$DAV/$(printf %s "$rel" | sed 's/ /%20/g')" \
      | grep -o '<d:getcontentlength>[0-9]*' | grep -o '[0-9]*$')
  [ "${r:-x}" = "$sz" ] && echo "OK $rel" || echo "MISS $rel local=$sz remote=${r:-none}"
}
export -f check
echo "mode=$MODE start $(date)"
cd "$SRC"
for d in */; do
  d=${d%/}
  n=$(find "$d" -type f -not -path '*/checkpoint-*' | wc -l)
  if [ "$n" -eq 0 ]; then echo "SUMMARY $d files=0 -> KEEP (nothing outside checkpoint-N to verify)"; continue; fi
  res=$(find "$d" -type f -not -path '*/checkpoint-*' -print0 | xargs -0 -P 8 -I{} bash -c 'check "{}"')
  miss=$(echo "$res" | grep -c '^MISS')
  size=$(du -sh "$d" | cut -f1); ck=$(du -shc "$d"/checkpoint-* 2>/dev/null | tail -1 | cut -f1)
  echo "$res" | grep '^MISS' | head -5
  if [ "$miss" -eq 0 ]; then
    echo "SUMMARY $d files=$n missing=0 size=$size optimizer_states=${ck:-0} -> VERIFIED"
    if [ "$MODE" = delete ]; then rm -rf -- "$SRC/$d" && echo "DELETED $d"; fi
  else
    echo "SUMMARY $d files=$n missing=$miss size=$size -> KEEP"
  fi
done
df -h /var/scratch | tail -1
echo "done $(date)"
