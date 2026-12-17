#!/bin/bash
#SBATCH --job-name=fetch_java
#SBATCH -p fatq
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH -t 1:00:00
#SBATCH --output=jobs/fetch_java_%j.out
# CPU only. A Java runtime for pycocoevalcap's METEOR scorer (COCO / NoCaps captions): DAS-6 compute nodes have no
# java. Its own conda env, so the delvlm-eval env (in use by running sweeps) is not touched.
source /var/scratch/skalra/minimonda3/etc/profile.d/conda.sh
set -e
conda create -y -p /var/scratch/skalra/envs/openjdk -c conda-forge --override-channels openjdk=17
/var/scratch/skalra/envs/openjdk/bin/java -version
echo "done $(date)"
