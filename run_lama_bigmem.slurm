#!/bin/bash -l
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --partition=bigmem
#SBATCH --mem=3000G
#SBATCH --cpus-per-task=64
#SBATCH --time=7-00:00:00
#SBATCH --job-name=LAMa_bigmem
# One LAMa configuration on bigmem with up to 3 TB. Submitted by special_highdim.sh, which sets the
# memory, CPUs, time, job name, log files and LAMA_ARGS on the sbatch command line (the #SBATCH lines
# above are only defaults for a hand-run `sbatch --export=ALL,LAMA_ARGS="..." run_lama_bigmem.slurm`).
#
# Why a separate script: run_me.sh caps memory at BIGMEM_MAX_GB (1000). Slurm itself does not
# (bigmem: MaxMemPerNode=UNLIMITED, no QOS memory limit). bigmem nodes on hopper: 12 x 1 TB (64 CPUs),
# 8 x 2 TB, 2 x 4 TB (128 CPUs). Slurm counts --mem in MiB-based G: a 2 TB node offers ~1988G, so
# <= 1900G can land on any of the 10 nodes with >= 2 TB, more than that only on the two 4 TB nodes.
#
# The run itself is exactly run_lama_one.slurm (same container, binary snapshot and environment).
cd "$SLURM_SUBMIT_DIR" || exit 1
echo "bigmem: ${SLURM_MEM_PER_NODE:-?} MB requested on $(hostname)"
exec bash -l "$SLURM_SUBMIT_DIR/run_lama_one.slurm"
