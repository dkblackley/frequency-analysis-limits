#!/bin/bash -l
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
# One LAMa configuration. Submitted by run_me.sh, which sets the partition, CPUs, memory, time,
# job name, log files and LAMA_ARGS (the binary's arguments) on the sbatch command line.
cd "$SLURM_SUBMIT_DIR"

module --quiet purge
module load hosts/hopper
module load singularity

CONTAINER="/scratch/dblackle/rust_env.sif"
export SINGULARITYENV_RUST_LOG="${LAMA_LOG_LEVEL:-info}"
export SINGULARITYENV_RUST_BACKTRACE="1"
export SINGULARITYENV_RAYON_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
# the job's memory limit (MB): the binary sizes its parallel t = 1 start solves from it (--start-solves 0);
# inside the container /sys/fs/cgroup is not visible and --cleanenv drops SLURM_*
export SINGULARITYENV_SLURM_MEM_PER_NODE="${SLURM_MEM_PER_NODE:-}"

# The snapshot bin/lama points at NOW (run_me.sh makes this job wait for a pending build)
BIN=$(readlink -f bin/lama)
if [ ! -x "$BIN" ]; then
    echo "No binary at bin/lama: run build_bin.slurm (run_me.sh does it for you)." >&2
    exit 1
fi
# a binary built with OR-Tools (build_bin.slurm names it *_ortools) loads its shared libraries from there
if [[ "$BIN" == *_ortools ]]; then
    export SINGULARITYENV_LD_LIBRARY_PATH="${ORTOOLS_DIR:-/scratch/dblackle/ortools}/lib"
fi
echo "host:   $(hostname)"
echo "binary: $BIN"
echo "args:   $LAMA_ARGS"
# shellcheck disable=SC2086
singularity exec --cleanenv --bind /scratch/dblackle "$CONTAINER" "$BIN" $LAMA_ARGS
rc=$?
echo "lama exit code: $rc"

# 2D runs resubmit themselves (run_me.sh sets LAMA_RESUBMIT=name:dist:prob:noise for them): run_me.sh for
# ONLY this config, ignoring this still-running job, resubmits the run if it wrote no consistent result
# (exit 3, capped by MAX_INCONSISTENT_ATTEMPTS, or any other failure, capped by MAX_ATTEMPTS) and merges the config once every run is done.
if [ -n "${LAMA_RESUBMIT:-}" ]; then
    IFS=: read -r rname rdist rprob rnoise <<< "$LAMA_RESUBMIT"
    echo "== self-resubmit check: run_me.sh for $rname $rdist p$rprob noise $rnoise"
    if [ "$rnoise" = 0 ]; then
        sel=(NOISE= PROBS="$rprob")
    else
        sel=(NOISE=only NOISES="$rnoise" NOISE_PROBS="$rprob")
    fi
    env -u REBUILD -u DRY_RUN -u HIGHDIM "${sel[@]}" DISTS="$rdist" NO_PULL=1 RUN_ME_SELF_JOB="$SLURM_JOB_ID" RUN_ME_SELF_RC="$rc" \
        bash run_me.sh "$rname" || echo "run_me.sh failed (exit $?): rerun bash run_me.sh by hand"
fi
# keep the binary's exit code, so slurm/sacct (and run_me.sh's attempt history) see FAILED for exit 3
exit $rc
