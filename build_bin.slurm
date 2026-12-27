#!/bin/bash -l
#SBATCH --job-name=LAMA_build
#SBATCH --partition=normal
#SBATCH --output=LAMA_build_%j.out
#SBATCH --error=LAMA_build_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00

# Builds ./target/release/frequency_analysis_limits inside the Singularity/Apptainer
# container built from rust_env.dev (`singularity build rust_env.sif rust_env.dev`).
# Override cluster paths via environment variables:
#   CONTAINER     Path to .sif image (default: $SLURM_SUBMIT_DIR/rust_env.sif)
#   SLURM_MODULES Space-separated modules to load (default: "singularity")
#   CARGO_CACHE   Writable cargo home (default: $SLURM_SUBMIT_DIR/.cargo_home)
#   BIND_DIR      Optional extra directory to bind into the container
#   ORTOOLS_DIR   Optional external OR-Tools C++ prefix
#   USE_ORTOOLS   Set to 1 to build with --features ortools using OR-Tools in the image

set -euo pipefail

cd "$SLURM_SUBMIT_DIR"

if command -v module >/dev/null 2>&1; then
    for mod in ${SLURM_MODULES:-singularity}; do
        module load "$mod"
    done
fi

CONTAINER="${CONTAINER:-$SLURM_SUBMIT_DIR/rust_env.sif}"
ORTOOLS_DIR="${ORTOOLS_DIR:-}"
FEATURES=()
SUFFIX=""
if [ "${USE_ORTOOLS:-0}" = "1" ]; then
    FEATURES=(--features ortools)
    SUFFIX="_ortools"
    if [ -n "$ORTOOLS_DIR" ]; then
        export SINGULARITYENV_ORTOOLS_PREFIX="$ORTOOLS_DIR"
    fi
    echo "Building with --features ortools${ORTOOLS_DIR:+ (ORTOOLS_PREFIX=$ORTOOLS_DIR)}"
elif [ -n "$ORTOOLS_DIR" ] && [ -f "$ORTOOLS_DIR/include/ortools/sat/cp_model.h" ]; then
    FEATURES=(--features ortools)
    SUFFIX="_ortools"
    export SINGULARITYENV_ORTOOLS_PREFIX="$ORTOOLS_DIR"
    echo "OR-Tools: $ORTOOLS_DIR (building with --features ortools)"
else
    echo "OR-Tools: disabled (building without --ortools-start)"
fi

# Writable cargo home for the crate registry/git cache (the .sif is read-only).
CARGO_CACHE="${CARGO_CACHE:-$SLURM_SUBMIT_DIR/.cargo_home}"

if [ ! -e "$CONTAINER" ]; then
    echo "Missing container: $CONTAINER (build it from rust_env.dev first)" >&2
    exit 1
fi
mkdir -p "$CARGO_CACHE"

BIND_ARGS=()
if [ -n "${BIND_DIR:-}" ]; then
    BIND_ARGS=(--bind "$BIND_DIR")
fi

# Ensure the release binary lands in ./target/release where run_lama_one.slurm expects it.
export SINGULARITYENV_CARGO_TARGET_DIR="$SLURM_SUBMIT_DIR/target"
export SINGULARITYENV_CARGO_HOME="$CARGO_CACHE"
export SINGULARITYENV_CARGO_BUILD_JOBS="$SLURM_CPUS_PER_TASK"
export SINGULARITYENV_CMAKE_BUILD_PARALLEL_LEVEL="$SLURM_CPUS_PER_TASK"

echo "Building project inside container..."

# --cleanenv keeps host module paths (LD_LIBRARY_PATH etc.) out of the build;
# only the SINGULARITYENV_* variables above are passed in.
singularity exec \
    --cleanenv \
    "${BIND_ARGS[@]}" \
    "$CONTAINER" \
    cargo build \
        --jobs "$SLURM_CPUS_PER_TASK" \
        --bin frequency_analysis_limits \
        --release "${FEATURES[@]}"

BIN="$SLURM_SUBMIT_DIR/target/release/frequency_analysis_limits"
if [ ! -x "$BIN" ]; then
    echo "Build reported success but $BIN is missing." >&2
    exit 1
fi
echo "Build finished: $BIN"

# Snapshot the binary for run_me.sh's jobs: each build gets its own file in bin/ and bin/lama is a
# symlink switched atomically, so a rebuild never replaces a file a running job is paging in.
mkdir -p bin
SNAP="lama_$(date +%Y%m%d_%H%M%S)_$(git rev-parse --short HEAD 2>/dev/null || echo nogit)$SUFFIX"
cp "$BIN" "bin/$SNAP"
ln -sfn "$SNAP" bin/lama.tmp && mv -T bin/lama.tmp bin/lama
echo "Snapshot: bin/$SNAP (bin/lama -> it)"
