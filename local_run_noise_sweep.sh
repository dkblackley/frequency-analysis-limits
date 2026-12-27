#!/bin/bash -l

# ============================================================
# Local TV-noise sweep: datasets x distributions x TV distances.
# Defaults to 50x50_pad10 (padding 10). Set QUERY_PERCENT < 1.0
# (e.g. 0.3) for realistic sampled runs where the attacker uses
# only the VC-dim bound (unaware of distribution noise).
#
# Override from the command line or env (all optional):
#   QUERY_PERCENT=0.3 ./local_run_noise_sweep.sh "spitz drink" "uniform gaussian beta" "0.01 0.03 0.05"
#   GRID=15x15 ./local_run_noise_sweep.sh
# ============================================================
NAMES=(${1:-drink busstop highway shopparis cali spitz})
DISTS=(${2:-uniform gaussian beta})
NOISES=(${3:-0.01 0.02 0.03 0.04 0.05})
GRID="${GRID:-50x50_pad10}"
if [[ -z "${PADDING+x}" ]]; then
    if [[ "$GRID" =~ _pad([0-9]+)$ ]]; then PADDING="${BASH_REMATCH[1]}"; else PADDING=0; fi
fi
QUERY_PERCENT="${QUERY_PERCENT:-0.3}"
MAX_SOLUTIONS="${MAX_SOLUTIONS:-0}"
RUN_TIMEOUT="${RUN_TIMEOUT:-4h30m}"

export RUST_LOG="${RUST_LOG:-info}"
export RUST_BACKTRACE="1"

BIN="$(cargo metadata --format-version 1 --no-deps | grep -o '"target_directory":"[^"]*"' | cut -d'"' -f4)/release/frequency_analysis_limits"
DATA_DIR="databases/${GRID}"
FAILED_RUNS=()

echo "Building project..."
RUSTFLAGS="" cargo build --release
if [ $? -ne 0 ]; then
    echo "Build failed."
    exit 1
fi
if ! "$BIN" --help | grep -q -- "--dist-noise"; then
    echo "This binary has no --dist-noise flag: check out the branch with it and rebuild."
    exit 1
fi

IS_PERFECT=$(awk -v p="$QUERY_PERCENT" 'BEGIN { print (p + 0 >= 1.0) ? 1 : 0 }')

for name in "${NAMES[@]}"; do
    for dist in "${DISTS[@]}"; do
        for noise in "${NOISES[@]}"; do
            label="$GRID | $name | $dist | p=$QUERY_PERCENT | TV=$noise"
            echo "========================================"
            echo "Experiment: $label"
            echo "========================================"
            EXTRA_ARGS=()
            if [ "$IS_PERFECT" -eq 1 ]; then
                EXTRA_ARGS+=(--lazy-pairs)
                if [ "$MAX_SOLUTIONS" -gt 0 ]; then
                    EXTRA_ARGS+=(--max-solutions "$MAX_SOLUTIONS")
                fi
            else
                EXTRA_ARGS+=(--require-consistent)
            fi
            timeout "$RUN_TIMEOUT" "$BIN" \
                --dir-path "$DATA_DIR" \
                --name "$name" \
                --t 2 \
                --dist "$dist" \
                --padding "$PADDING" \
                --query-percent "$QUERY_PERCENT" \
                --dist-noise "$noise" \
                "${EXTRA_ARGS[@]}"
            rc=$?
            if [ $rc -eq 124 ]; then
                echo "Error: $label timed out after $RUN_TIMEOUT."
                FAILED_RUNS+=("$label (timeout)")
            elif [ $rc -eq 3 ]; then
                echo "Warning: $label returned inconsistent/infeasible (exit code 3)."
                FAILED_RUNS+=("$label (inconsistent)")
            elif [ $rc -ne 0 ]; then
                echo "Error: $label failed (exit code $rc)."
                FAILED_RUNS+=("$label")
            else
                echo "$label completed successfully."
            fi
            echo ""
        done
    done
done

echo "All runs completed."
if [ ${#FAILED_RUNS[@]} -ne 0 ]; then
    echo "The following experiments failed:"
    for failed in "${FAILED_RUNS[@]}"; do
        echo "  - $failed"
    done
    exit 1
else
    echo "All experiments processed successfully."
fi
