#!/bin/bash
# special_highdim.sh: the one-off 5D/6D runs with a long t = 1 start solve and up to 3 TB (Dec 2026).
# Run on hopper from the repo. It never deletes results.
#
#   bash special_highdim.sh                 # submit every config below that is not queued and not done
#   bash special_highdim.sh 6d_p0.3 6d_p0.01  # only these keys
#   DRY_RUN=1 bash special_highdim.sh       # show the sbatch lines, submit nothing
#   MEM_GB=2800 bash special_highdim.sh 6d_p0.001   # override the memory of the selected configs
#   FORCE=1 bash special_highdim.sh 5d_p0.005       # submit even if a consistent result exists
#   NO_PULL=1 / REBUILD=1                   # skip git pull / force a binary rebuild (as in run_me.sh)
#
# Why these configs (see the Dec 7 job history):
#   6D 30%   (4271036): 250 GB peak of 400, but the Pumpkin t = 1 start solve (all-different only) found
#            nothing in 8 pipeline attempts of ~3.2 h each, so nothing was written (exit 0).
#   6D 1%    (4271066): same start failure twice within 400 GB, OOM on the 3rd attempt.
#   6D 0.1%  (4271067): OOM at 400 GB before the start solve (644M t = 1 rows; 30% had 80M at 250 GB).
#   5D 0.5%  (4278128): start failed 10 x 30 min at 53 GB peak. 5D 1%/2% only started on attempt 3/5.
# In every case the true database is a valid start (0 pairs outside eps) and there is plenty of slack,
# so the experiment is: does ONE much longer start solve get through where many short ones did not?
# It stays a Pumpkin CSP solve (no non-CSP shortcut). The LNS budget (--lns-hours) counts from job
# start and covers every pipeline attempt; the start budget is not cut by it, so 2 x 48 h starts fit.
# Even a consistent 5D/6D output at these query fractions is probably near chance-level MSE (5D 1%/2%
# outputs were: oriented MSE ~28-29 vs 29.1 for a random placement).
#
# Jobs use run_lama_bigmem.slurm above NORMAL_MAX_GB (run_me.sh caps at 1000 GB; Slurm does not),
# run_lama_one.slurm otherwise. Job names match run_me.sh (LAMa_grid<d>d_gaussian_p<q>_<grid>), so
# run_me.sh sees them as queued and keep-better (in the binary) keeps the better of old/new results.

set -u
self=$(readlink -f "$0")
cd "$(dirname "$self")" || exit 1

MAX_GB=3000            # hard cap for this script (4 TB nodes; leave headroom)
NORMAL_MAX_GB=170      # normal nodes have 180 GB
DIST=gaussian
OUTPUTS=1000
DB_ROOT=databases
LOGDIR=logs/lama
SETUP_MARGIN_FRAC=0.15 # as run_me.sh: LNS budget = time * (1 - this) - 15 min

# key           dir           dim prob   mem_gb cpus time_h start_secs pipeline_attempts
CONFIGS="
6d_p0.3        6x6x6x6x6x6   6   0.3    500    48   160    172800     2
6d_p0.01       6x6x6x6x6x6   6   0.01   900    48   160    172800     2
6d_p0.001      6x6x6x6x6x6   6   0.001  1900   64   160    172800     2
5d_p0.005      6x6x6x6x6     5   0.005  100    32   160    21600      6
"

if [[ -z "${NO_PULL:-}" && -z "${DRY_RUN:-}" ]]; then
    before=$(git hash-object "$self")
    echo "== git pull"
    git pull --ff-only || { echo "git pull failed (local changes? see git status), or NO_PULL=1"; exit 1; }
    if [[ "$before" != "$(git hash-object "$self")" ]]; then
        echo "special_highdim.sh changed, restarting it"
        NO_PULL=1 exec bash "$self" "$@"
    fi
fi

ts=$(date +%Y%m%d_%H%M%S)
mkdir -p logs/special_highdim "$LOGDIR"
exec > >(tee -a "logs/special_highdim/$ts.log") 2>&1
echo "special_highdim.sh $(date +%FT%T)${DRY_RUN:+  (DRY_RUN: nothing is submitted)}"
git log -1 --format='   code: %h %ci %s'

# binary: same rule as run_me.sh (rebuild if missing / older than the Rust code; jobs wait afterok)
dep=""
why=""
if [[ -n "${REBUILD:-}" ]]; then why="REBUILD=1"
elif [[ ! -x bin/lama ]]; then why="no bin/lama"
elif [[ -n "$(find src Cargo.toml Cargo.lock -newer "$(readlink -f bin/lama)" -print -quit 2>/dev/null)" ]]; then why="older than the Rust code"
fi
building=$(squeue -u "$USER" -h -n LAMA_build -o %i | head -1)
if [[ -n "$building" ]]; then
    echo "== binary: build $building queued/running; jobs wait for it"; dep="--dependency=afterok:$building"
elif [[ -z "$why" ]]; then
    echo "== binary: up to date: $(readlink bin/lama)"
elif [[ -n "${DRY_RUN:-}" ]]; then
    echo "== binary: would build ($why)"
else
    bid=$(sbatch --parsable build_bin.slurm) || { echo "build submit FAILED"; exit 1; }
    echo "== binary: building ($why): job $bid; jobs wait for it (afterok)"
    dep="--dependency=afterok:$bid"
fi

queued=$(squeue -u "$USER" -h -o "%j" 2>/dev/null | sort -u)
selected=" $* "

echo "== configs"
while read -r key dir dim prob mem cpus time_h start_secs attempts; do
    [[ -z "$key" ]] && continue
    [[ $# -gt 0 && "$selected" != *" $key "* ]] && continue
    [[ -n "${MEM_GB:-}" ]] && mem=$MEM_GB
    if (( mem > MAX_GB )); then echo "SKIP     $key: ${mem}G is above MAX_GB=$MAX_GB"; continue; fi

    jn="LAMa_grid${dim}d_${DIST}_p${prob}_${dir}"
    if grep -qx "$jn" <<< "$queued"; then echo "QUEUED   $key ($jn)"; continue; fi

    res="$DB_ROOT/$dir/grid/limits/results_grid_${DIST}_p${prob}.json"
    if [[ -f "$res" ]]; then
        state=$(python3 -c 'import json,sys; l=json.load(open(sys.argv[1])).get("lns") or {}; print("consistent" if l.get("output_is_consistent") else "inconsistent")' "$res" 2>/dev/null || echo unreadable)
        if [[ "$state" == consistent && -z "${FORCE:-}" ]]; then echo "DONE     $key: consistent result in $res (FORCE=1 to rerun)"; continue; fi
        echo "         $key: existing $state result; keep-better keeps the better one"
    fi

    lns_h=$(awk -v t="$time_h" -v f="$SETUP_MARGIN_FRAC" 'BEGIN { printf "%.2f", t * (1 - f) - 0.25 }')
    args="--dir-path $DB_ROOT/$dir --name grid --t 2 --dim $dim --dist $DIST --padding 0 --query-percent $prob --lns-hours $lns_h --lns-outputs $OUTPUTS --start-secs $start_secs --max-pipeline-attempts $attempts"
    if (( mem > NORMAL_MAX_GB )); then part=bigmem; script=run_lama_bigmem.slurm; else part=normal; script=run_lama_one.slurm; fi
    walltime=$(awk -v t="$time_h" 'BEGIN { printf "%d-%02d:00:00", int(t / 24), t % 24 }')
    desc="${mem}G ${cpus}cpu ${time_h}h $part, start ${start_secs}s x $attempts attempts, LNS budget ${lns_h}h"

    cmd=(sbatch --parsable $dep --job-name="$jn" --partition="$part" --cpus-per-task="$cpus" --mem="${mem}G"
         --time="$walltime" --output="$LOGDIR/%x_%j.out" --error="$LOGDIR/%x_%j.err"
         --export=ALL,LAMA_ARGS="$args" "$script")
    if [[ -n "${DRY_RUN:-}" ]]; then
        echo "WOULD    $key  $desc"
        printf '           %q' "${cmd[@]}"; echo
        continue
    fi
    if jid=$("${cmd[@]}"); then
        echo "SUBMIT   $key  job $jid  $desc"
    else
        echo "FAILED   $key  (sbatch error above)"
    fi
done <<< "$CONFIGS"
echo "Logs: $LOGDIR/<jobname>_<jobid>.{out,err}; status: squeue -u $USER, or bash run_me.sh status"
