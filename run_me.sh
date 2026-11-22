#!/bin/bash
# run_me.sh: run this on hopper after every fix. It never deletes results.
#
#   bash run_me.sh                    # 50x50 sampled sweep: 6 datasets x 3 dists x 1,2,5,10,20,30% queries,
#                                     # ONE run per config straight into databases/50x50/ (no merge)
#   RUNS=3 bash run_me.sh             # 3 runs per config in databases/50x50_run1..3/, merged into 50x50/
#   bash delete_results.sh -n busstop -d gaussian -p 20%   # wipe one config's LAMa results to rerun it
#   bash run_me.sh drink spitz        # only these datasets
#   HIGHDIM=1 bash run_me.sh          # also the high-dim runs (nh 16x16x14, grid 2D..6D; gaussian, 30%)
#   bash run_me.sh status             # only refresh logs/resource_usage.tsv and print where every run is
#   DRY_RUN=1 bash run_me.sh          # show what it would submit, change nothing
#   PROBS="0.1 0.2" DISTS=uniform bash run_me.sh   # narrow the sweep
#   NOISE=1 bash run_me.sh            # also the TV-noise sweep on GRID_2D (50x50): all queries, exact
#                                     # frequencies, true distribution NOISES (TV) away from --dist
#   NOISE=only bash run_me.sh spitz   # only the noise sweep (here: only spitz)
#   NOISES="0.005 0.01" NOISE=only bash run_me.sh  # other TV distances
#   NOISE=only NOISE_PROBS=0.3 bash run_me.sh      # REALISTIC noise sweep: 30% of the queries sampled from
#                                     # the noisy distribution, the attacker does not know the noise
#                                     # (eps = VC bound only), pair LNS like the normal sampled runs
#
# Noise configs use the PERFECT pipeline (--query-percent 1.0 --dist-noise <tv>): every database within
# eps is enumerated, with no cap. They run with --lazy-pairs: the t = 2 pair tables OOMed at 64 GB in
# seconds at 50x50 (Nov 19); --lazy-pairs checks pairs on demand instead and gives the same databases
# (test perfect_lazy_pairs_match_tables). Many databases can still make the final solve large. A noise config counts as done once
# results_<name>_<dist>_p1_noise<tv>.json exists (it has no "lns" field, it is not a pair-LNS result).
# Sampled noise configs (NOISE_PROBS < 1, e.g. 0.3) run the pair LNS (--query-percent <p> --dist-noise <tv>)
# with the normal 2D sizing, as ONE run straight into <grid>/ (no run1..3 merge), and count as done like
# any pair-LNS result (a run that hit its deadline before OUTPUTS databases is rerun, keep-better).
#
# What it does, in order:
#   1. git pull --ff-only (NO_PULL=1 skips it); if this script changed, it restarts itself
#   2. makes the *.sh / *.slurm scripts executable again
#   3. if bin/lama is missing or older than the Rust code (or REBUILD=1), submits build_bin.slurm; every
#      job submitted below then waits for that build (afterok) and runs the snapshot it produces
#   4. refreshes logs/resource_usage.tsv from sacct/sstat: per job its state, elapsed / limit, ACTUAL peak
#      memory vs requested, and for running jobs how far the LNS got (from the log)
#   5. submits every config that has no new-format result and no queued/running job, sizing each job from
#      its own history: OOM -> 2x memory (bigmem past NORMAL_MAX_GB), TIMEOUT (slurm killed it, no result)
#      -> 2x time, and a config that completed before asks for its real peak + 50% instead of the default.
#      A run that hit its LNS deadline before OUTPUTS (1000) consistent databases is rerun with the SAME
#      time limit (more time did not help: runs converge in < 2 h or stall). First attempts ask small
#      (10 GB, 1-3 h by dataset size, see time_2d) so they start quickly.
#   6. RUNS=1 (default): each 2D config is ONE run straight into databases/<grid>/<name>/limits/; any
#      consistent result there (single run or an earlier merge) finishes it.
#      RUNS>=2: 2D configs run RUNS independent times into databases/<grid>_run<k>/ (one shot each: a run with
#      any pair-LNS result is finished; only failures without a result are resubmitted). When all runs of
#      a config are finished, merge_runs.py combines them round-robin (deduplicated, cut at OUTPUTS) into
#      databases/<grid>/<name>/limits/, the place the plots read. A config whose result there already has
#      OUTPUTS consistent databases gets no runs. More runs later: RUNS=4 bash run_me.sh adds a run4
#      (RUNS must be given every time: without it run_me.sh is in single-run mode and ignores run dirs).
#      High-dim configs (HIGHDIM=1) stay single runs in their own dir (queue time).
#   7. prints the status table
# A result counts as done only if results_*.json was written by the pair-LNS code (it has an "lns" field);
# older results are copied to limits/archive_pre_lns/ before their config is rerun.
# A pair-LNS result with output_is_consistent = false (no fully consistent database found, best ones output)
# is NOT done: the config (or that 2D run) is resubmitted and, once the job is submitted, its results /
# reconstruction JSON are DELETED (no archive copy), so the new run's result replaces it (the Rust
# keep-better finds nothing to compare with). Bounded by MAX_ATTEMPTS like any other rerun.
# Everything it prints is also saved in logs/run_me/<timestamp>.log.

set -uo pipefail

# ---------------------------------------------------------------- sweep definition
GRID_2D="${GRID_2D:-50x50}"
NAMES_2D=(drink spitz busstop cali highway shopparis)
# (arrays get their own names: bash cannot export arrays, so reusing PROBS etc. lost them on the restart)
read -r -a DISTS_ARR <<< "${DISTS:-uniform gaussian beta}"
read -r -a PROBS_ARR <<< "${PROBS:-0.01 0.02 0.05 0.1 0.2 0.3}"
HIGHDIM_DIST="${HIGHDIM_DIST:-gaussian}"
read -r -a HIGHDIM_PROBS_ARR <<< "${HIGHDIM_PROBS:-0.3}"
NOISE="${NOISE:-}"           # 1: add the TV-noise sweep, only: nothing else
read -r -a NOISES_ARR <<< "${NOISES:-0.005 0.01 0.02 0.03 0.04 0.05}"   # same TV distances as the 15x15 table
NOISE_MEM_GB="${NOISE_MEM_GB:-64}"   # first attempt; OOM doubles it (bigmem past NORMAL_MAX_GB)
NOISE_TIME_H="${NOISE_TIME_H:-12}"   # first attempt; TIMEOUT doubles it
NOISE_CPUS="${NOISE_CPUS:-32}"
read -r -a NOISE_PROBS_ARR <<< "${NOISE_PROBS:-1}"   # 1: perfect (attacker knows the noise bound); <1: sampled, noise unknown

# ---------------------------------------------------------------- resources
# Measured: Spitz 50x50 peaks at 4.1 GB, nearly all of it the 50x50 query distribution (same for every
# dataset); the old 240 GB was the t = 2 tables, gone now. Ask small so jobs start fast: an OOM doubles it.
CPUS_2D="${CPUS_2D:-16}"
MEM_2D_GB="${MEM_2D_GB:-10}"
OUTPUTS="${OUTPUTS:-1000}"   # distinct consistent databases per run (--lns-outputs) and per merged config
# independent runs per 2D config. Default 1: ONE run straight into databases/<grid>/ (no run dirs, no merge).
# RUNS=3 (or more): runs into databases/<grid>_run<k>/, merged by merge_runs.py. Pass it every time you want
# the multi-run behaviour (also for `status`), and RUNS=4 if you have run4 dirs.
RUNS="${RUNS:-1}"
(( RUNS < 1 )) && RUNS=1
ONLY_LOW="${ONLY_LOW:-}"     # 1: runs beyond the 3rd are only submitted for configs flagged LOW (< MIN_OUTPUTS consistent)
MIN_OUTPUTS=100              # a merged config with fewer consistent databases is flagged LOW in the status
NORMAL_MAX_GB=170      # normal nodes have 180 GB; above this go to bigmem
BIGMEM_MAX_GB=1000
MAX_TIME_H=160         # partitions allow 7 days
MAX_ATTEMPTS="${MAX_ATTEMPTS:-4}"
SETUP_MARGIN_FRAC=0.15 # the LNS gets (1 - this) of the time limit, minus 15 min, so jobs write results in time

DB_ROOT="databases"
TSV="logs/resource_usage.tsv"
LOGDIR="logs/lama"

# ---------------------------------------------------------------- helpers
to_gb() { # 251657732K / 245757.50M / 240G / 1T -> GB (1 decimal)
    awk -v x="$1" 'BEGIN { if (x == "" ) { print ""; exit }
        u = substr(x, length(x)); v = substr(x, 1, length(x) - 1) + 0
        if (u == "K") v /= 1048576; else if (u == "M") v /= 1024; else if (u == "T") v *= 1024
        else if (u != "G") v = x / 1073741824
        printf "%.1f", v }'
}
to_hours() { # [D-]HH:MM:SS -> hours
    awk -v t="$1" 'BEGIN { d = 0; if (index(t, "-")) { split(t, a, "-"); d = a[1]; t = a[2] }
        n = split(t, b, ":"); s = 0; for (i = 1; i <= n; i++) s = s * 60 + b[i]
        printf "%.2f", d * 24 + s / 3600 }'
}

# Rust's f64 Display, as it appears in file names: 1.0 -> 1, 0.050 -> 0.05
rust_float() { awk -v x="$1" 'BEGIN { printf "%g", x + 0 }'; }

# config line: key name dir dim dist prob default_mem_gb default_time_h cpus noise
# (2D: one line per run, dir <grid>_run<k>; the merged result lives in <grid>. noise 0 = no noise)
configs() {
    local names=("$@") n d p k z
    [[ ${#names[@]} -eq 0 ]] && names=("${NAMES_2D[@]}")
    if [[ -n "$NOISE" ]]; then
        # single run straight into <grid>/ (exhaustive enumeration: no runs to merge)
        for n in "${names[@]}"; do
            for d in "${DISTS_ARR[@]}"; do
                for z in "${NOISES_ARR[@]}"; do
                    z=$(rust_float "$z")
                    for p in "${NOISE_PROBS_ARR[@]}"; do
                        p=$(rust_float "$p")
                        if [[ "$p" == 1 ]]; then
                            echo "${n}_${d}_p1_noise${z}@${GRID_2D} $n ${GRID_2D} 2 $d 1 $NOISE_MEM_GB $NOISE_TIME_H $NOISE_CPUS $z"
                        else
                            echo "${n}_${d}_p${p}_noise${z}@${GRID_2D} $n ${GRID_2D} 2 $d $p $MEM_2D_GB $(time_2d "$n" "$p") $CPUS_2D $z"
                        fi
                    done
                done
            done
        done
        [[ "$NOISE" == only ]] && return
    fi
    for n in "${names[@]}"; do
        for d in "${DISTS_ARR[@]}"; do
            for p in "${PROBS_ARR[@]}"; do
                if (( RUNS == 1 )); then  # single run straight into <grid>/
                    echo "${n}_${d}_p${p}@${GRID_2D} $n ${GRID_2D} 2 $d $p $MEM_2D_GB $(time_2d "$n" "$p") $CPUS_2D 0"
                    continue
                fi
                for k in $(seq 1 "$RUNS"); do
                    echo "${n}_${d}_p${p}@${GRID_2D}_run$k $n ${GRID_2D}_run$k 2 $d $p $MEM_2D_GB $(time_2d "$n" "$p") $CPUS_2D 0"
                done
            done
        done
    done
    if [[ "${HIGHDIM:-0}" == 1 ]]; then
        for p in "${HIGHDIM_PROBS_ARR[@]}"; do
            # nh/grid <=5D: the query distribution is <= 4M queries, a few GB. 6D is 86M queries (old runs
            # needed hundreds of GB just for that), and its search is likely too slow to converge in time.
            # times from the 2026-11-17 runs: nh used all of 12 h, 4D all of 4 h (367 of 1000 outputs),
            # 2D/3D finished in minutes; 5D/6D never got past the start solve
            echo "nh_${HIGHDIM_DIST}_p${p}@16x16x14 nh 16x16x14 3 $HIGHDIM_DIST $p 16 24 32 0"
            local dim dir
            for dim in 2 3 4 5 6; do
                dir=$(printf '6%.0s' $(seq 1 "$dim") | sed 's/./&x/g; s/x$//')
                if [[ $dim -le 3 ]]; then echo "grid${dim}d_${HIGHDIM_DIST}_p${p}@$dir grid $dir $dim $HIGHDIM_DIST $p 8 4 16 0"
                elif [[ $dim -eq 4 ]]; then echo "grid${dim}d_${HIGHDIM_DIST}_p${p}@$dir grid $dir $dim $HIGHDIM_DIST $p 8 12 16 0"
                elif [[ $dim -eq 5 ]]; then echo "grid${dim}d_${HIGHDIM_DIST}_p${p}@$dir grid $dir $dim $HIGHDIM_DIST $p 32 24 32 0"
                else echo "grid${dim}d_${HIGHDIM_DIST}_p${p}@$dir grid $dir $dim $HIGHDIM_DIST $p 600 48 48 0"; fi
            done
        done
    fi
}

# time limit (h), sized to how long a run takes to reach a CONSISTENT database, so stalled runs fail and are
# resubmitted sooner (any consistent result finishes a 2D run, even with < OUTPUTS databases). Nov 20 sweep
# (4 h / 8 h at <= 2%): every consistent run finished within 1.91 h total (cali uniform 30%), phase 2 and
# the symmetry pick included; busstop <= 0.64 h, shopparis <= 1.76 h, highway 1.61 h, drink <= 1.54 h
# (deadline), spitz <= 0.68 h (deadline); 1-2% were no slower than 5-30%, so no doubling there any more.
# Runs still inconsistent at 2.1 h had 1k-270k pairs outside epsilon. 3 h -> LNS 2.3 h, 2 h -> 1.45 h,
# 1 h -> 0.6 h. first_consistent_secs in results (since Nov 20) gives the real time to consistency.
time_2d() {
    local n=$1 h
    case "$n" in spitz) h=1 ;; drink) h=2 ;; *) h=3 ;; esac
    echo "$h"
}

job_name() { echo "LAMa_${1%@*}_${1#*@}"; }
# args: key name dir dim dist prob [noise]; noise 0/absent = no noise. prob 1.0 is written "1" by Rust
run_tag() { # name dist prob noise -> <name>_<dist>_p<prob>[_noise<tv>]
    local t="${1}_${2}_p$(rust_float "$3")"
    awk -v z="${4:-0}" 'BEGIN { exit !(z + 0 > 0) }' && t+="_noise$(rust_float "$4")"
    echo "$t"
}
result_file() { echo "$DB_ROOT/$3/$2/limits/results_$(run_tag "$2" "$5" "$6" "${7:-0}").json"; }
recon_file() { echo "$DB_ROOT/$3/$2/limits/$(run_tag "$2" "$5" "$6" "${7:-0}")_reconstruction.json"; }
# none: no result from the pair-LNS code | inconsistent: no fully consistent database (rerun, overwrite)
# | done | more: it hit its deadline before OUTPUTS consistent
# databases (rerun with 2x time) | exhausted: finished early with fewer (no more neighbours to find; done)
# Perfect noise configs (prob 1, no "lns" field): done as soon as the results file exists. Sampled
# noise configs (prob < 1) are pair-LNS results like any other.
result_state() {
    local f; f=$(result_file "$@")
    if awk -v z="${7:-0}" -v p="$6" 'BEGIN { exit !(z + 0 > 0 && p + 0 >= 1) }'; then
        [[ -f "$f" ]] && echo done || echo none
        return
    fi
    [[ -f "$f" ]] && grep -q '"lns"' "$f" || { echo none; return; }
    python3 - "$f" "$OUTPUTS" <<'PY'
import json, sys
d = json.load(open(sys.argv[1])); l = d["lns"]; want = int(sys.argv[2])
if not l["output_is_consistent"]: print("inconsistent")
elif l["returned"] >= want: print("done")
elif l["hit_deadline"]: print("more")
else: print("exhausted")
PY
}
result_line() {
    python3 - "$(result_file "$@")" "$(recon_file "$@")" <<'PY'
import json, sys
d = json.load(open(sys.argv[1])); l = d.get("lns")
if l is None:  # perfect pipeline (noise configs): exhaustive enumeration, no LNS summary
    n = d.get("number_of_databases")
    if n is None:
        try:
            n = len(json.load(open(sys.argv[2])))
        except FileNotFoundError:
            n = "?"
    print(f"{n} DBs (all within eps, exhaustive), eps={d['eps']:.5f}, {d['time_taken'] / 3600:.2f}h")
    sys.exit()
print(f"{l['returned']} DBs ({'all consistent' if l['output_is_consistent'] else 'NOT consistent: best found'}), "
      f"true DB in output={l['true_db_in_output']}, true DB pairs outside eps={l['true_db_pairs_outside']}, "
      f"{d['time_taken'] / 3600:.2f}h{', hit deadline' if l['hit_deadline'] else ''}")
PY
}

is_low() { # results file -> exit 0 if LOW (fewer than MIN_OUTPUTS databases, or not consistent)
    python3 - "$1" "$MIN_OUTPUTS" <<'PY'
import json, sys
d = json.load(open(sys.argv[1])); l = d.get("lns")
if not l:
    sys.exit(1)  # not a pair-LNS result: never flagged
n = d.get("number_of_databases") or l.get("returned") or 0
sys.exit(0 if n < int(sys.argv[2]) or not l.get("output_is_consistent") else 1)
PY
}

merged_note() { # results file -> ", merged: run1 300, run2 ..." (and LOW if < MIN_OUTPUTS)
    python3 - "$1" "$MIN_OUTPUTS" <<'PY'
import json, sys
d = json.load(open(sys.argv[1])); m = d.get("merged_from")
if m:
    n = d.get("number_of_databases") or 0
    low = "  LOW (< %s)" % sys.argv[2] if n < int(sys.argv[2]) or not d["lns"].get("output_is_consistent") else ""
    print(", merged: " + " ".join(f"{k} {v['used']}" for k, v in m.items()) + low)
PY
}

progress_of() { # log file -> short description of where the run is
    local f=$1 line
    [[ -f "$f" ]] || { echo "no log yet"; return; }
    line=$(grep -aE "LNS progress|t = 1 start|True database|Starting LAMA!|Making observed|Sampling [0-9]+ queries|Beginning to set up|LAMa completely finished|panicked|Killed" "$f" | tail -1)
    case "$line" in
        *"LNS progress"*)   echo "LNS ${line#*LNS progress: }" | cut -c1-110 ;;
        *"t = 1 start"*)    echo "LNS started" ;;
        *"True database"*)  echo "scoring the true DB" ;;
        *"Starting LAMA!"*) echo "t=1 tables" ;;
        *"Making observed"*|*"Sampling"*) echo "sampling queries" ;;
        *"Beginning to set up"*) echo "building the query distribution" ;;
        *"finished"*)       echo "writing results" ;;
        *panicked*)         echo "PANIC: $(grep -a -A1 panicked "$f" | tail -1 | cut -c1-90)" ;;
        *)                  echo "starting" ;;
    esac
}

# ---------------------------------------------------------------- 4. resource_usage.tsv
refresh_usage() {
    mkdir -p logs
    local since; since=$(cat logs/run_me/since 2>/dev/null || echo 2026-11-17)
    local tmp; tmp=$(mktemp)
    # job lines and their .batch step (which carries MaxRSS)
    sacct -u "$USER" -S "$since" -n -P \
        --format=JobID,JobName%80,State,Elapsed,Timelimit,ReqMem,MaxRSS,AllocCPUS,Submit 2>/dev/null > "$tmp"
    {
        printf "job_name\tjob_id\tstate\telapsed_h\tlimit_h\tpeak_gb\treq_gb\tcpus\tsubmitted\tprogress\n"
        awk -F'|' '
            $1 ~ /\.batch$/ { id = $1; sub(/\.batch$/, "", id); rss[id] = $7; next }
            $1 ~ /\./ { next }
            $2 ~ /^LAMa_/ { order[++n] = $1; line[$1] = $0 }
            END { for (i = 1; i <= n; i++) { id = order[i]; print line[id] "|" rss[id] } }' "$tmp" |
        while IFS='|' read -r id name state elapsed limit reqmem _ cpus submit rss; do
            state=${state%% *}
            if [[ "$state" == RUNNING ]]; then
                rss=$(sstat -n -P -j "${id}.batch" --format=MaxRSS 2>/dev/null | head -1)
                prog=$(progress_of "$LOGDIR/${name}_${id}.err")
            elif [[ "$state" == PENDING ]]; then prog="queued"
            else prog=$(progress_of "$LOGDIR/${name}_${id}.err"); fi
            printf "%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n" "$name" "$id" "$state" "$(to_hours "$elapsed")" \
                "$(to_hours "$limit")" "$(to_gb "$rss")" "$(to_gb "$reqmem")" "$cpus" "$submit" "$prog"
        done
    } > "$TSV"
    rm -f "$tmp"
}

# history of one job name from the tsv: attempts, last state, last req mem/time, max peak
# Jobs submitted before a reset in logs/run_me/resets.tsv (written by delete_results.sh: "<job name>\t<time>",
# also covering its _run<k> jobs) are ignored, so a deleted config starts with a clean history.
RESETS="logs/run_me/resets.tsv"
history_of() {
    [[ -f "$RESETS" ]] || : > "$RESETS"
    awk -F'\t' -v n="$1" 'FILENAME == ARGV[1] { if (($1 == n || index(n, $1 "_run") == 1) && $2 > cut) cut = $2; next }
        FNR > 1 && $1 == n && $9 >= cut {
            a++; st = $3; req = $7; lim = $5; if ($6 + 0 > pk) pk = $6 + 0; if (st == "COMPLETED" && $6 + 0 > okpk) okpk = $6 + 0 }
        END { printf "%d %s %s %s %s %s\n", a + 0, (st == "" ? "-" : st), (req == "" ? 0 : req), (lim == "" ? 0 : lim), pk + 0, okpk + 0 }' "$RESETS" "$TSV"
}

# ---------------------------------------------------------------- main
main() {
    local self; self=$(readlink -f "$0")
    cd "$(dirname "$self")" || exit 1
    local mode=submit
    if [[ "${1:-}" == status ]]; then mode=status; shift; fi

    # 1. update (before the log starts, so a restart doesn't log twice)
    if [[ $mode == submit && -z "${NO_PULL:-}" && -z "${DRY_RUN:-}" ]]; then
        local before; before=$(git hash-object "$self")
        echo "== git pull"
        git pull --ff-only || { echo "git pull failed (local changes? see git status). Fix it, or NO_PULL=1 bash run_me.sh"; exit 1; }
        if [[ "$before" != "$(git hash-object "$self")" ]]; then
            echo "run_me.sh changed, restarting it"
            NO_PULL=1 exec bash "$self" "$@"
        fi
    fi

    local ts; ts=$(date +%Y%m%d_%H%M%S)
    mkdir -p logs/run_me "$LOGDIR"
    exec > >(tee -a "logs/run_me/$ts.log") 2>&1
    echo "run_me.sh $(date +%FT%T)  mode: $mode${DRY_RUN:+  (DRY_RUN: nothing is submitted)}"
    git log -1 --format='   code: %h %ci %s'

    # 2. exec bits
    chmod u+x ./*.sh ./*.slurm 2>/dev/null || true

    # queued/running LAMa jobs, by name
    local queued; queued=$(squeue -u "$USER" -h -o "%j" 2>/dev/null | grep '^LAMa_' | sort -u)

    # 3. binary
    local dep=""
    if [[ $mode == submit ]]; then
        echo "== binary"
        local why=""
        if [[ -n "${REBUILD:-}" ]]; then why="REBUILD=1"
        elif [[ ! -x bin/lama ]]; then why="no bin/lama"
        elif [[ -n "$(find src Cargo.toml Cargo.lock -newer "$(readlink -f bin/lama)" -print -quit 2>/dev/null)" ]]; then why="older than the Rust code"
        fi
        local building; building=$(squeue -u "$USER" -h -n LAMA_build -o %i | head -1)
        if [[ -n "$building" ]]; then
            echo "   build $building already queued/running; new jobs wait for it"; dep="--dependency=afterok:$building"
        elif [[ -z "$why" ]]; then
            echo "   up to date: $(readlink bin/lama)"
        elif [[ -n "${DRY_RUN:-}" ]]; then
            echo "   would build ($why)"
        else
            local bid; bid=$(sbatch --parsable build_bin.slurm) || { echo "   build submit FAILED"; exit 1; }
            echo "   building ($why): job $bid; new jobs wait for it (afterok)"
            dep="--dependency=afterok:$bid"
        fi
    fi

    # 4. usage
    echo "== $TSV"
    refresh_usage
    echo "   $(($(wc -l < "$TSV") - 1)) LAMa jobs since $(cat logs/run_me/since 2>/dev/null || echo 2026-11-17)"

    # 5. submit
    local n_done=0 n_queued=0 n_sub=0 n_giveup=0
    local status_lines=() to_merge=()
    while read -r key name dir dim dist prob mem time cpus noise; do
        local jn; jn=$(job_name "$key")
        local res; res=$(result_file "$key" "$name" "$dir" "$dim" "$dist" "$prob" "$noise")
        local rstate; rstate=$(result_state "$key" "$name" "$dir" "$dim" "$dist" "$prob" "$noise")
        if [[ "$dir" =~ ^(.+)_run([0-9]+)$ ]]; then
            local base=${BASH_REMATCH[1]} run=${BASH_REMATCH[2]} bkey=${key%_run*}
            local fstate; fstate=$(result_state "$bkey" "$name" "$base" "$dim" "$dist" "$prob")
            # the result in <grid>/ (single run or merge) already has OUTPUTS consistent databases
            if [[ "$fstate" == done ]]; then
                [[ $run == 1 ]] && { n_done=$((n_done + 1)); status_lines+=("DONE     $bkey  $(result_line "$bkey" "$name" "$base" "$dim" "$dist" "$prob")$(merged_note "$(result_file "$bkey" "$name" "$base" "$dim" "$dist" "$prob")")"); }
                continue
            fi
            [[ $run == 1 ]] && to_merge+=("$bkey $name $base $dim $dist $prob")
            # one shot per run: any CONSISTENT pair-LNS result (even with few databases) finishes it;
            # an inconsistent one is rerun and overwritten
            if [[ "$rstate" != none && "$rstate" != inconsistent ]]; then
                status_lines+=("RUN DONE $key  $(result_line "$key" "$name" "$dir" "$dim" "$dist" "$prob")")
                continue
            fi
            # ONLY_LOW=1: an extra run (beyond the 3rd) only for configs whose merged result is LOW
            if [[ -n "$ONLY_LOW" && $run -gt 3 ]]; then
                local fres; fres=$(result_file "$bkey" "$name" "$base" "$dim" "$dist" "$prob")
                if [[ -f "$fres" ]] && ! is_low "$fres"; then
                    continue
                fi
            fi
            # the run dir reads the input from <grid>/<name>/<name>.json
            if [[ -z "${DRY_RUN:-}" && ! -e "$DB_ROOT/$dir/$name/$name.json" ]]; then
                mkdir -p "$DB_ROOT/$dir/$name"
                ln -s "../../$base/$name/$name.json" "$DB_ROOT/$dir/$name/$name.json"
            fi
        elif [[ "$dir" == "$GRID_2D" && "$noise" == 0 ]]; then
            # RUNS=1 single 2D run: one shot like a run dir, any CONSISTENT result (single or an earlier
            # merge) finishes it; none / inconsistent is (re)submitted
            if [[ "$rstate" != none && "$rstate" != inconsistent ]]; then
                n_done=$((n_done + 1))
                status_lines+=("DONE     $key  $(result_line "$key" "$name" "$dir" "$dim" "$dist" "$prob")$(merged_note "$res")")
                continue
            fi
        elif [[ "$rstate" == done || "$rstate" == exhausted ]]; then
            n_done=$((n_done + 1))
            status_lines+=("DONE     $key  $(result_line "$key" "$name" "$dir" "$dim" "$dist" "$prob" "$noise")")
            continue
        fi
        if grep -qx "$jn" <<< "$queued"; then
            n_queued=$((n_queued + 1))
            status_lines+=("QUEUED   $key  $(awk -F'\t' -v n="$jn" '$1 == n { p = $3 " " $10 " (peak " $6 "/" $7 " GB, " $4 "/" $5 " h)" } END { print p }' "$TSV")")
            continue
        fi
        [[ $mode == status ]] && { status_lines+=("TODO     $key  $(history_of "$jn" | awk '{ print ($1 ? $1 " attempt(s), last " $2 : "never run") }')"); continue; }

        # size from this config's history
        local attempts last req lim peak okpeak
        read -r attempts last req lim peak okpeak <<< "$(history_of "$jn")"
        if (( attempts >= MAX_ATTEMPTS )); then
            n_giveup=$((n_giveup + 1))
            status_lines+=("GAVE UP  $key  $attempts attempts, last $last: see $LOGDIR/${jn}_*.err (MAX_ATTEMPTS=$MAX_ATTEMPTS)")
            continue
        fi
        # hit its LNS deadline before OUTPUTS consistent databases: rerun with the default time (no doubling)
        case "$last" in
            OUT_OF_MEMORY) mem=$(awk -v r="$req" -v p="$peak" -v m="$mem" 'BEGIN { x = 2 * r; if (1.5 * p > x) x = 1.5 * p; if (m > x) x = m; printf "%d", x + 0.5 }') ;;
            TIMEOUT)       time=$(awk -v l="$lim" -v t="$time" 'BEGIN { x = 2 * l; if (t > x) x = t; printf "%d", x + 0.5 }') ;;
        esac
        # a config that completed before (e.g. an older code version): its real peak + 50%, at least 8 GB
        if [[ "$last" != OUT_OF_MEMORY ]] && awk -v p="$okpeak" 'BEGIN { exit !(p > 0) }'; then
            mem=$(awk -v p="$okpeak" 'BEGIN { x = 1.5 * p; if (x < 8) x = 8; printf "%d", x + 0.5 }')
        fi
        (( time > MAX_TIME_H )) && time=$MAX_TIME_H
        local part=normal
        (( mem > NORMAL_MAX_GB )) && part=bigmem
        (( mem > BIGMEM_MAX_GB )) && mem=$BIGMEM_MAX_GB
        local lns_h; lns_h=$(awk -v t="$time" -v f="$SETUP_MARGIN_FRAC" 'BEGIN { x = t * (1 - f) - 0.25; if (x < 0.25) x = 0.25; printf "%.2f", x }')
        local args="--dir-path $DB_ROOT/$dir --name $name --t 2 --dim $dim --dist $dist --padding 0 --query-percent $prob --lns-hours $lns_h --lns-outputs $OUTPUTS"
        # --start-secs: t = 1 start budget (60 s objective solve, then all-different-only with the rest, >= 60 s)
        [[ -n "${START_SECS:-}" ]] && args+=" --start-secs $START_SECS"
        # sampled noise: same pair LNS, queries drawn from the noisy distribution, attacker unaware
        if [[ "$noise" != 0 && "$prob" != 1 ]]; then
            args+=" --dist-noise $noise"
        # perfect noise: all queries, exact frequencies, no LNS; enumeration has no deadline
        elif [[ "$noise" != 0 ]]; then
            args="--dir-path $DB_ROOT/$dir --name $name --t 2 --dim $dim --dist $dist --padding 0 --query-percent 1.0 --dist-noise $noise --lazy-pairs"
            lns_h="no deadline, exhaustive enumeration"
        fi

        # keep earlier results next to the new ones (old code, or a pair-LNS run that ran out of time)
        # (not for an inconsistent result: that one is deleted after the submit below, no copy kept)
        local old; old=$(dirname "$res")/archive_pre_lns
        [[ "$rstate" == more ]] && old=$(dirname "$res")/archive_short_runs/$(date +%Y%m%d_%H%M%S)
        if [[ -f "$res" && -z "${DRY_RUN:-}" && "$rstate" != inconsistent ]]; then
            mkdir -p "$old"
            cp -n "$res" "$old/" 2>/dev/null
            cp -n "$(recon_file "$key" "$name" "$dir" "$dim" "$dist" "$prob" "$noise")" "$old/" 2>/dev/null
        fi

        local desc="${mem}G ${cpus}cpu ${time}h $part (LNS ${lns_h}$([[ $noise == 0 || $prob != 1 ]] && echo h))$([[ $attempts -gt 0 ]] && echo ", attempt $((attempts + 1)) after $last")$([[ $rstate == more ]] && echo ", last run hit its deadline")$([[ $rstate == inconsistent ]] && echo ", OVERWRITES an inconsistent result")"
        if [[ -n "${DRY_RUN:-}" ]]; then
            status_lines+=("WOULD    $key  $desc")
            continue
        fi
        local jid
        jid=$(sbatch --parsable $dep --job-name="$jn" --partition="$part" --cpus-per-task="$cpus" --mem="${mem}G" \
            --time="$(awk -v t="$time" 'BEGIN { printf "%d-%02d:00:00", int(t / 24), t % 24 }')" \
            --output="$LOGDIR/%x_%j.out" --error="$LOGDIR/%x_%j.err" \
            --export=ALL,LAMA_ARGS="$args" run_lama_one.slurm) || { status_lines+=("SUBMIT FAILED  $key"); continue; }
        n_sub=$((n_sub + 1))
        # inconsistent result: delete it now (only once the job is submitted), so the new run overwrites it
        # instead of the Rust keep-better comparing against it or archiving one of the two
        if [[ "$rstate" == inconsistent ]]; then
            rm -f "$res" "$(recon_file "$key" "$name" "$dir" "$dim" "$dist" "$prob" "$noise")"
        fi
        status_lines+=("SUBMIT   $key  job $jid: $desc")
    done < <(configs "$@")

    # 6. merge the runs of every 2D config whose runs are all finished (merge_runs.py skips up-to-date ones)
    if [[ -z "${DRY_RUN:-}" && ${#to_merge[@]} -gt 0 ]]; then
        echo
        echo "== merging runs ($RUNS per config) into $GRID_2D"
        local m bkey name base dim dist prob k busy
        for m in "${to_merge[@]}"; do
            read -r bkey name base dim dist prob <<< "$m"
            # runs this config has: 1..3 always, plus any later run with a result or a queued job
            # (ONLY_LOW skips run4+ for configs that are not LOW, so those merge over 3 runs)
            local nruns=$(( RUNS < 3 ? RUNS : 3 ))
            for k in $(seq 4 "$RUNS"); do
                if grep -qx "$(job_name "${bkey}_run$k")" <<< "$queued" || \
                   [[ -f "$(result_file "" "$name" "${base}_run$k" "$dim" "$dist" "$prob")" ]]; then nruns=$k; fi
            done
            busy=0
            for k in $(seq 1 "$nruns"); do
                grep -qx "$(job_name "${bkey}_run$k")" <<< "$queued" && busy=1
                [[ -f "$(result_file "" "$name" "${base}_run$k" "$dim" "$dist" "$prob")" ]] || busy=1
            done
            (( busy )) && continue
            echo "   $(python3 merge_runs.py --root "$DB_ROOT" --grid "$base" --name "$name" --dist "$dist" --prob "$prob" --runs "$nruns" --outputs "$OUTPUTS" 2>&1 | tail -1)"
            status_lines+=("MERGED   $bkey  $(result_line "$bkey" "$name" "$base" "$dim" "$dist" "$prob")$(merged_note "$(result_file "$bkey" "$name" "$base" "$dim" "$dist" "$prob")")")
        done
    fi

    # 7. summary
    echo
    echo "== status ($n_done done, $n_queued queued/running, $n_sub submitted now, $n_giveup gave up)"
    printf '%s\n' "${status_lines[@]}" | sort
    echo
    echo "Per job (actual peak memory vs requested, how far it got): column -t -s\$'\\t' $TSV | less -S"
    echo "Saved to logs/run_me/$ts.log. Later: bash run_me.sh status"
}

# main is called on the last line, so bash has read the whole file before git pull can change it
main "$@"
