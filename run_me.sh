#!/bin/bash
# run_me.sh: run this on hopper after every fix. It never deletes results.
#
#   bash run_me.sh                    # 50x50 (no padding) sampled sweep: 6 datasets x 3 dists x 1,2,3,5% queries,
#                                     # ONE run per config (RUNS = 1, default since 2026-12-16) aiming at OUTPUTS
#                                     # (1000) databases, straight into databases/50x50/ (no merge)
#   RUNS=4 bash run_me.sh             # the old 4-run pipeline: OUTPUTS/RUNS = 250 databases each into
#                                     # databases/50x50_run1..4/, merged (merge_runs.py) into databases/50x50/
#   GRID_2D=50x50_pad10 bash run_me.sh  # the padded grid (70x70, --padding 10, taken from the _pad<k> suffix)
#   bash delete_results.sh -n busstop -d gaussian -p 5%    # wipe one config's LAMa results to rerun it
#   bash run_me.sh drink spitz        # only these datasets
#   HIGHDIM=1 bash run_me.sh          # also the high-dim runs (nh 16x16x14, grid 2D..6D; gaussian, 30%)
#   HIGHDIM_ONLY=nh HIGHDIM_DISTS="uniform gaussian beta" HIGHDIM_PROBS="0.01 0.02 0.05" bash run_me.sh
#                                     # ONLY these high-dim configs (no 2D sweep): HIGHDIM_ONLY = key prefixes
#                                     # (nh, grid2d ... grid6d), HIGHDIM_DISTS = several distributions
#   bash run_me.sh status             # only refresh logs/resource_usage.tsv and print where every run is
#   DRY_RUN=1 bash run_me.sh          # show what it would submit, change nothing
#   AUTO_RESET=0 bash run_me.sh       # do NOT give 2D runs that gave up (no consistent DB) a fresh set of attempts
#   PROBS="0.01 0.05" DISTS=uniform bash run_me.sh   # narrow the sweep
#   ORTOOLS_START=0 bash run_me.sh    # sampled runs WITHOUT --ortools-start (default: with it whenever OR-Tools is
#                                     # installed at ORTOOLS_DIR, /scratch/dblackle/ortools; build_bin.slurm then
#                                     # builds with --features ortools). It only changes how the first database is
#                                     # found; without it (or if it does not fit in memory) the Pumpkin start is used
#   NOISE=1 bash run_me.sh            # also the sampled TV-noise sweep on GRID_2D (NOISE_PROBS="0.05",
#                                     # same RUNS pipeline and 30m -> 4h -> 4h schedule as clean 2D)
#   NOISE=only bash run_me.sh spitz   # only the noise sweep (here: only spitz)
#   NOISES="0.01 0.03 0.05" NOISE=only bash run_me.sh  # specific TV distances
#   NOISE=only NOISE_PROBS=1 bash run_me.sh            # perfect-setting noise sweep (p = 1.0, --lazy-pairs)
#   PROBS=1 DISTS="gaussian uniform flat" MAX_SOLUTIONS=1000000 bash run_me.sh
#                                     # perfect setting (p = 1.0, --lazy-pairs, single run straight into
#                                     # <grid>/, no LNS / no _run1..4); MAX_SOLUTIONS caps huge spaces
#                                     # (spitz flat) fairly across roots while rigid datasets stay exact
#                                     # flat-distribution configs always use GRID_FLAT (default 50x50_pad10)
#                                     # for 2D datasets and GRID_NH_FLAT (default 16x16x14_pad10) for nh,
#                                     # which is included automatically for flat when no datasets are given;
#                                     # every other config uses GRID_2D (default 50x50) / 16x16x14
#
# Perfect noise configs (NOISE_PROBS=1) use the PERFECT pipeline (--query-percent 1.0 --dist-noise <tv>): every database within
# eps is enumerated, with no cap. They run with --lazy-pairs: the t = 2 pair tables OOMed at 64 GB in
# seconds (Nov 19); --lazy-pairs checks pairs on demand instead and gives the same databases
# (test perfect_lazy_pairs_match_tables). Many databases can still make the final solve large. A perfect noise config counts as done once
# results_<name>_<dist>_p1_noise<tv>.json exists (it has no "lns" field, it is not a pair-LNS result).
# Sampled noise configs (NOISE_PROBS < 1, default "0.05"; 30% dropped 2026-12-13, 2D uses 1/2/3/5% only) use the exact same
# pipeline as regular 2D sampled runs: by default (RUNS = 1) one run into <grid>/ aiming at OUTPUTS consistent DBs
# (30 min -> 4 h -> 4 h, --require-consistent, pool-saturation early stop); with RUNS > 1, RUNS runs in
# <grid>_run1..RUNS/ aiming at OUTPUTS/RUNS each, merged into <grid>/ via merge_runs.py --noise <tv>.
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
#      First attempts ask small (16 GB, 30 min for 2D, see time_2d) so they start quickly.
#   6. merges the runs of every 2D config whose runs are all finished (merge_runs.py) into <grid>/
#   7. prints the status table
# 2D sampled sweep (clean and sampled TV noise): RUNS = 1 (default since 2026-12-16): one run per config straight
# into databases/<grid>/, aiming at OUTPUTS (1000) databases, same --require-consistent / retry rules as below
# (a run that stops early with fewer, e.g. a saturated pool, is done). With RUNS > 1 (the pre-2026-12-16 default
# was 4): RUNS independent runs per config, each in
# databases/<grid>_run<k>/ (input symlinked from <grid>/; the Rust binary auto-creates <grid>/<name>/<name>.json
# from 50x50/ if missing), each aiming at OUTPUTS/RUNS databases and
# run with --require-consistent: a run stops early if its consistent pool saturates (outputs whatever >= 1
# consistent DBs it found and does not resubmit); a run that finds no fully consistent database writes NOTHING
# (it reruns the pipeline with a new query sample while time is left, then exits 3 = FAILED) and is resubmitted:
# attempt 1 gets TIME_2D_FIRST_H (0.5 h = 30 min), and retries get TIME_2D_RETRY_H (4 h), up to
# MAX_INCONSISTENT_ATTEMPTS (3 = 30 min -> 4 h -> 4 h, then stop); every other failure (OOM, TIMEOUT, crash)
# counts toward MAX_ATTEMPTS (4) = the first + 3 retries (slurm history since logs/run_me/since;
# CANCELLED jobs are ignored; delete_results.sh resets the count). A MANUAL run_me.sh (AUTO_RESET=1, default) resets
# the exit-3 count of a 2D run that gave up on it with no result: it gets MAX_INCONSISTENT_ATTEMPTS more jobs, all at
# TIME_2D_RETRY_H (logged in resets.tsv; self-resubmits never reset; AUTO_RESET=0 = keep giving up). A run with any consistent result is done. Once no run of a config is queued and
# every run is done or gave up (at least one done), merge_runs.py combines them round-robin (deduplicated,
# cut at OUTPUTS) into databases/<grid>/<name>/limits/, the place the plots read (it re-merges only when a
# run result is newer than the merge). RUNS must be the same every time.
# Every other config (perfect p=1, HIGHDIM) is ONE run straight into its grid dir aiming at OUTPUTS.
# High-dim runs do not use --require-consistent (they still write the restarts' best databases, flagged
# output_is_consistent = false, which is then rerun as below).
# A result counts as done only if results_*.json was written by the pair-LNS code (it has an "lns" field);
# older results are copied to limits/archive_pre_lns/ before their config is rerun.
# A pair-LNS result with output_is_consistent = false (no fully consistent database found, best ones output)
# is NOT done: the config (or that 2D run) is resubmitted and, once the job is submitted, its results /
# reconstruction JSON are DELETED (no archive copy), so the new run's result replaces it (the Rust
# keep-better finds nothing to compare with). Bounded by MAX_ATTEMPTS like any other rerun.
# 2D jobs resubmit themselves (since 2026-12-10): when the binary ends (exit 3 = no consistent database, or
# any other exit), run_lama_one.slurm runs NO_PULL=1 bash run_me.sh for ONLY that config (LAMA_RESUBMIT =
# name:dist:prob:noise), ignoring its own still-running job, so a failed run is resubmitted (same sizing
# and MAX_ATTEMPTS as a manual rerun) and the last run to finish merges the config, without logging in.
# Jobs killed by slurm (OOM, TIMEOUT) cannot do this: rerun run_me.sh for those. SELF_RESUBMIT=0 turns it off.
# High-dim jobs never resubmit themselves.
# Everything it prints is also saved in logs/run_me/<timestamp>.log.

set -uo pipefail

# ---------------------------------------------------------------- sweep definition
GRID_2D="${GRID_2D:-50x50}"
# flat-distribution configs (the exact p = 1 flat runs) stay on the padded grids
GRID_FLAT="${GRID_FLAT:-50x50_pad10}"
GRID_NH_FLAT="${GRID_NH_FLAT:-16x16x14_pad10}"
NH_FLAT_MEM_GB="${NH_FLAT_MEM_GB:-32}"
NH_FLAT_TIME_H="${NH_FLAT_TIME_H:-4}"
# --padding of a 2D grid dir: PADDING_2D if set (GRID_2D only), else the _pad<k> suffix, else 0
grid_padding() {
    local g=${1%_run*}
    if [[ "$g" == "$GRID_2D" && -n "${PADDING_2D:-}" ]]; then echo "$PADDING_2D"
    elif [[ "$g" =~ _pad([0-9]+)$ ]]; then echo "${BASH_REMATCH[1]}"
    else echo 0; fi
}
NAMES_2D=(drink spitz busstop cali highway shopparis)
# (arrays get their own names: bash cannot export arrays, so reusing PROBS etc. lost them on the restart)
read -r -a DISTS_ARR <<< "${DISTS:-uniform gaussian beta}"
read -r -a PROBS_ARR <<< "${PROBS:-0.01 0.02 0.05}"
if [[ -n "${HIGHDIM_DISTS:-}" ]]; then
    read -r -a HIGHDIM_DISTS_ARR <<< "$HIGHDIM_DISTS"
elif [[ -n "${HIGHDIM_DIST:-}" ]]; then
    read -r -a HIGHDIM_DISTS_ARR <<< "$HIGHDIM_DIST"
else
    HIGHDIM_DISTS_ARR=(uniform gaussian beta)
fi
read -r -a HIGHDIM_ONLY_ARR <<< "${HIGHDIM_ONLY:-}"   # non-empty: only high-dim configs whose key starts with one of these
read -r -a HIGHDIM_PROBS_ARR <<< "${HIGHDIM_PROBS:-0.01 0.02 0.05}"
NOISE="${NOISE:-}"           # 1: add the TV-noise sweep, only: nothing else
read -r -a NOISES_ARR <<< "${NOISES:-0.005 0.01 0.02 0.03 0.04 0.05}"   # same TV distances as the 15x15 table
NOISE_MEM_GB="${NOISE_MEM_GB:-64}"   # first attempt for p = 1 perfect noise; OOM doubles it (bigmem past NORMAL_MAX_GB)
NOISE_TIME_H="${NOISE_TIME_H:-12}"   # first attempt for p = 1 perfect noise; TIMEOUT doubles it
NOISE_CPUS="${NOISE_CPUS:-8}"
read -r -a NOISE_PROBS_ARR <<< "${NOISE_PROBS:-0.05}"   # <1: sampled (4 runs + merge, noise unknown); 1: perfect (noise bound known)
PERFECT_MEM_GB="${PERFECT_MEM_GB:-16}"     # noiseless p = 1 (--lazy-pairs peaks ~5-6 GB on 50x50_pad10)
PERFECT_TIME_H="${PERFECT_TIME_H:-4}"      # first attempt; TIMEOUT doubles it
PERFECT_CPUS="${PERFECT_CPUS:-8}"
MAX_SOLUTIONS="${MAX_SOLUTIONS:-0}"        # perfect setting (--query-percent 1.0) cap (0 = unlimited)
# OR-Tools sparse-backbone 2-step optimize-then-enumerate (--ortools-start, Bernstein + 1k outputs by default): on if OR-Tools is installed at ORTOOLS_DIR
ORTOOLS_DIR="${ORTOOLS_DIR:-/scratch/dblackle/ortools}"
ORTOOLS_START="${ORTOOLS_START:-1}"
[[ -f "$ORTOOLS_DIR/include/ortools/sat/cp_model.h" ]] || ORTOOLS_START=0

# ---------------------------------------------------------------- resources
# Measured: 50x50 base is ~3-10 GB; with OR-Tools Bernstein k=8 3-col opt, even highway/shopparis/
# busstop/cali at 1% uniform need ~5.6-7.6 GB for tables (+ base). Ask 24G so opt fits on attempt 1.
CPUS_2D="${CPUS_2D:-8}"
CPUS_HIGHDIM="${CPUS_HIGHDIM:-8}"
MEM_2D_GB="${MEM_2D_GB:-32}"
OUTPUTS="${OUTPUTS:-1000}"   # distinct consistent databases per config (--lns-outputs; per run: OUTPUTS/RUNS)
RUNS="${RUNS:-1}"            # runs per 2D sampled config; 1 (default since 2026-12-16) = single run into <grid>/,
                             # > 1 = runs in <grid>_run<k>/ merged into <grid>/ (was 4)
(( RUNS < 1 )) && RUNS=1
NORMAL_MAX_GB=170      # normal nodes have 180 GB; above this go to bigmem
BIGMEM_MAX_GB=1000
MAX_TIME_H=160         # partitions allow 7 days
TIME_2D_FIRST_H="${TIME_2D_FIRST_H:-0.5}"   # 1st attempt of a 2D sampled run (0.5 h = 30 min)
TIME_2D_RETRY_H="${TIME_2D_RETRY_H:-4}"     # retries after exit 3 (no consistent DB found)
MAX_ATTEMPTS="${MAX_ATTEMPTS:-4}"   # jobs per config: the first + 3 retries (OOM, TIMEOUT, crash, inconsistent high-dim)
# 2D only: exit-3 (no consistent DB found) attempts follow 30 min -> 4 h -> 4 h (3 total attempts), then stop;
# they do not count toward MAX_ATTEMPTS, every other failure (OOM, TIMEOUT, crash) does
MAX_INCONSISTENT_ATTEMPTS="${MAX_INCONSISTENT_ATTEMPTS:-3}"
SETUP_MARGIN_FRAC=0.15 # for > 1 h jobs, LNS gets (1 - this) of the time limit minus 15 min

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
fmt_slurm_time() { # hours (may be fractional, e.g. 0.5 -> 0-00:30:00, 4 -> 0-04:00:00)
    awk -v t="$1" 'BEGIN { m = int(t * 60 + 0.5); if (m < 1) m = 1
        printf "%d-%02d:%02d:00", int(m / 1440), int((m % 1440) / 60), m % 60 }'
}

# Rust's f64 Display, as it appears in file names: 1.0 -> 1, 0.050 -> 0.05
rust_float() { awk -v x="$1" 'BEGIN { printf "%g", x + 0 }'; }

# config line: key name dir dim dist prob default_mem_gb default_time_h cpus noise
# (noise 0 = no noise; 2D sweep with RUNS > 1: one line per run, dir <grid>_run<k>, key ..._run<k>)
configs() {
    local names=("$@") default_names=0 n d p k z g run_names
    if [[ ${#names[@]} -eq 0 ]]; then
        names=("${NAMES_2D[@]}")
        default_names=1
    fi
    if (( ${#HIGHDIM_ONLY_ARR[@]} > 0 )); then
        highdim_configs | while read -r line; do
            for k in "${HIGHDIM_ONLY_ARR[@]}"; do [[ "$line" == "$k"* ]] && { echo "$line"; break; }; done
        done
        return
    fi
    if [[ -n "$NOISE" ]]; then
        for n in "${names[@]}"; do
            for d in "${DISTS_ARR[@]}"; do
                g=$GRID_2D; [[ "$d" == flat ]] && g=$GRID_FLAT
                for z in "${NOISES_ARR[@]}"; do
                    z=$(rust_float "$z")
                    for p in "${NOISE_PROBS_ARR[@]}"; do
                        p=$(rust_float "$p")
                        if [[ "$p" == 1 ]]; then
                            echo "${n}_${d}_p1_noise${z}@${g} $n ${g} 2 $d 1 $NOISE_MEM_GB $NOISE_TIME_H $NOISE_CPUS $z"
                        elif (( RUNS == 1 )); then
                            echo "${n}_${d}_p${p}_noise${z}@${g} $n ${g} 2 $d $p $MEM_2D_GB $(time_2d "$n" "$p") $CPUS_2D $z"
                        else
                            for k in $(seq 1 "$RUNS"); do
                                echo "${n}_${d}_p${p}_noise${z}@${g}_run$k $n ${g}_run$k 2 $d $p $MEM_2D_GB $(time_2d "$n" "$p") $CPUS_2D $z"
                            done
                        fi
                    done
                done
            done
        done
        [[ "$NOISE" == only ]] && return
    fi
    for d in "${DISTS_ARR[@]}"; do
        run_names=("${names[@]}")
        if (( default_names )) && [[ "$d" == flat ]]; then
            run_names+=(nh)
        fi
        for n in "${run_names[@]}"; do
            if [[ "$n" == nh ]]; then
                g=16x16x14; [[ "$d" == flat ]] && g=$GRID_NH_FLAT
                for p in "${PROBS_ARR[@]}"; do
                    p=$(rust_float "$p")
                    if [[ "$p" == 1 ]]; then
                        if [[ "$d" == flat ]]; then
                            echo "nh_${d}_p1@${g} nh ${g} 3 $d 1 $NH_FLAT_MEM_GB $NH_FLAT_TIME_H $PERFECT_CPUS 0"
                        else
                            echo "nh_${d}_p1@${g} nh ${g} 3 $d 1 $PERFECT_MEM_GB $PERFECT_TIME_H $PERFECT_CPUS 0"
                        fi
                    elif awk -v x="$p" 'BEGIN { exit !(x + 0 >= 0.02) }'; then
                        echo "nh_${d}_p${p}@${g} nh ${g} 3 $d $p 48 4 $CPUS_HIGHDIM 0"
                    else
                        echo "nh_${d}_p${p}@${g} nh ${g} 3 $d $p 64 4 $CPUS_HIGHDIM 0"
                    fi
                done
                continue
            fi
            g=$GRID_2D; [[ "$d" == flat ]] && g=$GRID_FLAT
            for p in "${PROBS_ARR[@]}"; do
                p=$(rust_float "$p")
                if [[ "$p" == 1 ]]; then
                    echo "${n}_${d}_p1@${g} $n ${g} 2 $d 1 $PERFECT_MEM_GB $PERFECT_TIME_H $PERFECT_CPUS 0"
                    continue
                fi
                if (( RUNS == 1 )); then
                    echo "${n}_${d}_p${p}@${g} $n ${g} 2 $d $p $MEM_2D_GB $(time_2d "$n" "$p") $CPUS_2D 0"
                    continue
                fi
                for k in $(seq 1 "$RUNS"); do
                    echo "${n}_${d}_p${p}@${g}_run$k $n ${g}_run$k 2 $d $p $MEM_2D_GB $(time_2d "$n" "$p") $CPUS_2D 0"
                done
            done
        done
    done
    [[ "${HIGHDIM:-0}" == 1 ]] && highdim_configs
}

# high-dim config lines (nh 16x16x14 / GRID_NH_FLAT, grid 2D..6D) for every HIGHDIM_DISTS x HIGHDIM_PROBS
highdim_configs() {
    local p hd np nhg
    for hd in "${HIGHDIM_DISTS_ARR[@]}"; do
        nhg=16x16x14; [[ "$hd" == flat ]] && nhg=$GRID_NH_FLAT
        for p in "${HIGHDIM_PROBS_ARR[@]}"; do
            np=$(rust_float "$p")
            # Measured backbone sizes (Bernstein k=8 + chunked OR-Tools presolve):
            #   nh (3D, n=1349): 48G (p >= 2%) / 64G (p < 2%) / 4h / 8cpu (normal)
            #   grid2d (n=11): tiny -> 8G / 0.5h / 8cpu (normal)
            #   grid3d (n=65): up to ~11 GB 3-col opt at 1% unif -> 24G / 1h / 8cpu (normal)
            #   grid4d (n=443): 5% -> 48G/2h/8cpu; 2% -> 64G/4h/8cpu; 1% -> 96G/6h/8cpu (all normal!)
            #   grid5d (n=2679): 5%/2% -> 128G/12h/8cpu; 1% -> 160G/16h/8cpu (all normal!)
            #   grid6d (n=16308): base drops ~218 GB after freeing query HashMaps in mod.rs -> 512G/48h/8cpu (bigmem)
            if [[ "$np" == 1 ]]; then
                if [[ "$hd" == flat ]]; then
                    echo "nh_${hd}_p1@${nhg} nh ${nhg} 3 $hd 1 $NH_FLAT_MEM_GB $NH_FLAT_TIME_H $PERFECT_CPUS 0"
                else
                    echo "nh_${hd}_p1@${nhg} nh ${nhg} 3 $hd 1 $PERFECT_MEM_GB $PERFECT_TIME_H $PERFECT_CPUS 0"
                fi
            elif awk -v x="$p" 'BEGIN { exit !(x + 0 >= 0.02) }'; then
                echo "nh_${hd}_p${p}@${nhg} nh ${nhg} 3 $hd $p 48 4 $CPUS_HIGHDIM 0"
            else
                echo "nh_${hd}_p${p}@${nhg} nh ${nhg} 3 $hd $p 64 4 $CPUS_HIGHDIM 0"
            fi
            local dim dir
            for dim in 2 3 4 5 6; do
                dir=$(printf '6%.0s' $(seq 1 "$dim") | sed 's/./&x/g; s/x$//')
                if [[ $dim -eq 2 ]]; then
                    echo "grid${dim}d_${hd}_p${p}@$dir grid $dir $dim $hd $p 8 0.5 $CPUS_HIGHDIM 0"
                elif [[ $dim -eq 3 ]]; then
                    echo "grid${dim}d_${hd}_p${p}@$dir grid $dir $dim $hd $p 24 1 $CPUS_HIGHDIM 0"
                elif [[ $dim -eq 4 ]]; then
                    if awk -v x="$p" 'BEGIN { exit !(x + 0 >= 0.05) }'; then
                        echo "grid${dim}d_${hd}_p${p}@$dir grid $dir $dim $hd $p 48 2 $CPUS_HIGHDIM 0"
                    elif awk -v x="$p" 'BEGIN { exit !(x + 0 >= 0.02) }'; then
                        echo "grid${dim}d_${hd}_p${p}@$dir grid $dir $dim $hd $p 64 4 $CPUS_HIGHDIM 0"
                    else
                        echo "grid${dim}d_${hd}_p${p}@$dir grid $dir $dim $hd $p 96 6 $CPUS_HIGHDIM 0"
                    fi
                elif [[ $dim -eq 5 ]]; then
                    if awk -v x="$p" 'BEGIN { exit !(x + 0 >= 0.02) }'; then
                        echo "grid${dim}d_${hd}_p${p}@$dir grid $dir $dim $hd $p 128 12 $CPUS_HIGHDIM 0"
                    else
                        echo "grid${dim}d_${hd}_p${p}@$dir grid $dir $dim $hd $p 160 16 $CPUS_HIGHDIM 0"
                    fi
                else
                    echo "grid${dim}d_${hd}_p${p}@$dir grid $dir $dim $hd $p 512 48 $CPUS_HIGHDIM 0"
                fi
            done
        done
    done
}

# time limit (h), sized to how long a run takes to reach a CONSISTENT database, so stalled runs fail and are
# resubmitted sooner (any consistent result finishes a run, even with < OUTPUTS databases). Nov 20 sweep
# (4 h / 8 h at <= 2%): every consistent run finished within 1.91 h total (cali uniform 30%), phase 2 and
# the symmetry pick included; busstop <= 0.64 h, shopparis <= 1.76 h, highway 1.61 h, drink <= 1.54 h
# (deadline), spitz <= 0.68 h (deadline); 1-2% were no slower than 5-30%, so no doubling there any more.
# Runs still inconsistent at 2.1 h had 1k-270k pairs outside epsilon. 3 h -> LNS 2.3 h, 2 h -> 1.45 h,
# 1 h -> 0.6 h. first_consistent_secs in results (since Nov 20) gives the real time to consistency.
time_2d() {
    local n=$1 h
    # 1st attempt uses TIME_2D_FIRST_H (0.5 h = 30 min); exit-3 retries step up to TIME_2D_RETRY_H (4 h)
    # up to MAX_INCONSISTENT_ATTEMPTS (3 = 30 min -> 4 h -> 4 h, then stop). TIME_2D_H overrides both.
    h=${TIME_2D_H:-$TIME_2D_FIRST_H}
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
# | done: consistent (with however many databases it found)
# Perfect configs (prob 1, noiseless or noisy, no "lns" field): done as soon as the results file exists.
# Sampled configs (prob < 1, with or without noise) are pair-LNS results (done once consistent).
result_state() {
    local f; f=$(result_file "$@")
    if awk -v p="$6" 'BEGIN { exit !(p + 0 >= 1) }'; then
        [[ -f "$f" ]] && echo done || echo none
        return
    fi
    [[ -f "$f" ]] && grep -q '"lns"' "$f" || { echo none; return; }
    python3 - "$f" "$OUTPUTS" <<'PY'
import json, sys
d = json.load(open(sys.argv[1])); l = d["lns"]; want = int(sys.argv[2])
print("done" if l["output_is_consistent"] else "inconsistent")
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
stop = ", pool saturated" if l.get("pool_saturated") else (", hit deadline" if l["hit_deadline"] else "")
print(f"{l['returned']} DBs ({'all consistent' if l['output_is_consistent'] else 'NOT consistent: best found'}), "
      f"true DB in output={l['true_db_in_output']}, true DB pairs outside eps={l['true_db_pairs_outside']}, "
      f"{d['time_taken'] / 3600:.2f}h{stop}")
PY
}

merged_runs() { # results file -> its merged_from run labels, space separated ("" if not a merge / missing)
    [[ -f "$1" ]] || return 0
    python3 -c 'import json, sys; print(" ".join(sorted(json.load(open(sys.argv[1])).get("merged_from") or {})))' "$1"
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
    local filter="${1:-}"
    mkdir -p logs
    local since; since=$(cat logs/run_me/since 2>/dev/null || echo 2026-11-17)
    local tmp; tmp=$(mktemp)
    # job lines and their .batch step (which carries MaxRSS); retry briefly if slurmdbd hiccups
    local ok=0 attempt
    for attempt in 1 2 3; do
        if sacct -u "$USER" -S "$since" -n -P \
            --format=JobID,JobName%80,State,Elapsed,Timelimit,ReqMem,MaxRSS,AllocCPUS,Submit,ExitCode 2>/dev/null > "$tmp"; then
            if [[ -z "${RUN_ME_SELF_JOB:-}" ]] || grep -q "^${RUN_ME_SELF_JOB}|" "$tmp"; then
                ok=1
                break
            fi
        fi
        sleep 2
    done
    if (( ! ok )); then
        rm -f "$tmp"
        echo "ERROR: sacct failed or did not return job ${RUN_ME_SELF_JOB:-}; aborting to avoid submitting with incomplete history" >&2
        return 1
    fi
    local out; out=$(mktemp "${TSV}.tmp.XXXXXX")
    {
        printf "job_name\tjob_id\tstate\telapsed_h\tlimit_h\tpeak_gb\treq_gb\tcpus\tsubmitted\tprogress\texit_code\n"
        awk -F'|' -v filt="$filter" '
            BEGIN {
                if (filt != "") {
                    m = split(filt, arr, "|")
                    for (i = 1; i <= m; i++) want[arr[i]] = 1
                }
            }
            $1 ~ /\.batch$/ { id = $1; sub(/\.batch$/, "", id); rss[id] = $7; next }
            $1 ~ /\./ { next }
            $2 ~ /^LAMa_/ && (filt == "" || ($2 in want)) { order[++n] = $1; line[$1] = $0 }
            END { for (i = 1; i <= n; i++) { id = order[i]; print line[id] "|" rss[id] } }' "$tmp" |
        while IFS='|' read -r id name state elapsed limit reqmem _ cpus submit exitc rss; do
            state=${state%% *}
            if [[ "$state" == RUNNING ]]; then
                rss=$(sstat -n -P -j "${id}.batch" --format=MaxRSS 2>/dev/null | head -1)
                prog=$(progress_of "$LOGDIR/${name}_${id}.err")
            elif [[ "$state" == PENDING ]]; then prog="queued"
            else prog=$(progress_of "$LOGDIR/${name}_${id}.err"); fi
            printf "%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n" "$name" "$id" "$state" "$(to_hours "$elapsed")" \
                "$(to_hours "$limit")" "$(to_gb "$rss")" "$(to_gb "$reqmem")" "$cpus" "$submit" "$prog" "${exitc%%:*}"
        done
    } > "$out"
    mv -f "$out" "$TSV"
    rm -f "$tmp"
}

# history of one job name from the tsv: attempts, last state, last req mem/time, max peak, completed peak,
# then attempts that ended with exit code 3 (no consistent database), all other attempts, and the largest
# memory request that ran out of memory.
# The job that runs this from inside itself (RUN_ME_SELF_JOB, still RUNNING in sacct) counts with the exit
# code it passed in RUN_ME_SELF_RC.
# CANCELLED jobs (manual scancel) are ignored so cancelling queued jobs never burns attempts.
# Jobs submitted before a reset in logs/run_me/resets.tsv (written by delete_results.sh: "<job name>\t<time>",
# also covering its _run<k> jobs) are ignored, so a deleted config starts with a clean history.
RESETS="logs/run_me/resets.tsv"
history_of() {
    [[ -f "$RESETS" ]] || : > "$RESETS"
    awk -F'\t' -v n="$1" -v self="${RUN_ME_SELF_JOB:-}" -v selfrc="${RUN_ME_SELF_RC:-}" 'FILENAME == ARGV[1] { if (($1 == n || index(n, $1 "_run") == 1) && $2 > cut) cut = $2; next }
        FNR > 1 && $1 == n && $9 >= cut && $3 !~ /^CANCELLED/ {
            rc = ($2 == self && self != "") ? selfrc : $11
            if (rc == "3") inc++; else oth++
            a++; st = $3
            # the calling job is still RUNNING in sacct; the binary killed with SIGKILL (137) inside it was an OOM
            if ($2 == self && self != "" && rc == "137") st = "OUT_OF_MEMORY"; req = $7; lim = $5; if ($6 + 0 > pk) pk = $6 + 0; if ((st == "COMPLETED" || rc == "3") && $6 + 0 > okpk) okpk = $6 + 0
            if (st == "OUT_OF_MEMORY" && $7 + 0 > oomreq) oomreq = $7 + 0 }
        END { printf "%d %s %s %s %s %s %d %d %s\n", a + 0, (st == "" ? "-" : st), (req == "" ? 0 : req), (lim == "" ? 0 : lim), pk + 0, okpk + 0, inc + 0, oth + 0, oomreq + 0 }' "$RESETS" "$TSV"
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
    local log_file="logs/run_me/${ts}${RUN_ME_SELF_JOB:+_job${RUN_ME_SELF_JOB}}.log"
    mkdir -p logs/run_me "$LOGDIR"
    exec > >(tee -a "$log_file") 2>&1
    echo "run_me.sh $(date +%FT%T)  mode: $mode${DRY_RUN:+  (DRY_RUN: nothing is submitted)}"
    command -v git >/dev/null 2>&1 && git log -1 --format='   code: %h %ci %s'

    # 2. exec bits
    chmod u+x ./*.sh ./*.slurm 2>/dev/null || true

    # queued/running LAMa jobs, by name
    # (RUN_ME_SELF_JOB: run from inside a finishing 2D job, see run_lama_one.slurm; that job is still in
    # squeue while it runs this, so it must not count as queued or its own run is never resubmitted)
    local squeue_out
    if ! squeue_out=$(squeue -u "$USER" -h -o "%i %j" 2>/dev/null); then
        echo "ERROR: squeue failed; aborting to avoid duplicate submissions" >&2
        exit 1
    fi
    local queued; queued=$(awk -v self="${RUN_ME_SELF_JOB:-}" '$1 != self && $2 ~ /^LAMa_/ { print $2 }' <<< "$squeue_out" | sort -u)

    # 3. binary
    local dep=""
    if [[ $mode == submit ]]; then
        echo "== binary"
        local why=""
        if [[ -n "${REBUILD:-}" ]]; then why="REBUILD=1"
        elif [[ ! -x bin/lama ]]; then why="no bin/lama"
        elif [[ -n "$(find src crates Cargo.toml Cargo.lock -newer "$(readlink -f bin/lama)" -print -quit 2>/dev/null)" ]]; then why="older than the Rust code"
        elif [[ "$ORTOOLS_START" != 0 && "$(readlink bin/lama)" != *_ortools ]]; then why="built without OR-Tools"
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
    # Self-resubmit jobs use a private, config-filtered TSV so concurrent finishing jobs never
    # race on logs/resource_usage.tsv (and finish in ~1 s instead of scanning thousands of jobs).
    local filter_jns=""
    if [[ -n "${RUN_ME_SELF_JOB:-}" ]]; then
        TSV=$(mktemp "${TMPDIR:-/tmp}/lama_usage.XXXXXX")
        trap 'rm -f "$TSV"' EXIT
        filter_jns=$(while read -r key _; do job_name "$key"; done < <(configs "$@") | paste -sd'|' -)
    fi
    echo "== $TSV"
    refresh_usage "$filter_jns" || exit 1
    echo "   $(($(wc -l < "$TSV") - 1)) LAMa jobs since $(cat logs/run_me/since 2>/dev/null || echo 2026-11-17)${filter_jns:+ (this config only)}"

    # 5. submit
    local n_done=0 n_queued=0 n_sub=0 n_giveup=0
    local status_lines=()
    # per 2D merged config (base key): runs with a result, any run busy (queued / submitted now), runs given up
    declare -A run_have=() run_busy=() run_gaveup=() base_info=()
    while read -r key name dir dim dist prob mem time cpus noise; do
        local jn; jn=$(job_name "$key")
        local res; res=$(result_file "$key" "$name" "$dir" "$dim" "$dist" "$prob" "$noise")
        local rstate; rstate=$(result_state "$key" "$name" "$dir" "$dim" "$dist" "$prob" "$noise")
        local bkey=""
        if [[ "$dir" =~ ^(.+)_run([0-9]+)$ ]]; then
            local base=${BASH_REMATCH[1]} run=${BASH_REMATCH[2]}
            bkey=${key%_run*}
            base_info[$bkey]="$name $base $dim $dist $prob $noise"
            : "${run_have[$bkey]:=}" "${run_busy[$bkey]:=0}" "${run_gaveup[$bkey]:=0}"
            if [[ "$rstate" == done ]]; then
                run_have[$bkey]+=" run$run"
                status_lines+=("RUN DONE $key  $(result_line "$key" "$name" "$dir" "$dim" "$dist" "$prob" "$noise")")
                continue
            fi
            # the run dir reads the input from <grid>/<name>/<name>.json (Rust auto-creates it if missing)
            if [[ -z "${DRY_RUN:-}" && ! -e "$DB_ROOT/$dir/$name/$name.json" ]]; then
                mkdir -p "$DB_ROOT/$dir/$name"
                ln -sf "../../$base/$name/$name.json" "$DB_ROOT/$dir/$name/$name.json"
            fi
        elif [[ "$rstate" == done ]]; then
            n_done=$((n_done + 1))
            status_lines+=("DONE     $key  $(result_line "$key" "$name" "$dir" "$dim" "$dist" "$prob" "$noise")")
            continue
        fi
        if grep -qx "$jn" <<< "$queued"; then
            n_queued=$((n_queued + 1))
            [[ -n "$bkey" ]] && run_busy[$bkey]=1
            status_lines+=("QUEUED   $key  $(awk -F'\t' -v n="$jn" '$1 == n { p = $3 " " $10 " (peak " $6 "/" $7 " GB, " $4 "/" $5 " h)" } END { print p }' "$TSV")")
            continue
        fi
        [[ $mode == status ]] && { status_lines+=("TODO     $key  $(history_of "$jn" | awk '{ print ($1 ? $1 " attempt(s), last " $2 : "never run") }')"); continue; }

        # size from this config's history
        local attempts last req lim peak okpeak n_inc n_oth oomreq
        read -r attempts last req lim peak okpeak n_inc n_oth oomreq <<< "$(history_of "$jn")"
        # 2D: exit-3 (inconsistent) jobs have their own cap; high-dim: every attempt counts toward MAX_ATTEMPTS
        [[ "$dim" != 2 ]] && { n_oth=$attempts; n_inc=0; }
        # AUTO_RESET (default on): a MANUAL run_me.sh gives a 2D run that gave up on the exit-3 cap (no
        # consistent DB, no result) a fresh MAX_INCONSISTENT_ATTEMPTS, all at TIME_2D_RETRY_H (the 30 min
        # first try already failed). The reset line goes to resets.tsv only once the job is submitted. Never
        # from a self-resubmitting job (RUN_ME_SELF_JOB), or a run that never converges would loop forever;
        # never for the MAX_ATTEMPTS cap (OOM / TIMEOUT / crash: resetting would lose the memory history).
        local reset_cap=0
        if [[ "$dim" == 2 && -z "${RUN_ME_SELF_JOB:-}" && "${AUTO_RESET:-1}" != 0 ]] \
            && (( n_inc >= MAX_INCONSISTENT_ATTEMPTS && n_oth < MAX_ATTEMPTS )) \
            && awk -v p="$prob" 'BEGIN { exit !(p + 0 < 1) }'; then
            reset_cap=1; n_inc=0; n_oth=0; attempts=0
        fi
        if (( n_oth >= MAX_ATTEMPTS || n_inc >= MAX_INCONSISTENT_ATTEMPTS )); then
            n_giveup=$((n_giveup + 1))
            [[ -n "$bkey" ]] && run_gaveup[$bkey]=$(( run_gaveup[$bkey] + 1 ))
            status_lines+=("GAVE UP  $key  $attempts attempts ($n_inc no consistent DB, $n_oth other), last $last: see $LOGDIR/${jn}_*.err (MAX_ATTEMPTS=$MAX_ATTEMPTS, MAX_INCONSISTENT_ATTEMPTS=$MAX_INCONSISTENT_ATTEMPTS)")
            continue
        fi
        local is_perfect=0
        awk -v p="$prob" 'BEGIN { exit !(p + 0 >= 1) }' && is_perfect=1
        # 2D sampled retry schedule: 1st attempt uses TIME_2D_FIRST_H (0.5 h = 30 min); after an
        # inconsistent exit (rc=3), retries step up to TIME_2D_RETRY_H (4 h), up to MAX_INCONSISTENT_ATTEMPTS (3)
        if [[ "$dim" == 2 && -z "${TIME_2D_H:-}" ]] && (( !is_perfect && (n_inc > 0 || reset_cap) )); then
            time="$TIME_2D_RETRY_H"
        fi
        # OOM doubles memory; TIMEOUT doubles the previous limit (never below the scheduled time)
        case "$last" in
            OUT_OF_MEMORY) mem=$(awk -v r="$req" -v p="$peak" -v m="$mem" 'BEGIN { x = 2 * r; if (1.5 * p > x) x = 1.5 * p; if (m > x) x = m; printf "%d", x + 0.5 }') ;;
            TIMEOUT)       time=$(awk -v l="$lim" -v t="$time" 'BEGIN { x = 2 * l; if (t > x) x = t; printf "%g", x }') ;;
        esac
        # a config that completed before (e.g. an older code version), or ran to the end without a consistent
        # DB (exit 3, FAILED): its real peak + 50%, never below the default request
        if [[ "$last" != OUT_OF_MEMORY ]] && awk -v p="$okpeak" 'BEGIN { exit !(p > 0) }'; then
            mem=$(awk -v p="$okpeak" -v m="$mem" 'BEGIN { x = 1.5 * p; if (x < m) x = m; printf "%d", x + 0.5 }')
        fi
        # never below 1.5x a request that already ran out of memory
        mem=$(awk -v m="$mem" -v o="$oomreq" 'BEGIN { x = 1.5 * o; if (m > x) x = m; printf "%d", x + 0.5 }')
        time=$(awk -v t="$time" -v mx="$MAX_TIME_H" 'BEGIN { if (t + 0 > mx + 0) t = mx; printf "%g", t + 0 }')
        local part=normal
        (( mem > NORMAL_MAX_GB )) && part=bigmem
        (( mem > BIGMEM_MAX_GB )) && mem=$BIGMEM_MAX_GB
        local lns_h sym_s=600
        if awk -v t="$time" 'BEGIN { exit !(t + 0 <= 1.0) }'; then
            # short job (e.g. 0.5 h = 30 min): 21 min LNS + 3 min symmetry pick + 6 min setup/save margin
            sym_s=180
            lns_h=$(awk -v t="$time" 'BEGIN { x = t * 0.70; if (x < 0.15) x = 0.15; printf "%.2f", x }')
        else
            lns_h=$(awk -v t="$time" -v f="$SETUP_MARGIN_FRAC" 'BEGIN { x = t * (1 - f) - 0.25; if (x < 0.25) x = 0.25; printf "%.2f", x }')
        fi
        local outs=$OUTPUTS
        [[ -n "$bkey" ]] && outs=$(( (OUTPUTS + RUNS - 1) / RUNS ))
        local pad
        pad=$(grid_padding "$dir")
        local args
        if (( is_perfect )); then
            # perfect setting (noiseless or noisy): all queries, exact frequencies, no LNS
            args="--dir-path $DB_ROOT/$dir --name $name --t 2 --dim $dim --dist $dist --padding $pad --query-percent 1.0 --lazy-pairs"
            [[ "$noise" != 0 ]] && args+=" --dist-noise $noise"
            (( MAX_SOLUTIONS > 0 )) && args+=" --max-solutions $MAX_SOLUTIONS"
            lns_h="perfect enumeration$( (( MAX_SOLUTIONS > 0 )) && echo ", max $MAX_SOLUTIONS DBs" )"
        else
            args="--dir-path $DB_ROOT/$dir --name $name --t 2 --dim $dim --dist $dist --padding $pad --query-percent $prob --lns-hours $lns_h --lns-outputs $outs --symmetry-secs $sym_s"
            # 2D: never write an inconsistent output (rerun the pipeline / exit 3 instead); high-dim still writes
            [[ "$dim" == 2 ]] && args+=" --require-consistent"
            # --start-secs: t = 1 start budget (60 s objective solve, then all-different-only with the rest, >= 60 s)
            [[ -n "${START_SECS:-}" ]] && args+=" --start-secs $START_SECS"
            # OR-Tools CP-SAT sparse-backbone + chunked presolve + 2-step opt-then-enumerate (falls back to Pumpkin)
            if [[ "$ORTOOLS_START" != 0 ]]; then
                args+=" --ortools-start"
                (( dim >= 4 )) && args+=" --ortools-secs 3600"
            fi
            # sampled noise: same pair LNS, queries drawn from the noisy distribution, attacker unaware
            [[ "$noise" != 0 ]] && args+=" --dist-noise $noise"
        fi

        # keep results of the old (pre pair-LNS) code next to the new ones
        # (not for an inconsistent result: that one is deleted after the submit below, no copy kept)
        local old; old=$(dirname "$res")/archive_pre_lns
        if [[ -f "$res" && -z "${DRY_RUN:-}" && "$rstate" != inconsistent ]]; then
            mkdir -p "$old"
            cp -n "$res" "$old/" 2>/dev/null
            cp -n "$(recon_file "$key" "$name" "$dir" "$dim" "$dist" "$prob" "$noise")" "$old/" 2>/dev/null
        fi

        local desc="${mem}G ${cpus}cpu ${time}h $part ($( (( is_perfect )) && echo "$lns_h" || echo "LNS ${lns_h}h, sym ${sym_s}s" ))$([[ $attempts -gt 0 ]] && echo ", attempt $((attempts + 1)) after $last")$([[ $rstate == inconsistent ]] && echo ", OVERWRITES an inconsistent result")$( (( reset_cap )) && echo ", attempt cap RESET (had given up after $MAX_INCONSISTENT_ATTEMPTS no-consistent-DB attempts)")"
        if [[ -n "${DRY_RUN:-}" ]]; then
            status_lines+=("WOULD    $key  $desc")
            [[ -n "$bkey" ]] && run_busy[$bkey]=1
            continue
        fi
        # 2D runs (--require-consistent) resubmit themselves: when the job ends, run_lama_one.slurm runs
        # this script for just this config, which resubmits the run (exit 3 = no consistent DB, or any other
        # failure; MAX_ATTEMPTS still caps it) or merges once every run is done. SELF_RESUBMIT=0: off
        local resub=""
        [[ "$dim" == 2 && "${SELF_RESUBMIT:-1}" != 0 ]] && resub=",LAMA_RESUBMIT=$name:$dist:$prob:$noise"
        local jid reset_ts; reset_ts=$(date +%FT%T)
        jid=$(sbatch --parsable $dep --job-name="$jn" --partition="$part" --cpus-per-task="$cpus" --mem="${mem}G" \
            --time="$(fmt_slurm_time "$time")" \
            --output="$LOGDIR/%x_%j.out" --error="$LOGDIR/%x_%j.err" \
            --export=ALL,LAMA_ARGS="$args"$resub run_lama_one.slurm) || { status_lines+=("SUBMIT FAILED  $key"); continue; }
        n_sub=$((n_sub + 1))
        [[ -n "$bkey" ]] && run_busy[$bkey]=1
        # attempt-cap reset: forget the jobs submitted before this one (same format as delete_results.sh)
        (( reset_cap )) && printf '%s\t%s\n' "$jn" "$reset_ts" >> "$RESETS"
        # inconsistent result: delete it now (only once the job is submitted), so the new run overwrites it
        # instead of the Rust keep-better comparing against it or archiving one of the two
        if [[ "$rstate" == inconsistent ]]; then
            rm -f "$res" "$(recon_file "$key" "$name" "$dir" "$dim" "$dist" "$prob" "$noise")"
        fi
        status_lines+=("SUBMIT   $key  job $jid: $desc")
    done < <(configs "$@")

    # 6. merge every 2D config with no run queued and every run done or given up (at least one done)
    if (( ${#base_info[@]} > 0 )); then
        [[ $mode == submit && -z "${DRY_RUN:-}" ]] && { echo; echo "== merging runs ($RUNS per config)"; }
        local b bname bbase bdim bdist bprob bnoise have
        for b in "${!base_info[@]}"; do
            read -r bname bbase bdim bdist bprob bnoise <<< "${base_info[$b]}"
            have=$(wc -w <<< "${run_have[$b]}")
            if (( run_busy[$b] || have == 0 || have + run_gaveup[$b] < RUNS )); then
                status_lines+=("PENDING  $b  merge waits: $have/$RUNS runs done, ${run_gaveup[$b]} gave up$( (( run_busy[$b] )) && echo ", runs queued/running")")
                continue
            fi
            local mres; mres=$(result_file "$b" "$bname" "$bbase" "$bdim" "$bdist" "$bprob" "$bnoise")
            if [[ $mode == submit && -z "${DRY_RUN:-}" ]]; then
                local mnoise=()
                awk -v z="${bnoise:-0}" 'BEGIN { exit !(z + 0 > 0) }' && mnoise=(--noise "$bnoise")
                echo "   $(python3 merge_runs.py --root "$DB_ROOT" --grid "$bbase" --name "$bname" --dist "$bdist" --prob "$(rust_float "$bprob")" "${mnoise[@]}" --runs "$RUNS" --outputs "$OUTPUTS" 2>&1 | tail -1)"
            fi
            local want; want=$(tr ' ' '\n' <<< "${run_have[$b]}" | sed '/^$/d' | sort | paste -sd' ')
            if [[ -f "$mres" && "$(merged_runs "$mres")" == "$want" ]]; then
                n_done=$((n_done + 1))
                status_lines+=("DONE     $b  $(result_line "$b" "$bname" "$bbase" "$bdim" "$bdist" "$bprob" "$bnoise") (merged: $want)")
            else
                status_lines+=("TO MERGE $b  $have run(s): $want (run bash run_me.sh)")
            fi
        done
    fi

    # 7. summary
    echo
    echo "== status ($n_done done, $n_queued queued/running, $n_sub submitted now, $n_giveup gave up)"
    printf '%s\n' "${status_lines[@]}" | sort
    echo
    echo "Per job (actual peak memory vs requested, how far it got): column -t -s\$'\\t' logs/resource_usage.tsv | less -S"
    echo "Saved to $log_file. Later: bash run_me.sh status"
}

# main is called on the last line, so bash has read the whole file before git pull can change it
main "$@"
