#!/bin/bash
# delete_results.sh: permanently delete LAMa sampled results (databases/<grid>*/<name>/limits/ only) so
# run_me.sh runs those configs again from scratch. Even Less / Remin / Remin+ outputs are never touched.
#
#   bash delete_results.sh -n busstop -d gaussian -p 20%
#   bash delete_results.sh -n "busstop cali" -d uniform,beta -p "1% 2%"
#   bash delete_results.sh -n busstop -n cali -d uniform -d beta -p 0.01 -p 0.02 -y
#   bash delete_results.sh -n all -d all -p all     # EVERY 2D sampled LAMa result (6 datasets, all p < 1)
#
#   -n NAME   dataset(s): drink spitz busstop cali highway shopparis ... (repeat, or space/comma list);
#             all = those six
#   -d DIST   distribution(s): uniform gaussian beta flat; all = uniform gaussian beta
#   -p PROB   query fraction(s): 0.2 or 20% (same thing). A plain 1 means p1 (the perfect, noiseless run).
#             all = every sampled fraction found (p < 1, any value, e.g. also 0.03); never p1, never noise
#   -g GRID   grid (default 50x50, run_me.sh's GRID_2D)
#   -y        no confirmation prompt
#   -N        dry run: only list what would be deleted
#
# For every name x dist x prob it deletes results_<name>_<dist>_p<q>.json and
# <name>_<dist>_p<q>_reconstruction.json from:
#   databases/<grid>/<name>/limits/          the merged (or single-run) result the plots read
#   databases/<grid>_run*/<name>/limits/     every run (run_me.sh's RUNS = 4 runs per 2D config, and any
#                                            leftover run0..3 from before Dec 3)
#   and every archive_* folder under those limits/ dirs.
# Noise results (..._p<q>_noise<tv>) are NOT matched. Nothing is copied anywhere: the files are gone.
#
# It also writes a reset line to logs/run_me/resets.tsv, so run_me.sh forgets the slurm history of these
# configs (attempt count for MAX_ATTEMPTS, OOM/TIMEOUT sizing, old peak memory) and starts them fresh.

set -uo pipefail
cd "$(dirname "$(readlink -f "$0")")" || exit 1

usage() {
    cat <<'EOF'
Usage: bash delete_results.sh -n NAME -d DIST -p PROB [-g GRID] [-N] [-y] [--help]

Permanently deletes LAMa sampled results (results_*.json, *_reconstruction.json, and any
archive_* copies under databases/<grid>*/<name>/limits/) and resets run_me.sh's Slurm
attempt history in logs/run_me/resets.tsv.
Never touches baselines (even_less / remin / reminp) or noise runs (*_noise*).

Options:
  -n NAME   Dataset(s): drink, spitz, busstop, cali, highway, shopparis (or "all" for all 6)
  -d DIST   Distribution(s): uniform, gaussian, beta, flat (or "all" for uniform,gaussian,beta)
  -p PROB   Query percent/fraction: e.g. 5% or 0.05 (1 = perfect p1; "all" = all sampled p < 1)
  -g GRID   Grid directory (default: 50x50)
  -N        Dry run (list matching files without deleting anything)
  -y        Skip confirmation prompt
  -h, --help  Show this help message

  Note: -n, -d, and -p accept comma/space-separated lists or repeated flags.

Examples:
  # Preview (dry run) deleting all gaussian & beta sampled results across all 6 datasets:
  bash delete_results.sh -n all -d gaussian,beta -p all -N

  # Actually delete all gaussian & beta sampled results (all datasets, all p < 1):
  bash delete_results.sh -n all -d gaussian,beta -p all

  # Delete all spitz uniform sampled results:
  bash delete_results.sh -n spitz -d uniform -p all

  # Delete only 5% shopparis gaussian and beta results:
  bash delete_results.sh -n shopparis -d gaussian,beta -p 5%

  # Delete 1% and 2% for busstop and cali on a different grid, without prompting:
  bash delete_results.sh -n busstop,cali -d beta,gaussian -p 1%,2% -g 50x50 -y
EOF
}

for arg in "$@"; do
    if [[ "$arg" == "--help" ]]; then
        usage
        exit 0
    fi
done

GRID=50x50; YES=""; DRY=""
NAMES=(); DISTS=(); PROBS=()
split() { tr ',' ' ' <<< "$1"; }
while getopts "n:d:p:g:yNh" opt; do
    case $opt in
        n) for x in $(split "$OPTARG"); do NAMES+=("$x"); done ;;
        d) for x in $(split "$OPTARG"); do DISTS+=("$x"); done ;;
        p) for x in $(split "$OPTARG"); do PROBS+=("$x"); done ;;
        g) GRID=$OPTARG ;;
        y) YES=1 ;;
        N) DRY=1 ;;
        h) usage; exit 0 ;;
        *) usage; exit 1 ;;
    esac
done
if [[ ${#NAMES[@]} -eq 0 || ${#DISTS[@]} -eq 0 || ${#PROBS[@]} -eq 0 ]]; then
    echo "Error: need at least one -n NAME, -d DIST and -p PROB" >&2
    echo >&2
    usage >&2
    exit 1
fi
[[ " ${NAMES[*]} " == *" all "* ]] && NAMES=(drink spitz busstop cali highway shopparis)
[[ " ${DISTS[*]} " == *" all "* ]] && DISTS=(uniform gaussian beta)
ALLP=""; [[ " ${PROBS[*]} " == *" all "* ]] && ALLP=1
for d in "${DISTS[@]}"; do
    [[ $d =~ ^(uniform|gaussian|beta|flat)$ ]] || { echo "unknown distribution: $d"; exit 1; }
done

# 20% -> 0.2, 0.20 -> 0.2, 1 -> 1 (Rust f64 Display, as in the file names)
prob_tag() {
    awk -v x="$1" 'BEGIN { pct = sub(/%$/, "", x); if (x !~ /^[0-9]*\.?[0-9]+$/) exit 1
        v = x + 0; if (pct) v /= 100; printf "%g", v }'
}

files=(); jobs=()
for n in "${NAMES[@]}"; do
    [[ -d databases/$GRID/$n ]] || echo "warning: databases/$GRID/$n does not exist"
    for d in "${DISTS[@]}"; do
        if [[ -n $ALLP ]]; then
            # every p0.<digits> (sampled, p < 1), no noise; reset the default sweep + whatever is found
            for q in 0.01 0.02 0.03 0.05 0.1 0.2 0.3; do jobs+=("LAMa_${n}_${d}_p${q}_${GRID}"); done
            for lim in databases/"$GRID"/"$n"/limits databases/"$GRID"_run*/"$n"/limits; do
                [[ -d $lim ]] || continue
                while IFS= read -r -d '' f; do
                    files+=("$f")
                    q=$(basename "$f" | sed -E "s/^(results_)?${n}_${d}_p(0\.[0-9]+)(_reconstruction)?\.json$/\2/")
                    jobs+=("LAMa_${n}_${d}_p${q}_${GRID}")
                done < <(find "$lim" -regextype posix-extended \
                    -regex ".*/(results_)?${n}_${d}_p0\.[0-9]+(_reconstruction)?\.json" -print0)
            done
            continue
        fi
        for p in "${PROBS[@]}"; do
            q=$(prob_tag "$p") || { echo "bad prob: $p"; exit 1; }
            tag="${n}_${d}_p${q}"
            jobs+=("LAMa_${tag}_${GRID}")
            for lim in databases/"$GRID"/"$n"/limits databases/"$GRID"_run*/"$n"/limits; do
                [[ -d $lim ]] || continue
                while IFS= read -r -d '' f; do files+=("$f"); done < <(find "$lim" \
                    \( -name "results_${tag}.json" -o -name "${tag}_reconstruction.json" \) -print0)
            done
        done
    done
done

if [[ ${#files[@]} -eq 0 ]]; then
    echo "No matching LAMa results under databases/$GRID*/."
else
    printf '%s\n' "${files[@]}" | sort
    echo "${#files[@]} files"
fi

# a queued/running job would write its result back after the delete
running=$(squeue -u "$USER" -h -o "%i %j" 2>/dev/null | while read -r id jn; do
    for j in "${jobs[@]}"; do [[ $jn == "$j" || $jn == "${j}_run"* ]] && echo "$id $jn"; done
done)
if [[ -n "$running" ]]; then
    echo
    echo "WARNING: these jobs are queued/running and will write results again when they finish:"
    echo "$running"
    echo "cancel them first: scancel $(awk '{ printf "%s ", $1 }' <<< "$running")"
fi

[[ -n "$DRY" ]] && { echo "(dry run: nothing deleted)"; exit 0; }
if [[ -z "$YES" ]]; then
    read -r -p "Delete these permanently and reset their run_me.sh history? [y/N] " a
    [[ $a == [yY]* ]] || { echo "nothing deleted"; exit 0; }
fi

[[ ${#files[@]} -gt 0 ]] && rm -f -- "${files[@]}"
mkdir -p logs/run_me
now=$(date +%FT%T)
mapfile -t jobs < <(printf '%s\n' "${jobs[@]}" | sort -u)
for j in "${jobs[@]}"; do printf '%s\t%s\n' "$j" "$now" >> logs/run_me/resets.tsv; done
echo "deleted ${#files[@]} files; run_me.sh history reset for ${#jobs[@]} config(s)"
