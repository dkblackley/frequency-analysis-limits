#!/bin/bash
# delete_results.sh: permanently delete LAMa sampled results (databases/<grid>*/<name>/limits/ only) so
# run_me.sh runs those configs again from scratch. Even Less / Remin / Remin+ outputs are never touched.
#
#   bash delete_results.sh -n busstop -d gaussian -p 20%
#   bash delete_results.sh -n "busstop cali" -d uniform,beta -p "1% 2%"
#   bash delete_results.sh -n busstop -n cali -d uniform -d beta -p 0.01 -p 0.02 -y
#
#   -n NAME   dataset(s): drink spitz busstop cali highway shopparis ... (repeat, or space/comma list)
#   -d DIST   distribution(s): uniform gaussian beta
#   -p PROB   query fraction(s): 0.2 or 20% (same thing). A plain 1 means p1 (the perfect, noiseless run).
#   -g GRID   grid (default 50x50)
#   -y        no confirmation prompt
#   -N        dry run: only list what would be deleted
#
# For every name x dist x prob it deletes results_<name>_<dist>_p<q>.json and
# <name>_<dist>_p<q>_reconstruction.json from:
#   databases/<grid>/<name>/limits/          the merged (or single-run) result the plots read
#   databases/<grid>_run*/<name>/limits/     every run, including run0 (merge_runs.py's "best earlier
#                                            single run", which would otherwise come back into the merge)
#   and every archive_* folder under those limits/ dirs (merge_runs.py also pulls run0 from archives).
# Noise results (..._p<q>_noise<tv>) are NOT matched. Nothing is copied anywhere: the files are gone.
#
# It also writes a reset line to logs/run_me/resets.tsv, so run_me.sh forgets the slurm history of these
# configs (attempt count for MAX_ATTEMPTS, OOM/TIMEOUT sizing, old peak memory) and starts them fresh.

set -uo pipefail
cd "$(dirname "$(readlink -f "$0")")" || exit 1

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
        *) sed -n '2,25p' "$0"; exit 1 ;;
    esac
done
if [[ ${#NAMES[@]} -eq 0 || ${#DISTS[@]} -eq 0 || ${#PROBS[@]} -eq 0 ]]; then
    echo "need at least one -n NAME, -d DIST and -p PROB"; sed -n '2,25p' "$0"; exit 1
fi
for d in "${DISTS[@]}"; do
    [[ $d =~ ^(uniform|gaussian|beta)$ ]] || { echo "unknown distribution: $d"; exit 1; }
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
for j in "${jobs[@]}"; do printf '%s\t%s\n' "$j" "$now" >> logs/run_me/resets.tsv; done
echo "deleted ${#files[@]} files; run_me.sh history reset for ${#jobs[@]} config(s)"
