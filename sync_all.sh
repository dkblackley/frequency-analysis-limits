#!/usr/bin/env bash
# Pull LAMa (limits/), Even Less and Remin/Remin+ results from hopper into databases/,
# and auto-sync REMIN-edit/results/ from hopper into ../REMIN-edit/results/ AND
# databases/<grid>/<db>/{remin,even_less}/ (for 50x50_pad* and 50x50).
#
# Grids synced from frequency-analysis-limits/databases/:
#   50x50_pad10 (merged), 50x50_pad10_run*, 50x50 (merged), 50x50_run*, 16x16x14 (nh), 6x6 ... 6x6x6x6x6x6.
# Skips archive_* folders (archive_other_runs, archive_short_runs, archive_pre_lns).
# Noise runs (*_noise<tv>*): results AND reconstruction JSON (plot_histograms.py reads the latter).
# Files over MAX_SIZE (default 5G) are skipped: shopparis_gaussian_p1_noise0.03_reconstruction.json is
# 89 GB (all other synced files are < 2 GB). MAX_SIZE=0 bash sync_all.sh syncs everything.
# *_run*: only results_*.json. Nothing in plotting/ reads the per-run reconstructions; the merge that
# combines them (merge_runs.py) runs on hopper and writes the base grid dir, which is synced in full.
# Never deletes local files. Extra args go to rsync, e.g. `bash sync_all.sh --dry-run`.
# --update: a local file whose mtime is newer than hopper's copy is never overwritten (so local edits
# survive), but a file re-written on hopper after your local edit still replaces it.
# Set SYNC_REMIN=0 to skip syncing ../REMIN-edit/results/.
set -euo pipefail
cd "$(dirname "$0")"

MAX_SIZE="${MAX_SIZE:-5G}"
size_opt=(); [[ "$MAX_SIZE" != 0 ]] && size_opt=(--max-size="$MAX_SIZE")

is_dry=0
for arg in "$@"; do
  case "$arg" in
    --dry-run|-n) is_dry=1 ;;
  esac
done

echo "== Syncing LAMa databases from hopper..."
rsync -avz --update --prune-empty-dirs "${size_opt[@]}" "$@" \
  --include='/50x50_pad*/' --include='/50x50_pad*_run*/' \
  --include='/50x50/' --include='/50x50_run*/' \
  --include='/16x16x14/' --include='/6x6*/' \
  --exclude='/*' \
  --exclude='*archive*/' \
  --exclude='/50x50_pad*_run*/*/limits/*_reconstruction.json' \
  --exclude='/50x50_run*/*/limits/*_reconstruction.json' \
  --include='*/' \
  --include='*/limits/**' \
  --include='*/even_less/**' --include='*/remin/**' --include='*/reminp/**' \
  --exclude='*' \
  hopper:/scratch/dblackle/frequency-analysis-limits/databases/ databases/

if [[ "${SYNC_REMIN:-1}" != 0 ]]; then
  REMIN_REMOTE="${REMIN_REMOTE:-hopper:/scratch/dblackle/REMIN-edit/results/}"
  REMIN_LOCAL="${REMIN_LOCAL:-../REMIN-edit/results}"
  echo
  echo "== Checking/syncing REMIN-edit results from $REMIN_REMOTE -> $REMIN_LOCAL/..."
  mkdir -p "$REMIN_LOCAL"
  if rsync -avz --update "${size_opt[@]}" "$@" \
      --include='*.json' --exclude='*' \
      "$REMIN_REMOTE" "$REMIN_LOCAL/"; then
    copied=0
    for f in "$REMIN_LOCAL"/*.json; do
      [[ -f "$f" ]] || continue
      base=$(basename "$f")
      if [[ "$base" =~ ^(busstop|shopparis|cali|drink|highway|spitz|nh)_prob[0-9.]+_(uniform|gaussian|beta)_(50x50_pad[0-9]+|50x50|16x16)(_results)?_(classic|even_less)\.json$ ]]; then
        db="${BASH_REMATCH[1]}"
        grid="${BASH_REMATCH[3]}"
        tag="${BASH_REMATCH[5]}"
        method="remin"
        [[ "$tag" == "even_less" ]] && method="even_less"
        dest_dir="databases/${grid}/${db}/${method}"
        dest="${dest_dir}/${base}"
        # REMIN-edit names the 3D nh runs 16x16; here (and in plotting/) that grid is 16x16x14
        if [[ "$grid" == 16x16 ]]; then
          [[ "$db" == nh ]] || continue
          dest_dir="databases/16x16x14/nh/${method}"
          dest="${dest_dir}/${base/_16x16_/_16x16x14_}"
        fi
        if [[ ! -f "$dest" || "$f" -nt "$dest" ]]; then
          if (( is_dry )); then
            echo "would copy $f -> $dest"
          else
            mkdir -p "$dest_dir"
            cp -p "$f" "$dest"
          fi
          copied=$((copied + 1))
        fi
      fi
    done
    echo "== Placed $copied new/updated REMIN-edit result file(s) into databases/<grid>/<db>/{remin,even_less}/"
  else
    echo "WARNING: could not sync REMIN-edit results from $REMIN_REMOTE (skipping)" >&2
  fi
fi

