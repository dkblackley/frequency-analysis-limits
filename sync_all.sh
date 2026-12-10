#!/usr/bin/env bash
# Pull LAMa (limits/), Even Less and Remin/Remin+ results from hopper into databases/.
# Only grids: 50x50 (merged), 50x50_run*, 16x16x14 (nh), 6x6 ... 6x6x6x6x6x6.
# Skips archive_* folders (archive_other_runs, archive_short_runs, archive_pre_lns).
# Noise runs (*_noise<tv>*): results AND reconstruction JSON (plot_histograms.py reads the latter).
# Files over MAX_SIZE (default 5G) are skipped: shopparis_gaussian_p1_noise0.03_reconstruction.json is
# 89 GB (all other synced files are < 2 GB). MAX_SIZE=0 bash sync_all.sh syncs everything.
# 50x50_run*: only results_*.json. Nothing in plotting/ reads the per-run reconstructions; the merge that
# combines them (merge_runs.py) runs on hopper and writes 50x50/, which is synced in full.
# Never deletes local files. Extra args go to rsync, e.g. `bash sync_all.sh --dry-run`.
# --update: a local file whose mtime is newer than hopper's copy is never overwritten (so local edits
# survive), but a file re-written on hopper after your local edit still replaces it.
set -euo pipefail
cd "$(dirname "$0")"

MAX_SIZE="${MAX_SIZE:-5G}"
size_opt=(); [[ "$MAX_SIZE" != 0 ]] && size_opt=(--max-size="$MAX_SIZE")

rsync -av --update --prune-empty-dirs "${size_opt[@]}" "$@" \
  --include='/50x50/' --include='/50x50_run*/' --include='/16x16x14/' --include='/6x6*/' \
  --exclude='/*' \
  --exclude='*archive*/' \
  --exclude='/50x50_run*/*/limits/*_reconstruction.json' \
  --include='*/' \
  --include='*/limits/**' \
  --include='*/even_less/**' --include='*/remin/**' --include='*/reminp/**' \
  --exclude='*' \
  hopper:/scratch/dblackle/frequency-analysis-limits/databases/ databases/
