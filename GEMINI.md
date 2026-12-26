# GEMINI.md

## What this is

LAMa ("Leakage Abuse via MAtching") reconstructs a discrete 2D/3D/nD grid database from range-query
access-pattern leakage: how often records are returned together by axis-aligned range queries. The
core attack is in Rust using the Pumpkin CP solver (`pumpkin-solver 0.4.0`, `mimalloc` allocator).
Baselines (`even_less`, `remin`, `reminp`) are run externally with only their outputs stored here;
Falzon et al. is constructed analytically in Python.

## How LAMa works (Rust pipeline)

1. **Grid & IDs (`src/dataloader/`)**: Points are shifted to 0-based integer grid bounds `[0..high]`
   and flattened (`flatten_nd`/`unflatten_nd`). Internally, a record's "encrypted ID" is its flattened
   true grid index (`enc == true_flat_val`), so an `enc_tuple` directly determines its true minimum
   bounding query (`get_mbq`).
2. **Query distribution & noise (`src/LAMA/query.rs`, `selector.rs`)**: `Selector::get_dom_pairs`
   enumerates all valid hyperrectangles `DomPair = (lo, hi)`. `QueryDistribution` assigns weights for
   `uniform`, `gaussian` (Normal PDF over pair index), `beta` (Beta(2,1) PDF over pair index), or
   `flat` (iteratively equalizes enclosing probs by L1 distance). With `--dist-noise > 0`, `add_noise`
   mixes `p' = (1 - λ)p + λq` (seeded `1337` in sorted-pair order) at exact TV distance `dist_noise`;
   the attacker keeps the noiseless distribution (`attacker_dist`) over the same pair list. Enclosing
   cumulative probabilities are computed in `O(|Q| * dims)` via nD prefix sums (`enclosing_sums` /
   `precompute_cumulative_results`).
   - `get_dom_pairs` generates pairs in deterministic canonical lexicographic `(lo, hi)` order via
     `into_par_iter().flat_map(...)` (matching REMIN's query ordering).
3. **Observation & tolerance ε (`src/LAMA/mod.rs`, `selector.rs`)**:
   - **Perfect (`--query-percent 1.0`)**: exact cumulative probabilities; `ε = max_dist_err` when
     noisy (attacker knows the bound), else `1e-6`.
   - **Sampled (`--query-percent < 1.0`)**: samples `ceil(p * |Q|)` queries with replacement, computes
     empirical enclosing frequencies via `enclosing_sums` on the query histogram, and sets `ε` to the
     closed-form Corollary 2 VC bound (`δ = 0.1`, `vc = floor(log2(m)) + 1`,
     `ε = sqrt((0.5 / m) * (vc + ln(1 / δ)))`). Distribution noise is *unknown* here (not added to `ε`).
4. **t = 1 (`Translator::process_t1`)**: For each record, finds all grid values within `ε`, scored by
   `round(err^2 * 10_000_000)` (`CpModel::COST_SCALE`). Never truncated.
5. **t ≥ 2 solving**:
   - **Perfect (`translator.rs`, `mini_solver.rs`, `solver.rs`, `lazy_pairs.rs`)**: Builds allowed
     t-tuple tables (pruning rows absent from prior round's `last_solutions`) and enumerates all
     `AllDifferent` solutions in Pumpkin by parallelizing over variable 0's domain. `--lazy-pairs`
     (t = 2) stores pair validity as a shared `Arc<PairBits>` bitset + `LazyPairTable` forward-checking
     propagator instead of materializing tables, and skips the redundant final `Solver` pass at
     `--t 2` (`Translator::final_databases`), producing the exact same solution set with far less RAM.
   - **Sampled (`lazy_lns.rs::PairLns`, always t = 2)**: Never materializes t = 2 tables (`O(n * |C|)`
     memory; scores pairs on demand via `validate_candidate`).
     1. *Shared t = 1 start*: Pumpkin all-different + min t = 1 error (up to 60 s), falling back to a
        memory-sized portfolio of seeded all-different-only Pumpkin solves (`feasible_start`, sized
        from cgroup / `SLURM_MEM_PER_NODE` with a 92% RSS watchdog). On failure, returns
        `AttackOutcome::RestartNeeded` and `main.rs` reruns up to `--max-pipeline-attempts` with a
        new query sample.
     2. *Phase 1 LNS*: Parallel restarts free a violated pair + random records (`neighbourhood_size = 4`)
        and re-solve in Pumpkin (capping both-freed pair rows at `--lns-max-rows`; outside-ε tuples cost
        `OUTSIDE_EPSILON = 1_000_000_000_000`). Stalled inconsistent restarts are abandoned (`--lns-stall-steps`,
        4x if `<= --lns-near-pairs`).
     3. *Phase 2 walk*: Consistent restarts random-walk consistent neighbours (`sample_neighbour`) until
        `--lns-outputs` distinct DBs or `--lns-hours` deadline.
     4. *Symmetry pick* (default on; `--no-symmetry-pick` disables; budget `--symmetry-secs`): snaps
        global translations (`snap_translation`) and polishes the best output and all `<= 48` grid
        symmetries in parallel under LAMa's own objective (leakage-only, no truth), keeps outputs in
        the winning orientation, and tops up via Phase 2.
     5. *Ranking & exit (`mod.rs::sampled_rank`)*: Keeps the better of old vs new result by
        attacker-only rank `(has_lns, consistent, #consistent_dbs, -pairs_outside, -total_error)`,
        archiving the other under `limits/archive_other_runs/<ts>/`. With `--require-consistent`,
        writes nothing and exits with code `3` if no consistent DB is found.

## Where things live

### Rust (`src/`, `tests/`)
- `src/main.rs`: CLI (`clap`), pipeline retry loop, exit code `3` on `--require-consistent` failure,
  optional `--post` GeoJSON/Procrustes export.
- `src/lib.rs`: Core type aliases (`Coord`/`Value = i64`, `Record`, `DomPair`, `Probability`).
- `src/LAMA/mod.rs`: `lama_attack` orchestration, `SampledSearch`, `enclosing_sums`,
  `grid_value_symmetries`, `sampled_rank`, JSON serialization.
- `src/LAMA/query.rs`: `QueryDistribution` (`uniform`, `gaussian`, `beta`, `flat`, `add_noise`,
  prefix-sum cumulative probs).
- `src/LAMA/selector.rs`: `Selector` (`get_dom_pairs`, query sampling, closed-form VC bound + older
  HiGHS LP SUKP/antichain bounds).
- `src/LAMA/translator.rs`: `Translator` (`process_t1`, recursive `process_t_greater_than_1`,
  `process_pairs_lazy`, `final_databases`).
- `src/LAMA/lazy_pairs.rs`: `PairBits` + `LazyPairTable` Pumpkin propagator for low-RAM perfect t = 2.
- `src/LAMA/lazy_lns.rs`: `PairLns`, `LnsConfig`, `LnsSummary`, memory-aware `feasible_start`,
  Phase 1/2 LNS, `pick_symmetry`.
- `src/LAMA/mini_solver.rs`: `CpModel` wrapper over Pumpkin (parallel enumeration + older table-based
  `min_error_lns`, still used by `tests/integration.rs::end_to_end_sampled`).
- `src/LAMA/solver.rs`: Final `Solver` enumeration pass (perfect setting without `--lazy-pairs`).
- `src/LAMA/utility.rs`: `dominates`, `encloses`, `get_mbq`, `DistributionType`, isomorphism helpers.
- `src/dataloader/`: `Searchable` trait & `flatten_nd`/`unflatten_nd` (`mod.rs`); 2D loader
  (`two_d.rs`, reads `[[x, y], ...]` as `[u64; 2]`, supports `--padding`); 3D loader (`three_d.rs`,
  used for `nh`); nD synthetic grid (`tester.rs::testDB`, seeded `42`, `6^dim` at 35% density for
  `--name grid`); unused embedded array (`raw_data.rs`).
- `src/plotting/`: `DbResult` / `ReconstructionDataPoint` JSON schemas (`mod.rs`); legacy Procrustes,
  GeoJSON export, and `15x15_average` helper (`post.rs`).
- `tests/integration.rs`: End-to-end tests; `perfect_lazy_pairs_match_tables` verifies `--lazy-pairs`
  matches materialized pair tables.

### Plotting & Evaluation (`plotting/`)
- `main.py`: Entry point for paper figures (comment/uncomment blocks); defines colorblind-safe styles.
- `globals_vars.py`: `FONT_SIZE = 100`, `format_db_name`, `format_y_axis`.
- `data_loader.py`: Loaders, Welzl smallest-enclosing-ball (`min_enclosing_ball`, 2D & nD), metrics
  (`calculate_mse`, `compute_dataset_metrics`, `mass_centroid_mse`), and baseline placement spaces
  (`grid_extended_placement_space` [default], `grid_placement_space`, `fit_placement_space`, legacy `generate_sampled_reconstructions`,
  `procrustes_align`).
- `falzon.py` / `test_falzon.py`: Analytical Falzon et al. equivalence class `E(D)` (`4 * 2^r` DBs,
  exact up to `2^20`, else sampled) and brute-force verification.
- `paper_eval_summary.py`: Generates Section 6.2 markdown stats + LaTeX `tab:output_quality`.
- `working_rebuttal.py`: Generates NDSS rebuttal tables (`--items 1,2,4,5,r1..r5`, `--baseline-space`).
- `noise_eps_report.py`: Audits perfect-setting TV-noise sweeps (`results_*_p1_noise*.json`).
- Figure/table scripts: `plot_boxplots_mse.py`, `plot_convex_mse.py`, `plot_grid_mse.py`,
  `plot_histograms.py`, `plot_falzon*.py`, `plot_running_time*.py`, `plot_limits_time_per_recon.py`,
  `print_time_per_recon_table.py`, `print_running_times.py`, `print_noise_table.py`,
  `plot_limits_samples.py`, `do_vc_plot.py`, `dump_3d_points.py`, `spatial_reconstructions.py`.

### Cluster & Utility Scripts (root)
- `run_me.sh`: Master hopper Slurm manager (git pull, stale-binary build via `build_bin.slurm`,
  `sacct`/`sstat` tracking to `logs/resource_usage.tsv`, adaptive RAM/time scaling up to 170G `normal`
  / 1000G `bigmem`, `RUNS=4` independent 250-output runs into `<grid>_run<k>/` with
  `--require-consistent`, and automatic `merge_runs.py`). Modes: `bash run_me.sh [datasets...]`,
  `bash run_me.sh status`, `DRY_RUN=1 bash run_me.sh`.
- `build_bin.slurm` & `run_lama_one.slurm`: Atomic `bin/lama_<ts>_<sha>` snapshots (avoids NFS
  `SIGBUS`); `run_lama_one.slurm` exports `SLURM_MEM_PER_NODE` into Singularity and triggers
  self-resubmit/auto-merge via `LAMA_RESUBMIT`.
- `merge_runs.py`: Round-robin deduplicating merger of consistent `<grid>_run1..K/` runs into
  `databases/<grid>/`.
- `delete_results.sh`: Deletes targeted sampled LAMa results/archives and appends cutoffs to
  `logs/run_me/resets.tsv` so `run_me.sh` ignores old attempts. Never touches baselines or noise runs.
- `special_highdim.sh` & `run_lama_bigmem.slurm`: Manual 5D/6D runs needing >1 TB RAM (up to 3 TB).
- `sync_all.sh`: `rsync` results from hopper (`MAX_SIZE=5G` default; skips per-run recon JSONs and
  `*archive*`). `remove_archives.sh` reports/cleans `*archive*` dirs.
- `rust_env.dev` & `build_and_push_container.sh`: Singularity image (`rust:1.95-bookworm` + clang,
  cmake, protobuf, cbc) pushed to `/scratch/dblackle/rust_env.sif`.
- `local_run.sh`, `local_run_noise_sweep.sh`, and `run_LAMA_*.slurm`: Local runners and legacy Slurm
  scripts (run `./target/release/frequency_analysis_limits` directly; superseded by `run_me.sh`).

## Data & Naming Conventions

- Dataset -> paper names: `busstop`=Shanghai, `shopparis`=Paris, `cali`=California, `drink`=Amsterdam,
  `highway`=Manhattan, `spitz`=Spitz, `nh`=New Hampshire (3D, `16x16x14`).
- Inputs: `databases/<grid>/<name>/<name>.json` (except `grid`, generated in-memory).
- LAMa outputs (`databases/<grid>/<name>/limits/`):
  - `results_<name>_<dist>_p<q>[_noise<tv>].json` (`DbResult`; legacy perfect runs used `_e0_d0.9`).
  - `<name>_<dist>_p<q>[_noise<tv>]_reconstruction.json` (`Vec<Vec<ReconstructionDataPoint>>`,
    outer = databases, inner = records `{true, reconstructed}`).
  - **Schema gotcha**: `DbResult.number_of_reconstructions` is actually **#records**; `#DBs` is
    `number_of_databases` (or `lns.returned` / `translator_meta.recons_per_t`).
- Baseline outputs: `databases/<grid>/<name>/{even_less,remin,reminp}/<name>_prob<pct>_<dist>_<grid>_{even_less,classic}.json`.

## Building & Testing

- `.cargo/config.toml` carries legacy OR-Tools `rustflags = ["-l", "protobuf"]` and redirects
  `target-dir` to `/home/yelnat/.cargo-target/frequency_analysis_limits`. Build locally with:
  `RUSTFLAGS="" cargo build --release`.
- Run local experiments in a scratch folder under `/tmp/` on a copy of the codebase and input data,
  never modifying `databases/` directly.
- For local debugging and testing, use `spitz` and `drink` only (skip larger datasets locally to keep
  turnaround fast).
- This PC has 32 cores: take advantage of parallelism, but always leave 4 threads free for the user
  (i.e. cap workers/threads at `nproc - 4`, e.g. 28).
- Keep an eye on memory usage (~31 GiB RAM total) and avoid running anything locally that will take
  more than 5 minutes.

## Cluster (hopper)

- **STRICT READ-ONLY RULE — NEVER MODIFY ANYTHING ON `hopper`**: This is a shared university HPC
  cluster; violating login-node or usage policies risks getting the user banned.
  - **NEVER** create, edit, delete, or move any files or folders on `hopper`.
  - **NEVER** submit, cancel, or modify Slurm jobs (`sbatch`, `scancel`, `run_me.sh`, etc.) on
    `hopper`.
  - **NEVER** run heavy scripts, builds, or compute workloads on the login node.
  - **Allowed only**: lightweight, read-only diagnostics from the local machine over SSH (e.g.,
    checking `squeue`, reading/grepping/tailing log files in `logs/lama/`, inspecting status).
- `ssh hopper` requires Duo; open one master socket with `ssh -fN hopper` so subsequent ssh/rsync
  calls reuse it.
- Repo: `/scratch/dblackle/frequency-analysis-limits`. Container: `/scratch/dblackle/rust_env.sif`.
- Job logs: `logs/lama/` (and `logs/run_me/`, `logs/special_highdim/`).

## Plotting & Evaluation Details

- Run from `plotting/` in a venv with `numpy`, `scipy`, `matplotlib`, `tqdm` (`plot_grid_mse.py`
  also has an unused `sympy` import).
- **Two incompatible MSE definitions**:
  - Per-DB MSE (`data_loader.calculate_mse`, box plots, histograms, grid MSE, `mean` MSE,
    `merge_runs.py` `mse_info`): mean over records of `||x - x_hat||_2^2` (**NOT** divided by `d`).
  - Hull/aggregate MSE (`compute_dataset_metrics`, `mass_centroid_mse`, `dump_3d_points.py`, convex
    plots, `tab:output_quality` cent/diam/ball): mean over records of `||x - c||_2^2 / d` (**divided
    by `d`**).
- **Orientation & baseline spaces**: Python never reorients LAMa outputs (scored strictly as saved;
  orientation is chosen leakage-only by Rust's `pick_symmetry`). Baselines are evaluated without
  plaintext via `grid_extended_placement_space` (default: 1000 placements with random flip, 45° rotation
  steps, fitted in 0.1-2.5 x the grid side, whole-cell shifts right / up only, kept if >= 1 record is on the grid),
  `fit_placement_space` (random flip, 3° rotation steps,
  uniform grid shift, largest aspect-preserving scale that fits `[1, n]^2`, random corner anchor) or
  8-orientation `bbox_align_candidates` (rebuttal `r1–r2`). Note `data_loader.procrustes_align`
  enforces `det(R) = +1` (no reflections; `working_rebuttal.py::procrustes_mse` manually checks a
  horizontal flip).
- **Falzon guarantees**: `plot_falzon_guarantees.py` plots analytical `E(D)` for "With Guarantees"
  (and `uniform`), and reuses `lama_mses` for non-uniform "Without Guarantees".
- **Known script quirks**: `plot_limits_samples.py` looks up `2500..10000` while
  `load_limits_samples_mse` builds `250..1000`; `plot_limits_time_per_recon.py` and
  `print_time_per_recon_table.py` hardcode dividing time by `10001.0`; `spatial_reconstructions.py`
  relabels `"Remin"` as `"Remin+"` and hardcodes `'Ball Reconstruction'` in 3D plots;
  `plot_lama_noise_distributions` expects `show_titles` (the commented call in `main.py` passes
  `show_header`).
