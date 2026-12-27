# Leakage Abuse via Matching (LAMa)

This repository contains the source code for running range-query leakage-abuse experiments with **LAMa** ("Leakage Abuse via MAtching"). The core attack is implemented in Rust using the [Pumpkin](https://crates.io/crates/pumpkin-solver) CP solver (with an optional OR-Tools CP-SAT warm-start backend via `--features ortools`). Evaluation and figure-generation scripts live in `plotting/`.

## Building

### Default build (Pumpkin only — no OR-Tools required)

```bash
cargo build --release
```

The compiled binary is written to `./target/release/frequency_analysis_limits`.

### Optional OR-Tools CP-SAT start (`--ortools-start`)

If you have Google OR-Tools C++ >= 9.15 installed (and `protobuf` / `protoc`), you can enable the optional CP-SAT sparse-backbone warm start:

```bash
ORTOOLS_PREFIX=/path/to/ortools cargo build --release --features ortools
LD_LIBRARY_PATH=/path/to/ortools/lib ./target/release/frequency_analysis_limits --ortools-start ...
```

A Singularity/Apptainer container recipe (`rust_env.dev`) is included with all build dependencies and OR-Tools v9.15.6755 pre-installed:

```bash
sudo singularity build rust_env.sif rust_env.dev
```

## Usage

```bash
./target/release/frequency_analysis_limits \
  --dir-path <path_to_database_directory> \
  --name <dataset_name> \
  --t <t_value> \
  --dist <dist_type> \
  --query-percent <query_fraction> \
  [--padding <padding_value>] \
  [--dim <dimension_value>] \
  [--dist-noise <tv_distance>] \
  [--lazy-pairs] \
  [--max-solutions <cap>] \
  [--lns-restarts <n>] \
  [--lns-outputs <n>] \
  [--lns-hours <hours>] \
  [--require-consistent] \
  [--ortools-start]
```

Key flags:

- `--dir-path`: Directory holding `<name>/<name>.json` (e.g. `databases/50x50`). Outputs are written to `<dir-path>/<name>/limits/`.
- `--name`: Dataset name (`busstop`, `shopparis`, `cali`, `drink`, `highway`, `spitz`, `nh`, or `grid` for an in-memory synthetic nD grid).
- `--t`: Tuple size (`2` is used for both `--lazy-pairs` perfect runs and sampled pair LNS runs).
- `--dist`: Query distribution (`uniform`, `gaussian`, `beta`, `flat`).
- `--query-percent`: Fraction of all range queries observed (`1.0` = exact/perfect setting; `< 1.0` = sampled setting with Corollary 2 VC bound).
- `--padding`: Symmetric grid padding per axis (auto-creates `<base>_pad<P>/<name>/<name>.json` if missing).
- `--dim`: Dimension for synthetic `--name grid` runs.
- `--dist-noise`: Total-variation distance perturbing the true query distribution away from `--dist`.
- `--lazy-pairs`: Perfect-setting low-RAM propagator path at `t = 2` (exact same solution set without materializing pair tables).
- `--max-solutions`: Optional cap on enumerated databases in the perfect setting (`0` = unlimited).
- `--require-consistent`: In the sampled setting, exit with code `3` and write nothing if no fully consistent database is found.
- `--ortools-start`: Use the optional OR-Tools CP-SAT warm start (requires `--features ortools`).

Run `./target/release/frequency_analysis_limits --help` for the full list of LNS, symmetry-pick, and OR-Tools tuning flags.

### Examples

Perfect setting on `spitz` (`50x50`, `uniform`, low-RAM propagator):

```bash
./target/release/frequency_analysis_limits \
  --dir-path databases/50x50 \
  --name spitz \
  --t 2 \
  --dist uniform \
  --query-percent 1.0 \
  --lazy-pairs
```

Sampled setting on `spitz` (`50x50`, `gaussian`, 5% queries):

```bash
./target/release/frequency_analysis_limits \
  --dir-path databases/50x50 \
  --name spitz \
  --t 2 \
  --dist gaussian \
  --query-percent 0.05 \
  --lns-outputs 1000
```

## Tests

```bash
cargo test --release
```

## Plotting & Evaluation

Python scripts in `plotting/` require `numpy`, `scipy`, `matplotlib`, and `tqdm`. Run them from inside `plotting/`:

```bash
cd plotting
python3 main.py
python3 paper_eval_summary.py
python3 do_vc_plot.py
python3 test_falzon.py
```

Baseline outputs (`even_less`, `remin`, `reminp`) are expected under `<root_dir>/<grid>/<db>/<method>/`. Intermediate caches are written to `figures/` and rendered PDFs to `plotting/plots/` (both gitignored).

## Cluster Scripts

- `run_me.sh`: Single-run Slurm sweep manager (builds snapshots via `build_bin.slurm` and dispatches `run_lama_one.slurm` directly into `databases/<grid>/`).
- `build_bin.slurm` / `run_lama_one.slurm`: Slurm build and execution wrappers for `rust_env.sif` (configurable via `CONTAINER`, `SLURM_MODULES`, `BIND_DIR`, `ORTOOLS_DIR`, and `CARGO_CACHE`).
- `local_run_noise_sweep.sh`: Local TV-noise sweep helper.
