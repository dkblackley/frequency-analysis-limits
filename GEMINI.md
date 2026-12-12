# GEMINI.md

## What this is

LAMa ("Leakage Abuse via MAtching") reconstructs a database of 2D/3D/nD grid points from range-query
leakage: how often records are returned together by axis-aligned range queries. Baselines (Even Less,
Remin/Remin+) are run elsewhere; only their outputs are stored here. Falzon et al. is built analytically.

## How LAMa works (high level)

1. Build a distribution over all range queries (uniform, gaussian or beta).
2. Observe leakage: either every query (perfect setting) or a sampled fraction (realistic setting).
3. Compute a tolerance epsilon (VC bound when sampled).
4. t = 1: for each record, find every plaintext value whose expected frequency is within epsilon.
5. t = 2: find full assignments where every pair of records is also within epsilon.
   - Perfect: build pair tables and enumerate all databases with the Pumpkin CP solver.
   - Sampled: large-neighbourhood search with Pumpkin to reach a consistent database, then sample
     further consistent databases around it.
6. Output the set of consistent databases.

For evaluation, baseline embeddings are placed on the grid under all rotations, reflections, scales and
shifts, and 1000 placements are sampled from that space to compare against LAMa's output databases.

## Where things live

```
src/main.rs                 CLI
src/LAMA/mod.rs             lama_attack: main pipeline
src/LAMA/query.rs           query distributions, noise
src/LAMA/selector.rs        query sampling, epsilon
src/LAMA/translator.rs      t-tuple candidate tables
src/LAMA/lazy_pairs.rs      perfect setting, pair constraints as a propagator
src/LAMA/lazy_lns.rs        sampled setting, LNS search
src/LAMA/mini_solver.rs     Pumpkin model / enumeration
src/LAMA/solver.rs          final solve, perfect setting
src/LAMA/utility.rs         geometry helpers
src/dataloader/             dataset loaders (2D, 3D, synthetic grids)
src/plotting/               results JSON schema, GeoJSON export
tests/integration.rs        end-to-end tests
plotting/                   Python figures and tables for the paper (entry point: main.py)
run_me.sh, *.slurm          cluster job submission
local_run*.sh               local equivalents
databases/                  inputs and outputs (gitignored): databases/<grid>/<name>/
```

Dataset names -> paper names: busstop=Shanghai, shopparis=Paris, cali=California, drink=Amsterdam,
highway=Manhattan, spitz=Spitz, nh=New Hampshire (3D).

## Data

- Inputs: `databases/<grid>/<name>/<name>.json`.
- LAMa outputs: `databases/<grid>/<name>/limits/` (`results_*.json` = run metadata,
  `*_reconstruction.json` = list of output databases).
- Baseline outputs: `databases/<grid>/<name>/{even_less,remin,reminp}/`.

## Building

`RUSTFLAGS="" cargo build --release`. Run local experiments on a copy of the input data, not on
`databases/` directly.

## Cluster (hopper)

- `ssh hopper` needs Duo. Open one master connection with `ssh -fN hopper`; later ssh calls reuse it.
- Repo: `/scratch/dblackle/frequency-analysis-limits`. Container: `/scratch/dblackle/rust_env.sif`.
- `bash run_me.sh` pulls, builds (`build_bin.slurm`) if needed, and submits Slurm jobs for configs
  without results. `bash run_me.sh status` shows job status only; `DRY_RUN=1 bash run_me.sh` shows what
  would be submitted. Job logs: `logs/lama/`.

## Plotting

Run from `plotting/` in a venv with numpy, scipy, matplotlib, tqdm. `main.py` is the entry point:
each figure is a block you comment in or out. `data_loader.py` loads results and baselines and holds
the alignment and MSE code; `working_rebuttal.py` prints the rebuttal tables; `falzon.py` builds
Falzon et al.'s output from the true database. Other scripts are named after the figure or table they make.
