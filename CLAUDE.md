# CLAUDE.md: how this repository works

Read this first. It describes what each file does, where results live, how experiments are run, and the
non-obvious things that have bitten people before. Last updated 2026-11-17 (NDSS rebuttal, Reviewer 356A).

## What the project is

LAMa ("Leakage Abuse via MAtching") reconstructs a database of 2D/3D/nD points from range-query leakage
(how often record tuples are returned together). It is compared against Even Less, Remin/Remin+ (embedding
baselines, run elsewhere, outputs only stored here) and Falzon et al. (constructed analytically, see below).

Two settings:
- **Ideal / "perfect"** (`--query-percent 1.0`): every query observed, exact frequencies. LAMa enumerates
  every database within epsilon (~1e-6). Uses the table-based translator + exhaustive Pumpkin enumeration.
- **Realistic / sampled** (`--query-percent < 1`): a fraction of queries is sampled i.i.d. from the query
  distribution; epsilon comes from a VC bound; LAMa outputs databases whose every t-tuple is within epsilon.
  Since 2026-11-17 this uses the pair LNS in `src/LAMA/lazy_lns.rs` (see below).

## Layout

```
src/main.rs                 CLI (clap). Calls LAMA::lama_attack, optional --post (GeoJSON export).
src/lib.rs                  Type aliases: Value=i64, Record=Vec<i64>, DomPair=(Record,Record) = a query/MBQ.
src/LAMA/mod.rs             lama_attack: loads the DB, builds the query distribution, samples queries,
                            builds validate_candidate, runs t=1, then either the perfect pipeline
                            (translator t>=2 + Solver) or the sampled pair LNS; writes results.
                            Also enclosing_sums (prefix-sum of query weights over enclosing queries).
src/LAMA/lazy_lns.rs        Sampled setting at t=2: min-error LNS that scores pairs on demand (no t=2
                            tables), then phase-2 sampling of distinct fully-consistent databases.
src/LAMA/ortools_start.rs   Opt-in (`--features ortools`, `--ortools-start`): the pair LNS's start from OR-Tools CP-SAT.
crates/cp_sat/              Copy of the KardinalAI `cp_sat` crate (git, v0.4.1) + solution/bound callbacks, stop flag,
                            table constraints, stop-after-N enumeration, models > 2 GB. Only built with `ortools`.
src/LAMA/translator.rs      Builds per-t-tuple tables of allowed plaintext assignments (process_t1,
                            process_cpsat_global for t>=2). Perfect setting only for t>=2 now.
src/LAMA/mini_solver.rs     CpModel (tables + all-different) on Pumpkin: exhaustive enumeration
                            (solve_partition) and the OLD sampled search min_error_lns (no longer called
                            by lama_attack for t=2; still used by process_cpsat_global if limit is set).
src/LAMA/solver.rs          Final solve of the perfect pipeline; maps solutions back to records.
src/LAMA/selector.rs        Query sampling (sample_percent_responses), epsilon (VC bound), responses.
src/LAMA/query.rs           QueryDistribution: uniform / gaussian / beta / flat weights, noise (TV),
                            cumulative (enclosing) probability per MBQ.
src/LAMA/utility.rs         dominates/encloses/get_mbq, DistributionType parsing.
src/dataloader/two_d.rs     TwoDMap (2D datasets from databases/<grid>/<name>/<name>.json).
src/dataloader/three_d.rs   ThreeDMap (nh, New Hampshire 3D).
src/dataloader/tester.rs    testDB: synthetic grid, testDB::new(dim, 6, 35) = 6^dim grid, 35% density, seed 42.
src/dataloader/mod.rs       flatten_nd/unflatten_nd (a record's "encrypted" id IS its flattened coordinate).
src/dataloader/raw_data.rs  Big embedded constant arrays (raw datasets). Don't read it whole.
src/plotting/mod.rs         DbResult (results_*.json schema), ReconstructionDataPoint.
src/plotting/post.rs        --post: GeoJSON export, Procrustes alignment, MSE (Rust side).
tests/integration.rs        End-to-end tests on small DBs. NOTE: end_to_end_sampled drives the OLD
                            table-based sampled path itself, not lama_attack / lazy_lns.
plotting/                   Python plots/tables for the paper (see "Plotting" below).
run_me.sh                   Cluster driver (hopper): pull, build, submit missing configs, track resources.
merge_runs.py               Merges the RUNS runs (RUNS > 1 only; default 1 since 2026-12-16) of a 2D sampled config into <grid>/ (run_me.sh calls it).
delete_results.sh           Permanently deletes LAMa sampled results (limits/ only, <grid>/ + any leftover <grid>_run* dir +
                            archives) for -n names x -d dists x -p probs, and resets their run_me.sh history
                            (logs/run_me/resets.tsv) so they rerun fresh. -N dry run, -y no prompt.
run_lama_one.slurm          One LAMa config; submitted by run_me.sh with all sizes on the command line.
run_lama_bigmem.slurm       Same run on bigmem with up to 3 TB (run_me.sh caps at 1000 GB; Slurm does not).
special_highdim.sh          One-off 5D/6D runs (Dec 2026): 6D 30%/1%/0.1%, 5D 0.5%, long t = 1 start
                            (48 h x 2 for 6D, 6 h x 6 for 5D), 500-1900 GB. Header says why.
build_bin.slurm             Builds in the singularity container; snapshots to bin/lama_<ts>_<hash>, bin/lama symlink.
run_LAMA_*.slurm            Older array scripts (perfect, probs_2d, probs_highdim, noise, noise_sweep).
local_run.sh, local_run_noise_sweep.sh   Local equivalents of the slurm scripts.
databases/                  Inputs AND outputs (gitignored). See "Data and file names".
figures/                    Intermediate JSON for figures (mostly not on the laptop).
```

## The algorithm, as implemented

1. **Query distribution** (`query.rs`). All M = prod_d n_d(n_d+1)/2 axis-aligned range queries
   (grid index 0..n-1 per axis) in the order `Selector::get_dom_pairs` returns them. Query i has weight:
   uniform 1; gaussian N(i; mu=M/2, sigma=M/5) pdf; beta Beta(2,1) pdf at (i+0.5)/M (= linear).
   The order is whatever rayon par_bridge produces in get_dom_pairs: NOT fixed between runs (the user's
   choice; do NOT sort it, the parameters follow REMIN / Even Less). So gaussian/beta eps varies per run.
   (A sort was added on 2026-11-19 in commit d71714e and reverted on 2026-11-20: it fixed index i to one
   query, the gaussian mass then sat on one region of the grid and eps/TV rose ~5-8x at 50x50.)
   Noise (add_noise): p' = (1-lam) p + lam q, q seeded (StdRng 1337, handed out in sorted-pair order),
   lam = TV / TV(p,q), eps = max over MBQs of |P'(enclose) - P(enclose)|. results' `query_order` field
   is written as null; "sorted" only in results made with d71714e (Nov 19-20 hopper noise jobs).
   Who knows the noise (since 2026-11-20): perfect (p = 1) eps = max_dist_err (attacker knows the bound);
   SAMPLED (p < 1) queries are drawn from the noisy p' but eps = VC bound ONLY (attacker unaware, the
   "realistic" case). results get `dist_noise`, `max_dist_err`, `noise_known` (true = perfect). run_me.sh:
   `NOISE=only NOISE_PROBS=0.3` = sampled noise sweep, one pair-LNS run per config straight into <grid>/.
   15x15 spitz gaussian 30% TV 0.02: max_dist_err 0.0016 vs eps 0.042.
   Expected probability of a tuple = sum of P(query) over queries enclosing the tuple's MBQ
   (prefix-sum precompute in `precompute_cumulative_results`).
2. **Sampling** (`selector.rs::sample_percent_responses`): ceil(M * p) queries i.i.d. (thread_rng, NOT
   seeded). Observed frequency of an MBQ = fraction of sampled queries enclosing it (mod.rs, via
   `enclosing_sums`, exactly equal to the old brute-force count; unit test `enclosing_sums_match_brute_force`).
3. **Epsilon**: `calculate_epsilon_real_vc(d, m, delta=0.1)` = sqrt(0.5/m * (d + ln(1/delta))), with
   d = `simple_bound_corollary2`. As implemented its SUKP capacity is the total number of incidences, so the
   optimum is always q = m and d = floor(log2 m) + 1: epsilon depends only on m. Computed in closed form
   (`simple_bound_corollary2_closed_form`, unit test checks it equals the LP). The LP version overflowed
   HiGHS' i32 row index at 6D. (The docstring says capacity should be the largest response; not changed.)
4. **validate_candidate(enc_tuple, plaintexts)** = |observed(enc MBQ) - expected(plaintext MBQ)| <= eps.
   Cost of a valid row = round(err^2 * 1e5) (small integers, many 0s).
5. **t = 1** (`Translator::process_t1`): for every record, every plaintext value within eps -> candidates C_v.
6a. **Perfect, t >= 2**: translator builds every t-tuple table (pairs of candidates within eps), Pumpkin
    enumerates all databases. Memory O(n^t |C|^t): fine with exact frequencies (|C| tiny).
    `--lazy-pairs` (opt-in, src/LAMA/lazy_pairs.rs, t = 2 only): the same pair constraints stored as one
    bit per candidate pair and enforced by a custom Pumpkin propagator (forward checking) instead of
    `table` constraints, which Pumpkin encodes as a literal + clauses per row in every partition model
    (noisy 50x50 runs OOMed at 64 GB in seconds). Same set of databases: test
    `perfect_lazy_pairs_match_tables` (14 cases) and Spitz 50x50 uniform TV 0.02 (identical 8 DBs).
    Everything after the solve is shared (`finish_global_round`). run_me.sh's NOISE mode passes it.
    With --t 2 (since 2026-11-19) the lazy round's enumerated databases ARE the output: the per-pair
    table rebuild and the final Solver are skipped (`Translator::final_databases`), because the final
    model's solutions are exactly that set. Before, the rebuild + final solve OOMed at 128 GB even when
    the enumeration had found only 8 databases (shopparis/highway uniform). Spitz uniform TV 0.02 gives
    the identical 8 DBs (compared by record -> value; record ORDER in the JSON differs between runs).
6b. **Sampled** (`lazy_lns.rs`, only t = 2; `--t 3` is treated as 2):
    - phase 1: Pumpkin picks an all-different assignment from the t=1 tables (shared start), then each of
      `--lns-restarts` (64) restarts does LNS steps: free a random violated pair + random records (4 total),
      re-solve in Pumpkin minimising (pairs outside eps, then error), keep only if exactly better. Pairs with
      both records freed keep at most `--lns-max-rows` (1000) lowest-cost rows (tested 500/1000/2000/20000
      on Spitz 50x50 10%: 20000 never converged in 4 min, <=2000 did; 1000 found the most distinct DBs).
      Each restart does 1500 steps; with `--lns-hours` it continues past 1500 while still inconsistent,
      but (since 2026-11-18) is abandoned after `--lns-stall-steps` (5000; 4x that for a restart at most
      `--lns-near-pairs` (20) pairs outside eps; 1500 flat was too short: drink/spitz restarts were dropped
      1-5 pairs from consistent) steps without improving, and
      new restarts (fresh seeds, past 64) keep starting until the deadline or the output target. Before
      that, only the first #CPU restarts ever ran under a deadline (stuck ones ground until it), which is
      why failed Nov-17 runs report 17 databases. The t = 1 start is ALWAYS a Pumpkin solve, 60 s (was 5 s: 40
      of 132 Nov-17 jobs found no start and wrote nothing, although exit code 0 / COMPLETED). If it still
      finds none, lama_attack returns RestartNeeded and main.rs reruns the WHOLE pipeline (new query
      sample), up to `--max-pipeline-attempts` (10), later attempts getting what is left of --lns-hours.
      results `lns.pipeline_attempt` says which attempt produced the result. The start is a Pumpkin
      solve of all-different + minimise t = 1 error for min(60, `--start-secs`) s; if that finds nothing,
      a Pumpkin all-different-only solve (no objective, `feasible_start`) gets the rest (>= 60 s).
      Why: highway gaussian 10/20% and uniform 10% failed all 10 x 60 s attempts on Nov 18, and the
      objective solve found nothing even in 900 s, although the problem is easy (every record ~145 t = 1
      candidates, 916 spare cells, the true DB is a valid start). The all-different-only solve finds a
      highway start in ~4 s (local test Nov 19). The log line 't = 1 start diagnostics' (candidate counts,
      slack, whether a start provably exists, a greedy pass that is a DIAGNOSTIC only) says whether a
      failed start was hard or impossible. Since 2026-12-10 the all-different-only fallback is a PORTFOLIO
      (`feasible_start`): N independent Pumpkin models with seeds 42, 43, ... (the seed drives the default
      brancher's random fallback choices; solve 0 = the old single solve), first start found stops the rest.
      Pumpkin is single-threaded, so before this a 48-64 CPU 6D job used ~1 core for days. `--start-solves`
      (0 = auto): solve 0 builds its model alone, the RSS growth = one model, N = min(threads,
      (limit x 0.85 - RSS) / (1.5 x model)); a watchdog stops the newest solve when RSS passes 92% of the
      limit. Limit = `--start-mem-gb`, else the cgroup (not visible inside singularity on hopper), else
      SLURM_MEM_PER_NODE (run_lama_one.slurm passes it into the container as SINGULARITYENV_); unknown -> 1.
      Log line 't = 1 start: N parallel all-different-only Pumpkin solves (one model = X GB, ...)'. run_me.sh passes START_SECS if set. The user wants every
      solve to stay a Pumpkin CSP solve: do NOT add non-CSP shortcuts (e.g. a bipartite matching start).
    - OR-Tools start (opt-in, since 2026-12-26, `--ortools-start`, src/LAMA/ortools_start.rs): replaces the Pumpkin
      t = 1 start. CP-SAT solves the whole pair problem (all-different + one table per pair, allowed or forbidden
      rows, whichever is shorter; no objective, first solution) with every record and pair within f x eps, for f
      = 0.15, 0.2, ... 1 (`--ortools-levels`); the first f with a solution is the start. Any f <= 1 is a valid LAMa
      database, and only the leakage is used. TIGHT f is what makes it good and cheap: plain eps gives an arbitrary
      database (Spitz gaussian 30%: MSE ~120) and at 1-2% takes minutes and 40-110 GB; the true DB's worst pair is
      only 0.16-0.48 x eps. Every restart then starts consistent and spends its 1500 steps improving
      (stopping after 300 steps without progress was tried: 2x faster at 1-2%, but clearly worse databases). Nothing found / does not fit in memory -> the usual Pumpkin start. `--ortools-opt-secs` (default 0 =
      off) also minimises the rounded error with CP-SAT first: no clear gain at 2-30%, costs memory.
      CP-SAT memory = the tables (~150 bytes per row; a level whose tables do not fit in 70% of the limit is skipped) +
      a model copy PER WORKER (5-110 bytes per row each, depends on the problem): workers sized from the worst case,
      at least 1, and a watcher stops a level at 85% of the limit. 5D/6D pair tables (10^12+ rows) never fit -> Pumpkin start.
      results `lns.ortools_level` / `ortools_secs` / `ortools_log`.
      Measured 2026-12-26 (hopper, 16-32 CPUs, 20-min jobs; MSE = output 0 (lowest error) after the ONE grid
      symmetry that best aligns the whole output to the truth (oracle; uniform runs commit to an orientation at
      random, e.g. 1 of 3 Spitz uniform 2% runs was mirrored); plain = same code without the flag): Spitz 2% 410-590 s, best MSE 1-2 (plain: 770 s / MSE 149, or no consistent DB); Spitz 1%
      770-1030 s, MSE 2-210 (plain 1190-1240 s, MSE 68-251); Shanghai/Paris/Manhattan/California gaussian 30%
      310-410 s, MSE < 0.2 (plain: 1140-1510 s, MSE 0.5-9, Manhattan none). 4D grid 30%: 16/16 restarts consistent
      in 2 min (Nov run: 1 restart in ~10 h). Big datasets need 64-150 GB for the start (California 1-2%: > 100 GB,
      not tried beyond 150 GB); with less, it falls back to Pumpkin, which then behaves as plain.
      Build: `ORTOOLS_PREFIX=<OR-Tools 9.15 dir> cargo build --release --features ortools`; at run time
      LD_LIBRARY_PATH=<dir>/lib. The default build does not need OR-Tools.
      On hopper: OR-Tools is in /scratch/dblackle/ortools (ORTOOLS_DIR). If it is there, build_bin.slurm builds with
      the feature (snapshot name ends in _ortools), run_lama_one.slurm sets LD_LIBRARY_PATH, and run_me.sh passes
      --ortools-start to every sampled run (ORTOOLS_START=0 = Pumpkin start). Not in special_highdim.sh.
    - phase 2: from a fully consistent database, `sample_neighbour` re-assigns a few random records to a
      DIFFERENT assignment keeping every touched pair within eps (values in shuffled order) and records
      every distinct database, until `--lns-outputs` (1000) are found or the deadline passes.
    - output: the distinct fully consistent databases sorted by total error (index 0 = lowest error). If
      none were found: the restarts' best databases, flagged `output_is_consistent: false`; with
      `--require-consistent` (run_me.sh passes it for every 2D run, since 2026-12-09) NOTHING is written
      instead (AttackOutcome::Inconsistent): main.rs reruns the whole pipeline (new query sample) while
      --lns-hours has time left, then exits with code 3 so slurm says FAILED and run_me.sh resubmits.
      High-dim runs still write inconsistent output. The symmetry pick runs before this check (unchanged).
    - also scores the TRUE database under the same objective (`true_db_*` fields), and records
      `centroid_mse` / `mean_db_mse` / `first_db_mse` to the truth (info only, no alignment).
    - symmetry pick (since 2026-11-20, `pick_symmetry`; `--no-symmetry-pick` off, `--symmetry-secs` 600,
      runs AFTER the LNS deadline): the lowest-error output and its 7 grid images (`grid_value_symmetries`,
      2D/3D only, <= 48 symmetries) are each polished with phase-1 LNS steps in parallel; the lowest polished
      objective wins (ties keep the found one, i.e. uniform is unchanged in effect); output = old outputs in
      that orientation + phase-2 walk around the winner. Leakage only. Why: at 1-10% the 8 images are all
      within eps (gaussian/beta separate them by ~0.007-0.017 in frequency vs eps 0.008-0.022), the LNS cannot
      flip a whole DB, and most low-% gaussian/beta runs had converged in a mirror image (raw MSE 400-1450,
      sym MSE 5-50) although the truth had lower error. Scoring the raw image does NOT work (the image is not
      tuned to the frequencies): it must be polished. Spitz 50x50 gaussian 2% test: polished errors
      [1792 found, ..., 750 image 4] -> 100% outputs in the true orientation, first-DB MSE 949 -> 2.7.
      results `lns.symmetry_*` fields.
    - keep-better: if results_<...>.json already exists in the output dir, the better of old/new by
      `sampled_rank` (consistent, #consistent DBs, -pairs outside, -error: attacker-side only, NEVER the
      truth/MSE) stays; the other goes to limits/archive_other_runs/<ts>/.
    Why: the old sampled path built every t=2 table (1.4e9 rows for Shanghai 50x50 30%) and OOMed at 240 GB
    for every dataset except Amsterdam/Spitz; 1% OOMed/timed out; 5% panicked when no consistent DB was found.
    Measured new: Spitz 50x50 10% uniform: 1000 consistent DBs, 1.5 GB peak, ~6 min on 16 laptop threads.
    The outputs are a walk around the few restarts that converged (12 of 64 there), so they are correlated.
    Under UNIFORM the 8 symmetric images of the truth have identical frequencies, so outputs cluster around
    reflections/rotations (Spitz: one cluster MSE ~300, others 1650-1965); lowest error != truth there.
    In that test the truth had error 0 (better than every output, best 13) but was not reached.

## Data and file names (databases/, gitignored, also on hopper /scratch/dblackle/frequency-analysis-limits)

- Inputs: `databases/<grid>/<name>/<name>.json`. Grids: 15x15, 20x20 ... 50x50, 16x16x14 (nh), synthetic
  dirs 5x5, 6x6 ... 6x6x6x6x6x6 (name `grid`, data generated by testDB, dir only holds outputs).
- Dataset names -> paper names: busstop=Shanghai, shopparis=Paris, cali=California, drink=Amsterdam,
  highway=Manhattan, spitz=Spitz, nh=New Hampshire (3D). Records at 50x50: spitz 91, drink 371,
  cali 975, busstop 1002, shopparis 1112, highway 1584.
- LAMa outputs in `<grid>/<name>/limits/`:
  - perfect: `<name>_<dist>_e0_d0.9_reconstruction.json` / `results_<name>_<dist>_e0_d0.9.json`
    (old naming; current code writes `_p1`), `e0_d0.001` variants for some grids.
  - sampled: `<name>_<dist>_p<q>_reconstruction.json` and `results_<name>_<dist>_p<q>.json`, q in Rust f64
    Display (0.01, 0.1, 0.3; 1.0 -> "1").
  - noisy distribution: `..._p1_noise<tv>...` (15x15 TV sweep).
  - 2D sampled (since 2026-12-09, after deleting every 2D sampled result): RUNS = 4 runs per config in
    `50x50_run{1..4}/<name>/limits/`, each --lns-outputs 250 --require-consistent, merged round-robin
    (deduplicated, cut at 1000) by merge_runs.py into `50x50/<name>/limits/` (`merged_from`: databases used
    per run). Each run has its own query sample / eps and picks its own orientation (symmetry pick).
  - `archive_other_runs/<ts>/`: displaced results (keep-better);
  - `archive_pre_lns/`: results from the old sampled code, copied by run_me.sh before rerunning;
    `archive_short_runs/<ts>/`: pair-LNS runs that hit their deadline before 1000 outputs.
- Reconstruction JSON: list of databases; each a list of {"true": [...], "reconstructed": [...],
  "unscaled_true": null}, one per record (same record order in every database).
- results JSON (`DbResult`): `number_of_reconstructions` is the number of RECORDS (historical bug);
  use `number_of_databases` (new) or the length of the reconstruction JSON. `eps`, `num_queries_used`,
  `time_taken`, `translator_meta` (constraints/recons per t), and for sampled runs `lns`:
  returned, target_outputs, output_is_consistent, restarts_consistent, best/true_db errors and pairs
  outside eps, true_db_in_output, hit_deadline, lns_seconds, lns_steps.
- Baselines (not produced here): `<grid>/<name>/even_less/<name>_prob<pct>.0_<dist>_<grid>_even_less.json`,
  `remin/..._classic.json`, `reminp/..._classic.json`; single embedding each ({"true","reconstructed"}),
  arbitrary rotation/scale. At 15x15 they exist for 5,10,15,20,25,30,100%; at 50x50 only 100%.
- 15x15 sampled LAMa runs (Apr 2026) used the OLD enumeration code capped at 10000 databases; 50x50
  drink/spitz 10-30% (Nov 5) used the old min_error_lns; everything run_me.sh produces uses lazy_lns.
- The paper's Table II LAMa numbers came from `databases/15x15_average`, which is NOT on the laptop.

## Running experiments (hopper)

Access: `ssh hopper` needs Duo; ~/.ssh/config has ControlMaster, so open one with `ssh -fN hopper` and
other ssh calls reuse it. Repo: /scratch/dblackle/frequency-analysis-limits, container
/scratch/dblackle/rust_env.sif (built from rust_env.dev).

```
bash run_me.sh                    # 50x50 sweep: 6 datasets x uniform/gaussian/beta x 1,2,5,10,20,30%
HIGHDIM=1 bash run_me.sh          # + nh 16x16x14 and grid 2D..6D (gaussian, 30%)
PROBS="0.03" bash run_me.sh       # other query fractions; DISTS=..., OUTPUTS=..., GRID_2D=...
bash run_me.sh status             # refresh logs/resource_usage.tsv + status table, submit nothing
DRY_RUN=1 bash run_me.sh          # show what would be submitted
```
run_me.sh: git pull --ff-only -> build_bin.slurm if bin/lama is older than src (jobs wait afterok) ->
`logs/resource_usage.tsv` (per job: state, elapsed/limit h, ACTUAL peak GB vs requested, progress from the
log) -> submits each config without a finished pair-LNS result and not queued, job name
`LAMa_<name>_<dist>_p<q>_<grid>`, logs in `logs/lama/<jobname>_<jobid>.{out,err}`. Sizing: first attempt
10 GB / 16 CPUs / 4 h for every 2D dataset (since 2026-12-10 night: highway first consistency took up to 11.2k s; TIME_2D_H overrides; 2 h for part of Dec 10; before: 1 h spitz, 2 h drink,
3 h others, but highway successes all converged at 2.1-2.3 h, right at the 3 h job's LNS deadline), no longer x2 at <=2% (since 2026-11-20:
every consistent Nov-20 run finished within 1.91 h, stalled ones fail and resubmit sooner; results now record
`lns.first_consistent_secs`, and the log a 'Restart N reached consistency' line); OOM -> 2x memory (bigmem > 170 GB);
TIMEOUT -> 2x time (a run that hit its LNS deadline before 1000 outputs is NOT rerun if consistent)
(runs converge in < 1 h or stall). High-dim limits: nh 24 h, grid 2-3D 4 h, 4D 12 h,
5D 24 h, 6D 48 h. The LNS gets
85% of the limit minus 15 min, so jobs normally finish and write results. Re-run run_me.sh to resubmit
whatever failed; it never deletes results. Since 2026-12-16 the default is RUNS = 1: one run per 2D sampled
config aiming at 1000 outputs (--require-consistent) straight into 50x50/ (a single run already beats Even Less /
Remin in every config; merging 4 runs mixed their orientations under uniform and wrecked the convex-hull centroid).
From 2026-12-09 to 12-16 every 2D sampled config was RUNS = 4 runs
(250 outputs each, --require-consistent; RUNS=4 still does this) merged by merge_runs.py once no run
is queued and every run has a result or gave up; noise and high-dim configs are ONE run aiming at 1000. A run
with a (consistent) pair-LNS result is DONE whatever its count; no result / inconsistent is resubmitted, at
most MAX_ATTEMPTS = 4 jobs (first + 3 retries) per run for OOM / TIMEOUT / crashes, and separately (2D only, since
2026-12-10) MAX_INCONSISTENT_ATTEMPTS = 3 jobs (30 min -> 4 h -> 4 h, since 32d1fa3; was 20) that exited 3 (no consistent DB; sacct ExitCode, tsv column
exit_code; a self-resubmitting job passes its own code as RUN_ME_SELF_RC) (counted from logs/run_me/since; delete_results.sh
resets the count, `-n all -d all -p all` wipes every 2D sampled result). Since 2026-12-16 a MANUAL run_me.sh
(not a self-resubmit, AUTO_RESET=0 turns it off) resets that count for a 2D run that hit it with no result: a resets.tsv
line is written once the new job is submitted, and it gets 3 more attempts, all at TIME_2D_RETRY_H (4 h). Since 2026-12-10 2D jobs resubmit
THEMSELVES: run_me.sh passes LAMA_RESUBMIT=name:dist:prob:noise, and when the binary exits (3 = no consistent
DB, or anything else) run_lama_one.slurm runs `NO_PULL=1 bash run_me.sh <name>` narrowed to that config with
RUN_ME_SELF_JOB=<its job id> (excluded from the queued list), so the run is resubmitted (same sizing, same
caps) or the config merged, without logging in. Slurm OOM/TIMEOUT kills of the whole job can't do this (rerun by hand); an OOM kill of the binary INSIDE the container
(exit 137, the script continues) does self-resubmit and counts as OUT_OF_MEMORY (2x memory; before Dec 10 evening it
was resubmitted at 8 GB, below the 10 GB default, and OOMed again);
SELF_RESUBMIT=0 turns it off; high-dim jobs never do it. Partitions: normal (7 days, 180 GB+ nodes),
bigmem (12 x 1 TB, 8 x 2 TB, 2 x 4 TB; MaxMemPerNode unlimited, no QOS memory cap; <= 1900G fits any >= 2 TB node).
5D/6D status (2026-12-07): 6D never wrote a result (30%: t = 1 start failed 8 x 3.2 h at 250 GB; 1%: start failed
twice, OOM at 400 GB; 0.1%: OOM at 400 GB before the start); 5D 1%/2% inconsistent after ~58 h LNS, outputs at
chance (oriented MSE ~28 vs 29.1 random placement); 5D 0.5% start failed 10 x 30 min. -> special_highdim.sh.

Old (pre-2026-11-17) failure history, from sacct: job 3275393 (probs_2d array) and 3275408 (highdim).

## Building locally (laptop)

`.cargo/config.toml` adds `-l protobuf` (OR-tools leftover) and sets target-dir to
`~/.cargo-target/frequency_analysis_limits`. Locally: `RUSTFLAGS="" cargo build --release`
(binary in that target dir). good_lp is HiGHS-only (CBC not needed). Tests:
`RUSTFLAGS="" cargo test --release --lib -- enclosing_sums_match_brute_force corollary2_closed_form_matches_lp`.
Writes go to `<--dir-path>/<name>/limits`: run local experiments on a COPY of the input json in a scratch
dir, never on databases/ directly.

## Plotting (plotting/, run from that folder)

Python needs numpy, scipy, matplotlib, tqdm (no system env has scipy; make a venv).
- `main.py`: entry point; blocks for each figure are commented in/out. Constants: colors, labels, datasets.
  `SCORE` ("mse" since 2026-12-18; "pairwise" Dec 15-18; DEFAULT_GRID "50x50") sets the convex-hull AND box plots' score:
  "mse" = distance of each record to its true position; "pairwise" = data_loader.pairwise_mse, mean over record
  pairs of (reconstructed distance - true distance)^2: shifts/rotations/reflections cost nothing (the 8 grid
  symmetries uniform leakage cannot separate score the same), a wrong scale does. Convex plot: pairwise_mse of the
  database formed by the per-record centroids / ball centres. Pairwise files get a _pairwise suffix.
  build_box_data(workers=) scores boxes in parallel (pairwise is O(records^2) per database).
- `data_loader.py`: loaders + `procrustes_align`, `calculate_mse` (mean squared Euclidean distance, not /dims),
  `compute_dataset_metrics` (Table II: per-record convex hull over candidates -> centroid / diameter-midpoint
  MSE, divided by dims; since 2026-12-15 the centroid is the MASS centroid = mean over all DBs, centroid="vertices"
  = the old mean of the hull vertices), `load_convex_mse_data(..., grid=, limits_grid=)`.
  It draws CONVEX_SAMPLES = 10000 placements per baseline run since 2026-12-18 (everything else: BASELINE_SAMPLES
  = 1000; LAMa always = its saved DBs, <= 1000).
- `working_rebuttal.py`: prints the rebuttal tables (items 1-5) as markdown; never estimates, prints MISSING.
  Since 2026-11-19 items 2b and 4 use 50x50 only (Even Less / Remin at 1-30% now exist there); item 1b (TV
  noise) is still 15x15, the only grid with noise runs. main.py's convex-hull figure is 50x50 too
  (plot_convex_mse xticks/ylim args; defaults reproduce the 15x15 paper figure).
  Item r5c (printed with r5): the realistic 50x50 TV sweep (p0.3_noise<tv>, attacker unaware) next to the
  noiseless 30% run: #DBs/consistent, true DB pairs outside eps, sym MSE; plus max_dist_err vs eps per TV.
  Box and convex MSE plots (main.py `LAMA_ALIGN`, LAMa only): since 2026-12-24 every LAMa RUN is re-oriented as a
  whole with the grid symmetry closest to LAMa's own 3% run 1 (`(3.0, 1)`; same dataset + distribution, no truth).
  Runs inside a merged file are separated (`lama_run_indices`) and aligned one by one. Missing reference -> first 3%
  run (50x50 cali uniform: run 2), else the 5% run (50x50 highway beta), with an `[ALIGN]` note. If the reference is
  itself mirrored, all runs of that config are. Dec 18-24: gaussian/beta = closest to the TRUTH (`"truth"`, an
  oracle), uniform = closest to the 5% run (`5.0`). `LAMA_ALIGN = {}` = as saved (Rust's `pick_symmetry`, leakage
  only). Why align: 12 of the 36 gaussian/beta runs at 1/2/5% are mirrored although made with the Dec 13 symmetry code.
  Probabilistic tables (2b, 4), box plots and load_convex_mse_data: each method's 'reconstruction space' =
  LAMa's output DBs (<= 1000, as many as the run produced) vs 1000 DBs per baseline from
  data_loader.BASELINE_SPACE = "grid_extended" (DEFAULT since 2026-12-18, user's choice:
  grid_extended_placement_space: reflection, 45-degree rotations, fitted in 0.1, 0.2, ..., 2.5 x the grid side (EXT_SCALES; up to 2.0 until 2026-12-20) (aspect
  kept), shifts 0..N-1 right and up from the lower-left corner ONLY (user's choice, later on 2026-12-18: biased to the
  upper-right; before, either edge per axis, -98..149); kept WHOLE if >= 1 record is on the grid, so off-grid
  coordinates occur, 1..174 at 50x50). Dec 15-18 the default was "grid" (grid_placement_space, see
  "old grid_placement_space" below; working_rebuttal --baseline-space grid). Until 2026-12-15 the default was
  data_loader.fit_placement_space (baseline_space(space="fit"), working_rebuttal --baseline-space fit): raw embedding, random horizontal flip (+ 180 degrees = vertical flip, so none
  separately), rotation 0, 10, ..., 350 (10-degree steps since 2026-12-10;
  1-degree steps gave practically the same numbers), shift = pushed 0..N-1 cells from
  a random grid corner; the scale is NOT drawn on its own, it is the largest that still fits after the shift
  ("selected as part of the shift": a push of N-1 both ways = a 1 x 1 box; median box side ~15 at 50x50).
  Why: with an independent scale draw (old grid_placement_space, uniform over all on-grid placements, w, h =
  1..N independent; still space="uniform" / --baseline-space grid) the space is mostly shrunken copies, and a
  copy at scale s in a wrong orientation scores ~(1 + s^2) C under per-DB MSE (C = all records at the grid
  centre), so shrinking alone beat LAMa's true-scale mirror images (~2C each) under uniform. Uniform 1/2/5%
  medians (Dec 9): old space ~1.5-1.8C (drink ~2.1C), fit space 1.9-2.5C (drink ~3.1C), LAMa in all 8 images
  2.0C. Making box sizes equally likely (w, h first) did NOT help (~1.6C). No plaintext used. Seeded per
  config (crc32 of the config name; before 2026-12-10 every config got the SAME seed, because
  int.from_bytes(name, "little") % 2**32 kept only the first 4 characters "50x5"). Columns: mean MSE
  (not /dims), hull centroid, hull diameter, mass centroid (mean position over all DBs) MSE (all three /dims),
  plus a "Does LAMa win?" summary. working_rebuttal.py --baseline-space boxes|sweep = the older spaces;
  --datasets/--dists filter. Box-plot JSON: build_box_data -> figures/box/<db>_50x50_mse_distribution_boxplot.json.
  LEGACY: generate_sampled_reconstructions (paper's Table II) sweeps the RAW embedding (Remin ~ +-15, Even
  Less ~ +-1, not on the grid), so its baseline numbers were the distance of the truth to the origin
  (flat, identical lines: e.g. Amsterdam 682 at every query %). Only used by --original-sweep now.
  Item 2 alignment for baselines: bbox -> [1,N]^2, round, 8 orientations. Note: with 8 symmetric candidates
  the hull centroid/diameter midpoint is always the grid centre, so baseline eps no longer depends on method.
- `falzon.py`: Falzon et al.'s output E(D) built from the true DB (4 * 2^r databases, r reflectable
  components; r = 1 for all six datasets at 50x50). Not a re-run of their attack; no single best guess.
  `plot_falzon_guarantees.py` reuses LAMa's histogram for gaussian/beta in the "Without Guarantees" panels.
- `print_noise_table.py`: TV-noise tables (15x15, p=1, exact frequencies, one run per cell, noise seed 1337).
- `plot_histograms.py`: 50x50, 100% queries. Baselines = EVERY distinct placement of `HIST_SPACE` (not 1000 draws):
  "grid_extended" since 2026-12-18 (data_loader.grid_extended_placement_mses, 1M placements right / up, ~790-860K distinct with
  >= 1 record on the grid, MSE up to ~20K); before: "fit" (fit_placement_mses, MSE up to ~2.2K; still in HIST_SPACES).
  Cached JSONs whose `_meta` differs are rebuilt.
- Others: grid-vs-MSE, box plots, histograms, running time, spatial reconstructions (names say what).
