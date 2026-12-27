//! Min-error LAMa in the sampled setting at t = 2 WITHOUT materialising the t = 2 tables.
//!
//! `CpModel::min_error_lns` needs every t = 2 table in memory (and a HashMap copy of it). That is
//! O(n^2 * |C|^2) rows: 1.4 billion for Shanghai at 50x50 / 30% queries, which OOMs at 240 GB, and
//! far more at 1-5% queries or in higher dimensions. Every row of those tables is just
//! `validate_candidate(pair, values)`, so this module runs the SAME search (LAMa t = 1 step, then
//! LNS steps that free a violated pair plus random records and re-solve them in Pumpkin) but asks
//! `validate_candidate` for a pair's cost when it needs it. Memory is O(n * |C|).
//!
//! Differences to `min_error_lns`, all on the search side (what counts as a valid database is
//! unchanged: every record's value in its t = 1 table, every pair within epsilon):
//!   * the t = 1 start is solved once and shared by every restart (it was recomputed identically
//!     per restart before, the Pumpkin brancher is deterministic);
//!   * a pair with BOTH records freed keeps at most `max_rows_per_pair` lowest-cost rows in the
//!     Pumpkin model (at 1% queries a pair can have ~10^5 valid rows);
//!   * an optional wall-clock deadline, after which restarts stop and report what they have;
//!   * with a deadline, a restart that is still outside epsilon after `steps_per_restart` steps is
//!     abandoned once it has gone `stall_steps` steps without improving, and new restarts (fresh seeds,
//!     past `restarts` if needed) keep starting until the deadline or `target_outputs` databases.
//!     Restarts that reach consistency are never abandoned (phase 2 is unchanged);
//!   * if Pumpkin finds no t = 1 start within --start-secs (60 s), `start_failed` is set and main.rs reruns the whole
//!     pipeline (new query sample) instead of giving up.

use crate::LAMA::mini_solver::{CpModel, ScoredReconstruction};
use log::{debug, info, warn};
use pumpkin_solver::conflict_resolvers::resolvers::ResolutionResolver;
use pumpkin_solver::core::predicate;
use pumpkin_solver::core::predicates::Predicate;
use pumpkin_solver::core::results::{ProblemSolution, SatisfactionResultUnderAssumptions};
use pumpkin_solver::core::options::SolverOptions;
use pumpkin_solver::core::termination::{TerminationCondition, TimeBudget};
use rand_pumpkin::SeedableRng as _;
use pumpkin_solver::core::variables::{DomainId, TransformableVariable};
use pumpkin_solver::{all_different, equals, Solver as PumpkinSolver};
use rand::seq::SliceRandom;
use rand::{Rng, SeedableRng};
use rayon::prelude::*;
use rustc_hash::FxHashMap;
use std::collections::{BTreeSet, HashSet};
use std::sync::atomic::{AtomicBool, AtomicI64, AtomicUsize, Ordering};
use std::sync::Mutex;
use std::time::{Duration, Instant};

#[cfg(feature = "ortools")]
#[path = "ortools_start.rs"]
mod ortools_start;

pub type Validator<'a> = dyn Fn(&[i64], &[i64]) -> (bool, f64) + Sync + 'a;
pub type ObservedFn<'a> = dyn Fn(&[i64]) -> f64 + Sync + 'a;
pub type ExpectedFn<'a> = dyn Fn(&[i64]) -> f64 + Sync + 'a;

/// Search budget. Defaults match `CpModel::sampled_reconstructions`.
#[derive(Clone, Debug)]
pub struct LnsConfig {
    pub restarts: usize,
    pub steps_per_restart: usize,
    pub neighbourhood_size: usize,
    pub time_per_neighbourhood: Duration,
    pub max_rows_per_pair: usize,
    /// How many distinct databases to output (see `sample_neighbour`)
    pub target_outputs: usize,
    pub deadline: Option<Instant>,
    /// With a deadline: abandon a still-inconsistent restart after this many steps without improving
    pub stall_steps: usize,
    /// A restart at most this many pairs outside epsilon gets 4x stall_steps (it is close to consistent)
    pub near_pairs: i64,
    /// Time Pumpkin gets for the t = 1 start (all-different over the t = 1 tables) before a pipeline restart
    pub start_secs: f64,
    /// All-different-only start solves run in parallel, each its own Pumpkin model and seed (0 = as many
    /// as fit in memory, see `feasible_start`)
    pub start_solves: usize,
    /// Memory limit (GB) for start_solves = 0; 0 = the job's cgroup limit
    pub start_mem_gb: f64,
    /// Symmetries of the grid as value permutations (`perm[v]` = image of plaintext value v), identity left
    /// out. After the search the output is moved to whichever orientation scores best under the search's
    /// own objective (see `pick_symmetry`). Empty = off.
    pub value_symmetries: Vec<Vec<i64>>,
    /// Grid coordinates of every plaintext value (`value_coords[v]`), used by `pick_symmetry` to tell which
    /// orientation an output database is in. Needed when value_symmetries is not empty.
    pub value_coords: Vec<Vec<i64>>,
    /// Wall-clock budget of `pick_symmetry` in seconds (half polishing the images, half collecting outputs)
    pub symmetry_secs: f64,
    /// Once at least one consistent DB is in the pool, stop LNS early if no new distinct consistent DB
    /// is added for this many seconds (0 = disabled). Avoids burning the full deadline on rigid datasets
    /// that have fewer than `target_outputs` consistent DBs.
    pub pool_stall_secs: f64,
    /// Once at least one consistent DB is in the pool, stop LNS early if this many consecutive
    /// consistent restarts add 0 new distinct DBs (0 = disabled).
    pub pool_stall_restarts: usize,
    /// Phase 1 "go with the winners": every this many steps, a still-inconsistent restart that is well
    /// behind the best restart so far (more than 1.1 x its pairs outside epsilon + 2) continues from a copy
    /// of the best one, with its own random seed, as long as that best is itself still inconsistent. Every
    /// 4th restart (id % 4 == 0) never copies, so some independent searches remain. 0 = off
    /// (every restart searches alone, the behaviour before 2026-12-25).
    pub elite_every: usize,
    /// Phase 1: fill the freed records beyond the violated pair with records that are themselves in a
    /// pair outside epsilon with one of the two (then any violated record, then random), instead of
    /// random records. Opt-in (--lns-related-fill): on the tight 2D datasets (few free cells) restarts got
    /// stuck 1-9 pairs short with it (hopper, Dec 25: 1-5 of 6 runs per dataset missed consistency in 60 s,
    /// none without it); on the 6x6x6 grid (many free cells) it was the fastest. false = random.
    pub related_fill: bool,
    /// Epsilon of validate (for the OR-Tools start's tightened levels; 0 = unknown)
    pub eps: f64,
    /// Number of sampled queries `m` (for Bernstein per-pair/record scaling in OR-Tools; 0 = unknown)
    pub num_queries: usize,
    /// Start from OR-Tools CP-SAT instead of Pumpkin (--ortools-start, needs `--features ortools`; see
    /// ortools_start.rs). Falls back to the Pumpkin start if CP-SAT finds nothing
    pub ortools_start: bool,
    /// Use Bernstein variance-scaled tightness caps (`z * sqrt(p*(1-p)/m) + z^2/m`) instead of flat
    /// `f * eps` levels. Default on; `--no-ortools-bernstein` disables it.
    pub ortools_bernstein: bool,
    /// Bernstein z-score ladder (ascending; `f64::INFINITY` = exact full `eps`)
    pub ortools_z_levels: Vec<f64>,
    /// Flat tightness levels f (ascending) used when `ortools_bernstein` is false
    pub ortools_levels: Vec<f64>,
    /// Sparse backbone degree `K` (MWST union top-K highest observed-probability pairs per record)
    pub ortools_backbone_k: usize,
    /// Wall-clock budget of the OR-Tools start (all levels), and of one level
    pub ortools_secs: f64,
    pub ortools_level_secs: f64,
    /// 2-step optimize-then-enumerate budget in seconds (0 = skip opt and enumerate feasibility directly)
    pub ortools_opt_secs: f64,
    /// Upper bound multiplier on rounded optimal cost when enumerating near-optimal DBs (default 1.15)
    pub ortools_opt_margin: f64,
}

impl Default for LnsConfig {
    fn default() -> Self {
        Self {
            restarts: 64,
            steps_per_restart: 1500,
            neighbourhood_size: 4,
            time_per_neighbourhood: Duration::from_millis(250),
            max_rows_per_pair: 1_000,
            target_outputs: 1000,
            deadline: None,
            stall_steps: 5000,
            near_pairs: 20,
            start_secs: 60.0,
            start_solves: 0,
            start_mem_gb: 0.0,
            value_symmetries: Vec::new(),
            value_coords: Vec::new(),
            symmetry_secs: 600.0,
            pool_stall_secs: 120.0,
            pool_stall_restarts: 8,
            elite_every: 100,
            related_fill: false,
            eps: 0.0,
            num_queries: 0,
            ortools_start: false,
            ortools_bernstein: true,
            ortools_z_levels: vec![1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 7.0, f64::INFINITY],
            ortools_levels: vec![0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.65, 0.8, 1.0],
            ortools_backbone_k: 8,
            ortools_secs: 900.0,
            ortools_level_secs: 300.0,
            ortools_opt_secs: 120.0,
            ortools_opt_margin: 1.15,
        }
    }
}

/// What the search found, plus how the TRUE database scores under the same objective.
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize, Default)]
pub struct LnsSummary {
    /// Databases written to the reconstruction file (sorted by total error, lowest first)
    pub returned: usize,
    pub target_outputs: usize,
    /// Restarts that reached a fully consistent database and then sampled around it
    pub restarts_consistent: usize,
    /// Of the restarts' final databases: how many have every pair within epsilon
    pub fully_consistent: usize,
    /// false = no restart reached a database with every pair within epsilon, so the output is the
    /// lowest-error databases found (NOT valid LAMa solutions)
    pub output_is_consistent: bool,
    pub best_total_error: i64,
    pub best_pairs_outside: i64,
    /// Same objective evaluated on the true database
    pub true_db_total_error: i64,
    pub true_db_pairs_outside: usize,
    /// true database missing from some record's t = 1 table (it could never be found)
    pub true_db_t1_missing: usize,
    pub true_db_in_output: bool,
    pub restarts_finished: usize,
    /// Restarts given up while still outside epsilon (no improvement in stall_steps steps)
    #[serde(default)]
    pub restarts_abandoned: usize,
    /// Pumpkin found no t = 1 start within --start-secs (the pipeline is then restarted from scratch)
    #[serde(default)]
    pub start_failed: bool,
    /// Which run of the whole pipeline produced this result (1 = first; >1 after start failures)
    #[serde(default)]
    pub pipeline_attempt: usize,
    /// For information only (uses the TRUE database; never used to choose or keep results):
    /// per record, squared distance between its true point and the mean of its reconstructions,
    /// averaged over records. No alignment (LAMa outputs are in the true frame).
    #[serde(default)]
    pub centroid_mse: Option<f64>,
    /// For information only: per-database MSE (mean squared distance to the truth), averaged over databases
    #[serde(default)]
    pub mean_db_mse: Option<f64>,
    /// For information only: MSE of database 0 (the lowest-error output)
    #[serde(default)]
    pub first_db_mse: Option<f64>,
    pub lns_steps: usize,
    pub hit_deadline: bool,
    /// true = LNS stopped early once consistent DBs were found and the pool stopped growing
    #[serde(default)]
    pub pool_saturated: bool,
    pub lns_seconds: f64,
    /// Seconds after the LNS began (t = 1 start solve included) at which the first restart reached a
    /// fully consistent database (None = none did). run_me.sh's time limits are sized from this.
    #[serde(default)]
    pub first_consistent_secs: Option<f64>,
    /// How often a restart continued from a copy of the best restart (LnsConfig::elite_every; 0 = never)
    #[serde(default)]
    pub elite_copies: usize,
    /// OR-Tools start (--ortools-start): the tightness level f of the start (None = Pumpkin start), the
    /// seconds it took (optimise step included), one line per level tried
    #[serde(default)]
    pub ortools_level: Option<f64>,
    #[serde(default)]
    pub ortools_secs: f64,
    #[serde(default)]
    pub ortools_log: Vec<String>,
    pub max_rows_per_pair: usize,
    /// Symmetry pick (`pick_symmetry`, attacker-side only): number of grid images tried (0 = off), the
    /// polished total error of the lowest-error output in each orientation (index 0 = as found, then the
    /// images in value_symmetries order), which one won (0 = the orientation the search found), how many
    /// output databases were dropped for being in another orientation, how many new ones were collected
    /// around the winner, and how long it took
    #[serde(default)]
    pub symmetry_images: usize,
    #[serde(default)]
    pub symmetry_polished_errors: Vec<i64>,
    #[serde(default)]
    pub symmetry_chosen: usize,
    #[serde(default)]
    pub symmetry_dropped: usize,
    #[serde(default)]
    pub symmetry_added: usize,
    #[serde(default)]
    pub symmetry_seconds: f64,
}

pub struct PairLns<'a> {
    n: usize,
    /// var index -> encrypted record (its true value; what validate_candidate is keyed on)
    enc: Vec<i64>,
    /// var index -> values its t = 1 table allows
    candidates: Vec<Vec<i64>>,
    t1_cost: Vec<FxHashMap<i64, i64>>,
    validate: &'a Validator<'a>,
    observed: Option<&'a ObservedFn<'a>>,
    expected: Option<&'a ExpectedFn<'a>>,
}

impl<'a> PairLns<'a> {
    pub const OUTSIDE_EPSILON: i64 = CpModel::OUTSIDE_EPSILON;

    /// `t1_model`: the model after `Translator::process_t1` (one singleton table per record).
    /// `enc_of_var[v]`: the encrypted record held by solver variable v.
    pub fn new(t1_model: &CpModel, enc_of_var: Vec<i64>, largest_val: i64, validate: &'a Validator<'a>) -> Self {
        let n = enc_of_var.len();
        let mut candidates: Vec<Vec<i64>> = vec![Vec::new(); n];
        let mut t1_cost: Vec<FxHashMap<i64, i64>> = vec![FxHashMap::default(); n];
        for tc in &t1_model.table_constraints {
            if let [var] = tc.vars[..] {
                for (row, &cost) in tc.values.iter().zip(&tc.costs) {
                    candidates[var].push(row[0]);
                    t1_cost[var].insert(row[0], cost);
                }
            }
        }
        for var in 0..n {
            if candidates[var].is_empty() {
                // Same fallback as min_error_lns: no t = 1 table -> the whole domain, cost 0
                warn!("Record {} has no t = 1 candidates, using the whole domain", enc_of_var[var]);
                candidates[var] = (0..=largest_val).collect();
                t1_cost[var] = candidates[var].iter().map(|&v| (v, 0)).collect();
            }
            candidates[var].sort_unstable();
            candidates[var].dedup();
        }
        Self { n, enc: enc_of_var, candidates, t1_cost, validate, observed: None, expected: None }
    }

    /// Attach observed enclosing-probability lookup (enables sparse backbone + Bernstein scaling in OR-Tools).
    pub fn with_observed(mut self, observed: &'a ObservedFn<'a>) -> Self {
        self.observed = Some(observed);
        self
    }

    /// Attach expected enclosing-probability lookup (enables exact distribution symmetry breaking in OR-Tools).
    pub fn with_expected(mut self, expected: &'a ExpectedFn<'a>) -> Self {
        self.expected = Some(expected);
        self
    }

    #[cfg_attr(not(feature = "ortools"), allow(dead_code))]
    pub(super) fn obs_prob(&self, enc_tuple: &[i64]) -> Option<f64> {
        self.observed.map(|f| f(enc_tuple))
    }

    #[cfg_attr(not(feature = "ortools"), allow(dead_code))]
    pub(super) fn exp_prob(&self, vals: &[i64]) -> Option<f64> {
        self.expected.map(|f| f(vals))
    }

    fn cost_of(err: f64) -> i64 {
        // Same scale as Translator (prob.powf(2.0) * CpModel::COST_SCALE)
        (err.powf(2.0) * CpModel::COST_SCALE).round() as i64
    }

    /// Cost of the pair (i, j) holding values (a, b), None if outside epsilon (or a == b).
    #[inline]
    fn pair_cost(&self, i: usize, j: usize, a: i64, b: i64) -> Option<i64> {
        if a == b {
            return None;
        }
        let (ok, err) = (self.validate)(&[self.enc[i], self.enc[j]], &[a, b]);
        ok.then(|| Self::cost_of(err))
    }

    #[inline]
    fn t1(&self, var: usize, value: i64) -> i64 {
        *self.t1_cost[var].get(&value).unwrap_or(&Self::OUTSIDE_EPSILON)
    }

    /// (total error, pairs outside epsilon per var) of a full database.
    fn score(&self, assignment: &[i64]) -> (i64, Vec<usize>) {
        let per_var: Vec<(i64, Vec<usize>)> = (0..self.n)
            .into_par_iter()
            .map(|i| {
                let mut err = self.t1(i, assignment[i]);
                let mut outside = Vec::new();
                for j in (i + 1)..self.n {
                    match self.pair_cost(i, j, assignment[i], assignment[j]) {
                        Some(c) => err += c,
                        None => {
                            err += Self::OUTSIDE_EPSILON;
                            outside.push(j);
                        }
                    }
                }
                (err, outside)
            })
            .collect();
        let mut viol = vec![0usize; self.n];
        let mut total = 0;
        for (i, (err, outside)) in per_var.into_iter().enumerate() {
            total += err;
            viol[i] += outside.len();
            for j in outside {
                viol[j] += 1;
            }
        }
        (total, viol)
    }

    /// Logs how hard the t = 1 start (all-different over the t = 1 tables) looks, so a failed start solve
    /// can be told apart from an impossible one. The greedy pass is a DIAGNOSTIC only: its assignment is
    /// never used as a start (every solve stays a Pumpkin solve).
    fn log_start_diagnostics(&self, truth_is_valid_start: bool) {
        let mut sizes: Vec<usize> = self.candidates.iter().map(|c| c.len()).collect();
        sizes.sort_unstable();
        let pct = |q: f64| sizes[((sizes.len() - 1) as f64 * q).round() as usize];
        let mut owners: FxHashMap<i64, usize> = FxHashMap::default();
        for c in &self.candidates {
            for &x in c {
                *owners.entry(x).or_insert(0) += 1;
            }
        }
        // values that are the ONLY candidate of 2+ records: an immediate contradiction
        let mut sole: FxHashMap<i64, usize> = FxHashMap::default();
        for c in self.candidates.iter().filter(|c| c.len() == 1) {
            *sole.entry(c[0]).or_insert(0) += 1;
        }
        let sole_clashes = sole.values().filter(|&&k| k > 1).count();
        // greedy: most constrained record first, its cheapest free value
        let mut order: Vec<usize> = (0..self.n).collect();
        order.sort_by_key(|&v| self.candidates[v].len());
        let mut used: HashSet<i64> = HashSet::new();
        let mut placed = 0usize;
        for &v in &order {
            let best = self.candidates[v]
                .iter()
                .filter(|x| !used.contains(x))
                .min_by_key(|x| self.t1_cost[v].get(x).copied().unwrap_or(i64::MAX));
            if let Some(&x) = best {
                used.insert(x);
                placed += 1;
            }
        }
        info!(
            "t = 1 start diagnostics: {} records, {} distinct candidate values (slack {}), candidates per record \
             min {} / p10 {} / median {} / p90 {} / max {}, {} records with 1 candidate, {} with <= 3; \
             values that are the sole candidate of 2+ records: {}; a start exists: {}; greedy (diagnostic only) \
             places {} of {} records ({} short)",
            self.n,
            owners.len(),
            owners.len() as i64 - self.n as i64,
            pct(0.0),
            pct(0.1),
            pct(0.5),
            pct(0.9),
            pct(1.0),
            sizes.iter().filter(|&&k| k == 1).count(),
            sizes.iter().filter(|&&k| k <= 3).count(),
            sole_clashes,
            if truth_is_valid_start { "YES (the true DB is one)" } else if sole_clashes > 0 { "NO" } else { "unknown" },
            placed,
            self.n,
            self.n - placed
        );
    }

    pub fn run(&self, cfg: &LnsConfig) -> (Vec<ScoredReconstruction>, LnsSummary) {
        let started = Instant::now();
        let mut summary =
            LnsSummary { max_rows_per_pair: cfg.max_rows_per_pair, target_outputs: cfg.target_outputs, ..Default::default() };

        // How the true database scores: is it a valid LAMa solution at all?
        let truth: Vec<i64> = self.enc.clone();
        summary.true_db_t1_missing = (0..self.n).filter(|&v| !self.t1_cost[v].contains_key(&truth[v])).count();
        let (true_err, true_viol) = self.score(&truth);
        summary.true_db_total_error = true_err;
        summary.true_db_pairs_outside = true_viol.iter().sum::<usize>() / 2;
        info!(
            "True database: {} pairs outside epsilon, {} records outside their t = 1 table, total error {}",
            summary.true_db_pairs_outside, summary.true_db_t1_missing, true_err
        );

        // 0. OR-Tools sparse-backbone 2-step optimize-then-enumerate (--ortools-start, --features ortools).
        // Returns distinct globally epsilon-consistent DBs sorted by exact total error; if it returns any,
        // skip Pumpkin Phase 1/2 LNS completely (still running pick_symmetry if enabled).
        if let Some(mut out) = self.ortools_start(cfg, &mut summary) {
            summary.first_consistent_secs = Some(started.elapsed().as_secs_f64());
            summary.output_is_consistent = true;
            summary.fully_consistent = out.len();
            summary.best_total_error = out[0].total_error;
            summary.best_pairs_outside = out[0].total_error / Self::OUTSIDE_EPSILON;
            if !cfg.value_symmetries.is_empty() && !out.is_empty() {
                // Do not top up OR-Tools outputs with a full-eps random walk (keeps only the tight level's DBs).
                out = self.pick_symmetry(out, cfg, &mut summary, false);
                summary.output_is_consistent = out[0].total_error < Self::OUTSIDE_EPSILON;
                summary.best_total_error = out[0].total_error;
                summary.best_pairs_outside = out[0].total_error / Self::OUTSIDE_EPSILON;
            }
            summary.returned = out.len();
            summary.true_db_in_output = out.iter().any(|r| r.assignment == truth);
            summary.lns_seconds = started.elapsed().as_secs_f64();
            info!("Pair LNS (OR-Tools): {summary:?}");
            return (out, summary);
        }

        // 1. LAMa t = 1 step, shared by every restart.
        self.log_start_diagnostics(summary.true_db_t1_missing == 0);
        let start_solve = Instant::now();
        let all: Vec<usize> = (0..self.n).collect();
        let empty = vec![-1i64; self.n];
        // First the usual start (all-different + minimise t = 1 error) for up to 60 s; if that finds nothing,
        // a Pumpkin all-different-only solve (no objective) with the rest of --start-secs (at least 60 s).
        // Highway: the objective solve found nothing in 900 s although the problem is easy (see diagnostics).
        let first_secs = cfg.start_secs.min(60.0);
        let start_values = self
            .solve_neighbourhood(&all, &empty, None, Duration::from_secs_f64(first_secs), cfg.max_rows_per_pair, true)
            .or_else(|| {
                let rest = (cfg.start_secs - first_secs).max(60.0);
                info!("t = 1 start: nothing with the error objective in {first_secs} s; trying all-different only for {rest} s");
                let t = Instant::now();
                let found = self.feasible_start(Duration::from_secs_f64(rest), cfg.start_solves, cfg.start_mem_gb);
                match &found {
                    Some(_) => info!("t = 1 start: all-different-only solve found a start in {:.1}s", t.elapsed().as_secs_f64()),
                    None => warn!("t = 1 start: all-different-only solve found nothing in {:.1}s", t.elapsed().as_secs_f64()),
                }
                found
            });
        let Some(start_values) = start_values
        else {
            // The caller restarts the whole pipeline (new query sample) when this is set
            warn!(
                "Pumpkin found no all-different database from the t = 1 tables within {} s (gave up after {:.1}s): \
                 restart needed. See 't = 1 start diagnostics' above: if a start exists, a larger --start-secs can help",
                cfg.start_secs,
                start_solve.elapsed().as_secs_f64()
            );
            summary.start_failed = true;
            summary.lns_seconds = started.elapsed().as_secs_f64();
            return (Vec::new(), summary);
        };
        info!("t = 1 start found {:.1}s after the LNS began", started.elapsed().as_secs_f64());
        let mut start = empty.clone();
        for (var, value) in start_values {
            start[var] = value;
        }
        let (start_err, start_viol) = self.score(&start);
        info!(
            "t = 1 start: {} pairs outside epsilon, starting {} restarts x {} LNS steps",
            start_viol.iter().sum::<usize>() / 2,
            cfg.restarts,
            cfg.steps_per_restart
        );

        let steps_done = AtomicUsize::new(0);
        let restarts_finished = AtomicUsize::new(0);
        let hit_deadline = AtomicBool::new(false);
        let pool_saturated = AtomicBool::new(false);
        let has_consistent = AtomicBool::new(false);
        let last_pool_growth: Mutex<Option<Instant>> = Mutex::new(None);
        let consistent_no_growth = AtomicUsize::new(0);
        let finals: Mutex<BTreeSet<(i64, Vec<i64>)>> = Mutex::new(BTreeSet::new());
        // Every distinct fully consistent database found (phase 2), with its total error
        let pool: Mutex<FxHashMap<Vec<i64>, i64>> = Mutex::new(FxHashMap::default());
        let restarts_consistent = AtomicUsize::new(0);
        let first_consistent: Mutex<Option<f64>> = Mutex::new(None);
        let restarts_abandoned = AtomicUsize::new(0);
        let restarts_started = AtomicUsize::new(0);
        // Best phase-1 state any restart has reached (total, assignment, viol); elite_total mirrors its total
        // so restarts can compare without locking (LnsConfig::elite_every)
        let elite: Mutex<Option<(i64, Vec<i64>, Vec<usize>)>> = Mutex::new(None);
        let elite_total = AtomicI64::new(i64::MAX);
        let elite_copies = AtomicUsize::new(0);
        // Lowest total any restart has reached (logged once a minute), whether or not elite copying is on
        let best_total_seen = AtomicI64::new(start_err);
        // Let a consistent restart walk freely until it fills target_outputs or stalls (150 consecutive
        // attempts without a new distinct DB), instead of capping each restart below target_outputs.
        let max_phase2_attempts = 20 * cfg.target_outputs.max(1);
        let phase2_stall_attempts = 150usize;
        let pb = indicatif::ProgressBar::new((cfg.restarts * cfg.steps_per_restart) as u64);
        let last_log = Mutex::new(Instant::now());

        let record_pool_insert = |db: Vec<i64>, err: i64| -> bool {
            let is_new = pool.lock().unwrap().insert(db, err).is_none();
            if is_new {
                *last_pool_growth.lock().unwrap() = Some(Instant::now());
                has_consistent.store(true, Ordering::Relaxed);
                consistent_no_growth.store(0, Ordering::Relaxed);
            }
            is_new
        };

        let check_pool_saturated = || -> bool {
            if pool_saturated.load(Ordering::Relaxed) {
                return true;
            }
            if cfg.pool_stall_secs > 0.0 && has_consistent.load(Ordering::Relaxed) {
                let timed_out = last_pool_growth
                    .lock()
                    .unwrap()
                    .is_some_and(|t| t.elapsed().as_secs_f64() >= cfg.pool_stall_secs);
                if timed_out {
                    if !pool_saturated.swap(true, Ordering::Relaxed) {
                        info!(
                            "Pool saturated: no new consistent DB found for {:.0}s (pool has {} distinct DBs); stopping LNS early",
                            cfg.pool_stall_secs,
                            pool.lock().unwrap().len()
                        );
                    }
                    return true;
                }
            }
            false
        };

        let run_restart = |restart: usize| {
            let mut rng = rand::rngs::StdRng::seed_from_u64(restart as u64);
            let mut assignment = start.clone();
            let mut viol = start_viol.clone();
            let mut total = start_err;

            let mut step = 0usize;
            let mut steps_since_improvement = 0usize;
            loop {
                if cfg.deadline.is_some_and(|d| Instant::now() >= d) {
                    hit_deadline.store(true, Ordering::Relaxed);
                    break;
                }
                // enough consistent databases already, or consistent pool stopped growing: stop early
                if pool.lock().unwrap().len() >= cfg.target_outputs || check_pool_saturated() {
                    break;
                }
                // steps_per_restart steps; with a deadline, a restart still outside epsilon keeps
                // going until it is consistent or the time runs out
                if step >= cfg.steps_per_restart && (cfg.deadline.is_none() || total < Self::OUTSIDE_EPSILON) {
                    break;
                }
                // ...but one that has stopped improving is abandoned, so a fresh restart gets the thread
                let patience = if total / Self::OUTSIDE_EPSILON <= cfg.near_pairs { 4 * cfg.stall_steps } else { cfg.stall_steps };
                if step >= cfg.steps_per_restart && steps_since_improvement >= patience {
                    restarts_abandoned.fetch_add(1, Ordering::Relaxed);
                    info!(
                        "Restart {restart} abandoned after {step} steps: {} pairs outside epsilon, no improvement in {} steps",
                        total / Self::OUTSIDE_EPSILON,
                        steps_since_improvement
                    );
                    break;
                }
                step += 1;
                steps_since_improvement += 1;
                // Well behind the best restart so far: continue from a copy of it (own seed from here on)
                if cfg.elite_every > 0
                    && restart % 4 != 0
                    && step % cfg.elite_every == 0
                    && total >= Self::OUTSIDE_EPSILON
                {
                    let best = elite_total.load(Ordering::Relaxed);
                    let (mine, theirs) = (total / Self::OUTSIDE_EPSILON, best / Self::OUTSIDE_EPSILON);
                    // never copy a consistent best: the copy would go straight to phase 2 and add only
                    // duplicates (and could trip pool_stall_restarts); phase 2 wants independent databases
                    if best >= Self::OUTSIDE_EPSILON && best < total && mine as f64 > 1.1 * theirs as f64 + 2.0 {
                        if let Some((t, a, v)) = elite.lock().unwrap().clone() {
                            total = t;
                            assignment = a;
                            viol = v;
                            steps_since_improvement = 0;
                            elite_copies.fetch_add(1, Ordering::Relaxed);
                        }
                    }
                }
                let violated_vars: Vec<usize> = (0..self.n).filter(|&v| viol[v] > 0).collect();
                let freed = self.pick_freed(&violated_vars, &viol, &assignment, &mut rng, cfg.neighbourhood_size, cfg.related_fill);

                let before = self.local_error(&freed, &assignment);
                if let Some(new_values) = self.solve_neighbourhood(
                    &freed,
                    &assignment,
                    Some(before.0),
                    cfg.time_per_neighbourhood,
                    cfg.max_rows_per_pair,
                    false,
                ) {
                    let old: Vec<(usize, i64)> = freed.iter().map(|&v| (v, assignment[v])).collect();
                    for (v, value) in new_values {
                        assignment[v] = value;
                    }
                    // Re-score exactly; keep the change only if it is better.
                    let after = self.local_error(&freed, &assignment);
                    if after.0 < before.0 {
                        steps_since_improvement = 0;
                        let was_outside = total >= Self::OUTSIDE_EPSILON;
                        total += after.0 - before.0;
                        best_total_seen.fetch_min(total, Ordering::Relaxed);
                        if was_outside && total < Self::OUTSIDE_EPSILON {
                            info!(
                                "Restart {restart}: every pair within epsilon after {step} steps, {:.0}s after the LNS began",
                                started.elapsed().as_secs_f64()
                            );
                        }
                        for &(i, j) in &before.1 {
                            viol[i] -= 1;
                            viol[j] -= 1;
                        }
                        for &(i, j) in &after.1 {
                            viol[i] += 1;
                            viol[j] += 1;
                        }
                        if cfg.elite_every > 0 && total < elite_total.load(Ordering::Relaxed) {
                            let mut e = elite.lock().unwrap();
                            if total < elite_total.load(Ordering::Relaxed) {
                                *e = Some((total, assignment.clone(), viol.clone()));
                                elite_total.store(total, Ordering::Relaxed);
                            }
                        }
                    } else {
                        for (v, value) in old {
                            assignment[v] = value;
                        }
                    }
                }
                let done = steps_done.fetch_add(1, Ordering::Relaxed) + 1;
                pb.inc(1);
                // Plain log line about once a minute (the progress bar is hidden in slurm logs); run_me.sh status reads it
                let total_steps = cfg.restarts * cfg.steps_per_restart;
                let due = {
                    let mut last = last_log.lock().unwrap();
                    let due = last.elapsed() >= Duration::from_secs(60);
                    if due {
                        *last = Instant::now();
                    }
                    due
                };
                if due {
                    info!(
                        "LNS progress: {done}/{total_steps} steps ({:.0}%), {:.0}s in, this restart has {} pairs outside epsilon, best restart so far {}",
                        100.0 * done as f64 / total_steps as f64,
                        started.elapsed().as_secs_f64(),
                        total / Self::OUTSIDE_EPSILON,
                        best_total_seen.load(Ordering::Relaxed) / Self::OUTSIDE_EPSILON
                    );
                }
            }
            if step > 0 {
                finals.lock().unwrap().insert((total, assignment.clone()));
            }

            // Phase 2: from a fully consistent database, walk to neighbouring fully consistent
            // databases (sample_neighbour) and keep every distinct one, until the pool is full or
            // the walk stalls (no new distinct DB in phase2_stall_attempts consecutive steps).
            if total < Self::OUTSIDE_EPSILON {
                restarts_consistent.fetch_add(1, Ordering::Relaxed);
                let secs = started.elapsed().as_secs_f64();
                {
                    let mut first = first_consistent.lock().unwrap();
                    if first.map_or(true, |f| secs < f) {
                        *first = Some(secs);
                    }
                }
                info!("Restart {restart} reached consistency after {step} steps, {secs:.0}s after the LNS began");
                let mut added_any = record_pool_insert(assignment.clone(), total);
                let mut stale = 0usize;
                for _ in 0..max_phase2_attempts {
                    if pool.lock().unwrap().len() >= cfg.target_outputs
                        || cfg.deadline.is_some_and(|d| Instant::now() >= d)
                        || stale >= phase2_stall_attempts
                    {
                        break;
                    }
                    let mut freed: Vec<usize> = Vec::new();
                    while freed.len() < cfg.neighbourhood_size.min(self.n) {
                        let v = rng.gen_range(0..self.n);
                        if !freed.contains(&v) {
                            freed.push(v);
                        }
                    }
                    let Some(new_values) =
                        self.sample_neighbour(&freed, &assignment, &mut rng, cfg.time_per_neighbourhood, cfg.max_rows_per_pair)
                    else {
                        stale += 1;
                        continue;
                    };
                    let before = self.local_error(&freed, &assignment);
                    let old: Vec<(usize, i64)> = freed.iter().map(|&v| (v, assignment[v])).collect();
                    for (v, value) in new_values {
                        assignment[v] = value;
                    }
                    let after = self.local_error(&freed, &assignment);
                    if after.1.is_empty() {
                        total += after.0 - before.0;
                        if record_pool_insert(assignment.clone(), total) {
                            added_any = true;
                            stale = 0;
                        } else {
                            stale += 1;
                        }
                    } else {
                        // can't happen (every row/value is within epsilon), but never keep an invalid database
                        for (v, value) in old {
                            assignment[v] = value;
                        }
                        stale += 1;
                    }
                }
                if !added_any {
                    let streak = consistent_no_growth.fetch_add(1, Ordering::Relaxed) + 1;
                    if cfg.pool_stall_restarts > 0
                        && streak >= cfg.pool_stall_restarts
                        && !pool_saturated.swap(true, Ordering::Relaxed)
                    {
                        info!(
                            "Pool saturated: {streak} consecutive consistent restarts added no new distinct DBs (pool has {}); stopping LNS early",
                            pool.lock().unwrap().len()
                        );
                    }
                }
            }
            restarts_finished.fetch_add(1, Ordering::Relaxed);
        };
        // One worker per thread pulls restart ids. Without a deadline: exactly cfg.restarts restarts (as
        // before). With one: new restarts keep starting until the deadline, pool saturation, or the pool is full.
        let next_restart = AtomicUsize::new(0);
        (0..rayon::current_num_threads().max(1)).into_par_iter().for_each(|_| loop {
            if pool.lock().unwrap().len() >= cfg.target_outputs
                || check_pool_saturated()
                || cfg.deadline.is_some_and(|d| Instant::now() >= d)
            {
                break;
            }
            let restart = next_restart.fetch_add(1, Ordering::Relaxed);
            if cfg.deadline.is_none() && restart >= cfg.restarts {
                break;
            }
            restarts_started.fetch_add(1, Ordering::Relaxed);
            run_restart(restart);
        });
        pb.finish();
        if cfg.deadline.is_some_and(|d| Instant::now() >= d) {
            hit_deadline.store(true, Ordering::Relaxed);
        }
        // every restart started too late to take a step: report the t = 1 start
        if finals.lock().unwrap().is_empty() {
            finals.lock().unwrap().insert((start_err, start.clone()));
        }

        let finals: Vec<ScoredReconstruction> = finals
            .into_inner()
            .unwrap()
            .into_iter()
            .map(|(total_error, assignment)| ScoredReconstruction { assignment, total_error })
            .collect();

        summary.restarts_finished = restarts_finished.load(Ordering::Relaxed);
        summary.restarts_abandoned = restarts_abandoned.load(Ordering::Relaxed);
        summary.elite_copies = elite_copies.load(Ordering::Relaxed);
        info!(
            "{} restarts started, {} abandoned (stalled), {} reached consistency{}",
            restarts_started.load(Ordering::Relaxed),
            summary.restarts_abandoned,
            restarts_consistent.load(Ordering::Relaxed),
            if pool_saturated.load(Ordering::Relaxed) { " (stopped early: pool saturated)" } else { "" }
        );
        summary.lns_steps = steps_done.load(Ordering::Relaxed);
        summary.hit_deadline = hit_deadline.load(Ordering::Relaxed);
        summary.pool_saturated = pool_saturated.load(Ordering::Relaxed);
        summary.first_consistent_secs = first_consistent.into_inner().unwrap();
        summary.fully_consistent = finals.iter().filter(|r| r.total_error < Self::OUTSIDE_EPSILON).count();
        if let Some(best) = finals.first() {
            summary.best_total_error = best.total_error;
            summary.best_pairs_outside = best.total_error / Self::OUTSIDE_EPSILON;
        }

        summary.restarts_consistent = restarts_consistent.load(Ordering::Relaxed);

        // Valid LAMa solutions only (lowest error first), unless there are none: then the
        // restarts' lowest-error databases, flagged.
        let pool = pool.into_inner().unwrap();
        summary.output_is_consistent = !pool.is_empty();
        let mut out: Vec<ScoredReconstruction> = if summary.output_is_consistent {
            let mut v: Vec<ScoredReconstruction> =
                pool.into_iter().map(|(assignment, total_error)| ScoredReconstruction { assignment, total_error }).collect();
            v.sort_by(|a, b| a.total_error.cmp(&b.total_error).then_with(|| a.assignment.cmp(&b.assignment)));
            v
        } else {
            warn!("No restart reached a database with every pair within epsilon; returning the lowest-error ones");
            finals
        };
        out.truncate(cfg.target_outputs);
        if !cfg.value_symmetries.is_empty() && !out.is_empty() {
            out = self.pick_symmetry(out, cfg, &mut summary, true);
            summary.output_is_consistent = out[0].total_error < Self::OUTSIDE_EPSILON;
            summary.best_total_error = out[0].total_error;
            summary.best_pairs_outside = out[0].total_error / Self::OUTSIDE_EPSILON;
        }
        summary.returned = out.len();
        summary.true_db_in_output = out.iter().any(|r| r.assignment == truth);
        summary.lns_seconds = started.elapsed().as_secs_f64();
        info!("Pair LNS: {summary:?}");
        (out, summary)
    }

    /// Leakage-only orientation fix (`--no-symmetry-pick` turns it off).
    ///
    /// Why: in the sampled setting the grid's mirror images / rotations of a database are often all within
    /// epsilon (the query distribution separates them by less than eps at low query %), and an LNS step
    /// only moves a few records, so a run can converge in a mirror image although the true orientation has
    /// a lower total error. Simply scoring the IMAGE of an output does not work: the output was tuned to
    /// the observed frequencies in its own orientation and its image was not, so the image always scores
    /// worse (Spitz 50x50 gaussian 2%: every output flipped, no raw image better).
    ///
    /// What: the lowest-error output and each of its images (all-different is kept, a symmetry permutes the
    /// values) are POLISHED with the same LNS steps as phase 1, in parallel, for the same budget (half of
    /// symmetry_secs; the as-found database is polished too, so all are compared alike). The orientation
    /// with the lowest polished objective (pairs outside eps first, then error; ties keep the as-found one,
    /// e.g. every image under a uniform distribution) wins. The output is then the old outputs that are in
    /// the winner's orientation (closest, in grid coordinates, to the winner without a symmetry), the
    /// polished winner, and if it is consistent, new distinct consistent databases collected around it with
    /// phase 2's walk (rest of the budget), up to target_outputs. Consistent ones only if there are any.
    /// Never uses the truth.
    fn pick_symmetry(
        &self,
        out: Vec<ScoredReconstruction>,
        cfg: &LnsConfig,
        summary: &mut LnsSummary,
        top_up: bool,
    ) -> Vec<ScoredReconstruction> {
        let t0 = Instant::now();
        let polish_until = t0 + Duration::from_secs_f64(cfg.symmetry_secs / 2.0);
        let end = t0 + Duration::from_secs_f64(cfg.symmetry_secs);
        let d0 = out[0].assignment.clone();
        // Coordinate -> flattened value lookup for attacker-side global translation snapping
        // (lets pick_symmetry escape 1-2+ cell shifted local minima on padded grids, which
        // 4-record LNS neighbourhoods cannot globally translate).
        let coord_to_val: FxHashMap<&[i64], i64> = cfg
            .value_coords
            .iter()
            .enumerate()
            .map(|(v, c)| (c.as_slice(), v as i64))
            .collect();
        // orientation 0 = as found, k = value_symmetries[k - 1]
        let starts: Vec<Vec<i64>> = std::iter::once(d0.clone())
            .chain(cfg.value_symmetries.iter().map(|p| d0.iter().map(|&v| p[v as usize]).collect()))
            .collect();
        let polished: Vec<(i64, Vec<i64>)> = starts
            .into_par_iter()
            .enumerate()
            .map(|(k, a)| {
                let snapped = self.snap_translation(a, &cfg.value_coords, &coord_to_val);
                let (_, p) = self.polish(snapped, cfg, polish_until, 1_000_003 + k as u64);
                let final_a = self.snap_translation(p, &cfg.value_coords, &coord_to_val);
                let err = self.score_total_seq(&final_a);
                (err, final_a)
            })
            .collect();
        summary.symmetry_images = cfg.value_symmetries.len();
        summary.symmetry_polished_errors = polished.iter().map(|p| p.0).collect();
        // strictly better only: a tie keeps orientation 0
        let mut chosen = 0;
        for k in 1..polished.len() {
            if polished[k].0 < polished[chosen].0 {
                chosen = k;
            }
        }
        summary.symmetry_chosen = chosen;
        let (w_err, winner) = polished[chosen].clone();

        // old outputs in the winner's orientation: no symmetry brings them closer to the winner
        let dist = |a: &[i64], b: &[i64]| -> i64 {
            a.iter()
                .zip(b)
                .map(|(&x, &y)| {
                    cfg.value_coords[x as usize].iter().zip(&cfg.value_coords[y as usize]).map(|(p, q)| (p - q) * (p - q)).sum::<i64>()
                })
                .sum()
        };
        let n_old = out.len();
        let mut result: Vec<ScoredReconstruction> = out
            .into_par_iter()
            .filter(|r| {
                let own = dist(&r.assignment, &winner);
                cfg.value_symmetries.iter().all(|p| {
                    let img: Vec<i64> = r.assignment.iter().map(|&v| p[v as usize]).collect();
                    dist(&img, &winner) >= own
                })
            })
            .collect();
        summary.symmetry_dropped = n_old - result.len();
        result.push(ScoredReconstruction { assignment: winner.clone(), total_error: w_err });

        // collect more around the winner (phase 2's walk) if enabled, consistent, and there is room
        let mut seen: HashSet<Vec<i64>> = result.iter().map(|r| r.assignment.clone()).collect();
        let before = seen.len();
        if top_up && w_err < Self::OUTSIDE_EPSILON && seen.len() < cfg.target_outputs {
            let mut rng = rand::rngs::StdRng::seed_from_u64(2_000_003);
            let mut a = winner.clone();
            let mut total = w_err;
            let mut attempts = 0usize;
            let mut stale = 0usize;
            while seen.len() < cfg.target_outputs
                && Instant::now() < end
                && attempts < 50 * cfg.target_outputs
                && stale < 150
            {
                attempts += 1;
                let mut freed: Vec<usize> = Vec::new();
                while freed.len() < cfg.neighbourhood_size.min(self.n) {
                    let v = rng.gen_range(0..self.n);
                    if !freed.contains(&v) {
                        freed.push(v);
                    }
                }
                let Some(new_values) =
                    self.sample_neighbour(&freed, &a, &mut rng, cfg.time_per_neighbourhood, cfg.max_rows_per_pair)
                else {
                    stale += 1;
                    continue;
                };
                let before = self.local_error(&freed, &a);
                let old: Vec<(usize, i64)> = freed.iter().map(|&v| (v, a[v])).collect();
                for (v, value) in new_values {
                    a[v] = value;
                }
                let after = self.local_error(&freed, &a);
                if after.1.is_empty() {
                    total += after.0 - before.0;
                    if seen.insert(a.clone()) {
                        stale = 0;
                        result.push(ScoredReconstruction { assignment: a.clone(), total_error: total });
                    } else {
                        stale += 1;
                    }
                } else {
                    for (v, value) in old {
                        a[v] = value;
                    }
                    stale += 1;
                }
            }
        }
        summary.symmetry_added = seen.len() - before;

        let mut uniq: HashSet<Vec<i64>> = HashSet::new();
        result.retain(|r| uniq.insert(r.assignment.clone()));
        if result.iter().any(|r| r.total_error < Self::OUTSIDE_EPSILON) {
            result.retain(|r| r.total_error < Self::OUTSIDE_EPSILON);
        }
        result.sort_by(|a, b| a.total_error.cmp(&b.total_error).then_with(|| a.assignment.cmp(&b.assignment)));
        result.truncate(cfg.target_outputs);
        summary.symmetry_seconds = t0.elapsed().as_secs_f64();
        info!(
            "Symmetry pick: polished errors per orientation {:?} -> orientation {chosen} ({}); {} outputs dropped \
             (other orientation), {} added around the winner, {} returned, {:.0} s",
            summary.symmetry_polished_errors,
            if chosen == 0 { "as found" } else { "an image" },
            summary.symmetry_dropped,
            summary.symmetry_added,
            result.len(),
            summary.symmetry_seconds
        );
        result
    }

    /// Without the `ortools` feature there is no OR-Tools start (main.rs refuses --ortools-start then)
    #[cfg(not(feature = "ortools"))]
    #[allow(clippy::unused_self)]
    fn ortools_start(&self, _cfg: &LnsConfig, _summary: &mut LnsSummary) -> Option<Vec<ScoredReconstruction>> {
        None
    }

    /// Sequential total error of a full database (used inside parallel symmetry-orientation tasks).
    fn score_total_seq(&self, assignment: &[i64]) -> i64 {
        let mut total = 0i64;
        for i in 0..self.n {
            total += self.t1(i, assignment[i]);
            for j in (i + 1)..self.n {
                total += self
                    .pair_cost(i, j, assignment[i], assignment[j])
                    .unwrap_or(Self::OUTSIDE_EPSILON);
            }
        }
        total
    }

    /// Leakage-only global translation snapping: tries small integer grid shifts `delta` that keep
    /// every record in bounds (preserving all-different) and returns the lowest-error shifted
    /// database under LAMa's own objective. Used by `pick_symmetry` so padded-grid reflections do
    /// not get trapped in 1-2+ cell shifted local minima that 4-record LNS moves cannot translate.
    fn snap_translation(
        &self,
        start: Vec<i64>,
        value_coords: &[Vec<i64>],
        coord_to_val: &FxHashMap<&[i64], i64>,
    ) -> Vec<i64> {
        if value_coords.is_empty() || coord_to_val.is_empty() {
            return start;
        }
        let dims = value_coords[0].len();
        if dims == 0 || dims > 3 {
            return start;
        }

        let try_shift = |base: &[i64], delta: &[i64]| -> Option<Vec<i64>> {
            let mut buf = vec![0i64; dims];
            let mut out = Vec::with_capacity(base.len());
            for &v in base {
                let c = value_coords.get(v as usize)?;
                for d in 0..dims {
                    buf[d] = c[d] + delta[d];
                }
                let &nv = coord_to_val.get(buf.as_slice())?;
                out.push(nv);
            }
            Some(out)
        };

        let mut best_a = start;
        let mut best_err = self.score_total_seq(&best_a);

        // 1. Initial grid search: (-2..=2)^2 in 2D (25 shifts) or (-1..=1)^3 in 3D (27 shifts).
        let radius: i64 = if dims <= 2 { 2 } else { 1 };
        let origin = best_a.clone();
        let mut stack: Vec<Vec<i64>> = vec![vec![]];
        for _ in 0..dims {
            let mut next = Vec::new();
            for prefix in stack {
                for step in -radius..=radius {
                    let mut p = prefix.clone();
                    p.push(step);
                    next.push(p);
                }
            }
            stack = next;
        }
        for delta in &stack {
            if delta.iter().all(|&x| x == 0) {
                continue;
            }
            if let Some(cand) = try_shift(&origin, delta) {
                let err = self.score_total_seq(&cand);
                if err < best_err {
                    best_err = err;
                    best_a = cand;
                }
            }
        }

        // 2. Greedy +/-1 hill-climb for larger shifts (up to 4 extra steps).
        let mut unit_deltas: Vec<Vec<i64>> = vec![vec![]];
        for _ in 0..dims {
            let mut next = Vec::new();
            for prefix in unit_deltas {
                for step in -1i64..=1 {
                    let mut p = prefix.clone();
                    p.push(step);
                    next.push(p);
                }
            }
            unit_deltas = next;
        }
        for _ in 0..4 {
            let mut improved = false;
            let cur = best_a.clone();
            for delta in &unit_deltas {
                if delta.iter().all(|&x| x == 0) {
                    continue;
                }
                if let Some(cand) = try_shift(&cur, delta) {
                    let err = self.score_total_seq(&cand);
                    if err < best_err {
                        best_err = err;
                        best_a = cand;
                        improved = true;
                    }
                }
            }
            if !improved {
                break;
            }
        }

        best_a
    }

    /// Phase 1's LNS steps from `start` until `until`, 3000 steps, or (once every pair is within eps) 300
    /// steps without improving. Returns (total error, assignment). Used by `pick_symmetry`.
    fn polish(&self, start: Vec<i64>, cfg: &LnsConfig, until: Instant, seed: u64) -> (i64, Vec<i64>) {
        let mut rng = rand::rngs::StdRng::seed_from_u64(seed);
        let mut assignment = start;
        let (mut total, mut viol) = self.score(&assignment);
        let mut since = 0usize;
        for _ in 0..3000 {
            if Instant::now() >= until || (total < Self::OUTSIDE_EPSILON && since >= 300) {
                break;
            }
            since += 1;
            let violated_vars: Vec<usize> = (0..self.n)
                .filter(|&v| viol[v] > 0 || !self.t1_cost[v].contains_key(&assignment[v]))
                .collect();
            let mut freed: Vec<usize> = Vec::new();
            if let Some(&v) = violated_vars.choose(&mut rng) {
                let partners: Vec<usize> = (0..self.n)
                    .filter(|&u| u != v && self.pair_cost(v.min(u), v.max(u), assignment[v.min(u)], assignment[v.max(u)]).is_none())
                    .collect();
                freed.push(v);
                if let Some(&u) = partners.choose(&mut rng) {
                    freed.push(u);
                }
            }
            let target = cfg.neighbourhood_size.min(self.n).max(freed.len());
            while freed.len() < target {
                let v = rng.gen_range(0..self.n);
                if !freed.contains(&v) {
                    freed.push(v);
                }
            }
            let before = self.local_error(&freed, &assignment);
            if let Some(new_values) = self.solve_neighbourhood(
                &freed,
                &assignment,
                Some(before.0),
                cfg.time_per_neighbourhood,
                cfg.max_rows_per_pair,
                false,
            ) {
                let old: Vec<(usize, i64)> = freed.iter().map(|&v| (v, assignment[v])).collect();
                for (v, value) in new_values {
                    assignment[v] = value;
                }
                let after = self.local_error(&freed, &assignment);
                if after.0 < before.0 {
                    since = 0;
                    total += after.0 - before.0;
                    for &(i, j) in &before.1 {
                        viol[i] -= 1;
                        viol[j] -= 1;
                    }
                    for &(i, j) in &after.1 {
                        viol[i] += 1;
                        viol[j] += 1;
                    }
                } else {
                    for (v, value) in old {
                        assignment[v] = value;
                    }
                }
            }
        }
        (total, assignment)
    }

    /// Records to free in one phase-1 step: a random violated record v and a random record u it is outside
    /// epsilon with, topped up to `size`. With `related`, first with records in a pair outside epsilon
    /// with v or u, then any violated record, then random; without, random (the old behaviour, with the
    /// same random draws).
    fn pick_freed(
        &self,
        violated_vars: &[usize],
        viol: &[usize],
        assignment: &[i64],
        rng: &mut rand::rngs::StdRng,
        size: usize,
        related: bool,
    ) -> Vec<usize> {
        let outside = |a: usize, b: usize| {
            self.pair_cost(a.min(b), a.max(b), assignment[a.min(b)], assignment[a.max(b)]).is_none()
        };
        let mut freed: Vec<usize> = Vec::new();
        let mut partners: Vec<usize> = Vec::new();
        if let Some(&v) = violated_vars.choose(rng) {
            partners = (0..self.n).filter(|&u| u != v && outside(v, u)).collect();
            freed.push(v);
            if let Some(&u) = partners.choose(rng) {
                freed.push(u);
            }
        }
        let target = size.min(self.n).max(freed.len());
        if related && freed.len() < target {
            let mut pool: Vec<usize> = partners.into_iter().filter(|w| !freed.contains(w)).collect();
            if let [v, u] = freed[..] {
                pool.extend((0..self.n).filter(|&w| w != v && w != u && viol[w] > 0 && outside(u, w)));
            }
            pool.sort_unstable();
            pool.dedup();
            pool.shuffle(rng);
            for w in pool {
                if freed.len() >= target {
                    break;
                }
                freed.push(w);
            }
            // then other violated records (a few tries: they may all be freed already)
            for _ in 0..4 * size {
                if freed.len() >= target {
                    break;
                }
                if let Some(&w) = violated_vars.choose(rng) {
                    if !freed.contains(&w) {
                        freed.push(w);
                    }
                }
            }
        }
        while freed.len() < target {
            let v = rng.gen_range(0..self.n);
            if !freed.contains(&v) {
                freed.push(v);
            }
        }
        freed
    }

    /// Error of every t-tuple touching a freed record (their t = 1 tables and every pair with a
    /// freed record), and the pairs among those that are outside epsilon.
    fn local_error(&self, freed: &[usize], assignment: &[i64]) -> (i64, Vec<(usize, usize)>) {
        let freed_set: HashSet<usize> = freed.iter().copied().collect();
        let mut err = 0;
        let mut outside = Vec::new();
        for &f in freed {
            err += self.t1(f, assignment[f]);
            for u in 0..self.n {
                // a pair with two freed records counts once
                if u == f || (freed_set.contains(&u) && u < f) {
                    continue;
                }
                let (i, j) = (f.min(u), f.max(u));
                match self.pair_cost(i, j, assignment[i], assignment[j]) {
                    Some(c) => err += c,
                    None => {
                        err += Self::OUTSIDE_EPSILON;
                        outside.push((i, j));
                    }
                }
            }
        }
        (err, outside)
    }

    /// Phase 2 step: re-assign the `freed` records to values that are DIFFERENT from their current
    /// ones (at least one record changes) such that every t-tuple touching them stays within
    /// epsilon. `assignment` must be fully consistent; then so is the result. Values are tried in
    /// a random order (each record's domain is shuffled), so repeated calls walk randomly over the
    /// consistent databases near `assignment`. None if there is no such neighbour (or no time).
    fn sample_neighbour(
        &self,
        freed: &[usize],
        assignment: &[i64],
        rng: &mut rand::rngs::StdRng,
        time_limit: Duration,
        max_rows_per_pair: usize,
    ) -> Option<Vec<(usize, i64)>> {
        let freed_set: HashSet<usize> = freed.iter().copied().collect();
        let taken: HashSet<i64> = (0..self.n).filter(|v| !freed_set.contains(v)).map(|v| assignment[v]).collect();

        // Domain of each freed record: t = 1 values, not held by a fixed record, and within epsilon
        // with EVERY fixed record. Shuffled; the Pumpkin variable is an index into it.
        let mut domain_of: FxHashMap<usize, Vec<i64>> = FxHashMap::default();
        for &v in freed {
            let mut d: Vec<i64> = self.candidates[v]
                .iter()
                .copied()
                .filter(|a| !taken.contains(a))
                .filter(|&a| {
                    (0..self.n).filter(|u| *u != v && !freed_set.contains(u)).all(|u| {
                        let (i, j, x, y) = if v < u { (v, u, a, assignment[u]) } else { (u, v, assignment[u], a) };
                        self.pair_cost(i, j, x, y).is_some()
                    })
                })
                .collect();
            if d.is_empty() {
                return None;
            }
            d.shuffle(rng);
            domain_of.insert(v, d);
        }

        let mut solver = PumpkinSolver::default();
        let idx_var: FxHashMap<usize, DomainId> = freed
            .iter()
            .map(|&v| (v, solver.new_bounded_integer(0, domain_of[&v].len() as i32 - 1)))
            .collect();
        let pos = |v: usize, value: i64| domain_of[&v].iter().position(|&x| x == value).map(|p| p as i32);

        // all-different on the values: no two freed records may take the same value
        let tag = solver.new_constraint_tag();
        for (x, &f) in freed.iter().enumerate() {
            for &g in &freed[x + 1..] {
                for (pf, &a) in domain_of[&f].iter().enumerate() {
                    if let Some(pg) = pos(g, a) {
                        solver
                            .add_clause(vec![predicate![idx_var[&f] != pf as i32], predicate![idx_var[&g] != pg]], tag)
                            .ok()?;
                    }
                }
            }
        }
        // Each pair of freed records takes one of its within-epsilon rows (lowest cost first if capped)
        for (x, &f) in freed.iter().enumerate() {
            for &g in &freed[x + 1..] {
                let (i, j) = (f.min(g), f.max(g));
                let mut rows: Vec<(i32, i32, i64)> = Vec::new();
                for (pi, &a) in domain_of[&i].iter().enumerate() {
                    for (pj, &b) in domain_of[&j].iter().enumerate() {
                        if let Some(c) = self.pair_cost(i, j, a, b) {
                            rows.push((pi as i32, pj as i32, c));
                        }
                    }
                }
                if rows.is_empty() {
                    return None;
                }
                if rows.len() > max_rows_per_pair {
                    rows.select_nth_unstable_by_key(max_rows_per_pair, |r| r.2);
                    rows.truncate(max_rows_per_pair);
                }
                let mut chosen = Vec::with_capacity(rows.len());
                for &(pi, pj, _) in &rows {
                    let row = solver.new_literal();
                    solver.add_clause(vec![row.get_false_predicate(), predicate![idx_var[&i] == pi]], tag).ok()?;
                    solver.add_clause(vec![row.get_false_predicate(), predicate![idx_var[&j] == pj]], tag).ok()?;
                    chosen.push(row.get_true_predicate());
                }
                solver.add_clause(chosen, tag).ok()?;
            }
        }
        // ... and it is not the current database
        let mut differs = Vec::new();
        for &v in freed {
            if let Some(p) = pos(v, assignment[v]) {
                differs.push(predicate![idx_var[&v] != p]);
            } else {
                return None; // current value not in the domain: assignment wasn't consistent
            }
        }
        solver.add_clause(differs, tag).ok()?;

        let mut brancher = solver.default_brancher();
        let mut resolver = ResolutionResolver::default();
        let mut termination = TimeBudget::starting_now(time_limit);
        let result = match solver.satisfy_under_assumptions(&mut brancher, &mut termination, &mut resolver, &[]) {
            SatisfactionResultUnderAssumptions::Satisfiable(found) => {
                let s = found.solution();
                Some(freed.iter().map(|&v| (v, domain_of[&v][s.get_integer_value(idx_var[&v]) as usize])).collect())
            }
            _ => None,
        };
        result
    }

    /// Pumpkin solve of the t = 1 tables + all-different only (no objective): any database where every
    /// record takes one of its t = 1 values. Fallback start when the objective solve finds nothing.
    ///
    /// Pumpkin is single-threaded, so this runs a portfolio: `solves` independent Pumpkin models (each its
    /// own seed, which drives the default brancher's random fallback choices), and the first start found
    /// stops the others. Solve 0 has Pumpkin's default seed (42), i.e. it is the old single solve. Each
    /// model costs memory, so with `solves` = 0 the count is sized from the memory: solve 0 builds its model
    /// alone, the growth of the process RSS is the size of one model, and
    /// count = min(threads, (limit x 0.85 - RSS) / (1.5 x model)). A watchdog stops the newest running
    /// solve whenever RSS passes 92% of the limit (learned clauses grow during the search).
    fn feasible_start(&self, time_limit: Duration, solves: usize, mem_gb: f64) -> Option<Vec<(usize, i64)>> {
        if self.candidates.iter().any(|c| c.is_empty()) {
            return None;
        }
        let threads = rayon::current_num_threads().max(1);
        let limit = if mem_gb > 0.0 { Some((mem_gb * 1e9) as u64) } else { memory_limit_bytes() };
        let found: Mutex<Option<Vec<(usize, i64)>>> = Mutex::new(None);
        let stop_all = AtomicBool::new(false);
        let stops: Vec<AtomicBool> = (0..threads.max(solves)).map(|_| AtomicBool::new(false)).collect();
        let (built_tx, built_rx) = std::sync::mpsc::channel::<u64>();
        let started = Instant::now();

        std::thread::scope(|scope| {
            let worker = |k: usize, built: Option<std::sync::mpsc::Sender<u64>>| {
                let found = &found;
                let stop_all = &stop_all;
                let stop_me = &stops[k];
                move || {
                    let rss_before = rss_bytes();
                    let mut options = SolverOptions::default();
                    options.random_generator = rand_pumpkin::rngs::SmallRng::seed_from_u64(42 + k as u64);
                    let mut solver = PumpkinSolver::with_options(options);
                    let vars: Vec<DomainId> = (0..self.n)
                        .map(|v| solver.new_sparse_integer(self.candidates[v].iter().map(|&x| x as i32).collect::<Vec<_>>()))
                        .collect();
                    let tag = solver.new_constraint_tag();
                    let posted = solver.add_constraint(all_different(vars.clone(), tag)).post().is_ok();
                    if let Some(tx) = built {
                        let _ = tx.send(rss_bytes().saturating_sub(rss_before));
                    }
                    if !posted {
                        return;
                    }
                    let mut brancher = solver.default_brancher();
                    let mut resolver = ResolutionResolver::default();
                    let mut termination = StopOrTime {
                        budget: TimeBudget::starting_now(time_limit.saturating_sub(started.elapsed())),
                        stop_all,
                        stop_me,
                    };
                    let result = match solver.satisfy_under_assumptions(&mut brancher, &mut termination, &mut resolver, &[]) {
                        SatisfactionResultUnderAssumptions::Satisfiable(sol) => {
                            let s = sol.solution();
                            Some((0..self.n).map(|v| (v, s.get_integer_value(vars[v]) as i64)).collect::<Vec<(usize, i64)>>())
                        }
                        _ => None,
                    };
                    if let Some(values) = result {
                        let mut f = found.lock().unwrap();
                        if f.is_none() {
                            info!("t = 1 start: parallel start solve {k} found a start");
                            *f = Some(values);
                        }
                        stop_all.store(true, Ordering::SeqCst);
                    }
                }
            };

            // solve 0 builds its model alone, so the RSS growth is the size of one model
            let rss0 = rss_bytes();
            scope.spawn(worker(0, Some(built_tx)));
            let model = built_rx.recv().unwrap_or(0);
            let rss_now = rss_bytes();
            let count = if solves > 0 {
                solves
            } else {
                match limit {
                    Some(l) if model > 0 => {
                        let free = (l as f64 * 0.85 - rss_now as f64).max(0.0);
                        (1 + (free / (1.5 * model as f64)) as usize).min(threads)
                    }
                    _ => 1,
                }
            };
            let gb = |b: u64| b as f64 / 1e9;
            info!(
                "t = 1 start: {count} parallel all-different-only Pumpkin solves (one model = {:.1} GB, RSS {:.1} GB before the \
                 model, {:.1} GB after, memory limit {}, {threads} threads, --start-solves {solves})",
                gb(model),
                gb(rss0),
                gb(rss_now),
                limit.map_or("unknown".to_string(), |l| format!("{:.1} GB", gb(l)))
            );
            for k in 1..count.min(stops.len()) {
                if stop_all.load(Ordering::SeqCst) {
                    break;
                }
                scope.spawn(worker(k, None));
            }
            let count = count.min(stops.len());

            // watchdog: stop the newest running solve while RSS is above 92% of the limit
            if let Some(l) = limit {
                let (stop_all, stops) = (&stop_all, &stops);
                scope.spawn(move || {
                    let mut next_victim = count;
                    let mut ticks = 0u64;
                    while !stop_all.load(Ordering::SeqCst) && started.elapsed() < time_limit {
                        // wake every second so the start is not held up once a solve found one; RSS every 10 s
                        std::thread::sleep(Duration::from_secs(1));
                        ticks += 1;
                        if ticks % 10 != 0 {
                            continue;
                        }
                        let rss = rss_bytes();
                        if rss as f64 > 0.92 * l as f64 && next_victim > 1 {
                            next_victim -= 1;
                            stops[next_victim].store(true, Ordering::SeqCst);
                            warn!(
                                "t = 1 start: RSS {:.1} GB > 92% of {:.1} GB: stopping parallel start solve {next_victim} ({next_victim} left)",
                                gb(rss),
                                gb(l)
                            );
                            ticks = 0; // let its memory go: next check in 30 s
                            for _ in 0..20 {
                                if stop_all.load(Ordering::SeqCst) {
                                    break;
                                }
                                std::thread::sleep(Duration::from_secs(1));
                            }
                        }
                    }
                });
            }
        });
        found.into_inner().unwrap()
    }

    /// One LNS step in Pumpkin (same encoding as CpModel::solve_neighbourhood): re-assign the
    /// `freed` records, everything else keeps its value. With `t1_only`, only the t = 1 tables
    /// score (the LAMa t = 1 step). Returns the new values if Pumpkin found an error strictly below
    /// `error_before` (with None: any solution, then it keeps improving until the time runs out).
    fn solve_neighbourhood(
        &self,
        freed: &[usize],
        assignment: &[i64],
        error_before: Option<i64>,
        time_limit: Duration,
        max_rows_per_pair: usize,
        t1_only: bool,
    ) -> Option<Vec<(usize, i64)>> {
        let freed_set: HashSet<usize> = freed.iter().copied().collect();
        let taken: HashSet<i64> = (0..self.n).filter(|v| !freed_set.contains(v)).map(|v| assignment[v]).collect();

        // Domains: t = 1 candidates (plus the current value) minus values fixed records hold.
        let mut domain_of: FxHashMap<usize, Vec<i64>> = FxHashMap::default();
        for &v in freed {
            let mut d: Vec<i64> = self.candidates[v].iter().copied().filter(|x| !taken.contains(x)).collect();
            if assignment[v] >= 0 {
                d.push(assignment[v]);
            }
            d.sort_unstable();
            d.dedup();
            if d.is_empty() {
                return None;
            }
            domain_of.insert(v, d);
        }

        // Per freed record and value: t = 1 cost + every pair with a FIXED record (None = outside).
        // With `error_before` and `!t1_only`, prune provably non-improving candidates BEFORE building
        // free-free pair rows or instantiating Pumpkin solver variables.
        let prune_bound = if !t1_only { error_before } else { None };
        let max_viol = prune_bound.map(|b| (b / Self::OUTSIDE_EPSILON).max(0) as usize);
        let before_rem = prune_bound.map(|b| b % Self::OUTSIDE_EPSILON);

        let mut per_var_terms: Vec<Vec<(i64, i64, usize)>> = Vec::with_capacity(freed.len());
        for &v in freed {
            let mut kept: Vec<(i64, i64, usize)> = Vec::with_capacity(domain_of[&v].len());
            for &a in &domain_of[&v] {
                let (mut cost, mut outside) = match self.t1_cost[v].get(&a) {
                    Some(&c) => (c, 0usize),
                    None => (0, 1usize),
                };
                let mut aborted = false;
                if let (Some(mv), Some(br)) = (max_viol, before_rem) {
                    if outside > mv || (mv == 0 && cost >= br) {
                        continue;
                    }
                }
                if !t1_only {
                    for u in 0..self.n {
                        if u == v || freed_set.contains(&u) {
                            continue;
                        }
                        let (i, j, x, y) = if v < u { (v, u, a, assignment[u]) } else { (u, v, assignment[u], a) };
                        match self.pair_cost(i, j, x, y) {
                            Some(c) => cost += c,
                            None => outside += 1,
                        }
                        if let (Some(mv), Some(br)) = (max_viol, before_rem) {
                            if outside > mv || (mv == 0 && cost >= br) {
                                aborted = true;
                                break;
                            }
                        }
                    }
                }
                if !aborted {
                    kept.push((a, cost, outside));
                }
            }
            if kept.is_empty() {
                return None;
            }
            per_var_terms.push(kept);
        }

        let mut total_min_out_eq_max = false;
        if let (Some(mv), Some(br)) = (max_viol, before_rem) {
            let min_out: Vec<usize> = per_var_terms
                .iter()
                .map(|terms| terms.iter().map(|t| t.2).min().unwrap_or(usize::MAX))
                .collect();
            let total_min_out: usize = min_out.iter().sum();
            if total_min_out > mv {
                return None;
            }
            total_min_out_eq_max = total_min_out == mv;
            let min_cost_at_min: Vec<i64> = if total_min_out_eq_max {
                per_var_terms
                    .iter()
                    .zip(&min_out)
                    .map(|(terms, &mo)| {
                        terms.iter().filter(|t| t.2 == mo).map(|t| t.1).min().unwrap_or(i64::MAX)
                    })
                    .collect()
            } else {
                vec![0; freed.len()]
            };
            let total_min_cost: i64 = min_cost_at_min.iter().sum();
            if total_min_out_eq_max && total_min_cost >= br {
                return None;
            }
            for (idx, &v) in freed.iter().enumerate() {
                let allow_out = mv - (total_min_out - min_out[idx]);
                let allow_cost = if total_min_out_eq_max {
                    br - (total_min_cost - min_cost_at_min[idx])
                } else {
                    i64::MAX
                };
                per_var_terms[idx].retain(|&(_, cost, outside)| {
                    outside <= allow_out && (!total_min_out_eq_max || cost < allow_cost)
                });
                if per_var_terms[idx].is_empty() {
                    return None;
                }
                domain_of.insert(v, per_var_terms[idx].iter().map(|t| t.0).collect());
            }
        }

        let mut value_terms: Vec<(usize, i64, i64, usize)> = Vec::new(); // (var, value, in-eps cost, #outside)
        let mut max_cost: i64 = 0;
        for (&v, terms) in freed.iter().zip(per_var_terms) {
            for (a, cost, outside) in terms {
                max_cost = max_cost.max(cost);
                value_terms.push((v, a, cost, outside));
            }
        }

        // Pairs with both records freed: their valid rows (at most max_rows_per_pair, lowest cost).
        let mut pair_rows: Vec<((usize, usize), Vec<(i64, i64, i64)>)> = Vec::new();
        if !t1_only {
            for (x, &f) in freed.iter().enumerate() {
                for &g in &freed[x + 1..] {
                    let (i, j) = (f.min(g), f.max(g));
                    let mut rows: Vec<(i64, i64, i64)> = domain_of[&i]
                        .par_iter()
                        .flat_map_iter(|&a| {
                            domain_of[&j].iter().filter_map(move |&b| self.pair_cost(i, j, a, b).map(|c| (a, b, c)))
                        })
                        .collect();
                    if total_min_out_eq_max && rows.is_empty() {
                        return None;
                    }
                    if rows.len() > max_rows_per_pair {
                        rows.select_nth_unstable_by_key(max_rows_per_pair, |r| r.2);
                        rows.truncate(max_rows_per_pair);
                    }
                    for r in &rows {
                        max_cost = max_cost.max(r.2);
                    }
                    pair_rows.push(((i, j), rows));
                }
            }
        }

        let mut solver = PumpkinSolver::default();
        let mut record_var: FxHashMap<usize, DomainId> = FxHashMap::default();
        for &v in freed {
            record_var.insert(v, solver.new_sparse_integer(domain_of[&v].iter().map(|&x| x as i32).collect::<Vec<_>>()));
        }
        let tag = solver.new_constraint_tag();
        solver
            .add_constraint(all_different(freed.iter().map(|v| record_var[v]).collect::<Vec<_>>(), tag))
            .post()
            .ok()?;

        // Pumpkin's `equals(error_terms, 0)` sums the upper bounds of EVERY term in `error_terms`
        // (all domain literals across `freed` + all pair rows) in `i32` arithmetic. If that raw sum
        // overflows `i32::MAX`, Pumpkin panics in its conflict resolver. Scale in-epsilon costs
        // down only when needed (scale = 1 on normal 50x50/70x70 runs) and cap `penalty` so the
        // sum of ALL coefficients in `error_terms` plus `max_error` stays safely below 5e8 << i32::MAX.
        const PUMPKIN_BUDGET: i64 = 500_000_000;
        const IN_EPS_BUDGET: i64 = 100_000_000;
        let raw_all_in_eps: i64 = value_terms.iter().map(|&(_, _, c, _)| c).sum::<i64>()
            + pair_rows.iter().flat_map(|(_, rows)| rows.iter().map(|r| r.2)).sum::<i64>();
        let cost_div: i64 = if raw_all_in_eps > IN_EPS_BUDGET {
            (raw_all_in_eps + IN_EPS_BUDGET - 1) / IN_EPS_BUDGET
        } else {
            1
        };
        let scaled_max_cost = max_cost / cost_div;

        let mut max_var_in_eps: FxHashMap<usize, i64> = FxHashMap::default();
        let mut max_var_outside: FxHashMap<usize, usize> = FxHashMap::default();
        let mut all_in_eps_sum: i64 = 0;
        let mut all_outside_sum: i64 = 0;
        for &(v, _, cost, outside) in &value_terms {
            let sc = cost / cost_div;
            all_in_eps_sum += sc;
            all_outside_sum += outside as i64;
            let ec = max_var_in_eps.entry(v).or_insert(0);
            *ec = (*ec).max(sc);
            let eo = max_var_outside.entry(v).or_insert(0);
            *eo = (*eo).max(outside);
        }
        for (_, rows) in &pair_rows {
            for &(_, _, c) in rows {
                all_in_eps_sum += c / cost_div;
            }
            all_outside_sum += 1;
        }
        let max_in_eps_sum: i64 =
            max_var_in_eps.values().sum::<i64>() + pair_rows.len() as i64 * scaled_max_cost;
        let max_outside_sum: i64 =
            max_var_outside.values().map(|&o| o as i64).sum::<i64>() + pair_rows.len() as i64;
        let total_outside_coeff = all_outside_sum + max_outside_sum;
        let penalty: i64 = if total_outside_coeff > 0 {
            let ideal = max_in_eps_sum + 1;
            let avail = (PUMPKIN_BUDGET - all_in_eps_sum - max_in_eps_sum).max(total_outside_coeff);
            let safe_cap = (avail / total_outside_coeff).max(1);
            ideal.min(safe_cap).max(1)
        } else {
            (scaled_max_cost + 1).max(1)
        };

        let mut error_terms = Vec::new();
        let mut max_error: i64 = 0;
        let mut per_var_max: FxHashMap<usize, i64> = FxHashMap::default();
        for &(v, a, cost, outside) in &value_terms {
            let c = (cost / cost_div) + outside as i64 * penalty;
            let e = per_var_max.entry(v).or_insert(0);
            *e = (*e).max(c);
            if c > 0 {
                let tag = solver.new_constraint_tag();
                let lit = solver.new_literal_for_predicate(predicate![record_var[&v] == a as i32], tag);
                error_terms.push(lit.get_integer_variable().scaled(i32::try_from(c).ok()?));
            }
        }
        max_error += per_var_max.values().sum::<i64>();
        for ((i, j), rows) in &pair_rows {
            let tag = solver.new_constraint_tag();
            let mut chosen = Vec::with_capacity(rows.len() + 1);
            for &(a, b, c) in rows {
                let row = solver.new_literal();
                solver.add_clause(vec![row.get_false_predicate(), predicate![record_var[i] == a as i32]], tag).ok()?;
                solver.add_clause(vec![row.get_false_predicate(), predicate![record_var[j] == b as i32]], tag).ok()?;
                let sc = c / cost_div;
                if sc > 0 {
                    error_terms.push(row.get_integer_variable().scaled(i32::try_from(sc).ok()?));
                }
                chosen.push(row.get_true_predicate());
            }
            let outside = solver.new_literal();
            error_terms.push(outside.get_integer_variable().scaled(i32::try_from(penalty).ok()?));
            chosen.push(outside.get_true_predicate());
            solver.add_clause(chosen, tag).ok()?;
            max_error += penalty;
        }
        if max_error >= PUMPKIN_BUDGET {
            debug!("Neighbourhood objective could overflow i32 ({max_error}), skipping");
            return None;
        }
        let total_error = solver.new_bounded_integer(0, max_error as i32);
        error_terms.push(total_error.scaled(-1));
        let tag = solver.new_constraint_tag();
        solver.add_constraint(equals(error_terms, 0, tag)).post().ok()?;

        let to_pumpkin = |caller: i64| {
            let rem = caller % Self::OUTSIDE_EPSILON;
            let scaled_rem = (rem + cost_div - 1) / cost_div;
            (caller / Self::OUTSIDE_EPSILON) * penalty + scaled_rem
        };
        let mut brancher = solver.default_brancher();
        let mut resolver = ResolutionResolver::default();
        let mut termination = TimeBudget::starting_now(time_limit);
        let solve_started = Instant::now();
        let mut bound = error_before.map(to_pumpkin);
        let mut best = None;
        loop {
            let assumptions: Vec<Predicate> = match bound {
                Some(b) if b <= 0 => return best,
                Some(b) => vec![predicate![total_error <= (b - 1).min(max_error) as i32]],
                None => vec![],
            };
            match solver.satisfy_under_assumptions(&mut brancher, &mut termination, &mut resolver, &assumptions) {
                SatisfactionResultUnderAssumptions::Satisfiable(found) => {
                    let s = found.solution();
                    bound = Some(s.get_integer_value(total_error) as i64);
                    best = Some(freed.iter().map(|&v| (v, s.get_integer_value(record_var[&v]) as i64)).collect());
                    // t = 1 start with a long --start-secs: keep improving for the first 60 s as before, but
                    // once past that return the first database found instead of using up the whole budget
                    if t1_only && solve_started.elapsed() >= Duration::from_secs(60) {
                        info!("t = 1 start: returning the solution found after {:.1}s", solve_started.elapsed().as_secs_f64());
                        return best;
                    }
                }
                _ => return best,
            }
        }
    }
}

/// Stops a Pumpkin solve when its time is up, another solve found a start, or the memory watchdog says so
struct StopOrTime<'a> {
    budget: TimeBudget,
    stop_all: &'a AtomicBool,
    stop_me: &'a AtomicBool,
}

impl TerminationCondition for StopOrTime<'_> {
    fn should_stop(&mut self) -> bool {
        self.stop_all.load(Ordering::Relaxed) || self.stop_me.load(Ordering::Relaxed) || self.budget.should_stop()
    }
}

/// Resident memory of this process (bytes), from /proc/self/status; 0 if unreadable
fn rss_bytes() -> u64 {
    std::fs::read_to_string("/proc/self/status")
        .ok()
        .and_then(|s| {
            s.lines()
                .find(|l| l.starts_with("VmRSS:"))
                .and_then(|l| l.split_whitespace().nth(1).and_then(|kb| kb.parse::<u64>().ok()))
        })
        .map_or(0, |kb| kb * 1024)
}

/// The memory this process may use: the tightest cgroup limit on its path (cgroup v2 memory.max or v1
/// memory.limit_in_bytes, i.e. what slurm granted the job), else SLURM_MEM_PER_NODE (MB). None if unknown.
fn memory_limit_bytes() -> Option<u64> {
    let parse = |p: String| std::fs::read_to_string(p).ok().and_then(|s| s.trim().parse::<u64>().ok());
    let mut best: Option<u64> = None;
    if let Ok(cg) = std::fs::read_to_string("/proc/self/cgroup") {
        for line in cg.lines() {
            let parts: Vec<&str> = line.splitn(3, ':').collect();
            if parts.len() != 3 {
                continue;
            }
            let (file, root) = if parts[1].is_empty() {
                ("memory.max", "/sys/fs/cgroup".to_string())
            } else if parts[1].split(',').any(|c| c == "memory") {
                ("memory.limit_in_bytes", "/sys/fs/cgroup/memory".to_string())
            } else {
                continue;
            };
            // walk from the process's own cgroup up to the root (inside a container the path may be "/")
            let mut path = std::path::PathBuf::from(parts[2]);
            loop {
                let dir = format!("{root}{}", path.to_string_lossy());
                if let Some(v) = parse(format!("{}/{file}", dir.trim_end_matches('/'))) {
                    // v1 reports "no limit" as a huge number
                    if v < (1u64 << 60) {
                        best = Some(best.map_or(v, |b| b.min(v)));
                    }
                }
                if !path.pop() {
                    break;
                }
            }
        }
    }
    best.or_else(|| std::env::var("SLURM_MEM_PER_NODE").ok().and_then(|m| m.parse::<u64>().ok()).map(|mb| mb * 1024 * 1024))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::LAMA::mini_solver::TableConstraint;

    #[test]
    fn pool_saturation_stops_early_on_rigid_instance() {
        // 4 records with 3 candidates each, where only the unique assignment [0, 1, 2, 3]
        // has every pair within epsilon (rigid space: 1 consistent DB << target_outputs = 250).
        let mut t1 = CpModel::new(None);
        t1.num_vars = 4;
        for v in 0..4 {
            t1.table_constraints.push(TableConstraint {
                vars: vec![v],
                values: vec![vec![v as i64], vec![(v + 1) as i64], vec![(v + 2) as i64]],
                costs: vec![0, 0, 0],
            });
        }
        let enc = vec![0, 1, 2, 3];
        let validator = |enc_pair: &[i64], proposed: &[i64]| -> (bool, f64) {
            if proposed == enc_pair {
                (true, 0.0)
            } else {
                (false, 1.0)
            }
        };
        let lns = PairLns::new(&t1, enc, 5, &validator);
        let cfg = LnsConfig {
            restarts: 64,
            steps_per_restart: 50,
            target_outputs: 250,
            deadline: Some(Instant::now() + Duration::from_secs(3600)),
            pool_stall_secs: 60.0,
            pool_stall_restarts: 4,
            ..LnsConfig::default()
        };
        let t0 = Instant::now();
        let (found, summary) = lns.run(&cfg);
        assert!(summary.output_is_consistent, "expected a consistent DB");
        assert_eq!(found.len(), 1, "rigid instance has only 1 consistent DB");
        assert!(summary.pool_saturated, "expected early stop via pool saturation");
        assert!(!summary.hit_deadline, "should stop well before the 1h deadline");
        assert!(
            t0.elapsed() < Duration::from_secs(10),
            "took {:?}, expected fast early stop",
            t0.elapsed()
        );
    }

    #[test]
    fn phase2_single_restart_reaches_target_outputs() {
        // 6 records with 12 distinct values available, every pair valid: single restart should
        // easily collect all 250 distinct consistent DBs without hitting the old 130-attempt cap.
        let mut t1 = CpModel::new(None);
        t1.num_vars = 6;
        let all_vals: Vec<Vec<i64>> = (0..12).map(|x| vec![x]).collect();
        let all_costs: Vec<i64> = vec![0; 12];
        for v in 0..6 {
            t1.table_constraints.push(TableConstraint {
                vars: vec![v],
                values: all_vals.clone(),
                costs: all_costs.clone(),
            });
        }
        let enc = vec![0, 1, 2, 3, 4, 5];
        let validator = |_enc_pair: &[i64], _proposed: &[i64]| -> (bool, f64) { (true, 0.0) };
        let lns = PairLns::new(&t1, enc, 11, &validator);
        let cfg = LnsConfig {
            restarts: 1,
            steps_per_restart: 20,
            target_outputs: 250,
            deadline: Some(Instant::now() + Duration::from_secs(60)),
            ..LnsConfig::default()
        };
        let (found, summary) = lns.run(&cfg);
        assert!(summary.output_is_consistent);
        assert_eq!(found.len(), 250, "single restart should reach target_outputs=250");
        assert!(!summary.pool_saturated);
    }

    #[test]
    fn snap_translation_recovers_shifted_database() {
        // 6x6 grid (0..=5)^2: 4 records at [(2,2), (3,2), (2,3), (4,3)], shifted start at +1 in x
        let coords: Vec<Vec<i64>> = (0..6)
            .flat_map(|x| (0..6).map(move |y| vec![x, y]))
            .collect();
        let flat = |x: i64, y: i64| x * 6 + y;
        let truth = vec![flat(2, 2), flat(3, 2), flat(2, 3), flat(4, 3)];
        let shifted = vec![flat(3, 2), flat(4, 2), flat(3, 3), flat(5, 3)];

        let mut t1 = CpModel::new(None);
        t1.num_vars = 4;
        for (v, &tv) in truth.iter().enumerate() {
            let mut vals = Vec::new();
            let mut costs = Vec::new();
            for p in 0..36i64 {
                vals.push(vec![p]);
                costs.push(if p == tv { 0 } else { 100 });
            }
            t1.table_constraints.push(TableConstraint { vars: vec![v], values: vals, costs });
        }
        let validator = |enc_pair: &[i64], proposed: &[i64]| -> (bool, f64) {
            if proposed == enc_pair { (true, 0.0) } else { (true, 0.005) }
        };
        let lns = PairLns::new(&t1, truth.clone(), 35, &validator);
        let coord_to_val: FxHashMap<&[i64], i64> =
            coords.iter().enumerate().map(|(v, c)| (c.as_slice(), v as i64)).collect();
        let snapped = lns.snap_translation(shifted, &coords, &coord_to_val);
        assert_eq!(snapped, truth, "snap_translation should undo a global (+1, 0) grid shift");
    }

    #[test]
    fn polish_repairs_t1_only_violation() {
        // Record 0 starts at value 9, which is NOT in its t=1 table ({0}), while all pairs are valid.
        let mut t1 = CpModel::new(None);
        t1.num_vars = 4;
        for v in 0..4 {
            t1.table_constraints.push(TableConstraint {
                vars: vec![v],
                values: vec![vec![v as i64]],
                costs: vec![0],
            });
        }
        let enc = vec![0, 1, 2, 3];
        let validator = |_enc_pair: &[i64], _proposed: &[i64]| -> (bool, f64) { (true, 0.0) };
        let lns = PairLns::new(&t1, enc.clone(), 9, &validator);
        let cfg = LnsConfig::default();
        let (err, polished) = lns.polish(vec![9, 1, 2, 3], &cfg, Instant::now() + Duration::from_secs(5), 1);
        assert_eq!(err, 0);
        assert_eq!(polished, enc, "polish must target and repair t=1-only violations");
    }

    #[test]
    fn bound_pruned_solve_neighbourhood_matches_bruteforce() {
        let mut rng = rand::rngs::StdRng::seed_from_u64(99);
        let n = 6usize;
        let cells = 9i64;
        for case in 0..30 {
            let mut t1 = CpModel::new(None);
            t1.num_vars = n;
            for v in 0..n {
                let mut vals = Vec::new();
                let mut costs = Vec::new();
                for a in 0..cells {
                    if rng.gen_bool(0.75) {
                        vals.push(vec![a]);
                        costs.push(rng.gen_range(0..150));
                    }
                }
                if vals.is_empty() {
                    vals.push(vec![v as i64]);
                    costs.push(0);
                }
                t1.table_constraints.push(TableConstraint { vars: vec![v], values: vals, costs });
            }
            let enc: Vec<i64> = (0..n as i64).collect();
            let mut pair_ok = vec![vec![(false, 1.0f64); (cells * cells) as usize]; n * n];
            let force_consistent = case >= 15;
            for i in 0..n {
                for j in (i + 1)..n {
                    for a in 0..cells {
                        for b in 0..cells {
                            let ok = a != b && rng.gen_bool(if force_consistent { 0.85 } else { 0.5 });
                            let err = if ok { rng.gen_range(0..100) as f64 / 1000.0 } else { 1.0 };
                            pair_ok[i * n + j][(a * cells + b) as usize] = (ok, err);
                            pair_ok[j * n + i][(b * cells + a) as usize] = (ok, err);
                        }
                    }
                }
            }
            let validator = move |e: &[i64], x: &[i64]| -> (bool, f64) {
                let (i, j) = (e[0] as usize, e[1] as usize);
                pair_ok[i * n + j][(x[0] * cells + x[1]) as usize]
            };
            let lns = PairLns::new(&t1, enc, cells - 1, &validator);
            let mut assign: Vec<i64> = (0..n as i64).collect();
            assign.shuffle(&mut rng);
            let freed = vec![0usize, 1, 2];
            let before = lns.local_error(&freed, &assign).0;
            let taken: HashSet<i64> = (3..n).map(|v| assign[v]).collect();
            let mut doms: Vec<Vec<i64>> = Vec::new();
            for &v in &freed {
                let mut d: Vec<i64> = lns.candidates[v].iter().copied().filter(|x| !taken.contains(x)).collect();
                d.push(assign[v]);
                d.sort_unstable();
                d.dedup();
                doms.push(d);
            }
            let mut bf_best = before;
            for &a0 in &doms[0] {
                for &a1 in &doms[1] {
                    if a1 == a0 { continue; }
                    for &a2 in &doms[2] {
                        if a2 == a0 || a2 == a1 { continue; }
                        let mut cand = assign.clone();
                        cand[0] = a0; cand[1] = a1; cand[2] = a2;
                        let e = lns.local_error(&freed, &cand).0;
                        if e < bf_best { bf_best = e; }
                    }
                }
            }
            let got = lns.solve_neighbourhood(&freed, &assign, Some(before), Duration::from_secs(5), 1000, false);
            if bf_best < before {
                let vals = got.unwrap_or_else(|| panic!("case {case}: missed improving move bf_best={bf_best} < before={before}"));
                let mut cand = assign.clone();
                for (v, val) in vals { cand[v] = val; }
                let got_err = lns.local_error(&freed, &cand).0;
                assert_eq!(got_err, bf_best, "case {case}: pruned optimum {got_err} != brute force {bf_best}");
            } else {
                assert!(got.is_none(), "case {case}: returned move when no strictly improving move exists");
            }
        }
    }
}
