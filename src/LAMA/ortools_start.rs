//! OR-Tools CP-SAT sparse-backbone, 2-step optimize-then-enumerate solver (`--features ortools`,
//! enabled via `--ortools-start`).
//!
//! Pipeline (zero custom AC-3; uses OR-Tools' official presolver in memory-bounded chunks):
//!   1. Build a sparse pair backbone: MWST over observed pair probabilities union the top-K highest
//!      observed-probability neighbours per record (`--ortools-backbone-k`, default 8).
//!   2. Climb an ascending tightness ladder:
//!      - Default (`ortools_bernstein = true`): Bernstein variance-scaled caps
//!        `min(eps, z * sqrt(p*(1-p)/m) + z^2/m)` for `z` in `--ortools-z-levels` (ending at `inf` = full `eps`).
//!      - Optional (`--no-ortools-bernstein`): flat caps `f * eps` for `f` in `--ortools-levels`.
//!   3. For each level:
//!      - Chunked OR-Tools presolve: split the backbone into memory-bounded edge subsets and run
//!        `CpModelBuilder::presolve_domains` (`stop_after_presolve`, `fill_tightened_domains_in_response`,
//!        `keep_all_feasible_solutions_in_presolve`), feeding tightened domains into subsequent chunks
//!        until fixpoint or infeasibility (provably sound superset of full-model presolve).
//!      - Phase A (feasibility seed + lazy refinement): solve all-different + 2-col tables on `active`
//!        edges with light presolve. Check ALL `n*(n-1)/2` pairs; bank any globally `eps`-consistent DB
//!        into the global `pool`, and add up to 500 most-violated omitted pairs per round (up to 8 rounds).
//!      - Phase B (2-step optimize -> enumerate up to `target_outputs`):
//!        * If 3-col cost tables on `active` fit in memory and `ortools_opt_secs > 0`:
//!          (a) Optimize quantized error (`COST_LEVELS = 10`) using DEFAULT CP-SAT presolve & multi-worker.
//!          (b) Drop the objective (`del_objective`), add `total_cost <= ceil(opt_margin * opt_val)`,
//!              hint the optimal assignment, and call `enumerate_solutions_with_callback` (1 worker).
//!        * Otherwise (or if opt OOMs / finds no solution): automatically fall back to feasibility
//!          enumeration on `active` (2-col tables, light presolve).
//!        * Inside the callback, validate EVERY solution against ALL `n*(n-1)/2` pairs under exact `eps`
//!          (preserving the paper's 1 - delta guarantee). Stop once `pool.len() >= target_outputs` or
//!          `>= 40` omitted-pair rejections occur (then lazily add top-200 most-violated omitted pairs).
//!      - If a level exhausts with `< target_outputs` DBs, automatically continue to the next looser level
//!        (and on the final full-`eps` level, drop the cost cap once if near-optimal DBs were exhausted).
//!   4. Return `Some(sorted_dbs)` if at least one globally `eps`-consistent DB was found (caller skips
//!      Pumpkin Phase 1/2 LNS and runs `pick_symmetry` if enabled), else `None` (caller falls back to
//!      Pumpkin LNS).
use super::{LnsConfig, LnsSummary, PairLns};
use crate::LAMA::mini_solver::ScoredReconstruction;
use cp_sat::builder::{CpModelBuilder, IntVar, LinearExpr};
use cp_sat::ffi::Callbacks;
use cp_sat::proto::{CpSolverResponse, CpSolverStatus, SatParameters};
use log::{info, warn};
use rayon::prelude::*;
use rustc_hash::{FxHashMap, FxHashSet};
use std::ops::ControlFlow;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

/// Bytes of memory per 2-col table row, measured (model + presolve + search, 50x50 at 1-30%).
const BYTES_PER_ROW: f64 = 150.0;
/// Worst-case extra bytes per row PER WORKER copy in CP-SAT (used only to choose worker count >= 1).
const BYTES_PER_ROW_PER_WORKER: f64 = 220.0;
/// Bytes per 3-col cost table row in the optimisation model (Spitz 50x50 30%, 3.1e7 rows, 16 GB).
const BYTES_PER_COST_ROW: f64 = 550.0;
/// Each pair's / record's cost is rounded UP to about this many discrete levels so presolve stays small.
const COST_LEVELS: i64 = 10;
/// Cap Phase A CP-SAT search workers strictly below 8 so large 2-col feasibility models do not
/// spawn excessive parallel worker copies and trip the 85% RSS watchdog.
const MAX_PHASE_A_WORKERS: i32 = 7;
/// Max lazy omitted-pair refinement rounds per level in Phase A and Phase B.
const MAX_PHASE_A_ROUNDS: usize = 8;
const MAX_PHASE_B_ROUNDS: usize = 4;
/// Max omitted pairs added per lazy refinement round.
const PHASE_A_ADD_PAIRS: usize = 500;
const PHASE_B_ADD_PAIRS: usize = 200;
/// Stop an enumeration pass and refine `active` after this many globally invalid solutions.
const PHASE_B_MAX_REJECTED: usize = 40;
/// Chunked OR-Tools presolve bounds (official `presolve_domains`, zero custom AC-3).
const MAX_PRESOLVE_PASSES: usize = 6;
const TARGET_PRESOLVE_CHUNK_ROWS: f64 = 1_500_000.0;
const MIN_PRESOLVE_CHUNK_EDGES: usize = 16;
const MAX_PRESOLVE_CHUNK_EDGES: usize = 300;

#[inline]
fn bernstein_cap(p_hat: f64, z: f64, m: usize, eps: f64) -> f64 {
    if !z.is_finite() {
        return eps;
    }
    let mf = m as f64;
    let sigma = (p_hat * (1.0 - p_hat)).max(0.0).sqrt() / mf.sqrt();
    (z * sigma + (z * z) / mf).min(eps)
}

/// Disjoint-set union for Kruskal MWST backbone construction.
struct Dsu {
    parent: Vec<usize>,
    rank: Vec<u8>,
}

impl Dsu {
    fn new(n: usize) -> Self {
        Self { parent: (0..n).collect(), rank: vec![0; n] }
    }

    fn find(&mut self, mut x: usize) -> usize {
        while self.parent[x] != x {
            self.parent[x] = self.parent[self.parent[x]];
            x = self.parent[x];
        }
        x
    }

    fn union(&mut self, a: usize, b: usize) -> bool {
        let (ra, rb) = (self.find(a), self.find(b));
        if ra == rb {
            return false;
        }
        if self.rank[ra] < self.rank[rb] {
            self.parent[ra] = rb;
        } else if self.rank[ra] > self.rank[rb] {
            self.parent[rb] = ra;
        } else {
            self.parent[rb] = ra;
            self.rank[ra] += 1;
        }
        true
    }
}

/// MWST (maximising observed probability) union top-`k` highest observed-probability neighbours per record.
fn build_backbone(n: usize, k: usize, pair_obs: &[((usize, usize), f64)]) -> Vec<(usize, usize)> {
    if n < 2 {
        return Vec::new();
    }
    if k == 0 || k >= n - 1 {
        return (0..n).flat_map(|i| ((i + 1)..n).map(move |j| (i, j))).collect();
    }
    let mut edges: FxHashSet<(usize, usize)> = FxHashSet::default();

    // 1. Maximum-weight spanning tree (guarantees every record is connected via high-signal pairs).
    let mut sorted = pair_obs.to_vec();
    sorted.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
    let mut dsu = Dsu::new(n);
    let mut tree_edges = 0usize;
    for &((i, j), _) in &sorted {
        if dsu.union(i, j) {
            edges.insert((i, j));
            tree_edges += 1;
            if tree_edges + 1 == n {
                break;
            }
        }
    }

    // 2. Top-K highest observed-probability incident pairs per record.
    let mut adj: Vec<Vec<(f64, usize)>> = vec![Vec::with_capacity(n - 1); n];
    for &((i, j), p) in pair_obs {
        adj[i].push((p, j));
        adj[j].push((p, i));
    }
    for (v, nbrs) in adj.iter_mut().enumerate() {
        if nbrs.len() > k {
            nbrs.select_nth_unstable_by(k, |a, b| b.0.total_cmp(&a.0));
            nbrs.truncate(k);
        }
        for &(_, u) in nbrs.iter() {
            edges.insert((v.min(u), v.max(u)));
        }
    }

    let mut out: Vec<(usize, usize)> = edges.into_iter().collect();
    out.sort_unstable();
    out
}

/// CP-SAT solve stopped once process RSS exceeds 85% of `limit`. Returns `(response, out_of_memory)`.
fn solve_within_memory<'a>(
    m: &CpModelBuilder,
    params: &SatParameters,
    callbacks: Callbacks<'a>,
    stop: &'a AtomicBool,
    limit: Option<u64>,
) -> (CpSolverResponse, bool) {
    let (done, out_of_memory) = (AtomicBool::new(false), AtomicBool::new(false));
    let r = std::thread::scope(|s| {
        if let Some(l) = limit {
            let (done, out_of_memory) = (&done, &out_of_memory);
            s.spawn(move || {
                while !done.load(Ordering::Relaxed) {
                    if super::rss_bytes() as f64 > 0.85 * l as f64 {
                        out_of_memory.store(true, Ordering::Relaxed);
                        stop.store(true, Ordering::Relaxed);
                        return;
                    }
                    std::thread::sleep(Duration::from_millis(100));
                }
            });
        }
        let r = m.solve_with_callbacks(params, callbacks.stop_when(stop));
        done.store(true, Ordering::Relaxed);
        r
    });
    (r, out_of_memory.into_inner())
}

/// Callback-driven CP-SAT enumeration stopped once process RSS exceeds 85% of `limit`.
/// Returns `(response, complete_without_oom, out_of_memory)`.
fn enumerate_within_memory<F>(
    m: &CpModelBuilder,
    params: &SatParameters,
    limit: Option<u64>,
    on_solution: F,
) -> (CpSolverResponse, bool, bool)
where
    F: FnMut(&CpSolverResponse) -> ControlFlow<()> + Send,
{
    let stop = AtomicBool::new(false);
    let (done, out_of_memory) = (AtomicBool::new(false), AtomicBool::new(false));
    let (r, complete) = std::thread::scope(|s| {
        if let Some(l) = limit {
            let (done, out_of_memory, stop) = (&done, &out_of_memory, &stop);
            s.spawn(move || {
                while !done.load(Ordering::Relaxed) {
                    if super::rss_bytes() as f64 > 0.85 * l as f64 {
                        out_of_memory.store(true, Ordering::Relaxed);
                        stop.store(true, Ordering::Relaxed);
                        return;
                    }
                    std::thread::sleep(Duration::from_millis(100));
                }
            });
        }
        let res = m.enumerate_solutions_with_callback(params, Some(&stop), on_solution);
        done.store(true, Ordering::Relaxed);
        res
    });
    let oom = out_of_memory.into_inner();
    (r, complete && !oom, oom)
}

/// Runs OR-Tools' official presolver (`presolve_domains`) with an 85% RSS watchdog.
/// Returns `(result, out_of_memory)`.
fn presolve_within_memory(
    m: &CpModelBuilder,
    params: &SatParameters,
    limit: Option<u64>,
) -> (Result<Option<Vec<Vec<i64>>>, CpSolverStatus>, bool) {
    let stop = AtomicBool::new(false);
    let (done, out_of_memory) = (AtomicBool::new(false), AtomicBool::new(false));
    let res = std::thread::scope(|s| {
        if let Some(l) = limit {
            let (done, out_of_memory, stop) = (&done, &out_of_memory, &stop);
            s.spawn(move || {
                while !done.load(Ordering::Relaxed) {
                    if super::rss_bytes() as f64 > 0.85 * l as f64 {
                        out_of_memory.store(true, Ordering::Relaxed);
                        stop.store(true, Ordering::Relaxed);
                        return;
                    }
                    std::thread::sleep(Duration::from_millis(100));
                }
            });
        }
        let r = m.presolve_domains(params, Some(&stop));
        done.store(true, Ordering::Relaxed);
        r
    });
    (res, out_of_memory.into_inner())
}

/// Exact distribution symmetry group detected directly from `expected` over the grid.
/// Used only when `expected` is strictly invariant (within `1e-12`) under axis reflections / adjacent
/// equal-length axis swaps (e.g. `uniform` in any dimension; never triggers for `gaussian` or `beta`).
struct ExactGridSymmetry {
    low: Vec<i64>,
    size: Vec<i64>,
    /// True if reflecting axis `k` preserves `expected`.
    reflect: Vec<bool>,
    /// Random coset sign per reflected axis so chosen orientations remain unbiased under `uniform`.
    sign: Vec<bool>,
    /// True if swapping adjacent axes `(k, k + 1)` preserves `expected`.
    swap_adj: Vec<bool>,
    /// Total order of the detected symmetry subgroup.
    group_order: usize,
}

impl ExactGridSymmetry {
    fn detect(value_coords: &[Vec<i64>], exp: &(impl Fn(&[i64]) -> f64 + Sync + ?Sized)) -> Option<Self> {
        use rand::{Rng, SeedableRng};
        if value_coords.is_empty() {
            return None;
        }
        let dims = value_coords[0].len();
        if dims == 0 || value_coords.iter().any(|c| c.len() != dims) {
            return None;
        }
        let mut low = value_coords[0].clone();
        let mut high = value_coords[0].clone();
        for c in value_coords.iter().skip(1) {
            for d in 0..dims {
                low[d] = low[d].min(c[d]);
                high[d] = high[d].max(c[d]);
            }
        }
        let size: Vec<i64> = (0..dims).map(|d| high[d] - low[d] + 1).collect();
        let total = size.iter().try_fold(1usize, |acc, &s| {
            if s <= 0 { None } else { acc.checked_mul(s as usize) }
        })?;
        if total != value_coords.len() {
            return None;
        }
        let coord_to_val: FxHashMap<&[i64], i64> = value_coords
            .iter()
            .enumerate()
            .map(|(v, c)| (c.as_slice(), v as i64))
            .collect();
        if coord_to_val.len() != total {
            return None;
        }

        // Deterministic sample of cells and pairs for exact invariance checking.
        let mut rng = rand::rngs::StdRng::seed_from_u64(0x5EED_517E);
        let n_cells = total.min(512);
        let sample_cells: Vec<i64> = if total <= 512 {
            (0..total as i64).collect()
        } else {
            (0..n_cells).map(|_| rng.gen_range(0..total as i64)).collect()
        };
        let n_pairs = 512usize;
        let sample_pairs: Vec<(i64, i64)> = (0..n_pairs)
            .map(|_| (rng.gen_range(0..total as i64), rng.gen_range(0..total as i64)))
            .collect();
        let base_t1: Vec<f64> = sample_cells.iter().map(|&a| exp(&[a])).collect();
        let base_t2: Vec<f64> = sample_pairs.iter().map(|&(a, b)| exp(&[a, b])).collect();
        const TOL: f64 = 1e-12;

        let map_val = |v: i64, f: &dyn Fn(&mut [i64])| -> Option<i64> {
            let mut buf = value_coords[v as usize].clone();
            for d in 0..dims {
                buf[d] -= low[d];
            }
            f(&mut buf);
            for d in 0..dims {
                buf[d] += low[d];
            }
            coord_to_val.get(buf.as_slice()).copied()
        };
        let check_sym = |f: &dyn Fn(&mut [i64])| -> bool {
            for (&a, &ba) in sample_cells.iter().zip(&base_t1) {
                let Some(ga) = map_val(a, f) else { return false; };
                if (exp(&[ga]) - ba).abs() > TOL {
                    return false;
                }
            }
            for (&(a, b), &bab) in sample_pairs.iter().zip(&base_t2) {
                let (Some(ga), Some(gb)) = (map_val(a, f), map_val(b, f)) else { return false; };
                if (exp(&[ga, gb]) - bab).abs() > TOL {
                    return false;
                }
            }
            true
        };

        let reflect: Vec<bool> = (0..dims)
            .map(|k| {
                if size[k] <= 1 {
                    return false;
                }
                check_sym(&|c| {
                    c[k] = size[k] - 1 - c[k];
                })
            })
            .collect();
        let swap_adj: Vec<bool> = (0..dims.saturating_sub(1))
            .map(|k| {
                if size[k] != size[k + 1] || size[k] <= 1 {
                    return false;
                }
                check_sym(&|c| {
                    c.swap(k, k + 1);
                })
            })
            .collect();

        if !reflect.iter().any(|&b| b) && !swap_adj.iter().any(|&b| b) {
            return None;
        }
        // Only enforce ordering on a swap-symmetric block when every axis in that block also has
        // identical reflection flags (so reflections and permutations generate a direct product
        // with a clean fundamental domain: sorted non-negative half-coordinates).
        let mut clean_swap = vec![false; swap_adj.len()];
        for k in 0..swap_adj.len() {
            if swap_adj[k] && reflect[k] == reflect[k + 1] {
                clean_swap[k] = true;
            }
        }
        let mut trng = rand::thread_rng();
        let sign: Vec<bool> = reflect.iter().map(|&r| r && trng.gen::<bool>()).collect();
        let refl_order = reflect.iter().filter(|&&b| b).fold(1usize, |acc, _| acc.saturating_mul(2));
        let mut block_order = 1usize;
        let mut run = 1usize;
        for &sw in &clean_swap {
            if sw {
                run += 1;
            } else {
                for f in 2..=run {
                    block_order = block_order.saturating_mul(f);
                }
                run = 1;
            }
        }
        for f in 2..=run {
            block_order = block_order.saturating_mul(f);
        }
        Some(Self {
            low,
            size,
            reflect,
            sign,
            swap_adj: clean_swap,
            group_order: refl_order.saturating_mul(block_order),
        })
    }

    #[inline]
    fn in_fundamental(&self, coord: &[i64]) -> bool {
        let dims = self.size.len();
        let mut prev_r = 0i64;
        for k in 0..dims {
            let mut r = coord[k] - self.low[k];
            if self.reflect[k] {
                if self.sign[k] {
                    r = self.size[k] - 1 - r;
                }
                if r > (self.size[k] - 1) / 2 {
                    return false;
                }
            }
            if k > 0 && self.swap_adj[k - 1] && prev_r > r {
                return false;
            }
            prev_r = r;
        }
        true
    }
}

/// Sorted two-pointer intersection guaranteeing domains can only shrink.
fn intersect_sorted(cur: &[i64], tightened: &[i64]) -> Vec<i64> {
    let mut out = Vec::with_capacity(cur.len().min(tightened.len()));
    let (mut i, mut j) = (0usize, 0usize);
    while i < cur.len() && j < tightened.len() {
        match cur[i].cmp(&tightened[j]) {
            std::cmp::Ordering::Less => i += 1,
            std::cmp::Ordering::Greater => j += 1,
            std::cmp::Ordering::Equal => {
                out.push(cur[i]);
                i += 1;
                j += 1;
            }
        }
    }
    out
}

fn light_presolve_params(workers: i32, max_secs: f64) -> SatParameters {
    SatParameters {
        num_workers: Some(workers),
        max_time_in_seconds: Some(max_secs),
        linearization_level: Some(0),
        cp_model_probing_level: Some(0),
        symmetry_level: Some(0),
        max_presolve_iterations: Some(1),
        ..Default::default()
    }
}

fn worker_cap(threads: i32, est_rows: f64, bytes_per_row: f64, limit: Option<u64>) -> Option<i32> {
    let Some(l) = limit else {
        return Some(threads);
    };
    let room = 0.7 * l as f64 - super::rss_bytes() as f64 - est_rows * bytes_per_row;
    if room < 0.0 {
        return None;
    }
    let fit = (room / (est_rows * BYTES_PER_ROW_PER_WORKER).max(1.0)).floor();
    Some(threads.min(fit.max(1.0) as i32))
}

impl PairLns<'_> {
    /// Fast, zero-RAM, provably sound parallel 2-variable arc-consistency pre-filter over `edges`.
    /// Uses `edge_cap(i, j)` for each edge and requires `a != b` for support (matching `build_2col_model`).
    /// Preserves sorted ascending domain order. Returns `(feasible, passes_done, total_removed)`.
    fn ac_prefilter(
        &self,
        cand: &mut [Vec<i64>],
        edges: &[(usize, usize)],
        edge_cap: &(impl Fn(usize, usize) -> f64 + Sync),
        max_secs: f64,
    ) -> (bool, usize, usize) {
        if edges.is_empty() || self.n < 2 || max_secs <= 0.05 {
            return (true, 0, 0);
        }
        let t0 = Instant::now();
        let mut adj: Vec<Vec<(usize, f64)>> = vec![Vec::new(); self.n];
        for &(i, j) in edges {
            let cap = edge_cap(i, j);
            adj[i].push((j, cap));
            adj[j].push((i, cap));
        }
        let mut changed = vec![true; self.n];
        let mut total_removed = 0usize;
        let mut passes = 0usize;
        const MAX_AC_PASSES: usize = 32;
        for pass in 0..MAX_AC_PASSES {
            if t0.elapsed().as_secs_f64() >= max_secs {
                break;
            }
            let before: usize = cand.iter().map(Vec::len).sum();
            let cand_ref: &[Vec<i64>] = cand;
            let adj_ref = &adj;
            let changed_ref = &changed;
            let updates: Vec<(usize, Vec<i64>)> = (0..self.n)
                .into_par_iter()
                .filter_map(|i| {
                    if t0.elapsed().as_secs_f64() >= max_secs {
                        return None;
                    }
                    let active_nbrs: Vec<(usize, f64)> = adj_ref[i]
                        .iter()
                        .copied()
                        .filter(|&(j, _)| changed_ref[j])
                        .collect();
                    if active_nbrs.is_empty() {
                        return None;
                    }
                    let mut cur = cand_ref[i].clone();
                    let orig_len = cur.len();
                    for (j, cap) in active_nbrs {
                        let dom_j = &cand_ref[j];
                        let (lo_v, hi_v) = (i.min(j), i.max(j));
                        cur.retain(|&a| {
                            if i < j {
                                dom_j.iter().any(|&b| a != b && self.within(lo_v, hi_v, a, b, cap))
                            } else {
                                dom_j.iter().any(|&b| a != b && self.within(lo_v, hi_v, b, a, cap))
                            }
                        });
                        if cur.is_empty() {
                            break;
                        }
                    }
                    (cur.len() < orig_len).then_some((i, cur))
                })
                .collect();
            passes = pass + 1;
            let mut next_changed = vec![false; self.n];
            let mut any_empty = false;
            let mut removed = 0usize;
            for (i, new_dom) in updates {
                removed += cand[i].len() - new_dom.len();
                if new_dom.is_empty() {
                    any_empty = true;
                }
                cand[i] = new_dom;
                next_changed[i] = true;
            }
            total_removed += removed;
            if any_empty {
                return (false, passes, total_removed);
            }
            if removed == 0 || (pass >= 2 && (removed as f64) < 0.005 * (before as f64)) {
                break;
            }
            changed = next_changed;
        }
        (true, passes, total_removed)
    }

    /// Tightens `cand` in place by passing `edges` to OR-Tools' official presolver
    /// (`CpModelBuilder::presolve_domains`) in memory-bounded chunks until fixpoint, infeasibility,
    /// or time/memory limit. Zero custom AC-3: OR-Tools executes its own table + AllDifferent presolve
    /// on each subset of constraints (guaranteed sound superset of full-model presolve).
    ///
    /// If `forced_chunk_edges` is `Some(k)`, uses fixed chunks of `k` edges (useful for unit tests);
    /// otherwise sizes each pass's chunk dynamically from estimated rows per edge and available RAM.
    /// Returns `(feasible, passes_done, total_removed, oom)`.
    fn chunked_ortools_presolve(
        &self,
        cand: &mut [Vec<i64>],
        edges: &[(usize, usize)],
        pair_cap: &(impl Fn(usize, usize) -> f64 + Sync),
        max_secs: f64,
        limit: Option<u64>,
        forced_chunk_edges: Option<usize>,
    ) -> (bool, usize, usize, bool) {
        if edges.is_empty() || self.n < 2 || max_secs < 0.5 {
            return (true, 0, 0, false);
        }
        let t0 = Instant::now();
        let mut total_removed = 0usize;
        let mut passes_done = 0usize;
        for pass in 0..MAX_PRESOLVE_PASSES {
            let rem = max_secs - t0.elapsed().as_secs_f64();
            if rem < 0.5 {
                break;
            }
            let chunk_edges = if let Some(k) = forced_chunk_edges {
                k.max(1)
            } else {
                let (est_short, _) = self.estimate_active_rows(cand, edges, pair_cap);
                let avg_per_edge = (est_short / edges.len() as f64).max(1.0);
                let row_budget = match limit {
                    Some(l) => {
                        let avail = 0.7 * l as f64 - super::rss_bytes() as f64;
                        if avail <= 0.0 {
                            return (true, passes_done, total_removed, true);
                        }
                        (0.25 * avail / BYTES_PER_ROW).clamp(50_000.0, TARGET_PRESOLVE_CHUNK_ROWS)
                    }
                    None => TARGET_PRESOLVE_CHUNK_ROWS,
                };
                if avg_per_edge * 4.0 > row_budget {
                    break;
                }
                (row_budget / avg_per_edge)
                    .floor()
                    .clamp(MIN_PRESOLVE_CHUNK_EDGES as f64, MAX_PRESOLVE_CHUNK_EDGES as f64)
                    as usize
            };
            let before_pass: usize = cand.iter().map(Vec::len).sum();
            for chunk in edges.chunks(chunk_edges) {
                let c_rem = max_secs - t0.elapsed().as_secs_f64();
                if c_rem < 0.25 {
                    break;
                }
                let Some((m, _x, _rows)) = self.build_2col_model(cand, chunk, pair_cap) else {
                    return (false, passes_done + 1, total_removed, false);
                };
                // Leave max_presolve_iterations unset/default so OR-Tools presolves each chunk to fixpoint.
                let params = SatParameters {
                    num_workers: Some(1),
                    max_time_in_seconds: Some(c_rem.min(15.0).max(0.5)),
                    linearization_level: Some(0),
                    cp_model_probing_level: Some(0),
                    symmetry_level: Some(0),
                    ..Default::default()
                };
                let (res, oom) = presolve_within_memory(&m, &params, limit);
                drop(m);
                if oom {
                    return (true, passes_done + 1, total_removed, true);
                }
                match res {
                    Ok(None) => return (false, passes_done + 1, total_removed, false),
                    Ok(Some(domains)) => {
                        if domains.len() == self.n {
                            for v in 0..self.n {
                                let next = intersect_sorted(&cand[v], &domains[v]);
                                if next.is_empty() {
                                    return (false, passes_done + 1, total_removed, false);
                                }
                                cand[v] = next;
                            }
                        }
                    }
                    Err(_) => {}
                }
            }
            passes_done = pass + 1;
            let after_pass: usize = cand.iter().map(Vec::len).sum();
            let removed = before_pass.saturating_sub(after_pass);
            total_removed += removed;
            if removed == 0 || (pass >= 1 && (removed as f64) < 0.01 * (before_pass as f64)) {
                break;
            }
        }
        (true, passes_done, total_removed, false)
    }

    /// |observed - expected| of record v holding value a (t = 1).
    fn t1_err(&self, v: usize, a: i64) -> f64 {
        (self.validate)(&[self.enc[v]], &[a]).1
    }

    /// Pair (i, j) = (a, b) within `cap` (and within epsilon).
    fn within(&self, i: usize, j: usize, a: i64, b: i64, cap: f64) -> bool {
        let (ok, err) = (self.validate)(&[self.enc[i], self.enc[j]], &[a, b]);
        ok && err <= cap
    }

    /// Estimate `(shorter_table_rows, allowed_yes_rows)` across `active` edges by sampling.
    fn estimate_active_rows(
        &self,
        cand: &[Vec<i64>],
        active: &[(usize, usize)],
        pair_cap: &(impl Fn(usize, usize) -> f64 + Sync),
    ) -> (f64, f64) {
        use rand::{Rng, SeedableRng};
        if active.is_empty() || self.n < 2 {
            return (0.0, 0.0);
        }
        let mean = cand.iter().map(Vec::len).sum::<usize>() as f64 / self.n as f64;
        let samples = ((1e9 / (mean * mean).max(1.0)).clamp(64.0, 2000.0) as usize).min(active.len());
        let picked: Vec<(usize, usize)> = if samples == active.len() {
            active.to_vec()
        } else {
            let mut rng = rand::rngs::StdRng::seed_from_u64(7);
            (0..samples).map(|_| active[rng.gen_range(0..active.len())]).collect()
        };
        let (short_sum, yes_sum): (f64, f64) = picked
            .par_iter()
            .map(|&(i, j)| {
                let cap = pair_cap(i, j);
                let yes: usize = cand[i]
                    .iter()
                    .map(|&a| cand[j].iter().filter(|&&b| a != b && self.within(i, j, a, b, cap)).count())
                    .sum();
                let no = cand[i].iter().map(|&a| cand[j].iter().filter(|&&b| a != b).count()).sum::<usize>() - yes;
                (yes.min(no) as f64, yes as f64)
            })
            .reduce(|| (0.0, 0.0), |(a, b), (c, d)| (a + c, b + d));
        let scale = active.len() as f64 / picked.len() as f64;
        (short_sum * scale, yes_sum * scale)
    }

    /// Build a 2-column feasibility CP-SAT model over `active` edges (shorter of allowed/forbidden).
    /// Returns `None` if any active edge has zero allowed assignments (immediate level infeasibility).
    fn build_2col_model(
        &self,
        cand: &[Vec<i64>],
        active: &[(usize, usize)],
        pair_cap: &(impl Fn(usize, usize) -> f64 + Sync),
    ) -> Option<(CpModelBuilder, Vec<IntVar>, usize)> {
        let tables: Vec<(bool, bool, Vec<[i64; 2]>)> = active
            .par_iter()
            .map(|&(i, j)| {
                let cap = pair_cap(i, j);
                let (mut yes, mut no) = (Vec::new(), Vec::new());
                for &a in &cand[i] {
                    for &b in &cand[j] {
                        if a != b {
                            if self.within(i, j, a, b, cap) {
                                yes.push([a, b]);
                            } else {
                                no.push([a, b]);
                            }
                        }
                    }
                }
                let empty = yes.is_empty();
                let forbidden = no.len() < yes.len();
                let mut t = if forbidden { no } else { yes };
                t.shrink_to_fit();
                (empty, forbidden, t)
            })
            .collect();
        if tables.iter().any(|(empty, _, _)| *empty) {
            return None;
        }
        let rows: usize = tables.iter().map(|(_, _, t)| t.len()).sum();
        let mut m = CpModelBuilder::default();
        let x: Vec<IntVar> = cand.iter().map(|c| m.new_int_var_from_values(c.iter().copied())).collect();
        m.add_all_different(x.iter().copied());
        for (&(i, j), (_, forbidden, t)) in active.iter().zip(tables) {
            if !forbidden {
                m.add_allowed_assignments([x[i], x[j]], t);
            } else if !t.is_empty() {
                m.add_forbidden_assignments([x[i], x[j]], t);
            }
        }
        Some((m, x, rows))
    }

    /// Fast sequential global `eps` check (exact 1 - delta guarantee).
    fn check_global_eps(&self, sol: &[i64]) -> Option<i64> {
        let mut total = 0i64;
        for v in 0..self.n {
            total += *self.t1_cost[v].get(&sol[v])?;
        }
        for i in 0..self.n {
            for j in (i + 1)..self.n {
                total += self.pair_cost(i, j, sol[i], sol[j])?;
            }
        }
        Some(total)
    }

    /// Sequential global `eps` check returning omitted violated edges for lazy refinement.
    fn check_global_eps_with_violations(
        &self,
        sol: &[i64],
        active_set: &FxHashSet<(usize, usize)>,
    ) -> Result<i64, Vec<(usize, usize)>> {
        let mut total = 0i64;
        for v in 0..self.n {
            let Some(&c) = self.t1_cost[v].get(&sol[v]) else {
                return Err(Vec::new());
            };
            total += c;
        }
        let mut viol = Vec::new();
        let mut has_viol = false;
        for i in 0..self.n {
            for j in (i + 1)..self.n {
                match self.pair_cost(i, j, sol[i], sol[j]) {
                    Some(c) => total += c,
                    None => {
                        has_viol = true;
                        if !active_set.contains(&(i, j)) {
                            viol.push((i, j));
                        }
                    }
                }
            }
        }
        if has_viol { Err(viol) } else { Ok(total) }
    }

    /// Parallel check over ALL `n*(n-1)/2` pairs against global `eps` only.
    /// Returns `(Some(exact_total_error), [])` when the entire database is globally `eps`-consistent,
    /// otherwise `(None, violated_pairs_with_overshoot)`.
    fn check_all_pairs_eps(&self, sol: &[i64]) -> (Option<i64>, Vec<((usize, usize), f64)>) {
        let t1_ok = (0..self.n).all(|v| self.t1_cost[v].contains_key(&sol[v]));
        let t1_sum: i64 = if t1_ok { (0..self.n).map(|v| self.t1_cost[v][&sol[v]]).sum() } else { 0 };
        let per_i: Vec<(bool, i64, Vec<((usize, usize), f64)>)> = (0..self.n)
            .into_par_iter()
            .map(|i| {
                let mut ok_eps = true;
                let mut err_sum = 0i64;
                let mut viol = Vec::new();
                for j in (i + 1)..self.n {
                    let (ok, err) = (self.validate)(&[self.enc[i], self.enc[j]], &[sol[i], sol[j]]);
                    if !ok || sol[i] == sol[j] {
                        ok_eps = false;
                        viol.push(((i, j), err));
                    } else {
                        err_sum += Self::cost_of(err);
                    }
                }
                (ok_eps, err_sum, viol)
            })
            .collect();
        let mut all_ok = t1_ok;
        let mut total = t1_sum;
        let mut viols = Vec::new();
        for (ok_eps, err_sum, viol) in per_i {
            all_ok &= ok_eps;
            total += err_sum;
            viols.extend(viol);
        }
        (all_ok.then_some(total), viols)
    }

    /// OR-Tools sparse-backbone 2-step optimize-then-enumerate (see module docs).
    /// Returns `Some(dbs)` (non-empty, distinct, globally `eps`-consistent, sorted by exact error)
    /// or `None` if disabled, infeasible, timed out, or out of memory (caller falls back to Pumpkin LNS).
    pub(super) fn ortools_start(&self, cfg: &LnsConfig, summary: &mut LnsSummary) -> Option<Vec<ScoredReconstruction>> {
        if !cfg.ortools_start || cfg.target_outputs == 0 {
            return None;
        }
        if cfg.eps <= 0.0 {
            warn!("OR-Tools start: epsilon unknown, using the Pumpkin start");
            return None;
        }
        let started = Instant::now();
        let total_budget = match cfg.deadline {
            Some(d) => cfg.ortools_secs.min(d.saturating_duration_since(started).as_secs_f64()),
            None => cfg.ortools_secs,
        };
        if total_budget < 1.0 {
            warn!("OR-Tools start: no time budget left, using the Pumpkin start");
            return None;
        }
        let threads = rayon::current_num_threads().max(1) as i32;
        let limit = if cfg.start_mem_gb > 0.0 {
            Some((cfg.start_mem_gb * 1e9) as u64)
        } else {
            super::memory_limit_bytes()
        };

        let n = self.n;
        let use_bernstein = cfg.ortools_bernstein && cfg.num_queries > 0 && self.observed.is_some();
        if cfg.ortools_bernstein && !use_bernstein {
            warn!(
                "OR-Tools start: Bernstein requested but num_queries={} or observed lookup missing; falling back to flat levels",
                cfg.num_queries
            );
        }

        // Precompute observed probabilities for the sparse backbone and Bernstein scaling.
        let t1_obs: Vec<f64> = if use_bernstein {
            (0..n).map(|v| self.obs_prob(&[self.enc[v]]).unwrap_or(0.5)).collect()
        } else {
            Vec::new()
        };
        let need_pair_obs = self.observed.is_some() && n >= 2 && (use_bernstein || (cfg.ortools_backbone_k > 0 && cfg.ortools_backbone_k < n - 1));
        let pair_obs: Vec<((usize, usize), f64)> = if need_pair_obs {
            (0..n)
                .into_par_iter()
                .flat_map_iter(|i| {
                    ((i + 1)..n).map(move |j| ((i, j), self.obs_prob(&[self.enc[i], self.enc[j]]).unwrap_or(0.5)))
                })
                .collect()
        } else {
            Vec::new()
        };
        let mut pair_obs_mat: Vec<f64> = Vec::new();
        if use_bernstein {
            pair_obs_mat = vec![0.0; n * n];
            for &((i, j), p) in &pair_obs {
                pair_obs_mat[i * n + j] = p;
                pair_obs_mat[j * n + i] = p;
            }
        }
        let backbone: Vec<(usize, usize)> = if self.observed.is_some() && n >= 2 {
            build_backbone(n, cfg.ortools_backbone_k, &pair_obs)
        } else {
            (0..n).flat_map(|i| ((i + 1)..n).map(move |j| (i, j))).collect()
        };
        drop(pair_obs);
        let n_all_pairs = n.saturating_mul(n.saturating_sub(1)) / 2;
        info!(
            "OR-Tools solver: mode={}, backbone={}/{} pairs (k={}), target={}, opt_secs={}, opt_margin={}",
            if use_bernstein { "bernstein" } else { "flat" },
            backbone.len(),
            n_all_pairs,
            cfg.ortools_backbone_k,
            cfg.target_outputs,
            cfg.ortools_opt_secs,
            cfg.ortools_opt_margin
        );

        let backbone_set: FxHashSet<(usize, usize)> = backbone.iter().copied().collect();
        // Detect exact symmetries of `expected` (e.g. uniform grids in 2D..6D; never fires for gaussian/beta).
        let exact_sym = self
            .expected
            .and_then(|exp| ExactGridSymmetry::detect(&cfg.value_coords, exp));
        if let Some(ref sym) = exact_sym {
            info!(
                "OR-Tools solver: detected exact grid symmetry group (order {}), reflect={:?}, swap_adj={:?}",
                sym.group_order, sym.reflect, sym.swap_adj
            );
        }

        let levels: &[f64] = if use_bernstein { &cfg.ortools_z_levels } else { &cfg.ortools_levels };
        let eps = cfg.eps;
        let m_queries = cfg.num_queries;
        let mut pool: FxHashMap<Vec<i64>, i64> = FxHashMap::default();
        let mut mem_abort = false;

        for (lvl_idx, &level) in levels.iter().enumerate() {
            // Stop at the first feasible level — do not climb to looser levels just to pad toward target_outputs.
            if !pool.is_empty() || mem_abort {
                break;
            }
            let left = total_budget - started.elapsed().as_secs_f64();
            if left < 1.0 {
                summary.ortools_log.push(format!("{level}: no time left"));
                break;
            }
            let is_last_level = lvl_idx + 1 == levels.len();
            let lvl_tag = if use_bernstein {
                if level.is_finite() { format!("z={level}") } else { "z=inf".to_string() }
            } else {
                format!("f={level}")
            };
            let t_level = Instant::now();
            let pair_obs_ref = &pair_obs_mat;
            let pair_cap = |i: usize, j: usize| -> f64 {
                if use_bernstein {
                    bernstein_cap(pair_obs_ref[i * n + j], level, m_queries, eps)
                } else {
                    level * eps
                }
            };
            // Tight level cap on backbone edges; full global `eps` on lazily-added omitted edges so
            // a single tail outlier on a non-backbone edge never makes a feasible level infeasible.
            let edge_cap = |i: usize, j: usize| -> f64 {
                if backbone_set.contains(&(i, j)) {
                    pair_cap(i, j)
                } else {
                    eps
                }
            };
            let mut cand: Vec<Vec<i64>> = (0..n)
                .map(|v| {
                    let c1 = if use_bernstein {
                        bernstein_cap(t1_obs[v], level, m_queries, eps)
                    } else {
                        level * eps
                    };
                    self.candidates[v].iter().copied().filter(|&a| self.t1_err(v, a) <= c1).collect()
                })
                .collect();
            if cand.iter().any(Vec::is_empty) {
                summary.ortools_log.push(format!("{lvl_tag}: a record has no candidate within cap"));
                continue;
            }

            // Exact symmetry breaking: restrict one anchor record to a random coset of the fundamental domain.
            if let Some(ref sym) = exact_sym {
                let best_anchor = (0..n)
                    .filter_map(|v| {
                        let kept: Vec<i64> = cand[v]
                            .iter()
                            .copied()
                            .filter(|&val| sym.in_fundamental(&cfg.value_coords[val as usize]))
                            .collect();
                        (!kept.is_empty() && kept.len() < cand[v].len())
                            .then_some((kept.len(), std::cmp::Reverse(cand[v].len()), v, kept))
                    })
                    .min_by_key(|&(klen, rorig, _, _)| (klen, rorig));
                if let Some((_, _, v0, kept)) = best_anchor {
                    let old_len = cand[v0].len();
                    let new_len = kept.len();
                    cand[v0] = kept;
                    info!(
                        "OR-Tools solver: {lvl_tag}: symmetry anchor v={v0} restricted {old_len}->{new_len} candidates"
                    );
                }
            }

            let mut active: Vec<(usize, usize)> = backbone.clone();
            let mut active_set: FxHashSet<(usize, usize)> = active.iter().copied().collect();
            let level_budget = cfg.ortools_level_secs.min(left);

            // ---- Zero-RAM parallel 2-var arc-consistency pre-filter ----
            let ac_secs = (level_budget * 0.15).min(20.0).min((total_budget - started.elapsed().as_secs_f64()).max(0.0));
            let ac_t0 = Instant::now();
            let ac_before: usize = cand.iter().map(Vec::len).sum();
            let (ac_ok, ac_passes, ac_removed) = self.ac_prefilter(&mut cand, &active, &edge_cap, ac_secs);
            if !ac_ok {
                let msg = format!(
                    "{lvl_tag}: AC pre-filter proved infeasible (passes={ac_passes}, removed={ac_removed}, {:.1}s)",
                    ac_t0.elapsed().as_secs_f64()
                );
                info!("OR-Tools solver: {msg}");
                summary.ortools_log.push(msg);
                continue;
            }
            if ac_removed > 0 {
                let ac_after: usize = cand.iter().map(Vec::len).sum();
                let msg = format!(
                    "{lvl_tag}: AC pre-filter sum_cand {ac_before}->{ac_after} (passes={ac_passes}, {:.1}s)",
                    ac_t0.elapsed().as_secs_f64()
                );
                info!("OR-Tools solver: {msg}");
                summary.ortools_log.push(msg);
            }

            // ---- Chunked OR-Tools presolve (official presolve_domains; AllDifferent + Hall sets) ----
            let mut presolve_edges = active.clone();
            if use_bernstein && !pair_obs_mat.is_empty() {
                presolve_edges.sort_unstable_by(|&(i1, j1), &(i2, j2)| {
                    pair_obs_mat[i2 * n + j2].total_cmp(&pair_obs_mat[i1 * n + j1])
                });
            }
            let presolve_secs = (level_budget * 0.20).min(30.0).min((total_budget - started.elapsed().as_secs_f64()).max(0.0));
            let pre_t0 = Instant::now();
            let pre_sum: usize = cand.iter().map(Vec::len).sum();
            let (pre_ok, pre_passes, pre_removed, pre_oom) =
                self.chunked_ortools_presolve(&mut cand, &presolve_edges, &edge_cap, presolve_secs, limit, None);
            if !pre_ok {
                let msg = format!(
                    "{lvl_tag}: OR-Tools chunked presolve proved infeasible (passes={pre_passes}, removed={pre_removed}, {:.1}s)",
                    pre_t0.elapsed().as_secs_f64()
                );
                info!("OR-Tools solver: {msg}");
                summary.ortools_log.push(msg);
                continue;
            }
            if pre_removed > 0 || (pre_oom && pre_passes > 0) {
                let after_sum: usize = cand.iter().map(Vec::len).sum();
                let msg = format!(
                    "{lvl_tag}: OR-Tools chunked presolve sum_cand {pre_sum}->{after_sum} (passes={pre_passes}, oom={pre_oom}, {:.1}s)",
                    pre_t0.elapsed().as_secs_f64()
                );
                info!("OR-Tools solver: {msg}");
                summary.ortools_log.push(msg);
            }

            let phase_a_budget = (level_budget * 0.45).max(15.0).min((total_budget - started.elapsed().as_secs_f64()).max(0.0));
            let phase_a_start = Instant::now();

            // ---- Phase A: find a globally eps-consistent seed via lazy pair refinement ----
            let mut seed: Option<Vec<i64>> = None;
            let mut phase_a_rounds = 0usize;
            for round in 0..MAX_PHASE_A_ROUNDS {
                phase_a_rounds = round + 1;
                let a_left = (phase_a_budget - phase_a_start.elapsed().as_secs_f64())
                    .min(total_budget - started.elapsed().as_secs_f64());
                if a_left < 0.5 {
                    summary.ortools_log.push(format!("{lvl_tag}: PhaseA timeout (round {round})"));
                    break;
                }
                let (est_short, _) = self.estimate_active_rows(&cand, &active, &edge_cap);
                let Some(workers) = worker_cap(threads.min(MAX_PHASE_A_WORKERS), est_short, BYTES_PER_ROW, limit) else {
                    let msg = format!(
                        "{lvl_tag}: ~{est_short:.1e} table rows need ~{:.0} GB, too much for the memory limit",
                        est_short * BYTES_PER_ROW / 1e9
                    );
                    warn!("OR-Tools solver: {msg}");
                    summary.ortools_log.push(msg);
                    // Skip only this level: z=inf uses forbidden tables (no < yes) which can be smaller.
                    break;
                };
                let t_build = Instant::now();
                let Some((m, x, rows)) = self.build_2col_model(&cand, &active, &edge_cap) else {
                    summary.ortools_log.push(format!("{lvl_tag}: PhaseA infeasible (empty edge table, r={phase_a_rounds})"));
                    break;
                };
                let build_s = t_build.elapsed().as_secs_f64();
                let params = light_presolve_params(workers, a_left.min(60.0).max(1.0));
                let mut found: Option<Vec<i64>> = None;
                let stop = AtomicBool::new(false);
                let on_solution = Callbacks::default().on_solution(|r| {
                    found = Some(x.iter().map(|v| v.solution_value(r)).collect());
                    ControlFlow::Break(())
                });
                let (r, oom) = solve_within_memory(&m, &params, on_solution, &stop, limit);
                drop(m);
                if let Some(sol) = found {
                    let (global_err, mut viol_eps) = self.check_all_pairs_eps(&sol);
                    if let Some(err) = global_err {
                        pool.entry(sol.clone()).or_insert(err);
                        let msg = format!(
                            "{lvl_tag}: PhaseA found (r={phase_a_rounds}, edges={}/{n_all_pairs}, rows={rows:.2e}, w={workers}, build={build_s:.1}s, total={:.1}s, pool={})",
                            active.len(),
                            phase_a_start.elapsed().as_secs_f64(),
                            pool.len()
                        );
                        info!("OR-Tools solver: {msg}");
                        summary.ortools_log.push(msg);
                        seed = Some(sol);
                        break;
                    }
                    viol_eps.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
                    let mut added = 0usize;
                    for &((i, j), _) in &viol_eps {
                        if active_set.insert((i, j)) {
                            active.push((i, j));
                            added += 1;
                            if added >= PHASE_A_ADD_PAIRS {
                                break;
                            }
                        }
                    }
                    if added == 0 {
                        break;
                    }
                } else {
                    let status = if oom {
                        "stopped at 85% of the memory limit".to_string()
                    } else if r.status() == CpSolverStatus::Infeasible {
                        "infeasible".to_string()
                    } else {
                        format!("{:?}", r.status())
                    };
                    let msg = format!(
                        "{lvl_tag}: PhaseA {status} (r={phase_a_rounds}, edges={}/{n_all_pairs}, rows={rows:.2e}, w={workers}, build={build_s:.1}s, total={:.1}s)",
                        active.len(),
                        phase_a_start.elapsed().as_secs_f64()
                    );
                    info!("OR-Tools solver: {msg}");
                    summary.ortools_log.push(msg);
                    if oom {
                        mem_abort = true;
                    }
                    break;
                }
            }
            if (seed.is_some() || !pool.is_empty()) && summary.ortools_level.is_none() {
                // Keep JSON valid (serde_json rejects f64::INFINITY).
                summary.ortools_level = Some(if level.is_finite() { level } else { -1.0 });
            }
            if mem_abort || pool.len() >= cfg.target_outputs {
                continue;
            }
            let Some(mut seed_sol) = seed else {
                continue;
            };

            // ---- Phase B: 2-step Optimize -> Enumerate (with automatic feasibility-enum fallback) ----
            let mut force_feas_only = false;
            let mut ran_cost_capped_exhausted_on_last = false;
            for enum_round in 0..MAX_PHASE_B_ROUNDS {
                if pool.len() >= cfg.target_outputs || mem_abort {
                    break;
                }
                let rem = (total_budget - started.elapsed().as_secs_f64())
                    .min((level_budget - t_level.elapsed().as_secs_f64()).max(15.0));
                if rem < 1.0 {
                    break;
                }
                let (est_short, est_yes) = self.estimate_active_rows(&cand, &active, &edge_cap);
                let try_opt = !force_feas_only
                    && cfg.ortools_opt_secs > 0.0
                    && limit.map_or(true, |l| est_yes * BYTES_PER_COST_ROW <= 0.7 * l as f64 - super::rss_bytes() as f64);

                let mut used_opt_enum = false;
                let mut rejected = 0usize;
                let mut rej_counts: FxHashMap<(usize, usize), usize> = FxHashMap::default();
                let mut enum_complete = false;
                let mut enum_oom = false;
                let mut enum_ran = false;

                if try_opt {
                    let t_opt = Instant::now();
                    let cur: &[i64] = &seed_sol;
                    let tables: Vec<Vec<[i64; 3]>> = active
                        .par_iter()
                        .map(|&(i, j)| {
                            let cap = edge_cap(i, j);
                            cand[i]
                                .iter()
                                .flat_map(|&a| {
                                    cand[j].iter().filter_map(move |&b| {
                                        let keep = a != b && ((a == cur[i] && b == cur[j]) || self.within(i, j, a, b, cap));
                                        keep.then(|| [a, b, self.pair_cost(i, j, a, b).unwrap_or(0)])
                                    })
                                })
                                .collect()
                        })
                        .collect();
                    let rows: usize = tables.iter().map(Vec::len).sum();
                    let cost_room_ok = limit.map_or(true, |l| {
                        rows as f64 * BYTES_PER_COST_ROW <= 0.7 * l as f64 - super::rss_bytes() as f64
                    });
                    if !cost_room_ok {
                        let msg = format!(
                            "{lvl_tag}: PhaseB opt skipped ({rows:.2e} cost rows > mem limit), falling back to feasibility enumeration"
                        );
                        warn!("OR-Tools solver: {msg}");
                        summary.ortools_log.push(msg);
                        drop(tables);
                        force_feas_only = true;
                    } else {
                        let max_cost = tables
                            .iter()
                            .flatten()
                            .map(|r| r[2])
                            .chain((0..n).flat_map(|v| {
                                let t1_v = &self.t1_cost[v];
                                cand[v].iter().map(move |a| t1_v.get(a).copied().unwrap_or(0))
                            }))
                            .max()
                            .unwrap_or(0);
                        let step = ((max_cost + COST_LEVELS - 1) / COST_LEVELS).max(1);
                        let up = |c: i64| (c + step - 1) / step;

                        let mut m = CpModelBuilder::default();
                        let x: Vec<IntVar> = cand.iter().map(|c| m.new_int_var_from_values(c.iter().copied())).collect();
                        m.add_all_different(x.iter().copied());
                        let mut total = LinearExpr::default();
                        for v in 0..n {
                            let t1_v = &self.t1_cost[v];
                            let r: Vec<[i64; 2]> = cand[v]
                                .iter()
                                .map(|&a| [a, up(t1_v.get(&a).copied().unwrap_or(0))])
                                .collect();
                            let cmax = r.iter().map(|row| row[1]).max().unwrap_or(0);
                            let c = m.new_int_var([(0, cmax)]);
                            m.add_allowed_assignments([x[v], c], r);
                            m.add_hint(c, up(t1_v.get(&seed_sol[v]).copied().unwrap_or(0)));
                            total += c;
                        }
                        for (&(i, j), t) in active.iter().zip(&tables) {
                            let cmax = t.iter().map(|row| up(row[2])).max().unwrap_or(0);
                            let c = m.new_int_var([(0, cmax)]);
                            m.add_allowed_assignments([x[i], x[j], c], t.iter().map(|row| [row[0], row[1], up(row[2])]));
                            m.add_hint(c, up(self.pair_cost(i, j, seed_sol[i], seed_sol[j]).unwrap_or(0)));
                            total += c;
                        }
                        drop(tables);
                        for (v, &xv) in x.iter().enumerate() {
                            m.add_hint(xv, seed_sol[v]);
                        }
                        let total_expr = total.clone();
                        m.minimize(total);

                        let opt_workers = worker_cap(threads, rows as f64, BYTES_PER_COST_ROW, limit).unwrap_or(1);
                        let opt_secs = cfg.ortools_opt_secs.min(rem * 0.6).max(5.0).min(rem);
                        // DEFAULT presolve for optimization mode (no linearization_level=0).
                        let opt_params = SatParameters {
                            num_workers: Some(opt_workers),
                            max_time_in_seconds: Some(opt_secs),
                            ..Default::default()
                        };
                        let mut best_resp: Option<CpSolverResponse> = None;
                        let stop = AtomicBool::new(false);
                        let on_solution = Callbacks::default().on_solution(|r| {
                            best_resp = Some(r.clone());
                            ControlFlow::Continue(())
                        });
                        let (r, oom_opt) = solve_within_memory(&m, &opt_params, on_solution, &stop, limit);
                        let opt_status = r.status();
                        let opt_resp = if !r.solution.is_empty() { Some(r) } else { best_resp };
                        if !oom_opt {
                            if let Some(resp) = opt_resp {
                                let opt_sol: Vec<i64> = x.iter().map(|v| v.solution_value(&resp)).collect();
                                if let Some(err) = self.check_global_eps(&opt_sol) {
                                    pool.entry(opt_sol.clone()).or_insert(err);
                                }
                                seed_sol = opt_sol;
                                if pool.len() >= cfg.target_outputs {
                                    let msg = format!(
                                        "{lvl_tag}: PhaseB opt {:?} hit target pool={} ({rows:.2e} cost rows, {:.1}s)",
                                        opt_status,
                                        pool.len(),
                                        t_opt.elapsed().as_secs_f64()
                                    );
                                    info!("OR-Tools solver: {msg}");
                                    summary.ortools_log.push(msg);
                                    break;
                                }
                                let opt_val = resp.objective_value;
                                let cost_cap = ((opt_val * cfg.ortools_opt_margin).ceil() as i64)
                                    .max(opt_val.ceil() as i64);
                                m.del_objective();
                                m.add_le(total_expr, cost_cap);
                                m.del_hints();
                                if resp.solution.len() == m.proto().variables.len() {
                                    m.set_hints_from(&resp);
                                }
                                let enum_rem = (total_budget - started.elapsed().as_secs_f64())
                                    .min((level_budget - t_level.elapsed().as_secs_f64()).max(10.0))
                                    .max(1.0);
                                let enum_params = SatParameters {
                                    max_time_in_seconds: Some(enum_rem),
                                    ..Default::default()
                                };
                                let (_er, complete, oom_e) = enumerate_within_memory(&m, &enum_params, limit, |sol_r| {
                                    let sol: Vec<i64> = x.iter().map(|v| v.solution_value(sol_r)).collect();
                                    if pool.contains_key(&sol) {
                                        return ControlFlow::Continue(());
                                    }
                                    match self.check_global_eps_with_violations(&sol, &active_set) {
                                        Ok(err) => {
                                            pool.insert(sol, err);
                                            if pool.len() >= cfg.target_outputs {
                                                return ControlFlow::Break(());
                                            }
                                        }
                                        Err(viols) => {
                                            rejected += 1;
                                            for edge in viols {
                                                *rej_counts.entry(edge).or_insert(0) += 1;
                                            }
                                            if rejected >= PHASE_B_MAX_REJECTED {
                                                return ControlFlow::Break(());
                                            }
                                        }
                                    }
                                    ControlFlow::Continue(())
                                });
                                enum_complete = complete;
                                enum_oom = oom_e;
                                enum_ran = true;
                                used_opt_enum = true;
                                let msg = format!(
                                    "{lvl_tag}: PhaseB opt={opt_status:?}(obj={opt_val}, cap={cost_cap}, rows={rows:.2e}, w={opt_workers}) -> enum r={} pool={} rej={rejected} complete={complete} oom={oom_e} edges={}/{n_all_pairs} t={:.1}s",
                                    enum_round + 1,
                                    pool.len(),
                                    active.len(),
                                    t_opt.elapsed().as_secs_f64()
                                );
                                info!("OR-Tools solver: {msg}");
                                summary.ortools_log.push(msg);
                            } else {
                                let msg = format!(
                                    "{lvl_tag}: PhaseB opt={opt_status:?} produced no solution, falling back to feasibility enumeration"
                                );
                                warn!("OR-Tools solver: {msg}");
                                summary.ortools_log.push(msg);
                                force_feas_only = true;
                            }
                        } else {
                            let msg = format!(
                                "{lvl_tag}: PhaseB opt hit 85% memory limit ({rows:.2e} cost rows), falling back to feasibility enumeration"
                            );
                            warn!("OR-Tools solver: {msg}");
                            summary.ortools_log.push(msg);
                            force_feas_only = true;
                        }
                        drop(m);
                    }
                } else if !force_feas_only && cfg.ortools_opt_secs > 0.0 {
                    let msg = format!(
                        "{lvl_tag}: PhaseB opt skipped (est {est_yes:.2e} cost rows > mem limit), falling back to feasibility enumeration"
                    );
                    info!("OR-Tools solver: {msg}");
                    summary.ortools_log.push(msg);
                    force_feas_only = true;
                }

                // Feasibility enumeration fallback (runs when opt was skipped/failed/OOMed, or after
                // cost-capped exhaustion on the final full-`eps` level).
                if !enum_ran {
                    let Some(_w) = worker_cap(threads, est_short, BYTES_PER_ROW, limit) else {
                        let msg = format!(
                            "{lvl_tag}: PhaseB feasibility enum skipped (~{est_short:.1e} rows > mem limit)"
                        );
                        warn!("OR-Tools solver: {msg}");
                        summary.ortools_log.push(msg);
                        break;
                    };
                    let t_enum = Instant::now();
                    let Some((mut m, x, rows)) = self.build_2col_model(&cand, &active, &edge_cap) else {
                        summary.ortools_log.push(format!("{lvl_tag}: PhaseB feasibility enum infeasible (empty edge table)"));
                        break;
                    };
                    for (v, &xv) in x.iter().enumerate() {
                        if cand[v].contains(&seed_sol[v]) {
                            m.add_hint(xv, seed_sol[v]);
                        }
                    }
                    let enum_rem = (total_budget - started.elapsed().as_secs_f64())
                        .min((level_budget - t_level.elapsed().as_secs_f64()).max(10.0))
                        .max(1.0);
                    let enum_params = light_presolve_params(1, enum_rem);
                    let (_er, complete, oom_e) = enumerate_within_memory(&m, &enum_params, limit, |sol_r| {
                        let sol: Vec<i64> = x.iter().map(|v| v.solution_value(sol_r)).collect();
                        if pool.contains_key(&sol) {
                            return ControlFlow::Continue(());
                        }
                        match self.check_global_eps_with_violations(&sol, &active_set) {
                            Ok(err) => {
                                pool.insert(sol, err);
                                if pool.len() >= cfg.target_outputs {
                                    return ControlFlow::Break(());
                                }
                            }
                            Err(viols) => {
                                rejected += 1;
                                for edge in viols {
                                    *rej_counts.entry(edge).or_insert(0) += 1;
                                }
                                if rejected >= PHASE_B_MAX_REJECTED {
                                    return ControlFlow::Break(());
                                }
                            }
                        }
                        ControlFlow::Continue(())
                    });
                    enum_complete = complete;
                    enum_oom = oom_e;
                    let msg = format!(
                        "{lvl_tag}: PhaseB feas-enum r={} pool={} rej={rejected} complete={complete} oom={oom_e} edges={}/{n_all_pairs} rows={rows:.2e} t={:.1}s",
                        enum_round + 1,
                        pool.len(),
                        active.len(),
                        t_enum.elapsed().as_secs_f64()
                    );
                    info!("OR-Tools solver: {msg}");
                    summary.ortools_log.push(msg);
                }

                if pool.len() >= cfg.target_outputs {
                    break;
                }
                if enum_oom {
                    mem_abort = true;
                    break;
                }
                if rejected >= PHASE_B_MAX_REJECTED && !rej_counts.is_empty() {
                    let mut ranked: Vec<((usize, usize), usize)> = rej_counts.into_iter().collect();
                    ranked.sort_unstable_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                    let mut added = 0usize;
                    for (edge, _) in ranked {
                        if active_set.insert(edge) {
                            active.push(edge);
                            added += 1;
                            if added >= PHASE_B_ADD_PAIRS {
                                break;
                            }
                        }
                    }
                    if added > 0 {
                        continue;
                    }
                }
                // Only fall back to uncapped feasibility enumeration on the final level if pool is still empty.
                if pool.is_empty() && used_opt_enum && enum_complete && is_last_level && !ran_cost_capped_exhausted_on_last {
                    ran_cost_capped_exhausted_on_last = true;
                    force_feas_only = true;
                    continue;
                }
                break;
            }
        }

        summary.ortools_secs = started.elapsed().as_secs_f64();
        if pool.is_empty() {
            warn!("OR-Tools solver: no globally consistent DB found in {:.1}s, falling back to Pumpkin LNS", summary.ortools_secs);
            return None;
        }
        let mut out: Vec<ScoredReconstruction> = pool
            .into_iter()
            .map(|(assignment, total_error)| ScoredReconstruction { assignment, total_error })
            .collect();
        out.sort_by(|a, b| a.total_error.cmp(&b.total_error).then_with(|| a.assignment.cmp(&b.assignment)));
        out.truncate(cfg.target_outputs);
        info!(
            "OR-Tools solver: returning {} distinct globally consistent DBs in {:.1}s (best error {})",
            out.len(),
            summary.ortools_secs,
            out[0].total_error
        );
        Some(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::LAMA::mini_solver::{CpModel, TableConstraint};

    /// 4 records, 6 values each; `err` = distance of a pair / record holding the wrong values. eps = 1.
    fn start(err: f64, levels: Vec<f64>, mem_gb: f64) -> (Option<Vec<ScoredReconstruction>>, LnsSummary) {
        let mut t1 = CpModel::new(None);
        t1.num_vars = 4;
        for v in 0..4 {
            t1.table_constraints.push(TableConstraint {
                vars: vec![v],
                values: (0..6).map(|a| vec![a]).collect(),
                costs: vec![0; 6],
            });
        }
        let validator = move |enc: &[i64], x: &[i64]| -> (bool, f64) {
            let e = if enc == x { 0.22 } else { err };
            (e <= 1.0, e)
        };
        let lns = PairLns::new(&t1, vec![0, 1, 2, 3], 5, &validator);
        let cfg = LnsConfig {
            ortools_start: true,
            ortools_bernstein: false,
            ortools_levels: levels,
            target_outputs: 1,
            eps: 1.0,
            start_mem_gb: mem_gb,
            ..LnsConfig::default()
        };
        let mut summary = LnsSummary::default();
        let found = lns.ortools_start(&cfg, &mut summary);
        (found, summary)
    }

    #[test]
    fn climbs_to_the_tightest_level_with_a_database() {
        let (found, summary) = start(0.6, vec![0.1, 0.2, 0.3, 1.0], 64.0);
        let out = found.expect("expected consistent DB");
        assert_eq!(out[0].assignment, vec![0, 1, 2, 3], "only the truth is within 0.3 x eps");
        assert_eq!(summary.ortools_level, Some(0.3));
        assert!(summary.ortools_log.len() >= 3, "{:?}", summary.ortools_log);
    }

    #[test]
    fn falls_back_when_nothing_is_found_or_fits() {
        assert!(start(0.6, vec![0.1, 0.2], 64.0).0.is_none());
        let (found, summary) = start(0.6, vec![0.3], 1e-6);
        assert!(found.is_none());
        assert!(summary.ortools_log[0].contains("memory limit"), "{:?}", summary.ortools_log);
    }

    #[test]
    fn bernstein_backbone_enumerates_up_to_target() {
        let mut t1 = CpModel::new(None);
        t1.num_vars = 4;
        for v in 0..4 {
            t1.table_constraints.push(TableConstraint {
                vars: vec![v],
                values: (0..6).map(|a| vec![a]).collect(),
                costs: vec![0; 6],
            });
        }
        let validator = |_enc: &[i64], _x: &[i64]| -> (bool, f64) { (true, 0.01) };
        let obs = |_enc: &[i64]| -> f64 { 0.25 };
        let lns = PairLns::new(&t1, vec![0, 1, 2, 3], 5, &validator).with_observed(&obs);
        let cfg = LnsConfig {
            ortools_start: true,
            ortools_bernstein: true,
            num_queries: 1000,
            target_outputs: 5,
            eps: 0.1,
            start_mem_gb: 64.0,
            ..LnsConfig::default()
        };
        let mut summary = LnsSummary::default();
        let out = lns.ortools_start(&cfg, &mut summary).expect("expected enumerated DBs");
        assert_eq!(out.len(), 5);
        for rec in &out {
            assert!(lns.check_global_eps(&rec.assignment).is_some());
        }
    }

    #[test]
    fn chunked_ortools_presolve_is_sound_superset_of_full_presolve() {
        use rand::{Rng, SeedableRng};

        // Deterministic 10x10 grid (n = 22 points, 100 cells, 3,025 canonical hyperrectangles).
        let side = 10usize;
        let cells = side * side;
        let mut coords: Vec<(usize, usize)> = Vec::with_capacity(cells);
        for x in 0..side {
            for y in 0..side {
                coords.push((x, y));
            }
        }
        let enc: Vec<i64> = vec![
            1, 4, 12, 17, 23, 28, 31, 35, 39, 44, 46, 52, 55, 61, 67, 73, 78, 82, 86, 91, 94, 98,
        ];
        let n = enc.len();
        let mut var_of_enc = vec![usize::MAX; cells];
        for (v, &e) in enc.iter().enumerate() {
            var_of_enc[e as usize] = v;
        }

        // Canonical lexicographic (x0, y0, x1, y1) queries and Gaussian weights.
        let mut queries: Vec<(usize, usize, usize, usize)> = Vec::new();
        for x0 in 0..side {
            for y0 in 0..side {
                for x1 in x0..side {
                    for y1 in y0..side {
                        queries.push((x0, y0, x1, y1));
                    }
                }
            }
        }
        let q_len = queries.len();
        let mu = q_len as f64 / 2.0;
        let sd = q_len as f64 / 6.0;
        let mut w: Vec<f64> = (0..q_len)
            .map(|i| (-0.5 * ((i as f64 - mu) / sd).powi(2)).exp())
            .collect();
        let w_sum: f64 = w.iter().sum();
        for x in &mut w {
            *x /= w_sum;
        }
        let mut cdf = Vec::with_capacity(q_len);
        let mut acc = 0.0;
        for &x in &w {
            acc += x;
            cdf.push(acc);
        }

        // Exact expected enclosing probabilities for singletons and pairs.
        let mut exp_t1 = vec![0.0f64; cells];
        let mut exp_pair = vec![0.0f64; cells * cells];
        for (qi, &(x0, y0, x1, y1)) in queries.iter().enumerate() {
            let wt = w[qi];
            let mut inside = Vec::with_capacity(cells);
            for (c, &(cx, cy)) in coords.iter().enumerate() {
                if x0 <= cx && cx <= x1 && y0 <= cy && cy <= y1 {
                    exp_t1[c] += wt;
                    inside.push(c);
                }
            }
            for &a in &inside {
                let row = a * cells;
                for &b in &inside {
                    exp_pair[row + b] += wt;
                }
            }
        }

        // Deterministic 30% query sample (m = 908).
        let m = (0.30 * q_len as f64).ceil() as usize;
        let mut rng = rand::rngs::StdRng::seed_from_u64(123);
        let mut t1_counts = vec![0usize; n];
        let mut pair_counts = vec![0usize; n * n];
        let mut hit = Vec::with_capacity(n);
        for _ in 0..m {
            let u: f64 = rng.gen();
            let qi = cdf.partition_point(|&c| c <= u).min(q_len - 1);
            let (x0, y0, x1, y1) = queries[qi];
            hit.clear();
            for (v, &e) in enc.iter().enumerate() {
                let (cx, cy) = coords[e as usize];
                if x0 <= cx && cx <= x1 && y0 <= cy && cy <= y1 {
                    t1_counts[v] += 1;
                    hit.push(v);
                }
            }
            for &i in &hit {
                for &j in &hit {
                    pair_counts[i * n + j] += 1;
                }
            }
        }
        let t1_obs: Vec<f64> = t1_counts.iter().map(|&c| c as f64 / m as f64).collect();
        let obs_pair: Vec<f64> = pair_counts.iter().map(|&c| c as f64 / m as f64).collect();
        let vc = (m as f64).log2().floor() as usize + 1;
        let eps = ((0.5 / m as f64) * (vc as f64 + 10.0f64.ln())).sqrt();

        let mut t1 = CpModel::new(None);
        t1.num_vars = n;
        for v in 0..n {
            t1.table_constraints.push(TableConstraint {
                vars: vec![v],
                values: (0..cells as i64).map(|a| vec![a]).collect(),
                costs: vec![0; cells],
            });
        }
        let exp_t1_v = exp_t1.clone();
        let exp_pair_v = exp_pair.clone();
        let t1_obs_v = t1_obs.clone();
        let obs_pair_v = obs_pair.clone();
        let var_of_enc_v = var_of_enc.clone();
        let validator = move |e: &[i64], x: &[i64]| -> (bool, f64) {
            if e.len() == 1 {
                let v = var_of_enc_v[e[0] as usize];
                let err = (t1_obs_v[v] - exp_t1_v[x[0] as usize]).abs();
                (err <= eps, err)
            } else {
                let vi = var_of_enc_v[e[0] as usize];
                let vj = var_of_enc_v[e[1] as usize];
                let err = (obs_pair_v[vi * n + vj] - exp_pair_v[x[0] as usize * cells + x[1] as usize]).abs();
                (err <= eps, err)
            }
        };
        let lns = PairLns::new(&t1, enc.clone(), (cells - 1) as i64, &validator);
        let edges: Vec<(usize, usize)> = (0..n).flat_map(|i| ((i + 1)..n).map(move |j| (i, j))).collect();

        let mut saw_pruning = false;
        for z in [1.5f64, 2.0, 2.5, 3.0] {
            let cands0: Vec<Vec<i64>> = (0..n)
                .map(|v| {
                    let c1 = bernstein_cap(t1_obs[v], z, m, eps);
                    (0..cells as i64).filter(|&a| lns.t1_err(v, a) <= c1).collect()
                })
                .collect();
            if cands0.iter().any(Vec::is_empty) {
                continue;
            }
            let c2_mat: Vec<f64> = obs_pair.iter().map(|&p| bernstein_cap(p, z, m, eps)).collect();
            let pair_cap = |i: usize, j: usize| c2_mat[i * n + j];

            // Single-shot OR-Tools presolve on all 231 edges.
            let params = SatParameters {
                num_workers: Some(1),
                max_time_in_seconds: Some(30.0),
                linearization_level: Some(0),
                cp_model_probing_level: Some(0),
                symmetry_level: Some(0),
                ..Default::default()
            };
            let full_res = lns
                .build_2col_model(&cands0, &edges, &pair_cap)
                .map(|(fm, _, _)| fm.presolve_domains(&params, None));

            // Chunked OR-Tools presolve (15-edge chunks).
            let mut chunked = cands0.clone();
            let (ch_ok, _passes, removed, oom) =
                lns.chunked_ortools_presolve(&mut chunked, &edges, &pair_cap, 30.0, Some(64_000_000_000), Some(15));
            assert!(!oom);
            if removed > 0 {
                saw_pruning = true;
            }

            match full_res {
                None | Some(Ok(None)) => {
                    // Full presolve proved infeasible: chunked may return infeasible or a sound superset.
                }
                Some(Ok(Some(full_doms))) => {
                    assert!(ch_ok, "z={z}: chunked presolve returned infeasible while full presolve was feasible");
                    for v in 0..n {
                        for &val in &full_doms[v] {
                            if chunked[v].binary_search(&val).is_err() {
                                // Chunked presolve may prune strictly tighter than single-shot full
                                // presolve by iterating smaller chunks to fixpoint; prove with the
                                // full model that `val` is genuinely infeasible (zero lost solutions).
                                let (mut pin_m, pin_x, _) = lns
                                    .build_2col_model(&cands0, &edges, &pair_cap)
                                    .expect("full model feasible");
                                pin_m.add_eq(pin_x[v], val);
                                let pin_resp = pin_m.solve_with_parameters(&SatParameters {
                                    num_workers: Some(1),
                                    max_time_in_seconds: Some(10.0),
                                    ..Default::default()
                                });
                                assert_eq!(
                                    pin_resp.status(),
                                    CpSolverStatus::Infeasible,
                                    "z={z}, v={v}, val={val}: dropped by chunked presolve but NOT proven infeasible in full model (status {:?})",
                                    pin_resp.status()
                                );
                            }
                        }
                        assert!(
                            chunked[v].binary_search(&enc[v]).is_ok(),
                            "z={z}, v={v}: true value {} dropped by chunked presolve",
                            enc[v]
                        );
                    }
                }
                Some(Err(status)) => panic!("z={z}: unexpected full presolve status {status:?}"),
            }
        }
        assert!(saw_pruning, "expected at least one z-level to exercise non-trivial presolve pruning");
    }

    #[test]
    fn phase_a_worker_cap_is_less_than_8() {
        assert!((1..8).contains(&MAX_PHASE_A_WORKERS));
        let uncapped = worker_cap(32_i32.min(MAX_PHASE_A_WORKERS), 1e6, BYTES_PER_ROW, None);
        assert!(matches!(uncapped, Some(w) if (1..8).contains(&w)), "{uncapped:?}");
        let capped = worker_cap(32_i32.min(MAX_PHASE_A_WORKERS), 1e6, BYTES_PER_ROW, Some(256_000_000_000));
        assert!(matches!(capped, Some(w) if (1..8).contains(&w)), "{capped:?}");
    }

    #[test]
    fn stops_at_first_feasible_level_without_padding_to_target() {
        // Only assignment [0, 1, 2, 3] has error <= 0.3; wrong values have error 0.6 (valid at f=1.0).
        // Even with target_outputs = 10, ortools_start must stop at f=0.3 and return ONLY that 1 DB.
        let mut t1 = CpModel::new(None);
        t1.num_vars = 4;
        for v in 0..4 {
            t1.table_constraints.push(TableConstraint {
                vars: vec![v],
                values: (0..6).map(|a| vec![a]).collect(),
                costs: vec![0; 6],
            });
        }
        let validator = |enc: &[i64], x: &[i64]| -> (bool, f64) {
            let e = if enc == x { 0.22 } else { 0.6 };
            (e <= 1.0, e)
        };
        let lns = PairLns::new(&t1, vec![0, 1, 2, 3], 5, &validator);
        let cfg = LnsConfig {
            ortools_start: true,
            ortools_bernstein: false,
            ortools_levels: vec![0.1, 0.3, 1.0],
            target_outputs: 10,
            eps: 1.0,
            start_mem_gb: 64.0,
            ..LnsConfig::default()
        };
        let mut summary = LnsSummary::default();
        let out = lns.ortools_start(&cfg, &mut summary).expect("expected consistent DB");
        assert_eq!(out.len(), 1, "must stop at first feasible level and not pad to target_outputs");
        assert_eq!(out[0].assignment, vec![0, 1, 2, 3]);
        assert_eq!(summary.ortools_level, Some(0.3));
    }

    #[test]
    fn exact_symmetry_detection_and_ac_prefilter() {
        // 4x4 uniform-like enclosing probability (depends only on centered box shape).
        let side = 4i64;
        let mut coords: Vec<Vec<i64>> = Vec::new();
        for x in 0..side {
            for y in 0..side {
                coords.push(vec![x, y]);
            }
        }
        let n_cells = coords.len();
        let total_rects = (side * (side + 1) / 2).pow(2) as f64;
        let uniform_exp = |vals: &[i64]| -> f64 {
            let (mut lo0, mut hi0) = (coords[vals[0] as usize][0], coords[vals[0] as usize][0]);
            let (mut lo1, mut hi1) = (coords[vals[0] as usize][1], coords[vals[0] as usize][1]);
            for &v in &vals[1..] {
                let c = &coords[v as usize];
                lo0 = lo0.min(c[0]); hi0 = hi0.max(c[0]);
                lo1 = lo1.min(c[1]); hi1 = hi1.max(c[1]);
            }
            let w0 = (lo0 + 1) * (side - hi0);
            let w1 = (lo1 + 1) * (side - hi1);
            (w0 * w1) as f64 / total_rects
        };
        let sym = ExactGridSymmetry::detect(&coords, &uniform_exp)
            .expect("uniform 4x4 grid must detect exact D4 symmetry");
        assert_eq!(sym.reflect, vec![true, true]);
        assert_eq!(sym.swap_adj, vec![true]);
        assert_eq!(sym.group_order, 8);

        // Partially asymmetric distribution (breaks x-reflection and swap, keeps y-reflection).
        let asym_x = |vals: &[i64]| -> f64 {
            uniform_exp(vals) + 1e-3 * (coords[vals[0] as usize][0] as f64)
        };
        let sym_x = ExactGridSymmetry::detect(&coords, &asym_x)
            .expect("y-axis remains symmetric");
        assert_eq!(sym_x.reflect, vec![false, true]);
        assert_eq!(sym_x.swap_adj, vec![false]);
        assert_eq!(sym_x.group_order, 2);

        // Fully asymmetric distribution must NOT trigger exact symmetry detection.
        let asym_xy = |vals: &[i64]| -> f64 {
            uniform_exp(vals)
                + 1e-3 * (coords[vals[0] as usize][0] as f64)
                + 2e-3 * (coords[vals[0] as usize][1] as f64)
        };
        assert!(ExactGridSymmetry::detect(&coords, &asym_xy).is_none());

        // Soundness check: any point has a D4 image inside the fundamental domain.
        let mut inside_count = 0usize;
        for c in &coords {
            if sym.in_fundamental(c) {
                inside_count += 1;
            }
        }
        assert!((1..=n_cells / 2).contains(&inside_count), "inside_count={inside_count}");

        // Soundness check of ac_prefilter on a tiny 3-var instance.
        let mut t1 = CpModel::new(None);
        t1.num_vars = 3;
        for v in 0..3 {
            t1.table_constraints.push(TableConstraint {
                vars: vec![v],
                values: (0..4).map(|a| vec![a]).collect(),
                costs: vec![0; 4],
            });
        }
        let validator = |enc: &[i64], x: &[i64]| -> (bool, f64) {
            // Only truth (0,1,2) satisfies pair constraints within 0.05.
            let e = if enc == x { 0.01 } else { 0.2 };
            (e <= 0.5, e)
        };
        let lns = PairLns::new(&t1, vec![0, 1, 2], 3, &validator);
        let mut cand = vec![vec![0, 1, 2, 3]; 3];
        let edges = vec![(0, 1), (1, 2), (0, 2)];
        let (ok, _passes, removed) = lns.ac_prefilter(&mut cand, &edges, &|_, _| 0.05, 5.0);
        assert!(ok);
        assert_eq!(removed, 9);
        assert_eq!(cand, vec![vec![0], vec![1], vec![2]]);
    }
}
