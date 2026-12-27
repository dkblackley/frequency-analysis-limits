use crate::dataloader::unflatten_nd;
use indicatif::{ParallelProgressIterator, ProgressBar, ProgressStyle};
use itertools::Itertools;
use log::{debug, info, warn};
use pumpkin_solver::conflict_resolvers::resolvers::ResolutionResolver;
use pumpkin_solver::core::branching::branchers::independent_variable_value_brancher::IndependentVariableValueBrancher;
use pumpkin_solver::core::branching::value_selection::InDomainMin;
use pumpkin_solver::core::branching::Brancher;
use pumpkin_solver::core::results::solution_iterator::IteratedSolution;
use pumpkin_solver::core::results::ProblemSolution;
use pumpkin_solver::core::termination::TerminationCondition;
use pumpkin_solver::{all_different, equals, table, Solver as PumpkinSolver};
use rayon::prelude::*;
use serde::Serialize;
use std::collections::HashMap;
use std::env;
use std::env::var;
use std::fs::File;
use std::io::Write;
use std::io::{BufRead, BufReader};
use std::process::{Command, Stdio};
use std::thread;
use rand::{Rng};
use pumpkin_solver::core::predicate;
use pumpkin_solver::core::predicates::Predicate;
use pumpkin_solver::core::results::SatisfactionResultUnderAssumptions;
use pumpkin_solver::core::termination::TimeBudget;
use pumpkin_solver::core::variables::{DomainId, TransformableVariable};
use rand::rngs::StdRng;
use rand::seq::SliceRandom;
use rand::SeedableRng;
use std::collections::HashSet;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;
use std::collections::BTreeSet;
use std::sync::Mutex;


/// One reconstruction found by `CpModel::min_error_lns`, with its total matching error.
#[derive(Clone, Debug)]
pub struct ScoredReconstruction {
    /// assignment[var_index] = plaintext value given to that record
    pub assignment: Vec<i64>,
    /// Sum over every t-tuple of its cost (squared frequency error), or `OUTSIDE_EPSILON`
    /// for a t-tuple whose values are not in its table. Below `OUTSIDE_EPSILON` = every
    /// t-tuple is within epsilon, i.e. a database plain LAMa would also accept.
    pub total_error: i64,
}

/// A mock for the original cp_sat IntVar
#[derive(Hash, Eq, PartialEq, Clone, Copy, Debug)]
pub struct IntVar(pub usize);

/// Our drop-in replacement for CpModelProto.
/// It holds the global state of the model as it builds up across t-rounds.
#[derive(Clone, Debug, Default)]
pub struct CpModel {
    pub num_vars: usize,
    pub all_different: bool,
    pub table_constraints: Vec<TableConstraint>,
    run_id: String,
    pub limit: Option<usize>,
    /// Perfect setting: optional cap on total enumerated databases (`None` = unlimited).
    /// Kept separate from `limit` (which activates the legacy sampled LNS path).
    pub max_solutions: Option<usize>,
    /// Perfect setting, t = 2: the pair constraints as bits or direct oracle + one propagator
    /// instead of table_constraints (see lazy_pairs.rs). None everywhere else.
    pub lazy_pairs: Option<std::sync::Arc<crate::LAMA::lazy_pairs::LazyPairOracle>>,
}

#[derive(Clone, Debug)]
pub struct TableConstraint {
    pub vars: Vec<usize>,
    pub values: Vec<Vec<i64>>,
    pub costs: Vec<i64>,
}

#[derive(Serialize)]
pub struct ConstraintMeta {
    pub var_ids: Vec<usize>,
    pub start_idx: usize,
    pub length: usize,
    pub tuple_size: usize,
}

/// Hole-aware FirstFail (MRV) `VariableSelector` for Pumpkin: picks the unfixed
/// variable with the fewest remaining values (counting actual values via `contains`,
/// not just `ub - lb`), early-stopping once a domain of size 2 is found.
#[derive(Debug)]
struct ExactFirstFail {
    vars: Vec<DomainId>,
}

impl pumpkin_solver::core::branching::variable_selection::VariableSelector<DomainId>
    for ExactFirstFail
{
    fn select_variable(
        &mut self,
        context: &mut pumpkin_solver::core::branching::SelectionContext,
    ) -> Option<DomainId> {
        let mut best_var: Option<DomainId> = None;
        let mut best_count = i32::MAX;
        for &v in &self.vars {
            let lb = context.lower_bound(v);
            let ub = context.upper_bound(v);
            if lb == ub {
                continue;
            }
            let mut count = 0;
            for val in lb..=ub {
                if context.contains(v, val) {
                    count += 1;
                    if count >= best_count {
                        break;
                    }
                }
            }
            if count < best_count {
                best_count = count;
                best_var = Some(v);
                if best_count <= 2 {
                    break;
                }
            }
        }
        best_var
    }

    fn subscribe_to_events(&self) -> Vec<pumpkin_solver::core::branching::BrancherEvent> {
        vec![]
    }
}

struct AtomicCapTermination<'a> {
    cap: Option<(usize, &'a AtomicUsize)>,
}

impl TerminationCondition for AtomicCapTermination<'_> {
    fn should_stop(&mut self) -> bool {
        self.cap
            .is_some_and(|(cap, counter)| counter.load(Ordering::Relaxed) >= cap)
    }
}

#[allow(clippy::too_many_arguments)]
fn enumerate_with_brancher_into<B: Brancher>(
    solver: &mut PumpkinSolver,
    brancher: &mut B,
    solver_vars: &[DomainId],
    compact_doms: Option<&[Vec<i32>]>,
    model_limit: Option<usize>,
    get_one: bool,
    per_root_cap: Option<usize>,
    global_cap: Option<(usize, &AtomicUsize)>,
    skip_first: usize,
    skipped: &mut usize,
    solutions: &mut Vec<Vec<i64>>,
    hit_per_root_cap: &mut bool,
) {
    let mut termination = AtomicCapTermination { cap: global_cap };
    let mut resolver = ResolutionResolver::default();
    let mut solution_iterator =
        solver.get_solution_iterator(brancher, &mut termination, &mut resolver);

    loop {
        if let Some((cap, counter)) = global_cap {
            if counter.load(Ordering::Relaxed) >= cap {
                break;
            }
        }
        match solution_iterator.next_solution() {
            IteratedSolution::Solution(solution, _, _, _) => {
                if *skipped < skip_first {
                    *skipped += 1;
                    continue;
                }
                let current_assignment: Vec<i64> = match compact_doms {
                    Some(doms) => solver_vars
                        .iter()
                        .enumerate()
                        .map(|(v, &sv)| doms[v][solution.get_integer_value(sv) as usize] as i64)
                        .collect(),
                    None => solver_vars
                        .iter()
                        .map(|&sv| solution.get_integer_value(sv) as i64)
                        .collect(),
                };

                if let Some((cap, counter)) = global_cap {
                    let prev = counter.fetch_add(1, Ordering::Relaxed);
                    if prev >= cap {
                        break;
                    }
                    solutions.push(current_assignment);
                    if prev + 1 >= cap {
                        break;
                    }
                } else {
                    solutions.push(current_assignment);
                }
                if get_one || solutions.len() >= model_limit.unwrap_or(usize::MAX) {
                    break;
                }
                if let Some(prc) = per_root_cap {
                    if solutions.len() >= prc {
                        *hit_per_root_cap = true;
                        break;
                    }
                }
            }
            IteratedSolution::Finished
            | IteratedSolution::Unknown
            | IteratedSolution::Unsatisfiable => {
                break;
            }
        }
    }
}

/// Deterministic variable ordering for `FlatDirectOracle` search:
/// - `root_var`: maximizes `(count_d1, count_d2, -sum_dmax)`.
/// - `core`: `root_var` + `d_max == 1` neighbors + `d_max == 2` neighbors (up to 24), topped up
///   to `(dims + 2).min(n)` with the closest remaining variables.
/// - `prop_order`: remaining variables ordered by minimum `d_max` to already-ordered variables,
///   each paired with its closest anchor.
fn plan_flat_search(
    flat: &crate::LAMA::lazy_pairs::FlatDirectOracle,
) -> (usize, Vec<usize>, Vec<(usize, usize)>) {
    let n = flat.n;
    let fallback_d = u16::MAX as u64;
    let mut best_root = 0usize;
    let mut best_key = (0usize, 0usize, std::cmp::Reverse(u64::MAX));
    for i in 0..n {
        let mut d1 = 0usize;
        let mut d2 = 0usize;
        let mut sum_dmax = 0u64;
        for j in 0..n {
            if j == i {
                continue;
            }
            match flat.l1_range(i, j) {
                Some((_, hi)) => {
                    if hi == 1 {
                        d1 += 1;
                    } else if hi == 2 {
                        d2 += 1;
                    }
                    sum_dmax += hi as u64;
                }
                None => sum_dmax += fallback_d,
            }
        }
        let key = (d1, d2, std::cmp::Reverse(sum_dmax));
        if key > best_key {
            best_key = key;
            best_root = i;
        }
    }

    let mut in_core = vec![false; n];
    let mut core = vec![best_root];
    in_core[best_root] = true;

    for j in 0..n {
        if in_core[j] {
            continue;
        }
        if matches!(flat.l1_range(best_root, j), Some((_, 1))) {
            core.push(j);
            in_core[j] = true;
        }
    }
    for j in 0..n {
        if core.len() >= 24 {
            break;
        }
        if in_core[j] {
            continue;
        }
        if matches!(flat.l1_range(best_root, j), Some((_, 2))) {
            core.push(j);
            in_core[j] = true;
        }
    }
    let min_core = (flat.dims + 2).min(n);
    if core.len() < min_core {
        let mut rest: Vec<(u16, usize)> = (0..n)
            .filter(|&j| !in_core[j])
            .map(|j| (flat.l1_range(best_root, j).map_or(u16::MAX, |(_, hi)| hi), j))
            .collect();
        rest.sort_unstable();
        for (_, j) in rest {
            if core.len() >= min_core {
                break;
            }
            core.push(j);
            in_core[j] = true;
        }
    }

    let mut in_order = in_core;
    let mut best_d = vec![u16::MAX; n];
    let mut best_a = vec![best_root; n];
    for u in 0..n {
        if in_order[u] {
            continue;
        }
        for &f in &core {
            let d = flat.l1_range(u, f).map_or(u16::MAX, |(_, hi)| hi);
            if d < best_d[u] {
                best_d[u] = d;
                best_a[u] = f;
            }
        }
    }
    let mut prop_order = Vec::with_capacity(n - core.len());
    for _ in 0..(n - core.len()) {
        let mut chosen = None;
        let mut chosen_d = u16::MAX;
        for u in 0..n {
            if in_order[u] {
                continue;
            }
            if chosen.is_none() || best_d[u] < chosen_d {
                chosen = Some(u);
                chosen_d = best_d[u];
            }
        }
        let u = chosen.unwrap();
        prop_order.push((u, best_a[u]));
        in_order[u] = true;
        for w in 0..n {
            if !in_order[w] {
                let d = flat.l1_range(u, w).map_or(u16::MAX, |(_, hi)| hi);
                if d < best_d[w] {
                    best_d[w] = d;
                    best_a[w] = u;
                }
            }
        }
    }

    (best_root, core, prop_order)
}

impl CpModel {
    pub fn new(limit: Option<usize>) -> Self {
        // Generate a unique ID using the system clock (no extra crates needed)
        let id = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
            .to_string();

        Self {
            run_id: id,
            limit,
            ..Default::default()
        }
    }


    // Runs a quick debug check to make sure that what you're doing is actually going to complete
    // (i.e. that the true solution exists in here)
    pub fn validate(&self, var_index_map: &HashMap<IntVar, (i32, i64)>) {
        let mut found_tracker = HashMap::new();
        let mut found_all = true;
        let mut optimal_cost = 0;

        // Initialize the tracker
        for tc in &self.table_constraints {
            for vars in tc.vars.iter() {
                let orig_val = var_index_map.get(&(IntVar(vars.clone()))).unwrap().1;
                found_tracker.insert(orig_val, false);
            }
        }

        // Validate cohesive rows and calculate true cost
        for tc in &self.table_constraints {
            let mut target_tuple = Vec::with_capacity(tc.vars.len());
            for var_idx in &tc.vars {
                let orig_val = var_index_map.get(&(IntVar(*var_idx))).unwrap().1;
                target_tuple.push(orig_val);
            }

            let mut found_matching_row = false;

            for (row_idx, assignment) in tc.values.iter().enumerate() {
                if assignment == &target_tuple {
                    found_matching_row = true;
                    optimal_cost += tc.costs[row_idx];
                    for val in assignment {
                        found_tracker.insert(*val, true);
                    }
                    break;
                }
            }

            if !found_matching_row {
                warn!(
                    "Table constraint for vars {:?} does not contain the true assignment {:?}",
                    tc.vars, target_tuple
                );
            }
        }

        for (k, v) in &found_tracker {
            if !v {
                found_all = false;
                warn!("There is no valid assignment for {k}!! Solver is VERY LIKELY to crash.");
            }
        }

        if found_all {
            debug!("Every variable has at least 1 valid constraint! (They may still contradict...)")
        }
        debug!("Value for optimal cost was: {}!!", optimal_cost);
    }

    /// Extract per-variable sorted unary domains from `table_constraints` with `vars.len() == 1`.
    /// `None` for a variable means no unary table constrained it (so its domain is `0..=largest_val`).
    fn unary_domains(&self, largest_val: i32) -> Vec<Option<Vec<i32>>> {
        let mut doms: Vec<Option<Vec<i32>>> = vec![None; self.num_vars];
        for tc in &self.table_constraints {
            if tc.vars.len() != 1 {
                continue;
            }
            let v = tc.vars[0];
            let mut vals: Vec<i32> = tc
                .values
                .iter()
                .map(|row| row[0] as i32)
                .filter(|&x| x >= 0 && x <= largest_val)
                .collect();
            vals.sort_unstable();
            vals.dedup();
            match &mut doms[v] {
                None => doms[v] = Some(vals),
                Some(existing) => existing.retain(|x| vals.binary_search(x).is_ok()),
            }
        }
        doms
    }

/// Mirrors the CP-SAT solve_with_parameters logic
/// Replaces the Python Subprocess with a pure Rust native parallel solver
    pub fn solve(&self, largest_val: i64, get_one: bool) -> Option<Vec<Vec<i64>>> {
        // Sampled setting (limit is only Some when !perfect): best-fitting databases, no enumeration
        if self.limit.is_some() {
            let best = self.sampled_reconstructions(largest_val);
            return if best.is_empty() { None } else { Some(best) };
        }

        let largest_val_i32 = largest_val as i32;
        let unary_doms = self.unary_domains(largest_val_i32);
        let has_multi_tables = self.table_constraints.iter().any(|tc| tc.vars.len() > 1);
        let flat_oracle = if !has_multi_tables && self.num_vars > 0 {
            self.lazy_pairs.as_ref().and_then(|arc| match arc.as_ref() {
                crate::LAMA::lazy_pairs::LazyPairOracle::Flat(f) => Some((arc.clone(), f)),
                _ => None,
            })
        } else {
            None
        };

        let all_solutions = if let Some((oracle_arc, flat)) = flat_oracle {
            let (root_var, core, prop_order) = plan_flat_search(flat);
            info!(
                "Flat direct solver plan: root_var={root_var}, core={}, prop_order={}, cells={}",
                core.len(),
                prop_order.len(),
                flat.cells()
            );
            let mut root_domain: Vec<i32> = match &unary_doms[root_var] {
                Some(d) => d.clone(),
                None => (0..=largest_val_i32).collect(),
            };

            if get_one {
                let mut found = Vec::new();
                for fv in root_domain {
                    let (s, _) = Self::solve_flat_partition(
                        self,
                        &oracle_arc,
                        flat,
                        &unary_doms,
                        root_var,
                        &core,
                        &prop_order,
                        fv,
                        true,
                        None,
                        None,
                        0,
                    );
                    if !s.is_empty() {
                        found = s;
                        break;
                    }
                }
                found
            } else if let Some(cap) = self.max_solutions.filter(|&c| c > 0) {
                let mut rng = StdRng::seed_from_u64(42);
                root_domain.shuffle(&mut rng);
                let per_root_cap = (cap / root_domain.len().max(1)).max(9);
                let global_found = AtomicUsize::new(0);

                let pb = ProgressBar::new(root_domain.len() as u64);
                pb.set_style(
                    ProgressStyle::default_bar()
                        .template("[{elapsed_precise}] {bar:40.cyan/blue} {percent}% {msg} (ETA: {eta_precise})")
                        .unwrap(),
                );

                let pass1: Vec<(i32, Vec<Vec<i64>>, bool)> = root_domain
                    .into_par_iter()
                    .progress_with(pb)
                    .map(|fixed_val| {
                        let (s, capped) = Self::solve_flat_partition(
                            self,
                            &oracle_arc,
                            flat,
                            &unary_doms,
                            root_var,
                            &core,
                            &prop_order,
                            fixed_val,
                            false,
                            Some(per_root_cap),
                            Some((cap, &global_found)),
                            0,
                        );
                        (fixed_val, s, capped)
                    })
                    .collect();

                let mut sols = Vec::new();
                let mut capped_roots = Vec::new();
                let mut roots_with_sols = 0usize;
                for (fv, s, capped) in pass1 {
                    if !s.is_empty() {
                        roots_with_sols += 1;
                    }
                    sols.extend(s);
                    if capped {
                        capped_roots.push(fv);
                    }
                }
                if sols.len() > cap {
                    sols.truncate(cap);
                }

                let mut skip_so_far = per_root_cap;
                while sols.len() < cap && !capped_roots.is_empty() {
                    let remaining = cap - sols.len();
                    let round_cap = ((remaining + capped_roots.len() - 1) / capped_roots.len()).max(1);
                    let round_found = AtomicUsize::new(sols.len());
                    let pass_res: Vec<(i32, Vec<Vec<i64>>, bool)> = capped_roots
                        .into_par_iter()
                        .map(|fixed_val| {
                            let (s, capped) = Self::solve_flat_partition(
                                self,
                                &oracle_arc,
                                flat,
                                &unary_doms,
                                root_var,
                                &core,
                                &prop_order,
                                fixed_val,
                                false,
                                Some(round_cap),
                                Some((cap, &round_found)),
                                skip_so_far,
                            );
                            (fixed_val, s, capped)
                        })
                        .collect();
                    let mut next_capped = Vec::new();
                    for (fv, s, capped) in pass_res {
                        sols.extend(s);
                        if capped {
                            next_capped.push(fv);
                        }
                    }
                    if sols.len() > cap {
                        sols.truncate(cap);
                    }
                    skip_so_far += round_cap;
                    capped_roots = next_capped;
                }

                if sols.len() >= cap {
                    info!(
                        "Stopped at --max-solutions cap ({cap} DBs, sampled across {roots_with_sols} shuffled root placements, per-root Pass-1 quota {per_root_cap})"
                    );
                }
                sols
            } else {
                let pb = ProgressBar::new(root_domain.len() as u64);
                pb.set_style(
                    ProgressStyle::default_bar()
                        .template("[{elapsed_precise}] {bar:40.cyan/blue} {percent}% {msg} (ETA: {eta_precise})")
                        .unwrap(),
                );

                root_domain
                    .into_par_iter()
                    .progress_with(pb)
                    .flat_map(|fixed_val| {
                        Self::solve_flat_partition(
                            self,
                            &oracle_arc,
                            flat,
                            &unary_doms,
                            root_var,
                            &core,
                            &prop_order,
                            fixed_val,
                            false,
                            None,
                            None,
                            0,
                        )
                        .0
                    })
                    .collect()
            }
        } else if get_one {
            // Single thread, break on first result
            Self::solve_partition(self, largest_val_i32, &unary_doms, None, true, None, None, 0).0
        } else {
            // Partition across var 0's unary domain (skipping impossible root values up front).
            let mut root_domain: Vec<i32> = if self.num_vars > 0 {
                match &unary_doms[0] {
                    Some(d) => d.clone(),
                    None => (0..=largest_val_i32).collect(),
                }
            } else {
                vec![0]
            };

            if let Some(cap) = self.max_solutions.filter(|&c| c > 0) {
                // Fair sampling across root placements: shuffle root values deterministically,
                // then cap each root at `per_root_cap` (>= 9 so rigid datasets with <= 8
                // solutions per root stay 100% exact without needing Pass 2). If Pass 1 finishes
                // below `cap` and some roots were capped, Pass 2 resumes only those capped roots.
                let mut rng = StdRng::seed_from_u64(42);
                root_domain.shuffle(&mut rng);
                let per_root_cap = (cap / root_domain.len().max(1)).max(9);
                let global_found = AtomicUsize::new(0);

                let pb = ProgressBar::new(root_domain.len() as u64);
                pb.set_style(
                    ProgressStyle::default_bar()
                        .template("[{elapsed_precise}] {bar:40.cyan/blue} {percent}% {msg} (ETA: {eta_precise})")
                        .unwrap(),
                );

                let pass1: Vec<(i32, Vec<Vec<i64>>, bool)> = root_domain
                    .into_par_iter()
                    .progress_with(pb)
                    .map(|fixed_val| {
                        let (s, capped) = Self::solve_partition(
                            self,
                            largest_val_i32,
                            &unary_doms,
                            Some(fixed_val),
                            false,
                            Some(per_root_cap),
                            Some((cap, &global_found)),
                            0,
                        );
                        (fixed_val, s, capped)
                    })
                    .collect();

                let mut sols = Vec::new();
                let mut capped_roots = Vec::new();
                let mut roots_with_sols = 0usize;
                for (fv, s, capped) in pass1 {
                    if !s.is_empty() {
                        roots_with_sols += 1;
                    }
                    sols.extend(s);
                    if capped {
                        capped_roots.push(fv);
                    }
                }
                if sols.len() > cap {
                    sols.truncate(cap);
                }

                // Pass 2+: if still under `cap` and some roots had more than `per_root_cap` solutions,
                // keep drawing evenly from those capped roots until `cap` or exhaustion.
                let mut skip_so_far = per_root_cap;
                while sols.len() < cap && !capped_roots.is_empty() {
                    let remaining = cap - sols.len();
                    let round_cap = ((remaining + capped_roots.len() - 1) / capped_roots.len()).max(1);
                    let round_found = AtomicUsize::new(sols.len());
                    let pass_res: Vec<(i32, Vec<Vec<i64>>, bool)> = capped_roots
                        .into_par_iter()
                        .map(|fixed_val| {
                            let (s, capped) = Self::solve_partition(
                                self,
                                largest_val_i32,
                                &unary_doms,
                                Some(fixed_val),
                                false,
                                Some(round_cap),
                                Some((cap, &round_found)),
                                skip_so_far,
                            );
                            (fixed_val, s, capped)
                        })
                        .collect();
                    let mut next_capped = Vec::new();
                    for (fv, s, capped) in pass_res {
                        sols.extend(s);
                        if capped {
                            next_capped.push(fv);
                        }
                    }
                    if sols.len() > cap {
                        sols.truncate(cap);
                    }
                    skip_so_far += round_cap;
                    capped_roots = next_capped;
                }

                if sols.len() >= cap {
                    info!(
                        "Stopped at --max-solutions cap ({cap} DBs, sampled across {roots_with_sols} shuffled root placements, per-root Pass-1 quota {per_root_cap})"
                    );
                }
                sols
            } else {
                let pb = ProgressBar::new(root_domain.len() as u64);
                pb.set_style(
                    ProgressStyle::default_bar()
                        .template("[{elapsed_precise}] {bar:40.cyan/blue} {percent}% {msg} (ETA: {eta_precise})")
                        .unwrap(),
                );

                root_domain
                    .into_par_iter()
                    .progress_with(pb)
                    .flat_map(|fixed_val| {
                        Self::solve_partition(
                            self,
                            largest_val_i32,
                            &unary_doms,
                            Some(fixed_val),
                            false,
                            None,
                            None,
                            0,
                        )
                        .0
                    })
                    .collect()
            }
        };

        if all_solutions.is_empty() {
            None
        } else {
            Some(all_solutions)
        }
    }

    /// Exact partition solver for `FlatDirectOracle`:
    /// 1. Deterministic MRV backtracking over `core` using L1 distance shells.
    /// 2. Nearest-neighbor BFS + fixpoint propagation over remaining variables.
    /// 3. Case 1 (all variables fixed): verify all `n * (n - 1) / 2` pairs in tight loop.
    /// 4. Case 2 (some variables unfixed): filter remaining domains against all fixed variables,
    ///    verify mutual consistency of fixed variables, and hand compact domains to Pumpkin.
    #[allow(clippy::too_many_arguments)]
    fn solve_flat_partition(
        model: &CpModel,
        oracle_arc: &std::sync::Arc<crate::LAMA::lazy_pairs::LazyPairOracle>,
        flat: &crate::LAMA::lazy_pairs::FlatDirectOracle,
        unary_doms: &[Option<Vec<i32>>],
        root_var: usize,
        core: &[usize],
        prop_order: &[(usize, usize)],
        fixed_val: i32,
        get_one: bool,
        per_root_cap: Option<usize>,
        global_cap: Option<(usize, &AtomicUsize)>,
        skip_first: usize,
    ) -> (Vec<Vec<i64>>, bool) {
        if let Some((cap, counter)) = global_cap {
            if counter.load(Ordering::Relaxed) >= cap {
                return (Vec::new(), false);
            }
        }
        let n = flat.n;
        let cells = flat.cells();
        let unary_allows = |u: usize, val: i32| -> bool {
            match &unary_doms[u] {
                None => true,
                Some(d) if d.len() == cells => true,
                Some(d) => d.binary_search(&val).is_ok(),
            }
        };
        if !unary_allows(root_var, fixed_val) {
            return (Vec::new(), false);
        }

        let k = core.len();
        let mut init_core_doms: Vec<Vec<i32>> = Vec::with_capacity(k);
        init_core_doms.push(vec![fixed_val]);
        for &v in &core[1..] {
            let mut d = Vec::new();
            flat.enumerate_candidates_from(root_var, fixed_val, v, &mut d);
            if let Some(ud) = &unary_doms[v] {
                if ud.len() < cells {
                    d.retain(|&x| ud.binary_search(&x).is_ok());
                }
            }
            if d.is_empty() {
                return (Vec::new(), false);
            }
            init_core_doms.push(d);
        }

        let mut solutions: Vec<Vec<i64>> = Vec::new();
        let mut skipped = 0usize;
        let mut hit_per_root_cap = false;
        let mut assigned_core = vec![-1i32; k];
        assigned_core[0] = fixed_val;
        let mut buf: Vec<i32> = Vec::new();

        let should_stop = |solutions: &[Vec<i64>], hit_prc: bool| -> bool {
            hit_prc
                || (get_one && !solutions.is_empty())
                || solutions.len() >= model.limit.unwrap_or(usize::MAX)
                || global_cap.is_some_and(|(cap, counter)| counter.load(Ordering::Relaxed) >= cap)
        };

        // Process one valid `core` orientation deterministically; returns true when search should stop.
        let mut handle_core = |core_vals: &[i32]| -> bool {
            if should_stop(&solutions, hit_per_root_cap) {
                return true;
            }
            let mut fixed_val_of = vec![-1i32; n];
            let mut used = vec![false; cells];
            let mut fixed_list: Vec<usize> = Vec::with_capacity(n);
            for (&v, &val) in core.iter().zip(core_vals.iter()) {
                fixed_val_of[v] = val;
                used[val as usize] = true;
                fixed_list.push(v);
            }

            let mut unfixed: Vec<(usize, Option<Vec<i32>>)> = Vec::new();
            for &(u, pref_anc) in prop_order {
                let anc = if fixed_val_of[pref_anc] != -1 && flat.is_constrained(u, pref_anc) {
                    Some(pref_anc)
                } else {
                    fixed_list
                        .iter()
                        .copied()
                        .filter(|&f| flat.is_constrained(u, f))
                        .min_by_key(|&f| (flat.l1_range(u, f).unwrap().1, f))
                };
                let Some(anc) = anc else {
                    unfixed.push((u, None));
                    continue;
                };
                flat.enumerate_candidates_from(anc, fixed_val_of[anc], u, &mut buf);
                let mut cands = std::mem::take(&mut buf);
                // Filter against used, unary domain, core, and up to 32 spaced fixed vars first.
                let extra = fixed_list.len().saturating_sub(k);
                let stride = (extra / 32).max(1);
                cands.retain(|&q| {
                    if used[q as usize] || !unary_allows(u, q) {
                        return false;
                    }
                    for &f in &fixed_list[..k] {
                        if !flat.allows_val(u, q, f, fixed_val_of[f]) {
                            return false;
                        }
                    }
                    if extra > 0 {
                        let mut idx = k;
                        while idx < fixed_list.len() {
                            let f = fixed_list[idx];
                            if !flat.allows_val(u, q, f, fixed_val_of[f]) {
                                return false;
                            }
                            idx += stride;
                        }
                    }
                    true
                });
                if cands.len() > 1 && extra > 0 {
                    cands.retain(|&q| {
                        fixed_list[k..]
                            .iter()
                            .all(|&f| flat.allows_val(u, q, f, fixed_val_of[f]))
                    });
                }
                buf = Vec::new();
                if cands.is_empty() {
                    return false;
                }
                if cands.len() == 1 {
                    let val = cands[0];
                    fixed_val_of[u] = val;
                    used[val as usize] = true;
                    fixed_list.push(u);
                } else {
                    unfixed.push((u, Some(cands)));
                }
            }

            // Fixpoint propagation over any remaining unfixed variables.
            while !unfixed.is_empty() {
                let mut progressed = false;
                let mut still: Vec<(usize, Option<Vec<i32>>)> = Vec::with_capacity(unfixed.len());
                for (u, opt_cands) in unfixed {
                    let mut cands = match opt_cands {
                        Some(c) => c,
                        None => {
                            let anc = fixed_list
                                .iter()
                                .copied()
                                .filter(|&f| flat.is_constrained(u, f))
                                .min_by_key(|&f| (flat.l1_range(u, f).unwrap().1, f));
                            let mut c = Vec::new();
                            if let Some(a) = anc {
                                flat.enumerate_candidates_from(a, fixed_val_of[a], u, &mut c);
                            } else {
                                c.extend(0..cells as i32);
                            }
                            c
                        }
                    };
                    cands.retain(|&q| {
                        !used[q as usize]
                            && unary_allows(u, q)
                            && fixed_list
                                .iter()
                                .all(|&f| flat.allows_val(u, q, f, fixed_val_of[f]))
                    });
                    if cands.is_empty() {
                        return false;
                    }
                    if cands.len() == 1 {
                        let val = cands[0];
                        fixed_val_of[u] = val;
                        used[val as usize] = true;
                        fixed_list.push(u);
                        progressed = true;
                    } else {
                        still.push((u, Some(cands)));
                    }
                }
                unfixed = still;
                if !progressed {
                    break;
                }
            }

            if unfixed.is_empty() {
                // Case 1: all variables fixed (AllDifferent guaranteed by `used`); verify all pairs.
                if !flat.all_pairs_valid(&fixed_val_of) {
                    return false;
                }
                if skipped < skip_first {
                    skipped += 1;
                    return false;
                }
                let sol: Vec<i64> = fixed_val_of.into_iter().map(|v| v as i64).collect();
                if let Some((cap, counter)) = global_cap {
                    let prev = counter.fetch_add(1, Ordering::Relaxed);
                    if prev >= cap {
                        return true;
                    }
                    solutions.push(sol);
                } else {
                    solutions.push(sol);
                }
                if let Some(prc) = per_root_cap {
                    if solutions.len() >= prc {
                        hit_per_root_cap = true;
                    }
                }
            } else {
                // Case 2: verify mutual consistency of fixed variables (Pass 1 may have fixed
                // a variable using a sampled subset), then hand compact domains to Pumpkin.
                for a in 0..fixed_list.len() {
                    let va = fixed_list[a];
                    let val_a = fixed_val_of[va];
                    for &vb in &fixed_list[a + 1..] {
                        if !flat.allows_val(va, val_a, vb, fixed_val_of[vb]) {
                            return false;
                        }
                    }
                }
                let mut doms: Vec<Vec<i32>> = vec![Vec::new(); n];
                for &v in &fixed_list {
                    doms[v] = vec![fixed_val_of[v]];
                }
                for (u, opt_cands) in unfixed {
                    doms[u] = opt_cands.expect("fixpoint populated candidates");
                }

                let mut solver = PumpkinSolver::default();
                let mut solver_vars = Vec::with_capacity(n);
                for d in &doms {
                    solver_vars.push(solver.new_bounded_integer(0, (d.len() - 1) as i32));
                }
                let tag = solver.new_constraint_tag();
                let _ = solver
                    .add_constraint(crate::LAMA::lazy_pairs::LazyPairTable {
                        vars: solver_vars.clone(),
                        pairs: oracle_arc.clone(),
                        constraint_tag: tag,
                        dom_maps: Some(doms.clone()),
                        all_different: model.all_different,
                    })
                    .post();
                let mut brancher = IndependentVariableValueBrancher::new(
                    ExactFirstFail { vars: solver_vars.clone() },
                    InDomainMin,
                );
                enumerate_with_brancher_into(
                    &mut solver,
                    &mut brancher,
                    &solver_vars,
                    Some(&doms),
                    model.limit,
                    get_one,
                    per_root_cap,
                    global_cap,
                    skip_first,
                    &mut skipped,
                    &mut solutions,
                    &mut hit_per_root_cap,
                );
            }
            should_stop(&solutions, hit_per_root_cap)
        };

        // Deterministic MRV DFS over `core[1..k]`.
        #[allow(clippy::too_many_arguments)]
        fn dfs_core(
            core: &[usize],
            flat: &crate::LAMA::lazy_pairs::FlatDirectOracle,
            all_different: bool,
            cur_doms: &[Option<Vec<i32>>],
            assigned: &mut [i32],
            stop: &mut dyn FnMut(&[i32]) -> bool,
            on_core: &mut dyn FnMut(&[i32]),
        ) {
            if stop(assigned) {
                return;
            }
            let mut pick = None;
            let mut pick_len = usize::MAX;
            for (ci, d) in cur_doms.iter().enumerate() {
                if let Some(vals) = d {
                    if vals.len() < pick_len {
                        pick_len = vals.len();
                        pick = Some(ci);
                        if pick_len <= 1 {
                            break;
                        }
                    }
                }
            }
            let Some(ci) = pick else {
                on_core(assigned);
                return;
            };
            let vals = cur_doms[ci].as_ref().unwrap();
            let v_var = core[ci];
            for &val in vals {
                if stop(assigned) {
                    return;
                }
                assigned[ci] = val;
                let mut next_doms: Vec<Option<Vec<i32>>> = vec![None; core.len()];
                let mut ok = true;
                for (cj, dj) in cur_doms.iter().enumerate() {
                    if cj == ci {
                        continue;
                    }
                    let Some(src) = dj else {
                        continue;
                    };
                    let u_var = core[cj];
                    let filtered: Vec<i32> = src
                        .iter()
                        .copied()
                        .filter(|&qv| {
                            (!all_different || qv != val)
                                && flat.allows_val(v_var, val, u_var, qv)
                        })
                        .collect();
                    if filtered.is_empty() {
                        ok = false;
                        break;
                    }
                    next_doms[cj] = Some(filtered);
                }
                if ok {
                    dfs_core(core, flat, all_different, &next_doms, assigned, stop, on_core);
                }
            }
            assigned[ci] = -1;
        }

        let mut start_doms: Vec<Option<Vec<i32>>> = init_core_doms.into_iter().map(Some).collect();
        start_doms[0] = None;

        // Pass closure that checks stop condition before exploring each branch via a shared cell.
        let stop_flag = std::cell::Cell::new(false);
        let mut check_stop = |_: &[i32]| -> bool { stop_flag.get() };
        let mut wrapped_on_core = |core_vals: &[i32]| {
            if handle_core(core_vals) {
                stop_flag.set(true);
            }
        };
        dfs_core(
            core,
            flat,
            model.all_different,
            &start_doms,
            &mut assigned_core,
            &mut check_stop,
            &mut wrapped_on_core,
        );

        (solutions, hit_per_root_cap)
    }

    /// Internal function to build and solve a localized Pumpkin instance in memory.
    /// Returns `(solutions, hit_per_root_cap)`.
    #[allow(clippy::too_many_arguments)]
    fn solve_partition(
        model: &CpModel,
        largest_val: i32,
        unary_doms: &[Option<Vec<i32>>],
        fixed_val_for_var_0: Option<i32>,
        get_one: bool,
        per_root_cap: Option<usize>,
        global_cap: Option<(usize, &AtomicUsize)>,
        skip_first: usize,
    ) -> (Vec<Vec<i64>>, bool) {
        if let Some((cap, counter)) = global_cap {
            if counter.load(Ordering::Relaxed) >= cap {
                return (Vec::new(), false);
            }
        }

        // Fast pure-Rust domain filtering & root unit propagation when lazy_pairs + fixed root
        // are active: avoids constructing Pumpkin at all for infeasible roots, and shrinks every
        // variable's initial sparse domain from e.g. 4,900 cells down to ~50-150 cells.
        let mut pre_doms: Option<Vec<Vec<i32>>> = None;
        if let (Some(fixed_val), Some(oracle)) = (fixed_val_for_var_0, &model.lazy_pairs) {
            if model.num_vars > 0 {
                if let Some(d0) = &unary_doms[0] {
                    if d0.binary_search(&fixed_val).is_err() {
                        return (Vec::new(), false);
                    }
                }
                let n = model.num_vars;
                let mut doms: Vec<Vec<i32>> = Vec::with_capacity(n);
                doms.push(vec![fixed_val]);

                let ia0 = oracle.cand_index(0, fixed_val);
                let mut prop_queue: Vec<usize> = Vec::new();
                let mut queued = vec![false; n];
                queued[0] = true;

                for j in 1..n {
                    let constrained = oracle.is_constrained(0, j);
                    let dj: Vec<i32> = match &unary_doms[j] {
                        Some(src) => src
                            .iter()
                            .copied()
                            .filter(|&b| {
                                (!model.all_different || b != fixed_val)
                                    && (!constrained || oracle.allows_val_with_ia(0, fixed_val, ia0, j, b))
                            })
                            .collect(),
                        None => (0..=largest_val)
                            .filter(|&b| {
                                (!model.all_different || b != fixed_val)
                                    && (!constrained || oracle.allows_val_with_ia(0, fixed_val, ia0, j, b))
                            })
                            .collect(),
                    };
                    if dj.is_empty() {
                        return (Vec::new(), false);
                    }
                    if dj.len() == 1 {
                        prop_queue.push(j);
                        queued[j] = true;
                    }
                    doms.push(dj);
                }

                // Pure-Rust singleton propagation until fixpoint so Pumpkin starts with tight
                // root domains (and obviously infeasible roots return before constructing a solver).
                while let Some(u) = prop_queue.pop() {
                    let vu = doms[u][0];
                    let ia_u = oracle.cand_index(u, vu);
                    for v in 0..n {
                        if v == u {
                            continue;
                        }
                        let constrained = oracle.is_constrained(u, v);
                        if !constrained && !model.all_different {
                            continue;
                        }
                        doms[v].retain(|&bv| {
                            (!model.all_different || bv != vu)
                                && (!constrained || oracle.allows_val_with_ia(u, vu, ia_u, v, bv))
                        });
                        if doms[v].is_empty() {
                            return (Vec::new(), false);
                        }
                        if doms[v].len() == 1 && !queued[v] {
                            queued[v] = true;
                            prop_queue.push(v);
                        }
                    }
                }

                pre_doms = Some(doms);
            }
        }

        let has_multi_tables = model.table_constraints.iter().any(|tc| tc.vars.len() > 1);
        let use_compact_lazy = pre_doms.is_some() && !has_multi_tables && model.lazy_pairs.is_some();

        let mut solver = PumpkinSolver::default();

        // 1. Initialize Pumpkin integer variables.
        // When `use_compact_lazy` is true, each variable gets compact domain `0..d.len()-1`
        // (mapped back to true grid values inside `LazyPairTable` and when reading solutions),
        // shrinking Pumpkin's internal order-encoding literals by ~50-60x without changing the CSP.
        let mut solver_vars = Vec::with_capacity(model.num_vars);
        let compact_doms: Option<Vec<Vec<i32>>> = if use_compact_lazy {
            let doms = pre_doms.unwrap();
            for d in &doms {
                solver_vars.push(solver.new_bounded_integer(0, (d.len() - 1) as i32));
            }
            Some(doms)
        } else if let Some(doms) = pre_doms {
            for d in doms {
                solver_vars.push(solver.new_sparse_integer(d));
            }
            None
        } else {
            for v in 0..model.num_vars {
                if v == 0 {
                    if let Some(fv) = fixed_val_for_var_0 {
                        if let Some(d0) = &unary_doms[0] {
                            if d0.binary_search(&fv).is_err() {
                                return (Vec::new(), false);
                            }
                        }
                        solver_vars.push(solver.new_bounded_integer(fv, fv));
                        continue;
                    }
                }
                match &unary_doms[v] {
                    Some(d) if d.is_empty() => return (Vec::new(), false),
                    Some(d) => solver_vars.push(solver.new_sparse_integer(d.clone())),
                    None => solver_vars.push(solver.new_bounded_integer(0, largest_val)),
                }
            }
            None
        };

        // 2. AllDifferent global constraint (when compact domains are used, `LazyPairTable`
        // enforces AllDifferent over the mapped true grid values directly).
        if model.all_different && model.num_vars > 0 && compact_doms.is_none() {
            let tag = solver.new_constraint_tag();
            let _ = solver.add_constraint(all_different(solver_vars.clone(), tag)).post();
        }

        // 3. Multi-variable Allowed Assignments (Table Constraints); unary tables are already
        // enforced via variable domains above.
        for tc in &model.table_constraints {
            if tc.vars.len() <= 1 {
                continue;
            }
            let vars: Vec<_> = tc.vars.iter().map(|&idx| solver_vars[idx]).collect();
            let tuples: Vec<Vec<i32>> = tc
                .values
                .iter()
                .map(|t| t.iter().map(|&v| v as i32).collect())
                .collect();

            let tag = solver.new_constraint_tag();
            let _ = solver.add_constraint(table(vars, tuples, tag)).post();
        }

        // 4. Pair constraints checked on demand inside Pumpkin (perfect setting, t = 2; see lazy_pairs.rs)
        if let Some(pairs) = &model.lazy_pairs {
            let tag = solver.new_constraint_tag();
            let _ = solver
                .add_constraint(crate::LAMA::lazy_pairs::LazyPairTable {
                    vars: solver_vars.clone(),
                    pairs: pairs.clone(),
                    constraint_tag: tag,
                    dom_maps: compact_doms.clone(),
                    all_different: compact_doms.is_some() && model.all_different,
                })
                .post();
        }

        // 5. Execute search natively inside Pumpkin.
        let mut solutions = Vec::new();
        let mut skipped = 0usize;
        let mut hit_per_root_cap = false;

        if model.lazy_pairs.is_some() && !solver_vars.is_empty() {
            let mut brancher = IndependentVariableValueBrancher::new(
                ExactFirstFail { vars: solver_vars.clone() },
                InDomainMin,
            );
            enumerate_with_brancher_into(
                &mut solver,
                &mut brancher,
                &solver_vars,
                compact_doms.as_deref(),
                model.limit,
                get_one,
                per_root_cap,
                global_cap,
                skip_first,
                &mut skipped,
                &mut solutions,
                &mut hit_per_root_cap,
            );
        } else {
            let mut brancher = solver.default_brancher();
            enumerate_with_brancher_into(
                &mut solver,
                &mut brancher,
                &solver_vars,
                compact_doms.as_deref(),
                model.limit,
                get_one,
                per_root_cap,
                global_cap,
                skip_first,
                &mut skipped,
                &mut solutions,
                &mut hit_per_root_cap,
            );
        }
        (solutions, hit_per_root_cap)
    }


    /// Scale factor for squared probability error `(err^2 * COST_SCALE).round() as i64`.
    /// 1e7 keeps rounding dead-zone at err < 0.000224 (vs 0.00224 at 1e5), preserving subtle
    /// symmetry-breaking signals (such as flipY under Beta/Gaussian) without risking i32 overflow.
    pub const COST_SCALE: f64 = 10_000_000.0;

    /// Penalty for a t-tuple whose values fell outside epsilon (not a row in its table).
    /// Sized well above the maximum possible sum of in-epsilon costs at `COST_SCALE`.
    pub const OUTSIDE_EPSILON: i64 = 1_000_000_000_000;
    // true: top-k over every database any restart visits; false: only each restart's final database
    pub const KEEP_EVERY_VISITED: bool = false;

    /// Sampled setting: the top-10 lowest-error databases from `min_error_lns`, keeping only those
    /// where every t-tuple is within epsilon (so they are valid LAMa solutions).
    pub fn sampled_reconstructions(&self, largest_val: i64) -> Vec<Vec<i64>> {
        debug!("About to start trying to find solutions in the imperfect world...");
        let best = self.min_error_lns(largest_val, 64, 1500, 4, Duration::from_millis(250), 100);
        if let Some(top) = best.first() {
            info!(
                "Best LNS database: {} t-tuples outside epsilon, in-epsilon error {}",
                top.total_error / Self::OUTSIDE_EPSILON,
                top.total_error % Self::OUTSIDE_EPSILON
            );
        }
        best.into_iter()
            .filter(|r| r.total_error < Self::OUTSIDE_EPSILON)
            .map(|r| r.assignment)
            .collect()
    }

    /// Min-error LAMa: Large Neighbourhood Search (LNS) where every step is a small Pumpkin solve.
    ///
    /// # Arguments
    ///
    /// * `largest_val` - Largest encoded plaintext value (`0..=largest_val`); fallback candidates
    ///   for a record with no t = 1 table.
    /// * `restarts` - Number of independent searches, run in parallel (Rayon), seeded by index.
    /// * `neighbourhoods_per_restart` - Number of LNS steps per restart.
    /// * `neighbourhood_size` - Number of records freed (re-solved by Pumpkin) per LNS step.
    /// * `time_per_neighbourhood` - Pumpkin time limit for one LNS step.
    /// * `top_k` - Maximum number of distinct, lowest-error reconstructions to return.
    ///
    /// # Behaviour
    ///
    /// 1. **Set-up**: per t-tuple a lookup values -> cost, per record the t-tuples it is in,
    ///    and per record its t = 1 candidates (values within epsilon for that record alone).
    /// 2. **LAMa t = 1 step**: Pumpkin picks an all-different database from the t = 1 tables
    ///    (lowest t = 1 error it finds within the time limit). Its t = 2 tuples can still be
    ///    outside epsilon; those cost `OUTSIDE_EPSILON` and LNS removes them.
    /// 3. **LNS step**: free `neighbourhood_size` random records and fix the rest. Pumpkin gets
    ///    only the t-tuples touching a freed record, with each table cut down to the rows that
    ///    agree with the fixed records, and finds the lowest-error re-assignment of the freed
    ///    records (all-different, t-tuples within epsilon unless that is impossible). Kept only
    ///    if the total error goes down.
    /// 4. **Collect**: sort restarts by total error, drop duplicate databases, keep `top_k`.
    ///
    /// Each LNS step is a few thousand rows, so it never builds the full model (millions of
    /// rows untruncated) that makes plain enumeration blow up in the sampled setting.
    pub fn min_error_lns(
        &self,
        largest_val: i64,
        restarts: usize,
        neighbourhoods_per_restart: usize,
        neighbourhood_size: usize,
        time_per_neighbourhood: Duration,
        top_k: usize,
    ) -> Vec<ScoredReconstruction> {
        // 1. Set-up.
        // One map per t-tuple: candidate values (a row of its table) -> its cost (squared error).
        let t_tuple_costs: Vec<HashMap<Vec<i64>, i64>> = self
            .table_constraints
            .iter()
            .map(|tc| tc.values.iter().cloned().zip(tc.costs.iter().copied()).collect())
            .collect();

        // For each record (var): the t-tuples it appears in.
        let mut t_tuples_of_var: Vec<Vec<usize>> = vec![Vec::new(); self.num_vars];
        for (t_tuple_idx, tc) in self.table_constraints.iter().enumerate() {
            for &var in &tc.vars {
                t_tuples_of_var[var].push(t_tuple_idx);
            }
        }

        // For each record: the values its t = 1 table allows (fallback: the whole domain).
        let candidate_values: Vec<Vec<i64>> = (0..self.num_vars)
            .map(|var| {
                let mut values: Vec<i64> = self
                    .table_constraints
                    .iter()
                    .filter(|tc| tc.vars == [var])
                    .flat_map(|tc| tc.values.iter().map(|row| row[0]))
                    .collect();
                if values.is_empty() {
                    values = (0..=largest_val).collect();
                }
                values
            })
            .collect();
        let singleton_t_tuples: Vec<usize> =
            (0..self.table_constraints.len()).filter(|&i| self.table_constraints[i].vars.len() == 1).collect();

        // Cost of ONE t-tuple under a full database.
        let t_tuple_error = |assignment: &[i64], t_tuple_idx: usize| -> i64 {
            let values: Vec<i64> =
                self.table_constraints[t_tuple_idx].vars.iter().map(|&var| assignment[var]).collect();
            *t_tuple_costs[t_tuple_idx].get(&values).unwrap_or(&Self::OUTSIDE_EPSILON)
        };

        let pb = ProgressBar::new((restarts * neighbourhoods_per_restart) as u64).with_style(
            ProgressStyle::with_template("{bar:40} {pos}/{len} [{elapsed_precise}<{eta_precise}]").unwrap(),
        );


        // Running top-k over every database any restart visits: (total_error, assignment), worst last.
        let best_seen: Mutex<BTreeSet<(i64, Vec<i64>)>> = Mutex::new(BTreeSet::new());
        // Offer one database to the top-k; it is only cloned if it beats the current worst.
        let offer = |assignment: &[i64], total_error: i64| {
            let mut best = best_seen.lock().unwrap();
            if best.len() >= top_k && total_error >= best.last().map_or(i64::MAX, |w| w.0) { return; }
            best.insert((total_error, assignment.to_vec())); // BTreeSet drops exact duplicates
            if best.len() > top_k { best.pop_last(); }
        };

        (0..restarts).into_par_iter().for_each(|restart| {
                let mut rng = rand::rngs::StdRng::seed_from_u64(restart as u64);
                let all_records: Vec<usize> = (0..self.num_vars).collect();

                // 2. LAMa t = 1 step: every record free, only the t = 1 tables.
                let mut assignment = vec![-1i64; self.num_vars];
            let Some((start_values, _)) = self.solve_neighbourhood(
                    &all_records,
                    &assignment,
                    &singleton_t_tuples,
                    &candidate_values,
                    None,
                    Duration::from_secs(5),
                ) else { return; };
                for (var, value) in start_values {
                    assignment[var] = value;
                }
                let mut total_error: i64 =
                    (0..self.table_constraints.len()).map(|t| t_tuple_error(&assignment, t)).sum();
                if Self::KEEP_EVERY_VISITED { offer(&assignment, total_error); }
                // Which t-tuples are currently outside epsilon
                let mut outside: Vec<bool> = (0..self.table_constraints.len())
                    .map(|t| t_tuple_error(&assignment, t) >= Self::OUTSIDE_EPSILON)
                    .collect();

                // 3. LNS steps.
                for _ in 0..neighbourhoods_per_restart {
                    // Free the records of a random t-tuple outside epsilon (none left: purely
                    // random), topped up with random records to neighbourhood_size.
                    let violated: Vec<usize> = (0..outside.len()).filter(|&t| outside[t]).collect();
                    let mut freed: Vec<usize> = match violated.choose(&mut rng) {
                        Some(&t) => self.table_constraints[t].vars.clone(),
                        None => Vec::new(),
                    };
                    let target = neighbourhood_size.min(self.num_vars).max(freed.len());
                    for &var in all_records.choose_multiple(&mut rng, target) {
                        if freed.len() >= target { break; }
                        if !freed.contains(&var) { freed.push(var); }
                    }
                    // Only t-tuples touching a freed record can change cost.
                    let mut touched: Vec<usize> =
                        freed.iter().flat_map(|&var| t_tuples_of_var[var].iter().copied()).collect();
                    touched.sort_unstable();
                    touched.dedup(); // a t-tuple with two freed records counts once
                    let error_before: i64 = touched.iter().map(|&t| t_tuple_error(&assignment, t)).sum();

                    if let Some((new_values, _)) = self.solve_neighbourhood(
                        &freed,
                        &assignment,
                        &touched,
                        &candidate_values,
                        Some(error_before),
                        time_per_neighbourhood,
                    ) {
                        let old_values: Vec<(usize, i64)> = freed.iter().map(|&var| (var, assignment[var])).collect();
                        for (var, value) in new_values {
                            assignment[var] = value;
                        }
                        // Re-score exactly from the lookups; keep the change only if it is better.
                        let error_after: i64 = touched.iter().map(|&t| t_tuple_error(&assignment, t)).sum();
                        if error_after < error_before {
                            total_error += error_after - error_before;
                            for &t in &touched {
                                outside[t] = t_tuple_error(&assignment, t) >= Self::OUTSIDE_EPSILON;
                            }
                            if Self::KEEP_EVERY_VISITED { offer(&assignment, total_error); }
                        } else {
                            for (var, value) in old_values {
                                assignment[var] = value;
                            }
                        }
                    }
                    pb.inc(1);
                }
            // Each restart's final database (already offered above if KEEP_EVERY_VISITED; the set drops the duplicate)
            offer(&assignment, total_error);
        });
        pb.finish();


        best_seen.into_inner().unwrap().into_iter()
            .map(|(total_error, assignment)| ScoredReconstruction { assignment, total_error })
            .collect()
    }

    /// One LNS step in Pumpkin: re-assign the `freed` records, every other record keeps its value
    /// in `assignment`, scoring only the `touched` t-tuples.
    ///
    /// Returns the new (record, value) pairs and their error over `touched`, if Pumpkin found one
    /// strictly below `error_before` (with `None`, any solution counts, then it keeps improving).
    fn solve_neighbourhood(
        &self,
        freed: &[usize],
        assignment: &[i64],
        touched: &[usize],
        candidate_values: &[Vec<i64>],
        error_before: Option<i64>,
        time_limit: Duration,
    ) -> Option<(Vec<(usize, i64)>, i64)> {
        let mut solver = PumpkinSolver::default();
        let freed_set: HashSet<usize> = freed.iter().copied().collect();
        // Values the fixed records already hold: off-limits for freed records (all-different).
        let taken: HashSet<i64> =
            (0..self.num_vars).filter(|v| !freed_set.contains(v)).map(|v| assignment[v]).collect();

        // A Pumpkin variable per freed record: its t = 1 candidates (plus its current value,
        // so the current database is always a solution), minus the taken values.
        let mut record_var: HashMap<usize, DomainId> = HashMap::new();
        let mut domain_of: HashMap<usize, HashSet<i64>> = HashMap::new();
        for &var in freed {
            let mut domain: Vec<i64> =
                candidate_values[var].iter().copied().filter(|v| !taken.contains(v)).collect();
            if assignment[var] >= 0 {
                domain.push(assignment[var]);
            }
            domain.sort_unstable();
            domain.dedup();
            record_var.insert(var, solver.new_sparse_integer(domain.iter().map(|&v| v as i32).collect::<Vec<_>>()));
            domain_of.insert(var, domain.into_iter().collect());
        }
        let tag = solver.new_constraint_tag();
        solver.add_constraint(all_different(freed.iter().map(|v| record_var[v]).collect::<Vec<_>>(), tag)).post().ok()?;

        // A t-tuple outside epsilon costs more than any single in-epsilon row. Kept small so
        // Pumpkin's i32 sum can't overflow (t = 3 touches thousands of t-tuples); the caller
        // re-scores exactly with OUTSIDE_EPSILON and only keeps real improvements.
        let outside_penalty: i64 = touched
            .iter()
            .map(|&t| self.table_constraints[t].costs.iter().copied().max().unwrap_or(0))
            .max()
            .unwrap_or(0)
            + 1;

        // Terms of: sum(cost * row_selected) + outside_penalty * outside - total_error = 0
        let mut error_terms = Vec::new();
        let mut max_error: i64 = 0;
        // A t-tuple with only ONE freed record just scores that record's value, so instead of
        // table rows its cost is added to value_cost[record][value] (much smaller model).
        let mut value_cost: HashMap<usize, HashMap<i64, i64>> =
            freed.iter().map(|&var| (var, domain_of[&var].iter().map(|&v| (v, 0)).collect())).collect();
        for &t_tuple_idx in touched {
            let tc = &self.table_constraints[t_tuple_idx];
            max_error += outside_penalty;
            // Rows of this t-tuple's table that agree with the fixed records and fit the
            // freed records' domains.
            let fitting_rows = tc.values.iter().zip(&tc.costs).filter(|(row, _)| {
                tc.vars.iter().zip(row.iter()).all(|(var, value)| match domain_of.get(var) {
                    Some(domain) => domain.contains(value),
                    None => assignment[*var] == *value,
                })
            });
            let freed_positions: Vec<usize> =
                (0..tc.vars.len()).filter(|&pos| record_var.contains_key(&tc.vars[pos])).collect();

            if let [pos] = freed_positions[..] {
                // One freed record: value -> cost of this t-tuple (outside_penalty if no row).
                let var = tc.vars[pos];
                let mut cost_of_value: HashMap<i64, i64> = HashMap::new();
                for (row, &cost) in fitting_rows {
                    cost_of_value.insert(row[pos], cost);
                }
                for (value, total) in value_cost.get_mut(&var).unwrap().iter_mut() {
                    *total += *cost_of_value.get(value).unwrap_or(&outside_penalty);
                }
                continue;
            }

            // Two or more freed records: keep the table rows.
            let tag = solver.new_constraint_tag();
            let mut chosen_rows = Vec::new();
            for (row, &cost) in fitting_rows {
                // row selected -> each freed record of the t-tuple takes the row's value
                let row_selected = solver.new_literal();
                for &pos in &freed_positions {
                    let record = record_var[&tc.vars[pos]];
                    let value = row[pos] as i32;
                    solver.add_clause(vec![row_selected.get_false_predicate(), predicate![record == value]], tag).ok()?;
                }
                if cost > 0 {
                    error_terms.push(row_selected.get_integer_variable().scaled(cost as i32));
                }
                chosen_rows.push(row_selected.get_true_predicate());
            }
            // The t-tuple takes one of its rows (within epsilon), or pays the penalty.
            let outside = solver.new_literal();
            error_terms.push(outside.get_integer_variable().scaled(outside_penalty as i32));
            chosen_rows.push(outside.get_true_predicate());
            solver.add_clause(chosen_rows, tag).ok()?;
        }
        // value_cost as objective terms: literal [record == value] times its summed cost.
        for (&var, costs) in &value_cost {
            let record = record_var[&var];
            for (&value, &cost) in costs {
                if cost > 0 {
                    let tag = solver.new_constraint_tag();
                    let value = value as i32;
                    let takes_value = solver.new_literal_for_predicate(predicate![record == value], tag);
                    error_terms.push(takes_value.get_integer_variable().scaled(cost as i32));
                }
            }
        }
        let total_error = solver.new_bounded_integer(0, max_error.min(i32::MAX as i64) as i32);
        error_terms.push(total_error.scaled(-1));
        let tag = solver.new_constraint_tag();
        solver.add_constraint(equals(error_terms, 0, tag)).post().ok()?;

        // Ask Pumpkin for strictly better solutions until there are none (or time runs out).
        // Pumpkin's error counts a t-tuple outside epsilon as outside_penalty; convert back to
        // OUTSIDE_EPSILON so the caller's total stays on one scale.
        let to_caller_scale = |pumpkin_error: i64| -> i64 {
            let outside = pumpkin_error / outside_penalty;
            outside * Self::OUTSIDE_EPSILON + pumpkin_error % outside_penalty
        };
        let to_pumpkin_scale = |caller_error: i64| -> i64 {
            (caller_error / Self::OUTSIDE_EPSILON) * outside_penalty + caller_error % Self::OUTSIDE_EPSILON
        };
        let mut brancher = solver.default_brancher();
        let mut resolver = ResolutionResolver::default();
        let mut termination = TimeBudget::starting_now(time_limit);
        let mut bound = error_before.map(to_pumpkin_scale);
        let mut best = None;
        loop {
            let assumptions: Vec<Predicate> = match bound {
                Some(b) => {
                    let must_beat = (b - 1) as i32;
                    vec![predicate![total_error <= must_beat]]
                }
                None => vec![],
            };
            match solver.satisfy_under_assumptions(&mut brancher, &mut termination, &mut resolver, &assumptions) {
                SatisfactionResultUnderAssumptions::Satisfiable(found) => {
                    let solution = found.solution();
                    let error = solution.get_integer_value(total_error) as i64;
                    let values: Vec<(usize, i64)> =
                        freed.iter().map(|&var| (var, solution.get_integer_value(record_var[&var]) as i64)).collect();
                    bound = Some(error);
                    best = Some((values, to_caller_scale(error)));
                }
                // Nothing better in this neighbourhood (or out of time): keep what we have.
                _ => return best,
            }
        }
    }

}

