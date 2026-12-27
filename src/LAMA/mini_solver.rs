use indicatif::{ParallelProgressIterator, ProgressBar, ProgressStyle};
use log::{debug, info, warn};
use pumpkin_solver::conflict_resolvers::resolvers::ResolutionResolver;
use pumpkin_solver::core::branching::branchers::independent_variable_value_brancher::IndependentVariableValueBrancher;
use pumpkin_solver::core::branching::value_selection::InDomainMin;
use pumpkin_solver::core::branching::Brancher;
use pumpkin_solver::core::results::solution_iterator::IteratedSolution;
use pumpkin_solver::core::results::ProblemSolution;
use pumpkin_solver::core::termination::TerminationCondition;
use pumpkin_solver::core::variables::DomainId;
use pumpkin_solver::{all_different, table, Solver as PumpkinSolver};
use rand::rngs::StdRng;
use rand::seq::SliceRandom;
use rand::SeedableRng;
use rayon::prelude::*;
use std::collections::HashMap;
use std::sync::atomic::{AtomicUsize, Ordering};

/// One reconstruction found by `PairLns`, with its total matching error.
#[derive(Clone, Debug)]
pub struct ScoredReconstruction {
    /// assignment[var_index] = plaintext value given to that record
    pub assignment: Vec<i64>,
    /// Sum over every t-tuple of its cost (squared frequency error), or `OUTSIDE_EPSILON`
    /// for a t-tuple outside epsilon. Below `OUTSIDE_EPSILON` = every t-tuple is within epsilon.
    pub total_error: i64,
}

/// A mock for the original cp_sat IntVar
#[derive(Hash, Eq, PartialEq, Clone, Copy, Debug)]
pub struct IntVar(pub usize);

/// Holds the global state of the model as it builds up across t-rounds.
#[derive(Clone, Debug, Default)]
pub struct CpModel {
    pub num_vars: usize,
    pub all_different: bool,
    pub table_constraints: Vec<TableConstraint>,
    /// Perfect setting: optional cap on total enumerated databases (`None` = unlimited).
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
                if get_one {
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
    pub fn new() -> Self {
        Self::default()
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
}

