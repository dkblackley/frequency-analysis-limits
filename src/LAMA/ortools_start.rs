//! Opt-in start of the pair LNS from OR-Tools CP-SAT (`cargo build --features ortools`, then `--ortools-start`).
//!
//! The Pumpkin t = 1 start is an all-different database that ignores the pairs, so every restart begins
//! hundreds to hundreds of thousands of pairs outside epsilon, and at 1-2% queries the first restart takes
//! 10-70 min to become consistent. CP-SAT can solve the WHOLE pair problem (all-different + one table per
//! pair) with every thread, but a database that is merely within epsilon is an arbitrary one, far from the
//! lowest-error ones the LNS looks for (Spitz 50x50 gaussian 30%: MSE ~120 vs ~16 from the LNS).
//!
//! So the model asks for MORE than epsilon: every record within f x eps of its observed t = 1 frequency and
//! every pair within f x eps, for f in an ascending ladder (0.15, 0.2, ..., 1). The first f with a solution
//! gives the start. That uses only the leakage (observed frequencies and eps, never the truth), and the
//! result is a fully consistent LAMa database (f <= 1). Why it helps: the true database is usually far
//! inside epsilon (its worst pair is 0.16-0.48 x eps at 50x50), so a tight f leaves out most wrong
//! databases. Measured on hopper (Dec 26, OR-Tools 9.15, 16 threads, then the LNS polish for 90 s): Spitz,
//! Amsterdam, California 10-30% polished to the true database's own error (MSE 0.0-0.1 in the right
//! orientation) within seconds of CP-SAT time.
//!
//! Each pair's table lists the allowed or the forbidden combinations, whichever is shorter (a == b is left
//! out of both: all-different forbids it). CP-SAT needs ~125 bytes per table row, so a level whose tables
//! would not fit in 70% of the memory limit is skipped, and the looser levels (larger) with it.
use super::{LnsConfig, LnsSummary, PairLns};
use cp_sat::builder::{CpModelBuilder, IntVar, LinearExpr};
use cp_sat::ffi::Callbacks;
use cp_sat::proto::{CpSolverResponse, CpSolverStatus, SatParameters};
use log::{info, warn};
use rayon::prelude::*;
use std::ops::ControlFlow;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

/// Bytes of memory per table row, measured (model + presolve + search, 50x50 at 1-30%)
const BYTES_PER_ROW: f64 = 150.0;
/// CP-SAT gives every worker its own copy of the model: up to ~55-110 bytes per row PER WORKER at peak
/// (Spitz 50x50 uniform 1%, 1.4e7 rows, 16 workers: 24 GB; California uniform 30%, 4.8e7 rows: 43 GB), but
/// < 6 for the 4D grid at 30%: only used to choose the number of workers (at least 1)
const BYTES_PER_ROW_PER_WORKER: f64 = 110.0;
/// Same for the optimisation model (3 columns, cost variables): Spitz 50x50 30%, 3.1e7 rows, 16 GB
const BYTES_PER_COST_ROW: f64 = 550.0;
/// Each pair's / record's cost is rounded UP to one of about this many levels: every distinct cost value
/// becomes a literal in CP-SAT's presolve, and exact costs ran out of memory (15x15: 53 GB)
const COST_LEVELS: i64 = 10;

/// CP-SAT solve that is stopped once this process uses more than 85% of `limit`: its memory grows during the
/// search (Spitz 50x50 uniform 1%, level 0.4: over 40 GB from 2.3e7 rows), and slurm kills the whole job at
/// the limit. Returns the response and whether memory stopped it.
fn solve_within_memory<'a>(m: &CpModelBuilder, params: &SatParameters, callbacks: Callbacks<'a>, stop: &'a AtomicBool, limit: Option<u64>) -> (CpSolverResponse, bool) {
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

impl PairLns<'_> {
    /// |observed - expected| of record v holding value a (t = 1)
    fn t1_err(&self, v: usize, a: i64) -> f64 {
        (self.validate)(&[self.enc[v]], &[a]).1
    }

    /// Pair (i, j) = (a, b) within `cap` (and within epsilon)
    fn within(&self, i: usize, j: usize, a: i64, b: i64, cap: f64) -> bool {
        let (ok, err) = (self.validate)(&[self.enc[i], self.enc[j]], &[a, b]);
        ok && err <= cap
    }

    /// Estimated number of table rows (the shorter list of every pair) from a sample of pairs, so that it
    /// stays quick however large the problem is
    fn estimate_rows(&self, cand: &[Vec<i64>], cap: f64) -> f64 {
        use rand::{Rng, SeedableRng};
        let n_pairs = self.n as f64 * (self.n as f64 - 1.0) / 2.0;
        if self.n < 2 {
            return 0.0;
        }
        let mean = cand.iter().map(Vec::len).sum::<usize>() as f64 / self.n as f64;
        let samples = (1e9 / (mean * mean).max(1.0)).clamp(64.0, 2000.0) as usize;
        let mut rng = rand::rngs::StdRng::seed_from_u64(7);
        let picked: Vec<(usize, usize)> = (0..samples)
            .map(|_| {
                let i = rng.gen_range(0..self.n);
                let j = (i + rng.gen_range(1..self.n)) % self.n;
                (i.min(j), i.max(j))
            })
            .collect();
        let rows: f64 = picked
            .par_iter()
            .map(|&(i, j)| {
                let yes: usize = cand[i].iter().map(|&a| cand[j].iter().filter(|&&b| self.within(i, j, a, b, cap)).count()).sum();
                yes.min(cand[i].len() * cand[j].len() - yes) as f64
            })
            .sum();
        rows / samples as f64 * n_pairs
    }

    /// The start database from CP-SAT (see the module docs), or None (then the caller uses the Pumpkin start).
    pub(super) fn ortools_start(&self, cfg: &LnsConfig, summary: &mut LnsSummary) -> Option<Vec<i64>> {
        if !cfg.ortools_start {
            return None;
        }
        if cfg.eps <= 0.0 {
            warn!("OR-Tools start: epsilon unknown, using the Pumpkin start");
            return None;
        }
        let started = Instant::now();
        let threads = rayon::current_num_threads().max(1) as i32;
        let limit = if cfg.start_mem_gb > 0.0 { Some((cfg.start_mem_gb * 1e9) as u64) } else { super::memory_limit_bytes() };
        let mut result = None;
        for &f in &cfg.ortools_levels {
            let left = cfg.ortools_secs - started.elapsed().as_secs_f64();
            if left < 1.0 {
                summary.ortools_log.push(format!("{f}: no time left"));
                break;
            }
            let t = Instant::now();
            let cap = f * cfg.eps;
            let cand: Vec<Vec<i64>> =
                (0..self.n).map(|v| self.candidates[v].iter().copied().filter(|&a| self.t1_err(v, a) <= cap).collect()).collect();
            if cand.iter().any(Vec::is_empty) {
                summary.ortools_log.push(format!("{f}: a record has no value within {f} x eps"));
                continue;
            }
            // Memory check before storing anything (5D / 6D: 10^12 - 10^15 combinations, never fits): the
            // tables must fit. Workers: as many model copies as fit by BYTES_PER_ROW_PER_WORKER, but at least one
            // (that estimate is the worst measured case: 4D grid 30% needed < 6 bytes per row per worker, 16
            // workers, 1.2e8 rows, 10.8 GB in all; refusing a level on it lost the 4D start). The watcher in
            // solve_within_memory stops a level whose search grows too much.
            let mut workers = threads;
            if let Some(l) = limit {
                let rows = self.estimate_rows(&cand, cap);
                let room = 0.7 * l as f64 - super::rss_bytes() as f64 - rows * BYTES_PER_ROW;
                if room < 0.0 {
                    let msg = format!("{f}: ~{rows:.1e} table rows need ~{:.0} GB, too much for the memory limit", rows * BYTES_PER_ROW / 1e9);
                    warn!("OR-Tools start: {msg}; looser levels are larger, stopping here");
                    summary.ortools_log.push(msg);
                    break;
                }
                let fit = (room / (rows * BYTES_PER_ROW_PER_WORKER).max(1.0)).floor();
                workers = workers.min(fit.max(1.0) as i32);
            }
            let pairs: Vec<(usize, usize)> = (0..self.n).flat_map(|i| (i + 1..self.n).map(move |j| (i, j))).collect();
            let mut m = CpModelBuilder::default();
            let x: Vec<IntVar> = cand.iter().map(|c| m.new_int_var_from_values(c.iter().copied())).collect();
            m.add_all_different(x.iter().copied());
            let tables: Vec<(bool, Vec<[i64; 2]>)> = pairs
                .par_iter()
                .map(|&(i, j)| {
                    let (mut yes, mut no) = (Vec::new(), Vec::new());
                    for &a in &cand[i] {
                        for &b in &cand[j] {
                            if a != b {
                                if self.within(i, j, a, b, cap) { yes.push([a, b]) } else { no.push([a, b]) }
                            }
                        }
                    }
                    let forbidden = no.len() < yes.len();
                    let mut t = if forbidden { no } else { yes };
                    t.shrink_to_fit();
                    (forbidden, t)
                })
                .collect();
            let rows: usize = tables.iter().map(|t| t.1.len()).sum();
            for (&(i, j), (forbidden, t)) in pairs.iter().zip(tables) {
                if !forbidden {
                    m.add_allowed_assignments([x[i], x[j]], t);
                } else if !t.is_empty() {
                    m.add_forbidden_assignments([x[i], x[j]], t);
                }
            }
            let build = t.elapsed().as_secs_f64();
            // light presolve: the default one spends most of its time probing the expanded tables
            let params = SatParameters {
                num_workers: Some(workers),
                max_time_in_seconds: Some(cfg.ortools_level_secs.min(left)),
                linearization_level: Some(0),
                cp_model_probing_level: Some(0),
                symmetry_level: Some(0),
                max_presolve_iterations: Some(1),
                ..Default::default()
            };
            let mut found: Option<Vec<i64>> = None;
            let stop = AtomicBool::new(false);
            let on_solution = Callbacks::default().on_solution(|r| {
                found = Some(x.iter().map(|v| v.solution_value(r)).collect());
                ControlFlow::Break(())
            });
            let (r, out_of_memory) = solve_within_memory(&m, &params, on_solution, &stop, limit);
            let status = match (r.status(), &found) {
                (_, Some(_)) => "found".to_string(),
                (_, None) if out_of_memory => "stopped at 85% of the memory limit".to_string(),
                (CpSolverStatus::Infeasible, None) => "infeasible".to_string(),
                (s, None) => format!("{s:?}"),
            };
            let msg = format!("{f}: {status}, {rows:.3e} rows, {workers} workers, build {build:.1}s, solve {:.1}s", t.elapsed().as_secs_f64() - build);
            info!("OR-Tools start: level {msg}");
            summary.ortools_log.push(msg);
            if let Some(a) = found {
                // never hand the LNS an invalid database (every pair within eps, every record in its t = 1 table)
                let (_, viol) = self.score(&a);
                let t1_ok = (0..self.n).all(|v| self.t1_cost[v].contains_key(&a[v]));
                if viol.iter().all(|&c| c == 0) && t1_ok {
                    summary.ortools_level = Some(f);
                    result = Some(a);
                    break;
                }
                warn!("OR-Tools start: the level {f} solution is not consistent (bug?), trying the next level");
            }
        }
        match summary.ortools_level {
            Some(f) => info!("OR-Tools start: consistent start with every pair within {f} x eps after {:.1}s", started.elapsed().as_secs_f64()),
            None => warn!("OR-Tools start: nothing in {:.1}s, using the Pumpkin start", started.elapsed().as_secs_f64()),
        }
        if let (Some(f), Some(a)) = (summary.ortools_level, result.as_mut()) {
            if cfg.ortools_opt_secs > 0.0 {
                self.ortools_optimise(a, (f * cfg.ortools_opt_widen).min(1.0), cfg.eps, cfg.ortools_opt_secs, threads, limit, summary);
            }
        }
        summary.ortools_secs = started.elapsed().as_secs_f64();
        result
    }

    /// Lowers the total error of the consistent database `a` (in place) with CP-SAT: minimise the error
    /// (costs rounded up to ~COST_LEVELS levels) over the databases with every record and pair within `cap`,
    /// hinted with `a`, for at most `secs`. The result is kept only if its EXACT error is lower.
    fn ortools_optimise(&self, a: &mut Vec<i64>, rel: f64, eps: f64, secs: f64, threads: i32, limit: Option<u64>, summary: &mut LnsSummary) {
        let t = Instant::now();
        let cap = rel * eps;
        let cand: Vec<Vec<i64>> =
            (0..self.n).map(|v| self.candidates[v].iter().copied().filter(|&x| x == a[v] || self.t1_err(v, x) <= cap).collect()).collect();
        let pairs: Vec<(usize, usize)> = (0..self.n).flat_map(|i| (i + 1..self.n).map(move |j| (i, j))).collect();
        let cur: &[i64] = a;
        let tables: Vec<Vec<[i64; 3]>> = pairs
            .par_iter()
            .map(|&(i, j)| {
                cand[i]
                    .iter()
                    .flat_map(|&x| {
                        cand[j].iter().filter_map(move |&y| {
                            let keep = x != y && ((x == cur[i] && y == cur[j]) || self.within(i, j, x, y, cap));
                            keep.then(|| [x, y, self.pair_cost(i, j, x, y).unwrap_or(0)])
                        })
                    })
                    .collect()
            })
            .collect();
        let rows: usize = tables.iter().map(Vec::len).sum();
        if let Some(l) = limit {
            if rows as f64 * BYTES_PER_COST_ROW > 0.7 * l as f64 - super::rss_bytes() as f64 {
                let msg = format!("optimise: {rows:.3e} rows would need ~{:.0} GB, skipped", rows as f64 * BYTES_PER_COST_ROW / 1e9);
                warn!("OR-Tools start: {msg}");
                summary.ortools_log.push(msg);
                return;
            }
        }
        let max_cost = tables.iter().flatten().map(|r| r[2]).chain((0..self.n).flat_map(|v| cand[v].iter().map(move |&x| self.t1(v, x)))).max().unwrap_or(0);
        let step = ((max_cost + COST_LEVELS - 1) / COST_LEVELS).max(1);
        let up = |c: i64| (c + step - 1) / step;
        let mut m = CpModelBuilder::default();
        let x: Vec<IntVar> = cand.iter().map(|c| m.new_int_var_from_values(c.iter().copied())).collect();
        m.add_all_different(x.iter().copied());
        let mut total = LinearExpr::default();
        for v in 0..self.n {
            let r: Vec<[i64; 2]> = cand[v].iter().map(|&c| [c, up(self.t1(v, c))]).collect();
            let c = m.new_int_var([(0, r.iter().map(|r| r[1]).max().unwrap_or(0))]);
            m.add_allowed_assignments([x[v], c], r);
            m.add_hint(c, up(self.t1(v, a[v])));
            total += c;
        }
        for (&(i, j), t) in pairs.iter().zip(&tables) {
            let c = m.new_int_var([(0, t.iter().map(|r| up(r[2])).max().unwrap_or(0))]);
            m.add_allowed_assignments([x[i], x[j], c], t.iter().map(|r| [r[0], r[1], up(r[2])]));
            m.add_hint(c, up(self.pair_cost(i, j, a[i], a[j]).unwrap_or(0)));
            total += c;
        }
        drop(tables);
        for (v, &xv) in x.iter().enumerate() {
            m.add_hint(xv, a[v]);
        }
        m.minimize(total);
        let build = t.elapsed().as_secs_f64();
        let params = SatParameters {
            num_workers: Some(threads),
            max_time_in_seconds: Some(secs),
            linearization_level: Some(0),
            cp_model_probing_level: Some(0),
            symmetry_level: Some(0),
            max_presolve_iterations: Some(1),
            ..Default::default()
        };
        let mut last: Option<Vec<i64>> = None;
        let stop = AtomicBool::new(false);
        let on_solution = Callbacks::default().on_solution(|r| {
            last = Some(x.iter().map(|v| v.solution_value(r)).collect());
            ControlFlow::Continue(())
        });
        let (r, _) = solve_within_memory(&m, &params, on_solution, &stop, limit);
        let before = self.score(a).0;
        let mut after = before;
        if let Some(b) = last {
            let (e, viol) = self.score(&b);
            if viol.iter().all(|&c| c == 0) && (0..self.n).all(|v| self.t1_cost[v].contains_key(&b[v])) && e < before {
                after = e;
                *a = b;
            }
        }
        let msg = format!(
            "optimise within {:.2} x eps: {:?} (rounded objective {} bound {}), {rows:.3e} rows, build {build:.1}s, solve {:.1}s, error {before} -> {after}",
            rel,
            r.status(),
            r.objective_value,
            r.best_objective_bound,
            t.elapsed().as_secs_f64() - build
        );
        info!("OR-Tools start: {msg}");
        summary.ortools_log.push(msg);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::LAMA::mini_solver::{CpModel, TableConstraint};

    /// 4 records, 6 values each; `err` = distance of a pair / record holding the wrong values. eps = 1
    fn start(err: f64, levels: Vec<f64>, mem_gb: f64) -> (Option<Vec<i64>>, LnsSummary) {
        let mut t1 = CpModel::new(None);
        t1.num_vars = 4;
        for v in 0..4 {
            t1.table_constraints.push(TableConstraint { vars: vec![v], values: (0..6).map(|a| vec![a]).collect(), costs: vec![0; 6] });
        }
        // the truth [0, 1, 2, 3] is 0.22 off everywhere, anything else `err`
        let validator = move |enc: &[i64], x: &[i64]| -> (bool, f64) {
            let e = if enc == x { 0.22 } else { err };
            (e <= 1.0, e)
        };
        let lns = PairLns::new(&t1, vec![0, 1, 2, 3], 5, &validator);
        let cfg = LnsConfig { ortools_start: true, ortools_levels: levels, eps: 1.0, start_mem_gb: mem_gb, ..LnsConfig::default() };
        let mut summary = LnsSummary::default();
        let found = lns.ortools_start(&cfg, &mut summary);
        (found, summary)
    }

    #[test]
    fn climbs_to_the_tightest_level_with_a_database() {
        let (found, summary) = start(0.6, vec![0.1, 0.2, 0.3, 1.0], 64.0);
        assert_eq!(found, Some(vec![0, 1, 2, 3]), "only the truth is within 0.3 x eps");
        assert_eq!(summary.ortools_level, Some(0.3));
        assert_eq!(summary.ortools_log.len(), 3, "{:?}", summary.ortools_log);
    }

    #[test]
    fn falls_back_when_nothing_is_found_or_fits() {
        assert_eq!(start(0.6, vec![0.1, 0.2], 64.0).0, None);
        // 1 kB of memory: must not build anything
        let (found, summary) = start(0.6, vec![0.3], 1e-6);
        assert_eq!(found, None);
        assert!(summary.ortools_log[0].contains("memory limit"), "{:?}", summary.ortools_log);
    }
}
