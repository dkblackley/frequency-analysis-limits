use cp_sat::builder::{CpModelBuilder, IntVar, LinearExpr};
use cp_sat::ffi::Callbacks;
use cp_sat::proto::{CpSolverStatus, SatParameters};
use std::collections::HashSet;
use std::ops::ControlFlow;

fn permutations(n: i64) -> (CpModelBuilder, Vec<IntVar>) {
    let mut model = CpModelBuilder::default();
    let vars: Vec<_> = (0..n).map(|_| model.new_int_var([(0, n - 1)])).collect();
    model.add_all_different(vars.iter().copied());
    (model, vars)
}

#[test]
fn enumerate_everything() {
    let (model, vars) = permutations(4);
    let found = model.enumerate_solutions(&SatParameters::default(), None);
    assert!(found.complete);
    let distinct: HashSet<Vec<i64>> = found
        .solutions
        .iter()
        .map(|s| vars.iter().map(|v| v.solution_value(s)).collect())
        .collect();
    assert_eq!((found.solutions.len(), distinct.len()), (24, 24));
}

#[test]
fn enumerate_stops_at_the_limit() {
    // 12! = 479001600 solutions: only finishes if the search really stops
    let (model, _) = permutations(12);
    let found = model.enumerate_solutions(&SatParameters::default(), Some(1000));
    assert_eq!(found.solutions.len(), 1000);
    assert!(!found.complete);
    let distinct: HashSet<_> = found.solutions.iter().map(|s| &s.solution).collect();
    assert_eq!(distinct.len(), 1000);
}

#[test]
fn enumerate_infeasible_is_complete() {
    let mut model = CpModelBuilder::default();
    let x = model.new_int_var([(0, 3)]);
    model.add_allowed_assignments([x], Vec::<[i64; 1]>::new());
    let found = model.enumerate_solutions(&SatParameters::default(), Some(5));
    assert!(found.solutions.is_empty() && found.complete);
}

#[test]
fn tables() {
    let mut model = CpModelBuilder::default();
    let x = model.new_int_var([(0, 9)]);
    let y = model.new_int_var([(0, 9)]);
    model.add_allowed_assignments([x, y], vec![vec![1, 5], vec![2, 3], vec![4, 4]]);
    model.add_forbidden_assignments([x, y], [[2, 3]]);
    let found = model.enumerate_solutions(&SatParameters::default(), None);
    let got: HashSet<_> = found
        .solutions
        .iter()
        .map(|s| (x.solution_value(s), y.solution_value(s)))
        .collect();
    assert_eq!(got, vec![(1, 5), (4, 4)].into_iter().collect());
}

#[test]
#[should_panic(expected = "one value per expression")]
fn table_with_wrong_arity() {
    let mut model = CpModelBuilder::default();
    let x = model.new_int_var([(0, 9)]);
    model.add_allowed_assignments([x], [[1, 2]]);
}

#[test]
fn optimize_hint_enumerate() {
    let (mut model, vars) = permutations(8);
    let mut cost = LinearExpr::default();
    for (i, v) in vars.iter().enumerate() {
        cost += (i as i64 + 1, *v);
    }
    model.minimize(cost);
    let (mut objectives, mut bounds) = (vec![], vec![]);
    let best = model.solve_with_callbacks(
        &SatParameters::default(),
        Callbacks::default()
            .on_solution(|r| {
                objectives.push(r.objective_value);
                ControlFlow::Continue(())
            })
            .on_best_bound(|b| {
                bounds.push(b);
                ControlFlow::Continue(())
            }),
    );
    assert_eq!(best.status(), CpSolverStatus::Optimal);
    assert_eq!(best.objective_value, 84.);
    assert!(objectives.windows(2).all(|w| w[1] < w[0]), "{:?}", objectives);
    assert_eq!(objectives.last(), Some(&84.));
    assert!(bounds.windows(2).all(|w| w[1] > w[0]) && bounds.iter().all(|b| *b <= 84.));

    model.set_hints_from(&best);
    let found = model.enumerate_solutions(&SatParameters::default(), Some(50));
    assert_eq!(found.solutions.len(), 50);
    assert_eq!(found.solutions[0].solution, best.solution);
    assert!(model.proto().objective.is_some());
}

#[test]
fn a_panic_in_a_callback_reaches_the_caller() {
    let (model, _) = permutations(5);
    let result = std::panic::catch_unwind(|| {
        model.solve_with_callbacks(
            &SatParameters::default(),
            Callbacks::default().on_solution(|_| panic!("from the callback")),
        )
    });
    assert_eq!(result.unwrap_err().downcast_ref::<&str>(), Some(&"from the callback"));
}

#[test]
fn a_flag_set_from_another_thread_stops_the_search() {
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::time::{Duration, Instant};
    let (model, _) = permutations(13); // 6e9 solutions: never finishes by itself
    let params = SatParameters {
        enumerate_all_solutions: Some(true),
        num_workers: Some(1),
        max_time_in_seconds: Some(60.),
        ..Default::default()
    };
    let (stop, start) = (AtomicBool::new(false), Instant::now());
    std::thread::scope(|s| {
        s.spawn(|| {
            std::thread::sleep(Duration::from_millis(300));
            stop.store(true, Ordering::Relaxed);
        });
        let r = model.solve_with_callbacks(&params, Callbacks::default().stop_when(&stop));
        assert_eq!(r.status(), CpSolverStatus::Feasible);
    });
    assert!(start.elapsed() < Duration::from_secs(20), "{:?}", start.elapsed());
}
