#![allow(clippy::unwrap_used)]
#![allow(clippy::expect_used)]

use frequency_analysis_limits::dataloader::tester::testDB;
use frequency_analysis_limits::dataloader::three_d::{Point3D, ThreeDMap};
use frequency_analysis_limits::dataloader::two_d::{Location, TwoDMap};
use frequency_analysis_limits::dataloader::{flatten_nd, unflatten_nd, Searchable};
use frequency_analysis_limits::LAMA::enclosing_sums;
use frequency_analysis_limits::LAMA::freq_tables::FreqTables;
use frequency_analysis_limits::LAMA::lazy_lns::{LnsConfig, PairLns};
use frequency_analysis_limits::LAMA::query::QueryDistribution;
use frequency_analysis_limits::LAMA::selector::Selector;
use frequency_analysis_limits::LAMA::solver::CpSolverStatus::{Feasible, Optimal};
use frequency_analysis_limits::LAMA::solver::Solver;
use frequency_analysis_limits::LAMA::translator::Translator;
use frequency_analysis_limits::LAMA::utility::{find_valid_solution, get_mbq};
use frequency_analysis_limits::{DomPair, Record};
use log::{error, info};
use rustc_hash::FxHashMap;
use std::collections::{HashMap, HashSet};
use std::time::Duration;

fn check_isomorphism(responses: &HashMap<i64, i64>, rows: i64, cols: i64) -> Option<&'static str> {
    let mut true_to_guessed = HashMap::new();
    for (encrypted_alias, guessed_id) in responses {
        true_to_guessed.insert(encrypted_alias, *guessed_id);
    }

    let max_r = rows - 1;
    let max_c = cols - 1;
    let to_coord = |id: i64| -> (i64, i64) { (id / cols, id % cols) };
    let to_id = |r: i64, c: i64| -> i64 { r * cols + c };

    let transformations: Vec<(&str, Box<dyn Fn(i64, i64) -> (i64, i64)>)> = vec![
        ("Identity (Perfect Match)", Box::new(|r, c| (r, c))),
        ("Rotated 90°", Box::new(move |r, c| (c, max_r - r))),
        ("Rotated 180°", Box::new(move |r, c| (max_r - r, max_c - c))),
        ("Rotated 270°", Box::new(move |r, c| (max_c - c, r))),
        (
            "Reflected Horizontal (Flip Y)",
            Box::new(move |r, c| (r, max_c - c)),
        ),
        (
            "Reflected Vertical (Flip X)",
            Box::new(move |r, c| (max_r - r, c)),
        ),
        ("Reflected Main Diagonal", Box::new(|r, c| (c, r))),
        (
            "Reflected Anti-Diagonal",
            Box::new(move |r, c| (max_c - c, max_r - r)),
        ),
    ];

    for (name, transform) in transformations {
        let mut is_match = true;
        for (&true_id, &guessed_id) in &true_to_guessed {
            let (r, c) = to_coord(*true_id);
            let (trans_r, trans_c) = transform(r, c);
            if guessed_id != to_id(trans_r, trans_c) {
                is_match = false;
                break;
            }
        }
        if is_match {
            return Some(name);
        }
    }

    None
}

#[test]
fn end_flat() {
    let _ = env_logger::builder()
        .is_test(true)
        .filter_level(log::LevelFilter::Debug)
        .try_init();

    let points = vec![
        Location { longitude: 0.0, latitude: 0.0 },
        Location { longitude: 1.0, latitude: 0.0 },
        Location { longitude: 0.0, latitude: 1.0 },
        Location { longitude: 2.0, latitude: 1.0 },
        Location { longitude: 1.0, latitude: 3.0 },
        Location { longitude: 3.0, latitude: 2.0 },
    ];
    let loaded_db: Box<dyn Searchable + Sync> =
        Box::new(TwoDMap::new_unscaled(points, "flat_test", (1, 1), (1, 1)).unwrap());

    let selector = Selector::new("flat", &loaded_db);
    let (low_pair, high_pair) = loaded_db.get_dom_pair();
    let universe = loaded_db.get_universe();
    let largest_enc_val: i64 = flatten_nd(&high_pair, &high_pair, &low_pair);

    let mut translator = Translator::new(largest_enc_val, universe.clone(), &3, true);
    let query_dist_ref = &selector.query_distribution;
    let prob = |vals: &[i64]| -> f64 {
        let recs: Vec<Record> = vals
            .iter()
            .map(|&v| unflatten_nd(v, &high_pair, &low_pair))
            .collect();
        query_dist_ref.cumulative_prob_lookup(&get_mbq(&recs))
    };
    let active_eps = 1e-5;
    let validate_candidate = |enc_tuple: &[i64], proposed_plaintexts: &[i64]| -> (bool, f64) {
        let err = (prob(enc_tuple) - prob(proposed_plaintexts)).abs();
        (err <= active_eps, err)
    };

    translator.process_t1(&universe, &validate_candidate);
    translator.process_t_greater_than_1(2, &universe, &validate_candidate);
    translator.process_t_greater_than_1(3, &universe, &validate_candidate);

    let mut solver = Solver::new(translator.get_var_index_map());
    let mut model = translator.get_proto_model();
    let responses = solver.solve(&mut model, largest_enc_val, false);
    assert!(solver.solution_stat == Optimal || solver.solution_stat == Feasible);
    let valid = find_valid_solution(&responses, &solver.num_sols);
    assert_ne!(valid.0, -1);
}

#[test]
fn end_to_end() {
    let _ = env_logger::builder()
        .is_test(true)
        .filter_level(log::LevelFilter::Debug)
        .try_init();

    let rows_cols = 6;
    let dim = 2;
    let loaded_db: Box<dyn Searchable + Sync> = Box::new(testDB::new(dim, rows_cols, 70));

    let dist = "uniform";
    let selector = Selector::new(dist, &loaded_db);
    let (low_pair, high_pair) = loaded_db.get_dom_pair();
    let universe = loaded_db.get_universe();
    let largest_enc_val: i64 = flatten_nd(&high_pair, &high_pair, &low_pair);

    let mut translator = Translator::new(largest_enc_val, universe.clone(), &3, true);
    let query_dist_ref = &selector.query_distribution;
    let prob = |vals: &[i64]| -> f64 {
        let recs: Vec<Record> = vals
            .iter()
            .map(|&v| unflatten_nd(v, &high_pair, &low_pair))
            .collect();
        query_dist_ref.cumulative_prob_lookup(&get_mbq(&recs))
    };
    let active_eps = 1e-9;
    let validate_candidate = |enc_tuple: &[i64], proposed_plaintexts: &[i64]| -> (bool, f64) {
        let err = (prob(enc_tuple) - prob(proposed_plaintexts)).abs();
        (err <= active_eps, err)
    };

    translator.process_t1(&universe, &validate_candidate);
    translator.process_t_greater_than_1(2, &universe, &validate_candidate);
    translator.process_t_greater_than_1(3, &universe, &validate_candidate);

    let mut solver = Solver::new(translator.get_var_index_map());
    let mut model = translator.get_proto_model();
    let responses = solver.solve(&mut model, largest_enc_val, false);

    let total_responses = responses.values().next().map_or(0, Vec::len);
    if solver.solution_stat != Optimal && solver.solution_stat != Feasible
        || total_responses < 2
    {
        error!("Solver failed to reconstruct full universe; status={:?}", solver.solution_stat);
        panic!("Solver did not return a full assignment.");
    }

    for i in 0..total_responses {
        let iso_map: HashMap<i64, i64> = responses.iter().map(|(&k, v)| (k, v[i])).collect();
        assert!(
            check_isomorphism(&iso_map, rows_cols as i64, rows_cols as i64).is_some(),
            "Solver produced a mathematically invalid reconstruction."
        );
    }

    let valid = find_valid_solution(&responses, &(total_responses as i32));
    assert_ne!(valid.0, -1);
}

/// Runs the active sampled-setting pipeline (`Selector::sample_percent_responses` + `enclosing_sums`
/// + `FreqTables` + `Translator::process_t1` + `PairLns::run`) and asserts it produces consistent
/// databases where every pair satisfies `|obs - exp| <= eps`.
fn run_sampled_pair_lns(dist_noise: f64) {
    let loaded_db: Box<dyn Searchable + Sync> = Box::new(testDB::new(2, 6, 35));
    let dist = "gaussian";
    let selector = Selector::new_with_noise(dist, &loaded_db, dist_noise);
    let attacker_dist = QueryDistribution::new(
        selector.query_distribution.pairs.clone(),
        &loaded_db,
        dist.parse().unwrap(),
    );

    let (observed_queries, eps) = selector.sample_percent_responses(0.25, 0.1);
    let max_dist_err = selector
        .query_distribution
        .mbq_to_cumulative_prob
        .iter()
        .map(|(mbq, p)| (p - attacker_dist.cumulative_prob_lookup(mbq)).abs())
        .fold(0.0, f64::max);
    if dist_noise > 0.0 {
        assert!(
            max_dist_err <= dist_noise + 1e-9,
            "distribution error {max_dist_err} exceeds dist_noise {dist_noise}"
        );
    }
    let active_eps = if dist_noise > 0.0 { eps + dist_noise } else { eps };

    let (low_pair, high_pair) = loaded_db.get_dom_pair();
    let universe = loaded_db.get_universe();
    let largest_enc_val = flatten_nd(&high_pair, &high_pair, &low_pair);
    let all_dompairs = &selector.query_distribution.pairs;
    let pair_index: FxHashMap<&DomPair, usize> =
        all_dompairs.iter().enumerate().map(|(i, p)| (p, i)).collect();
    let mut hist = vec![0.0; all_dompairs.len()];
    for q in &observed_queries {
        hist[pair_index[q]] += 1.0;
    }
    let q_len = observed_queries.len() as f64;
    let observed: Vec<f64> = enclosing_sums(all_dompairs, &hist, &low_pair, &high_pair)
        .into_iter()
        .map(|c| c / q_len)
        .collect();
    let obs_lookup = |mbq: &DomPair| -> f64 { pair_index.get(mbq).map_or(0.0, |&i| observed[i]) };
    let exp_lookup = |mbq: &DomPair| -> f64 { attacker_dist.cumulative_prob_lookup(mbq) };
    let tables = FreqTables::build(
        &low_pair,
        &high_pair,
        largest_enc_val,
        &universe,
        &obs_lookup,
        &exp_lookup,
    );
    let validate = |enc_tuple: &[i64], proposed: &[i64]| -> (bool, f64) {
        let err = (tables.observed(enc_tuple) - tables.expected(proposed)).abs();
        (err <= active_eps, err)
    };

    let mut translator = Translator::new(largest_enc_val, universe.clone(), &2, false);
    translator.process_t1(&universe, &validate);
    let var_index_map = translator.get_var_index_map();
    let mut enc_of_var = vec![0i64; var_index_map.len()];
    for (idx, enc) in var_index_map.values() {
        enc_of_var[*idx as usize] = *enc;
    }
    let lns = PairLns::new(
        translator.proto_model_ref(),
        enc_of_var.clone(),
        largest_enc_val,
        &validate,
    );
    translator.clear_tables();

    let cfg = LnsConfig {
        restarts: 8,
        steps_per_restart: 200,
        target_outputs: 10,
        deadline: Some(std::time::Instant::now() + Duration::from_secs(15)),
        eps: active_eps,
        num_queries: observed_queries.len(),
        ..LnsConfig::default()
    };
    let (found, summary) = lns.run(&cfg);
    assert!(!summary.start_failed, "t=1 start should succeed on 6x6");
    assert!(summary.output_is_consistent, "expected consistent DB (noise={dist_noise})");
    assert!(!found.is_empty(), "expected at least one consistent DB");
    for rec in &found {
        let unique: HashSet<_> = rec.assignment.iter().copied().collect();
        assert_eq!(unique.len(), enc_of_var.len(), "reconstruction must be all-different");
        for i in 0..enc_of_var.len() {
            assert!(validate(&[enc_of_var[i]], &[rec.assignment[i]]).0);
            for j in (i + 1)..enc_of_var.len() {
                assert!(
                    validate(
                        &[enc_of_var[i], enc_of_var[j]],
                        &[rec.assignment[i], rec.assignment[j]]
                    )
                    .0
                );
            }
        }
    }
}

#[test]
fn end_to_end_sampled() {
    let _ = env_logger::builder()
        .is_test(true)
        .filter_level(log::LevelFilter::Info)
        .try_init();
    run_sampled_pair_lns(0.0);
}

#[test]
fn end_to_end_sampled_noisy() {
    let _ = env_logger::builder()
        .is_test(true)
        .filter_level(log::LevelFilter::Info)
        .try_init();
    run_sampled_pair_lns(0.01);
}

/// Everything one perfect-setting run produces, normalised so the two t = 2 paths can be compared.
#[derive(Debug, PartialEq)]
struct PerfectRun {
    tables: Vec<(usize, Vec<(Vec<i64>, Vec<Vec<i64>>)>)>,
    last_solutions: Vec<Vec<i64>>,
    constraints_per_t: Vec<(usize, usize)>,
    recons_per_t: Vec<(usize, usize)>,
    databases: Vec<Vec<(i64, i64)>>,
}

fn perfect_run(
    loaded_db: &Box<dyn Searchable + Sync>,
    selector: &Selector,
    eps: f64,
    max_t: usize,
    lazy: bool,
) -> PerfectRun {
    let (low_pair, high_pair) = loaded_db.get_dom_pair();
    let universe = loaded_db.get_universe();
    let largest_enc_val: i64 = flatten_nd(&high_pair, &high_pair, &low_pair);
    let mut translator = Translator::new(largest_enc_val, universe.clone(), &max_t, true);
    translator.set_lazy_pairs(lazy);

    let q = &selector.query_distribution;
    let prob = |vals: &[i64]| -> f64 {
        let recs: Vec<Record> = vals
            .iter()
            .map(|&v| unflatten_nd(v, &high_pair, &low_pair))
            .collect();
        q.cumulative_prob_lookup(&get_mbq(&recs))
    };
    let active_eps = if eps == 0.0 { 1e-9 } else { eps };
    let validate = |enc: &[i64], pt: &[i64]| -> (bool, f64) {
        let err = (prob(enc) - prob(pt)).abs();
        (err <= active_eps, err)
    };

    translator.process_t1(&universe, &validate);
    for t in 2..=max_t {
        translator.process_t_greater_than_1(t, &universe, &validate);
    }

    let mut tables = Vec::new();
    for t in 2..=max_t {
        let mut rows: Vec<(Vec<i64>, Vec<Vec<i64>>)> = translator.t_assignment_archive[&t]
            .iter()
            .map(|(k, v)| {
                let mut v = v.clone();
                v.sort();
                (k.clone(), v)
            })
            .collect();
        rows.sort();
        tables.push((t, rows));
    }
    let mut last_solutions = translator.last_solutions.clone().unwrap_or_default();
    last_solutions.sort();
    let mut constraints_per_t: Vec<_> = translator
        .metadata
        .constraints_per_t
        .clone()
        .into_iter()
        .collect();
    constraints_per_t.sort();
    let mut recons_per_t: Vec<_> = translator
        .metadata
        .recons_per_t
        .clone()
        .into_iter()
        .collect();
    recons_per_t.sort();

    let responses = match translator.take_final_databases() {
        Some(dbs) => {
            assert!(
                lazy && max_t == 2,
                "take_final_databases is only for the lazy pair path at t = 2"
            );
            dbs
        }
        None => {
            let mut solver = Solver::new(translator.get_var_index_map());
            let mut model = translator.get_proto_model();
            let responses = solver.solve(&mut model, largest_enc_val, false);
            assert!(
                solver.solution_stat == Optimal || solver.solution_stat == Feasible,
                "no databases found"
            );
            responses
        }
    };
    let num_dbs = responses.values().next().map_or(0, Vec::len);
    let mut databases: Vec<Vec<(i64, i64)>> = (0..num_dbs)
        .map(|d| {
            let mut db: Vec<(i64, i64)> = responses.iter().map(|(enc, vals)| (*enc, vals[d])).collect();
            db.sort();
            db
        })
        .collect();
    databases.sort();

    PerfectRun {
        tables,
        last_solutions,
        constraints_per_t,
        recons_per_t,
        databases,
    }
}

#[test]
fn perfect_lazy_pairs_match_tables() {
    let _ = env_logger::builder()
        .is_test(true)
        .filter_level(log::LevelFilter::Info)
        .try_init();
    let cases = [
        ("uniform", 6, 35, 0.0, 2),
        ("gaussian", 6, 35, 0.0, 2),
        ("uniform", 6, 35, 0.004, 2),
        ("gaussian", 6, 35, 0.004, 2),
        ("beta", 6, 35, 0.004, 2),
        ("uniform", 7, 30, 0.002, 2),
        ("gaussian", 8, 25, 0.002, 2),
        ("uniform", 6, 35, 0.01, 2),
        ("gaussian", 6, 35, 0.01, 2),
        ("beta", 6, 35, 0.01, 2),
        ("gaussian", 7, 30, 0.006, 2),
        ("uniform", 10, 12, 0.002, 2),
        ("uniform", 6, 35, 0.03, 2),
        ("gaussian", 6, 35, 0.03, 2),
    ];
    for (dist, side, density, eps, max_t) in cases {
        let loaded_db: Box<dyn Searchable + Sync> = Box::new(testDB::new(2, side, density));
        let selector = Selector::new(dist, &loaded_db);
        let tables = perfect_run(&loaded_db, &selector, eps, max_t, false);
        let lazy = perfect_run(&loaded_db, &selector, eps, max_t, true);
        let tables_again = perfect_run(&loaded_db, &selector, eps, max_t, false);
        assert_eq!(tables, tables_again, "table path not deterministic: {dist} {side}x{side} eps {eps}");
        info!(
            "{dist} {side}x{side} {density}% eps {eps} t<={max_t}: {} databases, t=2 rows {:?}",
            tables.databases.len(),
            tables.constraints_per_t
        );
        assert!(!tables.databases.is_empty());
        let ctx = format!("{dist} {side}x{side} eps {eps}");
        assert_eq!(tables.last_solutions, lazy.last_solutions, "lazy round solutions differ: {ctx}");
        assert_eq!(tables.constraints_per_t, lazy.constraints_per_t, "lazy bookkeeping differs: {ctx}");
        assert_eq!(tables.recons_per_t, lazy.recons_per_t, "lazy bookkeeping differs: {ctx}");
        assert_eq!(tables.databases, lazy.databases, "final databases differ (final solve skipped): {ctx}");
        assert_eq!(tables.databases.len(), tables.last_solutions.len(), "final solve changed the set: {ctx}");
    }
}

#[test]
fn perfect_direct_lazy_pairs_match_tables() {
    let _ = env_logger::builder()
        .is_test(true)
        .filter_level(log::LevelFilter::Info)
        .try_init();
    let cases = [
        ("flat", 6, 35, 0.0),
        ("uniform", 6, 35, 0.0),
        ("gaussian", 6, 35, 0.0),
        ("uniform", 6, 35, 0.01),
        ("gaussian", 6, 35, 0.01),
        ("beta", 6, 35, 0.01),
        ("flat", 7, 30, 0.0),
    ];
    for (dist, side, density, eps) in cases {
        let loaded_db: Box<dyn Searchable + Sync> = Box::new(testDB::new(2, side, density));
        let selector = Selector::new(dist, &loaded_db);
        let tables = perfect_run(&loaded_db, &selector, eps, 2, false);

        let (low_pair, high_pair) = loaded_db.get_dom_pair();
        let universe = loaded_db.get_universe();
        let largest_enc_val = flatten_nd(&high_pair, &high_pair, &low_pair);
        let coords: Vec<Record> = (0..=largest_enc_val)
            .map(|v| unflatten_nd(v, &high_pair, &low_pair))
            .collect();
        let q = &selector.query_distribution;
        let prob = |vals: &[i64]| -> f64 {
            let recs: Vec<Record> = vals.iter().map(|&v| coords[v as usize].clone()).collect();
            q.cumulative_prob_lookup(&get_mbq(&recs))
        };
        let active_eps = if eps == 0.0 { 1e-9 } else { eps };
        let validate = |enc: &[i64], pt: &[i64]| -> (bool, f64) {
            let err = (prob(enc) - prob(pt)).abs();
            (err <= active_eps, err)
        };

        let mut translator = Translator::new(largest_enc_val, universe.clone(), &2, true);
        translator.set_lazy_pairs(true);
        translator.process_t1(&universe, &validate);
        translator.process_t2_direct_lazy(
            &low_pair,
            &high_pair,
            &coords,
            &q.mbq_to_cumulative_prob,
            &q.mbq_to_cumulative_prob,
            active_eps,
            &validate,
        );
        let responses = translator
            .take_final_databases()
            .expect("take_final_databases missing");
        let num_dbs = responses.values().next().map_or(0, Vec::len);
        let mut databases: Vec<Vec<(i64, i64)>> = (0..num_dbs)
            .map(|d| {
                let mut db: Vec<(i64, i64)> = responses.iter().map(|(enc, vals)| (*enc, vals[d])).collect();
                db.sort();
                db
            })
            .collect();
        databases.sort();

        assert_eq!(
            tables.databases, databases,
            "direct lazy oracle differs from materialized tables on {dist} {side}x{side} eps {eps}"
        );
    }
}

#[test]
fn perfect_max_solutions_caps_fairly() {
    let _ = env_logger::builder()
        .is_test(true)
        .filter_level(log::LevelFilter::Info)
        .try_init();
    let loaded_db: Box<dyn Searchable + Sync> = Box::new(testDB::new(2, 6, 35));
    let selector = Selector::new("flat", &loaded_db);
    let exact = perfect_run(&loaded_db, &selector, 0.0, 2, true);
    let total = exact.databases.len();
    assert!(total >= 8, "expected at least 8 flat solutions, got {total}");

    let run_with_cap = |cap: usize| -> Vec<Vec<(i64, i64)>> {
        let (low_pair, high_pair) = loaded_db.get_dom_pair();
        let universe = loaded_db.get_universe();
        let largest_enc_val = flatten_nd(&high_pair, &high_pair, &low_pair);
        let coords: Vec<Record> = (0..=largest_enc_val)
            .map(|v| unflatten_nd(v, &high_pair, &low_pair))
            .collect();
        let q = &selector.query_distribution;
        let prob = |vals: &[i64]| -> f64 {
            let recs: Vec<Record> = vals.iter().map(|&v| coords[v as usize].clone()).collect();
            q.cumulative_prob_lookup(&get_mbq(&recs))
        };
        let validate = |enc: &[i64], pt: &[i64]| -> (bool, f64) {
            let err = (prob(enc) - prob(pt)).abs();
            (err <= 1e-9, err)
        };
        let mut translator = Translator::new(largest_enc_val, universe.clone(), &2, true);
        translator.set_lazy_pairs(true);
        translator.set_max_solutions(Some(cap));
        translator.process_t1(&universe, &validate);
        translator.process_t2_direct_lazy(
            &low_pair,
            &high_pair,
            &coords,
            &q.mbq_to_cumulative_prob,
            &q.mbq_to_cumulative_prob,
            1e-9,
            &validate,
        );
        let responses = translator
            .take_final_databases()
            .expect("take_final_databases missing");
        let num_dbs = responses.values().next().map_or(0, Vec::len);
        let mut dbs: Vec<Vec<(i64, i64)>> = (0..num_dbs)
            .map(|d| {
                let mut db: Vec<(i64, i64)> = responses.iter().map(|(enc, vals)| (*enc, vals[d])).collect();
                db.sort();
                db
            })
            .collect();
        dbs.sort();
        dbs
    };

    let uncapped = run_with_cap(total + 50);
    assert_eq!(uncapped, exact.databases);

    let cap = (total / 2).max(1);
    let capped = run_with_cap(cap);
    assert_eq!(capped.len(), cap);
    let exact_set: HashSet<_> = exact.databases.iter().collect();
    let unique_set: HashSet<_> = capped.iter().collect();
    assert_eq!(unique_set.len(), cap, "capped solutions must be distinct");
    for db in &capped {
        assert!(exact_set.contains(db), "capped solution not in exact solution set");
    }
}

#[test]
fn perfect_flat_direct_oracle_matches_tables_2d_and_3d() {
    let _ = env_logger::builder()
        .is_test(true)
        .filter_level(log::LevelFilter::Info)
        .try_init();

    let raw_2d: Vec<Location> = vec![
        Location { longitude: 0.0, latitude: 0.0 },
        Location { longitude: 1.0, latitude: 0.0 },
        Location { longitude: 0.0, latitude: 1.0 },
        Location { longitude: 1.0, latitude: 1.0 },
        Location { longitude: 2.0, latitude: 0.0 },
        Location { longitude: 3.0, latitude: 2.0 },
        Location { longitude: 1.0, latitude: 3.0 },
        Location { longitude: 3.0, latitude: 3.0 },
    ];
    let raw_3d: Vec<Point3D> = vec![
        Point3D { x: 0.0, y: 0.0, z: 0.0 },
        Point3D { x: 1.0, y: 0.0, z: 0.0 },
        Point3D { x: 0.0, y: 1.0, z: 0.0 },
        Point3D { x: 0.0, y: 0.0, z: 1.0 },
        Point3D { x: 1.0, y: 1.0, z: 0.0 },
        Point3D { x: 2.0, y: 0.0, z: 1.0 },
        Point3D { x: 0.0, y: 2.0, z: 1.0 },
        Point3D { x: 2.0, y: 2.0, z: 1.0 },
        Point3D { x: 1.0, y: 2.0, z: 0.0 },
    ];

    let dbs: Vec<(&str, Box<dyn Searchable + Sync>)> = vec![
        ("2d_6x6", Box::new(testDB::new(2, 6, 35))),
        ("2d_7x7", Box::new(testDB::new(2, 7, 30))),
        ("2d_pad2", Box::new(TwoDMap::new_unscaled(raw_2d, "toy2d", (2, 2), (2, 2)).unwrap())),
        ("3d_4x4x4", Box::new(testDB::new(3, 4, 25))),
        (
            "3d_pad2",
            Box::new(ThreeDMap::new_unscaled_padded(raw_3d, "toy3d", (2, 2), (2, 2), (2, 2)).unwrap()),
        ),
    ];

    for (label, loaded_db) in dbs {
        let selector = Selector::new("flat", &loaded_db);
        let use_lazy_baseline = matches!(label, "2d_pad2" | "3d_4x4x4" | "3d_pad2");
        let exact = perfect_run(&loaded_db, &selector, 0.0, 2, use_lazy_baseline);

        let (low_pair, high_pair) = loaded_db.get_dom_pair();
        let universe = loaded_db.get_universe();
        let largest_enc_val = flatten_nd(&high_pair, &high_pair, &low_pair);
        let coords: Vec<Record> = (0..=largest_enc_val)
            .map(|v| unflatten_nd(v, &high_pair, &low_pair))
            .collect();
        let (probs_by_l1, _) = QueryDistribution::compute_flat_probs_by_l1(&low_pair, &high_pair);
        let l1_prob = |vals: &[i64]| -> f64 {
            let dims = low_pair.len();
            let first = &coords[vals[0] as usize];
            let mut l1 = 0usize;
            for d in 0..dims {
                let mut lo = first[d];
                let mut hi = lo;
                for &v in &vals[1..] {
                    let c = coords[v as usize][d];
                    if c < lo { lo = c; }
                    if c > hi { hi = c; }
                }
                l1 += (hi - lo) as usize;
            }
            probs_by_l1[l1]
        };
        let validate = |enc: &[i64], pt: &[i64]| -> (bool, f64) {
            let err = (l1_prob(enc) - l1_prob(pt)).abs();
            (err <= 1e-9, err)
        };

        let run_flat = |cap: Option<usize>| -> Vec<Vec<(i64, i64)>> {
            let mut translator = Translator::new(largest_enc_val, universe.clone(), &2, true);
            translator.set_lazy_pairs(true);
            translator.set_max_solutions(cap);
            translator.process_t1(&universe, &validate);
            translator.process_t2_direct_flat(
                &low_pair,
                &high_pair,
                &coords,
                &probs_by_l1,
                1e-9,
                &validate,
            );
            let responses = translator
                .take_final_databases()
                .expect("take_final_databases missing");
            let num_dbs = responses.values().next().map_or(0, Vec::len);
            let mut dbs: Vec<Vec<(i64, i64)>> = (0..num_dbs)
                .map(|d| {
                    let mut db: Vec<(i64, i64)> = responses.iter().map(|(enc, vals)| (*enc, vals[d])).collect();
                    db.sort();
                    db
                })
                .collect();
            dbs.sort();
            dbs
        };

        let fast_dbs = run_flat(None);
        assert_eq!(
            exact.databases, fast_dbs,
            "FlatDirectOracle differs from materialized tables on {label}"
        );
        info!("{label}: exact match ({} DBs)", fast_dbs.len());

        if label == "3d_pad2" {
            let total = fast_dbs.len();
            assert!(total >= 20, "expected >= 20 solutions on 3d_pad2, got {total}");
            let uncapped = run_flat(Some(total + 50));
            assert_eq!(uncapped, exact.databases, "3d_pad2 cap >= total must stay exact");
            let cap = total / 2;
            let capped = run_flat(Some(cap));
            assert_eq!(capped.len(), cap, "3d_pad2 cap={cap} must return {cap} DBs");
            let exact_set: HashSet<_> = exact.databases.iter().collect();
            let unique_set: HashSet<_> = capped.iter().collect();
            assert_eq!(unique_set.len(), cap, "3d_pad2 capped DBs must be distinct");
            for db in &capped {
                assert!(exact_set.contains(db), "3d_pad2 capped DB not in exact set");
            }
            info!("3d_pad2 --max-solutions {cap}/{total}: exact distinct subset verified");
        }
    }
}

#[test]
#[ignore]
fn bench_nh_pad10_flat_exact() {
    use std::time::Instant;

    let _ = env_logger::builder()
        .is_test(true)
        .filter_level(log::LevelFilter::Info)
        .try_init();
    let t0 = Instant::now();
    let locs = ThreeDMap::load_array_locations_from_file("databases/16x16x14/nh/nh.json").unwrap();
    let loaded_db: Box<dyn Searchable + Sync> =
        Box::new(ThreeDMap::new_unscaled_padded(locs, "nh", (10, 10), (10, 10), (10, 10)).unwrap());
    let (low_pair, high_pair) = loaded_db.get_dom_pair();
    assert_eq!((low_pair.as_slice(), high_pair.as_slice()), (&[0, 0, 0][..], &[35, 35, 33][..]));
    let universe = loaded_db.get_universe();
    assert_eq!(universe.len(), 1349);
    let largest_enc_val = flatten_nd(&high_pair, &high_pair, &low_pair);
    let coords: Vec<Record> = (0..=largest_enc_val)
        .map(|v| unflatten_nd(v, &high_pair, &low_pair))
        .collect();

    let (probs_by_l1, total_weight) = QueryDistribution::compute_flat_probs_by_l1(&low_pair, &high_pair);
    println!(
        "compute_flat_probs_by_l1: {:.4}s, len={}, total_weight={total_weight:.6e}",
        t0.elapsed().as_secs_f64(),
        probs_by_l1.len()
    );

    let l1_prob = |vals: &[i64]| -> f64 {
        let first = &coords[vals[0] as usize];
        let mut l1 = 0usize;
        for d in 0..3 {
            let mut lo = first[d];
            let mut hi = lo;
            for &v in &vals[1..] {
                let c = coords[v as usize][d];
                if c < lo { lo = c; }
                if c > hi { hi = c; }
            }
            l1 += (hi - lo) as usize;
        }
        probs_by_l1[l1]
    };
    let validate = |enc: &[i64], pt: &[i64]| -> (bool, f64) {
        let err = (l1_prob(enc) - l1_prob(pt)).abs();
        (err <= 1e-6, err)
    };

    let t1 = Instant::now();
    let mut translator = Translator::new(largest_enc_val, universe.clone(), &2, true);
    translator.set_lazy_pairs(true);
    translator.process_t1(&universe, &validate);
    println!("process_t1: {:.3}s", t1.elapsed().as_secs_f64());

    let t2 = Instant::now();
    translator.process_t2_direct_flat(
        &low_pair,
        &high_pair,
        &coords,
        &probs_by_l1,
        1e-6,
        &validate,
    );
    let solve_secs = t2.elapsed().as_secs_f64();
    let sols = translator.last_solutions.as_ref().expect("last_solutions missing");
    let num_dbs = sols.len();
    let enc_of_var: Vec<i64> = {
        let mut v = vec![0i64; universe.len()];
        for &(idx, enc) in translator.var_index_map.values() {
            v[idx as usize] = enc;
        }
        v
    };
    let true_db_in_output = sols.iter().any(|s| s == &enc_of_var);
    let vm_hwm = std::fs::read_to_string("/proc/self/status")
        .ok()
        .and_then(|s| s.lines().find(|l| l.starts_with("VmHWM:")).map(str::to_string))
        .unwrap_or_default();
    println!(
        "process_t2_direct_flat: {solve_secs:.2}s, total={:.2}s, num_dbs={num_dbs}, true_db_in_output={true_db_in_output}, {vm_hwm}",
        t0.elapsed().as_secs_f64()
    );
    assert_eq!(num_dbs, 441_840, "expected exact 441,840 DBs, got {num_dbs}");
    assert!(true_db_in_output, "true DB missing from output");
}
