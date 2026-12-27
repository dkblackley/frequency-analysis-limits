use crate::dataloader::Searchable;
use crate::LAMA::query::QueryDistribution;
use crate::DomPair;
use indicatif::{ProgressBar, ProgressStyle};
use itertools::Itertools;
use log::info;
use rand::distributions::Distribution;
use rayon::prelude::*;
use std::sync::atomic::{AtomicU64, Ordering as AtomicOrdering};

/// Selector: Choosing Record-Retrieval Events.
/// This component determines which record-retrieval set expressions are used.
/// Specifically, it generates the frequencies of dominating pairs, as it corresponds to some dist.
pub struct Selector<'a> {
    encrypted_db: &'a Box<dyn Searchable + Sync>,
    pub query_distribution: Box<QueryDistribution>,
}

impl<'a> Selector<'a> {
    pub fn new(dist: &str, loaded_db: &'a Box<dyn Searchable + Sync>) -> Box<Self> {
        Self::new_with_noise(dist, loaded_db, 0.0)
    }

    /// The selector samples queries from `dist` perturbed by `noise` (total variation distance),
    /// i.e. the true query distribution the attacker only knows approximately.
    pub fn new_with_noise(
        dist: &str,
        loaded_db: &'a Box<dyn Searchable + Sync>,
        noise: f64,
    ) -> Box<Self> {
        let query_distribution = QueryDistribution::new_with_noise(
            Self::get_dom_pairs(loaded_db),
            loaded_db,
            dist.parse().unwrap(),
            noise,
        );

        Box::new(Selector {
            encrypted_db: loaded_db,
            query_distribution,
        })
    }

    pub fn get_dom_pairs(encrypted_db: &Box<dyn Searchable + Sync>) -> Vec<DomPair> {
        info!("Finding all possible responses...");
        let (lowest_rec, largest_rec) = encrypted_db.get_dom_pair();

        let space_size: f64 = lowest_rec
            .iter()
            .zip(largest_rec.iter())
            .map(|(&low, &high)| (high - low + 1) as f64)
            .product();

        let total_pairs = space_size.powi(2);
        let total_dom_pairs =
            (total_pairs / 2_f64.powi((encrypted_db.get_dims() - 1) as i32)) as u64;

        let domain_iter = lowest_rec
            .iter()
            .zip(largest_rec.iter())
            .map(|(&low, &high)| low..=high)
            .multi_cartesian_product();

        let pb = ProgressBar::new(total_dom_pairs / 2);
        pb.set_style(
            ProgressStyle::default_bar()
                .template("[{elapsed_precise}] [{bar:40}] {pos}/{len} ({eta})")
                .unwrap()
                .progress_chars("=> "),
        );

        let lower_points: Vec<_> = domain_iter.collect();
        let processed_count = AtomicU64::new(0);
        let largest_rec_ref = &largest_rec;
        let processed_count_ref = &processed_count;

        // Deterministic parallel generation: `Vec::into_par_iter().flat_map(...).collect()`
        // preserves exact lexicographic order of `(v, dv)` (matching REMIN's canonical query order),
        // unlike `.par_bridge()`, which scrambled `pairs` across threads and washed out
        // index-assigned Beta/Gaussian distributions toward Uniform.
        let pair_vec: Vec<DomPair> = lower_points
            .into_par_iter()
            .flat_map(|v| {
                let dom_iter = v
                    .iter()
                    .zip(largest_rec_ref.iter())
                    .map(|(&v_val, &max_val)| v_val..=max_val)
                    .multi_cartesian_product();
                let inner: Vec<DomPair> = dom_iter.map(|dv| (v.clone(), dv)).collect();
                let prev =
                    processed_count_ref.fetch_add(inner.len() as u64, AtomicOrdering::Relaxed);
                let next = prev + inner.len() as u64;
                if prev / 10_000 != next / 10_000 {
                    pb.set_position(next);
                }
                inner
            })
            .collect();

        pb.finish_with_message("Done computing dominant pair frequencies");
        pair_vec
    }

    pub fn sample_percent_responses(
        &self,
        target_query_percentage: f64,
        delta: f64,
    ) -> (Vec<DomPair>, f64) {
        let largest_dom = self.encrypted_db.get_dom_pair();

        // How many queries can we do? A query is a hyperrectangle. The total number of hyperrectangles
        // in a space is n*(n+1)/2 where n is the length of a dim, multiplied across each dim.
        let mut total = 1;
        for item in largest_dom.1 {
            total *= ((item + 1) * (item + 2)) / 2;
        }

        let num_queries_to_observe = ((total as f64) * target_query_percentage).ceil() as usize;

        info!("--- Sampling Parameters ---");
        info!(
            "Targeting {}% of queries ({} samples).",
            target_query_percentage * 100.0,
            num_queries_to_observe
        );

        let mut rng = rand::thread_rng();
        let mut observed_queries: Vec<DomPair> = Vec::with_capacity(num_queries_to_observe);

        info!("Sampling {} queries...", num_queries_to_observe);
        for _ in 0..num_queries_to_observe {
            let sampled_idx = self.query_distribution.sampler.sample(&mut rng);
            let sampled_pair = self.query_distribution.pairs[sampled_idx].clone();
            observed_queries.push(sampled_pair);
        }

        // Closed-form Corollary 2 VC-dimension bound.
        let vc_dim = Selector::simple_bound_corollary2_closed_form(num_queries_to_observe);
        let eps = Selector::calculate_epsilon_real_vc(vc_dim, num_queries_to_observe, delta);

        info!("VC Dimension: {}", vc_dim);
        info!("Epsilon Bound: {}", eps);
        info!("---------------------------");
        info!("Using {} for epsilon", eps);

        (observed_queries, eps)
    }

    /// Closed-form Corollary 2 bound: `floor(log2(m)) + 1`.
    pub fn simple_bound_corollary2_closed_form(num_responses: usize) -> f64 {
        (num_responses as f64).log2().floor() + 1.0
    }

    /// Calculates the guaranteed error bound (epsilon) for a given sample size.
    ///
    /// Ref: "Finding the True Frequent Itemsets" (Riondato & Vandin, 2014)
    pub fn calculate_epsilon_real_vc(vc: f64, num_samples: usize, delta: f64) -> f64 {
        let l = num_samples as f64;
        let c = 0.5;
        ((c / l) * (vc + (1.0 / delta).ln())).sqrt()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dataloader::tester::testDB;
    use crate::dataloader::{unflatten_nd, Searchable};
    use crate::LAMA::utility::{encloses, get_mbq};
    use log::error;
    use rand::Rng;
    use serde::Serialize;
    use std::collections::HashMap;
    use std::fs::File;
    use std::io::BufWriter;

    #[test]
    fn verify_vc_cumulative_probability_bounds() {
        let _ = env_logger::builder()
            .is_test(true)
            .filter_level(log::LevelFilter::Info)
            .try_init();

        let db: Box<dyn Searchable + Sync + 'static> = Box::new(testDB::new(2, 10, 100));
        let selector = Selector::new("beta", &db);

        let target_pct = 0.15;
        let total_queries = selector.query_distribution.pairs.len();
        let num_samples = ((total_queries as f64) * target_pct).ceil() as usize;

        let mut rng = rand::thread_rng();
        let mut sampled_queries = Vec::with_capacity(num_samples);
        for _ in 0..num_samples {
            let idx = selector.query_distribution.sampler.sample(&mut rng);
            sampled_queries.push(selector.query_distribution.pairs[idx].clone());
        }

        let vc = Selector::simple_bound_corollary2_closed_form(num_samples);
        let delta = 0.1;
        let epsilon = Selector::calculate_epsilon_real_vc(vc, num_samples, delta);

        let universe = db.get_universe();
        let test_tuples: Vec<_> = (0..100)
            .map(|_| {
                let pt_a = universe[rng.gen_range(0..universe.len())];
                let pt_b = universe[rng.gen_range(0..universe.len())];
                vec![pt_a, pt_b]
            })
            .collect();

        let (low_pair, high_pair) = db.get_dom_pair();
        let mut violations = 0;
        let mut max_observed_error = 0.0;

        for tuple in test_tuples {
            let pt_a = unflatten_nd(tuple[0], &high_pair, &low_pair);
            let pt_b = unflatten_nd(tuple[1], &high_pair, &low_pair);
            let target_mbq = get_mbq(&[pt_a, pt_b]);

            let p_true = selector
                .query_distribution
                .cumulative_prob_lookup(&target_mbq);
            let enclose_count = sampled_queries
                .iter()
                .filter(|obs_mbq| encloses(obs_mbq, &target_mbq))
                .count();
            let p_emp = (enclose_count as f64) / (num_samples as f64);

            let error = (p_emp - p_true).abs();
            if error > max_observed_error {
                max_observed_error = error;
            }
            if error > epsilon {
                violations += 1;
                error!(
                    "VIOLATION! Tuple: {:?} | p_true: {:.4} | p_emp: {:.4} | error: {:.4} > eps: {:.4}",
                    tuple, p_true, p_emp, error, epsilon
                );
            }
        }

        info!(
            "Maximum observed error: {:.4} (Allowed: {:.4}), violations: {}",
            max_observed_error, epsilon, violations
        );
        assert_eq!(
            violations, 0,
            "The empirical probability deviated beyond the guaranteed VC bound!"
        );
    }

    #[derive(Serialize)]
    struct DistResults {
        true_max_err: Vec<f64>,
        true_avg_err: Vec<f64>,
        vc_bound: Vec<f64>,
    }

    /// Manual data-generation helper for `plotting/do_vc_plot.py`; ignored during normal
    /// `cargo test` so it does not overwrite `vc_bounds_results.json`.
    #[test]
    #[ignore]
    fn generate_vc_plot_data() {
        let _ = env_logger::builder()
            .is_test(true)
            .filter_level(log::LevelFilter::Info)
            .try_init();

        let db: Box<dyn Searchable + Sync + 'static> = Box::new(testDB::new(2, 10, 100));
        let delta = 0.05;
        let max_samples = 100;
        let mut rng = rand::thread_rng();

        let mut all_results: HashMap<String, DistResults> = HashMap::new();
        for dist_name in ["uniform", "gaussian", "beta"] {
            let selector = Selector::new(dist_name, &db);
            let all_possible_queries = &selector.query_distribution.pairs;
            let total_queries_in_space = all_possible_queries.len() as f64;
            let vc = Selector::simple_bound_corollary2_closed_form(all_possible_queries.len());

            let mut current_dist_results = DistResults {
                true_max_err: Vec::with_capacity(max_samples),
                true_avg_err: Vec::with_capacity(max_samples),
                vc_bound: Vec::with_capacity(max_samples),
            };
            let mut sampled_queries = Vec::with_capacity(max_samples);

            for num_samples in 1..=max_samples {
                let idx = selector.query_distribution.sampler.sample(&mut rng);
                sampled_queries.push(selector.query_distribution.pairs[idx].clone());
                let epsilon = Selector::calculate_epsilon_real_vc(vc, num_samples, delta);

                let mut max_observed_error = 0.0;
                let mut total_observed_error = 0.0;
                for target_mbq in all_possible_queries {
                    let p_true = selector
                        .query_distribution
                        .cumulative_prob_lookup(target_mbq);
                    let enclose_count = sampled_queries
                        .iter()
                        .filter(|obs_mbq| encloses(obs_mbq, target_mbq))
                        .count();
                    let p_emp = (enclose_count as f64) / (num_samples as f64);
                    let error = (p_emp - p_true).abs();
                    if error > max_observed_error {
                        max_observed_error = error;
                    }
                    total_observed_error += error;
                }

                current_dist_results.true_max_err.push(max_observed_error);
                current_dist_results
                    .true_avg_err
                    .push(total_observed_error / total_queries_in_space);
                current_dist_results.vc_bound.push(epsilon);
            }

            all_results.insert(dist_name.to_string(), current_dist_results);
        }

        let file = File::create("vc_bounds_results.json").expect("Unable to create results file");
        let writer = BufWriter::new(file);
        serde_json::to_writer_pretty(writer, &all_results).expect("Failed to write JSON output");
        info!("Successfully wrote records to vc_bounds_results.json");
    }

    #[test]
    fn get_dom_pairs_is_deterministic_lexicographic() {
        let db: Box<dyn Searchable + Sync> = Box::new(testDB::new(2, 10, 35));
        let p1 = Selector::get_dom_pairs(&db);
        let p2 = Selector::get_dom_pairs(&db);
        assert_eq!(p1.len(), 55 * 55);
        assert_eq!(p1, p2, "get_dom_pairs must be deterministic across runs");
        assert!(
            p1.windows(2).all(|w| w[0] < w[1]),
            "get_dom_pairs must be in strictly increasing canonical lexicographic order"
        );
    }
}
