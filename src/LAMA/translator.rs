use crate::LAMA::mini_solver::{CpModel, IntVar, TableConstraint};
use indicatif::{ProgressBar, ProgressStyle};
use itertools::Itertools;
use log::{debug, error, info, trace, warn};
use nalgebra::max;
use rand::rngs::StdRng;
use rand::seq::SliceRandom;
use rand::SeedableRng;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use sha2::digest::typenum::Pow;
use std::collections::{HashMap, HashSet};
use std::sync::atomic::AtomicUsize;
use std::sync::Mutex;

#[derive(Default, Deserialize, Serialize, Debug, Clone)]
pub struct TranslatorMeta {
    pub constraints_per_t: HashMap<usize, usize>,
    pub recons_per_t: HashMap<usize, usize>,
}

/// Translator: One Formula from All Matching Pairs.
pub struct Translator {
    upper: i64,
    pub enc_id_to_intvar: HashMap<i64, IntVar>,
    pub var_index_map: HashMap<IntVar, (i32, i64)>,
    proto_model: CpModel, // Replaced CpModelProto
    pub t_assignment_archive: HashMap<usize, HashMap<Vec<i64>, Vec<Vec<i64>>>>,
    trunc_amount: Vec<i64>,
    pub metadata: TranslatorMeta,
    found_map: HashMap<i64, (bool, f64)>,
    // Do we have perfect knowledge? if so we don't need to truncate/try to match anythign
    perfect: bool,
    // Store the exact, full databases that we reconstructed in the previous round.
    pub last_solutions: Option<Vec<Vec<i64>>>,
    // Perfect setting, t = 2: pair constraints as bits + a Pumpkin propagator instead of tables
    // (lazy_pairs.rs; same solutions, far less memory). Off by default; --lazy-pairs turns it on.
    lazy_pairs: bool,
    // Largest tuple size this run goes to (--t). With --lazy-pairs and max_t == 2 the pair round is the
    // last one, so its enumerated databases ARE the answer (see process_pairs_lazy / final_databases).
    max_t: usize,
    // True once the lazy pair round was the final round and kept its databases in last_solutions
    // without rebuilding the tables; lama_attack then skips the final Solver (final_databases).
    final_from_lazy: bool,
}

impl Translator {
    pub fn new(largest_val: i64, mut encrypted_records: Vec<i64>, max_t: &usize, perfect: bool) -> Self {
        info!("Starting");
        let mut rng = StdRng::seed_from_u64(42);
        encrypted_records.shuffle(&mut rng);
        let mut limit: Option<usize> = None;
        if !perfect {
            limit = Some(1000);
        }

        let mut cp_model = CpModel::new(limit);
        let (var_index_map, enc_id_to_intvar) =
            Self::set_all_vars(&mut cp_model, largest_val, encrypted_records);
        let trunc_amount = Self::get_trunc_amount(&largest_val, &max_t);

        let mut debug = HashMap::new();

        for (k, v) in &var_index_map {
            debug.insert(v.1, (false, 0.0));
        }

        Self {
            proto_model: cp_model,
            upper: largest_val,
            enc_id_to_intvar,
            var_index_map,
            t_assignment_archive: HashMap::new(),
            trunc_amount,
            metadata: TranslatorMeta::default(),
            found_map: debug,
            perfect,
            last_solutions: None,
            lazy_pairs: false,
            max_t: *max_t,
            final_from_lazy: false,
        }
    }

    /// Perfect setting, t = 2: true = lazy pair bits + propagator, false = materialised tables.
    pub fn set_lazy_pairs(&mut self, on: bool) {
        self.lazy_pairs = on;
    }

    /// Perfect setting: optional cap on total enumerated databases (`None` = unlimited).
    pub fn set_max_solutions(&mut self, cap: Option<usize>) {
        self.proto_model.max_solutions = cap;
    }

    /// Total candidate-pair bits `PairBits` would allocate at t = 2 (`sum_{i < j} |C_i| * |C_j|`).
    pub fn estimated_pair_bits(&self) -> u128 {
        let Some(t1) = self.t_assignment_archive.get(&1) else {
            return 0;
        };
        let lens: Vec<u128> = t1.values().map(|v| v.len() as u128).collect();
        let sum: u128 = lens.iter().sum();
        let sum_sq: u128 = lens.iter().map(|&x| x * x).sum();
        (sum * sum - sum_sq) / 2
    }

    fn get_trunc_amount(largest_val: &i64, max_t: &usize) -> Vec<i64> {
        let mut trunc_amount = Vec::new();

        let mut amount = largest_val.clone();
        trunc_amount.push(100);
        for i in 2..(max_t + 1) {
            // This may be too low for small databases
            // let safety_cap = (largest_val.clone() * 25) * (i as i64);
            let safety_cap = 85;
            // amount = largest_val.pow(i as u32);
            trunc_amount.push(safety_cap);
        }
        trunc_amount

        //return vec![300, 4000, 8000];
    }

    /// Perfect setting with --lazy-pairs and --t 2: the databases the lazy pair round enumerated, as
    /// record (true encrypted id) -> its value in every database, the same shape Solver::solve returns.
    /// None if the final Solver still has to run (table path, or t > 2).
    ///
    /// Why skipping the final solve gives the same databases: the lazy round enumerates every
    /// all-different assignment satisfying the t = 1 tables and every pair constraint. The final model
    /// would be the t = 1 tables + all-different + per pair the PROJECTION of those solutions (a subset of
    /// the pair's valid rows), so each of its solutions is already in the list and each listed database
    /// satisfies it. Only the order can differ (test: perfect_lazy_pairs_match_tables). Rebuilding those
    /// tables and posting them to Pumpkin in every partition is what ran out of memory at 128 GB.
    pub fn final_databases(&self) -> Option<HashMap<i64, Vec<i64>>> {
        if !self.final_from_lazy {
            return None;
        }
        let sols = self.last_solutions.as_ref()?;
        Some(
            self.var_index_map
                .values()
                .map(|&(idx, enc)| (enc, sols.iter().map(|s| s[idx as usize]).collect()))
                .collect(),
        )
    }

    /// Same as `final_databases`, but consumes `last_solutions` immediately after transposing so
    /// large solution sets (e.g. 441,840 `nh` DBs) do not stay resident twice in memory.
    pub fn take_final_databases(&mut self) -> Option<HashMap<i64, Vec<i64>>> {
        if !self.final_from_lazy {
            return None;
        }
        let sols = self.last_solutions.take()?;
        Some(
            self.var_index_map
                .values()
                .map(|&(idx, enc)| (enc, sols.iter().map(|s| s[idx as usize]).collect()))
                .collect(),
        )
    }

    pub fn get_var_index_map(&self) -> HashMap<IntVar, (i32, i64)> {
        return self.var_index_map.clone();
    }

    pub fn get_enc_id_to_intvar(&self) -> HashMap<i64, IntVar> {
        return self.enc_id_to_intvar.clone();
    }

    /// The model as it stands (after process_t1: one singleton table per record).
    pub fn proto_model_ref(&self) -> &CpModel {
        &self.proto_model
    }

    /// Release t = 1 table storage once `PairLns` has copied the candidate domains (reclaims ~30 GB on 6D).
    pub fn clear_tables(&mut self) {
        self.proto_model.table_constraints = Vec::new();
        self.t_assignment_archive.clear();
        self.t_assignment_archive.shrink_to_fit();
    }

    pub fn get_proto_model(self) -> CpModel {
        return self.proto_model;
    }

    pub fn set_proto_model(&mut self, new_model: CpModel) {
        self.proto_model = new_model;
    }

    fn set_all_vars(
        cp_model: &mut CpModel,
        _upper: i64,
        encrypted_records: Vec<i64>,
    ) -> (HashMap<IntVar, (i32, i64)>, HashMap<i64, IntVar>) {
        let mut count = 0;
        let mut var_index_map = HashMap::new();
        let mut enc_id_to_intvar = HashMap::new();

        let pb = ProgressBar::new(encrypted_records.len() as u64);
        pb.set_style(
            ProgressStyle::default_bar()
                .template("[{elapsed_precise}] {bar:40.cyan/blue} {percent}% {msg} (ETA: {eta_precise})")
                .unwrap()
                .progress_chars("#>-"),
        );

        for encrypted_id in encrypted_records {
            let var = IntVar(count as usize);

            enc_id_to_intvar.insert(encrypted_id, var);
            var_index_map.insert(var, (count, encrypted_id));
            count += 1;
            pb.inc(1);
        }

        pb.finish();

        // Signal to the wrapper that all variables must be distinct
        cp_model.num_vars = count as usize;
        cp_model.all_different = true;

        return (var_index_map, enc_id_to_intvar);
    }

    fn reset_debug(&mut self) {
        for (k, _) in self.found_map.clone() {
            self.found_map.insert(k, (false, 0.0));
        }
    }

    fn add_allowed_assignments(
        model: &mut CpModel,
        vars: &Vec<IntVar>,
        allowed_plaintexts: Vec<Vec<i64>>,
        costs: Vec<i64>, // Pass the costs in here
        var_index_map: &HashMap<IntVar, (i32, i64)>,
    ) {
        let mut var_indices = Vec::new();
        for var in vars {
            let var_index = var_index_map.get(var).expect("Unknown variable");
            var_indices.push(var_index.0 as usize);
        }

        model.table_constraints.push(TableConstraint {
            vars: var_indices,
            values: allowed_plaintexts,
            costs: costs,
        });
    }

    pub fn process_t1<V>(&mut self, encrypted_records: &[i64], validate_candidate: V)
    where
        V: Fn(&[i64], &[i64]) -> (bool, f64),
    {
        let mut constraint_count = 0;
        let mut t1_cache = HashMap::new();

        let pb = ProgressBar::new(encrypted_records.len() as u64);
        pb.set_style(
            ProgressStyle::default_bar()
                .template("{spinner:.green} [{elapsed_precise}] [{wide_bar:.cyan/blue}] {pos}/{len} ({eta})")
                .unwrap()
                .progress_chars("#>-"),
        );

        info!(
            "Starting t=1, processing {} records",
            encrypted_records.len()
        );

        for &enc_id in encrypted_records {
            pb.inc(1);
            let enc_tuple = vec![enc_id];
            let mut valid_plaintexts = Vec::new();

            for pt in 0..=self.upper {
                let pt_tuple = vec![pt];
                let (valid, prob) = validate_candidate(&enc_tuple, &pt_tuple);
                if valid {
                    if pt_tuple == enc_tuple {
                        self.found_map.insert(enc_id, (true, prob));
                    }
                    valid_plaintexts.push((pt_tuple, prob));
                }
            }

            if !valid_plaintexts.is_empty() {
                // Don't truncate t=1!

                valid_plaintexts.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap());
                // valid_plaintexts.truncate(self.trunc_amount[0] as usize);

                let just_plaintexts: Vec<Vec<i64>> =
                    valid_plaintexts.iter().map(|(pt, _)| pt.clone()).collect();
                constraint_count += valid_plaintexts.len();

                for enc in &enc_tuple {
                    let true_assignment_survived =
                        just_plaintexts.iter().any(|plaint| plaint.contains(&enc));

                    if !true_assignment_survived && self.found_map.get(&enc).unwrap().0 {
                        error!(
                "ERROR, the TRUE ASSIGNMENT GOT TRUNCATED IN T=1! It's value was {} and error was: {}",
                enc,
                self.found_map.get(&enc).unwrap().1
                );
                    }
                }

                let var = *self.enc_id_to_intvar.get(&enc_id).unwrap();

                let costs: Vec<i64> = valid_plaintexts
                    .iter()
                    .map(|(_, prob)| (prob.powf(2.0) * CpModel::COST_SCALE).round() as i64)
                    .collect();

                valid_plaintexts.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap());
                // let costs: Vec<i64> = (0..valid_plaintexts.len() as i64).collect();

                Self::add_allowed_assignments(
                    &mut self.proto_model,
                    &vec![var],
                    just_plaintexts.clone(),
                    costs,
                    &self.var_index_map,
                );

                t1_cache.insert(enc_tuple, just_plaintexts);
            } else {
                warn!(
                    "Encrypted record {} has no valid plaintext assignments!",
                    enc_id
                );
            }
        }

        pb.finish_with_message("Finished finding tuples for t=1");
        self.t_assignment_archive.insert(1, t1_cache);
        debug!("Done with t1");
        info!("Added {} assignments in round t=1", constraint_count);
        self.metadata.constraints_per_t.insert(1, constraint_count);
        self.metadata.recons_per_t.insert(1, constraint_count);

        self.do_debug();
        self.reset_debug();
    }

    fn genereate_direct_mapping(
        t_assignments: &HashMap<Vec<i64>, Vec<Vec<i64>>>,
    ) -> HashMap<i64, HashSet<i64>> {
        let mut direct_map: HashMap<i64, HashSet<i64>> = HashMap::new();

        for (encrypted_tuple, valid_assignments) in t_assignments {
            for (idx, &encrypted_val) in encrypted_tuple.iter().enumerate() {
                for assignment in valid_assignments {
                    direct_map
                        .entry(encrypted_val)
                        .or_default()
                        .insert(assignment[idx]);
                }
            }
        }
        direct_map
    }

    fn do_debug(&self) {
        debug!("About to debug translator");
        for (k, v) in &self.found_map {
            if !v.0 {
                error!("ERROR!! {:?} was NOT FOUND! If it has been tuncated then other debug will not complain!!", k);
            }
        }
    }

    /// Pure brute-force n-choose-t evaluation.
    /// Does not use previous round caches. Tests every possible plaintext combination.
    pub fn process_t_brute_force<V>(
        t: usize,
        largest_val: i64,
        encrypted_records: &[i64],
        mut cp_model: CpModel,
        validate_candidate: V,
        perfect: bool,
    ) -> (CpModel, HashMap<IntVar, (i32, i64)>)
    where
        V: Fn(&[i64], &[i64]) -> (bool, f64) + Sync + Send,
    {
        let trunc_amount = Self::get_trunc_amount(&largest_val, &t);

        info!("Processing t={} directly", t);

        let (var_index_map, enc_id_to_intvar) =
            Self::set_all_vars(&mut cp_model, largest_val, Vec::from(encrypted_records));

        // 2. Generate ALL n choose t combinations of the encrypted records
        let enc_combinations: Vec<Vec<i64>> = encrypted_records
            .iter()
            .copied()
            .combinations_with_replacement(t)
            .collect();

        let pb = ProgressBar::new(enc_combinations.len() as u64);
        pb.set_style(
            ProgressStyle::default_bar()
                .template("{spinner:.green} [{elapsed_precise}] [{wide_bar:.cyan/blue}] {pos}/{len} ({eta})")
                .unwrap()
                .progress_chars("#>-"),
        );

        // 3. Brute-force evaluate all possible plaintexts for every tuple
        // (Using par_iter because this search space is huge)
        let t_table_constraints: Vec<(Vec<i64>, Vec<(Vec<i64>, f64)>)> = enc_combinations
            .into_par_iter()
            .filter_map(|enc_tuple| {
                let mut valid_plaintexts = Vec::new();

                // Create a cartesian product of 0..=upper for 't' dimensions
                let domains: Vec<_> = (0..t).map(|_| 0..=largest_val).collect();

                for pt_tuple in domains.into_iter().multi_cartesian_product() {
                    let (valid, prob) = validate_candidate(&enc_tuple, &pt_tuple);
                    if valid {
                        valid_plaintexts.push((pt_tuple, prob));
                    }
                }

                pb.inc(1);

                // If the closure found valid matches, keep them
                if valid_plaintexts.is_empty() {
                    None
                } else {
                    Some((enc_tuple, valid_plaintexts))
                }
            })
            .collect();

        // 4. Append all surviving valid permutations into the model state
        for (enc_t_tuple, mut valid_plaintexts) in t_table_constraints {
            let main_vars: Vec<_> = enc_t_tuple
                .iter()
                .map(|rec| *enc_id_to_intvar.get(rec).unwrap())
                .collect();

            let trunk_percent = *trunc_amount.get(t).unwrap_or(&10) as f64;

            // 2. Calculate the number of items that percentage represents based on the current length.
            let keep_count =
                ((valid_plaintexts.len() as f64) * (trunk_percent / 100.0)).round() as usize;

            // 3. Sort and truncate using the calculated count.
            if !perfect {
                valid_plaintexts.par_sort_unstable_by(|a, b| a.1.partial_cmp(&b.1).unwrap());
                valid_plaintexts.truncate(keep_count);
            }


            let just_plaintexts: Vec<Vec<i64>> =
                valid_plaintexts.iter().map(|(pt, _)| pt.clone()).collect();

            let costs: Vec<i64> = valid_plaintexts
                .iter()
                .map(|(_, prob)| (prob.powf(2.0) * CpModel::COST_SCALE).round() as i64)
                .collect();

            valid_plaintexts.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap());
            // let costs: Vec<i64> = (0..valid_plaintexts.len() as i64).collect();

            Self::add_allowed_assignments(
                &mut cp_model,
                &main_vars,
                just_plaintexts,
                costs,
                &var_index_map,
            );
        }

        pb.finish_with_message(format!("Finished finding tuples for t={}", t));

        debug!("Done with pure brute-force for t={}", t);

        (cp_model, var_index_map)
    }

    fn process_cpsat_global<V>(
        &mut self,
        t_minus_1_assignments: &HashMap<Vec<i64>, Vec<Vec<i64>>>,
        single_assignments: &HashMap<i64, HashSet<i64>>,
        validate_candidate: &V,
    ) -> Option<HashMap<Vec<i64>, Vec<Vec<i64>>>>
    where
        V: Fn(&[i64], &[i64]) -> (bool, f64) + Sync + Send,
    {
        let mut constrain_count = AtomicUsize::new(0);
        let mut mini_constrain_count = AtomicUsize::new(0);

        // ------------------------------------------------------------------------
        // PHASE 1: Parallel Dynamic Candidate Generation
        // ------------------------------------------------------------------------
        let pb = ProgressBar::new(t_minus_1_assignments.len() as u64);
        pb.set_style(
            ProgressStyle::default_bar()
                .template("[{elapsed_precise}] {bar:40.cyan/blue} {pos:>7}/{len:7} {eta}")
                .unwrap()
                .progress_chars("##-"),
        );
        let mut t = 0;
        if let Some(random_key) = t_minus_1_assignments.keys().next() {
            t = random_key.len();
        }

        // Perfect setting, t = 2: same constraints, but as bits + a propagator (lazy_pairs.rs)
        if self.perfect && self.lazy_pairs && t == 1 && self.last_solutions.is_none() {
            return self.process_pairs_lazy(t_minus_1_assignments, validate_candidate);
        }

        let temp_found = Mutex::new(Vec::new());

        let mut table_constraints: Vec<(Vec<i64>, Vec<(Vec<i64>, f64)>)> = t_minus_1_assignments
            .clone()
            .par_iter()
            .flat_map(|(t_minus_1_tuple, sub_assigns)| {
                let mut local_constraints = Vec::new();
                pb.inc(1);

                for (&single_var, single_assigns) in single_assignments.iter() {
                    if let Some(&last_val) = t_minus_1_tuple.last() {
                        if single_var <= last_val {
                            continue;
                        }
                    }

                    let mut t_tuple = Vec::with_capacity(t_minus_1_tuple.len() + 1);
                    t_tuple.extend_from_slice(t_minus_1_tuple);
                    t_tuple.push(single_var);

                    let mut pre_validated_assignments = Vec::new();

                    for sub_assign in sub_assigns {
                        for single_assign in single_assigns {
                            // FIX 2: Do not generate illegal plaintext duplicates!
                            // If we don't filter them, they steal slots during truncate.
                            if sub_assign.contains(single_assign) {
                                continue;
                            }

                            let mut candidate = Vec::with_capacity(sub_assign.len() + 1);
                            candidate.extend_from_slice(sub_assign);
                            candidate.push(*single_assign);
                            let (valid, prob) = validate_candidate(&t_tuple, &candidate);

                            if valid {
                                let mut all_vali = true;
                                for enc in &t_tuple {
                                    if !candidate.contains(&enc) {
                                        all_vali = false;
                                        break;
                                    }
                                }

                                if all_vali {
                                    for enc in &t_tuple {
                                        temp_found.lock().unwrap().push((*enc, (true, prob)));
                                    }
                                }

                                mini_constrain_count.fetch_add(
                                    candidate.len(),
                                    std::sync::atomic::Ordering::Relaxed,
                                );
                                pre_validated_assignments.push((candidate, prob));
                            }
                        }
                    }

                    if !pre_validated_assignments.is_empty() {
                        local_constraints.push((t_tuple, pre_validated_assignments));
                    }
                }

                local_constraints
            })
            .collect();

        for (key, val) in temp_found.into_inner().unwrap() {
            self.found_map.insert(key, val);
        }

        // Before dumping every t-tuple that matched into the solver, we can first ask this:
        // Our previous round gave us possible full DB-reconstructions. Of every possible t-tuple
        // over every possible DB, did this assignment ever once even appear? If not, remove it
        // from the table, we know it isn't even in the previous solutions.
        if let (Some(prev), true) = (&self.last_solutions, self.perfect) {
            table_constraints
                .par_iter_mut()
                .for_each(|(enc_t_tuple, valid_plaintexts)| {
                    let solver_indices: Vec<usize> = enc_t_tuple
                        .iter()
                        .map(|rec| self.var_index_map[&self.enc_id_to_intvar[rec]].0 as usize)
                        .collect();

                    // Every assignment this t-tuple had across all the previous solutions
                    let seen: HashSet<Vec<i64>> = prev
                        .iter()
                        .map(|sol| solver_indices.iter().map(|&idx| sol[idx]).collect())
                        .collect();

                    valid_plaintexts.retain(|(pt, _)| seen.contains(pt));
                });
        }

        if table_constraints.is_empty() {
            return None;
        }

        // ------------------------------------------------------------------------
        // PHASE 2: Single Global CP-SAT Model
        // ------------------------------------------------------------------------
        debug!("Mini model clone");
        let mut mini_model = self.proto_model.clone();
        info!(
            "Setting up mini-model, {} constraints were added",
            mini_constrain_count.load(std::sync::atomic::Ordering::Relaxed)
        );

        for (enc_t_tuple, mut valid_plaintexts) in table_constraints.clone() {
            let main_vars: Vec<_> = enc_t_tuple
                .iter()
                .map(|rec| *self.enc_id_to_intvar.get(rec).unwrap())
                .collect();

            // if !self.perfect {
            //     let trunk_percent = *self.trunc_amount.get(t).unwrap_or(&10) as f64;
            //
            //     // 2. Calculate the number of items that percentage represents based on the current length.
            //     let keep_count =
            //         ((valid_plaintexts.len() as f64) * (trunk_percent / 100.0)).round() as usize;
            //
            //     // 3. Sort and truncate using the calculated count.
            //     valid_plaintexts.par_sort_unstable_by(|a, b| a.1.partial_cmp(&b.1).unwrap());
            //     valid_plaintexts.truncate(keep_count);
            // }


            let just_plaintexts: Vec<Vec<i64>> =
                valid_plaintexts.iter().map(|(pt, _)| pt.clone()).collect();

            for enc in enc_t_tuple {
                let true_assignment_survived =
                    just_plaintexts.iter().any(|plaint| plaint.contains(&enc));

                let found_val = self.found_map.get(&enc).unwrap();

                if !true_assignment_survived && found_val.0 {
                    error!(
                "ERROR, the TRUE ASSIGNMENT GOT TRUNCATED IN T={}! It's value was {} and error was: {}",
                        t+1,
                enc,
                found_val.1
                );
                }
            }

            constrain_count.fetch_add(just_plaintexts.len(), std::sync::atomic::Ordering::Relaxed);

            let costs: Vec<i64> = valid_plaintexts
                .iter()
                .map(|(_, prob)| (prob.powf(2.0) * CpModel::COST_SCALE).round() as i64)
                .collect();

            valid_plaintexts.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap());
            // let costs: Vec<i64> = (0..valid_plaintexts.len() as i64).collect();

            Self::add_allowed_assignments(
                &mut mini_model,
                &main_vars,
                just_plaintexts,
                costs,
                &self.var_index_map,
            );
        }

        debug!("Running mini-solver");

        // Check that there actually is a solution in here
        mini_model.validate(&self.var_index_map);

        let response = mini_model.solve(self.upper, false);

        if response.is_none() {
            warn!("Solver returned error or Infeasible");
            return None;
        }

        let all_global_solutions = response.unwrap();
        drop(mini_model);
        let enc_tuples: Vec<Vec<i64>> = table_constraints.into_iter().map(|(k, _)| k).collect();
        self.finish_global_round(
            t,
            enc_tuples,
            all_global_solutions,
            constrain_count.load(std::sync::atomic::Ordering::Relaxed),
            validate_candidate,
        )
    }

    /// Everything after the global solve of a round (moved out of process_cpsat_global unchanged so
    /// the lazy pair path shares it): keep the solutions, rebuild every t-tuple's table from them,
    /// re-score, bookkeeping. `enc_tuples`: the t-tuples that had a (non-empty) table this round.
    fn finish_global_round<V>(
        &mut self,
        t: usize,
        enc_tuples: Vec<Vec<i64>>,
        all_global_solutions: Vec<Vec<i64>>,
        constrain_count: usize,
        validate_candidate: &V,
    ) -> Option<HashMap<Vec<i64>, Vec<Vec<i64>>>>
    where
        V: Fn(&[i64], &[i64]) -> (bool, f64) + Sync + Send,
    {
        // Don't store the last solutions for pruning in the non-perfect world. This can cause some
        // blow-ups for the non-perfect world though...
        if self.perfect {
            self.last_solutions = Some(all_global_solutions.clone());
        }


        debug!(
            "Finished mini-solve with {} possible reconstructions",
            all_global_solutions.len()
        );
        self.metadata
            .recons_per_t
            .insert(t + 1, all_global_solutions.len());

        // ------------------------------------------------------------------------
        // PHASE 4: Extract and Filter
        // ------------------------------------------------------------------------
        let mut updated_t_cache: HashMap<Vec<i64>, Vec<Vec<i64>>> =
            HashMap::with_capacity(enc_tuples.len());

        self.proto_model.table_constraints.clear();


        for enc_t_tuple in enc_tuples {
            let solver_indices: Vec<usize> = enc_t_tuple
                .iter()
                .map(|rec| {
                    let intvar = self.enc_id_to_intvar.get(rec).unwrap();
                    self.var_index_map.get(intvar).unwrap().0 as usize
                })
                .collect();

            let mut surviving_assignments: Vec<Vec<i64>> = all_global_solutions
                .iter()
                .map(|global_sol| solver_indices.iter().map(|&idx| global_sol[idx]).collect())
                .collect();

            // 1. Deduplicate FIRST so lengths match exactly
            surviving_assignments.sort_unstable();
            surviving_assignments.dedup();

            let main_vars: Vec<_> = enc_t_tuple
                .iter()
                .map(|rec| *self.enc_id_to_intvar.get(rec).unwrap())
                .collect();

            // 2. Re-evaluate probabilities for the survivors
            let mut costs: Vec<i64> = Vec::with_capacity(surviving_assignments.len());
            for survived in &surviving_assignments {
                let (is_valid, prob) = validate_candidate(&enc_t_tuple, survived);
                if !is_valid {
                    panic!("Solver broken! Returned invalid assignment.");
                }
                costs.push((prob.powf(2.0) * CpModel::COST_SCALE).round() as i64);
                // valid_plaintexts.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap());
                // let costs: Vec<i64> = (0..valid_plaintexts.len() as i64).collect();
            }

            // 3. Add to global model
            Self::add_allowed_assignments(
                &mut self.proto_model,
                &main_vars,
                surviving_assignments.clone(),
                costs,
                &self.var_index_map,
            );

            if !surviving_assignments.is_empty() {
                updated_t_cache.insert(enc_t_tuple, surviving_assignments);
            }
        }
        info!(
            "Added {} assignments in round t={}",
            constrain_count,
            t + 1
        );
        self.metadata.constraints_per_t.insert(t + 1, constrain_count);

        self.do_debug();
        self.reset_debug();

        Some(updated_t_cache)
    }

    /// t = 2 in the perfect setting without building the pair tables: the same validate_candidate
    /// answers as one bit per candidate pair, enforced by a Pumpkin propagator (lazy_pairs.rs).
    /// Same solutions as the table path (tests: perfect_lazy_pairs_match_tables).
    fn process_pairs_lazy<V>(
        &mut self,
        t1_assignments: &HashMap<Vec<i64>, Vec<Vec<i64>>>,
        validate_candidate: &V,
    ) -> Option<HashMap<Vec<i64>, Vec<Vec<i64>>>>
    where
        V: Fn(&[i64], &[i64]) -> (bool, f64) + Sync + Send,
    {
        let n = self.proto_model.num_vars;
        let mut enc_of_var = vec![0i64; n];
        for (idx, enc) in self.var_index_map.values() {
            enc_of_var[*idx as usize] = *enc;
        }
        // C_i: the t = 1 candidates (what process_cpsat_global iterates as sub_assigns / single_assigns)
        let mut cands = vec![Vec::new(); n];
        for (enc_tuple, assigns) in t1_assignments {
            let idx = self.var_index_map[&self.enc_id_to_intvar[&enc_tuple[0]]].0 as usize;
            let mut c: Vec<i64> = assigns.iter().map(|a| a[0]).collect();
            c.sort_unstable();
            c.dedup();
            cands[idx] = c;
        }
        let built = crate::LAMA::lazy_pairs::PairBits::build(enc_of_var, cands, validate_candidate);
        for (enc, err) in built.found {
            self.found_map.insert(enc, (true, err));
        }
        if built.enc_tuples.is_empty() {
            return None;
        }
        info!("Setting up mini-model, {} constraints were added", 2 * built.rows);

        let mut mini_model = self.proto_model.clone();
        mini_model.lazy_pairs = Some(std::sync::Arc::new(
            crate::LAMA::lazy_pairs::LazyPairOracle::Bits(built.bits),
        ));
        mini_model.validate(&self.var_index_map);
        let response = mini_model.solve(self.upper, false);
        if response.is_none() {
            warn!("Solver returned error or Infeasible");
            return None;
        }
        drop(mini_model);
        let solutions = response.unwrap();
        if self.max_t == 2 {
            // Last round: these are the final databases. Keep them, skip the table rebuild and (in
            // lama_attack) the final Solver; see final_databases for why the result is the same.
            debug!("Finished mini-solve with {} possible reconstructions", solutions.len());
            info!(
                "Lazy pair round is the last round (t = 2): {} databases are the output, skipping the table \
                 rebuild and the final solve",
                solutions.len()
            );
            self.metadata.recons_per_t.insert(2, solutions.len());
            self.metadata.constraints_per_t.insert(2, built.rows);
            info!("Added {} assignments in round t=2", built.rows);
            self.last_solutions = Some(solutions);
            self.final_from_lazy = true;
            self.do_debug();
            self.reset_debug();
            return Some(HashMap::new());
        }
        self.finish_global_round(1, built.enc_tuples, solutions, built.rows, validate_candidate)
    }

    /// Perfect setting, t = 2: on-the-fly `DirectPairOracle` without building `PairBits`.
    /// Used when `PairBits` would be huge (e.g. `flat` on 70x70 where every record has 4,900
    /// t = 1 candidates). Enforces the exact same constraint `|obs(i, j) - exp(mbq(a, b))| <= eps`.
    #[allow(clippy::too_many_arguments)]
    pub fn process_t2_direct_lazy<V>(
        &mut self,
        low: &[i64],
        high: &[i64],
        value_coords: &[Vec<i64>],
        obs_prob_map: &rustc_hash::FxHashMap<crate::DomPair, f64>,
        exp_prob_map: &rustc_hash::FxHashMap<crate::DomPair, f64>,
        active_eps: f64,
        validate_candidate: &V,
    ) where
        V: Fn(&[i64], &[i64]) -> (bool, f64) + Sync + Send,
    {
        let t1_assignments = self
            .t_assignment_archive
            .get(&1)
            .expect("Missing t=1 cache!")
            .clone();

        let n = self.proto_model.num_vars;
        let mut enc_of_var = vec![0i64; n];
        for (idx, enc) in self.var_index_map.values() {
            enc_of_var[*idx as usize] = *enc;
        }
        let mut cands = vec![Vec::new(); n];
        for (enc_tuple, assigns) in &t1_assignments {
            let idx = self.var_index_map[&self.enc_id_to_intvar[&enc_tuple[0]]].0 as usize;
            let mut c: Vec<i64> = assigns.iter().map(|a| a[0]).collect();
            c.sort_unstable();
            c.dedup();
            cands[idx] = c;
        }

        let (oracle, enc_tuples) = crate::LAMA::lazy_pairs::DirectPairOracle::build(
            &enc_of_var,
            &cands,
            low,
            high,
            value_coords,
            obs_prob_map,
            exp_prob_map,
            active_eps,
        );
        // Mark records whose true assignment is consistent with the direct oracle (debug bookkeeping).
        for i in 0..n {
            let ei = enc_of_var[i];
            if cands[i].binary_search(&ei).is_ok() {
                self.found_map.insert(ei, (true, 0.0));
            }
        }
        if enc_tuples.is_empty() {
            panic!("Direct lazy pair oracle found no constrained pairs!");
        }

        let mut mini_model = self.proto_model.clone();
        mini_model.lazy_pairs = Some(std::sync::Arc::new(
            crate::LAMA::lazy_pairs::LazyPairOracle::Direct(oracle),
        ));
        mini_model.validate(&self.var_index_map);
        let response = mini_model.solve(self.upper, false);
        drop(mini_model);
        let solutions = response.expect("Direct lazy pair solver returned Infeasible");

        if self.max_t == 2 {
            debug!("Finished direct lazy mini-solve with {} possible reconstructions", solutions.len());
            info!(
                "Direct lazy pair round is the last round (t = 2): {} databases are the output, \
                 skipping the table rebuild and the final solve",
                solutions.len()
            );
            self.metadata.recons_per_t.insert(2, solutions.len());
            self.metadata.constraints_per_t.insert(2, enc_tuples.len());
            self.last_solutions = Some(solutions);
            self.final_from_lazy = true;
            self.do_debug();
            self.reset_debug();
            self.t_assignment_archive.insert(2, HashMap::new());
            return;
        }

        let updated = self
            .finish_global_round(1, enc_tuples, solutions, 0, validate_candidate)
            .expect("Failed finishing direct lazy round");
        self.t_assignment_archive.insert(2, updated);
    }

    /// Perfect setting, t = 2, noiseless `flat`: on-the-fly `FlatDirectOracle` using L1
    /// semi-perimeter intervals (zero `DomPair` or bitset allocation).
    pub fn process_t2_direct_flat<V>(
        &mut self,
        low: &[i64],
        high: &[i64],
        value_coords: &[Vec<i64>],
        probs_by_l1: &[f64],
        active_eps: f64,
        validate_candidate: &V,
    ) where
        V: Fn(&[i64], &[i64]) -> (bool, f64) + Sync + Send,
    {
        let t1_assignments = self
            .t_assignment_archive
            .get(&1)
            .expect("Missing t=1 cache!")
            .clone();

        let n = self.proto_model.num_vars;
        let mut enc_of_var = vec![0i64; n];
        for (idx, enc) in self.var_index_map.values() {
            enc_of_var[*idx as usize] = *enc;
        }
        let mut cands = vec![Vec::new(); n];
        for (enc_tuple, assigns) in &t1_assignments {
            let idx = self.var_index_map[&self.enc_id_to_intvar[&enc_tuple[0]]].0 as usize;
            let mut c: Vec<i64> = assigns.iter().map(|a| a[0]).collect();
            c.sort_unstable();
            c.dedup();
            cands[idx] = c;
        }

        let (oracle, enc_tuples) = crate::LAMA::lazy_pairs::FlatDirectOracle::build(
            &enc_of_var,
            &cands,
            low,
            high,
            value_coords,
            probs_by_l1,
            active_eps,
        );
        for i in 0..n {
            let ei = enc_of_var[i];
            if cands[i].binary_search(&ei).is_ok() {
                self.found_map.insert(ei, (true, 0.0));
            }
        }
        if enc_tuples.is_empty() {
            panic!("Flat direct lazy pair oracle found no constrained pairs!");
        }

        let mut mini_model = self.proto_model.clone();
        mini_model.lazy_pairs = Some(std::sync::Arc::new(
            crate::LAMA::lazy_pairs::LazyPairOracle::Flat(oracle),
        ));
        mini_model.validate(&self.var_index_map);
        let response = mini_model.solve(self.upper, false);
        drop(mini_model);
        let solutions = response.expect("Flat direct lazy pair solver returned Infeasible");

        if self.max_t == 2 {
            debug!(
                "Finished flat direct lazy mini-solve with {} possible reconstructions",
                solutions.len()
            );
            info!(
                "Flat direct lazy pair round is the last round (t = 2): {} databases are the output, \
                 skipping the table rebuild and the final solve",
                solutions.len()
            );
            self.metadata.recons_per_t.insert(2, solutions.len());
            self.metadata.constraints_per_t.insert(2, enc_tuples.len());
            self.last_solutions = Some(solutions);
            self.final_from_lazy = true;
            self.do_debug();
            self.reset_debug();
            self.t_assignment_archive.insert(2, HashMap::new());
            return;
        }

        let updated = self
            .finish_global_round(1, enc_tuples, solutions, 0, validate_candidate)
            .expect("Failed finishing flat direct lazy round");
        self.t_assignment_archive.insert(2, updated);
    }

    pub fn process_t_greater_than_1<V>(
        &mut self,
        t: usize,
        _encrypted_records: &[i64],
        validate_candidate: V,
    ) where
        V: Fn(&[i64], &[i64]) -> (bool, f64) + Sync + Send,
    {
        let prev_t_cache = &self
            .t_assignment_archive
            .get(&(t - 1))
            .expect("Missing previous round cache!")
            .clone();

        let direct_map = Self::genereate_direct_mapping(prev_t_cache);

        let current_t_cache =
            self.process_cpsat_global(prev_t_cache, &direct_map, &validate_candidate);

        self.t_assignment_archive
            .insert(t, current_t_cache.expect("Failed..."));
    }
}
