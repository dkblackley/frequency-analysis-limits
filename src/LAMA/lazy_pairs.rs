//! Perfect setting (--query-percent 1.0), t = 2, WITHOUT materialising the pair tables.
//!
//! `Translator::process_cpsat_global` builds, for every pair of records (i, j), the table of
//! plaintext pairs (a, b) with a in C_i, b in C_j, a != b and `validate_candidate([enc_i, enc_j],
//! [a, b])` true, and hands all of them to Pumpkin as `table` constraints. Pumpkin encodes every
//! row as a fresh literal plus clauses, and `CpModel::solve` builds that model once per root value
//! on every thread. With noisy distributions (eps ~ 1e-3 at 50x50) that is millions of rows and the
//! jobs OOM at 64 GB within seconds (e.g. Shanghai uniform TV 0.01: 6.5M rows).
//!
//! Here the same `validate_candidate` answers are stored as ONE BIT per (a, b) candidate pair, shared
//! read-only by every partition through an `Arc`, and the tables are replaced by a single Pumpkin
//! propagator (`LazyPairTable`): when a record is fixed to a value, every value of every other record
//! that forms a disallowed pair with it is removed. This is forward checking on exactly the same
//! constraint: the search is still a complete Pumpkin enumeration, so the SET of solutions is the
//! same as with the tables (only the order Pumpkin finds them in can differ). Memory: O(sum |C_i| x
//! sum |C_j| / 2) bits instead of ~70 bytes per valid row plus Pumpkin's literals and clauses per
//! partition. CPU: the same validate_candidate calls as building the tables; propagation is
//! O(sum_j |C_j|) per fixed record.
//!
//! Semantics copied from process_cpsat_global, deliberately: only records that have t = 1 candidates
//! take part, and a pair with NO valid row gets no constraint at all (process_cpsat_global skips empty
//! tables). Opt-in: --lazy-pairs (default is the table path). Tests: `perfect_lazy_pairs_match_tables` in
//! tests/integration.rs.

use crate::LAMA::query::QueryDistribution;
use crate::{DomPair, Value};
use log::info;
use pumpkin_solver::core::proof::{ConstraintTag, InferenceCode};
use pumpkin_solver::core::propagation::{
    DomainEvents, EnqueueDecision, LocalId, NotificationContext, OpaqueDomainEvent,
    PropagationContext, Propagator, PropagatorConstructor, PropagatorConstructorContext,
    ReadDomains,
};
use pumpkin_solver::core::state::PropagationStatusCP;
use pumpkin_solver::core::variables::DomainId;
use pumpkin_solver::core::{conjunction, declare_inference_label, predicate};
use rayon::prelude::*;
use rustc_hash::FxHashMap;
use std::sync::Arc;

#[inline]
fn tri_index(i: usize, j: usize, n: usize) -> usize {
    debug_assert!(i < j && j < n);
    i * n - i * (i + 1) / 2 + (j - i - 1)
}

/// Which (a, b) value pairs each pair of records allows. Records are indexed by their solver
/// variable index. Bits of the pair (i, j), i < j, start at `offsets[tri(i, j)]`; bit
/// `ia * |C_j| + ib` is set iff (cands[i][ia], cands[j][ib]) is a row of that pair's table.
pub struct PairBits {
    n: usize,
    /// Sorted t = 1 candidate values per record (empty: record has no candidates, takes no part)
    cands: Vec<Vec<i64>>,
    /// u64::MAX: no constraint between the two records (no candidates, or an empty table)
    offsets: Vec<u64>,
    bits: Vec<u64>,
}

/// On-the-fly pair oracle for `--lazy-pairs` when `PairBits` would be huge (e.g. `flat` on 70x70,
/// where every record has all 4,900 cells as t = 1 candidates and `PairBits` would need up to
/// 3.8 TB). Stores only observed pair probabilities (`O(n^2)`, <= 10 MB) and expected MBQ
/// probabilities in a dense triangular array (`O(|Q|)`, ~49 MB on 70x70), checking
/// `|obs(i, j) - exp(mbq(a, b))| <= eps` in O(dims) with zero heap allocations.
pub struct DirectPairOracle {
    n: usize,
    dims: usize,
    low: Vec<Value>,
    sizes: Vec<usize>,
    strides: Vec<usize>,
    /// Flat coordinates: `coords[val * dims + d]`
    coords: Vec<Value>,
    /// Triangular array of observed probabilities for `(i, j)` (`i < j`); `f64::NAN` = unconstrained.
    obs_probs: Vec<f64>,
    /// Expected cumulative probability indexed by `QueryDistribution::mbq_flat_index`.
    exp_probs_by_mbq: Vec<f64>,
    active_eps: f64,
}

impl std::fmt::Debug for DirectPairOracle {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "DirectPairOracle {{ n: {}, pairs: {}, queries: {}, eps: {} }}",
            self.n,
            self.obs_probs.len(),
            self.exp_probs_by_mbq.len(),
            self.active_eps
        )
    }
}

impl DirectPairOracle {
    /// Build from the observed and expected cumulative probability maps of a perfect-setting run.
    pub fn build(
        enc_of_var: &[i64],
        cands: &[Vec<i64>],
        low: &[Value],
        high: &[Value],
        value_coords: &[Vec<Value>],
        obs_prob_map: &FxHashMap<DomPair, f64>,
        exp_prob_map: &FxHashMap<DomPair, f64>,
        active_eps: f64,
    ) -> (Self, Vec<Vec<i64>>) {
        let n = enc_of_var.len();
        let dims = low.len();
        let (sizes, strides, total_q) = QueryDistribution::mbq_layout(low, high);

        let mut exp_probs_by_mbq = vec![0.0f64; total_q];
        for (mbq, &prob) in exp_prob_map {
            let idx = QueryDistribution::mbq_flat_index(&mbq.0, &mbq.1, low, &sizes, &strides);
            exp_probs_by_mbq[idx] = prob;
        }

        let mut coords = Vec::with_capacity(value_coords.len() * dims);
        for pt in value_coords {
            coords.extend_from_slice(pt);
        }

        let num_pairs = n * n.saturating_sub(1) / 2;
        let mut obs_probs = vec![f64::NAN; num_pairs];
        let mut enc_tuples = Vec::with_capacity(num_pairs);

        // Precompute fast lookup for observed probabilities using the same flat MBQ layout.
        let obs_by_mbq: Option<Vec<f64>> = if std::ptr::eq(obs_prob_map, exp_prob_map) {
            None // reuse exp_probs_by_mbq directly
        } else {
            let mut v = vec![0.0f64; total_q];
            for (mbq, &prob) in obs_prob_map {
                let idx = QueryDistribution::mbq_flat_index(&mbq.0, &mbq.1, low, &sizes, &strides);
                v[idx] = prob;
            }
            Some(v)
        };
        let obs_table = obs_by_mbq.as_deref().unwrap_or(&exp_probs_by_mbq);

        for i in 0..n {
            if cands[i].is_empty() {
                continue;
            }
            let ei = enc_of_var[i];
            let ci_off = ei as usize * dims;
            for j in i + 1..n {
                if cands[j].is_empty() {
                    continue;
                }
                let ej = enc_of_var[j];
                let cj_off = ej as usize * dims;
                let mut mbq_idx = 0usize;
                for d in 0..dims {
                    let ca = coords[ci_off + d];
                    let cb = coords[cj_off + d];
                    let lo = (ca.min(cb) - low[d]) as usize;
                    let hi = (ca.max(cb) - low[d]) as usize;
                    mbq_idx += QueryDistribution::interval_tri_index(lo, hi, sizes[d]) * strides[d];
                }
                obs_probs[tri_index(i, j, n)] = obs_table[mbq_idx];
                enc_tuples.push(vec![ei.min(ej), ei.max(ej)]);
            }
        }

        let obs_mb = obs_probs.len() as f64 * 8.0 / 1e6;
        let exp_mb = exp_probs_by_mbq.len() as f64 * 8.0 / 1e6;
        info!(
            "Direct lazy pair oracle: {} constrained pairs, {:.1} MB (obs {:.1} MB + exp {:.1} MB, no pair bitset built)",
            enc_tuples.len(),
            obs_mb + exp_mb,
            obs_mb,
            exp_mb
        );

        (
            Self {
                n,
                dims,
                low: low.to_vec(),
                sizes,
                strides,
                coords,
                obs_probs,
                exp_probs_by_mbq,
                active_eps,
            },
            enc_tuples,
        )
    }

    #[inline]
    pub fn is_constrained(&self, i: usize, j: usize) -> bool {
        let (lo, hi) = if i < j { (i, j) } else { (j, i) };
        !self.obs_probs[tri_index(lo, hi, self.n)].is_nan()
    }

    #[inline]
    pub fn allows_val(&self, i: usize, a: i32, j: usize, b: i32) -> bool {
        if a == b {
            return false;
        }
        let (lo_i, hi_i) = if i < j { (i, j) } else { (j, i) };
        let obs = self.obs_probs[tri_index(lo_i, hi_i, self.n)];
        if obs.is_nan() {
            return true;
        }
        let a_off = a as usize * self.dims;
        let b_off = b as usize * self.dims;
        let mut mbq_idx = 0usize;
        for d in 0..self.dims {
            let ca = self.coords[a_off + d];
            let cb = self.coords[b_off + d];
            let lo = (ca.min(cb) - self.low[d]) as usize;
            let hi = (ca.max(cb) - self.low[d]) as usize;
            mbq_idx += QueryDistribution::interval_tri_index(lo, hi, self.sizes[d]) * self.strides[d];
        }
        (obs - self.exp_probs_by_mbq[mbq_idx]).abs() <= self.active_eps
    }
}

/// Shared pair-constraint oracle used by `LazyPairTable` and `CpModel::solve_partition`.
#[derive(Debug)]
pub enum LazyPairOracle {
    Bits(PairBits),
    Direct(DirectPairOracle),
}

impl LazyPairOracle {
    #[inline]
    pub fn num_vars(&self) -> usize {
        match self {
            LazyPairOracle::Bits(b) => b.n,
            LazyPairOracle::Direct(d) => d.n,
        }
    }

    #[inline]
    pub fn is_constrained(&self, i: usize, j: usize) -> bool {
        match self {
            LazyPairOracle::Bits(b) => b.offset(i, j).is_some(),
            LazyPairOracle::Direct(d) => d.is_constrained(i, j),
        }
    }

    #[inline]
    pub fn cand_index(&self, i: usize, a: i32) -> Option<usize> {
        match self {
            LazyPairOracle::Bits(b) => b.cands[i].binary_search(&(a as i64)).ok(),
            LazyPairOracle::Direct(_) => None,
        }
    }

    #[inline]
    pub fn allows_val(&self, i: usize, a: i32, j: usize, b: i32) -> bool {
        let ia = self.cand_index(i, a);
        self.allows_val_with_ia(i, a, ia, j, b)
    }

    #[inline]
    pub fn allows_val_with_ia(
        &self,
        i: usize,
        a: i32,
        ia: Option<usize>,
        j: usize,
        b: i32,
    ) -> bool {
        match self {
            LazyPairOracle::Bits(bits) => {
                let Some(off) = bits.offset(i, j) else {
                    return true;
                };
                let Some(ia) = ia else {
                    return false;
                };
                let Ok(ib) = bits.cands[j].binary_search(&(b as i64)) else {
                    return false;
                };
                bits.allowed(off, i, ia, j, ib)
            }
            LazyPairOracle::Direct(direct) => direct.allows_val(i, a, j, b),
        }
    }
}

/// What building the bits found, for the translator's bookkeeping (same numbers the tables gave).
pub struct PairBuild {
    pub bits: PairBits,
    /// Number of table rows (set bits) = what process_cpsat_global counts as constraints at t = 2
    pub rows: usize,
    /// [enc_lo, enc_hi] of every constrained pair (non-empty table), enc_lo < enc_hi
    pub enc_tuples: Vec<Vec<i64>>,
    /// Records whose true assignment appears in one of their pair tables, with its error (debug only)
    pub found: Vec<(i64, f64)>,
}

impl std::fmt::Debug for PairBits {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "PairBits {{ n: {}, bits: {} words }}", self.n, self.bits.len())
    }
}

impl PairBits {
    fn tri(&self, i: usize, j: usize) -> usize {
        tri_index(i, j, self.n)
    }

    /// Offset of the pair's bits, None if the two records are unconstrained.
    fn offset(&self, i: usize, j: usize) -> Option<u64> {
        let o = if i < j { self.offsets[self.tri(i, j)] } else { self.offsets[self.tri(j, i)] };
        (o != u64::MAX).then_some(o)
    }

    /// Is (value index ia of record i, value index ib of record j) allowed? (pair is constrained)
    fn allowed(&self, off: u64, i: usize, ia: usize, j: usize, ib: usize) -> bool {
        let bit = if i < j {
            off + (ia * self.cands[j].len() + ib) as u64
        } else {
            off + (ib * self.cands[i].len() + ia) as u64
        };
        self.bits[(bit / 64) as usize] >> (bit % 64) & 1 == 1
    }

    /// One bit per candidate pair, from exactly the calls process_cpsat_global makes:
    /// validate([enc_lo, enc_hi], [a_lo, a_hi]) with enc_lo < enc_hi, skipping a == b.
    pub fn build<V>(enc_of_var: Vec<i64>, cands: Vec<Vec<i64>>, validate: &V) -> PairBuild
    where
        V: Fn(&[i64], &[i64]) -> (bool, f64) + Sync + Send,
    {
        let n = enc_of_var.len();
        // Per row i: its pairs (i, j > i), bits word-aligned per row so rows build in parallel
        struct Row {
            words: Vec<u64>,
            local: Vec<u64>, // per j > i: bit offset within this row, or u64::MAX
            rows: usize,
            found: Vec<(i64, f64)>,
        }
        let built: Vec<Row> = (0..n)
            .into_par_iter()
            .map(|i| {
                let mut row = Row { words: Vec::new(), local: Vec::with_capacity(n - i - 1), rows: 0, found: Vec::new() };
                let mut next = 0u64;
                for j in i + 1..n {
                    if cands[i].is_empty() || cands[j].is_empty() {
                        row.local.push(u64::MAX);
                        continue;
                    }
                    let start = next;
                    let len = (cands[i].len() * cands[j].len()) as u64;
                    next += len;
                    row.words.resize(next.div_ceil(64) as usize, 0);
                    let (ei, ej) = (enc_of_var[i], enc_of_var[j]);
                    let swap = ej < ei; // validate sees the tuple in encrypted-id order
                    let enc = if swap { [ej, ei] } else { [ei, ej] };
                    let mut any = false;
                    for (ia, &a) in cands[i].iter().enumerate() {
                        for (ib, &b) in cands[j].iter().enumerate() {
                            if a == b {
                                continue;
                            }
                            let pt = if swap { [b, a] } else { [a, b] };
                            let (valid, err) = validate(&enc, &pt);
                            if valid {
                                let bit = start + (ia * cands[j].len() + ib) as u64;
                                row.words[(bit / 64) as usize] |= 1 << (bit % 64);
                                row.rows += 1;
                                any = true;
                                if (a == ei && b == ej) || (a == ej && b == ei) {
                                    row.found.push((ei, err));
                                    row.found.push((ej, err));
                                }
                            }
                        }
                    }
                    if any {
                        row.local.push(start);
                    } else {
                        // empty table: process_cpsat_global adds no constraint for this pair
                        row.local.push(u64::MAX);
                        next = start;
                        row.words.truncate(next.div_ceil(64) as usize);
                    }
                }
                row
            })
            .collect();

        let mut offsets = Vec::with_capacity(n * n.saturating_sub(1) / 2);
        let mut bits = Vec::new();
        let mut rows = 0;
        let mut enc_tuples = Vec::new();
        let mut found = Vec::new();
        for (i, row) in built.into_iter().enumerate() {
            let base = bits.len() as u64 * 64;
            for (k, &o) in row.local.iter().enumerate() {
                if o == u64::MAX {
                    offsets.push(u64::MAX);
                } else {
                    offsets.push(base + o);
                    let (ei, ej) = (enc_of_var[i], enc_of_var[i + 1 + k]);
                    enc_tuples.push(vec![ei.min(ej), ei.max(ej)]);
                }
            }
            bits.extend_from_slice(&row.words);
            rows += row.rows;
            found.extend(row.found);
        }
        info!(
            "Lazy pair tables: {} constrained pairs, {} allowed rows, {:.1} MB of bits (no tables built)",
            enc_tuples.len(),
            rows,
            bits.len() as f64 * 8.0 / 1e6
        );
        PairBuild { bits: PairBits { n, cands, offsets, bits }, rows, enc_tuples, found }
    }
}

declare_inference_label!(LazyPairTableLabel);

/// Constructor: posted by `CpModel::solve_partition` when the model carries `lazy_pairs`.
#[derive(Clone)]
pub struct LazyPairTable {
    pub vars: Vec<DomainId>,
    pub pairs: Arc<LazyPairOracle>,
    pub constraint_tag: ConstraintTag,
    /// Optional per-variable map from Pumpkin's compact variable domain `0..doms[i].len()-1`
    /// to true flattened grid values. When `Some`, Pumpkin only allocates `doms[i].len()`
    /// order-encoding literals per variable instead of `max(d) - min(d) + 1`.
    pub dom_maps: Option<Vec<Vec<i32>>>,
    /// When `dom_maps` is `Some`, also enforce `AllDifferent` over the mapped true grid values
    /// (since Pumpkin's compact indices are per-variable and not directly comparable).
    pub all_different: bool,
}

impl PropagatorConstructor for LazyPairTable {
    type PropagatorImpl = LazyPairTablePropagator;

    fn create(self, mut context: PropagatorConstructorContext) -> Self::PropagatorImpl {
        for (i, var) in self.vars.iter().enumerate() {
            context.register(*var, DomainEvents::ASSIGN, LocalId::from(i as u32));
        }
        LazyPairTablePropagator {
            pending: (0..self.vars.len()).collect(), // first call: whatever is fixed at the root
            vars: self.vars,
            pairs: self.pairs,
            dom_maps: self.dom_maps,
            all_different: self.all_different,
            inference_code: InferenceCode::new(self.constraint_tag, LazyPairTableLabel),
            to_remove: Vec::new(),
        }
    }
}

#[derive(Clone)]
pub struct LazyPairTablePropagator {
    vars: Vec<DomainId>,
    pairs: Arc<LazyPairOracle>,
    dom_maps: Option<Vec<Vec<i32>>>,
    all_different: bool,
    /// Records assigned since the last propagation (re-checking one is harmless, skipping one is not)
    pending: Vec<usize>,
    inference_code: InferenceCode,
    /// Scratch buffer reused across calls so propagating never allocates
    to_remove: Vec<i32>,
}

impl LazyPairTablePropagator {
    /// Record i is fixed to a_raw: remove from every constrained partner j (and every j != i when
    /// `all_different` is enabled) each value b_raw in j's current domain whose mapped grid value
    /// violates pair consistency or distinctness. Partners that become fixed are queued in `work`.
    fn process_with_buf(
        &self,
        i: usize,
        context: &mut PropagationContext,
        work: &mut Vec<usize>,
        to_remove: &mut Vec<i32>,
    ) -> PropagationStatusCP {
        let xi = self.vars[i];
        let Some(a_raw) = context.fixed_value(&xi) else { return Ok(()) };
        let a = match &self.dom_maps {
            Some(maps) => maps[i][a_raw as usize],
            None => a_raw,
        };
        let oracle = &*self.pairs;
        let n = oracle.num_vars();
        let ia = oracle.cand_index(i, a);
        for j in 0..n {
            if j == i {
                continue;
            }
            let constrained = oracle.is_constrained(i, j);
            if !constrained && !self.all_different {
                continue;
            }
            let xj = self.vars[j];
            // Fast path: j is already fixed -> O(1) check instead of iterating domains.
            if let Some(b_raw) = context.fixed_value(&xj) {
                let b = match &self.dom_maps {
                    Some(maps) => maps[j][b_raw as usize],
                    None => b_raw,
                };
                let ok = (!self.all_different || a != b)
                    && (!constrained || oracle.allows_val_with_ia(i, a, ia, j, b));
                if !ok {
                    context.post(
                        predicate!(xj != b_raw),
                        (conjunction!([xi == a_raw]), &self.inference_code),
                    )?;
                }
                continue;
            }
            to_remove.clear();
            match &self.dom_maps {
                Some(maps) => {
                    let map_j = &maps[j];
                    for b_raw in context.iterate_domain(&xj) {
                        let b = map_j[b_raw as usize];
                        let ok = (!self.all_different || a != b)
                            && (!constrained || oracle.allows_val_with_ia(i, a, ia, j, b));
                        if !ok {
                            to_remove.push(b_raw);
                        }
                    }
                }
                None => {
                    for b_raw in context.iterate_domain(&xj) {
                        let ok = (!self.all_different || a != b_raw)
                            && (!constrained || oracle.allows_val_with_ia(i, a, ia, j, b_raw));
                        if !ok {
                            to_remove.push(b_raw);
                        }
                    }
                }
            }
            for &b_raw in to_remove.iter() {
                context.post(
                    predicate!(xj != b_raw),
                    (conjunction!([xi == a_raw]), &self.inference_code),
                )?;
            }
            if !to_remove.is_empty() && context.is_fixed(&xj) {
                work.push(j);
            }
        }
        Ok(())
    }
}

impl Propagator for LazyPairTablePropagator {
    fn name(&self) -> &str {
        "LazyPairTable"
    }

    fn notify(&mut self, _context: NotificationContext, local_id: LocalId, _event: OpaqueDomainEvent) -> EnqueueDecision {
        self.pending.push(local_id.unpack() as usize);
        EnqueueDecision::Enqueue
    }

    fn propagate(&mut self, mut context: PropagationContext) -> PropagationStatusCP {
        let mut work = std::mem::take(&mut self.pending);
        let mut to_remove = std::mem::take(&mut self.to_remove);
        let res = (|| {
            while let Some(i) = work.pop() {
                self.process_with_buf(i, &mut context, &mut work, &mut to_remove)?;
            }
            Ok(())
        })();
        self.to_remove = to_remove;
        res
    }

    fn propagate_from_scratch(&self, mut context: PropagationContext) -> PropagationStatusCP {
        let mut work: Vec<usize> = (0..self.vars.len()).collect();
        let mut to_remove = Vec::new();
        while let Some(i) = work.pop() {
            self.process_with_buf(i, &mut context, &mut work, &mut to_remove)?;
        }
        Ok(())
    }
}
