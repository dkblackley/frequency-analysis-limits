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

/// Exact noiseless `flat`-distribution oracle with zero `DomPair` or bitset allocation.
/// Because every MBQ's cumulative enclosing probability depends solely on its L1 semi-perimeter
/// `d = sum_k |a_k - b_k|`, each pair constraint reduces to an allowed L1 distance interval
/// `[d_min, d_max]` (exact when `probs_by_l1` is non-increasing, otherwise verified against
/// `probs_by_l1` directly). Fits in a few MB even on `36x36x34` (263.9M queries).
pub struct FlatDirectOracle {
    pub n: usize,
    pub dims: usize,
    pub sizes: Vec<usize>,
    /// Row-major strides matching `flatten_nd` (`flat_strides[dims - 1] == 1`).
    pub flat_strides: Vec<i32>,
    /// 0-based flat coordinates: `coords[val * dims + d]`.
    pub coords: Vec<i32>,
    /// Triangular array of allowed L1 distance ranges `[d_min, d_max]` for `(i, j)` (`i < j`).
    /// `(u16::MAX, u16::MAX)` = unconstrained.
    pub allowed_l1_range: Vec<(u16, u16)>,
    pub probs_by_l1: Vec<f64>,
    pub obs_probs: Vec<f64>,
    pub active_eps: f64,
    pub is_monotone: bool,
}

impl std::fmt::Debug for FlatDirectOracle {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "FlatDirectOracle {{ n: {}, dims: {}, sizes: {:?}, pairs: {}, eps: {}, monotone: {} }}",
            self.n,
            self.dims,
            self.sizes,
            self.allowed_l1_range.len(),
            self.active_eps,
            self.is_monotone
        )
    }
}

impl FlatDirectOracle {
    pub fn build(
        enc_of_var: &[i64],
        cands: &[Vec<i64>],
        low: &[Value],
        high: &[Value],
        value_coords: &[Vec<Value>],
        probs_by_l1: &[f64],
        active_eps: f64,
    ) -> (Self, Vec<Vec<i64>>) {
        let n = enc_of_var.len();
        let dims = low.len();
        let sizes: Vec<usize> = (0..dims).map(|d| (high[d] - low[d] + 1) as usize).collect();
        let mut flat_strides = vec![1i32; dims];
        for d in (0..dims.saturating_sub(1)).rev() {
            flat_strides[d] = flat_strides[d + 1] * sizes[d + 1] as i32;
        }
        let max_possible_l1 = probs_by_l1.len().saturating_sub(1);
        assert!(
            max_possible_l1 < u16::MAX as usize,
            "FlatDirectOracle max L1 {max_possible_l1} exceeds u16::MAX - 1"
        );

        let mut coords = Vec::with_capacity(value_coords.len() * dims);
        for pt in value_coords {
            for d in 0..dims {
                coords.push((pt[d] - low[d]) as i32);
            }
        }

        let is_monotone = probs_by_l1.windows(2).all(|w| w[0] >= w[1]);
        let num_pairs = n * n.saturating_sub(1) / 2;
        let mut allowed_l1_range = vec![(u16::MAX, u16::MAX); num_pairs];
        let mut obs_probs = vec![f64::NAN; num_pairs];
        let mut enc_tuples = Vec::with_capacity(num_pairs);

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
                let mut obs_l1 = 0usize;
                for d in 0..dims {
                    obs_l1 += (coords[ci_off + d] - coords[cj_off + d]).unsigned_abs() as usize;
                }
                let obs_p = probs_by_l1[obs_l1];
                let mut d_min = u16::MAX;
                let mut d_max = 0u16;
                for d in 1..=max_possible_l1 {
                    if (obs_p - probs_by_l1[d]).abs() <= active_eps {
                        if (d as u16) < d_min {
                            d_min = d as u16;
                        }
                        if (d as u16) > d_max {
                            d_max = d as u16;
                        }
                    }
                }
                if d_min != u16::MAX {
                    let ti = tri_index(i, j, n);
                    allowed_l1_range[ti] = (d_min, d_max);
                    obs_probs[ti] = obs_p;
                    enc_tuples.push(vec![ei.min(ej), ei.max(ej)]);
                }
            }
        }

        let range_mb = allowed_l1_range.len() as f64 * 4.0 / 1e6;
        let obs_mb = obs_probs.len() as f64 * 8.0 / 1e6;
        info!(
            "Flat direct lazy oracle: {} constrained pairs, {:.1} MB (ranges {:.1} MB + obs {:.1} MB, monotone={})",
            enc_tuples.len(),
            range_mb + obs_mb,
            range_mb,
            obs_mb,
            is_monotone
        );

        (
            Self {
                n,
                dims,
                sizes,
                flat_strides,
                coords,
                allowed_l1_range,
                probs_by_l1: probs_by_l1.to_vec(),
                obs_probs,
                active_eps,
                is_monotone,
            },
            enc_tuples,
        )
    }

    #[inline]
    pub fn cells(&self) -> usize {
        self.coords.len() / self.dims.max(1)
    }

    #[inline]
    pub fn l1_range(&self, i: usize, j: usize) -> Option<(u16, u16)> {
        let (lo, hi) = if i < j {
            self.allowed_l1_range[tri_index(i, j, self.n)]
        } else {
            self.allowed_l1_range[tri_index(j, i, self.n)]
        };
        (lo != u16::MAX).then_some((lo, hi))
    }

    #[inline]
    pub fn is_constrained(&self, i: usize, j: usize) -> bool {
        self.l1_range(i, j).is_some()
    }

    #[inline]
    pub fn allows_val(&self, i: usize, a: i32, j: usize, b: i32) -> bool {
        if a == b {
            return false;
        }
        let ti = if i < j {
            tri_index(i, j, self.n)
        } else {
            tri_index(j, i, self.n)
        };
        let (lo, hi) = self.allowed_l1_range[ti];
        if lo == u16::MAX {
            return true;
        }
        let a_off = a as usize * self.dims;
        let b_off = b as usize * self.dims;
        let mut d = 0i32;
        for k in 0..self.dims {
            d += (self.coords[a_off + k] - self.coords[b_off + k]).abs();
        }
        let du = d as u16;
        if du < lo || du > hi {
            return false;
        }
        if self.is_monotone {
            true
        } else {
            (self.obs_probs[ti] - self.probs_by_l1[d as usize]).abs() <= self.active_eps
        }
    }

    /// Exact enumeration of all in-bounds grid cells `b != fixed_val` consistent with
    /// `(fixed_var = fixed_val, target_var = b)`, emitted in strictly ascending flat index order.
    pub fn enumerate_candidates_from(
        &self,
        fixed_var: usize,
        fixed_val: i32,
        target_var: usize,
        out: &mut Vec<i32>,
    ) {
        out.clear();
        let Some((lo_u, hi_u)) = self.l1_range(fixed_var, target_var) else {
            let cells = self.cells() as i32;
            out.reserve(cells as usize);
            for v in 0..cells {
                if v != fixed_val {
                    out.push(v);
                }
            }
            return;
        };
        let lo_d = (lo_u as i32).max(1);
        let hi_d = hi_u as i32;
        let off = fixed_val as usize * self.dims;
        match self.dims {
            3 => {
                let (cx, cy, cz) = (self.coords[off], self.coords[off + 1], self.coords[off + 2]);
                let (sx, sy, sz) = (self.sizes[0] as i32, self.sizes[1] as i32, self.sizes[2] as i32);
                let (stx, sty) = (self.flat_strides[0], self.flat_strides[1]);
                let x_lo = (cx - hi_d).max(0);
                let x_hi = (cx + hi_d).min(sx - 1);
                for x in x_lo..=x_hi {
                    let dx = (x - cx).abs();
                    let rem_hi_y = hi_d - dx;
                    let rem_lo_y = (lo_d - dx).max(0);
                    let y_lo = (cy - rem_hi_y).max(0);
                    let y_hi = (cy + rem_hi_y).min(sy - 1);
                    let bx = x * stx;
                    for y in y_lo..=y_hi {
                        let dy = (y - cy).abs();
                        let rem_hi_z = rem_hi_y - dy;
                        let rem_lo_z = (rem_lo_y - dy).max(0);
                        let bxy = bx + y * sty;
                        if rem_lo_z == 0 {
                            let z_lo = (cz - rem_hi_z).max(0);
                            let z_hi = (cz + rem_hi_z).min(sz - 1);
                            for z in z_lo..=z_hi {
                                let v = bxy + z;
                                if v != fixed_val {
                                    out.push(v);
                                }
                            }
                        } else {
                            if cz >= rem_lo_z {
                                let z_lo = (cz - rem_hi_z).max(0);
                                let z_hi = (cz - rem_lo_z).min(sz - 1);
                                for z in z_lo..=z_hi {
                                    out.push(bxy + z);
                                }
                            }
                            if cz + rem_lo_z < sz {
                                let z_lo = (cz + rem_lo_z).max(0);
                                let z_hi = (cz + rem_hi_z).min(sz - 1);
                                for z in z_lo..=z_hi {
                                    out.push(bxy + z);
                                }
                            }
                        }
                    }
                }
            }
            2 => {
                let (cx, cy) = (self.coords[off], self.coords[off + 1]);
                let (sx, sy) = (self.sizes[0] as i32, self.sizes[1] as i32);
                let stx = self.flat_strides[0];
                let x_lo = (cx - hi_d).max(0);
                let x_hi = (cx + hi_d).min(sx - 1);
                for x in x_lo..=x_hi {
                    let dx = (x - cx).abs();
                    let rem_hi_y = hi_d - dx;
                    let rem_lo_y = (lo_d - dx).max(0);
                    let bx = x * stx;
                    if rem_lo_y == 0 {
                        let y_lo = (cy - rem_hi_y).max(0);
                        let y_hi = (cy + rem_hi_y).min(sy - 1);
                        for y in y_lo..=y_hi {
                            let v = bx + y;
                            if v != fixed_val {
                                out.push(v);
                            }
                        }
                    } else {
                        if cy >= rem_lo_y {
                            let y_lo = (cy - rem_hi_y).max(0);
                            let y_hi = (cy - rem_lo_y).min(sy - 1);
                            for y in y_lo..=y_hi {
                                out.push(bx + y);
                            }
                        }
                        if cy + rem_lo_y < sy {
                            let y_lo = (cy + rem_lo_y).max(0);
                            let y_hi = (cy + rem_hi_y).min(sy - 1);
                            for y in y_lo..=y_hi {
                                out.push(bx + y);
                            }
                        }
                    }
                }
            }
            _ => {
                let center = &self.coords[off..off + self.dims];
                fn rec(
                    oracle: &FlatDirectOracle,
                    center: &[i32],
                    axis: usize,
                    acc_d: i32,
                    acc_val: i32,
                    lo_d: i32,
                    hi_d: i32,
                    fixed_val: i32,
                    out: &mut Vec<i32>,
                ) {
                    let c = center[axis];
                    let s = oracle.sizes[axis] as i32;
                    let stride = oracle.flat_strides[axis];
                    let rem_hi = hi_d - acc_d;
                    let rem_lo = (lo_d - acc_d).max(0);
                    if axis + 1 == oracle.dims {
                        if rem_lo == 0 {
                            let v_lo = (c - rem_hi).max(0);
                            let v_hi = (c + rem_hi).min(s - 1);
                            for coord in v_lo..=v_hi {
                                let v = acc_val + coord * stride;
                                if v != fixed_val {
                                    out.push(v);
                                }
                            }
                        } else {
                            if c >= rem_lo {
                                let v_lo = (c - rem_hi).max(0);
                                let v_hi = (c - rem_lo).min(s - 1);
                                for coord in v_lo..=v_hi {
                                    out.push(acc_val + coord * stride);
                                }
                            }
                            if c + rem_lo < s {
                                let v_lo = (c + rem_lo).max(0);
                                let v_hi = (c + rem_hi).min(s - 1);
                                for coord in v_lo..=v_hi {
                                    out.push(acc_val + coord * stride);
                                }
                            }
                        }
                    } else {
                        let v_lo = (c - rem_hi).max(0);
                        let v_hi = (c + rem_hi).min(s - 1);
                        for coord in v_lo..=v_hi {
                            rec(
                                oracle,
                                center,
                                axis + 1,
                                acc_d + (coord - c).abs(),
                                acc_val + coord * stride,
                                lo_d,
                                hi_d,
                                fixed_val,
                                out,
                            );
                        }
                    }
                }
                rec(self, center, 0, 0, 0, lo_d, hi_d, fixed_val, out);
            }
        }
        if !self.is_monotone {
            out.retain(|&v| self.allows_val(fixed_var, fixed_val, target_var, v));
        }
    }

    /// Exact verification of all `0 <= i < j < n` pairs on a complete distinct assignment.
    #[inline]
    pub fn all_pairs_valid(&self, assignment: &[i32]) -> bool {
        let n = self.n;
        if self.dims == 3 && self.is_monotone {
            let pts: Vec<[i32; 3]> = assignment
                .iter()
                .map(|&v| {
                    let o = v as usize * 3;
                    [self.coords[o], self.coords[o + 1], self.coords[o + 2]]
                })
                .collect();
            let mut idx = 0usize;
            for i in 0..n {
                let [xi, yi, zi] = pts[i];
                let len = n - i - 1;
                let row = &self.allowed_l1_range[idx..idx + len];
                idx += len;
                for (&(lo, hi), &[xj, yj, zj]) in row.iter().zip(&pts[i + 1..]) {
                    if lo != u16::MAX {
                        let d = ((xi - xj).abs() + (yi - yj).abs() + (zi - zj).abs()) as u16;
                        if d < lo || d > hi {
                            return false;
                        }
                    }
                }
            }
            return true;
        }
        if self.dims == 2 && self.is_monotone {
            let pts: Vec<[i32; 2]> = assignment
                .iter()
                .map(|&v| {
                    let o = v as usize * 2;
                    [self.coords[o], self.coords[o + 1]]
                })
                .collect();
            let mut idx = 0usize;
            for i in 0..n {
                let [xi, yi] = pts[i];
                let len = n - i - 1;
                let row = &self.allowed_l1_range[idx..idx + len];
                idx += len;
                for (&(lo, hi), &[xj, yj]) in row.iter().zip(&pts[i + 1..]) {
                    if lo != u16::MAX {
                        let d = ((xi - xj).abs() + (yi - yj).abs()) as u16;
                        if d < lo || d > hi {
                            return false;
                        }
                    }
                }
            }
            return true;
        }
        for i in 0..n {
            for j in i + 1..n {
                if !self.allows_val(i, assignment[i], j, assignment[j]) {
                    return false;
                }
            }
        }
        true
    }
}

/// Shared pair-constraint oracle used by `LazyPairTable` and `CpModel::solve_partition`.
#[derive(Debug)]
pub enum LazyPairOracle {
    Bits(PairBits),
    Direct(DirectPairOracle),
    Flat(FlatDirectOracle),
}

impl LazyPairOracle {
    #[inline]
    pub fn num_vars(&self) -> usize {
        match self {
            LazyPairOracle::Bits(b) => b.n,
            LazyPairOracle::Direct(d) => d.n,
            LazyPairOracle::Flat(f) => f.n,
        }
    }

    #[inline]
    pub fn is_constrained(&self, i: usize, j: usize) -> bool {
        match self {
            LazyPairOracle::Bits(b) => b.offset(i, j).is_some(),
            LazyPairOracle::Direct(d) => d.is_constrained(i, j),
            LazyPairOracle::Flat(f) => f.is_constrained(i, j),
        }
    }

    #[inline]
    pub fn cand_index(&self, i: usize, a: i32) -> Option<usize> {
        match self {
            LazyPairOracle::Bits(b) => b.cands[i].binary_search(&(a as i64)).ok(),
            LazyPairOracle::Direct(_) | LazyPairOracle::Flat(_) => None,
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
            LazyPairOracle::Flat(flat) => flat.allows_val(i, a, j, b),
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
