//! Precomputed frequencies for `validate_candidate` (since 2026-12-26).
//!
//! A check is |observed(MBQ of the encrypted records) - expected(MBQ of the plaintext values)| <= eps. It used
//! to build both MBQs as pairs of Vecs (4 heap allocations) and look each up in a hash map keyed on those
//! Vecs: a few hundred ns per check, so ~2 s per LNS step on New Hampshire (~6M checks per step).
//!
//! The two sides depend on half the inputs each: observed only on the RECORDS (their encrypted ids never
//! change), expected only on the VALUES. So, once per run:
//!  - every MBQ of the grid gets an index (per axis the triangular index of (lo, hi), mixed radix over the
//!    axes) and the observed / expected frequency of every MBQ is stored by that index. Any t, any dimension,
//!    no allocation, no hashing. One f64 per query each (6D: 86M queries, 0.7 GB each).
//!  - for pairs (t = 2), dense tables `expected[a][b]` over every value pair and `observed[r][s]` over every
//!    record pair, each only if it fits in MAX_DENSE_BYTES (New Hampshire: 3584^2 values = 103 MB and 1349^2
//!    records = 15 MB; 6D: 46656^2 values would be 17 GB, so 6D uses the MBQ index for expected).
//!
//! The tables hold the SAME f64 values the hash maps hold (they are filled from them), so every check gives
//! the identical answer. `check_against` compares a random sample with the old lookups; lama_attack falls
//! back to the old path if anything differs.
use crate::dataloader::unflatten_nd;
use crate::{DomPair, Value};
use rand::{Rng, SeedableRng};
use rayon::prelude::*;

/// Largest dense pair table (each of the two) that is built
const MAX_DENSE_BYTES: usize = 4 << 30;
const NONE: u32 = u32::MAX;

pub struct FreqTables {
    dims: usize,
    /// Grid size per axis and the stride of the axis' triangular index in the MBQ index
    size: Vec<usize>,
    stride: Vec<usize>,
    /// 0-based coordinates of every value, flat: coords[v * dims + d]
    coords: Vec<u32>,
    obs_mbq: Vec<f64>,
    exp_mbq: Vec<f64>,
    /// Number of values (largest + 1)
    cells: usize,
    /// expected[a * cells + b] (None: too big, the MBQ index is used)
    exp_pair: Option<Vec<f64>>,
    /// Slot of every value that is some record's encrypted id (NONE: no record there)
    rec_slot: Vec<u32>,
    n_slots: usize,
    /// observed[slot(r) * n_slots + slot(s)] (None: too big)
    obs_pair: Option<Vec<f64>>,
}

/// Index of the axis interval [lo, hi] (0 <= lo <= hi < n) among the n (n + 1) / 2 intervals, ordered by lo then hi
#[inline]
fn tri(lo: usize, hi: usize, n: usize) -> usize {
    lo * (2 * n - lo + 1) / 2 + (hi - lo)
}

impl FreqTables {
    /// Tables for the grid [low, high] (values 0..=largest, flattened as flatten_nd does) and the records'
    /// encrypted ids `records`, filled from the given per-MBQ lookups. `observed` / `expected` must be
    /// defined for every MBQ of the grid (as the query distribution's maps are).
    pub fn build(
        low: &[Value],
        high: &[Value],
        largest: Value,
        records: &[Value],
        observed: &(dyn Fn(&DomPair) -> f64 + Sync),
        expected: &(dyn Fn(&DomPair) -> f64 + Sync),
    ) -> Self {
        let dims = low.len();
        let size: Vec<usize> = (0..dims).map(|d| (high[d] - low[d] + 1) as usize).collect();
        let n_int: Vec<usize> = size.iter().map(|&n| n * (n + 1) / 2).collect();
        let mut stride = vec![1usize; dims];
        for d in 1..dims {
            stride[d] = stride[d - 1] * n_int[d - 1];
        }
        let n_mbq: usize = n_int.iter().product();
        let cells = (largest + 1) as usize;
        let coords: Vec<u32> = (0..cells as Value)
            .into_par_iter()
            .flat_map_iter(|v| {
                let p = unflatten_nd(v, high, low);
                (0..dims).map(move |d| (p[d] - low[d]) as u32).collect::<Vec<_>>()
            })
            .collect();
        // (lo, hi) of every interval index, per axis
        let intervals: Vec<Vec<(usize, usize)>> = size
            .iter()
            .map(|&n| (0..n).flat_map(|lo| (lo..n).map(move |hi| (lo, hi))).collect())
            .collect();

        let mut obs_mbq = vec![0.0; n_mbq];
        let mut exp_mbq = vec![0.0; n_mbq];
        obs_mbq.par_iter_mut().zip(exp_mbq.par_iter_mut()).enumerate().for_each_init(
            || (vec![0 as Value; dims], vec![0 as Value; dims]),
            |key, (i, (o, e))| {
                for d in 0..dims {
                    let (lo, hi) = intervals[d][(i / stride[d]) % n_int[d]];
                    key.0[d] = lo as Value + low[d];
                    key.1[d] = hi as Value + low[d];
                }
                *o = observed(key);
                *e = expected(key);
            },
        );

        let mut t = FreqTables {
            dims,
            size,
            stride,
            coords,
            obs_mbq,
            exp_mbq,
            cells,
            exp_pair: None,
            rec_slot: vec![NONE; cells],
            n_slots: 0,
            obs_pair: None,
        };
        let mut slot_enc: Vec<Value> = Vec::new();
        for &r in records {
            if t.rec_slot[r as usize] == NONE {
                t.rec_slot[r as usize] = slot_enc.len() as u32;
                slot_enc.push(r);
            }
        }
        t.n_slots = slot_enc.len();

        if cells.saturating_mul(cells).saturating_mul(8) <= MAX_DENSE_BYTES {
            let mut ep = vec![0.0; cells * cells];
            ep.par_chunks_mut(cells).enumerate().for_each(|(a, row)| {
                for (b, x) in row.iter_mut().enumerate() {
                    *x = t.exp_mbq[t.mbq_index(&[a as Value, b as Value])];
                }
            });
            t.exp_pair = Some(ep);
        }
        let ns = t.n_slots;
        if ns.saturating_mul(ns).saturating_mul(8) <= MAX_DENSE_BYTES {
            let mut op = vec![0.0; ns * ns];
            op.par_chunks_mut(ns.max(1)).enumerate().for_each(|(r, row)| {
                for (s, x) in row.iter_mut().enumerate() {
                    *x = t.obs_mbq[t.mbq_index(&[slot_enc[r], slot_enc[s]])];
                }
            });
            t.obs_pair = Some(op);
        }
        t
    }

    /// Index of the MBQ of the values `vals` (any number, at least one)
    #[inline]
    fn mbq_index(&self, vals: &[Value]) -> usize {
        let dims = self.dims;
        let first = vals[0] as usize * dims;
        let mut idx = 0;
        for d in 0..dims {
            let mut lo = self.coords[first + d];
            let mut hi = lo;
            for &v in &vals[1..] {
                let c = self.coords[v as usize * dims + d];
                lo = lo.min(c);
                hi = hi.max(c);
            }
            idx += tri(lo as usize, hi as usize, self.size[d]) * self.stride[d];
        }
        idx
    }

    /// Observed frequency of the MBQ of the encrypted records `enc`
    #[inline]
    pub fn observed(&self, enc: &[Value]) -> f64 {
        if let (Some(t), [r, s]) = (&self.obs_pair, enc) {
            let (r, s) = (self.rec_slot[*r as usize], self.rec_slot[*s as usize]);
            if r != NONE && s != NONE {
                return t[r as usize * self.n_slots + s as usize];
            }
        }
        self.obs_mbq[self.mbq_index(enc)]
    }

    /// Expected frequency of the MBQ of the plaintext values `vals`
    #[inline]
    pub fn expected(&self, vals: &[Value]) -> f64 {
        if let (Some(t), [a, b]) = (&self.exp_pair, vals) {
            return t[*a as usize * self.cells + *b as usize];
        }
        self.exp_mbq[self.mbq_index(vals)]
    }

    /// Memory held by the tables (bytes) and which dense tables exist, for the log
    pub fn describe(&self) -> String {
        let bytes = 8 * (self.obs_mbq.len() + self.exp_mbq.len())
            + 8 * self.exp_pair.as_ref().map_or(0, Vec::len)
            + 8 * self.obs_pair.as_ref().map_or(0, Vec::len)
            + 4 * (self.coords.len() + self.rec_slot.len());
        format!(
            "{} MBQs, value-pair table {}, record-pair table {}, {:.2} GB",
            self.obs_mbq.len(),
            if self.exp_pair.is_some() { format!("{0} x {0}", self.cells) } else { "skipped (too big)".into() },
            if self.obs_pair.is_some() { format!("{0} x {0}", self.n_slots) } else { "skipped (too big)".into() },
            bytes as f64 / 1e9
        )
    }

    /// Compares `samples` random lookups (single values, pairs, triples) with the old functions; Err names
    /// the first difference. Every result must be bit-identical.
    pub fn check_against(
        &self,
        records: &[Value],
        observed: &dyn Fn(&[Value]) -> f64,
        expected: &dyn Fn(&[Value]) -> f64,
        samples: usize,
    ) -> Result<(), String> {
        let mut rng = rand::rngs::StdRng::seed_from_u64(11);
        let cells = self.cells as Value;
        for k in 0..samples {
            let t = 1 + k % 3;
            let vals: Vec<Value> = (0..t).map(|_| rng.gen_range(0..cells)).collect();
            let (fast, slow) = (self.expected(&vals), expected(&vals));
            if fast.to_bits() != slow.to_bits() {
                return Err(format!("expected{vals:?}: table {fast} vs lookup {slow}"));
            }
            if !records.is_empty() {
                let enc: Vec<Value> = (0..t).map(|_| records[rng.gen_range(0..records.len())]).collect();
                let (fast, slow) = (self.observed(&enc), observed(&enc));
                if fast.to_bits() != slow.to_bits() {
                    return Err(format!("observed{enc:?}: table {fast} vs lookup {slow}"));
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dataloader::flatten_nd;
    use std::collections::HashMap;

    /// Every MBQ of a small 3D grid gets a distinct value; the tables must return exactly that value for
    /// every value tuple, as the hash-map lookups (MBQ of the tuple -> value) do.
    fn grid_case(low: Vec<Value>, high: Vec<Value>) {
        let dims = low.len();
        let largest = flatten_nd(&high, &high, &low);
        let coords: Vec<Vec<Value>> = (0..=largest).map(|v| unflatten_nd(v, &high, &low)).collect();
        let mbq = |vals: &[Value]| -> DomPair {
            let mut lo = coords[vals[0] as usize].clone();
            let mut hi = lo.clone();
            for &v in &vals[1..] {
                for d in 0..dims {
                    lo[d] = lo[d].min(coords[v as usize][d]);
                    hi[d] = hi[d].max(coords[v as usize][d]);
                }
            }
            (lo, hi)
        };
        // a distinct number per MBQ (observed and expected different) from every pair of values
        let mut obs: HashMap<DomPair, f64> = HashMap::new();
        let mut exp: HashMap<DomPair, f64> = HashMap::new();
        for a in 0..=largest {
            for b in 0..=largest {
                let m = mbq(&[a, b]);
                let k = obs.len() as f64;
                obs.entry(m.clone()).or_insert(0.1 + k);
                exp.entry(m).or_insert(1000.7 - k);
            }
        }
        let records: Vec<Value> = (0..=largest).step_by(3).collect();
        let t = FreqTables::build(&low, &high, largest, &records, &|m| obs[m], &|m| exp[m]);
        let slow_obs = |v: &[Value]| obs[&mbq(v)];
        let slow_exp = |v: &[Value]| exp[&mbq(v)];
        t.check_against(&records, &slow_obs, &slow_exp, 5000).unwrap();
        // exhaustive over pairs (the dense tables) and single values
        for a in 0..=largest {
            assert_eq!(t.expected(&[a]).to_bits(), slow_exp(&[a]).to_bits());
            for b in 0..=largest {
                assert_eq!(t.expected(&[a, b]).to_bits(), slow_exp(&[a, b]).to_bits(), "{a} {b}");
            }
        }
        for &r in &records {
            for &s in &records {
                assert_eq!(t.observed(&[r, s]).to_bits(), slow_obs(&[r, s]).to_bits(), "{r} {s}");
            }
        }
    }

    #[test]
    fn tables_match_lookups_2d_3d_and_offset_grids() {
        grid_case(vec![0, 0], vec![4, 6]);
        grid_case(vec![0, 0, 0], vec![3, 2, 4]);
        // grids that do not start at 0 (padding / unscaled data)
        grid_case(vec![1, 1], vec![5, 4]);
        grid_case(vec![2, 0, 1], vec![4, 3, 3]);
    }

    #[test]
    fn interval_index_is_a_bijection() {
        for n in 1..12 {
            let mut seen = vec![false; n * (n + 1) / 2];
            for lo in 0..n {
                for hi in lo..n {
                    let i = tri(lo, hi, n);
                    assert!(!seen[i], "n={n} lo={lo} hi={hi}");
                    seen[i] = true;
                }
            }
            assert!(seen.into_iter().all(|x| x));
        }
    }
}
