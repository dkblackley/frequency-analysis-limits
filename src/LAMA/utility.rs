use crate::{Coord, DomPair, Record};
use log::debug;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::str::FromStr;

// Helper to determine if point u dominates point v (u_i >= v_i for all i)
pub fn dominates(u: &[Coord], v: &[Coord]) -> bool {
    u.iter().zip(v.iter()).all(|(u_val, v_val)| u_val >= v_val)
}

/// Returns true if the 'outer' DomPair spatially encloses the 'inner' DomPair.
pub fn encloses(outer: &DomPair, inner: &DomPair) -> bool {
    // 1. Check Lower Bounds: outer.0 <= inner.0
    // This is equivalent to: dominates(&inner.0, &outer.0)
    let lower_check = dominates(&inner.0, &outer.0);

    // 2. Check Upper Bounds: outer.1 >= inner.1
    // This is equivalent to: dominates(&outer.1, &inner.1)
    let upper_check = dominates(&outer.1, &inner.1);

    lower_check && upper_check
}

// Define an Enum to avoid string comparisons in the hot loop
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub enum DistributionType {
    Uniform,
    Gaussian,
    Beta,
    Flat,
}

impl FromStr for DistributionType {
    type Err = ();

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.to_lowercase().as_str() {
            "uniform" => Ok(DistributionType::Uniform),
            "gaussian" => Ok(DistributionType::Gaussian),
            "beta" => Ok(DistributionType::Beta),
            "flat" => Ok(DistributionType::Flat),
            _ => Err(()),
        }
    }
}

impl std::fmt::Display for DistributionType {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            DistributionType::Uniform => write!(f, "uniform"),
            DistributionType::Gaussian => write!(f, "gaussian"),
            DistributionType::Beta => write!(f, "beta"),
            DistributionType::Flat => write!(f, "flat"),
        }
    }
}

pub fn get_mbq(t_tup: &[Record]) -> DomPair {
    // Avoid allocating empty vectors with Value::MAX/MIN.
    // Clone the first record to use as our baseline bounds.
    let mut minima = t_tup[0].clone();
    let mut maxima = t_tup[0].clone();

    // Iterate through the remaining records to find true min/max
    for p in t_tup.iter().skip(1) {
        for (d, &val) in p.iter().enumerate() {
            if val < minima[d] {
                minima[d] = val;
            }
            if val > maxima[d] {
                maxima[d] = val;
            }
        }
    }
    (minima, maxima)
}

pub fn find_valid_solution(
    responses: &HashMap<i64, Vec<i64>>,
    total_responses: &i32,
) -> (i32, usize) {
    let mut best_universe = -1;
    let mut max_matches = 0;

    // The maximum possible score is having a match for every key in the HashMap
    let target_matches = responses.len();

    for i in 0..*total_responses {
        let mut current_matches = 0;

        for (key, val) in responses.iter() {
            if val.get(i as usize) == Some(key) {
                current_matches += 1;
            }
        }

        // Update our leaderboard if this universe scored higher
        if current_matches > max_matches {
            max_matches = current_matches;
            best_universe = i;
        }

        // Early exit: if we hit a perfect match, no need to check the remaining universes
        if max_matches == target_matches {
            break;
        }
    }

    if max_matches == target_matches && target_matches > 0 {
        debug!("Found a consistent universe at index: {}", best_universe);
    } else if best_universe != -1 {
        debug!(
            "No perfectly consistent universe found. Closest was index: {} with {} matches",
            best_universe, max_matches
        );
    } else {
        debug!("No consistent universe found.");
    }

    (best_universe, max_matches)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_dominates() {
        let p1 = vec![1, 2, 3];
        let p2 = vec![1, 1, 1];
        let p3 = vec![2, 2, 2];
        assert!(dominates(&p1, &p2));
        assert!(!dominates(&p2, &p1));
        assert!(!dominates(&p1, &p3));
        assert!(!dominates(&p2, &p3));
    }

    #[test]
    fn test_get_mbq() {
        let points = vec![vec![1, 10, 5], vec![5, 2, 8], vec![3, 5, 1]];
        let (minima, maxima) = get_mbq(&points);
        assert_eq!(minima, vec![1, 2, 1]);
        assert_eq!(maxima, vec![5, 10, 8]);
    }
}
