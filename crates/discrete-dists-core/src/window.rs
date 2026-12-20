use crate::{mixture, Distribution, Proportional, Rng, Tree, TreeError};
use serde::{Deserialize, Serialize};
use std::cmp::Ordering;
use std::collections::BinaryHeap;
use std::iter;

const MAX_WINDOWS: usize = 64;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Window {
    pub min_age: f64,
    pub max_age: f64,
    pub half_life: Option<f64>,
    pub p: f64,
}

/// How a window's mass `p` and member count `n` set its share of the draws.
/// Shares are renormalized over the windows that hold positive weight.
// `Fixed` must stay the first variant: it is the share of states pickled before rules existed.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum ShareRule {
    /// Share `p`.
    Fixed,
    /// Share `min(p, n / N)`, with `N` the members of all weighted windows and `p` normalized over them;
    /// the share the caps free goes to the uncapped windows in proportion to `p`. A window with
    /// fewer than `p * N` members is thus never drawn above uniform, and one with more gets at least `p`.
    CappedByUniform,
    /// Share `p * min(1, n / min_count)`, so sparse windows ramp up to `p`.
    Ramp { min_count: f64 },
    /// Share `p * n^alpha`, from `p` at `alpha = 0` to proportional to `n` at `alpha = 1`.
    Power { alpha: f64 },
    /// The first window gets `max(p, n / N)`, with `N` and `p` as for `CappedByUniform`; the others
    /// split the rest in proportion to `p`. A recent first window is thus never drawn below uniform,
    /// and two windows stay uniform until the first holds fewer than `p * N` members.
    FloorFirst,
}

#[derive(Clone, Serialize, Deserialize)]
pub struct WindowMixture {
    windows: Vec<Window>,
    trees: Vec<Tree>,
    anchors: Vec<f64>,
    boundaries: Vec<f64>,
    stamps: Vec<f64>,
    weights: Vec<f64>,
    members: Vec<u64>,
    counts: Vec<u64>,
    generations: Vec<u64>,
    crossings: BinaryHeap<Crossing>,
    cursor: f64,
    share: ShareRule,
}

// Min-heap on `at`: BinaryHeap is a max-heap, so the comparison is reversed.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
struct Crossing {
    at: f64,
    element: u32,
    generation: u64,
    boundary: u32,
}

impl Ord for Crossing {
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .at
            .total_cmp(&self.at)
            .then_with(|| other.element.cmp(&self.element))
            .then_with(|| other.generation.cmp(&self.generation))
    }
}

impl PartialOrd for Crossing {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl PartialEq for Crossing {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other).is_eq()
    }
}

impl Eq for Crossing {}

fn invalid(reason: String) -> TreeError {
    TreeError::InvalidWindow { reason }
}

fn validate_windows(windows: &[Window]) -> Result<(), TreeError> {
    if !(1..=MAX_WINDOWS).contains(&windows.len()) {
        return Err(invalid(format!(
            "expected 1 to {MAX_WINDOWS} windows, got {}",
            windows.len()
        )));
    }

    for (k, w) in windows.iter().enumerate() {
        if !w.min_age.is_finite() {
            return Err(invalid(format!(
                "window {k} min_age {} is not finite",
                w.min_age
            )));
        }
        if w.max_age.is_nan() || w.max_age <= w.min_age {
            return Err(invalid(format!(
                "window {k} max_age {} must exceed min_age {}",
                w.max_age, w.min_age
            )));
        }
        if let Some(half_life) = w.half_life {
            if !half_life.is_finite() || half_life <= 0.0 {
                return Err(invalid(format!(
                    "window {k} half_life {half_life} must be finite and positive"
                )));
            }
        }
        if !w.p.is_finite() || w.p < 0.0 {
            return Err(invalid(format!(
                "window {k} mass {} must be finite and non-negative",
                w.p
            )));
        }
    }

    if windows.iter().map(|w| w.p).sum::<f64>() <= 0.0 {
        return Err(invalid(
            "window masses must sum to a positive value".to_string(),
        ));
    }

    Ok(())
}

fn capped_by_uniform(windows: &[Window], counts: &[u64], live: &[bool]) -> Vec<f64> {
    let k_all = 0..windows.len();
    let p_total: f64 = k_all
        .clone()
        .filter(|&k| live[k])
        .map(|k| windows[k].p)
        .sum();
    let n_total: f64 = k_all
        .clone()
        .filter(|&k| live[k])
        .map(|k| counts[k] as f64)
        .sum();
    if p_total <= 0.0 {
        return vec![0.0; windows.len()];
    }
    let fixed = |k: usize| windows[k].p / p_total;
    let uniform = |k: usize| counts[k] as f64 / n_total;
    let capped = |k: usize| uniform(k) < fixed(k);

    let (mut slack, mut free) = (0.0, 0.0);
    for k in k_all.clone().filter(|&k| live[k]) {
        if capped(k) {
            slack += fixed(k) - uniform(k);
        } else {
            free += fixed(k);
        }
    }
    let boost = if free > 0.0 { 1.0 + slack / free } else { 1.0 };

    k_all
        .map(|k| match (live[k], capped(k)) {
            (false, _) => 0.0,
            (true, true) => uniform(k),
            (true, false) => fixed(k) * boost,
        })
        .collect()
}

fn floor_first(windows: &[Window], counts: &[u64], live: &[bool]) -> Vec<f64> {
    let total = |of: &dyn Fn(usize) -> f64| (0..windows.len()).filter(|&k| live[k]).map(of).sum();
    let p_total: f64 = total(&|k| windows[k].p);
    let n_total: f64 = total(&|k| counts[k] as f64);
    if p_total <= 0.0 {
        return vec![0.0; windows.len()];
    }
    let (fixed_first, first) = if live[0] {
        let fixed = windows[0].p / p_total;
        (fixed, fixed.max(counts[0] as f64 / n_total))
    } else {
        (0.0, 0.0)
    };
    let rest = 1.0 - fixed_first;
    let scale = if rest > 0.0 {
        (1.0 - first) / rest
    } else {
        0.0
    };

    (0..windows.len())
        .map(|k| match (live[k], k) {
            (false, _) => 0.0,
            (true, 0) => first,
            (true, _) => windows[k].p / p_total * scale,
        })
        .collect()
}

fn validate_share(share: ShareRule) -> Result<(), TreeError> {
    match share {
        ShareRule::Fixed | ShareRule::CappedByUniform | ShareRule::FloorFirst => Ok(()),
        ShareRule::Ramp { min_count } if min_count.is_finite() && min_count > 0.0 => Ok(()),
        ShareRule::Ramp { min_count } => Err(invalid(format!(
            "ramp min_count {min_count} must be finite and positive"
        ))),
        ShareRule::Power { alpha } if (0.0..=1.0).contains(&alpha) => Ok(()),
        ShareRule::Power { alpha } => {
            Err(invalid(format!("power alpha {alpha} must lie in [0, 1]")))
        }
    }
}

impl WindowMixture {
    pub fn new(size: u32, windows: Vec<Window>, cursor: f64) -> Result<Self, TreeError> {
        validate_windows(&windows)?;
        if !cursor.is_finite() {
            return Err(invalid(format!("cursor {cursor} is not finite")));
        }

        let mut boundaries: Vec<f64> = windows
            .iter()
            .flat_map(|w| [w.min_age, w.max_age])
            .filter(|b| b.is_finite())
            .collect();
        boundaries.sort_by(f64::total_cmp);
        boundaries.dedup();

        let n = size as usize;
        let k = windows.len();
        Ok(WindowMixture {
            trees: iter::repeat_with(|| Tree::new(size)).take(k).collect(),
            windows,
            anchors: vec![f64::NAN; k],
            boundaries,
            stamps: vec![f64::NAN; n],
            weights: vec![0.0; n],
            members: vec![0; n],
            counts: vec![0; k],
            generations: vec![0; n],
            crossings: BinaryHeap::new(),
            cursor,
            share: ShareRule::Fixed,
        })
    }

    pub fn with_share(mut self, share: ShareRule) -> Result<Self, TreeError> {
        validate_share(share)?;
        self.share = share;
        Ok(self)
    }

    pub fn share(&self) -> ShareRule {
        self.share
    }

    /// Each window's share of the draws, normalized over windows holding positive weight; 0 for the rest.
    pub fn shares(&self) -> Vec<f64> {
        let raw: Vec<f64> = iter::zip(self.raw_shares(), &self.trees)
            .map(|(s, tree)| if tree.total() > 0.0 { s } else { 0.0 })
            .collect();
        let total: f64 = raw.iter().sum();
        if total <= 0.0 {
            return vec![0.0; raw.len()];
        }

        raw.into_iter().map(|s| s / total).collect()
    }

    // Unnormalized: the mixture renormalizes them, so `Fixed` keeps the exact floats it had before rules existed.
    fn raw_shares(&self) -> Vec<f64> {
        let scaled = |scale: &dyn Fn(f64) -> f64| {
            iter::zip(&self.windows, &self.counts)
                .map(|(w, &n)| w.p * scale(n as f64))
                .collect()
        };
        match self.share {
            ShareRule::Fixed => self.windows.iter().map(|w| w.p).collect(),
            ShareRule::CappedByUniform => {
                let live: Vec<bool> = self.trees.iter().map(|t| t.total() > 0.0).collect();
                capped_by_uniform(&self.windows, &self.counts, &live)
            }
            ShareRule::FloorFirst => {
                let live: Vec<bool> = self.trees.iter().map(|t| t.total() > 0.0).collect();
                floor_first(&self.windows, &self.counts, &live)
            }
            ShareRule::Ramp { min_count } => scaled(&|n| (n / min_count).min(1.0)),
            ShareRule::Power { alpha } => scaled(&|n| n.powf(alpha)),
        }
    }

    pub fn cursor(&self) -> f64 {
        self.cursor
    }

    pub fn size(&self) -> u32 {
        self.trees[0].size()
    }

    pub fn windows(&self) -> &[Window] {
        &self.windows
    }

    pub fn counts(&self) -> &[u64] {
        &self.counts
    }

    fn checked_element(&self, element: i64) -> Result<usize, TreeError> {
        let size = self.size();
        if element < 0 || element >= i64::from(size) {
            return Err(TreeError::IndexOutOfBounds { idx: element, size });
        }

        Ok(element as usize)
    }

    fn views(&self) -> Vec<Proportional<&Tree>> {
        self.trees
            .iter()
            .map(|tree| Proportional::from_tree(0, tree))
            .collect()
    }

    fn parts<'a>(&self, views: &'a [Proportional<&'a Tree>]) -> Vec<(&'a dyn Distribution, f64)> {
        iter::zip(views, self.raw_shares())
            .map(|(view, share)| (view as &dyn Distribution, share))
            .collect()
    }

    fn mask_at(&self, age: f64) -> u64 {
        self.windows
            .iter()
            .enumerate()
            .filter(|(_, w)| w.min_age <= age && age < w.max_age)
            .fold(0, |mask, (k, _)| mask | (1u64 << k))
    }

    fn set_membership(&mut self, e: usize, mask: u64) -> Result<(), TreeError> {
        let mut changed = self.members[e] ^ mask;
        while changed != 0 {
            let k = changed.trailing_zeros() as usize;
            changed &= changed - 1;

            if mask & (1u64 << k) != 0 {
                self.anchor(k, e)?;
                let value = self.value_in(k, e);
                self.trees[k].update_single(e as i64, value)?;
                self.counts[k] += 1;
            } else {
                self.trees[k].update_single(e as i64, 0.0)?;
                self.counts[k] -= 1;
            }
        }
        self.members[e] = mask;

        Ok(())
    }

    // Rebasing every 64 half-lives bounds stored values by weight * 2^64, so even huge weights stay finite.
    fn anchor(&mut self, k: usize, e: usize) -> Result<(), TreeError> {
        let Some(half_life) = self.windows[k].half_life else {
            return Ok(());
        };
        let stamp = self.stamps[e];
        if self.anchors[k].is_nan() {
            self.anchors[k] = stamp;
            return Ok(());
        }

        let lag = (stamp - self.anchors[k]) / half_life;
        if lag > 64.0 {
            self.trees[k].scale((-lag).exp2().max(f64::MIN_POSITIVE))?;
            self.anchors[k] = stamp;
        }

        Ok(())
    }

    // Values are relative to the anchor, so the factor 0.5^((cursor - anchor) / half_life) shared by every element cancels in each probability; advancing never rewrites a decaying tree.
    fn value_in(&self, k: usize, e: usize) -> f64 {
        match self.windows[k].half_life {
            None => self.weights[e],
            Some(half_life) => {
                self.weights[e] * ((self.stamps[e] - self.anchors[k]) / half_life).exp2()
            }
        }
    }

    // The generation lets stale entries be recognized on pop.
    fn schedule(&mut self, e: usize, age: f64) {
        let j = self.boundaries.partition_point(|&b| b <= age);
        if let Some(&boundary) = self.boundaries.get(j) {
            self.crossings.push(Crossing {
                at: self.stamps[e] + boundary,
                element: e as u32,
                generation: self.generations[e],
                boundary: j as u32,
            });
        }
    }

    pub fn insert(
        &mut self,
        elements: &[i64],
        stamps: &[f64],
        weights: &[f64],
    ) -> Result<(), TreeError> {
        for len in [stamps.len(), weights.len()] {
            if len != elements.len() {
                return Err(TreeError::LengthMismatch {
                    idxs: elements.len(),
                    values: len,
                });
            }
        }
        for (&element, (&stamp, &weight)) in iter::zip(elements, iter::zip(stamps, weights)) {
            self.checked_element(element)?;
            if !stamp.is_finite() {
                return Err(invalid(format!(
                    "stamp {stamp} of element {element} is not finite"
                )));
            }
            Tree::validate_weight(element, weight)?;
        }

        for (&element, (&stamp, &weight)) in iter::zip(elements, iter::zip(stamps, weights)) {
            let e = element as usize;
            self.generations[e] += 1;
            self.stamps[e] = stamp;
            self.weights[e] = weight;
            self.set_membership(e, 0)?;

            let age = self.cursor - stamp;
            let mask = self.mask_at(age);
            self.set_membership(e, mask)?;
            self.schedule(e, age);
        }

        // Reinserts leave their old entries behind; compacting keeps the heap proportional to the live elements.
        if self.crossings.len() > 2 * self.size() as usize + 64 {
            let generations = &self.generations;
            self.crossings
                .retain(|c| generations[c.element as usize] == c.generation);
        }

        Ok(())
    }

    pub fn remove(&mut self, elements: &[i64]) -> Result<(), TreeError> {
        for &element in elements {
            self.checked_element(element)?;
        }

        for &element in elements {
            let e = element as usize;
            self.generations[e] += 1;
            self.set_membership(e, 0)?;
            self.stamps[e] = f64::NAN;
        }

        Ok(())
    }

    /// Sets the weights of inserted elements, keeping their stamps; elements not inserted are ignored.
    pub fn update(&mut self, elements: &[i64], weights: &[f64]) -> Result<(), TreeError> {
        if weights.len() != elements.len() {
            return Err(TreeError::LengthMismatch {
                idxs: elements.len(),
                values: weights.len(),
            });
        }
        for (&element, &weight) in iter::zip(elements, weights) {
            self.checked_element(element)?;
            Tree::validate_weight(element, weight)?;
        }

        for (&element, &weight) in iter::zip(elements, weights) {
            let e = element as usize;
            if self.stamps[e].is_nan() {
                continue;
            }
            self.weights[e] = weight;
            let mut members = self.members[e];
            while members != 0 {
                let k = members.trailing_zeros() as usize;
                members &= members - 1;
                let value = self.value_in(k, e);
                self.trees[k].update_single(element, value)?;
            }
        }

        Ok(())
    }

    /// Undecayed weight of each element; 0 for elements not inserted.
    pub fn weights(&self, elements: &[i64]) -> Result<Vec<f64>, TreeError> {
        elements
            .iter()
            .map(|&element| {
                let e = self.checked_element(element)?;
                Ok(if self.stamps[e].is_nan() {
                    0.0
                } else {
                    self.weights[e]
                })
            })
            .collect()
    }

    /// Total weight in each window, decayed to the cursor.
    pub fn masses(&self) -> Vec<f64> {
        iter::zip(&self.windows, iter::zip(&self.trees, &self.anchors))
            .map(|(w, (tree, &anchor))| match w.half_life {
                Some(half_life) if !anchor.is_nan() => {
                    tree.total() * ((anchor - self.cursor) / half_life).exp2()
                }
                _ => tree.total(),
            })
            .collect()
    }

    pub fn advance(&mut self, to: f64) -> Result<(), TreeError> {
        if !to.is_finite() || to < self.cursor {
            return Err(invalid(format!(
                "cannot advance cursor from {} to {to}",
                self.cursor
            )));
        }
        self.cursor = to;

        while let Some(&crossing) = self.crossings.peek() {
            if crossing.at > to {
                break;
            }
            self.crossings.pop();

            let e = crossing.element as usize;
            if self.generations[e] != crossing.generation {
                continue;
            }

            // Rounding in `stamp + boundary - stamp` can leave the age just below the boundary; clamping keeps the element from re-crossing the same boundary forever.
            let age =
                (self.cursor - self.stamps[e]).max(self.boundaries[crossing.boundary as usize]);
            let mask = self.mask_at(age);
            self.set_membership(e, mask)?;
            self.schedule(e, age);
        }

        Ok(())
    }
}

impl Distribution for WindowMixture {
    fn is_defunct(&self) -> bool {
        let views = self.views();
        mixture::is_defunct(&self.parts(&views))
    }

    fn sample(&self, rng: &mut Rng, out: &mut [i64]) -> Result<(), TreeError> {
        let views = self.views();
        mixture::sample(&self.parts(&views), rng, out)
    }

    fn stratified_sample(&self, rng: &mut Rng, out: &mut [i64]) -> Result<(), TreeError> {
        let views = self.views();
        mixture::stratified_sample(&self.parts(&views), rng, out)
    }

    fn probs(&self, elements: &[i64], out: &mut [f64]) {
        let views = self.views();
        mixture::probs(&self.parts(&views), elements, out)
    }
}

impl WindowMixture {
    pub fn sample_without_replacement(
        &self,
        rng: &mut Rng,
        n: usize,
    ) -> Result<Vec<i64>, TreeError> {
        let views = self.views();
        mixture::sample_without_replacement(&self.parts(&views), rng, n)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Rng;
    use proptest::collection::vec;
    use proptest::prelude::*;

    fn window(min_age: f64, max_age: f64, p: f64) -> Window {
        Window {
            min_age,
            max_age,
            half_life: None,
            p,
        }
    }

    fn decaying(min_age: f64, max_age: f64, half_life: f64, p: f64) -> Window {
        Window {
            half_life: Some(half_life),
            ..window(min_age, max_age, p)
        }
    }

    fn assert_invalid(result: Result<WindowMixture, TreeError>) {
        assert!(
            matches!(result, Err(TreeError::InvalidWindow { .. })),
            "expected InvalidWindow"
        );
    }

    fn probs_of(mixture: &WindowMixture, size: i64) -> Vec<f64> {
        let elements: Vec<i64> = (0..size).collect();
        let mut out = vec![0.0; elements.len()];
        mixture.probs(&elements, &mut out);
        out
    }

    fn assert_close(actual: &[f64], expected: &[f64]) {
        assert_eq!(actual.len(), expected.len());
        for (a, e) in actual.iter().zip(expected) {
            assert!((a - e).abs() < 1e-12, "got {a}, expected {e}");
        }
    }

    #[test]
    fn new_rejects_window_count_outside_one_to_sixty_four() {
        let windows = |n| (0..n).map(|_| window(0.0, 1.0, 1.0)).collect::<Vec<_>>();

        assert_invalid(WindowMixture::new(4, vec![], 0.0));
        assert_invalid(WindowMixture::new(4, windows(65), 0.0));
        assert!(WindowMixture::new(4, windows(64), 0.0).is_ok());
    }

    #[test]
    fn new_rejects_invalid_age_bounds() {
        for (min_age, max_age) in [
            (f64::NAN, 1.0),
            (f64::NEG_INFINITY, 1.0),
            (0.0, f64::NAN),
            (5.0, 5.0),
            (5.0, 4.0),
        ] {
            assert_invalid(WindowMixture::new(
                4,
                vec![window(min_age, max_age, 1.0)],
                0.0,
            ));
        }
        assert!(WindowMixture::new(4, vec![window(0.0, f64::INFINITY, 1.0)], 0.0).is_ok());
    }

    #[test]
    fn new_rejects_invalid_masses() {
        assert_invalid(WindowMixture::new(4, vec![window(0.0, 1.0, f64::NAN)], 0.0));
        assert_invalid(WindowMixture::new(4, vec![window(0.0, 1.0, -1.0)], 0.0));
        assert_invalid(WindowMixture::new(
            4,
            vec![window(0.0, 1.0, f64::INFINITY)],
            0.0,
        ));
        assert_invalid(WindowMixture::new(4, vec![window(0.0, 1.0, 0.0)], 0.0));
    }

    #[test]
    fn new_rejects_non_finite_cursor() {
        assert_invalid(WindowMixture::new(4, vec![window(0.0, 1.0, 1.0)], f64::NAN));
        assert_invalid(WindowMixture::new(
            4,
            vec![window(0.0, 1.0, 1.0)],
            f64::INFINITY,
        ));
    }

    #[test]
    fn insert_rejects_bad_batch_without_changing_state() {
        let mut mixture =
            WindowMixture::new(4, vec![window(0.0, f64::INFINITY, 1.0)], 0.0).unwrap();

        assert_eq!(
            mixture.insert(&[0, 1], &[0.0], &[1.0, 1.0]),
            Err(TreeError::LengthMismatch { idxs: 2, values: 1 })
        );
        assert_eq!(
            mixture.insert(&[0, 4], &[0.0, 0.0], &[1.0, 1.0]),
            Err(TreeError::IndexOutOfBounds { idx: 4, size: 4 })
        );
        assert!(matches!(
            mixture.insert(&[0, 1], &[0.0, f64::NAN], &[1.0, 1.0]),
            Err(TreeError::InvalidWindow { .. })
        ));
        assert_eq!(
            mixture.insert(&[0, 1], &[0.0, 0.0], &[1.0, -1.0]),
            Err(TreeError::NegativeWeight {
                idx: 1,
                value: -1.0
            })
        );
        assert_eq!(mixture.counts(), &[0]);
        assert_eq!(probs_of(&mixture, 4), [0.0; 4]);
    }

    #[test]
    fn advance_rejects_backwards_and_non_finite_targets() {
        let mut mixture =
            WindowMixture::new(4, vec![window(0.0, f64::INFINITY, 1.0)], 5.0).unwrap();

        assert!(matches!(
            mixture.advance(4.0),
            Err(TreeError::InvalidWindow { .. })
        ));
        assert!(matches!(
            mixture.advance(f64::NAN),
            Err(TreeError::InvalidWindow { .. })
        ));
        assert!(matches!(
            mixture.advance(f64::INFINITY),
            Err(TreeError::InvalidWindow { .. })
        ));
        assert_eq!(mixture.advance(5.0), Ok(()));
        assert_eq!(mixture.cursor(), 5.0);
    }

    #[test]
    fn element_moves_to_next_window_at_half_open_boundary() {
        let mut mixture = WindowMixture::new(
            2,
            vec![window(0.0, 10.0, 0.5), window(10.0, f64::INFINITY, 0.5)],
            0.0,
        )
        .unwrap();
        mixture.insert(&[0], &[0.0], &[1.0]).unwrap();

        mixture.advance(9.5).unwrap();
        assert_eq!(mixture.counts(), &[1, 0]);

        mixture.advance(10.0).unwrap();
        assert_eq!(mixture.counts(), &[0, 1]);
    }

    #[test]
    fn stamp_ahead_of_cursor_joins_window_when_age_reaches_min() {
        let mut mixture = WindowMixture::new(2, vec![window(0.0, 10.0, 1.0)], 0.0).unwrap();
        mixture.insert(&[0], &[5.0], &[1.0]).unwrap();
        assert_eq!(mixture.counts(), &[0]);

        mixture.advance(4.0).unwrap();
        assert_eq!(mixture.counts(), &[0]);

        mixture.advance(5.0).unwrap();
        assert_eq!(mixture.counts(), &[1]);

        mixture.advance(15.0).unwrap();
        assert_eq!(mixture.counts(), &[0]);
    }

    #[test]
    fn reinsert_invalidates_old_crossing() {
        let mut mixture = WindowMixture::new(1, vec![window(0.0, 10.0, 1.0)], 0.0).unwrap();
        mixture.insert(&[0], &[0.0], &[1.0]).unwrap();

        mixture.advance(6.0).unwrap();
        mixture.insert(&[0], &[5.0], &[1.0]).unwrap();
        mixture.advance(12.0).unwrap();

        assert_eq!(mixture.counts(), &[1]);
    }

    #[test]
    fn remove_drops_element_from_every_window_and_stops_its_crossings() {
        let mut mixture = WindowMixture::new(
            2,
            vec![window(0.0, 10.0, 0.5), window(0.0, f64::INFINITY, 0.5)],
            0.0,
        )
        .unwrap();
        mixture.insert(&[0, 1], &[0.0, 0.0], &[1.0, 1.0]).unwrap();

        mixture.remove(&[0]).unwrap();
        assert_eq!(mixture.counts(), &[1, 1]);

        mixture.advance(20.0).unwrap();
        assert_eq!(mixture.counts(), &[0, 1]);
        assert_eq!(probs_of(&mixture, 2), [0.0, 1.0]);
    }

    #[test]
    fn probs_follow_window_shares_and_empty_windows_hand_their_share_over() {
        let mut mixture = WindowMixture::new(
            4,
            vec![window(0.0, 10.0, 0.75), window(10.0, f64::INFINITY, 0.25)],
            0.0,
        )
        .unwrap();
        mixture.insert(&[0], &[0.0], &[1.0]).unwrap();
        mixture.insert(&[1, 2, 3], &[-10.0; 3], &[1.0; 3]).unwrap();

        let probs = probs_of(&mixture, 4);
        assert!((probs[0] - 0.75).abs() < 1e-12);
        for p in &probs[1..] {
            assert!((p - 0.25 / 3.0).abs() < 1e-12);
        }

        mixture.remove(&[0]).unwrap();
        let probs = probs_of(&mixture, 4);
        assert_eq!(probs[0], 0.0);
        for p in &probs[1..] {
            assert!((p - 1.0 / 3.0).abs() < 1e-12);
        }
    }

    #[test]
    fn sampling_an_all_empty_mixture_fails_but_zero_draws_succeed() {
        let mixture = WindowMixture::new(4, vec![window(0.0, 10.0, 1.0)], 0.0).unwrap();
        let mut out = [0i64; 3];

        assert!(mixture.is_defunct());
        assert_eq!(
            mixture.sample(&mut Rng::new(1), &mut out),
            Err(TreeError::EmptyDistribution)
        );
        assert_eq!(
            mixture.sample_without_replacement(&mut Rng::new(1), 2),
            Err(TreeError::EmptyDistribution)
        );
        assert_eq!(mixture.sample(&mut Rng::new(1), &mut []), Ok(()));
        assert_eq!(
            mixture.sample_without_replacement(&mut Rng::new(1), 0),
            Ok(vec![])
        );
    }

    #[test]
    fn serde_round_trip_preserves_probs_and_future_advances() {
        let config = bincode::config::standard();
        let mut mixture = WindowMixture::new(
            4,
            vec![window(0.0, 10.0, 0.5), window(10.0, f64::INFINITY, 0.5)],
            0.0,
        )
        .unwrap();
        mixture
            .insert(&[0, 1, 2], &[0.0, 3.0, -2.0], &[1.0, 2.0, 0.5])
            .unwrap();

        let bytes = bincode::serde::encode_to_vec(&mixture, config).unwrap();
        let (mut restored, _): (WindowMixture, usize) =
            bincode::serde::decode_from_slice(&bytes, config).unwrap();
        assert_eq!(probs_of(&restored, 4), probs_of(&mixture, 4));

        mixture.advance(12.0).unwrap();
        restored.advance(12.0).unwrap();
        assert_eq!(restored.counts(), mixture.counts());
        assert_eq!(probs_of(&restored, 4), probs_of(&mixture, 4));
    }

    #[test]
    fn reinserts_keep_crossing_heap_bounded() {
        let size = 4;
        let mut mixture = WindowMixture::new(
            size,
            vec![window(0.0, 10.0, 0.5), window(10.0, f64::INFINITY, 0.5)],
            0.0,
        )
        .unwrap();

        for i in 0..1000i64 {
            mixture.insert(&[i % 4], &[0.0], &[1.0]).unwrap();
            assert!(mixture.crossings.len() <= 2 * size as usize + 64 + 1);
        }
    }

    #[test]
    fn new_rejects_invalid_half_life() {
        for half_life in [f64::NAN, f64::INFINITY, 0.0, -1.0] {
            assert_invalid(WindowMixture::new(
                4,
                vec![decaying(0.0, f64::INFINITY, half_life, 1.0)],
                0.0,
            ));
        }
    }

    #[test]
    fn decayed_probs_follow_half_life_weights() {
        let mut mixture =
            WindowMixture::new(3, vec![decaying(0.0, f64::INFINITY, 2.0, 1.0)], 5.0).unwrap();
        mixture
            .insert(&[0, 1, 2], &[0.0, 1.0, 3.0], &[1.0, 2.0, 0.5])
            .unwrap();

        let expected = [
            1.0 * 0.5f64.powf(5.0 / 2.0),
            2.0 * 0.5f64.powf(4.0 / 2.0),
            0.5 * 0.5f64.powf(2.0 / 2.0),
        ];
        let total: f64 = expected.iter().sum();
        for (p, e) in probs_of(&mixture, 3).iter().zip(expected) {
            assert!((p - e / total).abs() <= 1e-12 * (e / total));
        }
    }

    #[test]
    fn advance_without_crossing_leaves_decayed_probs_unchanged() {
        let mut mixture =
            WindowMixture::new(2, vec![decaying(0.0, f64::INFINITY, 3.0, 1.0)], 4.0).unwrap();
        mixture.insert(&[0, 1], &[0.0, 2.0], &[1.0, 3.0]).unwrap();
        let before = probs_of(&mixture, 2);

        mixture.advance(7.3).unwrap();

        for (p, q) in probs_of(&mixture, 2).iter().zip(before) {
            assert!((p - q).abs() <= 1e-12);
        }
    }

    #[test]
    fn decay_rebases_when_stamps_span_more_than_1022_half_lives() {
        let mut mixture =
            WindowMixture::new(2, vec![decaying(0.0, f64::INFINITY, 1.0, 1.0)], 1100.0).unwrap();
        mixture.insert(&[0], &[0.0], &[1.0]).unwrap();
        mixture.insert(&[1], &[1100.0], &[1.0]).unwrap();

        let probs = probs_of(&mixture, 2);
        assert!(probs.iter().all(|p| p.is_finite()));
        assert!(probs[0].abs() <= 1e-12);
        assert!((probs[1] - 1.0).abs() <= 1e-12);
    }

    #[test]
    fn decay_keeps_huge_weights_finite() {
        let mut mixture =
            WindowMixture::new(2, vec![decaying(0.0, f64::INFINITY, 1.0, 1.0)], 400.0).unwrap();
        mixture
            .insert(&[0, 1], &[0.0, 400.0], &[1e200, 1e200])
            .unwrap();

        let probs = probs_of(&mixture, 2);
        assert!((probs[0] / 2f64.powi(-400) - 1.0).abs() <= 1e-12);
        assert!((probs[1] - 1.0).abs() <= 1e-12);
    }

    #[test]
    fn update_keeps_stamp_so_element_still_crosses_on_time() {
        let mut mixture = WindowMixture::new(
            2,
            vec![window(0.0, 10.0, 0.5), window(10.0, f64::INFINITY, 0.5)],
            0.0,
        )
        .unwrap();
        mixture.insert(&[0, 1], &[0.0, 0.0], &[1.0, 1.0]).unwrap();

        mixture.advance(5.0).unwrap();
        mixture.update(&[0], &[3.0]).unwrap();
        assert_close(&probs_of(&mixture, 2), &[0.75, 0.25]);

        mixture.advance(10.0).unwrap();
        assert_eq!(mixture.counts(), &[0, 2]);
    }

    #[test]
    fn update_ignores_elements_not_inserted() {
        let mut mixture =
            WindowMixture::new(2, vec![window(0.0, f64::INFINITY, 1.0)], 0.0).unwrap();
        mixture.insert(&[0], &[0.0], &[1.0]).unwrap();
        mixture.remove(&[0]).unwrap();

        mixture.update(&[0, 1], &[2.0, 2.0]).unwrap();
        assert_eq!(mixture.weights(&[0, 1]).unwrap(), [0.0, 0.0]);
        assert_eq!(mixture.counts(), &[0]);
        assert!(mixture.is_defunct());
    }

    #[test]
    fn update_rejects_bad_batch_without_changing_state() {
        let mut mixture =
            WindowMixture::new(4, vec![window(0.0, f64::INFINITY, 1.0)], 0.0).unwrap();
        mixture.insert(&[0, 1], &[0.0, 0.0], &[1.0, 1.0]).unwrap();
        let before = probs_of(&mixture, 4);

        assert_eq!(
            mixture.update(&[0, 1], &[2.0]),
            Err(TreeError::LengthMismatch { idxs: 2, values: 1 })
        );
        assert_eq!(
            mixture.update(&[0, 4], &[2.0, 2.0]),
            Err(TreeError::IndexOutOfBounds { idx: 4, size: 4 })
        );
        assert_eq!(
            mixture.update(&[0], &[-1.0]),
            Err(TreeError::NegativeWeight {
                idx: 0,
                value: -1.0
            })
        );
        assert!(matches!(
            mixture.update(&[0], &[f64::NAN]),
            Err(TreeError::NonFiniteWeight { idx: 0, .. })
        ));
        assert_eq!(
            mixture.weights(&[0, 1, 2, 3]).unwrap(),
            [1.0, 1.0, 0.0, 0.0]
        );
        assert_eq!(probs_of(&mixture, 4), before);
    }

    #[test]
    fn masses_decay_with_cursor() {
        let mut decayed =
            WindowMixture::new(2, vec![decaying(0.0, f64::INFINITY, 2.0, 1.0)], 0.0).unwrap();
        decayed.insert(&[0], &[0.0], &[4.0]).unwrap();
        assert_eq!(decayed.masses(), [4.0]);

        decayed.advance(2.0).unwrap();
        assert_close(&decayed.masses(), &[2.0]);

        decayed.advance(6.0).unwrap();
        assert_close(&decayed.masses(), &[0.5]);

        let mut plain = WindowMixture::new(2, vec![window(0.0, f64::INFINITY, 1.0)], 0.0).unwrap();
        plain.insert(&[0, 1], &[0.0, 0.0], &[1.5, 2.5]).unwrap();
        plain.advance(6.0).unwrap();
        assert_eq!(plain.masses(), [4.0]);
    }

    fn mixture_with(share: ShareRule, windows: Vec<Window>, stamps: &[f64]) -> WindowMixture {
        let elements: Vec<i64> = (0..stamps.len() as i64).collect();
        let mut mixture = WindowMixture::new(stamps.len() as u32, windows, 0.0)
            .unwrap()
            .with_share(share)
            .unwrap();
        mixture
            .insert(&elements, stamps, &vec![1.0; stamps.len()])
            .unwrap();
        mixture
    }

    // Window 0 holds one element and window 1 holds three.
    fn one_and_three(share: ShareRule, p: [f64; 2]) -> WindowMixture {
        let windows = vec![window(0.0, 10.0, p[0]), window(10.0, f64::INFINITY, p[1])];
        mixture_with(share, windows, &[0.0, -10.0, -10.0, -10.0])
    }

    #[test]
    fn with_share_rejects_invalid_parameters() {
        let rules = [
            ShareRule::Ramp { min_count: 0.0 },
            ShareRule::Ramp {
                min_count: f64::INFINITY,
            },
            ShareRule::Ramp {
                min_count: f64::NAN,
            },
            ShareRule::Power { alpha: -0.5 },
            ShareRule::Power { alpha: 1.5 },
            ShareRule::Power { alpha: f64::NAN },
        ];
        for rule in rules {
            let mixture = WindowMixture::new(1, vec![window(0.0, 1.0, 1.0)], 0.0).unwrap();
            assert_invalid(mixture.with_share(rule));
        }
    }

    #[test]
    fn fixed_shares_ignore_counts() {
        let mixture = one_and_three(ShareRule::Fixed, [0.75, 0.25]);
        assert_close(&mixture.shares(), &[0.75, 0.25]);
    }

    #[test]
    fn ramp_scales_share_until_window_reaches_min_count() {
        let mixture = one_and_three(ShareRule::Ramp { min_count: 2.0 }, [0.5, 0.5]);
        assert_close(&mixture.shares(), &[1.0 / 3.0, 2.0 / 3.0]);
        assert_close(
            &probs_of(&mixture, 4),
            &[1.0 / 3.0, 2.0 / 9.0, 2.0 / 9.0, 2.0 / 9.0],
        );
    }

    #[test]
    fn power_moves_from_fixed_to_proportional_to_counts() {
        let fixed = one_and_three(ShareRule::Power { alpha: 0.0 }, [0.75, 0.25]);
        assert_close(&fixed.shares(), &[0.75, 0.25]);

        let half = one_and_three(ShareRule::Power { alpha: 0.5 }, [0.75, 0.25]);
        let boosted = 0.25 * 3f64.sqrt();
        assert_close(
            &half.shares(),
            &[0.75 / (0.75 + boosted), boosted / (0.75 + boosted)],
        );

        let uniform = one_and_three(ShareRule::Power { alpha: 1.0 }, [0.5, 0.5]);
        assert_close(&probs_of(&uniform, 4), &[0.25; 4]);
    }

    #[test]
    fn capped_by_uniform_caps_small_window_until_it_holds_its_share() {
        let small = one_and_three(ShareRule::CappedByUniform, [0.75, 0.25]);
        assert_close(&small.shares(), &[0.25, 0.75]);

        let filled = one_and_three(ShareRule::CappedByUniform, [0.25, 0.75]);
        assert_close(&filled.shares(), &[0.25, 0.75]);
    }

    #[test]
    fn capped_by_uniform_spreads_slack_in_proportion_to_p() {
        let windows = vec![
            window(0.0, 1.0, 0.5),
            window(1.0, 2.0, 0.25),
            window(2.0, f64::INFINITY, 0.25),
        ];
        let mut stamps = vec![0.0];
        stamps.extend([-1.0; 4]);
        stamps.extend([-2.0; 5]);
        let mixture = mixture_with(ShareRule::CappedByUniform, windows, &stamps);

        // Window 0 is capped from 0.5 to 0.1; windows 1 and 2 split the 0.4 slack equally.
        assert_close(&mixture.shares(), &[0.1, 0.45, 0.45]);
    }

    // 120 recent members against a growing tail, with the recent window targeting a quarter.
    fn recent_and_old(n_old: usize) -> WindowMixture {
        let windows = vec![window(0.0, 120.0, 0.25), window(120.0, f64::INFINITY, 0.75)];
        let mut stamps = vec![0.0; 120];
        stamps.extend(vec![-120.0; n_old]);
        mixture_with(ShareRule::FloorFirst, windows, &stamps)
    }

    #[test]
    fn floor_first_stays_uniform_while_first_window_exceeds_its_share() {
        let mixture = recent_and_old(130);
        assert_close(&mixture.shares(), &[0.48, 0.52]);
        assert_close(&probs_of(&mixture, 250), &[1.0 / 250.0; 250]);
    }

    #[test]
    fn floor_first_holds_first_window_at_its_share_once_outgrown() {
        let mixture = recent_and_old(2380);
        assert_eq!(mixture.shares(), [0.25, 0.75]);

        // Each recent member is drawn about 6.6 times as often as each old one.
        let probs = probs_of(&mixture, 2500);
        assert_close(&[probs[0], probs[2499]], &[0.25 / 120.0, 0.75 / 2380.0]);
    }

    #[test]
    fn floor_first_splits_the_rest_in_proportion_to_p() {
        let windows = vec![
            window(0.0, 1.0, 0.2),
            window(1.0, 2.0, 0.2),
            window(2.0, f64::INFINITY, 0.6),
        ];
        let mut stamps = vec![0.0; 5];
        stamps.extend([-1.0; 3]);
        stamps.extend([-2.0; 2]);
        let mixture = mixture_with(ShareRule::FloorFirst, windows, &stamps);

        // Window 0 is raised from 0.2 to 0.5; windows 1 and 2 split the other 0.5 as 1 : 3.
        assert_close(&mixture.shares(), &[0.5, 0.125, 0.375]);
    }

    #[test]
    fn floor_first_without_first_window_weight_uses_fixed_shares() {
        let windows = vec![
            window(0.0, 1.0, 0.5),
            window(1.0, 2.0, 0.25),
            window(2.0, f64::INFINITY, 0.25),
        ];
        let mixture = mixture_with(ShareRule::FloorFirst, windows, &[-1.0, -2.0, -2.0, -2.0]);
        assert_close(&mixture.shares(), &[0.0, 0.5, 0.5]);
    }

    #[test]
    fn count_rules_ignore_windows_without_weight() {
        let windows = vec![window(0.0, 10.0, 0.5), window(10.0, f64::INFINITY, 0.5)];
        let mut mixture = mixture_with(ShareRule::CappedByUniform, windows, &[0.0, -10.0, -10.0]);
        mixture.update(&[1, 2], &[0.0, 0.0]).unwrap();

        assert_eq!(mixture.counts(), [1, 2]);
        assert_close(&mixture.shares(), &[1.0, 0.0]);
        assert_close(&probs_of(&mixture, 3), &[1.0, 0.0, 0.0]);
    }

    #[test]
    fn serde_round_trip_preserves_share_rule() {
        let config = bincode::config::standard();
        let mixture = one_and_three(ShareRule::Ramp { min_count: 2.0 }, [0.5, 0.5]);

        let bytes = bincode::serde::encode_to_vec(&mixture, config).unwrap();
        let (restored, _): (WindowMixture, usize) =
            bincode::serde::decode_from_slice(&bytes, config).unwrap();
        assert_eq!(restored.share(), ShareRule::Ramp { min_count: 2.0 });
        assert_eq!(probs_of(&restored, 4), probs_of(&mixture, 4));
    }

    #[derive(Clone, Debug)]
    enum Op {
        Insert(i64, f64, f64),
        Remove(i64),
        Update(i64, f64),
        Advance(f64),
    }

    fn quarters(lo: i32, hi: i32) -> impl Strategy<Value = f64> {
        (lo..=hi).prop_map(|q| f64::from(q) * 0.25)
    }

    fn window_spec() -> impl Strategy<Value = Window> {
        (
            quarters(-8, 32),
            prop_oneof![3 => quarters(1, 32), 1 => Just(f64::INFINITY)],
            prop_oneof![1 => Just(None), 2 => quarters(1, 16).prop_map(Some)],
            quarters(0, 4),
        )
            .prop_map(|(min_age, width, half_life, p)| Window {
                min_age,
                max_age: min_age + width,
                half_life,
                p,
            })
    }

    fn share_rule() -> impl Strategy<Value = ShareRule> {
        prop_oneof![
            Just(ShareRule::Fixed),
            Just(ShareRule::CappedByUniform),
            Just(ShareRule::FloorFirst),
            quarters(1, 16).prop_map(|min_count| ShareRule::Ramp { min_count }),
            quarters(0, 4).prop_map(|alpha| ShareRule::Power { alpha }),
        ]
    }

    fn case() -> impl Strategy<Value = (u32, Vec<Window>, ShareRule, Vec<Op>)> {
        (1u32..=8).prop_flat_map(|size| {
            let op = prop_oneof![
                (0..i64::from(size), quarters(-40, 40), quarters(0, 8))
                    .prop_map(|(e, s, w)| Op::Insert(e, s, w)),
                (0..i64::from(size)).prop_map(Op::Remove),
                (0..i64::from(size), quarters(0, 8)).prop_map(|(e, w)| Op::Update(e, w)),
                quarters(0, 40).prop_map(Op::Advance),
            ];
            let windows = vec(window_spec(), 1..=4)
                .prop_filter("needs positive mass", |ws| ws.iter().any(|w| w.p > 0.0));
            (Just(size), windows, share_rule(), vec(op, 0..=60))
        })
    }

    // Brute-force reference: recomputes every window's members and mass from scratch.
    struct Model {
        windows: Vec<Window>,
        share: ShareRule,
        cursor: f64,
        live: Vec<Option<(f64, f64)>>,
    }

    impl Model {
        fn in_window(&self, k: usize, stamp: f64) -> bool {
            let age = self.cursor - stamp;
            self.windows[k].min_age <= age && age < self.windows[k].max_age
        }

        // Decayed weight of an element in window k, computed independently of the forward-decay storage.
        fn value(&self, k: usize, stamp: f64, w: f64) -> f64 {
            match self.windows[k].half_life {
                None => w,
                Some(half_life) => w * 0.5f64.powf((self.cursor - stamp) / half_life),
            }
        }

        fn members(&self, k: usize) -> impl Iterator<Item = (f64, f64)> + '_ {
            self.live
                .iter()
                .flatten()
                .copied()
                .filter(move |&(stamp, _)| self.in_window(k, stamp))
        }

        fn counts(&self) -> Vec<u64> {
            (0..self.windows.len())
                .map(|k| self.members(k).count() as u64)
                .collect()
        }

        fn masses(&self) -> Vec<f64> {
            (0..self.windows.len())
                .map(|k| {
                    self.members(k)
                        .map(|(stamp, w)| self.value(k, stamp, w))
                        .sum()
                })
                .collect()
        }

        // Each window's share straight from the rule's definition, normalized over windows with mass.
        fn shares(&self) -> Vec<f64> {
            let mass = self.masses();
            let counts = self.counts();
            let live: Vec<usize> = (0..self.windows.len()).filter(|&k| mass[k] > 0.0).collect();
            let p_total: f64 = live.iter().map(|&k| self.windows[k].p).sum();
            let n_total = live.iter().map(|&k| counts[k]).sum::<u64>() as f64;
            if p_total <= 0.0 {
                return vec![0.0; self.windows.len()];
            }
            let fixed = |k: usize| self.windows[k].p / p_total;
            let uniform = |k: usize| counts[k] as f64 / n_total;

            let mut raw = vec![0.0; self.windows.len()];
            for &k in &live {
                let n = counts[k] as f64;
                raw[k] = match self.share {
                    ShareRule::Fixed => fixed(k),
                    ShareRule::Ramp { min_count } => fixed(k) * (n / min_count).min(1.0),
                    ShareRule::Power { alpha } => fixed(k) * n.powf(alpha),
                    ShareRule::CappedByUniform => fixed(k).min(uniform(k)),
                    ShareRule::FloorFirst if k == 0 => fixed(k).max(uniform(k)),
                    ShareRule::FloorFirst => fixed(k),
                };
            }
            if self.share == ShareRule::FloorFirst {
                let others: f64 = raw[1..].iter().sum();
                if others > 0.0 {
                    let scale = (1.0 - raw[0]) / others;
                    raw[1..].iter_mut().for_each(|r| *r *= scale);
                }
            }
            if self.share == ShareRule::CappedByUniform {
                let uncapped: Vec<usize> = live
                    .iter()
                    .copied()
                    .filter(|&k| uniform(k) >= fixed(k))
                    .collect();
                let freed = 1.0 - raw.iter().sum::<f64>();
                let uncapped_p: f64 = uncapped.iter().map(|&k| fixed(k)).sum();
                // Windows with p = 0 take none of the freed share, even when nothing else can.
                if uncapped_p > 0.0 {
                    for k in uncapped {
                        raw[k] += freed * fixed(k) / uncapped_p;
                    }
                }
            }

            let total: f64 = raw.iter().sum();
            if total <= 0.0 {
                return vec![0.0; raw.len()];
            }
            raw.iter().map(|r| r / total).collect()
        }

        fn probs(&self) -> Vec<f64> {
            let k_total = self.windows.len();
            let mass = self.masses();
            let shares = self.shares();

            self.live
                .iter()
                .map(|slot| match *slot {
                    Some((stamp, w)) => (0..k_total)
                        .filter(|&k| shares[k] > 0.0 && self.in_window(k, stamp))
                        .map(|k| shares[k] * self.value(k, stamp, w) / mass[k])
                        .sum(),
                    _ => 0.0,
                })
                .collect()
        }
    }

    proptest! {
        #[test]
        fn probs_counts_and_masses_match_naive_model((size, windows, share, ops) in case()) {
            let mut mixture = WindowMixture::new(size, windows.clone(), 0.0)
                .unwrap()
                .with_share(share)
                .unwrap();
            let mut model = Model {
                windows,
                share,
                cursor: 0.0,
                live: vec![None; size as usize],
            };
            let elements: Vec<i64> = (0..i64::from(size)).collect();

            for op in ops {
                match op {
                    Op::Insert(e, stamp, w) => {
                        mixture.insert(&[e], &[stamp], &[w]).unwrap();
                        model.live[e as usize] = Some((stamp, w));
                    }
                    Op::Remove(e) => {
                        mixture.remove(&[e]).unwrap();
                        model.live[e as usize] = None;
                    }
                    Op::Update(e, w) => {
                        mixture.update(&[e], &[w]).unwrap();
                        if let Some((stamp, _)) = model.live[e as usize] {
                            model.live[e as usize] = Some((stamp, w));
                        }
                    }
                    Op::Advance(dt) => {
                        model.cursor += dt;
                        mixture.advance(model.cursor).unwrap();
                    }
                }

                let mut actual = vec![0.0; elements.len()];
                mixture.probs(&elements, &mut actual);
                let expected = model.probs();
                for (k, (a, e)) in actual.iter().zip(&expected).enumerate() {
                    prop_assert!((a - e).abs() <= 1e-12, "element {k}: got {a}, expected {e}");
                }
                let expected_counts = model.counts();
                prop_assert_eq!(mixture.counts(), expected_counts.as_slice());

                for (k, (a, e)) in mixture.shares().iter().zip(model.shares()).enumerate() {
                    prop_assert!((a - e).abs() <= 1e-12, "window {k}: share {a}, expected {e}");
                }

                let actual_masses = mixture.masses();
                let expected_masses = model.masses();
                prop_assert_eq!(actual_masses.len(), expected_masses.len());
                for (k, (a, e)) in actual_masses.iter().zip(&expected_masses).enumerate() {
                    prop_assert!(
                        (a - e).abs() <= 1e-9 * e.abs().max(1.0),
                        "window {k}: got {a}, expected {e}"
                    );
                }

                let expected_weights: Vec<f64> = model
                    .live
                    .iter()
                    .map(|slot| slot.map_or(0.0, |(_, w)| w))
                    .collect();
                prop_assert_eq!(mixture.weights(&elements).unwrap(), expected_weights);
            }
        }
    }
}
