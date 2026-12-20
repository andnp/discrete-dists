use ndarray::Array1;
use serde::{Deserialize, Serialize};
use std::cmp::min;
use std::fmt;
use std::iter;

mod alias;
mod dist;
pub mod mixture;
mod prioritized;
mod reservoir;
mod rng;
mod segment;
mod uniform_set;
mod window;

pub use alias::Alias;
pub use dist::{Distribution, Proportional, Uniform};
pub use prioritized::Prioritized;
pub use reservoir::{Offer, WeightedReservoir};
pub use rng::Rng;
pub use segment::{Combine, Max, Min, SegmentTree};
pub use uniform_set::UniformSet;
pub use window::{ShareRule, Window, WindowMixture};

// Renormalize when the multiplier leaves this range, so stored weights stay far from overflow and underflow.
const SCALE_MIN: f64 = 1e-100;
const SCALE_MAX: f64 = 1e100;

#[derive(Serialize, Deserialize, Clone)]
#[serde(try_from = "TreeWire", into = "TreeWire")]
pub struct Tree {
    size: u32,
    total_size: u32,
    // Implicit binary heap: root at 1, children of i at 2i and 2i+1, leaf k at total_size + k.
    data: Vec<f64>,
    // Multiplier applied to stored weights; kept out of TreeWire so pickles keep the historical format.
    scale: f64,
}

// Field order and types are the pickle format; bincode encodes them positionally.
#[derive(Serialize, Deserialize)]
struct TreeWire {
    size: u32,
    total_size: u32,
    raw: Vec<Array1<f64>>,
}

impl From<Tree> for TreeWire {
    fn from(mut tree: Tree) -> Self {
        if tree.scale != 1.0 {
            tree.renormalize();
        }

        let total = tree.total_size as usize;
        let raw = (0..)
            .map(|r| total >> r)
            .take_while(|&len| len > 0)
            .map(|len| Array1::from_vec(tree.data[len..2 * len].to_vec()))
            .collect();

        TreeWire {
            size: tree.size,
            total_size: tree.total_size,
            raw,
        }
    }
}

impl TryFrom<TreeWire> for Tree {
    type Error = String;

    fn try_from(wire: TreeWire) -> Result<Self, Self::Error> {
        if wire.total_size == 0 {
            if wire.size != 0 || !wire.raw.is_empty() {
                return Err(format!(
                    "empty tree must have size 0 and no levels, got size {} and {} levels",
                    wire.size,
                    wire.raw.len()
                ));
            }
        } else {
            if !wire.total_size.is_power_of_two() {
                return Err(format!(
                    "total_size must be a power of two, got {}",
                    wire.total_size
                ));
            }
            if wire.size > wire.total_size {
                return Err(format!(
                    "size {} exceeds total_size {}",
                    wire.size, wire.total_size
                ));
            }
            let n_layers = wire.total_size.ilog2() as usize + 1;
            if wire.raw.len() != n_layers {
                return Err(format!(
                    "expected {n_layers} levels for total_size {}, got {}",
                    wire.total_size,
                    wire.raw.len()
                ));
            }
            for (r, layer) in wire.raw.iter().enumerate() {
                let expected = (wire.total_size >> r) as usize;
                if layer.len() != expected {
                    return Err(format!(
                        "level {r} must have {expected} nodes, got {}",
                        layer.len()
                    ));
                }
            }
        }

        let total = wire.total_size as usize;
        let mut data = vec![0.0; 2 * total];
        for (r, layer) in wire.raw.iter().enumerate() {
            let len = total >> r;
            for (dst, src) in data[len..2 * len].iter_mut().zip(layer.iter()) {
                *dst = *src;
            }
        }

        Ok(Tree {
            size: wire.size,
            total_size: wire.total_size,
            data,
            scale: 1.0,
        })
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum TreeError {
    IndexOutOfBounds { idx: i64, size: u32 },
    NonFiniteWeight { idx: i64, value: f64 },
    NegativeWeight { idx: i64, value: f64 },
    LengthMismatch { idxs: usize, values: usize },
    InvalidScale { factor: f64 },
    EmptyDistribution,
    InvalidSupport { reason: String },
    OutOfSupport { element: i64, lo: i64, hi: i64 },
    NotEnoughElements { requested: usize, found: usize },
    InvalidWindow { reason: String },
    InvalidPriority { reason: String },
    InvalidGroups { reason: String },
}

impl fmt::Display for TreeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            TreeError::IndexOutOfBounds { idx, size } => {
                write!(f, "index {idx} out of bounds for SumTree of size {size}")
            }
            TreeError::NonFiniteWeight { idx, value } => {
                write!(f, "value at index {idx} must be finite, got {value}")
            }
            TreeError::NegativeWeight { idx, value } => {
                write!(f, "value at index {idx} must be nonnegative, got {value}")
            }
            TreeError::LengthMismatch { idxs, values } => write!(
                f,
                "idxs and values must have the same length, got {idxs} and {values}"
            ),
            TreeError::InvalidScale { factor } => {
                write!(f, "scale factor must be finite and positive, got {factor}")
            }
            TreeError::EmptyDistribution => {
                write!(f, "cannot sample from a distribution with no mass")
            }
            TreeError::InvalidSupport { reason } => write!(f, "invalid support: {reason}"),
            TreeError::OutOfSupport { element, lo, hi } => {
                write!(f, "element {element} is outside support [{lo}, {hi})")
            }
            TreeError::NotEnoughElements { requested, found } => write!(
                f,
                "cannot sample {requested} unique elements, found only {found}"
            ),
            TreeError::InvalidWindow { reason } => write!(f, "invalid window: {reason}"),
            TreeError::InvalidPriority { reason } => write!(f, "invalid priority: {reason}"),
            TreeError::InvalidGroups { reason } => write!(f, "invalid groups: {reason}"),
        }
    }
}

impl std::error::Error for TreeError {}

impl Tree {
    pub fn new(size: u32) -> Self {
        let total_size = u32::next_power_of_two(size);

        Tree {
            size,
            total_size,
            data: vec![0.0; 2 * total_size as usize],
            scale: 1.0,
        }
    }

    pub fn empty() -> Self {
        Tree {
            size: 0,
            total_size: 0,
            data: vec![],
            scale: 1.0,
        }
    }

    pub fn size(&self) -> u32 {
        self.size
    }

    fn checked_index(&self, idx: i64) -> Result<usize, TreeError> {
        if idx < 0 || idx >= self.size as i64 {
            return Err(TreeError::IndexOutOfBounds {
                idx,
                size: self.size,
            });
        }

        Ok(idx as usize)
    }

    fn validate_weight(idx: i64, value: f64) -> Result<(), TreeError> {
        if !value.is_finite() {
            return Err(TreeError::NonFiniteWeight { idx, value });
        }

        if value < 0.0 {
            return Err(TreeError::NegativeWeight { idx, value });
        }

        Ok(())
    }

    fn set_validated_value(&mut self, checked_idx: usize, weight: f64) {
        let mut value = weight / self.scale;
        // A tiny multiplier can push a valid weight past f64 range; folding
        // the multiplier back in first keeps every stored value finite.
        if !value.is_finite() {
            self.renormalize();
            value = weight;
        }
        self.set_raw(checked_idx, value);
    }

    fn set_raw(&mut self, checked_idx: usize, value: f64) {
        let len = self.data.len();
        let mut i = self.total_size as usize + checked_idx;
        debug_assert!(i < len);
        // SAFETY: checked_index guarantees checked_idx < size <= total_size, so i < 2 * total_size == len.
        unsafe { *self.data.get_unchecked_mut(i) = value };

        // Each parent is rebuilt as node + sibling rather than accumulating
        // deltas, so sums never drift; the new node value is already known,
        // so only the sibling needs reading.
        let mut node = value;
        while i > 1 {
            debug_assert!(i ^ 1 < len);
            // SAFETY: i < len and len is even, so flipping the low bit keeps i ^ 1 < len.
            node += unsafe { *self.data.get_unchecked(i ^ 1) };
            i >>= 1;
            debug_assert!(i < len);
            // SAFETY: i was halved from a value below len and is at least 1, so it is in bounds.
            unsafe { *self.data.get_unchecked_mut(i) = node };
        }
    }

    // Slow path for query: never steps into a zero-weight subtree, so it
    // lands on a positive leaf whenever the tree has positive total.
    #[inline]
    fn descend_positive(&self, value: f64) -> i64 {
        let total_size = self.total_size as usize;
        (self.descend_positive_to(1, total_size, value) - total_size) as i64
    }

    // Stops at the first node at or past `bound`; `value` is relative to the subtree rooted at `node`.
    #[inline]
    fn descend_positive_to(&self, mut node: usize, bound: usize, value: f64) -> usize {
        let mut total = 0.0;
        while node < bound {
            let idx = 2 * node;
            let left = self.data[idx];
            let right = self.data[idx + 1];
            if right > 0.0 && (left == 0.0 || value - total >= left) {
                total += left;
                node = idx + 1;
            } else {
                node = idx;
            }
        }
        node
    }

    pub fn update(&mut self, idxs: &[i64], values: &[f64]) -> Result<(), TreeError> {
        if idxs.len() != values.len() {
            return Err(TreeError::LengthMismatch {
                idxs: idxs.len(),
                values: values.len(),
            });
        }

        // Every pair is checked before any is written, so a bad batch leaves the tree unchanged.
        for (&idx, &value) in iter::zip(idxs, values) {
            self.checked_index(idx)?;
            Self::validate_weight(idx, value)?;
        }
        for (&idx, &value) in iter::zip(idxs, values) {
            self.set_validated_value(idx as usize, value);
        }

        Ok(())
    }

    pub fn update_single(&mut self, idx: i64, value: f64) -> Result<(), TreeError> {
        Self::validate_weight(idx, value)?;
        let checked_idx = self.checked_index(idx)?;
        self.set_validated_value(checked_idx, value);

        Ok(())
    }

    pub fn get_value(&self, idx: i64) -> Result<f64, TreeError> {
        Ok(self.data[self.total_size as usize + self.checked_index(idx)?] * self.scale)
    }

    pub fn get_values(&self, idxs: &[i64]) -> Result<Vec<f64>, TreeError> {
        let leaf_offset = self.total_size as usize;
        let idxs: Vec<usize> = idxs
            .iter()
            .map(|idx| self.checked_index(*idx))
            .collect::<Result<_, _>>()?;

        Ok(idxs
            .iter()
            .map(|&i| self.data[leaf_offset + i] * self.scale)
            .collect())
    }

    pub fn total(&self) -> f64 {
        self.data.get(1).copied().unwrap_or(0.0) * self.scale
    }

    pub fn scale(&mut self, factor: f64) -> Result<(), TreeError> {
        if !factor.is_finite() || factor <= 0.0 {
            return Err(TreeError::InvalidScale { factor });
        }

        self.scale *= factor;
        if !(SCALE_MIN..=SCALE_MAX).contains(&self.scale) {
            self.renormalize();
        }

        Ok(())
    }

    fn renormalize(&mut self) {
        let total = self.total_size as usize;
        for leaf in &mut self.data[total..] {
            *leaf *= self.scale;
        }
        self.scale = 1.0;
        self.rebuild();
    }

    fn rebuild(&mut self) {
        let total = self.total_size as usize;
        for i in (1..total).rev() {
            self.data[i] = self.data[2 * i] + self.data[2 * i + 1];
        }
    }

    // `out` is the descent accumulator: it holds heap node indices, reset to the root before use.
    pub fn query(&self, values: &[f64], out: &mut [i64]) {
        assert_eq!(values.len(), out.len());
        let n = values.len();
        let total_size = self.total_size as usize;
        let depth = total_size.max(1).trailing_zeros();
        // Query values arrive in true-weight units; the heap stores them
        // divided by the multiplier.
        let mut remaining: Vec<f64> = values.iter().map(|v| v / self.scale).collect();

        out.fill(1);

        for _ in 0..depth {
            for j in 0..n {
                let node = out[j] as usize;
                debug_assert!(node < total_size);
                let idx = 2 * node;
                debug_assert!(idx + 1 < self.data.len());
                // SAFETY: node is an internal node (the walk starts at the root and descends depth levels), so node < total_size and idx + 1 < 2 * total_size == data.len().
                let left = unsafe { *self.data.get_unchecked(idx) };
                let m = remaining[j] >= left;
                remaining[j] -= if m { left } else { 0. };
                out[j] = (idx + m as usize) as i64;
            }
        }

        for j in 0..n {
            let leaf = out[j] as usize - total_size;
            out[j] = if self.data[total_size + leaf] <= 0.0 {
                self.descend_positive(values[j] / self.scale)
            } else {
                leaf as i64
            };
        }

        for idx in out.iter_mut() {
            *idx = min(*idx, (self.size - 1) as i64);
        }
    }

    /// Clears `out` and fills it with `n` distinct leaves. Each draw zeroes its leaf, and every
    /// weight is restored before returning, so the tree is unchanged on success and on error.
    pub fn sample_without_replacement(
        &mut self,
        rng: &mut Rng,
        n: usize,
        out: &mut Vec<i64>,
    ) -> Result<(), TreeError> {
        out.clear();
        let mut removed = Vec::with_capacity(n);
        let result = self.draw_without_replacement(rng, n, out, &mut removed);
        for &(idx, raw) in removed.iter().rev() {
            self.set_raw(idx, raw);
        }

        result
    }

    // `removed` records each zeroed leaf's raw stored value, so restoring it reproduces the heap exactly, scale included.
    fn draw_without_replacement(
        &mut self,
        rng: &mut Rng,
        n: usize,
        out: &mut Vec<i64>,
        removed: &mut Vec<(usize, f64)>,
    ) -> Result<(), TreeError> {
        for _ in 0..n {
            let total = self.total();
            if total <= 0.0 {
                return Err(TreeError::NotEnoughElements {
                    requested: n,
                    found: out.len(),
                });
            }

            let mut idx = [0i64];
            self.query(&[rng.next_f64() * total], &mut idx);
            let leaf = idx[0] as usize;
            let raw = self.data[self.total_size as usize + leaf];
            self.set_raw(leaf, 0.0);
            removed.push((leaf, raw));
            out.push(idx[0]);
        }

        Ok(())
    }

    fn sampling_total(&self) -> Result<f64, TreeError> {
        let total = self.total();
        if total <= 0.0 {
            return Err(TreeError::EmptyDistribution);
        }

        Ok(total)
    }

    pub fn sample(&self, rng: &mut Rng, out: &mut [i64]) -> Result<(), TreeError> {
        if out.is_empty() {
            return Ok(());
        }
        let total = self.sampling_total()?;
        let values: Vec<f64> = (0..out.len()).map(|_| rng.next_f64() * total).collect();
        self.query(&values, out);

        Ok(())
    }

    // One uniform per equal-mass stratum, so the draws cover the mass evenly.
    pub fn stratified_sample(&self, rng: &mut Rng, out: &mut [i64]) -> Result<(), TreeError> {
        if out.is_empty() {
            return Ok(());
        }
        let total = self.sampling_total()?;
        let n = out.len() as f64;
        let values: Vec<f64> = (0..out.len())
            .map(|j| ((j as f64 + rng.next_f64()) / n) * total)
            .collect();
        self.query(&values, out);

        Ok(())
    }

    /// Picks up to `groups` aligned blocks of `group_size` leaves, each in proportion to its mass,
    /// then fills slot `j` from block `j % groups` in proportion to weight. Each slot's marginal is
    /// still `weight / total`; only the draws within one batch are correlated.
    pub fn sample_grouped(
        &self,
        rng: &mut Rng,
        groups: usize,
        group_size: u32,
        out: &mut [i64],
    ) -> Result<(), TreeError> {
        if out.is_empty() {
            return Ok(());
        }
        if groups == 0 {
            return Err(TreeError::InvalidGroups {
                reason: "groups must be at least 1".to_string(),
            });
        }
        if !group_size.is_power_of_two() {
            return Err(TreeError::InvalidGroups {
                reason: format!("group_size must be a power of two, got {group_size}"),
            });
        }
        self.sampling_total()?;

        let total_size = self.total_size as usize;
        let shift = group_size
            .trailing_zeros()
            .min(self.total_size.trailing_zeros());
        // Group nodes occupy [group_base, 2 * group_base); group b covers leaves [b << shift, (b + 1) << shift).
        let group_base = total_size >> shift;
        // Stored values are divided by scale, so the draws must use the same units.
        let total = self.data[1];
        let draws = groups.min(out.len());
        let group_nodes: Vec<usize> = (0..draws)
            .map(|_| self.descend_positive_to(1, group_base, rng.next_f64() * total))
            .collect();

        for (j, x) in out.iter_mut().enumerate() {
            let group = group_nodes[j % draws];
            let leaf =
                self.descend_positive_to(group, total_size, rng.next_f64() * self.data[group]);
            *x = (leaf - total_size) as i64;
        }

        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Rng;
    use proptest::collection::vec;
    use proptest::prelude::*;

    #[derive(Debug, Clone)]
    enum Op {
        Single(i64, f64),
        Batch(Vec<(i64, f64)>),
    }

    fn weight() -> impl Strategy<Value = f64> {
        prop_oneof![
            2 => Just(0.0),
            1 => Just(1e-9),
            3 => 0.0..=1e6f64,
        ]
    }

    fn pair(size: u32) -> impl Strategy<Value = (i64, f64)> {
        (0..size as i64, weight())
    }

    fn ops() -> impl Strategy<Value = (u32, Vec<Op>)> {
        (1u32..=2048).prop_flat_map(|size| {
            let op = prop_oneof![
                pair(size).prop_map(|(idx, w)| Op::Single(idx, w)),
                vec(pair(size), 1..=16).prop_map(Op::Batch),
            ];
            (Just(size), vec(op, 0..=200))
        })
    }

    fn apply(tree: &mut Tree, op: &Op) {
        match op {
            Op::Single(idx, w) => tree.update_single(*idx, *w).unwrap(),
            Op::Batch(pairs) => {
                let (idxs, values): (Vec<i64>, Vec<f64>) = pairs.iter().copied().unzip();
                tree.update(&idxs, &values).unwrap();
            }
        }
    }

    fn build(size: u32, ops: &[Op]) -> (Tree, Vec<f64>) {
        let mut tree = Tree::new(size);
        let mut leaves = vec![0.0; tree.total_size as usize];
        for op in ops {
            apply(&mut tree, op);
            match op {
                Op::Single(idx, w) => leaves[*idx as usize] = *w,
                Op::Batch(pairs) => {
                    for (idx, w) in pairs {
                        leaves[*idx as usize] = *w;
                    }
                }
            }
        }
        (tree, leaves)
    }

    fn leaf_slice(tree: &Tree) -> &[f64] {
        let total = tree.total_size as usize;
        &tree.data[total..2 * total]
    }

    #[test]
    fn wire_round_trip_preserves_levels() {
        let mut tree = Tree::new(5);
        tree.update(&[0, 3, 4], &[1.5, 0.0, 2.0]).unwrap();
        let before: Vec<Vec<f64>> = TreeWire::from(tree.clone())
            .raw
            .iter()
            .map(|l| l.to_vec())
            .collect();

        let back = TreeWire::from(Tree::try_from(TreeWire::from(tree)).unwrap());

        let after: Vec<Vec<f64>> = back.raw.iter().map(|l| l.to_vec()).collect();
        assert_eq!(after, before);
        assert_eq!(back.size, 5);
        assert_eq!(back.total_size, 8);
    }

    #[test]
    fn wire_rejects_level_with_wrong_length() {
        let mut wire = TreeWire::from(Tree::new(4));
        wire.raw[1] = Array1::zeros(3);

        assert!(Tree::try_from(wire).is_err());
    }

    #[test]
    fn scale_rejects_non_finite_or_nonpositive_factors_and_changes_nothing() {
        let mut tree = Tree::new(3);
        tree.update(&[0, 2], &[1.0, 3.0]).unwrap();

        for factor in [0.0, -2.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let err = tree.scale(factor).unwrap_err();
            assert!(
                matches!(err, TreeError::InvalidScale { .. }),
                "factor {factor}: got {err:?}"
            );
            assert_eq!(tree.get_values(&[0, 1, 2]).unwrap(), vec![1.0, 0.0, 3.0]);
            assert_eq!(tree.total(), 4.0);
        }
    }

    #[test]
    fn zero_draws_from_an_empty_tree_succeed() {
        let tree = Tree::new(4);
        let mut rng = Rng::new(0);

        assert_eq!(tree.sample(&mut rng, &mut []), Ok(()));
        assert_eq!(tree.stratified_sample(&mut rng, &mut []), Ok(()));
    }

    #[test]
    fn update_after_heavy_decay_stays_finite() {
        let mut tree = Tree::new(4);
        tree.update(&[0, 1], &[1.0, 2.0]).unwrap();
        tree.scale(1e-90).unwrap();
        tree.update_single(2, 1e300).unwrap();

        assert_eq!(tree.get_value(2).unwrap(), 1e300);
        assert!(tree.total().is_finite());
        assert!((tree.get_value(1).unwrap() / 2e-90 - 1.0).abs() < 1e-12);
    }

    #[test]
    fn scaled_tree_round_trips_weights_and_resets_scale() {
        let mut tree = Tree::new(5);
        tree.update(&[0, 3, 4], &[1.5, 0.0, 2.0]).unwrap();
        tree.scale(0.5).unwrap();
        tree.scale(0.1).unwrap();
        tree.update(&[1], &[4.0]).unwrap();

        let idxs = [0, 1, 2, 3, 4];
        let before = tree.get_values(&idxs).unwrap();
        let total_before = tree.total();

        let back = Tree::try_from(TreeWire::from(tree)).unwrap();

        assert_eq!(back.scale, 1.0);
        for (k, (after, expected)) in back
            .get_values(&idxs)
            .unwrap()
            .iter()
            .zip(&before)
            .enumerate()
        {
            assert!(
                (after - expected).abs() <= 1e-12 * expected.abs(),
                "leaf {k}: got {after}, expected {expected}"
            );
        }
        assert!((back.total() - total_before).abs() <= 1e-12 * total_before);
    }

    fn positive_leaves(tree: &Tree) -> Vec<i64> {
        (0..tree.size() as i64)
            .filter(|&i| tree.get_value(i).unwrap() > 0.0)
            .collect()
    }

    #[test]
    fn sample_without_replacement_returns_distinct_positive_leaves() {
        let mut tree = Tree::new(10);
        tree.update(&[1, 3, 4, 8], &[1.0, 0.5, 2.0, 3.0]).unwrap();
        let positive = positive_leaves(&tree);
        let mut out = Vec::new();

        for seed in 0..100 {
            tree.sample_without_replacement(&mut Rng::new(seed), 3, &mut out)
                .unwrap();

            let mut sorted = out.clone();
            sorted.sort_unstable();
            sorted.dedup();
            assert_eq!(sorted.len(), 3, "seed {seed}: {out:?}");
            assert!(
                out.iter().all(|idx| positive.contains(idx)),
                "seed {seed}: {out:?}"
            );
        }
    }

    #[test]
    fn sample_without_replacement_restores_weights_and_total() {
        for scale in [1.0, 0.3] {
            let mut tree = Tree::new(10);
            tree.update(&[1, 3, 4, 8], &[1.0, 0.5, 2.0, 3.0]).unwrap();
            tree.scale(scale).unwrap();
            let idxs: Vec<i64> = (0..10).collect();
            let before = tree.get_values(&idxs).unwrap();
            let total_before = tree.total();
            let data_before = tree.data.clone();
            let mut out = Vec::new();

            tree.sample_without_replacement(&mut Rng::new(5), 4, &mut out)
                .unwrap();

            assert_eq!(tree.get_values(&idxs).unwrap(), before, "scale {scale}");
            assert_eq!(tree.total(), total_before, "scale {scale}");
            assert_eq!(tree.data, data_before, "scale {scale}");
        }
    }

    #[test]
    fn sample_without_replacement_of_all_positive_leaves_returns_that_set() {
        let mut tree = Tree::new(10);
        tree.update(&[1, 3, 4, 8], &[1.0, 0.5, 2.0, 3.0]).unwrap();
        let mut out = Vec::new();

        tree.sample_without_replacement(&mut Rng::new(2), 4, &mut out)
            .unwrap();

        out.sort_unstable();
        assert_eq!(out, vec![1, 3, 4, 8]);
    }

    #[test]
    fn sample_without_replacement_too_many_errors_and_restores_tree() {
        let mut tree = Tree::new(10);
        tree.update(&[1, 3, 4, 8], &[1.0, 0.5, 2.0, 3.0]).unwrap();
        let idxs: Vec<i64> = (0..10).collect();
        let before = tree.get_values(&idxs).unwrap();
        let mut out = Vec::new();

        assert_eq!(
            tree.sample_without_replacement(&mut Rng::new(2), 5, &mut out),
            Err(TreeError::NotEnoughElements {
                requested: 5,
                found: 4
            })
        );
        assert_eq!(tree.get_values(&idxs).unwrap(), before);
        assert_eq!(tree.total(), 6.5);
    }

    #[test]
    fn sampling_without_mass_errors_and_leaves_out_untouched() {
        let mut zeroed = Tree::new(5);
        zeroed.update(&[2], &[0.0]).unwrap();
        let mut out = [-7i64; 4];
        let mut rng = Rng::new(1);

        for tree in [Tree::empty(), Tree::new(5), zeroed] {
            assert_eq!(
                tree.sample(&mut rng, &mut out),
                Err(TreeError::EmptyDistribution)
            );
            assert_eq!(
                tree.stratified_sample(&mut rng, &mut out),
                Err(TreeError::EmptyDistribution)
            );
            assert_eq!(out, [-7; 4]);
        }
    }

    #[test]
    fn same_seed_gives_same_samples() {
        let mut tree = Tree::new(8);
        tree.update(&[0, 3, 5], &[1.0, 2.0, 4.0]).unwrap();
        let mut a = [0i64; 64];
        let mut b = [0i64; 64];

        tree.sample(&mut Rng::new(42), &mut a).unwrap();
        tree.sample(&mut Rng::new(42), &mut b).unwrap();

        assert_eq!(a, b);
    }

    #[test]
    fn sample_frequencies_match_weights() {
        let mut tree = Tree::new(4);
        tree.update(&[0, 1, 2, 3], &[1.0, 2.0, 3.0, 4.0]).unwrap();
        let n = 200_000;
        let mut out = vec![0i64; n];

        tree.sample(&mut Rng::new(3), &mut out).unwrap();

        let mut counts = [0usize; 4];
        for idx in out {
            counts[idx as usize] += 1;
        }
        for (k, expected) in [0.1, 0.2, 0.3, 0.4].into_iter().enumerate() {
            let freq = counts[k] as f64 / n as f64;
            assert!((freq - expected).abs() < 0.02, "leaf {k}: got {freq}");
        }
    }

    #[test]
    fn stratified_sample_hits_each_equal_leaf_once_in_order() {
        let mut tree = Tree::new(5);
        tree.update(&[0, 1, 2, 3, 4], &[1.0; 5]).unwrap();
        let mut out = [0i64; 5];

        tree.stratified_sample(&mut Rng::new(9), &mut out).unwrap();

        assert_eq!(out, [0, 1, 2, 3, 4]);
    }

    fn grouped_frequencies(
        tree: &Tree,
        groups: usize,
        group_size: u32,
        slots: usize,
        batches: u64,
    ) -> Vec<f64> {
        let mut counts = vec![0usize; tree.size() as usize];
        let mut out = vec![0i64; slots];
        let mut rng = Rng::new(17);
        for _ in 0..batches {
            tree.sample_grouped(&mut rng, groups, group_size, &mut out)
                .unwrap();
            for &x in &out {
                counts[x as usize] += 1;
            }
        }

        let draws = (slots as u64 * batches) as f64;
        counts.iter().map(|&c| c as f64 / draws).collect()
    }

    #[test]
    fn sample_grouped_marginals_match_weights_for_any_block_shape() {
        let mut tree = Tree::new(8);
        tree.update(&[0, 2, 4, 5, 6, 7], &[1.0, 2.0, 3.0, 4.0, 0.5, 1.5])
            .unwrap();

        for (groups, group_size) in [(1, 4), (2, 4), (3, 2), (8, 1), (2, 8)] {
            let freq = grouped_frequencies(&tree, groups, group_size, 8, 50_000);

            for (k, f) in freq.iter().enumerate() {
                let expected = tree.get_value(k as i64).unwrap() / tree.total();
                assert!(
                    (f - expected).abs() < 0.01,
                    "({groups}, {group_size}) leaf {k}: got {f}, expected {expected}"
                );
            }
        }
    }

    #[test]
    fn sample_grouped_marginals_hold_for_partial_last_block() {
        let mut tree = Tree::new(10);
        let values: Vec<f64> = (1..=10).map(f64::from).collect();
        tree.update(&(0..10).collect::<Vec<i64>>(), &values)
            .unwrap();

        let freq = grouped_frequencies(&tree, 2, 4, 8, 50_000);

        for (k, f) in freq.iter().enumerate() {
            let expected = values[k] / 55.0;
            assert!((f - expected).abs() < 0.01, "leaf {k}: got {f}");
        }
    }

    #[test]
    fn sample_grouped_touches_at_most_k_blocks() {
        let mut tree = Tree::new(100);
        let values: Vec<f64> = (0..100).map(|i| f64::from(i % 7 + 1)).collect();
        tree.update(&(0..100).collect::<Vec<i64>>(), &values)
            .unwrap();
        let mut out = vec![0i64; 50];

        for (groups, group_size) in [(1usize, 8u32), (3, 8), (2, 16)] {
            for seed in 0..200 {
                tree.sample_grouped(&mut Rng::new(seed), groups, group_size, &mut out)
                    .unwrap();

                let mut blocks: Vec<i64> = out.iter().map(|e| e / i64::from(group_size)).collect();
                blocks.sort_unstable();
                blocks.dedup();
                assert!(
                    blocks.len() <= groups,
                    "({groups}, {group_size}) seed {seed}: {blocks:?}"
                );
            }
        }
    }

    #[test]
    fn sample_grouped_block_at_least_tree_size_is_the_root_block() {
        let mut tree = Tree::new(8);
        tree.update(&[1, 4, 6], &[1.0, 2.0, 3.0]).unwrap();
        let mut whole = [0i64; 64];
        let mut oversized = [0i64; 64];

        tree.sample_grouped(&mut Rng::new(3), 1, 8, &mut whole)
            .unwrap();
        tree.sample_grouped(&mut Rng::new(3), 1, 1 << 20, &mut oversized)
            .unwrap();

        assert_eq!(whole, oversized);
    }

    #[test]
    fn sample_grouped_never_draws_zero_mass_blocks_or_zero_weight_leaves() {
        let mut tree = Tree::new(16);
        tree.update(&[2, 3, 12], &[1.0, 2.0, 3.0]).unwrap();
        let mut out = [0i64; 32];

        for seed in 0..500 {
            tree.sample_grouped(&mut Rng::new(seed), 4, 4, &mut out)
                .unwrap();

            assert!(
                out.iter().all(|e| [2, 3, 12].contains(e)),
                "seed {seed}: {out:?}"
            );
        }
    }

    #[test]
    fn sample_grouped_rejects_zero_groups_and_non_power_of_two_block_sizes() {
        let mut tree = Tree::new(8);
        tree.update(&[0], &[1.0]).unwrap();
        let mut out = [-7i64; 4];

        for (groups, group_size) in [(0usize, 4u32), (2, 0), (2, 3), (2, 6)] {
            let err = tree
                .sample_grouped(&mut Rng::new(1), groups, group_size, &mut out)
                .unwrap_err();

            assert!(
                matches!(err, TreeError::InvalidGroups { .. }),
                "({groups}, {group_size}): {err:?}"
            );
        }
        assert_eq!(out, [-7; 4]);
    }

    #[test]
    fn sample_grouped_without_draws_succeeds_and_without_mass_errors() {
        let mut rng = Rng::new(1);
        let mut out = [-7i64; 4];

        assert_eq!(
            Tree::empty().sample_grouped(&mut rng, 2, 4, &mut []),
            Ok(())
        );
        assert_eq!(Tree::new(5).sample_grouped(&mut rng, 2, 4, &mut []), Ok(()));
        for tree in [Tree::empty(), Tree::new(5)] {
            assert_eq!(
                tree.sample_grouped(&mut rng, 2, 4, &mut out),
                Err(TreeError::EmptyDistribution)
            );
        }
        assert_eq!(out, [-7; 4]);
    }

    #[test]
    fn sample_grouped_on_non_power_of_two_size_stays_in_range_and_within_k_blocks() {
        let mut tree = Tree::new(1000);
        tree.update(&(0..1000).collect::<Vec<i64>>(), &[1.0; 1000])
            .unwrap();
        let mut out = vec![0i64; 256];

        for seed in 0..20 {
            tree.sample_grouped(&mut Rng::new(seed), 4, 64, &mut out)
                .unwrap();

            assert!(out.iter().all(|e| (0..1000).contains(e)), "seed {seed}");
            let mut blocks: Vec<i64> = out.iter().map(|e| e / 64).collect();
            blocks.sort_unstable();
            blocks.dedup();
            assert!(blocks.len() <= 4, "seed {seed}: {blocks:?}");
        }
    }

    proptest! {
        #[test]
        fn samples_land_on_positive_leaves(
            (size, ops) in ops(),
            seed in any::<u64>(),
            n in 0usize..=64,
        ) {
            let (tree, _) = build(size, &ops);
            prop_assume!(tree.total() > 0.0);

            type Sampler = fn(&Tree, &mut Rng, &mut [i64]) -> Result<(), TreeError>;
            let samplers: [Sampler; 2] = [Tree::sample, Tree::stratified_sample];
            for sampler in samplers {
                let mut out = vec![-1i64; n];
                sampler(&tree, &mut Rng::new(seed), &mut out).unwrap();

                for idx in out {
                    prop_assert!((0..size as i64).contains(&idx));
                    prop_assert!(tree.get_value(idx).unwrap() > 0.0);
                }
            }
        }
    }

    proptest! {
        #[test]
        fn internal_nodes_are_exact_child_sums_and_unscaled_leaves_hold_last_write(
            (size, ops) in ops(),
        ) {
            let (tree, leaves) = build(size, &ops);

            for i in 1..tree.total_size as usize {
                prop_assert_eq!(tree.data[i], tree.data[2 * i] + tree.data[2 * i + 1]);
            }

            prop_assert_eq!(tree.scale, 1.0);
            prop_assert_eq!(leaf_slice(&tree).to_vec(), leaves);
        }

        #[test]
        fn total_matches_sum_of_leaves(
            (size, ops) in ops(),
        ) {
            let (tree, _) = build(size, &ops);
            let total = tree.total();

            prop_assert_eq!(total, tree.data[1]);
            let sum: f64 = leaf_slice(&tree).iter().sum();
            let diff = (total - sum).abs();
            prop_assert!(diff <= 1e-12 || diff <= 1e-9 * sum.abs());
        }

        #[test]
        fn query_returns_in_range_positive_leaves(
            (size, ops) in ops(),
            fractions in vec(0.0..1.0f64, 0..=64),
        ) {
            let (tree, _) = build(size, &ops);
            let total = tree.total();
            prop_assume!(total > 0.0);

            let mut values: Vec<f64> = fractions.iter().map(|f| f * total).collect();
            values.push(0.0);
            values.push(total);
            let mut out = vec![0i64; values.len()];
            tree.query(&values, &mut out);

            for idx in out {
                prop_assert!((0..size as i64).contains(&idx));
                prop_assert!(tree.get_value(idx).unwrap() > 0.0);
            }
        }

        #[test]
        fn update_is_atomic_on_invalid_pair(
            (size, ops) in ops(),
            batch in vec((0..2048i64, weight()), 0..=16),
            position in any::<prop::sample::Index>(),
            defect in 0..4u8,
        ) {
            let (mut tree, _) = build(size, &ops);
            let before = leaf_slice(&tree).to_vec();

            let mut pairs: Vec<(i64, f64)> = batch
                .into_iter()
                .map(|(idx, w)| (idx % size as i64, w))
                .collect();
            let (bad_idx, bad_w) = match defect {
                0 => (size as i64 + 1, 1.0),
                1 => (-1, 1.0),
                2 => (0, f64::NAN),
                _ => (0, -1e-9),
            };
            pairs.insert(position.index(pairs.len() + 1), (bad_idx, bad_w));

            let (idxs, values): (Vec<i64>, Vec<f64>) = pairs.into_iter().unzip();
            let err = tree.update(&idxs, &values).unwrap_err();

            let kind_ok = match defect {
                0 | 1 => matches!(err, TreeError::IndexOutOfBounds { .. }),
                2 => matches!(err, TreeError::NonFiniteWeight { .. }),
                _ => matches!(err, TreeError::NegativeWeight { .. }),
            };
            prop_assert!(kind_ok, "unexpected error {err:?} for defect {defect}");
            prop_assert_eq!(leaf_slice(&tree).to_vec(), before);
        }
    }

    #[derive(Debug, Clone)]
    enum ScaleOp {
        Write(i64, f64),
        Scale(f64),
    }

    fn scale_factor() -> impl Strategy<Value = f64> {
        prop_oneof![
            8 => 0.5..=1.5f64,
            1 => Just(1e-60),
            1 => Just(1e60),
        ]
    }

    fn scale_ops(size: u32) -> impl Strategy<Value = Vec<ScaleOp>> {
        let op = prop_oneof![
            3 => pair(size).prop_map(|(idx, w)| ScaleOp::Write(idx, w)),
            1 => scale_factor().prop_map(ScaleOp::Scale),
        ];
        vec(op, 0..=200)
    }

    fn approx_eq(actual: f64, expected: f64) -> bool {
        (actual - expected).abs() <= (1e-9 * expected.abs()).max(1e-300)
    }

    proptest! {
        #[test]
        fn scaled_weights_match_model_and_query_stays_positive(
            (size, ops) in (1u32..=64).prop_flat_map(|size| (Just(size), scale_ops(size))),
        ) {
            let mut tree = Tree::new(size);
            let mut model = vec![0.0; size as usize];
            for op in &ops {
                match op {
                    ScaleOp::Write(idx, w) => {
                        tree.update_single(*idx, *w).unwrap();
                        model[*idx as usize] = *w;
                    }
                    ScaleOp::Scale(factor) => {
                        tree.scale(*factor).unwrap();
                        let before = model.clone();
                        for w in &mut model {
                            *w *= factor;
                        }
                        // Past the normal f64 range the true weight has no faithful value to compare against.
                        prop_assume!(before.iter().zip(&model).all(|(b, a)| *b == 0.0 || a.is_normal()));
                    }
                }
            }

            for (k, expected) in model.iter().enumerate() {
                let actual = tree.get_value(k as i64).unwrap();
                prop_assert!(approx_eq(actual, *expected), "leaf {k}: got {actual}, expected {expected}");
            }
            let expected_total: f64 = model.iter().sum();
            prop_assert!(approx_eq(tree.total(), expected_total), "total: got {}, expected {expected_total}", tree.total());

            let total = tree.total();
            if total > 0.0 {
                let values: Vec<f64> = (0..=8).map(|i| total * i as f64 / 8.0).collect();
                let mut out = vec![0i64; values.len()];
                tree.query(&values, &mut out);
                for idx in out {
                    prop_assert!((0..size as i64).contains(&idx));
                    prop_assert!(model[idx as usize] > 0.0);
                }
            }
        }
    }
}
