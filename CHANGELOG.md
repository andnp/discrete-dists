## 2.3.0 (2026-12-20)

### Feat

- **window**: expose FloorFirst in Python
- **window**: add FloorFirst share rule

## 2.2.0 (2026-12-20)

### Feat

- **window**: expose share rules in Python
- **bindings**: accept a share rule in WindowMixture
- **window**: report effective window shares
- **window**: add CappedByUniform share rule
- **window**: add Ramp and Power share rules
- **window**: store a ShareRule on WindowMixture

### Refactor

- **window**: weigh mixture parts by raw_shares

## 2.1.0 (2026-12-19)

### Feat

- **bindings**: allow WindowMixture in MixtureDistribution
- **bindings**: expose WindowMixture.masses to Python
- **bindings**: expose WindowMixture.weights to Python
- **bindings**: expose WindowMixture.update to Python
- **core**: report each window's decayed mass
- **core**: read window element weights
- **core**: reweight window elements without restamping

### Refactor

- **core**: stamp uninserted window elements with NaN

## 2.0.0 (2026-10-18)

### BREAKING CHANGE

- MixtureDistribution only accepts Uniform and Proportional (including Categorical) parts.
Co-Authored-By: Claude Haiku 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01Ca616ozgHNvyKXy12ViPUj
- sampling methods take a `discrete_dists.Rng` instead of a numpy Generator.
Co-Authored-By: Claude Haiku 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01Ca616ozgHNvyKXy12ViPUj

### Feat

- **bindings**: expose grouped sampling to Python
- **core**: sample a batch from at most k groups
- **bindings**: expose WeightedReservoir to Python
- **core**: add a weighted reservoir
- **bindings**: allow Alias in MixtureDistribution
- **bindings**: expose Alias to Python
- **core**: add an alias table distribution
- **bindings**: expose Prioritized to Python
- **core**: add Prioritized with importance weights
- **core**: add a min/max segment tree
- **bindings**: allow UniformSet in MixtureDistribution
- **bindings**: expose UniformSet to Python
- **core**: add UniformSet with O(1) insert, remove, sample
- **bindings**: expose WindowMixture to Python
- **core**: decay window weights by half-life
- **core**: add WindowMixture over flat age windows
- **bindings**: back MixtureDistribution with Rust
- **bindings**: back Uniform, Proportional with Rust sampling
- **bindings**: expose the RNG to Python
- **core**: sample exactly without replacement
- **core**: add a mixture over distributions
- **core**: add Uniform, Proportional distributions
- **core**: sample from the tree
- **core**: add a seedable sampling RNG

### Fix

- **bindings**: reject non-integer element arrays

### Refactor

- **core**: let Proportional borrow its tree

### Perf

- **bindings**: keep error conversion out of hot paths
- **core**: update Proportional without collecting offsets
- **core**: validate tree updates without allocating
- **bindings**: update Proportional in one Rust call
- **bindings**: compute Uniform probs in Rust
- **bindings**: compute Proportional probs in Rust

## 1.4.0 (2026-10-18)

### Feat

- **sumtree**: expose scale to Python
- **core**: add O(1) global scale

### Refactor

- **core**: serialize the tree through a wire format

### Perf

- **core**: skip bounds checks in the hot loops
- **build**: enable fat LTO for release builds
- **core**: store the tree as a flat heap

## 1.3.0 (2026-10-18)

### Feat

- **bindings**: declare the extension safe without the GIL

### Fix

- **release**: sync uv.lock in the tag repair step
- **release**: keep uv.lock in step with version bumps

## 1.2.4 (2026-10-18)

### Refactor

- **core**: move tree logic into a pyo3-free crate
- **sumtree**: separate tree logic from pyo3 bindings
- **sumtree**: drop a needless borrow in pickle encoding

## 1.2.3 (2026-10-18)

### Fix

- **ci**: give each job its own uv cache key

## 1.2.2 (2026-10-18)

### Fix

- **distribution**: keep without-replacement samples in draw order
- **sumtree**: raise ValueError on corrupt pickle state
- **uniform**: allow stratified samples wider than the support
- **sumtree**: never return zero-weight leaves from query
- **sumtree**: recompute ancestors from children on update
- **release**: sync Cargo.lock in the tag repair step
- **release**: keep Cargo.lock in step with version bumps

## 1.2.1 (2026-03-10)

### Feat

- export public api and categorical
- allow widening proportional support
- add mixture defunct property

### Fix

- **ci**: bump tags to match current repo state
- repair orphaned release tags
- harden tag workflow release flow
- add cheap sumtree safety checks
- harden sumtree bounds and batch validation
- tighten sampling without replacement
- return zero outside proportional support
- reject sampling from all-defunct mixtures
- make uniform probabilities support-aware
- reweight defunct children in mixture probs

### Perf

- vectorize stratified sampling
- add contiguous sumtree query fast path
- trim sumtree query bounds overhead
- add low-risk sumtree improvements

## 1.1.2 (2025-03-17)

### Fix

- move to new bincode API

## 1.1.1 (2025-01-28)

### Fix

- add special case handling for proportional and uniform dists

## 1.1.0 (2025-01-28)

### Feat

- allow sampling from mixture dist with defunct subdists

### Fix

- heavily simplify required interface for distribution

## 1.0.3 (2025-01-26)

### Fix

- fix uniform idx updating semantics

## 1.0.2 (2025-01-26)

### Fix

- ensure updating uniform support is right inclusive

## 1.0.1 (2025-01-26)

### Fix

- scale stratification buckets to total size of sumtree

## 1.0.0 (2025-01-24)

### BREAKING CHANGE

- change the external API to use the term `elements`
when referring to things in the support of the distribution.
- technically this isn't a strict breaking change (it is
fully backwards compatible); however the intended semantics of the
library's usage are changing in this commit, plus we _want_ to move to
v1, so it seems appropriate.

### Feat

- add public facing methods to change dist support
- allow proportional dist to have shifted support
- define uniform distributions as having lo and hi support bounds

### Fix

- convert set to intermediate list before making array

### Refactor

- change idxs -> elements

## 0.2.3 (2025-01-23)

### Fix

- dont skip release if tag was successfully run

## 0.2.2 (2025-01-23)

### Fix

- use first build for release immediately following tagging

## 0.2.1 (2025-01-23)

### Fix

- include more project metadata in pyproject.toml

## 0.2.0 (2025-01-23)

### Feat

- allow updating uniform distribution support with single arg

## 0.1.2 (2025-01-23)

### Fix

- distribute rust sumtree pyi type stubs

## 0.1.1 (2025-01-23)

### Fix

- convert to vec intermediate rep to resolve to_pyarray not found error
- breaking ordering semantics of sample

## 0.1.0 (2025-01-23)

### Feat

- build base distribution types
- migrate sumtree from replaytables

### Fix

- checkout code in order to tag
- automate tagging and publishing

### Refactor

- migrate from multi-dim sumtree -> single-dim
