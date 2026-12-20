# discrete dists

[![CodSpeed](https://img.shields.io/endpoint?url=https://codspeed.io/badge.json)](https://app.codspeed.io/andnp/discrete-dists?utm_source=badge)

Simple utilities for defining complex distributions over discrete elements.
Backed by a fast sum-tree implementation written in Rust.


## Getting Started

```bash
pip install discrete-dists
```

The formal API behavior is documented in [`SEMANTICS.md`](./SEMANTICS.md).

## When to use which distribution

- `Uniform`: sample evenly from a fixed interval `[lo, hi)`.
- `Proportional`: sample discrete elements proportionally to per-element nonnegative weights.
- `Categorical`: convenience wrapper around `Proportional` using standard probability terminology.
- `MixtureDistribution`: blend multiple sub-distributions with mixture weights.
- `WindowMixture`: weight elements by how long ago they were stamped, with age windows and optional half-life decay.

## API
### Rng
Sampling methods take a seeded `Rng` rather than a numpy `Generator`; the same seed reproduces the same draws.
Where you previously passed a numpy `Generator`, pass `Rng(seed)` instead.

```python
from discrete_dists import Rng

rng = Rng(0)
```

### Uniform Distribution
A Rust-backed uniform distribution, conforming to the `Distribution` API defined in this library.
This wrapper additionally introduces importance sampling ratio calculations, sampling without replacement, and stratified sampling.

```python
from discrete_dists import Rng
from discrete_dists.uniform import Uniform

rng = Rng(0)

u = Uniform(100)

# sampling
print(u.sample(rng, 10))
print(u.stratified_sample(rng, 10))
print(u.sample_without_replacement(rng, 10))

# importance sampling ratio
other = Uniform(10)

items = [0, 3, 8]
isrs = u.isr(other, items)

# out-of-support probabilities are zero
print(u.probs([-1, 0, 99, 100]))

# updating the support
u.update_single(150)
```

### Proportional Distribution
Sample proportional to a list of values.

```python
from discrete_dists.proportional import Proportional
from discrete_dists.categorical import Categorical

p = Proportional(5)

# set the values to sample proportional to
p.update(idxs=[0, 2], values=[1, 2])
# approximately 33% of values are 0, and 66% are 2
print(p.sample(rng, 10000))

p.update(idxs=[1], values=[2])
# approximately 20% are 0, 40% are 1, and 40% are 2
print(p.sample(rng, 10000))

# standard alias if you prefer probability terminology
c = Categorical(5)
```

### Mixture Distribution
Mix together arbitrary distributions with arbitrary supports.

```python
from discrete_dists.proportional import Proportional
from discrete_dists.uniform import Uniform
from discrete_dists.mixture import MixtureDistribution, SubDistribution

prop = Proportional(100)
m = MixtureDistribution([
    SubDistribution(d=prop, p=0.2),
    SubDistribution(d=Uniform(10), p=0.8),
])

prop.update(idxs=np.arange(100), values=100-np.arange(100))

print(m.sample(rng, 10000))
```

Mixtures ignore defunct children when computing probabilities and samples.

### Window Mixture
Weight elements by how long ago they were stamped. Stamps and the cursor can live on any monotone axis, such as step counts. Set `half_life` on a `Window` to decay weights by `0.5 ** (age / half_life)` inside that window.

```python
import numpy as np
from discrete_dists import Rng, Window, WindowMixture

rng = Rng(0)
m = WindowMixture(10_000, [Window(0, 1000, p=0.75), Window(1000, np.inf, p=0.25)])

# each event is stamped with the step it arrived at
for step in range(5000):
    m.advance(step)
    m.insert([step], [step], [1.0])

# about 75% of draws come from the last 1000 steps, 25% from older events
print(m.sample(rng, 100))
```

`update` changes an element's weight but keeps its stamp, so the element still leaves its window on schedule. `weights` reads the undecayed weights back, and `masses` gives the decayed total per window at the cursor. A `WindowMixture` can also be a `SubDistribution` of a `MixtureDistribution`, for example to blend a base channel with a boundary channel.

```python
m.update([4999], [2.0])   # keeps step 4999's stamp
m.weights([4999])         # array([2.])
m.masses                  # decayed weight per window
```

By default each window draws its fixed share `p`. Pass `share=` to scale shares by each window's member count `n`; shares are always renormalized over the windows that hold weight.

| Rule | Share of a window |
| --- | --- |
| `Fixed()` | `p` |
| `CappedByUniform()` | `min(p, n / N)` over the `N` members of all windows; the freed share goes to the other windows in proportion to `p` |
| `Ramp(min_count)` | `p * min(1, n / min_count)`, a cold-start ramp for sparse windows |
| `Power(alpha)` | `p * n ** alpha`, from `p` at `alpha = 0` to proportional to `n` at `alpha = 1` |
| `FloorFirst()` | `max(p, n / N)` for the first window; the others split the rest in proportion to `p` |

```python
from discrete_dists import CappedByUniform

m = WindowMixture(10_000, [Window(0, 1000, p=0.75), Window(1000, np.inf, p=0.25)], share=CappedByUniform())
m.shares                  # current share of each window
```

With two windows `CappedByUniform` is always uniform: whichever window is capped, the other takes the rest. For a recency floor use `FloorFirst` with the recent window first. It draws uniformly while the recent window holds more than `p` of the members, then holds the recent window at `p`:

```python
from discrete_dists import FloorFirst

m = WindowMixture(10_000, [Window(0, 120, p=0.25), Window(120, np.inf, p=0.75)], share=FloorFirst())
```

## Edge cases and contracts

- `probs()` returns `0` outside support.
- `sample_without_replacement()` returns exactly `n` unique elements or raises `ValueError`.
- `isr()` may return `inf` or `nan` when supports do not overlap.
- `Proportional.update_support()` supports same-width shifts and widening that fully contains the old support.

## Performance notes

- The Rust-backed sum tree powers `Proportional`/`Categorical` operations.
- Core update/query paths use a flat tree layout and release the GIL in hot paths.
- In the current test benchmark on this branch, SumTree update and sample paths improved substantially compared with the earlier layered implementation.
