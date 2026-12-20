import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np

from discrete_dists._elements import as_elements
from discrete_dists.distribution import Distribution
from discrete_dists.rust import Rng
from discrete_dists.rust import WindowMixture as _RustWindowMixture


@dataclass(frozen=True)
class Window:
    """
    Elements whose age (`cursor - stamp`) lies in `[min_age, max_age)`.
    With `half_life` set, an element's weight decays as `0.5 ** (age / half_life)`.
    """
    min_age: float = 0.0
    max_age: float = math.inf
    p: float = 1.0
    half_life: float | None = None


@dataclass(frozen=True)
class Fixed:
    """Each window draws its share `p`."""


@dataclass(frozen=True)
class CappedByUniform:
    """
    A window draws `min(p, n / N)`, with `n` its members and `N` the members of all windows;
    the share freed by the cap goes to the other windows in proportion to `p`.
    """


@dataclass(frozen=True)
class Ramp:
    """A window draws `p * min(1, n / min_count)`, ramping up as it fills."""
    min_count: float


@dataclass(frozen=True)
class Power:
    """A window draws `p * n ** alpha`: `p` at `alpha = 0`, proportional to `n` at `alpha = 1`."""
    alpha: float


@dataclass(frozen=True)
class FloorFirst:
    """
    The first window draws `max(p, n / N)`, with `n` its members and `N` the members of all windows;
    the other windows split the rest in proportion to `p`.
    """


ShareRule = Fixed | CappedByUniform | Ramp | Power | FloorFirst


def _share_spec(share: ShareRule):
    match share:
        case Fixed():
            return ("fixed", 0.0)
        case CappedByUniform():
            return ("capped_by_uniform", 0.0)
        case Ramp(min_count):
            return ("ramp", float(min_count))
        case Power(alpha):
            return ("power", float(alpha))
        case FloorFirst():
            return ("floor_first", 0.0)


def _share_rule(kind: str, x: float) -> ShareRule:
    if kind == "capped_by_uniform":
        return CappedByUniform()
    if kind == "ramp":
        return Ramp(x)
    if kind == "power":
        return Power(x)
    if kind == "floor_first":
        return FloorFirst()
    return Fixed()


class WindowMixture(Distribution):
    """
    Weights elements by how long ago they were stamped.

    Stamps and the cursor live on any monotone axis (seconds, steps, ...).
    Advancing the cursor moves elements between windows in Rust.
    `share` sets how each window's `p` and member count become its share of the draws.
    """
    def __init__(
        self,
        size: int,
        windows: Sequence[Window],
        cursor: float = 0.0,
        share: ShareRule = Fixed(),
    ):
        super().__init__()

        self._inner = _RustWindowMixture(
            size,
            [(w.min_age, w.max_age, w.half_life, w.p) for w in windows],
            cursor,
            _share_spec(share),
        )

    @property
    def cursor(self) -> float:
        return self._inner.cursor

    @property
    def counts(self) -> list[int]:
        """Number of elements currently in each window."""
        return self._inner.counts

    @property
    def masses(self) -> list[float]:
        """Total weight in each window, decayed to the cursor."""
        return self._inner.masses

    @property
    def share(self) -> ShareRule:
        return _share_rule(*self._inner.share)

    @property
    def shares(self) -> list[float]:
        """Each window's share of the draws now; 0 for windows without weight."""
        return self._inner.shares

    @property
    def is_defunct(self) -> bool:
        return self._inner.is_defunct

    def insert(self, elements, stamps, weights) -> None:
        self._inner.insert(
            as_elements(elements),
            np.asarray(stamps, dtype=np.float64),
            np.asarray(weights, dtype=np.float64),
        )

    def remove(self, elements) -> None:
        self._inner.remove(as_elements(elements))

    def update(self, elements, weights) -> None:
        """Set the weights of inserted elements, keeping their stamps; elements not inserted are ignored."""
        self._inner.update(
            as_elements(elements),
            np.asarray(weights, dtype=np.float64),
        )

    def weights(self, elements) -> np.ndarray:
        """Undecayed weight of each element; 0 for elements not inserted."""
        return self._inner.weights(as_elements(elements))

    def advance(self, to: float) -> None:
        self._inner.advance(float(to))

    def probs(self, elements) -> np.ndarray:
        return self._inner.probs(as_elements(elements))

    def sample(self, rng: Rng, n: int) -> np.ndarray:
        return self._inner.sample(rng, n)

    def stratified_sample(self, rng: Rng, n: int) -> np.ndarray:
        return self._inner.stratified_sample(rng, n)

    def sample_without_replacement(self, rng: Rng, n: int) -> np.ndarray:
        return self._inner.sample_without_replacement(rng, n)
