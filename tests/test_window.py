import pickle
from pathlib import Path

import numpy as np
import pytest

from discrete_dists import (
    CappedByUniform,
    Fixed,
    FloorFirst,
    Power,
    Ramp,
    Rng,
    ShareRule,
    Window,
    WindowMixture,
)


def test_element_moves_to_next_window_when_cursor_crosses_boundary():
    m = WindowMixture(4, [Window(0, 10, p=0.5), Window(10, np.inf, p=0.5)])
    m.insert([0], [0.0], [1.0])

    m.advance(9.5)
    assert m.counts == [1, 0]

    m.advance(10.0)
    assert m.counts == [0, 1]


def test_decaying_probs_follow_half_life():
    m = WindowMixture(3, [Window(half_life=2.0)], cursor=5.0)
    m.insert([0, 1, 2], [0.0, 1.0, 3.0], [1.0, 2.0, 0.5])

    ages = 5.0 - np.array([0.0, 1.0, 3.0])
    expected = np.array([1.0, 2.0, 0.5]) * 0.5 ** (ages / 2.0)
    np.testing.assert_allclose(m.probs(np.array([0, 1, 2])), expected / expected.sum(), rtol=1e-12)


def test_probs_follow_window_shares_and_empty_window_hands_its_share_over():
    m = WindowMixture(4, [Window(0, 10, p=0.75), Window(10, np.inf, p=0.25)])
    m.insert([0], [0.0], [1.0])
    m.insert([1, 2, 3], [-10.0, -10.0, -10.0], [1.0, 1.0, 1.0])

    np.testing.assert_allclose(m.probs(np.array([0, 1, 2, 3])), [0.75, 0.25 / 3, 0.25 / 3, 0.25 / 3])

    m.remove([0])
    np.testing.assert_allclose(m.probs(np.array([0, 1, 2, 3])), [0.0, 1 / 3, 1 / 3, 1 / 3])


def test_update_keeps_stamp_so_element_still_crosses_on_time():
    m = WindowMixture(2, [Window(0, 10, p=0.5), Window(10, np.inf, p=0.5)])
    m.insert([0, 1], [0.0, 0.0], [1.0, 1.0])

    m.advance(5.0)
    m.update([0], [3.0])
    np.testing.assert_allclose(m.probs(np.array([0, 1])), [0.75, 0.25])

    m.advance(10.0)
    assert m.counts == [0, 2]


def test_decaying_update_weighs_element_by_its_decayed_weight():
    m = WindowMixture(2, [Window(half_life=2.0)], cursor=4.0)
    m.insert([0, 1], [0.0, 4.0], [1.0, 1.0])

    m.update([0], [8.0])
    np.testing.assert_allclose(m.probs(np.array([0, 1])), [2 / 3, 1 / 3], rtol=1e-12)


def test_update_and_weights_ignore_elements_not_inserted():
    m = WindowMixture(2, [Window()])
    m.insert([0], [0.0], [1.0])
    m.remove([0])

    m.update([0, 1], [2.0, 2.0])
    assert m.weights([0, 1]).tolist() == [0.0, 0.0]
    assert m.counts == [0]
    assert m.is_defunct


def test_weights_round_trip_through_pickle():
    m = WindowMixture(3, [Window(half_life=2.0)])
    m.insert([0, 1, 2], [0.0, 1.0, 2.0], [1.0, 2.0, 3.0])
    m.update([1], [5.0])

    restored = pickle.loads(pickle.dumps(m))
    np.testing.assert_array_equal(restored.weights([0, 1, 2]), [1.0, 5.0, 3.0])


def test_update_rejects_negative_weight_and_out_of_range_element():
    m = WindowMixture(2, [Window()])
    m.insert([0], [0.0], [1.0])

    with pytest.raises(ValueError):
        m.update([0], [-1.0])
    with pytest.raises(IndexError):
        m.update([2], [1.0])
    np.testing.assert_array_equal(m.weights([0]), [1.0])


def test_masses_decay_with_cursor():
    m = WindowMixture(2, [Window(half_life=2.0)])
    m.insert([0], [0.0], [4.0])
    assert m.masses == [4.0]

    m.advance(2.0)
    np.testing.assert_allclose(m.masses, [2.0])


def test_masses_have_one_entry_per_window():
    m = WindowMixture(2, [Window(0, 10, p=0.5), Window(10, np.inf, p=0.5)])
    m.insert([0], [0.0], [1.0])
    m.advance(10.0)

    assert m.masses == [0.0, 1.0]


def test_sampling_empty_mixture_raises_value_error():
    m = WindowMixture(4, [Window(0, 10)])
    assert m.is_defunct

    with pytest.raises(ValueError):
        m.sample(Rng(0), 3)


def test_invalid_window_raises_value_error():
    with pytest.raises(ValueError):
        WindowMixture(4, [Window(5, 5)])


def test_pickle_round_trip_preserves_probs_and_later_advances():
    m = WindowMixture(4, [Window(0, 10, p=0.5), Window(10, np.inf, p=0.5)])
    m.insert([0, 1], [0.0, 3.0], [1.0, 2.0])
    restored = pickle.loads(pickle.dumps(m))
    elements = np.array([0, 1, 2, 3])
    np.testing.assert_allclose(restored.probs(elements), m.probs(elements))

    m.advance(12.0)
    restored.advance(12.0)

    assert restored.counts == m.counts
    np.testing.assert_allclose(restored.probs(elements), m.probs(elements))


def test_seeded_sampling_is_reproducible():
    m = WindowMixture(4, [Window(0, 10, p=0.5), Window(10, np.inf, p=0.5)])
    m.insert([0, 1, 2, 3], [0.0, 0.0, -10.0, -10.0], [1.0, 2.0, 1.0, 1.0])

    np.testing.assert_array_equal(m.sample(Rng(7), 50), m.sample(Rng(7), 50))


# Share rules


def _one_and_three(share: ShareRule):
    m = WindowMixture(4, [Window(0, 10, p=0.75), Window(10, np.inf, p=0.25)], share=share)
    m.insert([0, 1, 2, 3], [0.0, -10.0, -10.0, -10.0], [1.0, 1.0, 1.0, 1.0])
    return m


def test_fixed_share_is_the_default():
    """
    Without a rule each window draws its `p`, whatever its member count.
    """
    m = _one_and_three(Fixed())

    assert WindowMixture(1, [Window()]).share == Fixed()
    assert np.allclose(m.shares, [0.75, 0.25])
    assert np.allclose(m.probs(np.arange(4)), [0.75, 0.25 / 3, 0.25 / 3, 0.25 / 3])


@pytest.mark.parametrize(
    ("share", "expected"),
    [
        (CappedByUniform(), [0.25, 0.75]),
        (Ramp(2.0), [0.375 / 0.625, 0.25 / 0.625]),
        (Power(0.0), [0.75, 0.25]),
        (Power(1.0), [0.5, 0.5]),
    ],
)
def test_count_aware_rules_set_window_shares(share: ShareRule, expected: list[float]):
    """
    A one-member window with p = 0.75 beside a three-member window with p = 0.25:
    capping drops the small window to uniform, the ramp halves it,
    and Power moves from the fixed shares to shares weighted by count.
    """
    m = _one_and_three(share)

    assert m.share == share
    assert np.allclose(m.shares, expected)
    assert np.allclose(m.probs(np.arange(4)), [expected[0]] + [expected[1] / 3] * 3)


def test_capped_by_uniform_takes_share_back_as_window_fills():
    """
    Once a window holds at least `p` of the members, it draws exactly `p` again.
    """
    m = WindowMixture(8, [Window(0, 10, p=0.5), Window(10, np.inf, p=0.5)], share=CappedByUniform())
    m.insert([0, 1, 2, 3], [-10.0] * 4, [1.0] * 4)
    m.insert([4], [0.0], [1.0])
    assert np.allclose(m.shares, [0.2, 0.8])

    m.insert([5, 6, 7], [0.0] * 3, [1.0] * 3)
    assert np.allclose(m.shares, [0.5, 0.5])


def _recent_and_old(n_old: int):
    m = WindowMixture(
        120 + n_old,
        [Window(0, 120, p=0.25), Window(120, np.inf, p=0.75)],
        share=FloorFirst(),
    )
    m.insert(np.arange(120), np.zeros(120), np.ones(120))
    m.insert(np.arange(120, 120 + n_old), np.full(n_old, -120.0), np.ones(n_old))
    return m


def test_floor_first_stays_uniform_while_recent_window_exceeds_its_share():
    """
    With 120 of 250 members recent, the recent window's uniform share 0.48 beats its
    target 0.25, so every member is drawn alike.
    """
    m = _recent_and_old(130)

    assert m.share == FloorFirst()
    assert np.allclose(m.shares, [0.48, 0.52])
    assert np.allclose(m.probs(np.arange(250)), 1 / 250)


def test_floor_first_holds_recent_window_at_its_share_once_outgrown():
    """
    With 120 of 2500 members recent, the recent window keeps its 0.25 target, so each
    recent member is drawn about 6.6 times as often as each old one.
    """
    m = _recent_and_old(2380)

    assert m.shares == [0.25, 0.75]
    probs = m.probs(np.array([0, 2499]))
    assert np.allclose(probs, [0.25 / 120, 0.75 / 2380])
    assert np.isclose(probs[0] / probs[1], 6.61, atol=0.01)


def test_ramp_draws_match_probs():
    """
    Sampling uses the same count-aware shares that `probs` reports.
    """
    m = _one_and_three(Ramp(2.0))

    draws = m.sample(Rng(3), 40_000)
    freq = np.bincount(draws, minlength=4) / len(draws)
    assert np.allclose(freq, m.probs(np.arange(4)), atol=0.01)


@pytest.mark.parametrize("share", [Ramp(0.0), Ramp(np.inf), Power(-0.5), Power(1.5)])
def test_invalid_share_parameters_raise_value_error(share: ShareRule):
    """
    Ramp needs a finite positive min_count and Power an alpha in [0, 1].
    """
    with pytest.raises(ValueError):
        WindowMixture(4, [Window()], share=share)


def test_share_rule_round_trips_through_pickle():
    """
    A pickled mixture keeps its rule and the shares it gives.
    """
    m = _one_and_three(Ramp(2.0))

    restored = pickle.loads(pickle.dumps(m))
    assert restored.share == Ramp(2.0)
    assert np.allclose(restored.probs(np.arange(4)), m.probs(np.arange(4)))


def test_pickle_from_v2_1_0_loads_and_advances():
    """
    Pickles written by the released 2.1.0 wheel must keep loading after the
    state gains fields, with the fixed shares they were written under; the
    fixture pins the bytes a real 2.1.0 install writes.
    """
    path = Path(__file__).parent / "fixtures" / "window_mixture_v2_1_0.pkl"
    with open(path, "rb") as f:
        m = pickle.load(f)

    assert m.share == Fixed()
    assert m.counts == [1, 2]
    decayed = np.array([2.0 * 0.5**2, 4.0 * 0.5**3])
    assert np.allclose(m.probs(np.arange(4)), [0.75, *(0.25 * decayed / decayed.sum()), 0.0])

    m.advance(10.0)
    assert m.counts == [0, 3]


def test_pickle_from_v2_2_0_keeps_its_share_rule():
    """
    Pickles written by the released 2.2.0 wheel must keep their rule as later rules are
    appended; the fixture pins the bytes a real 2.2.0 install writes under Power(0.5).
    """
    path = Path(__file__).parent / "fixtures" / "window_mixture_v2_2_0.pkl"
    with open(path, "rb") as f:
        m = pickle.load(f)

    assert m.share == Power(0.5)
    recent, old = 0.75, 0.25 * np.sqrt(2)
    expected = [recent, old / 2, old / 2, 0.0]
    assert np.allclose(m.probs(np.arange(4)), np.array(expected) / (recent + old))
