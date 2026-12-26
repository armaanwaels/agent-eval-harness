"""Tests for agreement statistics: Cohen's kappa and a seeded bootstrap (slice 24).

The kappa values below were worked by hand; the working is in the comments.
They were also checked once against scikit-learn's `cohen_kappa_score` when
this slice was written (not a test dependency; see LOG.md, Dec 26, 2026).
"""

import json
import random
import re
from fractions import Fraction
from pathlib import Path

import pytest

from agent_eval_harness import stats
from agent_eval_harness.stats import (
    STATS_VERSION,
    WEIGHTS,
    bootstrap_kappa,
    cohen_kappa,
    cohen_kappa_fraction,
    confusion_matrix,
    observed_agreement,
    paired_bootstrap,
    percentile,
)


# The module


def test_version_and_weights():
    assert isinstance(STATS_VERSION, str) and STATS_VERSION
    assert WEIGHTS == ("none", "linear", "quadratic")


def test_module_text_has_no_long_dashes():
    text = Path(stats.__file__).read_text(encoding="utf-8")
    assert "\u2014" not in text and "\u2013" not in text


def test_module_uses_the_standard_library_only():
    text = Path(stats.__file__).read_text(encoding="utf-8")
    imports = re.findall(r"^\s*(?:import|from)\s+([\w.]+)", text, re.MULTILINE)
    allowed = {"__future__", "math", "random", "fractions", "collections.abc", "typing"}
    assert set(imports) <= allowed, imports


# Hand-worked examples


def _two_by_two(yy, yn, ny, nn):
    """Rater a and rater b as lists from the four cells of a 2 by 2 table."""
    a = ["yes"] * (yy + yn) + ["no"] * (ny + nn)
    b = ["yes"] * yy + ["no"] * yn + ["yes"] * ny + ["no"] * nn
    return a, b


def test_two_by_two_example_one():
    # 50 items: yes/yes 20, yes/no 5, no/yes 10, no/no 15.
    # Observed agreement (20 + 15) / 50 = 0.7.
    # a says yes 25 times, b 30 times: expected 0.5 * 0.6 + 0.5 * 0.4 = 0.5.
    # kappa = (0.7 - 0.5) / (1 - 0.5) = 0.4 = 2/5.
    a, b = _two_by_two(20, 5, 10, 15)
    assert cohen_kappa_fraction(a, b) == Fraction(2, 5)
    assert cohen_kappa(a, b) == pytest.approx(0.4)
    assert observed_agreement(a, b) == pytest.approx(0.7)


def test_two_by_two_example_two():
    # 100 items: 45, 15, 25, 15. Observed 0.6. a yes 60, b yes 70:
    # expected 0.6 * 0.7 + 0.4 * 0.3 = 0.54. kappa = 0.06 / 0.46 = 3/23.
    a, b = _two_by_two(45, 15, 25, 15)
    assert cohen_kappa_fraction(a, b) == Fraction(3, 23)


# Three categories, four items: a = 1 2 3 1, b = 1 3 3 2.
# Row totals (a): 2 1 1. Column totals (b): 1 1 2. n = 4.
# Unweighted: observed 2/4. Expected (2*1 + 1*1 + 1*2) / 16 = 5/16.
#   kappa = (1/2 - 5/16) / (11/16) = 3/11.
# Linear, weight |i - j|: observed disagreement 1 + 1 = 2.
#   Expected sum of r_i * c_j * |i - j| / n = 16 / 4 = 4. kappa = 1 - 2/4 = 1/2.
# Quadratic, weight (i - j)^2: observed 2. Expected 26 / 4.
#   kappa = 1 - 2 / (26/4) = 9/13.
A3 = [1, 2, 3, 1]
B3 = [1, 3, 3, 2]
CATS3 = [1, 2, 3]
HAND3 = {"none": Fraction(3, 11), "linear": Fraction(1, 2), "quadratic": Fraction(9, 13)}


@pytest.mark.parametrize("weights", WEIGHTS)
def test_three_category_example_by_hand(weights):
    got = cohen_kappa_fraction(A3, B3, weights=weights, categories=CATS3)
    assert got == HAND3[weights]
    assert cohen_kappa(A3, B3, weights=weights, categories=CATS3) == pytest.approx(float(HAND3[weights]))


def test_unweighted_kappa_needs_no_category_list():
    assert cohen_kappa_fraction(A3, B3) == Fraction(3, 11)


def test_confusion_matrix_rows_are_rater_a():
    assert confusion_matrix(A3, B3, categories=CATS3) == [[1, 1, 0], [0, 0, 1], [0, 0, 1]]


def test_confusion_matrix_without_categories_uses_first_seen_order():
    assert confusion_matrix(["b", "a"], ["a", "a"]) == [[0, 1], [0, 1]]


# Properties and edge cases


@pytest.mark.parametrize("weights", WEIGHTS)
def test_kappa_is_symmetric_in_the_raters(weights):
    assert cohen_kappa_fraction(A3, B3, weights=weights, categories=CATS3) == cohen_kappa_fraction(
        B3, A3, weights=weights, categories=CATS3
    )


@pytest.mark.parametrize("weights", WEIGHTS)
def test_perfect_agreement_is_one(weights):
    a = [1, 2, 3, 2, 1]
    assert cohen_kappa_fraction(a, list(a), weights=weights, categories=CATS3) == 1


@pytest.mark.parametrize("weights", WEIGHTS)
def test_full_swap_on_two_categories_is_minus_one(weights):
    # Observed agreement 0, expected 1/2: kappa = (0 - 1/2) / (1/2) = -1.
    assert cohen_kappa_fraction([1, 2], [2, 1], weights=weights, categories=[1, 2]) == -1


def test_one_constant_rater_gives_zero():
    # a always says 1. Observed = share of b saying 1 = expected, so kappa = 0.
    assert cohen_kappa_fraction([1, 1, 1, 1], [1, 2, 1, 3]) == 0


@pytest.mark.parametrize("weights", WEIGHTS)
def test_both_raters_constant_on_the_same_label_is_undefined(weights):
    assert cohen_kappa_fraction([2, 2, 2], [2, 2, 2], weights=weights, categories=CATS3) is None
    assert cohen_kappa([2, 2, 2], [2, 2, 2], weights=weights, categories=CATS3) is None


def test_a_single_item_is_undefined():
    assert cohen_kappa(["x"], ["x"]) is None


def test_both_constant_on_different_labels_is_zero_not_undefined():
    # Observed 0, expected 0 agreement: kappa = (0 - 0) / 1 = 0.
    assert cohen_kappa_fraction([1, 1], [2, 2]) == 0


@pytest.mark.parametrize("weights", WEIGHTS)
def test_an_unused_category_at_the_end_changes_nothing(weights):
    wide = [1, 2, 3, 4, 5]
    assert cohen_kappa_fraction(A3, B3, weights=weights, categories=wide) == HAND3[weights]


def test_unweighted_kappa_ignores_category_order():
    assert cohen_kappa_fraction(A3, B3, categories=[3, 1, 2]) == HAND3["none"]


@pytest.mark.parametrize("weights", ["linear", "quadratic"])
def test_weighted_kappa_follows_the_category_order(weights):
    # Reversing the scale keeps every distance; moving one category does not.
    assert cohen_kappa_fraction(A3, B3, weights=weights, categories=[3, 2, 1]) == HAND3[weights]
    assert cohen_kappa_fraction(A3, B3, weights=weights, categories=[2, 1, 3]) != HAND3[weights]


def test_string_labels_work_on_an_ordered_scale():
    scale = ["low", "mid", "high"]
    a = ["low", "mid", "high", "low"]
    b = ["low", "high", "high", "mid"]
    assert cohen_kappa_fraction(a, b, weights="linear", categories=scale) == Fraction(1, 2)


def test_float_result_is_the_fraction_as_a_float():
    for w in WEIGHTS:
        assert cohen_kappa(A3, B3, weights=w, categories=CATS3) == float(HAND3[w])


# Bad input


@pytest.mark.parametrize(
    "a, b, kwargs, message",
    [
        ([], [], {}, "no items"),
        ([1, 2], [1], {}, "same length"),
        ([1, 2], [1, 2], {"weights": "cubic"}, "weights"),
        ([1, 2], [1, 2], {"weights": None}, "weights"),
        ([1, 2], [1, 2], {"weights": "linear"}, "categories"),
        ([1, 2], [1, 2], {"weights": "quadratic"}, "categories"),
        ([1, 4], [1, 2], {"categories": [1, 2, 3]}, "not in categories"),
        ([1, 2], [1, 2], {"categories": [1, 2, 2]}, "repeated"),
        ([1, 2], [1, 2], {"categories": []}, "categories"),
        ([True, False], [True, True], {}, "bool"),
        ([1, 2], [1, True], {"categories": [1, 2]}, "bool"),
        ([float("nan"), 1.0], [1.0, 1.0], {}, "NaN"),
        ([None, 1], [1, 1], {}, "None"),
        ([[1], 2], [2, 2], {}, "hashable"),
    ],
)
def test_bad_input_is_refused(a, b, kwargs, message):
    with pytest.raises(ValueError, match=message):
        cohen_kappa_fraction(a, b, **kwargs)


def test_raters_must_be_sequences_not_iterators_or_strings():
    with pytest.raises(TypeError):
        cohen_kappa_fraction(iter([1, 2]), [1, 2])
    with pytest.raises(TypeError):
        cohen_kappa_fraction("ab", "ab")


def test_inputs_are_not_changed():
    a, b = list(A3), list(B3)
    cohen_kappa(a, b, weights="linear", categories=CATS3)
    bootstrap_kappa(a, b, weights="linear", categories=CATS3, n_resamples=20, seed=1)
    assert a == A3 and b == B3


# Percentile


def test_percentile_uses_linear_interpolation():
    # Position q * (n - 1) between the sorted values, the usual default.
    vals = [1.0, 2.0, 3.0, 4.0]
    assert percentile(vals, 0.0) == 1.0
    assert percentile(vals, 1.0) == 4.0
    assert percentile(vals, 0.5) == pytest.approx(2.5)
    assert percentile(vals, 0.25) == pytest.approx(1.75)
    assert percentile([4.0, 1.0, 3.0, 2.0], 0.25) == pytest.approx(1.75)
    assert percentile([7.0], 0.3) == 7.0


@pytest.mark.parametrize("q", [-0.1, 1.1, float("nan")])
def test_percentile_refuses_q_outside_zero_to_one(q):
    with pytest.raises(ValueError):
        percentile([1.0, 2.0], q)


def test_percentile_refuses_no_values():
    with pytest.raises(ValueError):
        percentile([], 0.5)


# Paired bootstrap


def test_paired_bootstrap_follows_the_documented_draws():
    # The documented rule: rng = random.Random(seed); for each resample, draw
    # n indices with rng.randrange(n), in order; apply the statistic to the
    # drawn pairs. Rebuilt here by hand so the rule cannot drift quietly.
    a = [1, 2, 3, 4, 5]
    b = [5, 4, 3, 2, 1]

    def stat(x, y):
        return float(sum(x) - sum(y))

    seen = []

    def spy(x, y):
        seen.append((list(x), list(y)))
        return stat(x, y)

    out = paired_bootstrap(a, b, spy, n_resamples=4, seed=7)
    rng = random.Random(7)
    expected = []
    for _ in range(4):
        idx = [rng.randrange(5) for _ in range(5)]
        expected.append(([a[i] for i in idx], [b[i] for i in idx]))
    assert seen[1:] == expected  # the first call is the estimate on the full data
    assert seen[0] == (a, b)
    assert out["estimate"] == 0.0
    assert out["n_resamples"] == 4 and out["n_undefined"] == 0
    assert out["seed"] == 7


def test_paired_bootstrap_keeps_pairs_together():
    a = list(range(30))
    b = [x * 10 for x in a]

    def check(x, y):
        assert all(yy == xx * 10 for xx, yy in zip(x, y))
        return 0.0

    paired_bootstrap(a, b, check, n_resamples=50, seed=3)


def test_paired_bootstrap_is_seeded():
    a, b = _two_by_two(20, 5, 10, 15)
    one = bootstrap_kappa(a, b, n_resamples=300, seed=11)
    two = bootstrap_kappa(a, b, n_resamples=300, seed=11)
    other = bootstrap_kappa(a, b, n_resamples=300, seed=12)
    assert one == two
    assert (one["low"], one["high"]) != (other["low"], other["high"])


def test_paired_bootstrap_interval_is_the_percentile_of_the_resamples():
    a = [1, 2, 3, 4, 5, 6]
    b = [1, 1, 1, 1, 1, 1]
    values = []

    def stat(x, y):
        v = float(sum(x)) / len(x)
        values.append(v)
        return v

    out = paired_bootstrap(a, b, stat, n_resamples=200, confidence=0.9, seed=5)
    resampled = sorted(values[1:])
    # Documented: low at q = (1 - confidence) / 2, high at 1 - that q.
    q = (1 - 0.9) / 2
    assert out["low"] == percentile(resampled, q)
    assert out["high"] == percentile(resampled, 1 - q)
    assert out["confidence"] == 0.9
    assert out["method"] == "percentile"


def test_paired_bootstrap_counts_undefined_resamples_and_skips_them():
    calls = {"n": 0}

    def sometimes(x, y):
        calls["n"] += 1
        return None if calls["n"] % 2 == 0 else 1.0

    out = paired_bootstrap([1, 2], [1, 2], sometimes, n_resamples=10, seed=0)
    assert out["n_undefined"] == 5
    assert out["low"] == 1.0 and out["high"] == 1.0


def test_paired_bootstrap_with_every_resample_undefined():
    out = paired_bootstrap([1], [1], lambda x, y: None, n_resamples=5, seed=0)
    assert out["estimate"] is None
    assert out["low"] is None and out["high"] is None
    assert out["n_undefined"] == 5


@pytest.mark.parametrize(
    "kwargs",
    [
        {"n_resamples": 0},
        {"n_resamples": -3},
        {"n_resamples": 2.5},
        {"n_resamples": True},
        {"confidence": 0.0},
        {"confidence": 1.0},
        {"confidence": 1.5},
        {"seed": None},
        {"seed": "1"},
        {"seed": True},
    ],
)
def test_paired_bootstrap_refuses_bad_settings(kwargs):
    with pytest.raises(ValueError):
        paired_bootstrap([1, 2], [1, 2], lambda x, y: 0.0, **kwargs)


def test_paired_bootstrap_refuses_mismatched_or_empty_raters():
    with pytest.raises(ValueError):
        paired_bootstrap([1, 2], [1], lambda x, y: 0.0)
    with pytest.raises(ValueError):
        paired_bootstrap([], [], lambda x, y: 0.0)


def test_paired_bootstrap_refuses_a_statistic_that_returns_a_non_number():
    with pytest.raises(TypeError):
        paired_bootstrap([1, 2], [1, 2], lambda x, y: "high", n_resamples=3)
    with pytest.raises(TypeError):
        paired_bootstrap([1, 2], [1, 2], lambda x, y: True, n_resamples=3)
    with pytest.raises(ValueError):
        paired_bootstrap([1, 2], [1, 2], lambda x, y: float("nan"), n_resamples=3)


# Bootstrap kappa


def test_bootstrap_kappa_result_shape_and_estimate():
    out = bootstrap_kappa(A3 * 5, B3 * 5, weights="quadratic", categories=CATS3, n_resamples=200, seed=0)
    assert set(out) == {
        "statistic",
        "weights",
        "categories",
        "n_items",
        "observed_agreement",
        "estimate",
        "low",
        "high",
        "confidence",
        "n_resamples",
        "n_undefined",
        "seed",
        "method",
        "stats_version",
    }
    assert out["statistic"] == "cohen_kappa"
    assert out["weights"] == "quadratic"
    assert out["categories"] == CATS3
    assert out["n_items"] == 20
    assert out["estimate"] == float(HAND3["quadratic"])  # repeating items keeps kappa
    assert out["observed_agreement"] == 0.5
    assert out["stats_version"] == STATS_VERSION
    assert -1.0 <= out["low"] <= out["high"] <= 1.0
    json.dumps(out)


def test_bootstrap_kappa_default_settings():
    a, b = _two_by_two(20, 5, 10, 15)
    out = bootstrap_kappa(a, b)
    assert out["n_resamples"] == 2000
    assert out["confidence"] == 0.95
    assert out["seed"] == 0
    assert out["weights"] == "none"
    assert out["categories"] == ["yes", "no"]


def test_bootstrap_kappa_interval_contains_the_estimate_on_a_real_sized_example():
    a, b = _two_by_two(20, 5, 10, 15)
    out = bootstrap_kappa(a, b, n_resamples=1000, seed=0)
    assert out["low"] < 0.4 < out["high"]
    assert out["n_undefined"] == 0


def test_bootstrap_kappa_interval_narrows_with_more_items():
    small = bootstrap_kappa(*_two_by_two(4, 1, 2, 3), n_resamples=500, seed=0)
    large = bootstrap_kappa(*_two_by_two(40, 10, 20, 30), n_resamples=500, seed=0)
    assert (large["high"] - large["low"]) < (small["high"] - small["low"])


def test_bootstrap_kappa_counts_resamples_where_kappa_is_undefined():
    # Three items, perfect agreement on two labels. A resample that draws only
    # one label leaves both raters constant, so kappa is undefined there.
    out = bootstrap_kappa([1, 1, 2], [1, 1, 2], n_resamples=200, seed=0)
    assert out["estimate"] == 1.0
    assert 0 < out["n_undefined"] < 200
    assert out["low"] == 1.0 and out["high"] == 1.0


def test_bootstrap_kappa_on_one_item_is_all_undefined():
    out = bootstrap_kappa(["x"], ["x"], n_resamples=10, seed=0)
    assert out["estimate"] is None and out["low"] is None and out["high"] is None
    assert out["n_undefined"] == 10


def test_bootstrap_kappa_checks_input_before_resampling():
    with pytest.raises(ValueError, match="categories"):
        bootstrap_kappa([1, 2], [1, 2], weights="linear")
    with pytest.raises(ValueError, match="not in categories"):
        bootstrap_kappa([1, 9], [1, 2], categories=[1, 2])


def test_bootstrap_kappa_keeps_the_full_category_list_in_every_resample():
    # A resample may miss a category; the weights must still use the full
    # scale, so a reversed scale gives the same interval for weighted kappa.
    a = [1, 2, 3, 3, 2, 1, 2, 3]
    b = [1, 3, 3, 2, 2, 1, 1, 3]
    fwd = bootstrap_kappa(a, b, weights="linear", categories=[1, 2, 3], n_resamples=100, seed=4)
    rev = bootstrap_kappa(a, b, weights="linear", categories=[3, 2, 1], n_resamples=100, seed=4)
    assert (fwd["estimate"], fwd["low"], fwd["high"]) == (rev["estimate"], rev["low"], rev["high"])


@pytest.mark.parametrize("weights", ["linear", "quadratic"])
def test_bootstrap_kappa_matches_kappa_on_the_full_scale_for_each_resample(weights):
    # Scale 1 to 4 with category 3 rare, so many resamples miss it. Each
    # resample must still be scored on the scale 1, 2, 3, 4. Scored on the
    # labels drawn, 2 and 4 would become neighbours while 1 and 2 stay one
    # step apart, which changes the weights and the interval. (On a 3-point
    # scale with the middle missing the weights only rescale and cancel, so
    # that case cannot tell the two apart.)
    cats = [1, 2, 3, 4]
    a = [1, 2, 4, 4, 3, 1, 2, 4, 1, 2, 4, 1, 2, 4]
    b = [1, 4, 4, 2, 2, 1, 1, 4, 2, 2, 4, 4, 2, 1]
    got = bootstrap_kappa(a, b, weights=weights, categories=cats, n_resamples=300, seed=2)
    ref = paired_bootstrap(
        a, b, lambda x, y: cohen_kappa(x, y, weights=weights, categories=cats), n_resamples=300, seed=2
    )
    for key in ("estimate", "low", "high", "n_undefined"):
        assert got[key] == ref[key], key
