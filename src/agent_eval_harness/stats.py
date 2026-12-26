"""Agreement statistics: Cohen's kappa and a seeded paired bootstrap (slice 24).

Used by judge calibration (slice 25) to compare an LLM judge with human
labels, and later by `compare` (slice 34). Standard library only. Nothing
here reads or writes files.

Cohen's kappa
-------------

Two raters label the same n items. With categories 0 .. k-1, let o[i][j]
count items that rater a put in category i and rater b in j, r[i] the row
totals and c[j] the column totals. With a disagreement weight w(i, j) that is
0 when i == j:

    kappa = 1 - n * sum(w * o) / sum(w * r[i] * c[j])

The weights (`WEIGHTS`):

- `none`: w = 1 for any disagreement. This is plain Cohen's kappa,
  (p_o - p_e) / (1 - p_e).
- `linear`: w = |i - j|.
- `quadratic`: w = (i - j) ** 2.

Dividing the weights by k - 1 or (k - 1) ** 2, as some texts do, cancels out,
so it is not done. The sum is kept exact with `Fraction`:
`cohen_kappa_fraction` returns the exact value and `cohen_kappa` the same
value as a float.

Categories:

- For weighted kappa the order of `categories` is the scale, so it must be
  given (for the judge's 1 to 5 rubric, `[1, 2, 3, 4, 5]`). The distance
  between two labels is the distance between their positions in that list,
  never between the label values, and a category
  no item uses still counts as a step on the scale. Inferring the scale from
  the labels that happen to appear would change the distances when a middle
  value is missing, so it is refused.
- For unweighted kappa the order does not matter and `categories` may be left
  out; the labels seen are used, in the order first seen (rater a, then b).
- Every label must be in `categories`. A bool, None, a float NaN or an
  unhashable label is refused, so `True` is never read as 1 by accident.

Kappa is undefined (None) when the denominator is 0, which happens exactly
when both raters put every item in one and the same category. This includes
a single item. Two raters that are constant on different categories give 0.

The paired bootstrap
--------------------

`paired_bootstrap(a, b, statistic, n_resamples, confidence, seed)` resamples
items, keeping each pair (a[i], b[i]) together. The draws are fixed by this
rule, which a test rebuilds by hand:

    rng = random.Random(seed)
    for each of n_resamples resamples:
        idx = [rng.randrange(n) for _ in range(n)]
        value = statistic([a[i] for i in idx], [b[i] for i in idx])

The statistic is first called once on the full data for `estimate`. It
returns a number or None (undefined). Undefined resamples are counted in
`n_undefined` and left out of the interval. The interval is the percentile
interval of the defined resample values: `low` at q = (1 - confidence) / 2
and `high` at 1 - q, with linear interpolation between sorted values
(position q * (m - 1), the usual default; see `percentile`). If no resample
is defined, `low` and `high` are None.

`bootstrap_kappa` is `paired_bootstrap` with Cohen's kappa, using the full
category list in every resample, plus the settings and counts a result file
needs.

What this does not do
---------------------

- The percentile interval can be too narrow or off centre for small n or a
  kappa near 1. No bias correction (BCa) is done. With fewer than about 30
  items, report the interval as rough.
- Leaving undefined resamples out conditions on resamples with more than one
  category, which pulls the interval up a little. `n_undefined` is reported
  so a reader can see how often that happened.
- Items are taken as independent. Several labels of one item, or items from
  one task, are not clustered here.
- The draws depend on Python's `random.Random`, which has been stable for
  integer seeds for many releases; the suite runs on 3.11 and 3.13.
"""

from __future__ import annotations

import math
import random
from collections.abc import Callable, Hashable, Sequence
from fractions import Fraction

STATS_VERSION = "1"
WEIGHTS = ("none", "linear", "quadratic")


def _check_raters(a, b) -> int:
    for rater in (a, b):
        if isinstance(rater, (str, bytes)) or not isinstance(rater, Sequence):
            raise TypeError("each rater must be a list or tuple of labels")
    if len(a) == 0 and len(b) == 0:
        raise ValueError("no items to compare")
    if len(a) != len(b):
        raise ValueError(f"raters must have the same length, got {len(a)} and {len(b)}")
    return len(a)


def _check_label(label) -> None:
    if isinstance(label, bool):
        raise ValueError("a bool label is refused; use 0 and 1 or names")
    if label is None:
        raise ValueError("a None label is refused")
    if isinstance(label, float) and math.isnan(label):
        raise ValueError("a NaN label is refused")
    if not isinstance(label, Hashable):
        raise ValueError(f"labels must be hashable, got {type(label).__name__}")
    try:
        hash(label)
    except TypeError:
        raise ValueError(f"labels must be hashable, got {type(label).__name__}") from None


def _categories(a, b, weights, categories) -> list:
    if weights not in WEIGHTS:
        raise ValueError(f"weights must be one of {WEIGHTS}, got {weights!r}")
    for label in list(a) + list(b):
        _check_label(label)
    if categories is None:
        if weights != "none":
            raise ValueError(f"{weights} kappa needs categories in scale order")
        seen = {}
        for label in list(a) + list(b):
            seen.setdefault(label, None)
        return list(seen)
    cats = list(categories)
    if not cats:
        raise ValueError("categories must not be empty")
    for label in cats:
        _check_label(label)
    if len(set(cats)) != len(cats):
        raise ValueError("categories has a repeated label")
    known = set(cats)
    for label in list(a) + list(b):
        if label not in known:
            raise ValueError(f"label {label!r} is not in categories")
    return cats


def _weight(weights: str, i: int, j: int) -> int:
    if weights == "none":
        return 0 if i == j else 1
    if weights == "linear":
        return abs(i - j)
    return (i - j) ** 2


def _matrix(a, b, cats) -> list[list[int]]:
    index = {label: k for k, label in enumerate(cats)}
    m = [[0] * len(cats) for _ in cats]
    for x, y in zip(a, b):
        m[index[x]][index[y]] += 1
    return m


def confusion_matrix(a: Sequence, b: Sequence, categories: Sequence | None = None) -> list[list[int]]:
    """Counts with rows for rater a and columns for rater b, in category order."""
    _check_raters(a, b)
    cats = _categories(a, b, "none", categories)
    return _matrix(a, b, cats)


def observed_agreement(a: Sequence, b: Sequence) -> float:
    """Share of items where both raters gave the same label."""
    n = _check_raters(a, b)
    _categories(a, b, "none", None)
    return sum(1 for x, y in zip(a, b) if x == y) / n


def _kappa(a, b, weights, cats) -> Fraction | None:
    n = len(a)
    m = _matrix(a, b, cats)
    k = len(cats)
    rows = [sum(m[i]) for i in range(k)]
    cols = [sum(m[i][j] for i in range(k)) for j in range(k)]
    observed = 0
    expected = 0
    for i in range(k):
        for j in range(k):
            w = _weight(weights, i, j)
            if w:
                observed += w * m[i][j]
                expected += w * rows[i] * cols[j]
    if expected == 0:
        return None
    return 1 - Fraction(n * observed, expected)


def cohen_kappa_fraction(
    a: Sequence, b: Sequence, *, weights: str = "none", categories: Sequence | None = None
) -> Fraction | None:
    """Exact Cohen's kappa, or None when it is undefined. See the module docstring."""
    _check_raters(a, b)
    cats = _categories(a, b, weights, categories)
    return _kappa(a, b, weights, cats)


def cohen_kappa(
    a: Sequence, b: Sequence, *, weights: str = "none", categories: Sequence | None = None
) -> float | None:
    """Cohen's kappa as a float, or None when it is undefined."""
    value = cohen_kappa_fraction(a, b, weights=weights, categories=categories)
    return None if value is None else float(value)


def percentile(values: Sequence[float], q: float) -> float:
    """Value at q (0 to 1) of the sorted values, linear between neighbours."""
    if not (0.0 <= q <= 1.0):
        raise ValueError(f"q must be from 0 to 1, got {q!r}")
    if len(values) == 0:
        raise ValueError("no values")
    vals = sorted(values)
    pos = q * (len(vals) - 1)
    lo = math.floor(pos)
    hi = min(lo + 1, len(vals) - 1)
    frac = pos - lo
    return vals[lo] + (vals[hi] - vals[lo]) * frac


def _check_value(value):
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"the statistic must return a number or None, got {type(value).__name__}")
    value = float(value)
    if math.isnan(value):
        raise ValueError("the statistic returned NaN; return None for undefined")
    return value


def _check_settings(n_resamples, confidence, seed) -> None:
    if isinstance(n_resamples, bool) or not isinstance(n_resamples, int) or n_resamples < 1:
        raise ValueError(f"n_resamples must be a whole number of at least 1, got {n_resamples!r}")
    if isinstance(confidence, bool) or not isinstance(confidence, (int, float)) or not (0.0 < confidence < 1.0):
        raise ValueError(f"confidence must be between 0 and 1, got {confidence!r}")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError(f"seed must be a whole number, got {seed!r}")


def paired_bootstrap(
    a: Sequence,
    b: Sequence,
    statistic: Callable[[list, list], float | None],
    *,
    n_resamples: int = 2000,
    confidence: float = 0.95,
    seed: int = 0,
) -> dict:
    """Seeded percentile bootstrap over paired items. See the module docstring."""
    n = _check_raters(a, b)
    _check_settings(n_resamples, confidence, seed)
    a_list, b_list = list(a), list(b)
    estimate = _check_value(statistic(list(a_list), list(b_list)))
    rng = random.Random(seed)
    defined = []
    undefined = 0
    for _ in range(n_resamples):
        idx = [rng.randrange(n) for _ in range(n)]
        value = _check_value(statistic([a_list[i] for i in idx], [b_list[i] for i in idx]))
        if value is None:
            undefined += 1
        else:
            defined.append(value)
    q = (1 - confidence) / 2
    low = percentile(defined, q) if defined else None
    high = percentile(defined, 1 - q) if defined else None
    return {
        "estimate": estimate,
        "low": low,
        "high": high,
        "confidence": confidence,
        "n_resamples": n_resamples,
        "n_undefined": undefined,
        "seed": seed,
        "method": "percentile",
    }


def bootstrap_kappa(
    a: Sequence,
    b: Sequence,
    *,
    weights: str = "none",
    categories: Sequence | None = None,
    n_resamples: int = 2000,
    confidence: float = 0.95,
    seed: int = 0,
) -> dict:
    """Cohen's kappa with a seeded bootstrap interval, as plain data for a result file."""
    n = _check_raters(a, b)
    cats = _categories(a, b, weights, categories)

    def stat(x, y):
        value = _kappa(x, y, weights, cats)
        return None if value is None else float(value)

    out = paired_bootstrap(a, b, stat, n_resamples=n_resamples, confidence=confidence, seed=seed)
    agree = sum(1 for x, y in zip(a, b) if x == y) / n
    return {
        "statistic": "cohen_kappa",
        "weights": weights,
        "categories": list(cats),
        "n_items": n,
        "observed_agreement": agree,
        **out,
        "stats_version": STATS_VERSION,
    }
