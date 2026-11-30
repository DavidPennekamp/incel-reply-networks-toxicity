"""Fuzzy-set targets: a user-week's toxicity distribution as memberships of K fuzzy sets.

Sets: K triangular sets on [0, 1] with evenly spaced centres c_k = k / (K - 1) and half-width
h = 1 / (K - 1); the first and last are shoulders (clipped triangles at 0 and 1). This is a
Ruspini partition: for every score x the K memberships sum to exactly 1, and at most two
neighbouring sets are non-zero.

Target: per message, the memberships of its toxicity (max over the Toxic-BERT classes); per
user-week, the mean of those vectors over the scored messages. A mean of vectors that sum to 1
sums to 1 again, so each observation is a distribution over the K sets (a fuzzy histogram).

Why this, and what it keeps:
- The centroid sum_k c_k mu_k(x) equals x for a Ruspini triangular partition, and the centroid
  is linear, so the centroid of the user-week target is exactly the old target (mean toxicity).
  The fuzzy target loses nothing relative to the mean and adds the shape of the distribution.
- K = 2 is the degenerate case (1 - mean, mean): no information beyond the mean. K >= 3 adds
  shape (e.g. "mostly harmless with a few very toxic messages" vs "consistently mid-toxic").
- The sets are ordered, so besides cross-entropy / KL (which ignore order) we report the earth
  mover's distance on the centres, which penalises mass put in a distant set more, and the ranked
  probability score (RPS), its squared counterpart: a proper scoring rule for ordered categories.

Column names carry K (fuzzy5_0 .. fuzzy5_4), so build_targets can derive them from y_cols alone
and the graph cache key changes with K.
"""

from __future__ import annotations

import re

import numpy as np
import polars as pl

FUZZY_COL = re.compile(r"^fuzzy(\d+)_(\d+)$")
EPS = 1e-12


def fuzzy_centers(n_sets: int) -> np.ndarray:
    if n_sets < 2:
        raise ValueError(f"Need at least 2 fuzzy sets, got {n_sets}")
    return np.linspace(0.0, 1.0, n_sets)


def fuzzy_cols(n_sets: int) -> list[str]:
    fuzzy_centers(n_sets)  # validates n_sets
    return [f"fuzzy{n_sets}_{k}" for k in range(n_sets)]


def parse_fuzzy_cols(cols: list[str]) -> int | None:
    """K if cols are exactly fuzzy_cols(K), None if none is a fuzzy column."""
    if not any(FUZZY_COL.match(c) for c in cols):
        return None
    first = FUZZY_COL.match(cols[0])
    n_sets = int(first.group(1)) if first else 0
    if n_sets < 2 or list(cols) != fuzzy_cols(n_sets):
        raise ValueError(f"Fuzzy targets must be the full set fuzzy_cols(K) in order, got {cols}")
    return n_sets


def membership_exprs(x: pl.Expr, n_sets: int) -> list[pl.Expr]:
    """Memberships of x in each set (null where x is null); they sum to 1 per row."""
    step = 1.0 / (n_sets - 1)
    return [
        (1 - (x - c).abs() / step).clip(0, 1).alias(name)
        for c, name in zip(fuzzy_centers(n_sets), fuzzy_cols(n_sets))
    ]


def add_fuzzy_membership(df: pl.DataFrame, column: str, n_sets: int = 10) -> pl.DataFrame:
    """Per-row memberships of `column`."""
    return df.with_columns(
        e.alias(f"membership_{column}_{i}")
        for i, e in enumerate(membership_exprs(pl.col(column), n_sets))
    )


# ----- evaluation ----------------------------------------------------------


def centroid(memberships: np.ndarray) -> np.ndarray:
    """Defuzzified score per row; for the targets this is the mean toxicity."""
    return memberships @ fuzzy_centers(memberships.shape[1])


def per_row_kl(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    """KL(p || q) in nats; 0 * log 0 = 0."""
    q = np.clip(q, EPS, None)
    return np.where(p > 0, p * (np.log(np.clip(p, EPS, None)) - np.log(q)), 0.0).sum(axis=1)


def per_row_emd(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Earth mover's (Wasserstein-1) distance between two distributions on the set centres,
    in toxicity units: step * sum |CDF_p - CDF_q|. 0 = identical, 1 = all mass moved 0 -> 1."""
    step = 1.0 / (p.shape[1] - 1)
    return step * np.abs(np.cumsum(p - q, axis=1)[:, :-1]).sum(axis=1)


def per_row_rps(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Ranked probability score: mean squared difference of the cumulative memberships over the
    K - 1 set boundaries. Like the EMD it penalises mass in a distant set more, but squared, which
    makes it a proper scoring rule; dividing by K - 1 keeps it comparable across K."""
    return (np.cumsum(p - q, axis=1)[:, :-1] ** 2).mean(axis=1)


def week_centred(x: np.ndarray, week: np.ndarray) -> np.ndarray:
    """Rows of x (rows, columns) minus their week's mean; week: 0-based week index per row."""
    means = np.stack([np.bincount(week, x[:, j]) for j in range(x.shape[1])], axis=1) / np.bincount(week)[:, None]
    return x - means[week]


def per_row_rps_within(p: np.ndarray, q: np.ndarray, week: np.ndarray) -> np.ndarray:
    """The RPS within the week: of the cumulative residuals minus their weekly mean (paired_tests'
    WITHIN). For a constant q it is the RPS of predicting each week's mean profile, the reference of
    the within-week skill score, so every constant scores 0."""
    return (week_centred(np.cumsum(p - q, axis=1)[:, :-1], week) ** 2).mean(axis=1)


def per_row_emd_within(p: np.ndarray, q: np.ndarray, week: np.ndarray) -> np.ndarray:
    """The EMD within the week: of the cumulative residuals minus their weekly mean, as the RPS."""
    step = 1.0 / (p.shape[1] - 1)
    return step * np.abs(week_centred(np.cumsum(p - q, axis=1)[:, :-1], week)).sum(axis=1)


def per_row_brier_within(p: np.ndarray, q: np.ndarray, week: np.ndarray) -> np.ndarray:
    """The Brier score within the week: of the residual memberships minus their weekly mean."""
    return (week_centred(p - q, week) ** 2).sum(axis=1)


def within_week_metrics(p: np.ndarray, q: np.ndarray, week: np.ndarray) -> dict:
    """distribution_metrics' errors within the week (the residuals minus their weekly mean, so a shift
    in the level between weeks does not count), and the centroid's MAE. No KL: the centred residuals
    are no distribution. skill: the RPS skill score against each week's mean profile (every constant
    scores 0)."""
    reference = per_row_rps_within(p, np.broadcast_to(p.mean(axis=0), p.shape), week).mean()
    rps = float(per_row_rps_within(p, q, week).mean())
    centroid_error = week_centred((centroid(p) - centroid(q))[:, None], week)[:, 0]
    return {
        "emd": float(per_row_emd_within(p, q, week).mean()),
        "rps": rps,
        "brier": float(per_row_brier_within(p, q, week).mean()),
        "skill": 1 - rps / float(reference),
        "mae": float(np.abs(centroid_error).mean()),
    }


def distribution_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Metrics over whole membership vectors (rows sum to 1)."""
    entropy = -np.where(y_true > 0, y_true * np.log(np.clip(y_true, EPS, None)), 0.0).sum(axis=1)
    kl = per_row_kl(y_true, y_pred)
    return {
        "cross_entropy": float((entropy + kl).mean()),
        "kl": float(kl.mean()),
        "emd": float(per_row_emd(y_true, y_pred).mean()),
        "rps": float(per_row_rps(y_true, y_pred).mean()),
        "brier": float(((y_true - y_pred) ** 2).sum(axis=1).mean()),
        "max_row_sum_error": float(np.abs(y_pred.sum(axis=1) - 1).max()),
    }
