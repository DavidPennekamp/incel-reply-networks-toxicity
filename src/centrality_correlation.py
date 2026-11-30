"""Pearson correlation of each centrality with the mean toxicity (descriptive, for reference).

Rows are all user-weeks with an observed target (at least MIN_MESSAGES_PER_WEEK scored
messages), over all three splits: this is a description of the data, not a selection, so it
does not need to be kept off the test weeks. The target is the fuzzy centroid (= the mean
toxicity), as in the contrasts.

Per centrality, within the week (the table, since 2026-11-19, as the experiments): differences in
network size and in the toxicity level between weeks (closeness, density and eigenvector are
relative to the week's graph) do not count.
- within-week Pearson r: x and y are first centred on their weekly mean;
- within-week Spearman rho: x and y are ranked within their week (percentile ranks), centred on
  their weekly mean and correlated, because the centralities are heavy-tailed: a few hubs can set
  the sign of Pearson's r on their own.
The pooled Pearson r and Spearman rho over all user-weeks stay in the parquet, for reference.
Two summary rows take the max over all centralities per user-week ("central on any measure").
The raw max would just be density (it is the largest in 99.6% of user-weeks: its scale is in
the thousands), so the measures are first put on one scale within the week: z-scores, and,
robust to the heavy tails, percentile ranks.
Users appear in many weeks, so the rows are not independent and the textbook CI is too narrow.
The 95% CIs resample users (all weeks of a drawn user together), percentile method. With
per-user sums of x, y, x^2, y^2, xy the bootstrap is a matrix product, so it is cheap.

Reconstruction: how much of each centrality the user features already contain. A gradient-boosted
regression predicts log(1 + centrality) on the training weeks from (a) the features of activity,
tenure and history, which use no reply edges, (b) the features computed from the reply edges around
the user, and (c) all of them, and is scored by R² on the test weeks. A high R² means that a
model with the user features knows the user's position already, so adding the centralities (E2)
cannot add much; (a) shows how much of that is plain activity.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor

from src.experiment_runner import _fmt_int
from src.fuzzy_membership import centroid

TIME, USER = "timestamp", "user"


def _user_sums(users: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """(n_users, 6) sums of 1, x, y, x^2, y^2, xy per user."""
    _, idx = np.unique(users, return_inverse=True)
    moments = np.stack([np.ones_like(x), x, y, x * x, y * y, x * y], axis=1)
    sums = np.zeros((idx.max() + 1, 6))
    np.add.at(sums, idx, moments)
    return sums


def _pearson_from_sums(s: np.ndarray) -> np.ndarray:
    n, sx, sy, sxx, syy, sxy = s.T
    cov = sxy - sx * sy / n
    return cov / np.sqrt((sxx - sx * sx / n) * (syy - sy * sy / n))


def pearson_cluster_ci(
    users: np.ndarray, x: np.ndarray, y: np.ndarray, *, n_boot: int, rng: np.random.Generator
) -> tuple[float, float, float]:
    """Pearson r with a 95% percentile CI from a bootstrap over users."""
    sums = _user_sums(users, x, y)
    r = float(_pearson_from_sums(sums.sum(axis=0, keepdims=True))[0])
    n_users = len(sums)
    counts = np.stack([np.bincount(rng.integers(0, n_users, n_users), minlength=n_users) for _ in range(n_boot)])
    boot = _pearson_from_sums(counts @ sums)
    lo, hi = np.nanquantile(boot, [0.025, 0.975])
    return r, float(lo), float(hi)


MAX_COLS = {"max_z": "max (z-scores)", "max_rank": "max (weekly percentile ranks)"}


def max_centralities(keys: pl.DataFrame, X: np.ndarray) -> np.ndarray:
    """(n, 2) per row: max over the columns' z-scores and over their percentile ranks, both within the week."""
    frame = pl.DataFrame(X, schema=[f"c{j}" for j in range(X.shape[1])], nan_to_null=True).with_columns(keys[TIME])
    z = frame.select(
        ((pl.col(f"c{j}") - pl.col(f"c{j}").mean()) / pl.col(f"c{j}").std(ddof=0)).over(TIME)
        for j in range(X.shape[1])
    ).to_numpy()
    return np.stack([np.nanmax(z, axis=1), np.nanmax(weekly_ranks(keys, X), axis=1)], axis=1)


def weekly_ranks(keys: pl.DataFrame, X: np.ndarray) -> np.ndarray:
    """Percentile rank of each column within its week (ties: average rank); NaN stays NaN."""
    return (
        pl.DataFrame(X, schema=[f"c{j}" for j in range(X.shape[1])], nan_to_null=True)
        .with_columns(keys[TIME])
        .select(
            (pl.col(f"c{j}").rank("average") / pl.col(f"c{j}").count()).over(TIME)
            for j in range(X.shape[1])
        )
        .to_numpy()
        .astype(float)
    )


def centrality_correlations(
    keys: pl.DataFrame, X: np.ndarray, y: np.ndarray, cols: list[str], *, n_boot: int = 1000, seed: int = 0
) -> pl.DataFrame:
    """Pooled and within-week Pearson r (with user-bootstrap CIs), pooled Spearman rho and the
    within-week Spearman rho (with CI) per column."""
    rng = np.random.default_rng(seed)
    users = keys[USER].to_numpy()
    week = keys[TIME].rank("dense").to_numpy().astype(np.int64) - 1
    ranks_x = weekly_ranks(keys, X)
    out = []
    for j, col in enumerate(cols):
        ok = ~np.isnan(X[:, j])
        x, yy, u, w = X[ok, j], y[ok], users[ok], week[ok]
        r, lo, hi = pearson_cluster_ci(u, x, yy, n_boot=n_boot, rng=rng)

        def centred(v: np.ndarray) -> np.ndarray:
            return v - (np.bincount(w, v) / np.maximum(np.bincount(w), 1))[w]

        rw, lo_w, hi_w = pearson_cluster_ci(u, centred(x), centred(yy), n_boot=n_boot, rng=rng)
        # ranks among the same rows as x (users with this centrality), within the week
        ry = weekly_ranks(keys.filter(pl.Series(ok)), yy[:, None])[:, 0]
        rx = ranks_x[ok, j] if ok.all() else weekly_ranks(keys.filter(pl.Series(ok)), x[:, None])[:, 0]
        rhow, lo_rw, hi_rw = pearson_cluster_ci(u, centred(rx), centred(ry), n_boot=n_boot, rng=rng)
        out.append(
            {
                "feature": col,
                "n": int(ok.sum()),
                "pearson": r, "pearson_lo": lo, "pearson_hi": hi,
                "pearson_within": rw, "pearson_within_lo": lo_w, "pearson_within_hi": hi_w,
                "spearman": float(spearmanr(x, yy)[0]),
                "spearman_within": rhow, "spearman_within_lo": lo_rw, "spearman_within_hi": hi_rw,
            }
        )
        print(f"  r({col}, toxicity) = {r:+.3f} [{lo:+.3f}, {hi:+.3f}], within week {rw:+.3f},"
              f" rho {out[-1]['spearman']:+.3f}, within week {rhow:+.3f}")
    return pl.DataFrame(out)


def centrality_reconstruction(
    splits, user_cols: list[str], network_cols: list[str], groups: dict[str, list[str]], *, seed: int = 0
) -> pl.DataFrame:
    """Test R² of log(1 + centrality) predicted from each group of user features, trained on the
    training weeks. splits: (X, y, keys) per split with columns user_cols + network_cols."""
    cols = user_cols + network_cols
    (X_train, _, _), _, (X_test, _, _) = splits
    out = []
    for group, features in groups.items():
        idx = [cols.index(c) for c in features]
        for c in network_cols:
            j = cols.index(c)
            # log1p: the centralities are heavy-tailed; users without edges have 0
            y_train, y_test = np.log1p(np.nan_to_num(X_train[:, j])), np.log1p(np.nan_to_num(X_test[:, j]))
            model = HistGradientBoostingRegressor(random_state=seed).fit(X_train[:, idx], y_train)
            pred = model.predict(X_test[:, idx])
            r2 = 1 - ((y_test - pred) ** 2).sum() / ((y_test - y_test.mean()) ** 2).sum()
            out.append({"group": group, "n_features": len(features), "centrality": c, "r2": float(r2)})
            print(f"  {group}: R²({c}) = {r2:.3f}")
    return pl.DataFrame(out)


def write_centrality_correlation(
    pipe,
    events: pl.DataFrame,
    features: pl.DataFrame,
    *,
    network_cols: list[str],
    user_cols: list[str],
    interaction_cols: list[str],
    y_cols: list[str],
    build_tabular_splits_fn,
    table_path: Path,
    n_boot: int = 1000,
    seed: int = 0,
    label: str = "tab:centrality-correlation",
    **split_settings,
) -> dict:
    """Correlations over all user-weeks with a target and the reconstruction of the centralities
    from the user features; writes the `centrality_correlation` and `centrality_reconstruction`
    tables and one .tex with both (table_path; since 2026-11-29 there is no separate
    reconstruction .tex, see write_centrality_table)."""
    splits = build_tabular_splits_fn(
        events, features, node_cols=user_cols + network_cols, y_cols=y_cols,
        metrics_path=pipe.path("node_measures"), metric_cols=network_cols, **split_settings,
    )
    n_user = len(user_cols)
    X = np.concatenate([s[0][:, n_user:] for s in splits])
    y = centroid(np.concatenate([s[1] for s in splits]))
    keys = pl.concat([s[2] for s in splits])
    print(f"Centrality correlations on {len(y):,} user-weeks ({keys[USER].n_unique():,} users)")
    X = np.concatenate([X, max_centralities(keys, X)], axis=1)
    corr = centrality_correlations(keys, X, y, network_cols + list(MAX_COLS), n_boot=n_boot, seed=seed)
    corr.write_parquet(pipe.path("centrality_correlation"))

    print("Centrality reconstruction from the user features")
    groups = {
        "Activity, tenure, history": [c for c in user_cols if c not in interaction_cols],
        "Interactions": [c for c in user_cols if c in interaction_cols],
        "All": user_cols,
    }
    rec = centrality_reconstruction(splits, user_cols, network_cols, groups, seed=seed)
    rec.write_parquet(pipe.path("centrality_reconstruction"))
    write_centrality_table(corr, rec, table_path, labels=[label],
                           n_rows=len(y), n_users=keys[USER].n_unique(), n_test=len(splits[2][0]),
                           n_boot=n_boot)
    return {"rows": corr.height, "reconstruction_rows": rec.height}


CENTRALITY_NAMES = {
    "betweenness": "Betweenness", "closeness": "Closeness", "degree": "Degree",
    "density": "Density", "eigenvector": "Eigenvector", "k_core": "$k$-core",
    "max_z": "Max (z-scores)", "max_rank": r"\shortstack[l]{Max (weekly\\ percentile ranks)}",
}
# headers of the reconstruction groups, on two lines (the count on the second) to fit the text width
GROUP_HEADERS = {"Activity, tenure, history": r"Activity, tenure,\\ history"}


def write_centrality_table(
    corr: pl.DataFrame,
    rec: pl.DataFrame,
    path: Path,
    *,
    labels: list[str],
    n_rows: int,
    n_users: int,
    n_test: int,
    n_boot: int,
) -> None:
    """One booktabs table, one row per centrality: the within-week Pearson r and Spearman rho with
    CIs (the pooled ones stay in corr) and the test R² of each feature group (empty in the max rows).

    Since 2026-11-29 one table instead of two (correlation and reconstruction), which both had one
    row or column per centrality. Both labels follow the caption, so references to either resolve.
    Each CI sits under its value (as in the degree-contrast table) to fit the text width."""
    def cell(v: float, lo: float, hi: float) -> str:
        return rf"\shortstack{{${v:+.3f}$\\ \scriptsize $[{lo:.3f}, {hi:.3f}]$}}"

    groups = rec.group_by("group", maintain_order=True).agg(pl.col("n_features").first())
    r2 = {(g, c): v for g, c, v in rec.select("group", "centrality", "r2").iter_rows()}
    heads = [
        rf"\shortstack{{{GROUP_HEADERS.get(g, g + chr(92) * 2)} ({n})}}" for g, n in groups.iter_rows()
    ]
    n_groups = groups.height
    lines = [
        r"\begin{table}[htbp]", r"\centering", r"\small", r"\setlength{\tabcolsep}{4pt}",
        r"\begin{tabular}{lcc" + "c" * n_groups + "}", r"\toprule",
        r" & \multicolumn{2}{c}{\shortstack{Correlation with the mean toxicity\\ (within the week)}}"
        rf" & \multicolumn{{{n_groups}}}{{c}}{{$R^2$ from the user features}} \\",
        rf"\cmidrule(lr){{2-3}}\cmidrule(lr){{4-{3 + n_groups}}}",
        r"Centrality & $r$ [95\% CI] & $\rho$ [95\% CI] & " + " & ".join(heads) + r" \\", r"\midrule",
    ]
    for r in corr.iter_rows(named=True):
        if r["feature"] == next(iter(MAX_COLS)):
            lines.append(r"\midrule")
        cells = [
            cell(r["pearson_within"], r["pearson_within_lo"], r["pearson_within_hi"]),
            cell(r["spearman_within"], r["spearman_within_lo"], r["spearman_within_hi"]),
            *(f"${r2[g, r['feature']]:.2f}$" if (g, r["feature"]) in r2 else "" for g in groups["group"]),
        ]
        lines.append(f"{CENTRALITY_NAMES.get(r['feature'], r['feature'])} & " + " & ".join(cells) + r" \\[5pt]")
    lines += [
        r"\bottomrule", r"\end{tabular}",
        # 2026-11-30: shortened as in the report (Overleaf)
        rf"\caption{{Left: within-week correlation of each centrality measure with the mean toxicity, over all"
        rf" {_fmt_int(n_rows)} user-weeks with a target (Pearson $r$ and Spearman $\rho$, 95\% CI from a bootstrap"
        rf" over users with {_fmt_int(n_boot)} resamples). Max: each user-week's largest standardised centrality."
        r" Right: test $R^2$ of $\log(1 + \text{centrality})$ predicted by HGBT from each group of user features"
        r" (number of features in brackets); activity, tenure and history use no reply edges.}",
        "".join(rf"\label{{{label}}}" for label in labels), r"\end{table}",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n")
