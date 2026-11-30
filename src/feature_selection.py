"""Filter feature selection by mutual information with the target (FEATURE_SET=mi).

Each user feature is scored by its mutual information (MI) with the target on the TRAINING weeks
only, so the selection never sees the validation or test weeks. The target is the centroid of the
fuzzy memberships (= the mean toxicity), the quantity the contrasts are tested on.

Why MI and not a correlation: the features are nearly uncorrelated with toxicity (Spearman |rho|
< 0.08 for all of them), but MI also picks up non-monotone dependence and dependence of the
spread (a user with more messages has a less noisy weekly mean), which trees and GATs can use.
The estimator is the k-nearest-neighbour one of Kraskov, Stögbauer & Grassberger (2004),
sklearn's mutual_info_regression; NaNs are dropped per feature.

"Nearly zero" is set by a permutation test instead of a hand-picked MI threshold (François,
Rossi, Wertz & Verleysen 2007, Neurocomputing 70): the target is shuffled n_permutations times,
which keeps each feature's own distribution (ties in the count features bias the kNN estimate
upward, the same in the null) but breaks its link with y. p = (1 + #null >= observed) / (1 + B);
a feature is kept when p <= alpha. No multiplicity correction: wrongly dropping a useful feature
is the costlier error here, and an uncorrected test drops fewer. Rows of the same user are not
exchangeable, so the null is too narrow if anything, which again errs towards keeping features.
MI is marginal: a feature with no MI on its own can still matter in interaction (the permutation
importance in src/model_checks.py covers that for the fitted models).

AIC/BIC were considered but do not apply: they compare nested likelihood models (e.g. stepwise
regression), not a model-free dependence measure.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl
from sklearn.feature_selection import mutual_info_regression

from src.fuzzy_membership import centroid
from src.model_checks import INPUT_NAMES

# Display names in the table (2026-11-29): the names of the report's tables of user features and
# centralities, shared with the importance table. Local entries override or fill in that dict.
MI_NAMES = {"k_core": "$k$-core"}


def mutual_information(
    X: np.ndarray,
    y: np.ndarray,
    cols: list[str],
    *,
    n_permutations: int = 99,
    alpha: float = 0.05,
    n_neighbors: int = 3,
    max_rows: int | None = 50_000,
    seed: int = 0,
) -> pl.DataFrame:
    """Per column: MI with y, the permutation null (mean, 95th percentile), p and selected."""
    rng = np.random.default_rng(seed)
    if max_rows is not None and len(y) > max_rows:  # the kNN search is the cost; one sample for all
        rows = rng.choice(len(y), max_rows, replace=False)
        X, y = X[rows], y[rows]
    out = []
    for j, col in enumerate(cols):
        ok = ~np.isnan(X[:, j])
        x, yy = X[ok, j][:, None], y[ok]

        def mi(target: np.ndarray) -> float:
            return float(mutual_info_regression(x, target, n_neighbors=n_neighbors, random_state=seed)[0])

        observed = mi(yy)
        null = np.array([mi(rng.permutation(yy)) for _ in range(n_permutations)])
        p = (1 + (null >= observed).sum()) / (1 + n_permutations)
        out.append(
            {
                "feature": col,
                "n": int(ok.sum()),
                "mi": observed,
                "null_mean": float(null.mean()),
                "null_q95": float(np.quantile(null, 0.95)),
                "p": float(p),
                "selected": bool(p <= alpha),
            }
        )
        print(f"  MI {col:38s} {observed:.4f} (null q95 {out[-1]['null_q95']:.4f}, p {p:.3f})", flush=True)
    return pl.DataFrame(out)


def write_mutual_information(
    pipe,
    events: pl.DataFrame,
    features: pl.DataFrame,
    *,
    user_cols: list[str],
    network_cols: list[str],
    y_cols: list[str],
    build_tabular_splits_fn,
    table_path: Path,
    label: str = "tab:mutual-information",
    **settings,
) -> dict:
    """MI of the user features and centralities with the centroid on the training weeks; writes
    the `mutual_information` table and its .tex. Only user features are ever dropped: the
    centralities are the treatment of H2, so they are scored for reference only."""
    split_keys = ("train_ratio", "val_ratio", "min_messages", "every")
    split_settings = {k: settings.pop(k) for k in split_keys if k in settings}
    cols = user_cols + network_cols
    X, Y, _ = build_tabular_splits_fn(
        events, features, node_cols=cols, y_cols=y_cols,
        metrics_path=pipe.path("node_measures"), metric_cols=network_cols, **split_settings,
    ).train
    print(f"Mutual information on {len(Y):,} training user-weeks")
    mi = mutual_information(X, centroid(Y), cols, **settings).with_columns(
        pl.col("feature").is_in(network_cols).alias("centrality")
    )
    mi.write_parquet(pipe.path("mutual_information"))
    write_mi_table(mi, table_path, label=label, alpha=settings.get("alpha", 0.05),
                   n_permutations=settings.get("n_permutations", 99), n_train=len(Y),
                   max_rows=settings.get("max_rows"))
    return {"rows": mi.height, "selected": int(mi.filter(~pl.col("centrality"))["selected"].sum())}


def selected_features(pipe, user_cols: list[str]) -> list[str]:
    """user_cols minus those without significant MI (the intercept, never scored, stays)."""
    mi = pl.read_parquet(pipe.path("mutual_information"))
    dropped = set(mi.filter(~pl.col("selected") & ~pl.col("centrality"))["feature"])
    return [c for c in user_cols if c not in dropped]


def write_mi_table(
    mi: pl.DataFrame, path: Path, *, label: str, alpha: float, n_permutations: int, n_train: int,
    max_rows: int | None = None,
) -> None:
    """Booktabs table: MI, permutation null and p per feature, sorted by MI within each block.

    Since 2026-11-29 the user features come in two blocks, kept (p <= alpha) and dropped, instead
    of a "Kept" column that only repeated the p column; the centralities (never dropped) follow
    last. Features show their display names (MI_NAMES, then INPUT_NAMES; a raw name, escaped,
    only if neither has one)."""
    def name(feature: str) -> str:
        return MI_NAMES.get(feature) or INPUT_NAMES.get(feature) or feature.replace("_", r"\_")

    sample = f"a random sample of {max_rows:,} of " if max_rows and n_train > max_rows else ""
    users = mi.filter(~pl.col("centrality"))
    blocks = [
        (rf"Kept ($p \le {alpha}$)", users.filter(pl.col("selected"))),
        (rf"Dropped ($p > {alpha}$)", users.filter(~pl.col("selected"))),
        ("Centralities (always kept, for reference)", mi.filter(pl.col("centrality"))),
    ]

    lines = [
        r"\begin{table}[htbp]", r"\centering", r"\small",
        r"\begin{tabular}{lrrrr}", r"\toprule",
        r"Feature & $n$ & MI & Null 95\% & $p$ \\",
    ]
    for header, frame in blocks:
        if frame.is_empty():
            continue
        lines += [r"\midrule", rf"\multicolumn{{5}}{{l}}{{\emph{{{header}}}}} \\"]
        for r in frame.sort("mi", descending=True).iter_rows(named=True):
            lines.append(
                f"{name(r['feature'])} & {r['n']:,} & {r['mi']:.4f} & {r['null_q95']:.4f} & {r['p']:.3f} \\\\"
            )
    lines += [
        r"\bottomrule", r"\end{tabular}",
        rf"\caption{{Mutual information (nats, kNN estimator, $k=3$) of each feature with the mean toxicity "
        rf"on {sample}the {n_train:,} training user-weeks; $n$: rows with the feature observed. Null 95\%: "
        rf"95th percentile over {n_permutations} permutations of the target; $p$ is at least "
        rf"$1/{n_permutations + 1}$.}}",
        rf"\label{{{label}}}", r"\end{table}",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n")
