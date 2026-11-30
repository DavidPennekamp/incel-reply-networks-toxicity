"""
Experiment runner: defines experiments, trains, evaluates, logs results.

Usage in main.py:
    from src.experiment_runner import run_all_experiments, print_summary
    run_all_experiments(df, config)

Targets are either scalar scores (mean_max_msg) or fuzzy-set memberships (fuzzy_cols(K), see
src/fuzzy_membership.py). For memberships every model predicts a distribution that sums to 1:
the training mean (a mean of distributions), HGBT as a classifier on soft labels, and the
GAT/MLP with a softmax output. They are scored per set, on their centroid (the implied mean
toxicity, comparable with the mean_max_msg runs) and as distributions (cross-entropy, KL, EMD).

Up-to-date runs are not retrained. Each run's metrics.json stores the parameters its predictions
depend on (run_params: the experiment, lag, seed, split / selection settings, the hyperparameters
of its architecture, and the finish times of the pipeline steps it reads). A run whose
metrics.json and predictions.parquet exist with the same parameters is loaded instead of
trained, so the tables and figures after training can be rebuilt in seconds. As for the pipeline
steps, code changes are not detected: pass force=True (FORCE_STEPS = {"experiments"}) to retrain.
"""

from __future__ import annotations

import functools
import json
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import mannwhitneyu, ttest_1samp, wilcoxon
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from src.fuzzy_membership import (
    centroid,
    distribution_metrics,
    parse_fuzzy_cols,
    per_row_emd,
    per_row_emd_within,
    per_row_rps,
    per_row_rps_within,
    per_row_kl,
    week_centred,
    within_week_metrics,
)

# ---------------------------------------------------------------------------
# Experiment definition
# ---------------------------------------------------------------------------
GRAPH_ARCHITECTURES = {"GAT", "GAT-edge", "MLP"}  # trained on the weekly PyG graphs
# GAT-edge = the GAT on graphs with the full dyadic edge attributes (src/edge_features.py);
# which edge cols each graph architecture gets is set by build_experiments' edge_configs.
TABULAR_ARCHITECTURES = {"mean", "HGBT"}  # trained on flat (user, week) rows


@dataclass
class Experiment:
    name: str
    node_cols: list[str]
    y_cols: list[str]
    y_name: str  # used for directory naming
    architecture: str = "GAT"
    x_name: str = ""
    edge_cols: list[str] = field(
        default_factory=list
    )  # [] -> graph default (message count)


# ---------------------------------------------------------------------------
# X feature configs
# ---------------------------------------------------------------------------
X_CONSTANT = ["constant"]  # graph-only, no node attributes
X_ACTIVITY = ["constant", "nr_comments", "nr_posts"]
X_FULL = ["constant", "nr_comments", "nr_posts", "tenure"]

X_CONFIGS = [
    ("constant", X_CONSTANT),
    ("activity", X_ACTIVITY),
    ("full", X_FULL),
]


def build_experiments(
    y_configs: list[tuple[str, list[str]]],
    x_configs: list[tuple[str, list[str]]] | None = None,
    conditions: list[tuple[str, str]] | None = None,
    edge_configs: dict[str, list[str]] | None = None,
) -> list[Experiment]:
    """Y targets × conditions, where a condition is (architecture, x_name) and x_name refers
    to an entry of x_configs. Without conditions: every X config with the GAT.
    edge_configs: edge cols per graph architecture (missing -> the graph default)."""
    if x_configs is None:
        x_configs = X_CONFIGS
    x_lookup = dict(x_configs)
    if conditions is None:
        conditions = [("GAT", x_name) for x_name, _ in x_configs]
    unknown = {a for a, _ in conditions} - GRAPH_ARCHITECTURES - TABULAR_ARCHITECTURES
    if unknown:
        raise ValueError(f"Unknown architectures: {sorted(unknown)}")
    return [
        Experiment(
            name=f"{y_name}-{x_name}",
            node_cols=list(x_lookup[x_name]),
            y_cols=list(y_cols),
            y_name=f"{y_name}-{x_name}",
            architecture=architecture,
            x_name=x_name,
            edge_cols=list((edge_configs or {}).get(architecture, [])),
        )
        for y_name, y_cols in y_configs
        for architecture, x_name in conditions
    ]


# ---------------------------------------------------------------------------
# Evaluate — returns metrics dict, saves plots
# ---------------------------------------------------------------------------
def evaluate(
    y_true,
    y_pred,
    *,
    run_name: str,
    dim_names: list[str] | None = None,
    output_dir: Path | str | None = None,
) -> dict:
    """Compute per-dim and overall metrics. Save scatter plots. Return dict.

    Returns:
        {
            "overall_mse": float,
            "overall_r2": float,
            "dims": {
                "dim_name": {"mse", "rmse", "mae", "r2", "mwu_u", "mwu_p", "rank_biserial"},
                ...
            }
        }
    """
    y_true = np.asarray(y_true.cpu() if hasattr(y_true, "cpu") else y_true)
    y_pred = np.asarray(y_pred.cpu() if hasattr(y_pred, "cpu") else y_pred)

    if y_true.ndim == 1:
        y_true = y_true.reshape(-1, 1)
        y_pred = y_pred.reshape(-1, 1)

    n_dims = y_true.shape[1]
    if dim_names is None:
        dim_names = [f"dim_{i}" for i in range(n_dims)]

    # overall (uniform average across dims)
    overall_mse = float(mean_squared_error(y_true, y_pred))
    overall_r2 = float(r2_score(y_true, y_pred))

    result = {
        "n": int(y_true.shape[0]),
        "overall_mse": overall_mse,
        "overall_r2": overall_r2,
        "dims": {},
    }

    # per-dim
    if output_dir is not None:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

    for i in range(n_dims):
        x, y = y_true[:, i], y_pred[:, i]
        mse_i = float(mean_squared_error(x, y))
        rmse_i = float(np.sqrt(mse_i))
        r2_i = float(r2_score(x, y))
        # Mann-Whitney U: do the predictions come from the same distribution as the true
        # values? Unpaired, two-sided. Rank-biserial r = 2U/(n1 n2) - 1 in [-1, 1]; r > 0
        # means true values tend to be higher than predictions.
        mwu = mannwhitneyu(x, y, alternative="two-sided")
        result["dims"][dim_names[i]] = {
            "mse": mse_i,
            "rmse": rmse_i,
            "mae": float(mean_absolute_error(x, y)),
            "r2": r2_i,
            "mwu_u": float(mwu.statistic),
            "mwu_p": float(mwu.pvalue),
            "rank_biserial": float(2 * mwu.statistic / (len(x) * len(y)) - 1),
        }

        # scatter plot
        if output_dir is not None:
            plt.figure(figsize=(6, 6))
            highest = max(x.max(), y.max(), 0.01)
            plt.scatter(x, y, alpha=0.1, s=8)
            plt.plot([0, highest], [0, highest], color="red", lw=1, label="perfect")
            plt.xlabel("True")
            plt.ylabel("Predicted")
            plt.title(f"{run_name} — {dim_names[i]}")
            plt.text(
                0.02 * highest,
                0.95 * highest,
                f"MSE={mse_i:.5f}  RMSE={rmse_i:.5f}  R²={r2_i:.4f}",
                fontsize=8,
                va="top",
            )
            plt.legend(fontsize=8)
            plt.tight_layout()
            plt.savefig(output_dir / f"{dim_names[i]}.png", dpi=150)
            plt.close()

    return result


def graph_keys(dataset):
    """(timestamp, user) of the labelled nodes, in the order model.predict returns them."""
    import polars as pl
    import torch

    weeks = torch.cat([g.week[g.node_mask] for g in dataset]).numpy()
    users = torch.cat([g.user[g.node_mask] for g in dataset]).numpy()
    return pl.DataFrame({"week_days": weeks, "user": users}).select(
        pl.from_epoch("week_days", time_unit="d")
        .cast(pl.Datetime("us"))
        .alias("timestamp"),
        pl.col("user").cast(pl.UInt32),
    )


def save_predictions(
    y_true, y_pred, dim_names: list[str], output_dir: Path, *, keys=None
) -> None:
    """Test-set y_true / y_pred per target, keyed by (timestamp, user) when keys are given,
    so runs can be compared row by row (paired_tests)."""
    import polars as pl

    y_true = np.asarray(y_true.cpu() if hasattr(y_true, "cpu") else y_true).reshape(
        len(y_true), -1
    )
    y_pred = np.asarray(y_pred.cpu() if hasattr(y_pred, "cpu") else y_pred).reshape(
        len(y_pred), -1
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    frame = pl.DataFrame(
        {
            **{f"true_{d}": y_true[:, i] for i, d in enumerate(dim_names)},
            **{f"pred_{d}": y_pred[:, i] for i, d in enumerate(dim_names)},
        }
    )
    if keys is not None:
        frame = pl.concat([keys, frame], how="horizontal")
    frame.write_parquet(output_dir / "predictions.parquet")


def _numpy(a) -> np.ndarray:
    a = np.asarray(a.cpu() if hasattr(a, "cpu") else a, dtype=float)
    return a.reshape(len(a), -1)


def score_run(
    y_true, y_pred, exp: "Experiment", run_name: str, run_output: Path, keys
) -> dict:
    """Save the test predictions and return the metrics of one run. Fuzzy targets also get a
    "centroid" dim (defuzzified score = implied mean toxicity) and distribution metrics.
    """
    y_true, y_pred = _numpy(y_true), _numpy(y_pred)
    dims = list(exp.y_cols)
    distribution = parse_fuzzy_cols(dims) is not None
    if distribution:
        y_true = np.column_stack([y_true, centroid(y_true)])
        y_pred = np.column_stack([y_pred, centroid(y_pred)])
    save_predictions(
        y_true, y_pred, dims + ["centroid"] * distribution, run_output, keys=keys
    )

    n = len(dims)
    metrics = evaluate(
        y_true[:, :n],
        y_pred[:, :n],
        run_name=run_name,
        dim_names=dims,
        output_dir=run_output,
    )
    if distribution:
        metrics["dims"] |= evaluate(
            y_true[:, n:],
            y_pred[:, n:],
            run_name=run_name,
            dim_names=["centroid"],
            output_dir=run_output,
        )["dims"]
        metrics["distribution"] = distribution_metrics(y_true[:, :n], y_pred[:, :n])
    return metrics


def _print_metrics(metrics: dict, elapsed: float) -> None:
    print(
        f"  R²={metrics['overall_r2']:.4f}  MSE={metrics['overall_mse']:.5f}  ({elapsed:.0f}s)"
    )
    for dim, dm in metrics["dims"].items():
        print(f"    {dim}: R²={dm['r2']:.4f}  MSE={dm['mse']:.5f}  MAE={dm['mae']:.4f}")
    if "distribution" in metrics:
        print(
            "    "
            + "  ".join(f"{k}={v:.4f}" for k, v in metrics["distribution"].items())
        )


CONDITION_LABELS = {
    ("mean", "user"): "Training mean",
    ("HGBT", "user"): "HGBT, user features",
    ("HGBT", "user+network"): "HGBT, user + centrality features",
    ("MLP", "user+network"): "MLP, user + centrality features",
    ("GAT", "user"): "GAT, user features",
    ("GAT-edge", "user"): "GAT, user + edge features",
    ("HGBT", "shuffled+network"): "HGBT, shuffled user + centrality features",
    ("GAT-edge", "shuffled"): "GAT, shuffled user + edge features",
}


def _tex_num(x: float, digits: int = 3) -> str:
    return f"${x:.{digits}f}$"


def _tex_sci(x: float) -> str:
    """1.34e+09 -> $1.34 \\times 10^{9}$"""
    mantissa, exponent = f"{x:.2e}".split("e")
    return f"${mantissa} \\times 10^{{{int(exponent)}}}$"


def _fmt_int(n: int) -> str:
    return f"{n:,}".replace(",", "{,}")


def _tex_p(p: float) -> str:
    return "$<0.001$" if p < 0.001 else f"${p:.3f}$"


def _pct(x: float, digits: int = 1) -> str:
    """A skill score (or its bound) in percent of the reference's error, as the tables show it
    (since 2026-11-20); the csvs keep the fraction. 0 shows 0.0, not -0.0."""
    return f"${round(100 * x, digits) + 0.0:.{digits}f}$"


def _condition_label(experiment: dict) -> str:
    key = (experiment["architecture"], experiment["x_name"])
    return CONDITION_LABELS.get(
        key, f"{experiment['architecture']}, {experiment['x_name']}"
    )


def group_by_condition(results: list[dict]) -> dict[str, list[dict]]:
    """Seed runs of the same condition (architecture, X config, target, lag), in display order
    (MS1, MS2, ...; others after them in run order), so tables and figures do not depend on the
    order in which runs were trained or logged."""
    groups: dict[str, list[dict]] = {}
    for r in results:
        label = _condition_label(r["experiment"])
        if r["lag"]:
            label += f", lag {r['lag']}"
        groups.setdefault(label, []).append(r)
    rank = {label: i for i, label in enumerate(SHORT_LABELS)}
    return dict(sorted(groups.items(), key=lambda item: rank.get(item[0], len(rank))))


def _mean_sd(values: list[float], digits: int) -> str:
    values = np.asarray(values, dtype=float)
    sd = values.std(ddof=1) if len(values) > 1 else 0.0
    return f"${values.mean():.{digits}f}$ (${sd:.{digits}f}$)"


def write_results_table(
    results: list[dict],
    path: Path | str,
    *,
    n_test: int | None = None,
    label: str = "tab:model-results",
) -> None:
    """LaTeX (booktabs) table of test metrics + Mann-Whitney U per model setting, mean (SD) over
    the seed runs of each setting, one block per target. `results` are the dicts returned by
    run_experiment."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    groups = group_by_condition(results)
    n_seeds = max(len(runs) for runs in groups.values()) if groups else 0
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\small",
        r"\begin{tabular}{lrrrrr}",
        r"\toprule",
        r"Model setting & $R^2$ & MSE & MAE & $r_{rb}$ & $\max p$ \\",
        r"\midrule",
    ]
    dims = list(results[0]["dims"]) if results else []
    for dim in dims:
        if len(dims) > 1:
            lines.append(
                rf"\multicolumn{{6}}{{l}}{{\textit{{{dim.replace('_', r'\_')}}}}} \\"
            )
        for label, runs in groups.items():
            m = [r["dims"][dim] for r in runs]
            lines.append(
                f"{label} & {_mean_sd([x['r2'] for x in m], 3)} & {_mean_sd([x['mse'] for x in m], 4)}"
                f" & {_mean_sd([x['mae'] for x in m], 4)} & {_mean_sd([x['rank_biserial'] for x in m], 3)}"
                f" & {_tex_p(max(x['mwu_p'] for x in m))} \\\\"
            )
    n_text = f" ($n = {_fmt_int(n_test)}$ user-weeks)" if n_test else ""
    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        rf"\caption{{Prediction performance on the test set{n_text}: mean (SD) over {n_seeds}"
        r" training seeds. $r_{rb}$: rank-biserial correlation of a two-sided Mann-Whitney $U$"
        r" test of the predicted against the true toxicity distribution ($r_{rb} > 0$: true values"
        r" tend to be higher than predictions); $\max p$: its largest $p$-value over the seeds."
        r" The training mean and HGBT are deterministic, hence an SD of 0.}",
        rf"\label{{{label}}}",
        r"\end{table}",
    ]
    path.write_text("\n".join(lines) + "\n")


def rps_skill_per_run(groups: dict) -> dict[str, list[float]]:
    """Per condition, each run's RPS skill score against the training mean, 1 - RPS / RPS of the
    mean (its seeds averaged): the fit of the profile that replaces the centroid's R² (2026-11-18)."""
    mean = next(runs for runs in groups.values() if runs[0]["experiment"]["architecture"] == "mean")
    reference = float(np.mean([r["distribution"]["rps"] for r in mean]))
    # rounded so that the mean itself shows 0.000, not -0.000
    return {label: [round(1 - r["distribution"]["rps"] / reference, 12) + 0.0 for r in runs] for label, runs in groups.items()}


def within_metrics_per_run(groups: dict, output_dir: Path) -> dict[str, list[dict]]:
    """Per condition, each run's errors within the week, from its predictions (within_week_metrics:
    EMD, RPS, Brier, centroid MAE and the RPS skill score against each week's mean profile, so every
    constant scores 0), as paired_tests' WITHIN; the mean of the skill over the seeds equals the skill
    of the errors averaged over the seeds."""
    import polars as pl

    out = {}
    for label, runs in groups.items():
        cols = runs[0]["experiment"]["y_cols"]
        out[label] = []
        for r in runs:
            f = pl.read_parquet(Path(output_dir) / r["run_name"] / "predictions.parquet").sort("timestamp", "user")
            y = f.select(f"true_{c}" for c in cols).to_numpy()
            p = f.select(f"pred_{c}" for c in cols).to_numpy()
            week = f["timestamp"].rank("dense").cast(pl.Int64).to_numpy() - 1
            m = within_week_metrics(y, p, week)
            out[label].append(m | {"skill": round(m["skill"], 12) + 0.0})  # the mean shows 0.000, not -0.000
    return out


def test_mean_metrics(groups: dict, output_dir: Path) -> tuple[dict, dict, float]:
    """A constant at the mean true profile of the test set (an oracle: it uses the test targets), as a
    reference: on all errors it gains only from the level shift between the periods; within the week it
    equals the training mean. Returns its distribution_metrics, within_week_metrics and RPS skill against
    the training mean (as rps_skill_per_run)."""
    import polars as pl

    runs = next(runs for runs in groups.values() if runs[0]["experiment"]["architecture"] == "mean")
    cols = runs[0]["experiment"]["y_cols"]
    f = pl.read_parquet(Path(output_dir) / runs[0]["run_name"] / "predictions.parquet").sort("timestamp", "user")
    y = f.select(f"true_{c}" for c in cols).to_numpy()
    q = np.broadcast_to(y.mean(axis=0), y.shape)
    week = f["timestamp"].rank("dense").cast(pl.Int64).to_numpy() - 1
    full = distribution_metrics(y, q) | {"mae": float(np.abs(centroid(y) - centroid(q)).mean())}
    within = within_week_metrics(y, q, week)
    within["skill"] = round(within["skill"], 12) + 0.0
    reference = float(np.mean([r["distribution"]["rps"] for r in runs]))
    return full, within, 1 - full["rps"] / reference


def _mean_sd_lines(name: str, columns: list[tuple[list[float], int]]) -> list[str]:
    """A table row of the means over the seeds and, where any SD is not zero at its precision, a
    second row below with the SDs in small type in brackets (so wide tables keep their width)."""
    means, sds = [], []
    for values, digits in columns:
        v = np.asarray(values, dtype=float)
        sd = v.std(ddof=1) if len(v) > 1 else 0.0
        means.append(f"${v.mean():.{digits}f}$")
        sds.append(rf"{{\scriptsize (${sd:.{digits}f}$)}}" if round(sd, digits) > 0 else "")
    lines = [f"{name} & " + " & ".join(means) + r" \\"]
    if any(sds):
        lines.append(" & " + " & ".join(sds) + r" \\[1pt]")
    return lines


def _within_all_header(groups: list[str], period: str, first: int = 2) -> list[str]:
    """Two header rows: each measure over a pair of columns, within the period and on all errors."""
    spans = " & ".join(rf"\multicolumn{{2}}{{c}}{{{g}}}" for g in groups)
    rules = " ".join(rf"\cmidrule(lr){{{first + 2 * k}-{first + 2 * k + 1}}}" for k in range(len(groups)))
    pairs = " & ".join(rf"Within the {period} & All errors" for _ in groups)
    return [spans, rules, pairs]


def write_fuzzy_results_table(
    results: list[dict],
    path: Path | str,
    *,
    n_sets: int,
    n_test: int | None = None,
    period: str = "week",
    label: str | None = None,
    output_dir: Path | None = None,
) -> None:
    """LaTeX (booktabs) table for fuzzy-membership targets: every distribution metric and the error
    of the centroid (implied mean toxicity), within the period (from the runs' predictions in
    output_dir) and on all errors, mean (SD) over the seed runs of each condition. KL only on all
    errors: the week-centred residuals are no distribution. period names the time unit."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    groups = group_by_condition(results)
    n_seeds = max(len(runs) for runs in groups.values()) if groups else 0
    spans, rules, pairs = _within_all_header(["EMD", "RPS", "Brier", r"RPS skill (\%)", "Centroid MAE"], period, first=3)
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{2pt}",
        r"\resizebox{\linewidth}{!}{%",  # twelve columns: scaled to the text width
        r"\begin{tabular}{l" + "r" * 11 + "}",
        r"\toprule",
        r" & KL & " + spans + r" \\",
        rules,
        r"Model setting & All errors & " + pairs.replace(rf"Within the {period}", "Within") + r" \\",
        r"\midrule",
    ]
    skill = rps_skill_per_run(groups)
    within = within_metrics_per_run(groups, output_dir)
    for condition, runs in groups.items():
        d = [r["distribution"] for r in runs]
        c = [r["dims"]["centroid"] for r in runs]
        w = within[condition]
        lines += _mean_sd_lines(short_label(condition), [
            ([x["kl"] for x in d], 4),
            ([x["emd"] for x in w], 4), ([x["emd"] for x in d], 4),
            ([x["rps"] for x in w], 4), ([x["rps"] for x in d], 4),
            ([x["brier"] for x in w], 4), ([x["brier"] for x in d], 4),
            ([100 * x["skill"] for x in w], 1), ([100 * v for v in skill[condition]], 1),
            ([x["mae"] for x in w], 4), ([x["mae"] for x in c], 4),
        ])
    # the test-set mean as a reference row (2026-11-19): how much following the level shift alone gains
    full, w, test_skill = test_mean_metrics(groups, output_dir)
    lines += [
        r"\midrule",
        r"\multicolumn{12}{l}{\textit{Reference (not a model setting)}} \\",
        *_mean_sd_lines("Test-set mean", [
            ([full["kl"]], 4),
            ([w["emd"]], 4), ([full["emd"]], 4),
            ([w["rps"]], 4), ([full["rps"]], 4),
            ([w["brier"]], 4), ([full["brier"]], 4),
            ([100 * w["skill"]], 1), ([100 * test_skill], 1),
            ([w["mae"]], 4), ([full["mae"]], 4),
        ]),
    ]
    n_text = f" ($n = {_fmt_int(n_test)}$ user-{period}s)" if n_test else ""
    lines += [
        r"\bottomrule",
        r"\end{tabular}}",
        # 2026-11-30: shortened as in the report (Overleaf); the measures are defined in the text
        rf"\caption{{All accuracy measures on the test set{n_text}, $K = {n_sets}$ fuzzy sets: mean over"
        rf" {_n_experiments(n_seeds)} training seeds (SD in brackets, where not zero). Lower is better, except the RPS"
        r" skill (in percent). Centroid MAE: the error of the predicted mean toxicity. KL only on all errors."
        r" Test-set mean: a constant at the mean true profile of the test set, a reference that is not a model."
        r" Measures as defined in Section~\ref{sec:methodology:training}.}",
        rf"\label{{{label or f'tab:model-results-fuzzy{n_sets}'}}}",
        r"\end{table}",
    ]
    path.write_text("\n".join(lines) + "\n")


def error_measures(y_cols: list[str]) -> dict:
    """Per-row error measures for the paired tests, as {name: fn(predictions frame) -> array}.
    The first is the primary one, a mean squared error (its effect is the skill score; see
    primary_components): of the target for scalar targets, the RPS of the whole profile for
    fuzzy targets. Fuzzy targets add the squared error of the centroid (= mean toxicity, the
    primary measure until 2026-11-18), EMD and KL as secondary, descriptive measures, and the
    centroid's and the EMD's within the week (CENTROID_WITHIN, EMD_WITHIN: of the residuals minus
    their weekly mean, as WITHIN), shown since 2026-11-19, when the tables moved to within the week.
    """

    def squared_error(dim):
        return (
            lambda f: (f[f"pred_{dim}"].to_numpy() - f[f"true_{dim}"].to_numpy()) ** 2
        )

    if parse_fuzzy_cols(y_cols) is None:
        return {dim: squared_error(dim) for dim in y_cols}

    def vectors(f):
        return (
            f.select(f"true_{c}" for c in y_cols).to_numpy(),
            f.select(f"pred_{c}" for c in y_cols).to_numpy(),
        )

    import polars as pl

    def week(f):
        return f["timestamp"].rank("dense").cast(pl.Int64).to_numpy() - 1

    def centroid_within(f):
        error = (f["pred_centroid"].to_numpy() - f["true_centroid"].to_numpy())[:, None]
        return week_centred(error, week(f))[:, 0] ** 2

    return {
        "RPS": lambda f: per_row_rps(*vectors(f)),
        "centroid": squared_error("centroid"),
        "EMD": lambda f: per_row_emd(*vectors(f)),
        "KL": lambda f: per_row_kl(*vectors(f)),
        CENTROID_WITHIN: centroid_within,
        EMD_WITHIN: lambda f: per_row_emd_within(*vectors(f), week(f)),
    }


def primary_components(y_cols: list[str]):
    """fn(predictions frame) -> (true, pred), both (rows, m): the components whose mean squared
    difference is the primary error measure. Scalar targets: the target itself (m = 1). Fuzzy
    targets: the cumulative memberships at the K - 1 set boundaries, so the mean over the
    components is the RPS (per_row_rps). paired_tests centres them per week for WITHIN and takes
    Var(y) of them for ΔR²."""
    fuzzy = parse_fuzzy_cols(y_cols) is not None
    dim = y_cols[0]

    def components(f):
        if not fuzzy:
            return (
                f[f"true_{dim}"].to_numpy()[:, None],
                f[f"pred_{dim}"].to_numpy()[:, None],
            )
        true, pred = (
            np.cumsum(f.select(f"{side}_{c}" for c in y_cols).to_numpy(), axis=1)[:, :-1]
            for side in ("true", "pred")
        )
        return true, pred

    return components


WITHIN = "within week"  # paired_tests' week-centred primary measure (RPS for fuzzy targets)
CENTROID_WITHIN = "centroid within week"  # secondary measures (error_measures)
EMD_WITHIN = "EMD within week"


def _holm(p: list[float]) -> list[float]:
    order, adjusted, running = np.argsort(p), [0.0] * len(p), 0.0
    for k, idx in enumerate(order):
        running = max(running, min(1.0, (len(p) - k) * p[idx]))
        adjusted[idx] = running
    return adjusted


# Bump when what the bootstrap draws or sums changes (resampling, error measures), so cached
# draws are redrawn; changes to the statistics computed from them need no bump.
BOOTSTRAP_FORMAT = 1


def _bootstrap_draws(err, groups, measures, week, user, y, y_within, n_bootstrap, seed, chunk) -> "pl.DataFrame":
    """paired_tests' two-way cluster bootstrap: per draw (row), the weighted error sum per
    condition and measure ("label|measure"), the total weight, and the weighted sums of the
    targets and their squares per component ("y_sum|j", "y_sq|j"; "yw_..." week-centred)."""
    import polars as pl

    n_weeks, n_users, n_comp = week.max() + 1, user.max() + 1, y.shape[1]
    rng = np.random.default_rng(seed)
    sums = {k: np.empty(n_bootstrap) for k in err}
    total = np.empty(n_bootstrap)
    y_sum, y_sq, yw_sum, yw_sq = (np.empty((n_bootstrap, n_comp)) for _ in range(4))
    for start in range(0, n_bootstrap, chunk):
        b = min(chunk, n_bootstrap - start)
        w = (
            rng.multinomial(n_weeks, np.full(n_weeks, 1 / n_weeks), size=b)[:, week]
            * rng.multinomial(n_users, np.full(n_users, 1 / n_users), size=b)[:, user]
        ).astype(float)
        total[start : start + b] = w.sum(1)
        y_sum[start : start + b], y_sq[start : start + b] = w @ y, w @ y**2
        yw_sum[start : start + b], yw_sq[start : start + b] = (
            w @ y_within,
            w @ y_within**2,
        )
        for label, runs in groups.items():
            s = len(runs)
            seed_counts = rng.multinomial(s, np.full(s, 1 / s), size=b) / s
            for dim in measures:
                sums[label, dim][start : start + b] = (
                    (seed_counts @ err[label, dim]) * w
                ).sum(1)
    return pl.DataFrame(
        {
            "total": total,
            **{f"{name}|{j}": a[:, j] for name, a in (("y_sum", y_sum), ("y_sq", y_sq), ("yw_sum", yw_sum), ("yw_sq", yw_sq))
               for j in range(n_comp)},
            **{f"{label}|{dim}": v for (label, dim), v in sums.items()},
        }
    )


def _cached_draws(directory: Path, signature: dict, compute) -> "pl.DataFrame":
    """The bootstrap draws for this signature (runs' predictions, rows, settings), from
    <directory>/<hash>.parquet if drawn before, else drawn and saved there."""
    import hashlib
    import json

    import polars as pl

    key = hashlib.sha1(json.dumps(signature, sort_keys=True, default=str).encode()).hexdigest()[:16]
    path = Path(directory) / f"{key}.parquet"
    if path.exists():
        return pl.read_parquet(path)
    frame = compute()
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.write_parquet(path)
    path.with_suffix(".json").write_text(json.dumps(signature, indent=2, default=str))
    return frame


def paired_tests(
    results: list[dict],
    output_dir: Path,
    contrasts: list[tuple[str, tuple[str, str], tuple[str, str]]],
    *,
    n_bootstrap: int = 2000,
    seed: int = 0,
    equivalence_bound: float = 0.02,
    chunk: int = 100,
    rows: "pl.DataFrame | None" = None,
) -> "pl.DataFrame":
    """Planned contrasts between conditions on the SAME test user-weeks.

    rows: (timestamp, user) keys to restrict the test set to, e.g. one degree band (subgroup
    analyses); the bootstrap then resamples the weeks and users of that subset.

    contrasts: (name, condition A, condition B), a condition being (architecture, x_name);
    A is the simpler model, so a positive effect means B is more accurate. Only these pairs are
    tested, not all pairs: one contrast per experiment keeps the number of tests small.

    Errors (error_measures) are averaged over the seed runs of a condition. Uncertainty comes
    from a two-way cluster ("pigeonhole") bootstrap (Owen 2007): every draw resamples the test
    WEEKS and the test USERS independently with replacement, and a user-week enters with weight
    (times its week was drawn) x (times its user was drawn). Users in a week share a reply graph
    and a user's weeks share the user, so neither user-weeks nor one-way clusters are
    independent. The two-way variance is mildly conservative. Each draw also resamples the seed
    runs of every condition (training noise; HGBT and the mean are near-deterministic).

    Primary measure (squared error): the effect is the skill score of B over A,
        S = 1 - MSE_B / MSE_A = (MSE_A - MSE_B) / MSE_A,
    the share of A's error that B removes (a skill score with A as the reference forecast;
    Murphy 1988, Wilks 2011). For fuzzy targets the squared error is the RPS (ranked probability
    score; Epstein 1969), the mean squared error of the cumulative profile over the K - 1 set
    boundaries, so that the whole predicted distribution is evaluated, not only its centroid
    (supervisor's request, 2026-11-18). Until 2026-11-18 the effect was Cohen's f² = S / (1 - S)
    of the centroid; the bound 0.02, set before the analysis as Cohen's (1988) small effect, is
    kept for S (f² = 0.02 is S = 0.0196): about a tenth of the RPS skill of the user history
    over the training mean (~0.20), a check made after the results.
    It comes with ΔR² = R²_B - R²_A = (MSE_A - MSE_B) / Var(y), the same contrast on the scale of
    explained variance (same sign, same tests; Var(y) on the bootstrap sample). For the RPS, Var(y)
    is the RPS of predicting the mean profile of the test set, so ΔR² is the difference in RPS skill
    against that reference.
    - p_diff: two-sided bootstrap p of S = 0, Holm-corrected (see below).
    - p_tost: equivalence (two one-sided tests, Lakens 2017) against Cohen's "small" effect,
      |S| < equivalence_bound (0.02), Holm-corrected (see below).
    - min_bound: the smallest equivalence bound the TOST would still reject at .05 (uncorrected),
      max |5th, 95th percentile| of the draws, i.e. the outer end of the 90% CI: how small the
      effect is shown to be, for readers who prefer another bound than 0.02.
    - outcome: "different" (p_diff < .05, not equivalent), "trivial" (different but smaller
      than small), "equivalent", "inconclusive" (Lakens et al. 2018).
    Within-week measure (WITHIN): the same S, ΔR² and tests on the squared errors after
    removing each run's mean error per week (and the targets' weekly mean for ΔR²); for fuzzy
    targets per set boundary, before squaring and averaging into the RPS. It only
    rewards telling users apart within a week, not following a shift in the overall level of
    toxicity between periods, which a model can do without any information about individual
    users (the GATs track the lower test-period level, the trees cannot). The weekly means are
    taken on the (restricted) test set, once, not per bootstrap draw.
    Holm runs over one family per test type: every contrast on both tested measures (all errors and
    within the week). The within-week measure was added after the first analysis, so neither is
    treated as the only primary one; p_diff and p_tost are corrected separately, since the
    two tests answer different questions and only their combination gives the outcome.
    - p_wilcoxon: supplementary, the textbook non-parametric paired test: a two-sided Wilcoxon
      signed-rank test of the WEEKLY mean error differences A - B (seed-averaged errors), Holm over
      the same family. Weeks, not user-weeks, are the units, since the user-weeks of a week share a
      graph (a signed-rank test on all user-weeks would treat them as independent); users recurring
      over weeks are not accounted for, and it tests the median weekly difference, not S, so it
      does not enter the outcome.
    - p_ttest: supplementary, its parametric counterpart: a two-sided paired t-test of the same
      weekly mean differences (mean difference = 0), Holm over the same family. Unlike the
      signed-rank test it tests the mean, so it is the closest classical test to S (a
      Diebold-Mariano test with weeks as the units); it assumes roughly normal weekly means.
    Secondary measures (centroid, EMD, KL): mean difference A - B with its 95% CI, and the
    skill score (A - B) / A (rel_effect, with CI), no tests: for the centroid's squared error, the
    MSE skill of the predicted mean toxicity (its f² was the primary effect before 2026-11-18).
    """
    import polars as pl

    keys = ["timestamp", "user"]
    groups = group_by_condition(results)
    by_condition = {
        (runs[0]["experiment"]["architecture"], runs[0]["experiment"]["x_name"]): label
        for label, runs in groups.items()
    }
    missing = {c for _, a, b in contrasts for c in (a, b)} - set(by_condition)
    if missing:
        raise ValueError(f"Contrasts use conditions without runs: {sorted(missing)}")
    frames = {
        r["run_name"]: pl.read_parquet(
            Path(output_dir) / r["run_name"] / "predictions.parquet"
        )
        for runs in groups.values()
        for r in runs
    }
    y_cols = results[0]["experiment"]["y_cols"]
    measures = error_measures(y_cols)
    primary_dim = next(iter(measures))
    components = primary_components(y_cols)
    n_comp = components(next(iter(frames.values())).head(1))[0].shape[1]
    joined, n_rows = None, {}
    for name, frame in frames.items():
        n_rows[name] = frame.height
        true, pred = components(frame)
        part = frame.select(keys).with_columns(
            *(pl.Series(f"{name}|{dim}", fn(frame)) for dim, fn in measures.items()),
            *(
                pl.Series(f"{name}|signed{j}", pred[:, j] - true[:, j])
                for j in range(n_comp)
            ),
        )
        joined = part if joined is None else joined.join(part, on=keys, how="inner")
    if len(set(n_rows.values())) != 1 or joined.height != next(iter(n_rows.values())):
        raise ValueError(
            f"Runs were not evaluated on the same user-weeks: {n_rows}, joined {joined.height}"
        )
    first = next(iter(frames.values()))
    true = components(first)[0]
    joined = joined.join(
        first.select(keys).with_columns(
            *(pl.Series(f"_y{j}", true[:, j]) for j in range(n_comp))
        ),
        on=keys,
    )
    if rows is not None:
        joined = joined.join(rows.select(keys), on=keys, how="semi")

    def centred(col: str) -> "pl.Expr":
        return pl.col(col) - pl.col(col).mean().over("timestamp")

    # within-week errors: each run's signed error per component minus its weekly mean, squared,
    # averaged over the components (for fuzzy targets: the RPS of the week-centred profile)
    joined = joined.with_columns(
        *(
            pl.mean_horizontal(
                centred(f"{n}|signed{j}").pow(2) for j in range(n_comp)
            ).alias(f"{n}|{WITHIN}")
            for n in frames
        ),
        *(centred(f"_y{j}").alias(f"_y_within{j}") for j in range(n_comp)),
    )
    tested_dims = [primary_dim, WITHIN]
    measures = {
        primary_dim: measures[primary_dim],
        WITHIN: None,
        **{d: f for d, f in measures.items() if d != primary_dim},
    }
    y = joined.select(f"_y{j}" for j in range(n_comp)).to_numpy()
    y_within = joined.select(f"_y_within{j}" for j in range(n_comp)).to_numpy()

    week = joined["timestamp"].rank("dense").cast(pl.Int64).to_numpy() - 1
    user = joined["user"].rank("dense").cast(pl.Int64).to_numpy() - 1
    n_weeks, n_users = week.max() + 1, user.max() + 1
    # (seeds, rows) errors per condition and measure
    err = {
        (label, dim): np.vstack(
            [joined[f"{r['run_name']}|{dim}"].to_numpy() for r in runs]
        )
        for label, runs in groups.items()
        for dim in measures
    }

    # bootstrap: per draw, weighted error sums per (condition, measure) and the total weight,
    # cached (only the statistics below are recomputed on a rerun). The predictions' times are
    # whole seconds: zip keeps no fractions, so an unzipped copy still finds its cached draws
    signature = {
        "format": BOOTSTRAP_FORMAT,
        "runs": {
            r["run_name"]: int((Path(output_dir) / r["run_name"] / "predictions.parquet").stat().st_mtime)
            for runs in groups.values()
            for r in runs
        },
        "rows": str(joined.select(keys).hash_rows().sum()),
        "measures": list(measures),
        "n_bootstrap": n_bootstrap,
        "seed": seed,
        "chunk": chunk,
    }
    draws_frame = _cached_draws(
        Path(output_dir) / "bootstrap",
        signature,
        lambda: _bootstrap_draws(err, groups, measures, week, user, y, y_within, n_bootstrap, seed, chunk),
    )
    sums = {k: draws_frame[f"{k[0]}|{k[1]}"].to_numpy() for k in err}
    total = draws_frame["total"].to_numpy()
    y_sum, y_sq, yw_sum, yw_sq = (
        draws_frame.select(f"{name}|{j}" for j in range(n_comp)).to_numpy()
        for name in ("y_sum", "y_sq", "yw_sum", "yw_sq")
    )

    def boot_p(draws: np.ndarray, at_least: float) -> float:
        """One-sided bootstrap p of the statistic being >= at_least, (count + 1) / (B + 1)."""
        return float(((draws >= at_least).sum() + 1) / (len(draws) + 1))

    week_rows = np.bincount(week, minlength=n_weeks)

    def weekly_mean(values: np.ndarray) -> np.ndarray:
        return np.bincount(week, weights=values, minlength=n_weeks) / week_rows

    # Var(y) on each bootstrap sample (of the week-centred targets for the within-week measure),
    # averaged over the components: for fuzzy targets the RPS of predicting the mean profile, so
    # ΔR² is the difference in RPS skill against that reference
    var_draws = {
        primary_dim: (y_sq / total[:, None] - (y_sum / total[:, None]) ** 2).mean(1),
        WITHIN: (yw_sq / total[:, None] - (yw_sum / total[:, None]) ** 2).mean(1),
    }
    var_full = {primary_dim: y.var(0).mean(), WITHIN: y_within.var(0).mean()}
    out = []
    for dim in measures:
        primary = dim in tested_dims
        for name, cond_a, cond_b in contrasts:
            a, b = by_condition[cond_a], by_condition[cond_b]
            mean_a, mean_b = err[a, dim].mean(), err[b, dim].mean()
            if primary:  # skill score of B over A
                observed = (mean_a - mean_b) / mean_a
                draws = (sums[a, dim] - sums[b, dim]) / sums[a, dim]
            else:
                observed = mean_a - mean_b
                draws = (sums[a, dim] - sums[b, dim]) / total
                rel_draws = (sums[a, dim] - sums[b, dim]) / sums[a, dim]
            row = {
                "measure": dim,
                "statistic": "skill" if primary else "diff",
                "contrast": name,
                "a": a,
                "b": b,
                "n": joined.height,
                "error_a": float(mean_a),
                "error_b": float(mean_b),
                "effect": float(observed),
                "ci_low": float(np.percentile(draws, 2.5)),
                "ci_high": float(np.percentile(draws, 97.5)),
            }
            if primary:
                r2_draws = (sums[a, dim] - sums[b, dim]) / total / var_draws[dim]
                row |= {
                    "delta_r2": float((mean_a - mean_b) / var_full[dim]),
                    "delta_r2_low": float(np.percentile(r2_draws, 2.5)),
                    "delta_r2_high": float(np.percentile(r2_draws, 97.5)),
                    "p_diff": min(
                        1.0, 2 * min(boot_p(draws, 0.0), boot_p(-draws, 0.0))
                    ),
                    "p_tost": max(
                        boot_p(draws, equivalence_bound), boot_p(-draws, equivalence_bound)
                    ),
                    "bound": equivalence_bound,
                    "min_bound": float(np.abs(np.percentile(draws, [5, 95])).max()),
                    "n_periods": int(n_weeks),
                    "p_wilcoxon": float(
                        wilcoxon(
                            weekly_diff := weekly_mean(
                                err[a, dim].mean(0) - err[b, dim].mean(0)
                            )
                        ).pvalue
                    ),
                    "p_ttest": float(ttest_1samp(weekly_diff, 0.0).pvalue),
                }
            else:
                row |= {
                    "rel_effect": float(observed / mean_a),
                    "rel_low": float(np.percentile(rel_draws, 2.5)),
                    "rel_high": float(np.percentile(rel_draws, 97.5)),
                }
            out.append(row)
    tests = pl.DataFrame(out, infer_schema_length=None)
    # Holm over all contrasts on both tested measures: one family per test type
    p_diff, p_tost, p_wilcoxon, p_ttest = ([None] * tests.height for _ in range(4))
    idx = [i for i, m in enumerate(tests["measure"]) if m in tested_dims]
    for i, d, t, w, tt in zip(
        idx,
        *(
            _holm(tests[c].gather(idx).to_list())
            for c in ("p_diff", "p_tost", "p_wilcoxon", "p_ttest")
        ),
    ):
        p_diff[i], p_tost[i], p_wilcoxon[i], p_ttest[i] = d, t, w, tt
    outcome = [
        (
            None
            if d is None
            else (
                ("trivial" if t < 0.05 else "different")
                if d < 0.05
                else ("equivalent" if t < 0.05 else "inconclusive")
            )
        )
        for d, t in zip(p_diff, p_tost)
    ]
    return tests.with_columns(
        pl.Series("p_diff_holm", p_diff, dtype=pl.Float64),
        pl.Series("p_tost_holm", p_tost, dtype=pl.Float64),
        pl.Series("p_wilcoxon_holm", p_wilcoxon, dtype=pl.Float64),
        pl.Series("p_ttest_holm", p_ttest, dtype=pl.Float64),
        pl.Series("outcome", outcome, dtype=pl.String),
    )


# Display names of the model settings (MS1-MS8) and planned contrasts (E1-E7). Display only: the
# internal condition labels (CONDITION_LABELS), contrast names (main.CONTRASTS) and run names stay
# as they are, since caches and results.csv are keyed by them.
SHORT_LABELS = {
    "Training mean": "MS1 Training mean",
    "HGBT, user features": "MS2 HGBT",
    "HGBT, user + centrality features": "MS3 HGBT + centrality",
    "MLP, user + centrality features": "MS4 MLP + centrality",
    "GAT, user features": "MS5 GAT",
    "GAT, user + edge features": "MS6 GAT-edge",
    "HGBT, shuffled user + centrality features": "MS7 HGBT, network only",
    "GAT, shuffled user + edge features": "MS8 GAT-edge, network only",
}
# H5 (MLP + centralities vs GAT) was added after the first full run; it is shown as E4, next to E3 (same GAT)
CONTRAST_DISPLAY = {
    "H1": "E1",
    "H2": "E2",
    "H3": "E3",
    "H5": "E4",
    "H4": "E5",
    "N1": "E6",
    "N2": "E7",
}
CONTRAST_ADDS = (
    {  # what the richer model B of each experiment adds to A, in plain words
        "E1": "user features",
        "E2": "centrality measures",
        "E3": "learned network structure",
        "E4": "learned structure, one family",
        "E5": "tie attributes",
        "E6": "centralities alone",
        "E7": "network alone",
    }
)
NUMBER_WORDS = {4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight"}


def _n_experiments(n: int) -> str:
    return NUMBER_WORDS.get(n, str(n))


VERDICTS = {
    "different": "improves",
    "equivalent": "no difference",
    "trivial": "negligible",
    "inconclusive": "inconclusive",
}
# Captions point to the report's model-settings table instead of repeating it in every table
CONDITION_KEY = r"Model settings MS1--MS8 as in Table~\ref{tab:experiments:conditions}."


def _mean_sd_nonzero(values: list[float], digits: int) -> str:
    """Mean, with the SD over the seeds in small type in brackets, only where it is not zero at this
    precision."""
    v = np.asarray(values, dtype=float)
    sd = v.std(ddof=1) if len(v) > 1 else 0.0
    return f"${v.mean():.{digits}f}$" + (
        rf" {{\scriptsize (${sd:.{digits}f}$)}}" if round(sd, digits) > 0 else ""
    )


def contrast_name(name: str) -> str:
    return CONTRAST_DISPLAY.get(name, name)


def contrast_rank(name: str) -> int:
    """Position of an internal contrast name in display order (E1, E2, ...), others last."""
    order = list(CONTRAST_DISPLAY)
    return order.index(name) if name in order else len(order)


def short_label(label: str) -> str:
    return SHORT_LABELS.get(label, label)


# The column of the smallest equivalence bound the TOST would accept (2026-11-29: was "Shown $<$",
# obscure), on two lines so it is no wider than its numbers
SMALLEST_BOUND_HEADER = r"\begin{tabular}[t]{@{}l@{}}Smallest\\ bound (\%)\end{tabular}"


def write_paired_table(
    tests: "pl.DataFrame",
    path: Path | str,
    *,
    n_sets: int | None = None,
    period: str = "week",
    label: str | None = None,
) -> None:
    """LaTeX (booktabs) table of paired_tests output; n_sets for fuzzy-membership targets (whose
    caption points to the slim main table, label + "-main", for p and p_TOST).
    period names the time unit in the caption."""
    import polars as pl

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    n = tests["n"][0] if tests.height else 0
    bound = tests.filter(pl.col("statistic") == "skill")["bound"][0]
    # Both tested measures, the whole Holm family: the skill (on the RPS for fuzzy targets) within the
    # period, then on all errors (2026-11-29: replaced the centroid's skill, which repeated the RPS's
    # to ±0.1 and had no tests; it stays in paired_tests.csv with ΔEMD and ΔR²).
    skill = tests.filter(pl.col("statistic") == "skill")
    shown = [WITHIN] + [m for m in skill["measure"].unique(maintain_order=True) if m != WITHIN]
    on = " on the RPS" if n_sets else ""
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\small",
        r"\begin{tabular}{llrrrrrrl}",
        r"\toprule",
        r" & Compares & Effect (\%) [95\% CI] & $p$ & $p_{\mathrm{TOST}}$ & " + SMALLEST_BOUND_HEADER
        + r" & $p_{\mathrm{W}}$ & $p_t$ & Verdict \\",
        r"\midrule",
    ]
    for i, measure in enumerate(shown):
        part = skill.filter(pl.col("measure") == measure)
        header = rf"Skill{on} within the {period}" if measure == WITHIN else rf"Skill{on} on all errors"
        if i:
            lines.append(r"\addlinespace")
        lines.append(rf"\multicolumn{{9}}{{l}}{{\textit{{{header}}}}} \\")
        for row in sorted(part.iter_rows(named=True), key=lambda r: contrast_rank(r["contrast"])):
            a, b = (
                short_label(row["a"]).split(" ")[0],
                short_label(row["b"]).split(" ")[0],
            )
            lines.append(
                f"{contrast_name(row['contrast'])} & {a} $\\to$ {b} & {_pct(row['effect'])}"
                f" [{_pct(row['ci_low'])}, {_pct(row['ci_high'])}]"
                f" & {_tex_p(row['p_diff_holm'])} & {_tex_p(row['p_tost_holm'])} & {_pct(row['min_bound'])}"
                f" & {_tex_p(row['p_wilcoxon_holm'])} & {_tex_p(row['p_ttest_holm'])} & {VERDICTS[row['outcome']]} \\\\"
            )
    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        # 2026-11-30: shortened as in the report (Overleaf); p and p_TOST are defined with the main table
        rf"\caption{{All tests of the {_n_experiments(tests['contrast'].n_unique())} experiments"
        rf" ({_fmt_int(n)} test user-{period}s"
        + (rf", $K = {n_sets}$" if n_sets else "")
        + rf"), within the {period} and on all errors. Effect: skill score of B over A"
        + (" on the RPS" if n_sets else "")
        + r", in percent of A's error, with 95\% CI. "
        + (rf"$p$, $p_{{\mathrm{{TOST}}}}$: as in Table~\ref{{{label}-main}}," if n_sets and label else
           rf"$p$: test of skill $= 0$; $p_{{\mathrm{{TOST}}}}$: equivalence test of $|\text{{skill}}| < {100 * bound:g}\%$; both")
        + rf" Holm-corrected over the {skill.height} tests. $p_{{\mathrm{{W}}}}$, $p_t$: supplementary Wilcoxon signed-rank"
        rf" and paired $t$-test of the {period}ly mean error differences ({tests['n_periods'][0]} test {period}s),"
        r" Holm-corrected like $p$.}",
        rf"\label{{{label or 'tab:paired-tests' + (f'-fuzzy{n_sets}' if n_sets else '')}}}",
        r"\end{table}",
    ]
    path.write_text("\n".join(lines) + "\n")


def write_paired_table_main(
    tests: "pl.DataFrame",
    path: Path | str,
    *,
    period: str = "week",
    label: str,
    full_label: str,
) -> None:
    """Slim main-text version of the paired-tests table: one row per planned contrast with its skill
    within the period, the test of no difference and the equivalence test (Holm-corrected p's, and the
    smallest bound the equivalence test would accept) and the verdict in plain words (on all errors only in contrast_plots' figure, since 2026-11-19).
    The supplementary p-values, ΔR² and the centroid stay in the full table (write_paired_table), which is for
    the appendix.
    """
    import polars as pl

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    f2 = tests.filter(pl.col("statistic") == "skill")
    bound = f2["bound"][0]
    # fuzzy targets (with a centroid among the secondary measures) are tested on the RPS
    on = " on the RPS" if "centroid" in tests["measure"] else ""
    within = {
        r["contrast"]: r
        for r in f2.filter(pl.col("measure") == WITHIN).iter_rows(named=True)
    }

    def cells(row: dict) -> str:
        return (f"{_pct(row['effect'])} [{_pct(row['ci_low'])}, {_pct(row['ci_high'])}] & {_tex_p(row['p_diff_holm'])}"
                f" & {_tex_p(row['p_tost_holm'])}"
                f" & {_pct(row['min_bound'])} & {VERDICTS[row['outcome']]}")

    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\small",
        r"\setlength{\tabcolsep}{3pt}",
        r"\begin{tabular}{lllrrrrl}",
        r"\toprule",
        rf" & Compares & Adds & {_top_lines(rf'Skill within the {period} (\%) [95\% CI]', width=20)}"
        rf" & $p$ & $p_{{\mathrm{{TOST}}}}$ & {SMALLEST_BOUND_HEADER} & Verdict \\",
        r"\midrule",
    ]
    for contrast, row in within.items():
        name = contrast_name(contrast)
        a, b = short_label(row["a"]).split(" ")[0], short_label(row["b"]).split(" ")[0]
        lines.append(
            f"{name} & {a} $\\to$ {b} & {_top_lines(CONTRAST_ADDS.get(name, '').replace('learned network', 'learned'), width=20)} & {cells(row)} \\\\"
        )
    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        # 2026-11-30: shortened as in the report (Overleaf); the tests are defined in the text
        rf"\caption{{The {_n_experiments(len(within))} experiments within the {period}: skill score of the richer setting B over the simpler setting A"
        rf"{on}, in percent of A's error, with 95\% CI."
        rf" $p$: test of skill $= 0$; $p_{{\mathrm{{TOST}}}}$: equivalence test of $|\text{{skill}}| < {100 * bound:g}\%$;"
        rf" both Holm-corrected over the {f2.height} tests. Smallest bound: the smallest equivalence bound the test would accept."
        rf" Tests as defined in Section~\ref{{sec:methodology:training}}; all tests in Table~\ref{{{full_label}}}.}}",
        rf"\label{{{label}}}",
        r"\end{table}",
    ]
    path.write_text("\n".join(lines) + "\n")


def _wrap(text: str, width: int) -> list[str]:
    """Words on lines of at most `width` characters (a longer word gets a line of its own)."""
    lines: list[str] = []
    for word in text.split():
        if lines and len(lines[-1]) + 1 + len(word) <= width:
            lines[-1] += " " + word
        else:
            lines.append(word)
    return lines


def _stacked(text: str, width: int = 13) -> str:
    """A long label in a narrow column header: small lines in a shortstack."""
    return (
        r"\shortstack{"
        + r"\\ ".join(rf"\scriptsize {line}" for line in _wrap(text, width))
        + "}"
    )


def _top_lines(text: str, width: int = 20) -> str:
    """A long label in a table body: a top-aligned inner tabular, so the first line stays on the
    row's baseline and the rest hangs below it instead of shifting the row."""
    lines = _wrap(text, width)
    if len(lines) == 1:
        return text
    return r"\begin{tabular}[t]{@{}l@{}}" + r" \\ ".join(lines) + r"\end{tabular}"


ROBUSTNESS_MARKS = {"different": "$^{*}$", "trivial": r"$^{\circ}$", "equivalent": "", "inconclusive": r"$^{?}$"}
# A light background per verdict besides the marker (2026-11-29: the superscripts alone were too small
# to read; the markers stay for grayscale print). xcolor is loaded with the table option by the template.
VERDICT_SHADES = {"different": "green!15", "trivial": "gray!15", "equivalent": None, "inconclusive": "yellow!20"}


def _signed_pct(x: float) -> str:
    """A skill in percent with its sign, one decimal; 0 shows +0.0, not -0.0."""
    return f"{round(100 * x, 1) + 0.0:+.1f}"


def verdict_cell(row: dict | None, outcome: str = "outcome") -> str:
    """A cell of the robustness and Extremist Eleven tables: the skill with its verdict marker and the
    95% CI below it, shaded by the verdict (the colour fills the whole two-line shortstack)."""
    if row is None:
        return "--"
    shade = VERDICT_SHADES[row[outcome]]
    low, high = (f"{round(100 * row[k], 1) + 0.0:.1f}" for k in ("ci_low", "ci_high"))
    return ((rf"\cellcolor{{{shade}}}" if shade else "")
            + rf"\shortstack{{${_signed_pct(row['effect'])}${ROBUSTNESS_MARKS[row[outcome]]}\\ "
            rf"\scriptsize $[{low}, {high}]$}}")


def write_paired_table_variants(
    variants: list[tuple[str, Path]],
    path: Path | str,
    *,
    label: str,
    period: str = "week",
    what: str = "",
    main_label: str | None = None,
) -> None:
    """The tested skills of a few analyses side by side (2026-11-29: the two message thresholds in one
    appendix table instead of a full write_paired_table each): a column group per analysis (label,
    paired_tests.csv) with the skill [95% CI], the Holm-corrected p's and the verdict, rows the
    experiments within the period and on all errors. The supplementary tests stay in the csvs;
    analyses without a csv are left out. `what` describes the analyses in the caption (and $n$, the test
    user-weeks in the header); main_label: the slim main table that defines p and p_TOST.
    """
    import polars as pl

    found = [(name, pl.read_csv(csv).filter(pl.col("statistic") == "skill"))
             for name, csv in variants if Path(csv).exists()]
    if not found:
        return
    k = len(found)
    measures = [WITHIN] + [m for m in found[0][1]["measure"].unique(maintain_order=True) if m != WITHIN]
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{3pt}",
        r"\begin{tabular}{ll" + "rrrl" * k + "}",
        r"\toprule",
        " & & " + " & ".join(rf"\multicolumn{{4}}{{c}}{{{name} ($n = {_fmt_int(t['n'][0])}$)}}" for name, t in found) + r" \\",
        "".join(rf"\cmidrule(lr){{{3 + 4 * i}-{6 + 4 * i}}}" for i in range(k)),
        " & Compares & " + " & ".join([r"Skill (\%) [95\% CI] & $p$ & $p_{\mathrm{TOST}}$ & Verdict"] * k) + r" \\",
        r"\midrule",
    ]
    for i, measure in enumerate(measures):
        if i:
            lines.append(r"\addlinespace")
        header = f"Within the {period}" if measure == WITHIN else "All errors"
        lines.append(rf"\multicolumn{{{2 + 4 * k}}}{{l}}{{\textit{{{header}}}}} \\")
        parts = [t.filter(pl.col("measure") == measure) for _, t in found]
        for c in sorted(parts[0]["contrast"].to_list(), key=contrast_rank):
            rows = [pt.filter(pl.col("contrast") == c) for pt in parts]
            first = rows[0].row(0, named=True)
            a, b = short_label(first["a"]).split(" ")[0], short_label(first["b"]).split(" ")[0]
            cells = []
            for r in rows:
                if not r.height:
                    cells.append("-- & & &")
                    continue
                r = r.row(0, named=True)
                cells.append(f"{_pct(r['effect'])} [{_pct(r['ci_low'])}, {_pct(r['ci_high'])}]"
                             f" & {_tex_p(r['p_diff_holm'])} & {_tex_p(r['p_tost_holm'])} & {VERDICTS[r['outcome']]}")
            lines.append(f"{contrast_name(c)} & {a} $\\to$ {b} & " + " & ".join(cells) + r" \\")
    bound = found[0][1]["bound"][0]
    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        # 2026-11-30: shortened; p and p_TOST are defined with the main table (main_label)
        rf"\caption{{The {_n_experiments(len(parts[0]))} experiments {what}. Skill score of B over A"
        r" in percent, with 95\% CI. "
        + (rf"$p$, $p_{{\mathrm{{TOST}}}}$: as in Table~\ref{{{main_label}}}," if main_label else
           rf"$p$: test of skill $= 0$; $p_{{\mathrm{{TOST}}}}$: equivalence test of $|\text{{skill}}| < {100 * bound:g}\%$; both")
        + rf" Holm-corrected over the {2 * len(parts[0])} tests of each analysis.}}",
        rf"\label{{{label}}}",
        r"\end{table}",
    ]
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n")


def write_robustness_table(
    variants: list[tuple[str, Path] | None],
    path: Path | str,
    *,
    label: str,
) -> None:
    """One table for every robustness analysis: rows are the variants (label, paired_tests.csv),
    columns the experiments, cells the skill within the period with a verdict marker and its 95% CI
    below it (the layout of the Extremist Eleven table, e11_summary; 2026-11-29). Replaces a
    results and a tests table per variant in the appendix; variants without a csv are left out.
    None in `variants` draws a rule between groups of rows.
    """
    import polars as pl

    rows = [
        v and (v[0], pl.read_csv(v[1]))
        for v in variants
        if v is None or Path(v[1]).exists()
    ]
    # no rule at either end or twice in a row (groups whose runs are not on disk)
    rows = [r for i, r in enumerate(rows) if r is not None or (0 < i < len(rows) - 1 and rows[i - 1] is not None)]
    while rows and rows[-1] is None:
        rows.pop()
    contrasts = list(CONTRAST_DISPLAY)
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{2.5pt}",
        r"\begin{tabular}{l" + "c" * len(contrasts) + "}",
        r"\toprule",
        "Analysis & " + " & ".join(contrast_name(c) for c in contrasts) + r" \\",
        r"\midrule",
    ]
    for row in rows:
        if row is None:
            lines.append(r"\midrule")
            continue
        name, tests = row
        within = {
            r["contrast"]: r
            for r in tests.filter(pl.col("measure") == WITHIN).iter_rows(named=True)
        }
        cells = [verdict_cell(within.get(c)) for c in contrasts]
        lines.append(f"{name} & " + " & ".join(cells) + r" \\[2pt]")
    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        # 2026-11-30: shortened as in the report (Overleaf); the analyses are described in its
        # robustness-checks table, the verdicts with the main table
        rf"\caption{{Robustness of the {_n_experiments(len(contrasts))} experiments: skill score of B over A within the period (week or month), in"
        r" percent of A's error, with 95\% CI. Verdict, Holm-corrected within each analysis:"
        r" $^{*}$ improves (green), $^{\circ}$ negligible (gray), $^{?}$ inconclusive (yellow), no mark: no difference. --: not run."
        r" The analyses are described in Table~\ref{tab:experiments:robustness-checks} and Appendix~\ref{sec:supplementary:robustness}.}",
        rf"\label{{{label}}}",
        r"\end{table}",
    ]
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text("\n".join(lines) + "\n")


def write_fuzzy_results_table_main(
    results: list[dict],
    path: Path | str,
    *,
    n_sets: int,
    n_test: int | None = None,
    label: str,
    output_dir: Path | None = None,
    period: str = "week",
) -> None:
    """Main-text version of the fuzzy results table: RPS, EMD, Brier and the RPS skill score, each
    within the period (from the runs' predictions in output_dir) and on all errors, mean over the
    seeds. The only main-text table with the measures on all errors; the skills are on the
    experiments' basis, so MS2's within-week skill is E1's effect. Since 2026-11-29 no SD rows below
    the means (they made the table ragged and the fourth decimal hard to read): the caption gives the
    largest SD over the seeds per measure instead; the appendix table (write_fuzzy_results_table)
    keeps every SD."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    groups = group_by_condition(results)
    spans, rules, pairs = _within_all_header(["RPS", "EMD", "Brier", r"RPS skill (\%)"], period)
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{3pt}",
        r"\begin{tabular}{l" + "r" * 8 + "}",
        r"\toprule",
        r" & " + spans + r" \\",
        rules,
        r"Model setting & " + pairs.replace(rf"Within the {period}", "Within") + r" \\",
        r"\midrule",
    ]
    skill = rps_skill_per_run(groups)
    within = within_metrics_per_run(groups, output_dir)
    sds: dict[str, list[float]] = {}  # per measure, the SDs over the seeds of every cell
    for condition, runs in groups.items():
        d = [r["distribution"] for r in runs]
        w = within[condition]
        columns = {
            "RPS": [[x["rps"] for x in w], [x["rps"] for x in d]],
            "EMD": [[x["emd"] for x in w], [x["emd"] for x in d]],
            "Brier": [[x["brier"] for x in w], [x["brier"] for x in d]],
            "RPS skill": [[100 * x["skill"] for x in w], [100 * v for v in skill[condition]]],
        }
        cells = []
        for measure, pair in columns.items():
            digits = 1 if measure == "RPS skill" else 4
            for values in pair:
                v = np.asarray(values, dtype=float)
                cells.append(f"${v.mean():.{digits}f}$")
                sds.setdefault(measure, []).append(v.std(ddof=1) if len(v) > 1 else 0.0)
        lines.append(f"{short_label(condition)} & " + " & ".join(cells) + r" \\")
    # 2026-11-30: the caption shortened as in the report (Overleaf); the measures are defined in the text
    n_seeds = max(len(runs) for runs in groups.values())
    n_text = f" ({_fmt_int(n_test)} user-{period}s)" if n_test else ""
    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        rf"\caption{{Accuracy of the {_n_experiments(len(groups))} model settings on the test set{n_text},"
        rf" mean over {_n_experiments(n_seeds)} training seeds (largest SD of the RPS skill:"
        rf" {max(sds['RPS skill']):.1f} percentage points; every SD in Table~\ref{{{label.removesuffix('-main')}}})."
        r" RPS, EMD and Brier: lower is better. RPS skill: in percent, higher is better, against each"
        rf" {period}'s average profile (within the {period}) or the training mean (all errors)."
        r" Measures as defined in Section~\ref{sec:methodology:training}.}",
        rf"\label{{{label}}}",
        r"\end{table}",
    ]
    path.write_text("\n".join(lines) + "\n")


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------


def _results_csv(output_root: Path) -> Path:
    return output_root / "results.csv"


def log_result(
    output_root: Path,
    run_name: str,
    experiment: Experiment,
    lag: int,
    architecture: str,
    metrics: dict,
    elapsed_s: float,
    seed: int = 0,
    params: dict | None = None,
    training: dict | None = None,
) -> None:
    """Append one row to results.csv and save per-run JSON. The JSON also keeps how training
    went (training: epochs / iterations, loss curves) and the code and package versions
    (run_environment); those stay out of results.csv, whose columns must not change (a new
    header rotates the file, and the up-to-date runs that are only loaded would drop out).
    """
    import csv

    output_root.mkdir(parents=True, exist_ok=True)
    csv_path = _results_csv(output_root)

    # flat row for CSV
    row = {
        "run_name": run_name,
        "experiment": experiment.name,
        "y_name": experiment.y_name,
        "y_cols": "|".join(experiment.y_cols),
        "node_cols": "|".join(experiment.node_cols) if experiment.node_cols else "none",
        "edge_cols": (
            "|".join(experiment.edge_cols) if experiment.edge_cols else "default"
        ),
        "lag": lag,
        "seed": seed,
        "architecture": architecture,
        "overall_mse": metrics["overall_mse"],
        "overall_r2": metrics["overall_r2"],
        "val_loss": metrics.get("val_loss"),
        "elapsed_s": round(elapsed_s, 1),
    }
    # add per-dim r2 columns
    for dim_name, dim_metrics in metrics["dims"].items():
        for key, value in dim_metrics.items():
            row[f"{key}_{dim_name}"] = value
    for key, value in metrics.get("distribution", {}).items():
        row[key] = value

    if csv_path.exists():
        with open(csv_path, newline="") as f:
            header = next(csv.reader(f), [])
        if header != list(row.keys()):
            # columns changed: keep the old file instead of appending misaligned rows
            csv_path.rename(csv_path.with_name(f"results_{int(time.time())}.csv"))
    write_header = not csv_path.exists()
    with open(csv_path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=row.keys())
        if write_header:
            writer.writeheader()
        writer.writerow(row)

    # per-run JSON (full detail)
    run_dir = output_root / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    with open(run_dir / "metrics.json", "w") as f:
        json.dump(
            {
                "run_name": run_name,
                "experiment": asdict(experiment),
                "lag": lag,
                "seed": seed,
                "architecture": architecture,
                "metrics": metrics,
                "elapsed_s": elapsed_s,
                "params": params,
                "training": training or {},
                "environment": run_environment(),
            },
            f,
            indent=2,
        )


@functools.cache
def run_environment() -> dict:
    """Code and package versions a run was trained with: the git commit, whether the working
    tree had uncommitted changes (then the commit alone does not reproduce the run; the diff is
    not stored), and the versions of the packages the models depend on. Read once per process.
    """
    import platform
    import subprocess
    from importlib.metadata import PackageNotFoundError, version

    def git(*args: str) -> str | None:
        try:
            out = subprocess.run(
                ["git", *args],
                capture_output=True,
                text=True,
                check=True,
                cwd=Path(__file__).parent,
            )
            return out.stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            return None

    status = git("status", "--porcelain", "--untracked-files=no")
    packages = {}
    for name in (
        "torch",
        "torch-geometric",
        "scikit-learn",
        "polars",
        "numpy",
        "scipy",
    ):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            packages[name] = None
    return {
        "git_commit": git("rev-parse", "HEAD"),
        "git_dirty": None if status is None else bool(status),
        "python": platform.python_version(),
        "packages": packages,
    }


def shuffle_user_features(features, cols: list[str], seed: int):
    """Network-only conditions (x_name "shuffled..."): every user-week gets the user features
    (all of cols, jointly) of a random other user-week, drawn over all weeks, so they say nothing
    about the user, the week or the toxicity. The network inputs (centrality measures, edges, edge
    attributes) are not in `features` and stay attached to the right user-week: the model only
    has the network to go on. A new permutation per seed."""
    cols = [c for c in cols if c in features.columns and c != "intercept"]
    if not cols:  # e.g. the MI selection kept none
        return features
    order = np.random.default_rng(seed).permutation(features.height)
    return features.with_columns(features.select(cols)[order])


# ---------------------------------------------------------------------------
# Up-to-date runs
# ---------------------------------------------------------------------------
GRAPH_HYPERPARAMS = (
    "hidden_channels",
    "attention_heads",
    "dropout",
    "lr",
    "weight_decay",
    "epochs",
    "patience",
    "batch_size",
)


def run_params(
    exp: Experiment, lag: int, seed: int, *, upstream: dict | None, settings: dict
) -> dict:
    """What a run's predictions depend on, as stored in its metrics.json. Only the
    hyperparameters of its own architecture, so changing `epochs` does not retrain HGBT.
    JSON round trip so tuples / Paths compare equal to what was stored."""
    common = ("train_ratio", "val_ratio", "min_messages")
    if exp.architecture in GRAPH_ARCHITECTURES:
        own = GRAPH_HYPERPARAMS
    elif exp.architecture == "HGBT":
        own = ("hgbt_params",)
    else:  # mean
        own = ()
    params = {
        "experiment": asdict(exp),
        "lag": lag,
        "seed": seed,
        **{k: settings[k] for k in common + own},
        "upstream": upstream or {},
    }
    return json.loads(json.dumps(params, default=str))


def load_run(run_dir: Path) -> dict:
    """The dict run_experiment returns, from a run's metrics.json. The membership metrics are
    recomputed from the predictions, so runs cached before a metric was added still have it.
    """
    meta = json.loads((Path(run_dir) / "metrics.json").read_text())
    run = {k: meta[k] for k in ("run_name", "experiment", "lag", "seed")} | meta[
        "metrics"
    ]
    if "distribution" in run:
        import polars as pl

        frame = pl.read_parquet(Path(run_dir) / "predictions.parquet")
        cols = [
            c[len("true_") :]
            for c in frame.columns
            if c.startswith("true_") and c != "true_centroid"
        ]
        run["distribution"] = distribution_metrics(
            frame.select(f"true_{c}" for c in cols).to_numpy(),
            frame.select(f"pred_{c}" for c in cols).to_numpy(),
        )
    return run


def is_fresh(run_dir: Path, params: dict) -> bool:
    meta_path = Path(run_dir) / "metrics.json"
    if not (meta_path.exists() and (Path(run_dir) / "predictions.parquet").exists()):
        return False
    return json.loads(meta_path.read_text()).get("params") == params


# ---------------------------------------------------------------------------
# Run one experiment
# ---------------------------------------------------------------------------
def fit_predict_tabular(
    architecture: str,
    splits,
    *,
    hgbt_params: dict | None = None,
    model_path: Path | None = None,
    seed: int = 0,
    distribution: bool = False,
):
    """Train a non-graph model on (X, y) splits, return (y_true_test, y_pred_test, val_loss,
    trace). val_loss is the model's loss on the validation split (MSE, or cross-entropy with the
    soft targets for memberships): the same quantity the GAT early-stops and is tuned on. trace
    says how training went (HGBT: boosting iterations used out of max_iter), for metrics.json.

    mean: predict the training-set mean (condition 1); for memberships a distribution again.
    HGBT: one HistGradientBoostingRegressor per target column, early-stopped on the val split.
    HGBT, distribution=True (fuzzy memberships): one HistGradientBoostingClassifier on soft
    labels. Each row becomes one row per set with membership > 0, labelled with that set and
    weighted by the membership, so the weighted log-loss is the cross-entropy with the soft
    target and predict_proba sums to 1.
    """
    (x_train, y_train, _), (x_val, y_val, _), (x_test, y_test, _) = splits

    def val_loss(pred: np.ndarray) -> float:
        if distribution:
            return float(
                -(y_val * np.log(np.clip(pred, 1e-12, None))).sum(axis=1).mean()
            )
        return float(((y_val - pred) ** 2).mean())

    if architecture == "mean":
        mean = y_train.mean(axis=0)
        return (
            y_test,
            np.broadcast_to(mean, y_test.shape).copy(),
            val_loss(np.broadcast_to(mean, y_val.shape)),
            {},
        )

    if architecture == "HGBT":
        import joblib
        from sklearn.ensemble import (
            HistGradientBoostingClassifier,
            HistGradientBoostingRegressor,
        )

        params = {"early_stopping": True, "random_state": seed, **(hgbt_params or {})}
        if distribution:

            def soft_rows(x, y):
                rows, sets = np.nonzero(y > 0)
                return x[rows], sets, y[rows, sets]

            x_t, set_t, w_t = soft_rows(x_train, y_train)
            x_v, set_v, w_v = soft_rows(x_val, y_val)
            model = HistGradientBoostingClassifier(**params)
            model.fit(
                x_t,
                set_t,
                sample_weight=w_t,
                X_val=x_v,
                y_val=set_v,
                sample_weight_val=w_v,
            )
            print(
                f"  HGBT classifier on {len(set_t):,} soft-label rows: {model.n_iter_} iterations"
            )
            if model_path is not None:
                model_path.parent.mkdir(parents=True, exist_ok=True)
                joblib.dump(model, model_path)

            def proba(x, n):
                out = np.zeros((n, y_test.shape[1]))
                out[:, model.classes_] = model.predict_proba(x)
                return out

            trace = {"max_iter": model.max_iter, "n_iter": int(model.n_iter_)}
            return (
                y_test,
                proba(x_test, len(y_test)),
                val_loss(proba(x_val, len(y_val))),
                trace,
            )

        models, preds, val_preds = [], [], []
        for i in range(y_train.shape[1]):
            model = HistGradientBoostingRegressor(**params)
            model.fit(x_train, y_train[:, i], X_val=x_val, y_val=y_val[:, i])
            print(f"  HGBT target {i}: {model.n_iter_} iterations")
            models.append(model)
            preds.append(model.predict(x_test))
            val_preds.append(model.predict(x_val))
        if model_path is not None:
            model_path.parent.mkdir(parents=True, exist_ok=True)
            joblib.dump(models, model_path)
        trace = {
            "max_iter": models[0].max_iter,
            "n_iter": [int(m.n_iter_) for m in models],
        }
        return (
            y_test,
            np.column_stack(preds),
            val_loss(np.column_stack(val_preds)),
            trace,
        )

    raise ValueError(f"Not a tabular architecture: {architecture}")


def run_experiment(
    df,
    exp: Experiment,
    lag: int,
    *,
    features,
    seed: int = 0,
    # paths
    graphs_dir: Path,
    model_dir: Path,
    output_dir: Path,
    metrics_path: Path | None,
    edge_features_path: Path | None = None,
    # training hyperparams
    hidden_channels: int = 64,
    attention_heads: int = 4,
    dropout: float = 0.1,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    epochs: int = 200,
    patience: int = 20,
    batch_size: int = 32,
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    recreate_datasets: bool = False,
    hgbt_params: dict | None = None,
    min_messages: int = 1,
    # time period of the rows ("1w", "1mo"); not in run_params: each period has its own output dirs
    every: str = "1w",
    # weeks between the features and the target (forecast; build_targets): the "lag" of the run
    # name is this plus the feature lag, so a forecast run is lag_1, not lag_0
    target_lead: int = 0,
    # freshness: finish times of the pipeline steps the run reads; force retrains anyway
    upstream: dict | None = None,
    force: bool = False,
    # imports — passed to avoid circular imports / keep module standalone
    build_graph_datasets_fn=None,
    build_tabular_splits_fn=None,
    train_fn=None,
    torch_concat_fn=None,
) -> dict:
    """Build dataset, train, evaluate, log. Returns metrics dict; an up-to-date run is loaded
    from its metrics.json instead."""
    architecture = exp.architecture
    distribution = parse_fuzzy_cols(exp.y_cols) is not None
    run_name = f"{architecture}-{exp.y_name}-lag_{lag + target_lead}-seed_{seed}"
    run_output = output_dir / run_name
    settings = {
        "train_ratio": train_ratio,
        "val_ratio": val_ratio,
        "min_messages": min_messages,
        "hgbt_params": hgbt_params,
        "hidden_channels": hidden_channels,
        "attention_heads": attention_heads,
        "dropout": dropout,
        "lr": lr,
        "weight_decay": weight_decay,
        "epochs": epochs,
        "patience": patience,
        "batch_size": batch_size,
    }
    params = run_params(exp, lag, seed, upstream=upstream, settings=settings)
    if target_lead:  # only then, so the same-week runs' cached params stay valid
        params["target_lead"] = target_lead
    if not force and is_fresh(run_output, params):
        print(f"  {run_name}: up to date, loading its metrics")
        return load_run(run_output)

    if exp.x_name.startswith("shuffled"):
        features = shuffle_user_features(features, exp.node_cols, seed)
    print(f"\n{'='*60}")
    print(f"  {run_name}")
    print(f"  Y: {exp.y_cols}  |  X: {exp.node_cols or ['graph-only']}")
    if architecture in GRAPH_ARCHITECTURES:
        print(f"  edges: {exp.edge_cols or ['default']} + direction")
    print(f"{'='*60}")

    if architecture in TABULAR_ARCHITECTURES:
        t0 = time.time()
        splits = build_tabular_splits_fn(
            df,
            features,
            node_cols=exp.node_cols,
            y_cols=exp.y_cols,
            metrics_path=metrics_path,
            feature_lag=lag,
            train_ratio=train_ratio,
            val_ratio=val_ratio,
            min_messages=min_messages,
            every=every,
        )
        print(
            "  rows train/val/test: " + " / ".join(f"{len(y):,}" for _, y, _ in splits)
        )
        y_true, y_pred, val_loss, trace = fit_predict_tabular(
            architecture,
            splits,
            hgbt_params=hgbt_params,
            model_path=model_dir / f"{run_name}-best.joblib",
            seed=seed,
            distribution=distribution,
        )
        elapsed = time.time() - t0
        metrics = score_run(
            y_true, y_pred, exp, run_name, run_output, keys=splits.test[2]
        )
        metrics["val_loss"] = val_loss
        log_result(
            output_dir,
            run_name,
            exp,
            lag,
            architecture,
            metrics,
            elapsed,
            seed,
            params,
            trace,
        )
        _print_metrics(metrics, elapsed)
        return {
            "run_name": run_name,
            "experiment": asdict(exp),
            "lag": lag,
            "seed": seed,
            **metrics,
        }

    # optionally clear cached processed graphs
    if recreate_datasets:
        proc_dir = graphs_dir / exp.y_name / f"lag{lag}"
        for split in ["train", "val", "test"]:
            d = proc_dir / split / "processed"
            if d.exists():
                for file in d.iterdir():
                    file.unlink()

    t0 = time.time()
    print(exp)
    # build datasets
    (ds_train, ds_val, ds_test), _ = build_graph_datasets_fn(
        df,
        features=features,
        root=graphs_dir / exp.y_name,
        node_cols=exp.node_cols,
        y_cols=exp.y_cols,
        metrics_path=metrics_path,
        edge_cols=exp.edge_cols,
        edge_features_path=edge_features_path,
        feature_lag=lag,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        recreate=recreate_datasets,
        min_messages=min_messages,
        every=every,
    )

    # train
    model = train_fn(
        ds_train,
        ds_val,
        ds_test,
        hidden_channels=hidden_channels,
        attention_heads=attention_heads,
        dropout=dropout,
        lr=lr,
        weight_decay=weight_decay,
        epochs=epochs,
        patience=patience,
        batch_size=batch_size,
        baseline=architecture == "MLP",
        distribution=distribution,
        seed=seed,
    )
    model.save(model_dir / f"{run_name}-best.pt")

    # predict + evaluate
    # in training-size batches: 32 shared-thread weeks (~3M edges) do not fit in 16 GB of GPU memory;
    # weeks are separate graphs and prediction runs without dropout, so the predictions are the same
    from torch_geometric.loader import DataLoader

    y_pred = model.predict(DataLoader(ds_test, batch_size=batch_size))
    y_true = torch_concat_fn([g.y[g.node_mask] for g in ds_test])

    elapsed = time.time() - t0
    metrics = score_run(
        y_true, y_pred, exp, run_name, run_output, keys=graph_keys(ds_test)
    )
    metrics["val_loss"] = float(model.best_val_loss)
    log_result(
        output_dir,
        run_name,
        exp,
        lag,
        architecture,
        metrics,
        elapsed,
        seed,
        params,
        model.trace,
    )
    _print_metrics(metrics, elapsed)

    return {
        "run_name": run_name,
        "experiment": asdict(exp),
        "lag": lag,
        "seed": seed,
        **metrics,
    }


# ---------------------------------------------------------------------------
# Run all experiments
# ---------------------------------------------------------------------------
def run_all_experiments(
    df,
    experiments: list[Experiment],
    *,
    lags: list[int] = (0,),
    seeds: list[int] = (0,),
    recreate_datasets: bool = False,
    hyperparams: dict[tuple[str, str], dict] | None = None,
    **kwargs,
) -> list[dict]:
    """Loop: experiments (each with its own architecture) × lags × seeds. Returns metrics
    dicts; up-to-date runs are loaded, not retrained (see the module docstring). Cached graphs
    are rebuilt (recreate_datasets) for the first seed only: the data does not depend on the
    seed. hyperparams: run_experiment overrides per (architecture, x_name), e.g. from tuning.
    """
    results = []
    total = len(experiments) * len(lags) * len(seeds)
    i = 0

    for exp in experiments:
        for lag in lags:
            for k, seed in enumerate(seeds):
                i += 1
                print(f"\n[{i}/{total}]")
                results.append(
                    run_experiment(
                        df,
                        exp,
                        lag,
                        seed=seed,
                        recreate_datasets=recreate_datasets and k == 0,
                        **{
                            **kwargs,
                            **(hyperparams or {}).get(
                                (exp.architecture, exp.x_name), {}
                            ),
                        },
                    )
                )

    return results


# ---------------------------------------------------------------------------
# Summary table
# ---------------------------------------------------------------------------
def print_summary(output_dir: Path | str) -> None:
    """Read results.csv and print a formatted table."""
    import csv

    output_dir = Path(output_dir)
    csv_path = _results_csv(output_dir)
    if not csv_path.exists():
        print("No results.csv found.")
        return

    with open(csv_path) as f:
        rows = list(csv.DictReader(f))

    # header
    print(f"\n{'run_name':<45} {'R²':>8} {'MSE':>10} {'time':>6}")
    print("-" * 72)
    for r in rows:
        print(
            f"{r['run_name']:<45} {float(r['overall_r2']):>8.4f} "
            f"{float(r['overall_mse']):>10.5f} {float(r['elapsed_s']):>5.0f}s"
        )
