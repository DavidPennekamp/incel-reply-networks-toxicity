"""Goodness of fit on the test set: how much of a user's weekly toxicity the models explain, and
where they fail.

The models differ by < 0.001 MAE and all reach R² ≈ 0.05. This module shows why that is the
headline, not the differences between them:
- Predictions are compressed into a narrow band around the mean (SD of the predictions ≈ 0.3 ×
  SD of the targets), so low- and high-toxicity user-weeks are both pulled to the middle.
- Two references put R² in perspective, neither of which is a model condition:
  * Noise ceiling. A target is the mean of n message scores; its sampling variance is s²/n
    (s² = variance of the scores within the user-week). Reliability = 1 - mean(s²/n) / var(y)
    is the share of the target variance that is not sampling noise, so roughly the highest R²
    any predictor can reach. It assumes messages are independent draws within a week, so it
    is an upper bound, not an attainable target.
  * User history. Each user's mean target over the weeks before the test period (users without
    one get the pre-test mean). It uses past toxicity, which the models do not see, and shows
    how much of the weekly level is a stable trait of the user.
- A constant at the test-set mean (an oracle, it uses the test targets) shows how much of the
  gain over the training mean only comes from the level shift between the periods.
- For fuzzy targets (n_sets) the fit of the whole profile replaces R² (2026-11-18, as in
  paired_tests): the RPS of the conditions' seed-averaged profiles and of the references as
  profiles (the mean test profile; the user's mean profile before the test period), and the RPS
  skill score, 1 - RPS / RPS of the training mean on all errors, and within the week 1 - RPS of
  the week-centred cumulative residuals / that of the week-centred true profile (every constant
  scores 0, like R² within the week). The other columns stay on the centroid. There is no RPS
  counterpart of the noise ceiling: it stays the reliability of the mean toxicity, in the caption,
  and the ceiling figure shows the conditions against the user history only.
- The table drops the MAE (the RPS already is the error, and its ranking is the same) and the
  calibration slope (with least squares it equals r / SD ratio, both of which are shown) since
  2026-11-19.
- The user history's row is also split into users with a known history (a scored week before the
  test period) and without one (they get the pre-test mean), 2026-11-19 (split_skills). The parts
  keep the week means and the reference of all rows, so they decompose the combined skill.

Predictions of a condition are averaged over its seed runs (one row per test user-week) for the
centroid columns and the figures, so R² here can differ slightly from the mean over seeds in
model_results.tex. The RPS and its skill scores average the errors over the seeds instead, as
paired_tests does, so they equal model_results.tex and every skill against MS1 equals its experiment
(averaging the predictions first acts as an ensemble and scores better for the GATs).

Writes
    <figures>/model_fit_scatter.{pdf,png}   true vs predicted per condition (density + binned mean)
    <figures>/model_fit_by_decile.{pdf,png} mean prediction and MAE per decile of the true value
    <figures>/model_fit_histogram.{pdf,png} spread of the true values against that of the MS2/MS6 predictions and the user history
    <figures>/model_fit_ceiling.{pdf,png}   test R² of the conditions against the references
    <figures>/model_fit_qq.{pdf,png}        fuzzy targets: Q-Q of predicted vs true membership per set
    <figures>/model_fit_decile.{pdf,png}    fuzzy targets: mean predicted membership per decile of the true one, per set
    <tables>/model_fit.tex                  the numbers behind the figures

Standalone, from the runs already in output/experiments (no retraining):
    from src.model_fit import load_results, write_model_fit
    write_model_fit(pipe, load_results(EXPERIMENT_OUTPUT_DIR), EXPERIMENT_OUTPUT_DIR, ...)
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl

from src.descriptives import BERT_CLASSES, INK, INK_MUTED, RULE, _save, _setup_matplotlib
from src.experiment_runner import CONDITION_KEY, _fmt_int, _results_csv, group_by_condition, load_run, short_label
from src.fuzzy_membership import fuzzy_cols, membership_exprs, per_row_rps, per_row_rps_within, week_centred

KEYS = ["timestamp", "user"]
# the user history's rows split by whether the user had a scored week before the test period
HISTORY_KNOWN, HISTORY_UNKNOWN = "known history", "no known history"
# categorical slots 1-5 of the reference palette, in condition order
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#8f5bd6", "#d6457a", "#8a5a2b"]
BASELINE = "#8a8a85"  # the training mean: grey, it is a reference, not a model
GRID = "#e4e3df"
DENSITY_RAMP = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------


def load_results(output_dir: Path) -> list[dict]:
    """The run dicts of every run in results.csv, rebuilt from their metrics.json."""
    runs = pl.read_csv(_results_csv(Path(output_dir)))["run_name"].unique(maintain_order=True).to_list()
    return [load_run(Path(output_dir) / run) for run in runs]


def seed_mean_predictions(results: list[dict], output_dir: Path, dim: str) -> tuple[pl.DataFrame, list[str]]:
    """(timestamp, user, y, <condition label>...): predictions averaged over the seed runs."""
    frame, labels = None, []
    for label, runs in group_by_condition(results).items():
        preds = [
            pl.read_parquet(Path(output_dir) / r["run_name"] / "predictions.parquet").select(
                *KEYS, pl.col(f"true_{dim}").alias("y"), pl.col(f"pred_{dim}").alias(f"_{i}")
            )
            for i, r in enumerate(runs)
        ]
        part = preds[0]
        for p in preds[1:]:
            part = part.join(p.drop("y"), on=KEYS)
        part = part.select(*KEYS, "y", pl.mean_horizontal(f"_{i}" for i in range(len(runs))).alias(label))
        frame = part if frame is None else frame.join(part.drop("y"), on=KEYS)
        labels.append(label)
    return frame.sort(KEYS), labels


def weekly_message_stats(pipe, min_messages: int, every: str = "1w", n_sets: int | None = None) -> pl.DataFrame:
    """(timestamp, user, y_week, var_msg, n_msg) per user-week with >= min_messages scored
    messages; the target definition of build_targets (mean over messages of the max class).
    With n_sets also the target profile fuzzy<K>_<k> (mean membership per set)."""
    msg = pl.max_horizontal(pl.col(BERT_CLASSES))
    profile = [e.mean() for e in membership_exprs(pl.col("m"), n_sets)] if n_sets else []
    return (
        pipe.scan("posts")
        .select("post", "user", "timestamp")
        .join(pipe.scan("toxicity").select("post", *BERT_CLASSES), on="post")
        .select("user", pl.col("timestamp").dt.truncate(every), msg.alias("m"))
        .drop_nulls("m")
        .group_by(KEYS)
        .agg(pl.col("m").mean().alias("y_week"), pl.col("m").var().alias("var_msg"), pl.len().alias("n_msg"),
             *profile)
        .filter(pl.col("n_msg") >= min_messages)
        .collect()
    )


def user_history(frame: pl.DataFrame, weekly: pl.DataFrame, cols: list[str]) -> pl.DataFrame:
    """Per test row of frame, the user's mean of cols over the weeks before the test period
    (the pre-test mean for users without one)."""
    before = weekly.filter(pl.col("timestamp") < frame["timestamp"].min())
    history = before.group_by("user").agg(pl.col(cols).mean())
    return frame.select("user").join(history, on="user", how="left", maintain_order="left").with_columns(
        pl.col(c).fill_null(before[c].mean()) for c in cols
    )


def add_references(frame: pl.DataFrame, weekly: pl.DataFrame) -> tuple[pl.DataFrame, float]:
    """Adds the user-history prediction and the per-row sampling variance of the target;
    returns the frame and the reliability of the test targets."""
    test_start = frame["timestamp"].min()
    history = weekly.filter(pl.col("timestamp") < test_start)["user"].unique()
    out = (
        frame.with_columns(user_history(frame, weekly, ["y_week"])["y_week"].alias("history"))
        .with_columns(
            pl.col("timestamp").cast(weekly["timestamp"].dtype),
            pl.col("user").is_in(history.implode()).alias("has_history"),
        )
        .join(weekly.select(*KEYS, (pl.col("var_msg") / pl.col("n_msg")).alias("noise_var")), on=KEYS, how="left")
    )
    if out["noise_var"].null_count():
        raise ValueError("Test user-weeks without message scores: target definitions differ")
    reliability = 1 - out["noise_var"].mean() / out["y"].var()
    return out, float(reliability)


def seed_mean_profiles(results: list[dict], output_dir: Path, frame: pl.DataFrame, weekly: pl.DataFrame,
                       n_sets: int) -> tuple[np.ndarray, dict[str, np.ndarray], dict[str, list[np.ndarray]]]:
    """The true membership profiles of the rows of frame, and the predicted ones: each condition's
    averaged over its seed runs, the mean test profile (oracle) and the user-history profile; and
    every seed's profiles per condition (the references as one 'seed'), for the scores."""
    cols = fuzzy_cols(n_sets)
    keys = frame.select(KEYS)
    profiles, by_seed = {}, {}
    for label, runs in group_by_condition(results).items():
        preds = [
            keys.join(pl.read_parquet(Path(output_dir) / r["run_name"] / "predictions.parquet"),
                      on=KEYS, how="left", maintain_order="left")
            for r in runs
        ]
        y = preds[0].select(f"true_{c}" for c in cols).to_numpy()
        by_seed[label] = [p.select(f"pred_{c}" for c in cols).to_numpy() for p in preds]
        profiles[label] = np.mean(by_seed[label], axis=0)
    profiles["Test-set mean"] = np.broadcast_to(y.mean(axis=0), y.shape)
    history = user_history(keys.with_columns(pl.col("timestamp").cast(weekly["timestamp"].dtype)), weekly, cols)
    profiles["User history"] = history.select(cols).to_numpy()
    by_seed |= {label: [profiles[label]] for label in ("Test-set mean", "User history")}
    return y, profiles, by_seed


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------


def _r2(y: np.ndarray, p: np.ndarray) -> float:
    return float(1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum())


def _r2_within(y: np.ndarray, p: np.ndarray, week: np.ndarray) -> float:
    """R² after removing the weekly mean of the error and of y: how well p tells the users of a
    week apart, not whether it follows a shift in the level between weeks (as paired_tests'
    within-week skill score). Every constant scores 0."""
    def centred(x: np.ndarray) -> np.ndarray:
        return x - (np.bincount(week, x) / np.bincount(week))[week]
    return float(1 - (centred(y - p) ** 2).sum() / (centred(y) ** 2).sum())


def fit_stats(y: np.ndarray, p: np.ndarray, deciles: np.ndarray, week: np.ndarray) -> dict:
    """R² (on all errors and within the week), Pearson r, SD ratio and the MAE in the lowest and
    highest decile of the true value."""
    spread = p.std() > 1e-6  # constants (training / test mean) have no correlation
    return {
        "r2": _r2(y, p),
        "r2_within": _r2_within(y, p, week),
        "r": float(np.corrcoef(y, p)[0, 1]) if spread else np.nan,
        "sd_ratio": float(p.std() / y.std()),
        "mae_low": float(np.abs(y - p)[deciles == 0].mean()),
        "mae_high": float(np.abs(y - p)[deciles == 9].mean()),
    }


def profile_skills(y: np.ndarray, by_seed: dict[str, list[np.ndarray]], week: np.ndarray, baseline: str) -> dict:
    """Per label, its RPS (mean over seeds) and RPS skill scores on all errors (against the baseline,
    the training mean) and within the week (against each week's mean true profile, so every
    constant scores 0). The errors are averaged over the seeds, as in paired_tests, not the
    predictions: a label's skill then equals the experiment's skill against MS1."""
    def mean_over_seeds(score) -> float:
        return float(np.mean([score(q).mean() for q in by_seed_label]))

    ref = float(np.mean([per_row_rps(y, q).mean() for q in by_seed[baseline]]))
    ref_within = float(per_row_rps_within(y, np.broadcast_to(y.mean(axis=0), y.shape), week).mean())
    out = {}
    for label, by_seed_label in by_seed.items():
        rps = mean_over_seeds(lambda q: per_row_rps(y, q))
        rps_within = mean_over_seeds(lambda q: per_row_rps_within(y, q, week))
        out[label] = {"rps": rps, "rps_within": rps_within, "skill": 1 - rps / ref,
                      "skill_within": 1 - rps_within / ref_within}
    return out


def split_skills(y: np.ndarray, q: np.ndarray, week: np.ndarray, parts: dict[str, np.ndarray]) -> dict:
    """The RPS within the week and its skill score of the profiles q on parts of the rows (boolean
    masks). The week means and the reference (each week's mean true profile) stay those of all rows,
    so the parts' errors and references add up to the skill on all rows; a part is not recentred
    on itself."""
    rps = per_row_rps_within(y, q, week)
    ref = per_row_rps_within(y, np.broadcast_to(y.mean(axis=0), y.shape), week)
    return {name: {"rps_within": float(rps[m].mean()), "skill_within": float(1 - rps[m].mean() / ref[m].mean()),
                   "n": int(m.sum())}
            for name, m in parts.items()}


def true_deciles(y: np.ndarray) -> np.ndarray:
    return np.searchsorted(np.quantile(y, np.linspace(0.1, 0.9, 9)), y, side="right")


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------


def _style(ax, grid_axis: str | None = "both") -> None:
    if grid_axis:
        ax.grid(axis=grid_axis, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(length=3, color=RULE)


def plot_scatter(frame: pl.DataFrame, models: list[str], train_mean: float, stats: dict, path: Path) -> None:
    """One panel per model: density of (true, predicted) on equal 0-1 axes, the diagonal of a
    perfect model, and the mean prediction per 5% quantile bin of the true value."""
    plt = _setup_matplotlib()
    from matplotlib.colors import LinearSegmentedColormap, LogNorm

    cmap = LinearSegmentedColormap.from_list("blue", DENSITY_RAMP)
    y = frame["y"].to_numpy()
    edges = np.quantile(y, np.linspace(0, 1, 21))
    bins = np.clip(np.searchsorted(edges, y, side="right") - 1, 0, 19)

    fig, axes = plt.subplots(1, len(models), figsize=(6.3, 6.3 / len(models) + 0.75), sharex=True, sharey=True)
    for k, (ax, label) in enumerate(zip(np.atleast_1d(axes), models)):
        p = frame[label].to_numpy()
        hb = ax.hexbin(y, p, gridsize=40, extent=(0, 1, 0, 1), cmap=cmap, norm=LogNorm(), mincnt=1, linewidths=0)
        ax.plot([0, 1], [0, 1], color=INK, linewidth=0.8, linestyle=(0, (4, 3)))
        ax.axhline(train_mean, color=BASELINE, linewidth=0.8)
        bx = np.array([y[bins == b].mean() for b in range(20)])
        by = np.array([p[bins == b].mean() for b in range(20)])
        ax.plot(bx, by, color=SERIES[3], linewidth=1.6, marker="o", markersize=2.5)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_aspect("equal")
        _style(ax, None)
        ax.set_xticks([0, 0.5, 1], ["0", ".5", "1"])  # full labels collide between 5 panels
        ax.set_title(label.replace(", ", "\n", 1).replace(" features", ""), loc="left", fontsize=7.5, color=INK, pad=3)
        s = stats[label]
        ax.text(0.03, 0.97, f"$R^2$ = {s['r2']:.3f}\nSD pred/true = {s['sd_ratio']:.2f}",
                transform=ax.transAxes, ha="left", va="top", fontsize=6.5, color=INK)
        ax.set_xlabel("True toxicity", fontsize=7, color=INK_MUTED)
        if k == 0:
            ax.set_ylabel("Predicted toxicity", fontsize=7, color=INK_MUTED)
    from matplotlib.lines import Line2D

    fig.legend(
        handles=[Line2D([], [], color=SERIES[3], linewidth=1.6, marker="o", markersize=2.5),
                 Line2D([], [], color=INK, linewidth=0.8, linestyle=(0, (4, 3))),
                 Line2D([], [], color=BASELINE, linewidth=0.8)],
        labels=["mean prediction per 5% bin of the true value", "perfect prediction", "training mean"],
        loc="lower center", ncol=3, frameon=False, fontsize=6.5, bbox_to_anchor=(0.45, 0.0),
    )
    cax = fig.add_axes([0.93, 0.30, 0.012, 0.45])
    cb = fig.colorbar(hb, cax=cax)
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=6, length=2, color=RULE)
    cb.set_label("user-weeks", fontsize=6.5, color=INK_MUTED)
    fig.subplots_adjust(left=0.08, right=0.89, bottom=0.2, top=0.86, wspace=0.25)
    _save(fig, path)
    plt.close(fig)


def plot_by_decile(frame: pl.DataFrame, models: list[str], baseline: str, path: Path) -> None:
    """Per decile of the true value: (a) the mean prediction against the mean true value, (b) the
    MAE. The models' lines lie on top of each other and are flat where the diagonal is steep."""
    plt = _setup_matplotlib()

    y = frame["y"].to_numpy()
    dec = true_deciles(y)
    x = np.array([y[dec == d].mean() for d in range(10)])

    fig, (a, b) = plt.subplots(1, 2, figsize=(6.3, 2.9))
    a.plot([0, 1], [0, 1], color=INK, linewidth=0.8, linestyle=(0, (4, 3)), label="perfect prediction")
    for ax, metric in ((a, "pred"), (b, "mae")):
        for label, color in [(baseline, BASELINE)] + list(zip(models, SERIES[:len(models)], strict=True)):
            p = frame[label].to_numpy()
            v = [p[dec == d].mean() if metric == "pred" else np.abs(y - p)[dec == d].mean() for d in range(10)]
            ax.plot(x, v, color=color, linewidth=1.4 if label != baseline else 1.0,
                    marker="o", markersize=3, label=label)
        _style(ax)
        ax.set_xlim(0, 0.8)
        ax.set_xlabel("Mean true toxicity in decile", fontsize=7, color=INK_MUTED)
    a.set_ylim(0, 0.8)
    a.set_aspect("equal")
    b.set_ylim(0, None)
    a.set_title("(a) Mean prediction per decile of the true value", loc="left", fontsize=7.5, color=INK)
    b.set_title("(b) MAE per decile of the true value", loc="left", fontsize=7.5, color=INK)
    a.set_ylabel("Mean predicted toxicity", fontsize=7, color=INK_MUTED)
    b.set_ylabel("MAE", fontsize=7, color=INK_MUTED)
    handles, labels = a.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, fontsize=6.5)
    fig.subplots_adjust(left=0.08, right=0.98, bottom=0.30, top=0.92, wspace=0.28)
    _save(fig, path)
    plt.close(fig)


HISTOGRAM_MODELS = ("HGBT, user features", "GAT, user + edge features")  # MS2 and MS6: best tree, richest GAT


def plot_histogram(frame: pl.DataFrame, models: list[str], baseline: str, path: Path) -> None:
    """The spread of the true mean toxicity over the test user-weeks (grey) against the spread of
    the predictions of MS2 and MS6 and of the user history (outlines), with the training mean as a
    vertical line. A plainer view of the compression than the decile plots: the true values cover
    most of [0, 1], the predictions a narrow band around the mean. On the raw values, not within
    the week. The user history only for users with a known history: the others get the pre-test
    mean, a spike at the training mean that would look like a compressed prediction."""
    plt = _setup_matplotlib()

    bins = np.linspace(0, 1, 51)
    fig, ax = plt.subplots(figsize=(6.3, 2.8))
    ax.hist(frame["y"].to_numpy(), bins, color=GRID, edgecolor=BASELINE, linewidth=0.3, label="True toxicity")
    for label in [m for m in models if m in HISTOGRAM_MODELS]:
        ax.hist(frame[label].to_numpy(), bins, histtype="step", linewidth=1.4, color=SERIES[models.index(label)],
                label=f"Predicted, {short_label(label)}")
    known = frame["has_history"].to_numpy()  # the others all get the pre-test mean: one spike, not a history
    ax.hist(frame["history"].to_numpy()[known], bins, histtype="step", linewidth=1.0, color=INK,
            linestyle=(0, (1, 1.2)), label=f"User history (own past toxicity; {known.mean():.0%} with a history)")
    ax.axvline(float(frame[baseline][0]), color=BASELINE, linewidth=0.8, linestyle=(0, (4, 3)),
               label=short_label(baseline))
    _style(ax)
    ax.set_xlim(0, 1)
    ax.set_xlabel("Mean toxicity of a user in a week", fontsize=7, color=INK_MUTED)
    ax.set_ylabel("Test user-weeks", fontsize=7, color=INK_MUTED)
    ax.legend(loc="upper right", frameon=False, fontsize=6.5)
    fig.subplots_adjust(left=0.1, right=0.98, bottom=0.16, top=0.97)
    _save(fig, path)
    plt.close(fig)


def rank_deciles(y: np.ndarray) -> np.ndarray:
    """Ten equal-count bins by rank; ties split in a fixed order. Unlike true_deciles this keeps
    ten bins when many values are tied (most user-weeks have membership 0 in the higher sets)."""
    return np.argsort(np.argsort(y, kind="stable"), kind="stable") * 10 // len(y)


def plot_profile_panels(y: np.ndarray, profiles: dict[str, np.ndarray], models: list[str], baseline: str,
                        path: Path, kind: str) -> None:
    """One panel per fuzzy set, predicted against true membership over the test user-weeks.
    kind "qq": percentiles 1-99 of the predictions against those of the true values. On the
    diagonal a condition reproduces how the membership in that set is spread over user-weeks, but
    not whether it goes to the right user-weeks (the two are sorted separately).
    kind "decile": the mean prediction per decile of the true membership (by rank), the per-set
    version of plot_by_decile. On the diagonal the predictions track the true membership.
    Either way a flat line means about the same membership for everyone. The models' lines are
    seed-averaged predictions (as elsewhere here); the user history is the dotted reference."""
    plt = _setup_matplotlib()

    n_sets = y.shape[1]
    probs = np.linspace(0.01, 0.99, 99)
    order = [label for label in profiles if label not in (baseline, "User history")]
    series = ([(baseline, BASELINE, "-")] + [(label, SERIES[order.index(label)], "-") for label in models]
              + [("User history", INK, (0, (1, 1.2)))])
    fig, axes = plt.subplots(1, n_sets, figsize=(6.3, 6.3 / n_sets + 0.95))
    for k, ax in enumerate(np.atleast_1d(axes)):
        if kind == "qq":
            x = np.quantile(y[:, k], probs)
            curves = {label: np.quantile(profiles[label][:, k], probs) for label, *_ in series}
        else:
            dec = rank_deciles(y[:, k])
            x = np.array([y[dec == d, k].mean() for d in range(10)])
            curves = {label: np.array([profiles[label][dec == d, k].mean() for d in range(10)]) for label, *_ in series}
        top = 1.05 * max(x.max(), *(c.max() for c in curves.values()))
        ax.plot([0, top], [0, top], color=INK, linewidth=0.8, linestyle=(0, (4, 3)))
        for label, color, style in series:
            ax.plot(x, curves[label], color=color, linestyle=style,
                    linewidth=1.0 if label in (baseline, "User history") else 1.4, label=short_label(label),
                    marker="o" if kind == "decile" else None, markersize=2.5)
        ax.set_xlim(0, top)
        ax.set_ylim(0, top)
        ax.set_aspect("equal")
        _style(ax)
        ax.tick_params(labelsize=6)
        ax.set_title(f"Set {k + 1}, centre {k / (n_sets - 1):g}", loc="left", fontsize=7, color=INK, pad=3)
        if k == 0:
            ax.set_ylabel("Predicted membership", fontsize=7, color=INK_MUTED)
    fig.supxlabel("True membership" + (" (mean per decile)" if kind == "decile" else ""), y=0.22, fontsize=7,
                  color=INK_MUTED)
    handles, labels = np.atleast_1d(axes)[0].get_legend_handles_labels()
    from matplotlib.lines import Line2D

    handles.append(Line2D([], [], color=INK, linewidth=0.8, linestyle=(0, (4, 3))))
    labels.append("same distribution" if kind == "qq" else "perfect prediction")
    fig.legend(handles, labels, loc="lower center", ncol=min(len(labels), 4), frameon=False, fontsize=6.5)
    fig.subplots_adjust(left=0.08, right=0.99, bottom=0.36 + 0.06 * ((len(labels) - 1) // 4), top=0.9, wspace=0.4)
    _save(fig, path)
    plt.close(fig)


def plot_ceiling(rows: list[tuple[str, float, str, bool]], path: Path,
                 xlabel: str = "$R^2$ within the week, on the test set", xlim: tuple[float, float] = (-0.1, 1),
                 fmt: str = "{:.3f}") -> None:
    """Within-week test fit (R², or the RPS skill for fuzzy targets), rows of (label, value,
    colour, is reference): conditions filled, references hollow."""
    plt = _setup_matplotlib()

    fig, ax = plt.subplots(figsize=(6.3, 0.26 * len(rows) + 0.8))
    gap = 0.025 * (xlim[1] - xlim[0])
    for i, (label, r2, color, reference) in enumerate(rows):
        ax.plot([min(r2, 0), max(r2, 0)], [i, i], color=GRID, linewidth=2, solid_capstyle="butt")
        ax.plot(r2, i, "o", markersize=6, color=color, markerfacecolor="white" if reference else color,
                markeredgewidth=1.4)
        ax.text(max(r2, 0) + gap, i, fmt.format(r2), va="center", ha="left", fontsize=6.5, color=INK)
    ax.axvline(0, color=RULE, linewidth=0.8)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows], fontsize=7, color=INK)
    ax.set_ylim(len(rows) - 0.5, -0.6)
    ax.set_xlim(*xlim)
    _style(ax, "x")
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel(xlabel, fontsize=7, color=INK_MUTED)
    fig.tight_layout()
    _save(fig, path)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Table
# ---------------------------------------------------------------------------


def write_fit_table(stats: dict, references: dict, reliability: tuple[float, float], n: int, path: Path,
                    tex_label: str = "tab:model-fit", rps: dict | None = None, skills: dict | None = None) -> None:
    """rps, skills (fuzzy targets): the profile RPS and its skill scores (profile_skills) per row
    label, which replace R² (the noise ceiling then moves to the caption). Then everything is within
    the week (since 2026-11-19): rps within the week, stats (fit_stats) on week-centred values, and
    only the within-week reliability.
    reliability: (on all errors, within the week).
    Since 2026-11-29 a two-level header says which columns are on the toxicity profile (RPS, skill)
    and which on the mean toxicity, so the caption no longer does. The RPS keeps 5 decimals: with 4,
    rows that differ now would look the same (MS2 and MS3 both 0.0235). A missing value (MS1's r,
    a constant) is a centred dash, not one pushed to the right of its column."""
    def num(x: float, digits: int = 3) -> str:
        return r"\multicolumn{1}{c}{--}" if np.isnan(x) else f"${x:.{digits}f}$"

    rps_head, rps_cell = (" & RPS", lambda label: f" & {num(rps[label], 5)}") if rps else ("", lambda label: "")
    if skills:
        fit_head = r" & Skill (\%)"  # in percent of the reference's RPS (since 2026-11-20)
        fit_cell = lambda label, s: f" & {num(100 * skills[label]['skill_within'] + 0.0, 1)}"
    else:
        fit_head = r" & $R^2_{\text{within}}$ & $R^2$"
        fit_cell = lambda label, s: f" & {num(s['r2_within'])} & {num(s['r2'])}"
    n_cols = 7 + bool(rps) - bool(skills)
    # the profile columns (RPS, and its skill for fuzzy targets) first; R², r, SD ratio and MAEs are on the mean toxicity
    n_profile = bool(rps) + bool(skills)
    group_head = [
        (rf" & \multicolumn{{{n_profile}}}{{c}}{{Profile}}" if n_profile else "")
        + rf" & \multicolumn{{{n_cols - 1 - n_profile}}}{{c}}{{Mean toxicity}} \\",
        (rf"\cmidrule(lr){{2-{1 + n_profile}}} " if n_profile else "")
        + rf"\cmidrule(lr){{{2 + n_profile}-{n_cols}}}",
    ]
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\small",
        r"\setlength{\tabcolsep}{3.5pt}",
        rf"\begin{{tabular}}{{l{'r' * (n_cols - 1)}}}",
        r"\toprule",
        *group_head,
        rf"{rps_head}{fit_head} & $r$ & $\mathrm{{SD}}_{{\hat m}} / \mathrm{{SD}}_m$"
        r" & MAE$_{\mathrm{low}}$ & MAE$_{\mathrm{high}}$ \\",
        r"\midrule",
    ]
    def row_label(label: str) -> str:
        if label in (HISTORY_KNOWN, HISTORY_UNKNOWN) and skills and label in skills:
            return rf"\quad {label} ($n = {_fmt_int(skills[label]['n'])}$)"
        return short_label(label)

    for block in (stats, references):
        for label, s in block.items():
            lines.append(
                f"{row_label(label)}{rps_cell(label)}{fit_cell(label, s)} & {num(s['r'])} & {num(s['sd_ratio'], 2)}"
                f" & {num(s['mae_low'])} & {num(s['mae_high'])} \\\\"
            )
        if block is stats:
            lines.append(r"\midrule")
            lines.append(rf"\multicolumn{{{n_cols}}}{{l}}{{\textit{{References (not model settings)}}}} \\")
    if not skills:
        lines.append(rf"Noise ceiling (reliability){' &' if rps else ''} & {num(reliability[1])} & {num(reliability[0])} & & & & \\")
    if skills:
        # 2026-11-30: shortened as in the report (Overleaf); within the week and the references are
        # explained in the text (the reliability moved there too)
        caption = (
            rf"\caption{{Goodness of fit within the week on the {_fmt_int(n)} test user-weeks"
            r" (Section~\ref{sec:methodology:training}). Skill: RPS skill score against each week's average"
            r" profile, in percent. $r$: Pearson correlation of the predicted and true centroid."
            r" $\mathrm{SD}_{\hat m} / \mathrm{SD}_m$: spread of the predictions relative to the true values."
            r" MAE$_{\mathrm{low}}$, MAE$_{\mathrm{high}}$: in the lowest and highest decile of the true value."
            r" User history: the user's mean profile before the test period, a reference that is not a model"
            + (r"; known history: users with a scored week before the test period." if HISTORY_KNOWN in skills else ".")
            + "}"
        )
    else:
        caption = (
            rf"\caption{{Goodness of fit on the {_fmt_int(n)} test user-weeks, predictions averaged over the"
            r" training seeds. $R^2_{\text{within}}$: after removing each week's mean error and mean toxicity,"
            r" so only telling the users of a week apart counts (every constant scores 0); $R^2$: on all errors."
            r" $r$: Pearson correlation; $\mathrm{SD}_{\hat m} / \mathrm{SD}_m$: spread of the predictions"
            r" relative to the true values; MAE$_{\mathrm{low}}$, MAE$_{\mathrm{high}}$: in the lowest and"
            r" highest decile of the true value. References: \emph{test-set mean}, a constant that only"
            r" corrects the level shift between the periods; \emph{user history}, the user's mean toxicity"
            r" before the test period, which the models do not see. \emph{noise ceiling}, the share of the"
            r" target variance that is not sampling noise (Appendix~\ref{sec:supplementary:methods})."
            rf" {CONDITION_KEY}}}"
        )
    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        caption,
        rf"\label{{{tex_label}}}",
        r"\end{table}",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n")


# ---------------------------------------------------------------------------
# Step
# ---------------------------------------------------------------------------


def write_model_fit(
    pipe,
    results: list[dict],
    output_dir: Path,
    *,
    figures_dir: Path,
    tables_dir: Path,
    min_messages: int,
    baseline: str = "Training mean",
    dims: list[str] | None = None,
    name_suffix: str = "",
    every: str = "1w",
    n_sets: int | None = None,
    target_lead: int = 0,
) -> dict:
    """dims: the predicted dims to evaluate (default: all in metrics.json); for fuzzy targets
    pass ["centroid"], which equals the mean toxicity, and n_sets for the profile RPS column.
    name_suffix goes on every file name. target_lead: the runs predict the toxicity that many
    weeks later (build_targets), so the references (noise, user history) are of that week too."""
    if dims is None:
        dims = list(json.loads((Path(output_dir) / results[0]["run_name"] / "metrics.json").read_text())
                    ["metrics"]["dims"])
    weekly = weekly_message_stats(pipe, min_messages, every, n_sets).with_columns(
        pl.col("timestamp") - pl.duration(weeks=target_lead)
    )
    summary = {}
    for dim in dims:
        frame, labels = seed_mean_predictions(results, output_dir, dim)
        rps = skills = None
        if n_sets:
            y_profile, profiles, by_seed = seed_mean_profiles(results, output_dir, frame, weekly, n_sets)
            week_profile = frame["timestamp"].rank("dense").cast(pl.Int64).to_numpy() - 1  # rows of y_profile
            skills = profile_skills(y_profile, by_seed, week_profile, baseline)
            rps = {label: s["rps"] for label, s in skills.items()}
            # the user history split by whether the user has one (a scored week before the test period;
            # the others get the pre-test mean), on the rows of y_profile
            known = frame["user"].is_in(
                weekly.filter(pl.col("timestamp") < frame["timestamp"].cast(weekly["timestamp"].dtype).min())["user"]
                .unique().implode()
            ).to_numpy()
            history_parts = split_skills(y_profile, profiles["User history"], week_profile,
                                         {HISTORY_KNOWN: known, HISTORY_UNKNOWN: ~known})
        frame, reliability = add_references(frame, weekly)
        frame = frame.with_columns(pl.lit(frame["y"].mean()).alias("Test-set mean"))
        models = [label for label in labels if label != baseline]

        y = frame["y"].to_numpy()
        dec = true_deciles(y)
        week = frame["timestamp"].rank("dense").cast(pl.Int64).to_numpy() - 1
        stats = {label: fit_stats(y, frame[label].to_numpy(), dec, week) for label in labels}
        references = {
            "Test-set mean": fit_stats(y, frame["Test-set mean"].to_numpy(), dec, week),
            "User history": fit_stats(y, frame["history"].to_numpy(), dec, week),
        }
        if skills:  # the table within the week: every column on week-centred values (the test-set mean scores 0)
            y_w = week_centred(y[:, None], week)[:, 0]
            dec_w = true_deciles(y_w)

            def within(p: np.ndarray, rows: np.ndarray | slice = slice(None)) -> dict:
                return fit_stats(y_w[rows], week_centred(p[:, None], week)[rows, 0], dec_w[rows], week[rows])

            table_stats = {label: within(frame[label].to_numpy()) for label in labels}
            has_history = frame["has_history"].to_numpy()
            table_references = {
                "User history": within(frame["history"].to_numpy()),
                HISTORY_KNOWN: within(frame["history"].to_numpy(), has_history),
                HISTORY_UNKNOWN: within(frame["history"].to_numpy(), ~has_history),
            }
            if [history_parts[k]["n"] for k in (HISTORY_KNOWN, HISTORY_UNKNOWN)] != [int(has_history.sum()), int((~has_history).sum())]:
                raise ValueError("Known-history rows differ between the profile and the centroid frame")
        else:
            table_stats, table_references = stats, references
        # the noise ceiling within the week: sampling noise against the within-week variance of y
        y_centred = y - (np.bincount(week, y) / np.bincount(week))[week]
        reliability_within = float(1 - frame["noise_var"].mean() / y_centred.var())
        suffix = name_suffix + ("" if len(dims) == 1 else f"_{dim}")
        write_fit_table(table_stats, table_references, (reliability, reliability_within), frame.height,
                        Path(tables_dir) / f"model_fit{suffix}.tex", tex_label=f"tab:model-fit{suffix.replace('_', '-')}",
                        rps={label: s["rps_within"] for label, s in {**skills, **history_parts}.items()} if skills else rps,
                        skills={**skills, **history_parts} if skills else None)

        train_mean = float(frame[baseline][0])
        plot_scatter(frame, models, train_mean, stats, Path(figures_dir) / f"model_fit_scatter{suffix}")
        plot_by_decile(frame, models, baseline, Path(figures_dir) / f"model_fit_by_decile{suffix}")
        plot_histogram(frame, models, baseline, Path(figures_dir) / f"model_fit_histogram{suffix}")
        # within the week, so a constant (the training or the test-set mean) scores 0 and the
        # level shift between the periods does not count
        if skills:  # the RPS skill within the week; no noise ceiling on that scale
            within = {label: 100 * s["skill_within"] for label, s in skills.items()}  # in percent
            top = max(within.values())
            plot_ceiling(
                [(short_label(baseline), within[baseline], BASELINE, False)]
                + [(short_label(label), within[label], color, False)
                   for label, color in zip(models, SERIES[:len(models)], strict=True)]
                + [("User history (own past toxicity)", within["User history"], BASELINE, True)],
                Path(figures_dir) / f"model_fit_ceiling{suffix}",
                xlabel="RPS skill score within the week, on the test set (% of the error removed)", xlim=(-2, 1.2 * top),
                fmt="{:.1f}%",
            )
        else:
            plot_ceiling(
                [(short_label(baseline), stats[baseline]["r2_within"], BASELINE, False)]
                + [(short_label(label), stats[label]["r2_within"], color, False)
                   for label, color in zip(models, SERIES[:len(models)], strict=True)]
                + [("User history (own past toxicity)", references["User history"]["r2_within"], BASELINE, True),
                   ("Noise ceiling (reliability)", reliability_within, BASELINE, True)],
                Path(figures_dir) / f"model_fit_ceiling{suffix}",
            )
        if n_sets:
            for kind in ("qq", "decile"):
                plot_profile_panels(y_profile, profiles, models, baseline, Path(figures_dir) / f"model_fit_{kind}{suffix}",
                                    kind)
        summary[dim] = {"reliability": reliability, "reliability_within": reliability_within,
                        "share_with_history": float(frame["has_history"].mean()),
                        **{label: s["r2"] for label, s in {**stats, **references}.items()},
                        **{f"within {label}": s["r2_within"] for label, s in {**stats, **references}.items()},
                        **({f"rps {label}": v for label, v in rps.items()} if rps else {}),
                        **({f"skill {label}": s["skill"] for label, s in skills.items()} if skills else {}),
                        **({f"skill within {label}": s["skill_within"] for label, s in skills.items()} if skills else {}),
                        **({f"skill within user history, {k}": s["skill_within"] for k, s in history_parts.items()}
                           if skills else {})}
    return summary


def forecast_history(pipe, same_week_dir: Path, forecast_dir: Path, *, min_messages: int, target_lead: int,
                     n_sets: int | None = None) -> pl.DataFrame:
    """The user history in the forecast and in the same-week analysis, on the same rows.

    The user history is the same pre-test mean in both designs, so a different fit can only come
    from which user-weeks are evaluated. The fit is R² of the mean toxicity, or with n_sets the RPS
    skill of the history profile (profile_skills; the training mean is the main run's MS1 profile). The forecast's targets (week w + target_lead) are a subset
    of the same-week test user-weeks: users active in week w. This splits the same-week test set
    into the user-weeks that are also a forecast target and the rest, with the history computed
    once on the full same-week test set (as in model_fit)."""
    weekly = weekly_message_stats(pipe, min_messages, n_sets=n_sets)
    cols = fuzzy_cols(n_sets) if n_sets else []

    def test_keys(output_dir: Path, lead: int) -> pl.DataFrame:
        run = load_results(output_dir)[0]["run_name"]
        return (
            pl.read_parquet(Path(output_dir) / run / "predictions.parquet", columns=KEYS)
            .with_columns(pl.col("user").cast(weekly["user"].dtype),
                          pl.col("timestamp").cast(weekly["timestamp"].dtype) + pl.duration(weeks=lead))
            .unique()
            .sort(KEYS)
        )

    same_week = test_keys(same_week_dir, 0)
    targets = test_keys(forecast_dir, target_lead)  # keyed to the target week
    if targets.join(same_week, on=KEYS, how="anti").height:
        raise ValueError("Forecast targets outside the same-week test set: the two runs differ in their data")
    history = user_history(same_week, weekly, ["y_week", *cols])
    frame = (
        same_week.join(weekly.select(*KEYS, "y_week", *cols), on=KEYS, how="left")
        .with_columns(history["y_week"].alias("history"), *(history[c].alias(f"history_{c}") for c in cols))
        .join(targets.with_columns(pl.lit(True).alias("target")), on=KEYS, how="left")
        .with_columns(pl.col("target").fill_null(False))
    )
    if n_sets:  # the training-mean profile of the same-week analysis (MS1)
        mean_run = next(r for r in load_results(same_week_dir) if r["experiment"]["architecture"] == "mean")
        train_profile = (pl.read_parquet(Path(same_week_dir) / mean_run["run_name"] / "predictions.parquet")
                         .select(f"pred_{c}" for c in cols).row(0))
    rows = []
    for name, part in (("all", frame), ("forecast target", frame.filter("target")),
                       ("not a forecast target", frame.filter(~pl.col("target")))):
        y, h = part["y_week"].to_numpy(), part["history"].to_numpy()
        week = part["timestamp"].rank("dense").cast(pl.Int64).to_numpy() - 1
        row = {"rows": name, "n": part.height, "users": part["user"].n_unique(),
               "r2_within": _r2_within(y, h, week), "r2": _r2(y, h)}
        if n_sets:
            y_profile = part.select(cols).to_numpy()
            s = profile_skills(y_profile, {"history": [part.select(f"history_{c}" for c in cols).to_numpy()],
                                           "train": [np.broadcast_to(np.asarray(train_profile), y_profile.shape)]},
                               week, "train")["history"]
            row |= {"skill_within": s["skill_within"], "skill": s["skill"]}
        rows.append(row)
    return pl.DataFrame(rows)


def write_forecast_history_table(table: pl.DataFrame, path: Path, *, label: str = "tab:forecast-history") -> None:
    names = {
        "all": "All same-week test user-weeks (main analysis)",
        "forecast target": r"\quad also a target of the forecast (users active the week before)",
        "not a forecast target": r"\quad not a target of the forecast",
    }
    skill = "skill" in table.columns  # fuzzy targets: the RPS skill of the history profile, within the week only
    within, overall = ("skill_within", "skill") if skill else ("r2_within", "r2")

    def cells(r: dict) -> str:
        return (f"${100 * r[within] + 0.0:.1f}$" if skill
                else f"${r[within]:.3f}$ & ${r[overall]:.3f}$")

    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\small",
        r"\begin{tabular}{lrrr" + ("" if skill else "r") + "}",
        r"\toprule",
        (r"Test user-weeks & User-weeks & Users & Skill within the week (\%) \\" if skill
         else r"Test user-weeks & User-weeks & Users & $R^2_{\text{within}}$ & $R^2$ \\"),
        r"\midrule",
        *[f"{names[r['rows']]} & {_fmt_int(r['n'])} & {_fmt_int(r['users'])} & {cells(r)} \\\\"
          for r in table.iter_rows(named=True)],
        r"\bottomrule",
        r"\end{tabular}",
        r"\caption{The user history (each user's mean toxicity before the test period) as a prediction of"
        r" the toxicity of a test user-week, for the user-weeks of the main analysis and for those among"
        r" them that are also a target in the forecast of next week's toxicity. The history is the same"
        + (r" in both designs, so its higher skill in the forecast comes from which user-weeks are evaluated."
           r" Skill: RPS skill score of the history's toxicity profile within the week, in percent, after removing each"
           r" week's mean error and mean profile, against predicting each week's average profile.}"
           if skill else
           r" in both designs, so its higher $R^2$ in the forecast comes from which user-weeks are evaluated."
           r" $R^2_{\text{within}}$: after removing each week's mean error and mean toxicity.}"),
        rf"\label{{{label}}}",
        r"\end{table}",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n")
