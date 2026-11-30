"""Descriptives of the fuzzy-set targets (src/fuzzy_membership.py), for the modelled user-weeks.

Writes
    <pipeline>/fuzzy_weekly.parquet         per week: mean membership per set, modelled users
    <tables>/fuzzy_descriptives_<K>.tex     per set: mean (SD) membership per split, how often it is
                                            the dominant set, and R^2 of the membership given the mean
    <figures>/fuzzy_sets_<K>.{pdf,png}      (a) the sets, above the per-message toxicity histogram,
                                            (b) mean membership per set and split,
                                            (c) two user-weeks with the same mean, different shapes
    <figures>/fuzzy_weekly_<K>.{pdf,png}    weekly mean memberships, stacked to 1

"R^2 given the mean" asks what the fuzzy target adds: the share of a set's membership variance
explained by the user-week's mean toxicity alone, nonparametrically (mean membership within 50
quantile bins of the mean). 1 - R^2 is the variance the mean target throws away.

Splits are the experiments' (temporal_split over the weeks of build_targets), so the numbers
match the train / validation / test sets the models see.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl

from src.build_weekly_user_graphs import BERT_CLASSES, build_targets, temporal_split
from src.descriptives import (
    BLUE_RAMP,
    INK,
    INK_MUTED,
    RULE,
    _draw_splits,
    _fmt,
    _save,
    _setup_matplotlib,
    _split_starts,
)
from src.fuzzy_membership import centroid, fuzzy_centers, fuzzy_cols, membership_exprs
from src.pipeline_tables import post_events

SPLITS = {"All": None, "Train": "train", "Validation": "val", "Test": "test"}
R2_BINS = 50
GRID = "#e4e3df"


def set_colors(n_sets: int) -> list[str]:
    """Sequential blue, light (non-toxic set) -> dark (toxic set): the sets are ordered."""
    from matplotlib.colors import LinearSegmentedColormap, to_hex

    cmap = LinearSegmentedColormap.from_list("blue", BLUE_RAMP)
    return [to_hex(cmap(v)) for v in np.linspace(0.25, 1.0, n_sets)]


def set_labels(n_sets: int) -> list[str]:
    return [
        f"$A_{{{k + 1}}}$ (c = {c:.2f})" for k, c in enumerate(fuzzy_centers(n_sets))
    ]


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------


def fuzzy_targets(
    pipe,
    n_sets: int,
    min_messages: int,
    train_ratio: float,
    val_ratio: float,
    events: pl.DataFrame | None = None,
    every: str = "1w",
) -> pl.DataFrame:
    """Modelled user-weeks: timestamp, user, split, mean_max_msg, fuzzy cols. Pass `events`
    (post_events, collected) when the caller already holds them."""
    cols = fuzzy_cols(n_sets)
    events = post_events(pipe).collect() if events is None else events
    targets = build_targets(events, ["mean_max_msg", *cols], min_messages, every)
    splits = temporal_split(
        targets["timestamp"].unique().to_list(), train_ratio, val_ratio
    )
    labels = {w: name for name, weeks in splits._asdict().items() for w in weeks}
    return targets.drop_nulls(cols).with_columns(
        pl.col("timestamp")
        .replace_strict(labels, return_dtype=pl.String)
        .alias("split")
    )


def message_toxicity_histogram(pipe, bins: int = 50) -> tuple[np.ndarray, np.ndarray]:
    """Counts of per-message toxicity (max over the classes) in equal bins on [0, 1]."""
    scores = (
        pipe.scan("toxicity")
        .select(pl.max_horizontal(BERT_CLASSES).alias("x"))
        .drop_nulls()
        .collect()["x"]
        .to_numpy()
    )
    return np.histogram(scores, bins=bins, range=(0, 1))


def r2_given_mean(
    memberships: np.ndarray, mean: np.ndarray, n_bins: int = R2_BINS
) -> np.ndarray:
    """Per set: 1 - E[Var(membership | bin of the mean)] / Var(membership)."""
    edges = np.unique(np.quantile(mean, np.linspace(0, 1, n_bins + 1)))
    bins = np.clip(np.searchsorted(edges, mean, side="right") - 1, 0, len(edges) - 2)
    counts = np.bincount(bins)
    r2 = []
    for m in memberships.T:
        bin_mean = np.bincount(bins, weights=m) / counts
        r2.append(1 - ((m - bin_mean[bins]) ** 2).mean() / m.var())
    return np.array(r2)


def weekly_memberships(targets: pl.DataFrame, cols: list[str]) -> pl.DataFrame:
    return (
        targets.group_by("timestamp", "split")
        .agg(pl.col(cols).mean(), pl.len().alias("modelled_user_weeks"))
        .sort("timestamp")
    )


# ---------------------------------------------------------------------------
# LaTeX
# ---------------------------------------------------------------------------


def write_fuzzy_table(targets: pl.DataFrame, n_sets: int, path: Path) -> None:
    cols = fuzzy_cols(n_sets)
    frames = {
        name: targets if s is None else targets.filter(pl.col("split") == s)
        for name, s in SPLITS.items()
    }
    y = targets.select(cols).to_numpy()
    dominant = np.bincount(y.argmax(axis=1), minlength=n_sets) / len(y)
    r2 = r2_given_mean(y, targets["mean_max_msg"].to_numpy())

    header = " & ".join(f"{name}" for name in frames)
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\small",
        r"\begin{tabular}{lr" + "r" * len(frames) + "rr}",
        r"\toprule",
        rf" & & \multicolumn{{{len(frames)}}}{{c}}{{Membership, mean (SD)}} & & \\",
        rf"\cmidrule(lr){{3-{len(frames) + 2}}}",
        f"Set & Centre & {header} & Dominant & $R^2$ mean \\\\",
        r"\midrule",
    ]
    for k, (col, c) in enumerate(zip(cols, fuzzy_centers(n_sets))):
        cells = [
            f"{_fmt(f[col].mean(), '3')} ({_fmt(f[col].std(), '3')})"
            for f in frames.values()
        ]
        lines.append(
            f"$A_{{{k + 1}}}$ & {_fmt(c, '2')} & "
            + " & ".join(cells)
            + f" & {_fmt(dominant[k], '3')} & {_fmt(r2[k], '3')} \\\\"
        )
    n_text = ", ".join(
        f"{name.lower()} {_fmt(f.height, 'int')}" for name, f in frames.items()
    )
    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        rf"\caption{{Fuzzy-set targets: memberships of a user-week's message toxicity in {n_sets}"
        r" triangular fuzzy sets $A_k$ with centres $c_k$, averaged over the user-week's scored"
        rf" messages (user-weeks: {n_text}). Dominant: share of user-weeks in which the set has the"
        r" highest membership. $R^2$ mean: share of the membership's variance explained by the"
        rf" user-week's mean toxicity (mean membership within {R2_BINS} quantile bins of the mean);"
        r" $1 - R^2$ is what the mean-toxicity target does not capture.}",
        rf"\label{{tab:fuzzy-descriptives-{n_sets}}}",
        r"\end{table}",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n")


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------


def _clean(ax) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.grid(axis="y", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.tick_params(length=2, color=RULE)


def _contrast_examples(
    targets: pl.DataFrame, cols: list[str], window: float = 0.02
) -> tuple[dict, dict]:
    """Two user-weeks with a mean toxicity near the overall median: the most spread out
    (highest variance of the score over the set centres) and the most concentrated."""
    target_mean = float(targets["mean_max_msg"].median())
    near = targets.filter((pl.col("mean_max_msg") - target_mean).abs() < window)
    y = near.select(cols).to_numpy()
    c = fuzzy_centers(len(cols))
    spread = (y * (c[None, :] - centroid(y)[:, None]) ** 2).sum(axis=1)
    return near.row(int(spread.argmax()), named=True), near.row(
        int(spread.argmin()), named=True
    )


def plot_fuzzy_sets(
    targets: pl.DataFrame, hist: tuple[np.ndarray, np.ndarray], n_sets: int, path: Path
) -> None:
    plt = _setup_matplotlib()
    from matplotlib.ticker import FuncFormatter

    cols, colors, labels = fuzzy_cols(n_sets), set_colors(n_sets), set_labels(n_sets)
    centers = fuzzy_centers(n_sets)
    fig = plt.figure(figsize=(6.3, 2.6))
    grid = fig.add_gridspec(2, 3, width_ratios=[1.25, 1, 1], height_ratios=[1, 1])

    # (a) the sets, and below them on the same x-axis where the messages fall
    ax = fig.add_subplot(grid[0, 0])
    x = np.linspace(0, 1, 401)
    step = 1 / (n_sets - 1)
    for k in range(n_sets):
        ax.plot(
            x,
            np.clip(1 - np.abs(x - centers[k]) / step, 0, 1),
            color=colors[k],
            linewidth=1.5,
        )
        ax.text(
            centers[k],
            1.08,
            f"$A_{{{k + 1}}}$",
            ha="center",
            va="bottom",
            fontsize=7,
            color=INK,
        )
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Membership", color=INK_MUTED)
    ax.tick_params(labelbottom=False)
    _clean(ax)
    ax.set_title("(a) Fuzzy sets", loc="left", fontsize=8, color=INK, pad=12)

    ax = fig.add_subplot(grid[1, 0], sharex=ax)
    counts, edges = hist
    ax.bar(
        edges[:-1],
        counts / counts.sum(),
        width=np.diff(edges),
        align="edge",
        color="#8a8a85",
        edgecolor="white",
        linewidth=0.3,
    )
    ax.set_ylabel("Messages", color=INK_MUTED)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.set_xlim(0, 1)
    ax.set_xlabel("Message toxicity")
    _clean(ax)

    # (b) mean membership per set and split
    ax = fig.add_subplot(grid[:, 1])
    split_names = [s for s in SPLITS if SPLITS[s]]
    width = 0.8 / len(split_names)
    split_shades = ["#9ec5f4", "#3987e5", "#0d366b"]
    for j, name in enumerate(split_names):
        f = targets.filter(pl.col("split") == SPLITS[name])
        ax.bar(
            np.arange(n_sets) + (j - 1) * width,
            f.select(cols).mean().row(0),
            width=width * 0.9,
            color=split_shades[j],
            label=name.lower(),
        )
    ax.set_xticks(np.arange(n_sets), [f"$A_{{{k + 1}}}$" for k in range(n_sets)])
    ax.set_ylabel("Mean membership", color=INK_MUTED)
    ax.legend(frameon=False, fontsize=7, loc="upper right")
    _clean(ax)
    ax.set_title("(b) Per data split", loc="left", fontsize=8, color=INK)

    # (c) same mean, different shape
    ax = fig.add_subplot(grid[:, 2])
    spread, concentrated = _contrast_examples(targets, cols)
    for j, (row, shade, name) in enumerate(
        [(concentrated, "#9ec5f4", "conc."), (spread, "#184f95", "spread")]
    ):
        ax.bar(
            np.arange(n_sets) + (j - 0.5) * 0.4,
            [row[c] for c in cols],
            width=0.36,
            color=shade,
            label=rf"{name} ($\mu = {row['mean_max_msg']:.2f}$)",
        )
    ax.set_xticks(np.arange(n_sets), [f"$A_{{{k + 1}}}$" for k in range(n_sets)])
    ax.set_ylim(0, 1)
    ax.set_ylabel("Membership", color=INK_MUTED)
    ax.legend(frameon=False, fontsize=7, loc="upper right")
    _clean(ax)
    ax.set_title("(c) Same mean", loc="left", fontsize=8, color=INK)

    fig.tight_layout(w_pad=1.2)
    _save(fig, path)
    plt.close(fig)


def plot_fuzzy_weekly(weekly: pl.DataFrame, n_sets: int, path: Path) -> None:
    """Weekly mean membership per set, stacked to 1, dark = toxic set at the top."""
    plt = _setup_matplotlib()
    import matplotlib.dates as mdates

    cols, colors, labels = fuzzy_cols(n_sets), set_colors(n_sets), set_labels(n_sets)
    x = mdates.date2num(weekly["timestamp"].to_list())
    fig, ax = plt.subplots(figsize=(6.3, 2.4))
    ax.stackplot(
        x,
        weekly.select(cols).to_numpy().T,
        colors=colors,
        labels=labels,
        edgecolor="white",
        linewidth=0.4,
    )
    ax.set_ylim(0, 1)
    ax.set_xlim(x[0], x[-1] + 7.0)
    ax.set_ylabel("Mean membership", color=INK_MUTED)
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(length=2, color=RULE)
    _draw_splits(
        ax,
        _split_starts(weekly, x),
        x[-1] + 7.0,
        label_y=1.02,
        transform=ax.get_xaxis_transform(),
    )
    handles, legend_labels = ax.get_legend_handles_labels()
    ax.legend(
        handles[::-1],
        legend_labels[::-1],
        frameon=False,
        fontsize=7,
        loc="center left",
        bbox_to_anchor=(1.01, 0.5),
    )
    ax.set_title(
        "Mean fuzzy-set membership of modelled user-weeks, per week",
        loc="left",
        fontsize=8,
        color=INK,
        pad=14,
    )
    fig.tight_layout()
    _save(fig, path)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Step
# ---------------------------------------------------------------------------


def write_fuzzy_descriptives(
    pipe,
    *,
    n_sets: int,
    tables_dir: Path,
    figures_dir: Path,
    min_messages: int = 1,
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    every: str = "1w",
) -> dict:
    cols = fuzzy_cols(n_sets)
    targets = fuzzy_targets(
        pipe, n_sets, min_messages, train_ratio, val_ratio, every=every
    )
    weekly = weekly_memberships(targets, cols)
    weekly.write_parquet(pipe.path("fuzzy_weekly"))

    write_fuzzy_table(
        targets, n_sets, Path(tables_dir) / f"fuzzy_descriptives_{n_sets}.tex"
    )
    plot_fuzzy_sets(
        targets,
        message_toxicity_histogram(pipe),
        n_sets,
        Path(figures_dir) / f"fuzzy_sets_{n_sets}",
    )
    plot_fuzzy_weekly(weekly, n_sets, Path(figures_dir) / f"fuzzy_weekly_{n_sets}")
    return {"modelled_user_weeks": targets.height, "weeks": weekly.height}
