"""Forest plots of the planned contrasts (experiments E1-E7) for non-specialist readers.

contrasts_forest_fuzzy<K>   skill score (RPS) with 95% CI per experiment, within the week (filled)
                            and on all errors (open); the shaded band is the bound used by the
                            equivalence test (|skill| < 0.02, Cohen's small effect). Both plots in
                            percent of the simpler model's error, as the tables.
degree_contrasts_fuzzy<K>   the within-week skill per degree quartile, one panel per experiment.

Both are drawn from tables the pipeline already has (paired_tests, degree_contrasts), so they
rebuild from cached runs.
"""

from __future__ import annotations

from pathlib import Path

import polars as pl

from src.descriptives import INK, INK_MUTED, RULE, _save, _setup_matplotlib
from src.experiment_runner import CONTRAST_ADDS, CONTRAST_DISPLAY, WITHIN, contrast_rank
from src.model_fit import GRID, SERIES, _style

BAND_LABEL = "too small to matter (below 2%)"
BAND_COLOR = "#e4e3df"


def _y_label(contrast: str) -> str:
    name = CONTRAST_DISPLAY.get(contrast, contrast)
    adds = CONTRAST_ADDS.get(name)
    if adds is None:
        return name
    return f"{name}  {adds if adds.endswith('alone') else '+ ' + adds}"


def _f2(tests: pl.DataFrame) -> pl.DataFrame:
    """The tested rows (skill score; f² before 2026-11-18), in percent."""
    return tests.filter(pl.col("statistic") == "skill").with_columns(pl.col("effect", "ci_low", "ci_high") * 100)


def plot_contrasts_forest(tests: pl.DataFrame, path: Path, *, bound: float, period: str = "week") -> None:
    plt = _setup_matplotlib()
    f2, bound = _f2(tests), 100 * bound
    within, overall = f2.filter(pl.col("measure") == WITHIN), f2.filter(pl.col("measure") != WITHIN)
    contrasts = within["contrast"].to_list()
    fig, ax = plt.subplots(figsize=(6.3, 0.55 * len(contrasts) + 1.7))
    ax.axvspan(-bound, bound, color=BAND_COLOR, alpha=0.7, linewidth=0, zorder=0)
    ax.axvline(0, color=INK, linewidth=0.8, zorder=1)
    color, offset = SERIES[0], 0.14
    for i, name in enumerate(contrasts):
        for part, dy, filled in ((within, -offset, True), (overall, offset, False)):
            r = part.filter(pl.col("contrast") == name).row(0, named=True)
            y = i + dy
            ax.plot([r["ci_low"], r["ci_high"]], [y, y], color=color, linewidth=1.3, zorder=2)
            ax.plot(r["effect"], y, "o", markersize=5.5, color=color, markerfacecolor=color if filled else "white",
                    markeredgewidth=1.3, zorder=3)
    ax.set_yticks(range(len(contrasts)), [_y_label(c) for c in contrasts], fontsize=8)
    ax.set_ylim(len(contrasts) - 0.5, -0.9)
    ax.set_xlabel(r"Skill score: % of the simpler model's error removed (95% CI); larger = better", fontsize=8, color=INK_MUTED)
    ax.text(0, -0.78, BAND_LABEL, ha="center", va="center", fontsize=6.5, color=INK_MUTED)
    ax.plot([], [], "o", color=color, label=f"within the {period} (telling users apart)")
    ax.plot([], [], "o", color=color, markerfacecolor="white", markeredgewidth=1.3, label=f"all errors (also the level of the {period})")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, fontsize=6.5, frameon=False)
    _style(ax, "x")
    ax.tick_params(labelsize=7)
    fig.tight_layout()
    _save(fig, path)


def plot_degree_contrasts(degree: pl.DataFrame, path: Path, *, bound: float, period: str = "week") -> None:
    plt = _setup_matplotlib()
    within, bound = _f2(degree).filter(pl.col("measure") == WITHIN), 100 * bound
    contrasts = sorted(within["contrast"].unique().to_list(), key=contrast_rank)
    bands = within.select("band", "degree_min", "degree_max").unique().sort("band")
    n_bands = bands.height
    ncols = 3
    nrows = -(-len(contrasts) // ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(6.3, 1.9 * nrows + 0.6), sharey=True, squeeze=False)
    low = min(within["ci_low"].min(), -bound) * 1.08
    high = max(within["ci_high"].max(), bound) * 1.08
    for k, ax in enumerate(axes.ravel()):
        if k >= len(contrasts):
            ax.set_visible(False)
            continue
        part = within.filter(pl.col("contrast") == contrasts[k]).sort("band")
        ax.axvspan(-bound, bound, color=BAND_COLOR, alpha=0.7, linewidth=0, zorder=0)
        ax.axvline(0, color=INK, linewidth=0.8, zorder=1)
        for r in part.iter_rows(named=True):
            y = int(r["band"]) - 1 if part["band"].min() == 1 else int(r["band"])
            ax.plot([r["ci_low"], r["ci_high"]], [y, y], color=SERIES[0], linewidth=1.3, zorder=2)
            ax.plot(r["effect"], y, "o", markersize=4.5, color=SERIES[0], zorder=3)
        ax.set_xlim(low, high)
        ax.set_title(_y_label(contrasts[k]), loc="left", fontsize=7, color=INK, pad=3)
        ax.tick_params(labelsize=6.5)
        _style(ax, "x")
        if k % ncols == 0:
            ax.set_yticks(range(n_bands), [
                f"Q{i + 1}: " + (f"{r['degree_min']}" if r["degree_min"] == r["degree_max"] else f"{r['degree_min']}–{r['degree_max']}")
                for i, r in enumerate(bands.iter_rows(named=True))
            ], fontsize=6.5)
        if k // ncols == nrows - 1 or k + ncols >= len(contrasts):
            ax.set_xlabel(r"Skill score, % (95% CI)", fontsize=7, color=INK_MUTED)
    axes[0, 0].set_ylim(n_bands - 0.5, -0.5)
    fig.supylabel("Reply partners per week (quartile: range)", fontsize=7, color=INK_MUTED)
    fig.text(0.5, 0.005, f"Shaded: {BAND_LABEL}. Within the {period}.", ha="center", va="bottom", fontsize=6.5, color=INK_MUTED)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    _save(fig, path)
