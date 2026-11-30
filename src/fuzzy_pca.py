"""Goodness of fit for the fuzzy-set targets, in the plane of their first two principal components.

A fuzzy<K> target is a histogram over K sets that sums to 1, so it has K - 1 free dimensions, and
the sets are strongly dependent (on the data, the lowest and the highest set correlate at about
-0.75). One scatter plot per set would show the same signal K times. Instead, every user-week is
one point: its histogram projected on the first two principal components.

PCA choices:
- Fitted on the TRAINING user-weeks only, then applied to the test targets and predictions, so
  the axes do not depend on what is being evaluated.
- Covariance, not correlation: all sets are on the same scale (shares of a user-week's
  messages), so a set that varies more should weigh more. With correlations the variance spreads
  more evenly over the components (on the data PC1 drops from about 74% to 46%).
- Raw memberships, not log-ratios: the usual transform for compositions breaks on the many
  exact zeros (no message in a set).
- Signs are arbitrary; every component is oriented so the most toxic set loads positively.
  The axis labels name a direction only when the loadings have that shape (PC1 increasing over
  the sets; PC2 positive at both ends and negative in the middle), otherwise they stay neutral.

What to look for: the true test histograms fill a wide region; the predictions sit in a small
streak near the centre (low SD ratio) and, unlike the true values, PC1 and PC2 of the predictions
are strongly correlated: the models move the whole histogram along one line instead of predicting
its shape separately from its level.

Predictions of a condition are averaged over its seed runs, one row per test user-week.

Writes
    <figures>/fuzzy_pca_<K>.{pdf,png}         loadings, true test histograms, one model
    <figures>/fuzzy_pca_models_<K>.{pdf,png}  true test histograms and every condition (appendix)
    <tables>/fuzzy_pca_<K>.tex                per condition: R² and SD ratio on PC1 / PC2, corr(PC1, PC2)
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl

from src.descriptives import INK, INK_MUTED, RULE, _save, _setup_matplotlib
from src.experiment_runner import CONDITION_KEY, _fmt_int, group_by_condition, short_label
from src.fuzzy_descriptives import fuzzy_targets
from src.fuzzy_membership import fuzzy_centers, fuzzy_cols
from src.model_fit import DENSITY_RAMP, GRID, KEYS

PC_COLORS = ["#2a78d6", "#eb6834"]  # categorical slots 1-2: PC1, PC2


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------


class PCA:
    """Covariance PCA of membership vectors; components oriented so the last set loads >= 0."""

    def __init__(self, x: np.ndarray):
        self.mean = x.mean(axis=0)
        values, vectors = np.linalg.eigh(np.cov((x - self.mean).T))
        order = values.argsort()[::-1]
        values = np.clip(values[order], 0, None)  # the sum-to-1 direction has eigenvalue ~0
        vectors = vectors[:, order]
        self.loadings = vectors * np.where(vectors[-1] < 0, -1.0, 1.0)
        self.share = values / values.sum()

    def transform(self, x: np.ndarray, n: int = 2) -> np.ndarray:
        return (x - self.mean) @ self.loadings[:, :n]


def seed_mean_memberships(results: list[dict], output_dir: Path, cols: list[str]) -> tuple[np.ndarray, dict]:
    """True test memberships and, per condition, the predictions averaged over its seed runs,
    all in the same (timestamp, user) row order."""
    true, preds = None, {}
    for label, runs in group_by_condition(results).items():
        frames = [
            pl.read_parquet(Path(output_dir) / r["run_name"] / "predictions.parquet").sort(KEYS) for r in runs
        ]
        keys = frames[0].select(KEYS)
        for f in frames[1:]:
            if not f.select(KEYS).equals(keys):
                raise ValueError(f"Seed runs of {label} were not evaluated on the same user-weeks")
        y = frames[0].select(f"true_{c}" for c in cols).to_numpy()
        if true is None:
            true, first_keys = y, keys
        elif not (keys.equals(first_keys) and np.allclose(y, true)):
            raise ValueError(f"{label} was not evaluated on the same user-weeks as the other conditions")
        preds[label] = np.mean([f.select(f"pred_{c}" for c in cols).to_numpy() for f in frames], axis=0)
    return true, preds


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------


def _r2(y: np.ndarray, p: np.ndarray) -> float:
    return float(1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum())


def plane_stats(true_pc: np.ndarray, pred_pc: np.ndarray) -> dict:
    """R² and SD ratio (predicted / true) per component; correlation of PC1 and PC2 of the
    predictions (NaN for a constant prediction)."""
    spread = pred_pc.std(axis=0) > 1e-9
    return {
        "r2": [_r2(true_pc[:, k], pred_pc[:, k]) for k in range(2)],
        "sd_ratio": [float(pred_pc[:, k].std() / true_pc[:, k].std()) for k in range(2)],
        "corr": float(np.corrcoef(pred_pc.T)[0, 1]) if spread.all() else np.nan,
    }


def axis_labels(pca: PCA) -> list[str]:
    pc1, pc2 = pca.loadings[:, 0], pca.loadings[:, 1]
    first = f"PC1 ({pca.share[0]:.0%})"
    second = f"PC2 ({pca.share[1]:.0%})"
    if np.all(np.diff(pc1) > 0):
        first += ": more toxic →"
    if pc2[0] > 0 and pc2[-1] > 0 and np.all(pc2[1:-1] < 0):
        second += "\nextremes ↑ / middle ↓"
    return [first, second]


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------


def _style(ax) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(length=2, color=RULE)


def _extent(true_pc: np.ndarray) -> tuple[float, float, float, float]:
    """Axis limits from the true values (0.1-99.9th percentile), shared by every panel."""
    lo, hi = np.quantile(true_pc, [0.001, 0.999], axis=0)
    pad = 0.05 * (hi - lo)
    return lo[0] - pad[0], hi[0] + pad[0], lo[1] - pad[1], hi[1] + pad[1]


def _constant(xy: np.ndarray) -> bool:
    return bool((xy.std(axis=0) < 1e-9).all())


def _density(ax, xy: np.ndarray, extent, labels: list[str], title: str, norm, cmap):
    """Hexbin density of the points; a constant prediction is drawn as one marker instead."""
    ax.axhline(0, color=GRID, linewidth=0.6, zorder=0)
    ax.axvline(0, color=GRID, linewidth=0.6, zorder=0)
    hb = None
    if _constant(xy):
        ax.plot(*xy[0], "o", color=INK, markersize=4)
        ax.annotate("all user-weeks", xy[0], xytext=(6, 6), textcoords="offset points", fontsize=6, color=INK_MUTED)
    else:
        hb = ax.hexbin(xy[:, 0], xy[:, 1], gridsize=45, extent=extent, cmap=cmap, norm=norm, mincnt=1,
                       linewidths=0)
    ax.set_xlim(extent[:2])
    ax.set_ylim(extent[2:])
    ax.set_xlabel(labels[0], fontsize=7, color=INK_MUTED)
    ax.set_ylabel(labels[1], fontsize=7, color=INK_MUTED)
    ax.set_title(title, loc="left", fontsize=7.5, color=INK, pad=3)
    _style(ax)
    return hb


def _stats_text(s: dict) -> str:
    return (f"$R^2$ PC1 {s['r2'][0]:.3f}, PC2 {s['r2'][1]:.3f}\n"
            f"SD pred/true {s['sd_ratio'][0]:.2f}, {s['sd_ratio'][1]:.2f}")


def _colorbar(fig, hb, rect) -> None:
    cb = fig.colorbar(hb, cax=fig.add_axes(rect))
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=6, length=2, color=RULE)
    cb.set_label("user-weeks", fontsize=6.5, color=INK_MUTED)


def _norm_cmap(panels: list[np.ndarray], extent):
    """One log colour scale for every panel, up to the densest cell of any panel (estimated on a
    square grid as fine as the hexagons; the predictions are far denser than the true values)."""
    from matplotlib.colors import LinearSegmentedColormap, LogNorm

    box = [extent[:2], extent[2:]]
    top = max(
        np.histogram2d(xy[:, 0], xy[:, 1], bins=45, range=box)[0].max()
        for xy in panels
        if not _constant(xy)  # the training mean: every user-week in one cell
    )
    return LogNorm(1, top), LinearSegmentedColormap.from_list("blue", DENSITY_RAMP)


def plot_pca(pca: PCA, true_pc: np.ndarray, label: str, pred_pc: np.ndarray, stats: dict, path: Path) -> None:
    """(a) loadings of PC1 and PC2 over the sets, (b) true test histograms, (c) one condition."""
    plt = _setup_matplotlib()

    n_sets = len(pca.mean)
    extent = _extent(true_pc)
    norm, cmap = _norm_cmap([true_pc, pred_pc], extent)
    labels = axis_labels(pca)

    fig, (a, b, c) = plt.subplots(1, 3, figsize=(6.3, 2.5), gridspec_kw={"width_ratios": [0.85, 1, 1]})
    a.axhline(0, color=RULE, linewidth=0.6)
    for k, color in enumerate(PC_COLORS):
        a.plot(np.arange(n_sets), pca.loadings[:, k], color=color, linewidth=1.4, marker="o", markersize=3,
               label=f"PC{k + 1} ({pca.share[k]:.0%})")
    a.set_xticks(np.arange(n_sets), [f"$A_{{{k + 1}}}$\n{c:g}" for k, c in enumerate(fuzzy_centers(n_sets))])
    a.set_ylim(-1, 1)
    a.set_xlabel("Fuzzy set (centre)", fontsize=7, color=INK_MUTED)
    a.set_ylabel("Loading", fontsize=7, color=INK_MUTED)
    a.set_title("(a) Components", loc="left", fontsize=7.5, color=INK, pad=3)
    a.legend(frameon=False, fontsize=6.5, loc="upper left")
    a.grid(axis="y", color=GRID, linewidth=0.6)
    a.set_axisbelow(True)
    _style(a)

    _density(b, true_pc, extent, labels, "(b) True test histograms", norm, cmap)
    hb = _density(c, pred_pc, extent, labels, f"(c) Predicted: {label}", norm, cmap)
    c.text(0.03, 0.97, _stats_text(stats), transform=c.transAxes, ha="left", va="top", fontsize=6.5, color=INK)
    c.set_ylabel("")
    fig.subplots_adjust(left=0.09, right=0.9, bottom=0.24, top=0.9, wspace=0.5)
    _colorbar(fig, hb, [0.92, 0.3, 0.012, 0.5])
    _save(fig, path)
    plt.close(fig)


def plot_pca_models(pca: PCA, true_pc: np.ndarray, preds_pc: dict, stats: dict, path: Path) -> None:
    """Small multiples on the same axes and colour scale: the true test histograms, then every
    condition (the training mean is a single point)."""
    plt = _setup_matplotlib()

    extent = _extent(true_pc)
    labels = axis_labels(pca)
    panels = [("True test histograms", true_pc)] + list(preds_pc.items())
    norm, cmap = _norm_cmap([xy for _, xy in panels], extent)
    n_cols = 3
    n_rows = -(-len(panels) // n_cols)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(6.3, 2.15 * n_rows + 0.2), squeeze=False)
    hb = None
    for i, ax in enumerate(axes.flat):
        if i >= len(panels):
            ax.set_visible(False)
            continue
        title, xy = panels[i]
        drawn = _density(ax, xy, extent, labels, f"({'abcdefghijkl'[i]}) {title.replace(' features', '')}", norm, cmap)
        hb = drawn or hb
        if i:
            ax.text(0.03, 0.97, _stats_text(stats[title]), transform=ax.transAxes, ha="left", va="top",
                    fontsize=6, color=INK)
        if i % n_cols:
            ax.set_ylabel("")
        if i < len(panels) - n_cols:
            ax.set_xlabel("")
    fig.subplots_adjust(left=0.11, right=0.9, bottom=0.08, top=0.95, wspace=0.3, hspace=0.45)
    _colorbar(fig, hb, [0.92, 0.3, 0.012, 0.4])
    _save(fig, path)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Table
# ---------------------------------------------------------------------------


def write_pca_table(pca: PCA, true_pc: np.ndarray, stats: dict, n_train: int, path: Path, label: str) -> None:
    def num(x: float, digits: int = 3) -> str:
        return "--" if np.isnan(x) else f"${x:.{digits}f}$"

    n_sets = len(pca.mean)
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\small",
        r"\begin{tabular}{lrrrrr}",
        r"\toprule",
        r" & \multicolumn{2}{c}{$R^2$} & \multicolumn{2}{c}{$\mathrm{SD}_{\hat y} / \mathrm{SD}_y$} & \\",
        r"\cmidrule(lr){2-3} \cmidrule(lr){4-5}",
        r"Model setting & PC1 & PC2 & PC1 & PC2 & $r(\mathrm{PC1}, \mathrm{PC2})$ \\",
        r"\midrule",
        rf"True test values & & & & & {num(float(np.corrcoef(true_pc.T)[0, 1]))} \\",
    ]
    for condition, s in stats.items():
        lines.append(
            f"{short_label(condition)} & {num(s['r2'][0])} & {num(s['r2'][1])} & {num(s['sd_ratio'][0], 2)}"
            f" & {num(s['sd_ratio'][1], 2)} & {num(s['corr'], 2)} \\\\"
        )
    shares = ", ".join(f"{s:.0%}".replace("%", r"\%") for s in pca.share[:-1])
    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        rf"\caption{{Fit of the {n_sets} fuzzy-set memberships on their first two principal components,"
        rf" fitted on the {_fmt_int(n_train)} training user-weeks (covariance PCA; variance shares of"
        rf" the components {shares}). Test set, predictions averaged over the training seeds."
        r" $\mathrm{SD}_{\hat y} / \mathrm{SD}_y$: spread of the predictions relative to the true values;"
        r" $r(\mathrm{PC1}, \mathrm{PC2})$: correlation of the two components, which is close to 0 for the"
        r" true values, so a high value means the predicted shape only follows the predicted level."
        rf" {CONDITION_KEY}}}",
        rf"\label{{{label}}}",
        r"\end{table}",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n")


# ---------------------------------------------------------------------------
# Step
# ---------------------------------------------------------------------------


def write_fuzzy_pca(
    pipe,
    results: list[dict],
    output_dir: Path,
    *,
    n_sets: int,
    figures_dir: Path,
    tables_dir: Path,
    min_messages: int,
    train_ratio: float,
    val_ratio: float,
    events: pl.DataFrame | None = None,
    representative: str = "GAT, user features",
    every: str = "1w",
    name_suffix: str = "",
) -> dict:
    cols = fuzzy_cols(n_sets)
    targets = fuzzy_targets(pipe, n_sets, min_messages, train_ratio, val_ratio, events=events, every=every)
    train = targets.filter(pl.col("split") == "train").select(cols).to_numpy()
    pca = PCA(train)

    true, preds = seed_mean_memberships(results, output_dir, cols)
    true_pc = pca.transform(true)
    preds_pc = {label: pca.transform(p) for label, p in preds.items()}
    stats = {label: plane_stats(true_pc, p) for label, p in preds_pc.items()}

    write_pca_table(pca, true_pc, stats, len(train), Path(tables_dir) / f"fuzzy_pca_{n_sets}{name_suffix}.tex",
                    label=f"tab:fuzzy-pca-{n_sets}{name_suffix.replace('_', '-')}")
    if representative in preds_pc:
        plot_pca(pca, true_pc, representative, preds_pc[representative], stats[representative],
                 Path(figures_dir) / f"fuzzy_pca_{n_sets}{name_suffix}")
    plot_pca_models(pca, true_pc, preds_pc, stats, Path(figures_dir) / f"fuzzy_pca_models_{n_sets}{name_suffix}")
    return {"share": pca.share.tolist(), **{label: s["r2"] for label, s in stats.items()}}
