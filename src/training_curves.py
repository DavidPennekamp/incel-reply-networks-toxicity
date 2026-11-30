"""Training and validation loss per epoch of the graph models (supplementary figure).

Read from each run's metrics.json (`training`: train/val loss per epoch, best epoch, early stop),
so it needs no retraining. One panel per graph condition, one thin line per seed for each loss;
the dot marks the epoch whose weights were kept (lowest validation loss), and the run stops
`patience` epochs later. The loss is the cross-entropy with the soft fuzzy targets, the one the
GAT trains and early-stops on. Train loss is computed with dropout on and over other weeks than
the validation loss, so the two levels are not directly comparable; the shape is what matters.
HGBT keeps no per-iteration loss (only n_iter, in metrics.json), so it is not shown.

    uv run python -m src.training_curves  # the main analysis, K = 5
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from src.descriptives import INK_MUTED, _save, _setup_matplotlib
from src.model_fit import GRID, SERIES, _style

TRAIN, VAL = SERIES[0], SERIES[1]
PANELS = {  # run name prefix -> panel title
    "GAT-{y}-user": "GAT",
    "GAT-edge-{y}-user": "GAT-edge",
    "GAT-edge-{y}-shuffled": "GAT-edge, shuffled",
}


def load_traces(output_dir: Path, y_name: str) -> dict[str, list[dict]]:
    """{panel title: [training dict per seed]} for the runs that kept a trace."""
    traces = {}
    for prefix, title in PANELS.items():
        runs = sorted(Path(output_dir).glob(f"{prefix.format(y=y_name)}-lag_*-seed_*/metrics.json"))
        found = [json.loads(p.read_text()).get("training") for p in runs]
        if found := [t for t in found if t and "val_loss" in t]:
            traces[title] = found
    return traces


def plot_training_curves(traces: dict[str, list[dict]], path: Path) -> None:
    """Top row train, bottom row validation loss (each row its own y-range: the levels differ,
    and one scale would flatten both curves); epoch 1 is cut from the y-range, not the lines."""
    plt = _setup_matplotlib()

    fig, axes = plt.subplots(2, len(traces), figsize=(6.3, 3.9), sharex="col", sharey="row", squeeze=False)
    for col, (title, runs) in enumerate(traces.items()):
        for row, (key, color) in enumerate([("train_loss", TRAIN), ("val_loss", VAL)]):
            ax = axes[row, col]
            for t in runs:
                loss = np.asarray(t[key])
                ax.plot(np.arange(1, len(loss) + 1), loss, color=color, linewidth=0.9, alpha=0.75)
                if key == "val_loss":
                    best = t["best_epoch"]
                    ax.plot(best, loss[best - 1], "o", markersize=4, color=color,
                            markeredgecolor="white", markeredgewidth=0.7, zorder=3)
            _style(ax, "y")
        axes[0, col].set_title(title, fontsize=8, loc="left")
        axes[1, col].set_xlabel("Epoch")
    for row, key in enumerate(["train_loss", "val_loss"]):
        values = np.concatenate([t[key][2:] for runs in traces.values() for t in runs])
        low, high = np.quantile(values, [0.0, 0.995])
        pad = (high - low) * 0.08
        axes[row, 0].set_ylim(low - pad, high + pad)
    axes[0, 0].set_ylabel("Train loss")
    axes[1, 0].set_ylabel("Validation loss")
    fig.text(0.5, 0.01, "One line per seed; dot: the kept epoch (lowest validation loss)",
             ha="center", fontsize=7, color=INK_MUTED)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    _save(fig, path)
    plt.close(fig)


def summary(traces: dict[str, list[dict]]) -> list[str]:
    """One line per panel: epochs run and best epoch over the seeds."""
    return [
        f"{title}: epochs run {[t['epochs_run'] for t in runs]}, best {[t['best_epoch'] for t in runs]}"
        for title, runs in traces.items()
    ]


def write_training_curves(output_dir: Path, y_name: str, figures_dir: Path, name_suffix: str = "") -> None:
    traces = load_traces(output_dir, y_name)
    if not traces:
        print(f"No training traces in {output_dir}")
        return
    plot_training_curves(traces, Path(figures_dir) / f"training_curves_{y_name}{name_suffix}")
    print("\n".join(summary(traces)))


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    write_training_curves(root / "output/experiments/weekly/fuzzy5", "fuzzy5", root / "output/figures/weekly")
