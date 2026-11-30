"""True and predicted toxicity on a piece of the reply network in one test week (illustration).

A whole week (~470 modelled users plus their neighbours) is a hairball, so the figure shows a
connected sample of `N_NODES` users, drawn with one layout in every panel: the true centroid
(mean toxicity) and the seed-averaged predicted centroid of the chosen conditions.

Choices:
- The week is the test week with the median number of modelled users (not picked on fit), unless
  one is given.
- Only users with a target that week are drawn (neighbours below `MIN_MESSAGES_PER_WEEK` have no
  true value). Edges are the week's quote replies between them, direction and self-replies
  dropped, widths by message count.
- The sample is a snowball from the most connected user: each step adds the user with the most
  replies to the users already in, so it is the dense core of the week, not a random slice.
- That core is dense (~15 edges per user even among ties of three or more replies), so only each
  user's `TIES` strongest ties within the sample are drawn and laid out; colours and node sizes
  (replies within the sample) use all edges.
- Top row (a-d): colour on one scale for all panels (the 2nd–98th percentile of the true values
  in the sample), so the compression of the predictions toward the mean is visible as it is.
  Bottom row (e-h): each panel coloured by within-panel rank, which shows whether a model orders
  the users like the truth even where its spread is too small to see on the shared scale.
- The last column is a reference: the true values handed to the users in a random order
  (`RANDOM_SEED`, fixed, not chosen on how it looks; the layout and sample have no randomness,
  so a rerun on the same runs gives the same figure). Ranks spread the shades evenly in every
  panel, so any ordering looks like a plausible mix of light and dark; the random panel shows
  what chance alone looks like, and the footnote gives the 90% range of ρ under random orderings.
- `network_week_true_<target>`: panel a alone, larger, as the picture of a weekly network in the
  data chapter.

    uv run python -m src.network_plot                   # median test week
    uv run python -m src.network_plot 2026-01-19        # a given week (its Monday)
"""

from __future__ import annotations

import sys
from datetime import datetime
from pathlib import Path

import networkx as nx
import numpy as np
import polars as pl

from src.descriptives import BLUE_RAMP, INK, INK_MUTED, RULE, _save, _setup_matplotlib
from src.model_fit import load_results, seed_mean_predictions

N_NODES = 50
PANELS = {  # condition label -> panel title
    "HGBT, user + centrality features": "MS3 HGBT + centr.",
    "GAT, user + edge features": "MS6 GAT-edge",
}
TIES = 3  # strongest ties drawn per user
RANDOM = "Random order"
RANDOM_SEED = 0


def median_week(frame: pl.DataFrame) -> datetime:
    sizes = frame.group_by("timestamp").len().sort("len", "timestamp")
    return sizes["timestamp"][len(sizes) // 2]


def week_graph(edges_path: Path, week: datetime, users: set[int]) -> nx.Graph:
    """Undirected weighted reply graph of one week among `users`."""
    week_edges = (
        pl.scan_parquet(edges_path)
        .filter(pl.col("timestamp") == week, pl.col("user") != pl.col("parent_user"))
        .select("user", "parent_user", "weight")
        .collect()
        .filter(pl.col("user").is_in(users) & pl.col("parent_user").is_in(users))
        .with_columns(a=pl.min_horizontal("user", "parent_user"), b=pl.max_horizontal("user", "parent_user"))
        .group_by("a", "b")
        .agg(pl.col("weight").sum())
    )
    g = nx.Graph()
    g.add_weighted_edges_from(week_edges.select("a", "b", "weight").iter_rows())
    return g


def snowball(g: nx.Graph, n: int) -> nx.Graph:
    """Connected sample of n nodes grown from the highest weighted-degree node, each step adding
    the outside node with the largest summed edge weight into the sample (ties: lower id)."""
    start = max(g.nodes, key=lambda u: (g.degree(u, weight="weight"), -u))
    chosen, pull = {start}, {}
    for v, d in g[start].items():
        pull[v] = d["weight"]
    while len(chosen) < n and pull:
        nxt = max(pull, key=lambda u: (pull[u], -u))
        chosen.add(nxt)
        del pull[nxt]
        for v, d in g[nxt].items():
            if v not in chosen:
                pull[v] = pull.get(v, 0) + d["weight"]
    return g.subgraph(chosen).copy()


def strongest_ties(g: nx.Graph, k: int) -> nx.Graph:
    """Edges that are among the k heaviest of at least one endpoint (ties: lower neighbour id)."""
    keep = nx.Graph()
    keep.add_nodes_from(g)
    for u in g:
        top = sorted(g[u].items(), key=lambda item: (-item[1]["weight"], item[0]))[:k]
        keep.add_weighted_edges_from((u, v, d["weight"]) for v, d in top)
    return keep


def _ranks(x: np.ndarray) -> np.ndarray:
    return (np.argsort(np.argsort(x)) + 0.5) / len(x)


def chance_rho(n: int, draws: int = 10_000, seed: int = 0) -> tuple[float, float]:
    """5th and 95th percentile of Spearman ρ between two random orderings of n users."""
    rng = np.random.default_rng(seed)
    rho = [np.corrcoef(np.arange(n), rng.permutation(n))[0, 1] for _ in range(draws)]
    return tuple(np.quantile(rho, [0.05, 0.95]))


def plot_network(sub: nx.Graph, values: dict[str, np.ndarray], nodes: list[int], week: datetime,
                 path: Path, period: str = "week") -> None:
    """Top row: the values on one shared scale; bottom row: each panel's ranks. Panels lettered
    row by row."""
    plt = _setup_matplotlib()
    from matplotlib.colors import LinearSegmentedColormap, Normalize

    cmap = LinearSegmentedColormap.from_list("tox", BLUE_RAMP)
    true = values["True"]
    rows = [  # (colours per panel, norm, colour bar label, note under a prediction panel)
        (dict(values), Normalize(*np.quantile(true, [0.02, 0.98])),
         "Mean toxicity (centroid)", lambda v: f"SD {v.std():.3f}, r = {np.corrcoef(true, v)[0, 1]:.2f}"),
        ({t: _ranks(v) for t, v in values.items()}, Normalize(0, 1),
         "Rank within panel", lambda v: f"Spearman ρ = {np.corrcoef(_ranks(true), _ranks(v))[0, 1]:.2f}"),
    ]

    drawn = strongest_ties(sub, TIES)
    pos = nx.kamada_kawai_layout(drawn, weight=None)
    xy = np.array([pos[u] for u in nodes])
    strength = np.array([sub.degree(u, weight="weight") for u in nodes])
    sizes = 8 + 60 * np.sqrt(strength / strength.max())
    weights = np.array([d["weight"] for *_, d in drawn.edges(data=True)])
    widths = 0.25 + 1.1 * np.sqrt(weights / weights.max())

    fig, axes = plt.subplots(2, len(values), figsize=(6.3, 4.6), squeeze=False)
    letters = iter("abcdefghijkl")
    for row_axes, (colours, norm, label, note) in zip(axes, rows):
        for ax, (title, c) in zip(row_axes, colours.items()):
            nx.draw_networkx_edges(drawn, pos, ax=ax, width=widths, edge_color=RULE, alpha=0.45)
            ax.scatter(xy[:, 0], xy[:, 1], s=sizes, c=c, cmap=cmap, norm=norm,
                       edgecolors=INK, linewidths=0.4, zorder=3)
            text = f"SD {true.std():.3f}" if title == "True" and label.startswith("Mean") else (
                "" if title == "True" else note(values[title]))
            ax.text(0.5, -0.01, text, transform=ax.transAxes, ha="center", va="top", fontsize=6.5, color=INK_MUTED)
            ax.set_title(rf"$\bf{{{next(letters)}}}$  {title}", fontsize=7.5, loc="left")
            ax.set_axis_off()
        cbar = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), ax=row_axes, fraction=0.025, pad=0.02)
        cbar.set_label(label, fontsize=7, color=INK_MUTED)
        cbar.ax.tick_params(labelsize=7, length=2, color=RULE)
        cbar.outline.set_visible(False)
    fig.text(0.01, 0.01,
             f"{period.capitalize()} of {week:%d %b %Y}: {len(nodes)} modelled users, a snowball from the most connected. "
             f"Edges: each user's {TIES} strongest ties in the sample\n(width: replies); node size: replies in "
             "the sample. Predictions averaged over seeds. "
             + (f"{RANDOM}: the true values shuffled over the users; random orderings of {len(nodes)} users "
                "give ρ within [{:.2f}, {:.2f}] in 90% of draws.".format(*chance_rho(len(nodes)))
                if RANDOM in values else ""),
             wrap=True,
             fontsize=6.5, color=INK_MUTED, va="bottom")
    fig.subplots_adjust(left=0.01, right=0.88, top=0.95, bottom=0.15, wspace=0.03, hspace=0.3)
    _save(fig, path)
    plt.close(fig)


def plot_network_true(sub: nx.Graph, true: np.ndarray, nodes: list[int], week: datetime, path: Path,
                      period: str = "week") -> None:
    """Panel a alone, larger: what a weekly reply network looks like, for the data chapter. Same
    sample, layout and colour scale as plot_network."""
    plt = _setup_matplotlib()
    from matplotlib.colors import LinearSegmentedColormap, Normalize

    cmap = LinearSegmentedColormap.from_list("tox", BLUE_RAMP)
    norm = Normalize(*np.quantile(true, [0.02, 0.98]))
    drawn = strongest_ties(sub, TIES)
    pos = nx.kamada_kawai_layout(drawn, weight=None)
    xy = np.array([pos[u] for u in nodes])
    strength = np.array([sub.degree(u, weight="weight") for u in nodes])
    weights = np.array([d["weight"] for *_, d in drawn.edges(data=True)])

    fig, ax = plt.subplots(figsize=(4.2, 3.4))
    nx.draw_networkx_edges(drawn, pos, ax=ax, width=0.3 + 1.6 * np.sqrt(weights / weights.max()),
                           edge_color=RULE, alpha=0.5)
    ax.scatter(xy[:, 0], xy[:, 1], s=14 + 110 * np.sqrt(strength / strength.max()), c=true, cmap=cmap,
               norm=norm, edgecolors=INK, linewidths=0.4, zorder=3)
    ax.set_axis_off()
    cbar = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), ax=ax, fraction=0.04, pad=0.02,
                        format="%.2f")
    cbar.set_label(f"Mean toxicity in the {period}", fontsize=7, color=INK_MUTED)
    cbar.ax.tick_params(labelsize=7, length=2, color=RULE)
    cbar.outline.set_visible(False)
    fig.subplots_adjust(left=0.01, right=0.86, top=0.99, bottom=0.01)
    _save(fig, path)
    plt.close(fig)


def write_network_plot(output_dir: Path, edges_path: Path, figures_dir: Path, y_name: str,
                       week: datetime | None = None, panels: dict[str, str] = PANELS,
                       name_suffix: str = "", period: str = "week") -> None:
    """week: the period start to draw (default: the median-sized test period). name_suffix goes
    on the file name; period names the time unit in the footnote."""
    frame, labels = seed_mean_predictions(load_results(output_dir), output_dir, "centroid")
    week = week or median_week(frame)
    frame = frame.filter(pl.col("timestamp") == week)
    if frame.is_empty():
        raise ValueError(f"{week:%Y-%m-%d} is not a test {period}")
    g = week_graph(edges_path, week, set(frame["user"].to_list()))
    sub = snowball(g, N_NODES)
    nodes = sorted(sub.nodes)
    rows = frame.filter(pl.col("user").is_in(nodes)).sort("user")
    values = {"True": rows["y"].to_numpy()} | {title: rows[label].to_numpy() for label, title in panels.items()}
    values[RANDOM] = np.random.default_rng(RANDOM_SEED).permutation(values["True"])
    plot_network(sub, values, nodes, week, Path(figures_dir) / f"network_week_{y_name}{name_suffix}", period)
    plot_network_true(sub, values["True"], nodes, week,
                      Path(figures_dir) / f"network_week_true_{y_name}{name_suffix}", period)
    print(f"{week:%Y-%m-%d}: {g.number_of_nodes()} connected modelled users, sample {len(nodes)} nodes, "
          f"{sub.number_of_edges()} edges")


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    week = datetime.strptime(sys.argv[1], "%Y-%m-%d") if len(sys.argv) > 1 else None
    write_network_plot(root / "output/experiments/weekly/fuzzy5", root / "data/pipeline/edges.parquet",
                       root / "output/figures/weekly", "fuzzy5", week)
