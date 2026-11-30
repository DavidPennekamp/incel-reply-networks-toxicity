"""Descriptive statistics for the thesis: weekly statistics, LaTeX tables, heatmap.

Writes
    <pipeline>/weekly_stats.parquet         one row per week, every statistic below
    <tables>/data_funnel.tex                posts / edges / user-weeks kept at each stage
    <tables>/network_descriptives.tex       weekly statistics, mean (SD) per data split
    <figures>/weekly_heatmap.{pdf,png}      weeks × statistics, each row on its own scale
    <figures>/weekly_activity.{pdf,png}     messages, users, nodes, edges, modularity per week

All weekly statistics use Monday-anchored weeks, like the features and the reply graphs.

Modularity Q measures how strongly a week's reply network splits into communities: the share of
edge weight inside communities minus the share expected if the same users replied at random
(keeping their degrees). Q near 0 means one well-mixed network; Q above ~0.3 means clear
clusters of users who mostly reply to each other. Communities are found with Louvain on the
undirected graph (reply counts as weights, both directions summed, self-replies dropped), with a
fixed seed so the figure is reproducible (`network_measures.louvain_modularity`, stored in
`graph_measures`).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl

from src.build_weekly_user_graphs import temporal_split

BERT_CLASSES = ["toxic", "severe_toxic", "obscene", "threat", "insult", "identity_hate"]
TOXIC_THRESHOLD = 0.5

# column -> (label, group, LaTeX number format). Order = heatmap row order.
WEEKLY_STATS = {
    "messages": ("Messages", "Activity", "int"),
    "active_users": ("Active users", "Activity", "int"),
    "new_users": ("New users", "Activity", "int"),
    "active_threads": ("Active threads", "Activity", "int"),
    "new_threads": ("New threads", "Activity", "int"),
    "nodes": ("Nodes", "Reply network", "int"),
    "edges": ("Edges", "Reply network", "int"),
    "mean_degree": ("Mean degree", "Reply network", "2"),
    "density": ("Density", "Reply network", "4"),
    "reciprocity": ("Reciprocity", "Reply network", "3"),
    "weak_components": ("Weakly connected components", "Reply network", "1"),
    "harmonic_diameter": ("Harmonic diameter", "Reply network", "2"),
    "modularity": ("Modularity (Louvain)", "Reply network", "3"),
    "share_isolated": ("Share of posters without edges", "Reply network", "3"),
    "share_quoting": ("Share of messages quoting", "Content", "3"),
    "mean_words": ("Words per message", "Content", "1"),
    "share_non_english": ("Share non-English", "Content", "4"),
    "mean_toxicity": ("Mean toxicity", "Toxicity", "3"),
    "share_toxic": (f"Share toxic ($>$ {TOXIC_THRESHOLD})", "Toxicity", "3"),
    "modelled_user_weeks": ("Modelled users", "Toxicity", "int"),
}


# ---------------------------------------------------------------------------
# Weekly statistics
# ---------------------------------------------------------------------------


def weekly_stats(pipe, *, every: str = "1w", min_messages: int = 1) -> pl.DataFrame:
    """One row per week. Reads only id/time columns, per-post scores and counts; no text."""
    week = pl.col("timestamp").dt.truncate(every)

    posts = pipe.scan("posts").with_columns(week.alias("timestamp"))
    messages = (
        posts.join(pipe.scan("toxicity"), on="post", how="left")
        .join(pipe.scan("language").select("post", "lang", "is_english"), on="post", how="left")
        .join(pipe.scan("text_stats").select("post", "nr_words"), on="post", how="left")
        .join(
            pipe.scan("references").select("post").unique().with_columns(pl.lit(True).alias("quotes")),
            on="post",
            how="left",
        )
        .with_columns(pl.max_horizontal(BERT_CLASSES).alias("msg_toxicity"))
    )
    activity = messages.group_by("timestamp").agg(
        pl.len().alias("messages"),
        pl.col("user").n_unique().alias("active_users"),
        pl.col("thread").n_unique().alias("active_threads"),
        pl.col("is_thread_start").sum().alias("new_threads"),
        pl.col("quotes").fill_null(False).mean().alias("share_quoting"),
        pl.col("nr_words").mean().alias("mean_words"),
        (pl.col("lang").is_not_null() & ~pl.col("is_english")).mean().alias("share_non_english"),
        pl.col("msg_toxicity").mean().alias("mean_toxicity"),
        (pl.col("msg_toxicity") > TOXIC_THRESHOLD).mean().alias("share_toxic"),
    )
    new_users = (
        posts.group_by("user")
        .agg(pl.col("timestamp").min())
        .group_by("timestamp")
        .agg(pl.len().alias("new_users"))
    )
    modelled = (
        messages.group_by("timestamp", "user")
        .agg(pl.col("msg_toxicity").count().alias("n"))
        .filter(pl.col("n") >= min_messages)
        .group_by("timestamp")
        .agg(pl.len().alias("modelled_user_weeks"))
    )

    graph = pipe.scan("graph_measures").select(
        "timestamp",
        pl.col("number of nodes").alias("nodes"),
        pl.col("number of edges").alias("edges"),
        pl.col("harmonic diameter").alias("harmonic_diameter"),
        pl.col("nr weakly connected components").alias("weak_components"),
        "modularity",
    )
    edges = pipe.scan("edges").filter(pl.col("user") != pl.col("parent_user"))
    reciprocity = (
        edges.join(
            edges.select(
                "timestamp",
                pl.col("parent_user").alias("user"),
                pl.col("user").alias("parent_user"),
                pl.lit(True).alias("reciprocated"),
            ),
            on=["timestamp", "user", "parent_user"],
            how="left",
        )
        .group_by("timestamp")
        .agg(pl.col("reciprocated").fill_null(False).mean().alias("reciprocity"))
    )
    graph_users = pl.concat(
        [
            pipe.scan("edges").select("timestamp", "user"),
            pipe.scan("edges").select("timestamp", pl.col("parent_user").alias("user")),
        ]
    ).unique()
    isolated = (
        posts.select("timestamp", "user")
        .unique()
        .join(graph_users.with_columns(pl.lit(True).alias("in_graph")), on=["timestamp", "user"], how="left")
        .group_by("timestamp")
        .agg(pl.col("in_graph").is_null().mean().alias("share_isolated"))
    )

    stats = activity
    for piece in [new_users, modelled, graph, reciprocity, isolated]:
        stats = stats.join(piece, on="timestamp", how="left")
    return (
        stats.with_columns(
            (2 * pl.col("edges") / pl.col("nodes")).alias("mean_degree"),
            (pl.col("edges") / (pl.col("nodes") * (pl.col("nodes") - 1))).alias("density"),
            pl.col("new_users", "modelled_user_weeks").fill_null(0),
        )
        .select("timestamp", *WEEKLY_STATS)
        .sort("timestamp")
        .collect()
    )


def add_split(stats: pl.DataFrame, train_ratio: float, val_ratio: float) -> pl.DataFrame:
    """Same temporal split as the experiments (build_weekly_user_graphs.temporal_split)."""
    splits = temporal_split(stats["timestamp"].to_list(), train_ratio, val_ratio)
    labels = {w: name for name, weeks in splits._asdict().items() for w in weeks}
    return stats.with_columns(
        pl.col("timestamp").replace_strict(labels, return_dtype=pl.String).alias("split")
    )


# ---------------------------------------------------------------------------
# LaTeX
# ---------------------------------------------------------------------------


def _fmt(x, kind: str) -> str:
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "--"
    if kind == "int":
        return f"{x:,.0f}".replace(",", "{,}")
    return f"{x:,.{int(kind)}f}".replace(",", "{,}")


def write_funnel_table(pipe, path: Path, *, n_user_weeks: int, n_modelled: int, min_messages: int) -> None:
    ingest = pipe.manifest("ingest")["stats"]
    language = pipe.manifest("language")["stats"]
    bert = pipe.manifest("bert")["stats"]
    rows = [
        ("Messages in the scraped data", ingest["csv_post_rows"]),
        ("\\quad unique messages", ingest["unique_posts"]),
        ("\\quad by guest or deleted accounts (removed)", ingest["guest_posts_dropped"]),
        ("Messages analysed", ingest["posts"]),
        ("\\quad empty without images, links and quotes (not scored)", language["empty_after_placeholders"]),
        ("\\quad non-English (not scored)", language["non_english"]),
        ("\\quad with a toxicity score", bert["posts_scored"]),
        ("Users", ingest["users"]),
        ("Threads", ingest["threads"]),
        ("Quotes in the scraped data", ingest["csv_references"]),
        ("\\quad reply edges (both messages retained, same thread)", ingest["references"]),
        ("Active user-weeks", n_user_weeks),
        (f"\\quad with $\\geq {min_messages}$ scored messages (modelled)", n_modelled),
    ]
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\small",
        r"\begin{tabular}{lr}",
        r"\toprule",
        r" & $N$ \\",
        r"\midrule",
        *[f"{label} & {_fmt(n, 'int')} \\\\" for label, n in rows],
        r"\bottomrule",
        r"\end{tabular}",
        r"\caption{Data selection, from the scraped forum to the modelled user-weeks.}",
        r"\label{tab:data-funnel}",
        r"\end{table}",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n")


def write_network_table(stats: pl.DataFrame, path: Path) -> None:
    """Weekly statistics, mean (SD) over the weeks of each split and overall."""
    columns = [("All", None), ("Train", "train"), ("Validation", "val"), ("Test", "test")]
    frames = {name: stats if split is None else stats.filter(pl.col("split") == split) for name, split in columns}
    header = " & ".join(f"{name} ({_fmt(f.height, 'int')} wk.)" for name, f in frames.items())

    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\small",
        r"\begin{tabular}{l" + "r" * len(columns) + "}",
        r"\toprule",
        f"Weekly statistic & {header} \\\\",
    ]
    group = None
    for col, (label, col_group, kind) in WEEKLY_STATS.items():
        if col_group != group:
            lines += [r"\midrule", rf"\multicolumn{{{len(columns) + 1}}}{{l}}{{\textit{{{col_group}}}}} \\"]
            group = col_group
        cells = [
            f"{_fmt(f[col].mean(), kind)} ({_fmt(f[col].std(), kind)})" for f in frames.values()
        ]
        lines.append(f"\\quad {label} & " + " & ".join(cells) + " \\\\")
    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\caption{Weekly forum and reply-network statistics: mean (SD) over the weeks in each"
        r" data split. Mean degree counts in- and out-edges; toxicity is the maximum Toxic-BERT"
        r" score of a message, averaged over the scored messages of the week.}",
        r"\label{tab:network-descriptives}",
        r"\end{table}",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n")


# ---------------------------------------------------------------------------
# Heatmap
# ---------------------------------------------------------------------------

# Sequential blue ramp, light -> dark (reference palette, steps 100-700)
BLUE_RAMP = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
LINE_COLOR = "#2a78d6"
INK, INK_MUTED, RULE = "#2b2b28", "#4a4a46", "#8a8a85"

# statistics shown as absolute numbers in the line chart, top to bottom
LINE_STATS = ["messages", "active_users", "nodes", "edges", "modularity"]


def _plain(x: float, kind: str) -> str:
    """Number for a figure label (no LaTeX)."""
    if np.isnan(x):
        return "–"
    return f"{x:,.0f}" if kind == "int" else f"{x:,.{int(kind)}f}"


def _setup_matplotlib():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {"font.size": 8, "axes.edgecolor": RULE, "axes.linewidth": 0.6, "text.color": INK,
         "xtick.color": INK_MUTED, "ytick.color": INK_MUTED}
    )
    return plt


def _split_starts(stats: pl.DataFrame, x: np.ndarray) -> dict:
    """{split: x of its first week}, same split as the experiments."""
    if "split" not in stats.columns:
        return {}
    split = stats["split"].to_list()
    return {s: x[split.index(s)] for s in ("train", "val", "test") if s in split}


def _draw_splits(ax, starts: dict, x_end: float, label_y: float | None, transform=None) -> None:
    """Vertical rules at the validation and test starts; split names above the plot."""
    for name in ("val", "test"):
        if name in starts:
            ax.axvline(starts[name], color=INK, linewidth=0.8)
    if label_y is None:
        return
    names = {"train": "train", "val": "validation", "test": "test"}
    bounds = list(starts.values()) + [x_end]
    for (name, start), end in zip(starts.items(), bounds[1:]):
        ax.text((start + end) / 2, label_y, names[name], ha="center", va="bottom",
                fontsize=7, color=INK_MUTED, transform=transform or ax.transData)


def _save(fig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    for suffix in (".pdf", ".png"):
        fig.savefig(path.with_suffix(suffix), dpi=200,  # no date in the PDF: reruns give identical files
                    metadata={"CreationDate": None} if suffix == ".pdf" else None)


def plot_weekly_heatmap(stats: pl.DataFrame, path: Path) -> None:
    """Weeks (x) × statistics (y). Every row is min-max scaled between its own 2nd and 98th
    percentile, so the colour shows when a statistic is high or low relative to itself; the
    values at the light and dark end are printed to the right of each row."""
    plt = _setup_matplotlib()
    import matplotlib.dates as mdates
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.transforms import blended_transform_factory

    cols = list(WEEKLY_STATS)
    values = stats.select(cols).to_numpy().astype(float).T  # rows = statistics
    lo = np.nanpercentile(values, 2, axis=1)
    hi = np.nanpercentile(values, 98, axis=1)
    scaled = np.clip((values - lo[:, None]) / np.where(hi > lo, hi - lo, 1)[:, None], 0, 1)

    x = mdates.date2num(stats["timestamp"].to_list())
    edges_x = np.append(x, x[-1] + 7.0)

    # blank separator row between groups
    rows, labels, ranges = [], [], []
    previous = None
    for i, col in enumerate(cols):
        label, group, kind = WEEKLY_STATS[col]
        if previous is not None and group != previous:
            rows.append(np.full(len(x), np.nan))
            labels.append("")
            ranges.append("")
        rows.append(scaled[i])
        labels.append(label)
        ranges.append(f"{_plain(lo[i], kind)} – {_plain(hi[i], kind)}")
        previous = group
    grid = np.vstack(rows)

    cmap = LinearSegmentedColormap.from_list("blue", BLUE_RAMP)
    cmap.set_bad("white")
    fig = plt.figure(figsize=(6.3, 0.19 * len(rows) + 1.0))
    ax = fig.add_axes([0.30, 0.07, 0.48, 0.86])
    ax.pcolormesh(edges_x, np.arange(len(rows) + 1), np.ma.masked_invalid(grid), cmap=cmap, vmin=0, vmax=1)
    ax.set_ylim(len(rows), 0)
    ax.set_yticks(np.arange(len(rows)) + 0.5, labels)
    ax.tick_params(axis="y", length=0, labelcolor=INK)
    ax.xaxis.set_major_locator(mdates.YearLocator(2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.tick_params(axis="x", length=3, color=RULE)
    for spine in ax.spines.values():
        spine.set_visible(False)
    _draw_splits(ax, _split_starts(stats, x), edges_x[-1], label_y=-0.4)

    # value at the light end – value at the dark end, per row
    right = blended_transform_factory(ax.transAxes, ax.transData)
    for i, text in enumerate(ranges):
        ax.text(1.02, i + 0.5, text, transform=right, ha="left", va="center", fontsize=7, color=INK_MUTED)
    ax.text(1.02, -0.4, "light – dark", transform=right, ha="left", va="bottom", fontsize=7, color=INK)

    # small ramp key under the range column
    key = fig.add_axes([0.80, 0.025, 0.12, 0.012])
    key.imshow(np.linspace(0, 1, 256)[None, :], aspect="auto", cmap=cmap)
    key.set_axis_off()

    _save(fig, path)
    plt.close(fig)


def plot_activity_lines(stats: pl.DataFrame, path: Path, cols: list[str] = LINE_STATS) -> None:
    """One panel per statistic, absolute weekly values on its own y-axis starting at 0, shared
    time axis (small multiples instead of one chart with several y-scales)."""
    plt = _setup_matplotlib()
    import matplotlib.dates as mdates
    from matplotlib.ticker import FuncFormatter, MaxNLocator

    x = mdates.date2num(stats["timestamp"].to_list())
    starts = _split_starts(stats, x)
    fig, axes = plt.subplots(len(cols), 1, figsize=(6.3, 1.25 * len(cols) + 0.4), sharex=True)
    for k, (ax, col) in enumerate(zip(np.atleast_1d(axes), cols)):
        label, _, kind = WEEKLY_STATS[col]
        y = stats[col].to_numpy().astype(float)
        ax.plot(x, y, color=LINE_COLOR, linewidth=1.0)
        ax.set_ylim(0, np.nanmax(y) * 1.08)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=3))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _, kind=kind: _plain(v, kind)))
        ax.grid(axis="y", color="#e4e3df", linewidth=0.6)
        ax.set_axisbelow(True)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.tick_params(axis="y", length=0)
        ax.set_title(f"{label} per week", loc="left", fontsize=8, color=INK, pad=3)
        _draw_splits(ax, starts, x[-1] + 7.0, label_y=1.12 if k == 0 else None,
                     transform=ax.get_xaxis_transform() if k == 0 else None)
    last = np.atleast_1d(axes)[-1]
    last.xaxis.set_major_locator(mdates.YearLocator())
    last.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    last.set_xlim(x[0], x[-1] + 7.0)
    fig.tight_layout(h_pad=0.8)
    _save(fig, path)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Step
# ---------------------------------------------------------------------------


def write_descriptives(
    pipe,
    *,
    tables_dir: Path,
    figures_dir: Path,
    every: str = "1w",
    min_messages: int = 1,
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
) -> dict:
    stats = add_split(weekly_stats(pipe, every=every, min_messages=min_messages), train_ratio, val_ratio)
    stats.write_parquet(pipe.path("weekly_stats"))

    n_user_weeks = pipe.scan("user_week_features").select(pl.len()).collect().item()
    write_funnel_table(
        pipe,
        Path(tables_dir) / "data_funnel.tex",
        n_user_weeks=n_user_weeks,
        n_modelled=int(stats["modelled_user_weeks"].sum()),
        min_messages=min_messages,
    )
    write_network_table(stats, Path(tables_dir) / "network_descriptives.tex")
    plot_weekly_heatmap(stats, Path(figures_dir) / "weekly_heatmap")
    plot_activity_lines(stats, Path(figures_dir) / "weekly_activity")
    return {"weeks": stats.height, "modelled_user_weeks": int(stats["modelled_user_weeks"].sum())}
