"""Robustness of the network construction: a shared-thread network instead of the reply network
(NETWORK=shared_thread in main.py; first tried beside the pipeline, 2026-11-12).

Main analysis: x -> y when x quotes y in the week. Here: x -- y when both posted in the same
thread in the week, whether or not either quoted the other (co-presence instead of address).
It links far more users (about 650 per week and 44k pairs, density ~0.2, against the sparse
reply graph), and a big thread makes a clique of everyone in it. Only the network changes:

- centralities (main.NETWORK_COLS, src/network_measures.compute_node_metrics) on the weekly
  shared-thread graph, weight = threads shared that week (distance 1 / weight), every tie in
  both directions, so the directed measures are symmetric;
- the graphs of the GATs (and the MLP's cache): one edge per pair (x < y by id; build_week_graph
  adds the reverse), so the direction flag only says which pseudonymised id is smaller;
- edge attributes: GAT gets log(1 + shared threads), GAT-edge the analogues of the dyadic
  EDGE_COLS that exist for an undirected co-presence tie (SHARED_EDGE_COLS). Latency and balance
  have none (no one addresses anyone); mean_log_thread_size is new: it tells a tie from a small
  conversation apart from co-presence in a mass thread.

Users, user features (the reply-based ones stay: they describe the user, not the network),
targets, rows, split, seeds, the main search's hyperparameters, conditions and contrasts are the
main analysis'. Nothing toxicity-based on the edges. The steps edge_features and network run in
data/pipeline_shared_thread/ with data/pipeline/ as base (never written to).
"""

from pathlib import Path

import networkx as nx
import polars as pl
from joblib import Parallel, delayed

import src.build_weekly_user_graphs as graphs
from src.fuzzy_membership import fuzzy_cols
from src.network_measures import compute_node_metrics, louvain_modularity, metrics_to_df

TIME, USER, PARENT_USER = "timestamp", "user", "parent_user"
KEYS = [TIME, USER, PARENT_USER]  # parent_user: the other user of the pair (user < parent_user)
NAME = "shared_thread"
SHARED_EDGE_COLS = [
    "log_nr_shared_threads",   # log(1 + threads both posted in this week)
    "log_tie_age_weeks",       # log(1 + weeks since their first shared thread)
    "log_prior_shared_2w",     # log(1 + threads shared in the 2 / 8 weeks before this one)
    "log_prior_shared_8w",
    "share_in_own_threads",    # share of this week's shared threads that one of the two started
    "mean_log_thread_size",    # mean log(users posting in the thread this week) over the shared threads
]
EDGE_CONFIGS = {
    "MLP": ["log_nr_shared_threads"],  # ignored, but shares the GAT's cached graphs
    "GAT": ["log_nr_shared_threads"],
    "GAT-edge": SHARED_EDGE_COLS,
}
N_JOBS = 12  # centralities: ~1 min per week each (betweenness and closeness on ~65k directed edges)


# ----- pairs and their attributes (step edge_features) ----------------------------------------


def thread_weeks(pipe) -> pl.LazyFrame:
    """(week, thread, user) for every user who posted in the thread that week, with the thread's
    size that week (users posting in it) and whether the user started the thread."""
    authors = pipe.scan("threads").select("thread", "thread_author")
    return (
        pipe.scan("posts")
        .select(pl.col(TIME).dt.truncate("1w"), "thread", USER)
        .unique()
        .join(authors, on="thread", how="left")
        .select(
            TIME,
            "thread",
            USER,
            pl.len().over(TIME, "thread").alias("size"),
            (pl.col(USER) == pl.col("thread_author")).fill_null(False).alias("own"),
        )
    )


def pair_weeks(tw: pl.LazyFrame) -> pl.LazyFrame:
    """One row per (week, x, y), x < y, who posted in at least one common thread that week."""
    other = tw.select(TIME, "thread", pl.col(USER).alias(PARENT_USER), pl.col("own").alias("own_other"))
    return (
        tw.join(other, on=[TIME, "thread"])
        .filter(pl.col(USER) < pl.col(PARENT_USER))
        .group_by(TIME, USER, PARENT_USER)
        .agg(
            pl.len().cast(pl.Int64).alias("n"),
            (pl.col("own") | pl.col("own_other")).sum().alias("n_own"),
            pl.col("size").log().mean().alias("mean_log_thread_size"),
        )
    )


def build_shared_edges(pipe) -> pl.DataFrame:
    """Pairs per week with SHARED_EDGE_COLS; one calendar year of weeks at a time, since the
    thread-level join has n(n-1)/2 rows per thread-week (~70M in all)."""
    tw = thread_weeks(pipe).collect()
    pairs = pl.concat(
        pair_weeks(tw.filter(pl.col(TIME).dt.year() == year).lazy()).collect()
        for year in tw[TIME].dt.year().unique().sort()
    ).sort(TIME)
    del tw
    by = [USER, PARENT_USER]
    roll = lambda weeks, name: pairs.rolling(index_column=TIME, period=f"{weeks}w", group_by=by).agg(  # noqa: E731
        pl.col("n").sum().alias(name)
    )
    tie = (
        roll(3, "n_3w")
        .join(roll(9, "n_9w"), on=KEYS)
        .join(pairs.group_by(by).agg(pl.col(TIME).min().alias("first_week")), on=by)
    )
    return (
        pairs.join(tie, on=KEYS)
        .select(
            *KEYS,
            pl.col("n").cast(pl.UInt32).alias("nr_shared_threads"),
            pl.col("n").log1p().alias("log_nr_shared_threads"),
            ((pl.col(TIME) - pl.col("first_week")).dt.total_days() / 7).log1p().alias("log_tie_age_weeks"),
            (pl.col("n_3w") - pl.col("n")).log1p().alias("log_prior_shared_2w"),
            (pl.col("n_9w") - pl.col("n")).log1p().alias("log_prior_shared_8w"),
            (pl.col("n_own") / pl.col("n")).alias("share_in_own_threads"),
            "mean_log_thread_size",
        )
        .with_columns(pl.col(SHARED_EDGE_COLS).cast(pl.Float32))
        .sort(KEYS)
    )


def write_shared_edges(pipe) -> dict:
    edges = build_shared_edges(pipe)
    edges.write_parquet(pipe.path("edge_features"))
    return {"pairs": edges.height}


# ----- centralities (step network) -------------------------------------------------------------


def week_measures(week, pairs: pl.DataFrame) -> tuple[pl.DataFrame, dict]:
    """Node centralities and graph measures of one week's shared-thread graph."""
    g = nx.DiGraph()
    for x, y, w in pairs.select(USER, PARENT_USER, "nr_shared_threads").iter_rows():
        g.add_edge(x, y, weight=w, dist=1 / w)
        g.add_edge(y, x, weight=w, dist=1 / w)
    n = g.number_of_nodes()
    graph = {
        TIME: week,
        "users": n,
        "ties": pairs.height,
        "density": 2 * pairs.height / (n * (n - 1)),
        "components": nx.number_weakly_connected_components(g),
        "modularity": louvain_modularity(g),  # x -> y and y -> x summed: the weights double, Q does not change
    }
    return metrics_to_df(week, compute_node_metrics(g)), graph


def write_shared_network(pipe) -> dict:
    pairs = pl.read_parquet(pipe.path("edge_features"), columns=[*KEYS, "nr_shared_threads"])
    weeks = Parallel(n_jobs=N_JOBS, verbose=5)(
        delayed(week_measures)(week, frame) for (week,), frame in pairs.group_by(TIME, maintain_order=True)
    )
    node_measures = pl.concat(nodes for nodes, _ in weeks).sort(TIME, USER)
    graph_measures = pl.DataFrame([graph for _, graph in weeks]).sort(TIME)
    node_measures.write_parquet(pipe.path("node_measures"))
    graph_measures.write_parquet(pipe.path("graph_measures"))
    return {"weeks": graph_measures.height, "user_weeks_in_graph": node_measures.height}


# ----- GAT graphs --------------------------------------------------------------------------


def shared_graph_datasets(df, features, root, *, edge_cols=None, edge_features_path=None, every="1w", **kwargs):
    """build_graph_datasets with the shared-thread pairs (edge_features_path) as edges instead of
    the replies in df. Nodes, targets, split and scaling are unchanged: build_edges is the only
    function swapped, for the duration of the call."""
    assert every == "1w", "the shared-thread pairs are weekly"
    edge_cols = list(edge_cols or EDGE_CONFIGS["GAT"])
    edges = pl.read_parquet(edge_features_path, columns=[*KEYS, *edge_cols])
    original = graphs.build_edges
    graphs.build_edges = lambda *_, **__: edges
    try:
        return graphs.build_graph_datasets(
            df, features, root, edge_cols=edge_cols, edge_features_path=None, every=every, **kwargs
        )
    finally:
        graphs.build_edges = original


# ----- descriptives --------------------------------------------------------------------------


def _undirected(edges: pl.DataFrame) -> pl.DataFrame:
    """Reply edges -> one row per (week, pair) in either direction."""
    a, b = pl.min_horizontal(USER, PARENT_USER), pl.max_horizontal(USER, PARENT_USER)
    return edges.select(TIME, a.alias(USER), b.alias(PARENT_USER)).unique()


def network_summary(pairs: pl.DataFrame, graph_measures: pl.DataFrame) -> dict:
    """Mean (SD) over the weeks of users, ties, density, mean degree and modularity."""
    weekly = (
        pairs.group_by(TIME)
        .agg(
            pl.concat_list(USER, PARENT_USER).explode().n_unique().alias("users"),
            pl.len().alias("ties"),
        )
        .with_columns(
            (2 * pl.col("ties") / (pl.col("users") * (pl.col("users") - 1))).alias("density"),
            (2 * pl.col("ties") / pl.col("users")).alias("mean_degree"),
        )
        .join(graph_measures.select(TIME, "modularity"), on=TIME)
    )
    return {c: (weekly[c].mean(), weekly[c].std()) for c in ["users", "ties", "density", "mean_degree", "modularity"]}


def write_descriptives(
    events, main_pipe_dir: Path, pipe, path: Path, *, network_cols: list[str], n_sets: int, min_messages: int
) -> pl.DataFrame:
    """Both networks side by side, the share of modelled user-weeks each has a tie for, and the
    Spearman correlation of each centrality between them over the modelled user-weeks (no tie = 0)."""
    reply = _undirected(pl.read_parquet(main_pipe_dir / "edges.parquet"))
    shared = pl.read_parquet(pipe.path("edge_features"), columns=KEYS)
    summaries = [
        network_summary(reply, pl.read_parquet(main_pipe_dir / "graph_measures.parquet")),
        network_summary(shared, pl.read_parquet(pipe.path("graph_measures"))),
    ]
    modelled = graphs.build_targets(events, fuzzy_cols(n_sets), min_messages).drop_nulls().select(TIME, USER)
    measures = [
        modelled.join(pl.read_parquet(p, columns=[TIME, USER, *network_cols]), on=[TIME, USER], how="left")
        for p in (main_pipe_dir / "node_measures.parquet", pipe.path("node_measures"))
    ]
    covered = [m["degree"].fill_null(0).gt(0).mean() for m in measures]
    both = measures[0].join(measures[1], on=[TIME, USER], suffix="_shared").fill_null(0)
    rho = {c: both.select(pl.corr(c, f"{c}_shared", method="spearman")).item() for c in network_cols}

    lines = descriptives_tex(summaries, covered, rho, min_messages=min_messages)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n")
    return pl.DataFrame({"centrality": list(rho), "spearman": list(rho.values())})


SUMMARY_ROWS = [("Users with a tie", "users", 0), ("Ties (user pairs)", "ties", 0), ("Density", "density", 3),
                ("Mean degree", "mean_degree", 1), ("Modularity (Louvain)", "modularity", 2)]
CENTRALITY_NAMES = {"betweenness": "Betweenness", "closeness": "Closeness", "degree": "Degree",
                    "density": "Density", "eigenvector": "Eigenvector", "k_core": "$k$-core"}


def descriptives_tex(summaries: list[dict], covered: list[float], rho: dict[str, float], *, min_messages: int) -> list[str]:
    """One float in two panels (2026-11-29; before, one tabular whose second half was a single
    centred column): (a) the two networks side by side, (b) the Spearman correlation of each
    centrality between them, one row."""

    def cell(stat: tuple[float, float], digits: int) -> str:
        return f"${stat[0]:,.{digits}f}$ (${stat[1]:,.{digits}f}$)".replace(",", "{,}")

    return [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\small",
        r"\textbf{(a) The two networks, per week}\\[2pt]",
        r"\begin{tabular}{lrr}",
        r"\toprule",
        r"Mean (SD) & Reply network & Shared-thread network \\",
        r"\midrule",
        *[f"{label} & {cell(summaries[0][key], d)} & {cell(summaries[1][key], d)} \\\\" for label, key, d in SUMMARY_ROWS],
        rf"Modelled user-weeks with a tie & ${100 * covered[0]:.1f}\%$ & ${100 * covered[1]:.1f}\%$ \\",
        r"\bottomrule",
        r"\end{tabular}",
        r"\par\bigskip",
        r"\textbf{(b) Spearman $\rho$ of each centrality between the two networks}\\[2pt]",
        r"\begin{tabular}{" + "c" * len(rho) + "}",
        r"\toprule",
        " & ".join(CENTRALITY_NAMES.get(c, c.replace("_", r"\_")) for c in rho) + r" \\",
        r"\midrule",
        " & ".join(f"${v:.2f}$" for v in rho.values()) + r" \\",
        r"\bottomrule",
        r"\end{tabular}",
        r"\caption{The reply network (main analysis: $x$ quotes $y$) against the shared-thread network ($x$ and"
        r" $y$ posted in the same thread). (a) Per week. Ties count user pairs regardless of direction; density"
        r" is ties over possible pairs among the users with a tie; mean degree counts each partner once."
        r" (b) Over the modelled user-weeks (at least"
        rf" {min_messages} scored messages); a user without a tie has centrality 0.}}",
        r"\label{tab:shared-thread-descriptives}",
        r"\end{table}",
    ]
