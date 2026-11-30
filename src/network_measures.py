# Networkx
import math

import networkx as nx
import polars as pl
import tqdm

WEIGHT = "weight"


def build_week_graph(week_edges: pl.DataFrame) -> nx.DiGraph:
    """One week's edges -> directed weighted graph. Pure: in df, out graph."""
    g = nx.DiGraph()
    # edges already aggregated: one row per (user, parent_user) with count
    for row in week_edges.iter_rows(named=True):
        g.add_edge(
            row["user"], row["parent_user"], weight=row[WEIGHT], dist=1 / row[WEIGHT]
        )
    g.timestamp = row["timestamp"]
    return g


def iter_week_graphs(df_edges: pl.DataFrame):
    """Yield (week, DiGraph) per week. Lazy. No state held."""
    for (week,), week_edges in df_edges.group_by("timestamp", maintain_order=True):
        yield week, build_week_graph(week_edges)


def _add_distance(g: nx.DiGraph) -> nx.DiGraph:
    """Weight is msg-count (similarity). Betweenness needs distance. Invert."""
    h = g.copy()
    dist = {(u, v): 1.0 / d["weight"] for u, v, d in h.edges(data=True)}
    nx.set_edge_attributes(h, dist, "dist")
    return h


def density_centrality(und: nx.Graph, radius: int = 3) -> dict:
    """Density centrality (Ibnoulouafi & El Haziti, 2018, eq. 12): area density formula with the
    node's OWN degree as mass and the hop distance as radius,
        DC(i) = sum_{j : 0 < d_ij <= radius} k_i / (pi * d_ij^2),
    i.e. k_i / pi times the users within `radius` steps, weighted by 1 / d^2.
    Unweighted hop distance on the undirected graph; the paper truncates at radius 3."""
    return {
        i: und.degree(i) / math.pi * sum(
            1 / d**2
            for d in nx.single_source_shortest_path_length(und, i, cutoff=radius).values()
            if d > 0
        )
        for i in und.nodes()
    }


def compute_node_metrics(g: nx.DiGraph, density_radius: int = 3) -> dict:
    """Graph -> per-node metric dict. Pure. No I/O, no mutation of g."""
    und = g.to_undirected()  # clustering/k-core need undirected
    pr = nx.pagerank(g, weight=WEIGHT)  # directed: who gets replied-to
    clust = nx.clustering(und)  # local tightness

    und_no_self = und.copy()
    und_no_self.remove_edges_from(nx.selfloop_edges(und_no_self))
    core = nx.core_number(und_no_self)  # depth in dense core
    density = density_centrality(und_no_self, radius=density_radius)
    # g_dist = _add_distance(g)
    btw = nx.betweenness_centrality(g, weight="dist", normalized=True)
    # directed: incoming distance, i.e. how easily a user is reached by repliers
    close = nx.closeness_centrality(g, distance="dist", wf_improved=True)
    try:
        eig = nx.eigenvector_centrality(g, max_iter=1000)
    except nx.PowerIterationFailedConvergence:
        eig = dict.fromkeys(g.nodes(), float("nan"))

    return {
        n: {
            "degree": und_no_self.degree(n),
            "in_degree": g.in_degree(n),
            "out_degree": g.out_degree(n),
            "pagerank": pr[n],
            "clustering": clust[n],
            "k_core": core[n],
            "density": density[n],
            "closeness": close[n],
            "betweenness": btw[n],
            "eigenvector": eig[n],
        }
        for n in g.nodes()
    }


def louvain_modularity(g: nx.DiGraph, seed: int = 0) -> float:
    """Modularity Q of the Louvain partition of the undirected graph: reply counts as weights,
    x -> y and y -> x summed, self-replies dropped. Q is the share of edge weight inside
    communities minus the share expected at random with the same degrees (0 = well mixed,
    above ~0.3 = clear clusters). Louvain depends on node order, so edges are added sorted and
    the seed is fixed, which makes the value reproducible."""
    weights: dict[tuple, int] = {}
    for u, v, w in g.edges(data=WEIGHT):
        if u != v:
            key = (min(u, v), max(u, v))
            weights[key] = weights.get(key, 0) + w
    und = nx.Graph()
    und.add_weighted_edges_from((a, b, w) for (a, b), w in sorted(weights.items()))
    if und.number_of_edges() == 0:
        return float("nan")
    communities = nx.community.louvain_communities(und, weight=WEIGHT, seed=seed)
    return nx.community.modularity(und, communities, weight=WEIGHT)


def calculate_graph_metrics(g: nx.DiGraph) -> dict:
    """Graph -> dictionary of measures"""
    metrics = {
        "timestamp": g.timestamp,
        "number of nodes": g.number_of_nodes(),
        "number of edges": g.number_of_edges(),
        "harmonic diameter": nx.harmonic_diameter(g),
        "triad census": nx.triadic_census(g),
        "nr weakly connected components": nx.number_weakly_connected_components(g),
        "nr strongly connected components": nx.number_strongly_connected_components(g),
        "modularity": louvain_modularity(g),
    }
    return metrics


def metrics_to_df(week, node_metrics: dict) -> pl.DataFrame:
    """Metric dict -> tidy df rows. Separate from compute: I/O shape isolated."""
    rows = [{"timestamp": week, "user": n, **m} for n, m in node_metrics.items()]
    return pl.DataFrame(rows).with_columns(
        pl.col("pagerank").cast(pl.Float64),
        pl.col("clustering").cast(pl.Float64),
        pl.col("k_core").cast(pl.Int64),
        pl.col("betweenness").cast(pl.Float64),
        pl.col("density").cast(pl.Float64),
        pl.col("closeness").cast(pl.Float64),
        pl.col("eigenvector").cast(pl.Float64),
    )


def build_all_metrics(
    df_edges: pl.DataFrame,
) -> tuple[pl.DataFrame, list[dict[str, ...]]]:
    """Get node metrics and graph metrics"""
    node_frames = []
    graph_measures = []
    for week, g in tqdm.tqdm(
        iter_week_graphs(df_edges),
        total=df_edges["timestamp"].n_unique(),
        desc="Graph metrics",
    ):
        node_frames.append(metrics_to_df(week, compute_node_metrics(g)))
        graph_measures.append(calculate_graph_metrics(g))

    node_measures = pl.concat(node_frames)

    return node_measures, pl.DataFrame(graph_measures)


def write_network_measures(pipe, every: str = "1w") -> dict:
    """Step: posts + references -> edges, node_measures, graph_measures (weekly reply graphs).
    Self-replies are dropped: they are no interaction between two users (as in the GAT graphs and
    the edge features), and a self-loop would feed a user's eigenvector centrality back to itself."""
    from src.pipeline_tables import reply_events
    from src.utils import get_edge_dataframe

    events = reply_events(pipe).filter(pl.col("user") != pl.col("parent_user")).sort("timestamp").collect()
    df_edges = get_edge_dataframe(events, time_period=every)
    del events
    df_edges.write_parquet(pipe.path("edges"))
    node_measures, graph_measures = build_all_metrics(df_edges)
    node_measures.write_parquet(pipe.path("node_measures"))
    graph_measures.write_parquet(pipe.path("graph_measures"))
    return {"weeks": graph_measures.height, "user_weeks_in_graph": node_measures.height}


if __name__ == "__main__":
    import time

    df = pl.read_parquet("data/pipeline_checkpoints/bert_toxicity_scores.parquet").sort(
        "timestamp"
    )

    df_edges = (
        df.drop_nulls("parent_user")
        .group_by_dynamic("timestamp", every="1w", group_by=["user", "parent_user"])
        .agg(pl.col("comment_id").count())
    )
    t1 = time.time()
    df_node_metrics, df_graph_metrics = build_all_metrics(df_edges)
    t2 = time.time()
    df_node_metrics.write_parquet("experiments/node_measures.parquet")
    df_graph_metrics.write_parquet("experiments/graph_measures.parquet")
    print(df_node_metrics)

    print(f"Finished in {t2 - t1:.2f}s")
