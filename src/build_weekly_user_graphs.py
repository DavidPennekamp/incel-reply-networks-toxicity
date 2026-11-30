"""Build per-week PyG graphs (train / val / test) from events + precomputed user-week features.

Pipeline (build_graph_datasets):
  features (user_features.build_user_week_features, UNLAGGED)
    -> node frame: + structural metrics, lag, select node_cols
  events -> edges   (week, user -> parent_user, edge_cols)    same week, never lagged
                    (+ src/edge_features.py table for the dyadic edge_cols)
  events -> targets (week, user, y_cols)                      same week, never lagged
    -> temporal split on weeks -> scalers fit on train nodes / edges -> one WeeklyGraphDataset per split

Design notes:
- Edge direction: every reply edge x -> y (x quoted y) also gets a reverse edge y -> x. Both carry
  the same dyadic attributes (how x acts toward y) plus a direction flag (0 = reply edge,
  1 = reverse), so a user hears both from the people who reply to them and from the people they
  reply to, and attention can tell the two apart. Self-replies are dropped (GATv2 adds its own
  self-loops).
- Edge attributes: edge_cols, z-scored on the train weeks' edges (missing -> 0 after scaling);
  the direction flag stays 0/1.
- Parent replied to in week w but not active in w: virtual node, zero features (zeroed after
  scaling), NaN label, masked out of the loss.
- Scaler: fit on train weeks, real nodes only. Saved as scaler.pt (edge_scaler.pt for the edge
  attributes) next to the processed graphs.
- Cache: processed graphs live in root/<config hash>/<split>. The hash covers node/edge/y cols, lag,
  split ratios AND the content of the frames, so a changed feature or setting can never silently
  reuse stale graphs. recreate=True forces a rebuild anyway.
- This module does not compute features: pass the features frame (and the edge_features table)
  in. From src/ it only imports the fuzzy-set target definitions (src/fuzzy_membership.py,
  itself standalone).
"""

from __future__ import annotations

import hashlib
import os
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, NamedTuple

import polars as pl
import torch
from torch_geometric.data import Data, InMemoryDataset

from src.fuzzy_membership import FUZZY_COL, membership_exprs, parse_fuzzy_cols

# ----- column names & defaults -------------------------------------------

TIME, USER, PARENT_USER, COMMENT = "timestamp", "user", "parent_user", "comment_id"
KEYS = [TIME, USER]

BERT_CLASSES = ["toxic", "severe_toxic", "obscene", "threat", "insult", "identity_hate"]
DERIVED_TARGETS = {"mean_max_msg", "75th_max_msg", "90th_max_msg", "log_n_toxic_msg"}
# A message counts as toxic for log_n_toxic_msg when its max over BERT_CLASSES reaches this
TOXIC_MSG_THRESHOLD = 0.5
DEFAULT_Y_COLS = [
    "abusive",
    "conspiracy",
    "incel",
    "misogyny",
    "racism",
    "mean_max_msg",
]
GRAPH_ONLY_COLS = [
    "intercept"
]  # node_cols=None/[] -> constant input, structure does the work
NO_LAG_COLS = {"intercept"}  # must stay 1; lagging would zero it on a user's first week

# log(1 + replies x -> y this week): the only edge attribute without the edge_features table
DEFAULT_EDGE_COLS = ["log_nr_replies"]

DEFAULT_METRIC_COLS = [
    "degree",
    "density",
    "closeness",
    "in_degree",
    "out_degree",
    "in_strength",
    "out_strength",
    "pagerank",
    "clustering",
    "k_core",
    "betweenness",
    "eigenvector",
]

LagMode = Literal["present", "calendar"]


class GraphFrames(NamedTuple):
    nodes: pl.DataFrame
    edges: pl.DataFrame
    targets: pl.DataFrame


class Splits(NamedTuple):
    train: list
    val: list
    test: list


# ----- z-score scaler ----------------------------------------------------


@dataclass
class NodeFeatureScaler:
    """Mean/std scaler for node features (train real-nodes only), also used for edge attributes.

    Serialisable with torch.save. eps avoids div-by-zero on constant features.
    """

    mean: torch.Tensor
    std: torch.Tensor
    eps: float = 1e-8

    def transform(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.mean) / (self.std + self.eps)

    @classmethod
    def fit(cls, xs: list[torch.Tensor], eps: float = 1e-8) -> "NodeFeatureScaler":
        """Fit from a list of [N_i, F] tensors (train weeks, real nodes only)."""
        all_x = torch.cat(xs, dim=0)
        return cls(mean=all_x.mean(0), std=all_x.std(0, unbiased=True), eps=eps)


# ----- per-week graph assembly -------------------------------------------


def find_missing_parents(nodes: pl.DataFrame, edges: pl.DataFrame) -> list:
    """Edge endpoints absent from the node frame (-> virtual nodes). In practice these are
    parents replied to this week who did not post themselves this week."""
    present = set(nodes[USER].to_list())
    endpoints = (
        pl.concat([edges[USER], edges[PARENT_USER]])
        .unique(maintain_order=True)
        .to_list()
    )
    return [u for u in endpoints if u not in present]


def build_week_graph(
    nodes: pl.DataFrame,
    edges: pl.DataFrame,
    targets: pl.DataFrame,
    *,
    node_cols: list[str],
    y_cols: list[str],
    edge_cols: list[str] = DEFAULT_EDGE_COLS,
    scaler: NodeFeatureScaler | None = None,
    edge_scaler: NodeFeatureScaler | None = None,
) -> Data:
    """One week's Data. Node order = real nodes, then virtual parents.

    node_mask is True only for real nodes WITH an observed label, so a node without a target
    row can never put NaN into the loss.
    """
    virtual_users = find_missing_parents(nodes, edges)
    real_users = nodes[USER].to_list()
    node_index = {u: i for i, u in enumerate(real_users + virtual_users)}
    n_real, n_virtual = len(real_users), len(virtual_users)

    x = torch.tensor(nodes.select(node_cols).to_numpy(), dtype=torch.float)
    x = torch.cat([x, torch.zeros(n_virtual, len(node_cols))], dim=0)
    if scaler is not None:
        x = scaler.transform(x)
    x = x.nan_to_num(0.0)  # missing features: the training mean after scaling
    x[n_real:] = 0.0  # virtual nodes stay neutral after scaling

    y_real = nodes.select(USER).join(targets, on=USER, how="left").select(y_cols)
    y = torch.cat(
        [
            torch.tensor(y_real.to_numpy(), dtype=torch.float),
            torch.full((n_virtual, len(y_cols)), float("nan")),
        ],
        dim=0,
    )
    node_mask = ~torch.isnan(y).any(dim=1)

    reply_index = torch.tensor(
        [
            [node_index[u] for u in edges[USER].to_list()],
            [node_index[p] for p in edges[PARENT_USER].to_list()],
        ],
        dtype=torch.long,
    ).reshape(2, -1)
    attr = torch.tensor(edges.select(edge_cols).to_numpy(), dtype=torch.float).reshape(-1, len(edge_cols))
    if edge_scaler is not None:
        attr = edge_scaler.transform(attr)
    attr = attr.nan_to_num(0.0)
    # reverse edges: same attributes, direction flag 1 (see module docstring)
    n_edges = reply_index.shape[1]
    edge_index = torch.cat([reply_index, reply_index.flip(0)], dim=1)
    edge_attr = torch.cat(
        [
            torch.cat([attr, attr], dim=0),
            torch.cat([torch.zeros(n_edges, 1), torch.ones(n_edges, 1)], dim=0),
        ],
        dim=1,
    )
    # keys, so predictions can be matched to (week, user) across models
    week_days = int(targets[TIME].dt.epoch("d")[0])
    return Data(
        x=x,
        edge_index=edge_index,
        edge_attr=edge_attr,
        y=y,
        node_mask=node_mask,
        user=torch.tensor(real_users + virtual_users, dtype=torch.long),
        week=torch.full((n_real + n_virtual,), week_days, dtype=torch.long),
    )


# ----- in-memory dataset -------------------------------------------------


class WeeklyGraphDataset(InMemoryDataset):
    """All weekly graphs of one split, held in RAM, backed by one processed .pt on disk.

    Build:  WeeklyGraphDataset(root, nodes, edges, targets, node_cols=..., y_cols=..., scaler=...)
    Reload: WeeklyGraphDataset(root)   # frames not needed once processed
    Normally constructed by build_graph_datasets, not by hand.
    """

    SCALER_FILE = "scaler.pt"
    EDGE_SCALER_FILE = "edge_scaler.pt"

    def __init__(
        self,
        root: Path | str,
        nodes: pl.DataFrame | None = None,
        edges: pl.DataFrame | None = None,
        targets: pl.DataFrame | None = None,
        *,
        node_cols: list[str] | tuple[str, ...] = (),
        y_cols: list[str] | tuple[str, ...] = (),
        edge_cols: list[str] | tuple[str, ...] = tuple(DEFAULT_EDGE_COLS),
        scaler: NodeFeatureScaler | None = None,
        edge_scaler: NodeFeatureScaler | None = None,
    ):
        self._frames = (nodes, edges, targets)
        self.node_cols, self.y_cols, self.edge_cols = (
            list(node_cols),
            list(y_cols),
            list(edge_cols),
        )
        self._scaler_arg, self._edge_scaler_arg = scaler, edge_scaler
        super().__init__(str(root))
        self.load(self.processed_paths[0])

    @property
    def processed_file_names(self):
        return ["data.pt"]

    @property
    def scaler(self) -> NodeFeatureScaler | None:
        path = os.path.join(self.processed_dir, self.SCALER_FILE)
        return torch.load(path, weights_only=False) if os.path.exists(path) else None

    def process(self):
        nodes, edges, targets = self._frames
        if nodes is None:
            raise FileNotFoundError(
                f"No processed graphs in {self.processed_dir} and no frames given."
            )
        for scaler, file in [
            (self._scaler_arg, self.SCALER_FILE),
            (self._edge_scaler_arg, self.EDGE_SCALER_FILE),
        ]:
            if scaler is not None:
                torch.save(scaler, os.path.join(self.processed_dir, file))

        # partition once instead of filtering the full frames for every week
        by_week = lambda f: {
            k[0]: g for k, g in f.partition_by(TIME, as_dict=True).items()
        }
        nodes_w, edges_w, targets_w = by_week(nodes), by_week(edges), by_week(targets)
        empty_nodes, empty_edges = nodes.clear(), edges.clear()

        graphs = [
            build_week_graph(
                nodes_w.get(week, empty_nodes),
                edges_w.get(week, empty_edges),
                targets_w[week],
                node_cols=self.node_cols,
                y_cols=self.y_cols,
                edge_cols=self.edge_cols,
                scaler=self._scaler_arg,
                edge_scaler=self._edge_scaler_arg,
            )
            for week in sorted(targets_w)
        ]
        self.save(graphs, self.processed_paths[0])


# ----- frames: nodes, edges, targets --------------------------------------


def _weekly(df: pl.DataFrame, by: str | list[str], every: str = "1w"):
    """Monday-anchored weeks (or calendar months for every="1mo"), identical to user_features,
    so keys always line up. "Week" in this module means one such period."""
    return df.sort(TIME).group_by_dynamic(
        TIME, every=every, start_by="monday" if every.endswith("w") else "window", group_by=by
    )


def _slice(frame: pl.DataFrame, weeks: list) -> pl.DataFrame:
    return frame.filter(pl.col(TIME).is_in(weeks))


def load_structural_metrics(
    metrics_path: Path | str, metric_cols: list[str] | None
) -> pl.DataFrame:
    metrics = pl.read_parquet(metrics_path)
    wanted = [c for c in (metric_cols or DEFAULT_METRIC_COLS) if c in metrics.columns]
    return metrics.select(*KEYS, *wanted)


def lag_features(
    frame: pl.DataFrame, cols: list[str], lag: int, mode: LagMode
) -> pl.DataFrame:
    """present:  week w gets the user's previous ACTIVE week (lag counted in active weeks).
    calendar: week w gets calendar week w-lag; null if the user was absent then."""
    if lag == 0:
        return frame
    if mode == "present":
        return frame.sort(USER, TIME).with_columns(pl.col(cols).shift(lag).over(USER))
    shifted = frame.select(*KEYS, *cols).with_columns(
        pl.col(TIME) + pl.duration(weeks=lag)
    )
    return frame.drop(cols).join(shifted, on=KEYS, how="left")


def build_node_frame(
    features: pl.DataFrame,
    node_cols: list[str],
    *,
    feature_lag: int,
    lag_mode: LagMode,
    metrics: pl.DataFrame | None = None,
    fill_missing: bool = True,
) -> pl.DataFrame:
    """One row per (week, active user): lagged node features. fill_missing (GNNs) turns nulls into
    NaN, which build_week_graph sets to 0 after scaling, i.e. to the training mean; the scaler
    ignores them (fit_scaler). Tree models get the nulls as is.
    All counts are per period; only tenure_days and the *_trend_* columns look further back.
    """
    frame = features
    if metrics is not None:
        # a user who posted but has no reply edge that week is an isolated node: centrality 0
        metric_cols = [c for c in metrics.columns if c not in KEYS]
        frame = frame.join(metrics, on=KEYS, how="left").with_columns(
            pl.col(metric_cols).fill_null(0)
        )

    missing = set(node_cols) - set(frame.columns)
    if missing:
        raise ValueError(
            f"node_cols not available: {sorted(missing)}. Available: {sorted(frame.columns)}"
        )

    lag_cols = [c for c in node_cols if c not in NO_LAG_COLS]
    frame = lag_features(
        frame.select(*KEYS, *node_cols), lag_cols, feature_lag, lag_mode
    )
    if not fill_missing:
        return frame.with_columns(pl.col(node_cols).cast(pl.Float64))
    return frame.with_columns(pl.col(node_cols).cast(pl.Float64).fill_null(float("nan")))


def build_edges(
    df: pl.DataFrame,
    edge_cols: list[str] = DEFAULT_EDGE_COLS,
    edge_features: pl.DataFrame | None = None,
    every: str = "1w",
) -> pl.DataFrame:
    """(week, user -> parent_user, edge_cols), self-replies dropped. Same week as targets, never
    lagged. log_nr_replies comes from the events, every other edge col from the edge_features
    table (src/edge_features.py), which has exactly these edges."""
    edges = (
        _weekly(
            df.drop_nulls(PARENT_USER).filter(pl.col(USER) != pl.col(PARENT_USER)),
            by=[USER, PARENT_USER],
            every=every,
        )
        .agg(pl.len().alias("nr_replies"))
        .with_columns(pl.col("nr_replies").log1p().alias("log_nr_replies"))
    )
    extra = [c for c in edge_cols if c not in edges.columns]
    if extra:
        if edge_features is None:
            raise ValueError(f"edge_cols {extra} need the edge_features table")
        edges = edges.join(
            edge_features.select(TIME, USER, PARENT_USER, *extra),
            on=[TIME, USER, PARENT_USER],
            how="left",
        )
        missing = edges.select(pl.col(extra).is_null().sum()).row(0)
        if any(missing):  # e.g. a stale table, or weeks other than Monday-anchored 1w
            raise ValueError(f"edge_features lacks some graph edges: nulls {dict(zip(extra, missing))}")
    return edges.select(TIME, USER, PARENT_USER, *edge_cols)


def build_targets(
    df: pl.DataFrame, y_cols: list[str], min_messages: int = 1, every: str = "1w", target_lead: int = 0
) -> pl.DataFrame:
    """(week, user, y_cols): weekly mean per score; derived *_max_msg targets from the per-message
    max over the Toxic-BERT classes; log_n_toxic_msg = log(1 + number of messages whose max is at
    least TOXIC_MSG_THRESHOLD), a volume rather than a rate. fuzzy<K>_<k> targets (src/fuzzy_membership.py): the weekly
    mean of the per-message memberships of that max in K fuzzy sets, so they sum to 1 per row.

    Selection: a user-week gets a target only with at least `min_messages` scored (English,
    non-empty) messages; otherwise its targets are null, so the user stays in the graph and
    feeds its neighbours but is not trained or evaluated on.

    target_lead: forecast instead of describe. The targets of week w + target_lead are keyed to
    week w, so a user-week's features and network predict the user's toxicity that many weeks
    later. A user who is not in week w's network, or has too few messages in week w + target_lead,
    gets no target, like a user with too few messages in the main analysis."""
    if target_lead and every != "1w":
        raise ValueError("target_lead counts weeks: weekly periods only")
    fuzzy = [c for c in y_cols if FUZZY_COL.match(c)]
    missing = set(y_cols) - set(df.columns) - DERIVED_TARGETS - set(fuzzy)
    if missing:
        raise ValueError(f"y_cols not in df: {sorted(missing)}")

    msg_max = pl.max_horizontal(pl.col(BERT_CLASSES))
    derived = {
        "mean_max_msg": msg_max.mean(),
        "75th_max_msg": msg_max.quantile(0.75),
        "90th_max_msg": msg_max.quantile(0.9),
        "log_n_toxic_msg": (msg_max >= TOXIC_MSG_THRESHOLD).sum().log1p(),
    }
    if fuzzy:
        derived |= {e.meta.output_name(): e.mean() for e in membership_exprs(msg_max, parse_fuzzy_cols(fuzzy))}
    direct = [c for c in y_cols if c not in derived]
    return (
        _weekly(df.unique(COMMENT), by=USER, every=every)
        .agg(
            pl.col(direct).mean(),
            *[derived[c].alias(c) for c in y_cols if c in derived],
            msg_max.count().alias("_n_scored"),
        )
        .with_columns(
            pl.when(pl.col("_n_scored") >= min_messages).then(pl.col(c)).alias(c)
            for c in y_cols
        )
        .select(*KEYS, *y_cols)
        .with_columns(pl.col(TIME) - pl.duration(weeks=target_lead))
    )


# ----- split, scale, cache -------------------------------------------------


def temporal_split(weeks: list, train_ratio: float, val_ratio: float, gap: int = 0) -> Splits:
    """gap: weeks dropped at the end of the train and validation periods. With targets led by
    `gap` weeks (build_targets), their last weeks' targets lie in the next period: training on
    them would use validation toxicity, and selecting on them test toxicity."""
    if train_ratio + val_ratio > 1:
        raise ValueError("train_ratio + val_ratio must be <= 1")
    weeks = sorted(weeks)
    a = int(len(weeks) * train_ratio)
    b = a + int(len(weeks) * val_ratio)
    return Splits(weeks[: a - gap], weeks[a : b - gap], weeks[b:])


def fit_scaler(
    frame: pl.DataFrame, cols: list[str], train_weeks: list
) -> NodeFeatureScaler:
    """On the train weeks' rows of a node or edge frame; missing values (NaN) are ignored."""
    train = _slice(frame, train_weeks).select(cols).to_numpy().astype("float32")
    t = torch.tensor(train)
    mean, std = t.nanmean(0), torch.tensor([c[~c.isnan()].std().item() for c in t.T])
    return NodeFeatureScaler(mean=mean, std=std)


def _frame_fingerprint(*frames: pl.DataFrame) -> str:
    return "|".join(f"{f.shape}:{f.hash_rows().sum()}" for f in frames)


def cache_dir(root: Path | str, frames: GraphFrames, **settings) -> Path:
    """root/<readable prefix>_<hash of settings + frame contents>."""
    tag = hashlib.md5(
        repr((sorted(settings.items()), _frame_fingerprint(*frames))).encode()
    ).hexdigest()[:10]
    return Path(root) / f"lag{settings['feature_lag']}_{settings['lag_mode']}_{tag}"


# ----- orchestrator -------------------------------------------------------


def build_graph_datasets(
    df: pl.DataFrame,
    features: pl.DataFrame,
    root: Path | str,
    *,
    node_cols: list[str] | None,
    y_cols: list[str] | None = None,
    metrics_path: Path | str | None = None,
    metric_cols: list[str] | None = None,
    edge_cols: list[str] | None = None,
    edge_features_path: Path | str | None = None,
    feature_lag: int = 1,
    lag_mode: LagMode = "present",
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    recreate: bool = False,
    min_messages: int = 1,
    every: str = "1w",
    target_lead: int = 0,
) -> tuple[
    tuple[WeeklyGraphDataset, WeeklyGraphDataset, WeeklyGraphDataset], GraphFrames
]:
    """Build (train, val, test) WeeklyGraphDatasets.

    Args:
        df:           event df (one row per comment): timestamp, user, parent_user, comment_id,
                      + raw score columns needed for y_cols.
        features:     user_features.build_user_week_features(df) output, UNLAGGED.
        root:         parent dir for processed graphs; a per-config subdir is created.
        node_cols:    node feature columns. None / [] -> graph-only (constant input).
                      Available: every feature column + structural metric columns.
        y_cols:       targets. Direct score columns and/or mean_max_msg, 75th_max_msg, 90th_max_msg.
                      Or fuzzy_cols(K) for fuzzy-set memberships (see build_targets).
        metrics_path: optional parquet of structural metrics per (timestamp, user).
        edge_cols:    edge attributes (+ the direction flag, always added). None -> log_nr_replies.
        edge_features_path: the edge_features table, needed for any edge col but log_nr_replies.
        feature_lag:  0 = same week (association), 1 = previous week (predictive).
                      Applies to node features only; edges and targets are always week w.
        lag_mode:     "present" = previous active week (old behaviour), "calendar" = w - lag.
        recreate:     delete this config's cached graphs and rebuild.
        min_messages: user-weeks with fewer scored messages get no target (see build_targets).
        target_lead:  0 = toxicity of week w; 1 = of week w + 1 (forecast; see build_targets),
                      with a one-week gap at the split boundaries (temporal_split).

    Returns:
        ((ds_train, ds_val, ds_test), GraphFrames(nodes, edges, targets))
    """
    node_cols = list(node_cols) if node_cols else GRAPH_ONLY_COLS
    y_cols = list(y_cols) if y_cols else DEFAULT_Y_COLS
    edge_cols = list(edge_cols) if edge_cols else DEFAULT_EDGE_COLS
    edge_features = (
        pl.read_parquet(edge_features_path)
        if edge_features_path is not None and set(edge_cols) - set(DEFAULT_EDGE_COLS)
        else None
    )

    metrics = (
        load_structural_metrics(metrics_path, metric_cols)
        if metrics_path is not None
        else None
    )
    frames = GraphFrames(
        nodes=build_node_frame(
            features,
            node_cols,
            feature_lag=feature_lag,
            lag_mode=lag_mode,
            metrics=metrics,
        ),
        edges=build_edges(df, edge_cols, edge_features, every),
        targets=build_targets(df, y_cols, min_messages, every, target_lead),
    )

    splits = temporal_split(
        frames.targets[TIME].unique().to_list(), train_ratio, val_ratio, gap=target_lead
    )
    scaler = fit_scaler(frames.nodes, node_cols, splits.train)
    edge_scaler = fit_scaler(frames.edges, edge_cols, splits.train)

    out = cache_dir(
        root,
        frames,
        node_cols=node_cols,
        y_cols=y_cols,
        edge_cols=edge_cols,
        feature_lag=feature_lag,
        lag_mode=lag_mode,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        min_messages=min_messages,
        target_lead=target_lead,
        graph_format=4,  # bump when Data attributes change, so old caches are not reused
    )
    if recreate and out.exists():
        shutil.rmtree(out)

    datasets = tuple(
        WeeklyGraphDataset(
            out / split,
            frames.nodes,
            _slice(frames.edges, weeks),
            _slice(frames.targets, weeks),
            node_cols=node_cols,
            y_cols=y_cols,
            edge_cols=edge_cols,
            scaler=scaler,
            edge_scaler=edge_scaler,
        )
        for split, weeks in splits._asdict().items()
    )
    return datasets, frames


def build_tabular_splits(
    df: pl.DataFrame,
    features: pl.DataFrame,
    *,
    node_cols: list[str],
    y_cols: list[str],
    metrics_path: Path | str | None = None,
    metric_cols: list[str] | None = None,
    feature_lag: int = 0,
    lag_mode: LagMode = "present",
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    min_messages: int = 1,
    every: str = "1w",
    target_lead: int = 0,
) -> Splits:
    """(X, y, keys) per split for the non-graph models (mean, HGBT); keys is a
    (timestamp, user) frame aligned with the rows of X and y.

    Same rows as the graph nodes in node_mask (active users with an observed target) and the
    same week split as build_graph_datasets, so all conditions are scored on the same test set.
    Missing features stay NaN: HGBT handles them natively, no 0-imputation.
    """
    metrics = (
        load_structural_metrics(metrics_path, metric_cols)
        if metrics_path is not None
        else None
    )
    nodes = build_node_frame(
        features,
        node_cols,
        feature_lag=feature_lag,
        lag_mode=lag_mode,
        metrics=metrics,
        fill_missing=False,
    )
    targets = build_targets(df, y_cols, min_messages, every, target_lead)
    splits = temporal_split(targets[TIME].unique().to_list(), train_ratio, val_ratio, gap=target_lead)
    rows = nodes.join(targets, on=KEYS, how="inner").drop_nulls(y_cols)

    def to_xy(weeks: list):
        split = _slice(rows, weeks)
        return (
            split.select(node_cols).to_numpy().astype("float64"),
            split.select(y_cols).to_numpy().astype("float64"),
            split.select(KEYS),
        )

    return Splits(*(to_xy(weeks) for weeks in splits))
