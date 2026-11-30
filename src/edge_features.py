"""Dyadic edge attributes of the weekly reply graph: how user x acts toward user y.

One row per (week, x -> y) reply edge, x != y, the same edge set as the graphs' edges (quotes
only, Monday-anchored weeks). The node features describe a user's general habits; these describe
the habit toward one partner, so the GAT can weigh neighbours by the tie, not only by who they are.

Columns (all float, unscaled; the graph builder z-scores them on the train weeks):
- log_nr_replies:          log(1 + x's replies to y this week).
- latency_rel:             mean log(1 + reply latency in s) of x's replies to y, minus x's mean
                           over replies to anyone. Both over the past 8 weeks INCLUDING this one:
                           72% of edges have a single reply in the week, so the week alone is
                           one noisy draw. Relative, because raw latency mostly repeats x's node
                           habit; negative = x answers y faster than usual (eager toward y).
                           It also reflects who is online at the same time.
- balance:                 (n(y->x) - n(x->y)) / (n(y->x) + n(x->y)) this week, in [-1, 1):
                           -1 = one-way toward y, 0 = even exchange.
- log_tie_age_weeks:       log(1 + weeks since the pair's first contact, either direction);
                           0 = they first met this week.
- log_prior_msgs_2w / _8w: log(1 + messages between the pair, either direction) in the 2 / 8
                           weeks BEFORE this one: tie persistence or fading.
- share_in_parent_threads: share of x's replies to y this week made in threads y started
                           (following y).

Period: weekly by default. For another period (every="1mo"), the windows count periods instead
of weeks (the 8-period latency window, prior messages in the 2 / 8 periods before); the column
names keep their weekly names.

Only past and same-week data, like the lag-0 node features. Nothing toxicity-based: a score on an
edge would carry the target (or a neighbour's target) into the message passing.
Self-replies are left out: they form no tie, and GATv2 replaces self-loops with its own.
"""

from __future__ import annotations

import polars as pl

TIME, USER, PARENT_USER = "timestamp", "user", "parent_user"
KEYS = [TIME, USER, PARENT_USER]

EDGE_COLS = [
    "log_nr_replies",
    "latency_rel",
    "balance",
    "log_tie_age_weeks",
    "log_prior_msgs_2w",
    "log_prior_msgs_8w",
    "share_in_parent_threads",
]
LATENCY_WINDOW = 8  # periods


def _periods(n: int, every: str) -> str:
    """n periods as a polars duration: (3, "1w") -> "3w", (3, "1mo") -> "3mo"."""
    return f"{n}{every.lstrip('0123456789')}"


def reply_frame(pipe, every: str = "1w") -> pl.LazyFrame:
    """One row per quote between two different users: week, x, y, log latency, in y's thread."""
    posts = pipe.scan("posts").select("post", "thread", USER, TIME)
    parents = posts.select(
        pl.col("post").alias("parent"),
        pl.col(USER).alias(PARENT_USER),
        pl.col(TIME).alias("parent_time"),
    )
    threads = pipe.scan("threads").select("thread", "thread_author")
    return (
        pipe.scan("references")
        .join(posts, on="post")
        .join(parents, on="parent")
        .join(threads, on="thread", how="left")
        .filter(pl.col(USER) != pl.col(PARENT_USER))
        .select(
            pl.col(TIME).dt.truncate(every),
            USER,
            PARENT_USER,
            (pl.col(TIME) - pl.col("parent_time"))
            .dt.total_seconds()
            .clip(lower_bound=0)
            .log1p()
            .alias("log_latency"),
            (pl.col("thread_author") == pl.col(PARENT_USER)).fill_null(False).alias("in_parent_thread"),
        )
    )


def _rolling_mean_latency(frame: pl.LazyFrame, by: list[str], name: str, every: str) -> pl.LazyFrame:
    """Mean log latency over the trailing LATENCY_WINDOW periods (this one included), per `by`."""
    return (
        frame.sort(TIME)
        .rolling(index_column=TIME, period=_periods(LATENCY_WINDOW, every), group_by=by)
        .agg((pl.col("lat_sum").sum() / pl.col("n").sum()).alias(name))
    )


def build_edge_features(replies: pl.LazyFrame, every: str = "1w") -> pl.LazyFrame:
    pair_week = replies.group_by(TIME, USER, PARENT_USER).agg(
        pl.len().cast(pl.Int64).alias("n"),  # signed: balance and prior counts subtract
        pl.col("log_latency").sum().alias("lat_sum"),
        pl.col("in_parent_thread").sum().alias("n_in_parent_thread"),
    )
    user_week = pair_week.group_by(TIME, USER).agg(pl.col("n", "lat_sum").sum())
    reverse = pair_week.select(
        TIME,
        pl.col(PARENT_USER).alias(USER),
        pl.col(USER).alias(PARENT_USER),
        pl.col("n").alias("n_reverse"),
    )

    # undirected pair-weeks for the tie history
    a, b = pl.min_horizontal(USER, PARENT_USER), pl.max_horizontal(USER, PARENT_USER)
    tie_week = (
        pair_week.group_by(TIME, a.alias("a"), b.alias("b"))
        .agg(pl.col("n").sum())
        .sort(TIME)
    )
    tie = (
        tie_week.rolling(index_column=TIME, period=_periods(3, every), group_by=["a", "b"])
        .agg(pl.col("n").sum().alias("n_3w"), pl.col("n").last().alias("n_now"))
        .join(
            tie_week.rolling(index_column=TIME, period=_periods(9, every), group_by=["a", "b"]).agg(
                pl.col("n").sum().alias("n_9w")
            ),
            on=["a", "b", TIME],
        )
        .join(tie_week.group_by("a", "b").agg(pl.col(TIME).min().alias("first_week")), on=["a", "b"])
        .select(
            "a",
            "b",
            TIME,
            ((pl.col(TIME) - pl.col("first_week")).dt.total_days() / 7).log1p().alias("log_tie_age_weeks"),
            (pl.col("n_3w") - pl.col("n_now")).log1p().alias("log_prior_msgs_2w"),
            (pl.col("n_9w") - pl.col("n_now")).log1p().alias("log_prior_msgs_8w"),
        )
    )

    return (
        pair_week.join(_rolling_mean_latency(pair_week, [USER, PARENT_USER], "pair_lat", every), on=KEYS)
        .join(_rolling_mean_latency(user_week, [USER], "user_lat", every), on=[TIME, USER])
        .join(reverse, on=KEYS, how="left")
        .with_columns(a.alias("a"), b.alias("b"), pl.col("n_reverse").fill_null(0))
        .join(tie, on=["a", "b", TIME])
        .select(
            *KEYS,
            pl.col("n").cast(pl.UInt32).alias("nr_replies"),
            pl.col("n").log1p().alias("log_nr_replies"),
            (pl.col("pair_lat") - pl.col("user_lat")).alias("latency_rel"),
            ((pl.col("n_reverse") - pl.col("n")) / (pl.col("n_reverse") + pl.col("n"))).alias("balance"),
            "log_tie_age_weeks",
            "log_prior_msgs_2w",
            "log_prior_msgs_8w",
            (pl.col("n_in_parent_thread") / pl.col("n")).alias("share_in_parent_threads"),
        )
        .with_columns(pl.col(EDGE_COLS).cast(pl.Float32))
        .sort(KEYS)
    )


def write_edge_features(pipe, every: str = "1w") -> dict:
    """Step: posts + references + threads -> edge_features (period, user -> parent_user)."""
    edges = build_edge_features(reply_frame(pipe, every), every).collect()
    edges.write_parquet(pipe.path("edge_features"))
    return {"edges": edges.height}
