"""
Feature extraction for incel reply-network thesis.
Grain: one row per (author_id, period_start). Period set by `every` in prepare_dataframe
(e.g. "1w", "1mo" — anything polars group_by_dynamic accepts).

Definitions locked with David:
- "post" = thread-starting message only. "comment" = every message, including posts.
- Weeks/periods = fixed calendar buckets (Monday start for weekly), not per-user rolling.

Entry point:
    df = prepare_dataframe(df_posts, df_references, df_threads, every="1w")
    df_monthly = prepare_dataframe(df_posts, df_references, df_threads, every="1mo")
"""

import numpy as np
import polars as pl


def _start_by(every: str) -> str:
    """'monday' only makes sense for week-aligned buckets; anything else uses natural window start."""
    return "monday" if "w" in every else "window"


def _dyn(
    lf: pl.LazyFrame,
    every: str,
    period: str | None,
    by: str = "author_id",
    index: str = "datetime",
    trailing: bool = False,
):
    """trailing=False: window [t, t+period), labelled t (period == every -> plain buckets).
    trailing=True:  window [t-period, t), labelled t -> strictly PRIOR data, no leakage.
    Keep trailing periods in weeks: month offsets drift off Monday labels and break joins."""
    period = period or every
    kwargs = dict(offset=f"-{period}", label="right") if trailing else {}
    return lf.sort(index).group_by_dynamic(
        index, every=every, period=period, start_by=_start_by(every), group_by=by, **kwargs
    )


# ---------------------------------------------------------------------------
# Control
# ---------------------------------------------------------------------------

def extract_control_features(lf: pl.LazyFrame) -> pl.LazyFrame:
    return lf.with_columns(pl.lit(1).alias("intercept"))


# ---------------------------------------------------------------------------
# Text (per-post — run before any aggregation)
# ---------------------------------------------------------------------------

_PLACEHOLDER_RE = r"<(?:URL|IMG|REF|USER(?::[0-9a-f]*)?|EMO:[^>]*?:)>"


def extract_textual_information(lf: pl.LazyFrame) -> pl.LazyFrame:
    """Expects the RAW scraped text (with <IMG>/<URL>/<EMO:..:> placeholders and punctuation),
    not the preprocessed text. Words and sentences are counted with the placeholders removed.

    Sentence count is a regex proxy (runs of .!?), not real tokenization — loses accuracy on
    abbreviations/decimals/quotes, but for a word-per-sentence 'impulsive vs thought-out' signal
    that's fine, and it drops the sent_tokenize python_udf (row-by-row, ~7x recompute cost)."""
    return (
        lf.with_columns(
            # plain-text URLs the scraper did not turn into <URL> (not inside an <a> tag)
            pl.col("text").str.replace_all(
                r"(?:https?://|www\.)[^\s<>]+",
                "<URL>",
            ),
        )
        .with_columns(
            pl.col("text")
            .str.replace_all(_PLACEHOLDER_RE, " ")
            .str.strip_chars()
            .alias("_plain_text"),
            pl.col("text").str.count_matches("<IMG>", literal=True).alias("nr_images"),
            pl.col("text").str.count_matches("<URL>", literal=True).alias("nr_urls"),
            pl.col("text").str.count_matches("<EMO:", literal=True).alias("nr_emoticons"),
        )
        .with_columns(
            pl.col("_plain_text").str.count_matches(r"\S+").alias("nr_words"),
            pl.col("_plain_text").str.len_chars().alias("nr_characters"),
            # runs of terminal punctuation, floored at 1 so text with none still counts as a sentence
            pl.max_horizontal(pl.col("_plain_text").str.count_matches(r"[.!?]+"), pl.lit(1)).alias("nr_sentences"),
        )
        .with_columns(
            (pl.col("nr_words") / pl.col("nr_sentences")).alias("nr_words_per_sentence")
        )
        .drop("_plain_text")
    )


def aggregate_text(post_level: pl.LazyFrame, every: str, period: str | None = None) -> pl.LazyFrame:
    return _dyn(post_level, every, period).agg(
        pl.col("nr_words").mean().alias("mean_words_per_post"),
        pl.col("nr_words").median().alias("median_words_per_post"),
        pl.col("nr_words").var().alias("var_words_per_post"),
        pl.col("nr_words_per_sentence").mean().alias("mean_sentence_length"),
        pl.col("nr_words_per_sentence").median().alias("median_sentence_length"),
        pl.col("nr_images").sum().alias("nr_images"),
        pl.col("nr_urls").sum().alias("nr_urls"),
        pl.col("nr_emoticons").sum().alias("nr_emoticons"),
    )


# ---------------------------------------------------------------------------
# Base frames
# ---------------------------------------------------------------------------

def add_is_post_flag(lf: pl.LazyFrame) -> pl.LazyFrame:
    """Post = thread-starting message. Uses `is_thread_start` (earliest post of the thread over
    the FULL scrape, see utils.load_scraped_data) when present: post_ids are hashes, so the
    smallest post_id is a random post, and the filtered frame may not contain the OP at all."""
    if "is_thread_start" in lf.collect_schema().names():
        return lf.with_columns(pl.col("is_thread_start").alias("is_post"))
    return lf.with_columns(
        (pl.col("datetime") == pl.col("datetime").min().over("thread_id")).alias("is_post")
    )


def add_has_reference_flag(post_level: pl.LazyFrame, df_references: pl.LazyFrame) -> pl.LazyFrame:
    referenced_ids = df_references.select("post_id").unique().with_columns(pl.lit(True).alias("has_reference"))
    return post_level.join(referenced_ids, on="post_id", how="left").with_columns(
        pl.col("has_reference").fill_null(False)
    )


def build_post_level(df_posts: pl.LazyFrame, df_threads: pl.LazyFrame, df_references: pl.LazyFrame) -> pl.LazyFrame:
    """One row per post_id. Use for anything counted per message — never the reply-level frame,
    which duplicates rows for posts quoting >1 other post. df_posts already carries the per-post
    text counts (text_stats table), never the text itself."""
    return (
        df_posts.join(df_threads.select("thread_id", "category", "subcategory"), on="thread_id", how="left")
        .pipe(add_is_post_flag)
        .pipe(add_has_reference_flag, df_references)
        .with_columns(pl.col("datetime").dt.hour().alias("hour"))
    )


def build_reply_level(df_posts: pl.LazyFrame, df_references: pl.LazyFrame) -> pl.LazyFrame:
    """One row per reply edge between two different users. Use for latency/reciprocity/interaction
    features only. Self-replies (quoting oneself) are no interaction and are dropped, as in the
    reply network: they would count as reciprocated, as replies received and in the reply times."""
    return (
        df_posts.select("thread_id", "post_id", "author_id", "datetime")
        .join(df_references, on="post_id", how="inner")  # inner: only actual replies
        .join(
            df_posts.select(
                pl.col("post_id").alias("referenced_post_id"),
                pl.col("datetime").alias("referenced_datetime"),
                pl.col("author_id").alias("referenced_author_id"),
            ),
            on="referenced_post_id",
            how="left",
        )
        .filter(pl.col("author_id") != pl.col("referenced_author_id"))
        .with_columns(
            (pl.col("datetime") - pl.col("referenced_datetime")).dt.total_seconds().alias("reply_latency_s")
        )
    )


def build_join_dates(df_posts: pl.LazyFrame, df_threads: pl.LazyFrame) -> pl.LazyFrame:
    """First-seen datetime per author, across both posts and thread creations."""
    posts_first = df_posts.group_by("author_id").agg(pl.col("datetime").min().alias("first_seen"))
    threads_first = df_threads.group_by("author_id").agg(pl.col("datetime").min().alias("first_seen"))
    return pl.concat([posts_first, threads_first]).group_by("author_id").agg(pl.col("first_seen").min())


def build_incoming_reply_stats(reply_level: pl.LazyFrame, every: str) -> pl.LazyFrame:
    """Per original post: how many replies it got, and time to first reply, counting only replies
    posted in the same period as the post (no information from after the period). Join onto
    post_level on post_id — nulls mean the post got no reply that period (don't fill
    time_to_first_reply with 0)."""
    return (
        reply_level.filter(pl.col("datetime").dt.truncate(every) == pl.col("referenced_datetime").dt.truncate(every))
        .group_by("referenced_post_id")
        .agg(
            pl.len().alias("nr_replies_received"),
            pl.col("reply_latency_s").min().alias("time_to_first_reply_s"),
        )
        .rename({"referenced_post_id": "post_id"})
    )


def build_interaction_edges(reply_level: pl.LazyFrame) -> pl.LazyFrame:
    """author_id -> referenced_author_id per reply, flagged for self-reply (always False now that
    build_reply_level drops self-replies) and first-ever contact with that target (cumulative over
    the WHOLE sorted history, not just the current window)."""
    return (
        reply_level.filter(pl.col("referenced_author_id").is_not_null())
        .sort("datetime")
        .with_columns(
            (pl.col("author_id") == pl.col("referenced_author_id")).alias("is_self_reply"),
            pl.col("referenced_author_id").is_first_distinct().over("author_id").alias("is_new_interaction"),
        )
    )


def build_thread_popularity(post_level: pl.LazyFrame, df_threads: pl.LazyFrame) -> pl.LazyFrame:
    """One row per message in a thread started by a (non-guest) user, keyed by the thread's author
    and the message's time, so summing per period counts the messages posted in that period in
    threads the user started (any author, including the user)."""
    thread_authors = (
        df_threads.select("thread_id", pl.col("author_id").alias("thread_author"))
        .drop_nulls("thread_author")  # thread started by a guest / deleted account
    )
    return (
        post_level.select("thread_id", "datetime")
        .join(thread_authors, on="thread_id")
        .select(pl.col("thread_author").alias("author_id"), "datetime", pl.lit(1).alias("thread_nr_comments"))
    )


# ---------------------------------------------------------------------------
# Activity
# ---------------------------------------------------------------------------

def _shannon_entropy(hours) -> float:
    hours = list(hours)  # works whether polars hands us a python list or a Series
    if len(hours) == 0:
        return 0.0
    counts = np.bincount(hours, minlength=24)
    p = counts[counts > 0] / len(hours)
    return float(-(p * np.log2(p)).sum())


def aggregate_activity_post_level(post_level: pl.LazyFrame, every: str, period: str | None = None) -> pl.LazyFrame:
    return (
        _dyn(post_level, every, period)
        .agg(
            pl.len().alias("nr_comments"),                        # all messages
            pl.col("is_post").sum().alias("nr_posts"),             # thread-starts only
            pl.col("hour").n_unique().alias("nr_distinct_hours"),
            pl.col("hour").alias("_hours"),                        # consumed below, dropped after
            pl.col("thread_id").n_unique().alias("nr_distinct_threads"),
        )
        .with_columns(
            pl.col("_hours").map_elements(_shannon_entropy, return_dtype=pl.Float64).alias("circadian_entropy"),
            (pl.col("nr_comments") / pl.col("nr_distinct_threads")).alias("comments_per_thread"),
        )
        .drop("_hours")
    )


def aggregate_activity_reply_level(reply_level: pl.LazyFrame, every: str, period: str | None = None) -> pl.LazyFrame:
    return _dyn(reply_level, every, period).agg(pl.col("reply_latency_s").mean().alias("avg_reply_time_s"))


# ---------------------------------------------------------------------------
# User
# ---------------------------------------------------------------------------

def add_tenure(lf: pl.LazyFrame, join_dates: pl.LazyFrame) -> pl.LazyFrame:
    """lf must have one row per (author_id, period-start datetime). Can read slightly negative
    for a user's first, partial period — left raw rather than floored at 0."""
    return (
        lf.join(join_dates, on="author_id", how="left")
        .with_columns((pl.col("datetime") - pl.col("first_seen")).dt.total_days().alias("tenure_days"))
        .drop("first_seen")
    )


# ---------------------------------------------------------------------------
# Popularity
# ---------------------------------------------------------------------------

def aggregate_popularity(
    post_level: pl.LazyFrame, thread_popularity: pl.LazyFrame, every: str, period: str | None = None
) -> pl.LazyFrame:
    reply_stats = _dyn(post_level, every, period).agg(
        pl.col("time_to_first_reply_s").mean().alias("avg_time_to_first_reply_s"),
        pl.col("nr_replies_received").mean().alias("avg_replies_per_comment"),
    )
    thread_stats = _dyn(thread_popularity, every, period).agg(
        pl.col("thread_nr_comments").sum().alias("nr_comments_on_own_threads")
    )
    # left: messages in a user's threads in a period the user did not post in add no user-week;
    # a posting user-week without any is 0, not missing
    return reply_stats.join(thread_stats, on=["author_id", "datetime"], how="left").with_columns(
        pl.col("nr_comments_on_own_threads").fill_null(0)
    )


# ---------------------------------------------------------------------------
# Structure
# ---------------------------------------------------------------------------

def aggregate_no_reply_pct(post_level: pl.LazyFrame, every: str, period: str | None = None) -> pl.LazyFrame:
    return _dyn(post_level, every, period).agg((1 - pl.col("has_reference").mean()).alias("pct_no_reply_to"))


def aggregate_interaction_pcts(interaction_edges: pl.LazyFrame, every: str, period: str | None = None) -> pl.LazyFrame:
    return _dyn(interaction_edges, every, period).agg(
        pl.col("is_self_reply").mean().alias("pct_self_replies"),
        pl.col("is_new_interaction").mean().alias("pct_new_interactions"),
    )


def aggregate_reciprocity(interaction_edges: pl.LazyFrame, every: str, period: str | None = None) -> pl.LazyFrame:
    """Of the distinct people a user replied to in a window, what % replied back to them in the
    SAME window. (Window-scoped, not lifetime — consistent with the rest of the grain.)"""
    edges_period = _dyn(interaction_edges, every, period).agg(pl.col("referenced_author_id").unique().alias("targets"))

    exploded = edges_period.explode("targets").rename({"targets": "target_id"})
    mutual = exploded.join(
        edges_period.select(
            pl.col("author_id").alias("target_id"), "datetime", pl.col("targets").alias("target_targets")
        ),
        on=["target_id", "datetime"],
        how="left",
    ).with_columns(
        pl.col("target_targets").list.contains(pl.col("author_id")).fill_null(False).alias("is_reciprocated")
    )
    return mutual.group_by(["author_id", "datetime"]).agg(pl.col("is_reciprocated").mean().alias("reciprocity_pct"))


# ---------------------------------------------------------------------------
# Historical / trends — same metrics over the PRIOR 2w / 8w (excl. current period)
# ---------------------------------------------------------------------------

_TREND_COLS = ["nr_comments", "nr_distinct_hours", "mean_words_per_post", "avg_time_to_first_reply_s", "avg_reply_time_s"]


def _trend_slice(post_level: pl.LazyFrame, reply_level: pl.LazyFrame, every: str, period: str) -> pl.LazyFrame:
    activity = _dyn(post_level, every, period, trailing=True).agg(
        pl.len().alias("nr_comments"),
        pl.col("hour").n_unique().alias("nr_distinct_hours"),
        pl.col("nr_words").mean().alias("mean_words_per_post"),
        pl.col("time_to_first_reply_s").mean().alias("avg_time_to_first_reply_s"),
    )
    reply_time = _dyn(reply_level, every, period, trailing=True).agg(
        pl.col("reply_latency_s").mean().alias("avg_reply_time_s")
    )
    return activity.join(reply_time, on=["author_id", "datetime"], how="full", coalesce=True)


def add_trend_features(
    base: pl.LazyFrame,
    post_level: pl.LazyFrame,
    reply_level: pl.LazyFrame,
    every: str,
    windows: tuple[tuple[str, str], ...] = (("2w", "trend_2w"), ("8w", "trend_8w")),
) -> pl.LazyFrame:
    for period, suffix in windows:
        trend = _trend_slice(post_level, reply_level, every, period).rename(
            {c: f"{c}_{suffix}" for c in _TREND_COLS}
        )
        base = base.join(trend, on=["author_id", "datetime"], how="left")
    return base


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------

def prepare_dataframe(
    df_posts: pl.DataFrame | pl.LazyFrame,
    df_references: pl.DataFrame | pl.LazyFrame,
    df_threads: pl.DataFrame | pl.LazyFrame,
    every: str = "1w",
    with_trends: bool = True,
) -> pl.LazyFrame:
    """One row per (author_id, period_start). Change `every` ("1w", "1mo", ...) to re-grain
    everything in one call — trend windows (prior 2w / 8w) stay fixed regardless of `every`."""
    import time

    t0 = time.perf_counter()

    def _tick(label: str, t: float) -> float:
        now = time.perf_counter()
        print(f"  {now - t:6.1f}s  {label}")
        return now

    print(f"prepare_dataframe(every={every!r})")

    df_posts = df_posts.lazy() if isinstance(df_posts, pl.DataFrame) else df_posts
    df_references = df_references.lazy() if isinstance(df_references, pl.DataFrame) else df_references
    df_threads = df_threads.lazy() if isinstance(df_threads, pl.DataFrame) else df_threads

    reply_level = build_reply_level(df_posts, df_references).collect().lazy()
    t0 = _tick("reply_level", t0)

    incoming = build_incoming_reply_stats(reply_level, every)

    post_level = (
        build_post_level(df_posts, df_threads, df_references)
        .join(incoming, on="post_id", how="left")
        .with_columns(pl.col("nr_replies_received").fill_null(0))
        .collect()
        .lazy()
    )
    t0 = _tick("post_level (text features + incoming reply join)", t0)

    interaction_edges = build_interaction_edges(reply_level).collect().lazy()
    t0 = _tick("interaction_edges", t0)

    thread_popularity = build_thread_popularity(post_level, df_threads).collect().lazy()
    t0 = _tick("thread_popularity", t0)

    join_dates = build_join_dates(df_posts, df_threads).collect().lazy()
    t0 = _tick("join_dates", t0)

    named_pieces = [
        ("activity_post_level",  aggregate_activity_post_level(post_level, every)),
        ("activity_reply_level", aggregate_activity_reply_level(reply_level, every)),
        ("text",                 aggregate_text(post_level, every)),
        ("popularity",           aggregate_popularity(post_level, thread_popularity, every)),
        ("no_reply_pct",         aggregate_no_reply_pct(post_level, every)),
        ("interaction_pcts",     aggregate_interaction_pcts(interaction_edges, every)),
        ("reciprocity",          aggregate_reciprocity(interaction_edges, every)),
    ]

    pieces = []
    for name, lf in named_pieces:
        collected = lf.collect()
        t0 = _tick(f"aggregate: {name} ({len(collected):,} rows)", t0)
        pieces.append(collected.lazy())

    base = pieces[0]
    for piece in pieces[1:]:
        base = base.join(piece, on=["author_id", "datetime"], how="full", coalesce=True)
    base = base.collect().lazy()
    t0 = _tick("join all pieces", t0)

    base = add_tenure(base, join_dates)
    base = extract_control_features(base)

    if with_trends:
        base = add_trend_features(base, post_level, reply_level, every)
        base = base.collect().lazy()
        t0 = _tick("trend features", t0)

    return base


# ---------------------------------------------------------------------------
# Pipeline steps: tables (src/pipeline_tables.py) -> per-post text counts / weekly user features
# ---------------------------------------------------------------------------

_TEXT_STAT_COLS = ["nr_words", "nr_characters", "nr_images", "nr_urls", "nr_emoticons", "nr_sentences", "nr_words_per_sentence"]


def write_text_stats(pipe) -> dict:
    """Step: text_raw -> text_stats (post + count columns), streamed. After this, nothing
    downstream needs the text. Empty / missing texts count as 0 words in 1 sentence."""
    (
        pipe.scan("text_raw")
        .pipe(extract_textual_information)
        .select("post", *_TEXT_STAT_COLS)
        .with_columns(pl.col(_TEXT_STAT_COLS).fill_null(0))
        .with_columns(pl.col(c).cast(pl.UInt32) for c in _TEXT_STAT_COLS if c != "nr_words_per_sentence")
        .with_columns(pl.col("nr_words_per_sentence").cast(pl.Float32))
        .sink_parquet(pipe.path("text_stats"))
    )
    return {}


def write_user_week_features(pipe, every: str = "1w") -> dict:
    """Step: posts + references + threads + text_stats -> user_week_features.

    One row per (user, week) with every feature, keyed (timestamp, user). Features are UNLAGGED
    here; lagging happens in build_weekly_user_graphs."""
    posts = (
        pipe.scan("posts")
        .join(pipe.scan("text_stats"), on="post", how="left")
        .rename({"post": "post_id", "thread": "thread_id", "user": "author_id", "timestamp": "datetime"})
    )
    references = pipe.scan("references").rename({"post": "post_id", "parent": "referenced_post_id"})
    threads = pipe.scan("threads").select(
        pl.col("thread").alias("thread_id"),
        pl.col("thread_author").alias("author_id"),
        pl.col("thread_start").alias("datetime"),
        "tag",
        "category",
        "subcategory",
    )
    features = (
        prepare_dataframe(posts, references, threads, every=every)
        .collect()
        .rename({"datetime": "timestamp", "author_id": "user"})
    )
    features.write_parquet(pipe.path("user_week_features"))
    return {"user_weeks": features.height}
