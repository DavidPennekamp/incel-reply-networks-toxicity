"""Step: scraped CSVs (posts / references / threads) -> normalised tables with UInt32 ids.

Writes (all in the pipeline dir):
    ids_users, ids_threads, ids_posts   code <-> pseudonymised hash
    posts       post, thread, user, timestamp, is_thread_start     (every non-guest post)
    threads     thread, thread_author, thread_start, title, tag, category, subcategory
    references  post -> parent (quotes; both posts kept, same thread)
    text_raw    post, text                                          (only read by text steps)

Two passes over posts.csv: first ids/timestamps only (the 64-char hashes are the big part),
then the text, streamed straight to text_raw.

Decisions:
- Duplicated post_ids (pages scraped twice): the first occurrence in the file wins.
- Thread starter = earliest post of the thread (file order breaks ties), computed over ALL
  posts before guests are dropped, so the post after a deleted OP is never taken for the OP.
  post_ids are hashes and carry no order.
- Guest / deleted accounts (author_id "" -> null) are dropped, and with them every quote
  pointing at their posts.
- Nothing is filtered on text: empty posts stay (no toxicity score, but still in the graph).
"""

from __future__ import annotations

from pathlib import Path

import polars as pl

from src.pipeline_tables import Pipeline

CSV_OPTIONS = dict(encoding="utf8-lossy", null_values=["", "None"])


def _id_table(hashes: pl.Series, code: str, hash_col: str) -> pl.DataFrame:
    """Sorted unique hashes -> dense UInt32 codes (deterministic for the same data)."""
    return (
        pl.DataFrame({hash_col: hashes.drop_nulls().unique().sort()})
        .with_row_index(code)
    )


def ingest(pipe: Pipeline, data_dir: Path | str) -> dict:
    data_dir = Path(data_dir)
    raw = pl.scan_csv(data_dir / "posts.csv", **CSV_OPTIONS).with_row_index("_row")

    # ----- pass 1: ids and timestamps only -----------------------------------
    meta = raw.select("_row", "thread_id", "post_id", "author_id", "datetime").collect()
    stats = {"csv_post_rows": meta.height}

    meta = meta.filter(pl.col("_row") == pl.col("_row").min().over("post_id"))
    stats["unique_posts"] = meta.height

    meta = (
        meta.with_columns(
            pl.col("post_id")
            .sort_by(["datetime", "_row"])
            .first()
            .over("thread_id")
            .alias("_first_post"),
            pl.col("datetime").min().over("thread_id").alias("thread_start"),
        )
        .with_columns(
            (pl.col("post_id") == pl.col("_first_post")).alias("is_thread_start"),
            pl.col("author_id")
            .filter(pl.col("post_id") == pl.col("_first_post"))
            .first()
            .over("thread_id")
            .alias("thread_author_hash"),
        )
        .drop("_first_post")
    )
    stats["guest_posts_dropped"] = meta["author_id"].null_count()

    ids_users = _id_table(
        pl.concat([meta["author_id"], meta["thread_author_hash"]]), "user", "user_hash"
    )
    ids_threads = _id_table(meta["thread_id"], "thread", "thread_hash")

    kept = (
        meta.drop_nulls("author_id")
        .sort("datetime", "_row")
        .with_row_index("post")  # post code follows time order
    )
    ids_posts = kept.select("post", pl.col("post_id").alias("post_hash"))

    to_user = ids_users.lazy()
    to_thread = ids_threads.lazy()

    posts = (
        kept.lazy()
        .join(to_thread, left_on="thread_id", right_on="thread_hash")
        .join(to_user, left_on="author_id", right_on="user_hash")
        .select(
            "post",
            "thread",
            "user",
            pl.from_epoch(pl.col("datetime").cast(pl.Int64)).alias("timestamp"),
            "is_thread_start",
        )
        .collect()
    )
    stats["posts"] = posts.height
    stats["users"] = posts["user"].n_unique()

    thread_meta = (
        pl.scan_csv(data_dir / "threads.csv", **CSV_OPTIONS)
        .select("thread_id", "title", "tag", "category", "subcategory")
        .unique("thread_id")
    )
    threads = (
        meta.lazy()
        .group_by("thread_id")
        .agg(pl.col("thread_author_hash").first(), pl.col("thread_start").first())
        .join(to_thread, left_on="thread_id", right_on="thread_hash")
        .join(to_user, left_on="thread_author_hash", right_on="user_hash", how="left")
        .join(thread_meta, on="thread_id", how="left")
        .select(
            "thread",
            pl.col("user").alias("thread_author"),  # null: started by a guest
            pl.from_epoch(pl.col("thread_start").cast(pl.Int64)).alias("thread_start"),
            "title",
            *[pl.col(c).cast(pl.Categorical) for c in ("tag", "category", "subcategory")],
        )
        .collect()
    )
    stats["threads"] = threads.height

    # ----- references: quotes between kept posts in the same thread --------
    post_lookup = ids_posts.lazy().join(
        posts.lazy().select("post", "thread"), on="post"
    )
    refs_csv = pl.scan_csv(data_dir / "references.csv").unique()
    stats["csv_references"] = refs_csv.select(pl.len()).collect().item()
    references = (
        refs_csv.join(post_lookup, left_on="post_id", right_on="post_hash")
        .join(
            post_lookup.rename({"post": "parent", "thread": "parent_thread"}),
            left_on="referenced_post_id",
            right_on="post_hash",
        )
        .filter(pl.col("thread") == pl.col("parent_thread"))
        .select("post", "parent")
        .unique()
        .collect()
    )
    stats["references"] = references.height

    for name, frame in [
        ("ids_users", ids_users),
        ("ids_threads", ids_threads),
        ("ids_posts", ids_posts),
        ("posts", posts),
        ("threads", threads),
        ("references", references),
    ]:
        frame.write_parquet(pipe.path(name))

    # ----- pass 2: text, streamed ------------------------------------------
    rows = kept.select("_row", "post").lazy()
    del meta, kept, posts, threads, references
    (
        raw.select("_row", "text")
        .join(rows, on="_row")
        .select("post", "text")
        .sink_parquet(pipe.path("text_raw"))
    )
    return stats
