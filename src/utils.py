from pathlib import Path
import polars as pl

DATA_DIR = Path(__file__).parent.parent / "data" / "dataverse_files"
INCELS_IS_FILE = DATA_DIR / "incels.is_AllComments.anon"

COLUMN_NAMES = ["link", "comment_id", "user", "parent", "timestamp", "title", "text"]

# ---------------------------------------------------------------------------
# Loader
# ---------------------------------------------------------------------------


def load_scraped_data(
    data_dir: str | Path,
    n_rows: int | None = None,
    from_scratch: bool = False,
    **kwargs,
) -> pl.LazyFrame:
    """Load scraped posts/references/threads into Golbeck-compatible schema."""

    data_dir = Path(data_dir)
    if not data_dir.exists():
        raise ValueError(f"Data directory does not exist: {data_dir}")
    parquet_path = data_dir / "dataset.parquet"
    if from_scratch or not parquet_path.exists():
        posts = (
            pl.scan_csv(
                data_dir / "posts.csv",
                n_rows=n_rows,
                encoding="utf8-lossy",
                null_values=["", "None"],
                **kwargs,
            )
            # file order = page order within a thread; breaks ties in datetime
            .with_row_index("_row")
            .unique(subset=pl.exclude("_row"), keep="first")
        )
        references = pl.scan_csv(data_dir / "references.csv").unique()
        threads = pl.scan_csv(data_dir / "threads.csv").unique()

        # Thread starter = earliest post in the thread. post_id is a hash, so it carries no
        # order. Computed on ALL posts, before guests/empty texts are dropped, so the post after
        # a deleted OP is never mistaken for the OP.
        posts = (
            posts.with_columns(
                pl.col("post_id")
                .sort_by(["datetime", "_row"])
                .first()
                .over("thread_id")
                .alias("_first_post_id")
            )
            .with_columns(
                (pl.col("post_id") == pl.col("_first_post_id")).alias("is_thread_start"),
                pl.col("author_id")
                .filter(pl.col("post_id") == pl.col("_first_post_id"))
                .first()
                .over("thread_id")
                .alias("thread_author"),
                pl.col("datetime").min().over("thread_id").alias("thread_start"),
            )
            .drop("_first_post_id", "_row")
        )

        # join threads for title + thread metadata
        df = posts.join(
            threads.select("thread_id", "title", "tag", "category", "subcategory"),
            on="thread_id",
            how="left",
        )

        # join references — explodes rows for posts with multiple refs
        df = df.join(
            references,
            on="post_id",
            how="left",
        )

        # rename / reshape to Golbeck-compatible columns
        df = (
            df.with_columns(
                pl.from_epoch(pl.col("datetime").cast(pl.Int64)).alias("timestamp"),
                pl.col("thread_id").alias("link"),
                pl.col("post_id").alias("comment_id"),
                pl.col("author_id").alias("user"),
                pl.col("referenced_post_id").alias("parent"),
                pl.from_epoch(pl.col("thread_start").cast(pl.Int64)).alias("thread_start"),
                pl.when(pl.col("is_thread_start"))
                .then(pl.col("title"))
                .otherwise(pl.lit(None))
                .alias("title"),
            )
            # guests / deleted accounts (author_id "" -> null) are dropped, and with them
            # every reply edge pointing at their posts
            .filter(pl.col("user").is_not_null())
            .filter(pl.col("text").str.strip_chars(" \t").str.len_chars() > 0)
            .drop(["datetime", "post_id", "author_id", "referenced_post_id"])
        )
        if n_rows is None:
            df.unique().sink_parquet(parquet_path)
    else:
        df = pl.scan_parquet(parquet_path, n_rows=n_rows, **kwargs).unique()
    return df


def construct_reply_graph(df: pl.LazyFrame) -> pl.LazyFrame:

    parents = (
        df.filter(pl.col("parent").is_not_null()).select("thread_id", "parent").unique()
    ).join(
        df.drop("parent"),
        left_on=["thread_id", "parent"],
        right_on=["thread_id", "comment_id"],
        how="inner",
    )

    replies = (
        df.filter(pl.col("parent").is_not_null())
        .join(
            df.select("thread_id", "comment_id", pl.col("user").alias("parent_user")),
            left_on=["thread_id", "parent"],
            right_on=["thread_id", "comment_id"],
            how="inner",
        )
        .unique()
    )
    parents_clean = parents.rename({"parent": "comment_id"})
    parents_only = parents_clean.join(
        replies.select("comment_id").unique(),
        on="comment_id",
        how="anti",
    )
    result = pl.concat(
        [
            replies,
            parents_only,
        ],
        how="diagonal",
    ).sort(["thread_id", "comment_id"])

    # df_relevant = df.filter(
    #     pl.col("parent").is_not_null()
    #     | pl.col("comment_id").is_in(pl.col("parent").implode(), nulls_equal=True)
    # ).join(
    #     df.select(
    #         pl.col("comment_id"),
    #         pl.col("user").alias("parent_user"),
    #     ).unique("comment_id"),
    #     left_on="parent",
    #     right_on="comment_id",
    #     how="left",
    # )

    return result


# ---------------------------------------------------------------------------
# Read all users
# ---------------------------------------------------------------------------


def get_edge_dataframe(
    df: pl.DataFrame,
    time_column: str = "timestamp",
    time_period: str = "1w",
    src: str = "user",
    dst: str = "parent_user",
    comment_id: str = "comment_id",
):
    df_edges = (
        df.drop_nulls(dst)
        .drop_nulls(src)
        .group_by_dynamic(time_column, every=time_period, group_by=[src, dst])
        .agg(pl.col(comment_id).count().alias("weight"))
    )
    return df_edges
