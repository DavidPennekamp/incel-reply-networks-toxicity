"""Language identification with fastText lid.176 on the raw (unpreprocessed) post text.

Non-English posts are excluded from the toxicity calculation (Toxic-BERT is English-only) but
stay in the reply graph: the rows are kept, only their BERT scores end up null.
"""

from pathlib import Path

import fasttext
import polars as pl
from tqdm import tqdm

PLACEHOLDER_RE = r"<(?:URL|IMG|REF|USER(?::[0-9a-f]*)?|EMO:[^>]*?:)>"


def model_text(col: str = "raw_text") -> pl.Expr:
    """Raw post text without the scraper's placeholders: what Toxic-BERT and fastText see."""
    return (
        pl.col(col)
        .str.replace_all(PLACEHOLDER_RE, " ")
        .str.replace_all(r"\s+", " ")
        .str.strip_chars()
    )


def add_language(
    df: pl.DataFrame,
    model,
    *,
    text_col: str = "bert_text",
    min_confidence: float = 0.9,
    min_words: int = 4,
    batch_size: int = 100_000,
) -> pl.DataFrame:
    """Add `lang`, `lang_prob` and `is_english`.

    A post counts as non-English only when fastText is at least `min_confidence` sure it is
    another language AND the post has at least `min_words` words. On this forum, short or
    low-confidence non-English predictions are nearly all English slang ("Brutal.", "Lmfao.",
    "im scared", "fuk u OP"). Empty texts get lang = null and is_english = false (nothing to
    score).
    `model` is a loaded fastText model or a path to one.
    """
    if isinstance(model, (str, Path)):
        model = fasttext.load_model(str(model))
    texts = (
        df.select(pl.col(text_col).unique())
        .filter(pl.col(text_col).str.len_chars() > 0)[text_col]
        .to_list()
    )

    langs, probs = [], []
    for start in tqdm(range(0, len(texts), batch_size), desc="language detection"):
        labels, p = model.predict(texts[start : start + batch_size], k=1)
        langs.extend(label[0].removeprefix("__label__") for label in labels)
        probs.extend(float(x[0]) for x in p)

    detected = pl.DataFrame(
        {text_col: texts, "lang": langs, "lang_prob": probs},
        schema_overrides={"lang_prob": pl.Float64},
    )
    confidently_foreign = (
        (pl.col("lang") != "en")
        & (pl.col("lang_prob") >= min_confidence)
        & (pl.col(text_col).str.count_matches(r"\S+") >= min_words)
    )
    return df.join(detected, on=text_col, how="left").with_columns(
        (pl.col("lang").is_not_null() & ~confidently_foreign).alias("is_english")
    )


def iter_text_batches(path: Path | str, batch_rows: int, columns=("post", "text")):
    """Yield polars frames of `batch_rows` rows from a parquet file without loading it whole."""
    import pyarrow.parquet as pq

    for batch in pq.ParquetFile(path).iter_batches(batch_size=batch_rows, columns=list(columns)):
        yield pl.from_arrow(batch)


def write_language(
    pipe,
    model_path: Path | str,
    *,
    min_confidence: float = 0.9,
    min_words: int = 4,
    batch_rows: int = 1_000_000,
) -> dict:
    """Step: text_raw -> language (post, lang, lang_prob, is_english), one batch at a time."""
    model = fasttext.load_model(str(model_path))
    parts = []
    for batch in iter_text_batches(pipe.path("text_raw"), batch_rows):
        batch = batch.with_columns(model_text("text").alias("bert_text")).drop("text")
        parts.append(
            add_language(batch, model, min_confidence=min_confidence, min_words=min_words)
            .select("post", "lang", pl.col("lang_prob").cast(pl.Float32), "is_english")
        )
    language = pl.concat(parts)
    language.write_parquet(pipe.path("language"))
    return {
        "posts": language.height,
        "empty_after_placeholders": language["lang"].null_count(),
        "non_english": language.filter(pl.col("lang").is_not_null() & ~pl.col("is_english")).height,
    }
