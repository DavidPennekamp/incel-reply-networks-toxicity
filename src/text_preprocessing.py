import polars as pl
from pathlib import Path


def remove_urls() -> pl.Expr:
    return pl.col("text").str.replace_all(
        r"(?:https?:\/\/)?(www\.)?[-a-zA-Z0-9@:%._\+~#=]{2,256}\.[a-z]{2,4}\b([-a-zA-Z0-9@:%_\+.~#?&//=]*)",
        "",
    )


def remove_placeholders() -> pl.Expr:
    return pl.col("text").str.replace_all(r"<(URL|IMG|REF)>", "")


def to_lowercase() -> pl.Expr:
    return pl.col("text").str.to_lowercase()


def remove_usernames() -> pl.Expr:
    return pl.col("text").str.replace_all(r"\W@\w+", " ")


def remove_non_words() -> pl.Expr:
    return pl.col("text").str.replace_all(r"[^\w\s-]|\d", " ")


def remove_single_letters() -> pl.Expr:
    return pl.col("text").str.replace_all(r"\b\w{1}\b", " ")


def remove_double_whitespace() -> pl.Expr:
    return pl.col("text").str.replace_all(r"\s{2,}", " ").str.strip_chars()


def preprocess_text(df: pl.LazyFrame) -> pl.LazyFrame:
    """Apply preprocessing by:
    1) remove urls,
    2) remove all placeholders (<URL>, <REF>, <IMG>),
    3) lowercase,
    4) remove usernames,
    5) remove non-words (digits, emojis, punctuation),
    6) remove single letters,
    7) replace multiple whitespaces with one.

    Rows are never dropped, also not when the text ends up empty: dropping them used to cut
    every reply to them out of the reply graph. This text is for the lexicons only; Toxic-BERT,
    language detection and the text features read the raw text (text_raw table).
    """

    return (
        df.with_columns(remove_urls())
        .with_columns(remove_placeholders())
        .with_columns(to_lowercase())
        .with_columns(remove_usernames())
        .with_columns(remove_non_words())
        .with_columns(remove_single_letters())
        .with_columns(remove_double_whitespace())
    )


def write_preprocessed_text(pipe) -> dict:
    """Step: text_raw -> text_preprocessed (post, text), streamed."""
    pipe.scan("text_raw").pipe(preprocess_text).sink_parquet(
        pipe.path("text_preprocessed")
    )
    return {}


def main():
    df = pl.scan_parquet(Path("data/pipeline_checkpoints/reply_graph.parquet"))
    df = preprocess_text(df)
    df.sink_parquet(Path("data/pipeline_checkpoints/preprocessed.parquet"))
    print(
        pl.read_parquet("data/pipeline_checkpoints/reply_graph.parquet")
        .select("text")
        .filter(pl.col("text").str.contains("-"))
    )

    print(
        pl.read_parquet("data/pipeline_checkpoints/preprocessed.parquet")
        .select("text")
        .filter(pl.col("text").str.contains("-"))
    )


if __name__ == "__main__":
    main()
