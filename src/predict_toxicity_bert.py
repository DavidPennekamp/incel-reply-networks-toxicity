"""Run unitary/toxic-bert over a pre-tokenized polars dataframe.

Strategy: rows already tokenized. Group rows by exact token_length so every
batch needs zero padding. Within a length-group, cap batch size by a token
budget so VRAM stays bounded regardless of sequence length. Output = input
rows + 6 raw-logit columns. Row order on disk is not preserved; logits are
attached to the correct rows via a stable index column.
"""

from pathlib import Path

import torch
import polars as pl
from tqdm import tqdm

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
)
from datasets import Dataset
from functools import partial

LABELS = ["toxic", "severe_toxic", "obscene", "threat", "insult", "identity_hate"]

TOKEN_BUDGET = 400_000
IDX_COL = "_row_idx"  # stable id so we can join logits back regardless of order


def load_model(model_name: str = "unitary/toxic-bert"):
    """Load model, move to best device, set eval. Returns (model, device)."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(device)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name, dtype=torch.float16
    )
    model.to(device)
    model = torch.compile(model)
    model.eval()
    print(f"[predict] device = {device}")
    if device == "cpu":
        print(
            "[predict] WARNING: no GPU visible. On 2.9M rows this is very slow. "
            "For RX 9070 you need a ROCm-enabled torch build."
        )
    return model, device


@torch.inference_mode()
def predict_length_group(model, device, input_ids_rows, attn_rows) -> torch.Tensor:
    """Run one fixed-length group through the model in token-budget-capped batches.

    All rows here have identical length, so a plain tensor stack needs no padding.
    Returns logits tensor of shape (n_rows, n_labels) on CPU.
    """
    seq_len = len(input_ids_rows[0])
    rows_per_batch = max(1, TOKEN_BUDGET // seq_len)
    out = []
    for start in range(0, len(input_ids_rows), rows_per_batch):
        ids = input_ids_rows[start : start + rows_per_batch]
        att = attn_rows[start : start + rows_per_batch]
        ids_t = torch.tensor(ids, dtype=torch.long, device=device)
        att_t = torch.tensor(att, dtype=torch.long, device=device)
        logits = model(input_ids=ids_t, attention_mask=att_t).logits
        out.append(logits.float().cpu())
    return torch.cat(out, dim=0)


def sigmoid(c: pl.Expr) -> pl.Expr:
    return 1 / ((-c).exp() + 1)


def predict_dataframe(df: pl.DataFrame, model, device) -> pl.DataFrame:
    """Add 6 raw-logit columns to df. Returns new df (order not preserved)."""
    df = df.with_row_index(IDX_COL)

    result_frames = []
    pbar = tqdm(total=df.height, unit="row", desc="scoring")
    for (length,), group in tqdm(df.group_by("token_length", maintain_order=False)):
        # Collect cohort to plain python lists once; rows are equal length.
        ids_rows = group["input_ids"].to_list()
        attn_rows = group["attention_mask"].to_list()

        logits = predict_length_group(model, device, ids_rows, attn_rows)

        logit_cols = {label: logits[:, i].tolist() for i, label in enumerate(LABELS)}
        scored = group.select(IDX_COL).with_columns(
            [pl.Series(label, vals) for label, vals in logit_cols.items()]
        )
        result_frames.append(scored)
        pbar.update(group.height)
    pbar.close()
    logits_df = pl.concat(result_frames)
    # Join scores back onto full rows by stable index, then drop the index.
    df = df.join(logits_df, on=IDX_COL, how="left").drop(IDX_COL)
    return (
        df.select(
            # pl.col("overflow_to_sample_mapping").alias("comment_id"),
            pl.col("comment_id"),
            pl.col(LABELS),
            pl.col("token_length"),
        )
        .group_by("comment_id")
        .agg(
            (
                (pl.col(LABELS) * pl.col("token_length")).sum()
                / pl.col("token_length").sum()
            )  # Take the average logits of the chunks for each message
            .pipe(sigmoid)  # Apply sigmoid to get probability
            .name.keep()
        )
    )


def tokenize_batch(batch, tokenizer):
    encodings = tokenizer(
        batch["text"],
        max_length=512,
        truncation=True,
        return_overflowing_tokens=True,
        stride=50,
        padding=False,
    )

    encodings["overflow_to_sample_mapping"] = [
        batch["comment_id"][i] for i in encodings["overflow_to_sample_mapping"]
    ]
    return encodings


# def tokenize_df(df, tokenizer) -> pl.DataFrame:
#     ds = Dataset.from_polars(df)
#     ds = ds.map(
#         partial(tokenize_batch, tokenizer=tokenizer),
#         batched=True,
#         num_proc=1,
#         remove_columns=ds.column_names,
#     )
#     return ds.with_format("polars")[:].with_columns(
#         pl.col("input_ids").list.len().alias("token_length")
#     )
def tokenize_df(df: pl.DataFrame, tokenizer) -> pl.DataFrame:
    texts = df["text"].to_list()
    comment_ids = df["comment_id"].to_list()

    encodings = tokenizer(
        texts,
        max_length=512,
        truncation=True,
        return_overflowing_tokens=True,
        stride=50,
        padding=False,
    )

    mapped_ids = [comment_ids[i] for i in encodings["overflow_to_sample_mapping"]]

    return pl.DataFrame(
        {
            "comment_id": mapped_ids,
            "input_ids": encodings["input_ids"],
            "attention_mask": encodings["attention_mask"],
        }
    ).with_columns(pl.col("input_ids").list.len().alias("token_length"))


def add_toxicity_scores(
    df: pl.DataFrame,
    model_name: str = "unitary/toxic-bert",
    batch_size: int = 1_000_000,
    text_col: str = "text",
    score_mask: pl.Expr | None = None,
) -> pl.DataFrame:
    """Score the unique texts in `text_col`. Rows outside `score_mask` (e.g. non-English or
    empty texts) are not scored and get null in the LABELS columns."""
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model, device = load_model(model_name)

    to_score = df if score_mask is None else df.filter(score_mask)
    unique_texts = (
        to_score.select(pl.col(text_col).alias("text"))
        .unique()
        .with_row_index("comment_id")
        .sort(pl.col("text").str.len_chars(), descending=True)
    )

    scored_batches = []
    for offset in tqdm(range(0, unique_texts.height, batch_size), desc="batches"):
        chunk = unique_texts.slice(offset, batch_size)
        tokenized = tokenize_df(chunk, tokenizer)
        scored = predict_dataframe(tokenized, model, device)
        scored_batches.append(scored)

    all_scored = pl.concat(scored_batches)
    unique_scored = unique_texts.join(all_scored, on="comment_id").drop("comment_id")

    del model, tokenizer
    torch.cuda.empty_cache()

    scored = to_score.join(
        unique_scored.rename({"text": text_col}), on=text_col, how="left"
    )
    if score_mask is None:
        return scored
    return pl.concat([scored, df.filter(~score_mask)], how="diagonal_relaxed")


# def add_toxicity_scores(df, model_name: str = "unitary/toxic-bert") -> pl.DataFrame:
#     tokenizer = AutoTokenizer.from_pretrained(model_name)
#     unique_texts = df.select("text").unique()
#
#     df_tokenized = tokenize_df(
#         unique_texts.with_row_index(
#             "comment_id"
#         ),  # tokenizer/predict pipeline expects comment_id
#         tokenizer,
#     )
#     model, device = load_model(model_name)
#     scored = predict_dataframe(df_tokenized, model, device)
#
#     unique_scored = (
#         unique_texts.with_row_index("comment_id")
#         .join(scored, on="comment_id")
#         .drop("comment_id")
#     )
#
#     return df.join(unique_scored, on="text", how="left")
#     # df_tokenized = tokenize_df(df, tokenizer)
# print(df_tokenized.n_unique("input_ids"))
# model, device = load_model(model_name)
# scored = predict_dataframe(df_tokenized, model, device)
#
# df = df.join(scored, on="comment_id")
#
# return df


def text_hash(texts: pl.Series) -> pl.Series:
    """Stable 64-bit key for a text (polars' own hash is not stable across versions)."""
    from xxhash import xxh64_intdigest

    return pl.Series(
        "text_hash",
        [None if t is None else xxh64_intdigest(t.encode()) for t in texts.to_list()],
        dtype=pl.UInt64,
    )


def migrate_text_cache(old_cache: Path | str, new_cache: Path | str) -> None:
    """Old cache (bert_text, scores as Float64) -> new cache (text_hash, scores as Float32)."""
    old = pl.read_parquet(old_cache)
    old.select(
        text_hash(old["bert_text"]), *[pl.col(c).cast(pl.Float32) for c in LABELS]
    ).unique("text_hash").write_parquet(new_cache)


def write_toxicity(
    pipe,
    model_name: str,
    cache_path: Path | str,
    *,
    batch_rows: int = 1_000_000,
    tokenize_batch_size: int = 100_000,
) -> dict:
    """Step: text_raw + language -> toxicity (post + LABELS as Float32).

    Scores the raw text without placeholders (language_detection.model_text) of English,
    non-empty posts; all other posts get null scores. Scores are cached per text hash, so only
    texts never scored before go through the model. The text is read in batches and only the
    not-yet-cached unique texts are held in memory.
    """
    from src.language_detection import iter_text_batches, model_text

    cache_path = Path(cache_path)
    cache = (
        pl.read_parquet(cache_path)
        if cache_path.exists()
        else pl.DataFrame(
            schema={"text_hash": pl.UInt64, **{c: pl.Float32 for c in LABELS}}
        )
    )
    known = cache.select("text_hash")
    english = pipe.scan("language").select("post", "is_english").collect()

    post_hashes, new_texts = [], []
    for batch in iter_text_batches(pipe.path("text_raw"), batch_rows):
        batch = (
            batch.with_columns(model_text("text").alias("bert_text"))
            .drop("text")
            .join(english, on="post", how="left")
            .filter(pl.col("is_english") & (pl.col("bert_text").str.len_chars() > 0))
        )
        batch = batch.with_columns(text_hash(batch["bert_text"]))
        post_hashes.append(batch.select("post", "text_hash"))
        fresh = batch.join(known, on="text_hash", how="anti").unique("text_hash")
        known = pl.concat([known, fresh.select("text_hash")])
        new_texts.append(fresh.select("text_hash", "bert_text"))
    del english

    new_texts = pl.concat(new_texts)
    stats = {
        "texts_scored_now": new_texts.height,
        "texts_in_cache_before": cache.height,
    }
    if new_texts.height > 0:
        print(f"Scoring {new_texts.height:,} texts not in the cache")
        scored = add_toxicity_scores(
            new_texts, model_name, batch_size=tokenize_batch_size, text_col="bert_text"
        ).select("text_hash", *[pl.col(c).cast(pl.Float32) for c in LABELS])
        cache = pl.concat([cache, scored])
        cache.write_parquet(cache_path)
    del new_texts

    toxicity = (
        pipe.scan("posts")
        .select("post")
        .join(pl.concat(post_hashes).lazy(), on="post", how="left")
        .join(cache.lazy(), on="text_hash", how="left")
        .select("post", *LABELS)
        .collect()
    )
    toxicity.write_parquet(pipe.path("toxicity"))
    stats["posts_scored"] = toxicity["toxic"].is_not_null().sum()
    return stats


def main():
    df = pl.read_parquet("data/pipeline_checkpoints/lexicon_scores.parquet").head(1000)

    df = add_toxicity_scores(df, "unitary/toxic-bert")

    print(df)


if __name__ == "__main__":
    # Adjust paths to your pipeline.
    main()
