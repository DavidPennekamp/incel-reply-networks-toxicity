"""An alternative message score: the hate classifier of Gajo et al. (2023), rebuilt (robustness of
the toxicity measure, TARGET_SCORE=gajo in main.py).

Gajo et al. released only their incel-adapted language model (BERT further pre-trained by masked
language modelling on 1M incels.is posts, pgajo/incel-bert-base-uncased-1000k_english), not their
classifiers. The classifier is rebuilt with their data and recipe
(src/classification_training.py in github.com/paolo-gajo/RANLP-2023-Incels): IFD-EN-5203.csv, 5,203
incels.is posts annotated by experts, and their train split (3,642 posts); max length 256, batch 8,
4 epochs, AdamW lr 5e-5 (the Hugging Face Trainer default) with weight decay 0.01 outside biases and
LayerNorm, no warmup, linear decay; the model after the last epoch. Tasks: "hs", binary hate speech
(misogynous or racist; their headline task), and "multi", misogyny and racism as two sigmoid outputs.

write_gajo_toxicity scores the same messages as Toxic-BERT (English, non-empty model_text) with the
hs model and writes a `toxicity` table whose six Toxic-BERT class columns all hold P(hate), so that
the per-message max that every later step takes is that probability. Nothing else changes. Like
Toxic-BERT, it reads whole messages: longer ones in overlapping windows of 256 tokens
(predict_chunked); their training and the test-set evaluation keep the truncation to 256 (predict).
"""

import random
from pathlib import Path

import numpy as np
import polars as pl
import torch

from src.predict_toxicity_bert import LABELS

MODEL_ID = "pgajo/incel-bert-base-uncased-1000k_english"
DATA_URL = "https://raw.githubusercontent.com/paolo-gajo/RANLP-2023-Incels/master/data/IFD-EN-5203.csv"
MAX_LEN, BATCH, EPOCHS, LR, WEIGHT_DECAY = 256, 8, 4, 5e-5, 0.01
STRIDE = 50  # overlap of the windows of long messages when scoring the forum, as for Toxic-BERT
TASKS = {"hs": ["hs"], "multi": ["misogynous", "racist"]}


def fetch(gajo_dir: Path) -> tuple[Path, Path]:
    """Their language model and labelled data, downloaded once into gajo_dir."""
    from huggingface_hub import snapshot_download

    model_dir, data = gajo_dir / "model", gajo_dir / "IFD-EN-5203.csv"
    if not (model_dir / "config.json").exists():
        snapshot_download(MODEL_ID, local_dir=model_dir)
    if not data.exists():
        import urllib.request

        data.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(DATA_URL, data)
    return model_dir, data


def read_labelled(data: Path) -> pl.DataFrame:
    return pl.read_csv(data).select("id", "hs", "misogynous", "racist", "text", "data_type")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def fine_tune(model_dir: Path | str, train: pl.DataFrame, task: str, seed: int):
    """Their recipe: plain fine-tuning, model after the last epoch. Returns (model, tokenizer).
    model_dir is any BERT checkpoint (their incel-BERT, or e.g. unitary/toxic-bert); an existing
    classification head with another number of outputs is replaced by a new one."""
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

    set_seed(seed)
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    cols = TASKS[task]
    model = AutoModelForSequenceClassification.from_pretrained(
        model_dir,
        num_labels=2 if task == "hs" else len(cols),
        problem_type="single_label_classification" if task == "hs" else "multi_label_classification",
        ignore_mismatched_sizes=True,
    ).cuda()
    enc = tokenizer(train["text"].to_list(), max_length=MAX_LEN, truncation=True, padding="max_length", return_tensors="pt")
    if task == "hs":
        labels = torch.tensor(train["hs"].to_numpy())
    else:
        labels = torch.tensor(train.select(cols).to_numpy(), dtype=torch.float32)
    n = len(labels)
    no_decay = ("bias", "LayerNorm.weight")
    opt = torch.optim.AdamW(
        [
            {"params": [p for k, p in model.named_parameters() if not any(d in k for d in no_decay)], "weight_decay": WEIGHT_DECAY},
            {"params": [p for k, p in model.named_parameters() if any(d in k for d in no_decay)], "weight_decay": 0.0},
        ],
        lr=LR,
    )
    sched = get_linear_schedule_with_warmup(opt, 0, EPOCHS * ((n + BATCH - 1) // BATCH))
    model.train()
    for epoch in range(EPOCHS):
        order = torch.randperm(n)
        for start in range(0, n, BATCH):
            idx = order[start : start + BATCH]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = model(
                    input_ids=enc["input_ids"][idx].cuda(),
                    attention_mask=enc["attention_mask"][idx].cuda(),
                    labels=labels[idx].cuda(),
                )
            out.loss.backward()
            opt.step()
            sched.step()
            opt.zero_grad()
        print(f"  {task} seed {seed}: epoch {epoch + 1}/{EPOCHS}, last batch loss {out.loss.item():.3f}", flush=True)
    model.eval()
    return model, tokenizer


@torch.inference_mode()
def predict(model, tokenizer, texts: list[str], task: str, batch: int = 64) -> np.ndarray:
    """Probabilities: P(hate) for hs, P(misogynous), P(racist) for multi. Longest first, less padding."""
    order = np.argsort([-len(t) for t in texts])
    out = np.zeros((len(texts), 1 if task == "hs" else len(TASKS[task])), dtype=np.float32)
    for start in range(0, len(texts), batch):
        idx = order[start : start + batch]
        enc = tokenizer([texts[i] for i in idx], max_length=MAX_LEN, truncation=True, padding=True, return_tensors="pt")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(input_ids=enc["input_ids"].cuda(), attention_mask=enc["attention_mask"].cuda()).logits.float()
        out[idx] = (logits.softmax(-1)[:, 1:] if task == "hs" else logits.sigmoid()).cpu().numpy()
    return out


@torch.inference_mode()
def predict_chunked(model, tokenizer, texts: list[str], batch: int = 128, stride: int = STRIDE) -> np.ndarray:
    """P(hate) of whole messages, as Toxic-BERT scores them (src/predict_toxicity_bert.py): a message
    longer than MAX_LEN tokens is split into windows of MAX_LEN tokens overlapping by `stride`; the
    windows' logits are averaged weighted by their token count, then the softmax. predict() would read
    only the first MAX_LEN tokens (about 1% of messages are longer: 6.5% of the tokens)."""
    enc = tokenizer(texts, max_length=MAX_LEN, truncation=True, return_overflowing_tokens=True, stride=stride)
    ids, owner = enc["input_ids"], np.asarray(enc["overflow_to_sample_mapping"])
    lengths = np.array([len(x) for x in ids])
    logits = np.zeros((len(ids), 2), dtype=np.float64)
    order = np.argsort(-lengths)  # longest first, little padding
    for start in range(0, len(ids), batch):
        idx = order[start : start + batch]
        padded = tokenizer.pad({"input_ids": [ids[i] for i in idx]}, return_tensors="pt")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = model(input_ids=padded["input_ids"].cuda(), attention_mask=padded["attention_mask"].cuda()).logits.float()
        logits[idx] = out.cpu().numpy()
    weighted = np.zeros((len(texts), 2))
    np.add.at(weighted, owner, logits * lengths[:, None])
    weighted /= np.bincount(owner, weights=lengths, minlength=len(texts))[:, None]
    return torch.from_numpy(weighted).softmax(-1)[:, 1].numpy().astype(np.float32)


def hs_model(gajo_dir: Path, seed: int):
    """The fine-tuned hate model, trained once and kept in gajo_dir/hs_seed<seed>."""
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    saved = gajo_dir / f"hs_seed{seed}"
    if not (saved / "config.json").exists():
        model_dir, data = fetch(gajo_dir)
        labelled = read_labelled(data)
        model, tokenizer = fine_tune(model_dir, labelled.filter(pl.col("data_type") == "train_incelsis"), "hs", seed)
        model.save_pretrained(saved)
        tokenizer.save_pretrained(saved)
        return model, tokenizer
    return AutoModelForSequenceClassification.from_pretrained(saved).cuda().eval(), AutoTokenizer.from_pretrained(saved)


def write_gajo_reproduction(pipe, gajo_dir: Path, seeds: list[int], threshold: float = 0.5) -> dict:
    """Step gajo_reproduction: the rebuilt hs classifier on their test split (781 posts), one row
    per seed (table gajo_reproduction: F1, precision, recall, ROC AUC, share flagged at the
    threshold), to compare with their paper (F1 0.872). The scoring model is the first seed's; the
    others show the spread of the recipe (the appendix reports their mean). As in their evaluation,
    the posts are truncated to MAX_LEN tokens (predict). Moved from the former ideas/gajo_classifier.py on
    2026-11-30, whose Toxic-BERT-head variant and agreement sample are in the git history."""
    from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score

    _, data = fetch(gajo_dir)
    test = read_labelled(data).filter(pl.col("data_type") == "test_incelsis")
    y = test["hs"].to_numpy()
    rows = []
    for seed in seeds:
        model, tokenizer = hs_model(gajo_dir, seed)
        p = predict(model, tokenizer, test["text"].to_list(), "hs")[:, 0]
        del model
        torch.cuda.empty_cache()
        flag = p >= threshold
        rows.append({"seed": seed, "f1": f1_score(y, flag), "precision": precision_score(y, flag, zero_division=0),
                     "recall": recall_score(y, flag), "auc": roc_auc_score(y, p), "flagged": float(flag.mean())})
    table = pl.DataFrame(rows)
    table.write_parquet(pipe.path("gajo_reproduction"))
    print(table)
    means = table.drop("seed").mean().row(0, named=True)
    print(f"mean over seeds {seeds}: " + ", ".join(f"{k} {v:.3f}" for k, v in means.items()))
    return {"n_test": test.height, **{f"mean_{k}": v for k, v in means.items()}}


def write_gajo_toxicity(pipe, gajo_dir: Path, seed: int, batch_rows: int = 1_000_000) -> dict:
    """Step: text_raw + language -> toxicity, with P(hate) of the rebuilt Gajo classifier in every
    class column. The same posts are scored as in write_toxicity (English, non-empty model_text);
    the others get null. Text is read in batches and never kept."""
    from src.language_detection import iter_text_batches, model_text

    model, tokenizer = hs_model(gajo_dir, seed)
    english = pipe.scan("language").select("post", "is_english").collect()
    scored = []
    for batch in iter_text_batches(pipe.path("text_raw"), batch_rows):
        batch = (
            batch.with_columns(model_text("text").alias("bert_text"))
            .drop("text")
            .join(english, on="post", how="left")
            .filter(pl.col("is_english") & (pl.col("bert_text").str.len_chars() > 0))
        )
        p = predict_chunked(model, tokenizer, batch["bert_text"].to_list())
        scored.append(pl.DataFrame({"post": batch["post"], "p_hate": p}))
        print(f"  scored {sum(s.height for s in scored):,} posts", flush=True)
    del model
    torch.cuda.empty_cache()
    toxicity = (
        pipe.scan("posts")
        .select("post")
        .join(pl.concat(scored).lazy(), on="post", how="left")
        .select("post", *[pl.col("p_hate").cast(pl.Float32).alias(c) for c in LABELS])
        .collect()
    )
    toxicity.write_parquet(pipe.path("toxicity"))
    return {"posts_scored": toxicity["toxic"].is_not_null().sum(), "seed": seed}
