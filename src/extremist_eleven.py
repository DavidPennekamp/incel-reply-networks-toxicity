"""The "Extremist Eleven" of Lahnala, Varadarajan et al. (ICWSM 2025, arXiv 2501.04820,
github.com/humanlab/extremism) on every modelled incels.is message: the message scores behind the
trait targets of main.py (TARGET_SCORE=extremist_eleven), step `extremist_eleven`, table `e11_scores`.

Their method: every message is embedded with mixedbread-ai/mxbai-embed-large-v1, split into
100-word chunks (chunk scores averaged per message), and scored by its cosine similarity with
each of 89 survey items from 12 extremism scales (data/scales/ in their repo). A factor analysis
fitted on those per-post similarities (minres, promax, 11 factors; model/extremist_11_factor_model.pkl)
turns the 89 similarities into 11 factor scores per post. Their repo does not ship the script that
applies it (extract_factor_scores.py is only described in the README), so the scores here are
factor_analyzer's own transform: regression (Thurstone) scores, ((x - mean_) / std_) @ solve(corr_,
structure_). The pickle is read with an allow-listed unpickler (FactorAnalyzer's attributes and numpy
arrays only), so no code from it runs and factor_analyzer is not needed. The model's mean_ is ~0.42
for every item, the scale of raw cosine similarities, so no item is reverse-coded before transform.
The repo names no factors; FACTOR_NAMES are the paper's labels, matched to the columns by their
top-loading items (e.g. column 1: radicalism and violent-intention items; column 3: dirty dozen).

Messages: those of the modelled user-weeks (>= min_messages Toxic-BERT-scored messages, the rows the
thesis models), English and of >= 10 words (the paper's filter), all of them. The same text
Toxic-BERT saw (language_detection.model_text) is embedded. Item similarities are cached per post
in part files (data/pipeline/e11_item_similarities/, like the BERT cache), so a rerun or a stopped
run only embeds new messages (all ~6.2M: ~1.6 h on the GPU, 16.8 GB peak).

Outputs: table `e11_scores` (post, f0..f10) and the appendix table extremist_eleven_appendix.tex
(tab:extremist-eleven): per trait the mean and SD of the message scores and the Spearman correlation
with Toxic-BERT per message and between the user-week means. Whether the network predicts the
traits is answered by the trait runs (e11_summary.tex).

Moved here from the former ideas/extremist_eleven.py on 2026-11-30; that script's 20,000-user-week sample
and its HGBT check of the network (the appendix until 2026-11-28) are in the git history.
"""

import pickle
import time
from pathlib import Path

import numpy as np
import polars as pl

from src.language_detection import iter_text_batches, model_text
from src.pipeline_tables import Pipeline

REPO_COMMIT = "50543df45270825a9c672379122ea8911bc6b9a5"  # the commit checked before first use
EMBED_MODEL = "mixedbread-ai/mxbai-embed-large-v1"
# Item order of the factor model (item_scoring.py, --scale all)
SCALES = ["jungkunz_gex", "extremism_1", "jungkunz_lwr", "jungkunz_rwr", "radicalism_intention",
          "violent_intention", "RWA", "SDO7", "self-categorization", "dirty_dozen",
          "ethnic_intolerance", "nationalism"]
# Factor columns, named by their top-loading items (in brackets: those items' scales)
FACTOR_NAMES = [
    "Revolutionary attitudes",  # anti-democratic, total change of society (gex, extremism, lwr)
    "Radical & violent intent",  # radicalism + violent intention
    "Social dominance orientation",  # SDO7
    "Cold and calculating",  # dirty dozen: manipulate, exploit, flattery
    "State control",  # censor newspapers, close media, God's laws (RWA, gex)
    "Moral detachment",  # no remorse, unconcerned with morality, no compromise
    "Nationalism",  # nationalism, national consciousness
    "Dogmatism",  # one good and correct life, God's laws
    "Anti-capitalism",  # capitalism ruining the world, socialism (lwr)
    "Xenophobia",  # too foreign, foreigners ruin the country (rwr, ethnic intolerance)
    "National self-interest",  # help other countries only to our advantage
]
FACTORS = [f"f{i}" for i in range(len(FACTOR_NAMES))]
MIN_WORDS = 10  # the paper drops posts with fewer words
CHUNK_WORDS = 100
EMBED_BATCH_ROWS = 100_000  # posts per embedded part file
TOX = "tox_max"


# ---------------------------------------------------------------------------
# The repo's scales and factor model
# ---------------------------------------------------------------------------


def check_repo(repo: Path) -> None:
    head = (repo / ".git/HEAD").read_text().strip()
    if head.startswith("ref:"):
        head = (repo / ".git" / head.split()[1]).read_text().strip()
    if head != REPO_COMMIT:
        raise SystemExit(f"{repo} is at {head}, not the checked commit {REPO_COMMIT}: read the diff first")


def load_items(repo: Path) -> list[str]:
    items = []
    for s in SCALES:
        lines = (repo / "data/scales" / f"{s}.txt").read_text().splitlines()
        items += [x.strip() for x in lines if x.strip()]
    assert len(items) == 89, len(items)
    return items


class _FactorModel:
    """Stand-in for factor_analyzer.FactorAnalyzer: only its attributes are restored."""

    def __setstate__(self, state):
        self.__dict__.update(state)


class _SafeUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) == ("factor_analyzer.factor_analyzer", "FactorAnalyzer"):
            return _FactorModel
        if (module, name) == ("numpy.core.multiarray", "_reconstruct"):
            from numpy.core.multiarray import _reconstruct
            return _reconstruct
        if (module, name) in {("numpy", "ndarray"), ("numpy", "dtype")}:
            return getattr(np, name)
        raise pickle.UnpicklingError(f"refusing {module}.{name}")


def load_factor_model(repo: Path) -> dict:
    with open(repo / "model/extremist_11_factor_model.pkl", "rb") as f:
        fa = _SafeUnpickler(f).load()
    # factor_analyzer's transform: regression scores from the structure matrix (oblique rotation)
    weights = np.linalg.solve(fa.corr_, fa.structure_)
    return {"mean": fa.mean_, "std": fa.std_, "weights": weights, "loadings": fa.loadings_}


def factor_scores(sims: np.ndarray, fa: dict) -> np.ndarray:
    return ((sims - fa["mean"]) / fa["std"]) @ fa["weights"]


# ---------------------------------------------------------------------------
# Messages and item similarities
# ---------------------------------------------------------------------------


def modelled_messages(pipe: Pipeline, min_messages: int) -> pl.DataFrame:
    """The messages of >= MIN_WORDS words of the modelled user-weeks (>= min_messages scored
    messages), with user, week and the Toxic-BERT max."""
    labels = ["toxic", "severe_toxic", "obscene", "threat", "insult", "identity_hate"]
    scored = (
        pipe.scan("posts").select("post", "user", "timestamp")
        .join(pipe.scan("toxicity").filter(pl.col("toxic").is_not_null()), on="post")
        .join(pipe.scan("text_stats").select("post", "nr_words"), on="post")
        .select("post", "user", pl.col("timestamp").dt.truncate("1w").alias("week"),
                pl.max_horizontal(labels).alias(TOX), "nr_words")
        .collect()
    )
    user_weeks = scored.group_by("user", "week").len().filter(pl.col("len") >= min_messages)
    return (
        scored.filter(pl.col("nr_words") >= MIN_WORDS)
        .join(user_weeks.select("user", "week"), on=["user", "week"])
        .drop("nr_words")
        .sort("post")
    )


def chunk(text: str) -> list[str]:
    words = text.split()
    return [" ".join(words[i:i + CHUNK_WORDS]) for i in range(0, len(words), CHUNK_WORDS)] or [""]


def read_sim_cache(cache_dir: Path, cols: list[str]) -> pl.DataFrame:
    """Every cached post's item similarities: the part files of cache_dir (one per embedded batch)."""
    parts = sorted(cache_dir.glob("part_*.parquet"))
    if not parts:
        return pl.DataFrame(schema={"post": pl.UInt32, **{c: pl.Float32 for c in cols}})
    return pl.read_parquet(parts).unique("post")  # a part from a killed run may repeat posts


def item_similarities(pipe: Pipeline, posts: pl.Series, items: list[str], cache_dir: Path) -> pl.DataFrame:
    """post + s0..s88: cosine similarity of the message (mean over its 100-word chunks) with each
    item. Cached per post; only posts not in the cache are embedded. text_raw is read in batches
    and each batch's similarities are written as their own part file straight away, so memory stays
    at one batch of embeddings (~EMBED_BATCH_ROWS posts) and a stopped run resumes where it ended."""
    cols = [f"s{i}" for i in range(len(items))]
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache = read_sim_cache(cache_dir, cols)
    todo = posts.to_frame().join(cache.select("post"), on="post", how="anti")
    if todo.height:
        import torch
        from sentence_transformers import SentenceTransformer

        print(f"Embedding {todo.height:,} messages in batches", flush=True)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model = SentenceTransformer(EMBED_MODEL, device=device)
        item_emb = model.encode(items, normalize_embeddings=True, convert_to_numpy=True)
        part = max((int(f.stem.split("_")[1]) for f in cache_dir.glob("part_*.parquet")), default=-1) + 1
        pending, done, t0 = [], 0, time.time()

        def flush(frames: list[pl.DataFrame]) -> None:
            nonlocal part, done
            texts = pl.concat(frames)
            chunks = [(p, c) for p, t in zip(texts["post"], texts["text"]) for c in chunk(t)]
            emb = model.encode([c for _, c in chunks], batch_size=64, normalize_embeddings=True,
                               convert_to_numpy=True, show_progress_bar=False)
            (pl.DataFrame(emb @ item_emb.T, schema=cols)
             .with_columns(pl.Series("post", [p for p, _ in chunks], dtype=pl.UInt32))
             .group_by("post").agg(pl.col(cols).mean().cast(pl.Float32))
             .select("post", *cols)
             .write_parquet(cache_dir / f"part_{part:05d}.parquet"))
            part, done = part + 1, done + texts.height
            rate = done / (time.time() - t0)
            print(f"  {done:,}/{todo.height:,} messages, {rate:,.0f}/s, "
                  f"~{(todo.height - done) / rate / 60:.0f} min left", flush=True)

        for batch in iter_text_batches(pipe.path("text_raw"), 200_000):
            batch = batch.join(todo, on="post").select("post", model_text("text").alias("text"))
            if batch.height:
                pending.append(batch)
            if sum(b.height for b in pending) >= EMBED_BATCH_ROWS:
                flush(pending)
                pending = []
        if pending:
            flush(pending)
        cache = read_sim_cache(cache_dir, cols)
    return cache.join(posts.to_frame(), on="post")


# ---------------------------------------------------------------------------
# Against Toxic-BERT
# ---------------------------------------------------------------------------


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    ra, rb = (pl.Series(x).rank().to_numpy() for x in (a, b))
    return float(np.corrcoef(ra, rb)[0, 1])


def toxicity_comparison(messages: pl.DataFrame) -> pl.DataFrame:
    user_weeks = messages.group_by("user", "week").agg(pl.col(FACTORS + [TOX]).mean())
    rows = []
    for f, name in zip(FACTORS, FACTOR_NAMES):
        rows.append({
            "factor": name,
            "mean": messages[f].mean(), "sd": messages[f].std(),
            "rho_message": spearman(messages[f].to_numpy(), messages[TOX].to_numpy()),
            "rho_user_week": spearman(user_weeks[f].to_numpy(), user_weeks[TOX].to_numpy()),
        })
    return pl.DataFrame(rows)


def write_traits_table(comp: pl.DataFrame, path: Path) -> None:
    """The traits on every modelled user-week (mean, correlation with Toxic-BERT) for the
    thesis appendix (tab:extremist-eleven)."""
    rows = [f"{c['factor'].replace('&', r'\&')} & ${c['mean']:+.2f}$ & ${c['sd']:.2f}$ & ${c['rho_message']:.2f}$ & "
            f"${c['rho_user_week']:.2f}$ \\\\" for c in comp.iter_rows(named=True)]
    lines = [
        r"\begin{table}[htbp]", r"\centering", r"\small",
        r"\begin{tabular}{lcccc}", r"\toprule",
        r" & & & \multicolumn{2}{c}{Spearman $\rho$ with toxicity} \\", r"\cmidrule(lr){4-5}",
        r"Trait & Mean & SD & per message & per user-week \\", r"\midrule", *rows,
        r"\bottomrule", r"\end{tabular}",
        (r"\caption{"
         r"The Extremist Eleven \parencite{Lahnala2025UnifyingRadicalization}. Mean and SD: of the message scores, in standard deviations of the "
         r"posts of the extremist and control forums the factor model was fitted on. Spearman correlation with "
         r"the message's Toxic-BERT score (maximum of the six labels) and between the user-week means.}"),
        r"\label{tab:extremist-eleven}", r"\end{table}",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n")


# ---------------------------------------------------------------------------
# Step
# ---------------------------------------------------------------------------


def write_extremist_eleven(pipe: Pipeline, repo: Path, cache_dir: Path, table_path: Path,
                           min_messages: int) -> dict:
    """Step extremist_eleven: table e11_scores (post, f0..f10) and extremist_eleven_appendix.tex."""
    check_repo(repo)
    items, fa = load_items(repo), load_factor_model(repo)
    messages = modelled_messages(pipe, min_messages)
    sims = item_similarities(pipe, messages["post"], items, cache_dir)
    sim_cols = [f"s{i}" for i in range(len(items))]
    sim = sims.select(sim_cols).to_numpy()
    print(f"item similarity: mean {sim.mean():.3f} (factor model {fa['mean'].mean():.3f}), "
          f"SD {sim.std(0).mean():.3f} (model {fa['std'].mean():.3f})")
    scores = pl.DataFrame(factor_scores(sim, fa), schema=FACTORS).with_columns(sims["post"])
    del sim, sims
    scores.select("post", *FACTORS).sort("post").write_parquet(pipe.path("e11_scores"))
    comp = toxicity_comparison(messages.join(scores, on="post"))
    write_traits_table(comp, table_path)
    print(comp)
    return {"messages": scores.height, "user_weeks": messages.select("user", "week").n_unique()}
