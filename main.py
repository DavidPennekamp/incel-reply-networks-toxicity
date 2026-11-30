"""Pipeline: scraped CSVs -> tables -> toxicity, network measures, features -> experiments.

Every step reads only the columns it needs from parquet tables in PIPELINE_DIR and writes its own
tables (see src/pipeline_tables.py). A step is skipped when its outputs are up to date; changing
one of its parameters, or rerunning a step it depends on, reruns it. Put a step name in
FORCE_STEPS to rerun it (and everything downstream) anyway. The experiments work the same way per
run (src/experiment_runner.py): a run is only retrained when its settings or one of
EXPERIMENT_INPUTS changed, or with "experiments" in FORCE_STEPS; the tables and figures after
training are always rebuilt.

Settings are read from config.toml (CONFIG=path for another file); run_all.sh runs everything.

Time period: weekly (the main analysis). TIME_PERIOD=1mo uv run python main.py runs the same
pipeline on calendar months as a robustness check of the period: its own pipeline directory,
which reads the period-independent tables (ingest, language, BERT, ...) from the weekly one, and
its own graphs, models and outputs; no grid search (the weekly selection is reused) and only the
main K.

Feature sets: the main analysis uses user features WITHOUT anything derived from the message
text (the question is whether the network helps when the content is unknown, e.g. in encrypted
chats). FEATURE_SET=text uv run python main.py adds the text-derived features (TEXT_COLS) as a
secondary comparison, into <...>_text output folders with _text table names.
FEATURE_SET=mi uses the main (no-text) features minus those without significant mutual
information with the target on the training weeks (src/feature_selection.py), into <...>_mi
folders with _mi table names. FEATURE_SET=activity drops the reply-based INTERACTION_COLS (activity,
tenure and history only), into <...>_activity: does the network add more when the user features
share no reply edges with it? All three reuse the main weekly search and run the main K only. The MI table itself
(mutual_information.tex) is written in every weekly run.

Network: the reply network (x quotes y; the main analysis). NETWORK=shared_thread links users who
posted in the same thread in the same week instead (src/shared_thread_network.py), as a robustness
check of the network construction: only the steps network and edge_features rerun, into
data/pipeline_shared_thread/ (base: the weekly pipeline), and the GAT graphs are built from those
pairs; outputs in <...>_shared_thread folders with _shared_thread table names, the main search's
hyperparameters, main K only.

Forecast: TARGET_LEAD=1 keys each user-week's target to the user's toxicity of the NEXT week
(build_targets): the network and the features of week w, which are built as usual, predict week
w + 1. Users not in week w's network or with too few messages in week w + 1 get no target; the
last week of the training and of the validation period is dropped, so no later period's toxicity
is trained or selected on. Outputs in <...>_lag1 folders with _lag1 table names, the main search's
hyperparameters, main K only; no model checks or network plot of its own. It also writes
forecast_history: the user history's R² on the same-week test user-weeks that are or are not a
forecast target (the history is the same in both designs, only the rows differ).

Message score: Toxic-BERT's highest class probability (the main analysis). TARGET_SCORE=gajo scores
every message instead with the hate classifier of Gajo et al. (2023), rebuilt from their incel-adapted
BERT and expert labels (src/gajo_toxicity.py), as a robustness check of the toxicity measure: only
the step bert reruns, into data/pipeline_gajo/ (base: the weekly pipeline), and its P(hate) replaces
the Toxic-BERT score in the target; outputs in <...>_gajo folders with _gajo table names, the main
search's hyperparameters, main K only, no descriptives or model checks of its own.
TARGET_SCORE=extremist_eleven models each of the eleven Extremist Eleven traits (Lahnala, Varadarajan
et al. 2025) instead: the step extremist_eleven (src/extremist_eleven.py) scores every modelled
message into the weekly pipeline's e11_scores and writes extremist_eleven_appendix.tex; one run per
trait into weekly_e11/<trait>/, and e11_summary.tex.

Message threshold: MIN_MESSAGES_PER_WEEK=<N> (environment) models the user-weeks with at least N
scored messages instead of the config's min_messages_per_week, as a sensitivity run: the threshold
was a convention, and a target is the mean of n scores whose sampling noise (s²/n) adds the same
term to every model's expected error, so it shrinks the skill scores but should not change which
model wins. Outputs in <...>_nmin<N> folders with _nmin<N> table names, the main search's
hyperparameters, main K only; no descriptives, MI/centrality tables or model checks of its own.
[targets] min_messages_sensitivity lists the N's (run_all.sh, rows of robustness.tex).
"""

import os
import tomllib
from functools import partial
from pathlib import Path
from time import perf_counter

from polars import read_parquet
from torch import concat as torch_concat

from src.build_weekly_user_graphs import build_graph_datasets, build_tabular_splits
from src.contrast_plots import plot_contrasts_forest, plot_degree_contrasts
from src.descriptives import write_descriptives
from src.edge_features import EDGE_COLS, write_edge_features
from src.centrality_correlation import write_centrality_correlation
from src.feature_selection import selected_features, write_mutual_information
from src.experiment_runner import (
    build_experiments,
    paired_tests,
    print_summary,
    run_all_experiments,
    run_environment,
    write_fuzzy_results_table,
    write_fuzzy_results_table_main,
    write_paired_table,
    write_paired_table_main,
    write_results_table,
    write_robustness_table,
    write_paired_table_variants,
)
from src.experiment_runner import WITHIN, _holm, contrast_name, contrast_rank
from src.fuzzy_descriptives import write_fuzzy_descriptives
from src.fuzzy_membership import fuzzy_cols, parse_fuzzy_cols
from src.fuzzy_pca import write_fuzzy_pca
from src.ingest import ingest
from src.language_detection import write_language
from src.model_fit import forecast_history, write_forecast_history_table, write_model_fit
from src.network_plot import write_network_plot
from src.network_measures import write_network_measures
from src.pipeline_tables import Pipeline, post_events
from src.predict_toxicity_bert import migrate_text_cache, write_toxicity
from src.text_preprocessing import write_preprocessed_text
from src.training_curves import write_training_curves
from src.train_gat import train
import src.shared_thread_network as shared_thread
from src.gajo_toxicity import write_gajo_reproduction, write_gajo_toxicity
from src.extremist_eleven import EMBED_MODEL as E11_EMBED_MODEL, REPO_COMMIT as E11_COMMIT, write_extremist_eleven
from src.model_checks import degree_contrasts, feature_importance, write_degree_table, write_importance_table
from src.tuning import best_from_search, tune, write_tuning_table
from src.user_features import write_text_stats, write_user_week_features

ROOT = Path(__file__).parent

# Settings come from config.toml (or CONFIG=path); the environment variables TIME_PERIOD,
# FEATURE_SET, FORCE_STEPS ("a,b" or "") and WORK_ROOT override its [run] values (run_all.sh).
CONFIG_PATH = Path(os.environ.get("CONFIG", ROOT / "config.toml"))
with open(CONFIG_PATH, "rb") as f:
    CONFIG = tomllib.load(f)
RUN = CONFIG["run"]

# Controls
TIME_PERIOD = os.environ.get("TIME_PERIOD", RUN["time_period"])  # "1w" (main) or "1mo" (robustness)
WEEKLY = TIME_PERIOD == "1w"
FEATURE_SET = os.environ.get("FEATURE_SET", RUN["feature_set"])  # "metadata" (main), "text" or "mi"
TEXT_FEATURES = FEATURE_SET == "text"
MI_SELECTION = FEATURE_SET == "mi"  # drop user features without mutual information with y
# activity, tenure and history only: drop the reply-based INTERACTION_COLS, so the network is not
# compared with features computed from the same reply edges (robustness of E2-E5)
ACTIVITY_ONLY = FEATURE_SET == "activity"
# "reply" (main) or "shared_thread" (robustness of the network construction)
NETWORK = os.environ.get("NETWORK", RUN.get("network", "reply"))
SHARED_THREAD = NETWORK == "shared_thread"
assert not SHARED_THREAD or (WEEKLY and FEATURE_SET == "metadata"), "the shared-thread network is a variant of the main weekly analysis"
# 0: toxicity of the same week (main); 1: of the next week (forecast, build_targets)
TARGET_LEAD = int(os.environ.get("TARGET_LEAD", RUN.get("target_lead", 0)))
# "toxic_bert" (main) or "gajo" (robustness of the toxicity measure: Gajo et al. 2023 hate classifier)
TARGET_SCORE = os.environ.get("TARGET_SCORE", RUN.get("target_score", "toxic_bert"))
GAJO = TARGET_SCORE == "gajo"
# "extremist_eleven": the user-week mean of each of the eleven Extremist Eleven factor scores
# (Lahnala, Varadarajan et al. 2025) as eleven scalar targets, one run each, every condition and
# seed. The message scores are the step extremist_eleven's (src/extremist_eleven.py: every English
# message of >= 10 words of the modelled user-weeks); the user-weeks modelled are the main analysis' (at least
# MIN_MESSAGES_PER_WEEK Toxic-BERT-scored messages), a user-week without a message of >= 10 words
# gets no target. Toxic-BERT is not used for the targets, only for that selection.
E11 = TARGET_SCORE == "extremist_eleven"
E11_TRAITS = {  # target name -> factor column of e11_scores (src/extremist_eleven.py FACTOR_NAMES)
    "e11_revolutionary": "f0", "e11_radical_violent": "f1", "e11_social_dominance": "f2",
    "e11_cold_calculating": "f3", "e11_state_control": "f4", "e11_moral_detachment": "f5",
    "e11_nationalism": "f6", "e11_dogmatism": "f7", "e11_anti_capitalism": "f8",
    "e11_xenophobia": "f9", "e11_national_self_interest": "f10",
}
E11_LABELS = {
    "e11_revolutionary": "Revolutionary attitudes", "e11_radical_violent": "Radical \\& violent intent",
    "e11_social_dominance": "Social dominance orientation", "e11_cold_calculating": "Cold and calculating",
    "e11_state_control": "State control", "e11_moral_detachment": "Moral detachment",
    "e11_nationalism": "Nationalism", "e11_dogmatism": "Dogmatism", "e11_anti_capitalism": "Anti-capitalism",
    "e11_xenophobia": "Xenophobia", "e11_national_self_interest": "National self-interest",
}
# Selection: a user-week is modelled (trained / evaluated on) only with at least this many
# scored (English, non-empty) messages. Users below it stay in the graph as neighbours. The
# environment variable MIN_MESSAGES_PER_WEEK sets another threshold as a sensitivity run of the
# main weekly analysis (_nmin<N> outputs); the threshold was a convention, not derived.
MAIN_MIN_MESSAGES = CONFIG["targets"]["min_messages_per_week"]
NMIN_SENSITIVITY = CONFIG["targets"].get("min_messages_sensitivity", [])  # rows of robustness.tex
MIN_MESSAGES_PER_WEEK = int(os.environ.get("MIN_MESSAGES_PER_WEEK") or MAIN_MIN_MESSAGES)
NMIN_VARIANT = MIN_MESSAGES_PER_WEEK != MAIN_MIN_MESSAGES
assert not TARGET_LEAD or (WEEKLY and FEATURE_SET == "metadata" and not SHARED_THREAD and not GAJO), "the forecast is a variant of the main weekly analysis"
assert not GAJO or (WEEKLY and FEATURE_SET == "metadata" and not SHARED_THREAD), "the Gajo score is a variant of the main weekly analysis"
assert not NMIN_VARIANT or (WEEKLY and FEATURE_SET == "metadata" and not SHARED_THREAD and not GAJO and not TARGET_LEAD), "another message threshold is a variant of the main weekly analysis"
assert not E11 or (WEEKLY and FEATURE_SET == "metadata" and not SHARED_THREAD and not TARGET_LEAD and not NMIN_VARIANT), "the Extremist Eleven targets are a variant of the main weekly analysis"
if SHARED_THREAD:
    VARIANT = "_shared_thread"
elif TARGET_LEAD:
    VARIANT = f"_lag{TARGET_LEAD}"
elif GAJO:
    VARIANT = "_gajo"
elif E11:
    VARIANT = "_e11"
elif NMIN_VARIANT:
    VARIANT = f"_nmin{MIN_MESSAGES_PER_WEEK}"
else:
    VARIANT = {"text": "_text", "mi": "_mi", "activity": "_activity"}.get(FEATURE_SET, "")  # on the experiment folders and table names
# Where data/ and output/ live: the repository, or a scratch folder for a smoke test
WORK_ROOT = (ROOT / os.environ.get("WORK_ROOT", RUN["work_root"])).resolve()
# Where the outputs (runs, models, tables, figures, logs) go, relative to WORK_ROOT: "output", or a
# folder per full run (e.g. output/run-2026-11-12) seeded with a copy of the previous one, whose
# cached runs are then loaded instead of retrained
OUTPUT_ROOT = (WORK_ROOT / os.environ.get("OUTPUT_ROOT", RUN.get("output_root", "output"))).resolve()


def rel(path: Path) -> str:
    """A path as it goes into a step's params (its cache key): relative to WORK_ROOT, so the cached
    steps and runs stay valid when the repository is moved or unpacked elsewhere."""
    path = Path(path).resolve()
    return path.relative_to(WORK_ROOT).as_posix() if path.is_relative_to(WORK_ROOT) else str(path)

# Steps rerun anyway (dependants follow); "experiments" retrains every run
FORCE_STEPS: set[str] = set(RUN["force_steps"])
if "FORCE_STEPS" in os.environ:
    FORCE_STEPS = {step for step in os.environ["FORCE_STEPS"].split(",") if step}
# The text and MI runs come after the main weekly run, which already reran the forced pipeline
# steps; the monthly run reruns only its own (period-dependent) steps, never the shared ones.
if SHARED_THREAD:
    FORCE_STEPS &= {"network", "edge_features", "experiments"}
elif VARIANT:
    FORCE_STEPS &= {"experiments"}
elif not WEEKLY:
    FORCE_STEPS &= {"network", "edge_features", "features", "descriptives", "fuzzy_descriptives", "experiments"}
RUN_EXPERIMENTS = RUN["run_experiments"]

time_names = {"1mo": "monthly", "1w": "weekly", "1y": "yearly"}

# Data
SCRAPED_DATA_DIR = WORK_ROOT / "data/incels_is/parquet_final"
WEEKLY_PIPELINE_DIR = WORK_ROOT / "data/pipeline"
if SHARED_THREAD:
    PIPELINE_DIR = WORK_ROOT / "data/pipeline_shared_thread"
elif GAJO:
    PIPELINE_DIR = WORK_ROOT / "data/pipeline_gajo"
elif WEEKLY:
    PIPELINE_DIR = WEEKLY_PIPELINE_DIR
else:
    PIPELINE_DIR = WORK_ROOT / f"data/pipeline_{time_names[TIME_PERIOD]}"
PIPELINE_BASE = None if PIPELINE_DIR == WEEKLY_PIPELINE_DIR else WEEKLY_PIPELINE_DIR  # tables of steps not rerun come from here

# Output locations
GRAPHS_DIR = WORK_ROOT / f"data/graphs/{time_names[TIME_PERIOD]}{VARIANT if SHARED_THREAD or GAJO or E11 else ''}/fuzzy"
MODEL_DIR = OUTPUT_ROOT / f"models/{time_names[TIME_PERIOD]}{VARIANT}"
EXPERIMENT_OUTPUT_DIR = OUTPUT_ROOT / f"experiments/{time_names[TIME_PERIOD]}{VARIANT}"
TABLES_DIR = OUTPUT_ROOT / f"tables/{time_names[TIME_PERIOD]}"  # .tex, for Overleaf
FIGURES_DIR = OUTPUT_ROOT / f"figures/{time_names[TIME_PERIOD]}"

# Language detection (fastText lid.176)
# under WORK_ROOT when it has one (a run from a worktree on the repository's data), else the repository's
LANG_MODEL_PATH = next((d / "data/models/lid.176.bin" for d in (WORK_ROOT, ROOT) if (d / "data/models/lid.176.bin").exists()), ROOT / "data/models/lid.176.bin")
# A post is non-English only if fastText is >= LANG_MIN_CONFIDENCE sure AND it has
# >= LANG_MIN_WORDS words; shorter / less certain "foreign" posts are mostly English slang.
LANG_MIN_CONFIDENCE = CONFIG["language"]["min_confidence"]
LANG_MIN_WORDS = CONFIG["language"]["min_words"]

# Toxicity
toxicity_model_name = CONFIG["bert"]["model"]
BERT_CLASSES = ["toxic", "severe_toxic", "obscene", "threat", "insult", "identity_hate"]
BERT_CACHE = WEEKLY_PIPELINE_DIR / "bert_cache.parquet"  # text hash -> scores, survives reruns
OLD_BERT_CACHE = WORK_ROOT / "data/pipeline_checkpoints/bert_scores_by_text.parquet"
TEXT_BATCH_ROWS = CONFIG["bert"]["text_batch_rows"]  # rows of text in memory at once (language, BERT)
BERT_BATCH_SIZE = CONFIG["bert"]["batch_size"]  # unique texts tokenized at once
# Gajo et al. (2023) model and labelled data (downloaded once) and the fine-tuning seed (TARGET_SCORE=gajo)
GAJO_DIR = WORK_ROOT / "data/external/gajo2023"
GAJO_SEED = 42
GAJO_REPRODUCTION_SEEDS = [GAJO_SEED, 43, 44]  # the test-split check: the scoring model and two more
# Extremist Eleven (TARGET_SCORE=extremist_eleven): their repository at the checked commit
# (git clone https://github.com/humanlab/extremism) and the per-post item-similarity cache
E11_REPO = WORK_ROOT / "data/external/extremism"
E11_SIM_CACHE = WEEKLY_PIPELINE_DIR / "e11_item_similarities"

# Features / graphs
USER_COLS = [
    "intercept",
    "tenure_days",
    "nr_comments",
    "nr_posts",
    "nr_distinct_hours",
    "avg_reply_time_s",
    "circadian_entropy",
    "mean_words_per_post",
    "nr_images",
    "nr_urls",
    "nr_emoticons",
    "mean_sentence_length",
    "avg_time_to_first_reply_s",
    "avg_replies_per_comment",
    "comments_per_thread",
    "nr_comments_on_own_threads",
    "reciprocity_pct",
    "nr_comments_trend_2w",
    "nr_comments_trend_8w",
    "nr_distinct_hours_trend_2w",
    "nr_distinct_hours_trend_8w",
    "avg_reply_time_s_trend_2w",
    "avg_reply_time_s_trend_8w",
    "avg_time_to_first_reply_s_trend_2w",
    "avg_time_to_first_reply_s_trend_8w",
]
# Derived from the message text: only in the secondary analysis (FEATURE_SET=text)
TEXT_COLS = ["mean_words_per_post", "mean_sentence_length", "nr_images", "nr_urls", "nr_emoticons"]
if not TEXT_FEATURES:
    USER_COLS = [c for c in USER_COLS if c not in TEXT_COLS]

# User features computed from the reply edges around the user (the rest describe activity, tenure
# and history): the centrality reconstruction (src/centrality_correlation.py) compares the two groups
INTERACTION_COLS = [
    c for c in USER_COLS
    if c.startswith(("avg_reply_time_s", "avg_time_to_first_reply_s"))
    or c in ("avg_replies_per_comment", "nr_comments_on_own_threads", "reciprocity_pct")
]

# Centrality measures of the weekly reply graph (src/network_measures.py)
NETWORK_COLS = [
    "betweenness",
    "closeness",
    "degree",
    "density",
    "eigenvector",
    "k_core",
]



def x_configs(user_cols: list[str]) -> list[tuple[str, list[str]]]:
    return [
        ("user", user_cols),
        ("user+network", user_cols + NETWORK_COLS),
        # network only: user features shuffled over user-weeks (experiment_runner.shuffle_user_features)
        ("shuffled", user_cols),
        ("shuffled+network", user_cols + NETWORK_COLS),
    ]


X_CONFIGS = x_configs(USER_COLS)  # with MI_SELECTION, narrowed in main() once the MI is known

# Mutual information filter (src/feature_selection.py): permutation test on the training weeks
MI_SETTINGS = CONFIG["mutual_information"]

# Edge attributes per graph architecture (src/edge_features.py); a direction flag (reply edge vs
# its reverse) is always added. GAT gets only the message count, GAT-edge the dyadic attributes
# too, so HGBT user+network vs GAT tests learned structure and GAT vs GAT-edge the dyadic detail.
EDGE_CONFIGS = {
    "MLP": ["log_nr_replies"],  # ignored, but shares the GAT's cached graphs
    "GAT": ["log_nr_replies"],
    "GAT-edge": EDGE_COLS,
}
if SHARED_THREAD:  # shared-thread analogues of the reply count and the dyadic attributes
    EDGE_CONFIGS = shared_thread.EDGE_CONFIGS

# (architecture, X config) per condition: mean = predict the training mean,
# HGBT = HistGradientBoostingRegressor, MLP = GAT without message passing, GAT, GAT-edge.
CONDITIONS = [
    ("mean", "user"),
    ("HGBT", "user"),
    ("HGBT", "user+network"),
    # No-graph control: a feed-forward network on the same inputs as HGBT + centralities, trained
    # like the GAT, so MLP vs GAT is H3 (centralities vs the network itself) within one model
    # family, and HGBT vs MLP on the same inputs shows what the switch of family alone does
    ("MLP", "user+network"),
    ("GAT", "user"),
    ("GAT-edge", "user"),
]
# Network only (main analysis): everything but the network is noise. Not in the text, MI and
# activity-only runs: they change only the user features, which are all shuffled here, and keep the
# network inputs and hyperparameters, so their network-only runs would repeat the main ones with
# other noise columns (2026-11-28; the MI and activity runs had them until then).
NETWORK_ONLY_CONDITIONS = [("HGBT", "shuffled+network"), ("GAT-edge", "shuffled")]
NETWORK_ONLY = FEATURE_SET == "metadata"
if NETWORK_ONLY:
    CONDITIONS += NETWORK_ONLY_CONDITIONS
HGBT_PARAMS = CONFIG["hgbt"]  # defaults; tuned values override

# One planned contrast per hypothesis, (name, A, B) with B the richer model; only these pairs are
# tested (src/experiment_runner.paired_tests). H3 compares trees + centralities with the GAT, so a
# difference mixes message passing with the switch to a neural network; H5 (MLP with the same
# centralities vs GAT, added after the first full run, hence its name) asks H3's question within
# one family and is shown right after H3.
# The names are internal (caches); tables and figures show them as E1-E7 (experiment_runner.CONTRAST_DISPLAY).
CONTRASTS = [
    ("H1", ("mean", "user"), ("HGBT", "user")),
    ("H2", ("HGBT", "user"), ("HGBT", "user+network")),
    ("H3", ("HGBT", "user+network"), ("GAT", "user")),
    ("H5", ("MLP", "user+network"), ("GAT", "user")),
    ("H4", ("GAT", "user"), ("GAT-edge", "user")),
]
# Network only: does the network alone predict anything? Against the training mean.
if NETWORK_ONLY:
    CONTRASTS += [
        ("N1", ("mean", "user"), ("HGBT", "shuffled+network")),
        ("N2", ("mean", "user"), ("GAT-edge", "shuffled")),
    ]
# Equivalence bound of the contrasts, on the skill score 1 - RPS_B / RPS_A: 0.02, set before the
# analysis as Cohen's (1988) small effect (then f² = 0.02 on the centroid; see paired_tests).
EQUIVALENCE_BOUND = CONFIG["tests"]["equivalence_bound"]
N_BOOTSTRAP = CONFIG["tests"]["n_bootstrap"]

# Hyperparameter search (src/tuning.py): every grid point trained once (TUNING_SEED) on the
# FUZZY_SETS target, selected on the validation loss; all seeds and K's use the selected values.
# Sized for an overnight run (~1 h HGBT, ~4 h GAT on the full data); grids in config.toml.
TUNING_GRIDS = CONFIG["tuning"]["grids"]
TUNING_SEED = CONFIG["tuning"]["seed"]
# Only the main weekly analysis searches; the robustness runs (monthly, text, MI) reuse its
# selection, so they differ from it in one thing only
TUNED_SEARCH = None if WEEKLY and not VARIANT else OUTPUT_ROOT / "experiments/weekly/tuning/search.csv"

# Targets. Each Y config runs every condition into its own folders (experiments, models, graphs)
# and tables, so running one target never overwrites another's results.
# fuzzy<K>: memberships of a user-week's per-message toxicity in K triangular fuzzy sets on [0, 1]
# (src/fuzzy_membership.py); they sum to 1 per user-week and their centroid is the mean toxicity,
# so the mean target needs no models of its own: the centroid tables (model_fit_fuzzy<K>, the f²
# contrasts) cover it. FUZZY_SETS is the main K (tuning, descriptives); the others are a
# sensitivity analysis. ("mean_max_msg", ["mean_max_msg"]) still works as a Y config.
FUZZY_SETS = CONFIG["targets"]["fuzzy_sets"]
FUZZY_SET_COUNTS = CONFIG["targets"]["fuzzy_set_counts"] if WEEKLY and not VARIANT else [FUZZY_SETS]  # robustness runs: main K
Y_CONFIGS = [(f"fuzzy{k}", fuzzy_cols(k)) for k in FUZZY_SET_COUNTS]
if E11:
    Y_CONFIGS = [(name.removeprefix("e11_"), [name]) for name in E11_TRAITS]  # e.g. weekly_e11/cold_calculating/


# Training
train_ratio = CONFIG["split"]["train_ratio"]
val_ratio = CONFIG["split"]["val_ratio"]
TRAINING = CONFIG["training"]
hidden_channels = TRAINING["hidden_channels"]
attention_heads = TRAINING["attention_heads"]
dropout = TRAINING["dropout"]
lr = TRAINING["lr"]
weight_decay = TRAINING["weight_decay"]
epochs = TRAINING["epochs"]
patience = TRAINING["patience"]
batch_size = TRAINING["batch_size"]
feature_lags = TRAINING["feature_lags"]  # 0 = association (same week)
SEEDS = TRAINING["seeds"]  # every condition is trained once per seed; tables report mean (SD)
recreate_datasets = TRAINING["recreate_datasets"]
# Pipeline steps the experiments read; a run is retrained when one of them has rerun since
EXPERIMENT_INPUTS = ["ingest", "bert", "network", "edge_features", "features"]


def main():
    global USER_COLS, X_CONFIGS  # narrowed by the MI selection or FEATURE_SET=activity
    t_start = perf_counter()
    run_environment()  # the code version at the start: edits made while it runs are not in it
    for dirname in [PIPELINE_DIR, GRAPHS_DIR, MODEL_DIR]:
        dirname.mkdir(exist_ok=True, parents=True)

    pipe = Pipeline(PIPELINE_DIR, force=FORCE_STEPS, base=PIPELINE_BASE)

    pipe.step(
        "ingest",
        lambda: ingest(pipe, SCRAPED_DATA_DIR),
        outputs=[
            "posts",
            "threads",
            "references",
            "text_raw",
            "ids_users",
            "ids_threads",
            "ids_posts",
        ],
        params={"data_dir": rel(SCRAPED_DATA_DIR)},
    )
    pipe.step(
        "preprocess",
        lambda: write_preprocessed_text(pipe),
        outputs=["text_preprocessed"],
        inputs=["ingest"],
    )
    pipe.step(
        "text_stats",
        lambda: write_text_stats(pipe),
        outputs=["text_stats"],
        inputs=["ingest"],
    )
    pipe.step(
        "language",
        lambda: write_language(
            pipe,
            LANG_MODEL_PATH,
            min_confidence=LANG_MIN_CONFIDENCE,
            min_words=LANG_MIN_WORDS,
            batch_rows=TEXT_BATCH_ROWS,
        ),
        outputs=["language"],
        inputs=["ingest"],
        params={
            "model": LANG_MODEL_PATH.name,
            "min_confidence": LANG_MIN_CONFIDENCE,
            "min_words": LANG_MIN_WORDS,
        },
    )

    if not BERT_CACHE.exists() and OLD_BERT_CACHE.exists():
        print(f"Migrating BERT cache {OLD_BERT_CACHE} -> {BERT_CACHE}")
        migrate_text_cache(OLD_BERT_CACHE, BERT_CACHE)
    if GAJO:
        pipe.step(
            "bert",
            lambda: write_gajo_toxicity(pipe, GAJO_DIR, seed=GAJO_SEED, batch_rows=TEXT_BATCH_ROWS),
            outputs=["toxicity"],
            inputs=["ingest", "language"],
            params={"model": "gajo2023-hs", "seed": GAJO_SEED, "windows": {"max_len": 256, "stride": 50}},
        )
        pipe.step(
            "gajo_reproduction",
            lambda: write_gajo_reproduction(pipe, GAJO_DIR, GAJO_REPRODUCTION_SEEDS),
            outputs=["gajo_reproduction"],
            params={"model": "gajo2023-hs", "seeds": GAJO_REPRODUCTION_SEEDS, "threshold": 0.5},
        )
    else:
        pipe.step(
            "bert",
            lambda: write_toxicity(
                pipe,
                toxicity_model_name,
                BERT_CACHE,
                batch_rows=TEXT_BATCH_ROWS,
                tokenize_batch_size=BERT_BATCH_SIZE,
            ),
            outputs=["toxicity"],
            inputs=["ingest", "language"],
            params={"model": toxicity_model_name},
        )
    if SHARED_THREAD:
        # the pairs first: the centralities are computed from them
        pipe.step(
            "edge_features",
            lambda: shared_thread.write_shared_edges(pipe),
            outputs=["edge_features"],
            inputs=["ingest"],
            params={"network": shared_thread.NAME, "cols": shared_thread.SHARED_EDGE_COLS},
        )
        pipe.step(
            "network",
            lambda: shared_thread.write_shared_network(pipe),
            outputs=["node_measures", "graph_measures"],
            inputs=["edge_features"],
            params={"network": shared_thread.NAME},
        )
    else:
        pipe.step(
            "network",
            lambda: write_network_measures(pipe, every=TIME_PERIOD),
            outputs=["edges", "node_measures", "graph_measures"],
            inputs=["ingest"],
            params={"every": TIME_PERIOD},
        )
        pipe.step(
            "edge_features",
            lambda: write_edge_features(pipe, every=TIME_PERIOD),
            outputs=["edge_features"],
            inputs=["ingest"],
            params={"every": TIME_PERIOD},
        )
    pipe.step(
        "features",
        lambda: write_user_week_features(pipe, every=TIME_PERIOD),
        outputs=["user_week_features"],
        inputs=["ingest", "text_stats"],
        params={"every": TIME_PERIOD},
    )

    # the shared-thread, Gajo and n_min runs write into the weekly tables folder: no descriptives of their own
    # (shared_thread_descriptives.tex instead, below)
    if not SHARED_THREAD and not GAJO and not NMIN_VARIANT and not E11:
        pipe.step(
            "descriptives",
            lambda: write_descriptives(
                pipe,
                tables_dir=TABLES_DIR,
                figures_dir=FIGURES_DIR,
                every=TIME_PERIOD,
                min_messages=MIN_MESSAGES_PER_WEEK,
                train_ratio=train_ratio,
                val_ratio=val_ratio,
            ),
            outputs=["weekly_stats"],
            inputs=["ingest", "text_stats", "language", "bert", "network", "features"],
            params={
                "every": TIME_PERIOD,
                "min_messages": MIN_MESSAGES_PER_WEEK,
                "train_ratio": train_ratio,
                "val_ratio": val_ratio,
                "tables_dir": rel(TABLES_DIR),
                "figures_dir": rel(FIGURES_DIR),
            },
        )

        pipe.step(
            "fuzzy_descriptives",
            lambda: write_fuzzy_descriptives(
                pipe,
                n_sets=FUZZY_SETS,
                tables_dir=TABLES_DIR,
                figures_dir=FIGURES_DIR,
                min_messages=MIN_MESSAGES_PER_WEEK,
                train_ratio=train_ratio,
                val_ratio=val_ratio,
                every=TIME_PERIOD,
            ),
            outputs=["fuzzy_weekly"],
            inputs=["ingest", "bert"],
            params={
                "every": TIME_PERIOD,
                "n_sets": FUZZY_SETS,
                "min_messages": MIN_MESSAGES_PER_WEEK,
                "train_ratio": train_ratio,
                "val_ratio": val_ratio,
                "tables_dir": rel(TABLES_DIR),
                "figures_dir": rel(FIGURES_DIR),
            },
        )

    if E11:
        # Not in EXPERIMENT_INPUTS: the trait runs are not retrained when it reruns (FORCE_STEPS=experiments)
        pipe.step(
            "extremist_eleven",
            lambda: write_extremist_eleven(
                pipe, E11_REPO, E11_SIM_CACHE, TABLES_DIR / "extremist_eleven_appendix.tex",
                min_messages=MIN_MESSAGES_PER_WEEK,
            ),
            outputs=["e11_scores"],
            inputs=["ingest", "text_stats", "language", "bert"],
            params={"commit": E11_COMMIT, "embed_model": E11_EMBED_MODEL,
                    "min_messages": MIN_MESSAGES_PER_WEEK, "table": rel(TABLES_DIR / "extremist_eleven_appendix.tex")},
        )

    if RUN_EXPERIMENTS or WEEKLY:
        events = post_events(pipe).collect()
        if E11:  # each message's eleven factor scores (null: not scored, e.g. < 10 words)
            e11 = read_parquet(pipe.path("e11_scores")).rename(
                {"post": "comment_id", **{c: n for n, c in E11_TRAITS.items()}})
            events = events.join(e11, on="comment_id", how="left")
            print(f"Extremist Eleven: {e11.height:,} scored messages")
        features = read_parquet(pipe.path("user_week_features"))
    if SHARED_THREAD:
        rho = shared_thread.write_descriptives(
            events, WEEKLY_PIPELINE_DIR, pipe, TABLES_DIR / "shared_thread_descriptives.tex",
            network_cols=NETWORK_COLS, n_sets=FUZZY_SETS, min_messages=MIN_MESSAGES_PER_WEEK,
        )
        print(rho)
    elif WEEKLY and not GAJO and not NMIN_VARIANT and not E11:
        # always on the main (no-text) features, so the _mi variant and the table agree
        mi_cols = [c for c in USER_COLS if c != "intercept" and c not in TEXT_COLS]
        pipe.step(
            "mutual_information",
            lambda: write_mutual_information(
                pipe,
                events,
                features,
                user_cols=mi_cols,
                network_cols=NETWORK_COLS,
                y_cols=fuzzy_cols(FUZZY_SETS),
                build_tabular_splits_fn=build_tabular_splits,
                table_path=TABLES_DIR / "mutual_information.tex",
                train_ratio=train_ratio,
                val_ratio=val_ratio,
                min_messages=MIN_MESSAGES_PER_WEEK,
                every=TIME_PERIOD,
                **MI_SETTINGS,
            ),
            outputs=["mutual_information"],
            inputs=["ingest", "bert", "network", "features"],
            params={
                "cols": mi_cols,
                "n_sets": FUZZY_SETS,
                "min_messages": MIN_MESSAGES_PER_WEEK,
                "train_ratio": train_ratio,
                "val_ratio": val_ratio,
                **MI_SETTINGS,
            },
        )
        pipe.step(
            "centrality_correlation",
            lambda: write_centrality_correlation(
                pipe,
                events,
                features,
                network_cols=NETWORK_COLS,
                user_cols=[c for c in USER_COLS if c != "intercept"],
                interaction_cols=INTERACTION_COLS,
                y_cols=fuzzy_cols(FUZZY_SETS),
                build_tabular_splits_fn=build_tabular_splits,
                table_path=TABLES_DIR / "centrality_correlation.tex",
                train_ratio=train_ratio,
                val_ratio=val_ratio,
                min_messages=MIN_MESSAGES_PER_WEEK,
                every=TIME_PERIOD,
            ),
            outputs=["centrality_correlation", "centrality_reconstruction"],
            inputs=["ingest", "bert", "network", "features"],
            params={
                "cols": NETWORK_COLS,
                "user_cols": USER_COLS,
                "interaction_cols": INTERACTION_COLS,
                "max_rows": ["z", "weekly_rank"],
                "n_sets": FUZZY_SETS,
                "min_messages": MIN_MESSAGES_PER_WEEK,
                "train_ratio": train_ratio,
                "val_ratio": val_ratio,
            },
        )
    if MI_SELECTION:
        selected = selected_features(pipe, USER_COLS)
        print(f"MI selection: dropped {sorted(set(USER_COLS) - set(selected))}")
        USER_COLS, X_CONFIGS = selected, x_configs(selected)
    if ACTIVITY_ONLY:  # here, after the steps above, so the MI and centrality tables keep all features
        USER_COLS = [c for c in USER_COLS if c not in INTERACTION_COLS]
        print(f"Activity only: dropped {INTERACTION_COLS}")
        X_CONFIGS = x_configs(USER_COLS)

    if RUN_EXPERIMENTS:
        hyperparams = tune_hyperparams(events, features, pipe)
        for y_name, y_cols in Y_CONFIGS:
            run_target(events, features, pipe, y_name, y_cols, hyperparams)
        if WEEKLY and not VARIANT:
            write_robustness(f"fuzzy{FUZZY_SETS}")
        if E11:
            write_e11_summary()

    print(f"Done! Finished in {perf_counter() - t_start:.2f}s")


def write_robustness(y_name: str) -> None:
    """One appendix table with the experiments of every robustness analysis, from the paired tests
    of the runs already on disk: the other K's and the main run here, the monthly, text and MI
    runs from their own main.py calls (run those first). The shared-thread run is one too."""
    root = OUTPUT_ROOT / "experiments"
    variants = [  # grouped as in the Experiments chapter: network, inputs, target; None draws a rule
        (rf"Main analysis ($K = {FUZZY_SETS}$)", root / f"weekly/{y_name}"),
        None,
        ("Monthly networks", root / f"monthly/{y_name}"),
        ("Shared-thread network", root / f"weekly_shared_thread/{y_name}"),
        None,
        ("Features selected by MI", root / f"weekly_mi/{y_name}"),
        ("With text features", root / f"weekly_text/{y_name}"),
        ("Activity, tenure, history only", root / f"weekly_activity/{y_name}"),
        None,
        *[(f"$K = {k}$ fuzzy sets", root / f"weekly/fuzzy{k}") for k in FUZZY_SET_COUNTS if k != FUZZY_SETS],
        *[(rf"$n_{{\min}} = {n}$ messages", root / f"weekly_nmin{n}/{y_name}") for n in NMIN_SENSITIVITY],
        (r"Gajo et al.\ hate score", root / f"weekly_gajo/{y_name}"),
        ("Next week's toxicity", root / f"weekly_lag1/{y_name}"),
    ]
    write_robustness_table([v and (v[0], v[1] / "paired_tests.csv") for v in variants],
                           TABLES_DIR / "robustness.tex", label="tab:robustness")
    # the full tests of the message thresholds in one appendix table (2026-11-29; was one per threshold)
    write_paired_table_variants(
        [(rf"$n_{{\min}} = {n}$", root / f"weekly_nmin{n}/{y_name}/paired_tests.csv") for n in NMIN_SENSITIVITY],
        TABLES_DIR / f"paired_tests_{y_name}_nmin.tex", label=f"tab:paired-tests-{y_name}-nmin",
        what=rf"with other message thresholds ($K = {FUZZY_SETS}$). $n_{{\min}}$: user-weeks with at least that many scored messages are modelled (main analysis: {MAIN_MIN_MESSAGES}); $n$: test user-weeks",
        main_label=f"tab:paired-tests-{y_name}-main",
    )


def write_e11_summary() -> None:
    """The experiments E1-E7 for every Extremist Eleven trait in one table (e11_summary.tex/.csv),
    from the traits' paired_tests.csv: the within-week MSE skill score of B over A in percent with
    its 95% CI, and the outcome. Each trait's own tests are Holm-corrected within the trait (7
    contrasts x 2 measures, as every run); the csv adds p_diff/p_tost Holm-corrected over all
    eleven traits as well (outcome_all, the table's marker), since eleven traits give eleven chances."""
    import polars as pl

    rows = []
    for name in E11_TRAITS:
        path = EXPERIMENT_OUTPUT_DIR / name.removeprefix("e11_") / "paired_tests.csv"
        if path.exists():
            rows.append(pl.read_csv(path).filter(pl.col("statistic") == "skill")
                        .with_columns(pl.lit(name).alias("trait")))
    if not rows:
        return
    t = pl.concat(rows, how="diagonal_relaxed")
    t = t.with_columns(pl.Series("p_diff_holm_all", _holm(t["p_diff"].to_list())),
                       pl.Series("p_tost_holm_all", _holm(t["p_tost"].to_list())))
    diff, eq = pl.col("p_diff_holm_all") < 0.05, pl.col("p_tost_holm_all") < 0.05
    t = t.with_columns(pl.when(diff & eq).then(pl.lit("trivial")).when(diff).then(pl.lit("different"))
                       .when(eq).then(pl.lit("equivalent")).otherwise(pl.lit("inconclusive")).alias("outcome_all"))
    t.write_csv(EXPERIMENT_OUTPUT_DIR / "e11_summary.csv")
    w = t.filter(pl.col("measure") == WITHIN)
    contrasts = sorted(w["contrast"].unique().to_list(), key=contrast_rank)
    # the cells of the robustness table: marker and a shade per verdict, +0.0 not -0.0 (2026-11-29)
    from src.experiment_runner import _n_experiments as _n_words, verdict_cell as cell

    def row(frame: pl.DataFrame, c: str) -> dict | None:
        f = frame.filter(pl.col("contrast") == c)
        return f.row(0, named=True) if f.height else None

    lines = [r"\begin{table}[htbp]", r"\centering", r"\footnotesize", r"\setlength{\tabcolsep}{3pt}",
             rf"\begin{{tabular}}{{l{'c' * len(contrasts)}}}", r"\toprule",
             "Trait & " + " & ".join(contrast_name(c) for c in contrasts) + r" \\", r"\midrule"]
    for name in E11_TRAITS:
        tw = w.filter(pl.col("trait") == name)
        lines.append(f"{E11_LABELS[name]} & " + " & ".join(cell(row(tw, c), "outcome_all") for c in contrasts) + r" \\[2pt]")
    main_tests = OUTPUT_ROOT / f"experiments/weekly/fuzzy{FUZZY_SETS}/paired_tests.csv"
    n_main = 0
    if main_tests.exists():  # reference: the main analysis (RPS of the toxicity profile, its own Holm family)
        m = pl.read_csv(main_tests).filter(pl.col("statistic") == "skill")
        n_main = m.height  # its Holm family: both measures
        m = m.filter(pl.col("measure") == WITHIN)
        lines += [r"\midrule", "Toxicity (main analysis) & "
                  + " & ".join(cell(row(m, c), "outcome") for c in contrasts) + r" \\[2pt]"]
    lines += [r"\bottomrule", r"\end{tabular}",
              # 2026-11-30: shortened as in the report (Overleaf)
              (rf"\caption{{The {_n_words(len(contrasts))} experiments for each Extremist Eleven trait. "
               r"Skill score in percent, with 95\% CI. $^{*}$ improves, $^{\circ}$ negligible, $^{?}$ inconclusive, no mark: no difference."
               + (r" Last row: the main analysis on the RPS of the toxicity profile." if n_main else "") + "}"),
              r"\label{tab:extremist-eleven-experiments}", r"\end{table}"]
    (TABLES_DIR / "e11_summary.tex").write_text("\n".join(lines) + "\n")
    print(w.select("trait", "contrast", "effect", "ci_low", "ci_high", "outcome", "outcome_all"))


def experiment_kwargs(pipe: Pipeline, features) -> dict:
    """run_experiment keyword arguments shared by the search and the main runs."""
    return dict(
        graphs_dir=GRAPHS_DIR,
        metrics_path=pipe.path("node_measures"),
        edge_features_path=pipe.path("edge_features"),
        hidden_channels=hidden_channels,
        attention_heads=attention_heads,
        dropout=dropout,
        lr=lr,
        weight_decay=weight_decay,
        epochs=epochs,
        patience=patience,
        batch_size=batch_size,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        min_messages=MIN_MESSAGES_PER_WEEK,
        every=TIME_PERIOD,
        upstream={step: pipe.manifest(step)["finished_at"] for step in EXPERIMENT_INPUTS},
        force="experiments" in FORCE_STEPS,
        build_graph_datasets_fn=partial(
            shared_thread.shared_graph_datasets if SHARED_THREAD else build_graph_datasets, target_lead=TARGET_LEAD
        ),
        build_tabular_splits_fn=partial(build_tabular_splits, target_lead=TARGET_LEAD),
        target_lead=TARGET_LEAD,  # in the run names (lag_1) and run_params
        train_fn=train,
        torch_concat_fn=torch_concat,
        features=features,
    )


def tune_hyperparams(events, features, pipe: Pipeline) -> dict:
    """Grid search on the validation weeks of the FUZZY_SETS target; writes tuning.tex. With
    TUNED_SEARCH (the robustness runs), the selection of the main weekly search instead. The network-only
    conditions are not tuned: they use the selection of their unshuffled counterpart."""
    if TUNED_SEARCH is not None:
        best = best_from_search(TUNED_SEARCH, TUNING_GRIDS, HGBT_PARAMS)
        print(f"Hyperparameters from {TUNED_SEARCH}:", best)
        return with_network_only(best)
    y_name = f"fuzzy{FUZZY_SETS}"
    tuned = [c for c in CONDITIONS if c not in NETWORK_ONLY_CONDITIONS]
    best, search = tune(
        events,
        build_experiments([(y_name, fuzzy_cols(FUZZY_SETS))], X_CONFIGS, tuned, EDGE_CONFIGS),
        TUNING_GRIDS,
        tuning_dir=EXPERIMENT_OUTPUT_DIR / "tuning",
        lag=feature_lags[0],
        seed=TUNING_SEED,
        hgbt_params=HGBT_PARAMS,
        **experiment_kwargs(pipe, features),
    )
    search.write_csv(EXPERIMENT_OUTPUT_DIR / "tuning" / "search.csv")
    write_tuning_table(search, best, TUNING_GRIDS, TABLES_DIR / f"tuning{VARIANT}.tex",
                       label=f"tab:tuning{VARIANT.replace('_', '-')}")
    print("Selected hyperparameters:", best)
    return with_network_only(best)


def with_network_only(best: dict) -> dict:
    """The network-only conditions get the hyperparameters of their unshuffled counterpart."""
    return best | {
        (arch, x_name): best[(arch, x_name.replace("shuffled", "user"))]
        for arch, x_name in NETWORK_ONLY_CONDITIONS
        if (arch, x_name.replace("shuffled", "user")) in best
    }


def run_target(
    events, features, pipe: Pipeline, y_name: str, y_cols: list[str], hyperparams: dict | None = None
) -> None:
    """All conditions × seeds for one target, then its result and paired-test tables.
    Outputs go to <experiments>/<y_name>/ and <models>/<y_name>/; tables of mean_max_msg keep
    their names, other targets get a _<y_name> suffix."""
    output_dir = EXPERIMENT_OUTPUT_DIR / y_name
    extra = ("" if WEEKLY else f"_{time_names[TIME_PERIOD]}") + VARIANT  # on file names and labels
    suffix = ("" if y_name == "mean_max_msg" else f"_{y_name}") + extra
    tag = suffix.replace("_", "-")
    n_sets = parse_fuzzy_cols(y_cols)
    results = run_all_experiments(
        events,
        build_experiments([(y_name, y_cols)], X_CONFIGS, CONDITIONS, EDGE_CONFIGS),
        lags=feature_lags,
        seeds=SEEDS,
        model_dir=MODEL_DIR / y_name,
        output_dir=output_dir,
        recreate_datasets=recreate_datasets,
        hgbt_params=HGBT_PARAMS,
        hyperparams=hyperparams,
        **experiment_kwargs(pipe, features),
    )
    print_summary(output_dir)
    if n_sets:
        write_fuzzy_results_table(
            results,
            TABLES_DIR / f"model_results{suffix}.tex",
            n_sets=n_sets,
            n_test=results[0]["n"],
            period="week" if WEEKLY else "month",
            label=f"tab:model-results{tag}",
            output_dir=output_dir,
        )
    else:
        write_results_table(
            results, TABLES_DIR / f"model_results{suffix}.tex", n_test=results[0]["n"]
        )
    tests = paired_tests(results, output_dir, CONTRASTS, equivalence_bound=EQUIVALENCE_BOUND, n_bootstrap=N_BOOTSTRAP)
    tests.write_csv(output_dir / "paired_tests.csv")
    write_paired_table(
        tests, TABLES_DIR / f"paired_tests{suffix}.tex", n_sets=n_sets, period="week" if WEEKLY else "month",
        label=f"tab:paired-tests{tag}",
    )
    if n_sets:
        write_paired_table_main(
            tests, TABLES_DIR / f"paired_tests{suffix}_main.tex", period="week" if WEEKLY else "month",
            label=f"tab:paired-tests{tag}-main", full_label=f"tab:paired-tests{tag}",
        )
        write_fuzzy_results_table_main(
            results, TABLES_DIR / f"model_results{suffix}_main.tex", n_sets=n_sets, n_test=results[0]["n"],
            label=f"tab:model-results{tag}-main", output_dir=output_dir, period="week" if WEEKLY else "month",
        )
        plot_contrasts_forest(tests, FIGURES_DIR / f"contrasts_forest{suffix}", bound=EQUIVALENCE_BOUND,
                              period="week" if WEEKLY else "month")
    # model_fit's references (user history, noise ceiling) are for mean toxicity: the centroid;
    # n_sets adds the RPS of the profiles. Not for the Extremist Eleven traits: its references are toxicity's.
    if not E11:
        write_model_fit(
            pipe,
            results,
            output_dir,
            figures_dir=FIGURES_DIR,
            tables_dir=TABLES_DIR,
            min_messages=MIN_MESSAGES_PER_WEEK,
            dims=["centroid"] if n_sets else None,
            name_suffix=suffix,
            every=TIME_PERIOD,
            n_sets=n_sets,
            target_lead=TARGET_LEAD,
        )
    if TARGET_LEAD:
        # the user history's fit in the forecast against the same-week analysis on the same rows
        # (needs the main weekly run on disk: run_all.sh runs it first)
        write_forecast_history_table(
            forecast_history(pipe, OUTPUT_ROOT / f"experiments/weekly/{y_name}", output_dir,
                             min_messages=MIN_MESSAGES_PER_WEEK, target_lead=TARGET_LEAD, n_sets=n_sets),
            TABLES_DIR / f"forecast_history{suffix}.tex", label=f"tab:forecast-history{tag}",
        )
    if n_sets:
        write_fuzzy_pca(
            pipe,
            results,
            output_dir,
            n_sets=n_sets,
            figures_dir=FIGURES_DIR,
            tables_dir=TABLES_DIR,
            min_messages=MIN_MESSAGES_PER_WEEK,
            train_ratio=train_ratio,
            val_ratio=val_ratio,
            events=events,
            every=TIME_PERIOD,
            name_suffix=extra,
        )
        write_training_curves(output_dir, y_name, FIGURES_DIR, name_suffix=extra)
    # the network plot and the model checks rebuild same-week, reply-network data: main analysis only
    if n_sets == FUZZY_SETS and not SHARED_THREAD and not TARGET_LEAD and not GAJO and not NMIN_VARIANT:
        write_network_plot(output_dir, pipe.path("edges"), FIGURES_DIR, y_name, name_suffix=extra,
                           period="week" if WEEKLY else "month")
        run_model_checks(events, features, pipe, results, output_dir, y_name, suffix)


def run_model_checks(events, features, pipe: Pipeline, results, output_dir: Path, y_name: str, suffix: str) -> None:
    """Checks beyond the planned contrasts (src/model_checks.py), for the main target only: the
    contrasts within degree bands and the permutation importance of every input."""
    period = "week" if WEEKLY else "month"
    tag = suffix.replace("_", "-")
    degree = degree_contrasts(results, output_dir, CONTRASTS, metrics_path=pipe.path("node_measures"), n_bootstrap=N_BOOTSTRAP)
    degree.write_csv(output_dir / "degree_contrasts.csv")
    write_degree_table(degree, TABLES_DIR / f"degree_contrasts{suffix}.tex", period=period,
                       label=f"tab:degree-contrasts{tag}")
    plot_degree_contrasts(degree, FIGURES_DIR / f"degree_contrasts{suffix}", bound=EQUIVALENCE_BOUND, period=period)
    shared = dict(
        df=events,
        features=features,
        metrics_path=pipe.path("node_measures"),
        feature_lag=feature_lags[0],
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        min_messages=MIN_MESSAGES_PER_WEEK,
        every=TIME_PERIOD,
    )
    importance = feature_importance(
        results,
        output_dir,
        model_dir=MODEL_DIR / y_name,
        metric_cols=NETWORK_COLS,
        splits_kwargs=shared,
        graph_kwargs={**shared, "graphs_dir": GRAPHS_DIR, "edge_features_path": pipe.path("edge_features")},
        build_tabular_splits_fn=build_tabular_splits,
        build_graph_datasets_fn=build_graph_datasets,
    )
    importance.write_csv(output_dir / "importance.csv")
    write_importance_table(importance, TABLES_DIR / f"importance{suffix}.tex", centrality_cols=NETWORK_COLS,
                           period=period, label=f"tab:importance{tag}")


if __name__ == "__main__":
    main()
