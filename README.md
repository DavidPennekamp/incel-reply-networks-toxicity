# Reply networks and toxicity on an incel forum

Code for the master's thesis *to what extent does a user's position in the weekly reply network
relate to their toxicity?* (Jheronimus Academy of Data Science, 2026). The data come from the
incel forum incels.is. For every user and week, the pipeline measures toxicity with Toxic-BERT,
builds the weekly reply network, and tests whether the network improves predictions of a user's
toxicity beyond what the user's own features already predict.

This repository produces every number, table and figure in the thesis.

## What the code does

1. **Data collection** (manual, run once): a browser-driven crawler archives the forum's threads
   (`src/crawl_incremental.py`). A parser turns the HTML into three pseudonymised CSV files:
   posts, quotes and threads (`src/parse_forum_pseudonymized.py`). No usernames are written.
   User, thread and post ids are replaced by salted SHA3 hashes.
2. **Toxicity**: each English message gets the six Toxic-BERT scores (`unitary/toxic-bert`).
   A message's toxicity is the maximum of the six. A user's weekly toxicity is described as a
   fuzzy distribution over K = 5 toxicity levels (K = 3 and 7 as robustness checks).
   Its centroid is the user's mean toxicity in that week.
3. **Networks**: a directed reply network per week, from quotes only (user x quotes user y).
   Per user and week: centrality measures, plus dyadic edge attributes for the graph models.
4. **User features**: activity, tenure, history and interaction features per user-week.
   The text-derived features are left out of the main analysis.
5. **Models**, trained on a temporal split by weeks (70/15/15), five seeds each:

   | Label | Model | Inputs |
   |---|---|---|
   | MS1 | Training mean | none |
   | MS2 | Histogram gradient boosting (HGBT) | user features |
   | MS3 | HGBT | user features + centralities |
   | MS4 | Multilayer perceptron | user features + centralities |
   | MS5 | Graph attention network (GAT) | user features, reply graph |
   | MS6 | GAT-edge | user features, reply graph with edge attributes |
   | MS7 | HGBT, network only | centralities, user features shuffled |
   | MS8 | GAT-edge, network only | reply graph, user features shuffled |

6. **Evaluation**: seven paired comparisons (E1–E7) of a simpler model A against a richer model
   B. The primary measure is the skill score on the ranked probability score (RPS) within the
   week. A two-way cluster bootstrap over test weeks and users gives the confidence intervals.
   An equivalence test (TOST, bound 2%) separates "no difference" from "inconclusive".
   p-values are Holm-corrected.

Robustness checks rerun the same comparisons with monthly networks, a shared-thread network,
text features, features selected by mutual information, activity-only features, next week's
toxicity as the target, other minimum message counts per user-week, and other toxicity
classifiers (Gajo et al. 2023; the Extremist Eleven traits).

## Data and ethics

The scraped data are **not** in this repository and are not shared. `data/` holds only the folder
skeleton (see [`data/README.md`](data/README.md) for what goes where), and `output/` is git-ignored. The CSVs hold pseudonymised ids only. The parser reads its salts from the
`PSEUDO_SALT_{USER,THREAD,POST}` environment variables. The salts used for the thesis data
were destroyed after parsing, so the ids cannot be linked back to the forum's users. Without
the data, the code can be read but not run.

## Setup

Requirements: Linux, Python 3.12 and [uv](https://docs.astral.sh/uv/). The GPU build of PyTorch
comes from the ROCm index (AMD GPU), as set in `pyproject.toml`. On another machine, change
the `[tool.uv.sources]` entries for `torch`/`torchvision` to the matching CUDA or CPU index.

```bash
uv sync
```

The full run peaks at about 14 GB RAM.

## Running

Expected input: `data/incels_is/parquet_final/{posts,references,threads}.csv` (the parser's output)
and fastText's `lid.176.bin` in `data/models/`. [`data/README.md`](data/README.md) lists every input.

```bash
uv run python main.py                   # the main weekly analysis
nohup ./run_all.sh > /dev/null 2>&1 &   # main analysis, every robustness run, tables, report copy
```

`run_all.sh` runs the main analysis, then each robustness run, and stops at the first failure.
It writes a log and a `status.log` (exit code, wall time, peak memory per step) to
`output/logs/run_all_<date>/`. It refuses to start with uncommitted changes, so the git commit
stored with every model identifies the code. At the end it copies the tables and figures a
LaTeX report uses into `REPORT_DIR` (default `incels_report/`), if that folder exists.

Settings live in `config.toml`: time period, feature set, network type, target, toxicity
classifier, minimum messages per user-week, split, training, seeds, search grids and the
equivalence bound. Environment variables override the run settings, for example:

```bash
TIME_PERIOD=1mo uv run python main.py           # monthly networks
NETWORK=shared_thread uv run python main.py     # shared-thread network
TARGET_LEAD=1 uv run python main.py             # next week's toxicity
FEATURE_SET=text uv run python main.py          # with text features
```

Run times: about 40 minutes from scratch for the main analysis (BERT scoring, network
measures), about 13 minutes for the experiments when the earlier steps are cached. The full
`run_all.sh` takes much longer, mostly for the shared-thread network.

### Rerunning

Outputs go to `output/` (`output_root` in `config.toml`). A second run with the same settings
loads every step and trained run from that folder and only rebuilds the tables and figures.
To retrain from scratch, point `output_root` at a new, empty folder and set
`force_steps = ["ingest"]` once. That reruns every step and trains every model, about a day on
one GPU.

### Caching

The pipeline is a chain of steps, each writing parquet tables to `data/pipeline/`
(`src/pipeline_tables.py`). A step reruns only when its parameters or an upstream step change.
**Code changes are not detected**: list the step in `force_steps` (or `FORCE_STEPS=a,b`) to
rerun it and everything after it. Trained models are reused the same way: a run is loaded
instead of retrained when its stored parameters match. BERT scores are cached per message text.

## Repository layout

```
data/                   inputs (folder skeleton only, see data/README.md)
main.py                 entry point: settings, experimental design, step order
config.toml             run settings
run_all.sh              every run the thesis needs, in order
src/
  crawl_incremental.py, parse_forum_pseudonymized.py   data collection (manual)
  pipeline_tables.py    parquet tables and the step runner
  ingest.py             CSVs -> id-coded tables
  language_detection.py fastText language filter
  predict_toxicity_bert.py  Toxic-BERT scores
  gajo_toxicity.py      alternative classifier (robustness) and its test-split check
  extremist_eleven.py   Extremist Eleven message scores (trait targets)
  fuzzy_membership.py   fuzzy target, RPS and other error measures
  network_measures.py, shared_thread_network.py  networks and centralities
  edge_features.py, user_features.py             model inputs
  build_weekly_user_graphs.py, train_gat.py      graph datasets, GAT and MLP training
  experiment_runner.py  runs, paired tests, result tables
  tuning.py             hyperparameter search
  model_fit.py, model_checks.py, feature_selection.py, centrality_correlation.py
                        fit, importance, degree contrasts, mutual information, correlations
  descriptives.py, fuzzy_descriptives.py, fuzzy_pca.py, contrast_plots.py,
  network_plot.py, training_curves.py           descriptive tables and figures
```

Outputs: `output/experiments/` (one folder per run, with `predictions.parquet`,
`metrics.json`), `output/models/`, `output/tables/<period>/*.tex` and
`output/figures/<period>/*.{pdf,png}`. Every table with data and every figure in the thesis is written by
`main.py`.

## Reproducibility

- Seeds are fixed in `config.toml`. Every model is trained once per seed.
- Each run's `metrics.json` stores its parameters, the git commit, whether the working tree was
  clean, and the package versions.
- `uv.lock` pins every dependency.
- Figures carry no creation date, so a rerun gives identical PDFs.

## License

MIT, see `LICENSE`.
