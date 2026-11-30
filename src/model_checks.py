"""Checks of the trained models that a reviewer may ask for, beyond the planned contrasts.

1. Degree bands (degree_contrasts): the planned contrasts within quartiles of the test
   user-weeks' degree. If the network carried information, it should show for well-connected
   users, whose neighbourhood is informative, more than for users with one or two replies.
   Exploratory: CIs per band (same two-way bootstrap), no tests, so no multiplicity correction.

2. Permutation importance (feature_importance): the loss in test fit when one input is shuffled:
   for fuzzy targets in RPS skill within the week, (RPS_shuffled - RPS) / RPS of predicting each
   week's mean profile, both on the week-centred residuals (2026-11-19, as model_fit; 2026-11-18: on
   all errors against the training mean; before: R² of the centroid), else in R², for the trained models of every seed (Breiman 2001;
   Fisher et al. 2019). Shuffled WITHIN a week, so the importance does not pick up the level
   shift between periods, and n_repeats times per seed. Inputs:
   - HGBT: every feature; the centrality measures also jointly, because correlated features
     share their importance when shuffled one at a time (Strobl et al. 2008).
   - GAT / GAT-edge: every node feature (shuffled over the real nodes of the week), every
     edge attribute of GAT-edge (shuffled over the week's edges), and the network itself:
     "neighbours rewired" shuffles who replied to whom within the week (each user keeps their
     number of replies sent and received, and each edge its attributes); "no edges" removes all
     edges. If the GAT used the network, rewiring should cost fit.
   - MLP (added 2026-11-25; the E4 control, same inputs as HGBT user + network): every node
     feature and the centralities jointly, shuffled over the real nodes of the week as for the
     GAT; it ignores the edges, so it has no network rows. Cached apart from the other models,
     so adding it left their cached importance valid.
   Importance is descriptive (no tests); the mean and SD are over seeds and repeats.

Results are cached in <output_dir>/model_checks/, keyed by the runs' predictions, so a rerun
with up-to-date runs only rebuilds the tables.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl

from src.experiment_runner import (
    CONDITION_KEY,
    WITHIN,
    _fmt_int,
    group_by_condition,
    paired_tests,
    contrast_name,
    contrast_rank,
    short_label,
    CONTRAST_ADDS,
    _wrap,
)
from src.fuzzy_membership import centroid, parse_fuzzy_cols, per_row_rps_within

KEYS = ["timestamp", "user"]
CENTRALITY_GROUP = "All centrality measures (jointly)"
# Display names in the importance table, as in the report's tables of user features and centralities
INPUT_NAMES = {
    "nr_comments": "Messages",
    "nr_posts": "Threads started",
    "comments_per_thread": "Messages per thread",
    "nr_distinct_hours": "Distinct hours",
    "circadian_entropy": "Circadian entropy",
    "tenure_days": "Tenure",
    "avg_reply_time_s": "Reply time",
    "avg_time_to_first_reply_s": "Time to first reply",
    "avg_replies_per_comment": "Replies per message",
    "nr_comments_on_own_threads": "Messages in own threads",
    "reciprocity_pct": "Reciprocity",
    **{f"{col}_trend_{w}": f"{name}, past {w[:-1]} weeks" for w in ("2w", "8w") for col, name in (
        ("nr_comments", "Messages"), ("nr_distinct_hours", "Distinct hours"), ("avg_reply_time_s", "Reply time"),
        ("avg_time_to_first_reply_s", "Time to first reply"))},
    "mean_words_per_post": "Words per message",
    "mean_sentence_length": "Sentence length",
    "nr_images": "Images",
    "nr_urls": "Links",
    "nr_emoticons": "Emoticons",
    "betweenness": "Betweenness",
    "closeness": "Closeness",
    "degree": "Degree",
    "density": "Density",
    "eigenvector": "Eigenvector",
    "k_core": "$k$-core",  # 2026-11-29: as in the centrality tables (was "Core number")
    "log_nr_replies": "Replies to the partner",
    "latency_rel": "Relative reply latency",
    "balance": "Balance of the exchange",
    "log_tie_age_weeks": "Age of the tie",
    "log_prior_msgs_2w": "Pair's messages, past 2 weeks",
    "log_prior_msgs_8w": "Pair's messages, past 8 weeks",
    "share_in_parent_threads": "Share in the partner's threads",
}
REWIRED, NO_EDGES = "Neighbours rewired", "No edges"
# Heat shading of the importance table: xcolor colour and the largest tint (percent of the colour)
HEAT_COLOUR, HEAT_MAX = "orange", 40


# ---------------------------------------------------------------------------
# Cache
# ---------------------------------------------------------------------------
def _signature(results: list[dict], output_dir: Path, **settings) -> dict:
    """What the checks depend on: each run's predictions file (its mtime changes on retraining), in
    whole seconds, since zip keeps no fractions and an unzipped copy should still find the cache."""
    runs = {r["run_name"]: int((Path(output_dir) / r["run_name"] / "predictions.parquet").stat().st_mtime) for r in results}
    return json.loads(json.dumps({"runs": runs, **settings}, default=str))


def _cached(path: Path, signature: dict, compute) -> pl.DataFrame:
    meta = path.with_suffix(".json")
    if path.exists() and meta.exists() and json.loads(meta.read_text()) == signature:
        return pl.read_parquet(path)
    frame = compute()
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.write_parquet(path)
    meta.write_text(json.dumps(signature, indent=2))
    return frame


# ---------------------------------------------------------------------------
# 1. Contrasts by degree
# ---------------------------------------------------------------------------
def degree_bands(results: list[dict], output_dir: Path, metrics_path: Path, n_bands: int = 4) -> pl.DataFrame:
    """(timestamp, user, degree, band) of the test user-weeks; bands are degree quantiles of
    the test set (users without a reply edge that week have degree 0)."""
    keys = pl.read_parquet(Path(output_dir) / results[0]["run_name"] / "predictions.parquet", columns=KEYS)
    degree = pl.read_parquet(metrics_path, columns=[*KEYS, "degree"]).with_columns(pl.col("user").cast(pl.UInt32))
    frame = keys.join(degree, on=KEYS, how="left").with_columns(pl.col("degree").fill_null(0))
    edges = np.quantile(frame["degree"].to_numpy(), np.linspace(0, 1, n_bands + 1)[1:-1])
    bands = np.searchsorted(edges, frame["degree"].to_numpy(), side="left")
    return frame.with_columns(pl.Series("band", bands))


def degree_contrasts(
    results: list[dict], output_dir: Path, contrasts: list, *, metrics_path: Path, n_bands: int = 4, **kwargs
) -> pl.DataFrame:
    """The primary contrast (skill, ΔR²) of every planned contrast within each degree band."""

    def compute():
        bands = degree_bands(results, output_dir, metrics_path, n_bands)
        out = []
        for band, part in bands.group_by("band", maintain_order=True):
            tests = paired_tests(results, output_dir, contrasts, rows=part, **kwargs).filter(pl.col("statistic") == "skill")
            out.append(tests.with_columns(
                pl.lit(int(band[0])).alias("band"),
                pl.lit(int(part["degree"].min())).alias("degree_min"),
                pl.lit(int(part["degree"].max())).alias("degree_max"),
            ))
        return pl.concat(out).sort("band", "contrast")

    signature = _signature(
        results, output_dir, check="degree", measures=["RPS", WITHIN], statistic="skill", n_bands=n_bands, metrics=metrics_path, **kwargs
    )
    return _cached(Path(output_dir) / "model_checks" / "degree_contrasts.parquet", signature, compute)


def write_degree_table(tests: pl.DataFrame, path: Path | str, *, period: str = "week", label: str = "tab:degree-contrasts") -> None:
    """Skill within the period (WITHIN) of every contrast per degree band, in percent: rows are the
    experiments, columns the bands, as in the degree figure (since 2026-11-22; before, both measures
    in long format and fractions). Each cell is the skill over its 95% CI (2026-11-29: the layout of
    the robustness and Extremist Eleven tables), the skill in bold where the CI excludes 0."""
    within = tests.filter(pl.col("measure") == WITHIN)
    bands = within.select("band", "degree_min", "degree_max", "n").unique("band").sort("band")
    degree = lambda r: f"{r['degree_min']}" if r["degree_min"] == r["degree_max"] else f"{r['degree_min']}--{r['degree_max']}"
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\small",
        r"\setlength{\tabcolsep}{4pt}",
        r"\begin{tabular}{ll" + "c" * bands.height + "}",
        r"\toprule",
        " & & " + " & ".join(f"Q{i + 1}: {degree(r)}" for i, r in enumerate(bands.iter_rows(named=True))) + r" \\",
        " & Adds & " + " & ".join(rf"$n = {_fmt_int(r['n'])}$" for r in bands.iter_rows(named=True)) + r" \\",
        r"\midrule",
    ]

    def cell(r: dict) -> str:
        skill = f"{round(100 * r['effect'], 1) + 0.0:+.1f}"  # no -0.0
        if r["ci_low"] > 0 or r["ci_high"] < 0:  # the CI excludes 0
            skill = rf"\mathbf{{{skill}}}"
        return rf"\shortstack{{${skill}$\\ \scriptsize $[{100 * r['ci_low']:.1f}, {100 * r['ci_high']:.1f}]$}}"

    for contrast in sorted(within["contrast"].unique().to_list(), key=contrast_rank):
        name = contrast_name(contrast)
        part = {r["band"]: r for r in within.filter(pl.col("contrast") == contrast).iter_rows(named=True)}
        cells = " & ".join(cell(part[b]) for b in bands["band"])
        lines.append(f"{name} & {CONTRAST_ADDS.get(name, '').replace('learned network', 'learned')} & {cells} \\\\[5pt]")
    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        rf"\caption{{The experiments within quartiles of degree (Q1--Q4: number of distinct users a user exchanged"
        rf" replies with in the {period}; degree 0: no reply edge; $n$: test user-{period}s). Skill score within the {period} on the RPS, in percent of the"
        rf" simpler model setting's error (bold: the CI excludes 0), computed within the quartile (errors minus each model's mean error in the"
        rf" quartile and {period}), with 95\% CIs. Exploratory: no tests."
        rf" {CONDITION_KEY}}}",
        rf"\label{{{label}}}",
        r"\end{table}",
    ]
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text("\n".join(lines) + "\n")


# ---------------------------------------------------------------------------
# 2. Permutation importance
# ---------------------------------------------------------------------------
def _shuffle_within(groups: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """A permutation of the row indices that only moves rows within their group."""
    order = np.arange(len(groups))
    for g in np.unique(groups):
        idx = np.flatnonzero(groups == g)
        order[idx] = rng.permutation(idx)
    return order


def _tabular_importance(results, *, metric_cols, n_repeats, seed, splits_kwargs, build_tabular_splits_fn, model_dir):
    import joblib

    rows = []
    for label, runs in group_by_condition(results).items():
        exp = runs[0]["experiment"]
        if exp["architecture"] != "HGBT" or exp["x_name"].startswith("shuffled"):  # network only: noise inputs
            continue
        n_sets = parse_fuzzy_cols(exp["y_cols"])
        splits = build_tabular_splits_fn(node_cols=exp["node_cols"], y_cols=exp["y_cols"], **splits_kwargs)
        x, y, keys = splits.test
        y_c = centroid(y) if n_sets else y[:, 0]
        weeks = keys["timestamp"].rank("dense").to_numpy()
        week = weeks.astype(np.int64) - 1
        if n_sets:  # RPS within the week of a constant: the reference of the within-week skill score
            reference = float(per_row_rps_within(y, np.broadcast_to(y.mean(0), y.shape), week).mean())
        names = exp["node_cols"]
        groups = {n: [i] for i, n in enumerate(names) if n != "intercept"}
        central = [i for i, n in enumerate(names) if n in metric_cols]
        if central:
            groups[CENTRALITY_GROUP] = central
        for r in runs:
            model = joblib.load(Path(model_dir) / f"{r['run_name']}-best.joblib")

            def predict(x_):
                if n_sets:
                    p = np.zeros((len(x_), n_sets))
                    p[:, model.classes_] = model.predict_proba(x_)
                    return p
                return np.column_stack([m.predict(x_) for m in model])[:, 0]

            def error(pred):  # RPS of the profile within the week, or the squared error of the target
                return float(per_row_rps_within(y, pred, week).mean()) if n_sets else float(((pred - y_c) ** 2).mean())

            scale = reference if n_sets else y_c.var()
            base = error(predict(x))
            rng = np.random.default_rng(seed + r["seed"])
            for name, cols in groups.items():
                for rep in range(n_repeats):
                    x_perm = x.copy()
                    x_perm[:, cols] = x[_shuffle_within(weeks, rng)][:, cols]  # one shared shuffle
                    loss = error(predict(x_perm)) - base
                    rows.append({"condition": label, "feature": name, "seed": r["seed"], "repeat": rep,
                                 "loss": float(loss / scale)})
    return rows


def _graph_importance(results, *, metric_cols, n_repeats, seed, graph_kwargs, build_graph_datasets_fn, model_dir):
    import torch
    from torch_geometric.data import Data

    from torch_geometric.loader import DataLoader

    from src.train_gat import MLP, _predict, load_gat

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows = []
    for label, runs in group_by_condition(results).items():
        exp = runs[0]["experiment"]
        if exp["architecture"] not in ("GAT", "GAT-edge", "MLP") or exp["x_name"].startswith("shuffled"):
            continue
        graph = exp["architecture"] != "MLP"  # the MLP ignores the edges: no network rows
        n_sets = parse_fuzzy_cols(exp["y_cols"])
        (ds_train, _, ds_test), _ = build_graph_datasets_fn(
            node_cols=exp["node_cols"], y_cols=exp["y_cols"], edge_cols=exp["edge_cols"],
            root=graph_kwargs["graphs_dir"] / exp["y_name"],
            **{k: v for k, v in graph_kwargs.items() if k != "graphs_dir"},
        )
        graphs = [g for g in ds_test]
        y = torch.cat([g.y[g.node_mask] for g in graphs]).numpy()
        y_c = centroid(y) if n_sets else y[:, 0]
        week = np.repeat(np.arange(len(graphs)), [int(g.node_mask.sum()) for g in graphs])  # one graph per week
        if n_sets:  # RPS within the week of a constant: the reference of the within-week skill score
            scale = float(per_row_rps_within(y, np.broadcast_to(y.mean(0), y.shape), week).mean())
        else:
            scale = float(y_c.var())
        groups = {n: [j] for j, n in enumerate(exp["node_cols"]) if n != "intercept"}
        central = [j for j, n in enumerate(exp["node_cols"]) if n in metric_cols]
        if central:  # jointly too, as in HGBT
            groups[CENTRALITY_GROUP] = central
        for r in runs:
            params = json.loads((Path(r["_dir"]) / "metrics.json").read_text())["params"]
            path = Path(model_dir) / f"{r['run_name']}-best.pt"
            if graph:
                model = load_gat(
                    path, graphs[0].x.shape[1], graphs[0].y.shape[1],
                    hidden_channels=params["hidden_channels"], attention_heads=params["attention_heads"],
                    dropout=params["dropout"], distribution=bool(n_sets), edge_dim=graphs[0].edge_attr.shape[1],
                )
            else:
                model = MLP(graphs[0].x.shape[1], graphs[0].y.shape[1], hidden_channels=params["hidden_channels"],
                            dropout=params["dropout"], distribution=bool(n_sets))
                model.load_state_dict(torch.load(path, weights_only=True))
                model.eval()
            model = model.to(device)

            def r2_loss(variant: list[Data], base: float | None = None) -> float:
                """The error (RPS, or squared error), or with base its loss in fit (skill or R²)."""
                pred = _predict(model, DataLoader(variant, batch_size=32)).numpy()
                err = float(per_row_rps_within(y, pred, week).mean()) if n_sets else float(((pred[:, 0] - y_c) ** 2).mean())
                return err if base is None else (err - base) / scale

            base = r2_loss(graphs)
            rng = np.random.default_rng(seed + r["seed"])

            def record(name, value, rep=0):
                rows.append({"condition": label, "feature": name, "seed": r["seed"], "repeat": rep, "loss": value})

            if graph:
                record(NO_EDGES, r2_loss([
                    Data(**{**g.to_dict(), "edge_index": g.edge_index[:, :0], "edge_attr": g.edge_attr[:0]}) for g in graphs
                ], base))
            for rep in range(n_repeats):
                if graph:
                    rewired = []
                    for g in graphs:
                        n = g.edge_index.shape[1] // 2  # reply edges, then their reverses
                        src, dst = g.edge_index[0, :n], g.edge_index[1, :n][torch.from_numpy(rng.permutation(n))]
                        ei = torch.stack([torch.cat([src, dst]), torch.cat([dst, src])])
                        rewired.append(Data(**{**g.to_dict(), "edge_index": ei}))
                    record(REWIRED, r2_loss(rewired, base), rep)
                for name, cols in groups.items():
                    variant = []
                    for g in graphs:
                        real = torch.nonzero(g.x.abs().sum(1) > 0).flatten()  # virtual parents have zero features
                        x = g.x.clone()
                        x[real[:, None], cols] = g.x[real[torch.from_numpy(rng.permutation(len(real)))][:, None], cols]  # one shared shuffle
                        variant.append(Data(**{**g.to_dict(), "x": x}))
                    record(name, r2_loss(variant, base), rep)
                for j, name in enumerate(exp["edge_cols"] if exp["architecture"] == "GAT-edge" else []):
                    variant = []
                    for g in graphs:
                        attr = g.edge_attr.clone()
                        n = attr.shape[0] // 2
                        perm = torch.from_numpy(rng.permutation(n))
                        attr[:n, j], attr[n:, j] = g.edge_attr[:n, j][perm], g.edge_attr[n:, j][perm]
                        variant.append(Data(**{**g.to_dict(), "edge_attr": attr}))
                    record(f"edge:{name}", r2_loss(variant, base), rep)
            del model
            torch.cuda.empty_cache()
    return rows


def feature_importance(
    results: list[dict],
    output_dir: Path,
    *,
    model_dir: Path,
    metric_cols: list[str],
    splits_kwargs: dict,
    graph_kwargs: dict,
    build_tabular_splits_fn,
    build_graph_datasets_fn,
    n_repeats: int = 3,
    seed: int = 0,
) -> pl.DataFrame:
    """Loss in test fit (RPS skill, or R²) per (condition, input, seed, repeat); see the module docstring.
    The MLP is computed and cached apart (importance_mlp), so the HGBT and GAT cache stays valid."""
    settings = dict(n_repeats=n_repeats, seed=seed, fit="rps_skill_within")

    def compute(part):
        runs = [{**r, "_dir": Path(output_dir) / r["run_name"]} for r in part]
        rows = _tabular_importance(
            runs, metric_cols=metric_cols, n_repeats=n_repeats, seed=seed, splits_kwargs=splits_kwargs,
            build_tabular_splits_fn=build_tabular_splits_fn, model_dir=model_dir,
        ) + _graph_importance(
            runs, metric_cols=metric_cols, n_repeats=n_repeats, seed=seed, graph_kwargs=graph_kwargs,
            build_graph_datasets_fn=build_graph_datasets_fn, model_dir=model_dir,
        )
        return pl.DataFrame(rows)

    frames = []
    for name, part in (
        ("importance", [r for r in results if r["experiment"]["architecture"] != "MLP"]),
        ("importance_mlp", [r for r in results if r["experiment"]["architecture"] == "MLP"]),
    ):
        if part:
            signature = _signature(part, output_dir, check="importance", **settings)
            frames.append(_cached(Path(output_dir) / "model_checks" / f"{name}.parquet", signature, lambda: compute(part)))
    return pl.concat(frames)


def write_importance_table(
    importance: pl.DataFrame, path: Path | str, *, centrality_cols: list[str], period: str = "week",
    label: str = "tab:importance",
) -> None:
    """Rows: inputs in blocks (network as a whole, centrality, edge attributes, user features), each
    block sorted by the input's largest loss over the models; columns: conditions. Cells: mean loss in
    fit (RPS skill within the week) over seeds and repeats.

    2026-11-29: a heat table, so the pattern shows without reading every number. Each positive cell
    gets a background of one hue, `HEAT_COLOUR!k` with k = HEAT_MAX * sqrt(value / largest value):
    the square root keeps the small losses visible next to the two "no edges" cells, which on a linear
    scale would leave everything else white. Cells printed as zero or negative (shuffling did not hurt) stay white, and k
    stays light enough to read the numbers in print. The network block is sorted too (it was in a
    fixed order)."""
    summary = importance.group_by("condition", "feature").agg(
        pl.col("loss").mean().alias("mean"), pl.col("loss").std().alias("sd")
    )
    conditions = sorted(importance["condition"].unique().to_list(), key=short_label)  # MS order
    value = {(r["condition"], r["feature"]): r["mean"] for r in summary.iter_rows(named=True)}
    network = [f for f in (CENTRALITY_GROUP, REWIRED, NO_EDGES) if f in set(summary["feature"])]

    def name(feature: str) -> str:
        if feature in network:
            return feature
        bare = feature.removeprefix("edge:")
        return INPUT_NAMES.get(bare, r"\texttt{" + bare.replace("_", r"\_") + "}")

    def by_importance(block: list[str]) -> list[str]:
        return sorted(block, key=lambda f: -max(value.get((c, f), -1.0) for c in conditions))

    network = by_importance(network)
    features = summary["feature"].unique().to_list()
    edge = by_importance([f for f in features if f.startswith("edge:")])
    centrality = by_importance([f for f in features if f in centrality_cols])
    user = by_importance([f for f in features if f not in edge + centrality + network])

    top = max(value.values())

    def cell(c, f):
        v = value.get((c, f))
        if v is None:
            return ""  # the model does not use the input
        shown = round(100 * v, 2)  # shade what is printed, so a "0.00" cell stays white
        shade = round(HEAT_MAX * np.sqrt(shown / (100 * top))) if shown > 0 else 0
        fill = rf"\cellcolor{{{HEAT_COLOUR}!{shade}}}" if shade > 0 else ""
        return fill + f"${100 * v:.2f}$"  # percentage points of skill

    def header(c):  # "MS4" above the name, wrapped: six columns fit the text width
        code, _, rest = short_label(c).partition(" ")
        return r"\shortstack[r]{" + r"\\ ".join([code, *_wrap(rest, 12)]) + "}"

    width = len(conditions) + 1
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\small",
        r"\begin{tabular}{l" + "r" * len(conditions) + "}",
        r"\toprule",
        "Input & " + " & ".join(header(c) for c in conditions) + r" \\",
        r"\midrule",
    ]
    for title, block in (("The network as a whole", network), ("Centrality measures", centrality),
                         ("Edge attributes", edge), ("User features", user)):
        if not block:
            continue
        lines.append(rf"\multicolumn{{{width}}}{{l}}{{\textit{{{title}}}}} \\")
        lines += [f"{name(f)} & " + " & ".join(cell(c, f) for c in conditions) + r" \\" for f in block]
    max_sd = summary["sd"].max()
    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        # 2026-11-30: shortened (the within-week skill is defined in the text, the shading in the code)
        rf"\caption{{Permutation importance: loss in test RPS skill score within the {period}, in percentage points, when an"
        rf" input is shuffled within each {period}, mean over the training seeds and repeats (largest SD:"
        rf" ${100 * max_sd:.2f}$, so only large differences matter). Darker cells: larger loss."
        r" Negative: shuffling did not hurt. Neighbours"
        rf" rewired: who replied to whom is shuffled within the {period}, keeping every user's number of"
        r" replies; no edges: the GAT sees every user in isolation. Empty: the model setting does not use"
        rf" the input. {CONDITION_KEY}}}",
        rf"\label{{{label}}}",
        r"\end{table}",
    ]
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text("\n".join(lines) + "\n")
