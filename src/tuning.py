"""Hyperparameter search on the validation weeks.

Each tuned condition (architecture, X config) is trained once (one seed) per point of a small
grid, and the point with the lowest validation loss is kept: MSE, or for fuzzy targets the
cross-entropy with the soft targets, the loss the GAT early-stops on (HGBT's is computed the same
way, see fit_predict_tabular). The test weeks play no part in the selection. The selected values
are then used for every seed and every target (the search runs on one target only: the other
K's reuse its values, so the sensitivity analysis over K does not multiply the search).

Runs go to <tuning_dir>/<condition>/<point>/ and are cached like the main runs (run_params
include the hyperparameters), so a rerun with the same grid only rereads the val losses.
"""

from __future__ import annotations

import itertools
from pathlib import Path

import polars as pl

from src.experiment_runner import CONDITION_KEY, Experiment, _condition_label, _fmt_int, run_experiment, short_label


def grid(space: dict[str, list]) -> list[dict]:
    """{name: values} -> every combination, as a list of {name: value}."""
    names = list(space)
    return [dict(zip(names, values)) for values in itertools.product(*space.values())]


def _overrides(architecture: str, point: dict, base_hgbt: dict | None) -> dict:
    """run_experiment keyword arguments for one grid point."""
    if architecture == "HGBT":
        return {"hgbt_params": {**(base_hgbt or {}), **point}}
    return point


def _point_id(point: dict) -> str:
    return "-".join(f"{k}_{v}" for k, v in point.items())


def tune(
    df,
    experiments: list[Experiment],
    grids: dict[str, dict[str, list]],
    *,
    tuning_dir: Path,
    lag: int = 0,
    seed: int = 0,
    hgbt_params: dict | None = None,
    **kwargs,
) -> tuple[dict[tuple[str, str], dict], pl.DataFrame]:
    """Grid search per condition whose architecture is in grids.

    kwargs are run_experiment's (paths, fixed hyperparameters, ...); output_dir and model_dir
    are replaced per grid point. Returns ({(architecture, x_name): run_experiment overrides of
    the best point}, one row per grid point with its validation loss)."""
    rows, best = [], {}
    kwargs = {k: v for k, v in kwargs.items() if k not in ("output_dir", "model_dir", "recreate_datasets")}
    for exp in experiments:
        if exp.architecture not in grids:
            continue
        key = (exp.architecture, exp.x_name)
        points = grid(grids[exp.architecture])
        for i, point in enumerate(points):
            print(f"\n[tuning {_condition_label({'architecture': key[0], 'x_name': key[1]})}: {i + 1}/{len(points)}]")
            run_dir = Path(tuning_dir) / f"{exp.architecture}-{exp.y_name}" / _point_id(point)
            result = run_experiment(
                df,
                exp,
                lag,
                seed=seed,
                output_dir=run_dir,
                model_dir=run_dir / "models",
                recreate_datasets=False,
                **{"hgbt_params": hgbt_params, **kwargs, **_overrides(exp.architecture, point, hgbt_params)},
            )
            rows.append({"architecture": key[0], "x_name": key[1], **{k: str(v) for k, v in point.items()},
                         "val_loss": result["val_loss"]})
        losses = [r["val_loss"] for r in rows[-len(points):]]
        best[key] = _overrides(exp.architecture, points[losses.index(min(losses))], hgbt_params)
    return best, pl.DataFrame(rows, infer_schema_length=None)


def best_from_search(
    search_csv: Path | str, grids: dict[str, dict[str, list]], hgbt_params: dict | None = None
) -> dict[tuple[str, str], dict]:
    """The selection of an earlier search (its search.csv), as tune returns it. The csv holds the
    values as text; they are mapped back to the grid's values, so the grid must still contain
    them."""
    search = pl.read_csv(search_csv, infer_schema=False).with_columns(pl.col("val_loss").cast(pl.Float64))
    best = {}
    for (architecture, x_name), part in search.group_by("architecture", "x_name", maintain_order=True):
        row = part.sort("val_loss").row(0, named=True)
        point = {}
        for name, values in grids[architecture].items():
            match = [v for v in values if str(v) == row[name]]
            if not match:
                raise ValueError(f"{architecture} {name}={row[name]} is not in the current grid")
            point[name] = match[0]
        best[(architecture, x_name)] = _overrides(architecture, point, hgbt_params)
    return best


def write_tuning_table(
    search: pl.DataFrame, best: dict, grids: dict, path: Path | str, *, n_val: int | None = None,
    label: str = "tab:tuning",
) -> None:
    """LaTeX (booktabs) table: per tuned condition the searched values, the selected point and
    the range of validation losses over the grid."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    def tex(name: str) -> str:
        return name.replace("_", r"\_")

    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\small",
        r"\begin{tabular}{lllrr}",
        r"\toprule",
        r"Model setting & Hyperparameter & Values (selected in bold) & \multicolumn{2}{c}{Validation loss} \\",
        r"\cmidrule(lr){4-5}",
        r" & & & selected & worst \\",
        r"\midrule",
    ]
    for (architecture, x_name), overrides in best.items():
        part = search.filter((pl.col("architecture") == architecture) & (pl.col("x_name") == x_name))
        selected = overrides.get("hgbt_params", overrides)
        space = grids[architecture]
        for j, (name, values) in enumerate(space.items()):
            shown = ", ".join(rf"\textbf{{{v}}}" if v == selected[name] else str(v) for v in values)
            condition = short_label(_condition_label({"architecture": architecture, "x_name": x_name})) if j == 0 else ""
            losses = (
                f" & ${part['val_loss'].min():.4f}$ & ${part['val_loss'].max():.4f}$" if j == 0 else " & &"
            )
            lines.append(f"{condition} & \\texttt{{{tex(name)}}} & {shown}{losses} \\\\")
        lines.append(r"\addlinespace")
    n_text = f" ({_fmt_int(n_val)} user-weeks)" if n_val else ""
    lines[-1] = r"\bottomrule"
    lines += [
        r"\end{tabular}",
        r"\caption{Hyperparameter search: every combination of the values shown was trained once"
        rf" (seed 0) and evaluated on the validation weeks{n_text}; the combination with the lowest"
        r" validation loss (cross-entropy with the soft targets) was used for all seeds and targets."
        r" The test weeks were not used. Worst: the highest validation loss in the grid."
        rf" {CONDITION_KEY}}}",
        rf"\label{{{label}}}",
        r"\end{table}",
    ]
    path.write_text("\n".join(lines) + "\n")
