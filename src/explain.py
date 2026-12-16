"""SHAP explanations of the saved classifier and regressor, globally and for one purchase."""
from pathlib import Path

import joblib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from shap.utils._exceptions import ExplainerError
from sklearn.base import clone
from sklearn.inspection import permutation_importance
from src.evaluate import splitter, holdout_split

from src.data import path, purchases
from src.features import make_features
from src.preprocessing import clean_training_rows


def transformed(pipeline, x: pd.DataFrame) -> pd.DataFrame:
    """Run every step before the model and return the matrix the model sees, with feature names."""
    matrix = x.copy()
    for name, step in pipeline.steps[:-1]:
        if isinstance(step, str) and step == "passthrough":
            continue
        matrix = step.transform(matrix)
    names = pipeline.named_steps["prep"].get_feature_names_out()
    if "select" in pipeline.named_steps:
        names = names[pipeline.named_steps["select"].get_support()]
    names = [name.split("__", 1)[-1] for name in names]
    return pd.DataFrame(np.asarray(matrix, dtype=float), columns=names, index=x.index)

def permutation_importances(pipeline, x: pd.DataFrame, y: pd.Series, dates: pd.Series, config: dict, task: str, n_repeats: int = 5) -> pd.Series:
    """Calculate permutation importance on temporal validation folds."""
    metric = config["cv"][task]["selection_metric"]
    splits = splitter(config, task, dates)
    drops = []
    for train_idx, val_idx in splits:
        model = clone(pipeline)
        model.fit(x.iloc[train_idx], y.iloc[train_idx])
        result = permutation_importance(
            model,
            x.iloc[val_idx],
            y.iloc[val_idx],
            scoring=metric,
            n_repeats=n_repeats,
            random_state=config["seed"],
            n_jobs=1
        )
        drops.append(result.importances_mean)
    drops = np.asarray(drops)
    importance = pd.DataFrame(
        {
            "importance": drops.mean(axis=0),
            "std": drops.std(axis=0, ddof=1)
        },
        index=x.columns
    )
    return importance.sort_values("importance", ascending=False)


def explain(pipeline, x: pd.DataFrame, title: str, out_dir: Path, row: int, max_rows: int, seed: int) -> pd.Series:
    """Save a global beeswarm and a local waterfall plot; return the mean |SHAP| per feature."""
    if not 0 <= row < len(x):
        raise IndexError(
            f"Row {row} is out of range for {title}. "
            f"Available rows: 0 to {len(x) - 1}."
        )
    data = transformed(pipeline, x)
    sample = data.sample(min(max_rows, len(data)), random_state=seed)
    model = pipeline.steps[-1][1]
    model_output = "probability" if title == "classification" else "raw"
    try:
        explainer = shap.TreeExplainer(model, data=sample, feature_perturbation="interventional",
                                       model_output=model_output)
        values = explainer(sample)
    except ExplainerError as exc:

        explainer = shap.TreeExplainer(
            model, feature_perturbation="tree_path_dependent", model_output=model_output
        )
        values = explainer(sample)
    if values.values.ndim == 3:
        values = values[..., 1]
    shap.plots.beeswarm(values, max_display=15, show=False)
    plt.title(f"{title}: global SHAP")
    plt.savefig(out_dir / f"shap_{title}_global.png", bbox_inches="tight", dpi=120)
    plt.close()
    local = explainer(data.iloc[[row]])
    if local.values.ndim == 3:
        local = local[..., 1]
    shap.plots.waterfall(local[0], max_display=12, show=False)
    plt.title(f"{title}: purchase {x.index[row]}")
    plt.savefig(out_dir / f"shap_{title}_local.png", bbox_inches="tight", dpi=120)
    plt.close()
    return pd.Series(np.abs(values.values).mean(axis=0), index=data.columns).sort_values(ascending=False)


def run_explain(config: dict, root: Path, row: int = 0) -> None:
    """Explain both saved models on the training purchases and write plots and tables to results/explain/."""
    spec = config.get("explain", {})
    out_dir = path(config, root, "results_dir") / "explain"
    out_dir.mkdir(parents=True, exist_ok=True)
    frame = clean_training_rows(purchases(config, root, "train"), config)
    classification_target = config["columns"]["classification_target"]
    regression_target = config["columns"]["regression_target"]
    date_col = config["columns"]["date"]
    frame = frame.sort_values(date_col, kind="stable").reset_index(drop=True)
    dates = pd.to_datetime(frame[date_col], errors="coerce").reset_index(drop=True)
    dev_mask, _ = holdout_split(dates, config)
    dev_frame = frame.loc[dev_mask].copy()
    models = path(config, root, "models_dir")
    classification_rows = dev_frame
    regression_rows = dev_frame[dev_frame[classification_target].eq(1)& dev_frame[regression_target].notna()].copy()
    if not 0 <= row < len(classification_rows):
        raise IndexError(
            f"Row {row} is unavailable for classification explanations. "
            f"Available rows: 0 to {len(classification_rows) - 1}."
        )
    if not 0 <= row < len(regression_rows):
        raise IndexError(
            f"Row {row} is unavailable for regression explanations. "
            f"Available rows: 0 to {len(regression_rows) - 1}."
        )
    selected_index = regression_rows.index[row]
    classification_row = dev_frame.index.get_loc(selected_index)
    regression_row = row
    print(f"\nSelected purchase information:")
    print(f"Original index: {selected_index}")
    print(f"Purchase date: {dev_frame.loc[selected_index, date_col]}")
    print(f"Classification position: {classification_row}")
    print(f"Regression position: {regression_row}\n")
    tasks = [
        ("classification", "classifier.joblib", dev_frame,
         classification_target, classification_row),
        ("regression", "regressor.joblib", regression_rows,
         regression_target, regression_row)
    ]
    for task, file, rows, target, local_row in tasks:
        pipeline = joblib.load(models / file)
        x = make_features(rows, config)
        y = rows[target]
        task_dates = pd.to_datetime(
            rows[date_col], errors="coerce"
        ).reset_index(drop=True)
        permutation = permutation_importances(
            pipeline, x, y, task_dates, config, task
        )
        permutation.to_csv(
            out_dir / f"permutation_{task}_importance.csv"
        )
        importance = explain(pipeline, x, task, out_dir, local_row, spec.get("max_rows", 500), config["seed"])
        importance.to_csv(out_dir / f"shap_{task}_importance.csv", header=["mean_abs_shap"])
        print(f"{task}: top features\n{importance.head(10).to_string()}\n")
        print(f"{task}: top permutation features\n{permutation.head(10).to_string()}\n")
    print(f"plots written to {out_dir}")
