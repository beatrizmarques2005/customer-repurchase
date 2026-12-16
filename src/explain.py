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
from src.evaluate import splitter

from src.data import path, purchases
from src.preprocessing import clean_training_rows
from src.train import task_data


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
    """Calculate permutation importance on temporal validation folds.

    Customer history is computed once per fold, before shuffling: it is slow, and its features are then
    ranked by their own names instead of through the customer ID and date used to build them.
    """
    metric = config["cv"][task]["selection_metric"]
    splits = splitter(config, task, dates)
    drops = []
    for train_idx, val_idx in splits:
        model = clone(pipeline)
        model.fit(x.iloc[train_idx], y.iloc[train_idx])
        x_val = x.iloc[val_idx]
        if "history" in model.named_steps:
            x_val = model[:1].transform(x_val)
            model = model[1:]
        result = permutation_importance(
            model,
            x_val,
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
        index=x_val.columns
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
    """Explain both saved models on the development rows of each task and write plots and tables to results/explain/.

    The rows of each task come from ``task_data``, as in ``train``: eligible rows sorted by date, without the
    holdout. ``row`` is a position among the regression development rows; the same purchase is explained by
    the classifier, so both local plots describe one customer.
    """
    spec = config.get("explain", {})
    out_dir = path(config, root, "results_dir") / "explain"
    out_dir.mkdir(parents=True, exist_ok=True)
    frame = clean_training_rows(purchases(config, root, "train"), config)
    models = path(config, root, "models_dir")
    data = {}
    for task in ("classification", "regression"):
        x, y, dates, dev, _ = task_data(frame, config, task)
        data[task] = (x[dev], y[dev], dates[dev])
    regression_x, classification_x = data["regression"][0], data["classification"][0]
    if not 0 <= row < len(regression_x):
        raise IndexError(f"Row {row} is unavailable for regression explanations. "
                         f"Available rows: 0 to {len(regression_x) - 1}.")
    selected_index = regression_x.index[row]
    if selected_index not in classification_x.index:
        raise IndexError(f"Row {row} (purchase {selected_index}) is not a classification development row: "
                         "choose a smaller --row.")
    positions = {"classification": classification_x.index.get_loc(selected_index), "regression": row}
    print("\nSelected purchase information:")
    print(f"Original index: {selected_index}")
    print(f"Purchase date: {data['regression'][2].loc[selected_index]}")
    print(f"Classification position: {positions['classification']}")
    print(f"Regression position: {positions['regression']}\n")
    for task, file in (("classification", "classifier.joblib"), ("regression", "regressor.joblib")):
        pipeline = joblib.load(models / file)
        x, y, task_dates = data[task]
        local_row = positions[task]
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
