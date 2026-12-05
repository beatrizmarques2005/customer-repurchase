"""SHAP explanations of the saved classifier and regressor, globally and for one purchase."""
from pathlib import Path

import joblib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

from src.data import path, purchases
from src.features import make_features
from src.preprocessing import clean_training_rows


def transformed(pipeline, x: pd.DataFrame) -> pd.DataFrame:
    """Run every step before the model and return the matrix the model sees, with feature names."""
    matrix = x
    for name, step in pipeline.steps[:-1]:
        if step == "passthrough":
            continue
        matrix = step.transform(matrix)
    names = pipeline.named_steps["prep"].get_feature_names_out()
    if "select" in pipeline.named_steps:
        names = names[pipeline.named_steps["select"].get_support()]
    names = [name.split("__", 1)[-1] for name in names]
    return pd.DataFrame(np.asarray(matrix, dtype=float), columns=names, index=x.index)


def explain(pipeline, x: pd.DataFrame, title: str, out_dir: Path, row: int, max_rows: int, seed: int) -> pd.Series:
    """Save a global beeswarm and a local waterfall plot; return the mean |SHAP| per feature."""
    data = transformed(pipeline, x)
    sample = data.sample(min(max_rows, len(data)), random_state=seed)
    explainer = shap.TreeExplainer(pipeline.steps[-1][1], feature_perturbation="tree_path_dependent")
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
    models = path(config, root, "models_dir")
    target = config["columns"]["classification_target"]
    for task, file, rows in [("classification", "classifier.joblib", frame),
                             ("regression", "regressor.joblib", frame[frame[target].eq(1)])]:
        pipeline = joblib.load(models / file)
        x = make_features(rows, config)
        importance = explain(pipeline, x, task, out_dir, row, spec.get("max_rows", 500), config["seed"])
        importance.to_csv(out_dir / f"shap_{task}_importance.csv", header=["mean_abs_shap"])
        print(f"{task}: top features\n{importance.head(10).to_string()}\n")
    print(f"plots written to {out_dir}")
