"""Model assessment: every candidate under the same development CV, then Optuna on the best ones."""
import copy
import time
from datetime import datetime
from pathlib import Path

import pandas as pd

from src.cache import open_cache
from src.data import purchases
from src.evaluate import evaluate
from src.models import make_pipeline
from src.preprocessing import clean_training_rows
from src.results import add_to_comparison, comparison_row
from src.train import task_data
from src.tuning import tune


def run_compare(config: dict, root: Path, selected: str, top_k: int | None) -> None:
    """Compare candidates, imputing missing history for models that require complete inputs.
    Stage 1: cross-validate every ``<task>.candidates`` model with its default ``params``.
    Stage 2: tune the ``top_k`` best with Optuna and cross-validate them again with the best parameters.

    Everything uses the development rows only (the holdout stays untouched) and the same temporal
    splits, so the scores are comparable. Adds its rows, all with ``run_name`` ``compare_<date>_<time>``,
    to ``results/<task>_model_comparison.csv`` without removing earlier ones.
    With ``cache.enabled`` the models share the fitted preprocessing and feature selection of each fold.
    """
    memory = open_cache(config, root)
    frame = clean_training_rows(purchases(config, root, "train"), config)
    started = datetime.now()
    run = f"compare_{started:%Y%m%d_%H%M%S}"
    top_k = top_k or config["tuning"].get("top_k", 3)
    tasks = ["classification", "regression"] if selected == "all" else [selected]
    for task in tasks:
        x, y, dates, dev, _ = task_data(frame, config, task)
        x_dev, y_dev, dates_dev = x[dev], y[dev], dates[dev]
        metric = config["cv"][task]["selection_metric"]
        name_in_table = metric[4:] if metric.startswith("neg_") else metric
        higher_is_better = not metric.startswith("neg_")

        rows = []
        for stage, names, tuned in [("default", config[task]["candidates"], False), ("tuned", None, True)]:
            if tuned:
                ranked = sorted(rows, key=lambda r: r[name_in_table], reverse=higher_is_better)
                names = [r["model"] for r in ranked[:top_k]]
            for name in names:
                cfg = copy.deepcopy(config)
                cfg[task]["model"] = name
                history = cfg.get("customer_history") or {}
                if task in history.get("tasks", []) and name not in ("hist_gradient_boosting", "xgboost"):
                    history["impute"] = True
                start = time.time()
                best = {}
                if tuned:
                    best, _ = tune(cfg, task, x_dev, y_dev, dates_dev, memory)
                pipeline = make_pipeline(cfg, task).set_params(**best, memory=memory)
                table = evaluate(pipeline, x_dev, y_dev, cfg, task, dates_dev)
                row = comparison_row({"run_name": run, "model": name, "tuned": tuned,
                                      "trained_at": started.isoformat(timespec="seconds"),
                                      "cv": table.to_dict(orient="records"),
                                      "seconds": round(time.time() - start), "best_params": best})
                rows.append(row)
                print(f"{task} | {stage:7s} | {name:24s} | {name_in_table} = {row[name_in_table]:.4f}", flush=True)

        comparison = pd.DataFrame(rows).sort_values(name_in_table, ascending=not higher_is_better)
        add_to_comparison(config, root, task, rows)
        winner = comparison.iloc[0]
        print(f"\n{task}: best = {winner['model']} ({winner['stage']}, {name_in_table} = {winner[name_in_table]:.4f})\n"
              f"Set {task}.model: {winner['model']} in config.yaml and run `python main.py train --tune`.\n")
