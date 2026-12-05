"""Train, evaluate and save the classifier and the regressor."""
import json
from pathlib import Path

import joblib
import pandas as pd

from src.data import path, purchases
from src.evaluate import best_threshold, evaluate, holdout_scores, holdout_split, ordered, splitter
from src.features import make_features
from src.models import make_pipeline
from src.preprocessing import clean_training_rows
from src.tuning import tune

def task_data(frame: pd.DataFrame, config: dict, task: str):
    """Eligible rows of one task, sorted by date: ``(x, y, dates, dev, hold)``."""
    cols = config["columns"]
    target = cols[f"{task}_target"]
    if target not in frame:
        raise ValueError(f"Missing target: {target}")
    eligible = frame[target].notna()
    if task == "regression":
        eligible &= frame[cols["classification_target"]].eq(1)
    rows = frame.loc[eligible].copy()
    x = make_features(rows, config)
    y = pd.to_numeric(rows[target], errors="raise")
    rows, x, y = ordered(rows, x, y, config)
    dates = rows[cols["date"]]
    dev, hold = holdout_split(dates, config)
    return x, y, dates, dev, hold


def run_train(config: dict, root: Path, selected: str, do_tune: bool) -> None:
    """Per task: optional tuning, temporal CV and threshold on the development rows, one holdout score,
    final fit on all eligible rows. Writes ``models/``, ``results/<task>_cv.csv`` and ``results/run_report.json``.
    """
    frame = clean_training_rows(purchases(config, root, "train"), config)
    models_dir = path(config, root, "models_dir")
    results_dir = path(config, root, "results_dir")
    models_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)
    report_path = results_dir / "run_report.json"
    report = json.loads(report_path.read_text(encoding="utf-8")) if report_path.exists() else {}
    tasks = ["classification", "regression"] if selected == "all" else [selected]

    for task in tasks:
        x, y, dates, dev, hold = task_data(frame, config, task)
        x_dev, y_dev, dates_dev = x[dev], y[dev], dates[dev]

        best = {}
        if do_tune:
            best, objective = tune(config, task, x_dev, y_dev, dates_dev)
        pipeline = make_pipeline(config, task).set_params(**best)
        cv_table = evaluate(pipeline, x_dev, y_dev, config, task, dates_dev)

        threshold = None
        if task == "classification" and config["threshold"] == "auto":
            threshold, f1_tuned, f1_default = best_threshold(pipeline, x_dev, y_dev,
                                                             splitter(config, task, dates_dev))
            (models_dir / "threshold.json").write_text(json.dumps({"threshold": threshold}) + "\n",
                                                       encoding="utf-8")
            print(f"threshold: {threshold} (validation F1 {f1_tuned:.4f} vs {f1_default:.4f} at 0.5)")

        holdout = {}
        if hold.any():
            holdout = holdout_scores(pipeline, x_dev, y_dev, x[hold], y[hold], config, task, threshold)
            cv_table["holdout"] = cv_table["metric"].map(holdout)
            if threshold is not None:
                print(f"holdout F1 at threshold {threshold}: {holdout['f1_at_threshold']:.4f}")
        cv_table.to_csv(results_dir / f"{task}_cv.csv", index=False)

        pipeline.fit(x, y)
        joblib.dump(pipeline, models_dir / ("classifier.joblib" if task == "classification" else "regressor.joblib"))

        report[task] = {"rows": len(x), "dev_rows": int(dev.sum()), "holdout_rows": int(hold.sum()),
                        "tuned": do_tune, "best_params": best, "cv": cv_table.to_dict(orient="records")}
        if threshold is not None:
            report[task]["threshold"] = threshold
            report[task]["holdout_f1_at_threshold"] = holdout.get("f1_at_threshold")
        if do_tune:
            report[task]["tuning_metric"] = config["cv"][task]["selection_metric"]
            report[task]["best_cv_objective"] = objective
        print(f"{task}: {len(x)} rows ({int(dev.sum())} development, {int(hold.sum())} holdout)\n"
              f"{cv_table.to_string(index=False)}")
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
