"""Train, evaluate and save the classifier and the regressor."""
import json
import time
from datetime import datetime
from pathlib import Path

import joblib
import pandas as pd

from src.data import path, purchases
from src.evaluate import best_threshold, evaluate, holdout_scores, holdout_split, ordered, splitter
from src.features import make_features
from src.models import make_pipeline
from src.preprocessing import clean_training_rows
from src.results import (add_to_comparison, check_name, comparison_row, main_model_file, make_report, run_files,
                         run_name, save_report)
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


def run_train(config: dict, root: Path, selected: str, do_tune: bool, name: str | None = None,
              final: bool = False) -> None:
    """Select parameters and threshold on development data, score the holdout and refit on all rows.

    Joint tuning uses the winning trial's threshold for both holdout and saved predictions.

    Every run saves ``models/<run>.joblib`` and ``results/reports/<run>.json``, where ``<run>`` is
    ``classifier_<name>`` / ``regressor_<name>`` (or ``<algorithm>_<date>_<time>`` without ``--name``),
    and adds a row to ``results/<task>_model_comparison.csv``.
    Only with ``final`` it also replaces the main models used by ``predict`` and the app
    (``classifier.joblib``, ``regressor.joblib``, ``threshold.json``), ``results/<task>_cv.csv`` and
    ``results/run_report.json``. An existing run name is an error, checked before any training.
    """
    tasks = ["classification", "regression"] if selected == "all" else [selected]
    models_dir = path(config, root, "models_dir")
    results_dir = path(config, root, "results_dir")
    reports_dir = path(config, root, "reports_dir")
    if name is not None:
        check_name(name)
    started = datetime.now()                       # one stamp for the whole command: --task all runs match
    runs = {task: run_name(task, config, name, started.strftime("%Y%m%d_%H%M%S")) for task in tasks}
    taken = [str(f) for run in runs.values() for f in run_files(models_dir, reports_dir, run) if f.exists()]
    if taken:
        raise FileExistsError(f"Run name already used: {', '.join(taken)}. Choose another --name.")

    frame = clean_training_rows(purchases(config, root, "train"), config)
    models_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)
    report_path = results_dir / "run_report.json"
    report = json.loads(report_path.read_text(encoding="utf-8")) if report_path.exists() else {}

    for task in tasks:
        start = time.time()
        x, y, dates, dev, hold = task_data(frame, config, task)
        x_dev, y_dev, dates_dev = x[dev], y[dev], dates[dev]

        best = {}
        joint = do_tune and task == "classification" and config["tuning"].get("optimize_threshold", False)
        trials = [] if joint else None
        if do_tune:
            best, objective = tune(config, task, x_dev, y_dev, dates_dev, trial_results=trials)
        pipeline = make_pipeline(config, task).set_params(**best)
        cv_table = evaluate(pipeline, x_dev, y_dev, config, task, dates_dev)

        threshold = None
        if task == "classification" and config["threshold"] == "auto":
            if joint:
                winner = max(trials, key=lambda trial: trial["score"])
                threshold, f1_tuned = winner["threshold"], winner["score"]
                f1_default = winner["pooled_f1_at_0_5"]
            else:
                threshold, f1_tuned, f1_default = best_threshold(
                    pipeline, x_dev, y_dev, splitter(config, task, dates_dev)
                )
            print(f"threshold: {threshold} (validation F1 {f1_tuned:.4f} vs {f1_default:.4f} at 0.5)")

        holdout = {}
        if hold.any():
            holdout = holdout_scores(pipeline, x_dev, y_dev, x[hold], y[hold], config, task, threshold)
            cv_table["holdout"] = cv_table["metric"].map(holdout)
            if threshold is not None:
                print(f"holdout F1 at threshold {threshold}: {holdout['f1_at_threshold']:.4f}")

        pipeline.fit(x, y)

        summary = {"rows": len(x), "dev_rows": int(dev.sum()), "holdout_rows": int(hold.sum()),
                   "tuned": do_tune, "best_params": best, "cv": cv_table.to_dict(orient="records"),
                   "seconds": round(time.time() - start)}
        if threshold is not None:
            summary["threshold"] = threshold
            summary["holdout_f1_at_threshold"] = holdout.get("f1_at_threshold")
        if do_tune:
            summary["tuning_metric"] = config["cv"][task]["selection_metric"]
            summary["best_cv_objective"] = objective
            if joint:
                summary["tuning_metric"] = "pooled_f1_at_threshold"
                summary["best_trial"] = winner["number"]
                summary["trials"] = trials
        print(f"{task}: {len(x)} rows ({int(dev.sum())} development, {int(hold.sum())} holdout)\n"
              f"{cv_table.to_string(index=False)}")

        # Every run: its own model and report. The report keeps the threshold actually used, so that
        # `predict --classifier <name>` decides exactly as this run did, whatever the config says later.
        run = runs[task]
        model_file, report_file = run_files(models_dir, reports_dir, run)
        joblib.dump(pipeline, model_file)
        run_info = make_report(run, task, final, started.isoformat(timespec="seconds"), root, pipeline,
                               summary, config)
        if task == "classification" and threshold is None:
            run_info["threshold"] = float(config["threshold"])
        save_report(run_info, report_file)
        add_to_comparison(config, root, task, [comparison_row(run_info)])
        print(f"saved: {model_file.relative_to(root)} and {report_file.relative_to(root)}, row added to "
              f"{(results_dir / f'{task}_model_comparison.csv').relative_to(root)}")

        # Only with --final: the main model and the files that describe it.
        if final:
            joblib.dump(pipeline, main_model_file(models_dir, task))
            if threshold is not None:
                (models_dir / "threshold.json").write_text(json.dumps({"threshold": threshold}) + "\n",
                                                           encoding="utf-8")
            cv_table.to_csv(results_dir / f"{task}_cv.csv", index=False)
            report[task] = {"run_name": run, **summary}
            print(f"main model replaced: {main_model_file(models_dir, task).relative_to(root)}")

    if final:
        report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    else:
        print("\nThe main models were not changed (predict and the app still use them). "
              "Add --final to replace them with this run.")
