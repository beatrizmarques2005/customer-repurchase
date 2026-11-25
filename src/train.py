"""Fit, evaluate, and save both stages of the hurdle model."""
import json
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.cleaning import clean
from src.data import path, purchases
from src.evaluate import evaluate, ordered
from src.features import make_features
from src.models import make_pipeline
from src.preprocessing import clean_training_rows
from src.tuning import tune


def observed_future_spend(frame: pd.DataFrame, config: dict) -> pd.Series:
    """Partial-label proxy from later observed training purchases, not True spend.

    For each purchase, sums what the same customer paid in the next ``proxy_horizon_days``.
    Only used when the regression target column is missing from ``train.csv``.
    """
    cols = config["columns"]
    days = config["regression"]["proxy_horizon_days"]
    frame = clean(frame, config)
    date = pd.to_datetime(frame[cols["date"]], errors="coerce")
    paid = pd.to_numeric(frame[config["regression"]["proxy_purchase_amount_column"]], errors="coerce").fillna(0).clip(lower=0)
    result = pd.Series(np.nan, index=frame.index)
    cutoff = date.max() - pd.Timedelta(days=days)
    for _, group in frame.groupby(cols["customer_id"], dropna=True):
        index = group.index
        valid = date.loc[index].notna()
        index = index[valid]
        if len(index) == 0:
            continue
        times = date.loc[index].to_numpy(dtype="datetime64[ns]")
        amounts = paid.loc[index].to_numpy(dtype=float)
        order = np.argsort(times, kind="stable")
        times, amounts = times[order], amounts[order]
        prefix = np.r_[0, np.cumsum(amounts)]
        start = np.searchsorted(times, times, side="right")
        end = np.searchsorted(times, times + np.timedelta64(days, "D"), side="right")
        sums = prefix[end] - prefix[start]
        result.loc[index[order]] = sums
    result.loc[date > cutoff] = np.nan
    result.loc[result <= 0] = np.nan
    return result


def run_train(config: dict, root: Path, selected: str, do_tune: bool) -> None:
    """Train the classifier, the regressor or both, and save models and CV results.

    Per task: optional Optuna tuning, temporal CV (``results/<task>_cv.csv``), final fit on all
    eligible rows (``models/*.joblib``) and an entry in ``results/run_report.json``. The
    regressor uses only rows with ``repeat_purchase_90d == 1`` and a known spend.
    """
    # Drop the fully empty rows first: they keep a label but carry no information (notebook 01, 4.1).
    frame = clean_training_rows(purchases(config, root, "train"), config)
    cols = config["columns"]
    models_dir = path(config, root, "models_dir")
    results_dir = path(config, root, "results_dir")
    models_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)
    report_path = results_dir / "run_report.json"
    report = json.loads(report_path.read_text()) if report_path.exists() else {}
    tasks = ["classification", "regression"] if selected == "all" else [selected]
    for task in tasks:
        target = cols[f"{task}_target"]
        provenance = "provided target"
        if task == "regression" and target not in frame:
            if not config["regression"]["observed_future_90d_proxy_if_missing"]:
                raise ValueError(f"Missing regression target: {target}")
            frame[target] = observed_future_spend(frame, config)
            provenance = "observed-future-purchases partial proxy; not actual 90-day spend labels"
            warnings.warn(f"{target} absent: using partial observed-future proxy for smoke test only", stacklevel=2)
        if target not in frame:
            raise ValueError(f"Missing target: {target}")
        eligible = frame[target].notna()
        if task == "regression":
            eligible &= frame[cols["classification_target"]].eq(1)
        rows = frame.loc[eligible].copy()
        x = make_features(rows, config)
        y = pd.to_numeric(rows[target], errors="raise")
        rows, x, y = ordered(rows, x, y, config)
        best = {}
        if do_tune:
            best, objective = tune(config, task, x, y)
        pipeline = make_pipeline(config, task).set_params(**best)
        cv_table = evaluate(pipeline, x, y, config, task)
        cv_table.to_csv(results_dir / f"{task}_cv.csv", index=False)
        pipeline.fit(x, y)
        joblib.dump(pipeline, models_dir / ("classifier.joblib" if task == "classification" else "regressor.joblib"))
        report[task] = {"rows": len(rows), "target_source": provenance, "tuned": do_tune,
                        "best_params": best, "cv": cv_table.to_dict(orient="records")}
        if do_tune:
            report[task]["tuning_metric"] = config["cv"][task]["selection_metric"]
            report[task]["best_cv_objective"] = objective
        print(f"{task}: {len(rows)} rows; {provenance}\n{cv_table.to_string(index=False)}")
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
