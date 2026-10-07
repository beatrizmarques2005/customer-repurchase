"""Train both tasks and save fold scores and fitted pipelines."""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from .data import load_customers, make_parent
from .evaluate import evaluate, score_name
from .features import prepare
from .models import build_pipeline
from .tuning import tune


def derive_future_spend(frame, config):
    """Sum each customer's later purchases within 90 days of the current one."""
    columns = config["columns"]
    dates = pd.to_datetime(frame[columns["date"]], errors="coerce")
    amounts = pd.to_numeric(frame[columns["purchase_amount"]], errors="coerce")
    result = pd.Series(np.nan, index=frame.index, dtype=float)
    available = dates.notna() & amounts.notna()
    if not available.any():
        return result
    cutoff = dates[available].max() - pd.Timedelta(days=90)
    observed = pd.DataFrame({"customer": frame[columns["customer"]], "date": dates,
                             "amount": amounts.clip(lower=0)}, index=frame.index)
    for _, group in observed.loc[available].groupby("customer", sort=False):
        times = group["date"].to_numpy(dtype="datetime64[ns]")
        values = group["amount"].to_numpy()
        for idx, date in zip(group.index, times):
            if date <= cutoff:
                window = (times > date) & (times <= date + np.timedelta64(90, "D"))
                result.loc[idx] = values[window].sum()
    return result


def training_rows(frame, dates, task, config):
    columns = config["columns"]
    labels = pd.to_numeric(frame[columns["classification_target"]], errors="coerce")
    if task == "classification":
        valid = labels.isin([0, 1]) & dates.notna()
        return valid, labels.loc[valid].astype(int)
    name = columns["regression_target"]
    target = pd.to_numeric(frame[name], errors="coerce") if name in frame else derive_future_spend(frame, config)
    valid = labels.eq(1) & target.notna() & target.ge(0) & dates.notna()
    return valid, target.loc[valid].astype(float)


def train(config, task="all"):
    columns = config["columns"]
    frame = pd.read_csv(config["paths"]["train"])
    x_all = prepare(frame, load_customers(config), config)
    dates = pd.to_datetime(frame[columns["date"]], errors="coerce")
    tasks = ["classification", "regression"] if task == "all" else [task]
    for current in tasks:
        valid, target = training_rows(frame, dates, current, config)
        x = x_all.loc[valid].reset_index(drop=True)
        y = target.reset_index(drop=True)
        task_dates = dates.loc[valid].reset_index(drop=True)
        print(f"{current}: {len(y)} training rows")
        pipeline = tune(build_pipeline(current, config), x, y, task_dates, config, current)
        scores = evaluate(pipeline, x, y, task_dates, config, current)
        metric = score_name(config, current)
        print(scores.to_string(index=False))
        mean = scores.loc[scores["split"] == "validation", metric].mean()
        print(f"{current} mean validation {metric}: {mean:.4f}")
        score_path = Path(config["paths"]["results"]) / f"{current}_cv.csv"
        make_parent(score_path)
        scores.to_csv(score_path, index=False)
        model_path = config["paths"]["classifier" if current == "classification" else "regressor"]
        pipeline.fit(x, y)
        make_parent(model_path)
        joblib.dump(pipeline, model_path)
        print(f"Saved {model_path} and {score_path}")
