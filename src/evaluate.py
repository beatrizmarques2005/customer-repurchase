"""Time-ordered or stratified fold evaluation."""
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import (accuracy_score, mean_absolute_error, mean_squared_error,
                             r2_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, TimeSeriesSplit


def folds(y, dates, config, task):
    settings = config["cv"]
    count = settings["n_splits"]
    if settings["strategy"] == "time":
        values = pd.to_datetime(dates).to_numpy()
        order = np.argsort(values, kind="stable")
        unique_dates, date_index = np.unique(values[order], return_inverse=True)
        if len(unique_dates) <= count:
            raise ValueError("Not enough distinct dates for time CV")
        for train_dates, valid_dates in TimeSeriesSplit(n_splits=count).split(unique_dates):
            start = unique_dates[valid_dates[0]]
            safe_dates = train_dates[unique_dates[train_dates] < start - np.timedelta64(90, "D")]
            if len(safe_dates) == 0:
                raise ValueError("No training dates remain after the 90-day gap")
            yield order[np.isin(date_index, safe_dates)], order[np.isin(date_index, valid_dates)]
    elif settings["strategy"] == "stratified":
        if task == "classification":
            strata = y
        else:
            strata = pd.qcut(pd.Series(y).rank(method="first"), q=5, labels=False)
        splitter = StratifiedKFold(n_splits=count, shuffle=True, random_state=config["seed"])
        yield from splitter.split(np.zeros(len(y)), strata)
    else:
        raise ValueError("cv.strategy must be time or stratified")


def evaluate(pipeline, x, y, dates, config, task):
    rows = []
    threshold = config["classification"]["threshold"]
    for fold, (train_idx, valid_idx) in enumerate(folds(y, dates, config, task), start=1):
        model = clone(pipeline).fit(x.iloc[train_idx], y.iloc[train_idx])
        for part, idx in (("train", train_idx), ("validation", valid_idx)):
            actual = y.iloc[idx]
            if task == "classification":
                probability = model.predict_proba(x.iloc[idx])[:, 1]
                prediction = (probability >= threshold).astype(int)
                metrics = {
                    "accuracy": accuracy_score(actual, prediction),
                    "roc_auc": roc_auc_score(actual, probability) if actual.nunique() == 2 else np.nan,
                }
            else:
                prediction = np.maximum(model.predict(x.iloc[idx]), 0)
                metrics = {
                    "rmse": mean_squared_error(actual, prediction) ** 0.5,
                    "mae": mean_absolute_error(actual, prediction),
                    "r2": r2_score(actual, prediction),
                }
            rows.append({"fold": fold, "split": part, "rows": len(idx), **metrics})
    return pd.DataFrame(rows)


def score_name(config, task):
    names = {"roc_auc": "roc_auc", "accuracy": "accuracy",
             "neg_root_mean_squared_error": "rmse", "neg_mean_absolute_error": "mae", "r2": "r2"}
    score = config["cv"]["scoring"][task]
    if score not in names or (task == "classification") != (score in {"roc_auc", "accuracy"}):
        raise ValueError(f"Unsupported {task} scoring: {score}")
    return names[score]
