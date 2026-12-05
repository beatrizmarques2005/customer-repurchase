"""Temporal cross-validation, holdout split, holdout scores and the decision threshold."""
import pandas as pd
import numpy as np

from sklearn.model_selection import KFold, StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.base import clone
from sklearn.metrics import f1_score, get_scorer

def ordered(frame: pd.DataFrame, x: pd.DataFrame, y: pd.Series,
            config: dict) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    """Sort the rows by purchase date when ``cv.strategy`` is ``time`` (rows without a date go last)."""
    if config["cv"]["strategy"] != "time":
        return frame, x, y
    date = pd.to_datetime(frame[config["columns"]["date"]], errors="coerce")
    order = date.sort_values(kind="stable", na_position="last").index
    return frame.loc[order], x.loc[order], y.loc[order]


def time_gap_splits(dates: pd.Series, n_splits: int, gap_days: int) -> list:
    """Chronological folds; each training set stops gap_days before its validation block."""
    dates = pd.to_datetime(dates).reset_index(drop=True)
    pos = np.arange(len(dates))
    splits = []
    for block in np.array_split(pos, n_splits + 1)[1:]:
        cutoff = dates.iloc[block[0]] - pd.Timedelta(days=gap_days)
        splits.append((pos[(dates < cutoff).to_numpy()], block))
    return splits


def splitter(config: dict, task: str, dates: pd.Series | None = None):
    """Temporal folds with a gap in days (``time``) or shuffled K-fold (``stratified``)."""
    spec = config["cv"]
    if spec["strategy"] == "time":
        return time_gap_splits(dates, spec["n_splits"], spec["gap_days"])
    if spec["strategy"] == "stratified":
        if task == "classification":
            return StratifiedKFold(n_splits=spec["n_splits"], shuffle=True, random_state=config["seed"])
        return KFold(n_splits=spec["n_splits"], shuffle=True, random_state=config["seed"])
    raise ValueError("cv.strategy must be time or stratified")


def evaluate(pipeline: Pipeline, x: pd.DataFrame, y: pd.Series, config: dict, task: str, dates: pd.Series) -> pd.DataFrame:
    """Cross-validate and return mean train score, mean validation score and gap per metric.

    ``neg_*`` metrics are turned back into positive errors; a positive ``gap`` always means
    the model does better on train than on validation (overfitting).
    """
    metrics = config["cv"][task]["metrics"]
    scores = cross_validate(pipeline, x, y, cv=splitter(config, task, dates), scoring=metrics,
                            return_train_score=True, error_score="raise", n_jobs=1)
    rows = []
    for metric in metrics:
        train = scores[f"train_{metric}"].mean()
        val = scores[f"test_{metric}"].mean()
        if metric.startswith("neg_"):
            train, val = -train, -val
            gap = val - train
            display = metric[4:]
        else:
            gap = train - val
            display = metric
        rows.append({"metric": display, "mean_train": train, "mean_val": val, "gap": gap})
    return pd.DataFrame(rows)


def holdout_split(dates: pd.Series, config: dict) -> tuple[np.ndarray, np.ndarray]:
    """Boolean masks (development, holdout) for rows already sorted by date.

    The holdout is the last ``cv.holdout_fraction`` of the rows. Development rows end ``cv.gap_days``
    before the holdout starts, so no development label looks into the holdout period.
    """
    n = len(dates)
    n_hold = int(round(n * config["cv"].get("holdout_fraction", 0)))
    if n_hold == 0:
        return np.ones(n, dtype=bool), np.zeros(n, dtype=bool)
    dates = pd.to_datetime(dates).reset_index(drop=True)
    start = dates.iloc[n - n_hold]
    hold = np.arange(n) >= n - n_hold
    dev = (dates < start - pd.Timedelta(days=config["cv"]["gap_days"])).to_numpy()
    return dev, hold


def holdout_scores(pipeline, x_dev, y_dev, x_hold, y_hold, config: dict, task: str,
                   threshold: float | None = None) -> dict:
    """Fit a copy of the pipeline on the development rows and score it once on the holdout."""
    model = clone(pipeline).fit(x_dev, y_dev)
    scores = {}
    for metric in config["cv"][task]["metrics"]:
        value = get_scorer(metric)(model, x_hold, y_hold)
        if metric.startswith("neg_"):
            scores[metric[4:]] = -value
        else:
            scores[metric] = value
    if threshold is not None:
        probability = model.predict_proba(x_hold)[:, 1]
        scores["f1_at_threshold"] = f1_score(y_hold, probability >= threshold)
    return scores


def best_threshold(pipeline, x, y, cv) -> tuple[float, float, float]:
    """Pool the out-of-fold probabilities of the CV splits and return the F1-maximising threshold.

    Returns ``(threshold, F1 at that threshold, F1 at 0.5)``, all on the validation folds.
    """
    splits = cv if isinstance(cv, list) else list(cv.split(x, y))
    probs, truth = [], []
    for train_idx, val_idx in splits:
        model = clone(pipeline).fit(x.iloc[train_idx], y.iloc[train_idx])
        probs.append(model.predict_proba(x.iloc[val_idx])[:, 1])
        truth.append(y.iloc[val_idx].to_numpy())
    probs, truth = np.concatenate(probs), np.concatenate(truth)
    grid = np.round(np.arange(0.05, 0.951, 0.01), 2)
    scores = np.array([f1_score(truth, probs >= t) for t in grid])
    best = int(np.argmax(scores))
    return float(grid[best]), float(scores[best]), float(f1_score(truth, probs >= 0.5))
