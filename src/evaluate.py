"""Temporal cross-validation, holdout split, holdout scores and the decision threshold."""
import pandas as pd
import numpy as np

from sklearn.model_selection import BaseCrossValidator, KFold, StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.base import clone
from sklearn.metrics import f1_score, get_scorer, precision_recall_curve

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


def optimal_f1(truth: np.ndarray, probs: np.ndarray, exact: bool) -> tuple[float, float]:
    """Maximise pooled F1 on the original grid or at every distinct validation probability."""
    if exact:
        precision, recall, grid = precision_recall_curve(truth, probs)
        # The final precision/recall pair has no corresponding threshold.
        precision, recall = precision[:-1], recall[:-1]
        total = precision + recall
        scores = np.divide(2 * precision * recall, total, out=np.zeros_like(total), where=total > 0)
    else:
        grid = np.round(np.arange(0.05, 0.951, 0.01), 2)
        scores = np.array([f1_score(truth, probs >= t) for t in grid])
    best = int(np.argmax(scores))
    return float(grid[best]), float(scores[best])


def best_threshold(pipeline: Pipeline, x: pd.DataFrame, y: pd.Series,
                   cv: list[tuple[np.ndarray, np.ndarray]] | BaseCrossValidator,
                   exact: bool = False, fold_cache: dict | None = None) -> tuple[float, float, float]:
    """Choose one threshold from pooled out-of-fold probabilities and report F1 there and at 0.5.

    A fold cache can be shared only within a study with fixed preprocessing, data and splits.
    """
    splits = cv if isinstance(cv, list) else list(cv.split(x, y))
    probs, truth = [], []
    for fold, (train_idx, val_idx) in enumerate(splits):
        y_train = y.iloc[train_idx]
        if fold_cache is None:
            estimator = clone(pipeline)
            train, val = x.iloc[train_idx], x.iloc[val_idx]
        else:
            if fold not in fold_cache:
                prep = clone(pipeline[:-1])
                train = prep.fit_transform(x.iloc[train_idx], y_train)
                fold_cache[fold] = (train, prep.transform(x.iloc[val_idx]))
            train, val = fold_cache[fold]
            estimator = clone(pipeline[-1])
        model = estimator.fit(train, y_train)
        probs.append(model.predict_proba(val)[:, 1])
        truth.append(y.iloc[val_idx].to_numpy())
    probs, truth = np.concatenate(probs), np.concatenate(truth)
    threshold, score = optimal_f1(truth, probs, exact)
    return threshold, score, float(f1_score(truth, probs >= 0.5))
