"""Cross-validation with training and validation score gaps."""
import pandas as pd
from sklearn.model_selection import BaseCrossValidator, KFold, StratifiedKFold, TimeSeriesSplit, cross_validate
from sklearn.pipeline import Pipeline


def ordered(frame: pd.DataFrame, x: pd.DataFrame, y: pd.Series,
            config: dict) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    """Sort rows by purchase date when ``cv.strategy`` is ``time``; otherwise return them unchanged.

    ``TimeSeriesSplit`` assumes the rows are already in time order. Rows without a valid date go last.
    """
    if config["cv"]["strategy"] != "time":
        return frame, x, y
    date = pd.to_datetime(frame[config["columns"]["date"]], errors="coerce")
    order = date.sort_values(kind="stable", na_position="last").index
    return frame.loc[order], x.loc[order], y.loc[order]


def splitter(config: dict, task: str) -> BaseCrossValidator:
    """Build the configured CV splitter: ``TimeSeriesSplit`` with a gap, or shuffled (stratified) k-fold."""
    spec = config["cv"]
    if spec["strategy"] == "time":
        return TimeSeriesSplit(n_splits=spec["n_splits"], gap=spec.get("gap", 0))
    if spec["strategy"] == "stratified":
        if task == "classification":
            return StratifiedKFold(n_splits=spec["n_splits"], shuffle=True, random_state=config["seed"])
        return KFold(n_splits=spec["n_splits"], shuffle=True, random_state=config["seed"])
    raise ValueError("cv.strategy must be time or stratified")


def evaluate(pipeline: Pipeline, x: pd.DataFrame, y: pd.Series, config: dict, task: str) -> pd.DataFrame:
    """Cross-validate and return mean train score, mean validation score and gap per metric.

    ``neg_*`` metrics are turned back into positive errors; a positive ``gap`` always means
    the model does better on train than on validation (overfitting).
    """
    metrics = config["cv"][f"{task}_scoring"]
    scores = cross_validate(pipeline, x, y, cv=splitter(config, task), scoring=metrics,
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
