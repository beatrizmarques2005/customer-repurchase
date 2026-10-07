"""Cross-validation with training and validation score gaps."""
import pandas as pd
from sklearn.model_selection import KFold, StratifiedKFold, TimeSeriesSplit, cross_validate


def ordered(frame, x, y, config):
    if config["cv"]["strategy"] != "time":
        return frame, x, y
    date = pd.to_datetime(frame[config["columns"]["date"]], errors="coerce")
    order = date.sort_values(kind="stable", na_position="last").index
    return frame.loc[order], x.loc[order], y.loc[order]


def splitter(config, task):
    spec = config["cv"]
    if spec["strategy"] == "time":
        return TimeSeriesSplit(n_splits=spec["n_splits"], gap=spec.get("gap", 0))
    if spec["strategy"] == "stratified":
        if task == "classification":
            return StratifiedKFold(n_splits=spec["n_splits"], shuffle=True, random_state=config["seed"])
        return KFold(n_splits=spec["n_splits"], shuffle=True, random_state=config["seed"])
    raise ValueError("cv.strategy must be time or stratified")


def evaluate(pipeline, x, y, config, task):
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
