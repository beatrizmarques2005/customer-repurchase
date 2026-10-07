"""Load fitted models and write prediction tables."""
import joblib
import numpy as np
import pandas as pd

from src.data import path, purchases
from src.features import make_features


def infer(frame, config, root):
    folder = path(config, root, "models_dir")
    classifier = joblib.load(folder / "classifier.joblib")
    regressor = joblib.load(folder / "regressor.joblib")
    x = make_features(frame, config)
    probability = classifier.predict_proba(x)[:, 1]
    decision = (probability >= config["threshold"]).astype(int)
    spend = np.zeros(len(frame), dtype=float)
    returning = decision.astype(bool)
    if returning.any():
        spend[returning] = np.maximum(0, regressor.predict(x.iloc[np.flatnonzero(returning)]))
    return probability, decision, spend


def run_predict(config, root):
    frame = purchases(config, root, "test")
    cols = config["columns"]
    probability, decision, spend = infer(frame, config, root)
    output = path(config, root, "outputs_dir")
    output.mkdir(parents=True, exist_ok=True)
    submission_type = config["submission_output"]
    if submission_type not in {"label", "probability"}:
        raise ValueError("submission_output must be label or probability")
    submission = pd.DataFrame({cols["id"]: frame[cols["id"]], cols["classification_target"]:
                               decision if submission_type == "label" else probability})
    sample = pd.read_csv(path(config, root, "sample_submission"))
    if len(submission) != len(sample) or submission[cols["id"]].tolist() != sample[cols["id"]].tolist():
        raise ValueError("Test IDs differ from sample submission")
    predictions = pd.DataFrame({cols["id"]: frame[cols["id"]], cols["classification_target"]: decision})
    predictions[cols["regression_target"]] = spend
    submission.to_csv(output / "submission.csv", index=False)
    predictions.to_csv(output / "regression_predictions.csv", index=False)
    print(f"submission: {len(submission)} rows; regression_predictions: {len(predictions)} rows")
