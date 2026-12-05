"""Load fitted models and write prediction tables."""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.data import path, purchases
from src.features import make_features


def decision_threshold(config: dict, root: Path) -> float:
    """Return ``threshold`` from the config, or the tuned one saved by ``train`` when it is ``auto``."""
    if config["threshold"] != "auto":
        return float(config["threshold"])
    file = path(config, root, "models_dir") / "threshold.json"
    if not file.exists():
        raise FileNotFoundError("threshold: auto needs models/threshold.json: "
                                "run `python main.py train --task classification` first")
    return float(json.loads(file.read_text(encoding="utf-8"))["threshold"])


def infer(frame: pd.DataFrame, config: dict, root: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Score purchases with the saved models and return ``(probability, decision, spend)``.

    ``decision`` is ``probability >= threshold``. Spend is 0 when the decision is 0. Otherwise it is
    the regressor's spend (``regression.combine: hurdle``) or that spend times the probability of
    returning (``expected_value``, the expected 90-day spend). Predictions are clipped at 0.
    """
    folder = path(config, root, "models_dir")
    classifier = joblib.load(folder / "classifier.joblib")
    regressor = joblib.load(folder / "regressor.joblib")
    x = make_features(frame, config)
    probability = classifier.predict_proba(x)[:, 1]
    decision = (probability >= decision_threshold(config, root)).astype(int)
    spend_if_returns = np.maximum(0, regressor.predict(x))
    combine = config["regression"].get("combine", "hurdle")
    if combine == "expected_value":
        value = probability * spend_if_returns
    elif combine == "hurdle":
        value = spend_if_returns
    else:
        raise ValueError("regression.combine must be expected_value or hurdle")
    spend = np.where(decision == 1, value, 0.0)
    return probability, decision, spend


def run_predict(config: dict, root: Path) -> None:
    """Predict the test set and write ``submission.csv`` (Kaggle) and ``regression_predictions.csv``.

    Raises if the test IDs do not match ``sample_submission.csv`` in count and order.
    """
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
    predictions = pd.DataFrame({cols["id"]: frame[cols["id"]], cols["classification_target"]: decision,
                                cols["regression_target"]: spend})
    predictions = predictions[predictions[cols["classification_target"]] == 1]
    submission.to_csv(output / "submission.csv", index=False)
    predictions.to_csv(output / "regression_predictions.csv", index=False)
    print(f"submission: {len(submission)} rows; regression_predictions: {len(predictions)} rows")
