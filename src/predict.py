"""Load fitted models and write prediction tables."""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from src.data import path, purchases
from src.features import make_features
from src.results import load_run, main_model_file


def decision_threshold(config: dict, root: Path) -> float:
    """Return ``threshold`` from the config, or the tuned one saved by ``train`` when it is ``auto``."""
    if config["threshold"] != "auto":
        return float(config["threshold"])
    file = path(config, root, "models_dir") / "threshold.json"
    if not file.exists():
        raise FileNotFoundError("threshold: auto needs models/threshold.json: "
                                "run `python main.py train --task classification` first")
    return float(json.loads(file.read_text(encoding="utf-8"))["threshold"])


def load_model(config: dict, root: Path, task: str, name: str | None = None) -> tuple[Pipeline, dict]:
    """The main model with the current config, or the saved run ``name`` with the config of its report.

    A saved run is a snapshot: its features, ``regression.combine`` and (for a classifier) the threshold
    it was trained with are used, whatever the current config says.
    """
    models_dir = path(config, root, "models_dir")
    if name is None:
        return joblib.load(main_model_file(models_dir, task)), config
    model, report = load_run(models_dir, path(config, root, "reports_dir"), task, name)
    run_config = report["config"]
    if "threshold" in report:                      # classifier runs: the number it decided with
        run_config = {**run_config, "threshold": report["threshold"]}
    return model, run_config


def classify(frame: pd.DataFrame, classifier: Pipeline, config: dict,
             threshold: float) -> tuple[np.ndarray, np.ndarray]:
    """Probability of returning and decision (``probability >= threshold``) for each purchase."""
    probability = classifier.predict_proba(make_features(frame, config))[:, 1]
    return probability, (probability >= threshold).astype(int)


def estimate_spend(frame: pd.DataFrame, regressor: Pipeline, config: dict, probability: np.ndarray,
                   decision: np.ndarray) -> np.ndarray:
    """90-day spend: 0 when the decision is 0, otherwise the regressor's spend (``regression.combine:
    hurdle``) or that spend times the probability of returning (``expected_value``). Clipped at 0."""
    spend_if_returns = np.maximum(0, regressor.predict(make_features(frame, config)))
    combine = config["regression"].get("combine", "hurdle")
    if combine == "expected_value":
        value = probability * spend_if_returns
    elif combine == "hurdle":
        value = spend_if_returns
    else:
        raise ValueError("regression.combine must be expected_value or hurdle")
    return np.where(decision == 1, value, 0.0)


def infer(frame: pd.DataFrame, config: dict, root: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Score purchases with the main models and return ``(probability, decision, spend)``."""
    classifier, _ = load_model(config, root, "classification")
    regressor, _ = load_model(config, root, "regression")
    probability, decision = classify(frame, classifier, config, decision_threshold(config, root))
    return probability, decision, estimate_spend(frame, regressor, config, probability, decision)


def run_predict(config: dict, root: Path, classifier_name: str | None = None,
                regressor_name: str | None = None) -> None:
    """Predict the test set.

    Without names, the main models write ``submission.csv`` (Kaggle) and ``regression_predictions.csv``.
    ``classifier_name`` writes only ``submission_<name>.csv``. ``regressor_name`` writes only
    ``regression_predictions_<name>.csv`` (``..._with_<classifier>`` when both are given), keeping the
    purchases the classifier in use predicts to return. Raises if the test IDs do not match
    ``sample_submission.csv`` in count and order.
    """
    submission_type = config["submission_output"]
    if submission_type not in {"label", "probability"}:
        raise ValueError("submission_output must be label or probability")
    write_submission = classifier_name is not None or regressor_name is None
    write_predictions = regressor_name is not None or classifier_name is None
    # Load every model first, so a wrong name fails before any file is written.
    classifier, classifier_config = load_model(config, root, "classification", classifier_name)
    if write_predictions:
        regressor, regressor_config = load_model(config, root, "regression", regressor_name)

    frame = purchases(config, root, "test")
    cols = config["columns"]
    threshold = decision_threshold(classifier_config, root)
    probability, decision = classify(frame, classifier, classifier_config, threshold)
    print(f"classifier: {classifier_name or 'main'} (threshold {threshold})")
    output = path(config, root, "outputs_dir")
    output.mkdir(parents=True, exist_ok=True)

    if write_submission:
        submission = pd.DataFrame({cols["id"]: frame[cols["id"]], cols["classification_target"]:
                                   decision if submission_type == "label" else probability})
        sample = pd.read_csv(path(config, root, "sample_submission"))
        if len(submission) != len(sample) or submission[cols["id"]].tolist() != sample[cols["id"]].tolist():
            raise ValueError("Test IDs differ from sample submission")
        file = output / (f"submission_{classifier_name}.csv" if classifier_name else "submission.csv")
        submission.to_csv(file, index=False)
        print(f"written: {file.relative_to(root)} ({len(submission)} rows)")

    if write_predictions:
        spend = estimate_spend(frame, regressor, regressor_config, probability, decision)
        print(f"regressor: {regressor_name or 'main'}")
        predictions = pd.DataFrame({cols["id"]: frame[cols["id"]], cols["classification_target"]: decision,
                                    cols["regression_target"]: spend})
        predictions = predictions[predictions[cols["classification_target"]] == 1]
        suffix = f"_{regressor_name}" if regressor_name else ""
        if regressor_name and classifier_name:     # not the same file as `--regressor` alone
            suffix += f"_with_{classifier_name}"
        file = output / f"regression_predictions{suffix}.csv"
        predictions.to_csv(file, index=False)
        print(f"written: {file.relative_to(root)} ({len(predictions)} rows)")
