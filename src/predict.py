"""Batch prediction from saved models. Never retrains."""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from .data import load_customers, make_parent
from .features import prepare


def predict_rows(purchases, config):
    paths = config["paths"]
    if not Path(paths["classifier"]).exists() or not Path(paths["regressor"]).exists():
        raise FileNotFoundError("Train both tasks before predicting")
    x = prepare(purchases, load_customers(config), config, strict=False)
    classifier = joblib.load(paths["classifier"])
    regressor = joblib.load(paths["regressor"])
    probability = classifier.predict_proba(x)[:, 1]
    decision = (probability >= config["classification"]["threshold"]).astype(int)
    spend = np.where(decision == 1, np.maximum(regressor.predict(x), 0), 0)
    return probability, decision, spend


def predict(config):
    columns = config["columns"]
    test = pd.read_csv(config["paths"]["test"])
    if test[columns["id"]].duplicated().any():
        raise ValueError("Test IDs are not unique")
    _, decisions, spend = predict_rows(test, config)
    predictions = pd.DataFrame({columns["id"]: test[columns["id"]],
                                columns["classification_target"]: decisions,
                                columns["regression_target"]: spend})
    sample = pd.read_csv(config["paths"]["sample_submission"])
    if set(sample[columns["id"]]) != set(test[columns["id"]]):
        raise ValueError("Submission IDs differ from test IDs")
    ordered = sample[[columns["id"]]].merge(predictions, on=columns["id"], how="left", validate="one_to_one")
    out = Path(config["paths"]["outputs"])
    submission = out / "submission.csv"
    regression = out / "regression_predictions.csv"
    make_parent(submission)
    ordered[[columns["id"], columns["classification_target"]]].to_csv(submission, index=False)
    ordered.to_csv(regression, index=False)
    print(f"Saved {submission}: {len(ordered)} rows")
    print(f"Saved {regression}: {len(ordered)} rows")
