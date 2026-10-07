"""Score a single purchase given as JSON or key=value arguments."""
import json
from pathlib import Path

import pandas as pd

from .predict import predict_rows


def parse_purchase(path, pairs):
    purchase = {}
    if path:
        with Path(path).open(encoding="utf-8") as handle:
            purchase = json.load(handle)
    if not isinstance(purchase, dict):
        raise ValueError("Input must be a JSON object")
    for pair in pairs:
        if "=" not in pair:
            raise ValueError(f"Expected key=value: {pair}")
        key, value = pair.split("=", 1)
        try:
            purchase[key] = json.loads(value)
        except json.JSONDecodeError:
            purchase[key] = value
    return purchase


def client(config, path=None, pairs=()):
    purchase = parse_purchase(path, pairs)
    probability, decision, spend = predict_rows(pd.DataFrame([purchase]), config)
    print(f"Repurchase probability: {probability[0]:.4f}")
    print(f"Will repurchase in 90 days: {'yes' if decision[0] else 'no'}")
    print(f"Expected 90-day spend: {spend[0]:.2f}")
