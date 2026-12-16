"""Predict one JSON or key=value purchase."""
import json
from pathlib import Path

import pandas as pd

from src.predict import infer
from src.data import attach_customers, customer_history

def _value(text: str):
    """Turn '250' into 250.0; keep text such as dates or categories unchanged."""
    try:
        return float(text)
    except ValueError:
        return text


def run_client(config: dict, root: Path, input_path: Path | None, fields: list[str]) -> None:
    """Score a single purchase and print its probability, decision and expected spend as JSON.

    The purchase comes either from a JSON file (``--input``) or from ``key=value`` arguments,
    never both. Missing fields are allowed; the pipeline imputes them.
    """
    if input_path and fields:
        raise ValueError("Use either --input or key=value arguments")
    if not input_path and not fields:
        raise ValueError("Give a purchase: --input <file.json> or key=value fields (see the README)")
    if input_path:
        purchase = json.loads(input_path.read_text(encoding="utf-8"))
    else:
        purchase = {}
        for field in fields:
            key, separator, value = field.partition("=")
            if not separator:
                raise ValueError(f"Expected key=value: {field}")
            purchase[key] = _value(value)
    if not isinstance(purchase, dict):
        raise ValueError("Purchase must be a JSON object")
    for key, value in customer_history(purchase, config, root).items():
        purchase.setdefault(key, value)
    frame = attach_customers(pd.DataFrame([purchase]), config, root)
    probability, decision, spend = infer(frame, config, root)
    print(json.dumps({"repeat_probability": float(probability[0]),
                      "repeat_decision": int(decision[0]),
                      "expected_90d_spend": float(spend[0])}))
