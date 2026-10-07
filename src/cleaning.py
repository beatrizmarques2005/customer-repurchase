"""Configurable missing-value and validity handling."""
import numpy as np
import pandas as pd


def clean(frame, config):
    result = frame.copy()
    if config["cleaning"]["strip_strings"]:
        for column in result.select_dtypes(include=["object", "string"]).columns:
            result[column] = result[column].map(
                lambda value: value.strip() if isinstance(value, str) else value
            ).replace("", np.nan)
    for column, bounds in config["cleaning"]["validity_rules"].items():
        if column not in result:
            continue
        values = pd.to_numeric(result[column], errors="coerce")
        if "min" in bounds:
            values = values.mask(values < bounds["min"])
        if "max" in bounds:
            values = values.mask(values > bounds["max"])
        result[column] = values.replace([np.inf, -np.inf], np.nan)
    return result
