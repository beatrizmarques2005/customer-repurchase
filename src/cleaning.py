"""Row-preserving value repairs."""
import pandas as pd


def is_text(series):
    return series.dtype == object or pd.api.types.is_string_dtype(series.dtype)


def clean(frame, config):
    frame = frame.copy()
    if config["cleaning"]["strip_strings"]:
        for column in [c for c in frame.columns if is_text(frame[c])]:
            frame[column] = frame[column].map(lambda value: value.strip() if isinstance(value, str) else value)
            frame[column] = frame[column].replace("", pd.NA)
    for column, bounds in config["cleaning"]["validity_rules"].items():
        if column not in frame:
            continue
        values = pd.to_numeric(frame[column], errors="coerce")
        if "min" in bounds:
            values = values.mask(values < bounds["min"])
        if "max" in bounds:
            values = values.mask(values > bounds["max"])
        frame[column] = values
    return frame
