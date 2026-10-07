"""Build named features without using identifiers or targets."""
import numpy as np
import pandas as pd

from .cleaning import clean
from .data import join_customers


def prepare(purchases, customers, config, strict=True):
    columns = config["columns"]
    selected = config["features"]["numeric"] + config["features"]["categorical"]
    forbidden = set(config["features"]["drop"]) | {
        columns["id"], columns["customer"], columns["date"],
        columns["classification_target"], columns["regression_target"],
    }
    if forbidden.intersection(selected) or len(selected) != len(set(selected)):
        raise ValueError("Feature lists contain duplicates, identifiers, dates or targets")
    data = clean(join_customers(purchases, customers, config), config)
    if columns["date"] in data:
        date = pd.to_datetime(data[columns["date"]], errors="coerce")
    else:
        date = pd.Series(pd.NaT, index=data.index)
    data["purchase_month"] = date.dt.month
    data["purchase_dayofweek"] = date.dt.dayofweek
    missing = set(selected) - set(data.columns)
    if strict and missing:
        raise ValueError(f"Missing feature columns: {sorted(missing)}")
    for column in missing:
        data[column] = np.nan
    for column in config["features"]["numeric"]:
        data[column] = pd.to_numeric(data[column], errors="coerce").replace([np.inf, -np.inf], np.nan)
    for column in config["features"]["categorical"]:
        data[column] = data[column].map(lambda value: str(value) if pd.notna(value) else np.nan).astype(object)
    return data[selected]
