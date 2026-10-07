"""Build the same named features for training and inference."""
import pandas as pd

from src.cleaning import clean


def feature_columns(config):
    spec = config["features"]
    numeric = [*spec["numeric"], *spec["date_features"]]
    categorical = spec["categorical"]
    names = [*numeric, *categorical]
    forbidden = set(spec["drop"]) | set(config["columns"].values())
    if len(names) != len(set(names)) or forbidden.intersection(names):
        raise ValueError("Feature lists contain duplicates or forbidden columns")
    return numeric, categorical


def make_features(frame, config):
    frame = clean(frame, config)
    numeric, categorical = feature_columns(config)
    date_column = config["columns"]["date"]
    date = pd.to_datetime(frame[date_column] if date_column in frame else pd.Series(pd.NaT, index=frame.index), errors="coerce")
    if "month" in config["features"]["date_features"]:
        frame["month"] = date.dt.month
    if "day_of_week" in config["features"]["date_features"]:
        frame["day_of_week"] = date.dt.dayofweek
    for column in numeric:
        if column not in frame:
            frame[column] = float("nan")
        frame[column] = pd.to_numeric(frame[column], errors="coerce").astype("float64")
    for column in categorical:
        if column not in frame:
            frame[column] = pd.NA
        frame[column] = frame[column].map(lambda value: str(value) if pd.notna(value) else None).astype(object)
    return frame[[*numeric, *categorical]]
