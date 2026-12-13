"""Build the same named features for training and inference."""
import pandas as pd

from src.cleaning import clean
from src.imputation import missing_flag_names


def feature_columns(config: dict) -> tuple[list[str], list[str]]:
    """Return the configured ``(numeric, categorical)`` feature names.

    Raises if a name is repeated or is also an ID, date, target, dropped or redundant column,
    so a config mistake cannot leak the target into the model.
    """
    spec = config["features"]
    numeric = [*spec["numeric"], *spec["date_features"], *missing_flag_names(config)]
    categorical = spec["categorical"]
    names = [*numeric, *categorical]
    forbidden = set(spec["drop"]) | set(spec.get("redundant", [])) | set(config["columns"].values())
    if len(names) != len(set(names)) or forbidden.intersection(names):
        raise ValueError("Feature lists contain duplicates or forbidden columns")
    return numeric, categorical


def make_features(frame: pd.DataFrame, config: dict) -> pd.DataFrame:
    """Build model inputs, retaining lookup keys only when the classifier needs customer history."""
    from src.preprocessing import engineer_features, select_and_type

    frame = clean(frame, config)
    frame = engineer_features(frame, config)
    inputs = select_and_type(frame, config)
    if config.get("classification", {}).get("history", {}).get("enabled"):
        for key in ("customer_id", "date"):
            column = config["columns"][key]
            inputs[column] = frame.get(column, pd.NA)
    return inputs
