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


def history_keys(config: dict) -> list[str]:
    """Columns the customer-history step needs besides the features; empty when no task uses it."""
    if not (config.get("customer_history") or {}).get("tasks"):
        return []
    return [config["columns"]["customer_id"], config["columns"]["date"], config["client"]["history_amount_column"]]


def make_features(frame: pd.DataFrame, config: dict) -> pd.DataFrame:
    """Clean, engineer and select the configured feature columns (same code for train, test and client)."""
    from src.preprocessing import engineer_features, select_and_type

    frame = clean(frame, config)
    frame = engineer_features(frame, config)
    inputs = select_and_type(frame, config)
    for column in history_keys(config):
        inputs[column] = frame.get(column, pd.NA)
    return inputs
