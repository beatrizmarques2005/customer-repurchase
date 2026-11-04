"""Build the same named features for training and inference."""
from src.cleaning import clean


def feature_columns(config):
    spec = config["features"]
    numeric = [*spec["numeric"], *spec["date_features"]]
    categorical = spec["categorical"]
    names = [*numeric, *categorical]
    forbidden = set(spec["drop"]) | set(spec.get("redundant", [])) | set(config["columns"].values())
    if len(names) != len(set(names)) or forbidden.intersection(names):
        raise ValueError("Feature lists contain duplicates or forbidden columns")
    return numeric, categorical


def make_features(frame, config):
    """Clean, engineer (flags, cost ratio, date features) and select the configured columns.

    The stateless row-level steps live in ``src.preprocessing``; the import is local to avoid a cycle.
    """
    from src.preprocessing import engineer_features, select_and_type

    frame = clean(frame, config)
    frame = engineer_features(frame, config)
    return select_and_type(frame, config)
