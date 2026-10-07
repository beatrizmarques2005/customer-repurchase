"""Construct a fold-safe column transformer."""
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, RobustScaler, StandardScaler, TargetEncoder

from src.features import feature_columns


def make_preprocessor(config):
    numeric, categorical = feature_columns(config)
    options = config["preprocessing"]
    numeric_steps = [("impute", SimpleImputer(strategy=options["numeric_imputer"], keep_empty_features=True))]
    scalers = {"none": None, "standard": StandardScaler(), "robust": RobustScaler()}
    scaler = scalers[options["scaler"]]
    if scaler is not None:
        numeric_steps.append(("scale", scaler))
    encoders = {
        "onehot": OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=options["onehot_min_frequency"], sparse_output=False),
        "ordinal": OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
        "target": TargetEncoder(target_type="continuous"),
    }
    categorical_steps = [
        ("impute", SimpleImputer(strategy="constant", fill_value=options["categorical_imputer"])),
        ("encode", encoders[options["encoder"]]),
    ]
    return ColumnTransformer([
        ("numeric", Pipeline(numeric_steps), numeric),
        ("categorical", Pipeline(categorical_steps), categorical),
    ])
