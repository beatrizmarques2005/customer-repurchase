"""Fold-fitted preprocessing for numeric and categorical columns."""
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, RobustScaler, StandardScaler

SCALERS = {"none": None, "standard": StandardScaler, "robust": RobustScaler}
ENCODERS = {
    "onehot": lambda: OneHotEncoder(handle_unknown="ignore", sparse_output=False),
    "ordinal": lambda: OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
}


def build_preprocessor(config):
    opts = config["preprocessing"]
    if opts["scaler"] not in SCALERS:
        raise ValueError("Unknown scaler")
    if opts["encoder"] not in ENCODERS:
        raise ValueError("Unknown encoder")
    numeric = [("impute", SimpleImputer(strategy=opts["numeric_imputer"], keep_empty_features=True))]
    if SCALERS[opts["scaler"]]:
        numeric.append(("scale", SCALERS[opts["scaler"]]()))
    categorical = Pipeline([
        ("impute", SimpleImputer(strategy=opts["categorical_imputer"],
                                 fill_value="Missing", keep_empty_features=True)),
        ("encode", ENCODERS[opts["encoder"]]()),
    ])
    return ColumnTransformer([
        ("numeric", Pipeline(numeric), config["features"]["numeric"]),
        ("categorical", categorical, config["features"]["categorical"]),
    ])
