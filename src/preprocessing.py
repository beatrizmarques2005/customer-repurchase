"""Row filter, stateless feature engineering and the fold-safe column preprocessing."""
import numpy as np
import pandas as pd

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (FunctionTransformer, OneHotEncoder, OrdinalEncoder, RobustScaler,
                                   StandardScaler, TargetEncoder)
from sklearn.utils.multiclass import type_of_target

from src.cleaning import clean
from src.features import feature_columns
from src.imputation import MissingValueHandler

FIRST_PURCHASE_FLAG = "is_first_purchase"
COHORT_2015_FLAG = "is_2015_cohort"
COST_RATIO = "custo_ratio"


def empty_row_mask(frame: pd.DataFrame, config: dict) -> pd.Series:
    """True for rows whose purchase fields are all blank (IDs, targets and customer columns ignored)."""
    cols = config["columns"]
    ignored = {cols["id"], cols["customer_id"], cols["classification_target"], cols["regression_target"],
               *config["clientes"]["keep"]}
    payload = [c for c in frame.columns if c not in ignored]
    if not payload:
        return pd.Series(False, index=frame.index)
    return frame[payload].isna().all(axis=1)


def clean_training_rows(frame: pd.DataFrame, config: dict) -> pd.DataFrame:
    """Drop the fully empty training rows. Never used on test, which must keep every row."""
    if not config["cleaning"].get("drop_empty_training_rows", True):
        return frame
    return frame.loc[~empty_row_mask(frame, config)].copy()


def _numeric(frame: pd.DataFrame, column: str) -> pd.Series:
    return pd.to_numeric(frame[column], errors="coerce") if column in frame else pd.Series(np.nan, index=frame.index)


def add_purchase_flags(frame: pd.DataFrame, config: dict | None = None) -> pd.DataFrame:
    """Add ``is_first_purchase`` (no earlier purchase) and ``is_2015_cohort`` (customer since 2015)."""
    frame = frame.copy()
    count = _numeric(frame, "prior_purchase_count")
    frame[FIRST_PURCHASE_FLAG] = (count == 0).astype("float64").where(count.notna())
    frame[COHORT_2015_FLAG] = (_numeric(frame, "customer_since_year") == 2015).astype("float64")
    return frame


def add_cost_ratio(frame: pd.DataFrame, config: dict | None = None) -> pd.DataFrame:
    """Add ``custo_ratio = Custo / Total Liquido`` (NaN when the net total is missing or not positive)."""
    frame = frame.copy()
    frame[COST_RATIO] = _safe_div(_numeric(frame, "Custo"), _numeric(frame, "Total Liquido")).astype("float64")
    return frame


def add_date_features(frame: pd.DataFrame, config: dict) -> pd.DataFrame:
    """Add the configured ``month`` and ``day_of_week`` of the purchase date."""
    frame = frame.copy()
    date_column = config["columns"]["date"]
    date = pd.to_datetime(frame[date_column] if date_column in frame else pd.Series(pd.NaT, index=frame.index),
                          errors="coerce")
    wanted = config["features"]["date_features"]
    if "month" in wanted:
        frame["month"] = date.dt.month
    if "day_of_week" in wanted:
        frame["day_of_week"] = date.dt.dayofweek
    return frame


def _safe_div(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    """``numerator / denominator``, NaN where the denominator is missing or not positive."""
    return (numerator / denominator.where(denominator > 0)).replace([np.inf, -np.inf], np.nan)


def add_new_features(frame: pd.DataFrame, config: dict) -> pd.DataFrame:
    """Add ratios that describe the purchase relative to the customer's own history."""
    frame = frame.copy()
    required = [
        "purchase_count_30d", "purchase_count_90d", "purchase_count_365d", "spend_90d", "spend_365d",
        "Total Liquido", "prior_mean_purchase_value", "customer_tenure_days", "prior_purchase_count",
        "prior_total_spend", "days_since_previous_purchase", "prior_mean_gap_days", "prior_std_gap_days",
        "Total Desc_ Global", "Total Desc_ Linha", "Total Bruto", "Custo", "N_ Detalhes", "Total Portes",
        "invoice_count_current_purchase",
    ]
    for c in required:
        frame[c] = _numeric(frame, c)

    # A ratio is 0 when the longer window has no activity.
    frame["freq_ratio_30_to_90"] = _safe_div(frame["purchase_count_30d"], frame["purchase_count_90d"]).fillna(0)
    frame["freq_ratio_90_to_365"] = _safe_div(frame["purchase_count_90d"], frame["purchase_count_365d"]).fillna(0)
    frame["spend_ratio_90_to_365"] = _safe_div(frame["spend_90d"], frame["spend_365d"]).fillna(0)
    frame["recent_vs_historical_ticket"] = _safe_div(frame["Total Liquido"], frame["prior_mean_purchase_value"])

    tenure_years = frame["customer_tenure_days"] / 365.25
    frame["purchases_per_tenure_year"] = _safe_div(frame["prior_purchase_count"], tenure_years).fillna(0)
    frame["spend_per_tenure_year"] = _safe_div(frame["prior_total_spend"], tenure_years).fillna(0)

    frame["gap_ratio_to_mean"] = _safe_div(frame["days_since_previous_purchase"], frame["prior_mean_gap_days"])
    frame["gap_zscore"] = _safe_div(frame["days_since_previous_purchase"] - frame["prior_mean_gap_days"],
                                    frame["prior_std_gap_days"])
    frame["expected_purchases_in_90d"] = _safe_div(pd.Series(90.0, index=frame.index), frame["prior_mean_gap_days"])
    frame["is_frequent_90d_buyer"] = (frame["prior_mean_gap_days"] <= 90).astype(int)
    frame["gap_cv"] = _safe_div(frame["prior_std_gap_days"], frame["prior_mean_gap_days"])

    frame["total_discount"] = frame["Total Desc_ Global"] + frame["Total Desc_ Linha"]
    frame["discount_rate"] = _safe_div(frame["total_discount"], frame["Total Bruto"])
    frame["gross_margin"] = frame["Total Liquido"] - frame["Custo"]
    frame["avg_line_item_value"] = _safe_div(frame["Total Liquido"], frame["N_ Detalhes"])
    frame["has_shipping_fee"] = (frame["Total Portes"] > 0).astype(int)
    frame["is_multi_invoice"] = (frame["invoice_count_current_purchase"] > 1).astype(int)
    return frame


def engineer_features(frame: pd.DataFrame, config: dict) -> pd.DataFrame:
    """Run every stateless feature-engineering step on a cleaned frame."""
    frame = add_purchase_flags(frame, config)
    frame = add_cost_ratio(frame, config)
    frame = add_date_features(frame, config)
    return add_new_features(frame, config)


def drop_redundant_columns(frame: pd.DataFrame, config: dict) -> pd.DataFrame:
    """Drop ``features.redundant`` (``Total a Pagar = Total Liquido + Total Imp_``)."""
    return frame.drop(columns=[c for c in config["features"].get("redundant", []) if c in frame.columns])


def drop_columns(frame: pd.DataFrame, config: dict) -> pd.DataFrame:
    """Drop ``features.drop`` (IDs, date, targets, ``random_noise``)."""
    return frame.drop(columns=[c for c in config["features"].get("drop", []) if c in frame.columns])


def select_and_type(frame: pd.DataFrame, config: dict) -> pd.DataFrame:
    """Keep only the configured feature columns, as float64 (numeric) or object (categorical)."""
    frame = drop_columns(drop_redundant_columns(frame, config), config)
    numeric, categorical = feature_columns(config)
    frame = frame.copy()
    for column in numeric:
        if column not in frame:
            frame[column] = float("nan")
        frame[column] = pd.to_numeric(frame[column], errors="coerce").astype("float64")
    for column in categorical:
        if column not in frame:
            frame[column] = pd.NA
        frame[column] = frame[column].map(lambda value: str(value) if pd.notna(value) else None).astype(object)
    return frame[[*numeric, *categorical]]


class _ConfigTransformer(BaseEstimator, TransformerMixin):
    """Base class for the stateless, config-driven steps (``fit`` learns nothing)."""

    def __init__(self, config: dict) -> None:
        self.config = config

    def fit(self, X: pd.DataFrame, y: pd.Series | None = None) -> "_ConfigTransformer":
        return self


class RowCleaner(_ConfigTransformer):
    """Strip strings and set values outside ``cleaning.validity_rules`` to NaN."""

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return clean(X, self.config)


class FeatureEngineer(_ConfigTransformer):
    """Add the engineered features."""

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return engineer_features(X, self.config)


class FeatureSelector(_ConfigTransformer):
    """Keep and type the configured feature columns."""

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return select_and_type(X, self.config)

    def get_feature_names_out(self, input_features: list[str] | None = None) -> np.ndarray:
        numeric, categorical = feature_columns(self.config)
        return np.array([*numeric, *categorical], dtype=object)


def make_missing_handler(config: dict):
    """``MissingValueHandler`` when ``missing_values.enabled``, otherwise a passthrough step."""
    enabled = (config.get("missing_values") or {}).get("enabled", False)
    return MissingValueHandler(config) if enabled else "passthrough"


def log1p_nonnegative(values: np.ndarray) -> np.ndarray:
    """``log1p`` with negatives clipped to 0; NaN is kept."""
    return np.log1p(np.clip(values, 0, None))


class OutlierClipper(BaseEstimator, TransformerMixin):
    """Clip ``outliers.columns`` to IQR fences or quantiles learned on the training fold."""

    def __init__(self, config: dict) -> None:
        self.config = config

    def fit(self, X, y=None):
        spec = self.config.get("outliers") or {}
        X = pd.DataFrame(X)
        self.bounds_ = {}
        for c in [c for c in spec.get("columns", []) if c in X]:
            s = pd.to_numeric(X[c], errors="coerce")
            if spec.get("method", "iqr") == "iqr":
                q1, q3 = s.quantile([0.25, 0.75])
                k = spec.get("factor", 1.5) * (q3 - q1)
                self.bounds_[c] = (q1 - k, q3 + k)
            else:
                self.bounds_[c] = tuple(s.quantile([spec.get("lower", 0.01), spec.get("upper", 0.99)]))
        return self

    def transform(self, X):
        X = pd.DataFrame(X).copy()
        for c, (lo, hi) in self.bounds_.items():
            X[c] = pd.to_numeric(X[c], errors="coerce").clip(lo, hi)
        return X


class RareCategoryGrouper(BaseEstimator, TransformerMixin):
    """Map categories seen fewer than ``min_frequency`` times in fit (and unseen ones) to ``other_label``."""

    def __init__(self, min_frequency: int = 10, other_label: str = "Other") -> None:
        self.min_frequency = min_frequency
        self.other_label = other_label

    def fit(self, X: pd.DataFrame | np.ndarray, y: pd.Series | None = None) -> "RareCategoryGrouper":
        frame = pd.DataFrame(X)
        self.columns_ = list(frame.columns)
        self.frequent_ = {c: set(frame[c].value_counts().loc[lambda s: s >= self.min_frequency].index)
                          for c in self.columns_}
        self.n_features_in_ = len(self.columns_)
        return self

    def transform(self, X: pd.DataFrame | np.ndarray) -> pd.DataFrame:
        frame = pd.DataFrame(X, columns=self.columns_).copy()
        for column in self.columns_:
            frame[column] = frame[column].where(frame[column].isin(self.frequent_[column]), self.other_label)
        return frame.astype(object)

    def get_feature_names_out(self, input_features: list[str] | None = None) -> np.ndarray:
        return np.asarray(self.columns_, dtype=object)


def _scaler(name: str) -> StandardScaler | RobustScaler | None:
    scalers = {"None": None, "standard": StandardScaler, "robust": RobustScaler}
    if name not in scalers:
        raise ValueError(f"preprocessing.scaler must be one of {sorted(scalers)}")
    return None if scalers[name] is None else scalers[name]()


class SeededFolds:
    """Five shuffled folds with a fixed seed, for the target encoder's internal cross-fitting.

    Stratified for a class target and plain for a continuous one, as ``TargetEncoder(random_state=seed)`` did
    before that argument was deprecated in scikit-learn 1.9. The same encoder serves both tasks, so the kind of
    folds is chosen from ``y`` when it is fitted.
    """

    def __init__(self, seed: int | None = None, n_splits: int = 5) -> None:
        self.seed = seed
        self.n_splits = n_splits

    def get_n_splits(self, X=None, y=None, groups=None) -> int:
        return self.n_splits

    def split(self, X, y, groups=None):
        folds = StratifiedKFold if type_of_target(y) in ("binary", "multiclass") else KFold
        return folds(n_splits=self.n_splits, shuffle=True, random_state=self.seed).split(X, y)


def _encoder(options: dict, seed: int | None = None) -> OneHotEncoder | OrdinalEncoder | TargetEncoder:
    """The ``preprocessing.encoder``; unseen categories never raise. ``seed`` fixes the target encoder's folds."""
    name = options["encoder"]
    if name == "onehot":
        return OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=options["onehot_min_frequency"],
                             sparse_output=False)
    if name == "ordinal":
        return OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
    if name == "target":
        return TargetEncoder(target_type="auto", cv=SeededFolds(seed))
    raise ValueError("preprocessing.encoder must be onehot, ordinal or target")


def _numeric_steps(options: dict, log: bool = False) -> list[tuple[str, BaseEstimator]]:
    steps = []
    if log:
        steps.append(("log1p", FunctionTransformer(log1p_nonnegative, feature_names_out="one-to-one")))
    steps.append(("impute", SimpleImputer(strategy=options["numeric_imputer"], keep_empty_features=True,
                                          add_indicator=options.get("add_missing_indicator", False))))
    scaler = _scaler(options["scaler"])
    if scaler is not None:
        steps.append(("scale", scaler))
    return steps


def make_preprocessor(config: dict) -> ColumnTransformer:
    """Unfitted ColumnTransformer: optional log1p, imputation and scaling of numeric columns; encoding of categoricals."""
    numeric, categorical = feature_columns(config)
    options = config["preprocessing"]
    log_columns = [c for c in options.get("log1p_columns", []) if c in numeric] if options.get("log1p") else []
    plain_columns = [c for c in numeric if c not in log_columns]
    categorical_steps = [("impute", SimpleImputer(strategy="constant", fill_value=options["categorical_imputer"]))]
    if options["encoder"] != "onehot" and options.get("rare_min_frequency"):
        categorical_steps.append(("rare", RareCategoryGrouper(min_frequency=options["rare_min_frequency"])))
    categorical_steps.append(("encode", _encoder(options, config.get("seed"))))
    blocks = []
    if log_columns:
        blocks.append(("numeric_log", Pipeline(_numeric_steps(options, log=True)), log_columns))
    blocks.append(("numeric", Pipeline(_numeric_steps(options)), plain_columns))
    blocks.append(("categorical", Pipeline(categorical_steps), categorical))
    return ColumnTransformer(blocks)


def build_preprocessing_pipeline(config: dict) -> Pipeline:
    """Raw joined frame -> final matrix (used in notebook 02; training uses ``models.make_pipeline``)."""
    return Pipeline([
        ("clean", RowCleaner(config)),
        ("engineer", FeatureEngineer(config)),
        ("select", FeatureSelector(config)),
        ("missing", make_missing_handler(config)),
        ("columns", make_preprocessor(config)),
    ])
