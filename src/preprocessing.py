"""Fold-safe preprocessing for the customer repurchase pipeline.

The module is organised in four layers, mirroring notebook
``02_features_and_preprocessing.ipynb``:

1. ``clean_training_rows``  - training-only row filter (drops fully empty rows).
2. Stateless row-level steps (``RowCleaner``, ``FeatureEngineer``, ``FeatureSelector``):
   validity rules -> NaN, flags, ``custo_ratio``, date features, removal of redundant
   columns and typing. They learn nothing from the data, so they cannot leak.
3. ``make_preprocessor``    - the stateful ``ColumnTransformer`` (log1p, imputation with
   missing indicators, scaling, rare-category grouping and encoding). It is fitted
   inside every cross-validation fold by ``models.make_pipeline``.
4. ``build_preprocessing_pipeline`` - layers 2 and 3 chained, from a raw joined purchase
   frame to the final numeric matrix.

Everything is driven by ``config.yaml`` (``cleaning``, ``features`` and ``preprocessing``).
"""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (FunctionTransformer, OneHotEncoder, OrdinalEncoder, RobustScaler,
                                   StandardScaler, TargetEncoder)

from src.cleaning import clean
from src.features import feature_columns
from src.imputation import MissingValueHandler

FIRST_PURCHASE_FLAG = "is_first_purchase"
COHORT_2015_FLAG = "is_2015_cohort"
COST_RATIO = "custo_ratio"


# ---------------------------------------------------------------------------
# 1. Training-only row filter
# ---------------------------------------------------------------------------
def empty_row_mask(frame: pd.DataFrame, config: dict) -> pd.Series:
    """Return True for rows whose purchase payload is entirely blank.

    The payload is every column except the row ID, the customer ID, the two targets and the
    attached customer attributes (``clientes.keep``). In the training file 65 rows carry only
    ``ID``, ``customer_id`` and ``repeat_purchase_90d`` (notebook 01, section 4.1).
    """
    cols = config["columns"]
    ignored = {cols["id"], cols["customer_id"], cols["classification_target"], cols["regression_target"],
               *config["clientes"]["keep"]}
    payload = [c for c in frame.columns if c not in ignored]
    if not payload:
        return pd.Series(False, index=frame.index)
    return frame[payload].isna().all(axis=1)


def clean_training_rows(frame: pd.DataFrame, config: dict | None = None) -> pd.DataFrame:
    """Drop the fully empty training rows (they keep a label but no information).

    Use on the training frame only: the test set must keep every row, because predictions are
    matched to ``sample_submission.csv`` by ID. With ``config=None`` the project's
    ``config.yaml`` is read from disk (handy in notebooks).
    """
    if config is None:
        import yaml
        from pathlib import Path
        config = yaml.safe_load((Path(__file__).resolve().parents[1] / "config.yaml").read_text(encoding="utf-8"))
    if not config["cleaning"].get("drop_empty_training_rows", True):
        return frame
    return frame.loc[~empty_row_mask(frame, config)].copy()


# ---------------------------------------------------------------------------
# 2. Stateless row-level steps
# ---------------------------------------------------------------------------
def add_purchase_flags(frame: pd.DataFrame, config: dict | None = None) -> pd.DataFrame:
    """Add ``is_first_purchase`` and ``is_2015_cohort`` (notebook 01, sections 9.2 and 3.4).

    ``is_first_purchase`` separates a legitimate "no history" null (``prior_purchase_count == 0``,
    603 train rows) from a defective blank on a customer with history (193 rows).
    ``is_2015_cohort`` marks the 2015 bulk-loaded accounts (664 customers) whose
    ``customer_since_year`` is probably a default value.
    """
    frame = frame.copy()
    count = pd.to_numeric(frame.get("prior_purchase_count", pd.Series(np.nan, index=frame.index)), errors="coerce")
    frame[FIRST_PURCHASE_FLAG] = (count == 0).astype("float64").where(count.notna())
    year = pd.to_numeric(frame.get("customer_since_year", pd.Series(np.nan, index=frame.index)), errors="coerce")
    frame[COHORT_2015_FLAG] = (year == 2015).astype("float64")
    return frame


def add_cost_ratio(frame: pd.DataFrame, config: dict | None = None) -> pd.DataFrame:
    """Add ``custo_ratio = Custo / Total Liquido`` with a safe division.

    Rows with a missing or non-positive net total, and any infinite result, become NaN.
    Only the row's own values are used, so the ratio is computable at purchase time.
    """
    frame = frame.copy()
    cost = pd.to_numeric(frame.get("Custo", pd.Series(np.nan, index=frame.index)), errors="coerce")
    net = pd.to_numeric(frame.get("Total Liquido", pd.Series(np.nan, index=frame.index)), errors="coerce")
    ratio = cost / net.where(net > 0)
    frame[COST_RATIO] = ratio.replace([np.inf, -np.inf], np.nan).astype("float64")
    return frame


def add_date_features(frame: pd.DataFrame, config: dict) -> pd.DataFrame:
    """Add the configured ``month`` / ``day_of_week`` features from the purchase date."""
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

def add_new_features(frame: pd.DataFrame, config: dict) -> pd.DataFrame:
    """Add any new features that are not part of the original dataset."""
    frame = frame.copy()
    EPS = 1e-5

    required_cols = {
    "purchase_count_30d",
    "purchase_count_90d",
    "purchase_count_365d",
    "spend_90d",
    "spend_365d",
    "Total Liquido",
    "prior_mean_purchase_value",
    "customer_tenure_days",
    "prior_purchase_count",
    "prior_total_spend",
    "days_since_previous_purchase",
    "prior_mean_gap_days",
    "prior_std_gap_days",
    "Total Desc_ Global",
    "Total Desc_ Linha",
    "Total Bruto",
    "Custo",
    "N_ Detalhes",
    "Total Portes",
    "invoice_count_current_purchase",
    }

    missing_cols = required_cols - set(frame.columns)

    if not missing_cols:
        frame["freq_ratio_30_to_90"] = frame["purchase_count_30d"] / (frame["purchase_count_90d"] + EPS)
        frame["freq_ratio_90_to_365"] = frame["purchase_count_90d"] / (frame["purchase_count_365d"] + EPS)
        
        frame["spend_ratio_90_to_365"] = frame["spend_90d"] / (frame["spend_365d"] + EPS)
        frame["recent_vs_historical_ticket"] = frame["Total Liquido"] / (frame["prior_mean_purchase_value"] + EPS)
        
        tenure_years = (frame["customer_tenure_days"] / 365.25) + EPS
        frame["purchases_per_tenure_year"] = frame["prior_purchase_count"] / tenure_years
        frame["spend_per_tenure_year"] = frame["prior_total_spend"] / tenure_years
        
        frame["gap_ratio_to_mean"] = frame["days_since_previous_purchase"] / (frame["prior_mean_gap_days"] + EPS)
        frame["gap_zscore"] = (frame["days_since_previous_purchase"] - frame["prior_mean_gap_days"]) / (frame["prior_std_gap_days"] + EPS)
        
        frame["expected_purchases_in_90d"] = 90.0 / (frame["prior_mean_gap_days"] + EPS)
        frame["is_frequent_90d_buyer"] = (frame["prior_mean_gap_days"] <= 90).astype(int)
        frame["gap_cv"] = frame["prior_std_gap_days"] / (frame["prior_mean_gap_days"] + EPS)
        
        frame["total_discount"] = frame["Total Desc_ Global"] + frame["Total Desc_ Linha"]
        frame["discount_rate"] = frame["total_discount"] / (frame["Total Bruto"] + EPS)
        
        frame["gross_margin"] = frame["Total Liquido"] - frame["Custo"]
        
        frame["avg_line_item_value"] = frame["Total Liquido"] / (frame["N_ Detalhes"] + EPS)
        frame["has_shipping_fee"] = (frame["Total Portes"] > 0).astype(int)
        frame["is_multi_invoice"] = (frame["invoice_count_current_purchase"] > 1).astype(int)
    else:
        print(f"Skipping feature engineering. Missing columns: {missing_cols}")
    
    return frame


def engineer_features(frame: pd.DataFrame, config: dict) -> pd.DataFrame:
    """Run every stateless feature-engineering step on a cleaned frame (no column selection)."""
    frame = add_purchase_flags(frame, config)
    frame = add_cost_ratio(frame, config)
    frame = add_date_features(frame, config)
    return add_new_features(frame, config)


def drop_redundant_columns(frame: pd.DataFrame, config: dict) -> pd.DataFrame:
    """Drop the columns listed in ``features.redundant`` (``Total a Pagar`` and ``Total Liquido``).

    ``Total a Pagar = Total Liquido + Total Imp_`` exactly, so both are derivable from the
    kept totals (notebook 01, section 9.3). The raw columns stay available *before* this step
    for the ratio and for the regression proxy target.
    """
    return frame.drop(columns=[c for c in config["features"].get("redundant", []) if c in frame.columns])

def drop_columns(frame: pd.DataFrame, config: dict) -> pd.DataFrame:
    """Drop the columns listed in ``features.drop`` (``ID``, ``random_noise``, etc.).

    This is a convenience for the notebook: the columns are already dropped by
    ``drop_redundant_columns`` and by the column transformer, so this step is not needed in
    production.
    """
    return frame.drop(columns=[c for c in config["features"].get("drop", []) if c in frame.columns])

def select_and_type(frame: pd.DataFrame, config: dict) -> pd.DataFrame:
    """Return only the configured feature columns with stable dtypes (float64 / object)."""
    frame = drop_redundant_columns(frame, config)
    frame = drop_columns(frame, config)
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
    """Base class for stateless, config-driven DataFrame transformers."""

    def __init__(self, config: dict) -> None:
        self.config = config

    def fit(self, X: pd.DataFrame, y: pd.Series | None = None) -> "_ConfigTransformer":
        """Learn nothing; these steps are stateless."""
        return self


class RowCleaner(_ConfigTransformer):
    """Strip strings and apply the ``cleaning.validity_rules`` (out-of-range values -> NaN)."""

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Return ``cleaning.clean(X)``."""
        return clean(X, self.config)


class FeatureEngineer(_ConfigTransformer):
    """Add flags, ``custo_ratio`` and date features."""

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Return ``engineer_features(X)``."""
        return engineer_features(X, self.config)


class FeatureSelector(_ConfigTransformer):
    """Drop redundant columns, then keep and type the configured feature columns."""

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Return ``select_and_type(X)``."""
        return select_and_type(X, self.config)

    def get_feature_names_out(self, input_features: list[str] | None = None) -> np.ndarray:
        """Return the configured feature names, numeric first."""
        numeric, categorical = feature_columns(self.config)
        return np.array([*numeric, *categorical], dtype=object)


# ---------------------------------------------------------------------------
# 3. Stateful column transformer
# ---------------------------------------------------------------------------
def make_missing_handler(config: dict):
    enabled = (config.get("missing_values") or {}).get("enabled", False)
    return MissingValueHandler(config) if enabled else "passthrough"


def log1p_nonnegative(values: np.ndarray) -> np.ndarray:
    """``log1p`` for skewed, non-negative values; NaN is preserved and negatives are clipped to 0."""
    return np.log1p(np.clip(values, 0, None))


class RareCategoryGrouper(BaseEstimator, TransformerMixin):
    """Group categories seen fewer than ``min_frequency`` times in fit into ``other_label``.

    The frequent levels are learned in ``fit`` only, so unseen test categories are mapped to the
    same ``other_label``. It gives ordinal and target encoders the rare-level handling that
    ``OneHotEncoder(min_frequency=...)`` already provides natively.
    """

    def __init__(self, min_frequency: int = 10, other_label: str = "Other") -> None:
        self.min_frequency = min_frequency
        self.other_label = other_label

    def fit(self, X: pd.DataFrame | np.ndarray, y: pd.Series | None = None) -> "RareCategoryGrouper":
        """Store, per column, the categories seen at least ``min_frequency`` times."""
        frame = pd.DataFrame(X)
        self.columns_ = list(frame.columns)
        self.frequent_ = {c: set(frame[c].value_counts().loc[lambda s: s >= self.min_frequency].index)
                          for c in self.columns_}
        self.n_features_in_ = len(self.columns_)
        return self

    def transform(self, X: pd.DataFrame | np.ndarray) -> pd.DataFrame:
        """Replace every category not stored in ``fit`` by ``other_label``."""
        frame = pd.DataFrame(X, columns=self.columns_).copy()
        for column in self.columns_:
            frame[column] = frame[column].where(frame[column].isin(self.frequent_[column]), self.other_label)
        return frame.astype(object)

    def get_feature_names_out(self, input_features: list[str] | None = None) -> np.ndarray:
        """Return the input column names (grouping does not change the columns)."""
        return np.asarray(self.columns_, dtype=object)


def _scaler(name: str) -> StandardScaler | RobustScaler | None:
    """Return the scaler named in ``preprocessing.scaler``, or None for no scaling."""
    scalers = {"None": None, "standard": StandardScaler, "robust": RobustScaler}
    if name not in scalers:
        raise ValueError(f"preprocessing.scaler must be one of {sorted(scalers)}")
    return None if scalers[name] is None else scalers[name]()


def _encoder(options: dict) -> OneHotEncoder | OrdinalEncoder | TargetEncoder:
    """Return the categorical encoder named in ``preprocessing.encoder``.

    Unseen test categories never raise: one-hot maps them to the infrequent column (all zeros if
    there is none), ordinal to -1.
    """
    name = options["encoder"]
    if name == "onehot":
        return OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=options["onehot_min_frequency"],
                             sparse_output=False)
    if name == "ordinal":
        return OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
    if name == "target":
        return TargetEncoder(target_type="continuous")
    raise ValueError("preprocessing.encoder must be onehot, ordinal or target")


def _numeric_steps(options: dict, log: bool = False) -> list[tuple[str, BaseEstimator]]:
    """Return the numeric steps: optional ``log1p``, imputation (with indicators) and optional scaler."""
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
    """Build the configured ``ColumnTransformer`` (unfitted) for the frame made by ``make_features``.

    Numeric: optional ``log1p`` on the skewed columns, median imputation with missing-value
    indicators, optional scaler. Categorical: constant ``Missing`` imputation, optional
    rare-level grouping (ordinal / target encoders) and the chosen encoder. Fit on training
    folds only; the same fitted object is applied unchanged to validation and test data.
    """
    numeric, categorical = feature_columns(config)
    options = config["preprocessing"]
    log_columns = [c for c in options.get("log1p_columns", []) if c in numeric] if options.get("log1p") else []
    plain_columns = [c for c in numeric if c not in log_columns]
    categorical_steps = [("impute", SimpleImputer(strategy="constant", fill_value=options["categorical_imputer"]))]
    if options["encoder"] != "onehot" and options.get("rare_min_frequency"):
        categorical_steps.append(("rare", RareCategoryGrouper(min_frequency=options["rare_min_frequency"])))
    categorical_steps.append(("encode", _encoder(options)))
    blocks = []
    if log_columns:
        blocks.append(("numeric_log", Pipeline(_numeric_steps(options, log=True)), log_columns))
    blocks.append(("numeric", Pipeline(_numeric_steps(options)), plain_columns))
    blocks.append(("categorical", Pipeline(categorical_steps), categorical))
    return ColumnTransformer(blocks)


# ---------------------------------------------------------------------------
# 4. Complete pipeline from a raw joined frame
# ---------------------------------------------------------------------------
def build_preprocessing_pipeline(config: dict) -> Pipeline:
    """Chain row cleaning, feature engineering, selection and ``make_preprocessor``.

    Input: a raw purchase frame joined with the customer table (``data.purchases``). Output: the
    final numeric matrix. Training rows must first go through ``clean_training_rows``.
    """
    return Pipeline([
        ("clean", RowCleaner(config)),
        ("engineer", FeatureEngineer(config)),
        ("select", FeatureSelector(config)),
        ("missing", make_missing_handler(config)),
        ("columns", make_preprocessor(config)),
    ])
