"""Customer-history features built from the training purchases made before each purchase."""
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline

from src.data import purchases
from src.features import history_keys, make_features
from src.preprocessing import _numeric_steps, clean_training_rows

ROOT = Path(__file__).resolve().parents[1]
WINDOW_DAYS = 90   # fixed by the target, repeat_purchase_90d
CATEGORIES = ["salesperson", "payment_type", "transport_method"]
CYCLES = ["median_days", "current_to_median", "share_30", "share_60", "share_90", "relative_mad", "recent_to_older"]
COMMERCIAL = ["ticket_to_median", "ticket_rank", "recent_ticket_ratio", "ticket_relative_mad", "mean_discount",
              "discount_delta", "discounted_share", *[f"{c}_unfamiliarity" for c in CATEGORIES]]
AVAILABLE = ["customer_repeat_rate", *CYCLES, *COMMERCIAL]


def repeat_rate(age: np.ndarray, returned: np.ndarray, options: dict) -> float:
    """Smoothed share of earlier purchases that led to a return; ``age`` is the days since each window closed."""
    known = (age > 0) & ~np.isnan(returned)        # only windows that ended before this purchase
    half_life = options["half_life_days"]
    weight = np.exp2(-age[known] / half_life) if half_life else np.ones(known.sum())
    total = weight.sum() + options["smoothing"]
    if total == 0:
        return options["prior"]
    return (weight @ returned[known] + options["smoothing"] * options["prior"]) / total


def cycle_features(gaps: np.ndarray, current: float) -> dict:
    """Typical interval between the customer's purchases and how the current one compares."""
    gaps = gaps[gaps > 0]
    if not len(gaps):
        return {}
    median = np.median(gaps)
    out = {"median_days": median, **{f"share_{d}": (gaps <= d).mean() for d in (30, 60, 90)}}
    if current > 0:
        out["current_to_median"] = current / median
    if len(gaps) >= 3:
        out["relative_mad"] = np.median(np.abs(gaps - median)) / median
    observed = np.append(gaps, current) if current > 0 else gaps
    if len(observed) >= 6:
        out["recent_to_older"] = np.median(observed[-3:]) / np.median(observed[:-3])
    return out


def commercial_features(past: pd.DataFrame, row: pd.Series, amount: str) -> dict:
    """Value, discount and habits of the current purchase against the customer's earlier ones."""
    amounts, discounts = past[amount].to_numpy(), past["discount_rate"].to_numpy()
    median, typical = np.median(amounts), np.mean(discounts)
    out = {"mean_discount": typical, "discount_delta": row["discount_rate"] - typical,
           "discounted_share": (discounts > 0).mean()}
    valid_median = np.isfinite(median) and median > 0
    if pd.notna(row[amount]):
        if valid_median:
            out["ticket_to_median"] = row[amount] / median
        out["ticket_rank"] = ((amounts < row[amount]).mean() + (amounts <= row[amount]).mean()) / 2
    if len(amounts) >= 3 and valid_median:
        out["ticket_relative_mad"] = np.median(np.abs(amounts - median)) / median
    for column in CATEGORIES:
        seen = Counter(past[column].dropna())
        if seen and pd.notna(row[column]):
            out[f"{column}_unfamiliarity"] = 1 - seen[row[column]] / sum(seen.values())
    return out


class CustomerHistory(TransformerMixin, BaseEstimator):
    """Add ``customer_history.features`` and remove the lookup keys.

    ``fit`` only learns the last date of the training fold and keeps every purchase of ``train.csv`` up to it.
    Reading the file matters in regression: its rows are only the purchases followed by a return, which would
    give an incomplete history. A purchase sees only earlier ones, so validation and test rows never see each other.
    """

    def __init__(self, config: dict) -> None:
        """Store the config sections needed to load and clean the purchases."""
        self.config = config

    def fit(self, X: pd.DataFrame, y: pd.Series | None = None) -> "CustomerHistory":
        """Keep the purchases of each customer up to the last date of the training fold."""
        options = self.config["customer_history"]
        unknown = set(options["features"]) - set(AVAILABLE)
        if unknown:
            raise ValueError(f"Unknown customer_history.features: {sorted(unknown)}")
        key, date, _ = history_keys(self.config)
        frame = clean_training_rows(purchases(self.config, ROOT, "train"), self.config)
        table = make_features(frame, self.config)
        table["returned"] = pd.to_numeric(frame[self.config["columns"]["classification_target"]], errors="coerce")
        table[date] = pd.to_datetime(table[date], errors="coerce")
        cutoff = pd.to_datetime(X[date], errors="coerce").max()
        table = table[table[date] <= cutoff].sort_values(date, kind="stable")
        self.history_ = {}
        for customer, past in table.groupby(key, sort=False):
            past = past.reset_index(drop=True)
            past["gap"] = self._gap(past, past.shift(), date)
            self.history_[customer] = past
        return self

    @staticmethod
    def _gap(row: pd.DataFrame | pd.Series, previous: pd.DataFrame | pd.Series,
             date: str) -> pd.Series | float:
        """Days since the previous purchase; when missing, the date difference if no purchase is skipped."""
        gap = row["days_since_previous_purchase"]
        consecutive = row["prior_purchase_count"] == previous["prior_purchase_count"] + 1
        if isinstance(row, pd.DataFrame):
            return gap.where((gap > 0) | ~consecutive, (row[date] - previous[date]).dt.days)
        return float((row[date] - previous[date]).days) if not gap > 0 and consecutive else gap

    def _row_features(self, row: pd.Series, key: str, date: str, amount: str) -> dict:
        """Features of one purchase; the ones that cannot be computed are left out (NaN)."""
        options = self.config["customer_history"]["repeat_rate"]
        past = self.history_.get(row[key]) if pd.notna(row[key]) else None
        n = 0 if past is None or pd.isna(row[date]) else past[date].searchsorted(row[date], side="left")
        if n == 0:
            return {"customer_repeat_rate": options["prior"]}
        past = past.iloc[:n]
        age = (row[date] - past[date]).dt.days.to_numpy() - WINDOW_DAYS
        return {"customer_repeat_rate": repeat_rate(age, past["returned"].to_numpy(dtype=float), options),
                **cycle_features(past["gap"].to_numpy(dtype=float), self._gap(row, past.iloc[-1], date)),
                **commercial_features(past, row, amount)}

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Compute the features of each purchase from the stored history and drop the lookup keys."""
        key, date, amount = keys = history_keys(self.config)
        if not set(keys) <= set(X.columns):
            raise ValueError("This model was trained with customer_history: turn it on in config.yaml, or retrain")
        rows = X.assign(**{date: pd.to_datetime(X[date], errors="coerce"),
                           amount: pd.to_numeric(X[amount], errors="coerce")})
        new = pd.DataFrame([self._row_features(row, key, date, amount) for _, row in rows.iterrows()],
                           index=X.index).reindex(columns=AVAILABLE)
        # Mean ticket of the last 90 days (this purchase included) over the older mean: uses only the row itself.
        older_n = rows["prior_purchase_count"] - rows["purchase_count_90d"]
        older_spend = rows["prior_total_spend"] - rows["spend_90d"]
        recent = (rows["spend_90d"] + rows[amount]) / (rows["purchase_count_90d"] + 1)
        valid = (older_n > 0) & (older_spend > 0) & (rows["purchase_count_90d"] > 0)
        new["recent_ticket_ratio"] = recent * older_n / older_spend.where(valid)
        wanted = self.config["customer_history"]["features"]
        return X.drop(columns=list(keys)).join(new[wanted].astype("float64"))


def add_history(steps: list, config: dict) -> None:
    """Add customer history and optionally place repeat rate before one-hot features as in V111.

    Requires ``cv.strategy`` to be ``time`` because shuffled folds can include a validation purchase
    in the history of a later training purchase by the same customer.
    """
    if config["cv"]["strategy"] != "time":
        raise ValueError("Customer history requires cv.strategy='time'.")
    history = config["customer_history"]
    # Without the sections of the models and the tuning, so that changing them does not make the cache refit this step.
    data_config = {key: value for key, value in config.items()
                   if key not in ("classification", "regression", "tuning", "cv")}
    numeric = Pipeline(_numeric_steps(config["preprocessing"])) if history["impute"] else "passthrough"
    blocks = dict(steps)["prep"].transformers
    columns = list(history["features"])
    if history.get("repeat_rate_before_categories") and "customer_repeat_rate" in columns:
        position = next(i for i, block in enumerate(blocks) if block[0] == "categorical")
        blocks.insert(position, ("repeat_rate", numeric, ["customer_repeat_rate"]))
        columns.remove("customer_repeat_rate")
    if columns:
        blocks.append(("history", numeric, columns))
    steps.insert(0, ("history", CustomerHistory(data_config)))
