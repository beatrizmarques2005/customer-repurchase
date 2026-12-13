"""Customer repurchase features computed from completed training windows."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted


class CustomerRepeatRate(TransformerMixin, BaseEstimator):
    """Look up earlier outcomes from the fitted fold, even when transforming training rows.

    The inherited fit_transform calls fit then transform. Each lookup excludes purchases
    whose 90-day window ends on or after the row's date.
    """

    def __init__(self, customer: str, date: str, options: dict) -> None:
        """Store the lookup keys and history settings."""
        self.customer = customer
        self.date = date
        self.options = options

    def fit(self, X: pd.DataFrame, y: pd.Series | np.ndarray) -> "CustomerRepeatRate":
        """Store sorted dates and cumulative positive counts for each training customer."""
        if self.options["horizon_days"] < 90:
            raise ValueError("repeat_purchase_90d requires at least 90 days of history lag")
        n = self.options["last_n"]
        if n is not None and (not isinstance(n, int) or n < 1):
            raise ValueError("history.last_n must be a positive integer or null")
        if self.options["smoothing"] < 0 or not 0 <= self.options["prior"] <= 1:
            raise ValueError("Use non-negative smoothing and a prior between zero and one")
        rows = X[[self.customer, self.date]].copy()
        rows[self.date] = pd.to_datetime(rows[self.date], errors="coerce")
        rows["outcome"] = np.asarray(y)
        rows = rows.dropna().sort_values(self.date, kind="stable")
        self.history_ = {}
        for key, group in rows.groupby(self.customer, sort=False):
            dates = group[self.date].to_numpy(dtype="datetime64[D]")
            totals = np.r_[0, group["outcome"].to_numpy(dtype=float).cumsum()]
            self.history_[key] = (dates, totals)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Compute each rate independently and remove both lookup keys before preprocessing."""
        check_is_fitted(self, "history_")
        prior = self.options["prior"]
        weight = self.options["smoothing"]
        n = self.options["last_n"]
        rates = np.full(len(X), prior, dtype=float)
        dates = pd.to_datetime(X[self.date], errors="coerce").to_numpy(dtype="datetime64[D]")
        cutoffs = dates - np.timedelta64(self.options["horizon_days"], "D")
        for key, positions in X.groupby(self.customer, sort=False).indices.items():
            if key not in self.history_:
                continue
            past, totals = self.history_[key]
            positions = positions[~np.isnat(cutoffs[positions])]
            end = past.searchsorted(cutoffs[positions], side="left")
            known = end > 0
            end = end[known]
            start = 0 if n is None else np.maximum(0, end - n)
            positives = totals[end] - totals[start]
            rates[positions[known]] = (positives + weight * prior) / (end - start + weight)
        result = X.drop(columns=[self.customer, self.date])
        result["customer_repeat_rate"] = rates
        return result
