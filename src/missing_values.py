"""Missing-value mechanism diagnostics used in notebook 01."""
import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency


def cramers_v_table(table):
    """Bias-corrected Cramer's V of a contingency table."""
    n = table.to_numpy().sum()
    r, k = table.shape
    if n < 2 or min(r, k) < 2:
        return np.nan
    phi2 = max(0.0, chi2_contingency(table)[0] / n - (k - 1) * (r - 1) / (n - 1))
    r_c, k_c = r - (r - 1) ** 2 / (n - 1), k - (k - 1) ** 2 / (n - 1)
    return float(np.sqrt(phi2 / min(k_c - 1, r_c - 1))) if min(k_c - 1, r_c - 1) > 0 else np.nan


def group_rare_categories(series, min_level=20):
    """Collapse infrequent categories in a Series into a single fallback label so sparse, noisy categories
    do not artificially inflate Cramér's V scores."""
    counts = series.value_counts()
    return series.where(~series.isin(counts[counts < min_level].index), "other")


def verdict(g, m):
    """g: the column's row of gap_table; m: its row of mechanism."""
    informative = g["p (chi2 vs target)"] < 0.01 and abs(g["target rate | missing"] - g["target rate | present"]) >= 0.05
    if g["% of gaps on first purchases"] >= 95:
        label, action = "structural (first purchase)", "constant fill + is_first_purchase, do not impute"
    elif m["max_cramers_v"] >= 0.9:
        label, action = "explained by a rule", "read top_predictors; handle with a rule, not an imputer"
    elif g["% of gaps on first purchases"] >= 50:
        label, action = "partly structural", "constant fill for first purchases, impute the rest"
    elif m["max_cramers_v"] < 0.1:
        label, action = "MCAR-like", "median / mode"
    elif m["max_cramers_v"] >= 0.2:
        label, action = "MAR", "model-based imputer that can see the top predictors"
    else:
        label, action = "weak pattern", "median / mode, compare with a model-based imputer"

    if informative:
        label, action = label + " + MNAR-suspect", action + " + _was_missing flag"
    return label, action


def build_decision(gap_table, mechanism):
    """One row per column: counts, mechanism evidence, verdict and suggested action."""
    verdicts = pd.DataFrame({col: verdict(gap_table.loc[col], mechanism.loc[col]) for col in gap_table.index},
                            index=["mechanism", "action"]).T
    return gap_table[["n_missing", "% missing"]].join(mechanism).join(verdicts)
