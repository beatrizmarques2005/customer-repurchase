"""Config-driven missing-value handling (fit on train fold only)."""
import operator

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import RandomForestRegressor
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer, KNNImputer

FLAG_SUFFIX = "_was_missing"
_OPS = {
    "<": operator.lt,
    "<=": operator.le,
    ">": operator.gt,
    ">=": operator.ge,
    "==": operator.eq,
    "!=": operator.ne,
}


def missing_flag_names(config: dict) -> list[str]:
    """Return `<col>_was_missing` names to append to numeric_cols in preprocessor."""
    config_mv = config.get("missing_values") or {}
    if not config_mv.get("enabled", False):
        return []
    return [f"{col}{FLAG_SUFFIX}" for col in config_mv.get("flag_cols", [])]


def rule_mask(frame: pd.DataFrame, when: dict) -> pd.Series:
    """Boolean mask for `when = {column, op, value}`."""
    s, op = frame[when["column"]], when["op"]
    if op == "isna":
        return s.isna()
    if op == "notna":
        return s.notna()
    if op == "in":
        return s.isin(when["value"])
    return pd.Series(_OPS[op](pd.to_numeric(s, errors="coerce"), when["value"]), index=frame.index)


def explain_rule(frame: pd.DataFrame, column: str, when: dict) -> dict:
    """Check in the notebook how well a rule covers missing values of `column`."""
    when = when.get("when", when)
    missing = frame[column].isna()
    rule = rule_mask(frame, when)
    both = int((missing & rule).sum())
    return {
        "rows_matching_rule": int(rule.sum()),
        "missing_total": int(missing.sum()),
        "share_of_missing_explained": both / max(int(missing.sum()), 1),
        "share_of_rule_rows_missing": both / max(int(rule.sum()), 1),
    }


def _median(s: pd.Series) -> float:
    val = pd.to_numeric(s, errors="coerce").median()
    return 0.0 if pd.isna(val) else float(val)


def _mode(s: pd.Series):
    modes = s.dropna().mode()
    return modes.iloc[0] if len(modes) else None


def _build_imputer(options: dict, seed: int):
    strategy = options.get("strategy", "iterative")
    if strategy == "knn":
        return KNNImputer(n_neighbors=options.get("n_neighbors", 5))
    if strategy == "random_forest":
        rf = RandomForestRegressor(n_estimators=options.get("n_estimators", 50), random_state=seed, n_jobs=-1)
        return IterativeImputer(estimator=rf, max_iter=options.get("max_iter", 10), random_state=seed)
    return IterativeImputer(max_iter=options.get("max_iter", 10), random_state=seed)


class MissingValueHandler(BaseEstimator, TransformerMixin):
    def __init__(self, config: dict) -> None:
        self.config = config

    def fit(self, X: pd.DataFrame, y=None) -> "MissingValueHandler":
        spec = self.config.get("missing_values") or {}
        X = pd.DataFrame(X)
        first = pd.to_numeric(X.get(spec.get("structural_flag", "is_first_purchase"), 0), errors="coerce").eq(1)

        # medians and modes
        self.fill_values_ = {c: _median(X[c]) for c in spec.get("median_cols", [])}
        self.fill_values_.update({c: _median(X.loc[~first, c]) for c in spec.get("constant_and_impute_cols", [])})
        self.fill_values_.update({c: _mode(X[c]) for c in spec.get("mode_cols", [])})

        # group modes (e.g. commercial_region by commercial_zone)
        self.group_modes_ = {}
        for col, opts in spec.get("group_mode", {}).items():
            mapping = {lvl: _mode(grp[col]) for lvl, grp in X.groupby(opts["by"]) if _mode(grp[col]) is not None}
            self.group_modes_[col] = {"by": opts["by"], "map": mapping, "default": _mode(X[col])}

        # learned rule levels (e.g. island from commercial_region)
        self.learned_levels_ = {}
        for col in spec.get("rule_cols", []):
            rule = spec["rules"][col]
            if "learn_from" in rule:
                stats = X[col].isna().groupby(X[rule["learn_from"]]).agg(["mean", "size"])
                keep = stats[(stats["mean"] >= rule.get("min_rate", 0.99)) & (stats["size"] >= rule.get("min_count", 1))]
                self.learned_levels_[col] = list(keep.index)

        # model-based imputers (IterativeImputer / KNN / RF)
        self.models_ = {}
        seed = self.config.get("seed", 42)
        for col, opts in spec.get("model_cols", {}).items():
            cols = [col, *opts["predictors"]]
            target = pd.to_numeric(X[col], errors="coerce")
            imputer = None
            if target.notna().sum() >= opts.get("min_rows", 50):
                imputer = _build_imputer(opts, seed)
                imputer.fit(X[cols].apply(pd.to_numeric, errors="coerce"))
            self.models_[col] = {
                "cols": cols,
                "imputer": imputer,
                "fallback": _median(target),
                "clip_min": opts.get("clip_min"),
            }
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        spec = self.config.get("missing_values") or {}
        raw = pd.DataFrame(X).copy()
        out = raw.copy()
        first = pd.to_numeric(raw.get(spec.get("structural_flag", "is_first_purchase"), 0), errors="coerce").eq(1)

        # missing flags (before any imputation)
        flags = pd.DataFrame(
            {f"{c}{FLAG_SUFFIX}": raw[c].isna().astype("float64") for c in spec.get("flag_cols", [])},
            index=raw.index,
        )

        # first-purchase constants
        constants = spec.get("constants", {})
        for col in [*spec.get("constant_only_cols", []), *spec.get("constant_and_impute_cols", [])]:
            out[col] = out[col].mask(first & out[col].isna(), constants[col])

        # domain rules
        for col in spec.get("rule_cols", []):
            rule = spec["rules"][col]
            hit = rule_mask(raw, rule["when"]) if "when" in rule else raw[rule["learn_from"]].isin(self.learned_levels_[col])
            out[col] = out[col].mask(hit & out[col].isna(), rule["fill"])
            fb = spec["rules"][col].get("fallback")
            if fb is not None:
                out[col] = out[col].fillna(fb)

        # simple median / mode
        for col, val in self.fill_values_.items():
            if val is not None:
                out[col] = out[col].fillna(val)

        # group mode
        for col, grp in self.group_modes_.items():
            gap = out[col].isna()
            if gap.any():
                out.loc[gap, col] = raw.loc[gap, grp["by"]].map(grp["map"]).fillna(grp["default"])

        # model-based imputation
        for col, info in self.models_.items():
            gap = out[col].isna()
            if gap.any():
                if info["imputer"] is None:
                    pred = info["fallback"]
                else:
                    pred = info["imputer"].transform(raw.loc[gap, info["cols"]].apply(pd.to_numeric, errors="coerce"))[:, 0]
                if info["clip_min"] is not None:
                    pred = np.maximum(pred, info["clip_min"])
                out.loc[gap, col] = pred

        out[flags.columns] = flags
        return out
