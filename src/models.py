"""Estimator registries, feature selection and scikit-learn pipelines."""
import warnings
from typing import Any

import numpy as np
from scipy import sparse

from sklearn.base import BaseEstimator
from sklearn.exceptions import ConvergenceWarning
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import (
    AdaBoostClassifier,
    BaggingClassifier,
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.feature_selection import SelectorMixin
from sklearn.linear_model import Lasso, LogisticRegression, Ridge
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline, make_pipeline as sk_make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.random_projection import SparseRandomProjection
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.compose import TransformedTargetRegressor
from xgboost import XGBClassifier, XGBRegressor

from src.history import add_history
from src.preprocessing import make_preprocessor, make_missing_handler, OutlierClipper


def adaboost(max_depth: int = 1, **params: Any) -> AdaBoostClassifier:
    """Build AdaBoost with a decision tree whose depth can be set in the configuration."""
    return AdaBoostClassifier(estimator=DecisionTreeClassifier(max_depth=max_depth), **params)


def oblique_random_forest(
    n_estimators: int = 100,
    n_components: int = 10,
    density: float | str = "auto",
    random_state: int | None = None,
    n_jobs: int | None = None,
    **tree_params: Any,
) -> BaggingClassifier:
    """Bag decision trees that each split on their own sparse random projection."""
    tree_params.setdefault("max_features", "sqrt")
    oblique_tree = Pipeline([
        ("project", SparseRandomProjection(n_components=n_components, density=density)),
        ("tree", DecisionTreeClassifier(**tree_params)),
    ])
    return BaggingClassifier(
        estimator=oblique_tree, n_estimators=n_estimators, random_state=random_state, n_jobs=n_jobs
    )


CLASSIFIERS = {
    "dummy": DummyClassifier,
    "logistic_regression": LogisticRegression,
    "knn": KNeighborsClassifier,
    "decision_tree": DecisionTreeClassifier,
    "random_forest": RandomForestClassifier,
    "oblique_random_forest": oblique_random_forest,
    "adaboost": adaboost,
    "gradient_boosting": GradientBoostingClassifier,
    "hist_gradient_boosting": HistGradientBoostingClassifier,
    "naive_bayes": GaussianNB,
    "xgboost": XGBClassifier,
}
REGRESSORS = {
    "dummy": DummyRegressor,
    "ridge": Ridge,
    "decision_tree": DecisionTreeRegressor,
    "random_forest": RandomForestRegressor,
    "gradient_boosting": GradientBoostingRegressor,
    "hist_gradient_boosting": HistGradientBoostingRegressor,
    "xgboost": XGBRegressor,
}
STOCHASTIC = {
    "adaboost",
    "decision_tree",
    "gradient_boosting",
    "hist_gradient_boosting",
    "logistic_regression",
    "oblique_random_forest",
    "random_forest",
    "xgboost",
}


class VoteSelector(SelectorMixin, BaseEstimator):
    """Keep the features voted by at least ``min_votes`` of three models fitted on the training fold.

    ``n_probes`` random N(0, 1) columns are appended before fitting. A model votes for a feature when its
    importance (random forest, gradient boosting) or absolute L1 coefficient (logistic regression for
    classification, Lasso for regression) is above the highest value reached by a probe.
    """

    def __init__(self, task: str = "classification", min_votes: int = 2, n_probes: int = 5,
                 forest_n_estimators: int = 200, booster_n_estimators: int = 100, random_state=None):
        self.task = task
        self.min_votes = min_votes
        self.n_probes = n_probes
        self.forest_n_estimators = forest_n_estimators
        self.booster_n_estimators = booster_n_estimators
        self.random_state = random_state

    def fit(self, X, y):
        X_dense = X.toarray() if sparse.issparse(X) else np.asarray(X, dtype=float)
        n_features = X_dense.shape[1]
        probes = np.random.default_rng(self.random_state).standard_normal((X_dense.shape[0], self.n_probes))
        X_probe = np.hstack([X_dense, probes])

        if self.task == "classification":
            forest = RandomForestClassifier(
                n_estimators=self.forest_n_estimators, min_samples_leaf=20, random_state=self.random_state, n_jobs=-1
            ).fit(X_probe, y)
            booster = GradientBoostingClassifier(
                n_estimators=self.booster_n_estimators, random_state=self.random_state
            ).fit(X_probe, y)
            l1_model = sk_make_pipeline(
                StandardScaler(),
                LogisticRegression(l1_ratio=1.0, C=0.05, solver="liblinear", random_state=self.random_state),
            ).fit(X_probe, y)
            l1_coefs = np.abs(l1_model[-1].coef_[0])

        elif self.task == "regression":
            forest = RandomForestRegressor(
                n_estimators=self.forest_n_estimators, min_samples_leaf=20, random_state=self.random_state, n_jobs=-1
            ).fit(X_probe, y)
            booster = GradientBoostingRegressor(
                n_estimators=self.booster_n_estimators, random_state=self.random_state
            ).fit(X_probe, y)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", ConvergenceWarning)
                l1_model = sk_make_pipeline(
                    StandardScaler(),
                    Lasso(alpha=0.05, max_iter=5000, random_state=self.random_state),
                ).fit(X_probe, y)
            l1_coefs = np.abs(l1_model[-1].coef_)

        else:
            raise ValueError(f"Unknown task: {self.task!r}. Expected 'classification' or 'regression'.")

        def vote(scores):
            return (scores[:n_features] > scores[n_features:].max()).astype(int)

        self.votes_ = vote(forest.feature_importances_) + vote(booster.feature_importances_) + vote(l1_coefs)
        self.support_ = self.votes_ >= self.min_votes

        # If no feature reaches min_votes, keep the most voted ones.
        if not np.any(self.support_):
            self.support_ = self.votes_ >= self.votes_.max()

        return self

    def _get_support_mask(self):
        return self.support_


def make_pipeline(config: dict, task: str) -> Pipeline:
    """Build the task pipeline, applying its preprocessing and outlier overrides to shared defaults.

    missing -> outliers (optional) -> prep -> select (optional) -> scale (``<task>.scale``) -> model.
    With ``customer_history`` on for the task, a ``history`` step comes before ``missing``.
    The first two steps get only the config sections they read: with the whole config, changing the model
    or the number of trials would make the cache refit them.
    """
    spec = config[task]
    config = config.copy()
    for key in ("preprocessing", "outliers"):
        if key in spec:
            config[key] = {**(config.get(key) or {}), **spec[key]}
    registry = CLASSIFIERS if task == "classification" else REGRESSORS
    name = spec["model"]
    params = dict(spec["params"].get(name, {}))
    if name in STOCHASTIC:
        params.setdefault("random_state", config["seed"])
    steps = [("missing", make_missing_handler({key: config.get(key) for key in ("missing_values", "seed")}))]
    if (config.get("outliers") or {}).get("enabled", False):
        steps.append(("outliers", OutlierClipper({"outliers": config["outliers"]})))
    steps.append(("prep", make_preprocessor(config)))
    if task in (config.get("customer_history") or {}).get("tasks", []):
        add_history(steps, config)   # new first step, and its features in "prep"
    sel_cfg = spec.get("selection") or {}
    if sel_cfg.get("enabled", False):
        # Every key except "enabled" is a VoteSelector argument.
        selector_params = {key: value for key, value in sel_cfg.items() if key != "enabled"}
        steps.append(("select", VoteSelector(task=task, random_state=config["seed"], **selector_params)))
    if name in spec.get("scale", []):
        steps.append(("scale", StandardScaler()))
    steps.append(("model", registry[name](**params)))
    return Pipeline(steps)
