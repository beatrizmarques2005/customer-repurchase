"""Estimator registries, feature selection and scikit-learn pipelines."""
from typing import Any

import numpy as np
from scipy import sparse
from sklearn.base import BaseEstimator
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
from xgboost import XGBClassifier

from src.preprocessing import make_preprocessor, make_missing_handler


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
    "hist_gradient_boosting": HistGradientBoostingRegressor,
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
    """
    Keeps features chosen by at least `min_votes` of three models, fitted on training folds only:
    - Random Forest (above-mean feature importance)
    - Gradient Boosting (above-mean feature importance)
    - L1-penalized linear model: LogisticRegression (classification) or Lasso (regression)
    """

    def __init__(self, task: str = "classification", min_votes: int = 2, random_state=None):
        self.task = task
        self.min_votes = min_votes
        self.random_state = random_state

    def fit(self, X, y):
        # GradientBoosting requires dense input if OneHotEncoder produced a sparse matrix
        X_dense = X.toarray() if sparse.issparse(X) else np.asarray(X)

        if self.task == "classification":
            forest = RandomForestClassifier(
                n_estimators=200, min_samples_leaf=20, random_state=self.random_state, n_jobs=-1
            ).fit(X_dense, y)
            booster = GradientBoostingClassifier(random_state=self.random_state).fit(X_dense, y)
            l1_model = sk_make_pipeline(
                StandardScaler(),
                LogisticRegression(penalty="l1", C=0.05, solver="liblinear", random_state=self.random_state),
            ).fit(X_dense, y)
            l1_coefs = np.abs(l1_model[-1].coef_[0])

        elif self.task == "regression":
            forest = RandomForestRegressor(
                n_estimators=200, min_samples_leaf=20, random_state=self.random_state, n_jobs=-1
            ).fit(X_dense, y)
            booster = GradientBoostingRegressor(random_state=self.random_state).fit(X_dense, y)
            l1_model = sk_make_pipeline(
                StandardScaler(),
                Lasso(alpha=0.05, max_iter=5000, random_state=self.random_state),
            ).fit(X_dense, y)
            l1_coefs = np.abs(l1_model[-1].coef_)

        else:
            raise ValueError(f"Unknown task: {self.task!r}. Expected 'classification' or 'regression'.")

        forest_vote = (forest.feature_importances_ > forest.feature_importances_.mean()).astype(int)
        booster_vote = (booster.feature_importances_ > booster.feature_importances_.mean()).astype(int)
        l1_vote = (l1_coefs > 1e-8).astype(int)

        self.votes_ = forest_vote + booster_vote + l1_vote
        self.support_ = self.votes_ >= self.min_votes

        # Fallback: if zero features pass min_votes (e.g., high alpha/low C), keep top-voted features
        if not np.any(self.support_):
            self.support_ = self.votes_ >= self.votes_.max()

        return self

    def _get_support_mask(self):
        return self.support_


def make_pipeline(config: dict, task: str) -> Pipeline:
    """Build the unfitted ``prep -> model`` pipeline for the model named in ``config[task]``.
    
    Stochastic models get ``random_state = seed`` unless the config sets one, for reproducibility.
    """
    spec = config[task]
    registry = CLASSIFIERS if task == "classification" else REGRESSORS
    name = spec["model"]
    params = dict(spec["params"])
    if name in STOCHASTIC:
        params.setdefault("random_state", config["seed"])
    steps = [("missing", make_missing_handler(config)), ("prep", make_preprocessor(config))]
    sel_cfg = spec.get("selection") or config.get("selection") or {}
    if sel_cfg.get("enabled", False):
        steps.append((
            "select",
            VoteSelector(
                task=task,
                min_votes=sel_cfg.get("min_votes", 2),
                random_state=config["seed"],
            ),
        ))

    steps.append(("model", registry[name](**params)))
    return Pipeline(steps)

