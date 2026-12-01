"""Scikit-learn estimator registries, feature selection and pipelines."""
import numpy as np
from scipy import sparse
from sklearn.base import BaseEstimator
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import (
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.feature_selection import SelectorMixin
from sklearn.linear_model import Lasso, LogisticRegression, Ridge
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline, make_pipeline as sk_make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from src.preprocessing import make_preprocessor, make_missing_handler


CLASSIFIERS = {
    "dummy": DummyClassifier,
    "logistic_regression": LogisticRegression,
    "knn": KNeighborsClassifier,
    "decision_tree": DecisionTreeClassifier,
    "random_forest": RandomForestClassifier,
    "hist_gradient_boosting": HistGradientBoostingClassifier,
}
REGRESSORS = {
    "dummy": DummyRegressor,
    "ridge": Ridge,
    "random_forest": RandomForestRegressor,
    "hist_gradient_boosting": HistGradientBoostingRegressor,
}
STOCHASTIC = {"decision_tree", "random_forest", "hist_gradient_boosting", "logistic_regression"}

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

