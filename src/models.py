"""Scikit-learn estimator registries and pipelines."""
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor, RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from src.preprocessing import make_preprocessor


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
    estimator = registry[name](**params)
    return Pipeline([("prep", make_preprocessor(config)), ("model", estimator)])
