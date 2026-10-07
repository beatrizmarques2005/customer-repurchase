"""Explicit scikit-learn model registries."""
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import (HistGradientBoostingClassifier, HistGradientBoostingRegressor,
                              RandomForestClassifier, RandomForestRegressor)
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from .preprocessing import build_preprocessor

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
SEEDED = {"random_forest", "hist_gradient_boosting", "decision_tree", "logistic_regression"}


def build_pipeline(task, config):
    settings = config[task]
    registry = CLASSIFIERS if task == "classification" else REGRESSORS
    name = settings["model"]
    if name not in registry:
        raise ValueError(f"Unknown {task} model: {name}")
    params = dict(settings.get("params") or {})
    if name in SEEDED:
        params.setdefault("random_state", config["seed"])
    return Pipeline([("prep", build_preprocessor(config)), ("model", registry[name](**params))])
