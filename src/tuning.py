"""Optuna search over configured pipeline parameters."""
import tempfile
from contextlib import nullcontext

import optuna
import pandas as pd
from joblib import Memory
from sklearn.model_selection import cross_val_score

from src.evaluate import splitter
from src.models import make_pipeline


def tune(config: dict, task: str, x: pd.DataFrame, y: pd.Series, dates: pd.Series) -> tuple[dict, float]:
    """Search ``tuning.search_spaces.<task>.<model>`` with Optuna and return the best params and CV score.

    ``<model>`` is the one set in ``config[task].model``. Each trial is scored by the mean CV value
    of ``cv.<task>.selection_metric``, with the same splitter as ``evaluate``.
    With ``tuning.cache_enabled``, all trials share one joblib cache in a temporary folder (removed at
    the end, even on error): a step before the model is refitted only when its fold data or parameters change.
    """
    model = config[task]["model"]
    search_space = config["tuning"]["search_spaces"][task].get(model)
    if not search_space:
        raise ValueError(f"No search space for {task} model {model!r}: add it to tuning.search_spaces.{task}")
    scoring = config["cv"][task]["selection_metric"]
    splits = splitter(config, task, dates)

    def objective(trial: optuna.Trial) -> float:
        """Sample one parameter set from the search space and return its mean CV score."""
        params = {}
        for key, space in search_space.items():
            kind = space["type"]
            if kind == "int":
                params[key] = trial.suggest_int(key, space["low"], space["high"], log=space.get("log", False))
            elif kind == "float":
                params[key] = trial.suggest_float(key, space["low"], space["high"], log=space.get("log", False))
            elif kind == "categorical":
                params[key] = trial.suggest_categorical(key, space["choices"])
            else:
                raise ValueError(f"Unknown search space type: {kind}")
        pipeline = make_pipeline(config, task).set_params(**params)
        pipeline.memory = memory
        return cross_val_score(pipeline, x, y, cv=splits, scoring=scoring,
                               error_score="raise", n_jobs=1).mean()

    cache = (tempfile.TemporaryDirectory(prefix="tuning_cache_")
             if config["tuning"].get("cache_enabled", False) else nullcontext())
    with cache as cache_dir:
        memory = Memory(cache_dir, verbose=0) if cache_dir else None
        study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=config["seed"]))
        study.optimize(objective, n_trials=config["tuning"]["n_trials"])
    return study.best_params, study.best_value
