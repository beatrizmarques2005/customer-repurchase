"""Optuna search over configured pipeline parameters."""
import tempfile
from contextlib import nullcontext

import optuna
import pandas as pd
from joblib import Memory
from sklearn.model_selection import cross_val_score

from src.evaluate import best_threshold, splitter
from src.models import make_pipeline


def tune(config: dict, task: str, x: pd.DataFrame, y: pd.Series, dates: pd.Series,
         trial_results: list[dict] | None = None) -> tuple[dict, float]:
    """Search pipeline parameters using mean CV scores or threshold-optimised pooled F1.

    An optional sampler seed changes the search without changing model seeds.
    Caches are local to this study. When only the estimator varies, the transformed
    folds can also be reused in memory during threshold optimisation.
    """
    model = config[task]["model"]
    search_space = config["tuning"]["search_spaces"][task].get(model)
    if not search_space:
        raise ValueError(f"No search space for {task} model {model!r}: add it to tuning.search_spaces.{task}")
    scoring = config["cv"][task]["selection_metric"]
    splits = splitter(config, task, dates)
    joint = task == "classification" and config["tuning"].get("optimize_threshold", False)
    if joint and (scoring != "f1" or config["threshold"] != "auto"):
        raise ValueError("Threshold optimisation requires selection_metric: f1 and threshold: auto")
    fixed_prep = all(key.startswith("model__") for key in search_space)
    fold_cache = {} if joint and fixed_prep and config["tuning"].get("cache_enabled") else None

    def objective(trial: optuna.Trial) -> float:
        """Score one trial on development folds, optionally selecting a common threshold."""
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
        if joint:
            if fold_cache is None:
                pipeline.memory = memory
            threshold, score, default = best_threshold(pipeline, x, y, splits, exact=True, fold_cache=fold_cache)
            trial.set_user_attr("threshold", threshold)
            trial.set_user_attr("pooled_f1_at_0_5", default)
            return score
        pipeline.memory = memory
        return cross_val_score(pipeline, x, y, cv=splits, scoring=scoring,
                               error_score="raise", n_jobs=1).mean()

    cache = (tempfile.TemporaryDirectory(prefix="tuning_cache_")
             if config["tuning"].get("cache_enabled", False) and fold_cache is None else nullcontext())
    with cache as cache_dir:
        memory = Memory(cache_dir, verbose=0) if cache_dir else None
        seed = config["tuning"].get("sampler_seed", config["seed"])
        study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed))
        study.optimize(objective, n_trials=config["tuning"]["n_trials"])
    if trial_results is not None:
        trial_results.extend({"number": t.number, "score": t.value, "params": t.params, **t.user_attrs}
                             for t in study.trials)
    return study.best_params, study.best_value
