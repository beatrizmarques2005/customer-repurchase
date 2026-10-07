"""Optional Optuna search, evaluated on the configured folds."""
import optuna

from .evaluate import evaluate, score_name


def suggest(trial, key, spec):
    kind = spec["type"]
    if kind == "int":
        return trial.suggest_int(key, spec["low"], spec["high"], step=spec.get("step", 1))
    if kind == "float":
        return trial.suggest_float(key, spec["low"], spec["high"], log=spec.get("log", False))
    if kind == "categorical":
        return trial.suggest_categorical(key, spec["choices"])
    raise ValueError(f"Unsupported search distribution: {kind}")


def tune(pipeline, x, y, dates, config, task):
    settings = config[task]["tuning"]
    if not settings["enabled"]:
        return pipeline
    name = score_name(config, task)
    direction = "minimize" if name in {"rmse", "mae"} else "maximize"

    def objective(trial):
        params = {key: suggest(trial, key, spec) for key, spec in settings["search_space"].items()}
        scores = evaluate(pipeline.set_params(**params), x, y, dates, config, task)
        return scores.loc[scores["split"] == "validation", name].mean()

    study = optuna.create_study(direction=direction,
                                sampler=optuna.samplers.TPESampler(seed=config["seed"]))
    study.optimize(objective, n_trials=settings["n_trials"])
    print(f"{task} best {name}: {study.best_value:.4f} with {study.best_params}")
    return pipeline.set_params(**study.best_params)
