"""Run names, run reports (a JSON per trained model, with the same name) and the comparison of all runs."""
import json
import re
import subprocess
from io import StringIO
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sklearn.pipeline import Pipeline

from src.data import path

# Main models are models/<prefix>.joblib; every run is models/<prefix>_<name>.joblib.
PREFIX = {"classification": "classifier", "regression": "regressor"}
NAME_PATTERN = re.compile(r"[A-Za-z0-9_-]+")
CONFLICT_LINE = re.compile(r"^(<{7}|={7}|>{7}|\|{7}).*\n?", re.MULTILINE)   # left by a Git merge conflict


def check_name(name: str) -> None:
    """Raise unless a user-chosen run name has only letters, digits, ``-`` and ``_`` (safe as a file name)."""
    if not NAME_PATTERN.fullmatch(name):
        raise ValueError(f"Invalid --name {name!r}: use only letters, digits, '-' and '_'")


def run_name(task: str, config: dict, name: str | None, stamp: str) -> str:
    """``<prefix>_<name>``, or ``<prefix>_<algorithm>_<stamp>`` when no name is given."""
    return f"{PREFIX[task]}_{name or config[task]['model'] + '_' + stamp}"


def main_model_file(models_dir: Path, task: str) -> Path:
    """The model used by ``predict``, the client and the app: ``classifier.joblib`` or ``regressor.joblib``."""
    return models_dir / f"{PREFIX[task]}.joblib"


def run_files(models_dir: Path, reports_dir: Path, run: str) -> tuple[Path, Path]:
    """The model file and the report file of a run."""
    return models_dir / f"{run}.joblib", reports_dir / f"{run}.json"


def git_state(root: Path) -> dict:
    """Current commit and whether ``src/`` or ``main.py`` have uncommitted changes.

    Both are ``None`` when git or the repository is unavailable (e.g. the project was downloaded as a zip),
    so training never fails because of it.
    """
    try:
        def git(*args: str) -> str:
            return subprocess.run(["git", *args], cwd=root, capture_output=True, text=True, check=True).stdout.strip()
        return {"commit": git("rev-parse", "--short", "HEAD"),
                "uncommitted_code_changes": bool(git("status", "--porcelain", "--", "src", "main.py"))}
    except (OSError, subprocess.CalledProcessError):
        return {"commit": None, "uncommitted_code_changes": None}


def make_report(run: str, task: str, final: bool, trained_at: str, root: Path, pipeline: Pipeline,
                summary: dict, config: dict) -> dict:
    """Everything needed to identify and repeat a run: name, date, code version, model, scores and config.

    ``model_params`` are read from the fitted model, so they are the values really used (config, tuning and
    scikit-learn defaults together). The whole config is kept because any section can change the model.
    """
    return {"run_name": run, "task": task, "final": final, "trained_at": trained_at, **git_state(root),
            "model": config[task]["model"], "model_params": pipeline.named_steps["model"].get_params(deep=False),
            **summary, "config": config}


def _to_json(value: Any) -> Any:
    """JSON fallback: numpy scalars become Python numbers, anything else (e.g. a nested estimator) its text."""
    return value.item() if hasattr(value, "item") else str(value)


def save_report(report: dict, file: Path) -> None:
    """Write a run report as indented JSON, creating the folder if needed."""
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_text(json.dumps(report, indent=2, default=_to_json) + "\n", encoding="utf-8")


def comparison_row(report: dict) -> dict:
    """One row of ``results/<task>_model_comparison.csv`` from a run report.

    Each metric has its CV validation mean under its own name, then ``_train`` (CV train mean), ``_gap`` (how much
    better the model does on train than on validation: overfitting) and ``_holdout`` (empty for ``compare`` runs).
    """
    row = {"run_name": report["run_name"], "model": report["model"],
           "stage": "tuned" if report.get("tuned") else "default", "trained_at": report.get("trained_at")}
    for scores in report["cv"]:
        metric = scores["metric"]
        row.update({metric: scores["mean_val"], f"{metric}_train": scores["mean_train"],
                    f"{metric}_gap": scores["gap"], f"{metric}_holdout": scores.get("holdout")})
    row["seconds"] = report.get("seconds")
    row["best_params"] = json.dumps(report.get("best_params", {}))
    return row


def _saved_rows(file: Path) -> list[dict]:
    """Rows already in a comparison file, also when it has an unresolved Git merge conflict.

    The conflict lines are dropped. Both versions may be there, each with its own header and columns, so every
    header starts a new table.
    """
    if not file.exists():
        return []
    text = CONFLICT_LINE.sub("", file.read_text(encoding="utf-8"))
    tables = [table for table in re.split(r"^(?=run_name,)", text, flags=re.MULTILINE) if table.strip()]
    # The default float parser can change the last digit.
    return [row for table in tables
            for row in pd.read_csv(StringIO(table), float_precision="round_trip").to_dict(orient="records")]


def add_to_comparison(config: dict, root: Path, task: str, rows: list[dict]) -> None:
    """Rewrite ``results/<task>_model_comparison.csv``, the history of every ``train`` and ``compare`` run.

    ``train`` runs are read again from their reports, the files the app shows, so both always have the same runs
    and scores: deleting a report also removes its row. ``compare`` runs have no report: their rows stay as they
    are in the file, and ``rows`` adds new ones.
    When ``run_name``, ``model`` and ``stage`` repeat, the report wins. Oldest run first, so new runs go to the end;
    rows of the same ``compare`` go from best to worst, and rows without a date (the oldest ones) stay at the top.
    """
    file = path(config, root, "results_dir") / f"{task}_model_comparison.csv"
    metric = config["cv"][task]["selection_metric"]
    reports = sorted(path(config, root, "reports_dir").glob(f"{PREFIX[task]}_*.json"))
    from_reports = [comparison_row(json.loads(report.read_text(encoding="utf-8"))) for report in reports]
    without_report = [row for row in _saved_rows(file) if not row["run_name"].startswith(f"{PREFIX[task]}_")]
    table = pd.DataFrame(from_reports + without_report + rows)
    if table.empty:
        return
    table = table.drop_duplicates(["run_name", "model", "stage"], keep="first")
    # Older reports have no "seconds", so some cells are empty. With empty cells pandas turns an integer
    # column into float and writes 346 as 346.0; "Int64" is pandas' integer type that allows empty cells.
    table = table.astype({"seconds": "Int64"})
    table = table.sort_values(["trained_at", metric.removeprefix("neg_")],
                              ascending=[True, metric.startswith("neg_")], na_position="first")
    file.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(file, index=False)


def run_history(config: dict, root: Path) -> None:
    """Rebuild both comparison files from the saved reports, without training (e.g. after a Git merge)."""
    for task in PREFIX:
        add_to_comparison(config, root, task, [])
        print(f"updated: {(path(config, root, 'results_dir') / f'{task}_model_comparison.csv').relative_to(root)}")


def load_run(models_dir: Path, reports_dir: Path, task: str, name: str) -> tuple[Pipeline, dict]:
    """Load a saved run by the name given to ``train`` (without the prefix): its fitted model and its report.

    Both files are needed: the report holds the config and threshold the model is scored with.
    """
    check_name(name)
    run = f"{PREFIX[task]}_{name}"
    model_file, report_file = run_files(models_dir, reports_dir, run)
    missing = [str(f) for f in (model_file, report_file) if not f.exists()]
    if missing:
        raise FileNotFoundError(f"Run {run!r} not found, missing: {', '.join(missing)}. "
                                "A run needs both files with the same name (rename them together).")
    return joblib.load(model_file), json.loads(report_file.read_text(encoding="utf-8"))
