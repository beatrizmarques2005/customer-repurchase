"""Run names and run reports: every trained model gets a name and a JSON report with that same name."""
import json
import re
import subprocess
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sklearn.pipeline import Pipeline

from src.data import path

# Main models are models/<prefix>.joblib; every run is models/<prefix>_<name>.joblib.
PREFIX = {"classification": "classifier", "regression": "regressor"}
NAME_PATTERN = re.compile(r"[A-Za-z0-9_-]+")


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
    """One row of ``results/<task>_model_comparison.csv`` from a run report: CV validation means and train means."""
    cv = pd.DataFrame(report["cv"]).set_index("metric")
    row = {"run_name": report["run_name"], "model": report["model"],
           "stage": "tuned" if report.get("tuned") else "default"}
    row.update(cv["mean_val"].to_dict())
    row.update({f"{metric}_train": value for metric, value in cv["mean_train"].items()})
    row["seconds"] = report.get("seconds")
    row["best_params"] = json.dumps(report.get("best_params", {}))
    return row


def add_to_comparison(config: dict, root: Path, task: str, rows: list[dict]) -> None:
    """Add rows to ``results/<task>_model_comparison.csv``, the history of every ``train`` and ``compare`` run.

    The file keeps the columns it already has (extra ``<metric>_train`` values are dropped). A row whose
    ``run_name``, ``model`` and ``stage`` are already there is skipped. Sorted by the selection metric.
    """
    file = path(config, root, "results_dir") / f"{task}_model_comparison.csv"
    metric = config["cv"][task]["selection_metric"]
    name = metric.removeprefix("neg_")
    new = pd.DataFrame(rows)
    if file.exists():
        old = pd.read_csv(file, float_precision="round_trip")   # the default parser can change the last digit
        table = pd.concat([old, new], ignore_index=True)[old.columns]
    else:
        table = new[[c for c in new.columns if not c.endswith("_train") or c == f"{name}_train"]]
    table = table.drop_duplicates(["run_name", "model", "stage"], keep="first")
    # Older reports have no "seconds", so some cells are empty. With empty cells pandas turns an integer
    # column into float and writes 346 as 346.0; "Int64" is pandas' integer type that allows empty cells.
    table = table.astype({"seconds": "Int64"})
    table = table.sort_values(name, ascending=metric.startswith("neg_"), kind="stable")
    file.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(file, index=False)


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
