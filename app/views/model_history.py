"""Browse training runs using the JSON reports saved by the training command."""
import ast
import json
from math import isfinite
from pathlib import Path

import pandas as pd
import streamlit as st

import data_access as da
from i18n import tr
from report_code import show_json, show_yaml
from src.data import path
from theme import section


TASK_NAMES = {"classification": ("Classification", "Classificação"), "regression": ("Regression", "Regressão")}
MAIN_METRICS = {
    "classification": ("f1", "roc_auc", "accuracy"),
    "regression": ("mean_absolute_error", "root_mean_squared_error", "r2"),
}
METRIC_NAMES = {
    "f1": ("F1", "F1"),
    "roc_auc": ("ROC-AUC", "ROC-AUC"),
    "accuracy": ("Accuracy", "Exatidão"),
    "mean_absolute_error": ("MAE", "MAE"),
    "root_mean_squared_error": ("RMSE", "RMSE"),
    "r2": ("R²", "R²"),
}
MISSING = "—"


def _read_reports(folder: Path) -> tuple[dict[str, dict], list[str]]:
    """Read available runs and collect unreadable files without interrupting the list."""
    reports = {}
    invalid = []
    for file in sorted(folder.glob("*.json")):
        try:
            report = json.loads(file.read_text(encoding="utf-8-sig"))
            if not isinstance(report, dict) or report.get("task") not in tuple(TASK_NAMES):
                raise ValueError("Expected a classification or regression report")
        except (OSError, ValueError):
            invalid.append(file.name)
        else:
            reports[file.stem] = report
    return reports, invalid


def _metrics(report: dict) -> dict[str, dict]:
    """Index the saved score rows by metric and include any expected rows that are missing."""
    saved = report.get("cv", [])
    if not isinstance(saved, list):
        saved = []
    metrics = {row["metric"]: row for row in saved
               if isinstance(row, dict) and isinstance(row.get("metric"), str)}
    config = report.get("config")
    cv = config.get("cv") if isinstance(config, dict) else None
    task_config = cv.get(report["task"]) if isinstance(cv, dict) else None
    configured = task_config.get("metrics") if isinstance(task_config, dict) else None
    if isinstance(configured, list):
        for name in configured:
            if isinstance(name, str):
                metrics.setdefault(name.removeprefix("neg_"), {})
    return metrics


def _metric_name(name: str) -> str:
    """Translate common metric names and preserve any additional name from the report."""
    return tr(*METRIC_NAMES.get(name, (name, name)))


def _number(value: object) -> float:
    """Return a numeric value suitable for sorting or a missing value for the table."""
    if type(value) in (int, float) and isfinite(value):
        return float(value)
    return float("nan")


def _results_only(report: dict) -> bool:
    """Whether the run has scores but no model that the current code can use."""
    return report.get("model_status") == "results_only"


def _display_model_params(params: dict) -> dict:
    """Show recorded Pipeline steps as structured parameters when their repr contains literals."""
    estimator = params.get("estimator")
    if not isinstance(estimator, str) or not estimator.startswith("Pipeline("):
        return params

    try:
        match ast.parse(estimator, mode="eval").body:
            case ast.Call(func=ast.Name(id="Pipeline"), args=[], keywords=[
                ast.keyword(arg="steps", value=ast.List(elts=steps))
            ]):
                pass
            case _:
                return params

        formatted_steps = []
        for step in steps:
            match step:
                case ast.Tuple(elts=[ast.Constant(value=str() as name),
                                     ast.Call(func=ast.Name(id=kind), args=[], keywords=keywords)]):
                    if any(keyword.arg is None for keyword in keywords):
                        return params
                    arguments = {keyword.arg: ast.literal_eval(keyword.value) for keyword in keywords}
                    formatted_steps.append({"name": name, "type": kind, "params": arguments})
                case _:
                    return params
        pipeline = {"type": "Pipeline", "steps": formatted_steps}
        json.dumps(pipeline)  # Keep the original text if a literal cannot be displayed as JSON.
    except (SyntaxError, ValueError, TypeError, RecursionError):
        return params

    return {**params, "estimator": pipeline}


def _run_table(reports: dict[str, dict], tasks: list[str]) -> str:
    """Show sortable runs with separate default and optimised holdout F1 scores."""
    # The gap is train − validation (errors: validation − train), so a larger gap means more overfitting.
    scores = [(MAIN_METRICS[task][0], split, label) for task in tasks
              for split, label in (("mean_val", "CV"), ("gap", tr("CV gap train − val", "CV gap treino − val")))]
    # R² is scale-free, so its gap compares regression runs fairly even when their MAE scales differ.
    scores += [("r2", "gap", tr("CV gap train − val", "CV gap treino − val")) for task in tasks if task == "regression"]
    scores += [(name, "holdout", "Holdout") for task in tasks for name in MAIN_METRICS[task]]
    labels = {
        "run_name": tr("Training run", "Treino"),
        "model": tr("Algorithm", "Algoritmo"),
        "status": st.column_config.TextColumn(
            tr("Saved model", "Modelo guardado"),
            help=tr("Runs with results only have no model to predict with. Select the run to see why.",
                    "Os treinos só com resultados não têm um modelo para fazer previsões. Selecione o treino para ver o motivo.")),
        "trained_at": st.column_config.DatetimeColumn(tr("Trained at", "Data do treino"),
                                                      format=tr("DD MMM YYYY HH:mm:ss", "DD/MM/YYYY HH:mm:ss")),
        "task": tr("Task", "Tarefa"),
    }
    for name, split, label in scores:
        help_text = tr("Mean train score minus mean validation score across the CV folds (for errors, validation minus "
                       "train). The larger it is, the more the model overfits. Click the header to sort.",
                       "Média de treino menos média de validação nos folds de CV (nos erros, validação menos treino). "
                       "Quanto maior, mais overfitting. Clique no cabeçalho para ordenar.") if split == "gap" else None
        labels[f"{split}_{name}"] = st.column_config.NumberColumn(f"{_metric_name(name)} ({label})", format="%.4f",
                                                                  help=help_text)

    if "classification" in tasks:
        labels["holdout_f1"] = st.column_config.NumberColumn(
            tr("F1 (Holdout, default)", "F1 (Holdout, padrão)"), format="%.5f",
            help=tr("Uses the classifier's default decision rule.",
                    "Usa a regra de decisão padrão do classificador."))
        labels["holdout_f1_at_threshold"] = st.column_config.NumberColumn(
            tr("F1 (Holdout, optimised threshold)", "F1 (Holdout, limiar otimizado)"), format="%.5f",
            help=tr("Uses the threshold chosen on validation data. Select the run to see its threshold.",
                    "Usa o limiar escolhido na validação. Selecione o treino para consultar o limiar."))

    rows = {}
    for file, report in reports.items():
        metrics = _metrics(report)
        rows[file] = {"run_name": report.get("run_name") or file, "model": report.get("model"),
                      "status": tr("Results only", "Só resultados") if _results_only(report) else tr("Available", "Disponível"),
                      "trained_at": report.get("trained_at"), "task": tr(*TASK_NAMES[report["task"]])}
        for name, split, _ in scores:
            if name == "f1" and split == "holdout":
                rows[file]["holdout_f1_at_threshold"] = _number(report.get("holdout_f1_at_threshold"))
            rows[file][f"{split}_{name}"] = _number(metrics.get(name, {}).get(split))

    table = pd.DataFrame.from_dict(rows, orient="index")
    dates = pd.to_datetime(table["trained_at"], format="ISO8601", errors="coerce", utc=True)
    table["trained_at"] = dates.dt.tz_localize(None)
    table = table.sort_values("trained_at", ascending=False, kind="stable")
    if len(tasks) == 1:
        table = table.drop(columns="task")
    st.caption(tr("Select a row to see its details. Click a column header to sort. — means no value was recorded.",
                  "Selecione uma linha para ver o detalhe. Clique no cabeçalho de uma coluna para ordenar. — indica um valor em falta."))
    # Row positions refer to the original table. Reset the selection when the list or order of runs changes.
    selection = st.dataframe(table, hide_index=True, height=350, column_config=labels, placeholder=MISSING,
                             alt=tr("Training runs", "Treinos"), key=f"model_history_runs_{hash(tuple(table.index))}",
                             selection_mode="single-row-required", on_select="rerun")
    return table.index[selection.selection.rows[0]]


def _show_status(report: dict) -> None:
    """Explain why a run has no usable model and name the run that has the same fitted model, if any."""
    if _results_only(report):
        if report.get("model_status_reason") == "missing_code":
            st.info(tr("Results only. The original model needs code that is not in this version of the project.",
                       "Só resultados. O modelo original precisa de código que não está nesta versão do projeto."))
        else:
            st.info(tr("Results only. Only the results of this experiment were saved, not the model.",
                       "Só resultados. Só estão guardados os resultados desta experiência, não o modelo."))
    if report.get("same_model_as"):
        st.caption(tr("Same fitted model as", "Mesmo modelo ajustado que") + f" `{report['same_model_as']}`.")


def _show_detail(report: dict, file: str) -> None:
    """Display the saved scores, effective parameters, configuration and origin of one run."""
    section(tr("Training details", "Detalhe do treino"))
    st.text(report.get("run_name") or file)
    _show_status(report)
    metrics = _metrics(report)
    score_columns = {
        "mean_train": tr("CV train mean", "CV média de treino"),
        "mean_val": tr("CV validation mean", "CV média de validação"),
        "gap": tr("CV gap", "CV diferença"),
        "holdout": "Holdout",
    }
    if metrics:
        rows = [{"metric": _metric_name(name), **{field: _number(row.get(field)) for field in score_columns}}
                for name, row in metrics.items()]
        columns = {field: st.column_config.NumberColumn(label, format="%.4f")
                   for field, label in score_columns.items()}
        table = pd.DataFrame(rows)
        st.dataframe(table, hide_index=True, placeholder=MISSING, alt=tr("Training metrics", "Métricas do treino"),
                     column_config={"metric": tr("Metric", "Métrica"), **columns})
    else:
        st.info(tr("No metrics were recorded for this run.", "Não foram registadas métricas para este treino."))

    if report["task"] == "classification":
        threshold = _number(report.get("threshold"))
        f1 = _number(report.get("holdout_f1_at_threshold"))
        if isfinite(threshold) or isfinite(f1):
            left, right = st.columns(2)
            left.metric(tr("Decision threshold", "Limiar de decisão"), f"{threshold:.4g}" if isfinite(threshold) else MISSING)
            right.metric(tr("Holdout F1 at this threshold", "F1 no holdout com este limiar"),
                         f"{f1:.5f}" if isfinite(f1) else MISSING)

    with st.expander(tr("Effective model parameters", "Parâmetros usados pelo modelo"), expanded=True):
        params = report.get("model_params")
        if isinstance(params, dict):
            # XGBoost reports can contain NaN as the model's missing-value marker.
            show_json(_display_model_params(params), key="history-params", height=240,
                      label=tr("Model parameters", "Parâmetros do modelo"))
        else:
            st.caption(tr("Model parameters were not recorded.", "Os parâmetros do modelo não foram registados."))
        if report.get("best_params"):
            st.markdown(tr("**Parameters chosen by tuning**", "**Parâmetros escolhidos pelo tuning**"))
            show_json(report["best_params"], key="history-tuning", height=120,
                      label=tr("Tuning parameters", "Parâmetros do tuning"))

    with st.expander(tr("Saved training configuration", "Configuração guardada do treino")):
        config = report.get("config")
        if isinstance(config, dict):
            show_yaml(config, key="history-config", height=420, label=tr("Training configuration", "Configuração do treino"))
        else:
            st.caption(tr("No configuration was recorded.", "Não foi registada uma configuração."))

    origin = {field: report[field] for field in ("evaluation_source", "provenance", "kaggle") if report.get(field)}
    if origin:
        with st.expander(tr("Origin of the results", "Origem dos resultados")):
            show_json(origin, key="history-origin", height=240, label=tr("Origin of the results", "Origem dos resultados"))


def render() -> None:
    """Show the history from this checkout's reports and the selected run's details."""
    section(tr("Model history", "Histórico de modelos"))
    reports, invalid = _read_reports(path(da.config(), da.ROOT, "reports_dir"))
    if invalid:
        st.warning(tr("Could not read these reports:", "Não foi possível ler estes relatórios:") + " " + ", ".join(invalid))
    if not reports:
        st.info(tr("No training reports are available.", "Não há relatórios de treino disponíveis."))
        return

    tasks = [task for task in TASK_NAMES if any(report["task"] == task for report in reports.values())]
    if len(tasks) > 1:
        labels = {"all": tr("All tasks", "Todas as tarefas"), **{task: tr(*TASK_NAMES[task]) for task in tasks}}
        task = st.segmented_control(tr("Task", "Tarefa"), ["all", *tasks], format_func=labels.get,
                                    default="all", required=True, key="model_history_task")
        if task != "all":
            tasks = [task]
            reports = {file: report for file, report in reports.items() if report["task"] == task}

    selected = _run_table(reports, tasks)
    _show_detail(reports[selected], selected)
