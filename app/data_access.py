"""Cached access to the data, the saved models and the project pipeline in ``src/``.

The app never re-implements the model: every prediction goes through ``src.data`` and ``src.predict``,
the same code as ``python main.py client``, so the interface and the terminal always agree.
"""
import inspect
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st
import yaml
from sklearn.base import clone
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline

from i18n import tr

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data import attach_customers, customer_history, path, purchases  # noqa: E402
from src.explain import transformed  # noqa: E402
from src.features import make_features  # noqa: E402
from src.predict import decision_threshold, infer  # noqa: E402
from src.preprocessing import clean_training_rows  # noqa: E402

CATEGORICALS = ["payment_type", "salesperson", "commercial_zone", "transport_method", "warehouse", "document_series"]

FRIENDLY = {  # feature -> (English, Portuguese)
    "purchase_count_365d": ("Purchases in the last 365 days", "Compras nos últimos 365 dias"),
    "purchase_count_180d": ("Purchases in the last 180 days", "Compras nos últimos 180 dias"),
    "purchase_count_90d": ("Purchases in the last 90 days", "Compras nos últimos 90 dias"),
    "purchase_count_30d": ("Purchases in the last 30 days", "Compras nos últimos 30 dias"),
    "purchases_per_tenure_year": ("Purchases per year as a customer", "Compras por ano como cliente"),
    "spend_per_tenure_year": ("Spend per year as a customer", "Gasto por ano como cliente"),
    "prior_mean_gap_days": ("Average days between purchases", "Média de dias entre compras"),
    "prior_std_gap_days": ("Variability of days between purchases", "Variabilidade dos dias entre compras"),
    "spend_365d": ("Spend in the last 365 days", "Gasto nos últimos 365 dias"),
    "spend_180d": ("Spend in the last 180 days", "Gasto nos últimos 180 dias"),
    "spend_90d": ("Spend in the last 90 days", "Gasto nos últimos 90 dias"),
    "spend_30d": ("Spend in the last 30 days", "Gasto nos últimos 30 dias"),
    "custo_ratio": ("Cost / net value of this purchase", "Custo / valor líquido desta compra"),
    "discount_rate": ("Discount rate of this purchase", "Taxa de desconto desta compra"),
    "expected_purchases_in_90d": ("Expected purchases in 90 days (from habit)", "Compras esperadas em 90 dias (pelo hábito)"),
    "total_discount": ("Total discount of this purchase", "Desconto total desta compra"),
    "prior_total_spend": ("Lifetime spend before this purchase", "Gasto acumulado antes desta compra"),
    "Total Desc_ Linha": ("Line discounts of this purchase", "Descontos de linha desta compra"),
    "Total Bruto": ("Gross value of this purchase", "Valor bruto desta compra"),
    "Total Imp_": ("Tax of this purchase", "Impostos desta compra"),
    "Total Portes": ("Shipping of this purchase", "Portes desta compra"),
    "Custo": ("Cost of this purchase", "Custo desta compra"),
    "N_ Detalhes": ("Number of lines in this purchase", "Número de linhas desta compra"),
    "days_since_previous_purchase": ("Days since the previous purchase", "Dias desde a compra anterior"),
    "customer_tenure_days": ("Days as a customer", "Dias como cliente"),
    "prior_purchase_count": ("Number of earlier purchases", "Número de compras anteriores"),
    "prior_mean_purchase_value": ("Average earlier purchase value", "Valor médio das compras anteriores"),
    "prior_max_purchase_value": ("Largest earlier purchase", "Maior compra anterior"),
    "prior_min_purchase_value": ("Smallest earlier purchase", "Menor compra anterior"),
    "prior_std_purchase_value": ("Variability of earlier purchase values", "Variabilidade do valor das compras anteriores"),
    "gap_ratio_to_mean": ("Current gap vs usual gap", "Intervalo atual vs intervalo habitual"),
    "gap_zscore": ("Current gap vs usual gap (z-score)", "Intervalo atual vs habitual (z-score)"),
    "gap_cv": ("Regularity of purchase gaps", "Regularidade dos intervalos entre compras"),
    "recent_vs_historical_ticket": ("Recent vs historical ticket", "Ticket recente vs histórico"),
    "freq_ratio_30_to_90": ("Purchase pace: 30 vs 90 days", "Ritmo de compra: 30 vs 90 dias"),
    "freq_ratio_90_to_365": ("Purchase pace: 90 vs 365 days", "Ritmo de compra: 90 vs 365 dias"),
    "spend_ratio_90_to_365": ("Spend pace: 90 vs 365 days", "Ritmo de gasto: 90 vs 365 dias"),
    "is_frequent_90d_buyer": ("Frequent 90-day buyer", "Comprador frequente a 90 dias"),
    "is_first_purchase": ("First purchase", "Primeira compra"),
    "is_2015_cohort": ("Customer since 2015", "Cliente desde 2015"),
    "customer_since_year": ("Customer since (year)", "Cliente desde (ano)"),
    "gross_margin": ("Gross margin of this purchase", "Margem bruta desta compra"),
    "avg_line_item_value": ("Average line value", "Valor médio por linha"),
    "month": ("Month of purchase", "Mês da compra"),
    "day_of_week": ("Day of the week", "Dia da semana"),
}

COLUMN_NAMES = {
    "payment_type": ("Payment type", "Tipo de pagamento"), "salesperson": ("Salesperson", "Vendedor"),
    "commercial_zone": ("Commercial zone", "Zona comercial"), "transport_method": ("Transport method", "Transporte"),
    "warehouse": ("Warehouse", "Armazém"), "document_series": ("Document series", "Série do documento"),
    "commercial_region": ("Region", "Região"), "island": ("Island", "Ilha"),
}


def friendly(name: str) -> str:
    """Readable label for a model feature (one-hot columns become 'column = value')."""
    if name in FRIENDLY:
        return tr(*FRIENDLY[name])
    for column, label in COLUMN_NAMES.items():
        if name.startswith(column + "_"):
            return f"{tr(*label)} = {short(name[len(column) + 1:])}"
    if name.endswith("_was_missing"):
        base = name[: -len("_was_missing")]
        return tr(f"{tr(*FRIENDLY[base]) if base in FRIENDLY else base} unknown",
                  f"{tr(*FRIENDLY[base]) if base in FRIENDLY else base} desconhecido")
    return name.replace("_", " ")


def short(value) -> str:
    """'Region RG17: We Will See Later' -> 'Region RG17'; empty -> '—'."""
    if value is None or value is pd.NA or (isinstance(value, float) and np.isnan(value)):
        return "—"
    return str(value).split(":")[0].strip()


@st.cache_resource
def config() -> dict:
    return yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))


def models_ready() -> bool:
    folder = path(config(), ROOT, "models_dir")
    return (folder / "classifier.joblib").exists() and (folder / "regressor.joblib").exists()


@st.cache_data
def threshold() -> float:
    return decision_threshold(config(), ROOT)


@st.cache_data
def train() -> pd.DataFrame:
    """Training purchases (empty rows dropped) with customer attributes and readable labels."""
    frame = clean_training_rows(purchases(config(), ROOT, "train"), config())
    frame["purchase_date"] = pd.to_datetime(frame["purchase_date"], errors="coerce")
    frame = frame.dropna(subset=["purchase_date"])
    frame["region"] = frame["commercial_region"].map(short)
    frame["island_s"] = frame["island"].map(short)
    frame["quarter"] = frame["purchase_date"].dt.to_period("Q").dt.start_time
    return frame


@st.cache_data
def clientes() -> pd.DataFrame:
    return pd.read_csv(path(config(), ROOT, "clientes"))


@st.cache_data
def test_raw() -> pd.DataFrame:
    return pd.read_csv(path(config(), ROOT, "test"))


@st.cache_data
def report() -> dict:
    file = path(config(), ROOT, "results_dir") / "run_report.json"
    return json.loads(file.read_text(encoding="utf-8")) if file.exists() else {}


@st.cache_data
def importance(task: str) -> pd.Series | None:
    file = path(config(), ROOT, "results_dir") / "explain" / f"shap_{task}_importance.csv"
    if not file.exists():
        return None
    return pd.read_csv(file, index_col=0)["mean_abs_shap"]


@st.cache_data
def spend_quantiles() -> dict:
    """Quantiles of the 90-day spend of customers who returned (to rank a forecast)."""
    returned = train().loc[train()["repeat_purchase_90d"] == 1, "spend_next_90d"].dropna()
    return {q: float(returned.quantile(q)) for q in (0.5, 0.75, 0.9)}


@st.cache_data(show_spinner="Scoring the open purchases (test.csv)…")
def scored_test() -> pd.DataFrame:
    """Every purchase of test.csv scored with the saved models (same call as ``main.py predict``)."""
    frame = purchases(config(), ROOT, "test")
    probability, decision, spend = infer(frame, config(), ROOT)
    frame = frame.assign(probability=probability, decision=decision, expected_spend=spend)
    frame["purchase_date"] = pd.to_datetime(frame["purchase_date"], errors="coerce")
    frame["region"] = frame["commercial_region"].map(short)
    return frame


def scored_test_actions() -> pd.DataFrame:
    """Open purchases with their recommended action (labels in the current language)."""
    frame = assign_actions(scored_test())
    return frame.assign(action=frame["action_id"].map(action_label))


def build_frame(purchase: dict) -> pd.DataFrame:
    """Same steps as ``src.client.run_client``: rebuild the history from train.csv, then join the customer."""
    purchase = dict(purchase)
    for key, value in customer_history(purchase, config(), ROOT).items():
        purchase.setdefault(key, value)
    return attach_customers(pd.DataFrame([purchase]), config(), ROOT)


def predict(frame: pd.DataFrame) -> tuple[float, int, float]:
    probability, decision, spend = infer(frame, config(), ROOT)
    return float(probability[0]), int(decision[0]), float(spend[0])


def score(frame: pd.DataFrame) -> pd.DataFrame:
    """Score many purchases with ``src.predict.infer``: adds probability, decision and expected spend."""
    probability, decision, spend = infer(frame, config(), ROOT)
    return frame.assign(probability=probability, decision=decision, expected_spend=spend)


# ---------------------------------------------------------------- recommended actions

ACTION_IDS = ["priority", "keep", "winback", "low"]
WINBACK_MARGIN = 0.15      # "close to the threshold": within 15 points below it
WINBACK_LIFETIME = 5000    # or a lifetime value of at least €5 000


def action_label(action: str) -> str:
    return {"priority": tr("Priority account", "Conta prioritária"), "keep": tr("Keep warm", "Manter próximo"),
            "winback": tr("Win-back", "Recuperar"), "low": tr("Low touch", "Contacto mínimo")}[action]


def action_help(action: str) -> str:
    return {
        "priority": tr("Predicted to return with an expected spend in the top 25% of returners",
                       "Previsto voltar, com gasto esperado nos 25% mais altos de quem volta"),
        "keep": tr("Predicted to return", "Previsto voltar"),
        "winback": tr("Predicted not to return, but close to the threshold or with a lifetime value ≥ €5 000",
                      "Previsto não voltar, mas perto do limiar ou com valor acumulado ≥ €5 000"),
        "low": tr("Predicted not to return, little at stake", "Previsto não voltar, pouco em jogo"),
    }[action]


def lifetime_value(frame: pd.DataFrame) -> pd.Series:
    """Spend before this purchase plus this purchase."""
    prior = pd.to_numeric(frame.get("prior_total_spend"), errors="coerce") if "prior_total_spend" in frame else 0
    current = pd.to_numeric(frame.get("Total a Pagar"), errors="coerce") if "Total a Pagar" in frame else 0
    return pd.Series(prior, index=frame.index).fillna(0) + pd.Series(current, index=frame.index).fillna(0)


def assign_actions(frame: pd.DataFrame) -> pd.DataFrame:
    """Add ``lifetime`` and ``action_id`` to scored purchases (columns probability, decision, expected_spend)."""
    cut, top = threshold(), spend_quantiles()[0.75]
    lifetime = lifetime_value(frame)
    action = pd.Series("low", index=frame.index)
    action[(frame["decision"] == 0) & ((frame["probability"] >= cut - WINBACK_MARGIN) | (lifetime >= WINBACK_LIFETIME))] = "winback"
    action[frame["decision"] == 1] = "keep"
    action[(frame["decision"] == 1) & (frame["expected_spend"] >= top)] = "priority"
    return frame.assign(lifetime=lifetime, action_id=action)


# ---------------------------------------------------------------- explanations and spend range

@st.cache_resource
def _models():
    import shap

    folder = path(config(), ROOT, "models_dir")
    classifier = joblib.load(folder / "classifier.joblib")
    regressor = joblib.load(folder / "regressor.joblib")
    return {
        "classifier": classifier, "regressor": regressor,
        "classifier_shap": shap.TreeExplainer(classifier.steps[-1][1], feature_perturbation="tree_path_dependent"),
        "regressor_shap": shap.TreeExplainer(regressor.steps[-1][1], feature_perturbation="tree_path_dependent"),
    }


def _local_shap(model_key: str, frame: pd.DataFrame, top: int) -> tuple[pd.DataFrame, float]:
    models = _models()
    data = transformed(models[model_key], make_features(frame, config()))
    values = models[f"{model_key}_shap"](data)
    base = np.asarray(values.base_values)
    if values.values.ndim == 3:
        contributions, base = values.values[0, :, 1], base.reshape(-1, 2)[0, 1]
    else:
        contributions, base = values.values[0], base.ravel()[0]
    table = pd.DataFrame({"feature": data.columns, "value": data.iloc[0].to_numpy(), "shap": contributions})
    table = table.reindex(table["shap"].abs().sort_values(ascending=False).index).head(top)
    table["label"] = table["feature"].map(friendly)
    return table, float(base)


def drivers(frame: pd.DataFrame, top: int = 8) -> tuple[pd.DataFrame, float]:
    """Local SHAP of the classifier for one purchase: the features that moved its probability most."""
    return _local_shap("classifier", frame, top)


def spend_drivers(frame: pd.DataFrame, top: int = 8) -> tuple[pd.DataFrame, float]:
    """Local SHAP of the regressor (in euros): what moved the spend predicted if the customer returns."""
    return _local_shap("regressor", frame, top)


def tree_spread(regressor: Pipeline, x: pd.DataFrame, low: float = 0.1, high: float = 0.9) -> np.ndarray | None:
    """10th and 90th percentile of the forest's trees: a range for the spend if the customer returns.

    Only in a random forest is each tree a full forecast of the spend. In boosting each tree adds a small
    correction to the previous ones, so for any other model there is no range (None).
    """
    model = regressor.steps[-1][1]
    if not isinstance(model, RandomForestRegressor):
        return None
    data = transformed(regressor, x).to_numpy()
    trees = np.stack([tree.predict(data) for tree in model.estimators_])
    return np.maximum(0, np.quantile(trees, [low, high], axis=0)).T


def spend_range(frame: pd.DataFrame) -> tuple[float, float] | None:
    """Range (10th-90th percentile of the trees) of the spend if this customer returns; None if not a forest."""
    spread = tree_spread(_models()["regressor"], make_features(frame, config()))
    return None if spread is None else (float(spread[0, 0]), float(spread[0, 1]))


def summary(table: pd.DataFrame, probability: float, decision: int) -> str:
    """One plain-language sentence from the SHAP drivers of the probability."""
    def number(value) -> str:
        try:
            value = float(value)
        except (TypeError, ValueError):
            return str(value)
        if pd.isna(value):
            return "—"
        digits = 0 if abs(value) >= 100 or float(value).is_integer() else 1 if abs(value) >= 10 else 2
        text = f"{value:,.{digits}f}".replace(",", " ")
        return text.replace(".", ",") if tr("en", "pt") == "pt" else text

    def name(row) -> str:
        label = row["label"]
        if " = " in label:   # one-hot category: 1 means it is that category, 0 means it is not
            field, category = label.split(" = ", 1)
            return f"{field.lower()} {'=' if row['value'] == 1 else '≠'} {category}"
        return f"{label.lower()} ({number(row['value'])})"

    up = table[table["shap"] > 0].head(2)
    down = table[table["shap"] < 0].head(2)
    verdict = (tr(f"Likely to return ({probability:.0%})", f"Deve voltar ({probability:.0%})") if decision
               else tr(f"Unlikely to return ({probability:.0%})", f"Pouco provável que volte ({probability:.0%})"))
    main, other = (up, down) if decision else (down, up)
    parts = [verdict]
    if len(main):
        parts.append(tr("mainly because of ", "sobretudo devido a ") + tr(" and ", " e ").join(name(r) for _, r in main.iterrows()))
    if len(other):
        parts.append(tr("held back by ", "travado por ") if decision else tr("despite ", "apesar de "))
        parts[-1] += tr(" and ", " e ").join(name(r) for _, r in other.iterrows())
    return ", ".join(parts[:2]) + ("; " + parts[2] if len(parts) > 2 else "") + "."


# ---------------------------------------------------------------- honest holdout predictions

def _unfitted_copy(model: Pipeline) -> Pipeline:
    """Unfitted clone of a saved pipeline, with the same steps and hyperparameters.

    A model saved by an older ``src/`` can lack an argument a step has gained since, which ``clone`` reads, so it is
    filled with the argument's current default. The copy then runs the current code of each step: it matches the saved
    model exactly only when that model was trained with the current ``src/``.
    """
    for _, step in model.steps:
        for name, param in inspect.signature(type(step).__init__).parameters.items():
            if param.default is not inspect.Parameter.empty and not hasattr(step, name):
                setattr(step, name, param.default)
    return clone(model)


@st.cache_resource(show_spinner="Refitting the models on the development period to score the holdout…")
def holdout() -> dict:
    """Predictions on the holdout (the most recent purchases) from unfitted clones of the saved models,
    fitted on the development rows only. Cloning the saved pipelines, not building them from ``config.yaml``,
    keeps this page about the same models the app predicts with, even if the config has moved on since.
    The saved models were refit on every row, so scoring the holdout with them would be in-sample.
    """
    from src.train import task_data

    cfg = config()
    saved = _models()
    frame = clean_training_rows(purchases(cfg, ROOT, "train"), cfg)
    out = {}
    for task in ("classification", "regression"):
        x, y, dates, dev, hold = task_data(frame, cfg, task)
        model = _unfitted_copy(saved["classifier" if task == "classification" else "regressor"]).fit(x[dev], y[dev])
        rows = frame.loc[x.index[hold]]
        table = pd.DataFrame({
            "ID": rows["ID"].to_numpy(), "customer_id": rows["customer_id"].to_numpy(),
            "purchase_date": pd.to_datetime(rows["purchase_date"]).to_numpy(), "y": y[hold].to_numpy(),
            "first_purchase": (pd.to_numeric(rows["prior_purchase_count"], errors="coerce").fillna(0) == 0).to_numpy(),
            "lifetime": lifetime_value(rows).to_numpy(),
        })
        if task == "classification":
            table["probability"] = model.predict_proba(x[hold])[:, 1]
        else:
            table["prediction"] = np.maximum(0, model.predict(x[hold]))
            spread = tree_spread(model, x[hold])
            if spread is not None:   # only a forest has a range; without it the page hides the range
                table[["low", "high"]] = spread
        table["period_start"], table["period_end"] = dates[hold].min(), dates[hold].max()
        out[task] = table
    return out


# ---------------------------------------------------------------- batch scoring

HISTORY_COLUMNS = ["prior_purchase_count", "days_since_previous_purchase", "customer_tenure_days", "prior_total_spend"]
CUSTOMER_COLUMNS = ["commercial_region", "island", "customer_since_year"]


def score_batch(frame: pd.DataFrame, progress=None) -> pd.DataFrame:
    """Score an uploaded table of purchases. Rows without history columns get it rebuilt from train.csv,
    like the single-purchase client; the customer file is joined when its columns are missing."""
    frame = frame.copy()
    if not set(HISTORY_COLUMNS).issubset(frame.columns):
        rows = []
        for i, record in enumerate(frame.to_dict("records")):
            for key, value in customer_history(record, config(), ROOT).items():
                if pd.isna(record.get(key)):
                    record[key] = value
            rows.append(record)
            if progress:
                progress((i + 1) / len(frame))
        frame = pd.DataFrame(rows)
    frame = attach_customers(frame.drop(columns=[c for c in CUSTOMER_COLUMNS if c in frame]), config(), ROOT)
    return assign_actions(score(frame))


# ---------------------------------------------------------------- model card

def model_card() -> dict:
    """Facts about the saved models: when they were trained and whether the inputs changed since."""
    import datetime as dt

    folder = path(config(), ROOT, "models_dir")
    trained = dt.datetime.fromtimestamp((folder / "classifier.joblib").stat().st_mtime)
    newer = [name for name, file in [("config.yaml", ROOT / "config.yaml"), ("train.csv", path(config(), ROOT, "train")),
                                     ("clientes.csv", path(config(), ROOT, "clientes"))]
             if file.exists() and dt.datetime.fromtimestamp(file.stat().st_mtime) > trained]
    return {"trained": trained, "newer": newer}


# ---------------------------------------------------------------- customers

def history_of(customer_id) -> pd.DataFrame:
    """Earlier purchases of one customer in train.csv, oldest first."""
    customer = pd.to_numeric(pd.Series([customer_id]), errors="coerce").iloc[0]
    if pd.isna(customer):
        return train().iloc[0:0]
    return train()[train()["customer_id"] == customer].sort_values("purchase_date")


def customer_row(customer_id) -> pd.Series | None:
    customer = pd.to_numeric(pd.Series([customer_id]), errors="coerce").iloc[0]
    rows = clientes()[clientes()["customer_id"] == customer] if pd.notna(customer) else clientes().iloc[0:0]
    return rows.iloc[0] if len(rows) else None
