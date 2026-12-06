"""Cached access to the data, the saved models and the project pipeline in ``src/``.

The app never re-implements the model: every prediction goes through ``src.data`` and ``src.predict``,
the same code as ``python main.py client``, so the interface and the terminal always agree.
"""
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st
import yaml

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


def build_frame(purchase: dict) -> pd.DataFrame:
    """Same steps as ``src.client.run_client``: rebuild the history from train.csv, then join the customer."""
    purchase = dict(purchase)
    for key, value in customer_history(purchase, config(), ROOT).items():
        purchase.setdefault(key, value)
    return attach_customers(pd.DataFrame([purchase]), config(), ROOT)


def predict(frame: pd.DataFrame) -> tuple[float, int, float]:
    probability, decision, spend = infer(frame, config(), ROOT)
    return float(probability[0]), int(decision[0]), float(spend[0])


@st.cache_resource
def _classifier_and_explainer():
    import shap

    classifier = joblib.load(path(config(), ROOT, "models_dir") / "classifier.joblib")
    explainer = shap.TreeExplainer(classifier.steps[-1][1], feature_perturbation="tree_path_dependent")
    return classifier, explainer


def drivers(frame: pd.DataFrame, top: int = 8) -> tuple[pd.DataFrame, float]:
    """Local SHAP of the classifier for one purchase: the features that moved its probability most."""
    classifier, explainer = _classifier_and_explainer()
    data = transformed(classifier, make_features(frame, config()))
    values = explainer(data)
    base = values.base_values
    if values.values.ndim == 3:
        contributions, base = values.values[0, :, 1], np.asarray(base)[0, 1]
    else:
        contributions, base = values.values[0], np.asarray(base).ravel()[0]
    table = pd.DataFrame({"feature": data.columns, "value": data.iloc[0].to_numpy(), "shap": contributions})
    table = table.reindex(table["shap"].abs().sort_values(ascending=False).index).head(top)
    table["label"] = table["feature"].map(friendly)
    return table, float(base)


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
