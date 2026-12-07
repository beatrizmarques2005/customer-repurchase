"""Batch page: upload a CSV of purchases, score them all and download the action list."""
import pandas as pd
import streamlit as st

import data_access as da
from i18n import tr
from theme import section

TEMPLATE_COLUMNS = ["customer_id", "purchase_date", "Total Bruto", "Total Desc_ Linha", "Total Desc_ Global", "Total Liquido",
                    "Total Imp_", "Total Portes", "Total a Pagar", "Custo", "N_ Detalhes", "invoice_count_current_purchase",
                    *da.CATEGORICALS]


def eur(value: float) -> str:
    return f"€{value:,.0f}".replace(",", " ")


def _template() -> bytes:
    """Three purchases of test.csv with only the purchase fields: the history is rebuilt on upload."""
    return da.test_raw()[TEMPLATE_COLUMNS].head(3).to_csv(index=False).encode("utf-8")


def render() -> None:
    if not da.models_ready():
        st.error(tr("No trained models in `models/`. Run `python main.py train --task all --final` first.",
                    "Não há modelos treinados em `models/`. Corra primeiro `python main.py train --task all --final`."))
        return
    st.markdown(tr(
        "Score many purchases at once. Upload a CSV with one purchase per row: `customer_id`, `purchase_date` and the "
        "purchase fields. If the history columns are missing (as in the template), they are rebuilt from the sales history "
        "for each customer, exactly like the single-purchase form. A file with the full columns of `test.csv` is scored "
        "as it is.",
        "Avalie muitas compras de uma vez. Carregue um CSV com uma compra por linha: `customer_id`, `purchase_date` e os "
        "campos da compra. Se faltarem as colunas de histórico (como no modelo), são reconstruídas a partir do histórico de "
        "vendas de cada cliente, tal como no formulário. Um ficheiro com todas as colunas do `test.csv` é avaliado como está."))
    c1, c2 = st.columns([1, 1])
    c1.download_button(tr("Download the template (CSV)", "Descarregar o modelo (CSV)"), _template(), "purchases_template.csv",
                       "text/csv", icon=":material/description:", width="stretch")
    use_test = c2.button(tr("Use test.csv as an example", "Usar o test.csv como exemplo"), icon=":material/dataset:",
                         width="stretch")
    upload = st.file_uploader(tr("Purchases (CSV)", "Compras (CSV)"), type="csv")

    if use_test:
        st.session_state["batch_source"] = ("test.csv", da.test_raw())
    elif upload is not None:
        try:
            st.session_state["batch_source"] = (upload.name, pd.read_csv(upload))
        except Exception as error:  # a broken file should not break the page
            st.error(tr(f"Could not read the file: {error}", f"Não foi possível ler o ficheiro: {error}"))
            return
    source = st.session_state.get("batch_source")
    if source is None:
        return
    name, frame = source
    missing = [c for c in ("customer_id", "purchase_date") if c not in frame]
    if missing:
        st.error(tr(f"Missing required columns: {', '.join(missing)}", f"Faltam colunas obrigatórias: {', '.join(missing)}"))
        return

    key = (name, len(frame), tuple(frame.columns))
    if st.session_state.get("batch_key") != key:
        bar = st.progress(0.0, text=tr("Rebuilding the purchase histories…", "A reconstruir os históricos de compra…"))
        result = da.score_batch(frame, progress=lambda share: bar.progress(share))
        bar.empty()
        st.session_state["batch_key"], st.session_state["batch_result"] = key, result
    result = st.session_state["batch_result"].assign(
        action=lambda f: f["action_id"].map(da.action_label))

    section(tr(f"Results · {name}", f"Resultados · {name}"))
    returning = result["decision"] == 1
    tiles = [
        (tr("Purchases scored", "Compras avaliadas"), f"{len(result)}"),
        (tr("Predicted to return", "Previstas voltar"), f"{returning.sum()} ({returning.mean():.0%})"),
        (tr("Expected 90-day revenue", "Receita esperada a 90 dias"), eur(result["expected_spend"].sum())),
    ]
    for column, (label, value) in zip(st.columns(3), tiles):
        column.metric(label, value, border=True)
    counts = result["action_id"].value_counts()
    for column, action in zip(st.columns(4), da.ACTION_IDS):
        column.metric(da.action_label(action), f"{counts.get(action, 0)}", help=da.action_help(action), border=True)

    shown = result.sort_values(["decision", "expected_spend", "probability"], ascending=[False, False, False])
    st.dataframe(shown, hide_index=True, height=440,
                 column_order=["customer_id", "purchase_date", "action", "probability", "expected_spend", "Total a Pagar", "lifetime"],
                 column_config={
                     "customer_id": st.column_config.TextColumn(tr("Customer", "Cliente")),
                     "purchase_date": tr("Purchase", "Compra"),
                     "action": tr("Action", "Ação"),
                     "probability": st.column_config.ProgressColumn(tr("Return probability", "Probabilidade de voltar"),
                                                                    format="percent", min_value=0, max_value=1),
                     "expected_spend": st.column_config.NumberColumn(tr("Expected 90-day spend", "Gasto esperado a 90 dias"),
                                                                     format="€%.0f"),
                     "Total a Pagar": st.column_config.NumberColumn(tr("This purchase", "Esta compra"), format="€%.0f"),
                     "lifetime": st.column_config.NumberColumn(tr("Lifetime value", "Valor acumulado"), format="€%.0f"),
                 })
    export = shown[[c for c in ["ID", "customer_id", "purchase_date", "action", "probability", "decision", "expected_spend", "lifetime"]
                    if c in shown]]
    st.download_button(tr("Download the scored purchases (CSV)", "Descarregar as compras avaliadas (CSV)"),
                       export.to_csv(index=False).encode("utf-8"), "scored_purchases.csv", "text/csv",
                       icon=":material/download:")
