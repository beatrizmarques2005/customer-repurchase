"""Predict page: enter a purchase and get the repeat probability, the decision, the 90-day spend and the drivers."""
import datetime as dt
import json

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import data_access as da
from i18n import date, tr
from theme import ORANGE, C, section, style

NOT_GIVEN = "—"
FORM_KEYS = ["cid", "pdate", "bruto", "desc_linha", "desc_global", "vat", "portes", "custo", "n_det", "n_inv",
             *[f"cat_{column}" for column in da.CATEGORICALS]]


def keep_form_state() -> None:
    """Streamlit forgets a widget's value when its page is not shown; re-storing it keeps the form filled in."""
    for key in FORM_KEYS:
        if key in st.session_state:
            st.session_state[key] = st.session_state[key]


def _signature(purchase: dict) -> str:
    return json.dumps(purchase, sort_keys=True, default=str)


def eur(value: float) -> str:
    return f"€{value:,.0f}".replace(",", " ")


def _options(column: str) -> list[str]:
    counts = da.train()[column].dropna().astype(str).value_counts()
    return [NOT_GIVEN, *counts.index.tolist()]


def _set_categoricals(values: dict) -> None:
    for column in da.CATEGORICALS:
        value = values.get(column)
        valid = isinstance(value, str) and value in _options(column)
        st.session_state[f"cat_{column}"] = value if valid else NOT_GIVEN


def _fill_from_test() -> None:
    """Load a random purchase of test.csv into the form (a real 'new purchase' the model never saw)."""
    row = da.test_raw().sample(1).iloc[0]
    net = float(row["Total Liquido"]) if pd.notna(row["Total Liquido"]) else 0.0

    def number(column: str, default: float = 0.0) -> float:
        return float(row[column]) if pd.notna(row[column]) else default

    st.session_state.update({
        "cid": str(int(row["customer_id"])),
        "pdate": pd.to_datetime(row["purchase_date"]).date(),
        "bruto": number("Total Bruto"), "desc_linha": number("Total Desc_ Linha"),
        "desc_global": number("Total Desc_ Global"), "portes": number("Total Portes"),
        "vat": round(number("Total Imp_") / net * 100, 1) if net > 0 else 23.0,
        "custo": float(row["Custo"]) if pd.notna(row["Custo"]) else None,
        "n_det": int(number("N_ Detalhes", 1)), "n_inv": int(number("invoice_count_current_purchase", 1)),
        "_last_cid": str(int(row["customer_id"])),
    })
    _set_categoricals(row.to_dict())


def _new_customer() -> None:
    known = set(da.train()["customer_id"].dropna().astype(int)) | set(da.clientes()["customer_id"].astype(int))
    new_id = max(known) + 1
    st.session_state.update({"cid": str(new_id), "_last_cid": str(new_id)})
    _set_categoricals(da.train()[da.CATEGORICALS].mode().iloc[0].to_dict())


def _init_state() -> None:
    defaults = {"cid": "258332", "pdate": dt.date.today(), "bruto": 600.0, "desc_linha": 0.0, "desc_global": 0.0,
                "vat": 23.0, "portes": 0.0, "custo": None, "n_det": 10, "n_inv": 1}
    for key, value in defaults.items():
        st.session_state.setdefault(key, value)
    st.session_state.setdefault("_last_cid", None)


def _customer_card(customer_id: str, purchase_date: dt.date) -> None:
    """Show who the customer is; when the ID changes, prefill the categoricals from their last purchase."""
    history = da.history_of(customer_id)
    earlier = history[history["purchase_date"] < pd.Timestamp(purchase_date)]
    info = da.customer_row(customer_id)

    if st.session_state["_last_cid"] != customer_id:
        source = history.iloc[-1].to_dict() if len(history) else da.train()[da.CATEGORICALS].mode().iloc[0].to_dict()
        _set_categoricals(source)
        st.session_state["_last_cid"] = customer_id

    region = da.short(info["commercial_region"]) if info is not None else "—"
    island = da.short(info["island"]) if info is not None else "—"
    region = tr("region not set", "região não definida") if region == "—" else region
    island = tr("island not set", "ilha não definida") if island == "—" else island
    since = int(info["customer_since_year"]) if info is not None and pd.notna(info["customer_since_year"]) else None

    if len(earlier):
        last = earlier.iloc[-1]
        days = (pd.Timestamp(purchase_date) - last["purchase_date"]).days
        rate = earlier["repeat_purchase_90d"].mean()
        lifetime, n, last_date = eur(earlier["Total a Pagar"].sum()), len(earlier), date(last["purchase_date"])
        body = tr(
            f"<b>{n}</b> earlier purchases · lifetime value <b>{lifetime}</b> · last purchase <b>{last_date}</b> "
            f"({days} days before this one) · came back within 90 days after <b>{rate:.0%}</b> of their purchases",
            f"<b>{n}</b> compras anteriores · valor acumulado <b>{lifetime}</b> · última compra <b>{last_date}</b> "
            f"({days} dias antes desta) · voltou a comprar em 90 dias após <b>{rate:.0%}</b> das suas compras")
        note = tr(f"Customer since {since or '—'} · {region} · {island}. The history fields (recency, frequency, "
                  "spend windows) are rebuilt from these purchases.",
                  f"Cliente desde {since or '—'} · {region} · {island}. Os campos de histórico (recência, frequência, "
                  "gasto por janela) são reconstruídos a partir destas compras.")
        st.markdown(f'<div class="ets-card"><span class="ets-pill yes">{tr("Returning customer", "Cliente recorrente")}</span>'
                    f'<p style="margin:.6rem 0 0 0">{body}</p><p class="ets-sub" style="margin:.3rem 0 0 0">{note}</p></div>',
                    unsafe_allow_html=True)
    else:
        known = (tr("is in the customer file", "consta do ficheiro de clientes") if info is not None
                 else tr("is not in the customer file yet", "ainda não consta do ficheiro de clientes"))
        extra = f" ({tr('since', 'desde')} {since}, {region})" if since else ""
        body = tr(f"No earlier purchase before this date. This customer {known}{extra}. The model applies its "
                  "first-purchase rules: the history fields are empty by design and are imputed as in training.",
                  f"Sem compras anteriores a esta data. Este cliente {known}{extra}. O modelo aplica as regras de "
                  "primeira compra: os campos de histórico ficam vazios por definição e são imputados como no treino.")
        st.markdown(f'<div class="ets-card"><span class="ets-pill no">{tr("New customer · first purchase", "Cliente novo · primeira compra")}'
                    f'</span><p style="margin:.6rem 0 0 0">{body}</p></div>', unsafe_allow_html=True)


def _meter(probability: float, cut: float) -> str:
    colour = C()["pos"] if probability >= cut else C()["neg"]
    caption = tr(f"Decision threshold {cut:.0%} (tuned to maximise F1 on temporal validation)",
                 f"Limiar de decisão {cut:.0%} (otimizado para o F1 na validação temporal)")
    return (f'<div class="ets-meter"><div class="fill" style="width:{probability * 100:.1f}%;background:{colour}"></div>'
            f'<div class="tick" style="left:{cut * 100:.1f}%"></div></div><div class="ets-sub">{caption}</div>')


def _action(probability: float, decision: int, spend: float, earlier: pd.DataFrame, cut: float) -> tuple[str, str]:
    q = da.spend_quantiles()
    lifetime = float(earlier["Total a Pagar"].sum()) if len(earlier) else 0.0
    if decision == 1 and spend >= q[0.75]:
        return (tr("Priority account", "Conta prioritária"),
                tr(f"Expected spend is in the top 25% of returning customers (≥ {eur(q[0.75])}). Assign dedicated account "
                   "management and protect the relationship: stock availability, delivery slots, a personal call.",
                   f"O gasto esperado está nos 25% mais altos dos clientes que voltam (≥ {eur(q[0.75])}). Atribuir gestor "
                   "de conta e proteger a relação: disponibilidade de stock, prazos de entrega, um contacto pessoal."))
    if decision == 1:
        return (tr("Keep warm", "Manter próximo"),
                tr("Likely to come back on their own. Routine follow-up and cross-sell from the portfolio "
                   "(tools, lighting, automotive care, household) rather than discounts.",
                   "Deve voltar por iniciativa própria. Acompanhamento de rotina e venda cruzada do portefólio "
                   "(ferramentas, iluminação, auto, casa) em vez de descontos."))
    if not len(earlier):
        return (tr("Onboarding nudge", "Incentivo de boas-vindas"),
                tr("First purchase and unlikely to return within 90 days. A welcome offer or a follow-up call after "
                   "delivery is the cheapest way to secure the second purchase.",
                   "Primeira compra e pouco provável que volte em 90 dias. Uma oferta de boas-vindas ou um contacto após "
                   "a entrega é a forma mais barata de garantir a segunda compra."))
    if probability >= cut - 0.15 or lifetime >= 5000:
        reason = (tr("close to it", "perto dele") if probability >= cut - 0.15
                  else tr("with a valuable history", "com um histórico valioso"))
        return (tr("Win-back incentive", "Incentivo de recuperação"),
                tr(f"Below the threshold but {reason} (lifetime value {eur(lifetime)}). Send a targeted incentive in the "
                   "next weeks, before the 90 days run out.",
                   f"Abaixo do limiar mas {reason} (valor acumulado {eur(lifetime)}). Enviar um incentivo dirigido nas "
                   "próximas semanas, antes de passarem os 90 dias."))
    return (tr("Low touch", "Contacto mínimo"),
            tr("Low chance of returning and low value at stake: include in automated campaigns only.",
               "Baixa probabilidade de voltar e pouco valor em jogo: incluir apenas em campanhas automáticas."))


def _drivers_chart(table: pd.DataFrame, base: float, kind: str) -> None:
    """Horizontal SHAP bars: percentage points of probability (kind 'probability') or euros of spend ('spend')."""
    c = C()
    table = table.iloc[::-1]
    scale, unit = (100, " pp") if kind == "probability" else (1, " €")
    effect = table["shap"] * scale
    colours = [c["pos"] if v > 0 else c["neg"] for v in effect]
    values = [f"{v:,.2f}".rstrip("0").rstrip(".") for v in table["value"]]
    labels = [f"{v:+.1f} pp" if kind == "probability" else f"{'+' if v > 0 else '−'}€{abs(v):,.0f}".replace(",", " ")
              for v in effect]
    fig = go.Figure(go.Bar(
        x=effect, y=table["label"], orientation="h", marker=dict(color=colours, cornerradius=4),
        customdata=np.column_stack([values, labels]), text=labels,
        textposition="outside", textfont=dict(color=c["ink"], size=11.5), cliponaxis=False,
        hovertemplate="<b>%{y}</b><br>" + tr("value", "valor") + ": %{customdata[0]}<br>" +
                      tr("effect", "efeito") + ": %{customdata[1]}<extra></extra>",
    ))
    fig.add_vline(x=0, line=dict(color=c["muted"], width=1))
    style(fig, height=340)
    reach = float(effect.abs().max()) * 1.9
    fig.update_xaxes(range=[-reach, reach], ticksuffix=unit if kind == "probability" else "",
                     tickprefix="" if kind == "probability" else "€", tickformat="" if kind == "probability" else "~s")
    st.plotly_chart(fig, theme=None, config={"displayModeBar": False}, key=f"drivers_{kind}")
    if kind == "probability":
        st.caption(tr(f"SHAP values of the classifier for this purchase. Starting point: the average probability ({base:.0%}); "
                      "orange pushes towards returning, blue away from it (pp = percentage points).",
                      f"Valores SHAP do classificador para esta compra. Ponto de partida: a probabilidade média ({base:.0%}); "
                      "o laranja aproxima do regresso, o azul afasta (pp = pontos percentuais)."))
    else:
        st.caption(tr(f"SHAP values of the regressor: what moved the spend predicted if they return. Starting point: the "
                      f"average returner ({eur(base)}); orange raises the spend, blue lowers it.",
                      f"Valores SHAP do regressor: o que mexeu no gasto previsto se voltar. Ponto de partida: o cliente "
                      f"médio que volta ({eur(base)}); o laranja aumenta o gasto, o azul diminui."))


def _customer_text(customer_id: str, purchase_date: str) -> str:
    """Short description of the customer for the PDF."""
    history = da.history_of(customer_id)
    earlier = history[history["purchase_date"] < pd.Timestamp(purchase_date)]
    if earlier.empty:
        return tr("New customer: first purchase in the sales history.", "Cliente novo: primeira compra no histórico de vendas.")
    return tr(f"Returning customer: {len(earlier)} earlier purchases, lifetime value {eur(earlier['Total a Pagar'].sum())}, "
              f"last purchase {date(earlier['purchase_date'].iloc[-1])}, came back within 90 days after "
              f"{earlier['repeat_purchase_90d'].mean():.0%} of their purchases.",
              f"Cliente recorrente: {len(earlier)} compras anteriores, valor acumulado {eur(earlier['Total a Pagar'].sum())}, "
              f"última compra {date(earlier['purchase_date'].iloc[-1])}, voltou em 90 dias após "
              f"{earlier['repeat_purchase_90d'].mean():.0%} das suas compras.")


# ---------------------------------------------------------------- what-if simulator

def _levers(frame: pd.DataFrame) -> dict:
    """Levers the commercial team can change, with the values to try."""
    levers = {
        "discount": (tr("Line discount (% of gross)", "Desconto de linha (% do bruto)"), np.round(np.arange(0, 0.51, 0.025), 3)),
        "gross": (tr("Order value (gross, €)", "Valor da encomenda (bruto, €)"), np.unique(np.round(np.geomspace(50, 10000, 25), -1))),
        "lines": (tr("Lines in the order", "Linhas da encomenda"), np.arange(1, 61, 3)),
    }
    if pd.to_numeric(frame["prior_purchase_count"], errors="coerce").fillna(0).iloc[0] > 0:
        levers["days"] = (tr("Days since the previous purchase", "Dias desde a compra anterior"), np.arange(1, 366, 14))
    return levers


def _variants(frame: pd.DataFrame, lever: str, values: np.ndarray) -> pd.DataFrame:
    """Copies of the purchase with one lever changed; money fields stay consistent with each other."""
    base = frame.iloc[0]
    rows = pd.concat([frame] * len(values), ignore_index=True)
    gross = pd.Series(float(base["Total Bruto"]), index=rows.index)
    discount = pd.Series(float(base["Total Desc_ Linha"]), index=rows.index)
    vat = float(base["Total Imp_"]) / float(base["Total Liquido"]) if float(base["Total Liquido"]) > 0 else 0.23
    if lever == "discount":
        discount = gross * values
    elif lever == "gross":
        share = discount / gross.replace(0, np.nan)
        gross = pd.Series(values, index=rows.index, dtype=float)
        discount = (gross * share).fillna(0)
    elif lever == "lines":
        rows["N_ Detalhes"] = values
    elif lever == "days":
        rows["days_since_previous_purchase"] = values
    if lever in ("discount", "gross"):
        net = (gross - discount - float(base["Total Desc_ Global"])).clip(lower=0)
        ratio = float(base["Custo"]) / float(base["Total Liquido"]) if pd.notna(base["Custo"]) and float(base["Total Liquido"]) > 0 else np.nan
        rows["Total Bruto"], rows["Total Desc_ Linha"], rows["Total Liquido"] = gross, discount, net
        rows["Total Imp_"], rows["Total a Pagar"] = net * vat, net * (1 + vat)
        rows["Custo"] = net * ratio
    return da.score(rows).assign(lever=values)


def _current_value(frame: pd.DataFrame, lever: str) -> float:
    row = frame.iloc[0]
    return {"discount": float(row["Total Desc_ Linha"]) / float(row["Total Bruto"]) if float(row["Total Bruto"]) else 0.0,
            "gross": float(row["Total Bruto"]), "lines": float(row["N_ Detalhes"]),
            "days": float(pd.to_numeric(row.get("days_since_previous_purchase"), errors="coerce"))}[lever]


def _what_if(result: dict, cut: float) -> None:
    c = C()
    frame = result["frame"]
    section(tr("What if…?", "E se…?"))
    st.caption(tr("Change one lever of this purchase and see how the forecast responds; everything else stays as it is. "
                  "The model learnt associations, not causes: use it to explore, not as a promise.",
                  "Mude uma alavanca desta compra e veja como a previsão responde; tudo o resto fica igual. O modelo aprendeu "
                  "associações, não causas: use-o para explorar, não como promessa."))
    levers = _levers(frame)
    if st.session_state.get("whatif_lever") not in levers:   # e.g. 'days' chosen before, now a new customer
        st.session_state["whatif_lever"] = "discount"
    lever = st.segmented_control(tr("Lever", "Alavanca"), list(levers), format_func=lambda k: levers[k][0],
                                 required=True, key="whatif_lever")
    label, values = levers[lever]
    curve = _variants(frame, lever, values)
    now = _current_value(frame, lever)
    probability, _, spend = result["out"]
    x_format = ".0%" if lever == "discount" else ""
    left, right = st.columns(2)
    for column, key, title, y_format in [
        (left, "probability", tr("Return probability", "Probabilidade de voltar"), ".0%"),
        (right, "expected_spend", tr("Expected 90-day spend", "Gasto esperado a 90 dias"), "€"),
    ]:
        with column:
            fig = go.Figure(go.Scatter(x=curve["lever"], y=curve[key], mode="lines+markers", line=dict(color=c["pos"], width=2),
                                       marker=dict(size=6), name=title,
                                       hovertemplate=label + " %{x" + (":.0%" if lever == "discount" else ":,.0f") + "}<br>" + title
                                                     + (" %{y:.0%}" if key == "probability" else " €%{y:,.0f}") + "<extra></extra>"))
            current = probability if key == "probability" else spend
            if pd.notna(now):
                fig.add_trace(go.Scatter(x=[now], y=[current], mode="markers", name=tr("This purchase", "Esta compra"),
                                         marker=dict(size=13, color=c["bg"], line=dict(color=c["ink"], width=2.5)),
                                         hovertemplate=tr("This purchase", "Esta compra") + "<extra></extra>"))
            if key == "probability":
                fig.add_hline(y=cut, line=dict(color=c["muted"], width=1, dash="dot"),
                              annotation=dict(text=tr("threshold", "limiar"), font=dict(size=11, color=c["muted"])),
                              annotation_position="top left")
                fig.update_yaxes(tickformat=".0%", range=[0, 1.02])
            else:
                fig.update_yaxes(tickprefix="€", tickformat="~s", rangemode="tozero")
            style(fig, height=320, title=title)
            fig.update_layout(showlegend=False)
            fig.update_xaxes(tickformat=x_format, type="log" if lever == "gross" else "linear",
                             title=dict(text=label, font=dict(size=11.5, color=c["muted"])))
            st.plotly_chart(fig, theme=None, config={"displayModeBar": False}, key=f"whatif_{key}")
    st.caption(tr("The ring marks this purchase as entered. The expected spend is €0 wherever the probability is below the "
                  "threshold.", "O anel marca esta compra tal como foi introduzida. O gasto esperado é €0 sempre que a "
                  "probabilidade fica abaixo do limiar."))


def render() -> None:
    if not da.models_ready():
        st.error(tr("No trained models in `models/`. Run `python main.py train --task all --final` first.",
                    "Não há modelos treinados em `models/`. Corra primeiro `python main.py train --task all --final`."))
        return
    _init_state()
    cut = da.threshold()

    left, right = st.columns([1.05, 1], gap="large")
    with left:
        section(tr("The purchase", "A compra"))
        b1, b2 = st.columns(2)
        b1.button(tr("Random test purchase", "Compra de teste aleatória"), on_click=_fill_from_test,
                  icon=":material/shuffle:", width="stretch")
        b2.button(tr("New customer", "Cliente novo"), on_click=_new_customer, icon=":material/person_add:", width="stretch")

        c1, c2 = st.columns(2)
        customer_id = c1.text_input(tr("Customer ID", "ID do cliente"), key="cid",
                                    help=tr("Returning customers are found in the sales history.",
                                            "Os clientes recorrentes são encontrados no histórico de vendas."))
        purchase_date = c2.date_input(tr("Purchase date", "Data da compra"), key="pdate", format="DD/MM/YYYY")
        _customer_card(customer_id.strip(), purchase_date)

        st.markdown(f'<div class="ets-label" style="margin-top:1rem">{tr("Values (EUR)", "Valores (EUR)")}</div>',
                    unsafe_allow_html=True)
        m1, m2, m3 = st.columns(3)
        bruto = m1.number_input(tr("Gross total", "Total bruto"), min_value=0.0, step=50.0, key="bruto")
        desc_linha = m2.number_input(tr("Line discounts", "Descontos de linha"), min_value=0.0, step=10.0, key="desc_linha")
        desc_global = m3.number_input(tr("Global discount", "Desconto global"), min_value=0.0, step=10.0, key="desc_global")
        m4, m5, m6 = st.columns(3)
        vat = m4.number_input(tr("VAT rate (%)", "Taxa de IVA (%)"), min_value=0.0, max_value=30.0, step=1.0, key="vat")
        portes = m5.number_input(tr("Shipping", "Portes"), min_value=0.0, step=5.0, key="portes")
        custo = m6.number_input(tr("Cost of goods", "Custo da mercadoria"), min_value=0.0, step=10.0, key="custo",
                                placeholder=tr("unknown", "desconhecido"),
                                help=tr("Leave empty if unknown: the pipeline imputes it.",
                                        "Deixe vazio se não souber: o pipeline imputa o valor."))
        m7, m8, _ = st.columns(3)
        n_det = m7.number_input(tr("Lines in the order", "Linhas da encomenda"), min_value=1, step=1, key="n_det")
        n_inv = m8.number_input(tr("Invoices", "Faturas"), min_value=1, step=1, key="n_inv")

        net = max(bruto - desc_linha - desc_global, 0.0)
        tax = round(net * vat / 100, 2)
        total = net + tax
        st.markdown(f'<div class="ets-sub">{tr("Net", "Líquido")} {eur(net)} · {tr("VAT", "IVA")} {eur(tax)} · '
                    f'<span class="ets-strong">{tr("To pay", "A pagar")} {eur(total)}</span></div>', unsafe_allow_html=True)

        with st.expander(tr("Order details (payment, salesperson, logistics)", "Detalhes da encomenda (pagamento, vendedor, logística)")):
            st.caption(tr("Prefilled with the customer's last purchase; change them if this order is different.",
                          "Preenchidos com a última compra do cliente; altere-os se esta encomenda for diferente."))
            d1, d2 = st.columns(2)
            for i, column in enumerate(da.CATEGORICALS):
                (d1 if i % 2 == 0 else d2).selectbox(tr(*da.COLUMN_NAMES[column]), _options(column), key=f"cat_{column}")

        go_clicked = st.button(tr("Predict", "Prever"), type="primary", icon=":material/insights:", width="stretch")

    purchase = {
        "customer_id": customer_id.strip(), "purchase_date": purchase_date.isoformat(),
        "Total Bruto": bruto, "Total Desc_ Linha": desc_linha, "Total Desc_ Global": desc_global,
        "Total Liquido": net, "Total Imp_": tax, "Total Portes": portes, "Total a Pagar": total,
        "Custo": custo if custo is not None else np.nan, "N_ Detalhes": n_det, "invoice_count_current_purchase": n_inv,
    }
    for column in da.CATEGORICALS:
        value = st.session_state.get(f"cat_{column}", NOT_GIVEN)
        if value != NOT_GIVEN:
            purchase[column] = value

    if go_clicked:
        with st.spinner(tr("Scoring…", "A calcular…")):
            frame = da.build_frame(purchase)
            st.session_state["result"] = {"inputs": purchase, "frame": frame, "out": da.predict(frame)}

    with right:
        section(tr("The forecast", "A previsão"))
        result = st.session_state.get("result")
        if result is None:
            st.info(tr("Fill in the purchase and press **Predict**. Or press *Random test purchase* to load a real "
                       "purchase from test.csv.",
                       "Preencha a compra e carregue em **Prever**. Ou carregue em *Compra de teste aleatória* para usar "
                       "uma compra real do test.csv."))
            return
        stale = _signature(result["inputs"]) != _signature(purchase)
        if stale:
            st.warning(tr("The inputs changed since this forecast. Press **Predict** to update it.",
                          "Os dados mudaram desde esta previsão. Carregue em **Prever** para a atualizar."))
        probability, decision, spend = result["out"]
        earlier = da.history_of(result["inputs"]["customer_id"])
        earlier = earlier[earlier["purchase_date"] < pd.Timestamp(result["inputs"]["purchase_date"])]
        band = da.spend_range(result["frame"])   # None when the regressor is not a forest

        k1, k2 = st.columns(2)
        with k1:
            pill = (f'<span class="ets-pill yes">{tr("Will return within 90 days", "Vai voltar em 90 dias")}</span>' if decision
                    else f'<span class="ets-pill no">{tr("Unlikely to return within 90 days", "Pouco provável que volte em 90 dias")}</span>')
            st.markdown(f'<div class="ets-card"><div class="ets-label">{tr("Return probability", "Probabilidade de voltar")}</div>'
                        f'<div class="ets-hero">{probability:.0%}</div>{_meter(probability, cut)}'
                        f'<div style="margin-top:.5rem">{pill}</div></div>', unsafe_allow_html=True)
        with k2:
            spread = "" if band is None else "<br>" + tr(
                f"If they return, most likely between <b>{eur(band[0])}</b> and <b>{eur(band[1])}</b> "
                "(10th–90th percentile of the forest's trees).",
                f"Se voltar, muito provavelmente entre <b>{eur(band[0])}</b> e <b>{eur(band[1])}</b> "
                "(percentis 10–90 das árvores da floresta).")
            if decision:
                if_returns = eur(spend / probability) if probability else "—"
                body = (f'<div class="ets-hero">{eur(spend)}</div><div class="ets-sub" style="margin-top:.6rem">'
                        + tr(f"Expected value: probability × spend predicted if they return ({if_returns}).",
                             f"Valor esperado: probabilidade × gasto previsto se voltar ({if_returns}).") + f"{spread}</div>")
            else:
                body = ('<div class="ets-hero off">€0</div><div class="ets-sub" style="margin-top:.6rem">'
                        + tr("No spend is forecast below the threshold, so both answers stay coherent.",
                             "Abaixo do limiar não se prevê gasto, para que as duas respostas sejam coerentes.")
                        + (f"<br>{tr('At stake if won back', 'Em jogo se for recuperado')}: {eur(band[0])} – {eur(band[1])}."
                           if band else "") + "</div>")
            st.markdown(f'<div class="ets-card"><div class="ets-label">{tr("Expected spend · 90 days", "Gasto esperado · 90 dias")}'
                        f'</div>{body}</div>', unsafe_allow_html=True)

        title, text = _action(probability, decision, spend, earlier, cut)
        st.markdown(f'<div class="ets-action" style="margin-top:1rem"><div class="ets-label" style="color:{ORANGE}">'
                    f'{tr("Recommended action", "Ação recomendada")}</div><b style="font-size:1.1rem">{title}</b><br>{text}</div>',
                    unsafe_allow_html=True)

        prob_table, prob_base = da.drivers(result["frame"])
        sentence = da.summary(prob_table, probability, decision)
        st.markdown(f'<div class="ets-label" style="margin-top:1.2rem">{tr("In one sentence", "Numa frase")}</div>'
                    f'<div style="margin-top:.2rem">{sentence}</div>', unsafe_allow_html=True)

        why_return, why_spend = st.tabs([tr("Why this probability?", "Porquê esta probabilidade?"),
                                         tr("Why this spend?", "Porquê este gasto?")])
        with why_return:
            _drivers_chart(prob_table, prob_base, "probability")
        with why_spend:
            spend_table, spend_base = da.spend_drivers(result["frame"])
            _drivers_chart(spend_table, spend_base, "spend")

        from report import forecast_pdf
        pdf = forecast_pdf(result["inputs"], _customer_text(result["inputs"]["customer_id"], result["inputs"]["purchase_date"]),
                           probability, decision, spend, band, (title, text), sentence, prob_table)
        d1, d2 = st.columns(2)
        d1.download_button(tr("Download one-page PDF", "Descarregar PDF de uma página"), pdf,
                           f"forecast_{result['inputs']['customer_id']}.pdf", "application/pdf",
                           icon=":material/picture_as_pdf:", width="stretch")
        with d2.popover(tr("Raw output (JSON)", "Resultado bruto (JSON)"), width="stretch"):
            st.caption(tr("Same JSON as `python main.py client`.", "O mesmo JSON de `python main.py client`."))
            st.json({"repeat_probability": probability, "repeat_decision": decision, "expected_90d_spend": spend})

    if not stale:
        _what_if(result, cut)
