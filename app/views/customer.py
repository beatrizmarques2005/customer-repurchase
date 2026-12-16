"""Customer page: one customer's story (purchases, rhythm, outcomes) and what the model says about them."""
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import crossfilter as xf
import data_access as da
from i18n import date, tr
from theme import C, section, style

CHART = {"displayModeBar": False}
LEGEND_BELOW = dict(legend=dict(orientation="h", yanchor="top", y=-0.14, xanchor="left", x=0))


def eur(value: float) -> str:
    return f"€{value:,.0f}".replace(",", " ")


@st.cache_data
def _directory() -> pd.DataFrame:
    """Every customer with purchases in train.csv or test.csv, largest revenue first."""
    train = da.train().groupby("customer_id").agg(purchases=("ID", "size"), revenue=("Total a Pagar", "sum"))
    test = da.test_raw().groupby("customer_id").agg(open=("ID", "size"))
    table = train.join(test, how="outer").fillna(0).reset_index()
    table["customer_id"] = table["customer_id"].astype(int)
    return table.sort_values(["revenue", "open"], ascending=False)


def _tiles(items: list, per_row: int = 3) -> None:
    for start in range(0, len(items), per_row):
        for column, (label, value, help_text) in zip(st.columns(per_row), items[start:start + per_row]):
            column.metric(label, value, help=help_text, border=True)


def _timeline(history: pd.DataFrame, opened: pd.DataFrame, page: str) -> None:
    c = C()
    fig = go.Figure()
    lookup = []
    groups = [(history[history["repeat_purchase_90d"] == 1], tr("Came back within 90 days", "Voltou em 90 dias"), c["pos"], "circle"),
              (history[history["repeat_purchase_90d"] == 0], tr("Did not come back", "Não voltou"), c["neg"], "circle")]
    for part, name, colour, symbol in groups:
        if len(part):
            fig.add_trace(go.Scatter(x=part["purchase_date"], y=part["Total a Pagar"], mode="markers", name=name,
                                     marker=dict(size=9, color=colour, symbol=symbol, line=dict(color=c["bg"], width=1.5),
                                                 opacity=xf.opacity(list(part["purchase_date"]), page, "purchase")),
                                     hovertemplate="%{x|%d/%m/%Y}<br>€%{y:,.0f}<extra>" + name + "</extra>"))
            lookup.append(list(part["purchase_date"]))
    if len(opened):
        name = tr("Open purchase (forecast)", "Compra em aberto (previsão)")
        fig.add_trace(go.Scatter(x=opened["purchase_date"], y=opened["Total a Pagar"], mode="markers", name=name,
                                 marker=dict(size=11, color="rgba(0,0,0,0)", symbol="diamond", line=dict(color=c["ink"], width=2),
                                             opacity=xf.opacity(list(opened["purchase_date"]), page, "purchase")),
                                 customdata=opened["probability"],
                                 hovertemplate="%{x|%d/%m/%Y}<br>€%{y:,.0f}<br>" + tr("return probability", "probabilidade de voltar")
                                               + " %{customdata:.0%}<extra>" + name + "</extra>"))
        lookup.append(list(opened["purchase_date"]))
    style(fig, height=370, title=tr("Purchases over time", "Compras ao longo do tempo"))
    fig.update_layout(**LEGEND_BELOW)
    fig.update_yaxes(tickprefix="€", tickformat="~s", rangemode="tozero")
    xf.chart(fig, page, "purchase", lookup, name="timeline")


def _rhythm(history: pd.DataFrame, page: str) -> None:
    c = C()
    gaps = history["purchase_date"].diff().dt.days.dropna()
    if gaps.empty:
        st.caption(tr("Only one purchase: no rhythm yet.", "Só uma compra: ainda não há ritmo."))
        return
    dates = history["purchase_date"].iloc[1:].loc[gaps.index]
    hover = "%{x|%d/%m/%Y}<br>%{y} " + tr("days since the previous purchase", "dias desde a compra anterior") + "<extra></extra>"
    fade = xf.opacity(list(dates), page, "purchase")
    if len(gaps) > 40:   # too many purchases for bars to stay visible
        fig = go.Figure(go.Scatter(x=dates, y=gaps, mode="markers", marker=dict(size=6, color=c["pos"], opacity=fade),
                                   hovertemplate=hover))
    else:
        fig = go.Figure(go.Bar(x=dates, y=gaps, marker=dict(color=c["pos"], cornerradius=3, opacity=fade), hovertemplate=hover))
    fig.add_hline(y=90, line=dict(color=c["ink"], width=1, dash="dot"),
                  annotation=dict(text=tr("90 days", "90 dias"), font=dict(size=11, color=c["ink"])), annotation_position="top left")
    fig.add_hline(y=gaps.median(), line=dict(color=c["muted"], width=1),
                  annotation=dict(text=tr(f"usual gap {gaps.median():.0f} d", f"intervalo habitual {gaps.median():.0f} d"),
                                  font=dict(size=11, color=c["muted"])), annotation_position="bottom left")
    style(fig, height=340, title=tr("Days between purchases", "Dias entre compras"))
    xf.chart(fig, page, "purchase", [list(dates)], name="rhythm")


def _model_view(customer: int, opened: pd.DataFrame, page: str) -> None:
    """Holdout purchases (known outcome, honest forecast) and open purchases (forecast only)."""
    c = C()
    hold = da.holdout()["classification"]
    hold = hold[hold["customer_id"] == customer]
    if hold.empty and opened.empty:
        st.caption(tr("No recent purchases to compare the model with.", "Sem compras recentes para comparar com o modelo."))
        return
    fig = go.Figure()
    lookup = []
    for value, name, colour in [(1, tr("Holdout · came back", "Holdout · voltou"), c["pos"]),
                                (0, tr("Holdout · did not come back", "Holdout · não voltou"), c["neg"])]:
        part = hold[hold["y"] == value]
        if len(part):
            fig.add_trace(go.Scatter(x=part["purchase_date"], y=part["probability"], mode="markers", name=name,
                                     marker=dict(size=10, color=colour, line=dict(color=c["bg"], width=1.5),
                                                 opacity=xf.opacity(list(part["purchase_date"]), page, "purchase")),
                                     hovertemplate="%{x|%d/%m/%Y}<br>%{y:.0%}<extra>" + name + "</extra>"))
            lookup.append(list(part["purchase_date"]))
    if len(opened):
        name = tr("Open purchase", "Compra em aberto")
        fig.add_trace(go.Scatter(x=opened["purchase_date"], y=opened["probability"], mode="markers", name=name,
                                 marker=dict(size=11, color="rgba(0,0,0,0)", symbol="diamond", line=dict(color=c["ink"], width=2),
                                             opacity=xf.opacity(list(opened["purchase_date"]), page, "purchase")),
                                 hovertemplate="%{x|%d/%m/%Y}<br>%{y:.0%}<extra>" + name + "</extra>"))
        lookup.append(list(opened["purchase_date"]))
    fig.add_hline(y=da.threshold(), line=dict(color=c["ink"], width=1, dash="dot"),
                  annotation=dict(text=tr("threshold", "limiar"), font=dict(size=11, color=c["ink"])), annotation_position="top left")
    style(fig, height=370, title=tr("Model forecast vs what happened", "Previsão do modelo vs o que aconteceu"))
    fig.update_layout(**LEGEND_BELOW)
    fig.update_yaxes(tickformat=".0%", range=[0, 1.02])
    xf.chart(fig, page, "purchase", lookup, name="model")
    st.caption(tr("Holdout purchases were forecast by a model that never saw them; their colour is the real outcome. "
                  "Diamonds are open purchases whose outcome is not known yet.",
                  "As compras do holdout foram previstas por um modelo que nunca as viu; a cor é o desfecho real. "
                  "Os losangos são compras em aberto cujo desfecho ainda não se conhece."))


def render() -> None:
    directory = _directory()
    labels = {row.customer_id: f"{row.customer_id} · {int(row.purchases)} {tr('purchases', 'compras')} · {eur(row.revenue)}"
              + (f" · {int(row.open)} {tr('open', 'em aberto')}" if row.open else "")
              for row in directory.itertuples()}
    options = list(labels)
    current = pd.to_numeric(pd.Series([st.session_state.get("cid")]), errors="coerce").iloc[0]
    default = options.index(int(current)) if pd.notna(current) and int(current) in labels else 0
    customer = st.selectbox(tr("Customer", "Cliente"), options, index=default, format_func=labels.get,
                            help=tr("Type to search by ID.", "Escreva para procurar pelo ID."))

    history = da.history_of(customer)
    scored = da.scored_test_actions()
    opened = scored[scored["customer_id"] == customer].sort_values("purchase_date")
    info = da.customer_row(customer)

    region = da.short(info["commercial_region"]) if info is not None else "—"
    island = da.short(info["island"]) if info is not None else "—"
    since = int(info["customer_since_year"]) if info is not None and pd.notna(info["customer_since_year"]) else "—"
    last = history.iloc[-1] if len(history) else None
    st.markdown(
        f'<div class="ets-sub">{tr("Region", "Região")} <span class="ets-strong">{region}</span> · '
        f'{tr("Island", "Ilha")} <span class="ets-strong">{island}</span> · '
        f'{tr("Salesperson", "Vendedor")} <span class="ets-strong">{last["salesperson"] if last is not None else "—"}</span> · '
        f'{tr("Payment", "Pagamento")} <span class="ets-strong">{last["payment_type"] if last is not None else "—"}</span></div>',
        unsafe_allow_html=True)

    gaps = history["purchase_date"].diff().dt.days.dropna()
    _tiles([
        (tr("Purchases", "Compras"), f"{len(history)}", tr("In the sales history (train.csv)", "No histórico de vendas (train.csv)")),
        (tr("Lifetime value", "Valor acumulado"), eur(history["Total a Pagar"].sum()), None),
        (tr("Average ticket", "Ticket médio"), eur(history["Total a Pagar"].mean()) if len(history) else "—", None),
        (tr("Usual gap", "Intervalo habitual"), f"{gaps.median():.0f} {tr('days', 'dias')}" if len(gaps) else "—",
         tr("Median days between purchases", "Mediana de dias entre compras")),
        (tr("Came back within 90 days", "Voltou em 90 dias"),
         f"{history['repeat_purchase_90d'].mean():.0%}" if len(history) else "—",
         tr("Share of their purchases followed by another within 90 days", "Parte das suas compras seguidas de outra em 90 dias")),
        (tr("Customer since", "Cliente desde"), f"{since}", None),
    ])

    if history.empty and opened.empty:
        st.info(tr("This customer has no purchases in the data.", "Este cliente não tem compras nos dados."))
        return
    page = f"customer_{customer}"   # each customer starts without a selection
    xf.chips(page, {"purchase": tr("Purchase", "Compra")}, {"purchase": date})
    chosen = xf.selected(page, "purchase")
    if chosen:
        picked = history[history["purchase_date"].isin(chosen)]
        if len(picked):
            row = picked.iloc[-1]
            came_back = tr("came back within 90 days", "voltou em 90 dias") if row["repeat_purchase_90d"] == 1 \
                else tr("did not come back within 90 days", "não voltou em 90 dias")
            st.caption(f"{date(row['purchase_date'])} · {eur(row['Total a Pagar'])} · {row['salesperson']} · "
                       f"{row['payment_type']} · {came_back}")
    left, right = st.columns(2)
    with left:
        _timeline(history, opened, page)
    with right:
        _rhythm(history, page)
    _model_view(customer, opened, page)

    if chosen and opened["purchase_date"].isin(chosen).any():
        opened = opened[opened["purchase_date"].isin(chosen)]
    if len(opened):
        section(tr("Open purchases", "Compras em aberto"))
        st.dataframe(opened, hide_index=True, column_order=["purchase_date", "Total a Pagar", "probability", "expected_spend", "action"],
                     column_config={
                         "purchase_date": st.column_config.DateColumn(tr("Purchase", "Compra"), format="DD/MM/YYYY"),
                         "Total a Pagar": st.column_config.NumberColumn(tr("This purchase", "Esta compra"), format="€%.0f"),
                         "probability": st.column_config.ProgressColumn(tr("Return probability", "Probabilidade de voltar"),
                                                                        format="percent", min_value=0, max_value=1),
                         "expected_spend": st.column_config.NumberColumn(tr("Expected 90-day spend", "Gasto esperado a 90 dias"),
                                                                         format="€%.0f"),
                         "action": tr("Action", "Ação"),
                     })
    if last is not None:
        st.caption(tr(f"Last purchase in the history: {date(last['purchase_date'])}.",
                      f"Última compra no histórico: {date(last['purchase_date'])}."))
