"""Dashboard page: the customer base with filters (sales history) and the scored open purchases (action list)."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import crossfilter as xf
import data_access as da
from i18n import tr
from theme import C, section, style

CHART = {"displayModeBar": False}


PAGE = "dash"
MASKS = {
    "quarter": lambda f, v: f["quarter"].isin(v),
    "salesperson": lambda f, v: f["salesperson"].isin(v),
    "payment_type": lambda f, v: f["payment_type"].isin(v),
    "customer": lambda f, v: f["customer_id"].isin(v),
}
SCORED = "dash_scored"
BIN = 0.05


def probability_bin(probability: pd.Series) -> pd.Series:
    """Left edge of the 5-point bin of each probability, as on the histogram."""
    return ((probability // BIN).clip(upper=1 / BIN - 1) * BIN).round(2)


SCORED_MASKS = {
    "action": lambda f, v: f["action_id"].isin(v),
    "probability": lambda f, v: probability_bin(f["probability"]).isin(v),
}


def quarter_label(value) -> str:
    value = pd.Timestamp(value)
    return f"Q{value.quarter} {value.year}"


def eur(value: float) -> str:
    if abs(value) >= 1e6:
        return f"€{value / 1e6:.2f} M"
    if abs(value) >= 1e4:
        return f"€{value / 1e3:.0f} k"
    return f"€{value:,.0f}".replace(",", " ")


def full_eur(value: float) -> str:
    return f"€{value:,.0f}".replace(",", " ")


def count(value: int) -> str:
    return f"{value:,}".replace(",", " ")


def _tiles(items: list, per_row: int = 3) -> None:
    """KPI tiles, a few per row so labels and values are never cut."""
    for start in range(0, len(items), per_row):
        row = items[start:start + per_row]
        for column, (label, value, help_text) in zip(st.columns(per_row), row):
            column.metric(label, value, help=help_text, border=True)


def _filters(frame: pd.DataFrame) -> pd.DataFrame:
    """One row of filters above the charts."""
    first, last = frame["purchase_date"].min().date(), frame["purchase_date"].max().date()
    c1, c2, c3, c4, c5 = st.columns([1.5, 1, 1, 1, 1])
    every = tr("All", "Todos")
    period = c1.date_input(tr("Period", "Período"), value=(first, last), min_value=first, max_value=last,
                           format="DD/MM/YYYY", key="f_period")
    regions = c2.multiselect(tr("Commercial region", "Região comercial"), sorted(frame["region"].unique()),
                             placeholder=every, key="f_region")
    islands = c3.multiselect(tr("Island", "Ilha"), sorted(frame["island_s"].unique()), placeholder=every, key="f_island")
    people = c4.multiselect(tr("Salesperson", "Vendedor"), frame["salesperson"].dropna().value_counts().index.tolist(),
                            placeholder=every, key="f_sales")
    payments = c5.multiselect(tr("Payment type", "Tipo de pagamento"),
                              frame["payment_type"].dropna().value_counts().index.tolist(), placeholder=every, key="f_pay")

    mask = pd.Series(True, index=frame.index)
    if isinstance(period, tuple) and len(period) == 2:
        mask &= frame["purchase_date"].between(pd.Timestamp(period[0]), pd.Timestamp(period[1]))
    for column, chosen in [("region", regions), ("island_s", islands), ("salesperson", people), ("payment_type", payments)]:
        if chosen:
            mask &= frame[column].isin(chosen)
    return frame[mask]


def _kpis(frame: pd.DataFrame) -> None:
    returned = frame[frame["repeat_purchase_90d"] == 1]
    tiles = [
        (tr("Purchases", "Compras"), count(len(frame)), tr("Purchase occasions in the selection", "Ocasiões de compra na seleção")),
        (tr("Customers", "Clientes"), count(frame["customer_id"].nunique()), tr("Distinct customers", "Clientes distintos")),
        (tr("Revenue", "Receita"), eur(frame["Total a Pagar"].sum()),
         tr("Sum of 'Total a Pagar' (VAT included)", "Soma do 'Total a Pagar' (com IVA)")),
        (tr("Average ticket", "Ticket médio"), eur(frame["Total a Pagar"].mean() if len(frame) else 0),
         tr("Mean amount paid per purchase", "Valor médio pago por compra")),
        (tr("90-day repeat rate", "Taxa de regresso a 90 dias"), f"{frame['repeat_purchase_90d'].mean():.0%}" if len(frame) else "—",
         tr("Share of purchases followed by another one within 90 days", "Percentagem de compras seguidas de outra em 90 dias")),
        (tr("Spend of returners", "Gasto de quem volta"), eur(returned["spend_next_90d"].mean() if len(returned) else 0),
         tr("Average spend in the 90 days after a purchase, for customers who came back",
            "Gasto médio nos 90 dias seguintes a uma compra, nos clientes que voltaram")),
    ]
    _tiles(tiles)


def _over_time(frame: pd.DataFrame) -> None:
    c = C()
    frame = xf.apply(frame, PAGE, MASKS, exclude="quarter")
    quarterly = frame.groupby("quarter").agg(revenue=("Total a Pagar", "sum"), rate=("repeat_purchase_90d", "mean"),
                                              n=("ID", "size")).reset_index()
    purchases_word = tr("purchases", "compras")
    left, right = st.columns(2)
    with left:
        fade = xf.opacity(quarterly["quarter"], PAGE, "quarter")
        fig = go.Figure(go.Bar(x=quarterly["quarter"], y=quarterly["revenue"],
                               marker=dict(color=c["pos"], cornerradius=4, opacity=fade),
                               customdata=quarterly["n"],
                               hovertemplate="%{x|Q%q %Y}<br>" + tr("Revenue", "Receita") + " €%{y:,.0f}<br>%{customdata} "
                                             + purchases_word + "<extra></extra>"))
        style(fig, title=tr("Revenue per quarter", "Receita por trimestre"))
        fig.update_yaxes(tickprefix="€", tickformat="~s")
        xf.chart(fig, PAGE, "quarter", [list(quarterly["quarter"])], name="revenue")
    with right:
        average = frame["repeat_purchase_90d"].mean()
        fig = go.Figure(go.Scatter(x=quarterly["quarter"], y=quarterly["rate"], mode="lines+markers",
                                   line=dict(color=c["pos"], width=2),
                                   marker=dict(size=10, opacity=fade, line=dict(color=c["bg"], width=2)),
                                   customdata=quarterly["n"],
                                   hovertemplate="%{x|Q%q %Y}<br>" + tr("Repeat rate", "Taxa de regresso")
                                                 + " %{y:.0%}<br>%{customdata} " + purchases_word + "<extra></extra>"))
        fig.add_hline(y=average, line=dict(color=c["muted"], width=1, dash="dot"),
                      annotation=dict(text=f"{tr('average', 'média')} {average:.0%}", font=dict(color=c["muted"], size=11)),
                      annotation_position="bottom right")
        style(fig, title=tr("90-day repeat rate per quarter", "Taxa de regresso a 90 dias por trimestre"))
        fig.update_yaxes(tickformat=".0%", range=[0, 1])
        xf.chart(fig, PAGE, "quarter", [list(quarterly["quarter"])], name="rate")


def _rate_bars(frame: pd.DataFrame, column: str, title: str, minimum: int = 20) -> None:
    c = C()
    frame = xf.apply(frame, PAGE, MASKS, exclude=column)
    table = (frame.groupby(column).agg(rate=("repeat_purchase_90d", "mean"), n=("ID", "size"),
                                       revenue=("Total a Pagar", "sum")).reset_index())
    table = table[table["n"] >= minimum].sort_values("rate")
    if table.empty:
        st.caption(tr(f"{title}: not enough purchases in the selection.", f"{title}: compras insuficientes na seleção."))
        return
    labels = table[column].map(lambda v: da.short(v).replace("Maybe Tomorrow ", "").replace("VLOOKUP ", ""))
    fade = xf.opacity(table[column], PAGE, column)
    fig = go.Figure(go.Bar(x=table["rate"], y=labels, orientation="h",
                           marker=dict(color=c["pos"], cornerradius=4, opacity=fade),
                           text=[f"{r:.0%}" for r in table["rate"]], textposition="outside", cliponaxis=False,
                           textfont=dict(color=c["ink"], size=11.5), customdata=table[["n", "revenue"]],
                           hovertemplate="<b>%{y}</b><br>" + tr("Repeat rate", "Taxa de regresso") + " %{x:.0%}<br>%{customdata[0]} "
                                         + tr("purchases", "compras") + "<br>" + tr("Revenue", "Receita")
                                         + " €%{customdata[1]:,.0f}<extra></extra>"))
    style(fig, height=max(240, 34 * len(table) + 70), title=title)
    fig.update_xaxes(tickformat=".0%", range=[0, 1.08])
    xf.chart(fig, PAGE, column, [list(table[column])])
    st.caption(tr(f"Groups with at least {minimum} purchases.", f"Grupos com pelo menos {minimum} compras."))


def _customers(frame: pd.DataFrame) -> pd.DataFrame:
    end = frame["purchase_date"].max()
    table = frame.groupby("customer_id").agg(
        purchases=("ID", "size"), revenue=("Total a Pagar", "sum"), ticket=("Total a Pagar", "mean"),
        repeat_rate=("repeat_purchase_90d", "mean"), last=("purchase_date", "max"),
        region=("region", "last"), island=("island_s", "last"), salesperson=("salesperson", "last"),
    ).reset_index()
    table["recency"] = (end - table["last"]).dt.days
    labels = [tr("Active", "Ativo"), tr("Cooling", "A arrefecer"), tr("Lapsed", "Perdido")]
    table["status"] = pd.cut(table["recency"], [-1, 90, 365, float("inf")], labels=labels).astype(str)
    return table.sort_values("revenue", ascending=False)


def _customer_map(frame: pd.DataFrame) -> None:
    c = C()
    table = _customers(xf.apply(frame, PAGE, MASKS, exclude="customer"))
    if table.empty:
        return
    fade = xf.opacity(table["customer_id"], PAGE, "customer")
    fig = go.Figure(go.Scatter(
        x=table["purchases"], y=table["revenue"], mode="markers",
        marker=dict(size=9, color=table["repeat_rate"], colorscale=[[i / 4, s] for i, s in enumerate(c["seq"])],
                    cmin=0, cmax=1, line=dict(color=c["bg"], width=1.5), opacity=[0.9 * a for a in fade],
                    colorbar=dict(title=dict(text=tr("Repeat<br>rate", "Taxa de<br>regresso"), font=dict(size=11, color=c["muted"])),
                                  tickformat=".0%", thickness=10, len=0.8, outlinewidth=0, tickfont=dict(color=c["muted"]))),
        customdata=table[["customer_id", "repeat_rate", "status", "region"]],
        hovertemplate="<b>" + tr("Customer", "Cliente") + " %{customdata[0]}</b><br>%{x} " + tr("purchases", "compras")
                      + " · €%{y:,.0f}<br>" + tr("Repeat rate", "Taxa de regresso")
                      + " %{customdata[1]:.0%} · %{customdata[2]} · %{customdata[3]}<extra></extra>"))
    style(fig, height=420, title=tr("Customer map: frequency vs value (log scales)",
                                    "Mapa de clientes: frequência vs valor (escalas logarítmicas)"))
    fig.update_xaxes(type="log", tickvals=[1, 2, 5, 10, 20, 50, 100, 200],
                     title=dict(text=tr("Purchases in the selection", "Compras na seleção"), font=dict(color=c["muted"], size=11.5)))
    fig.update_yaxes(type="log", tickvals=[10, 100, 1000, 10000, 100000], ticktext=["€10", "€100", "€1k", "€10k", "€100k"],
                     title=dict(text=tr("Revenue", "Receita"), font=dict(color=c["muted"], size=11.5)))
    xf.chart(fig, PAGE, "customer", [list(table["customer_id"])])
    dark = st.session_state.get("dark")
    high, low = (tr("bright", "vivo"), tr("dark", "escuro")) if dark else (tr("dark", "escuro"), tr("light", "claro"))
    st.caption(tr(f"Each dot is a customer. Top-right are the key accounts; {high} orange dots almost always come back "
                  f"within 90 days, {low} ones rarely do.",
                  f"Cada ponto é um cliente. No canto superior direito estão as contas-chave; os pontos laranja {high} quase "
                  f"sempre voltam em 90 dias, os {low}s raramente."))


def _history() -> None:
    base = _filters(da.train())
    xf.chips(PAGE, {"quarter": tr("Quarter", "Trimestre"), "salesperson": tr("Salesperson", "Vendedor"),
                    "payment_type": tr("Payment type", "Tipo de pagamento"), "customer": tr("Customer", "Cliente")},
             {"quarter": quarter_label})
    frame = xf.apply(base, PAGE, MASKS)
    if frame.empty:
        st.warning(tr("No purchases match these filters.", "Nenhuma compra corresponde a estes filtros."))
        return
    _kpis(frame)
    _over_time(base)
    left, right = st.columns(2)
    with left:
        _rate_bars(base, "salesperson", tr("Repeat rate by salesperson", "Taxa de regresso por vendedor"))
    with right:
        _rate_bars(base, "payment_type", tr("Repeat rate by payment type", "Taxa de regresso por tipo de pagamento"))

    _customer_map(base)
    table = _customers(frame)

    section(tr("Customers", "Clientes"))
    labels = [tr("Active", "Ativo"), tr("Cooling", "A arrefecer"), tr("Lapsed", "Perdido")]
    status = st.segmented_control(tr("Status", "Estado"), labels, selection_mode="multi", default=labels,
                                  help=tr("Days since the last purchase at the end of the period: ≤ 90 active, ≤ 365 cooling, "
                                          "more lapsed.",
                                          "Dias desde a última compra no fim do período: ≤ 90 ativo, ≤ 365 a arrefecer, "
                                          "mais perdido."))
    shown = table[table["status"].isin(status or [])]
    st.dataframe(
        shown, hide_index=True, height=420,
        column_order=["customer_id", "status", "purchases", "revenue", "ticket", "repeat_rate", "last", "region", "island", "salesperson"],
        column_config={
            "customer_id": st.column_config.TextColumn(tr("Customer", "Cliente")),
            "status": tr("Status", "Estado"),
            "purchases": st.column_config.NumberColumn(tr("Purchases", "Compras")),
            "revenue": st.column_config.NumberColumn(tr("Revenue", "Receita"), format="€%.0f"),
            "ticket": st.column_config.NumberColumn(tr("Avg ticket", "Ticket médio"), format="€%.0f"),
            "repeat_rate": st.column_config.ProgressColumn(tr("Repeat rate", "Taxa de regresso"), format="percent",
                                                           min_value=0, max_value=1),
            "last": st.column_config.DateColumn(tr("Last purchase", "Última compra"), format="DD/MM/YYYY"),
            "region": tr("Region", "Região"), "island": tr("Island", "Ilha"), "salesperson": tr("Salesperson", "Vendedor"),
        },
    )
    st.download_button(tr("Download customers (CSV)", "Descarregar clientes (CSV)"), shown.to_csv(index=False).encode("utf-8"),
                       "customers.csv", "text/csv", icon=":material/download:")


def _actions() -> dict:
    """Action id -> (label, definition)."""
    return {a: (da.action_label(a), da.action_help(a)) for a in da.ACTION_IDS}


def _scored() -> None:
    if not da.models_ready():
        st.error(tr("No trained models in `models/`. Run `python main.py train --task all --final` first.",
                    "Não há modelos treinados em `models/`. Corra primeiro `python main.py train --task all --final`."))
        return
    c = C()
    actions = _actions()
    every = da.scored_test_actions()
    cut = da.threshold()
    default_actions = ["priority", "winback"]

    def _sync_table(dimension: str, values: list | None = None) -> None:
        """A clicked action also becomes the action shown in the list below."""
        if dimension == "action":
            st.session_state["f_actions"] = list(values) if values else default_actions

    xf.chips(SCORED, {"action": tr("Action", "Ação"), "probability": tr("Return probability", "Probabilidade de voltar")},
             {"action": lambda a: actions[a][0], "probability": lambda b: f"{b:.0%}–{b + BIN:.0%}"},
             on_clear=_sync_table)
    frame = xf.apply(every, SCORED, SCORED_MASKS)
    if frame.empty:
        st.warning(tr("No purchases match these filters.", "Nenhuma compra corresponde a estes filtros."))
        return

    st.caption(tr(f"The {len(every)} purchases of test.csv, scored by the saved models exactly as `python main.py predict` "
                  "does. Each row is a purchase after the training period; the question is what happens in the next 90 days.",
                  f"As {len(every)} compras do test.csv, avaliadas pelos modelos guardados tal como em `python main.py predict`. "
                  "Cada linha é uma compra posterior ao período de treino; a pergunta é o que acontece nos 90 dias seguintes."))
    returning = frame[frame["decision"] == 1]
    tiles = [
        (tr("Open purchases", "Compras em aberto"), f"{len(frame)}", None),
        (tr("Predicted to return", "Previstas voltar"), f"{len(returning)} ({len(returning) / len(frame):.0%})", None),
        (tr("Expected 90-day revenue", "Receita esperada a 90 dias"), eur(frame["expected_spend"].sum()),
         tr("Sum of the expected spend (probability × spend)", "Soma do gasto esperado (probabilidade × gasto)")),
        (tr("Priority accounts", "Contas prioritárias"), f"{(frame['action_id'] == 'priority').sum()}", actions["priority"][1]),
        (tr("Win-back targets", "Clientes a recuperar"), f"{(frame['action_id'] == 'winback').sum()}", actions["winback"][1]),
    ]
    _tiles(tiles)

    left, right = st.columns([1.2, 1])
    with left:
        rows = xf.apply(every, SCORED, SCORED_MASKS, exclude="probability")
        bins = [round(i * BIN, 2) for i in range(round(1 / BIN))]
        fade = xf.opacity(bins, SCORED, "probability")
        ranges = [f"{b:.0%}–{b + BIN:.0%}" for b in bins]
        fig = go.Figure()
        for name, part, colour in [(tr("Will return", "Vai voltar"), rows[rows["decision"] == 1], c["pos"]),
                                   (tr("Unlikely to return", "Pouco provável"), rows[rows["decision"] == 0], c["neg"])]:
            counts = probability_bin(part["probability"]).value_counts().reindex(bins, fill_value=0)
            fig.add_trace(go.Bar(x=[b + BIN / 2 for b in bins], y=counts.to_numpy(), width=BIN, name=name,
                                 marker=dict(color=colour, opacity=fade, line=dict(color=c["bg"], width=2)),
                                 customdata=ranges,
                                 hovertemplate="%{customdata}<br>%{y} " + tr("purchases", "compras") + "<extra>" + name + "</extra>"))
        fig.add_vline(x=cut, line=dict(color=c["ink"], width=1.5, dash="dot"),
                      annotation=dict(text=f"{tr('threshold', 'limiar')} {cut:.0%}", font=dict(size=11, color=c["ink"])),
                      annotation_position="top")
        style(fig, title=tr("Return probability of the open purchases", "Probabilidade de voltar das compras em aberto"))
        fig.update_layout(barmode="stack", bargap=0)
        fig.update_xaxes(tickformat=".0%", range=[0, 1])
        xf.chart(fig, SCORED, "probability", [bins, bins])
    with right:
        rows = xf.apply(every, SCORED, SCORED_MASKS, exclude="action")
        counts = rows.groupby("action_id").agg(n=("ID", "size"), spend=("expected_spend", "sum")).reindex(list(actions)).fillna(0)
        fig = go.Figure(go.Bar(x=counts["n"], y=[actions[a][0] for a in counts.index], orientation="h",
                               marker=dict(color=[c["pos"], c["pos_2"], c["neg"], c["neg_2"]], cornerradius=4,
                                           opacity=xf.opacity(list(counts.index), SCORED, "action")),
                               text=[f"{int(n)}" for n in counts["n"]], textposition="outside", cliponaxis=False,
                               textfont=dict(color=c["ink"]), customdata=counts["spend"],
                               hovertemplate="<b>%{y}</b><br>%{x} " + tr("purchases", "compras") + "<br>"
                                             + tr("Expected spend", "Gasto esperado") + " €%{customdata:,.0f}<extra></extra>"))
        style(fig, title=tr("Recommended actions", "Ações recomendadas"))
        fig.update_yaxes(autorange="reversed")
        xf.chart(fig, SCORED, "action", [list(counts.index)], on_change=lambda values: _sync_table("action", values))

    section(tr("Action list", "Lista de ações"))
    chosen = st.segmented_control(tr("Action", "Ação"), list(actions), format_func=lambda a: actions[a][0],
                                  selection_mode="multi", default=default_actions, key="f_actions",
                                  help="\n\n".join(f"**{label}**: {text}" for label, text in actions.values()))
    shown = frame[frame["action_id"].isin(chosen or [])].sort_values(["action_id", "expected_spend", "lifetime"],
                                                                     ascending=[True, False, False])
    st.dataframe(
        shown, hide_index=True, height=420,
        column_order=["customer_id", "purchase_date", "action", "probability", "expected_spend", "Total a Pagar",
                      "lifetime", "prior_purchase_count", "region", "salesperson"],
        column_config={
            "customer_id": st.column_config.TextColumn(tr("Customer", "Cliente")),
            "purchase_date": st.column_config.DateColumn(tr("Purchase", "Compra"), format="DD/MM/YYYY"),
            "action": tr("Action", "Ação"),
            "probability": st.column_config.ProgressColumn(tr("Return probability", "Probabilidade de voltar"),
                                                           format="percent", min_value=0, max_value=1),
            "expected_spend": st.column_config.NumberColumn(tr("Expected 90-day spend", "Gasto esperado a 90 dias"), format="€%.0f"),
            "Total a Pagar": st.column_config.NumberColumn(tr("This purchase", "Esta compra"), format="€%.0f"),
            "lifetime": st.column_config.NumberColumn(tr("Lifetime value", "Valor acumulado"), format="€%.0f"),
            "prior_purchase_count": st.column_config.NumberColumn(tr("Earlier purchases", "Compras anteriores"), format="%d"),
            "region": tr("Region", "Região"), "salesperson": tr("Salesperson", "Vendedor"),
        },
    )
    export = shown[["ID", "customer_id", "purchase_date", "action", "probability", "decision", "expected_spend", "lifetime"]]
    st.download_button(tr("Download action list (CSV)", "Descarregar lista de ações (CSV)"),
                       export.to_csv(index=False).encode("utf-8"), "action_list.csv", "text/csv", icon=":material/download:")


def _planner() -> None:
    """Win-back campaign planner: who to contact, at what cost, for what return (assumptions are editable)."""
    if not da.models_ready():
        st.error(tr("No trained models in `models/`. Run `python main.py train --task all --final` first.",
                    "Não há modelos treinados em `models/`. Corra primeiro `python main.py train --task all --final`."))
        return
    c = C()
    hold = da.holdout()["classification"]
    open_purchases = da.scored_test()
    train = da.train()
    returned = train.loc[train["repeat_purchase_90d"] == 1, "spend_next_90d"]
    net = (train["Total Liquido"] - train["Custo"]).sum() / train["Total Liquido"].sum()

    st.markdown(tr(
        "Plan a **win-back campaign**: every purchase whose return probability is below the campaign cut gets an "
        "incentive. The curve is computed on the **holdout** (recent purchases the model never saw, whose outcome is "
        "known), then applied to the open purchases. Change the assumptions to match the commercial team's numbers.",
        "Planeie uma **campanha de recuperação**: cada compra com probabilidade de voltar abaixo do corte da campanha "
        "recebe um incentivo. A curva é calculada no **holdout** (compras recentes que o modelo nunca viu, cujo desfecho é "
        "conhecido) e depois aplicada às compras em aberto. Ajuste os pressupostos aos números da equipa comercial."))
    a1, a2, a3, a4 = st.columns(4)
    cost = a1.number_input(tr("Cost per contact (€)", "Custo por contacto (€)"), min_value=0.0, value=15.0, step=5.0)
    success = a2.slider(tr("Incentive success rate", "Taxa de sucesso do incentivo"), 0.0, 1.0, 0.2, 0.05,
                        format="%.2f", help=tr("Share of customers who would not have returned and come back thanks to "
                                               "the incentive.", "Parte dos clientes que não voltariam e voltam graças ao incentivo."))
    margin = a3.slider(tr("Gross margin", "Margem bruta"), 0.0, 1.0, float(round(net, 2)), 0.05, format="%.2f",
                       help=tr("Default: the historical margin, 1 − cost / net value.",
                               "Por defeito: a margem histórica, 1 − custo / valor líquido."))
    value = a4.number_input(tr("90-day spend of a recovered customer (€)", "Gasto a 90 dias de um cliente recuperado (€)"),
                            min_value=0.0, value=float(round(returned.median(), -1)), step=50.0,
                            help=tr("Default: the median 90-day spend of customers who came back.",
                                    "Por defeito: a mediana do gasto a 90 dias de quem voltou."))

    grid = np.round(np.arange(0.05, 0.96, 0.01), 2)
    lost = (hold["y"] == 0).to_numpy()
    open_probability = open_purchases["probability"].to_numpy()
    rows = []
    for t in grid:
        contacted = hold["probability"].to_numpy() < t
        precision = (contacted & lost).sum() / max(contacted.sum(), 1)   # contacted purchases that would be lost
        contacts = int((open_probability < t).sum())
        rows.append({"t": t, "precision": precision, "contacts": contacts,
                     "net": contacts * precision * success * value * margin - contacts * cost})
    curve = pd.DataFrame(rows)
    best = curve.loc[curve["net"].idxmax()]
    st.session_state.setdefault("plan_cut", float(da.threshold()))
    chosen = st.slider(tr("Campaign cut: contact purchases with a return probability below", "Corte da campanha: contactar "
                          "compras com probabilidade de voltar abaixo de"), 0.05, 0.95, step=0.01, format="%.2f",
                       key="plan_cut", help=tr("Or click a point of the curve.", "Ou clique num ponto da curva."))
    at = curve.iloc[(curve["t"] - chosen).abs().argmin()]

    left, right = st.columns([1.3, 1])
    with left:
        fig = go.Figure(go.Scatter(x=curve["t"], y=curve["net"], mode="lines",
                                   line=dict(color=c["pos"], width=2),
                                   hovertemplate=tr("cut", "corte") + " %{x:.0%}<br>" + tr("net value", "valor líquido")
                                                 + " €%{y:,.0f}<extra></extra>"))
        fig.add_vline(x=chosen, line=dict(color=c["ink"], width=1.5, dash="dot"),
                      annotation=dict(text=tr("your cut", "o seu corte"), font=dict(size=11, color=c["ink"])))
        fig.add_trace(go.Scatter(x=[best["t"]], y=[best["net"]], mode="markers",
                                 marker=dict(size=11, color=c["pos"], line=dict(color=c["bg"], width=2)),
                                 hovertemplate=tr("best cut", "melhor corte") + " %{x:.0%}<br>€%{y:,.0f}<extra></extra>"))
        fig.add_hline(y=0, line=dict(color=c["muted"], width=1))
        style(fig, title=tr(f"Expected net value for the {len(open_purchases)} open purchases",
                            f"Valor líquido esperado para as {len(open_purchases)} compras em aberto"))
        fig.update_layout(showlegend=False)
        fig.update_xaxes(tickformat=".0%")
        fig.update_yaxes(tickprefix="€", tickformat="~s")
        xf.click_sets(fig, "plan_curve", "plan_cut", list(curve["t"]))
    with right:
        contacts = int(at["contacts"])
        recovered = contacts * at["precision"] * success
        spend = contacts * cost
        gain = recovered * value * margin
        _tiles([
            (tr("Customers to contact", "Clientes a contactar"), f"{contacts}", tr("Open purchases below the cut",
                                                                                  "Compras em aberto abaixo do corte")),
            (tr("Would be lost", "Seriam perdidos"), f"{at['precision']:.0%}",
             tr("On the holdout, share of contacted purchases whose customer did not return",
                "No holdout, parte das compras contactadas cujo cliente não voltou")),
            (tr("Recovered (expected)", "Recuperados (esperado)"), f"{recovered:.0f}", None),
            (tr("Campaign cost", "Custo da campanha"), full_eur(spend), None),
            (tr("Margin recovered", "Margem recuperada"), full_eur(gain), None),
            (tr("Net value", "Valor líquido"), full_eur(gain - spend), None),
        ], per_row=2)
    st.info(tr(f"With these assumptions the most profitable cut is **{best['t']:.0%}**. The model's own decision threshold "
               f"({da.threshold():.0%}) answers a different question (will they return?); the campaign cut answers who is "
               "worth an incentive.",
               f"Com estes pressupostos o corte mais rentável é **{best['t']:.0%}**. O limiar de decisão do modelo "
               f"({da.threshold():.0%}) responde a outra pergunta (vão voltar?); o corte da campanha responde a quem vale a "
               "pena dar um incentivo."))


def render() -> None:
    labels = {"history": tr("Sales history", "Histórico de vendas"),
              "scored": tr("Open purchases · scored", "Compras em aberto · previstas"),
              "planner": tr("Campaign planner", "Planeador de campanhas")}
    view = st.segmented_control("view", list(labels), key="dash_view", required=True, default="history",
                                format_func=labels.get, label_visibility="collapsed")
    if view == "scored":
        _scored()
    elif view == "planner":
        _planner()
    else:
        _history()
