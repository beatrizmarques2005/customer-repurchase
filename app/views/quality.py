"""Model quality page: how the models do on the holdout (calibration, errors, threshold, spend accuracy)."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import f1_score, mean_absolute_error, precision_score, r2_score, recall_score, roc_auc_score

import crossfilter as xf
import data_access as da
from i18n import date, tr
from theme import C, section, style

CHART = {"displayModeBar": False}
PAGE = "quality"
EDGES = np.linspace(0, 1, 11)
CELLS = {"0|0": ("Did not return · predicted no", "Não voltou · previsto não"),
         "0|1": ("Did not return · predicted yes", "Não voltou · previsto sim"),
         "1|0": ("Returned · predicted no", "Voltou · previsto não"),
         "1|1": ("Returned · predicted yes", "Voltou · previsto sim")}


def _decile(probability: pd.Series) -> pd.Series:
    """Index 0–9 of the 10-point probability bin, as on the calibration chart."""
    return pd.Series(pd.cut(probability, EDGES, include_lowest=True).cat.codes, index=probability.index)


def _cell(frame: pd.DataFrame, cut: float) -> pd.Series:
    return frame["y"].astype(int).astype(str) + "|" + (frame["probability"] >= cut).astype(int).astype(str)


def _filtered(cls: pd.DataFrame, reg: pd.DataFrame, cut: float,
              exclude: str | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Holdout rows of both tasks that pass the page's cross-filters (except ``exclude``).

    The spend rows follow the purchase-level filters through their purchase ID.
    """
    masks = {"segment": lambda f, v: _segment(f).isin(v), "calibration": lambda f, v: _decile(f["probability"]).isin(v),
             "cell": lambda f, v: _cell(f, cut).isin(v)}
    cls = xf.apply(cls, PAGE, masks, exclude)
    reg = xf.apply(reg, PAGE, {"segment": masks["segment"]}, exclude)
    if any(xf.selected(PAGE, name) for name in ("calibration", "cell") if name != exclude):
        reg = reg[reg["ID"].isin(cls["ID"])]
    return cls, reg


def eur(value: float) -> str:
    return f"€{value:,.0f}".replace(",", " ")


def _tiles(items: list, per_row: int = 3) -> None:
    for start in range(0, len(items), per_row):
        for column, (label, value, help_text) in zip(st.columns(per_row), items[start:start + per_row]):
            column.metric(label, value, help=help_text, border=True)


def _segment(frame: pd.DataFrame) -> pd.Series:
    """Customer segment at the time of the purchase: first purchase, or value tier of the lifetime spend."""
    tiers = pd.cut(frame["lifetime"], [-1, 1_000, 10_000, 50_000, float("inf")],
                   labels=["< €1k", "€1k – 10k", "€10k – 50k", "> €50k"]).astype(str)
    return tiers.where(~frame["first_purchase"], tr("First purchase", "Primeira compra"))


def _calibration(cls: pd.DataFrame) -> None:
    c = C()
    table = cls.groupby(_decile(cls["probability"])).agg(predicted=("probability", "mean"), observed=("y", "mean"),
                                                         n=("y", "size"))
    fade = xf.opacity(list(table.index), PAGE, "calibration")
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(color=c["muted"], width=1, dash="dot"),
                             hoverinfo="skip", name=tr("Perfect calibration", "Calibração perfeita")))
    fig.add_trace(go.Scatter(x=table["predicted"], y=table["observed"], mode="lines+markers",
                             line=dict(color=c["pos"], width=2),
                             marker=dict(size=11, opacity=fade, line=dict(color=c["bg"], width=2)),
                             customdata=table["n"], name=tr("Model", "Modelo"),
                             hovertemplate=tr("predicted", "previsto") + " %{x:.0%}<br>" + tr("observed", "observado")
                                           + " %{y:.0%}<br>%{customdata} " + tr("purchases", "compras") + "<extra></extra>"))
    style(fig, height=360, title=tr("Calibration: predicted vs observed return rate",
                                    "Calibração: taxa de regresso prevista vs observada"))
    fig.update_xaxes(tickformat=".0%", range=[0, 1], title=dict(text=tr("Predicted probability", "Probabilidade prevista"),
                                                                font=dict(size=11.5, color=c["muted"])))
    fig.update_yaxes(tickformat=".0%", range=[0, 1], title=dict(text=tr("Share that returned", "Parte que voltou"),
                                                                font=dict(size=11.5, color=c["muted"])))
    xf.chart(fig, PAGE, "calibration", [None, list(table.index)])
    st.caption(tr("Purchases grouped in bins of 10 points of predicted probability. On the dotted line, a 70% forecast "
                  "means 7 in 10 customers come back.",
                  "Compras agrupadas em intervalos de 10 pontos de probabilidade prevista. Na linha tracejada, uma "
                  "previsão de 70% significa que 7 em cada 10 clientes voltam."))


def _confusion(cls: pd.DataFrame, cut: float) -> None:
    c = C()
    predicted = (cls["probability"] >= cut).astype(int)
    labels = [tr("Did not return", "Não voltou"), tr("Returned", "Voltou")]
    columns = [tr("Predicted: no", "Previsto: não"), tr("Predicted: yes", "Previsto: sim")]
    matrix = np.array([[((cls["y"] == a) & (predicted == b)).sum() for b in (0, 1)] for a in (0, 1)])
    share = matrix / max(matrix.sum(), 1)
    text = [[f"{matrix[i, j]}<br>{share[i, j]:.0%}" for j in range(2)] for i in range(2)]
    fig = go.Figure(go.Heatmap(
        z=matrix, x=columns, y=labels,
        text=text, texttemplate="%{text}", textfont=dict(size=15), showscale=False, xgap=3, ygap=3,
        colorscale=[[i / 4, s] for i, s in enumerate(c["seq"])], hoverinfo="skip"))
    # Heatmaps cannot be selected: a transparent marker on each cell takes the click and the hover.
    cells = [f"{a}|{b}" for a in (0, 1) for b in (0, 1)]
    fig.add_trace(go.Scatter(
        x=[columns[b] for a in (0, 1) for b in (0, 1)], y=[labels[a] for a in (0, 1) for b in (0, 1)], mode="markers",
        marker=dict(size=90, symbol="square", color="rgba(0,0,0,0)"), customdata=[matrix[a, b] for a in (0, 1) for b in (0, 1)],
        showlegend=False, hovertemplate="%{y} · %{x}<br>%{customdata} " + tr("purchases", "compras") + "<extra></extra>"))
    for index, key in enumerate(cells):
        if key in xf.selected(PAGE, "cell"):
            a, b = divmod(index, 2)
            fig.add_shape(type="rect", x0=b - 0.5, x1=b + 0.5, y0=a - 0.5, y1=a + 0.5,
                          line=dict(color=c["ink"], width=3))
    style(fig, height=360, title=tr(f"Confusion matrix at {cut:.0%}", f"Matriz de confusão a {cut:.0%}"))
    fig.update_yaxes(autorange="reversed", showgrid=False)
    fig.update_xaxes(showgrid=False, side="bottom")
    xf.chart(fig, PAGE, "cell", [None, cells])


def _threshold_curve(cls: pd.DataFrame, cut: float, saved: float) -> None:
    c = C()
    grid = np.round(np.arange(0.05, 0.96, 0.01), 2)
    y = cls["y"].to_numpy()
    p = cls["probability"].to_numpy()
    rows = [{"t": t, "precision": precision_score(y, p >= t, zero_division=0),
             "recall": recall_score(y, p >= t, zero_division=0), "f1": f1_score(y, p >= t, zero_division=0)} for t in grid]
    curve = pd.DataFrame(rows)
    series = [("f1", "F1", c["pos"], "solid"), ("precision", tr("Precision", "Precisão"), c["neg"], "solid"),
              ("recall", tr("Recall", "Sensibilidade"), c["muted"], "dash")]
    fig = go.Figure()
    for key, name, colour, dash in series:
        fig.add_trace(go.Scatter(x=curve["t"], y=curve[key], mode="lines", name=name, line=dict(color=colour, width=2, dash=dash),
                                 hovertemplate=name + " %{y:.2f}<extra></extra>"))
        end = curve.iloc[-1]
        fig.add_annotation(x=end["t"], y=end[key], text=name, showarrow=False, xanchor="left", xshift=6,
                           font=dict(size=11.5, color=c["ink"]))
    fig.add_vline(x=saved, line=dict(color=c["muted"], width=1, dash="dot"),
                  annotation=dict(text=tr("saved", "guardado"), font=dict(size=11, color=c["muted"])),
                  annotation_position="bottom right")
    fig.add_vline(x=cut, line=dict(color=c["ink"], width=1.5),
                  annotation=dict(text=f"{cut:.0%}", font=dict(size=11, color=c["ink"])), annotation_position="top")
    style(fig, height=360, title=tr("Precision, recall and F1 by threshold", "Precisão, sensibilidade e F1 por limiar"))
    fig.update_layout(hovermode="x unified", margin=dict(r=90))
    fig.update_xaxes(tickformat=".0%", range=[0.05, 0.95])
    fig.update_layout(showlegend=False)   # the lines are labelled directly
    fig.update_yaxes(range=[0, 1.02])
    xf.click_sets(fig, "quality_threshold_curve", "quality_cut", list(grid))


def _spend_scatter(reg: pd.DataFrame) -> None:
    c = C()
    if reg.empty:
        st.caption(tr("No customer in the selection returned, so there is no spend to compare.",
                      "Nenhum cliente da seleção voltou, por isso não há gasto para comparar."))
        return
    low = max(1.0, float(min(reg["y"].min(), reg["prediction"].min())))
    high = float(max(reg["y"].max(), reg["prediction"].max()))
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=[low, high], y=[low, high], mode="lines", line=dict(color=c["muted"], width=1, dash="dot"),
                             hoverinfo="skip", showlegend=False))
    has_range = "low" in reg   # only a forest regressor gives a range
    fig.add_trace(go.Scatter(x=reg["prediction"], y=reg["y"], mode="markers",
                             marker=dict(size=8, color=c["pos"], opacity=0.75, line=dict(color=c["bg"], width=1)),
                             customdata=reg[["customer_id", "low", "high"] if has_range else ["customer_id"]], showlegend=False,
                             hovertemplate=tr("Customer", "Cliente") + " %{customdata[0]}<br>" + tr("predicted", "previsto")
                                           + " €%{x:,.0f}"
                                           + (" (€%{customdata[1]:,.0f} – €%{customdata[2]:,.0f})" if has_range else "")
                                           + "<br>" + tr("actual", "real") + " €%{y:,.0f}<extra></extra>"))
    style(fig, height=380, title=tr("Spend if they return: predicted vs actual (log scales)",
                                    "Gasto se voltarem: previsto vs real (escalas logarítmicas)"))
    ticks = dict(tickvals=[10, 100, 1000, 10000], ticktext=["€10", "€100", "€1k", "€10k"])
    fig.update_xaxes(type="log", **ticks, title=dict(text=tr("Predicted", "Previsto"), font=dict(size=11.5, color=c["muted"])))
    fig.update_yaxes(type="log", **ticks, title=dict(text=tr("Actual", "Real"), font=dict(size=11.5, color=c["muted"])))
    st.plotly_chart(fig, theme=None, config=CHART)
    st.caption(tr("Customers who actually returned. Points on the dotted line are perfect forecasts.",
                  "Clientes que de facto voltaram. Os pontos na linha tracejada são previsões perfeitas."))


def _errors_by_segment(cls: pd.DataFrame, reg: pd.DataFrame, cut: float) -> None:
    c = C()
    cls = cls.assign(segment=_segment(cls), predicted=(cls["probability"] >= cut).astype(int))
    reg = reg.assign(segment=_segment(reg), error=(reg["prediction"] - reg["y"]).abs())
    order = [tr("First purchase", "Primeira compra"), "< €1k", "€1k – 10k", "€10k – 50k", "> €50k"]
    rows = []
    for segment in order:
        part, spend = cls[cls["segment"] == segment], reg[reg["segment"] == segment]
        if part.empty:
            continue
        rows.append({
            "segment": segment, "n": len(part), "returned": part["y"].mean() * 100,
            "accuracy": (part["y"] == part["predicted"]).mean() * 100,
            "f1": f1_score(part["y"], part["predicted"], zero_division=0) if part["y"].nunique() > 1 else np.nan,
            "n_spend": len(spend), "mae": spend["error"].mean() if len(spend) else np.nan,
            "median_spend": spend["y"].median() if len(spend) else np.nan,
        })
    table = pd.DataFrame(rows)
    if table.empty:
        return
    left, right = st.columns([1, 1.2])
    with left:
        shown = table.dropna(subset=["mae"])
        fig = go.Figure(go.Bar(x=shown["mae"], y=shown["segment"], orientation="h",
                               marker=dict(color=c["pos"], cornerradius=4,
                                           opacity=xf.opacity(list(shown["segment"]), PAGE, "segment")),
                               text=[eur(v) for v in shown["mae"]], textposition="outside", cliponaxis=False,
                               textfont=dict(color=c["ink"]), customdata=shown[["n_spend", "median_spend"]],
                               hovertemplate="<b>%{y}</b><br>MAE €%{x:,.0f}<br>%{customdata[0]} " + tr("customers", "clientes")
                                             + "<br>" + tr("median spend", "gasto mediano") + " €%{customdata[1]:,.0f}<extra></extra>"))
        style(fig, height=320, title=tr("Spend error (MAE) by customer segment", "Erro do gasto (MAE) por segmento"))
        fig.update_yaxes(autorange="reversed")
        fig.update_xaxes(tickprefix="€", tickformat="~s", range=[0, table["mae"].max() * 1.2])
        xf.chart(fig, PAGE, "segment", [list(shown["segment"])])
    with right:
        st.dataframe(table, hide_index=True, column_config={
            "segment": tr("Segment", "Segmento"), "n": st.column_config.NumberColumn(tr("Purchases", "Compras")),
            "returned": st.column_config.NumberColumn(tr("Returned", "Voltaram"), format="%.0f%%"),
            "accuracy": st.column_config.NumberColumn(tr("Accuracy", "Exatidão"), format="%.0f%%"),
            "f1": st.column_config.NumberColumn("F1", format="%.2f"),
            "n_spend": st.column_config.NumberColumn(tr("Returners", "Que voltaram")),
            "mae": st.column_config.NumberColumn(tr("Spend MAE", "MAE do gasto"), format="€%.0f"),
            "median_spend": st.column_config.NumberColumn(tr("Median spend", "Gasto mediano"), format="€%.0f"),
        })
        st.caption(tr("Segment = first purchase, or the customer's lifetime value at the time of the purchase.",
                      "Segmento = primeira compra, ou o valor acumulado do cliente no momento da compra."))


def render() -> None:
    if not da.models_ready():
        st.error(tr("No trained models in `models/`. Run `python main.py train --task all --final` first.",
                    "Não há modelos treinados em `models/`. Corra primeiro `python main.py train --task all --final`."))
        return
    hold = da.holdout()
    every_cls, every_reg = hold["classification"], hold["regression"]
    cls = every_cls
    saved = da.threshold()

    st.markdown(tr(
        f"Everything on this page is measured on the **holdout**: the {len(cls)} most recent purchases "
        f"({date(cls['period_start'].iloc[0])} – {date(cls['period_end'].iloc[0])}), predicted by copies of the models "
        "trained only on earlier purchases, exactly as `main.py train` scores them. The outcomes are known, so we can see "
        "where the models are right and where they are not.",
        f"Tudo nesta página é medido no **holdout**: as {len(cls)} compras mais recentes "
        f"({date(cls['period_start'].iloc[0])} – {date(cls['period_end'].iloc[0])}), previstas por cópias dos modelos "
        "treinadas só com compras anteriores, tal como em `main.py train`. Os desfechos são conhecidos, por isso vemos "
        "onde os modelos acertam e onde falham."))

    section(tr("Will they return?", "Vão voltar?"))
    st.session_state.setdefault("quality_cut", float(saved))
    cut = st.slider(tr("Decision threshold", "Limiar de decisão"), 0.05, 0.95, step=0.01, format="%.2f", key="quality_cut",
                    help=tr("Move it, or click the threshold curve, to see the trade-off; the saved threshold is the one "
                            "the app uses.",
                            "Mova-o, ou clique na curva do limiar, para ver o compromisso; o limiar guardado é o que a "
                            "aplicação usa."))
    xf.chips(PAGE, {"segment": tr("Segment", "Segmento"), "calibration": tr("Predicted probability", "Probabilidade prevista"),
                    "cell": tr("Confusion matrix", "Matriz de confusão")},
             {"calibration": lambda i: f"{EDGES[i]:.0%}–{EDGES[i + 1]:.0%}", "cell": lambda k: tr(*CELLS[k])})
    cls, reg = _filtered(every_cls, every_reg, cut)
    if cls.empty:
        st.warning(tr("No holdout purchases match these filters.", "Nenhuma compra do holdout corresponde a estes filtros."))
        return
    y, p = cls["y"], cls["probability"]
    both = y.nunique() > 1
    _tiles([
        ("F1", f"{f1_score(y, p >= cut, zero_division=0):.2f}",
         tr("Balance of precision and recall", "Equilíbrio entre precisão e sensibilidade")),
        (tr("Precision", "Precisão"), f"{precision_score(y, p >= cut, zero_division=0):.0%}",
         tr("Of the purchases predicted to return, share that did", "Das compras previstas voltar, parte que voltou")),
        (tr("Recall", "Sensibilidade"), f"{recall_score(y, p >= cut, zero_division=0):.0%}",
         tr("Of the customers who returned, share the model found", "Dos clientes que voltaram, parte que o modelo encontrou")),
        ("ROC-AUC", f"{roc_auc_score(y, p):.2f}" if both else "—",
         tr("Ranking quality, independent of the threshold (needs both outcomes in the selection)",
            "Qualidade da ordenação, independente do limiar (precisa dos dois desfechos na seleção)")),
        (tr("Flagged as returning", "Assinaladas como regresso"), f"{(p >= cut).mean():.0%}", None),
        (tr("Actually returned", "Voltaram de facto"), f"{y.mean():.0%}", None),
    ])
    left, right = st.columns(2)
    with left:
        _threshold_curve(cls, cut, saved)
    with right:
        _confusion(_filtered(every_cls, every_reg, cut, exclude="cell")[0], cut)
    _calibration(_filtered(every_cls, every_reg, cut, exclude="calibration")[0])

    section(tr("How much will they spend?", "Quanto vão gastar?"))
    tiles = [
        (tr("Spend MAE", "MAE do gasto"), eur(mean_absolute_error(reg["y"], reg["prediction"])) if len(reg) else "—",
         tr("Average absolute error, customers who returned", "Erro absoluto médio, clientes que voltaram")),
        (tr("Spend R²", "R² do gasto"), f"{r2_score(reg['y'], reg['prediction']):.2f}" if len(reg) > 1 else "—", None),
    ]
    if "low" in reg and len(reg):   # only a forest regressor gives a range
        inside = ((reg["y"] >= reg["low"]) & (reg["y"] <= reg["high"])).mean()
        tiles.append((tr("Inside the predicted range", "Dentro do intervalo previsto"), f"{inside:.0%}",
                      tr("Share of returners whose actual spend fell inside the 10th–90th percentile range of the forest's "
                         "trees (shown on the Predict page). An honest 80% range would hold about 80%.",
                         "Parte dos clientes cujo gasto real ficou dentro do intervalo entre os percentis 10 e 90 das árvores "
                         "da floresta (mostrado na página Previsão). Um intervalo honesto de 80% conteria cerca de 80%.")))
    _tiles(tiles)
    _spend_scatter(reg)

    section(tr("Errors by customer segment", "Erros por segmento de cliente"))
    _errors_by_segment(*_filtered(every_cls, every_reg, cut, exclude="segment"), cut)
