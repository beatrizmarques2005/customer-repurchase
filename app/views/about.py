"""About page: what the project is, how the models were built and how well they do (numbers read from results/)."""
import plotly.graph_objects as go
import streamlit as st

import data_access as da
from i18n import tr
from theme import C, section, style

MODEL_NAMES = {"random_forest": ("random forest", "random forest"), "xgboost": ("XGBoost", "XGBoost"),
               "gradient_boosting": ("gradient boosting", "gradient boosting")}


def _card(title: str, body: str) -> str:
    return f'<div class="ets-card"><h4>{title}</h4>{body}</div>'


def _metric(report: dict, task: str, name: str, key: str = "holdout"):
    for row in report.get(task, {}).get("cv", []):
        if row["metric"] == name:
            return row[key]
    return None


def _model(name: str) -> str:
    return tr(*MODEL_NAMES.get(name, (name.replace("_", " "),) * 2))


def _importance_chart(task: str, title: str) -> None:
    values = da.importance(task)
    if values is None:
        st.caption(tr("Run `python main.py explain` to compute the SHAP importances.",
                      "Corra `python main.py explain` para calcular as importâncias SHAP."))
        return
    top = values.head(10).iloc[::-1]
    fig = go.Figure(go.Bar(x=top.values, y=[da.friendly(n) for n in top.index], orientation="h",
                           marker=dict(color=C()["pos"], cornerradius=4),
                           hovertemplate="<b>%{y}</b><br>mean |SHAP| %{x:.4g}<extra></extra>"))
    style(fig, height=360, title=title)
    st.plotly_chart(fig, theme=None, config={"displayModeBar": False})


def render() -> None:
    report = da.report()
    cfg = da.config()
    train = da.train()

    section(tr("The company", "A empresa"))
    st.markdown(tr(
        """
        **Everything & Then Some, Ltd.** is a diversified wholesale company supplying businesses and specialist
        retailers with tools and hardware, lighting, automotive care, household goods and other specialist lines.
        Its customers buy in very different rhythms, so it is hard to know who will come back.

        This tool answers two questions **at the moment of each purchase**: *will this customer buy again within the
        next 90 days?* and *how much will they spend in that period?* Together they tell the commercial team who to
        **win back** with an incentive and who to **prioritise** for retention and dedicated account management.
        """,
        """
        A **Everything & Then Some, Ltd.** é uma empresa grossista diversificada que fornece empresas e retalhistas
        especializados com ferramentas e ferragens, iluminação, cuidados automóveis, artigos para a casa e outras linhas
        especializadas. Os seus clientes compram a ritmos muito diferentes, por isso é difícil saber quem vai voltar.

        Esta ferramenta responde a duas perguntas **no momento de cada compra**: *este cliente vai voltar a comprar nos
        próximos 90 dias?* e *quanto vai gastar nesse período?* Juntas, dizem à equipa comercial quem **recuperar** com um
        incentivo e quem **priorizar** para retenção e gestão de conta dedicada.
        """))

    cards = [
        (tr("Predict", "Previsão"), tr(
            "Enter a purchase and get both answers, the reasons behind them, a spend range, a what-if simulator and a "
            "one-page PDF for the account manager.",
            "Introduza uma compra e obtenha as duas respostas, as razões, um intervalo de gasto, um simulador de cenários "
            "e um PDF de uma página para o gestor de conta.")),
        ("Dashboard", tr(
            "Sales history with filters, the open purchases turned into an action list, and a campaign planner that "
            "weighs contact cost against recovered margin.",
            "Histórico de vendas com filtros, as compras em aberto transformadas numa lista de ações e um planeador de "
            "campanhas que compara o custo de contacto com a margem recuperada.")),
        (tr("Customer", "Cliente"), tr(
            "One customer's story: purchases over time, buying rhythm, and how the model's past forecasts compared with "
            "what really happened.",
            "A história de um cliente: compras ao longo do tempo, ritmo de compra e como as previsões passadas do modelo "
            "se compararam com o que aconteceu.")),
        (tr("Batch scoring", "Avaliação em lote"), tr(
            "Upload a CSV of purchases and download the scored list with the recommended action for each.",
            "Carregue um CSV de compras e descarregue a lista avaliada com a ação recomendada para cada uma.")),
        (tr("Model quality", "Qualidade do modelo"), tr(
            "How the models do on purchases they never saw: threshold trade-off, confusion matrix, calibration, spend "
            "errors and where the model is weaker.",
            "Como os modelos se saem em compras que nunca viram: compromisso do limiar, matriz de confusão, calibração, "
            "erros de gasto e onde o modelo é mais fraco.")),
        (tr("About", "Sobre"), tr(
            "The data, the approach, the validation results, what drives the predictions and the model card. Every "
            "number is read from the files the pipeline writes.",
            "Os dados, a abordagem, os resultados da validação, o que determina as previsões e a ficha do modelo. Todos "
            "os números são lidos dos ficheiros que o pipeline escreve.")),
    ]
    for start in range(0, len(cards), 3):
        for column, (number, (title, body)) in zip(st.columns(3), enumerate(cards[start:start + 3], start + 1)):
            column.markdown(_card(f"{number} · {title}", f"<p>{body}</p>"), unsafe_allow_html=True)

    section(tr("The data", "Os dados"))
    d1, d2, d3, d4 = st.columns(4)
    d1.metric(tr("Purchase occasions (train)", "Ocasiões de compra (treino)"), f"{len(train):,}".replace(",", " "), border=True)
    d2.metric(tr("Customers", "Clientes"), f"{train['customer_id'].nunique()}", border=True)
    d3.metric(tr("Period", "Período"), f"{train['purchase_date'].min():%Y} – {train['purchase_date'].max():%Y}", border=True)
    d4.metric(tr("Came back within 90 days", "Voltaram em 90 dias"), f"{train['repeat_purchase_90d'].mean():.0%}", border=True)
    st.markdown(tr(
        """
        Each row is one purchase occasion: its amounts (gross, discounts, tax, shipping, cost), the order details
        (payment, salesperson, zone, transport, warehouse, document series) and the customer's history at that moment
        (recency, tenure, number and value of earlier purchases, purchase counts and spend over the previous 30, 90, 180
        and 365 days). `clientes.csv` adds the commercial region, the island and the year the customer joined. Names and
        dates are anonymised; the order of time and the intervals are preserved.
        """,
        """
        Cada linha é uma ocasião de compra: os seus valores (bruto, descontos, impostos, portes, custo), os detalhes da
        encomenda (pagamento, vendedor, zona, transporte, armazém, série do documento) e o histórico do cliente nesse
        momento (recência, antiguidade, número e valor das compras anteriores, número de compras e gasto nos 30, 90, 180
        e 365 dias anteriores). O `clientes.csv` acrescenta a região comercial, a ilha e o ano em que o cliente entrou. Os
        nomes e as datas estão anonimizados; a ordem temporal e os intervalos são preservados.
        """))

    section(tr("How it works", "Como funciona"))
    combine = cfg["regression"].get("combine", "hurdle")
    threshold = f"{da.threshold():.0%}"
    classifier, regressor = _model(cfg["classification"]["model"]), _model(cfg["regression"]["model"])
    combination = (tr("probability × spend if they return", "probabilidade × gasto se voltar") if combine == "expected_value"
                   else tr("the spend if they return", "o gasto se voltar"))
    cv = cfg["cv"]
    a1, a2 = st.columns(2)
    a1.markdown(_card(
        tr("Two models, one coherent answer", "Dois modelos, uma resposta coerente"),
        tr(f"""<ul>
        <li><b>Classifier</b> ({classifier}): probability that the customer buys again within 90 days. A purchase counts
        as <i>returning</i> when the probability reaches the threshold <b>{threshold}</b>, chosen to maximise F1 on
        validation.</li>
        <li><b>Regressor</b> ({regressor}): trained only on purchases whose customer came back, it predicts the 90-day
        spend <i>if</i> they return.</li>
        <li><b>Combination</b>: the forecast is {combination}, and it is €0 whenever the classifier says the customer will
        not return, so the two answers never contradict.</li></ul>""",
           f"""<ul>
        <li><b>Classificador</b> ({classifier}): probabilidade de o cliente voltar a comprar em 90 dias. Uma compra conta
        como <i>regresso</i> quando a probabilidade atinge o limiar <b>{threshold}</b>, escolhido para maximizar o F1 na
        validação.</li>
        <li><b>Regressor</b> ({regressor}): treinado apenas com compras cujo cliente voltou, prevê o gasto a 90 dias
        <i>se</i> o cliente voltar.</li>
        <li><b>Combinação</b>: a previsão é {combination}, e é €0 sempre que o classificador diz que o cliente não volta,
        para que as duas respostas nunca se contradigam.</li></ul>""")), unsafe_allow_html=True)
    a2.markdown(_card(
        tr("Built to hold up on future purchases", "Feito para aguentar compras futuras"),
        tr(f"""<ul>
        <li><b>Cleaning</b>: empty rows dropped, out-of-range values set to missing, missing values handled by their
        cause (a first purchase has no history by definition, so it gets explicit flags rather than a guess).</li>
        <li><b>Features</b>: purchase pace and regularity, spend trends, discount and margin of the order, customer
        tenure, all computable at the moment of the purchase.</li>
        <li><b>Validation</b>: {cv['n_splits']} time-ordered folds with a {cv['gap_days']}-day gap, so the model is always
        tested on purchases after the ones it learnt from; the last {cv['holdout_fraction']:.0%} of the purchases are kept
        aside and scored once.</li>
        <li><b>Selection</b>: several algorithms compared, features kept only if they beat random-noise probes, then
        hyper-parameters tuned with Optuna.</li></ul>""",
           f"""<ul>
        <li><b>Limpeza</b>: linhas vazias removidas, valores fora do intervalo passados a omissos, omissos tratados
        segundo a sua causa (uma primeira compra não tem histórico por definição, por isso recebe indicadores explícitos
        em vez de uma estimativa).</li>
        <li><b>Variáveis</b>: ritmo e regularidade das compras, tendências de gasto, desconto e margem da encomenda,
        antiguidade do cliente, tudo calculável no momento da compra.</li>
        <li><b>Validação</b>: {cv['n_splits']} partições temporais com um intervalo de {cv['gap_days']} dias, para que o
        modelo seja sempre testado em compras posteriores às que aprendeu; os últimos {cv['holdout_fraction']:.0%} das
        compras ficam de parte e são avaliados uma única vez.</li>
        <li><b>Seleção</b>: vários algoritmos comparados, variáveis mantidas só se superarem colunas de ruído aleatório,
        e hiperparâmetros otimizados com Optuna.</li></ul>""")), unsafe_allow_html=True)

    section(tr("How well it does", "Desempenho"))
    if report:
        st.caption(tr("Scores on the holdout: the most recent purchases, never used for training or for any choice.",
                      "Resultados no holdout: as compras mais recentes, nunca usadas para treinar nem para qualquer escolha."))
        m = st.columns(6)
        f1_cut = report.get("classification", {}).get("holdout_f1_at_threshold")
        m[0].metric(tr("F1 (at threshold)", "F1 (no limiar)"), f"{f1_cut:.2f}" if f1_cut else "—", border=True,
                    help=tr("Balance between finding the customers who return and not raising false alarms.",
                            "Equilíbrio entre encontrar os clientes que voltam e não dar falsos alarmes."))
        auc = _metric(report, "classification", "roc_auc")
        m[1].metric("ROC-AUC", f"{auc:.2f}" if auc else "—", border=True,
                    help=tr("Probability that a returning customer is ranked above a non-returning one.",
                            "Probabilidade de um cliente que volta ficar ordenado acima de um que não volta."))
        acc = _metric(report, "classification", "accuracy")
        m[2].metric(tr("Accuracy", "Exatidão"), f"{acc:.0%}" if acc else "—", border=True,
                    help=tr("At the default 50% cut.", "Com o corte por defeito de 50%."))
        mae = _metric(report, "regression", "mean_absolute_error")
        m[3].metric(tr("Spend MAE", "MAE do gasto"), f"€{mae:,.0f}" if mae else "—", border=True,
                    help=tr("Average absolute error of the 90-day spend, on customers who actually returned.",
                            "Erro absoluto médio do gasto a 90 dias, nos clientes que de facto voltaram."))
        rmse = _metric(report, "regression", "root_mean_squared_error")
        m[4].metric(tr("Spend RMSE", "RMSE do gasto"), f"€{rmse:,.0f}" if rmse else "—", border=True,
                    help=tr("Penalises large errors more.", "Penaliza mais os erros grandes."))
        r2 = _metric(report, "regression", "r2")
        m[5].metric(tr("Spend R²", "R² do gasto"), f"{r2:.2f}" if r2 else "—", border=True,
                    help=tr("Share of the spend variation explained.", "Parte da variação do gasto explicada."))
        median = f"€{train.loc[train['repeat_purchase_90d'] == 1, 'spend_next_90d'].median():,.0f}"
        error = f"€{mae:,.0f}" if mae else "—"
        st.markdown(tr(
            f"Read the spend forecast as an **order of magnitude**: half of the returning customers spend less than {median} "
            f"in 90 days but a few spend over €20 000, so a typical error around {error} is large for a single customer and "
            "small for a portfolio. Use it to **rank** customers and size the opportunity, not as an invoice.",
            f"Leia a previsão de gasto como uma **ordem de grandeza**: metade dos clientes que voltam gasta menos de {median} "
            f"em 90 dias, mas alguns gastam mais de €20 000, por isso um erro típico de cerca de {error} é grande para um "
            "cliente e pequeno para uma carteira. Use-a para **ordenar** clientes e dimensionar a oportunidade, não como fatura."))
    else:
        st.caption(tr("Run `python main.py train --task all --final` to produce `results/run_report.json`.",
                      "Corra `python main.py train --task all --final` para gerar `results/run_report.json`."))

    section(tr("What drives the predictions", "O que determina as previsões"))
    i1, i2 = st.columns(2)
    with i1:
        _importance_chart("classification", tr("Will they return? · top 10 features (mean |SHAP|)",
                                               "Vão voltar? · 10 variáveis principais (|SHAP| médio)"))
    with i2:
        _importance_chart("regression", tr("How much will they spend? · top 10 features (mean |SHAP|)",
                                           "Quanto vão gastar? · 10 variáveis principais (|SHAP| médio)"))
    st.markdown(tr(
        """
        **Habit beats the single purchase.** Whether a customer returns depends mostly on how often they have bought
        recently (purchases in the last 365 and 180 days, purchases per year as a customer) and on their usual gap
        between purchases. How much they will spend follows how much they have spent recently. The current order
        matters less: its discount and cost ratio adjust the forecast at the margin. On the **Predict** page the same
        method (SHAP) explains every single forecast.
        """,
        """
        **O hábito pesa mais do que a compra isolada.** Se um cliente volta depende sobretudo de quantas vezes comprou
        recentemente (compras nos últimos 365 e 180 dias, compras por ano como cliente) e do seu intervalo habitual entre
        compras. Quanto vai gastar acompanha quanto gastou recentemente. A encomenda atual pesa menos: o desconto e o
        rácio de custo ajustam a previsão na margem. Na página **Previsão** o mesmo método (SHAP) explica cada previsão.
        """))
    images = sorted((da.ROOT / "results" / "explain").glob("shap_*_global.png"))
    if images:
        with st.expander(tr("Full SHAP beeswarm plots", "Gráficos SHAP beeswarm completos")):
            for column, image in zip(st.columns(len(images)), images):
                column.image(str(image), width="stretch")

    section(tr("Limits", "Limitações"))
    st.markdown(tr(
        """
        - The model learns from the past: a change in prices, catalogue or sales team can shift behaviour, so it should
          be retrained regularly (`python main.py train --task all --final`).
        - For a brand-new customer there is no history, so the forecast relies on the order and the customer file only
          and is less certain.
        - The probability ranks customers well; the €0 / spend split follows a single threshold, which the commercial
          team can move in `config.yaml` to favour more contacts or fewer.
        """,
        """
        - O modelo aprende com o passado: uma mudança de preços, catálogo ou equipa comercial pode alterar o comportamento,
          por isso deve ser treinado de novo regularmente (`python main.py train --task all --final`).
        - Um cliente totalmente novo não tem histórico, por isso a previsão assenta apenas na encomenda e no ficheiro de
          clientes, e é menos segura.
        - A probabilidade ordena bem os clientes; a divisão entre €0 e gasto segue um único limiar, que a equipa comercial
          pode mudar no `config.yaml` para favorecer mais ou menos contactos.
        """))

    _model_card(report, cfg, train)

    section(tr("Developers", "Desenvolvedores"))
    details = [
        (tr("University", "Universidade"), "NOVA Information Management School (NOVA IMS)"),
        (tr("Master", "Mestrado"), tr("Data Science and Advanced Analytics, specialising in AI and Computational Systems",
                                      "Ciência de Dados e Métodos Analíticos Avançados, especialização em Inteligência "
                                      "Artificial e Sistemas Computacionais")),
        (tr("Course", "Unidade curricular"), "Exploratory Topics in AI 2026/27"),
        (tr("Group", "Grupo"), "10"),
    ]
    developers = [("Beatriz Marques", "20231605"), ("Joana Geraldes", "20231700"),
                  ("Laura Bernhard", "20231606"), ("Diogo Gaspar", "20260662")]
    st.markdown("  \n".join(f"**{label}:** {value}" for label, value in details))
    st.markdown("\n".join(f"- {name} · {number}" for name, number in developers))


def _model_card(report: dict, cfg: dict, train) -> None:
    """Short, factual sheet of the deployed models (date, algorithms, data, threshold, holdout scores)."""
    section(tr("Model card", "Ficha do modelo"))
    if not da.models_ready():
        st.caption(tr("No trained models in `models/`.", "Não há modelos treinados em `models/`."))
        return
    info = da.model_card()
    f1 = report.get("classification", {}).get("holdout_f1_at_threshold") or _metric(report, "classification", "f1")
    auc = _metric(report, "classification", "roc_auc")
    mae = _metric(report, "regression", "mean_absolute_error")
    period = f"{train['purchase_date'].min():%d/%m/%Y} – {train['purchase_date'].max():%d/%m/%Y}"
    rows = [
        (tr("Trained on", "Treinado em"), f"{info['trained']:%d/%m/%Y %H:%M}"),
        (tr("Will they return?", "Vão voltar?"), tr(f"{_model(cfg['classification']['model'])} classifier",
                                                    f"classificador {_model(cfg['classification']['model'])}")),
        (tr("How much will they spend?", "Quanto vão gastar?"), tr(f"{_model(cfg['regression']['model'])} regressor",
                                                                   f"regressor {_model(cfg['regression']['model'])}")),
        (tr("Training data", "Dados de treino"), tr(f"{len(train):,} purchases · {period}".replace(",", " "),
                                                    f"{len(train):,} compras · {period}".replace(",", " "))),
        (tr("Decision threshold", "Limiar de decisão"), f"{da.threshold():.2f}"),
        (tr("Holdout scores", "Resultados no holdout"),
         " · ".join(part for part in [tr(f"F1 {f1:.3f} (at the threshold)", f"F1 {f1:.3f} (no limiar)") if f1 else "", f"ROC-AUC {auc:.3f}" if auc else "",
                                      f"MAE €{mae:,.0f}" if mae else ""] if part)),
        (tr("Intended use", "Uso previsto"), tr("Ranking and prioritising customers after a purchase; not credit or pricing decisions.",
                                                "Ordenar e priorizar clientes após uma compra; não para decisões de crédito ou preço.")),
    ]
    st.markdown("  \n".join(f"**{label}:** {value}" for label, value in rows))
    if info["newer"]:
        st.warning(tr(f"Changed since the models were trained: {', '.join(info['newer'])}. Retrain with "
                      "`python main.py train --task all --final`.",
                      f"Alterado desde o treino dos modelos: {', '.join(info['newer'])}. Treine de novo com "
                      "`python main.py train --task all --final`."), icon=":material/update:")
