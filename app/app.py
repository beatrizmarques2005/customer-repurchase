"""Everything & Then Some · Repurchase Intelligence.

Run from the repository root:  streamlit run app/app.py
"""
from pathlib import Path

import streamlit as st

HERE = Path(__file__).resolve().parent

st.set_page_config(page_title="Everything & Then Some · Repurchase Intelligence",
                   page_icon=str(HERE / "assets" / "favicon.png"), layout="wide", initial_sidebar_state="auto")

from i18n import LANGUAGES, tr  # noqa: E402
from theme import apply_page_style, brand, footer, header, sync_streamlit_theme  # noqa: E402
from views import about, batch, customer, dashboard, model_history, predict, quality  # noqa: E402

st.session_state.setdefault("lang", "EN")
st.session_state.setdefault("dark", False)
predict.keep_form_state()   # the form keeps its values while the user visits the other pages
sync_streamlit_theme()

pages = [
    st.Page(predict.render, title=tr("Predict", "Previsão"), icon=":material/insights:", url_path="predict", default=True),
    st.Page(dashboard.render, title="Dashboard", icon=":material/dashboard:", url_path="dashboard"),
    st.Page(customer.render, title=tr("Customer", "Cliente"), icon=":material/person:", url_path="customer"),
    st.Page(batch.render, title=tr("Batch scoring", "Avaliação em lote"), icon=":material/upload_file:", url_path="batch"),
    st.Page(quality.render, title=tr("Model quality", "Qualidade do modelo"), icon=":material/verified:", url_path="quality"),
    st.Page(model_history.render, title=tr("Model history", "Histórico de modelos"), icon=":material/history:", url_path="model-history"),
    st.Page(about.render, title=tr("About", "Sobre"), icon=":material/info:", url_path="about"),
]
current = st.navigation(pages, position="hidden")

apply_page_style()
brand()
with st.sidebar:
    for page in pages:
        st.page_link(page)
    st.divider()
    st.segmented_control(tr("Language", "Idioma"), list(LANGUAGES), format_func=LANGUAGES.get, key="lang",
                         required=True)
    st.toggle(tr("Dark mode", "Modo escuro"), key="dark")

header()
current.run()
footer()
