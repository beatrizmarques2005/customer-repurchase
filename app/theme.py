"""Everything & Then Some visual identity in light and dark mode: colours, Streamlit theme, CSS and chart look."""
import base64
from pathlib import Path

import plotly.graph_objects as go
import streamlit as st
from streamlit import config as st_config

from i18n import tr

ORANGE = "#FF7A21"  # brand orange (logo, band, buttons)
ASSETS = Path(__file__).resolve().parent / "assets"
HEADING_CSS = "'Montserrat', 'Segoe UI', Arial, sans-serif"   # headings; body text keeps Streamlit's own font
BODY_FONT = '"Source Sans", "Source Sans Pro", "Segoe UI", sans-serif'

# Chart pairs validated for colour-vision deficiency against each surface (dataviz validator).
PALETTES = {
    "light": {
        "bg": "#FFFFFF", "card": "#FFFFFF", "soft": "#FBF4EE", "ink": "#1F1F1F", "muted": "#6B6B6B", "grid": "#EEE8E2",
        "pos": "#E8620C", "neg": "#2A6FA8", "pos_2": "#F28D45", "neg_2": "#9DB9D3",
        "pos_soft": "#FDE3D0", "pos_text": "#8A3A04", "neg_soft": "#DCE9F5", "neg_text": "#1D4E77",
        "seq": ["#FDE3D0", "#F9B98A", "#F28D45", "#E8620C", "#A84305"],
    },
    "dark": {
        "bg": "#151311", "card": "#1E1A17", "soft": "#2A211B", "ink": "#F3EEEA", "muted": "#A79E97", "grid": "#352E29",
        "pos": "#E8620C", "neg": "#4A90C8", "pos_2": "#B24E0E", "neg_2": "#2C5A80",
        "pos_soft": "#4A2A17", "pos_text": "#FFC59A", "neg_soft": "#1C3448", "neg_text": "#A9CDEB",
        "seq": ["#6B3A1A", "#8F4514", "#B8540F", "#E8620C", "#FFA05C"],
    },
}

STREAMLIT_THEME = {
    "light": {"base": "light", "primaryColor": ORANGE, "backgroundColor": "#FFFFFF",
              "secondaryBackgroundColor": "#FBF4EE", "textColor": "#1F1F1F"},
    "dark": {"base": "dark", "primaryColor": ORANGE, "backgroundColor": "#151311",
             "secondaryBackgroundColor": "#241F1B", "textColor": "#F3EEEA"},
}


def mode() -> str:
    return "dark" if st.session_state.get("dark") else "light"


def C() -> dict:
    """Colours of the current mode."""
    return PALETTES[mode()]


def sync_streamlit_theme() -> None:
    """Apply the chosen mode to Streamlit's own theme (widgets, tables), then rerun once so it takes effect.

    Streamlit sends its theme at the start of every run, so changing the options and rerunning re-themes the
    page. The options are process-wide: fine for this local tool, where one user drives the app.
    """
    wanted = STREAMLIT_THEME[mode()]
    if st_config.get_option("theme.base") != wanted["base"]:
        for key, value in wanted.items():
            st_config.set_option(f"theme.{key}", value, where_defined="app: dark mode toggle")
        st.rerun()


def apply_page_style() -> None:
    c = C()
    st.markdown(
        f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Montserrat:wght@600;700;800&display=swap');
.block-container {{ padding-top: 4.2rem; max-width: 1320px; }}
.ets-q, .ets-section, .ets-hero, .ets-card h4, .ets-action b, [data-testid="stMetricValue"] {{
    font-family: {HEADING_CSS}; }}
.ets-head {{ display: flex; align-items: center; gap: 1.6rem; margin-bottom: .6rem; }}
.ets-head img {{ height: 64px; }}
.ets-kicker {{ text-transform: uppercase; letter-spacing: .18em; font-size: .78rem; font-weight: 700; color: {c['muted']}; }}
.ets-q {{ font-size: 1.5rem; font-weight: 800; color: {c['ink']}; line-height: 1.2; }}
.ets-band {{ background: {ORANGE}; color: white; font-weight: 600; padding: .45rem 1rem; border-radius: 4px;
            margin-bottom: 1rem; font-size: .92rem; letter-spacing: .02em; }}
.ets-card {{ background: {c['card']}; border: 1px solid {c['grid']}; border-radius: 10px; padding: 1rem 1.2rem; height: 100%; }}
.ets-card h4 {{ margin: 0 0 .35rem 0; font-size: 1rem; color: {c['ink']}; }}
.ets-card p, .ets-card li {{ color: {c['ink']}; opacity: .88; font-size: .93rem; }}
.ets-label {{ font-size: .78rem; text-transform: uppercase; letter-spacing: .12em; color: {c['muted']}; font-weight: 600; }}
.ets-hero {{ font-size: 2.4rem; font-weight: 800; color: {c['ink']}; line-height: 1.1; }}
.ets-hero.off {{ color: {c['muted']}; }}
.ets-sub {{ color: {c['muted']}; font-size: .88rem; }}
.ets-strong {{ color: {c['ink']}; font-weight: 700; }}
.ets-pill {{ display: inline-block; padding: .2rem .7rem; border-radius: 999px; font-weight: 600; font-size: .85rem; }}
.ets-pill.yes {{ background: {c['pos_soft']}; color: {c['pos_text']}; }}
.ets-pill.no {{ background: {c['neg_soft']}; color: {c['neg_text']}; }}
.ets-meter {{ position: relative; height: 10px; background: {c['grid']}; border-radius: 5px; margin: .6rem 0 .3rem 0; }}
.ets-meter > .fill {{ position: absolute; left: 0; top: 0; bottom: 0; border-radius: 5px; }}
.ets-meter > .tick {{ position: absolute; top: -5px; bottom: -5px; width: 2px; background: {c['ink']}; }}
.ets-action {{ border-left: 5px solid {ORANGE}; background: {c['soft']}; padding: .8rem 1rem; border-radius: 4px; color: {c['ink']}; }}
.ets-action b {{ color: {c['ink']}; }}
.ets-section {{ color: {c['ink']}; font-weight: 800; font-size: 1.3rem; margin: .8rem 0 .3rem 0; }}
.ets-rule {{ height: 3px; width: 64px; background: {ORANGE}; border-radius: 2px; margin: 0 0 .8rem 0; }}
.ets-footer {{ color: {c['muted']}; font-size: .8rem; text-align: center; padding: 1.5rem 0 .5rem 0;
              border-top: 1px solid {c['grid']}; margin-top: 2rem; }}
.ets-disclaimer {{ max-width: 760px; margin: .6rem auto 0 auto; font-size: .76rem; line-height: 1.45; }}
[data-testid="stMetricValue"] {{ font-size: 1.8rem; }}
@media (max-width: 640px) {{
    .block-container {{ padding-top: 3.6rem; padding-left: 1rem; padding-right: 1rem; }}
    .ets-head {{ flex-direction: column; align-items: flex-start; gap: .7rem; }}
    .ets-head img {{ height: 46px; }}
    .ets-kicker {{ font-size: .68rem; letter-spacing: .12em; }}
    .ets-q {{ font-size: 1.25rem; }}
    .ets-band {{ font-size: .82rem; padding: .5rem .8rem; line-height: 1.35; }}
    .ets-hero {{ font-size: 2rem; }}
    .ets-section {{ font-size: 1.15rem; }}
}}
section[data-testid="stSidebar"] a[data-testid="stPageLink-NavLink"] {{ padding: .45rem .6rem; border-radius: 6px; }}
section[data-testid="stSidebar"] a[data-testid="stPageLink-NavLink"] span {{ font-weight: 600; font-size: 1rem; }}
section[data-testid="stSidebar"] a[data-testid="stPageLink-NavLink"][aria-current="page"] {{ background: {c['pos_soft']}; }}
section[data-testid="stSidebar"] a[data-testid="stPageLink-NavLink"][aria-current="page"] span {{ color: {c['pos_text']}; }}
</style>
""",
        unsafe_allow_html=True,
    )


def logo_file() -> Path:
    return ASSETS / f"logo_{mode()}.png"


@st.cache_data
def _base64(file: Path) -> str:
    return base64.b64encode(file.read_bytes()).decode()


def brand() -> None:
    """Company logo in Streamlit's logo slot: the full logo on the open sidebar, the '&' mark when it is closed."""
    st.logo(str(logo_file()), size="large", icon_image=str(ASSETS / "favicon.png"))


def header() -> None:
    st.markdown(
        f"""
        <div class="ets-head"><img src="data:image/png;base64,{_base64(logo_file())}" alt="Everything &amp; Then Some">
        <div><div class="ets-kicker">{tr("Repurchase Intelligence · Commercial Team", "Inteligência de Recompra · Equipa Comercial")}</div>
        <div class="ets-q">{tr("Will they return, and how much will they spend?", "Vão voltar, e quanto vão gastar?")}</div></div></div>
        <div class="ets-band">{tr("Score any purchase in seconds · explore the customer base · act on who to win back and who to prioritise",
                                  "Avalie qualquer compra em segundos · explore a carteira de clientes · decida quem recuperar e quem priorizar")}</div>
        """,
        unsafe_allow_html=True,
    )


def section(title: str) -> None:
    """Brush-lettered section title with the short orange rule used in the brief."""
    st.markdown(f'<div class="ets-section">{title}</div><div class="ets-rule"></div>', unsafe_allow_html=True)


def footer() -> None:
    st.markdown(
        '<div class="ets-footer">Everything &amp; Then Some, Ltd. · '
        f'{tr("Repurchase Intelligence", "Inteligência de Recompra")} · '
        f'{tr("Group 10", "Grupo 10")} · Exploratory Topics in AI 2026/27 · NOVA IMS'
        '<div class="ets-disclaimer">⚠️ '
        + tr("<b>AI disclaimer:</b> this app was developed with the help of generative AI tools. Its predictions, "
             "explanations and recommended actions come from machine-learning models trained on historical data: "
             "they are estimates that can be wrong and should support, not replace, the commercial team's judgment.",
             "<b>Aviso sobre IA:</b> esta app foi desenvolvida com a ajuda de ferramentas de IA generativa. As previsões, "
             "explicações e ações recomendadas vêm de modelos de machine learning treinados com dados históricos: são "
             "estimativas que podem estar erradas e devem apoiar, não substituir, a decisão da equipa comercial.")
        + '</div></div>',
        unsafe_allow_html=True,
    )


def style(fig: go.Figure, height: int = 330, title: str | None = None) -> go.Figure:
    """Shared chart look for the current mode: recessive grid, brand typography, readable hover labels."""
    c = C()
    fig.update_layout(
        template="plotly_dark" if mode() == "dark" else "plotly_white",
        height=height,
        title=dict(text=title, font=dict(size=15, color=c["ink"], family="Montserrat, Segoe UI, Arial, sans-serif"), x=0, xanchor="left") if title else None,
        font=dict(family=BODY_FONT, size=13, color=c["ink"]),
        margin=dict(l=10, r=10, t=45 if title else 15, b=10),
        paper_bgcolor=c["bg"],
        plot_bgcolor=c["bg"],
        hoverlabel=dict(bgcolor=c["card"], bordercolor=c["grid"], font=dict(color=c["ink"], size=12.5)),
        legend=dict(orientation="h", yanchor="bottom", y=1.0, xanchor="right", x=1, title=None, font=dict(color=c["ink"])),
        bargap=0.25,
    )
    fig.update_xaxes(gridcolor=c["grid"], zeroline=False, linecolor=c["grid"], tickfont=dict(color=c["muted"]))
    fig.update_yaxes(gridcolor=c["grid"], zeroline=False, linecolor=c["grid"], tickfont=dict(color=c["muted"]))
    return fig
