"""English / Portuguese text. Every visible string goes through ``tr(english, portuguese)``."""
import streamlit as st

LANGUAGES = {"EN": "English", "PT": "Português"}


def lang() -> str:
    return st.session_state.get("lang") or "EN"


def tr(english: str, portuguese: str) -> str:
    """Return the text in the language chosen in the sidebar."""
    return portuguese if lang() == "PT" else english


def date(value) -> str:
    """Short date: '03 Feb 2025' in English, '03/02/2025' in Portuguese."""
    import pandas as pd

    value = pd.Timestamp(value)
    return value.strftime("%d/%m/%Y") if lang() == "PT" else value.strftime("%d %b %Y")
