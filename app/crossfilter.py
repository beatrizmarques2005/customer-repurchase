"""Power BI-style cross-filtering: click a bar or point to filter every other chart on the page.

Each page keeps its filters in ``st.session_state["xf_<page>"]`` as ``{dimension: [values]}``. Streamlit resets a
chart's own selection whenever its figure changes, so the filters live here, not in the chart widgets:

* clicking a bar or point selects its value; clicking the only selected value again clears that filter;
* the chart that set a filter still shows every value and fades the ones not selected (as Power BI highlights);
* every other chart, tile and table on the page is computed on the filtered rows.
"""
from collections.abc import Callable, Hashable, Sequence
from functools import partial

import pandas as pd
import streamlit as st

from i18n import tr

FADED = 0.3
CHART = {"displayModeBar": False}


def filters(page: str) -> dict[str, list]:
    """The active filters of a page, ``{dimension: [values]}``."""
    return st.session_state.setdefault(f"xf_{page}", {})


def selected(page: str, dimension: str) -> list:
    return filters(page).get(dimension, [])


def apply(frame: pd.DataFrame, page: str, masks: dict[str, Callable[[pd.DataFrame, list], pd.Series]],
          exclude: str | None = None) -> pd.DataFrame:
    """Rows that pass every active filter of the page except ``exclude`` (the dimension a chart itself shows)."""
    keep = pd.Series(True, index=frame.index)
    for dimension, values in filters(page).items():
        if dimension != exclude and dimension in masks and values:
            keep &= masks[dimension](frame, values)
    return frame[keep]


def opacity(values: Sequence, page: str, dimension: str) -> list[float]:
    """Full opacity for the selected values (or for all when nothing is selected), faded for the rest."""
    chosen = selected(page, dimension)
    return [1.0 if not chosen or value in chosen else FADED for value in values]


Lookup = Sequence[Sequence | None] | Callable[[dict], Hashable | None]


def _value(point: dict, lookup: Lookup) -> Hashable | None:
    """The filter value of a clicked point: ``lookup[curve][index]``, or ``lookup(point)`` when it is a function."""
    if callable(lookup):
        return lookup(point)
    curve = point.get("curve_number", 0)
    index = point.get("point_index", point.get("point_number"))
    if curve < len(lookup) and lookup[curve] is not None and isinstance(index, int) and index < len(lookup[curve]):
        return lookup[curve][index]
    return None


def _clicked(page: str, dimension: str, key: str, lookup: Lookup, on_change: Callable[[list], None] | None) -> None:
    values = []
    for point in st.session_state[key].selection.points:
        value = _value(point, lookup)
        if value is not None and value not in values:
            values.append(value)
    if not values:   # a double-click on an empty area: keep the filters (use the chips to clear them)
        return
    active = filters(page)
    if sorted(map(str, values)) == sorted(map(str, active.get(dimension, []))):
        active.pop(dimension, None)
    else:
        active[dimension] = values
    if on_change:
        on_change(active.get(dimension, []))


def chart(fig, page: str, dimension: str, lookup: Lookup, name: str | None = None,
          on_change: Callable[[list], None] | None = None) -> None:
    """Draw a clickable chart. ``lookup[curve][point]`` is the filter value of each point (None: not clickable).

    ``name`` tells apart two charts that filter the same dimension.
    """
    key = f"xf_{page}_{name or dimension}_chart"
    fig.update_layout(clickmode="event+select", dragmode=False)
    st.plotly_chart(fig, theme=None, config=CHART, key=key, selection_mode="points",
                    on_select=partial(_clicked, page, dimension, key, lookup, on_change))


def click_sets(fig, key: str, widget: str, grid: Sequence[float]) -> None:
    """Draw a chart where clicking a point sets a slider to the point's x, snapped to the slider's ``grid``."""
    def _set() -> None:
        for point in st.session_state[key].selection.points:
            if isinstance(point.get("x"), (int, float)):
                st.session_state[widget] = float(min(grid, key=lambda v: abs(v - point["x"])))
                return
    fig.update_layout(clickmode="event+select", dragmode=False)
    st.plotly_chart(fig, theme=None, config=CHART, key=key, selection_mode="points", on_select=_set)


def chips(page: str, labels: dict[str, str], formats: dict[str, Callable[[Hashable], str]] | None = None,
          on_clear: Callable[[str], None] | None = None) -> None:
    """The active cross-filters as removable chips, with a hint when there are none."""
    active = {d: v for d, v in filters(page).items() if v and d in labels}
    formats = formats or {}

    def _remove(dimension: str | None) -> None:
        for name in ([dimension] if dimension else list(filters(page))):
            filters(page).pop(name, None)
            if on_clear:
                on_clear(name)

    if not active:
        st.caption(tr(":material/touch_app: Click a bar or point to filter the other charts; click it again to clear.",
                      ":material/touch_app: Clique numa barra ou ponto para filtrar os outros gráficos; clique de novo "
                      "para limpar."))
        return
    with st.container(horizontal=True, vertical_alignment="center"):
        st.caption(tr("Cross-filters:", "Filtros cruzados:"))
        for dimension, values in active.items():
            text = ", ".join(formats.get(dimension, str)(v) for v in values)
            st.button(f"{labels[dimension]}: {text}", icon=":material/close:", key=f"xf_{page}_chip_{dimension}",
                      on_click=_remove, args=(dimension,), type="secondary")
        if len(active) > 1:
            st.button(tr("Clear all", "Limpar tudo"), key=f"xf_{page}_chip_all", on_click=_remove, args=(None,),
                      type="tertiary")
