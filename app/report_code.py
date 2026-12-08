"""Read-only, resizable code panels for the saved training reports."""
import json
import re
from collections.abc import Iterator
from pathlib import Path

import streamlit as st
import yaml
from yaml.nodes import MappingNode, Node, ScalarNode, SequenceNode

from i18n import tr


ASSETS = Path(__file__).resolve().parent / "assets"
JSON_STRING = r'"(?:[^"\\]|\\.)*"'
JSON_TOKEN = re.compile(
    rf'(?P<key>{JSON_STRING}(?=\s*:))|(?P<string>{JSON_STRING})'
    r'|(?P<number>-?(?:\d+(?:\.\d+)?(?:[eE][+-]?\d+)?|Infinity)|NaN)'
    r'|(?P<constant>true|false|null)|(?P<punctuation>[{}\[\],:])'
)
YAML_SCALARS = {"bool": "important", "null": "important", "int": "number", "float": "number", "timestamp": "number"}

_code_panel = st.components.v2.component(
    "repurchase_report_code",
    html="""<div class="toolbar">
               <span class="copy-status" role="status"></span>
               <button type="button" class="copy"></button>
            </div>
            <div class="viewport" role="region" tabindex="0"><div class="code"></div></div>""",
    css=(ASSETS / "report_code.css").read_text(encoding="utf-8"),
    js=(ASSETS / "report_code.js").read_text(encoding="utf-8"),
)


def _yaml_tokens(node: Node) -> Iterator[tuple[int, int, str]]:
    """Use YAML node positions to highlight keys and typed or quoted values."""
    if isinstance(node, MappingNode):
        for key, value in node.value:
            yield key.start_mark.index, key.end_mark.index, "yaml-key"
            yield from _yaml_tokens(value)
    elif isinstance(node, SequenceNode):
        for value in node.value:
            yield from _yaml_tokens(value)
    elif isinstance(node, ScalarNode):
        kind = YAML_SCALARS.get(node.tag.rsplit(":", 1)[-1])
        if kind or node.style:
            yield node.start_mark.index, node.end_mark.index, kind or "string"


def _highlighted_lines(source: str, tokens: Iterator[tuple[int, int, str]]) -> list[list[tuple[str, str]]]:
    """Split highlighted source into lines without changing the displayed text."""
    lines: list[list[tuple[str, str]]] = [[]]

    def append(text: str, kind: str) -> None:
        for index, part in enumerate(text.split("\n")):
            if index:
                lines.append([])
            if part:
                lines[-1].append((part, kind))

    position = 0
    for start, end, kind in tokens:
        append(source[position:start], "")
        append(source[start:end], kind)
        position = end
    append(source[position:], "")
    if source.endswith("\n"):
        lines.pop()
    return lines


def _yaml_folds(node: Node, path: tuple[str | int, ...] = ()) -> Iterator[dict]:
    """Find multiline YAML fields and identify them by their path across reports."""
    if isinstance(node, MappingNode):
        for key, value in node.value:
            field_path = (*path, key.value)
            start = key.start_mark.line
            end = value.end_mark.line
            # Block collections end at the next sibling. Scalars can end within their last line.
            if isinstance(value, ScalarNode) and value.end_mark.column:
                end += 1
            if end > start + 1:
                yield {"start": start, "end": end, "path": field_path}
            yield from _yaml_folds(value, field_path)
    elif isinstance(node, SequenceNode):
        for index, value in enumerate(node.value):
            yield from _yaml_folds(value, (*path, index))


def _show(source: str, tokens: Iterator[tuple[int, int, str]], folds: list[dict], *,
          key: str, height: int, label: str) -> None:
    """Mount a code panel with a stable identity across training runs."""
    _code_panel(key=key, data={
        "source": source, "lines": _highlighted_lines(source, tokens), "folds": folds,
        "key": key, "height": height, "label": label,
        "copy": tr("Copy", "Copiar"), "copied": tr("Copied", "Copiado"),
        "copyError": tr("Could not copy", "Não foi possível copiar"),
        "collapse": tr("Collapse", "Recolher"), "expand": tr("Expand", "Expandir"),
        "resize": tr("Drag the lower-right corner to resize", "Arraste o canto inferior direito para ajustar a altura"),
    })


def show_json(value: dict, *, key: str, height: int, label: str) -> None:
    """Display report parameters as copyable JSON in a resizable panel."""
    source = json.dumps(value, indent=2, ensure_ascii=False)
    tokens = ((match.start(), match.end(), match.lastgroup) for match in JSON_TOKEN.finditer(source))
    _show(source, tokens, [], key=key, height=height, label=label)


def show_yaml(value: dict, *, key: str, height: int, label: str) -> None:
    """Display a copyable YAML configuration with folding for multiline fields."""
    source = yaml.safe_dump(value, sort_keys=False, allow_unicode=True)
    document = yaml.compose(source, Loader=yaml.SafeLoader)
    _show(source, _yaml_tokens(document), list(_yaml_folds(document)), key=key, height=height, label=label)
