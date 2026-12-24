"""HTML view of one statement's predictions, for notebooks (Google Colab, Jupyter).

Each question gets a bar split into one coloured part per class, sized by the classifier's
probability for that class, with the class names and percentages written underneath.
"""

from __future__ import annotations

from html import escape

import pandas as pd

# Categorical slots 1-3 of the validated default palette (blue, orange, aqua), light / dark.
COLORS_LIGHT = ["#257de0", "#f47230", "#00b894"]
COLORS_DARK = ["#338ced", "#e76624", "#00a888"]

_STYLE = """<style>
.mdanlp {font-family: system-ui, sans-serif; font-size: 14px; color: inherit; max-width: 900px}
.mdanlp table {border-collapse: collapse; width: 100%; table-layout: fixed}
.mdanlp col.code {width: 64px} .mdanlp col.answer {width: 300px} .mdanlp col.exp {width: 96px}
.mdanlp td, .mdanlp th {text-align: left; vertical-align: top; padding: 6px 10px;
  border-bottom: 1px solid rgba(128,128,128,.25)}
.mdanlp th {font-weight: 600}
.mdanlp .code {white-space: nowrap; opacity: .75}
.mdanlp .answer {font-weight: 600}
.mdanlp .skipped {opacity: .55}
.mdanlp .bar {display: flex; gap: 2px; width: 260px; height: 12px; margin: 3px 0}
.mdanlp .seg:first-child {border-radius: 4px 0 0 4px}
.mdanlp .seg:last-child {border-radius: 0 4px 4px 0}
.mdanlp .seg:only-child {border-radius: 4px}
.mdanlp .key {font-size: 12px; opacity: .85}
.mdanlp .item {white-space: nowrap; margin-right: 10px}
.mdanlp .swatch {display: inline-block; width: 9px; height: 9px; border-radius: 2px;
  margin-right: 4px}
.mdanlp .note {font-size: 12px; opacity: .7; margin-top: 6px}
__COLORS__
</style>"""


def _color_css() -> str:
    light = "\n".join(f".mdanlp .c{i} {{background: {c}}}" for i, c in enumerate(COLORS_LIGHT))
    dark = " ".join(f".mdanlp .c{i} {{background: {c}}}" for i, c in enumerate(COLORS_DARK))
    return f"{light}\n@media (prefers-color-scheme: dark) {{ {dark} }}"


def _bar(probs: dict[str, float]) -> str:
    segs, keys = [], []
    for i, (name, p) in enumerate(probs.items()):
        c = f"c{i % len(COLORS_LIGHT)}"
        if p > 0:
            segs.append(f'<span class="seg {c}" style="width:{100 * p:.1f}%" '
                        f'title="{escape(name)} {p:.0%}"></span>')
        keys.append(f'<span class="item"><span class="swatch {c}"></span>'
                    f"{escape(name)} {p:.0%}</span>")
    return f'<div class="bar">{"".join(segs)}</div><div class="key">{"".join(keys)}</div>'


def statement_html(statement: str, table: pd.DataFrame) -> str:
    """HTML for one statement: question, answer, and a bar of the class probabilities.

    ``table`` is :func:`mdanlp.label.statement_table` of a row labelled with
    ``probabilities=True``.
    """
    rows = []
    for _, r in table.iterrows():
        probs = r.get("Probabilities") or {}
        expected = r.get("Expected accuracy")
        exp = "" if expected is None or pd.isna(expected) else f"{expected:.0%}"
        if probs:
            answer = f'<span class="answer">{escape(str(r["Answer"]))}</span>{_bar(probs)}'
            cls = ""
        else:
            answer, cls = "not asked", ' class="skipped"'
        rows.append(f'<tr{cls}><td class="code">{escape(str(r["Code"]))}</td>'
                    f'<td>{escape(str(r["Question"]))}</td><td>{answer}</td><td>{exp}</td></tr>')
    return (_STYLE.replace("__COLORS__", _color_css())
            + f'<div class="mdanlp"><p><b>Statement:</b> {escape(statement)}</p>'
            '<table><colgroup><col class="code"><col><col class="answer"><col class="exp">'
            "</colgroup><tr><th></th><th>Question</th><th>Answer and how sure the classifier is</th>"
            "<th>Expected accuracy</th></tr>" + "".join(rows) + "</table>"
            '<p class="note">The bar splits the classifier\'s probability over the possible '
            "answers. Expected accuracy: how often this classifier was right on statements it "
            "had not seen (cross-validation).</p></div>")
