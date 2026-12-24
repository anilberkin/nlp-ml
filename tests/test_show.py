import math

import pandas as pd

from mdanlp import label, show

PERF = "revenue profit sales increased"


def test_label_statements_can_return_every_class_probability(tiny_training):
    out = label.label_statements([PERF, ""], level="1", probabilities=True, progress=None)
    probs = out.loc[0, "probabilities_performance"]
    assert set(probs) == {"Performance", "Non-performance"}
    assert math.isclose(sum(probs.values()), 1.0, abs_tol=0.01)
    assert out.loc[1, "probabilities_performance"] == {}


def test_label_statements_leaves_probabilities_out_by_default(tiny_training):
    out = label.label_statements([PERF], level="1", progress=None)
    assert "probabilities_performance" not in out.columns


def _table():
    row = pd.Series({
        "predicted_performance": "Performance", "confidence_performance": 0.7,
        "probabilities_performance": {"Non-performance": 0.3, "Performance": 0.7},
        "predicted_attribution": "", "confidence_attribution": float("nan"),
        "probabilities_attribution": {},
    })
    return label.statement_table(row)


def test_statement_table_carries_probabilities():
    table = _table()
    assert table.iloc[0]["Probabilities"] == {"Non-performance": 0.3, "Performance": 0.7}
    assert table.iloc[1]["Probabilities"] == {}


def test_statement_html_has_one_bar_segment_per_class():
    html = show.statement_html("Sales rose.", _table())
    assert html.count('class="seg ') == 2
    assert "width:70.0%" in html and "width:30.0%" in html
    assert "Performance 70%" in html and "Non-performance 30%" in html
    assert "not asked" in html


def test_statement_html_escapes_the_statement():
    html = show.statement_html("<script>x</script>", _table())
    assert "<script>x" not in html
    assert "&lt;script&gt;" in html
