import pandas as pd
import pytest

HEADER = ["Nr", "Name", "ComC", "CouC", "SecC", "A", "B", "A01", "A02", "A03", "A04", "A05",
          "B10", "B11", "B12", "B13", "B14", "B15", "NoB", "SECT", "A's", "B's",
          "Sentence level", "Performance w/o attributions", "Non-Performance", None,
          "Whole sentence"]


def _row(name, comc, cou, a, b, effect_text, antecedent, b13=2):
    codes = [3, 2, 2, 1, 2, 1, 1, 2, b13, 1, 4]
    return [1, name, comc, cou, "B", a, b, *codes, 2, "RO", effect_text, antecedent,
            "sentence", None, None, None, None]


@pytest.fixture
def mini_xlsx(tmp_path):
    rows = [
        _row("Cellestis", "AUSB1", "AUS", "A1", "B1-1", "Net loss rose.", "Marketing costs."),
        _row("Cellestis", "AUSB1", "AUS", "A1", "B1-2", None, "R&D costs.", b13=3),
        _row("Biovail", "CANB1", "CAN ", "A1", "B1-1", "Revenue grew.", "New products."),
        [None] * len(HEADER),
        [None, "Lafarge North Am. Deleted"] + [None] * (len(HEADER) - 2),
    ]
    path = tmp_path / "mini.xlsx"
    with pd.ExcelWriter(path) as w:
        pd.DataFrame({"x": []}).to_excel(w, sheet_name="ReadMe", index=False)
        pd.DataFrame(rows, columns=[h or "" for h in HEADER]).to_excel(
            w, sheet_name="Raw Data", index=False)
    return path


@pytest.fixture
def mini_corpus(tmp_path):
    for rel, text in {"australia/biotech/Cellestis.txt": "Net loss (cid:3)rose.\nCosts in-\ncreased.",
                      "uk/retailers/Next.txt": "Sales grew strongly."}.items():
        p = tmp_path / "corpus" / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8")
    return tmp_path / "corpus"


L3_LABELS = {
    "effect_nature": ["revenue", "expenses"],
    "effect_valence": ["positive", "negative", "unchanged"],
    "effect_expression": ["quantitative", "qualitative"],
    "effect_level": ["segment", "company_as_a_whole"],
    "antecedent_direction": ["same_direction", "opposite_direction"],
    "antecedent_expression": ["qualitative", "quantitative"],
    "explanation_nature": ["causal", "accounting_technical"],
    "locus_of_causality": ["internal", "external"],
}


def make_tiny_training(root, n=12):
    """Three small, clearly separable training files in the bundled-data format."""
    import pandas as pd

    root.mkdir(parents=True, exist_ok=True)
    l1 = [("performance", "revenue profit sales increased"),
          ("non_performance", "headquarters located office employees")]
    l2 = [("with_attribution", "because demand weather due"),
          ("without_attribution", "percent million figure reported")]
    for name, pairs in (("training_level1_performance.csv", l1),
                        ("training_level2_attribution.csv", l2)):
        pd.DataFrame([{"statement_id": f"{lab}{i}", "text": f"{words} {i}", "label": lab}
                      for lab, words in pairs for i in range(n)]).to_csv(root / name, index=False)
    rows = []
    for i in range(3 * n):
        row = {"statement_id": f"L3-{i}", "setting": "intra" if i % 2 else "inter"}
        words = []
        for k, (dim, labels) in enumerate(L3_LABELS.items()):
            lab = labels[(i // (k + 1)) % len(labels)]
            row[dim] = lab
            words.append(f"{dim[:5]}{lab.replace('_', '')}")
        row["text"] = " ".join(words)
        rows.append(row)
    cols = ["statement_id", "setting", "text", *L3_LABELS]
    pd.DataFrame(rows)[cols].to_csv(root / "training_level3_characteristics.csv", index=False)
    return root


@pytest.fixture
def tiny_training(tmp_path, monkeypatch):
    root = make_tiny_training(tmp_path / "training")
    monkeypatch.setenv("MDANLP_TRAINING_DIR", str(root))
    monkeypatch.setenv("MDANLP_CACHE_DIR", str(tmp_path / "cache"))
    return root
