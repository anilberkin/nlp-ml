import pandas as pd
import pytest

from mdanlp.io import load_corpus, load_raw_statements, load_training, read_text  # noqa: F401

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


def test_effect_text_is_filled_down_within_an_effect(mini_xlsx):
    df = load_raw_statements(mini_xlsx)
    assert len(df) == 3
    assert df.loc[1, "effect_text"] == "Net loss rose."
    assert df.loc[2, "effect_text"] == "Revenue grew."


def test_codes_are_integers_and_strings_are_trimmed(mini_xlsx):
    df = load_raw_statements(mini_xlsx)
    assert df.loc[2, "country_code"] == "CAN"
    assert df.loc[1, "B13"] == 3
    assert "antecedent_text" in df.columns and "Unnamed: 25" not in df.columns


def test_load_training_level3_returns_one_dimension(tmp_path):
    pd.DataFrame({
        "statement_id": ["L3-intra-00001", "L3-intra-00002", "L3-inter-00001", "L3-intra-00003"],
        "setting": ["intra", "intra", "inter", "intra"],
        "text": ["a", "b", "c", "d"],
        "locus_of_causality": ["internal", "external", "internal", "conflict"],
        "effect_nature": ["revenue", "", "expenses", "revenue"],
    }).to_csv(tmp_path / "training_level3_characteristics.csv", index=False)
    df = load_training(3, "locus_of_causality", "intra", root=tmp_path)
    assert set(df["label"]) <= {"internal", "external"}
    assert len(df) == 2
    assert len(load_training(3, "effect_nature", root=tmp_path)) == 3


def test_load_training_level3_requires_dimension(tmp_path):
    with pytest.raises(ValueError, match="dimension"):
        load_training(3, root=tmp_path)


def test_load_training_level1_drops_conflicts(tmp_path):
    pd.DataFrame({"statement_id": ["L1-00001", "L1-00002"], "text": ["a", "b"],
                  "label": ["performance", "conflict"]}).to_csv(
        tmp_path / "training_level1_performance.csv", index=False)
    assert list(load_training(1, root=tmp_path)["label"]) == ["performance"]


def test_load_corpus_reads_every_file(tmp_path):
    d = tmp_path / "uk" / "retailers"
    d.mkdir(parents=True)
    (d / "Next.txt").write_bytes("Turnover \xa35m".encode("cp1252"))
    df = load_corpus(tmp_path)
    assert list(df.columns) == ["doc_id", "country", "industry", "company", "text"]
    assert df.loc[0, "doc_id"] == "uk/retailers/Next"
    assert "£" in df.loc[0, "text"]


def test_note_rows_without_company_code_are_dropped(mini_xlsx):
    df = load_raw_statements(mini_xlsx)
    assert not df["company"].str.contains("Deleted").any()
