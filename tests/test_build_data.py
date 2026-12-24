import openpyxl
import pandas as pd

from mdanlp.build_data import build_all

SHEETS = ["README", "Statements", "Codebook", "Companies", "Data issues"]


def _build(tmp_path, mini_xlsx, mini_corpus):
    company_map = tmp_path / "map.csv"
    pd.DataFrame({"company_code": ["AUSB1", "AUSB1", "CANB1"],
                  "company": ["Cellestis", "Cellestis", "Biovail"],
                  "doc_id": ["australia/biotech/Cellestis", "uk/retailers/Next", ""]}).to_csv(
        company_map, index=False)
    return build_all(tmp_path / "out", statements_path=mini_xlsx, corpus_root=mini_corpus,
                     company_map_path=company_map)


def test_workbook_has_the_five_sheets_in_order(tmp_path, mini_xlsx, mini_corpus):
    paths = _build(tmp_path, mini_xlsx, mini_corpus)
    wb = openpyxl.load_workbook(paths["xlsx"])
    assert wb.sheetnames == SHEETS
    ws = wb["Statements"]
    assert ws.freeze_panes == "A2"
    assert ws.auto_filter.ref


def test_statements_have_readable_labels(tmp_path, mini_xlsx, mini_corpus):
    paths = _build(tmp_path, mini_xlsx, mini_corpus)
    df = pd.read_csv(paths["statements"], encoding="utf-8-sig")
    assert list(df["statement_id"])[:2] == ["AUSB1-A1-B1-1", "AUSB1-A1-B1-2"]
    assert df.loc[2, "country"] == "Canada"
    assert df.loc[0, "effect_nature"] == "Income/earnings/profit"
    assert df.loc[0, "effect_nature_code"] == 3
    assert df.loc[1, "antecedent_expression"] == "not in 2010 codebook"
    assert df.loc[0, "report_section"] == "Review of operations"


def test_out_of_codebook_values_listed_as_issues(tmp_path, mini_xlsx, mini_corpus):
    paths = _build(tmp_path, mini_xlsx, mini_corpus)
    issues = pd.read_excel(paths["xlsx"], sheet_name="Data issues")
    hit = issues[(issues["statement_id"] == "AUSB1-A1-B1-2") & (issues["dimension_code"] == "B13")]
    assert len(hit) == 1 and hit.iloc[0]["value"] == 3


def test_csv_and_sheet_have_same_rows(tmp_path, mini_xlsx, mini_corpus):
    paths = _build(tmp_path, mini_xlsx, mini_corpus)
    sheet = pd.read_excel(paths["xlsx"], sheet_name="Statements")
    csv = pd.read_csv(paths["statements"], encoding="utf-8-sig")
    assert len(sheet) == len(csv) == 3


def test_companies_and_corpus_outputs(tmp_path, mini_xlsx, mini_corpus):
    paths = _build(tmp_path, mini_xlsx, mini_corpus)
    comp = pd.read_csv(paths["companies"], encoding="utf-8-sig").set_index("company_code")
    assert comp.loc["AUSB1", "n_statements"] == 2
    assert bool(comp.loc["AUSB1", "in_corpus"]) is True
    assert bool(comp.loc["CANB1", "in_corpus"]) is False
    assert comp.loc["AUSB1", "corpus_doc_ids"] == "australia/biotech/Cellestis; uk/retailers/Next"
    corpus = pd.read_csv(paths["corpus"], encoding="utf-8-sig")
    row = corpus.set_index("company").loc["Cellestis"]
    assert row["text_clean"] == "Net loss rose. Costs increased."
    assert row["n_words"] == 5


def test_company_code_inconsistencies_are_reported(tmp_path, mini_corpus):
    from conftest import HEADER, _row

    rows = [_row("Galen Holdings", "UKP3", "UK", "A1", "B1-1", "x", "y"),
            _row("AstraZeneca", "UKP3", "UK", "A2", "B2-1", "x", "y"),
            _row("Viropharma", "USB13", "US", "A1", "B1-1", "x", "y"),
            _row("Viropharma", "USB14", "US", "A1", "B1-1", "x", "y")]
    xlsx = tmp_path / "dup.xlsx"
    with pd.ExcelWriter(xlsx) as w:
        pd.DataFrame(rows, columns=[h or "" for h in HEADER]).to_excel(
            w, sheet_name="Raw Data", index=False)
    company_map = tmp_path / "map.csv"
    pd.DataFrame(columns=["company_code", "company", "doc_id"]).to_csv(company_map, index=False)
    paths = build_all(tmp_path / "out", statements_path=xlsx, corpus_root=mini_corpus,
                      company_map_path=company_map)
    issues = pd.read_csv(paths["issues"], encoding="utf-8-sig")["issue"]
    assert issues.str.contains("UKP3 is used for 2 company names").any()
    assert issues.str.contains("Viropharma has 2 company codes").any()


def test_duplicate_statement_ids_are_reported(tmp_path, mini_corpus):
    from conftest import HEADER, _row

    rows = [_row("Boral", "AUSBM3", "AUS", "A7", "B7-1", "Sales rose.", "Housing."),
            _row("Boral", "AUSBM3", "AUS", "A7", "B7-1", "Sales rose.", "Prices.")]
    xlsx = tmp_path / "dup.xlsx"
    with pd.ExcelWriter(xlsx) as w:
        pd.DataFrame(rows, columns=[h or "" for h in HEADER]).to_excel(
            w, sheet_name="Raw Data", index=False)
    paths = _build(tmp_path, xlsx, mini_corpus)
    issues = pd.read_csv(paths["issues"], encoding="utf-8-sig")
    hit = issues[issues["issue"].str.contains("appears 2 times", na=False)]
    assert list(hit["statement_id"]) == ["AUSBM3-A7-B7-1"]
    assert pd.api.types.is_integer_dtype(issues["value"].dropna()) or issues["value"].isna().all()
