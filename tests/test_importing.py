import zipfile

from mdanlp.importing import (
    import_level3,
    import_level12,
    import_mda,
    normalize_mda_path,
    normalize_statement,
)
from mdanlp.textio import read_text


def _zip(path, files: dict[str, str]):
    with zipfile.ZipFile(path, "w") as z:
        for name, text in files.items():
            z.writestr(name, text.encode("utf-8"))
    return path


def test_normalize_mda_path_flattens_nested_company_folder():
    assert normalize_mda_path("UK Annual Reports/UK-Biotech/Protherics/Protherics.txt") == (
        "uk", "biotech", "Protherics")


def test_normalize_mda_path_fixes_industry_typos():
    assert normalize_mda_path("Aussie Annual Reports/Building MAts/boral.txt") == (
        "australia", "building_materials", "boral")
    assert normalize_mda_path("US Annual Reports/Pharmaceutical/x.txt")[1] == "pharmaceuticals"
    assert normalize_mda_path("US Annual Reports/US-Food Processors/x.txt")[1] == "food_processors"


def test_normalize_statement_strips_quotes_and_whitespace():
    assert normalize_statement('"Sales rose\r\n by 5%." ') == "Sales rose by 5%."


def test_import_mda_copies_bytes_unchanged(tmp_path):
    src = tmp_path / "src" / "UK Annual Reports" / "UK-Retailers"
    src.mkdir(parents=True)
    raw = "Turnover \xa35m".encode("cp1252")
    (src / "Next.txt").write_bytes(raw)
    index = import_mda(tmp_path / "src", tmp_path / "dst")
    out = tmp_path / "dst" / "uk" / "retailers" / "Next.txt"
    assert out.read_bytes() == raw
    assert index.loc[0, "company"] == "Next"


def test_level3_one_row_per_statement_with_label_per_dimension(tmp_path):
    z = _zip(tmp_path / "t.zip", {
        "Training Data/Intra/A1/1/Sheet1.txt": '"Revenue rose due to the economy."',
        "Training Data/Intra/B5/2/Sheet1 (2).txt": "Revenue rose due to the economy.",
    })
    data, manifest, _issues = import_level3(z)
    assert len(data) == 1
    row = data.iloc[0]
    assert row["setting"] == "intra"
    assert row["effect_nature"] == "revenue"
    assert row["locus_of_causality"] == "external"
    assert row["effect_level"] == ""
    assert len(manifest) == 2


def test_level3_same_text_two_classes_is_conflict(tmp_path):
    z = _zip(tmp_path / "t.zip", {
        "Training Data/Intra/B5/1/a.txt": "Costs fell.",
        "Training Data/Intra/B5/2/b.txt": "Costs fell.",
    })
    data, _, issues = import_level3(z)
    assert data.iloc[0]["locus_of_causality"] == "conflict"
    assert (issues["issue"].str.contains("conflict")).any()


def test_level3_same_text_in_intra_and_inter_gives_two_rows(tmp_path):
    z = _zip(tmp_path / "t.zip", {
        "Training Data/Intra/A1/1/a.txt": "Sales rose.",
        "Training Data/Inter/A1/1/a.txt": "Sales rose.",
    })
    data, _, _ = import_level3(z)
    assert sorted(data["setting"]) == ["inter", "intra"]


def test_level3_stray_file_goes_to_issues(tmp_path):
    z = _zip(tmp_path / "t.zip", {
        "Training Data/Intra/A1/1/a.txt": "Sales rose.",
        "Training Data/Intra/Book1.txt": "stray",
    })
    data, _, issues = import_level3(z)
    assert len(data) == 1
    assert issues["original_path"].str.endswith("Book1.txt").any()


def test_level1_maps_folders_and_dedupes(tmp_path):
    for folder, files in {"Per": {"a.txt": "Sales rose.", "b.txt": "Sales rose."},
                          "Nonper": {"c.txt": "We make bricks."}}.items():
        d = tmp_path / "PNP" / folder
        d.mkdir(parents=True)
        for name, text in files.items():
            (d / name).write_text(text, encoding="utf-8")
    data, manifest, _issues = import_level12(1, tmp_path / "PNP")
    assert sorted(data["label"]) == ["non_performance", "performance"]
    assert data["statement_id"].str.startswith("L1-").all()
    assert len(manifest) == 3


def test_read_text_falls_back_to_cp1252(tmp_path):
    p = tmp_path / "x.txt"
    p.write_bytes("Profit \xa310m".encode("cp1252"))
    assert "£" in read_text(p)


def test_nested_company_folder_name_is_kept_in_the_file_name():
    assert normalize_mda_path("UK Annual Reports/UK-Biotech/Protherics/financial_review.txt") == (
        "uk", "biotech", "Protherics_financial_review")
