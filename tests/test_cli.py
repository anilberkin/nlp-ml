import sys

import pandas as pd
import pytest

from mdanlp.cli import main


def test_help_exits_zero(capsys):
    with pytest.raises(SystemExit) as exc:
        main(["--help"])
    assert exc.value.code == 0
    assert "classify" in capsys.readouterr().out


def test_missing_user_data_is_a_one_line_error(capsys, tmp_path):
    assert main(["classify", "--data", str(tmp_path / "nope.csv")]) == 2
    err = capsys.readouterr().err
    assert "not found" in err and "Traceback" not in err


def test_modern_method_without_extra_explains_install(capsys, monkeypatch, tmp_path):
    monkeypatch.setitem(sys.modules, "transformers", None)
    assert main(["classify", "--models", "transformer", "--out", str(tmp_path)]) == 2
    assert 'pip install "mdanlp[modern]"' in capsys.readouterr().err


def _user_csv(tmp_path):
    words = {"a": "sales revenue customers growth", "b": "clinical trial drug patients"}
    rows = [{"sentence": f"{words[k]} {i}", "code": k} for k in "ab" for i in range(15)]
    path = tmp_path / "mine.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def test_classify_user_csv_writes_results(tmp_path):
    out = tmp_path / "out"
    code = main(["classify", "--data", str(_user_csv(tmp_path)), "--text-col", "sentence",
                 "--label-col", "code", "--models", "nb", "--quick", "--out", str(out)])
    assert code == 0
    res = pd.read_csv(out / "results.csv")
    assert list(res["model"]) == ["nb"]


def test_classify_bundled_level3_target(tmp_path, monkeypatch):
    root = tmp_path / "training"
    root.mkdir()
    words = {"internal": "management strategy restructuring", "external": "economy weather currency"}
    rows = [{"statement_id": f"{k}{i}", "setting": "intra", "text": f"{w} {i}",
             "locus_of_causality": k} for k, w in words.items() for i in range(15)]
    pd.DataFrame(rows).to_csv(root / "training_level3_characteristics.csv", index=False)
    monkeypatch.setenv("MDANLP_TRAINING_DIR", str(root))
    out = tmp_path / "out"
    code = main(["classify", "--level", "3", "--setting", "intra", "--target",
                 "locus_of_causality", "--models", "nb", "--quick", "--out", str(out)])
    assert code == 0
    assert (out / "results.csv").exists()


def _one_line_error(capsys, argv, needle):
    assert main(argv) == 2
    err = capsys.readouterr().err
    assert needle in err and "Traceback" not in err
    return err


def test_class_with_one_example_is_a_one_line_error(capsys, tmp_path):
    path = tmp_path / "tiny.csv"
    rows = [{"text": f"sales grew {i}", "label": "a"} for i in range(10)]
    rows.append({"text": "drug trial", "label": "c"})
    pd.DataFrame(rows).to_csv(path, index=False)
    _one_line_error(capsys, ["classify", "--data", str(path), "--quick", "--out",
                             str(tmp_path / "o")], "'c' has 1 example")


def test_user_csv_saved_by_excel_in_cp1252_is_read(tmp_path):
    path = tmp_path / "excel.csv"
    words = {"a": "sales revenue customers growth £", "b": "clinical trial drug patients"}
    lines = ["text,label"] + [f"{words[k]} {i},{k}" for k in "ab" for i in range(15)]
    path.write_bytes("\r\n".join(lines).encode("cp1252"))
    assert main(["classify", "--data", str(path), "--models", "nb", "--quick",
                 "--out", str(tmp_path / "o")]) == 0


def _tiny_training(tmp_path):
    root = tmp_path / "training"
    root.mkdir()
    words = {"a": "sales revenue customers", "b": "clinical trial drug"}
    for level, name in ((1, "training_level1_performance.csv"),
                        (2, "training_level2_attribution.csv")):
        pd.DataFrame([{"statement_id": f"{k}{i}", "setting": "intra", "text": f"{w} {i}",
                       "label": k} for k, w in words.items() for i in range(6)]).to_csv(
            root / name, index=False)
    pd.DataFrame([{"statement_id": f"{k}{i}", "setting": "intra", "text": f"{w} {i}",
                   "locus_of_causality": k} for k, w in words.items() for i in range(6)]).to_csv(
        root / "training_level3_characteristics.csv", index=False)
    return root


@pytest.mark.parametrize("argv,needle", [
    (["classify", "--models", "xgb"], "unknown model 'xgb'"),
    (["classify", "--models", "nb,transformer"], "on its own"),
    (["classify", "--level", "3", "--target", "locus"], "unknown target 'locus'"),
    (["classify", "--level", "1", "--target", "locus_of_causality"], "--target only applies"),
])
def test_mistyped_arguments_are_one_line_errors(capsys, monkeypatch, tmp_path, argv, needle):
    monkeypatch.setenv("MDANLP_TRAINING_DIR", str(_tiny_training(tmp_path)))
    try:
        _one_line_error(capsys, [*argv, "--out", str(tmp_path / "o")], needle)
    except SystemExit as exc:  # argparse errors exit 2 with a usage line
        assert exc.code == 2
        assert needle in capsys.readouterr().err


@pytest.mark.parametrize("argv", [["classify"], ["build-data"]])
def test_missing_bundled_data_explains_how_to_get_it(capsys, monkeypatch, tmp_path, argv):
    monkeypatch.setenv("MDANLP_DATA_DIR", str(tmp_path / "no-data"))
    monkeypatch.delenv("MDANLP_TRAINING_DIR", raising=False)
    _one_line_error(capsys, [*argv, "--out", str(tmp_path / "o")], "git clone")


def test_help_cites_the_2023_paper(capsys):
    with pytest.raises(SystemExit):
        main(["--help"])
    assert "(2023)" in capsys.readouterr().out


PERF = "revenue profit sales increased"


def test_label_typed_statement_prints_result(capsys, tiny_training):
    assert main(["label", "--text", PERF, "--level", "1"]) == 0
    assert "performance" in capsys.readouterr().out


def test_label_csv_writes_new_file_and_keeps_user_columns(tiny_training, tmp_path):
    src = tmp_path / "mine.csv"
    pd.DataFrame({"text": [PERF, "headquarters located office"],
                  "performance": ["mine", "mine"]}).to_csv(src, index=False)
    before = src.read_bytes()
    out = tmp_path / "labelled.csv"
    assert main(["label", "--data", str(src), "--level", "1", "--out", str(out)]) == 0
    assert src.read_bytes() == before
    res = pd.read_csv(out)
    assert list(res["performance"]) == ["mine", "mine"]
    assert "predicted_performance" in res.columns and "confidence_performance" in res.columns


def test_label_xlsx_roundtrip(tiny_training, tmp_path):
    src = tmp_path / "mine.xlsx"
    pd.DataFrame({"id": [1, 2, 3], "text": [PERF, 12, None]}).to_excel(src, index=False)
    out = tmp_path / "o" / "mine_labelled.xlsx"
    assert main(["label", "--data", str(src), "--out", str(out)]) == 0
    res = pd.read_excel(out)
    assert len(res) == 3 and "predicted_locus_of_causality" in res.columns


@pytest.mark.parametrize("extra", [[], ["--data", "x.csv", "--text", "Sales rose."]])
def test_label_needs_exactly_one_input(capsys, tiny_training, extra):
    _one_line_error(capsys, ["label", *extra], "either --data or --text")


def test_label_missing_text_column_is_one_line_error(capsys, tiny_training, tmp_path):
    src = tmp_path / "mine.csv"
    pd.DataFrame({"sentence": [PERF]}).to_csv(src, index=False)
    _one_line_error(capsys, ["label", "--data", str(src)], "column 'text'")


def test_label_target_needs_level_3(capsys, tiny_training):
    _one_line_error(capsys, ["label", "--text", PERF, "--level", "1", "--target", "B4"],
                    "--target only applies")


def test_label_with_own_training_data(tiny_training, tmp_path):
    train = tmp_path / "coded.csv"
    pd.DataFrame({"text": [f"sales revenue {i}" for i in range(8)]
                  + [f"drug trial {i}" for i in range(8)],
                  "code": ["a"] * 8 + ["b"] * 8}).to_csv(train, index=False)
    src = tmp_path / "new.csv"
    pd.DataFrame({"text": ["sales revenue grew", "drug trial began"]}).to_csv(src, index=False)
    out = tmp_path / "out.csv"
    assert main(["label", "--data", str(src), "--train-data", str(train), "--label-col", "code",
                 "--out", str(out)]) == 0
    assert list(pd.read_csv(out)["predicted_code"]) == ["a", "b"]


def test_label_excel_keeps_numbers_and_dates(tiny_training, tmp_path):
    src = tmp_path / "mine.xlsx"
    pd.DataFrame({"firm_id": [1001, 1002], "year_end": pd.to_datetime(["2003-12-31"] * 2),
                  "text": [PERF, "headquarters located office"]}).to_excel(src, index=False)
    out = tmp_path / "out.xlsx"
    assert main(["label", "--data", str(src), "--level", "1", "--out", str(out)]) == 0
    res = pd.read_excel(out)
    assert pd.api.types.is_integer_dtype(res["firm_id"])
    assert pd.api.types.is_datetime64_any_dtype(res["year_end"])


def test_label_own_training_with_one_class_is_one_line_error(capsys, tiny_training, tmp_path):
    train = tmp_path / "coded.csv"
    pd.DataFrame({"text": [f"sales {i}" for i in range(6)],
                  "code": ["a"] * 5 + [" "]}).to_csv(train, index=False)
    _one_line_error(capsys, ["label", "--text", PERF, "--train-data", str(train),
                             "--label-col", "code"], "at least two")


def test_label_semicolon_csv_is_read(tiny_training, tmp_path):
    src = tmp_path / "be.csv"
    src.write_text(f"id;text\n1;{PERF}\n2;headquarters located office\n", encoding="utf-8")
    out = tmp_path / "out.csv"
    assert main(["label", "--data", str(src), "--level", "1", "--out", str(out)]) == 0
    assert "predicted_performance" in out.read_text(encoding="utf-8-sig").splitlines()[0]


def test_label_broken_csv_is_one_line_error(capsys, tiny_training, tmp_path):
    src = tmp_path / "broken.csv"
    src.write_text('text,id\n"unclosed quote,1\nmore,2\n', encoding="utf-8")
    _one_line_error(capsys, ["label", "--data", str(src)], "could not read")


def test_label_out_folder_writes_inside(tiny_training, tmp_path):
    src = tmp_path / "mine.csv"
    pd.DataFrame({"text": [PERF]}).to_csv(src, index=False)
    folder = tmp_path / "results"
    folder.mkdir()
    assert main(["label", "--data", str(src), "--level", "1", "--out", str(folder)]) == 0
    assert (folder / "mine_labelled.csv").exists()


def test_label_refuses_to_overwrite_input(capsys, tiny_training, tmp_path):
    src = tmp_path / "mine.csv"
    pd.DataFrame({"text": [PERF]}).to_csv(src, index=False)
    _one_line_error(capsys, ["label", "--data", str(src), "--out", str(src)], "overwrite")


def test_label_old_xls_is_one_line_error(capsys, tiny_training, tmp_path):
    src = tmp_path / "old.xls"
    src.write_bytes(b"\xd0\xcf\x11\xe0 not really an xls")
    _one_line_error(capsys, ["label", "--data", str(src)], ".xlsx")


def test_label_excel_output_explains_its_columns(tiny_training, tmp_path):
    import openpyxl

    src = tmp_path / "mine.xlsx"
    pd.DataFrame({"text": [PERF]}).to_excel(src, index=False)
    out = tmp_path / "out.xlsx"
    assert main(["label", "--data", str(src), "--level", "1", "--out", str(out)]) == 0
    wb = openpyxl.load_workbook(out)
    assert wb.sheetnames[0] != "About these columns" and "About these columns" in wb.sheetnames
    about = pd.read_excel(out, sheet_name="About these columns")
    assert "predicted_performance" in set(about["column"])


def test_label_text_prints_one_readable_table_per_statement(capsys, tiny_training):
    assert main(["label", "--text", PERF, "--text", "the office is in Brussels"]) == 0
    out = capsys.readouterr().out
    assert out.count("Question") == 2
    assert "Is this a statement about the company's performance?" in out
    assert "the office is in Brussels" in out
