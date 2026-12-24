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


def test_missing_corpus_folder_is_a_one_line_error(capsys, tmp_path):
    assert main(["topics", "--corpus", str(tmp_path / "nope")]) == 2
    assert "not found" in capsys.readouterr().err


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
