import json

import imblearn
import pandas as pd
import pytest
import sklearn

from mdanlp import label
from mdanlp.label import TASKS, cache_dir, get_models, label_statements, train_custom

PERF = "revenue profit sales increased"
NONPERF = "headquarters located office employees"


def test_tasks_cover_three_levels():
    assert TASKS["performance"] == 1 and TASKS["attribution"] == 2
    assert len([t for t, lvl in TASKS.items() if lvl == 3]) == 8


def test_level1_alone_gives_label_and_confidence(tiny_training):
    out = label_statements([PERF], level="1", progress=lambda *_: None)
    assert list(out.columns) == ["predicted_performance", "confidence_performance"]
    assert out.loc[0, "predicted_performance"] in {"Performance", "Non-performance"}
    assert 0 <= out.loc[0, "confidence_performance"] <= 1


def test_chain_skips_rows_that_fail_a_level(tiny_training):
    out = label_statements([PERF + " because demand", NONPERF], progress=lambda *_: None)
    assert out.loc[1, "predicted_performance"] == "Non-performance"
    later = [c for c in out.columns if c.startswith("predicted_")
             and c != "predicted_performance"]
    assert all(out.loc[1, c] == "" for c in later)


def test_chain_with_no_performance_rows_keeps_empty_columns(tiny_training):
    out = label_statements([NONPERF, NONPERF + " 3"], progress=lambda *_: None)
    assert len(out.columns) == 20
    assert (out.drop(columns=["predicted_performance", "confidence_performance"])
            .filter(regex="^confidence_").isna().all().all())


def test_label_statements_blank_rows_get_empty_predictions(tiny_training):
    out = label_statements(["", None, float("nan"), PERF], level="1", progress=lambda *_: None)
    assert list(out["predicted_performance"][:3]) == ["", "", ""]
    assert out["confidence_performance"][:3].isna().all()
    assert out.loc[3, "predicted_performance"] != ""


def test_valence_is_merged(tiny_training):
    texts = pd.read_csv(tiny_training / "training_level3_characteristics.csv")["text"].tolist()
    out = label_statements(texts, level="3", targets=["effect_valence"], progress=lambda *_: None)
    assert set(out["predicted_effect_valence"]) <= {"Positive", "Negative or unchanged", ""}


def test_models_are_cached_and_reused(tiny_training):
    get_models(["performance"], progress=lambda *_: None)
    assert (cache_dir() / "performance.joblib").exists()
    said = []
    get_models(["performance"], progress=said.append)
    assert not any("train" in str(m).lower() for m in said)


def test_cache_key_changes_with_training_data(tiny_training):
    before = cache_dir()
    with open(tiny_training / "training_level1_performance.csv", "a", encoding="utf-8") as f:
        f.write("extra,more revenue,performance\n")
    assert cache_dir() != before


def test_corrupt_cache_file_is_retrained(tiny_training):
    get_models(["performance"], progress=lambda *_: None)
    (cache_dir() / "performance.joblib").write_bytes(b"not a model")
    models = get_models(["performance"], progress=lambda *_: None)
    assert "performance" in models


def test_train_custom_rejects_singleton_class():
    with pytest.raises(ValueError, match="fewer than 2"):
        train_custom(["a b", "c d", "e f"], ["x", "x", "y"])


def test_predict_on_custom_model():
    texts = [f"sales revenue {i}" for i in range(10)] + [f"drug trial {i}" for i in range(10)]
    model = train_custom(texts, ["a"] * 10 + ["b"] * 10)
    out = label.predict(model, ["sales revenue grew", ""])
    assert list(out.columns) == ["label", "confidence", "probabilities"]
    assert out.loc[1, "label"] == ""


def test_settings_are_frozen_for_every_task():
    for task in TASKS:
        assert set(label.LABEL_SETTINGS[task]) == {"C", "kernel", "max_features", "ngram_range"}
        acc = label.EXPECTED_ACCURACY[task]
        assert isinstance(acc, float) and 0.5 < acc <= 1.0, task


def test_training_uses_no_deprecated_svm_options(tiny_training):
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        get_models(["performance"], retrain=True, progress=lambda *_: None)


def test_near_duplicate_statements_share_a_group():
    from mdanlp.label import near_duplicate_groups

    base = "Operating profit increased by 17% to 35.1 million, reflecting improved trading"
    groups = near_duplicate_groups([base + " in ingredients.", base + " and lower costs.",
                                    "Sales fell."])
    assert groups[0] == groups[1] != groups[2]


def test_unwritable_cache_still_labels(tiny_training, tmp_path, monkeypatch):
    blocker = tmp_path / "not-a-folder"
    blocker.write_text("x")
    monkeypatch.setenv("MDANLP_CACHE_DIR", str(blocker))
    said = []
    out = label_statements([PERF], level="1", progress=said.append)
    assert out.loc[0, "predicted_performance"] != ""
    assert any("could not save" in str(m) for m in said)


def test_cache_key_changes_with_settings(tiny_training, monkeypatch):
    before = cache_dir()
    monkeypatch.setitem(label.LABEL_SETTINGS, "performance", {**label.DEFAULT_SETTINGS, "C": 99})
    assert cache_dir() != before


def test_cells_without_words_get_no_label(tiny_training):
    out = label_statements(["12", "-", pd.NA, PERF], level="1", progress=lambda *_: None)
    assert list(out["predicted_performance"][:3]) == ["", "", ""]
    assert out["confidence_performance"][:3].isna().all()
    assert out.loc[3, "predicted_performance"] != ""


def test_readable_values_use_codebook_wording():
    from mdanlp.label import readable

    assert readable("income_earnings_profit") == "Income/earnings/profit"
    assert readable("non_performance") == "Non-performance"
    assert readable("accounting_technical") == "Accounting/technical"
    assert readable("something_new") == "Something new"


def _no_training(*_args):
    pytest.fail("trained a classifier instead of using the ready-trained one")


def test_pretrained_models_are_used_without_training(tiny_training, tmp_path, monkeypatch):
    folder = tmp_path / "pretrained"
    label.save_pretrained(folder, tasks=["performance"], progress=label._silent)
    monkeypatch.setattr(label, "PRETRAINED_DIR", folder)
    monkeypatch.setenv("MDANLP_CACHE_DIR", str(tmp_path / "empty-cache"))
    monkeypatch.setattr(label, "_fit", _no_training)
    out = label_statements([PERF], level="1", progress=None)
    assert out.loc[0, "predicted_performance"] in {"Performance", "Non-performance"}


def test_pretrained_ignored_for_another_scikit_learn_version(tiny_training, tmp_path, monkeypatch):
    folder = tmp_path / "pretrained"
    label.save_pretrained(folder, tasks=["performance"], progress=label._silent)
    info = json.loads((folder / "label_models.json").read_text())
    (folder / "label_models.json").write_text(json.dumps({**info, "scikit-learn": "0.0.1"}))
    monkeypatch.setattr(label, "PRETRAINED_DIR", folder)
    monkeypatch.setenv("MDANLP_CACHE_DIR", str(tmp_path / "empty-cache"))
    messages = []
    label.get_models(["performance"], progress=messages.append)
    assert any("training the performance classifier" in m for m in messages)


def test_pretrained_ignored_when_training_data_changes(tiny_training, tmp_path, monkeypatch):
    folder = tmp_path / "pretrained"
    label.save_pretrained(folder, tasks=["performance"], progress=label._silent)
    monkeypatch.setattr(label, "PRETRAINED_DIR", folder)
    monkeypatch.setenv("MDANLP_CACHE_DIR", str(tmp_path / "empty-cache"))
    l1 = tiny_training / "training_level1_performance.csv"
    l1.write_text(l1.read_text(encoding="utf-8") + "L1-X,extra sales statement,performance\n",
                  encoding="utf-8")
    messages = []
    label.get_models(["performance"], progress=messages.append)
    assert any("training the performance classifier" in m for m in messages)


def test_retrain_ignores_pretrained(tiny_training, tmp_path, monkeypatch):
    folder = tmp_path / "pretrained"
    label.save_pretrained(folder, tasks=["performance"], progress=label._silent)
    monkeypatch.setattr(label, "PRETRAINED_DIR", folder)
    messages = []
    label.get_models(["performance"], retrain=True, progress=messages.append)
    assert any("training the performance classifier" in m for m in messages)


def test_save_pretrained_pins_library_versions(tiny_training, tmp_path):
    folder = tmp_path / "pretrained"
    label.save_pretrained(folder, tasks=["performance"], progress=label._silent)
    req = (folder / "requirements.txt").read_text()
    assert f"scikit-learn=={sklearn.__version__}" in req
    assert f"imbalanced-learn=={imblearn.__version__}" in req


def _row(**values):
    row = {}
    for task in TASKS:
        row[f"predicted_{task}"] = values.get(task, "")
        row[f"confidence_{task}"] = 0.9 if task in values else float("nan")
    return pd.Series(row)


def test_statement_table_reads_as_questions():
    table = label.statement_table(_row(performance="Performance", attribution="With attribution",
                                       **{t: "X" for t, lvl in TASKS.items() if lvl == 3}))
    assert list(table.columns) == ["Code", "Question", "Answer", "Confidence", "Expected accuracy"]
    assert len(table) == len(TASKS)
    first = table.iloc[0]
    assert first["Code"] == "Level 1"
    assert first["Question"] == "Is this a statement about the company's performance?"
    assert first["Answer"] == "Performance"
    assert first["Confidence"] == 0.9
    assert first["Expected accuracy"] == label.EXPECTED_ACCURACY["performance"]


def test_statement_table_marks_levels_the_chain_skipped():
    table = label.statement_table(_row(performance="Non-performance"))
    assert table.iloc[0]["Answer"] == "Non-performance"
    assert (table.iloc[1:]["Answer"] == "not asked").all()


def test_statement_table_only_has_rows_that_were_run():
    table = label.statement_table(pd.Series({"predicted_performance": "Performance",
                                             "confidence_performance": 0.8}))
    assert list(table["Code"]) == ["Level 1"]
