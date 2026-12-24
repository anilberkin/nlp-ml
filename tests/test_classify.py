import random

import pandas as pd
import pytest

from mdanlp.classify import (
    PAPER_GRIDS,
    QUICK_GRIDS,
    build_pipeline,
    imbalance_ratio,
    run_paper,
    run_task,
)

WORDS = {
    "revenue": ["sales", "revenue", "turnover", "customers", "volumes", "prices"],
    "expenses": ["costs", "expenses", "wages", "rent", "energy", "freight"],
    "income": ["profit", "earnings", "margin", "income", "result", "loss"],
}


def _texts(n_per_class: dict[str, int], seed=0):
    rng = random.Random(seed)
    texts, labels = [], []
    for label, n in n_per_class.items():
        for _ in range(n):
            texts.append(" ".join(rng.choices(WORDS[label], k=6) + ["increased", "year"]))
            labels.append(label)
    return texts, labels


def test_paper_grids_match_the_paper_footnotes():
    assert PAPER_GRIDS["svm"][1]["clf__C"] == [1, 8, 12, 64]
    assert PAPER_GRIDS["svm"][1]["clf__kernel"] == ["linear", "rbf"]
    assert PAPER_GRIDS["nb"][1]["clf__alpha"] == [0.01, 0.1, 1.0]
    assert PAPER_GRIDS["rf"][1]["clf__n_estimators"] == [10, 100, 1000]
    assert PAPER_GRIDS["dt"][1]["clf__min_samples_leaf"] == [0.04, 0.06, 0.08, 1]
    assert PAPER_GRIDS["lr"][1]["clf__solver"] == ["lbfgs", "newton-cg", "sag", "saga"]
    assert set(PAPER_GRIDS) == set(QUICK_GRIDS) == {"nb", "lr", "svm", "rf", "dt"}


def test_imbalance_ratio_and_smote_threshold():
    assert imbalance_ratio(["a"] * 9 + ["b"] * 2) == 4.5
    assert "smote" not in build_pipeline("nb", use_smote=False).named_steps
    assert "smote" in build_pipeline("nb", use_smote=True).named_steps


def test_run_task_multiclass_gives_one_row_per_model_and_square_confusion():
    texts, labels = _texts({"revenue": 20, "expenses": 20, "income": 20})
    res = run_task(texts, labels, models=["nb", "dt"], cv=3, preprocess=False, quick=True,
                   n_jobs=1)
    assert list(res.results["model"]) == ["nb", "dt"]
    assert res.results["accuracy"].between(0, 1).all()
    assert res.confusion["nb"].shape == (3, 3)
    assert not res.results["smote"].any()


def test_smote_not_used_at_exactly_4_5():
    texts, labels = _texts({"revenue": 45, "expenses": 10})
    res = run_task(texts, labels, models=["nb"], cv=3, preprocess=False, quick=True, n_jobs=1)
    assert not res.results["smote"].iloc[0]


def test_smote_used_above_4_5_for_binary():
    texts, labels = _texts({"revenue": 50, "expenses": 10})
    res = run_task(texts, labels, models=["nb"], cv=3, preprocess=False, quick=True, n_jobs=1)
    assert res.results["smote"].iloc[0]
    assert res.results["cv_accuracy"].notna().all()  # SMOTE must not fail inside small folds


def test_small_class_reduces_cv_with_warning():
    texts, labels = _texts({"revenue": 30, "expenses": 30, "income": 4})
    with pytest.warns(UserWarning, match="cv"):
        res = run_task(texts, labels, models=["nb"], cv=10, preprocess=False, quick=True,
                       n_jobs=1)
    assert len(res.results) == 1


def test_run_paper_writes_results_for_each_level(tmp_path):
    root = tmp_path / "training"
    root.mkdir()
    texts, labels = _texts({"revenue": 15, "expenses": 15})
    pd.DataFrame({"statement_id": range(30), "text": texts,
                  "label": ["performance" if lab == "revenue" else "non_performance"
                            for lab in labels]}).to_csv(
        root / "training_level1_performance.csv", index=False)
    l3 = pd.DataFrame({"statement_id": range(30), "setting": "intra", "text": texts,
                       "effect_nature": labels, "effect_valence": ""})
    for slug in ["effect_expression", "effect_level", "antecedent_direction",
                 "antecedent_expression", "explanation_nature", "locus_of_causality"]:
        l3[slug] = ""
    l3.to_csv(root / "training_level3_characteristics.csv", index=False)
    out = tmp_path / "out"
    df = run_paper(levels=(1, 3), settings=("intra",), out_dir=out, models=["nb"], quick=True,
                   training_root=root, n_jobs=1, preprocess=False)
    assert set(df["task"]) == {"Level 1", "A1"}
    assert (out / "results.csv").exists() and (out / "results_table.md").exists()
    assert any((out / "confusion").iterdir())
