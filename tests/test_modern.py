import random

import pandas as pd
import pytest

pytest.importorskip("transformers")
pytest.importorskip("bertopic")

from mdanlp.modern import run_bertopic, train_transformer  # noqa: E402

pytestmark = pytest.mark.modern

TINY = "hf-internal-testing/tiny-random-RobertaForSequenceClassification"


def test_train_transformer_returns_paper_style_result(tmp_path):
    rng = random.Random(0)
    texts = [" ".join(rng.choices(["sales", "revenue", "growth"], k=5)) for _ in range(20)]
    texts += [" ".join(rng.choices(["costs", "wages", "energy"], k=5)) for _ in range(20)]
    labels = ["revenue"] * 20 + ["expenses"] * 20
    res = train_transformer(texts, labels, model_name=TINY, epochs=1, out_dir=tmp_path)
    assert list(res.results["model"]) == ["transformer"]
    assert 0 <= res.results["accuracy"].iloc[0] <= 1
    assert res.confusion["transformer"].shape == (2, 2)


def test_run_bertopic_writes_outputs(tmp_path):
    rng = random.Random(0)
    themes = ["sales revenue customers stores retail growth demand prices",
              "clinical trial patients drug approval research therapy molecule"]
    docs = [" ".join(rng.choices(themes[i % 2].split(), k=30)) for i in range(30)]
    corpus = pd.DataFrame({"doc_id": [f"d{i}" for i in range(30)], "country": "uk",
                           "industry": "x", "company": [f"c{i}" for i in range(30)],
                           "text": docs})
    paths = run_bertopic(corpus, tmp_path)
    for name in ["top_words.csv", "doc_topics.csv", "coherence.csv", "topics.html"]:
        assert (tmp_path / name).exists(), name
    assert set(paths) >= {"top_words", "doc_topics", "coherence"}
