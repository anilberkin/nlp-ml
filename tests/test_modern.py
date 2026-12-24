import random

import pytest

pytest.importorskip("transformers")

from mdanlp.modern import train_transformer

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
