import numpy as np
import pandas as pd

from mdanlp.topics import fit_lda, run_topics, select_k, tokenize_for_topics

SALES = "sales revenue customers stores growth volumes prices retail demand"
DRUGS = "clinical trial patients drug approval research pipeline molecule therapy"


def _docs():
    rng = np.random.default_rng(0)
    docs = []
    for theme in [SALES] * 6 + [DRUGS] * 6:
        words = theme.split()
        docs.append(" ".join(rng.choice(words, size=40)))
    return docs


def test_tokenize_for_topics_stems_and_drops_stopwords_and_numbers():
    assert tokenize_for_topics("The Sales increased by 12% in 2003 (cid:3).") == ["sale", "increas"]


def test_fit_lda_doc_topic_rows_sum_to_one():
    res = fit_lda(_docs(), k=2)
    assert res.doc_topic.shape == (12, 2)
    assert np.allclose(res.doc_topic.sum(axis=1), 1, atol=1e-6)


def test_select_k_reports_perplexity_and_coherence():
    df = select_k(_docs(), k_grid=(2, 3))
    assert list(df["k"]) == [2, 3]
    assert not df[["log_perplexity", "coherence_umass", "coherence_cv"]].isna().any().any()


def test_run_topics_writes_outputs(tmp_path):
    corpus = pd.DataFrame({"doc_id": [f"d{i}" for i in range(12)],
                           "country": ["uk"] * 6 + ["us"] * 6,
                           "industry": ["retailers"] * 6 + ["biotech"] * 6,
                           "company": [f"c{i}" for i in range(12)], "text": _docs()})
    paths = run_topics(corpus, k=None, k_grid=(2, 3), out_dir=tmp_path)
    for name in ["k_selection.csv", "k_selection.png", "top_words.csv", "doc_topics.csv",
                 "topics_by_country_industry.csv", "ldavis.html"]:
        assert (tmp_path / name).exists(), name
    top = pd.read_csv(tmp_path / "top_words.csv")
    assert list(top.columns) == ["topic_id", "top_words"]
    assert paths["doc_topics"].exists()
