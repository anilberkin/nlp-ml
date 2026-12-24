"""Exploratory topic modeling of MD&A documents (LDA).

This analysis was explored in the original project but never published; it is offered as a
tool, not as a replication. The number of topics k is chosen from a grid by perplexity and by
topic coherence (UMass and C_v), which is the more meaningful criterion for people.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from nltk.stem.porter import PorterStemmer
from sklearn.decomposition import LatentDirichletAllocation
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, CountVectorizer

from mdanlp.preprocess import clean_text

K_GRID = (2, 4, 6, 10, 20, 50)
N_TOP_WORDS = 15
_WORD = re.compile(r"[a-z][a-z'-]+")
_STEMMER = PorterStemmer()


@dataclass
class LdaResult:
    model: LatentDirichletAllocation
    vectorizer: CountVectorizer
    doc_topic: np.ndarray
    dtm: object  # sparse document-term matrix


def tokenize_for_topics(text: str) -> list[str]:
    """Lower-case words only (no numbers), English stop words removed, Porter-stemmed."""
    words = _WORD.findall(clean_text(text).lower())
    return [_STEMMER.stem(w) for w in words if w not in ENGLISH_STOP_WORDS and len(w) > 2]


class NoVocabularyError(ValueError):
    """The documents contain no words left after cleaning, so no topics can be fitted."""


def _vectorizer(n_docs: int) -> CountVectorizer:
    # Pruning rare and very common words only makes sense for a reasonably large corpus.
    small = n_docs < 20
    return CountVectorizer(analyzer=lambda doc: doc, min_df=1 if small else 2,
                           max_df=1.0 if small else 0.95)


def _fit_counts(tokens: list[list[str]]):
    vec = _vectorizer(len(tokens))
    try:
        return vec, vec.fit_transform(tokens)
    except ValueError as exc:  # "empty vocabulary" / "no terms remain"
        raise NoVocabularyError(
            "no usable words in the documents after cleaning (are the .txt files empty or"
            " not English?)") from exc


def fit_lda(docs: list[str] | list[list[str]], k: int, random_state: int = 1) -> LdaResult:
    tokens = [d if isinstance(d, list) else tokenize_for_topics(d) for d in docs]
    vec, dtm = _fit_counts(tokens)
    lda = LatentDirichletAllocation(n_components=k, max_iter=10, learning_method="online",
                                    random_state=random_state)
    doc_topic = lda.fit_transform(dtm)
    doc_topic = doc_topic / doc_topic.sum(axis=1, keepdims=True)
    return LdaResult(lda, vec, doc_topic, dtm)


def top_words(res: LdaResult, n: int = N_TOP_WORDS) -> list[list[str]]:
    vocab = res.vectorizer.get_feature_names_out()
    return [[vocab[i] for i in comp.argsort()[::-1][:n]] for comp in res.model.components_]


def _coherence(topics: list[list[str]], tokens: list[list[str]]) -> tuple[float, float]:
    from gensim.corpora import Dictionary
    from gensim.models.coherencemodel import CoherenceModel

    dictionary = Dictionary(tokens)
    bow = [dictionary.doc2bow(t) for t in tokens]
    umass = CoherenceModel(topics=topics, corpus=bow, dictionary=dictionary,
                           coherence="u_mass").get_coherence()
    cv = CoherenceModel(topics=topics, texts=tokens, dictionary=dictionary,
                        coherence="c_v", processes=1).get_coherence()
    return float(umass), float(cv)


def select_k(docs: list[str], k_grid=K_GRID) -> pd.DataFrame:
    tokens = [tokenize_for_topics(d) for d in docs]
    rows = []
    for k in k_grid:
        res = fit_lda(tokens, k)
        umass, cv = _coherence(top_words(res, 10), tokens)
        rows.append({"k": k, "log_perplexity": float(np.log(res.model.perplexity(res.dtm))),
                     "coherence_umass": umass, "coherence_cv": cv})
    return pd.DataFrame(rows)


def _plot_k(df: pd.DataFrame, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.5))
    axes[0].plot(df["k"], df["coherence_cv"], marker="o")
    axes[0].set(title="Topic coherence (C_v, higher is better)", xlabel="number of topics k")
    axes[1].plot(df["k"], df["log_perplexity"], marker="o", color="grey")
    axes[1].set(title="log perplexity (lower is better)", xlabel="number of topics k")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _pcoa_real(topic_term_dists):
    """pyLDAvis' PCoA layout, keeping the real part (it can return complex values for small k)."""
    from pyLDAvis._prepare import js_PCoA

    return np.real(js_PCoA(topic_term_dists))


def run_topics(corpus: pd.DataFrame, k: int | None = None, k_grid=K_GRID,
               out_dir: Path = Path("outputs/topics")) -> dict[str, Path]:
    """Fit LDA on ``corpus`` (columns doc_id, country, industry, company, text) and write
    the k selection (if ``k`` is None), top words, document-topic shares, topic shares by
    country and industry, and an interactive pyLDAvis page."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}
    if k is None:
        sel = select_k(corpus["text"].tolist(), k_grid)
        paths["k_selection"] = out_dir / "k_selection.csv"
        sel.to_csv(paths["k_selection"], index=False)
        _plot_k(sel, out_dir / "k_selection.png")
        k = int(sel.loc[sel["coherence_cv"].idxmax(), "k"])
        print(f"chose k={k} (highest C_v coherence)")
    res = fit_lda(corpus["text"].tolist(), k)

    paths["top_words"] = out_dir / "top_words.csv"
    pd.DataFrame({"topic_id": range(1, k + 1),
                  "top_words": [" ".join(w) for w in top_words(res)]}).to_csv(
        paths["top_words"], index=False)

    shares = pd.DataFrame(res.doc_topic, columns=[f"T{i}" for i in range(1, k + 1)])
    meta = corpus[["doc_id", "country", "industry", "company"]].reset_index(drop=True)
    doc_topics = pd.concat([meta, shares], axis=1)
    paths["doc_topics"] = out_dir / "doc_topics.csv"
    doc_topics.to_csv(paths["doc_topics"], index=False)
    paths["by_group"] = out_dir / "topics_by_country_industry.csv"
    doc_topics.groupby(["country", "industry"])[list(shares.columns)].mean().round(4).to_csv(
        paths["by_group"])

    import pyLDAvis
    import pyLDAvis.lda_model

    vis = pyLDAvis.lda_model.prepare(res.model, res.dtm, res.vectorizer, mds=_pcoa_real,
                                     sort_topics=False)
    paths["ldavis"] = out_dir / "ldavis.html"
    pyLDAvis.save_html(vis, str(paths["ldavis"]))
    return paths
