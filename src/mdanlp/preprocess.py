"""Text cleaning and the preprocessing used in Berkin et al. (2022).

Paper preprocessing: spaCy tokenisation; drop stop words, punctuation, whitespace, digits and
number-like tokens; Porter-stem the rest (NLTK). Each step runs once.
"""

from __future__ import annotations

import re
from functools import lru_cache
from typing import Literal

from nltk.stem.porter import PorterStemmer

_CID = re.compile(r"\(cid:\d+\)")
_HYPHEN_BREAK = re.compile(r"(\w)-\s*\n\s*(\w)")
_QUOTES = str.maketrans({"\u201c": '"', "\u201d": '"', "\u2018": "'", "\u2019": "'"})
_STEMMER = PorterStemmer()


@lru_cache(maxsize=1)
def nlp():
    """The spaCy English pipeline (loaded once). Parser kept for sentence splitting."""
    import spacy

    try:
        return spacy.load("en_core_web_sm", disable=["ner", "lemmatizer"])
    except OSError as exc:  # model not downloaded
        raise RuntimeError(
            "spaCy model missing: run  python -m spacy download en_core_web_sm") from exc


def clean_text(text: str) -> str:
    """Remove PDF-extraction artefacts and normalise whitespace and quotes."""
    text = _CID.sub("", text)
    text = _HYPHEN_BREAK.sub(r"\1\2", text)
    text = text.translate(_QUOTES)
    return " ".join(text.split())


def paper_tokenize(text: str) -> str:
    doc = nlp()(text)
    return " ".join(
        _STEMMER.stem(tok.text)
        for tok in doc
        if not (tok.is_stop or tok.is_punct or tok.is_space or tok.is_digit or tok.like_num)
    )


def count_sentences(text: str) -> int:
    return sum(1 for s in nlp()(text).sents if s.text.strip())


def setting_from_sentences(text: str) -> Literal["intra", "inter"]:
    """'intra' if the statement is one sentence, else 'inter' (used for levels 1-2)."""
    return "intra" if count_sentences(text) <= 1 else "inter"


def paper_tokenize_many(texts: list[str], batch_size: int = 256) -> list[str]:
    """``paper_tokenize`` for many texts at once (spaCy ``pipe``; much faster)."""
    return [
        " ".join(_STEMMER.stem(tok.text) for tok in doc
                 if not (tok.is_stop or tok.is_punct or tok.is_space or tok.is_digit
                         or tok.like_num))
        for doc in nlp().pipe(texts, batch_size=batch_size)
    ]
