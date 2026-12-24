from mdanlp.preprocess import (
    clean_text,
    count_sentences,
    paper_tokenize,
    setting_from_sentences,
)


def test_clean_text_removes_pdf_artefacts_and_joins_lines():
    assert clean_text("Rev(cid:3)enue in-\ncreased\n\n by 5%") == "Revenue increased by 5%"


def test_clean_text_normalises_curly_quotes():
    assert clean_text("\u201cgood\u201d year\u2019s") == "\"good\" year's"


def test_paper_tokenize_stems_and_drops_stopwords_punct_numbers():
    assert paper_tokenize("Revenues increased significantly due to higher sales.") == (
        "revenu increas significantli higher sale")
    assert paper_tokenize("Profit was 12 million in 2003.") == "profit"  # spaCy marks "million" as like_num


def test_sentence_count_decides_intra_or_inter():
    assert count_sentences("Sales rose. This was due to price.") == 2
    assert setting_from_sentences("Sales rose because prices went up.") == "intra"
    assert setting_from_sentences("Sales rose. This was due to price.") == "inter"


def test_paper_tokenize_many_matches_single_calls():
    from mdanlp.preprocess import paper_tokenize_many

    texts = ["Revenues increased significantly.", "Costs fell by 5%.", ""]
    assert paper_tokenize_many(texts) == [paper_tokenize(t) for t in texts]
