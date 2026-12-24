from mdanlp.codebook import (
    DIMENSIONS,
    PAPER_TARGETS,
    TRAINING_FOLDERS,
    codebook_frame,
    label_for,
)


def test_known_codes_get_appendix_labels():
    assert label_for("A01", 1) == "Revenue"
    assert label_for("B15", 6) == "External cause; cause is on general economic level"


def test_codes_outside_codebook_are_flagged_not_relabelled():
    assert label_for("B13", 3) == "not in 2010 codebook"
    assert label_for("A04", 0) == "not in 2010 codebook"


def test_missing_value_gives_empty_label():
    assert label_for("A01", None) == ""


def test_codebook_frame_has_all_32_codes():
    df = codebook_frame()
    assert len(df) == 32
    assert list(df.columns) == ["dimension_code", "dimension_slug", "dimension_name", "code", "label"]


def test_training_and_paper_slugs_exist_in_codebook():
    slugs = {d.slug for d in DIMENSIONS.values()}
    assert {slug for slug, _ in TRAINING_FOLDERS.values()} <= slugs
    assert set(PAPER_TARGETS.values()) <= slugs
    assert len(PAPER_TARGETS) == 8
