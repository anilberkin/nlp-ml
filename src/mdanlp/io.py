"""Loaders for the bundled data (and for user data in the same formats)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from mdanlp.codebook import DIMENSIONS
from mdanlp.importing import CONFLICT
from mdanlp.paths import RAW_DIR, TRAINING_DIR
from mdanlp.textio import read_text

__all__ = ["TRAINING_FILES", "load_corpus", "load_raw_statements", "load_training", "read_text"]

RAW_STATEMENTS = RAW_DIR / "Sentence Level Raw Data - MDA.xlsx"
_RAW_COLUMNS = {
    "Nr": "company_nr",
    "Name": "company",
    "ComC": "company_code",
    "CouC": "country_code",
    "SecC": "industry_code",
    "A": "effect_id",
    "B": "antecedent_id",
    "NoB": "n_antecedents",
    "SECT": "report_section_code",
    "A's": "effect_text",
    "B's": "antecedent_text",
    "Sentence level": "sentence_text",
    "Performance w/o attributions": "performance_without_attribution_text",
    "Non-Performance": "non_performance_text",
    "Whole sentence": "whole_sentence_text",
}
TRAINING_FILES = {
    1: "training_level1_performance.csv",
    2: "training_level2_attribution.csv",
    3: "training_level3_characteristics.csv",
}


def load_raw_statements(path: Path = RAW_STATEMENTS) -> pd.DataFrame:
    """The hand-coded attribution statements: one row per effect-antecedent pair."""
    df = pd.read_excel(path, sheet_name="Raw Data")
    df = df.loc[:, [c for c in df.columns if c in _RAW_COLUMNS or c in DIMENSIONS]]
    df = df.rename(columns=_RAW_COLUMNS).dropna(how="all").reset_index(drop=True)
    for col in df.columns:
        if col in DIMENSIONS or col in ("company_nr", "n_antecedents"):
            df[col] = pd.to_numeric(df[col], errors="coerce").astype("Int64")
        else:
            df[col] = df[col].astype("string").str.strip().replace("", pd.NA)
    # Rows without a company code are notes in the coding file (e.g. "... Deleted"), not statements.
    df = df[df["company_code"].notna()].reset_index(drop=True)
    # The effect text is written on one antecedent row of each effect (usually the first):
    # copy it to every row of that effect.
    df["effect_text"] = df.groupby(["company_code", "effect_id"], dropna=False)[
        "effect_text"].transform(lambda s: s.ffill().bfill())
    order = ["company_nr", "company", "company_code", "country_code", "industry_code",
             "effect_id", "antecedent_id", *DIMENSIONS, "n_antecedents", "report_section_code",
             "effect_text", "antecedent_text", "sentence_text",
             "performance_without_attribution_text", "non_performance_text",
             "whole_sentence_text"]
    return df[[c for c in order if c in df.columns]]


def load_corpus(root: Path = RAW_DIR / "mda_sections") -> pd.DataFrame:
    """MD&A documents laid out as ``root/<country>/<industry>/<company>.txt``."""
    root = Path(root)
    rows = []
    for path in sorted(root.rglob("*.txt")):
        rel = path.relative_to(root)
        country, industry = rel.parts[:2] if len(rel.parts) >= 3 else ("", "")
        rows.append({
            "doc_id": rel.with_suffix("").as_posix(),
            "country": country,
            "industry": industry,
            "company": path.stem,
            "text": read_text(path),
        })
    return pd.DataFrame(rows, columns=["doc_id", "country", "industry", "company", "text"])


def load_training(level: int, dimension: str | None = None, setting: str | None = None,
                  root: Path = TRAINING_DIR) -> pd.DataFrame:
    """Training statements with a ``label`` column; conflicting and unlabelled rows are dropped.

    Level 3 needs ``dimension`` (e.g. ``"locus_of_causality"``) and may be filtered by
    ``setting`` (``"intra"`` or ``"inter"``).
    """
    if level not in TRAINING_FILES:
        raise ValueError(f"level must be 1, 2 or 3, got {level!r}")
    if level == 3 and dimension is None:
        raise ValueError("level 3 needs a dimension, e.g. dimension='locus_of_causality'")
    df = pd.read_csv(Path(root) / TRAINING_FILES[level], dtype=str, keep_default_na=False,
                     encoding="utf-8-sig")
    if level == 3:
        if dimension not in df.columns:
            raise ValueError(f"unknown dimension {dimension!r}")
        if setting is not None:
            df = df[df["setting"] == setting]
        df = df.rename(columns={dimension: "label"})[["statement_id", "setting", "text", "label"]]
    df = df[(df["label"] != "") & (df["label"] != CONFLICT)]
    return df.reset_index(drop=True)
