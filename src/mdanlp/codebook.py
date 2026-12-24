"""Coding scheme for attributional statements.

Labels are verbatim from Aerts & Tarca (2010), *Financial performance explanations and
institutional setting*, Accounting and Business Research 40(5), Appendix 2.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

NOT_IN_CODEBOOK = "not in 2010 codebook"


@dataclass(frozen=True)
class Dimension:
    code: str
    slug: str
    name: str
    labels: dict[int, str] = field(default_factory=dict)


_PAST, _PRESENT, _FUTURE = (
    "Past (effect concerns event of preceding fiscal year)",
    "Present (year under review)",
    "Future",
)

DIMENSIONS: dict[str, Dimension] = {
    d.code: d
    for d in [
        Dimension("A01", "effect_nature", "Nature of the effect",
                  {1: "Revenue", 2: "Expenses", 3: "Income/earnings/profit"}),
        Dimension("A02", "effect_valence", "Valence of the effect",
                  {1: "Positive (e.g. increase sales, decrease expenses)",
                   2: "Negative (e.g. decrease sales, increase expenses)",
                   3: "Unchanged/flat"}),
        Dimension("A03", "effect_time", "Time orientation of the effect",
                  {1: _PAST, 2: _PRESENT, 3: _FUTURE}),
        Dimension("A04", "effect_expression",
                  "Effect is expressed in quantitative or qualitative terms",
                  {1: "Quantitative", 2: "Qualitative"}),
        Dimension("A05", "effect_level", "Level of the explained effect",
                  {1: "Division/product/geographic segment", 2: "Company as a whole"}),
        Dimension("B10", "antecedent_explicitness",
                  "Explicitness of the antecedent-consequence relationship",
                  {1: "Explicit", 2: "Implicit",
                   3: "Decomposition (effect = sales, cause = sales)"}),
        Dimension("B11", "antecedent_direction",
                  "Direction of antecedent-consequence relationship",
                  {1: "Same direction", 2: "Opposite direction"}),
        Dimension("B12", "antecedent_time", "Time orientation of antecedent",
                  {1: "Past (effect concerns event of preceding fiscal year)",
                   2: "Present (year under review)", 3: "Future"}),
        Dimension("B13", "antecedent_expression",
                  "Antecedent is expressed in quantitative or qualitative terms",
                  {1: "Quantitative", 2: "Qualitative"}),
        Dimension("B14", "explanation_nature", "Nature of explanation",
                  {1: "Causal explanation", 2: "Accounting-technical explanation"}),
        Dimension("B15", "locus_of_causality", "Locus of causality of antecedent",
                  {1: "Internal cause, explicit reference to management board",
                   2: "Internal cause, explicit reference to segment division in the company",
                   3: "Internal cause with explicit reference to personnel",
                   4: "Other internal causes",
                   5: "External cause; cause is on sector or industry level",
                   6: "External cause; cause is on general economic level",
                   7: "Other external causes"}),
    ]
}

# Level-3 training folders (Berkin et al. 2022): folder name -> (slug, folder class -> label).
# The folder name is the last digit of the codebook code (A4 = A04, B5 = B15).
TRAINING_FOLDERS: dict[str, tuple[str, dict[str, str]]] = {
    "A1": ("effect_nature", {"1": "revenue", "2": "expenses", "3": "income_earnings_profit"}),
    "A2": ("effect_valence", {"1": "positive", "2": "negative", "3": "unchanged"}),
    "A4": ("effect_expression", {"1": "quantitative", "2": "qualitative"}),
    "A5": ("effect_level", {"1": "segment", "2": "company_as_a_whole"}),
    "B1": ("antecedent_direction", {"1": "same_direction", "2": "opposite_direction"}),
    "B3": ("antecedent_expression", {"1": "quantitative", "2": "qualitative"}),
    "B4": ("explanation_nature", {"1": "causal", "2": "accounting_technical"}),
    "B5": ("locus_of_causality", {"1": "internal", "2": "external"}),
}

# Paper (Berkin et al. 2022, Tables 2 and 6) label -> slug.
PAPER_TARGETS: dict[str, str] = {
    "A1": "effect_nature",
    "A2": "effect_valence",
    "A3": "effect_expression",
    "A4": "effect_level",
    "B1": "antecedent_direction",
    "B2": "antecedent_expression",
    "B3": "explanation_nature",
    "B4": "locus_of_causality",
}

# Class merges the paper applied before training.
PAPER_MERGES: dict[str, dict[str, str]] = {
    "effect_valence": {"negative": "negative_or_unchanged", "unchanged": "negative_or_unchanged"},
}

COUNTRIES = {"AUS": "Australia", "CAN": "Canada", "UK": "United Kingdom", "US": "United States"}
INDUSTRIES = {
    "B": "Biotech",
    "BM": "Building materials",
    "FP": "Food processors",
    "P": "Pharmaceuticals",
    "R": "Retailers",
}
SECTIONS = {
    "RO": "Review of operations",
    "MD&A": "Management discussion and analysis",
    "MDR": "Managing director's report",
    "FR": "Financial review",
    "CR": "Chairman's review",
    "DR": "Directors' report",
}


def label_for(code: str, value: int | None) -> str:
    """Readable label for a coded value; flags values that the 2010 codebook does not define."""
    if value is None or (isinstance(value, float) and value != value) or value is pd.NA:
        return ""
    return DIMENSIONS[code].labels.get(int(value), NOT_IN_CODEBOOK)


def codebook_frame() -> pd.DataFrame:
    rows = [
        (d.code, d.slug, d.name, value, label)
        for d in DIMENSIONS.values()
        for value, label in d.labels.items()
    ]
    return pd.DataFrame(
        rows, columns=["dimension_code", "dimension_slug", "dimension_name", "code", "label"]
    )
