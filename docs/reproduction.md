# Reproducing Berkin, Aerts & Van Caneghem (2023)

This page compares our re-run of the paper's analysis (`python scripts/reproduce_paper.py`,
full grids, results in [`results/paper_mode/`](results/paper_mode/)) with the published
Tables 5 (levels 1–2) and 6 (level 3). Accuracy and weighted F1 are measured on the 15% test set.

**Summary.**
- Mean absolute difference in accuracy over all 100 cells: **0.035**.
- Cells that differ by more than 0.05: **24** (marked ⚠).
- The SVM is the best model in 55% of the 20 task × setting
  combinations. The paper found the SVM best overall (average accuracy 0.88).

## Why the numbers are not identical

1. **Library versions.** The paper used the 2020 versions of scikit-learn, imbalanced-learn
   and spaCy; this run used the versions in `pyproject.toml`. The tokeniser, the defaults
   and the solvers have changed since then (for example, logistic regression no longer takes
   `multi_class`).
2. **Random seeds.** The original random forests and decision trees had no fixed seed;
   here they use `random_state=0`, so these results are repeatable but differ from any single
   original run.
3. **Intra/inter split for levels 1–2.** The original level 1–2 files do not record the
   setting. It is reconstructed by counting sentences (see `data/README.md`), so the intra
   and inter subsets differ from the paper's 842/428 (level 1) and 778/428 (level 2) statements.
4. **Duplicates.** A few duplicate and conflicting statements were removed when the original
   one-file-per-statement folders were turned into tables (`data/training/import_issues.csv`).
5. **Level 3 sample sizes.** The training folders hold slightly more statements per dimension
   than Table 2 reports (about 1–3%), e.g. 2,565 intra statements for A1 versus 2,545.

**Reading the differences.** 11 of the 24 flagged cells are decision trees, which score clearly *higher* than in 2020 (they are the model most sensitive to seeds and library defaults). Another 7 are levels 1–2 in the inter-sentential setting, where the subset of statements is reconstructed (point 3). Without these, the mean absolute difference is 0.024. The paper's conclusions hold: SVM, logistic regression and random forests perform similarly and well, decision trees trail, and B3 (nature of cause) remains the hardest characteristic.

**Cells that differ by more than 0.05:** Level 1 NB inter (-0.10), Level 1 LR inter (-0.08), Level 1 SVM inter (-0.08), Level 1 RF inter (-0.07), Level 2 NB intra (+0.07), Level 2 NB inter (-0.13), Level 2 LR inter (-0.07), Level 2 SVM inter (-0.06), Level 2 DT inter (+0.06), A1 DT intra (+0.05), A1 DT inter (+0.11), A2 NB inter (-0.08), A2 LR inter (-0.07), A2 DT intra (+0.10), A2 DT inter (+0.11), A4 DT intra (+0.10), A4 DT inter (+0.14), B1 NB inter (+0.05), B1 DT inter (+0.07), B2 DT intra (+0.15), B3 NB intra (-0.06), B3 SVM intra (-0.06), B3 DT inter (+0.09), B4 DT inter (+0.05).

## Results

### Level 1 — Performance vs non-performance

| Model | Intra: paper acc / F1 | Intra: ours acc / F1 | Δ acc | Inter: paper acc / F1 | Inter: ours acc / F1 | Δ acc |
|---|---|---|---|---|---|---|
| NB | 0.80 / 0.80 | 0.80 / 0.80 | +0.00 | 0.92 / 0.92 | 0.82 / 0.82 | -0.10 ⚠ |
| LR | 0.82 / 0.82 | 0.84 / 0.84 | +0.02 | 0.92 / 0.92 | 0.84 / 0.83 | -0.08 ⚠ |
| SVM | 0.84 / 0.84 | 0.84 / 0.84 | -0.00 | 0.92 / 0.92 | 0.84 / 0.84 | -0.08 ⚠ |
| RF | 0.83 / 0.83 | 0.79 / 0.79 | -0.04 | 0.89 / 0.89 | 0.82 / 0.82 | -0.07 ⚠ |
| DT | 0.76 / 0.75 | 0.74 / 0.74 | -0.02 | 0.75 / 0.75 | 0.71 / 0.71 | -0.04 |

n = 780 intra, 481 inter.

### Level 2 — With vs without attribution

| Model | Intra: paper acc / F1 | Intra: ours acc / F1 | Δ acc | Inter: paper acc / F1 | Inter: ours acc / F1 | Δ acc |
|---|---|---|---|---|---|---|
| NB | 0.73 / 0.73 | 0.80 / 0.80 | +0.07 ⚠ | 0.86 / 0.86 | 0.73 / 0.73 | -0.13 ⚠ |
| LR | 0.81 / 0.81 | 0.81 / 0.81 | +0.00 | 0.83 / 0.83 | 0.76 / 0.76 | -0.07 ⚠ |
| SVM | 0.80 / 0.80 | 0.79 / 0.79 | -0.01 | 0.85 / 0.85 | 0.79 / 0.79 | -0.06 ⚠ |
| RF | 0.83 / 0.83 | 0.82 / 0.82 | -0.01 | 0.78 / 0.79 | 0.79 / 0.79 | +0.01 |
| DT | 0.68 / 0.68 | 0.69 / 0.69 | +0.01 | 0.63 / 0.63 | 0.69 / 0.68 | +0.06 ⚠ |

n = 742 intra, 462 inter.

### A1 — Nature of effect

| Model | Intra: paper acc / F1 | Intra: ours acc / F1 | Δ acc | Inter: paper acc / F1 | Inter: ours acc / F1 | Δ acc |
|---|---|---|---|---|---|---|
| NB | 0.88 / 0.88 | 0.87 / 0.87 | -0.01 | 0.91 / 0.91 | 0.91 / 0.91 | +0.00 |
| LR | 0.91 / 0.91 | 0.88 / 0.87 | -0.03 | 0.92 / 0.92 | 0.94 / 0.94 | +0.02 |
| SVM | 0.93 / 0.93 | 0.90 / 0.90 | -0.03 | 0.94 / 0.94 | 0.95 / 0.95 | +0.01 |
| RF | 0.91 / 0.91 | 0.89 / 0.89 | -0.02 | 0.94 / 0.94 | 0.94 / 0.94 | -0.00 |
| DT | 0.77 / 0.77 | 0.82 / 0.82 | +0.05 ⚠ | 0.77 / 0.77 | 0.88 / 0.88 | +0.11 ⚠ |

n = 2,565 intra, 2,087 inter.

### A2 — Valence of effect

| Model | Intra: paper acc / F1 | Intra: ours acc / F1 | Δ acc | Inter: paper acc / F1 | Inter: ours acc / F1 | Δ acc |
|---|---|---|---|---|---|---|
| NB | 0.87 / 0.87 | 0.85 / 0.85 | -0.02 | 0.90 / 0.90 | 0.82 / 0.82 | -0.08 ⚠ |
| LR | 0.85 / 0.85 | 0.82 / 0.82 | -0.03 | 0.87 / 0.87 | 0.80 / 0.80 | -0.07 ⚠ |
| SVM | 0.89 / 0.89 | 0.85 / 0.85 | -0.04 | 0.92 / 0.92 | 0.88 / 0.87 | -0.04 |
| RF | 0.85 / 0.85 | 0.84 / 0.83 | -0.01 | 0.89 / 0.89 | 0.86 / 0.86 | -0.03 |
| DT | 0.68 / 0.67 | 0.78 / 0.77 | +0.10 ⚠ | 0.73 / 0.72 | 0.84 / 0.84 | +0.11 ⚠ |

n = 2,575 intra, 2,088 inter.

### A3 — Effect quantitative/qualitative

| Model | Intra: paper acc / F1 | Intra: ours acc / F1 | Δ acc | Inter: paper acc / F1 | Inter: ours acc / F1 | Δ acc |
|---|---|---|---|---|---|---|
| NB | 0.84 / 0.84 | 0.87 / 0.87 | +0.03 | 0.92 / 0.92 | 0.94 / 0.94 | +0.02 |
| LR | 0.84 / 0.83 | 0.84 / 0.84 | +0.00 | 0.93 / 0.92 | 0.93 / 0.93 | +0.00 |
| SVM | 0.88 / 0.88 | 0.90 / 0.90 | +0.02 | 0.91 / 0.91 | 0.94 / 0.94 | +0.03 |
| RF | 0.85 / 0.84 | 0.86 / 0.86 | +0.01 | 0.92 / 0.93 | 0.93 / 0.93 | +0.01 |
| DT | 0.73 / 0.72 | 0.78 / 0.78 | +0.05 | 0.82 / 0.82 | 0.84 / 0.84 | +0.02 |

n = 2,556 intra, 2,045 inter.

### A4 — Level of effect

| Model | Intra: paper acc / F1 | Intra: ours acc / F1 | Δ acc | Inter: paper acc / F1 | Inter: ours acc / F1 | Δ acc |
|---|---|---|---|---|---|---|
| NB | 0.88 / 0.88 | 0.89 / 0.89 | +0.01 | 0.89 / 0.89 | 0.90 / 0.90 | +0.01 |
| LR | 0.85 / 0.84 | 0.81 / 0.81 | -0.04 | 0.90 / 0.90 | 0.86 / 0.86 | -0.04 |
| SVM | 0.89 / 0.89 | 0.88 / 0.88 | -0.01 | 0.93 / 0.93 | 0.93 / 0.93 | -0.00 |
| RF | 0.84 / 0.84 | 0.82 / 0.81 | -0.02 | 0.88 / 0.88 | 0.88 / 0.88 | +0.00 |
| DT | 0.64 / 0.62 | 0.74 / 0.74 | +0.10 ⚠ | 0.69 / 0.67 | 0.83 / 0.83 | +0.14 ⚠ |

n = 2,572 intra, 2,081 inter.

### B1 — Direction of cause-effect

| Model | Intra: paper acc / F1 | Intra: ours acc / F1 | Δ acc | Inter: paper acc / F1 | Inter: ours acc / F1 | Δ acc |
|---|---|---|---|---|---|---|
| NB | 0.86 / 0.86 | 0.88 / 0.88 | +0.02 | 0.82 / 0.81 | 0.87 / 0.85 | +0.05 ⚠ |
| LR | 0.94 / 0.94 | 0.92 / 0.92 | -0.02 | 0.85 / 0.83 | 0.89 / 0.88 | +0.04 |
| SVM | 0.94 / 0.94 | 0.92 / 0.92 | -0.02 | 0.85 / 0.84 | 0.88 / 0.87 | +0.03 |
| RF | 0.93 / 0.92 | 0.94 / 0.93 | +0.01 | 0.88 / 0.85 | 0.91 / 0.90 | +0.03 |
| DT | 0.92 / 0.92 | 0.94 / 0.93 | +0.02 | 0.81 / 0.80 | 0.88 / 0.87 | +0.07 ⚠ |

n = 2,565 intra, 2,082 inter.

### B2 — Cause quantitative/qualitative

| Model | Intra: paper acc / F1 | Intra: ours acc / F1 | Δ acc | Inter: paper acc / F1 | Inter: ours acc / F1 | Δ acc |
|---|---|---|---|---|---|---|
| NB | 0.88 / 0.87 | 0.91 / 0.90 | +0.03 | 0.82 / 0.79 | 0.81 / 0.79 | -0.01 |
| LR | 0.89 / 0.89 | 0.91 / 0.89 | +0.02 | 0.79 / 0.72 | 0.79 / 0.73 | +0.00 |
| SVM | 0.88 / 0.87 | 0.91 / 0.89 | +0.03 | 0.85 / 0.83 | 0.85 / 0.83 | -0.00 |
| RF | 0.90 / 0.89 | 0.91 / 0.90 | +0.01 | 0.81 / 0.75 | 0.84 / 0.80 | +0.03 |
| DT | 0.73 / 0.76 | 0.88 / 0.86 | +0.15 ⚠ | 0.81 / 0.78 | 0.79 / 0.74 | -0.02 |

n = 2,419 intra, 1,815 inter.

### B3 — Nature of cause

| Model | Intra: paper acc / F1 | Intra: ours acc / F1 | Δ acc | Inter: paper acc / F1 | Inter: ours acc / F1 | Δ acc |
|---|---|---|---|---|---|---|
| NB | 0.79 / 0.79 | 0.73 / 0.73 | -0.06 ⚠ | 0.74 / 0.74 | 0.69 / 0.69 | -0.05 |
| LR | 0.81 / 0.80 | 0.77 / 0.74 | -0.04 | 0.74 / 0.74 | 0.73 / 0.73 | -0.01 |
| SVM | 0.82 / 0.82 | 0.76 / 0.76 | -0.06 ⚠ | 0.76 / 0.76 | 0.74 / 0.74 | -0.02 |
| RF | 0.80 / 0.79 | 0.76 / 0.73 | -0.04 | 0.74 / 0.74 | 0.70 / 0.69 | -0.04 |
| DT | 0.71 / 0.67 | 0.70 / 0.68 | -0.01 | 0.59 / 0.58 | 0.68 / 0.67 | +0.09 ⚠ |

n = 2,522 intra, 2,028 inter.

### B4 — Locus of causality

| Model | Intra: paper acc / F1 | Intra: ours acc / F1 | Δ acc | Inter: paper acc / F1 | Inter: ours acc / F1 | Δ acc |
|---|---|---|---|---|---|---|
| NB | 0.84 / 0.83 | 0.81 / 0.79 | -0.03 | 0.81 / 0.79 | 0.84 / 0.81 | +0.03 |
| LR | 0.83 / 0.80 | 0.80 / 0.76 | -0.03 | 0.83 / 0.79 | 0.81 / 0.75 | -0.02 |
| SVM | 0.85 / 0.83 | 0.82 / 0.80 | -0.03 | 0.85 / 0.83 | 0.85 / 0.82 | -0.00 |
| RF | 0.83 / 0.82 | 0.82 / 0.80 | -0.01 | 0.83 / 0.81 | 0.83 / 0.81 | -0.00 |
| DT | 0.78 / 0.72 | 0.80 / 0.78 | +0.02 | 0.78 / 0.68 | 0.83 / 0.81 | +0.05 ⚠ |

n = 2,567 intra, 2,088 inter.
