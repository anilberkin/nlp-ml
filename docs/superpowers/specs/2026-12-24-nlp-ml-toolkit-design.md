# Design: turning `nlp-ml` into a usable research toolkit

Date: 2026-12-24 · Status: draft for approval

## 1. Intent and why

`anilberkin/nlp-ml` is the repository cited in:

- Berkin, A., Aerts, W., & Van Caneghem, T. (2022). *Feasibility analysis of machine learning for performance-related attributional statements.* International Journal of Accounting Information Systems, 47, 100597. https://doi.org/10.1016/j.accinf.2022.100597

It builds on the coding scheme and sample of:

- Aerts, W., & Tarca, A. (2010). *Financial performance explanations and institutional setting.* Accounting and Business Research, 40(5), 421–450. https://doi.org/10.1080/00014788.2010.9995322

Today the repo (and its sibling `anilberkin/TopicModeling`) contains exploratory notebooks
written ~2020 that cannot be run by anyone else: hardcoded `/Users/aberkin/...` paths,
input folders that are not in the repo, no dependency list, APIs removed from current
libraries, no documentation of the data. Readers of the paper who follow the link find
nothing they can use.

**Goal:** make the link in the paper lead to something an external researcher can install,
understand and run in under 30 minutes: the data (MD&A corpus + hand-coded attribution
statements + codebook), a faithful re-implementation of the paper's methods, and optional
modern methods on the same data. A Claude skill that guides researchers through the toolkit
follows as a separate, later phase.

**Audience:** accounting/finance researchers with basic-to-moderate Python; some will only
open the Excel file.

## 2. Goals, non-goals, anti-goals

Goals
- One repo (`nlp-ml`) holding everything; `TopicModeling` merged in and later archived with a pointer.
- Public, well-documented data: 180 MD&A texts and the coded statements, in a user-friendly Excel + CSV with a codebook.
- "Paper mode": clean, tested code that reproduces the paper's pipelines (TF-IDF + NB/LR/RF/DT with grid search and 10-fold CV; sklearn LDA topic modeling).
- "Modern mode" (optional extra): transformer classifier, BERTopic, topic coherence.
- Simple CLI + example notebooks + README that walks a newcomer end to end.
- Reusable on the user's *own* reports (PDF → text → topics / classification).

Non-goals
- Not a general-purpose NLP library; scope is financial-narrative attribution analysis.
- No web app / GUI.
- No re-coding or correction of the original hand coding (anomalies are flagged, not fixed).
- Claude skill is out of scope for this design (next phase).

Anti-goals (failure even if it "works")
- Numbers that silently differ from the paper with no explanation.
- An install that requires PyTorch/GPUs just to run the basic pipeline.
- Publishing the copyrighted Aerts & Tarca PDF or any personal/working files.
- Losing the original repo history or the citable URL.

## 3. Inputs (what exists)

| Source | Location | Content |
|---|---|---|
| Old notebooks | `nlp-ml/ML_Comparison.ipynb`, `Pdf to Text Converter.ipynb`, `pdf_to_text`; `TopicModeling/Topic Modelling.ipynb` | Original code |
| Coded statements | `nlp-ml/Sentence Level Raw Data - MDA.xlsx` (sheet 2) | 5,400 rows, one per antecedent (B) linked to an effect (A); 173 companies; cols: Nr, Name, ComC, CouC, SecC, A, B, A01–A05, B10–B15, NoB, SECT, A's (effect text), B's (antecedent text), Sentence level, Performance w/o attributions (56 rows), Non-Performance (58), Whole sentence (266) |
| Original coding file | author archive `original coding file (.xls)` | Same "ALL COMPANIES" sheet as the .xlsx (5,401 rows); "Performance without attribution" column holds flags like `PWOA`; no codebook |
| MD&A corpus | author archive `MDA Sections/` | 180 .txt, 10 MB, `Country/Industry/Company.txt`; 4 countries (AUS 40, CAN 35, UK 54, US 51) × 5 industries |
| Codebook | Aerts & Tarca (2010), Appendix 2 | A01–A05, B10–B15 value labels (transcribed below) |

Known data quirks: codes outside the 2010 codebook — some too frequent to be typos (B13=3: 495 rows, B14=3: 138, A04=3: 109, A03=4: 27) and some rare (3 all-zero rows, A04=4: 5, A05=3: 4, B11=3: 3, B14=4: 3); coded data covers 173 companies vs 180 corpus texts; the `.xls` coding file is the same sheet as the `.xlsx` (5,401 vs 5,400 rows, no codebook) — the `.xlsx` is the source, the one-row difference to be checked; trailing spaces (`"CAN "`, `"P "`); `£` mis-encoded; `(cid:NN)` PDF artefacts in texts; inconsistent folder names (`Building MAts`, `UK-Biotech`, `Pharmaceutical`), one nested folder (`UK-Biotech/Protherics`).

### What the 2022 paper did (from the published article, IJAIS 48 (2023) 100597)

Three-level hierarchical classification, each run separately for **intra-sentential** (effect and antecedent in one sentence) and **inter-sentential** (adjacent two-sentence window) statements; 85/15 train–test split; GridSearchCV with 10-fold CV; TF-IDF with unigrams+bigrams, Porter stemming, stop-word removal (spaCy segmentation, NLTK stemmer); five classifiers **NB, LR, SVM (rbf/linear), RF, DT**; metrics accuracy, F1, wall time; SMOTE to 2:1 when imbalance ratio > 4.5:1 (intra B1, intra B2, inter A3, inter B1).

| Level | Task | Intra n | Inter n | Data source |
|---|---|---|---|---|
| 1 | Performance vs non-performance | 842 (421/421) | 428 (214/214) | `PNP/Per` (626 files) + `PNP/Nonper` (638) — found, author archive `PNP` |
| 2 | With vs without attribution | 778 (389/389) | 428 (214/214) | `att_stat/wa` (603) + `att_stat/woa` (603) = 1,206 — exact match; author archive `att_stat` |

Levels 1–2 folders mix intra and inter statements (PNP: 626 + 638 = 1,264 vs paper 1,270). The intra/inter split for these levels is reconstructed by sentence count (spaCy: 1 sentence = intra, 2+ = inter) and documented as reconstructed.
| 3 | 8 characteristics (below) | 2,545 | 2,040 | `Training Data/Intra/` and `Training Data/Inter/` (author archive, 36,682 one-statement .txt files, `<Set>/<Dim>/<Class>/SheetN.txt`) |

Level-3 folder ↔ paper ↔ codebook mapping (verified by class counts, e.g. Intra A4: 1630/928 vs paper A3 1623/922; Intra B5: 1960/612 vs paper B4 1947/598):
`A1`→A1→A01 · `A2`→A2→A02 (folder keeps class 3 "unchanged"; paper merged 2+3) · `A4`→A3→A04 · `A5`→A4→A05 · `B1`→B1→B11 · `B3`→B2→B13 · `B4`→B3→B14 · `B5`→B4→B15 (1 internal, 2 external). Folder totals are within ~1–3% of the paper's n (a handful of exact duplicates, ≤2 per class). `Inter/A2/3` = 29 files (an earlier Drive download had silently dropped 19; the Training Data zip is the complete source).

Level-3 targets (paper label → Excel column, binarisation):
A1 nature of effect → A01 (3 classes) · A2 valence → A02 (positive vs negative/unchanged) · A3 quant/qual → A04 · A4 level → A05 · B1 direction → B11 · B2 quant/qual → B13 · B3 nature of cause → B14 · B4 locus → B15 (internal 1–4 vs external 5–7). A03, B10, B12 were not used as targets.

Reported results: Table 5 (levels 1–2), Table 6 (level 3), Table 7 (confusion counts); SVM best overall (~0.88 average). Topic modeling was **not** published — it is an exploratory feature, not a replication target.

**Constraint:** footnote 21 of the paper links to `https://github.com/anilberkin/nlp-ml/blob/main/ML_Comparison.ipynb`. That file must stay at that path on `main` (kept unchanged, with a banner cell/README note pointing to the new code).

### Codebook (Appendix 2, Aerts & Tarca 2010)

A. Outcome/effect — A01 nature (1 revenue, 2 expenses, 3 income/earnings/profit); A02 valence (1 positive, 2 negative, 3 unchanged/flat); A03 time (1 past, 2 present, 3 future); A04 expression (1 quantitative, 2 qualitative); A05 level (1 division/product/geographic segment, 2 company as a whole).

B. Antecedent — B10 explicitness (1 explicit, 2 implicit, 3 decomposition); B11 direction (1 same, 2 opposite); B12 time (1 past, 2 present, 3 future); B13 expression (1 quantitative, 2 qualitative); B14 nature (1 causal, 2 accounting-technical); B15 locus (1 internal–management board, 2 internal–segment/division, 3 internal–personnel, 4 other internal, 5 external–sector/industry, 6 external–general economy, 7 other external).

SECT (report section, inferred — to confirm): RO review of operations, MD&A, MDR managing director's report, FR financial review, CR chairman's review, SR, DR directors' report, FAQ.

## 4. Approaches considered

- **A. Faithful replication only.** Small, stable, easy to verify against the paper; looks dated.
- **B. Replication + optional modern methods (chosen).** Paper mode by default, modern extras opt-in. More useful and citable; heavier optional deps, more maintenance.
- **C. Data-first.** Dataset + one notebook; least code; less useful as a tool.

User picked **B** on 2026-12-24.

## 5. Decided parts of the how

- **Home repo:** `anilberkin/nlp-ml` (the URL in the paper). Work happens on a branch, merged to `main` after review. `TopicModeling` notebook is moved into `nlp-ml` (under `legacy/`); the `TopicModeling` GitHub repo gets a README pointer and is archived — only after the user confirms.
- **Data publication:** all 180 MD&A texts and the coded statements go public (user confirmed: public annual reports). The Aerts & Tarca PDF is *not* committed; cited by DOI.
- **Public Excel:** a new, user-friendly workbook in addition to the raw one (see §6.2).
- **Methods:** paper mode + modern mode (approach B).

## 6. Design

### 6.1 Repository layout

```
nlp-ml/
├── README.md                 # what/why, quickstart, data overview, how to cite
├── CITATION.cff
├── LICENSE                   # code (MIT)  — see §8
├── DATA_LICENSE.md           # data terms  — see §8
├── pyproject.toml            # package `mdanlp`; extras: [modern], [dev]
├── data/
│   ├── raw/
│   │   ├── Sentence Level Raw Data - MDA.xlsx   # original, untouched
│   │   └── mda_sections/<Country>/<Industry>/<Company>.txt  # original texts, untouched
│   ├── processed/
│   │   ├── attribution_statements.xlsx   # user-friendly workbook (§6.2)
│   │   ├── attribution_statements.csv
│   │   ├── mda_corpus.csv                # one row per document: id, company, country, industry, path, n_words, cleaned text
│   │   └── codebook.csv
│   └── README.md             # data dictionary, provenance, quirks
├── src/mdanlp/
│   ├── io.py                 # load corpus / statements (paths relative to repo or user-supplied)
│   ├── pdf.py                # PDF → text (pdfminer.six), batch + single file
│   ├── preprocess.py         # cleaning (cid artefacts, encoding, hyphen/line joins), tokenise, stem/lemmatise options
│   ├── codebook.py           # code ↔ label maps, validation
│   ├── topics.py             # paper LDA (sklearn) + coherence; BERTopic in modern mode
│   ├── classify.py           # paper grid-search models; transformer model in modern mode
│   ├── build_data.py         # regenerates data/processed/* from data/raw/*
│   └── cli.py                # `mdanlp ...` entry point
├── notebooks/
│   ├── 01_explore_data.ipynb
│   ├── 02_topic_modeling.ipynb
│   ├── 03_classification_paper.ipynb
│   └── 04_modern_methods.ipynb
├── ML_Comparison.ipynb       # STAYS HERE unchanged (cited in the paper); README notes it is the original
├── legacy/                   # other original notebooks (PDF converter, TopicModeling notebook), unchanged
├── tests/                    # pytest, tiny fixtures, no network
└── .github/workflows/ci.yml  # lint + tests on push
```

### 6.2 User-friendly Excel (`attribution_statements.xlsx`)

Sheets:
1. **README** — what the data is, source papers, how rows are structured (one row = one effect–antecedent pair), license, how to cite.
2. **Statements** — one row per antecedent. Readable headers (`statement_id`, `company`, `company_code`, `country`, `industry`, `report_section`, `effect_id`, `antecedent_id`, `effect_text`, `antecedent_text`, `sentence_text`, `n_antecedents`), then for each dimension both the code and the label (`effect_nature_code`, `effect_nature` = "Revenue", …). Country/industry expanded to full names, whitespace trimmed, encoding fixed. Frozen header, filters on, sensible column widths.
3. **Codebook** — dimension, code, label, description (from Appendix 2).
4. **Companies** — company code, name, country, industry, number of statements, whether a corpus text exists.
5. **Data issues** — rows whose codes fall outside the codebook, listed with what was found (not altered in Statements; label shown as "not in codebook").

Same content as CSV for programmatic use. Generated by `build_data.py`, never edited by hand.

### 6.3 Paper mode

- *Preprocessing* mirrors the notebooks (spaCy sentence split, Porter stemming, drop punctuation/space/digits/numbers, English stop words) but fixed so each step runs once.
- *Topic modeling (exploratory, unpublished — documented as such):* CountVectorizer + sklearn `LatentDirichletAllocation` (online, `random_state=1`), choose k from a grid by perplexity **and** report UMass/C_v coherence; outputs: top words per topic CSV, document–topic matrix CSV (with country/industry columns), pyLDAvis HTML (`pyLDAvis.lda_model`).
- *Classification:* imblearn Pipeline (TF-IDF uni+bigrams → SMOTE to 2:1 when IR > 4.5 → model), five models NB/LR/SVM/RF/DT with the paper's grids, 85/15 split `random_state=3561`, 10-fold CV, intra and inter settings; outputs accuracy, F1, wall time, classification report, confusion matrix, and a results table in the layout of the paper's Tables 5–6.
- *Reproduction claim:* level 3 is reproduced from the published data; README reports our numbers next to the paper's and explains differences (library versions, unseeded models). Levels 1–2: see §7.

### 6.4 Modern mode (`pip install mdanlp[modern]`)

- Topic modeling: BERTopic with sentence-transformers embeddings; comparison against LDA via coherence.
- Classification: fine-tune a small transformer (default `distilroberta-base`; FinBERT as an option) on the same splits; CPU feasible on 5k rows.
- Optional: zero-/few-shot LLM baseline is **not** included in v1 (left for the skill phase).

### 6.5 CLI

```
mdanlp pdf2text   <pdf_dir> <out_dir>
mdanlp build-data                      # regenerate data/processed
mdanlp topics     [--corpus DIR] [--k 20 | --k-grid 2,4,6,10,20,50] [--method lda|bertopic] --out DIR
mdanlp classify   [--target effect_nature ...] [--models nb,lr,rf,dt | transformer] --out DIR
```

Defaults point at the bundled data so `mdanlp topics` and `mdanlp classify` run with no arguments.

### 6.6 Quality

- Python ≥ 3.10; pinned lower bounds in `pyproject.toml`.
- Tests: codebook validation, loaders, cleaning functions, a tiny end-to-end run of topics and classify on fixtures.
- CI on GitHub Actions (core install only).
- Reproduction note in README: which tables/figures of the 2022 paper map to which command, and expected numbers ± tolerance.

## 7. Questions resolved with the user (2026-12-24)

- **Paper's tasks:** three levels (performance / attribution / 8 characteristics), intra vs inter; training data = the PNP, att_stat and Intra/Inter folders (all found). Level 1–2 counts and Level 3 mapping in §3.
- **Intra vs inter:** intra = attribution within one sentence; inter = spans a sentence boundary (adjacent sentences).
- **Topic modeling:** never published → exploratory feature, no reproduction target.
- **Which file is the source:** `.xlsx` (the `.xls` is the same sheet). The Excel is the *descriptive* dataset; the folders are the *training* datasets. Both are published.
- **Codes outside the 2010 codebook** (B13=3, B14=3, A04=3, A03=4 …): not used in the training folders; kept in the public Excel with label "not in the 2010 codebook" and listed on the Data issues sheet.
- **Reproduction tolerance:** "close to the paper" is the bar (library versions changed, unseeded models); README shows ours vs the paper side by side.
- **Inter folder completeness:** resolved — the re-downloaded `Training Data` zip is complete and identical to the first except `Inter/A2/3` (29 vs 10 files).

### Data layout for the training sets (revised 2026-12-24)

The Level 3 folders hold ~4,700 unique statements, each copied into 8 dimension folders (36,682 files, 6.7 MB of text, 47 MB on disk). The repo stores them as tidy CSVs instead (agreed with the user):

```
data/training/
├── training_level1_performance.csv       # statement_id, text, label (performance / non_performance)
├── training_level2_attribution.csv       # statement_id, text, label (with_attribution / without_attribution)
├── training_level3_characteristics.csv   # statement_id, setting (intra/inter), text, + 8 label columns (one per dimension)
├── manifest.csv                          # every row traced back to its original file(s)
└── import_issues.csv                     # duplicates, label conflicts, stray files
```
No statement is relabelled. The original zips/folders are not committed; optionally archived as a GitHub Release / Zenodo asset later (user's call).

## 8. Left to the builder (my calls, correctable)

- Package name `mdanlp`; MIT for code, CC BY 4.0 for the coded data; MD&A texts redistributed with a note that copyright stays with the companies (public annual reports).
- `legacy/` keeps old notebooks unmodified for transparency.
- Exact cleaning rules, file naming, test fixtures, notebook narrative.
- Whether to use `uv` or plain `pip` in instructions (both documented).
