# nlp-ml: machine learning for performance explanations in management commentary

This repository holds the **data and code** of

> Berkin, A., Aerts, W., & Van Caneghem, T. (2023). Feasibility analysis of machine learning for
> performance-related attributional statements. *International Journal of Accounting Information
> Systems*, 48, 100597. https://doi.org/10.1016/j.accinf.2022.100597

The paper builds on the hand-coded corpus of

> Aerts, W., & Tarca, A. (2010). Financial performance explanations and institutional setting.
> *Accounting and Business Research*, 40(5), 421–450. https://doi.org/10.1080/00014788.2010.9995322

The repository contains:

- **The data.** It has 180 MD&A / operating-review texts from 2003 annual reports: listed companies in Australia, Canada, the UK and the US, in five industries. It also has 5,400 hand-coded attributional statements and the training sets for all three classification levels of the paper.
- **`mdanlp`**, a small Python package and command-line tool. It reproduces the paper ("paper mode") and lets you run the same analyses on your own reports.
- **Optional modern methods.** These are transformer classifiers and BERTopic, which you can compare with the paper's models on the same data.

The notebook cited in the paper, [`ML_Comparison.ipynb`](ML_Comparison.ipynb), is now a revised version that runs on the bundled data; the original 2020 notebook is kept unchanged in [`legacy/ML_Comparison.ipynb`](legacy/ML_Comparison.ipynb).

---

## Quick start

You need Python 3.10 or newer.

```bash
git clone https://github.com/anilberkin/nlp-ml.git
cd nlp-ml
python -m venv .venv
# Windows: .venv\Scripts\activate      macOS/Linux: source .venv/bin/activate
pip install -e .
python -m spacy download en_core_web_sm
```

Install from the cloned folder as shown: the data lives in the repository, not in the Python package, so `pip install git+https://...` alone gives you the code without the data. To use a copy of the data stored elsewhere, set `MDANLP_DATA_DIR` to its `data/` folder.

Then try:

```bash
mdanlp label --text "Revenue increased by 12% thanks to strong demand in Asia."   # code a statement
mdanlp classify --level 3 --target locus_of_causality --quick   # internal vs external causes
mdanlp topics --k 10                                             # topics in the 180 MD&A texts
mdanlp build-data                                                # rebuild the Excel/CSV dataset
```

Each command writes its results to `outputs/<command>-<date-time>/`. Run `mdanlp <command> --help` to see all options.

**Only want the data?** Open [`data/processed/attribution_statements.xlsx`](data/processed/attribution_statements.xlsx) in Excel. You don't need to install anything.

---

## The data

| What | Where | Size |
|---|---|---|
| MD&A texts, 2003 | `data/raw/mda_sections/<country>/<industry>/*.txt` | 180 files (AU 40, CA 35, UK 54, US 51) |
| Coded statements, readable | `data/processed/attribution_statements.xlsx` / `.csv` | 5,400 rows, 172 companies |
| Codebook | `data/processed/codebook.csv` (and a sheet in the Excel file) | 11 dimensions, 32 codes |
| Companies and their texts | `data/processed/companies.csv` | 174 rows (172 companies), 157 linked to a text |
| Level 1 training set | `data/training/training_level1_performance.csv` | 1,261 statements |
| Level 2 training set | `data/training/training_level2_attribution.csv` | 1,205 statements |
| Level 3 training set | `data/training/training_level3_characteristics.csv` | 4,681 statements (2,587 intra / 2,094 inter) |
| Original coding file | `data/raw/Sentence Level Raw Data - MDA.xlsx` | as used in the paper |

In the coded data, **one row is one explained effect linked to one explanation**. For example, "Operating profit rose 17% *reflecting good performance in household products* and *improved trading conditions*" is two rows. Each row is coded on the Aerts & Tarca (2010) scheme:

- A01–A05 describe the effect: nature, valence, time, quantitative/qualitative, and level.
- B10–B15 describe the explanation: explicitness, direction, time, quantitative/qualitative, causal or accounting-technical, and locus of causality.

[`data/README.md`](data/README.md) is the full data dictionary. It describes every column, how the training sets were built, and known issues in the source data.

## Paper mode

```bash
mdanlp classify                       # all three levels, intra- and inter-sentential, 5 models
mdanlp classify --level 1 --setting intra --models nb,svm
python scripts/reproduce_paper.py     # the full run behind docs/reproduction.md (several hours)
```

Paper mode does what section 3 of the paper describes:
- **Preprocessing:** spaCy tokenisation, stop-word, punctuation and number removal, and Porter stemming.
- **Features:** TF-IDF on unigrams and bigrams.
- **Models:** Naive Bayes, logistic regression, SVM, random forest and decision tree.
- **Tuning and evaluation:** each model is tuned with 10-fold grid search on an 85/15 train-test split.
- **Imbalance:** SMOTE is applied when the class imbalance ratio exceeds 4.5:1.

The hyperparameter grids are the ones listed in the paper's footnotes 12–19. Add `--quick` for small grids and 3-fold cross-validation; this takes seconds instead of hours.

[`docs/reproduction.md`](docs/reproduction.md) puts our re-run next to the paper's Tables 5 and 6 and explains the differences.

## Your own data

```bash
mdanlp pdf2text my_reports/ my_texts/                       # PDFs -> .txt (keeps subfolders)
mdanlp topics --corpus my_texts/ --k-grid 4,6,10,20         # chooses k by topic coherence
mdanlp classify --data my_sentences.csv --text-col sentence --label-col code
```

For topic modeling, a corpus folder may be laid out as `<country>/<industry>/<file>.txt`. Those folder names then become columns in the output, so you can compare topics across groups.

## Label your own statements

Ready-trained classifiers code new statements the way the paper did. Give them statements that are already cut out of the reports, one per row; they do not split whole reports into statements.

```bash
mdanlp label --text "Revenue increased by 12% thanks to strong demand in Asia."     # typed directly
mdanlp label --data my_statements.xlsx --text-col statement                       # a file (.xlsx or .csv)
mdanlp label --data my_statements.xlsx --level 1                                  # one level only
mdanlp label --data my_statements.xlsx --level 3 --target B4                      # one characteristic
mdanlp label --data new.csv --train-data my_coded.csv --label-col code            # your own coding scheme
```

- **Levels:** `--level 1` performance vs non-performance, `--level 2` with vs without attribution, `--level 3` the eight characteristics (A1–A4 for the effect, B1–B4 for its cause). The default, `--level all`, runs the paper's chain: Level 2 only for statements Level 1 calls performance, Level 3 only for those Level 2 calls attributional.
- **Output:** a copy of your file in `outputs/label-<date-time>/` (or `--out`) with two columns per classifier: `pred_<task>`, the label, and `pred_<task>_confidence`, the model's probability for that label (0–1). Your file is never changed.
- **First run:** the classifiers are trained once on all training statements (about 4 minutes) and kept in `~/.cache/mdanlp` (or `MDANLP_CACHE_DIR`). Later runs take seconds. After a package or scikit-learn update they are retrained automatically; `--retrain` forces it.
- **From Python:** `from mdanlp.label import label_statements; label_statements(["..."], level="all")`. See [`notebooks/05_label_statements.ipynb`](notebooks/05_label_statements.ipynb).

**How far to trust the labels.** Expected accuracy is 5-fold cross-validated on the paper's training statements, with statements that share their opening words (the same effect with a different cause) kept in one fold, so near-duplicates don't inflate it (settings and details in [`docs/results/label_settings.csv`](docs/results/label_settings.csv)). Compare it with the second number, the accuracy of always guessing the most common class, and look at the last column: where one class is rare, the classifier misses many of its statements.

| Classifier | Paper code | Expected accuracy | Always guessing the most common class | Rarer class found |
|---|---|---|---|---|
| Performance vs non-performance | Level 1 | 0.86 | 0.50 | 81% of *performance* |
| With vs without attribution | Level 2 | 0.80 | 0.50 | 78% of *with attribution* |
| Nature of effect (revenue, expenses, income) | A1 | 0.92 | 0.42 | 89% of *expenses* |
| Valence of effect (positive vs negative/unchanged) | A2 | 0.82 | 0.60 | 74% of *negative or unchanged* |
| Effect quantitative vs qualitative | A3 | 0.86 | 0.73 | 63% of *qualitative* |
| Level of effect (segment vs company) | A4 | 0.83 | 0.51 | 84% of *segment* |
| Direction of cause–effect | B1 | 0.91 | 0.87 | 41% of *opposite direction* |
| Cause quantitative vs qualitative | B2 | 0.85 | 0.83 | 28% of *quantitative* |
| Nature of cause (causal vs accounting/technical) | B3 | 0.76 | 0.64 | 61% of *accounting technical* |
| Locus of causality (internal vs external) | B4 | 0.86 | 0.78 | 53% of *external* |

**Counting the rare class?** For B1 (opposite direction), B2 (quantitative causes) and B4 (external causes), the classifier finds only about 30–50% of the rarer class, so counts of those statements will be too low. Check or hand-code them.

Treat the labels as a first pass: check statements with low confidence (for example below 0.7) by hand. The classifiers learned from 2003 annual reports of companies in four English-speaking countries; on recent reports or other sectors, accuracy may be lower. In chain mode, errors add up: a statement Level 1 misses never reaches Levels 2 and 3.

## Modern methods (optional)

```bash
pip install -e ".[modern]"            # PyTorch (CPU), transformers, BERTopic
mdanlp classify --level 3 --target locus_of_causality --models transformer
mdanlp topics --method bertopic
```

- **Classifier:** fine-tunes `distilroberta-base` on the same train-test split as paper mode, so the scores are directly comparable. To use a finance-specific model instead, call `mdanlp.modern.train_transformer(..., model_name="ProsusAI/finbert")`. A GPU is used when available.
- **BERTopic:** reports the same C_v coherence score as LDA.

## Use from Python

```python
from mdanlp.io import load_training, load_raw_statements, load_corpus
from mdanlp.classify import run_task

df = load_training(3, dimension="locus_of_causality", setting="intra")
result = run_task(df["text"].tolist(), df["label"].tolist(), models=["nb", "svm"], quick=True)
print(result.results)
```

The notebooks in [`notebooks/`](notebooks/) walk through the data, topic modeling, paper-mode classification and the modern methods.

## Repository map

```
data/raw/            original inputs (MD&A texts, coding file, company-to-text map)
data/processed/      generated, user-friendly dataset (Excel + CSV)
data/training/       training sets for the paper's three classification levels
src/mdanlp/          the package: codebook, io, preprocess, classify, label, topics, pdf, modern, cli
notebooks/           worked examples
scripts/             one-off import of the original files; full paper reproduction
docs/                reproduction results, design notes
ML_Comparison.ipynb  the notebook cited in the paper, revised to run on the bundled data
legacy/              the original 2020 notebooks (incl. ML_Comparison.ipynb), kept for the record
```

## How to cite

If you use the data or code, please cite **both** papers above. [`CITATION.cff`](CITATION.cff) has the details; GitHub's "Cite this repository" button reads it.

## License

- **Code:** MIT ([`LICENSE`](LICENSE)).
- **Coded data and training sets:** CC BY 4.0 ([`DATA_LICENSE.md`](DATA_LICENSE.md)).
- **MD&A texts:** these are excerpts from public 2003 annual reports, and copyright remains with the companies. They are shared for research use.
