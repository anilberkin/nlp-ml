# Using the code

This page is for people who want more than the [README](../README.md) shows: all command-line options, the Python interface, re-running the paper's analysis, and a map of the folders.

## Install

Python 3.10 or newer.

```bash
git clone https://github.com/anilberkin/nlp-ml.git
cd nlp-ml
python -m venv .venv
# Windows: .venv\Scripts\activate      macOS/Linux: source .venv/bin/activate
pip install -e .
python -m spacy download en_core_web_sm
```

Install from the cloned folder as shown: the data lives in the repository, not in the Python package, so `pip install git+https://...` alone gives you the code without the data. To use a copy of the data stored elsewhere, set `MDANLP_DATA_DIR` to its `data/` folder.

Every command has `--help`. Results go to `outputs/<command>-<date-time>/` unless you give `--out`.

## `mdanlp label`: code new statements

```bash
mdanlp label --text "Revenue increased by 12% thanks to strong demand in Asia."   # typed (repeat --text for more)
mdanlp label --data my_statements.xlsx --text-col statement                     # a file (.xlsx or .csv)
mdanlp label --data my_statements.xlsx --level 1                                # one level only
mdanlp label --data my_statements.xlsx --level 3 --target B4                    # one characteristic
mdanlp label --data new.csv --train-data my_coded.csv --label-col code          # your own coding scheme
```

- **Levels:** `--level 1` performance vs non-performance, `--level 2` with vs without attribution, `--level 3` the eight characteristics (A1–A4 for the effect, B1–B4 for its cause; `--target` picks one, by code or by name such as `locus_of_causality`). The default, `--level all`, runs the paper's chain: Level 2 only for statements Level 1 calls performance, Level 3 only for those Level 2 calls attributional.
- **Output:** a copy of your file with `predicted_<task>` (in words) and `confidence_<task>` (the classifier's probability for that label, 0–1) per classifier. Excel output gets a sheet *About these columns*. Your input file is never changed. CSV files may use `,` or `;`.
- **Ready-trained:** the ten SVMs ship with the package in `src/mdanlp/pretrained/`, trained on all training statements. They load only with the exact scikit-learn and imbalanced-learn versions in [`src/mdanlp/pretrained/requirements.txt`](../src/mdanlp/pretrained/requirements.txt) (`pip install -r src/mdanlp/pretrained/requirements.txt`). With other versions, or after changing the training data or settings, the first run trains them instead (about 4 minutes) and keeps them in `~/.cache/mdanlp` (or `MDANLP_CACHE_DIR`); `--retrain` forces that. After changing the training data or settings, rebuild the shipped set with [`scripts/build_pretrained.py`](../scripts/build_pretrained.py).
- **Settings and expected accuracy:** chosen with [`scripts/choose_label_settings.py`](../scripts/choose_label_settings.py) (the paper's SVM grid, 5-fold cross-validation with statements that share their opening words kept in one fold, SMOTE as in the paper when one class is more than 4.5 times larger). Results in [`results/label_settings.csv`](results/label_settings.csv).

## `mdanlp classify`: train and evaluate classifiers (paper mode)

```bash
mdanlp classify --level 3 --target locus_of_causality --quick    # one task, small grids (fast)
mdanlp classify --level 1 --setting intra --models nb,svm
mdanlp classify                                                  # all levels and models, full grids (hours)
mdanlp classify --data my_sentences.csv --text-col sentence --label-col code   # your own labelled data
```

Paper mode follows section 3 of the paper: spaCy tokenisation, removal of stop words, punctuation and numbers, Porter stemming; TF-IDF on unigrams and bigrams; Naive Bayes, logistic regression, SVM, random forest and decision tree, each tuned by 10-fold grid search (the grids of footnotes 12–19) on an 85/15 train-test split; SMOTE when the imbalance ratio exceeds 4.5:1. `--quick` uses small grids and 3-fold cross-validation.

[`reproduction.md`](reproduction.md) compares a full re-run with the paper's Tables 5 and 6 (`python scripts/reproduce_paper.py`, several hours).

## Other commands

```bash
mdanlp pdf2text my_reports/ my_texts/     # PDFs -> .txt files (keeps subfolders)
mdanlp build-data                         # rebuild data/processed (Excel + CSV) from data/raw
```

## Modern methods (optional)

```bash
pip install -e ".[modern]"                # PyTorch (CPU), transformers
mdanlp classify --level 3 --target locus_of_causality --models transformer
```

Fine-tunes `distilroberta-base` on the same train-test split as paper mode, so the scores are directly comparable. For a finance-specific model, call `mdanlp.modern.train_transformer(..., model_name="ProsusAI/finbert")`. A GPU is used when available.

## From Python

```python
from mdanlp.label import label_statements
label_statements(["Revenue increased by 12% thanks to strong demand in Asia."])   # DataFrame

from mdanlp.io import load_training, load_raw_statements
from mdanlp.classify import run_task
df = load_training(3, dimension="locus_of_causality", setting="intra")
result = run_task(df["text"].tolist(), df["label"].tolist(), models=["nb", "svm"], quick=True)
print(result.results)
```

## Notebooks

| Notebook | What it shows |
|---|---|
| [`notebooks/01_explore_data.ipynb`](../notebooks/01_explore_data.ipynb) | the coded data and the training sets |
| [`notebooks/02_classification_paper.ipynb`](../notebooks/02_classification_paper.ipynb) | paper-mode classification, step by step |
| [`notebooks/03_modern_methods.ipynb`](../notebooks/03_modern_methods.ipynb) | a transformer classifier next to the SVM |
| [`notebooks/04_label_statements.ipynb`](../notebooks/04_label_statements.ipynb) | the ready-trained classifiers from Python |
| [`notebooks/label_in_your_browser.ipynb`](../notebooks/label_in_your_browser.ipynb) | the same in Google Colab, without installing anything |
| [`ML_Comparison.ipynb`](../ML_Comparison.ipynb) | the notebook cited in the paper, revised to run on this data |

## Folders

```
data/raw/            original inputs: MD&A texts, coding file, company-to-text map
data/processed/      the readable dataset (Excel + CSV), generated by `mdanlp build-data`
data/training/       training sets of the paper's three levels
notebooks/           worked examples
examples/            a small Excel file of statements to try the classifiers on
skills/              a Claude Code skill for running the classifiers (see CLAUDE_CODE.md)
docs/                this page, the reproduction report and result tables
ML_Comparison.ipynb  the notebook cited in the paper (revised); the original is in legacy/
legacy/              the original 2020 code, kept for the record
src/mdanlp/          the Python package (label, classify, io, preprocess, codebook, pdf, modern, cli);
                     pretrained/ holds the ready-trained classifiers
scripts/             one-off import of the original files, settings search, building the
                     ready-trained classifiers, paper re-run
tests/               automated tests
```
