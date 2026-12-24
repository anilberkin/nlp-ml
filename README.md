# Performance explanations in annual reports: data and classifiers

How do companies explain their performance in the management commentary (MD&A) of their annual report? This repository shares the hand-coded data and the machine-learning classifiers of

> Berkin, A., Aerts, W., & Van Caneghem, T. (2023). Feasibility analysis of machine learning for
> performance-related attributional statements. *International Journal of Accounting Information
> Systems*, 48, 100597. https://doi.org/10.1016/j.accinf.2022.100597

The coding scheme and the original corpus come from 
> Aerts, W., & Tarca, A. (2010). Financial performance explanations and institutional setting.
> *Accounting and Business Research*, 40(5), 421–450. https://doi.org/10.1080/00014788.2010.9995322

**What do you want to do?**

- [📊 I want the data](#-i-want-the-data)
- [🏷️ I want to classify my own statements](#️-i-want-to-classify-my-own-statements)
- [📖 I want to see what was done](#-i-want-to-see-what-was-done)

---

## 📊 I want the data

**[Download the Excel file](https://github.com/anilberkin/nlp-ml/raw/main/data/processed/attribution_statements.xlsx)** (no installation needed). It holds 5,400 hand-coded performance explanations from the 2003 annual reports of 172 listed companies in Australia, Canada, the UK and the US, in five industries. Its sheets:

| Sheet | What it contains |
|---|---|
| README | what the data is and how to cite it |
| Statements | one row per explained effect and its cause, with the text and every code, both as a number and in words |
| Codebook | what every code means |
| Companies | the companies and their MD&A texts |
| Data issues | known gaps in the original coding, listed rather than changed |

Also in this repository: the 180 MD&A texts ([`data/raw/mda_sections/`](data/raw/mda_sections/)) and the training sets of the paper ([`data/training/`](data/training/)). [`data/README.md`](data/README.md) describes every file and column.

## 🏷️ I want to classify my own statements

Ready-trained classifiers code new statements the way the paper did. Give them statements that are already taken out of the reports, **one statement per row** in an Excel or CSV file.

### The easy way: in your browser, nothing to install

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/anilberkin/nlp-ml/blob/main/notebooks/label_in_your_browser.ipynb)

The button opens the classifiers in **Google Colab**, a free Google service that runs the code in your web browser on Google's computers. You only need a Google account; no programming and no installation.

1. **Open it.** Click the *Open in Colab* button above and sign in with your Google account.
2. **Run it.** In the menu, click *Runtime → Run all*. If Colab warns that the notebook is not from Google, click *Run anyway*. Installing takes about 2 minutes.
3. **Type statements.** Under *Type statements*, type or paste a statement, click *➕ Add a statement* for more, then *Classify*. For each statement you see every question the classifiers answer, their answer, and a coloured bar showing how sure they are. *Download as Excel* saves the results.
4. **Classify a file.** Under *Classify a whole file*, choose *my own file (upload)* in the box, click *Choose files* and pick an Excel (`.xlsx`) or CSV file with one statement per row in a column called `text`. Other columns (company, year, ...) are kept. Your browser downloads the file with the codes added.

**Just trying it out?** Choose *the example file* in step 4 to use [`examples/my_statements.xlsx`](examples/my_statements.xlsx): ten real MD&A sentences that were not used to train the classifiers.

**Your data:** the uploaded file is processed on Google's servers. Statements from public annual reports are normally no problem; don't upload material your institution keeps off Google services.

### On your own computer

For people who use Python (3.10 or newer):

```bash
git clone https://github.com/anilberkin/nlp-ml.git
cd nlp-ml
pip install -e . -r src/mdanlp/pretrained/requirements.txt
python -m spacy download en_core_web_sm

mdanlp label --text "Revenue increased by 12% thanks to strong demand in Asia."   # one statement
mdanlp label --data examples/my_statements.xlsx                                 # a whole file
```

You get your file back with a `predicted_...` and a `confidence_...` column for each classifier:

1. **Level 1**: is it a performance statement?
2. **Level 2**: if so, does it give a cause (an attribution)?
3. **Level 3**: if so, eight characteristics of the effect and its cause, such as *internal or external cause*.

The classifiers come ready-trained, so labelling takes seconds. More options, such as one level only or training on your own coding scheme, are in [`docs/USAGE.md`](docs/USAGE.md).

### With an AI assistant (Claude Code)

If you use **Claude Code**, Anthropic's AI assistant, you can simply ask in plain English: *"Code the statements in my_statements.xlsx for performance attributions."* A skill in this repository ([`skills/mdanlp-attributions`](skills/mdanlp-attributions/SKILL.md)) tells Claude how to install and run these classifiers, what the codes mean, which results to check by hand and what to cite. The coding is done by the classifiers, not by Claude's own judgement. Setting it up takes a few minutes: see [`docs/CLAUDE_CODE.md`](docs/CLAUDE_CODE.md).

### How far to trust the labels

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

Expected accuracy is cross-validated on the paper's training statements. Compare it with the accuracy of always guessing the most common class. Where one class is rare (B1, B2, B4), the classifier finds only a quarter to a half of it (28–53%), so counts of those statements come out too low.

Treat the labels as a first pass, and check statements with a confidence below about 0.7 by hand. The classifiers learned from 2003 reports of English-speaking companies, so on recent reports or other sectors they may be less accurate.

## 📖 I want to see what was done

**The question.** Managers explain good and bad results in the annual report, and *how* they do it matters: do they credit themselves for good news and blame the economy for bad news? Aerts & Tarca (2010) coded such explanations by hand. Berkin, Aerts & Van Caneghem (2023) asked whether machine learning can do that coding.

**The approach.** The coding is split into three steps, each learned from hand-coded examples:

1. **Level 1**: is a statement about performance? *"The company opened a new head office"* is not.
2. **Level 2**: does the performance statement give a cause? *"Sales were up 8%"* does not.
3. **Level 3**: eight characteristics of the effect (A1–A4) and its cause (B1–B4).

Five common classifiers were compared. A support vector machine (SVM) worked best, with accuracies around 0.75–0.95 depending on the characteristic. That SVM is what the classifiers in this repository use.

**A coded example** from the data (Pfizer, United States):

> *Revolution (a parasiticide for dogs and cats) sales grew 26% in 2003 **due to increased promotional efforts**.*

| Question | Code |
|---|---|
| Level 1: performance statement? | Yes |
| Level 2: cause given? | Yes: *"due to increased promotional efforts"* |
| A1 What is explained? | Revenue |
| A2 Good or bad news? | Positive |
| A3 Effect in numbers or words? | Quantitative (26%) |
| A4 Whole company or a part? | Segment (one product) |
| B1 Does the cause push the same way? | Same direction |
| B2 Cause in numbers or words? | Qualitative |
| B3 Real cause or accounting effect? | Causal explanation |
| B4 Inside or outside the company? | Internal |

The full coding scheme is on the *Codebook* sheet of the [Excel file](https://github.com/anilberkin/nlp-ml/raw/main/data/processed/attribution_statements.xlsx). For all the results, see the [paper](https://doi.org/10.1016/j.accinf.2022.100597).

---

## How to cite

If you use the data or the classifiers, please cite **both** papers above. GitHub's *Cite this repository* button (from [`CITATION.cff`](CITATION.cff)) gives the reference in APA or BibTeX.

## License

- **Code:** MIT ([`LICENSE`](LICENSE)).
- **Coded data and training sets:** CC BY 4.0 ([`DATA_LICENSE.md`](DATA_LICENSE.md)).
- **MD&A texts:** excerpts from public 2003 annual reports. Copyright remains with the companies; they are shared for research use.

## For programmers

Command-line options, using the code from Python, re-running the paper's analysis and a map of the folders are in [`docs/USAGE.md`](docs/USAGE.md). The notebook the paper links to, [`ML_Comparison.ipynb`](ML_Comparison.ipynb), now runs the paper's analysis on this data; the 2020 original is in [`legacy/`](legacy/). Topic modeling of the MD&A texts, which was not part of this paper, is in [anilberkin/TopicModeling](https://github.com/anilberkin/TopicModeling).
