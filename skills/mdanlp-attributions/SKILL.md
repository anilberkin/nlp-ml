---
name: mdanlp-attributions
description: Use when someone wants statements or sentences from annual reports, MD&A, management commentary or earnings announcements coded for performance, for attributions (causes given for performance), or for attribution characteristics such as internal versus external causes; or mentions Berkin, Aerts & Van Caneghem (2023), Aerts & Tarca (2010), mdanlp or the nlp-ml repository.
---

# Coding performance attributions with the mdanlp classifiers

## Overview

Berkin, Aerts & Van Caneghem (2023) published ready-trained SVM classifiers that code statements the way Aerts & Tarca (2010) coded them by hand. They are in the `mdanlp` package (github.com/anilberkin/nlp-ml). **Run these classifiers and report what they say.** Researchers need codes that are reproducible and comparable with the paper. Your own reading of a statement is neither, so it stays out of the results unless the user asks for it (see *If the user asks for your own opinion*).

The classifiers answer three levels, in order:
1. **Level 1:** is the statement about the company's performance?
2. **Level 2:** if yes, does it give a cause (an attribution)?
3. **Level 3:** if yes, eight characteristics of the effect (A1–A4) and its cause (B1–B4).

## 1. Find or install mdanlp

mdanlp lives in its own folder with its own Python environment, usually `~/nlp-ml` (`$HOME/nlp-ml`). Its Python is `$HOME/nlp-ml/.venv/Scripts/python` on Windows and `$HOME/nlp-ml/.venv/bin/python` on macOS/Linux; below this is written as `NLPML_PY`. Check first:

```bash
"$HOME/nlp-ml/.venv/Scripts/python" -m mdanlp.cli label --help     # macOS/Linux: .venv/bin/python
```

If that works (or the user points you to another clone), go to step 2. Otherwise, tell the user what you will install and where: a copy of the repository (about 30 MB) and a separate Python environment with scikit-learn, spaCy and an English language model (a few hundred MB, a few minutes), all in `$HOME/nlp-ml`, nothing else on their computer changed. Mention the no-install alternative: the *Open in Colab* button in the repository's README runs the same classifiers in the browser. Install only after they agree:

```bash
git clone https://github.com/anilberkin/nlp-ml.git "$HOME/nlp-ml"
<base python> -m venv "$HOME/nlp-ml/.venv"
"$HOME/nlp-ml/.venv/Scripts/python" -m pip install -e "$HOME/nlp-ml" -r "$HOME/nlp-ml/src/mdanlp/pretrained/requirements.txt"
"$HOME/nlp-ml/.venv/Scripts/python" -m spacy download en_core_web_sm
```

- **Base Python:** use an installed Python 3.10–3.13 (tested with 3.12), not one inside another project's `.venv` that happens to be active. On Windows `py -0p` lists the installed versions; `py -3.12 -m venv ...` picks one. No Python at all: the user installs it from python.org (or uses Colab). On a newer Python, pip may try to compile scikit-learn or spaCy and fail; then use 3.12.
- **No git:** download github.com/anilberkin/nlp-ml/archive/refs/heads/main.zip, unzip it to `$HOME/nlp-ml`.
- **Install from the folder** (`-e <folder>`). A plain `pip install mdanlp` leaves out the training files, and then the ready-trained classifiers are not used.
- **Shells:** commands are written for Git Bash and macOS/Linux. In PowerShell, `$HOME` works the same, but run a quoted program path with `&` in front: `& "$HOME/nlp-ml/.venv/Scripts/python" -m ...`.
- `requirements.txt` pins the scikit-learn version the classifiers were saved with. With that version a run takes seconds. If a run prints "training the ... classifier", the versions differ: it still works, but the first run takes about 4 minutes.

## 2. Run the classifiers

Run from **the user's folder**, with `NLPML_PY -m mdanlp.cli label` and file names relative to that folder, so the coded file lands next to the user's file (never inside the nlp-ml folder). Always pass `--out`.

| Task | Command (from the user's folder) |
|---|---|
| A file (.xlsx or .csv, one statement per row) | `NLPML_PY -m mdanlp.cli label --data statements.xlsx --out statements_coded.xlsx` |
| Statements column not called `text` | add `--text-col sentence` |
| Typed statements | `NLPML_PY -m mdanlp.cli label --text "Sales rose 5% due to new stores." --text "..."` |
| One level only | `--level 1`, `--level 2` or `--level 3` |
| One characteristic | `--level 3 --target B4` (A1–A4, B1–B4, or the column name, e.g. `locus_of_causality`) |
| The user's own coding scheme | `--train-data my_coded.xlsx --label-col code` (trains a new SVM on their codes) |

- **Levels:** the default `--level all` is the paper's chain: Level 2 runs only on statements Level 1 calls performance, and Level 3 only on statements Level 2 calls *with attribution*. Empty cells mean *not asked*. `--level 2` or `--level 3` alone treats every statement as if it passed the earlier levels, so only use them when the user's statements already passed those levels (e.g. hand-picked attributions).
- **Output:** a copy of the file with `predicted_<question>` (the answer in words) and `confidence_<question>` (the classifier's probability for that answer, 0–1). An Excel output also gets a sheet *About these columns*. The input file is never changed. To read it, use `NLPML_PY` (pandas is installed there).
- Run on the user's original file, not on an earlier coded copy.
- Prefer `.xlsx` for `--out` (it adds the *About these columns* sheet), also for typed statements.
- **One statement, one Level 3 question** (e.g. *"is this internal or external?"*): run the chain. If it stops before Level 3 with a confidence below 0.7, also run `--level 3 --target <code>` and give that answer separately, labelled *assuming the statement is an attribution*. Put the Level 2 doubt first in your reply.

## 3. What the codes mean

| Column | Code | Question | Possible answers |
|---|---|---|---|
| `performance` | Level 1 | About performance? | Performance / Non-performance |
| `attribution` | Level 2 | Gives a cause? | With attribution / Without attribution |
| `effect_nature` | A1 | What is explained? | Revenue / Expenses / Income/earnings/profit |
| `effect_valence` | A2 | Good or bad news? | Positive / Negative or unchanged (higher expenses = negative) |
| `effect_expression` | A3 | Effect in numbers or words? | Quantitative / Qualitative |
| `effect_level` | A4 | Which part of the company? | Segment (division, product, region) / Company as a whole |
| `antecedent_direction` | B1 | Does the cause push the same way as the effect? | Same direction / Opposite direction (e.g. "despite ...") |
| `antecedent_expression` | B2 | Cause in numbers or words? | Quantitative / Qualitative |
| `explanation_nature` | B3 | Real-world cause or accounting mechanics? | Causal / Accounting/technical (e.g. profit explained by costs) |
| `locus_of_causality` | B4 | Cause inside or outside the company? | Internal (management, a segment, personnel, other) / External (sector or industry, the economy, other) |

## 4. How far to trust the codes

| Code | Expected accuracy | Always guessing the most common answer | Rarer answer found |
|---|---|---|---|
| Level 1 | 0.86 | 0.50 | 81% of *performance* |
| Level 2 | 0.80 | 0.50 | 78% of *with attribution* |
| A1 | 0.92 | 0.42 | 89% of *expenses* |
| A2 | 0.82 | 0.60 | 74% of *negative or unchanged* |
| A3 | 0.86 | 0.73 | 63% of *qualitative* |
| A4 | 0.83 | 0.51 | 84% of *segment* |
| B1 | 0.91 | 0.87 | 41% of *opposite direction* |
| B2 | 0.85 | 0.83 | 28% of *quantitative* |
| B3 | 0.76 | 0.64 | 61% of *accounting/technical* |
| B4 | 0.86 | 0.78 | 53% of *external* |

- **Rare answers are under-counted.** B1, B2 and B4 find only a quarter to a half (28–53%) of their rarer answer, so counts of opposite-direction, quantitative and **external** causes come out too low.
- **Errors carry down the chain.** A statement wrongly called *without attribution* gets no Level 3 codes; one wrongly called *with attribution* gets confident but meaningless ones. Over the whole chain the paper reports a hierarchical F1 of 60–65% (61% for internal/external on external hand-coded data).
- **One code per statement.** A sentence with several causes gets one compromise code, and a cause given in the next sentence is missed when sentences are coded one by one.
- **Training material:** 2003 annual reports of English-speaking companies in five industries. Newer reports, other sectors or other languages are probably coded less accurately.
- Human coders agreed on 91% (attributions) and 88% (characteristics) in Aerts & Tarca (2010); the classifiers are below that.

## 5. Your reply to the user

Write the reply in this order:
1. **What you ran:** the published classifiers of Berkin et al. (2023), which level(s), and the path of the coded file.
2. **The results:** for up to about 20 statements, a table (short statement, Level 1, Level 2, and the Level 3 codes the user cares about, confidence in brackets). For more, counts per answer plus the statements to check.
3. **To check by hand:** every code with confidence below 0.7; the Level 3 codes of any statement whose Level 2 confidence is below 0.7; statements that give several causes. When the user studies a Level 3 question (e.g. internal versus external), also the performance statements coded *without attribution* with confidence below 0.7: a cause missed there never gets a Level 3 code. If the file already has the user's own codes for the same question, give the agreement (e.g. *8 of 10 agree at Level 2*) and list the disagreements here.
4. **Caveats:** the ones from section 4 that matter for the user's question, e.g. the under-count of external causes when they study internal versus external attributions.
5. **Citation:** Berkin, A., Aerts, W., & Van Caneghem, T. (2023). Feasibility analysis of machine learning for performance-related attributional statements. *International Journal of Accounting Information Systems*, 48, 100597. https://doi.org/10.1016/j.accinf.2022.100597; and Aerts, W., & Tarca, A. (2010). Financial performance explanations and institutional setting. *Accounting and Business Research*, 40(5), 421–450. https://doi.org/10.1080/00014788.2010.9995322

Report the classifier's answers as they are: no ✓/✗ marks and no corrections in the results table.

## If the user asks for your own opinion

Give it after the results, under its own heading (e.g. *My own reading: not validated, not part of the published classifiers*), one line per statement where you would code differently, with the reason. Do not change the coded file. Comparing a language model's coding with the classifiers and with hand coding is a research question of its own; your reading is not a validated measure.

## Common mistakes

| Mistake | Fix |
|---|---|
| Coding the statements yourself instead of running the classifiers | Run `mdanlp label`; your reading only on request, separately |
| Results written inside the nlp-ml folder | Run from the user's folder, with `--out` |
| `mdanlp: Permission denied` or "not found" | `python -m mdanlp.cli label ...` with the environment's Python |
| "training the ... classifier" on every run | Library versions differ from `src/mdanlp/pretrained/requirements.txt`; reinstall them, or accept a 4-minute first run (it is cached afterwards) |
| `column 'text' not in ...` | `--text-col <the user's column>` |
| `--level 3` on all statements | Use the default chain unless the statements are already known attributions |
| Treating confidence as accuracy | Confidence is the classifier's own probability; use the accuracy table for reliability |
