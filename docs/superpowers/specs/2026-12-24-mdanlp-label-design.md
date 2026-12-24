# `mdanlp label`: ready-trained classifiers for new statements — design

Status: approved · Branch: `toolkit-v2` (before merge)

## Intent

Anyone with a set of statements (already cut out of reports, one per row) should be able to
code them the way Berkin, Aerts & Van Caneghem (2023) did, without training or tuning
anything themselves. The paper showed ML *can* do the coding; this makes the trained
classifiers usable.

## Goals

- Three levels, each usable on its own:
  - Level 1: performance vs non-performance
  - Level 2: with vs without attribution
  - Level 3: the eight attribution characteristics (eight classifiers under one level)
- A chain mode that runs them in the paper's order: Level 2 only on rows Level 1 calls
  performance; Level 3 only on rows Level 2 calls attributional.
- Output = the user's own file plus, per task, a predicted label and a confidence (0–1).
- Users with their own coded statements can train on those instead.
- A quick way to try it: type one or more statements on the command line and see the
  result on screen, without making a file (user's request).
- Works for non-programmers (command line) and programmers (Python function).

## Non-goals

- Splitting whole reports into statements (user's decision: focus on statements).
- New model types or new grid searches at run time; SVM only.
- Shipping trained model files.

## Anti-goals

- Labels that look final: every prediction carries a confidence, and the README says these
  are a first pass to be checked (expected accuracy per task is printed and documented).
- Changing the user's input file: output always goes to a new file.

## Approaches

- **A. Train once on first use, cache locally (chosen).** First run trains the ten SVMs from
  the bundled training data with fixed settings (measured: ~13 s to preprocess 4,681
  statements, ~2 s per SVM fit; under a minute or two in all), saves them in a user cache,
  reuses them afterwards. Always matches the installed library versions.
- B. Ship pickled models: instant, but scikit-learn pickles break across versions.
- C. Python function only: least work, excludes non-programmers.

The user picked A.

## Design

**Command.**
`mdanlp label (--data FILE | --text "STATEMENT" [--text ...]) [--text-col text] [--level 1|2|3|all] [--target SLUG|A1..B4]
[--train-data FILE --label-col COL] [--retrain] [--out FILE]`

- `--data`: `.csv` (any encoding, as in `classify`) or `.xlsx` (first sheet).
- `--text`: one statement, repeatable; exactly one of `--data` / `--text`. Results are
  printed as a small table (statement, then label and confidence per task) and not written
  to a file unless `--out` is given.
- `--level all` = chain mode (default). `--level 3` runs all eight characteristics unless
  `--target` picks one.
- `--train-data`: train one classifier on the user's own labelled file (`--label-col`) and
  apply it; the column is named after `--label-col`.
- Output: same format as the input, default `outputs/label-<date-time>/<input>_labelled.<ext>`.
  Added columns per task: `<task>` and `<task>_confidence`; in chain mode, rows a level
  skips stay empty for later levels. Rows with empty text get empty predictions.
- Prints, per task, the expected accuracy (see "Settings") so users know how much to trust it.

**Python.** `mdanlp.label`:
`get_models(tasks, retrain=False) -> dict[str, Pipeline]` and
`label_statements(texts, level="all", targets=None) -> pd.DataFrame`.

**Models.** Same preprocessing as the paper (`paper_tokenize`), TF-IDF + `SVC(probability=True)`
(confidence = probability of the predicted class). One model per task, trained on intra and
inter statements together (new statements don't come pre-split). Valence merge as in the
paper (`negative` + `unchanged`). Level 3 trained on all statements that have that
dimension's label.

**Settings.** Chosen once at development time with the paper's SVM grid and 5-fold CV on the
combined intra+inter data (a script in `scripts/`), frozen in code as one dict, with that CV
accuracy recorded next to each task and shown to users.

**Cache.** `MDANLP_CACHE_DIR`, default `~/.cache/mdanlp/`; one folder per
(package version, scikit-learn version, hash of the training files), so updates retrain
automatically. `--retrain` forces it.

**Errors.** One-line `UserError`s, like the other commands: missing file or text column,
unknown target, own training data with a class of fewer than 2 examples.

**Docs.** README section "Label your own statements"; a short example notebook
`05_label_statements.ipynb`; data README unchanged.

## Revised `ML_Comparison.ipynb` (user's decision: option A)

The paper (footnote 21) links to `ML_Comparison.ipynb` in the repo root. The original 2020
notebook is preserved byte-identical in `legacy/ML_Comparison.ipynb` (and in git history),
so the root notebook is replaced by a revised, runnable version:

1. First cell: "Updated version of the notebook cited in Berkin, Aerts & Van Caneghem (2023).
   The original 2020 code is in `legacy/ML_Comparison.ipynb`."
2. The paper's analysis in the original notebook's order (Levels 1-3; NB, LR, SVM, RF, DT;
   intra and inter) on the bundled data via `mdanlp.classify`; a `QUICK = True` switch that
   runs in minutes, `QUICK = False` for the full grids.
3. Side-by-side comparison with the paper's Tables 5-6 (from `docs/results/paper_mode/`,
   so the comparison shows without re-running the full grids).
4. Last section: "Use the trained classifiers on your own statements" with `mdanlp.label`.

It is executed once (quick mode) with outputs kept, and tested with nbmake like the other
notebooks. The README and `legacy/README.md` are updated to say the root notebook is revised
and where the original is.

## Left to the builder

Column naming details, how confidence is rounded, progress messages, the exact cache-key
format, and test fixtures (tiny training sets via `MDANLP_TRAINING_DIR`).
