# `mdanlp label` + revised ML_Comparison Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Ready-trained SVM classifiers (Level 1, Level 2, eight Level 3 characteristics) that anyone can apply to their own statements from a file or typed on the command line, plus a revised, runnable root `ML_Comparison.ipynb`.

**Architecture:** New module `src/mdanlp/label.py` trains one TF-IDF + `SVC(probability=True)` pipeline per task on the bundled training data with frozen settings, caches it with joblib in a user cache keyed by package/scikit-learn version and training-data hash, and applies it (single level or the paper's chain). A `label` subcommand in `cli.py` wraps it. Settings are chosen once by `scripts/choose_label_settings.py`.

**Tech Stack:** Python 3.10+, scikit-learn (SVC, TfidfVectorizer, joblib), imbalanced-learn, pandas/openpyxl, spaCy + NLTK via `mdanlp.preprocess`, pytest, nbmake.

**Spec:** `docs/superpowers/specs/2026-12-24-mdanlp-label-design.md`

## Global Constraints

- Work on branch `toolkit-v2`; commit per task; **no push, merge or GitHub change without the user's OK**.
- Python via `.venv/Scripts/python`; tests: `.venv/Scripts/python -m pytest -q -m "not modern" -p no:warnings`; lint: `.venv/Scripts/python -m ruff check src tests scripts`.
- Preprocessing = the paper's: `mdanlp.preprocess.paper_tokenize_many` on training and on new text.
- One model per task, intra + inter combined; valence merged with `PAPER_MERGES`.
- Task ids (= column stems): `performance`, `attribution`, and the eight slugs in `codebook.PAPER_TARGETS` values.
- Chain order: Level 2 only where Level 1 = `performance`; Level 3 only where Level 2 = `with_attribution`.
- Output never overwrites the input file. Errors from user input are one-line `UserError`s (exit 2).
- No personal paths, names of local folders or email addresses in any committed file.
- `legacy/ML_Comparison.ipynb` stays byte-identical to the original (blob `de1cd169873828cca3322cab6c00a975ad672d57`).

## Review Focus

1. **Empty, missing or non-text cells in the user's text column** (blank rows, numbers from Excel, NaN) — must not crash; those rows get empty predictions. Test in Task 1 (`test_label_statements_blank_rows_get_empty_predictions`).
2. **Chain where no statement passes a level** (e.g. all non-performance) — later levels' columns exist and are empty, no crash. Test in Task 1.
3. **Stale or broken cache** — after a scikit-learn upgrade or changed training files the cache key changes and models retrain; an unreadable cache file is retrained, not a traceback. Test in Task 1 (`test_corrupt_cache_file_is_retrained`, `test_cache_key_changes_with_training_data`).
4. **User file already has a column with a prediction's name** — predictions use the prefix `pred_` (`pred_performance`, `pred_performance_confidence`), so user columns are never overwritten. Test in Task 2.
5. **Typed statements with `--data` also given, or neither** — one-line error "give either --data or --text". Test in Task 2.

---

### Task 1: `mdanlp.label` — train, cache, apply

**Files:**
- Create: `src/mdanlp/label.py`
- Test: `tests/test_label.py`

**Interfaces:**
- Consumes: `io.load_training(level, dimension=None, setting=None, root)`, `codebook.PAPER_TARGETS`, `codebook.PAPER_MERGES`, `preprocess.paper_tokenize_many(texts) -> list[str]`, `paths.training_dir()`, `classify.imbalance_ratio`, `classify.SMOTE_THRESHOLD`.
- Produces:
  - `TASKS: dict[str, int]` — task id → level (`{"performance": 1, "attribution": 2, "effect_nature": 3, ...}` in `PAPER_TARGETS` order).
  - `LABEL_SETTINGS: dict[str, dict]` — per task `{"C": float, "kernel": str, "max_features": int|None, "ngram_range": tuple}`; Task 1 fills every task with `{"C": 1, "kernel": "linear", "max_features": None, "ngram_range": (1, 2)}` (Task 3 replaces them).
  - `EXPECTED_ACCURACY: dict[str, float | None]` — `None` until Task 3.
  - `cache_dir() -> Path` — `MDANLP_CACHE_DIR` or `~/.cache/mdanlp`, plus subfolder `f"{__version__}-sklearn{sklearn.__version__}-{hash12}"` where `hash12` = first 12 hex of sha256 over the three training files' bytes (missing files skipped).
  - `build_model(task: str, settings: dict) -> Pipeline` — TF-IDF (`stop_words="english"`, `strip_accents="unicode"`) + optional SMOTE (binary and `imbalance_ratio > SMOTE_THRESHOLD`, as the paper) + `SVC(probability=True, random_state=0)`.
  - `training_data(task: str) -> tuple[list[str], list[str]]`.
  - `get_models(tasks: list[str], retrain: bool = False, progress=print) -> dict[str, Pipeline]` — load `<cache>/<task>.joblib` or train and save; unreadable file → retrain.
  - `train_custom(texts, labels) -> Pipeline` — default settings, no cache; raises `ValueError` if a class has < 2 examples.
  - `predict(model, texts) -> pd.DataFrame` with columns `label`, `confidence` — label = class with the highest `predict_proba` (keeps label and confidence consistent), confidence rounded to 3 decimals; blank/NaN/non-string-empty texts → `""` / `NaN` and are not sent to the model.
  - `label_statements(texts, level: str = "all", targets: list[str] | None = None, retrain=False, progress=print) -> pd.DataFrame` — columns `pred_<task>`, `pred_<task>_confidence` for the tasks run; `level` in `{"1","2","3","all"}`; `targets` limits Level 3.

- [ ] **Step 1: Write the failing tests** in `tests/test_label.py`. Fixture `tiny` (monkeypatch `MDANLP_TRAINING_DIR` to a tmp folder with the three training CSVs, ~12 statements per class, intra and inter rows, valence with `negative`/`unchanged`/`positive`; `MDANLP_CACHE_DIR` to tmp). Tests:
  - `test_tasks_cover_three_levels`: `TASKS["performance"] == 1`, `TASKS["attribution"] == 2`, `len([t for t, l in TASKS.items() if l == 3]) == 8`.
  - `test_level1_alone_gives_label_and_confidence`: `label_statements(["Revenue rose 10% on strong demand."], level="1")` has columns `["pred_performance", "pred_performance_confidence"]`, label in `{"performance", "non_performance"}`, `0 <= confidence <= 1`.
  - `test_chain_skips_rows_that_fail_a_level`: with a non-performance sentence, its `pred_attribution` and all `pred_<level3>` are `""`.
  - `test_chain_with_no_performance_rows_keeps_empty_columns`: all non-performance → 20 prediction columns present (2 + 2 + 16), level 2/3 all empty.
  - `test_label_statements_blank_rows_get_empty_predictions`: inputs `["", None, float("nan"), "Sales grew."]` → rows 0–2 empty label, NaN confidence; row 3 labelled.
  - `test_valence_is_merged`: `pred_effect_valence` values ⊆ `{"positive", "negative_or_unchanged", ""}`.
  - `test_models_are_cached_and_reused`: second `get_models(["performance"])` call does not call `progress` with a "training" message; `.joblib` file exists in `cache_dir()`.
  - `test_cache_key_changes_with_training_data`: `cache_dir()` differs after appending a row to the level-1 CSV.
  - `test_corrupt_cache_file_is_retrained`: write garbage to `<cache>/performance.joblib` → `get_models(["performance"])` works.
  - `test_train_custom_rejects_singleton_class`: `pytest.raises(ValueError, match="fewer than 2")`.
- [ ] **Step 2: Run** `.venv/Scripts/python -m pytest -q tests/test_label.py` — Expected: FAIL (`ModuleNotFoundError: mdanlp.label`).
- [ ] **Step 3: Implement** `src/mdanlp/label.py` per the Interfaces block.
- [ ] **Step 4: Run** the test file — Expected: all PASS. Then full suite + ruff — Expected: green.
- [ ] **Step 5: Commit** `feat: ready-trained SVM classifiers (mdanlp.label)`.

### Task 2: `mdanlp label` command

**Files:**
- Modify: `src/mdanlp/cli.py`
- Test: `tests/test_cli.py`

**Interfaces:**
- Consumes: Task 1's `label_statements`, `train_custom`, `predict`, `TASKS`, `EXPECTED_ACCURACY`; existing `_read_user_csv`, `_exists`, `_target`-style validation, `UserError`.
- Produces: subcommand `label` with `--data PATH`, `--text TEXT` (append), `--text-col` (default `text`), `--level {1,2,3,all}` (default `all`), `--target` (slug or A1..B4; only with level 3/all), `--train-data PATH`, `--label-col` (default `label`), `--retrain`, `--out PATH`. Reads `.csv` (any encoding) and `.xlsx` (first sheet, `dtype=str`); writes same format to `--out` or `outputs/label-<date-time>/<stem>_labelled.<ext>`; `--text` prints a table (statement truncated to 60 chars, then label + confidence per task) and writes only if `--out`. Prints expected accuracy per task when known. With `--train-data` one custom model is trained and its columns are `pred_<label-col>`, `pred_<label-col>_confidence`.

- [ ] **Step 1: Write the failing tests** (use the `tiny` training setup from Task 1 via a shared helper in `tests/conftest.py`, `tiny_training`):
  - `test_label_typed_statement_prints_result`: `main(["label", "--text", "Revenue rose.", "--level", "1"]) == 0`, stdout contains `pred_performance` or `performance`.
  - `test_label_csv_writes_new_file_and_keeps_user_columns`: input CSV has columns `text, performance`; output file exists, input unchanged, output has `performance` (user's) and `pred_performance`.
  - `test_label_xlsx_roundtrip`: `.xlsx` in → `.xlsx` out with same row count.
  - `test_label_needs_exactly_one_input` (parametrized: neither; both) → exit 2, stderr contains `either --data or --text`, no traceback.
  - `test_label_missing_text_column_is_one_line_error`.
  - `test_label_with_own_training_data`: `--train-data` CSV with `code` column → output has `pred_code`.
- [ ] **Step 2: Run** — Expected: FAIL (`invalid choice: 'label'`).
- [ ] **Step 3: Implement** `cmd_label` and the parser entry in `cli.py`.
- [ ] **Step 4: Run** tests, full suite, ruff — Expected: green.
- [ ] **Step 5: Commit** `feat: mdanlp label command`.

### Task 3: Freeze settings and expected accuracy from the real data

**Files:**
- Create: `scripts/choose_label_settings.py`
- Modify: `src/mdanlp/label.py` (`LABEL_SETTINGS`, `EXPECTED_ACCURACY`)
- Create: `docs/results/label_settings.csv`

**Interfaces:**
- Consumes: `label.training_data`, `label.build_model`, the paper's SVM grid (`classify.PAPER_GRIDS["svm"]`) and `classify.TFIDF_GRID` minus `stop_words`/`strip_accents` (fixed).
- Produces: per task the best settings by 5-fold stratified CV accuracy (`random_state=0`) on the combined training data, written to `docs/results/label_settings.csv` (task, settings, cv_accuracy, n) and pasted into `LABEL_SETTINGS` / `EXPECTED_ACCURACY` (rounded to 2 decimals).

- [ ] **Step 1: Write the failing test** `test_settings_are_frozen_for_every_task` in `tests/test_label.py`: every task in `TASKS` has an entry in `LABEL_SETTINGS` with keys `{"C","kernel","max_features","ngram_range"}` and `EXPECTED_ACCURACY[task]` is a float in `(0.5, 1.0]`.
- [ ] **Step 2: Run** — Expected: FAIL (`EXPECTED_ACCURACY` values are `None`).
- [ ] **Step 3: Write and run** `scripts/choose_label_settings.py` (CV with `probability=False` for speed; expected runtime well under an hour); paste results into `label.py`.
- [ ] **Step 4: Run** the test, full suite, ruff — Expected: green. Sanity: `mdanlp label --text "Revenue increased by 12% thanks to strong demand in Asia."` on the real data — Expected: `performance`, `with_attribution`, a plausible Level 3 row; first run under ~3 minutes, second run seconds.
- [ ] **Step 5: Commit** `feat: frozen SVM settings for mdanlp label`.

### Task 4: Docs and example notebook

**Files:**
- Modify: `README.md` (section "Label your own statements": typed, file, single level, own training data, expected-accuracy table from `docs/results/label_settings.csv`, the 2003-data caveat, first-run training note, cache location)
- Create: `notebooks/05_label_statements.ipynb` (generated, executed, outputs kept)
- Modify: `tests` nbmake run list if notebooks are enumerated

- [ ] **Step 1:** Write the README section and notebook (load a few example statements, `label_statements` chain, single level, confidence filter "check rows below 0.7").
- [ ] **Step 2: Run** `.venv/Scripts/python -m pytest --nbmake notebooks/05_label_statements.ipynb` — Expected: PASS.
- [ ] **Step 3: Commit** `docs: label your own statements`.

### Task 5: Revised root `ML_Comparison.ipynb`

**Files:**
- Modify: `ML_Comparison.ipynb` (replaced)
- Modify: `README.md`, `legacy/README.md` (root notebook is revised; original in `legacy/`)

- [ ] **Step 1:** Build the notebook per spec section "Revised ML_Comparison.ipynb": intro cell with link to `legacy/ML_Comparison.ipynb`; data loading per level; `QUICK = True` switch → `run_task(..., quick=QUICK, cv=3 if QUICK else 10)` for each paper task in the original notebook's order; comparison table read from `docs/results/paper_mode/results.csv` + the paper's values (reuse `scripts/compare_with_paper.py` data); last section with `label_statements`.
- [ ] **Step 2: Run** `.venv/Scripts/python -m pytest --nbmake ML_Comparison.ipynb` with outputs kept — Expected: PASS. Check `git rev-parse HEAD:legacy/ML_Comparison.ipynb` = `de1cd169873828cca3322cab6c00a975ad672d57`.
- [ ] **Step 3: Commit** `docs: revised ML_Comparison notebook (original kept in legacy/)`.

### Task 6: Final check

- [ ] **Step 1:** Full suite + ruff + a scan of all committed files for local user names and folder paths (Expected: none).
- [ ] **Step 2:** Whole-branch review of the new commits by a fresh reviewer; fix Critical/Important with TDD.
- [ ] **Step 3:** Ask the user before pushing.
