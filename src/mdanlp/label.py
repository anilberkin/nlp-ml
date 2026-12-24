"""Ready-trained classifiers: code new statements the way Berkin et al. (2023) did.

One SVM per task (Level 1, Level 2 and the eight Level 3 characteristics), trained on the
bundled training data (intra- and inter-sentential statements together) with settings chosen
once by ``scripts/choose_label_settings.py``. Models are trained on first use and cached in
``MDANLP_CACHE_DIR`` (default ``~/.cache/mdanlp``); the cache folder name contains the package
and scikit-learn versions and a hash of the training files, so updates retrain automatically.

    >>> from mdanlp.label import label_statements
    >>> label_statements(["Revenue rose 12% thanks to strong demand in Asia."])
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from collections import Counter
from pathlib import Path

import imblearn
import joblib
import numpy as np
import pandas as pd
import sklearn
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import SVC

from mdanlp import __version__
from mdanlp.classify import SMOTE_RATIO, SMOTE_THRESHOLD, imbalance_ratio
from mdanlp.codebook import PAPER_MERGES, PAPER_TARGETS
from mdanlp.io import TRAINING_FILES, load_training
from mdanlp.paths import training_dir
from mdanlp.preprocess import paper_tokenize_many

TASKS: dict[str, int] = {"performance": 1, "attribution": 2,
                         **{slug: 3 for slug in PAPER_TARGETS.values()}}
LEVEL_PASS = {"performance": "performance", "attribution": "with_attribution"}

# Output wording, as in the Codebook sheet of the public dataset.
READABLE = {
    "performance": "Performance", "non_performance": "Non-performance",
    "with_attribution": "With attribution", "without_attribution": "Without attribution",
    "income_earnings_profit": "Income/earnings/profit", "negative_or_unchanged":
    "Negative or unchanged", "company_as_a_whole": "Company as a whole",
    "accounting_technical": "Accounting/technical",
}

# What each output column means (shown on the "About these columns" sheet).
TASK_DESCRIPTIONS = {
    "performance": "Level 1: is this a statement about the company's performance?",
    "attribution": "Level 2: does the performance statement give a cause (attribution)?",
    "effect_nature": "A1: what performance is explained (revenue, expenses, income)?",
    "effect_valence": "A2: is the performance positive, or negative/unchanged?",
    "effect_expression": "A3: is the performance stated in numbers (quantitative) or words?",
    "effect_level": "A4: is it about a segment or the company as a whole?",
    "antecedent_direction": "B1: does the cause push in the same direction as the effect?",
    "antecedent_expression": "B2: is the cause stated in numbers (quantitative) or words?",
    "explanation_nature": "B3: is the cause a real-world cause or an accounting/technical one?",
    "locus_of_causality": "B4: is the cause inside the company (internal) or outside (external)?",
}

# Bump when build_model or the preprocessing changes, so cached models are retrained.
MODEL_FORMAT = 1

# Ready-trained classifiers shipped with the package (built by scripts/build_pretrained.py).
PRETRAINED_DIR = Path(__file__).parent / "pretrained"
PRETRAINED_FILE = "label_models.joblib"
PRETRAINED_INFO = "label_models.json"

DEFAULT_SETTINGS = {"C": 1, "kernel": "linear", "max_features": None, "ngram_range": (1, 2)}
# Chosen by scripts/choose_label_settings.py (5-fold CV, near-duplicates kept in one fold);
# see docs/results/label_settings.csv.
LABEL_SETTINGS: dict[str, dict] = {
    "performance": {"C": 1, "kernel": "rbf", "max_features": None, "ngram_range": (1, 2)},
    "attribution": {"C": 8, "kernel": "rbf", "max_features": None, "ngram_range": (1, 1)},
    "effect_nature": {"C": 1, "kernel": "linear", "max_features": None, "ngram_range": (1, 2)},
    "effect_valence": {"C": 8, "kernel": "rbf", "max_features": None, "ngram_range": (1, 2)},
    "effect_expression": {"C": 1, "kernel": "linear", "max_features": None, "ngram_range": (1, 2)},
    "effect_level": {"C": 8, "kernel": "rbf", "max_features": None, "ngram_range": (1, 2)},
    "antecedent_direction": {"C": 1, "kernel": "rbf", "max_features": 1500, "ngram_range": (1, 1)},
    "antecedent_expression": {"C": 12, "kernel": "rbf", "max_features": 5000, "ngram_range": (1, 2)},
    "explanation_nature": {"C": 64, "kernel": "rbf", "max_features": None, "ngram_range": (1, 2)},
    "locus_of_causality": {"C": 8, "kernel": "rbf", "max_features": None, "ngram_range": (1, 1)},
}
EXPECTED_ACCURACY: dict[str, float | None] = {
    "performance": 0.86,
    "attribution": 0.8,
    "effect_nature": 0.92,
    "effect_valence": 0.82,
    "effect_expression": 0.86,
    "effect_level": 0.83,
    "antecedent_direction": 0.91,
    "antecedent_expression": 0.85,
    "explanation_nature": 0.76,
    "locus_of_causality": 0.86,
}


def near_duplicate_groups(texts, prefix: int = 60) -> list[str]:
    """Group statements that start with the same words (the same effect sentence with a
    different cause), so cross-validation keeps them on one side of a fold."""
    return [" ".join(str(t).lower().split())[:prefix] for t in texts]


def readable(value: str) -> str:
    """Plain wording for a predicted class, e.g. ``non_performance`` -> ``Non-performance``."""
    if not value:
        return value
    return READABLE.get(value, value.replace("_", " ").capitalize())


def _silent(*_args) -> None:
    pass


def _data_key() -> str:
    """Fingerprint of what the classifiers learn from: training files, settings, model format."""
    digest = hashlib.sha256()
    root = training_dir()
    for name in TRAINING_FILES.values():
        path = root / name
        if path.exists():
            digest.update(path.read_bytes())
    digest.update(json.dumps(LABEL_SETTINGS, sort_keys=True, default=str).encode())
    digest.update(str(MODEL_FORMAT).encode())
    return digest.hexdigest()


def _library_versions() -> dict[str, str]:
    """Libraries a saved model depends on (numpy: major version only)."""
    return {"scikit-learn": sklearn.__version__, "imbalanced-learn": imblearn.__version__,
            "numpy": np.__version__.split(".")[0]}


def cache_dir() -> Path:
    """Where trained models are kept for the current package, library and training data."""
    base = Path(os.environ.get("MDANLP_CACHE_DIR", Path.home() / ".cache" / "mdanlp"))
    digest = hashlib.sha256(f"{_data_key()}-{imblearn.__version__}-{np.__version__}".encode())
    return base / f"{__version__}-sklearn{sklearn.__version__}-{digest.hexdigest()[:12]}"


def save_pretrained(folder: Path, tasks: list[str] | None = None, progress=print) -> None:
    """Train the classifiers and save them as the ready-trained set shipped with the package.

    Writes ``label_models.joblib`` (the models), ``label_models.json`` (what they were built
    from) and ``requirements.txt`` (the exact library versions needed to load them).
    """
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    models = {}
    for task in tasks or list(TASKS):
        progress(f"training the {task} classifier...")
        models[task] = _fit(*training_data(task), LABEL_SETTINGS[task])
    joblib.dump(models, folder / PRETRAINED_FILE, compress=3)
    versions = _library_versions()
    info = {**versions, "data_key": _data_key(), "tasks": list(models)}
    (folder / PRETRAINED_INFO).write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    (folder / "requirements.txt").write_text(
        "# Exact versions the ready-trained classifiers were saved with.\n"
        f"scikit-learn=={versions['scikit-learn']}\n"
        f"imbalanced-learn=={versions['imbalanced-learn']}\n", encoding="utf-8")


_PRETRAINED_MEMO: dict = {}


def _pretrained() -> dict:
    """The shipped ready-trained classifiers, if they fit this installation; else nothing.

    They are used only when the library versions and the training data are the ones they
    were built with; otherwise the classifiers are trained (and cached) as before.
    """
    info_path, model_path = PRETRAINED_DIR / PRETRAINED_INFO, PRETRAINED_DIR / PRETRAINED_FILE
    try:
        key = (str(PRETRAINED_DIR), info_path.stat().st_mtime_ns, model_path.stat().st_mtime_ns)
    except OSError:
        return {}
    if key not in _PRETRAINED_MEMO:
        models = {}
        try:
            info = json.loads(info_path.read_text(encoding="utf-8"))
            fits = (all(info.get(k) == v for k, v in _library_versions().items())
                    and info.get("data_key") == _data_key())
            if fits:
                models = joblib.load(model_path)
        except Exception:  # noqa: BLE001 - an unreadable file just means: train instead
            models = {}
        _PRETRAINED_MEMO[key] = models
    return _PRETRAINED_MEMO[key]


def build_model(labels: list[str], settings: dict, calibrated: bool = True) -> Pipeline:
    """TF-IDF + (SMOTE as in the paper, if binary and imbalanced) + SVM.

    ``calibrated=True`` wraps the SVM in ``CalibratedClassifierCV`` (5-fold, one model) so it
    gives probabilities, used as the confidence; ``False`` gives the plain SVM for tuning.
    """
    steps = [("tfidf", TfidfVectorizer(stop_words="english", strip_accents="unicode",
                                       max_features=settings["max_features"],
                                       ngram_range=tuple(settings["ngram_range"])))]
    counts = Counter(labels)
    if len(counts) == 2 and imbalance_ratio(labels) > SMOTE_THRESHOLD:
        k = max(1, min(5, min(counts.values()) - 1))
        steps.append(("smote", SMOTE(sampling_strategy=SMOTE_RATIO, k_neighbors=k,
                                     random_state=0)))
    svm = SVC(C=settings["C"], kernel=settings["kernel"], random_state=0)
    if calibrated:
        smallest = min(counts.values())
        svm = CalibratedClassifierCV(svm, ensemble=False, cv=max(2, min(5, smallest)))
    steps.append(("clf", svm))
    return Pipeline(steps)


def training_data(task: str) -> tuple[list[str], list[str]]:
    """Texts and labels of one task from the bundled training data (intra + inter)."""
    level = TASKS[task]
    root = training_dir()
    df = load_training(level, task if level == 3 else None, root=root)
    labels = df["label"].replace(PAPER_MERGES.get(task, {}))
    return df["text"].tolist(), labels.tolist()


def _check_classes(labels: list[str]) -> None:
    few = sorted(c for c, n in Counter(labels).items() if n < 2)
    if len(set(labels)) < 2:
        raise ValueError("need at least two classes to train a classifier")
    if few:
        raise ValueError(f"classes with fewer than 2 examples cannot be trained: {few}")


def _fit(texts: list[str], labels: list[str], settings: dict) -> Pipeline:
    _check_classes(labels)
    model = build_model(labels, settings)
    model.fit(paper_tokenize_many(texts), labels)
    return model


def _load(path: Path):
    """A cached model, or None if it is missing or unreadable (it is then retrained)."""
    if not path.exists():
        return None
    try:
        return joblib.load(path)
    except Exception:  # noqa: BLE001 - any unreadable cache file is simply rebuilt
        return None


def get_models(tasks: list[str], retrain: bool = False, progress=print) -> dict[str, Pipeline]:
    """Load the cached model of each task, training (and caching) the ones that are missing."""
    folder = cache_dir()
    shipped = {} if retrain else _pretrained()
    models = {}
    for task in tasks:
        if task in shipped:
            models[task] = shipped[task]
            continue
        path = folder / f"{task}.joblib"
        cached = None if retrain else _load(path)
        if cached is not None:
            models[task] = cached
            continue
        progress(f"training the {task} classifier (first use only)...")
        texts, labels = training_data(task)
        models[task] = _fit(texts, labels, LABEL_SETTINGS[task])
        try:
            _save(models[task], path)
        except OSError as exc:
            progress(f"could not save the {task} classifier to {folder} ({exc.strerror or exc});"
                     " it will be retrained next time. Set MDANLP_CACHE_DIR to a writable"
                     " folder to keep it.")
    return models


def _save(model, path: Path) -> None:
    """Write via a temporary file, so a run that reads the cache never sees half a model."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    os.close(fd)
    try:
        joblib.dump(model, tmp)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def train_custom(texts, labels) -> Pipeline:
    """Train one classifier on the user's own labelled statements (default settings, no cache)."""
    texts = ["" if _blank(t) else str(t) for t in texts]
    return _fit(texts, [str(lab) for lab in labels], DEFAULT_SETTINGS)


def _blank(text) -> bool:
    if text is None or (not isinstance(text, str) and pd.isna(text)):
        return True
    return not str(text).strip()


def predict(model: Pipeline, texts) -> pd.DataFrame:
    """Label, confidence (probability of that label) and the probability of every class
    (``{class: p}``, in plain wording) per text; blank texts stay empty."""
    texts = list(texts)
    out = pd.DataFrame({"label": [""] * len(texts), "confidence": [np.nan] * len(texts),
                        "probabilities": [{} for _ in texts]})
    idx = [i for i, t in enumerate(texts) if not _blank(t)]
    docs = paper_tokenize_many([str(texts[i]) for i in idx]) if idx else []
    # Cells with no words left after cleaning (numbers, "-", "n/a") are not statements.
    keep = [(i, d) for i, d in zip(idx, docs) if d.strip()]
    idx, docs = [i for i, _ in keep], [d for _, d in keep]
    if idx:
        proba = model.predict_proba(docs)
        best = proba.argmax(axis=1)
        out.loc[idx, "label"] = model.classes_[best]
        out.loc[idx, "confidence"] = proba.max(axis=1).round(3)
        for i, p in zip(idx, proba):
            out.at[i, "probabilities"] = {readable(c): round(float(v), 3)
                                          for c, v in zip(model.classes_, p)}
    return out


def tasks_for(level: str = "all", targets: list[str] | None = None) -> list[str]:
    """Task ids to run for a level (``"1"``, ``"2"``, ``"3"`` or ``"all"``)."""
    if level not in {"1", "2", "3", "all"}:
        raise ValueError(f"level must be 1, 2, 3 or all, got {level!r}")
    wanted = [t for t, lvl in TASKS.items() if level == "all" or str(lvl) == level]
    return [t for t in wanted if TASKS[t] < 3 or not targets or t in targets]


def label_statements(texts, level: str = "all", targets: list[str] | None = None,
                     retrain: bool = False, progress=print,
                     probabilities: bool = False) -> pd.DataFrame:
    """Predict the paper's codes for statements.

    ``level="all"`` runs the paper's chain: Level 2 only for statements Level 1 calls
    performance, Level 3 only for those Level 2 calls attributional. Columns:
    ``predicted_<task>`` (plain wording) and ``confidence_<task>`` (0-1); statements a level
    skips stay empty. ``probabilities=True`` adds ``probabilities_<task>``: the probability
    of every class, ``{class: p}`` (empty for skipped statements).
    """
    texts = list(texts)
    tasks = tasks_for(level, targets)
    models = get_models(tasks, retrain=retrain, progress=progress or _silent)
    active = pd.Series([not _blank(t) for t in texts])
    columns = {}
    for task in tasks:
        current = [t if ok else None for t, ok in zip(texts, active)]
        res = predict(models[task], current)
        columns[f"predicted_{task}"] = [readable(v) for v in res["label"]]
        columns[f"confidence_{task}"] = res["confidence"].tolist()
        if probabilities:
            columns[f"probabilities_{task}"] = res["probabilities"].tolist()
        if level == "all" and task in LEVEL_PASS:
            active = active & (res["label"] == LEVEL_PASS[task])
    return pd.DataFrame(columns)


def statement_table(row: pd.Series) -> pd.DataFrame:
    """One statement's predictions as a readable table: one row per question asked.

    ``row`` is a row of :func:`label_statements`' output. Levels the paper's chain did not
    reach (e.g. Level 2 for a non-performance statement) are shown as ``"not asked"``. With
    ``probabilities=True`` output, a ``Probabilities`` column holds ``{class: p}`` per row.
    """
    columns = ["Code", "Question", "Answer", "Confidence", "Expected accuracy"]
    with_probs = any(k.startswith("probabilities_") for k in row.index)
    if with_probs:
        columns.append("Probabilities")
    rows = []
    for task in TASKS:
        if f"predicted_{task}" not in row.index:
            continue
        code, question = TASK_DESCRIPTIONS[task].split(": ", 1)
        answer = row[f"predicted_{task}"]
        asked = not _blank(answer)
        entry = {"Code": code, "Question": question[:1].upper() + question[1:],
                 "Answer": answer if asked else "not asked",
                 "Confidence": row.get(f"confidence_{task}") if asked else np.nan,
                 "Expected accuracy": EXPECTED_ACCURACY.get(task)}
        if with_probs:
            probs = row.get(f"probabilities_{task}")
            entry["Probabilities"] = dict(probs) if asked and isinstance(probs, dict) else {}
        rows.append(entry)
    return pd.DataFrame(rows, columns=columns)
