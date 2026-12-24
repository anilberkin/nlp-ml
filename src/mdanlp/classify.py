"""Paper-mode classification (Berkin, Aerts & Van Caneghem 2023, section 3).

TF-IDF (uni- and bigrams) -> optional SMOTE -> one of five classifiers, tuned with
GridSearchCV (10-fold) on an 85/15 train-test split. Grids follow the paper's footnotes 12-19.
"""

from __future__ import annotations

import time
import warnings
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from mdanlp.codebook import PAPER_MERGES, PAPER_TARGETS
from mdanlp.io import load_training
from mdanlp.paths import TRAINING_DIR

MODELS = ["nb", "lr", "svm", "rf", "dt"]
MODEL_NAMES = {"nb": "Naive Bayes", "lr": "Logistic regression", "svm": "Support vector machine",
               "rf": "Random forest", "dt": "Decision tree"}
TEST_SIZE = 0.15
SPLIT_SEED = 3561
SMOTE_THRESHOLD = 4.5  # imbalance ratio above which SMOTE is applied (paper section 3.1)
SMOTE_RATIO = 0.5  # minority:majority after SMOTE = 1:2

TFIDF_GRID = {
    "tfidf__stop_words": ["english"],
    "tfidf__strip_accents": ["unicode"],
    "tfidf__max_features": [None, 1500, 5000],
    "tfidf__ngram_range": [(1, 1), (1, 2)],
}
PAPER_GRIDS = {
    "nb": (MultinomialNB, {"clf__alpha": [0.01, 0.1, 1.0]}),
    "lr": (lambda: LogisticRegression(max_iter=1000),
           {"clf__random_state": [None, 42, 100],
            "clf__solver": ["lbfgs", "newton-cg", "sag", "saga"]}),
    "svm": (SVC, {"clf__C": [1, 8, 12, 64], "clf__kernel": ["linear", "rbf"]}),
    "rf": (lambda: RandomForestClassifier(random_state=0),
           {"clf__n_estimators": [10, 100, 1000],
            "clf__max_depth": [None, 5, 10, 100, 1000]}),
    "dt": (lambda: DecisionTreeClassifier(random_state=0),
           {"clf__max_depth": [None, 5, 10, 100, 1000],
            "clf__min_samples_leaf": [0.04, 0.06, 0.08, 1]}),
}
# Small grids for demos, notebooks and tests (`--quick`).
QUICK_TFIDF_GRID = {"tfidf__stop_words": ["english"], "tfidf__ngram_range": [(1, 2)]}
QUICK_GRIDS = {
    "nb": (PAPER_GRIDS["nb"][0], {"clf__alpha": [0.1]}),
    "lr": (PAPER_GRIDS["lr"][0], {"clf__solver": ["lbfgs"]}),
    "svm": (SVC, {"clf__C": [1], "clf__kernel": ["linear"]}),
    "rf": (PAPER_GRIDS["rf"][0], {"clf__n_estimators": [100]}),
    "dt": (PAPER_GRIDS["dt"][0], {"clf__min_samples_leaf": [1]}),
}


@dataclass
class TaskResult:
    results: pd.DataFrame
    reports: dict[str, str] = field(default_factory=dict)
    confusion: dict[str, pd.DataFrame] = field(default_factory=dict)


def imbalance_ratio(labels) -> float:
    counts = Counter(labels)
    return max(counts.values()) / min(counts.values())


def build_pipeline(model: str, use_smote: bool, smote_k: int = 5) -> Pipeline:
    steps = [("tfidf", TfidfVectorizer())]
    if use_smote:
        steps.append(("smote", SMOTE(sampling_strategy=SMOTE_RATIO, k_neighbors=smote_k,
                                     random_state=42)))
    steps.append(("clf", PAPER_GRIDS[model][0]()))
    return Pipeline(steps)


def _tokenize_all(texts: list[str]) -> list[str]:
    from mdanlp.preprocess import paper_tokenize_many

    return paper_tokenize_many(texts)


def run_task(texts: list[str], labels: list[str], models: list[str] | None = None, cv: int = 10,
             preprocess: bool = True, quick: bool = False, n_jobs: int = -1) -> TaskResult:
    """Train and evaluate each model on one labelled dataset, the way the paper did."""
    models = models or MODELS
    labels = [str(lab) for lab in labels]
    if len(set(labels)) < 2:
        raise ValueError("need at least two classes to classify")
    few = sorted(c for c, n in Counter(labels).items() if n < 2)
    if few:
        raise ValueError(f"classes with fewer than 2 examples cannot be split or cross-validated:"
                         f" {few}")
    docs = _tokenize_all(list(texts)) if preprocess else list(texts)
    x_train, x_test, y_train, y_test = train_test_split(
        docs, labels, test_size=TEST_SIZE, random_state=SPLIT_SEED, stratify=labels)
    smallest = min(Counter(y_train).values())
    if smallest < cv:
        new_cv = max(2, smallest)
        if smallest < 2:
            raise ValueError("a class has fewer than 2 training examples; cannot cross-validate")
        warnings.warn(f"smallest class has {smallest} training examples; cv reduced from {cv} "
                      f"to {new_cv}", UserWarning, stacklevel=2)
        cv = new_cv
    use_smote = len(set(labels)) == 2 and imbalance_ratio(labels) > SMOTE_THRESHOLD
    # SMOTE needs k_neighbors < minority examples inside each cross-validation training fold.
    smote_k = max(1, min(5, smallest * (cv - 1) // cv - 1))
    grids = QUICK_GRIDS if quick else PAPER_GRIDS
    tfidf_grid = QUICK_TFIDF_GRID if quick else TFIDF_GRID
    classes = sorted(set(labels))

    rows, reports, confusion = [], {}, {}
    for model in models:
        grid = GridSearchCV(build_pipeline(model, use_smote, smote_k), {**tfidf_grid, **grids[model][1]},
                            scoring="accuracy", cv=cv, n_jobs=n_jobs)
        start = time.perf_counter()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=FutureWarning)
            grid.fit(x_train, y_train)
        wall = time.perf_counter() - start
        pred = grid.predict(x_test)
        rows.append({
            "model": model,
            "accuracy": accuracy_score(y_test, pred),
            "f1": f1_score(y_test, pred, average="weighted"),
            "cv_accuracy": grid.best_score_,
            "wall_time_s": round(wall, 1),
            "n_train": len(y_train),
            "n_test": len(y_test),
            "smote": use_smote,
            "best_params": str({k: v for k, v in grid.best_params_.items()}),
        })
        reports[model] = classification_report(y_test, pred, zero_division=0)
        confusion[model] = pd.DataFrame(confusion_matrix(y_test, pred, labels=classes),
                                        index=[f"true_{c}" for c in classes],
                                        columns=[f"pred_{c}" for c in classes])
    return TaskResult(pd.DataFrame(rows), reports, confusion)


@dataclass
class ClassificationTask:
    level: int | None
    task: str
    target: str
    setting: str
    texts: list[str]
    labels: list[str]


def paper_tasks(levels=(1, 2, 3), settings=("intra", "inter"), targets: list[str] | None = None,
                training_root: Path = TRAINING_DIR):
    """The paper's classification tasks (Tables 5-6), optionally limited to some level-3 targets
    (slugs such as ``"locus_of_causality"``)."""
    from mdanlp.preprocess import setting_from_sentences

    for level in levels:
        if level in (1, 2):
            df = load_training(level, root=training_root)
            df["setting"] = [setting_from_sentences(t) for t in df["text"]]
            target = "performance" if level == 1 else "attribution"
            for setting in settings:
                part = df[df["setting"] == setting]
                yield ClassificationTask(level, f"Level {level}", target, setting,
                                         part["text"].tolist(), part["label"].tolist())
        elif level == 3:
            for task, slug in PAPER_TARGETS.items():
                if targets and slug not in targets:
                    continue
                for setting in settings:
                    part = load_training(3, slug, setting, root=training_root)
                    labels = part["label"].replace(PAPER_MERGES.get(slug, {}))
                    yield ClassificationTask(level, task, slug, setting, part["text"].tolist(),
                                             labels.tolist())


def write_outputs(out_dir: Path, task: ClassificationTask, res: TaskResult) -> pd.DataFrame:
    """Write one task's confusion matrices and reports; return its rows for results.csv."""
    out_dir = Path(out_dir)
    (out_dir / "confusion").mkdir(parents=True, exist_ok=True)
    (out_dir / "reports").mkdir(parents=True, exist_ok=True)
    stem = "_".join(x for x in [task.task.replace(" ", ""), task.target, task.setting] if x)
    for model in res.results["model"]:
        res.confusion[model].to_csv(out_dir / "confusion" / f"{stem}_{model}.csv")
        (out_dir / "reports" / f"{stem}_{model}.txt").write_text(res.reports[model],
                                                                 encoding="utf-8")
    return res.results.assign(level=task.level, task=task.task, target=task.target,
                              setting=task.setting, n=len(task.labels))


def finish_outputs(frames: list[pd.DataFrame], out_dir: Path) -> pd.DataFrame:
    """Combine task rows into results.csv and results_table.md."""
    if not frames:
        raise ValueError("no task had at least two classes; nothing to report")
    results = pd.concat(frames, ignore_index=True)
    first = ["level", "task", "target", "setting", "n", "model"]
    results = results[first + [c for c in results.columns if c not in first]]
    results.to_csv(Path(out_dir) / "results.csv", index=False)
    _write_table(results, Path(out_dir) / "results_table.md")
    return results


def _write_table(results: pd.DataFrame, path: Path) -> None:
    lines = ["| Task | Model | " + " | ".join(
        f"{s} accuracy | {s} F1" for s in results["setting"].unique()) + " |"]
    lines.append("|" + "---|" * (2 + 2 * results["setting"].nunique()))
    for (task, model), grp in results.groupby(["task", "model"], sort=False):
        cells = []
        for s in results["setting"].unique():
            r = grp[grp["setting"] == s]
            cells += ([f"{r['accuracy'].iloc[0]:.2f}", f"{r['f1'].iloc[0]:.2f}"]
                      if len(r) else ["", ""])
        lines.append(f"| {task} | {model.upper()} | " + " | ".join(cells) + " |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_paper(levels=(1, 2, 3), settings=("intra", "inter"), out_dir: Path = Path("outputs/paper"),
              models: list[str] | None = None, quick: bool = False,
              training_root: Path = TRAINING_DIR, n_jobs: int = -1, preprocess: bool = True,
              targets: list[str] | None = None) -> pd.DataFrame:
    """Run the paper's three-level analysis and write results, reports and confusion matrices."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    frames = []
    for task in paper_tasks(levels, settings, targets, training_root):
        if len(set(task.labels)) < 2:
            print(f"skip {task.task} {task.setting}: fewer than two classes")
            continue
        print(f"{task.task} ({task.target}, {task.setting}, n={len(task.labels)})", flush=True)
        res = run_task(task.texts, task.labels, models=models, preprocess=preprocess,
                       quick=quick, n_jobs=n_jobs, cv=3 if quick else 10)
        frames.append(write_outputs(out_dir, task, res))
    return finish_outputs(frames, out_dir)
