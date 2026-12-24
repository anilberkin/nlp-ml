"""Choose the SVM settings of the ready-trained classifiers (``mdanlp label``) and estimate
how accurate they are.

For each task, the paper's SVM grid (C, kernel) and TF-IDF grid (max_features, ngram_range)
are searched with 5-fold cross-validation on all training statements (intra and inter
together). Folds are *grouped*: statements that share their opening words (the same effect
sentence paired with a different cause) stay on the same side of a fold, so the estimate is
not inflated by near-duplicates. For the chosen settings the script also reports

- ``baseline``: the accuracy of always predicting the most common class;
- ``balanced_accuracy``: the mean of the per-class recalls;
- ``minority_recall``: the share of the rarest class that is found.

Results go to docs/results/label_settings.csv and are then copied into
``mdanlp.label.LABEL_SETTINGS`` and ``EXPECTED_ACCURACY``. Takes about 15 minutes.

    python scripts/choose_label_settings.py
"""

import time
from collections import Counter

import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, recall_score
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold, cross_val_predict

from mdanlp.classify import PAPER_GRIDS, TFIDF_GRID
from mdanlp.label import (
    DEFAULT_SETTINGS,
    TASKS,
    build_model,
    near_duplicate_groups,
    training_data,
)
from mdanlp.paths import REPO_ROOT
from mdanlp.preprocess import paper_tokenize_many

GRID = {**PAPER_GRIDS["svm"][1],
        "tfidf__max_features": TFIDF_GRID["tfidf__max_features"],
        "tfidf__ngram_range": TFIDF_GRID["tfidf__ngram_range"]}

if __name__ == "__main__":
    rows, tokenized = [], {}
    for task in TASKS:
        start = time.perf_counter()
        texts, labels = training_data(task)
        missing = [t for t in set(texts) if t not in tokenized]
        tokenized.update(zip(missing, paper_tokenize_many(missing)))
        docs = [tokenized[t] for t in texts]
        groups = near_duplicate_groups(texts)
        folds = StratifiedGroupKFold(5, shuffle=True, random_state=0)
        model = build_model(labels, DEFAULT_SETTINGS, calibrated=False)
        search = GridSearchCV(model, GRID, scoring="accuracy", n_jobs=-1, cv=folds)
        search.fit(docs, labels, groups=groups)
        pred = cross_val_predict(search.best_estimator_, docs, labels, groups=groups, cv=folds,
                                 n_jobs=-1)
        counts = Counter(labels)
        rarest = min(counts, key=counts.get)
        best = search.best_params_
        rows.append({
            "task": task, "n": len(labels),
            "accuracy": round(accuracy_score(labels, pred), 4),
            "baseline": round(max(counts.values()) / len(labels), 4),
            "balanced_accuracy": round(balanced_accuracy_score(labels, pred), 4),
            "minority_class": rarest,
            "minority_recall": round(recall_score(labels, pred, labels=[rarest],
                                                  average="macro"), 4),
            "C": best["clf__C"], "kernel": best["clf__kernel"],
            "max_features": best["tfidf__max_features"] or "",
            "ngram_range": str(best["tfidf__ngram_range"])})
        print(rows[-1], f"{time.perf_counter() - start:.0f}s", flush=True)
    out = REPO_ROOT / "docs" / "results" / "label_settings.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"wrote {out}")
