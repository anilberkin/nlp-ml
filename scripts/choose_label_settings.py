"""Choose the SVM settings of the ready-trained classifiers (``mdanlp label``).

For each task, the paper's SVM grid (C, kernel) and TF-IDF grid (max_features, ngram_range) are
searched with 5-fold stratified cross-validation on all training statements (intra and inter
together). The best settings and their CV accuracy are written to
docs/results/label_settings.csv and then copied into ``mdanlp.label.LABEL_SETTINGS`` and
``EXPECTED_ACCURACY``. Takes about 15 minutes on a laptop.

    python scripts/choose_label_settings.py
"""

import time

import pandas as pd
from sklearn.model_selection import GridSearchCV, StratifiedKFold

from mdanlp.classify import PAPER_GRIDS, TFIDF_GRID
from mdanlp.label import DEFAULT_SETTINGS, TASKS, build_model, training_data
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
        missing = [t for t in texts if t not in tokenized]
        tokenized.update(zip(missing, paper_tokenize_many(missing)))
        docs = [tokenized[t] for t in texts]
        model = build_model(labels, DEFAULT_SETTINGS, calibrated=False)
        search = GridSearchCV(model, GRID, scoring="accuracy", n_jobs=-1,
                              cv=StratifiedKFold(5, shuffle=True, random_state=0))
        search.fit(docs, labels)
        best = search.best_params_
        rows.append({"task": task, "n": len(labels), "cv_accuracy": round(search.best_score_, 4),
                     "C": best["clf__C"], "kernel": best["clf__kernel"],
                     "max_features": best["tfidf__max_features"] or "",
                     "ngram_range": str(best["tfidf__ngram_range"])})
        print(rows[-1], f"{time.perf_counter() - start:.0f}s", flush=True)
    out = REPO_ROOT / "docs" / "results" / "label_settings.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"wrote {out}")
