"""Optional modern methods (``pip install "mdanlp[modern]"``).

* ``train_transformer`` fine-tunes a pretrained transformer on the same 85/15 split as paper
  mode, so its accuracy and F1 sit next to the paper's classifiers.
* ``run_bertopic`` is an embedding-based alternative to LDA, reported with the same C_v
  coherence measure.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split

from mdanlp.classify import SPLIT_SEED, TEST_SIZE, TaskResult
from mdanlp.preprocess import clean_text

DEFAULT_TRANSFORMER = "distilroberta-base"  # alternative: "ProsusAI/finbert"
DEFAULT_EMBEDDINGS = "all-MiniLM-L6-v2"


def train_transformer(texts: list[str], labels: list[str], model_name: str = DEFAULT_TRANSFORMER,
                      epochs: int = 3, out_dir: Path | None = None, batch_size: int = 16,
                      learning_rate: float = 2e-5, max_length: int = 128,
                      seed: int = 42) -> TaskResult:
    """Fine-tune ``model_name`` for sequence classification. Uses a GPU when available."""
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    torch.manual_seed(seed)
    labels = [str(lab) for lab in labels]
    classes = sorted(set(labels))
    to_id = {c: i for i, c in enumerate(classes)}
    texts = [clean_text(t) for t in texts]
    x_train, x_test, y_train, y_test = train_test_split(
        texts, labels, test_size=TEST_SIZE, random_state=SPLIT_SEED, stratify=labels)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name, num_labels=len(classes), id2label=dict(enumerate(classes)),
        label2id=to_id, ignore_mismatched_sizes=True).to(device)

    def batches(xs, ys=None, shuffle=False):
        order = np.random.default_rng(seed).permutation(len(xs)) if shuffle else range(len(xs))
        order = list(order)
        for i in range(0, len(order), batch_size):
            idx = order[i:i + batch_size]
            enc = tokenizer([xs[j] for j in idx], truncation=True, max_length=max_length,
                            padding=True, return_tensors="pt").to(device)
            if ys is not None:
                enc["labels"] = torch.tensor([to_id[ys[j]] for j in idx], device=device)
            yield enc

    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    start = time.perf_counter()
    model.train()
    for _ in range(epochs):
        for batch in batches(x_train, y_train, shuffle=True):
            loss = model(**batch).loss
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()
    wall = time.perf_counter() - start

    model.eval()
    pred_ids = []
    with torch.no_grad():
        for batch in batches(x_test):
            pred_ids += model(**batch).logits.argmax(-1).tolist()
    pred = [classes[i] for i in pred_ids]
    if out_dir is not None:
        save = Path(out_dir) / model_name.replace("/", "_")
        model.save_pretrained(save)
        tokenizer.save_pretrained(save)

    row = {"model": "transformer", "accuracy": accuracy_score(y_test, pred),
           "f1": f1_score(y_test, pred, average="weighted"), "cv_accuracy": float("nan"),
           "wall_time_s": round(wall, 1), "n_train": len(y_train), "n_test": len(y_test),
           "smote": False, "best_params": str({"model_name": model_name, "epochs": epochs,
                                               "learning_rate": learning_rate})}
    conf = pd.DataFrame(confusion_matrix(y_test, pred, labels=classes),
                        index=[f"true_{c}" for c in classes], columns=[f"pred_{c}" for c in classes])
    return TaskResult(pd.DataFrame([row]),
                      {"transformer": classification_report(y_test, pred, zero_division=0)},
                      {"transformer": conf})


def run_bertopic(corpus: pd.DataFrame, out_dir: Path,
                 embedding_model: str = DEFAULT_EMBEDDINGS) -> dict[str, Path]:
    """BERTopic on ``corpus`` (doc_id, country, industry, company, text)."""
    from bertopic import BERTopic
    from hdbscan import HDBSCAN
    from sklearn.feature_extraction.text import CountVectorizer
    from umap import UMAP

    from mdanlp.topics import _coherence, tokenize_for_topics

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    docs = [clean_text(t) for t in corpus["text"]]
    n = len(docs)
    topic_model = BERTopic(
        embedding_model=embedding_model,
        umap_model=UMAP(n_neighbors=min(15, n - 1), n_components=5, min_dist=0.0,
                        metric="cosine", random_state=42),
        hdbscan_model=HDBSCAN(min_cluster_size=max(2, min(10, n // 10)), prediction_data=True),
        vectorizer_model=CountVectorizer(stop_words="english"),  # applied per topic
    )
    topics, _ = topic_model.fit_transform(docs)

    info = topic_model.get_topic_info()
    words = {t: [w for w, _ in topic_model.get_topic(t)] for t in info["Topic"] if t != -1}
    paths = {"top_words": out_dir / "top_words.csv", "doc_topics": out_dir / "doc_topics.csv",
             "coherence": out_dir / "coherence.csv", "html": out_dir / "topics.html"}
    pd.DataFrame({"topic_id": list(words), "top_words": [" ".join(w) for w in words.values()],
                  "n_docs": [int(info.set_index("Topic").loc[t, "Count"]) for t in words]}).to_csv(
        paths["top_words"], index=False)
    corpus[["doc_id", "country", "industry", "company"]].assign(topic=topics).to_csv(
        paths["doc_topics"], index=False)

    tokens = [tokenize_for_topics(d) for d in docs]
    stemmed = [[w for w in tokenize_for_topics(" ".join(ws))][:10] for ws in words.values()]
    stemmed = [t for t in stemmed if t]
    umass, cv = _coherence(stemmed, tokens) if stemmed else (float("nan"), float("nan"))
    pd.DataFrame([{"method": "bertopic", "n_topics": len(words), "coherence_umass": umass,
                   "coherence_cv": cv}]).to_csv(paths["coherence"], index=False)
    try:
        topic_model.visualize_barchart(top_n_topics=min(12, max(1, len(words)))).write_html(
            str(paths["html"]))
    except Exception:  # noqa: BLE001 - plotting can fail for degenerate fits; keep the tables
        paths["html"].write_text("<p>No topics to plot.</p>", encoding="utf-8")
    return paths
