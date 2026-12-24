"""Command-line interface: ``mdanlp <command> ...`` (run ``mdanlp --help``)."""

from __future__ import annotations

import argparse
import os
import sys
from datetime import datetime
from pathlib import Path

from mdanlp import __version__

MODERN_HINT = 'this needs the optional modern methods: pip install "mdanlp[modern]"'


class UserError(Exception):
    """A problem with the user's input: reported in one line, exit code 2."""


def _out(args, command: str) -> Path:
    out = args.out or Path("outputs") / f"{command}-{datetime.now():%Y%m%d-%H%M%S}"
    out.mkdir(parents=True, exist_ok=True)
    return out


def _exists(path: Path) -> Path:
    if not Path(path).exists():
        raise UserError(f"{path} not found")
    return Path(path)


def _need_modern() -> None:
    try:
        import transformers  # noqa: F401
    except ImportError as exc:
        raise UserError(MODERN_HINT) from exc


def _training_root() -> Path:
    from mdanlp.paths import TRAINING_DIR

    return Path(os.environ.get("MDANLP_TRAINING_DIR", TRAINING_DIR))


def cmd_pdf2text(args) -> None:
    from mdanlp.pdf import convert_folder

    written = convert_folder(_exists(args.pdf_dir), args.out_dir)
    print(f"wrote {len(written)} text files to {args.out_dir}")


def cmd_build_data(args) -> None:
    from mdanlp.build_data import build_all
    from mdanlp.paths import PROCESSED_DIR

    paths = build_all(args.out or PROCESSED_DIR)
    print("\n".join(f"{k}: {v}" for k, v in paths.items()))


def cmd_topics(args) -> None:
    from mdanlp.io import load_corpus
    from mdanlp.paths import RAW_DIR

    corpus_dir = _exists(args.corpus or RAW_DIR / "mda_sections")
    if args.method == "bertopic":
        _need_modern()
    out = _out(args, "topics")
    corpus = load_corpus(corpus_dir)
    if corpus.empty:
        raise UserError(f"no .txt files found under {corpus_dir}")
    if args.method == "bertopic":
        from mdanlp.modern import run_bertopic

        paths = run_bertopic(corpus, out)
    else:
        from mdanlp.topics import run_topics

        k_grid = tuple(int(k) for k in args.k_grid.split(","))
        paths = run_topics(corpus, k=args.k, k_grid=k_grid, out_dir=out)
    print(f"results in {out}: " + ", ".join(p.name for p in paths.values()))


def cmd_classify(args) -> None:
    from mdanlp.classify import (
        ClassificationTask,
        finish_outputs,
        paper_tasks,
        run_task,
        write_outputs,
    )

    models = args.models.split(",")
    transformer = models == ["transformer"]
    if transformer:
        _need_modern()
    if args.data:
        import pandas as pd

        df = pd.read_csv(_exists(args.data), dtype=str, keep_default_na=False)
        for col in (args.text_col, args.label_col):
            if col not in df.columns:
                raise UserError(f"column {col!r} not in {args.data} (has {list(df.columns)})")
        df = df[df[args.label_col] != ""]
        tasks = [ClassificationTask(None, Path(args.data).stem, args.label_col, "",
                                    df[args.text_col].tolist(), df[args.label_col].tolist())]
    else:
        levels = (1, 2, 3) if args.level == "all" else (int(args.level),)
        settings = ("intra", "inter") if args.setting == "both" else (args.setting,)
        targets = None if args.target == "all" else [args.target]
        tasks = list(paper_tasks(levels, settings, targets, _exists(_training_root())))
    out = _out(args, "classify")
    frames = []
    for task in tasks:
        if len(set(task.labels)) < 2:
            print(f"skip {task.task} {task.setting}: fewer than two classes")
            continue
        print(f"{task.task} {task.target} {task.setting} (n={len(task.labels)})", flush=True)
        if transformer:
            from mdanlp.modern import train_transformer

            res = train_transformer(task.texts, task.labels, out_dir=out / "models")
        else:
            res = run_task(task.texts, task.labels, models=models, quick=args.quick,
                           cv=3 if args.quick else 10)
        frames.append(write_outputs(out, task, res))
    results = finish_outputs(frames, out)
    print(results[["task", "target", "setting", "model", "accuracy", "f1"]].round(3)
          .to_string(index=False))
    print(f"results in {out}")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="mdanlp",
        description="Attribution and topic analysis of financial narratives (MD&A). "
                    "Data and methods of Berkin, Aerts & Van Caneghem (2022).")
    p.add_argument("--version", action="version", version=f"mdanlp {__version__}")
    sub = p.add_subparsers(dest="command", required=True)

    s = sub.add_parser("pdf2text", help="convert a folder of PDFs to .txt files")
    s.add_argument("pdf_dir", type=Path)
    s.add_argument("out_dir", type=Path)
    s.set_defaults(func=cmd_pdf2text)

    s = sub.add_parser("build-data", help="regenerate data/processed (Excel + CSV)")
    s.add_argument("--out", type=Path)
    s.set_defaults(func=cmd_build_data)

    s = sub.add_parser("topics", help="topic modeling of MD&A documents")
    s.add_argument("--corpus", type=Path, help="folder of .txt files (default: bundled MD&A)")
    s.add_argument("--k", type=int, help="number of topics (default: choose from --k-grid)")
    s.add_argument("--k-grid", default="2,4,6,10,20,50")
    s.add_argument("--method", choices=["lda", "bertopic"], default="lda")
    s.add_argument("--out", type=Path)
    s.set_defaults(func=cmd_topics)

    s = sub.add_parser("classify", help="train and evaluate classifiers (paper mode by default)")
    s.add_argument("--level", choices=["1", "2", "3", "all"], default="all")
    s.add_argument("--setting", choices=["intra", "inter", "both"], default="both")
    s.add_argument("--target", default="all",
                   help="level-3 dimension, e.g. locus_of_causality (default: all eight)")
    s.add_argument("--models", default="nb,lr,svm,rf,dt",
                   help="comma-separated: nb,lr,svm,rf,dt — or 'transformer' (needs [modern])")
    s.add_argument("--data", type=Path, help="your own CSV instead of the bundled data")
    s.add_argument("--text-col", default="text")
    s.add_argument("--label-col", default="label")
    s.add_argument("--quick", action="store_true", help="small grids and 3-fold CV (fast demo)")
    s.add_argument("--out", type=Path)
    s.set_defaults(func=cmd_classify)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        args.func(args)
    except UserError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
