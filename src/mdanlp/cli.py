"""Command-line interface: ``mdanlp <command> ...`` (run ``mdanlp --help``)."""

from __future__ import annotations

import argparse
import math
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


def _bundled(path: Path) -> Path:
    """A default path inside the bundled data; explains how to get the data when it is missing."""
    from mdanlp.paths import DATA_HINT

    if not Path(path).exists():
        raise UserError(f"{path} not found; {DATA_HINT}")
    return Path(path)


def _read_user_csv(path: Path, dtype=str):
    """Read a CSV whatever its encoding (Excel on Windows saves cp1252 by default) and its
    separator (Excel in Belgium, the Netherlands, France, ... uses ';')."""
    import io

    import pandas as pd

    from mdanlp.textio import decode_bytes

    text = decode_bytes(path.read_bytes())
    header = text.split("\n", 1)[0]
    sep = ";" if header.count(";") > header.count(",") else ","
    try:
        return pd.read_csv(io.StringIO(text), sep=sep, dtype=dtype,
                           keep_default_na=dtype is not str)
    except (pd.errors.ParserError, pd.errors.EmptyDataError) as exc:
        raise UserError(f"could not read {path} as a CSV file ({str(exc).strip()}); check "
                        "for unclosed quotes, or save it as .xlsx") from None


def _check_models(models: list[str]) -> None:
    from mdanlp.classify import MODELS

    if "transformer" in models and models != ["transformer"]:
        raise UserError("--models transformer must be used on its own")
    for m in models:
        if m not in [*MODELS, "transformer"]:
            raise UserError(f"unknown model {m!r}; choose from {','.join(MODELS)} or transformer")


def _check_classes(labels: list[str]) -> None:
    from collections import Counter

    few = {c: n for c, n in Counter(labels).items() if n < 2}
    if few:
        detail = ", ".join(f"{c!r} has {n} example" for c, n in few.items())
        raise UserError(f"{detail}; every class needs at least 2 (better 10+) examples -"
                        " remove or merge those classes")


def _target(args, levels=("3",)) -> list[str] | None:
    from mdanlp.codebook import PAPER_TARGETS

    if args.target == "all":
        return None
    if args.level not in levels:
        raise UserError(f"--target only applies to --level {' or '.join(levels)}")
    target = PAPER_TARGETS.get(args.target.upper(), args.target)
    if target not in PAPER_TARGETS.values():
        raise UserError(f"unknown target {args.target!r}; choose from "
                        f"{', '.join(PAPER_TARGETS.values())} (or A1..A4, B1..B4)")
    return [target]


def cmd_pdf2text(args) -> None:
    from mdanlp.pdf import convert_folder

    written = convert_folder(_exists(args.pdf_dir), args.out_dir)
    print(f"wrote {len(written)} text files to {args.out_dir}")


def cmd_build_data(args) -> None:
    from mdanlp.build_data import build_all
    from mdanlp.paths import data_dir

    raw = _bundled(data_dir() / "raw")
    paths = build_all(args.out or data_dir() / "processed",
                      statements_path=_bundled(raw / "Sentence Level Raw Data - MDA.xlsx"),
                      corpus_root=_bundled(raw / "mda_sections"),
                      company_map_path=_bundled(raw / "company_corpus_map.csv"))
    print("\n".join(f"{k}: {v}" for k, v in paths.items()))


def cmd_classify(args) -> None:
    from mdanlp.classify import (
        ClassificationTask,
        finish_outputs,
        paper_tasks,
        run_task,
        write_outputs,
    )

    models = [m.strip().lower() for m in args.models.split(",") if m.strip()]
    _check_models(models)
    transformer = models == ["transformer"]
    if transformer:
        _need_modern()
    if args.data:
        df = _read_user_csv(_exists(args.data))
        for col in (args.text_col, args.label_col):
            if col not in df.columns:
                raise UserError(f"column {col!r} not in {args.data} (has {list(df.columns)})")
        df = df[df[args.label_col] != ""]
        _check_classes(df[args.label_col].tolist())
        tasks = [ClassificationTask(None, Path(args.data).stem, args.label_col, "",
                                    df[args.text_col].tolist(), df[args.label_col].tolist())]
    else:
        levels = (1, 2, 3) if args.level == "all" else (int(args.level),)
        settings = ("intra", "inter") if args.setting == "both" else (args.setting,)
        from mdanlp.paths import training_dir

        targets = _target(args)
        tasks = list(paper_tasks(levels, settings, targets, _bundled(training_dir())))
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


_EXCEL = (".xlsx", ".xlsm", ".xls")


def _read_table(path: Path):
    """A user's table, keeping numbers and dates as they are (only the text is used)."""
    import pandas as pd

    if path.suffix.lower() in _EXCEL:
        try:
            return pd.read_excel(path)
        except (ImportError, ValueError, OSError) as exc:
            raise UserError(f"could not read {path} as an Excel file ({exc}); open it in "
                            "Excel and save it as .xlsx") from None
    return _read_user_csv(path, dtype=None)


def _about_columns(df):
    """One row per added column: what it means, and the expected accuracy if known."""
    import pandas as pd

    from mdanlp.label import EXPECTED_ACCURACY, TASK_DESCRIPTIONS

    rows = []
    for col in df.columns:
        if col.startswith("predicted_"):
            task = col.removeprefix("predicted_")
            acc = EXPECTED_ACCURACY.get(task)
            rows.append({"column": col,
                         "meaning": TASK_DESCRIPTIONS.get(task, f"predicted {task}"),
                         "expected accuracy": acc})
        elif col.startswith("confidence_"):
            rows.append({"column": col, "meaning": "how sure the classifier is about the "
                         "prediction (0-1); check rows below about 0.7 by hand",
                         "expected accuracy": None})
    rows.append({"column": "(empty cells)", "meaning": "in the default chain, Level 2 is only "
                 "predicted for performance statements and Level 3 only for statements with an "
                 "attribution; empty text cells get no prediction", "expected accuracy": None})
    rows.append({"column": "(source)", "meaning": "classifiers trained on the data of Berkin, "
                 "Aerts & Van Caneghem (2023), https://github.com/anilberkin/nlp-ml",
                 "expected accuracy": None})
    return pd.DataFrame(rows)


def _write_table(df, path: Path) -> Path:
    """Write as .xlsx (for any Excel input) or CSV; returns the path actually written."""
    import pandas as pd

    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix.lower() in _EXCEL:
        path = path.with_suffix(".xlsx")
        with pd.ExcelWriter(path) as writer:
            df.to_excel(writer, index=False, sheet_name="Statements")
            _about_columns(df).to_excel(writer, index=False, sheet_name="About these columns")
    else:
        df.to_csv(path, index=False, encoding="utf-8-sig")
    return path


def _label_out(args) -> Path:
    """Output file for ``label --data``: --out may be a file or a folder."""
    src = Path(args.data)
    name = f"{src.stem}_labelled{src.suffix}"
    if args.out is None:
        return _out(args, "label") / name
    out = Path(args.out)
    if out.is_dir() or not out.suffix:
        out = out / name
    if out.resolve() == src.resolve() or out.with_suffix(".xlsx").resolve() == src.resolve():
        raise UserError("--out would overwrite your input file; choose another name")
    return out


def _percent(value) -> str:
    return "" if value is None or math.isnan(value) else f"{value:.0%}"


def cmd_label(args) -> None:
    import pandas as pd

    from mdanlp import label

    if bool(args.data) == bool(args.text):
        raise UserError("give either --data or --text, exactly one: --data FILE for a file, "
                        "--text \"...\" for a typed statement")
    targets = _target(args, levels=("3", "all"))
    if args.data:
        table = _read_table(_exists(args.data))
        if args.text_col not in table.columns:
            raise UserError(f"column {args.text_col!r} not in {args.data} "
                            f"(has {list(table.columns)}); use --text-col")
        texts = table[args.text_col].tolist()
        out_path = _label_out(args)
    else:
        table = pd.DataFrame({"statement": args.text})
        texts = args.text

    if args.train_data:
        train = _read_table(_exists(args.train_data))
        for col in (args.text_col, args.label_col):
            if col not in train.columns:
                raise UserError(f"column {col!r} not in {args.train_data}")
        train = train.assign(**{args.label_col: train[args.label_col].fillna("").astype(str)
                                .str.strip()})
        train = train[(train[args.label_col] != "")
                      & ~train[args.text_col].map(label._blank)]
        if train[args.label_col].nunique() < 2:
            raise UserError(f"{args.train_data} needs at least two different codes in "
                            f"{args.label_col!r} to train a classifier")
        _check_classes(train[args.label_col].tolist())
        print(f"training on {len(train)} statements from {args.train_data}...", flush=True)
        try:
            model = label.train_custom(train[args.text_col].tolist(),
                                       train[args.label_col].tolist())
        except ValueError as exc:
            raise UserError(f"could not train on {args.train_data}: {exc}") from None
        res = label.predict(model, texts)
        preds = pd.DataFrame({f"predicted_{args.label_col}": res["label"],
                              f"confidence_{args.label_col}": res["confidence"]})
    else:
        from mdanlp.paths import training_dir

        _bundled(training_dir())
        preds = label.label_statements(texts, level=args.level, targets=targets,
                                       retrain=args.retrain,
                                       progress=lambda m: print(m, flush=True))
        known = {t: a for t, a in label.EXPECTED_ACCURACY.items()
                 if a is not None and f"predicted_{t}" in preds.columns}
        if known and args.data:
            print("expected accuracy (cross-validated on the training statements): "
                  + ", ".join(f"{t} {a:.2f}" for t, a in known.items()))
    result = pd.concat([table.reset_index(drop=True), preds], axis=1)

    if args.data:
        written = _write_table(result, out_path)
        print(f"wrote {len(result)} rows to {written}")
    elif args.train_data:
        shown = result.copy()
        shown["statement"] = shown["statement"].str.slice(0, 60)
        print(shown.T.to_string(header=False))
    else:
        for _, row in result.iterrows():
            print(f"\nStatement: {row['statement']}")
            print(label.statement_table(row).to_string(index=False, na_rep="", formatters={
                "Confidence": _percent, "Expected accuracy": _percent}))
    if not args.data and args.out:
        print(f"\nwrote {_write_table(result, Path(args.out))}")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="mdanlp",
        description="Machine learning of performance explanations in annual reports (MD&A). "
                    "Data and methods of Berkin, Aerts & Van Caneghem (2023).")
    p.add_argument("--version", action="version", version=f"mdanlp {__version__}")
    sub = p.add_subparsers(dest="command", required=True)

    s = sub.add_parser("pdf2text", help="convert a folder of PDFs to .txt files")
    s.add_argument("pdf_dir", type=Path)
    s.add_argument("out_dir", type=Path)
    s.set_defaults(func=cmd_pdf2text)

    s = sub.add_parser("build-data", help="regenerate data/processed (Excel + CSV)")
    s.add_argument("--out", type=Path)
    s.set_defaults(func=cmd_build_data)

    s = sub.add_parser("classify", help="train and evaluate classifiers (paper mode by default)")
    s.add_argument("--level", choices=["1", "2", "3", "all"], default="all")
    s.add_argument("--setting", choices=["intra", "inter", "both"], default="both")
    s.add_argument("--target", default="all",
                   help="level-3 dimension, e.g. locus_of_causality or B4 (default: all eight)")
    s.add_argument("--models", default="nb,lr,svm,rf,dt",
                   help="comma-separated: nb,lr,svm,rf,dt — or 'transformer' (needs [modern])")
    s.add_argument("--data", type=Path, help="your own CSV instead of the bundled data")
    s.add_argument("--text-col", default="text")
    s.add_argument("--label-col", default="label")
    s.add_argument("--quick", action="store_true", help="small grids and 3-fold CV (fast demo)")
    s.add_argument("--out", type=Path)
    s.set_defaults(func=cmd_classify)

    s = sub.add_parser("label", help="code new statements with the ready-trained classifiers")
    s.add_argument("--data", type=Path, help="your statements: .csv or .xlsx, one per row")
    s.add_argument("--text", action="append",
                   help="a statement typed directly (repeat for several)")
    s.add_argument("--text-col", default="text", help="column with the statements (default: text)")
    s.add_argument("--level", choices=["1", "2", "3", "all"], default="all",
                   help="1 performance, 2 attribution, 3 the eight characteristics, "
                        "all = the paper's chain (default)")
    s.add_argument("--target", default="all",
                   help="only one level-3 characteristic, e.g. locus_of_causality or B4")
    s.add_argument("--train-data", type=Path,
                   help="train on your own coded statements instead (.csv or .xlsx)")
    s.add_argument("--label-col", default="label", help="label column of --train-data")
    s.add_argument("--retrain", action="store_true", help="retrain the cached classifiers")
    s.add_argument("--out", type=Path, help="output file (default: outputs/label-<time>/)")
    s.set_defaults(func=cmd_label)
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
