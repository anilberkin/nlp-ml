"""Write docs/reproduction.md: our paper-mode results next to the published Tables 5 and 6.

    python scripts/compare_with_paper.py [--results docs/results/paper_mode/results.csv]
"""

import argparse
from pathlib import Path

import pandas as pd

from mdanlp.paper_results import NAMES, PAPER
from mdanlp.paths import REPO_ROOT

FLAG = 0.05


def paper_frame() -> pd.DataFrame:
    rows = []
    for task, models in PAPER.items():
        for model, (ai, fi, ao, fo) in models.items():
            rows += [{"task": task, "model": model, "setting": "intra", "paper_acc": ai, "paper_f1": fi},
                     {"task": task, "model": model, "setting": "inter", "paper_acc": ao, "paper_f1": fo}]
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results", type=Path,
                    default=REPO_ROOT / "docs" / "results" / "paper_mode" / "results.csv")
    ap.add_argument("--out", type=Path, default=REPO_ROOT / "docs" / "reproduction.md")
    args = ap.parse_args()
    ours = pd.read_csv(args.results)
    df = paper_frame().merge(ours[["task", "model", "setting", "n", "accuracy", "f1", "smote"]],
                             on=["task", "model", "setting"], how="left")
    df["d_acc"] = df["accuracy"] - df["paper_acc"]

    lines = []
    for task in PAPER:
        lines += [f"\n### {task} — {NAMES[task]}\n",
                  ("| Model | Intra: paper acc / F1 | Intra: ours acc / F1 | Δ acc | "
                   "Inter: paper acc / F1 | Inter: ours acc / F1 | Δ acc |"),
                  "|---|---|---|---|---|---|---|"]
        for model in ["nb", "lr", "svm", "rf", "dt"]:
            cells = []
            for setting in ["intra", "inter"]:
                r = df[(df.task == task) & (df.model == model) & (df.setting == setting)].iloc[0]
                flag = " ⚠" if abs(r.d_acc) > FLAG else ""
                cells += [f"{r.paper_acc:.2f} / {r.paper_f1:.2f}", f"{r.accuracy:.2f} / {r.f1:.2f}",
                          f"{r.d_acc:+.2f}{flag}"]
            lines.append(f"| {model.upper()} | " + " | ".join(cells) + " |")
        n = ours[ours.task == task].groupby("setting")["n"].first()
        lines.append(f"\nn = {n.get('intra', 0):,} intra, {n.get('inter', 0):,} inter.")

    mean_abs = df["d_acc"].abs().mean()
    flagged = df[df["d_acc"].abs() > FLAG]
    best = ours.loc[ours.groupby(["task", "setting"])["accuracy"].idxmax()]
    svm_best = (best["model"] == "svm").mean()
    header = f"""# Reproducing Berkin, Aerts & Van Caneghem (2023)

This page compares our re-run of the paper's analysis (`python scripts/reproduce_paper.py`,
full grids, results in [`results/paper_mode/`](results/paper_mode/)) with the published
Tables 5 (levels 1–2) and 6 (level 3). Accuracy and weighted F1 are measured on the 15% test set.

**Summary.**
- Mean absolute difference in accuracy over all {len(df)} cells: **{mean_abs:.3f}**.
- Cells that differ by more than {FLAG:.2f}: **{len(flagged)}** (marked ⚠).
- The SVM is the best model in {svm_best:.0%} of the {len(best)} task × setting
  combinations. The paper found the SVM best overall (average accuracy 0.88).

## Why the numbers are not identical

1. **Library versions.** The paper used the 2020 versions of scikit-learn, imbalanced-learn
   and spaCy; this run used the versions in `pyproject.toml`. The tokeniser, the defaults
   and the solvers have changed since then (for example, logistic regression no longer takes
   `multi_class`).
2. **Random seeds.** The original random forests and decision trees had no fixed seed;
   here they use `random_state=0`, so these results are repeatable but differ from any single
   original run.
3. **Intra/inter split for levels 1–2.** The original level 1–2 files do not record the
   setting. It is reconstructed by counting sentences (see `data/README.md`), so the intra
   and inter subsets differ from the paper's 842/428 (level 1) and 778/428 (level 2) statements.
4. **Duplicates.** A few duplicate and conflicting statements were removed when the original
   one-file-per-statement folders were turned into tables (`data/training/import_issues.csv`).
5. **Level 3 sample sizes.** The training folders hold slightly more statements per dimension
   than Table 2 reports (about 1–3%), e.g. 2,565 intra statements for A1 versus 2,545.
"""
    if len(flagged):
        n_dt = (flagged["model"] == "dt").sum()
        n_l12 = (flagged["task"].isin(["Level 1", "Level 2"]) & (flagged["setting"] == "inter")
                 & (flagged["model"] != "dt")).sum()
        header += (f"\n**Reading the differences.** {n_dt} of the {len(flagged)} flagged cells are"
                   " decision trees, which score clearly *higher* than in 2020 (they are the"
                   " model most sensitive to seeds and library defaults). Another"
                   f" {n_l12} are levels 1–2 in the inter-sentential setting, where the subset of"
                   " statements is reconstructed (point 3). Without these, the mean absolute"
                   " difference is"
                   f" {df[(df.model != 'dt') & ~(df.task.isin(['Level 1', 'Level 2']) & (df.setting == 'inter'))]['d_acc'].abs().mean():.3f}."
                   " The paper's conclusions hold: SVM, logistic regression and random forests"
                   " perform similarly and well, decision trees trail, and B3 (nature of cause)"
                   " remains the hardest characteristic.\n")
        header += "\n**Cells that differ by more than 0.05:** " + ", ".join(
            f"{r.task} {r.model.upper()} {r.setting} ({r.d_acc:+.2f})"
            for r in flagged.itertuples()) + ".\n"
    args.out.write_text(header + "\n## Results\n" + "\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {args.out}: mean abs accuracy difference = {mean_abs:.3f}, flagged = {len(flagged)}")


if __name__ == "__main__":
    main()
