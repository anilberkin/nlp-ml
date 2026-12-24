"""Import the original research files into data/ (run once; inputs are never modified).

Example:
    python scripts/import_raw.py --mda "<...>/MDA Sections" --pnp "<...>/PNP" \
        --att "<...>/att_stat" --level3-zip "<...>/Training Data-...zip"
"""

import argparse
from pathlib import Path

import pandas as pd

from mdanlp.importing import import_level3, import_level12, import_mda
from mdanlp.paths import RAW_DIR, TRAINING_DIR


def _csv(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, encoding="utf-8-sig")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mda", type=Path, required=True)
    ap.add_argument("--pnp", type=Path, required=True)
    ap.add_argument("--att", type=Path, required=True)
    ap.add_argument("--level3-zip", type=Path, required=True)
    args = ap.parse_args()

    mda_dst = RAW_DIR / "mda_sections"
    index = import_mda(args.mda, mda_dst)
    _csv(index, mda_dst / "index.csv")
    print(f"MD&A: {len(index)} files\n{index.groupby('country').size().to_string()}")

    manifests, issues = [], []
    for level, src, name in [(1, args.pnp, "training_level1_performance.csv"),
                             (2, args.att, "training_level2_attribution.csv")]:
        data, man, iss = import_level12(level, src)
        _csv(data, TRAINING_DIR / name)
        manifests.append(man)
        issues.append(iss)
        print(f"Level {level}: {len(data)} statements from {len(man)} files\n"
              f"{data['label'].value_counts().to_string()}")

    data, man, iss = import_level3(args.level3_zip)
    _csv(data, TRAINING_DIR / "training_level3_characteristics.csv")
    manifests.append(man)
    issues.append(iss)
    print(f"Level 3: {len(data)} statements from {len(man)} files")
    print(data.groupby("setting").size().to_string())
    slugs = [c for c in data.columns if c not in ("statement_id", "setting", "text")]
    for setting, part in data.groupby("setting"):
        for slug in slugs:
            print(setting, slug, part[slug].replace("", "(none)").value_counts().to_dict())

    _csv(pd.concat(manifests, ignore_index=True), TRAINING_DIR / "manifest.csv")
    all_issues = pd.concat(issues, ignore_index=True)
    _csv(all_issues, TRAINING_DIR / "import_issues.csv")
    print("Issues:\n" + (all_issues.groupby(["level", all_issues["issue"].str.split(":").str[0]])
                         .size().to_string() if len(all_issues) else "none"))


if __name__ == "__main__":
    main()
