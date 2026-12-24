"""One-off import of the original research files into the repository's ``data/`` folder.

The original files are read-only inputs. MD&A texts are copied byte-for-byte into a tidy
folder structure; the training statements (one small .txt file per statement, repeated in
one folder per coded dimension) are collected into tidy tables. Nothing is relabelled.
"""

from __future__ import annotations

import re
import shutil
import zipfile
from pathlib import Path, PurePosixPath
from typing import Literal

import pandas as pd

from mdanlp.codebook import TRAINING_FOLDERS
from mdanlp.textio import decode_bytes

CONFLICT = "conflict"

_COUNTRY_DIRS = {
    "aussie annual reports": "australia",
    "canadian annual reports": "canada",
    "uk annual reports": "uk",
    "us annual reports": "us",
}
_INDUSTRY_DIRS = {
    "biotech": "biotech",
    "building mats": "building_materials",
    "building materials": "building_materials",
    "food processors": "food_processors",
    "pharmaceutical": "pharmaceuticals",
    "pharmaceuticals": "pharmaceuticals",
    "retailers": "retailers",
}
_LEVEL12_FOLDERS = {
    1: {"per": "performance", "nonper": "non_performance"},
    2: {"wa": "with_attribution", "woa": "without_attribution"},
}
_SETTINGS = {"intra": "intra", "inter": "inter"}


def normalize_mda_path(rel: str) -> tuple[str, str, str]:
    """Map an original ``Country/Industry/[Sub/]Company.txt`` path to tidy slugs."""
    parts = PurePosixPath(rel.replace("\\", "/")).parts
    country = _COUNTRY_DIRS[parts[0].strip().casefold()]
    industry_dir = re.sub(r"^(uk|us)-", "", parts[1].strip().casefold())
    industry = _INDUSTRY_DIRS[industry_dir]
    company = PurePosixPath(parts[-1]).stem
    if len(parts) > 3 and not company.casefold().startswith(parts[2].casefold()):
        company = f"{parts[2]}_{company}"  # keep the company folder name of nested files
    return country, industry, company


def import_mda(src: Path, dst: Path) -> pd.DataFrame:
    """Copy all MD&A ``.txt`` files unchanged into ``dst/<country>/<industry>/<company>.txt``."""
    src, dst = Path(src), Path(dst)
    rows = []
    for path in sorted(src.rglob("*.txt")):
        rel = path.relative_to(src).as_posix()
        country, industry, company = normalize_mda_path(rel)
        out = dst / country / industry / f"{company}.txt"
        if out.exists():
            raise FileExistsError(f"two source files map to {out}: {rel}")
        out.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, out)
        rows.append({
            "doc_id": f"{country}/{industry}/{company}",
            "country": country,
            "industry": industry,
            "company": company,
            "path": out.relative_to(dst).as_posix(),
            "original_path": rel,
        })
    return pd.DataFrame(rows)


def normalize_statement(text: str) -> str:
    """Collapse whitespace and drop one pair of surrounding quotes (the dedupe key and stored text)."""
    text = " ".join(text.split())
    if len(text) >= 2 and text[0] == '"' and text[-1] == '"':
        text = text[1:-1].strip()
    return text


def _issue(level, original_path, issue) -> dict:
    return {"level": level, "original_path": original_path, "issue": issue}


def import_level12(level: Literal[1, 2], src: Path):
    """Collect level-1 (PNP) or level-2 (att_stat) folders into (data, manifest, issues)."""
    folders = _LEVEL12_FOLDERS[level]
    seen: dict[str, dict] = {}
    manifest, issues = [], []
    for sub in sorted(Path(src).iterdir()):
        if not sub.is_dir():
            continue
        label = folders.get(sub.name.casefold())
        if label is None:
            issues.append(_issue(level, sub.name, "unknown folder, not imported"))
            continue
        for path in sorted(sub.glob("*.txt")):
            text = normalize_statement(decode_bytes(path.read_bytes()))
            original = f"{sub.name}/{path.name}"
            if not text:
                issues.append(_issue(level, original, "empty file, not imported"))
                continue
            row = seen.setdefault(text, {"text": text, "label": label})
            if row["label"] != label and row["label"] != CONFLICT:
                row["label"] = CONFLICT
                issues.append(_issue(level, original, "label conflict: same text in two classes"))
            elif "statement_id" in row:
                issues.append(_issue(level, original, "duplicate text"))
            row.setdefault("statement_id", f"L{level}-{len(seen):05d}")
            manifest.append({"statement_id": row["statement_id"], "level": level, "setting": "",
                             "dimension": "", "label": label, "original_path": original})
    data = pd.DataFrame(seen.values(), columns=["statement_id", "text", "label"])
    return data, pd.DataFrame(manifest), pd.DataFrame(issues, columns=["level", "original_path", "issue"])


def import_level3(zip_path: Path):
    """Collect ``Training Data/{Intra,Inter}/<Dim>/<Class>/*.txt`` from the zip into one row per
    unique (setting, statement), with one label column per coded dimension."""
    slugs = [slug for slug, _ in TRAINING_FOLDERS.values()]
    rows: dict[tuple[str, str], dict] = {}
    per_setting = {s: 0 for s in _SETTINGS.values()}
    manifest, issues = [], []
    with zipfile.ZipFile(zip_path) as z:
        for name in sorted(z.namelist()):
            if name.endswith("/"):
                continue
            parts = PurePosixPath(name).parts
            parts = parts[1:] if parts[0].casefold() == "training data" else parts
            ok = (len(parts) == 4 and parts[0].casefold() in _SETTINGS
                  and parts[1] in TRAINING_FOLDERS and parts[2] in TRAINING_FOLDERS[parts[1]][1]
                  and name.casefold().endswith(".txt"))
            if not ok:
                issues.append(_issue(3, name, "unexpected file location, not imported"))
                continue
            setting = _SETTINGS[parts[0].casefold()]
            slug, classes = TRAINING_FOLDERS[parts[1]]
            label = classes[parts[2]]
            text = normalize_statement(decode_bytes(z.read(name)))
            if not text:
                issues.append(_issue(3, name, "empty file, not imported"))
                continue
            key = (setting, text)
            if key not in rows:
                per_setting[setting] += 1
                rows[key] = {"statement_id": f"L3-{setting}-{per_setting[setting]:05d}",
                             "setting": setting, "text": text, **{s: "" for s in slugs}}
            row = rows[key]
            if row[slug] == "":
                row[slug] = label
            elif row[slug] == label:
                issues.append(_issue(3, name, f"duplicate text in {parts[1]}/{parts[2]}"))
            elif row[slug] != CONFLICT:
                row[slug] = CONFLICT
                issues.append(_issue(3, name, f"label conflict in {slug}: same text in two classes"))
            manifest.append({"statement_id": row["statement_id"], "level": 3, "setting": setting,
                             "dimension": slug, "label": label, "original_path": name})
    data = pd.DataFrame(rows.values(), columns=["statement_id", "setting", "text", *slugs])
    return data, pd.DataFrame(manifest), pd.DataFrame(issues, columns=["level", "original_path", "issue"])
