"""Convert annual-report PDFs to plain text (pdfminer.six)."""

from __future__ import annotations

import warnings
from pathlib import Path

from pdfminer.high_level import extract_text

from mdanlp.preprocess import clean_text


def pdf_to_text(path: Path, pages: list[int] | None = None) -> str:
    """Text of a PDF; ``pages`` are 0-based page numbers (default: all pages)."""
    return extract_text(str(path), page_numbers=pages)


def convert_folder(pdf_dir: Path, out_dir: Path, clean: bool = True) -> list[Path]:
    """Convert every PDF under ``pdf_dir`` (recursively) to UTF-8 .txt files in ``out_dir``,
    keeping the subfolder structure. Unreadable PDFs are skipped with a warning."""
    pdf_dir, out_dir = Path(pdf_dir), Path(out_dir)
    written = []
    for pdf in sorted(p for p in pdf_dir.rglob("*") if p.suffix.lower() == ".pdf"):
        try:
            text = pdf_to_text(pdf)
        except Exception as exc:  # noqa: BLE001 - pdfminer raises many different errors on broken files
            warnings.warn(f"could not read {pdf.name}: {exc}", UserWarning, stacklevel=2)
            continue
        out = out_dir / pdf.relative_to(pdf_dir).with_suffix(".txt")
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(clean_text(text) if clean else text, encoding="utf-8")
        written.append(out)
    return written
