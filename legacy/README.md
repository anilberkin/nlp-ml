# Original 2020 code (kept for the record)

These notebooks are the original exploratory code from the project. They are kept unchanged for transparency. They will **not** run as they are: they use hard-coded local paths, input folders that were not published, and library functions that have since been removed.

| File | What it was | Now in `mdanlp` |
|---|---|---|
| `ML_Comparison.ipynb` (the paper links to `ML_Comparison.ipynb` in the repo root; that file is now a revised, runnable version) | classifier comparison for the three levels | `mdanlp.classify`, `mdanlp classify` |
| `Pdf to Text Converter.ipynb`, `pdf_to_text.py` | batch PDF → text with pdfminer | `mdanlp.pdf`, `mdanlp pdf2text` |
| `Topic Modelling.ipynb` (from the former `TopicModeling` repository) | exploratory LDA on the MD&A corpus (not published) | `mdanlp.topics`, `mdanlp topics` |
