"""Train the ten `mdanlp label` classifiers once and save them in the package.

Run this after changing the training data, LABEL_SETTINGS or the preprocessing, then commit
src/mdanlp/pretrained/. The saved models are used only with the exact scikit-learn and
imbalanced-learn versions written to src/mdanlp/pretrained/requirements.txt; any other
installation trains its own copy on first use, as before.

    python scripts/build_pretrained.py
"""

import time

from mdanlp.label import PRETRAINED_DIR, PRETRAINED_FILE, save_pretrained

if __name__ == "__main__":
    start = time.time()
    save_pretrained(PRETRAINED_DIR, progress=lambda m: print(m, flush=True))
    size = (PRETRAINED_DIR / PRETRAINED_FILE).stat().st_size / 1e6
    print(f"saved to {PRETRAINED_DIR} ({size:.1f} MB) in {time.time() - start:.0f}s")
