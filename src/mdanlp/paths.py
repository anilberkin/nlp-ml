"""Default locations of the bundled data, relative to the repository root.

Each directory can be overridden with an environment variable (``MDANLP_DATA_DIR``,
``MDANLP_TRAINING_DIR``), which is how the CLI is pointed at other data in tests.
"""

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = Path(os.environ.get("MDANLP_DATA_DIR", REPO_ROOT / "data"))
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
TRAINING_DIR = Path(os.environ.get("MDANLP_TRAINING_DIR", DATA_DIR / "training"))


DATA_HINT = ("the bundled data is not installed with the package: git clone "
             "https://github.com/anilberkin/nlp-ml and run `pip install -e .` inside it, or set "
             "MDANLP_DATA_DIR to a copy of its data/ folder")


def data_dir() -> Path:
    """The data folder, read at call time so ``MDANLP_DATA_DIR`` set later still counts."""
    return Path(os.environ.get("MDANLP_DATA_DIR", REPO_ROOT / "data"))


def training_dir() -> Path:
    return Path(os.environ.get("MDANLP_TRAINING_DIR", data_dir() / "training"))
