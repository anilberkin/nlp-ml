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
