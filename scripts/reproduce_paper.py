"""Re-run the three-level analysis of Berkin, Aerts & Van Caneghem (2023) with the full grids.

Takes several hours on a laptop (random forests with up to 1000 trees are the slow part).
Results go to docs/results/paper_mode/ and are compared with the paper in docs/reproduction.md.

    python scripts/reproduce_paper.py [--models nb,lr,svm,rf,dt] [--out DIR]
"""

import argparse
from pathlib import Path

from mdanlp.classify import MODELS, run_paper
from mdanlp.paths import REPO_ROOT

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--models", default=",".join(MODELS))
    ap.add_argument("--out", type=Path, default=REPO_ROOT / "docs" / "results" / "paper_mode")
    args = ap.parse_args()
    run_paper(out_dir=args.out, models=args.models.split(","))
