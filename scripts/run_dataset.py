#!/usr/bin/env python
"""Run Mirage over a metadata JSONL dataset."""

from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from mirage.experiments.dataset_runner import main


if __name__ == "__main__":
    main()
