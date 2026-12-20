#!/usr/bin/env python
"""Public baseline runner.

This delegates to the retained Flux/BlurGuard baseline implementation. The
runner accepts generic metadata shards and is used for the paper baselines.
"""

from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from baselines.runner_impl import main


if __name__ == "__main__":
    main()
