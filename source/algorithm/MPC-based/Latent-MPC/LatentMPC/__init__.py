"""Latent-space MPC: learn a world model, plan in its latent space."""

from __future__ import annotations

import sys
from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
_REPO_ROOT = Path(__file__).resolve().parents[5]
_SOURCE_ROOT = _REPO_ROOT / "source"
# The driving task (env config + shaped reward) is shared with PPO-traditional.
_PPO_TRADITIONAL_ROOT = _SOURCE_ROOT / "algorithm" / "PPO-based" / "PPO-traditional"

for path in (_REPO_ROOT, _SOURCE_ROOT, _SOURCE_ROOT / "highway-env", _PPO_TRADITIONAL_ROOT):
    path_str = str(path)
    if path_str not in sys.path:
        sys.path.insert(0, path_str)

__all__ = ["PACKAGE_ROOT"]
