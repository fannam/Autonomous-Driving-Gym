"""Environment construction.

Kept free of torch imports: every worker process imports this module, and torch
would cost each of them several hundred MB.
"""

from __future__ import annotations

import os
from functools import partial
from typing import Any

import numpy as np
from gymnasium.vector import AsyncVectorEnv, SyncVectorEnv
from PPOTraditional.core.settings import load_stage_config
from PPOTraditional.environment.config import init_env
from PPOTraditional.environment.reward import TraditionalRewardWrapper


def make_env(
    *,
    stage: str = "train",
    render_mode: str | None = None,
    env_config_overrides: dict[str, Any] | None = None,
):
    env = init_env(
        seed=0, stage=stage, render_mode=render_mode, env_config_overrides=env_config_overrides
    )
    return TraditionalRewardWrapper(env, load_stage_config(stage).reward)


def build_vector_env(n_envs: int, **env_kwargs):
    env_fns = [partial(make_env, **env_kwargs) for _ in range(n_envs)]
    if n_envs == 1:
        return SyncVectorEnv(env_fns, autoreset_mode="SameStep")
    # One BLAS thread per worker: the simulator only does tiny vector operations.
    names = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
    previous = {name: os.environ.get(name) for name in names}
    os.environ.update({name: "1" for name in names})
    try:
        return AsyncVectorEnv(env_fns, context="spawn", autoreset_mode="SameStep")
    finally:
        for name, value in previous.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


def quantize(obs: np.ndarray) -> np.ndarray:
    """Grid features all lie in [0, 1]; store them as uint8."""
    return np.rint(np.clip(obs, 0.0, 1.0) * 255.0).astype(np.uint8)
