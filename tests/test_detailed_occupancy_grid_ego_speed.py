from __future__ import annotations

import gymnasium as gym
import highway_env  # noqa: F401
import numpy as np


def _make_env(ego_absolute_speed: bool):
    return gym.make(
        "highway-v0",
        config={
            "observation": {
                "type": "DetailedOccupancyGrid",
                "features": ["presence", "speed", "vx"],
                "grid_size": [[-10, 10], [-6, 6]],
                "grid_step": [1.0, 1.0],
                "align_to_vehicle_axes": True,
                "ego_absolute_speed": ego_absolute_speed,
            },
            "vehicles_count": 0,
        },
    )


def _ego_cell(obs: np.ndarray) -> tuple[int, int]:
    # Ego sits at the grid centre; it is fully covered there.
    return obs.shape[1] // 2, obs.shape[2] // 2


def test_ego_speed_is_zero_by_default() -> None:
    env = _make_env(ego_absolute_speed=False)
    try:
        obs, _ = env.reset(seed=0)
        i, j = _ego_cell(obs)
        assert obs[0, i, j] == 1.0
        assert obs[1, i, j] == 0.0
        assert obs[2, i, j] == 0.0
    finally:
        env.close()


def test_ego_absolute_speed_encodes_own_velocity() -> None:
    env = _make_env(ego_absolute_speed=True)
    try:
        obs, _ = env.reset(seed=0)
        vehicle = env.unwrapped.vehicle
        max_speed = 2 * vehicle.MAX_SPEED
        i, j = _ego_cell(obs)
        assert obs[0, i, j] == 1.0
        assert np.isclose(obs[1, i, j], vehicle.speed / max_speed, atol=1e-5)
        # Grid is aligned with the ego heading, so all velocity is longitudinal.
        assert np.isclose(obs[2, i, j], vehicle.speed / max_speed, atol=1e-5)
        assert obs[1, i, j] > 0.0
    finally:
        env.close()
