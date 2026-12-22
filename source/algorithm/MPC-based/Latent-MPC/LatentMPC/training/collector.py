from __future__ import annotations

from typing import Any

import numpy as np

from ..environment.factory import quantize
from .replay_buffer import ReplayBuffer


class EpisodeRecorder:
    """Track the frame stack of each parallel env and hand finished episodes to replay."""

    def __init__(self, obs: np.ndarray, *, stack: int, replay: ReplayBuffer | None) -> None:
        self.stack = stack
        self.replay = replay
        self.frames = [[frame] for frame in quantize(obs)]
        self.actions: list[list[int]] = [[] for _ in self.frames]
        self.rewards: list[list[float]] = [[] for _ in self.frames]

    def stacked(self) -> np.ndarray:
        """``[N, stack, C, W, H]``; the first frame repeats at the start of an episode."""
        return np.stack(
            [
                np.stack([f[max(0, len(f) - 1 - back)] for back in range(self.stack - 1, -1, -1)])
                for f in self.frames
            ]
        )

    def step(self, actions, obs, rewards, terminated, truncated, info) -> list[dict[str, Any]]:
        """Record one vector step (``SameStep`` autoreset). Returns finished-episode stats."""
        finished = []
        next_frames = quantize(obs)
        for i in range(len(self.frames)):
            self.actions[i].append(int(actions[i]))
            self.rewards[i].append(float(rewards[i]))
            if not (terminated[i] or truncated[i]):
                self.frames[i].append(next_frames[i])
                continue
            # ``obs`` already belongs to the next episode here.
            self.frames[i].append(quantize(info["final_obs"][i]))
            if self.replay is not None:
                self.replay.add_episode(
                    self.frames[i],
                    self.actions[i],
                    self.rewards[i],
                    terminated=bool(terminated[i]),
                )
            final = info["final_info"]
            finished.append(
                {
                    "env_index": i,
                    "return": float(sum(self.rewards[i])),
                    "length": len(self.actions[i]),
                    "collision": float(final["collision"][i]),
                    "offroad": float(final["offroad"][i]),
                    "success": float(final["success"][i]),
                    "distance": float(final["distance_travelled"][i]),
                    "mean_speed": float(final["distance_travelled"][i]) / len(self.actions[i]),
                }
            )
            self.frames[i], self.actions[i], self.rewards[i] = [next_frames[i]], [], []
        return finished
