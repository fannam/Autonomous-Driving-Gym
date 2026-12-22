from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np
import torch

# DiscreteMetaAction: 0 LANE_LEFT, 1 IDLE, 2 LANE_RIGHT, 3 FASTER, 4 SLOWER
MIRRORED_ACTION = np.array([2, 1, 0, 3, 4])
# presence, speed, on_lane, on_road, turned right, turned left
HEADING_CHANNELS = 6


@dataclass
class SequenceBatch:
    frames: torch.Tensor  # uint8 [B, stack + H, C, W, H_grid]
    actions: torch.Tensor  # [B, H]
    rewards: torch.Tensor  # [B, H]
    terminated: torch.Tensor  # [B, H]
    mask: torch.Tensor  # [B, H], 1 where the transition really happened
    weights: torch.Tensor  # [B], undoes the crash oversampling


def mirror_frames(frames: torch.Tensor) -> torch.Tensor:
    """Swap left and right in ``[B, T, C, W, H]``. Actions need ``MIRRORED_ACTION``."""
    frames = frames.flip(-1)
    if frames.shape[2] == HEADING_CHANNELS:
        frames = frames[:, :, [0, 1, 2, 3, 5, 4]]  # cars turned left are now turned right
    return frames


def random_shift(frames: torch.Tensor, max_shift: tuple[int, int]) -> torch.Tensor:
    """Shift each sequence as a whole, repeating the border (as in DrQ)."""
    batch = frames.shape[0]
    for axis, limit in zip((3, 4), max_shift):
        if limit <= 0:
            continue
        size = frames.shape[axis]
        offset = torch.randint(-limit, limit + 1, (batch, 1), device=frames.device)
        index = (torch.arange(size, device=frames.device) + offset).clamp(0, size - 1)
        shape = [batch, 1, 1, 1, 1]
        shape[axis] = size
        frames = frames.gather(axis, index.view(shape).expand_as(frames))
    return frames


class ReplayBuffer:
    """Whole episodes in one ring of frames.

    An episode with L transitions takes L + 1 slots; the last holds only the final
    observation. Sequences that would run past the end of an episode are masked there,
    so they never leak into the next one.
    """

    def __init__(self, capacity: int, obs_shape: tuple[int, int, int], seed: int = 0) -> None:
        self.capacity = int(capacity)
        self.obs = np.zeros((self.capacity, *obs_shape), dtype=np.uint8)
        self.action = np.zeros(self.capacity, dtype=np.int64)
        self.reward = np.zeros(self.capacity, dtype=np.float32)
        self.terminated = np.zeros(self.capacity, dtype=bool)
        self.start = np.zeros(self.capacity, dtype=np.int64)
        self.end = np.zeros(self.capacity, dtype=np.int64)
        self.valid = np.zeros(self.capacity, dtype=bool)
        self.episodes: deque[tuple[int, int]] = deque()
        self.cursor = 0
        self.rng = np.random.default_rng(seed)
        self._index_cache: tuple[int, np.ndarray, np.ndarray] | None = None

    def __len__(self) -> int:
        return int(self.valid.sum())

    def add_episode(self, frames, actions, rewards, *, terminated: bool) -> None:
        length = len(actions)
        if length == 0 or len(frames) != length + 1 or len(rewards) != length:
            raise ValueError("An episode needs L actions, L rewards and L + 1 frames.")
        if length + 1 > self.capacity:
            raise ValueError("Episode is longer than the replay buffer.")
        if self.cursor + length + 1 > self.capacity:
            self._evict(self.cursor, self.capacity)
            self.cursor = 0
        first, last = self.cursor, self.cursor + length
        self._evict(first, last + 1)

        self.obs[first : last + 1] = np.stack(frames)
        self.action[first:last] = actions
        self.reward[first:last] = rewards
        self.terminated[first : last + 1] = False
        self.terminated[last - 1] = bool(terminated)
        self.start[first : last + 1] = first
        self.end[first : last + 1] = last
        self.valid[first:last] = True
        self.valid[last] = False
        self.episodes.append((first, last))
        self.cursor = last + 1
        self._index_cache = None

    def _evict(self, low: int, high: int) -> None:
        while self.episodes:
            first, last = self.episodes[0]
            if first >= high or last < low:
                break
            self.valid[first : last + 1] = False
            self.episodes.popleft()

    def _indices(self, horizon: int) -> tuple[np.ndarray, np.ndarray]:
        if self._index_cache is None or self._index_cache[0] != horizon:
            starts = np.flatnonzero(self.valid)
            last_step = self.end[starts] - 1
            crash = starts[self.terminated[last_step] & (last_step - starts < horizon)]
            self._index_cache = (horizon, starts, crash)
        return self._index_cache[1], self._index_cache[2]

    def sample(
        self,
        batch_size: int,
        horizon: int,
        *,
        stack: int = 2,
        crash_fraction: float = 0.0,
        flip: bool = False,
        device: str | torch.device = "cpu",
    ) -> SequenceBatch:
        starts, crash = self._indices(horizon)
        if starts.size == 0:
            raise ValueError("Cannot sample from an empty replay buffer.")
        n_crash = int(batch_size * crash_fraction) if crash.size else 0
        index = np.concatenate(
            (self.rng.choice(starts, batch_size - n_crash), self.rng.choice(crash, n_crash))
            if n_crash
            else (self.rng.choice(starts, batch_size),)
        )
        # Importance weights: predicted crash probability must stay calibrated.
        fraction = n_crash / batch_size
        is_crash = self.terminated[self.end[index] - 1] & (
            self.end[index] - 1 - index < horizon
        )
        density = (1.0 - fraction) + (
            fraction * is_crash * starts.size / max(1, crash.size)
        )

        first, last = self.start[index][:, None], self.end[index][:, None]
        frame_index = index[:, None] + np.arange(-(stack - 1), horizon + 1)
        frames = self.obs[np.clip(frame_index, first, last)]
        step_index = index[:, None] + np.arange(horizon)
        mask = step_index < last
        step_index = np.minimum(step_index, last - 1)
        actions = self.action[step_index]
        if flip:
            mirrored = self.rng.random(batch_size) < 0.5
            frames[mirrored] = mirror_frames(torch.from_numpy(frames[mirrored])).numpy()
            actions[mirrored] = MIRRORED_ACTION[actions[mirrored]]

        def to_device(array, dtype):
            return torch.as_tensor(array, dtype=dtype).to(device, non_blocking=True)

        return SequenceBatch(
            frames=to_device(frames, torch.uint8),
            actions=to_device(actions, torch.long),
            rewards=to_device(self.reward[step_index], torch.float32),
            terminated=to_device(self.terminated[step_index] & mask, torch.float32),
            mask=to_device(mask, torch.float32),
            weights=to_device(1.0 / density, torch.float32),
        )
