from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import torch

from .environment.factory import build_vector_env
from .training.collector import EpisodeRecorder
from .training.replay_buffer import ReplayBuffer

METRICS = ("return", "length", "collision", "offroad", "success", "distance", "mean_speed")


def run_episodes(
    policy: Callable[[np.ndarray], np.ndarray],
    seeds: list[int],
    *,
    n_envs: int = 10,
    stack: int = 2,
    replay: ReplayBuffer | None = None,
    **env_kwargs: Any,
) -> list[dict[str, Any]]:
    """Play one full episode per seed. ``policy`` maps uint8 frame stacks to actions.

    Uses the training-stage env by default, so episodes run the full 40 s instead of
    stopping at the success distance.
    """
    n_envs = min(n_envs, len(seeds))
    results: dict[int, dict[str, Any]] = {}
    envs = build_vector_env(n_envs, **env_kwargs)
    try:
        for offset in range(0, len(seeds), n_envs):
            # Pad the last group so every env always has a seed; extras are dropped.
            group = seeds[offset : offset + n_envs]
            padded = group + group[:1] * (n_envs - len(group))
            obs, _ = envs.reset(seed=padded)
            recorder = EpisodeRecorder(obs, stack=stack, replay=None)
            pending = set(range(len(group)))
            while pending:
                actions = policy(recorder.stacked())
                before = [(recorder.frames[i], recorder.actions[i], recorder.rewards[i])
                          for i in range(n_envs)]
                step = envs.step(actions)
                for episode in recorder.step(actions, *step):
                    index = episode.pop("env_index")
                    if index not in pending:
                        continue
                    pending.remove(index)
                    results[group[index]] = {"seed": group[index], **episode}
                    if replay is not None:
                        frames, taken, rewards = before[index]
                        replay.add_episode(
                            frames, taken, rewards, terminated=bool(step[2][index])
                        )
    finally:
        envs.close()
    return [results[seed] for seed in seeds]


def summarize(episodes: list[dict[str, Any]]) -> dict[str, float]:
    summary: dict[str, float] = {"episodes": len(episodes)}
    for key in METRICS:
        summary[key] = round(float(np.mean([e[key] for e in episodes])), 3)
    returns = [e["return"] for e in episodes]
    summary["return_sem"] = round(float(np.std(returns) / max(1, len(returns)) ** 0.5), 3)
    return summary


@torch.no_grad()
def open_loop_report(agent, replay: ReplayBuffer, *, batches: int = 8) -> dict[str, Any]:
    """How well the model predicts ``k`` steps ahead on episodes it never trained on."""
    config, stack = agent.config, agent.config.model.frame_stack
    horizon = config.loss.horizon
    totals = np.zeros((horizon, 5))
    probabilities, labels = [], []
    for _ in range(batches):
        batch = replay.sample(256, horizon, stack=stack, device=agent.device)
        z = start = agent.model.encode(batch.frames[:, :stack])
        for k in range(horizon):
            z, reward_logits, termination = agent.model.step(z, batch.actions[:, k])
            actual = agent.model.encode(batch.frames[:, k + 1 : k + 1 + stack])
            mask, reward = batch.mask[:, k], batch.rewards[:, k]
            predicted = agent.model.reward_bins.decode(reward_logits)
            totals[k] += [
                float((mask * (z - actual).square().sum(-1)).sum()),
                float((mask * (start - actual).square().sum(-1)).sum()),
                float((mask * (predicted - reward).square()).sum()),
                float((mask * (reward - (mask * reward).sum() / mask.sum()).square()).sum()),
                float(mask.sum()),
            ]
            if k == 0:
                probabilities.append(termination.sigmoid().mean(-1))
                labels.append(batch.terminated[:, 0])
    probability, label = torch.cat(probabilities), torch.cat(labels).bool()
    return {
        "latent_error_vs_no_change": [round(float(v), 3) for v in totals[:, 0] / totals[:, 1]],
        "reward_r2": [round(float(1 - v), 3) for v in totals[:, 2] / totals[:, 3]],
        "crash_recall_at_0.5": round(float((probability[label] > 0.5).float().mean()), 3),
        "crash_mean_predicted": round(float(probability.mean()), 4),
        "crash_actual_rate": round(float(label.float().mean()), 4),
    }
