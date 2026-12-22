"""Add independent dynamics networks to a trained model, leaving everything else untouched.

A single network is sometimes confidently wrong about the next second. A second one with its
own random start seldom makes the same mistake, and the planner believes the most worried.
"""

from __future__ import annotations

import copy
from collections.abc import Callable

import numpy as np
import torch
import torch.nn.functional as F

from ..environment.factory import build_vector_env
from ..network.world_model import SpatialDynamics
from .collector import EpisodeRecorder
from .replay_buffer import ReplayBuffer, random_shift
from .trainer import LatentMPCAgent


def with_extra_dynamics(agent: LatentMPCAgent, count: int) -> LatentMPCAgent:
    """A copy of ``agent`` with ``count`` more, still untrained, dynamics networks."""
    if not agent.model.spatial:
        raise ValueError("Extra dynamics need a spatial latent.")
    config = copy.deepcopy(agent.config)
    config.model.dynamics_members += count
    grown = LatentMPCAgent(config, agent.device)
    for name in ("model", "target"):
        missing, unexpected = getattr(grown, name).load_state_dict(
            getattr(agent, name).state_dict(), strict=False
        )
        if unexpected or not all(key.startswith("extra_dynamics.") for key in missing):
            raise RuntimeError("The checkpoint does not match its own configuration.")
    grown.decoder.load_state_dict(agent.decoder.state_dict())
    grown.updates = agent.updates
    return grown


def collect_driving(
    agent: LatentMPCAgent, replay: ReplayBuffer, *, env_steps: int, n_envs: int, seed: int
) -> None:
    """Drive with little, some and much randomness, for good and bad situations alike."""
    rng = np.random.default_rng(seed)
    planner = agent.make_planner(1)
    styles = np.array([(0.05, 0.0), (0.3, 0.05), (1.5, 0.2)])  # temperature, epsilon
    envs = build_vector_env(n_envs, heading=agent.config.model.observe_heading)
    try:
        obs, _ = envs.reset(seed=[seed + index for index in range(n_envs)])
        recorder = EpisodeRecorder(obs, stack=agent.config.model.frame_stack, replay=replay)
        style = styles[rng.integers(len(styles), size=n_envs)]
        while len(replay) < env_steps:
            frames = torch.as_tensor(recorder.stacked()).to(agent.device)
            plan = planner.plan_views(agent.views(frames, mirror_check=False))
            scores = plan.first_action_scores.cpu().numpy()
            logits = (scores - scores.max(1, keepdims=True)) / style[:, :1]
            chances = np.exp(logits) / np.exp(logits).sum(1, keepdims=True)
            chances = (1.0 - style[:, 1:]) * chances + style[:, 1:] / scores.shape[1]
            draws = rng.random((n_envs, 1))
            actions = (chances.cumsum(1) < draws).sum(1).clip(max=scores.shape[1] - 1)
            for episode in recorder.step(actions, *envs.step(actions)):
                style[episode["env_index"]] = styles[rng.integers(len(styles))]
    finally:
        envs.close()


def train_member(
    agent: LatentMPCAgent,
    member: int,
    replay: ReplayBuffer,
    *,
    updates: int,
    batch_size: int = 64,
    horizon: int = 2,
    learning_rate: float = 6e-4,
    log: Callable[[int, dict[str, float]], None] | None = None,
    log_every: int = 500,
) -> None:
    """Teach ``extra_dynamics[member - 1]`` to imagine what the frozen encoder will see."""
    model, config = agent.model, agent.config
    network: SpatialDynamics = model.extra_dynamics[member - 1]
    model.requires_grad_(False)
    network.requires_grad_(True)
    optimizer = torch.optim.AdamW(network.parameters(), lr=learning_rate, weight_decay=1e-4)
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, learning_rate, total_steps=updates, pct_start=0.05
    )
    stack = config.model.frame_stack
    try:
        for update in range(1, updates + 1):
            batch = replay.sample(
                batch_size,
                horizon,
                stack=stack,
                crash_fraction=config.replay.crash_fraction,
                flip=config.replay.flip_augment,
                device=agent.device,
            )
            frames = random_shift(batch.frames, config.replay.shift_augment)
            with agent._autocast():
                with torch.no_grad():
                    latents = [model.encode(frames[:, k : k + stack]) for k in range(horizon + 1)]
                z, sums, total = latents[0], {}, 0.0
                for k in range(horizon):
                    weight = batch.weights * batch.mask[:, k]
                    z, reward_logits, termination = model.step(z, batch.actions[:, k], member)
                    target = batch.terminated[:, k, None].expand_as(termination)
                    terms = {
                        "consistency": agent._consistency(z, latents[k + 1]),
                        "reward": model.reward_bins.loss(reward_logits, batch.rewards[:, k]),
                        "termination": F.binary_cross_entropy_with_logits(
                            termination, target, reduction="none"
                        ).mean(-1),
                    }
                    for key, term in terms.items():
                        sums[key] = sums.get(key, 0.0) + (weight * term).sum()
                    total = total + weight.sum()
            loss = (
                config.loss.consistency_coef * sums["consistency"]
                + config.loss.reward_coef * sums["reward"]
                + config.loss.termination_coef * sums["termination"]
            ) / total
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(network.parameters(), config.training.max_grad_norm)
            optimizer.step()
            schedule.step()
            if log is not None and update % log_every == 0:
                log(update, {key: float(value.detach() / total) for key, value in sums.items()})
    finally:
        model.requires_grad_(True)
