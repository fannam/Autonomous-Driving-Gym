from __future__ import annotations

import copy
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from .. import PACKAGE_ROOT
from ..core.settings import LatentMPCConfig
from ..environment.factory import build_vector_env
from ..network import GridDecoder, WorldModel
from ..planning import TreePlanner, View
from ..planning.tree_planner import sample_exploration
from .collector import EpisodeRecorder
from .replay_buffer import (
    MIRRORED_ACTION,
    ReplayBuffer,
    SequenceBatch,
    mirror_frames,
    random_shift,
)


def resolve_device(name: str = "auto") -> torch.device:
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(name)


def resolve_path(path: str | Path) -> Path:
    path = Path(path).expanduser()
    return path if path.is_absolute() else PACKAGE_ROOT / path


def lambda_returns(
    batch: SequenceBatch, next_value: torch.Tensor, *, gamma: float, td_lambda: float
) -> torch.Tensor:
    """TD(lambda) targets inside the sampled window, ``[B, H]``.

    Time-limit endings are not ``terminated``, so they keep bootstrapping.
    """
    target = torch.zeros_like(batch.rewards)
    ahead = next_value[:, -1]
    for k in reversed(range(batch.rewards.shape[1])):
        if k < batch.rewards.shape[1] - 1:
            # Past the end of an episode there is no later return to use.
            weight = td_lambda * batch.mask[:, k + 1]
            ahead = (1.0 - weight) * next_value[:, k] + weight * target[:, k + 1]
        target[:, k] = batch.rewards[:, k] + gamma * (1.0 - batch.terminated[:, k]) * ahead
    return target


class LatentMPCAgent:
    """World model, its EMA target, the debug decoder, and one gradient step."""

    def __init__(self, config: LatentMPCConfig, device: str | torch.device = "cpu") -> None:
        self.config = config
        self.device = torch.device(device)
        self.model = WorldModel(config.model).to(self.device)
        self.target = copy.deepcopy(self.model).requires_grad_(False)
        self.decoder = GridDecoder(config.model).to(self.device)
        training = config.training
        encoder = [*self.model.conv.parameters(), *self.model.project.parameters()]
        encoder_ids = {id(p) for p in encoder}
        rest = [p for p in self.model.parameters() if id(p) not in encoder_ids]
        self.optimizer = torch.optim.Adam(
            [
                {"params": encoder, "lr": training.learning_rate * training.encoder_lr_scale},
                {"params": rest},
            ],
            lr=training.learning_rate,
            fused=True,
        )
        self.decoder_optimizer = torch.optim.Adam(self.decoder.parameters(), lr=1e-3, fused=True)
        self.planner = self.make_planner()
        # Other trained agents asked for a second opinion when driving, see ``views``.
        self.advisors: list[LatentMPCAgent] = []
        self.updates = 0

    def make_planner(
        self, horizon: int | None = None, *, mirror_check: bool = False
    ) -> TreePlanner:
        return TreePlanner(
            mirror_check=mirror_check,
            horizon=horizon or self.config.planner.horizon,
            gamma=self.config.loss.gamma,
            envs_per_chunk=self.config.planner.envs_per_chunk,
        )

    def driving_planner(self, horizon: int | None = None) -> TreePlanner:
        """The planner to use after training: deeper and more careful."""
        config = self.config.planner
        return self.make_planner(
            horizon or config.eval_horizon, mirror_check=config.eval_mirror_check
        )

    def add_advisor(self, advisor: LatentMPCAgent) -> None:
        if advisor.config.model.obs_shape != self.config.model.obs_shape:
            raise ValueError("Both agents must be trained on the same grid layers.")
        self.advisors.append(advisor)

    @torch.no_grad()
    def views(self, frames: torch.Tensor, *, mirror_check: bool) -> list[View]:
        """What the planner looks at: this model's view first, then second opinions."""
        members = range(self.config.model.dynamics_members)
        z = self.model.encode(frames)
        views = [View(self.model, z, member=member) for member in members]
        if mirror_check:
            z, renamed = self.model.encode(mirror_frames(frames)), tuple(MIRRORED_ACTION.tolist())
            views += [View(self.model, z, renamed, member) for member in members]
        for advisor in self.advisors:
            views += advisor.views(frames, mirror_check=mirror_check)
        return views

    @torch.no_grad()
    def act(
        self,
        frames: np.ndarray,
        *,
        temperature: float = 0.0,
        epsilon: float = 0.0,
        planner: TreePlanner | None = None,
    ) -> np.ndarray:
        planner = planner or self.planner
        frames = torch.as_tensor(frames).to(self.device)
        plan = planner.plan_views(self.views(frames, mirror_check=planner.mirror_check))
        if temperature <= 0.0 and epsilon <= 0.0:
            return plan.action.cpu().numpy()
        return (
            sample_exploration(plan.first_action_scores, temperature=temperature, epsilon=epsilon)
            .cpu()
            .numpy()
        )

    def _consistency(self, z: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Distance between imagined and encoded latents, ``[B]``."""
        if self.config.loss.consistency_loss == "kl":
            # Every group is a small probability distribution.
            z, target = z.float(), target.float()
            return (target * ((target + 1e-6).log() - (z + 1e-6).log())).sum(-1)
        return F.mse_loss(z, target, reduction="none").sum(-1) / self.model.groups

    def world_model_loss(
        self, batch: SequenceBatch
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        loss_config, stack = self.config.loss, self.config.model.frame_stack
        batch_size, horizon = batch.actions.shape

        with torch.no_grad():
            windows = torch.stack(
                [batch.frames[:, k + 1 : k + 1 + stack] for k in range(horizon)], dim=1
            )
            next_z = self.target.encode(windows.flatten(0, 1))
            next_value = self.target.value(next_z).view(batch_size, horizon)
            next_z = next_z.view(batch_size, horizon, -1)
            td_target = lambda_returns(
                batch, next_value, gamma=loss_config.gamma, td_lambda=loss_config.td_lambda
            )

        z0 = self.model.encode(batch.frames[:, :stack])
        z = z0
        sums: dict[str, Any] = {}
        total_weight = 0.0
        for k in range(horizon):
            action = batch.actions[:, k]
            weight = batch.weights * batch.mask[:, k] * loss_config.rho**k
            q_logits = self.model.q_logits(z)
            chosen = q_logits[:, torch.arange(batch_size, device=z.device), action]
            value_loss = self.model.value_bins.loss(
                chosen, td_target[:, k].expand(2, -1)
            ).sum(0)
            z, reward_logits, termination = self.model.step(z, action)
            terms = {
                "consistency": self._consistency(z, next_z[:, k]),
                "reward": self.model.reward_bins.loss(reward_logits, batch.rewards[:, k]),
                "termination": F.binary_cross_entropy_with_logits(
                    termination,
                    batch.terminated[:, k, None].expand_as(termination),
                    reduction="none",
                ).mean(-1),
                "value": value_loss,
            }
            if loss_config.imagined_grid_coef > 0.0:
                terms["imagined_grid"] = self.decoder.imagined_loss(
                    z, batch.frames[:, stack + k], loss_config.imagined_trains_decoder
                )
            for key, term in terms.items():
                sums[key] = sums.get(key, 0.0) + (weight * term).sum()
            total_weight = total_weight + weight.sum()
        metrics = {key: value / total_weight for key, value in sums.items()}
        loss = (
            loss_config.consistency_coef * metrics["consistency"]
            + loss_config.reward_coef * metrics["reward"]
            + loss_config.termination_coef * metrics["termination"]
            + loss_config.value_coef * metrics["value"]
            + loss_config.imagined_grid_coef * metrics.get("imagined_grid", 0.0)
        )
        return loss, z0, metrics

    def _autocast(self) -> torch.autocast:
        return torch.autocast(
            self.device.type, torch.bfloat16, enabled=self.device.type == "cuda"
        )

    def update(self, batch: SequenceBatch) -> dict[str, torch.Tensor]:
        training, grad_weight = self.config.training, self.config.loss.decoder_grad_weight
        with self._autocast():
            loss, z0, metrics = self.world_model_loss(batch)
        train_decoder = grad_weight > 0.0 or self.updates % training.decoder_every == 0
        self.optimizer.zero_grad(set_to_none=True)
        if train_decoder:
            self.decoder_optimizer.zero_grad(set_to_none=True)
            current = batch.frames[:, self.config.model.frame_stack - 1]
            with self._autocast():
                decoder_loss = self.decoder.loss(z0, current, grad_weight)
            metrics["decoder"] = decoder_loss
            loss = loss + decoder_loss
        loss.backward()
        metrics["grad_norm"] = torch.nn.utils.clip_grad_norm_(
            self.model.parameters(), training.max_grad_norm
        )
        self.optimizer.step()
        if train_decoder:
            self.decoder_optimizer.step()
        with torch.no_grad():
            torch._foreach_lerp_(
                list(self.target.parameters()), list(self.model.parameters()), training.ema_tau
            )
        self.updates += 1
        return {key: value.detach() for key, value in metrics.items()}

    def save(self, path: str | Path, **extra: Any) -> Path:
        path = resolve_path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "config": self.config.to_dict(),
                "model": self.model.state_dict(),
                "target": self.target.state_dict(),
                "decoder": self.decoder.state_dict(),
                "updates": self.updates,
                **extra,
            },
            path,
        )
        return path

    @classmethod
    def load(cls, path: str | Path, device: str | torch.device = "cpu") -> LatentMPCAgent:
        checkpoint = torch.load(resolve_path(path), map_location=device, weights_only=True)
        agent = cls(LatentMPCConfig.from_dict(checkpoint["config"]), device)
        agent.model.load_state_dict(checkpoint["model"])
        agent.target.load_state_dict(checkpoint["target"])
        agent.decoder.load_state_dict(checkpoint["decoder"])
        agent.updates = int(checkpoint["updates"])
        return agent


def train(
    config: LatentMPCConfig,
    *,
    device: str = "auto",
    seed: int = 21,
    max_minutes: float | None = None,
    verbose: bool = True,
) -> LatentMPCAgent:
    """Collect and learn at the same time: gradient steps run while the envs simulate."""
    if config.model.dynamics_members != 1:
        raise ValueError("Train with one dynamics network, then run scripts/add_dynamics.py.")
    training, planner = config.training, config.planner
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    envs = build_vector_env(training.n_envs, heading=config.model.observe_heading)
    try:
        obs, _ = envs.reset(seed=[seed + i for i in range(training.n_envs)])
        config.model.obs_shape = tuple(int(n) for n in obs.shape[1:])
        config.model.n_actions = int(envs.single_action_space.n)
        agent = LatentMPCAgent(config, resolve_device(device))
        replay = ReplayBuffer(config.replay.capacity, config.model.obs_shape, seed)
        recorder = EpisodeRecorder(obs, stack=config.model.frame_stack, replay=replay)

        metrics_path = resolve_path(training.metrics_path)
        metrics_path.parent.mkdir(parents=True, exist_ok=True)
        metrics_path.write_text("", encoding="utf-8")
        episodes: list[dict[str, Any]] = []
        losses: list[dict[str, torch.Tensor]] = []
        env_steps, owed_updates = 0, 0.0
        next_log, next_checkpoint = training.log_every_steps, training.checkpoint_every_steps
        started = time.monotonic()

        while env_steps < training.total_env_steps:
            if max_minutes is not None and time.monotonic() - started > max_minutes * 60:
                break
            learning = env_steps >= training.warmup_steps and len(replay) > 0
            if learning:
                progress = min(
                    1.0, (env_steps - training.warmup_steps) / training.temperature_decay_steps
                )
                temperature = planner.temperature_start + progress * (
                    planner.temperature_end - planner.temperature_start
                )
                actions = agent.act(
                    recorder.stacked(), temperature=temperature, epsilon=planner.epsilon
                )
            else:
                actions = rng.integers(config.model.n_actions, size=training.n_envs)

            is_async = hasattr(envs, "step_async")
            if is_async:
                envs.step_async(actions)
            if learning:
                owed_updates += training.n_envs * training.updates_per_env_step
                while owed_updates >= 1.0:
                    batch = replay.sample(
                        training.batch_size,
                        config.loss.horizon,
                        stack=config.model.frame_stack,
                        crash_fraction=config.replay.crash_fraction,
                        flip=config.replay.flip_augment,
                        device=agent.device,
                    )
                    batch.frames = random_shift(batch.frames, config.replay.shift_augment)
                    losses.append(agent.update(batch))
                    owed_updates -= 1.0
            result = envs.step_wait() if is_async else envs.step(actions)
            episodes += recorder.step(actions, *result)
            env_steps += training.n_envs

            if env_steps >= next_log:
                next_log += training.log_every_steps
                record = {
                    "env_steps": env_steps,
                    "updates": agent.updates,
                    "minutes": round((time.monotonic() - started) / 60, 2),
                    "episodes": len(episodes),
                }
                for key in ("return", "length", "collision", "offroad", "success", "mean_speed"):
                    if episodes:
                        record[key] = round(float(np.mean([e[key] for e in episodes])), 4)
                for key in sorted({key for item in losses for key in item}):
                    values = torch.stack([item[key] for item in losses if key in item])
                    record[f"loss/{key}"] = round(float(values.mean()), 5)
                with metrics_path.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(record) + "\n")
                if verbose:
                    print(record, flush=True)
                episodes, losses = [], []
            if env_steps >= next_checkpoint:
                next_checkpoint += training.checkpoint_every_steps
                agent.save(training.model_path, env_steps=env_steps)
        agent.save(training.model_path, env_steps=env_steps)
        return agent
    finally:
        envs.close()
