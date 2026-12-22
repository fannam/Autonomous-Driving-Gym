from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

import torch


@dataclass
class Plan:
    action: torch.Tensor  # [B] greedy first action
    first_action_scores: torch.Tensor  # [B, A] best score reachable from each first action
    sequence: torch.Tensor  # [B, H] best action sequence


@dataclass
class View:
    """One opinion on the same situation: a model, its latent, and how it numbers actions."""

    model: Any
    z: torch.Tensor  # [B, D]
    actions: tuple[int, ...] | None = None  # what this view calls each real action
    member: int = 0  # which of the model's dynamics networks imagines the future

    def step(self, z: torch.Tensor, action: torch.Tensor):
        # Models with a single dynamics network need not know about members.
        extra = {"member": self.member} if self.member else {}
        return self.model.step(z, action, **extra)


class TreePlanner:
    """Score every action sequence of length ``horizon`` under the world model.

    Prefixes are shared, so 5 actions and horizon 5 need 3,905 model steps for 3,125
    sequences. The result is the exact optimum of the *model*, with nothing to tune.

    Several views of the same road can be planned together. Rewards and values are averaged,
    but the crash risk is the highest one: a planner is drawn to the rare states where one
    prediction wrongly says "safe", and a second view seldom makes the same mistake.
    """

    def __init__(
        self, *, horizon: int, gamma: float, envs_per_chunk: int = 4, mirror_check: bool = False
    ) -> None:
        if horizon < 1:
            raise ValueError("horizon must be at least 1.")
        self.horizon = int(horizon)
        self.gamma = float(gamma)
        self.envs_per_chunk = max(1, int(envs_per_chunk))
        self.mirror_check = bool(mirror_check)  # read by the agent, which builds the views

    def plan(self, model, z: torch.Tensor) -> Plan:
        return self.plan_views([View(model, z)])

    @torch.no_grad()
    def plan_views(self, views: list[View]) -> Plan:
        parts = [
            self._plan_chunk([replace(v, z=z) for v, z in zip(views, chunk)])
            for chunk in zip(*(view.z.split(self.envs_per_chunk) for view in views))
        ]
        scores, sequences = (torch.cat(items) for items in zip(*parts))
        return Plan(scores.argmax(-1), scores, sequences)

    def _plan_chunk(self, views: list[View]) -> tuple[torch.Tensor, torch.Tensor]:
        latents = [view.z for view in views]
        batch, n_actions = latents[0].shape[0], views[0].model.n_actions
        device = latents[0].device
        numbering = [
            torch.tensor(view.actions or range(n_actions), device=device) for view in views
        ]
        returns = torch.zeros(batch, device=device)
        survival = torch.ones(batch, device=device)
        discount = 1.0
        for _ in range(self.horizon):
            nodes = latents[0].shape[0]
            rewards, risks = [], []
            for index, view in enumerate(views):
                z = latents[index].repeat_interleave(n_actions, dim=0)
                latents[index], reward_logits, termination = view.step(
                    z, numbering[index].repeat(nodes)
                )
                rewards.append(view.model.reward_bins.decode(reward_logits))
                # Trust the most worried ensemble member as well.
                risks.append(termination.sigmoid().amax(-1))
            survival = survival.repeat_interleave(n_actions)
            # The terminal step's own reward (the crash penalty) still counts.
            returns = returns.repeat_interleave(n_actions) + discount * survival * torch.stack(
                rewards
            ).mean(0)
            survival = survival * (1.0 - torch.stack(risks).amax(0))
            discount *= self.gamma
        value = torch.stack([view.model.value(z) for view, z in zip(views, latents)]).mean(0)
        returns = returns + discount * survival * value

        # Leaf index in base ``n_actions`` spells out the sequence, first action first.
        per_first = returns.view(batch, n_actions, -1)
        scores = per_first.amax(-1)
        leaf = returns.view(batch, -1).argmax(-1)
        digits = [
            (leaf // n_actions ** (self.horizon - 1 - k)) % n_actions for k in range(self.horizon)
        ]
        return scores, torch.stack(digits, dim=-1)


def sample_exploration(
    scores: torch.Tensor, *, temperature: float, epsilon: float
) -> torch.Tensor:
    """Softmax over first-action scores, with a small uniform floor."""
    probs = (scores / max(temperature, 1e-6)).softmax(-1)
    probs = (1.0 - epsilon) * probs + epsilon / scores.shape[-1]
    return torch.multinomial(probs, 1).squeeze(-1)
