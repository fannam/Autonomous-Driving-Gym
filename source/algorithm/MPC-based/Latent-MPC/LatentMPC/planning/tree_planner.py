from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class Plan:
    action: torch.Tensor  # [B] greedy first action
    first_action_scores: torch.Tensor  # [B, A] best score reachable from each first action
    sequence: torch.Tensor  # [B, H] best action sequence


class TreePlanner:
    """Score every action sequence of length ``horizon`` under the world model.

    Prefixes are shared, so 5 actions and horizon 5 need 3,905 model steps for 3,125
    sequences. The result is the exact optimum of the *model*, with nothing to tune.
    """

    def __init__(self, *, horizon: int, gamma: float, envs_per_chunk: int = 4) -> None:
        if horizon < 1:
            raise ValueError("horizon must be at least 1.")
        self.horizon = int(horizon)
        self.gamma = float(gamma)
        self.envs_per_chunk = max(1, int(envs_per_chunk))

    @torch.no_grad()
    def plan(self, model, z: torch.Tensor) -> Plan:
        parts = [self._plan_chunk(model, chunk) for chunk in z.split(self.envs_per_chunk)]
        scores, sequences = (torch.cat(items) for items in zip(*parts))
        return Plan(scores.argmax(-1), scores, sequences)

    def _plan_chunk(self, model, z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        batch, n_actions = z.shape[0], model.n_actions
        returns = torch.zeros(batch, device=z.device)
        survival = torch.ones(batch, device=z.device)
        discount = 1.0
        actions = torch.arange(n_actions, device=z.device)
        for _ in range(self.horizon):
            nodes = z.shape[0]
            z = z.repeat_interleave(n_actions, dim=0)
            z, reward_logits, termination = model.step(z, actions.repeat(nodes))
            survival = survival.repeat_interleave(n_actions)
            reward = model.reward_bins.decode(reward_logits)
            # The terminal step's own reward (the crash penalty) still counts.
            returns = returns.repeat_interleave(n_actions) + discount * survival * reward
            # Trust the most worried ensemble member: a planner seeks out states where a
            # single predictor wrongly says "safe".
            survival = survival * (1.0 - termination.sigmoid().amax(-1))
            discount *= self.gamma
        returns = returns + discount * survival * model.value(z)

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
