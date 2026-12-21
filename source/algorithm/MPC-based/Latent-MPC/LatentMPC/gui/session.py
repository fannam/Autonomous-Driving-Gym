"""State behind the GUI: a tree of simulator states plus the model's view of them."""

from __future__ import annotations

import base64
import copy
import io
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch

from ..environment.factory import make_env, quantize

MAX_IMAGINED_STEPS = 5
# 10 px per metre over 100 x 24 m: the same window as the occupancy grid.
RENDER_CONFIG = {
    "offscreen_rendering": True,
    "screen_width": 1000,
    "screen_height": 240,
    "scaling": 10,
    "centering_position": [0.5, 0.5],
}


@dataclass
class WorldNode:
    """One simulator state. Children are kept, so no action is ever simulated twice."""

    env: Any
    frame: np.ndarray
    parent: WorldNode | None = None
    action: int | None = None
    reward: float = 0.0
    outcome: str | None = None  # None while the episode is still running
    speed: float = 0.0
    children: dict[int, WorldNode] = field(default_factory=dict)

    def advance(self, action: int) -> WorldNode:
        if self.outcome is not None:
            raise ValueError("The episode has already ended here.")
        if action not in self.children:
            env = copy.deepcopy(self.env)
            # The reward wrapper remembers the cars ahead by id(), and a copy has new ids.
            env._prev_ahead_snapshot = env._snapshot_vehicles_ahead()
            obs, reward, terminated, truncated, info = env.step(action)
            outcome = None
            if terminated:
                outcome = "crash" if info["collision"] else "offroad"
            elif truncated:
                outcome = "time limit"
            self.children[action] = WorldNode(
                env=env,
                frame=quantize(obs),
                parent=self,
                action=action,
                reward=float(reward),
                outcome=outcome,
                speed=float(env.unwrapped.vehicle.speed),
            )
        return self.children[action]


def _encode_bytes(data: bytes) -> str:
    return base64.b64encode(data).decode("ascii")


class WorldSession:
    def __init__(self, agent) -> None:
        self.agent = agent
        self.model = agent.model.eval()
        self.path: list[WorldNode] = []
        self.seed = 0
        self.reset(0)

    # ----- the real world -----

    def reset(self, seed: int) -> None:
        env = make_env(
            heading=self.agent.config.model.observe_heading,
            render_mode="rgb_array",
            env_config_overrides=RENDER_CONFIG,
        )
        obs, _ = env.reset(seed=seed)
        self.seed = seed
        self.path = [
            WorldNode(env=env, frame=quantize(obs), speed=float(env.unwrapped.vehicle.speed))
        ]

    def node(self, t: int) -> WorldNode:
        if not 0 <= t < len(self.path):
            raise ValueError(f"Step {t} is outside this episode (0 to {len(self.path) - 1}).")
        return self.path[t]

    def step(self, t: int, action: int | None = None, depth: int = 1) -> int:
        """Move on from step ``t``. Anything recorded after ``t`` is replaced."""
        node = self.node(t)
        if action is None:
            action = int(self._scores(self.encode(node), depth).argmax())
        child = node.advance(action)
        self.path = [*self.path[: t + 1], child]
        return t + 1

    # ----- the model's world -----

    @torch.no_grad()
    def encode(self, node: WorldNode) -> torch.Tensor:
        frames = [node.frame]
        while len(frames) < self.agent.config.model.frame_stack:
            node = node.parent or node
            frames.insert(0, node.frame)
        return self.model.encode(torch.as_tensor(np.stack(frames))[None].to(self.agent.device))

    @torch.no_grad()
    def _scores(self, z: torch.Tensor, depth: int) -> torch.Tensor:
        if depth == 0:
            return self.model.q_values(z)[0]
        return self.agent.make_planner(depth).plan(self.model, z).first_action_scores[0]

    @torch.no_grad()
    def _decode(self, z: torch.Tensor) -> str:
        grid = self.agent.decoder(z)[0].float().sigmoid().cpu().numpy()
        return _encode_bytes(quantize(grid).tobytes())

    # ----- what the page asks for -----

    def scene(self, t: int, depth: int = 1) -> dict[str, Any]:
        node = self.node(t)
        z = self.encode(node)
        actions = torch.arange(self.model.n_actions, device=z.device)
        with torch.no_grad():
            _, _, termination = self.model.step(z.expand(len(actions), -1), actions)
        scores = self._scores(z, depth)
        return {
            "seed": self.seed,
            "t": t,
            "last": len(self.path) - 1,
            "outcome": node.outcome,
            "speed": node.speed,
            "return": sum(item.reward for item in self.path[: t + 1]),
            "taken": self.path[t + 1].action if t + 1 < len(self.path) else None,
            "scores": [round(float(v), 3) for v in scores],
            "crash_risk": [round(float(v), 4) for v in termination.sigmoid().mean(-1)],
            "best": int(scores.argmax()),
            "image": self._render(node),
        }

    def imagine(
        self, t: int, *, length: int, depth: int = 1, actions: list[int] | None = None
    ) -> dict[str, Any]:
        """Roll the model forward and run the simulator on the very same actions.

        Without ``actions`` the agent chooses each one from its *imagined* state, the way
        it pictures the future at step ``t``.
        """
        node: WorldNode | None = self.node(t)
        z = self.encode(node)
        grid_shape = list(node.frame.shape)
        now = {"real": _encode_bytes(node.frame.tobytes()), "imagined": self._decode(z)}
        steps, survival = [], 1.0
        for k in range(length if node.outcome is None else 0):
            action = actions[k] if actions else int(self._scores(z, depth).argmax())
            with torch.no_grad():
                z, reward_logits, termination = self.model.step(
                    z, torch.tensor([action], device=z.device)
                )
                reward = float(self.model.reward_bins.decode(reward_logits))
            survival *= 1.0 - float(termination.sigmoid().mean())
            node = node.advance(action) if node is not None and node.outcome is None else None
            steps.append(
                {
                    "action": action,
                    "imagined": {
                        "grid": self._decode(z),
                        "reward": reward,
                        "crash_by_now": 1.0 - survival,
                    },
                    # None once the real episode is over: there is nothing to compare with.
                    "real": node
                    and {
                        "grid": _encode_bytes(node.frame.tobytes()),
                        "reward": node.reward,
                        "outcome": node.outcome,
                    },
                }
            )
        return {"t": t, "shape": grid_shape, "now": now, "steps": steps}

    @staticmethod
    def _render(node: WorldNode) -> str:
        from PIL import Image

        world = node.env.unwrapped
        image = Image.fromarray(node.env.render())
        # Drop the viewer again, or every stored state would keep its own surfaces.
        world.viewer, world.enable_auto_render = None, False
        buffer = io.BytesIO()
        image.save(buffer, format="PNG")
        return _encode_bytes(buffer.getvalue())
