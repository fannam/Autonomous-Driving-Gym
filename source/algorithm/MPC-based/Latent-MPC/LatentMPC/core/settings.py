from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

import yaml

from .. import PACKAGE_ROOT

DEFAULT_CONFIG_PATH = PACKAGE_ROOT / "configs" / "highway_latent_mpc.yaml"


@dataclass
class ModelConfig:
    # Add two grid layers that show which way each car points. Off by default so that
    # checkpoints from before this option still load.
    observe_heading: bool = False
    frame_stack: int = 2
    encoder_channels: tuple[int, ...] = (32, 64, 128)
    # "flat": one vector of latent_dim numbers. "spatial": a small map of the road with
    # spatial_channels numbers per cell, so that motion is a local shift.
    latent_type: str = "flat"
    latent_dim: int = 256
    simnorm_groups: int = 32
    spatial_cell: tuple[int, int] = (4, 2)  # metres per map cell, along and across
    spatial_channels: int = 16
    spatial_hidden: int = 64
    spatial_blocks: int = 4
    # Reward and crash heads also look at the imagined next map (spatial latent only).
    heads_see_next: bool = False
    # Independent networks that imagine the next map (spatial latent only). The first one is
    # trained with everything else, the others afterwards by ``scripts/add_dynamics.py``.
    dynamics_members: int = 1
    hidden_dim: int = 512
    num_bins: int = 101
    termination_members: int = 5
    reward_range: tuple[float, float] = (-15.0, 20.0)
    value_range: tuple[float, float] = (-20.0, 120.0)
    # Filled in from the environment, not from YAML.
    obs_shape: tuple[int, int, int] = (4, 100, 24)
    n_actions: int = 5


@dataclass
class LossConfig:
    horizon: int = 3
    gamma: float = 0.95
    td_lambda: float = 0.0  # 0 = one-step value targets, 1 = rewards of the whole unroll
    rho: float = 0.9
    consistency_coef: float = 20.0
    # "mse": mean over groups. "kl": sum over groups; unlike the squared error, its
    # gradient does not vanish when the prediction is confidently wrong.
    consistency_loss: str = "mse"
    reward_coef: float = 1.0
    termination_coef: float = 1.0
    value_coef: float = 0.5
    decoder_grad_weight: float = 10.0
    # Decode imagined latents and compare with what really happened. Trains the dynamics
    # only: the decoder is frozen here, so it cannot learn to hide mistakes.
    imagined_grid_coef: float = 0.0
    imagined_trains_decoder: bool = False


@dataclass
class PlannerConfig:
    horizon: int = 3
    eval_horizon: int = 1
    # When driving, also imagine the mirrored road and believe the higher crash risk.
    # Training skips it: it doubles the planning time.
    eval_mirror_check: bool = False
    envs_per_chunk: int = 4
    temperature_start: float = 1.0
    temperature_end: float = 0.2
    epsilon: float = 0.05


@dataclass
class ReplayConfig:
    capacity: int = 100_000
    crash_fraction: float = 0.25
    flip_augment: bool = True
    shift_augment: tuple[int, int] = (4, 1)


@dataclass
class TrainingConfig:
    n_envs: int = 18
    total_env_steps: int = 100_000
    warmup_steps: int = 3_000
    temperature_decay_steps: int = 40_000
    updates_per_env_step: float = 0.25
    batch_size: int = 256
    learning_rate: float = 3e-4
    encoder_lr_scale: float = 0.5
    max_grad_norm: float = 20.0
    ema_tau: float = 0.01
    decoder_every: int = 4
    log_every_steps: int = 2_000
    checkpoint_every_steps: int = 10_000
    model_path: str = "models/latent_mpc_highway.pt"
    metrics_path: str = "outputs/latent_mpc_metrics.jsonl"


@dataclass
class LatentMPCConfig:
    model: ModelConfig = field(default_factory=ModelConfig)
    loss: LossConfig = field(default_factory=LossConfig)
    planner: PlannerConfig = field(default_factory=PlannerConfig)
    replay: ReplayConfig = field(default_factory=ReplayConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> LatentMPCConfig:
        sections = {
            "model": ModelConfig,
            "loss": LossConfig,
            "planner": PlannerConfig,
            "replay": ReplayConfig,
            "training": TrainingConfig,
        }
        unknown = set(raw) - set(sections)
        if unknown:
            raise ValueError(f"Unknown config sections: {sorted(unknown)}")
        built = {}
        for name, section_cls in sections.items():
            values = dict(raw.get(name) or {})
            bad = set(values) - {f.name for f in fields(section_cls)}
            if bad:
                raise ValueError(f"Unknown keys in config section {name!r}: {sorted(bad)}")
            built[name] = section_cls(
                **{k: tuple(v) if isinstance(v, list) else v for k, v in values.items()}
            )
        config = cls(**built)
        if config.model.latent_type not in ("flat", "spatial"):
            raise ValueError("latent_type must be 'flat' or 'spatial'.")
        if tuple(config.model.spatial_cell) not in ((4, 2), (8, 4)):
            raise ValueError("spatial_cell must be [4, 2] or [8, 4].")
        if config.loss.consistency_loss not in ("mse", "kl"):
            raise ValueError("consistency_loss must be 'mse' or 'kl'.")
        if config.model.dynamics_members < 1:
            raise ValueError("dynamics_members must be at least 1.")
        if config.model.dynamics_members > 1 and config.model.latent_type != "spatial":
            raise ValueError("Extra dynamics members need a spatial latent.")
        if config.model.spatial_channels % 8:
            raise ValueError("spatial_channels must be divisible by 8.")
        if config.model.latent_dim % config.model.simnorm_groups:
            raise ValueError("latent_dim must be divisible by simnorm_groups.")
        if min(config.planner.horizon, config.planner.eval_horizon, config.loss.horizon) < 1:
            raise ValueError("Horizons must be at least 1.")
        return config

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def load_config(path: str | Path | None = None) -> LatentMPCConfig:
    config_path = Path(path) if path else DEFAULT_CONFIG_PATH
    return LatentMPCConfig.from_dict(yaml.safe_load(config_path.read_text(encoding="utf-8")) or {})
