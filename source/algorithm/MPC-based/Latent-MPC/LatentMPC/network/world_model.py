from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..core.settings import ModelConfig


class TwoHot(nn.Module):
    """Represent a scalar as a distribution over evenly spaced bins.

    Classification copes better than MSE with rewards that mix a smooth speed term
    and rare large penalties, and the expected value stays unbiased.
    """

    def __init__(self, low: float, high: float, num_bins: int) -> None:
        super().__init__()
        self.low, self.high, self.num_bins = float(low), float(high), int(num_bins)
        self.register_buffer("bins", torch.linspace(low, high, num_bins))

    def encode(self, value: torch.Tensor) -> torch.Tensor:
        position = (value.clamp(self.low, self.high) - self.low) / (self.high - self.low)
        position = position * (self.num_bins - 1)
        lower = position.floor().long().clamp(max=self.num_bins - 2)
        upper_weight = (position - lower).unsqueeze(-1)
        target = torch.zeros(*value.shape, self.num_bins, device=value.device)
        target.scatter_(-1, lower.unsqueeze(-1), 1.0 - upper_weight)
        target.scatter_(-1, lower.unsqueeze(-1) + 1, upper_weight)
        return target

    def decode(self, logits: torch.Tensor) -> torch.Tensor:
        return (logits.float().softmax(-1) * self.bins).sum(-1)

    def loss(self, logits: torch.Tensor, value: torch.Tensor) -> torch.Tensor:
        return -(self.encode(value) * F.log_softmax(logits.float(), dim=-1)).sum(-1)


def mlp(in_dim: int, hidden_dim: int, out_dim: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(in_dim, hidden_dim),
        nn.LayerNorm(hidden_dim),
        nn.Mish(),
        nn.Linear(hidden_dim, hidden_dim),
        nn.LayerNorm(hidden_dim),
        nn.Mish(),
        nn.Linear(hidden_dim, out_dim),
    )


class MLPEnsemble(nn.Module):
    """``members`` independent two-layer MLPs evaluated in one batched operation."""

    def __init__(self, members: int, in_dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.weights = nn.ParameterList()
        self.biases = nn.ParameterList()
        for size_in, size_out in ((in_dim, hidden_dim), (hidden_dim, hidden_dim), (hidden_dim, 1)):
            weight = torch.empty(members, size_in, size_out)
            for member in weight:
                nn.init.orthogonal_(member, gain=1.0 if size_out > 1 else 0.1)
            self.weights.append(nn.Parameter(weight))
            self.biases.append(nn.Parameter(torch.zeros(members, 1, size_out)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """``[B, in]`` -> ``[B, members]``."""
        x = x.expand(self.weights[0].shape[0], *x.shape)
        for index, (weight, bias) in enumerate(zip(self.weights, self.biases)):
            x = torch.baddbmm(bias, x, weight)
            if index < len(self.weights) - 1:
                x = F.mish(F.layer_norm(x, x.shape[-1:]))
        return x.squeeze(-1).transpose(0, 1)


def spatial_shape(config: ModelConfig) -> tuple[int, int, int]:
    """``[channels, cells along the road, cells across it]`` of the spatial latent."""
    _, width, height = config.obs_shape
    along, across = config.spatial_cell
    return config.spatial_channels, -(-width // along), -(-height // across)


class SpatialDynamics(nn.Module):
    """Predict the next road map with convolutions, steered by action and global context.

    Each block is modulated by a vector computed from the whole map and the action: how far
    everything shifts depends on the ego speed, which is only written at the ego's cell.
    """

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.shape = spatial_shape(config)
        channels, width, height = self.shape
        hidden = config.spatial_hidden
        self.context = nn.Sequential(
            nn.Linear(channels * width * height + config.n_actions, 256),
            nn.LayerNorm(256),
            nn.Mish(),
        )
        self.position = nn.Parameter(torch.zeros(1, hidden, width, height))
        self.stem = nn.Conv2d(channels, hidden, 3, padding=1)
        self.norms = nn.ModuleList(
            nn.GroupNorm(8, hidden, affine=False) for _ in range(config.spatial_blocks)
        )
        self.modulation = nn.ModuleList(
            nn.Linear(256, 2 * hidden) for _ in range(config.spatial_blocks)
        )
        self.convs = nn.ModuleList(
            nn.Sequential(
                nn.Conv2d(hidden, hidden, (7, 3), padding=(3, 1)),
                nn.Mish(),
                nn.Conv2d(hidden, hidden, 3, padding=1),
            )
            for _ in range(config.spatial_blocks)
        )
        self.out = nn.Conv2d(hidden, channels, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """``[B, latent + actions]`` -> logits of the next latent ``[B, latent]``."""
        channels, width, height = self.shape
        z = x[:, : channels * width * height].view(-1, channels, width, height)
        context = self.context(x)
        h = self.stem(z) + self.position
        for norm, modulation, conv in zip(self.norms, self.modulation, self.convs):
            scale, shift = modulation(context)[..., None, None].chunk(2, dim=1)
            h = h + conv(F.mish(norm(h) * (1.0 + scale) + shift))
        return self.out(F.mish(h)).flatten(1)


class WorldModel(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        self.n_actions = config.n_actions
        channels, width, height = config.obs_shape
        self.spatial = config.latent_type == "spatial"
        if self.spatial:
            shape = spatial_shape(config)
            latent = shape[0] * shape[1] * shape[2]
            self.groups = latent // 8
            if len(config.encoder_channels) != 3:
                raise ValueError("A spatial latent needs exactly three encoder_channels.")
            coarse = tuple(config.spatial_cell) == (8, 4)
            self._spatial_strides = (2, 2, (2, 1)) if coarse else (2, (2, 1), 1)
        else:
            latent, self.groups = config.latent_dim, config.simnorm_groups
        self.latent_dim, hidden = latent, config.hidden_dim

        layers: list[nn.Module] = []
        in_channels = channels * config.frame_stack
        for index, out_channels in enumerate(config.encoder_channels):
            kernel = 5 if index == 0 else 3
            stride = self._spatial_strides[index] if self.spatial else 2
            layers += [
                nn.Conv2d(in_channels, out_channels, kernel, stride=stride, padding=kernel // 2),
                nn.GroupNorm(8, out_channels),
                nn.Mish(),
            ]
            in_channels = out_channels
        self.conv = nn.Sequential(*layers)
        if self.spatial:
            self.project = nn.Conv2d(in_channels, config.spatial_channels, 1)
            self.dynamics = SpatialDynamics(config)
            self.extra_dynamics = nn.ModuleList(
                SpatialDynamics(config) for _ in range(config.dynamics_members - 1)
            )
        else:
            with torch.no_grad():
                flat = self.conv(
                    torch.zeros(1, channels * config.frame_stack, width, height)
                ).numel()
            # Flatten, not pool: where a car is matters more than whether it exists.
            self.project = nn.Sequential(
                nn.Linear(flat, hidden),
                nn.LayerNorm(hidden),
                nn.Mish(),
                nn.Linear(hidden, latent),
            )
            self.dynamics = mlp(latent + self.n_actions, hidden, latent)
            nn.init.zeros_(self.dynamics[-1].weight)
            nn.init.zeros_(self.dynamics[-1].bias)
        # The heads need a summary of the map, not every cell separately.
        self.summary = nn.Identity()
        if self.spatial:
            self.summary = nn.Sequential(
                nn.Linear(latent, hidden), nn.LayerNorm(hidden), nn.Mish()
            )
        features = hidden if self.spatial else latent
        outcome = features * (2 if self.spatial and config.heads_see_next else 1)
        self.reward_head = mlp(outcome + self.n_actions, hidden, config.num_bins)
        self.termination_heads = MLPEnsemble(
            config.termination_members, outcome + self.n_actions, hidden // 2
        )
        self.q_heads = nn.ModuleList(
            mlp(features, hidden, self.n_actions * config.num_bins) for _ in range(2)
        )
        self.reward_bins = TwoHot(*config.reward_range, config.num_bins)
        self.value_bins = TwoHot(*config.value_range, config.num_bins)

        for head in (self.reward_head, *self.q_heads):
            nn.init.zeros_(head[-1].weight)
            nn.init.zeros_(head[-1].bias)

    def _simnorm(self, logits: torch.Tensor) -> torch.Tensor:
        """Groups of numbers that each sum to 1. For a map, the groups stay inside a cell."""
        if self.spatial:
            maps = logits.float().view(-1, *spatial_shape(self.config))
            return maps.unflatten(1, (-1, 8)).softmax(2).flatten(1)
        return logits.float().unflatten(-1, (self.groups, -1)).softmax(-1).flatten(-2)

    def encode(self, frames: torch.Tensor) -> torch.Tensor:
        """uint8 frames ``[B, stack, C, W, H]`` -> latent ``[B, D]``."""
        x = frames.flatten(1, 2).float() / 255.0
        features = self.conv(x)
        return self._simnorm(self.project(features if self.spatial else features.flatten(1)))

    def _with_action(self, z: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        return torch.cat((z, F.one_hot(action, self.n_actions).to(z.dtype)), dim=-1)

    def step(
        self, z: torch.Tensor, action: torch.Tensor, member: int = 0
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return next latent, reward logits and termination logits ``[B, heads]``.

        ``member`` picks which dynamics network imagines the next map.
        """
        x = self._with_action(z, action)
        logits = (self.extra_dynamics[member - 1] if member else self.dynamics)(x)
        if not self.spatial:
            # Residual in log space: a zero MLP output leaves the latent unchanged. On a map
            # that is the wrong bias: traffic moves, and a confident "car here" (log 1 vs
            # log 1e-6) could only be undone by a huge output.
            logits = torch.log(z + 1e-6) + logits
        next_z = self._simnorm(logits)
        if self.spatial:
            features = self.summary(z)
            if self.config.heads_see_next:
                features = torch.cat((features, self.summary(next_z)), dim=-1)
            x = self._with_action(features, action)
        return next_z, self.reward_head(x), self.termination_heads(x).float()

    def q_logits(self, z: torch.Tensor) -> torch.Tensor:
        """``[2, B, A, bins]``."""
        z = self.summary(z)
        return torch.stack(
            [head(z).unflatten(-1, (self.n_actions, -1)) for head in self.q_heads]
        )

    def q_values(self, z: torch.Tensor) -> torch.Tensor:
        """Pessimistic (minimum of both heads) action values ``[B, A]``."""
        return self.value_bins.decode(self.q_logits(z)).amin(0)

    def value(self, z: torch.Tensor) -> torch.Tensor:
        return self.q_values(z).amax(-1)
