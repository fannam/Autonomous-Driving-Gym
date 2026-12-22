from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..core.settings import ModelConfig
from .world_model import spatial_shape


class GridDecoder(nn.Module):
    """Latent -> occupancy grid, for looking at what the model imagines.

    Its weights only ever learn from *encoded* latents. Learning from predicted latents
    would teach it to hide the dynamics model's mistakes.
    """

    def __init__(self, config: ModelConfig, base_channels: int = 64) -> None:
        super().__init__()
        channels, self.width, self.height = config.obs_shape
        self.base_channels = base_channels
        self.map_shape = spatial_shape(config) if config.latent_type == "spatial" else None
        if self.map_shape is not None:
            # The latent is already a map: refine it, then paint each cell in one go.
            along, across = config.spatial_cell
            self.net = nn.Sequential(
                nn.Conv2d(self.map_shape[0], base_channels, 3, padding=1),
                nn.GroupNorm(8, base_channels),
                nn.Mish(),
                nn.Conv2d(base_channels, base_channels, 3, padding=1),
                nn.GroupNorm(8, base_channels),
                nn.Mish(),
                nn.ConvTranspose2d(
                    base_channels,
                    channels,
                    (2 * along, 2 * across),
                    stride=(along, across),
                    padding=(along // 2, across // 2),
                ),
            )
            return
        self.small = ((self.width + 7) // 8, (self.height + 7) // 8)
        self.fc = nn.Linear(config.latent_dim, base_channels * self.small[0] * self.small[1])
        layers: list[nn.Module] = []
        current = base_channels
        for out_channels in (64, 32, 32):
            layers += [
                nn.Upsample(scale_factor=2, mode="nearest"),
                nn.Conv2d(current, out_channels, 3, padding=1),
                nn.GroupNorm(8, out_channels),
                nn.Mish(),
            ]
            current = out_channels
        layers.append(nn.Conv2d(current, channels, 3, padding=1))
        self.net = nn.Sequential(*layers)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """Return logits ``[B, C, W, H]``."""
        if self.map_shape is not None:
            x = z.view(-1, *self.map_shape)
        else:
            x = self.fc(z).view(-1, self.base_channels, *self.small)
        return self.net(x)[..., : self.width, : self.height]

    def loss(self, z: torch.Tensor, frame: torch.Tensor, grad_weight: float = 0.0) -> torch.Tensor:
        """Reconstruct uint8 ``frame``; ``grad_weight`` scales what flows back into ``z``."""
        z_in = z.detach()
        if grad_weight > 0.0:
            z_in = z_in + grad_weight * (z - z.detach())
        return F.binary_cross_entropy_with_logits(self(z_in).float(), frame.float() / 255.0)

    def imagined_loss(
        self, z: torch.Tensor, frame: torch.Tensor, train_decoder: bool = False
    ) -> torch.Tensor:
        """Per-sample reconstruction error that trains whatever made ``z``."""
        if train_decoder:
            logits = self(z)
        else:
            frozen = {name: value.detach() for name, value in self.named_parameters()}
            logits = torch.func.functional_call(self, frozen, (z,))
        return F.binary_cross_entropy_with_logits(
            logits.float(), frame.float() / 255.0, reduction="none"
        ).mean((1, 2, 3))
