"""Contract for joint, action-conditional trajectory generators."""

from typing import NamedTuple

import torch
from torch import Tensor, nn
from torch.nn import functional as F


class Condition(NamedTuple):
    """Centred metres, attacking left. Slots 0:11 attack, 11:22 defend, 22 is the ball."""

    history: Tensor  # [batch, 108, 23, 2], 10 Hz
    detected: Tensor  # [batch, 108, 23]
    actor: Tensor
    receiver: Tensor  # Legacy slot or event-model [B,23] pass mass by slot
    action: Tensor  # Legacy carry/pass scalar or [B,4] carry, pass, shot, kick seconds

    def repeat(self, copies):
        return Condition(*(x.repeat_interleave(copies, 0) for x in self))


class Generator(nn.Module):
    """Use explicit noise to couple action requests. Only fitting sees the future.

    Optional react(condition, noise, defender, offsets) returns joint displacement
    changes [B,T,23,2] from a matched reference. Offsets [B,T+1,2] start at zero.
    The planner enforces the exact run and preserves the prefix before the edit.
    Forecast-only models support fixed-scene search without a reaction estimate.
    """

    noise_shape = (0,)
    react = None
    needs_prior = False
    epochs, patience, seed = 32, 8, 71127
    lr, min_lr = 0.0014, 0.00008

    def noise(self, count, rng):
        return torch.randn((count, *self.noise_shape), generator=rng, device=rng.device)

    def calibrate(self, batches):
        """Optional training-only statistics, fitted before optimization."""

    def loss(self, inputs, future, detected, rng=None):
        raise NotImplementedError

    def generate(self, inputs, noise):
        """Return the next 64 frames [batch,64,23,2], excluding the last input."""
        raise NotImplementedError


def speed_limit(v, max_speed):
    return v * (max_speed / v.norm(dim=-1, keepdim=True).clamp_min(max_speed))


def velocity(x):
    v = 0.6 * (x[:, -1] - x[:, -4]) / 0.3 + 0.4 * (x[:, -1] - x[:, -7]) / 0.6
    return torch.cat([speed_limit(v[:, :22], 9.0), speed_limit(v[:, 22:], 35.0)], 1)


def expand_knots(knots):
    """Interpolate 400 ms offsets from a zero initial displacement."""
    batch, steps = knots.shape[:2]
    channels = knots.flatten(2).transpose(1, 2)
    up = F.interpolate(
        F.pad(channels, (1, 0)), size=4 * steps + 1, mode="linear", align_corners=True
    )
    return up[:, :, 1:].transpose(1, 2).reshape(batch, -1, 23, 2)
