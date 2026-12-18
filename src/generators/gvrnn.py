"""Action-conditioned graph variational recurrent baseline.

Inspired by Yeh et al., Diverse Generation for Multi-Agent Sports Games
(CVPR 2019). This implementation uses distance-weighted messages and 400 ms
velocity updates for all 23 entities, with no external training data.
"""

import torch
from torch import nn
from torch.nn import functional as F

from .base import Generator, expand_knots, speed_limit, velocity


class GraphVRNN(Generator):
    noise_shape = (16, 23, 8)  # six latent and two observation innovations

    def __init__(self, width=64):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(108 * 3 + 14, width), nn.GELU(), nn.Linear(width, width)
        )
        self.message = nn.Linear(width, width)
        self.state = nn.Sequential(nn.Linear(2 * width + 9, width), nn.GELU())
        self.prior = nn.Linear(width, 12)
        self.posterior = nn.Linear(width + 2, 12)
        self.decoder = nn.Sequential(nn.Linear(width + 6, width), nn.GELU(), nn.Linear(width, 4))
        self.gru = nn.GRUCell(width + 8, width)
        self.register_buffer("teams", F.one_hot(torch.arange(23) // 11, 3).float())
        self.register_buffer("scale", torch.tensor([2.0] * 22 + [7.0]).view(1, 23, 1))
        self.register_buffer("diagonal", torch.eye(23, dtype=torch.bool))

    @staticmethod
    def gaussian(params):
        mean, raw = params.chunk(2, -1)
        return mean, F.softplus(raw) + 0.03

    def initial(self, inputs):
        x, detected, actor, receiver, action = inputs
        start = x[:, -1]
        v = velocity(x)
        weight = action[:, None, None]
        target = receiver.clamp_min(0)
        dest = start[torch.arange(len(x), device=x.device), target, None, :]
        track = torch.cat([(x - start[:, None]) / 15, detected[..., None].float()], -1)
        features = torch.cat(
            [
                track.transpose(1, 2).flatten(2),
                self.teams.expand(len(x), -1, -1),
                start / 50,
                v / 6,
                F.one_hot(actor, 23)[..., None].float(),
                F.one_hot(target, 23)[..., None] * weight,
                weight.expand(-1, 23, 1),
                (start - start[:, 22:]) / 20,
                (start - dest) * weight / 20,
            ],
            -1,
        )
        return start, v, self.encoder(features)

    def rollout(self, inputs, noise, future=None, detected=None, control=None):
        x, v, h = self.initial(inputs)
        batch = len(x)
        path = []
        cost = 0
        steps = noise.shape[1]
        for k in range(steps):
            # A complete directed graph without self edges. The GRU retains self state.
            adjacency = (-torch.cdist(x, x) / 8).masked_fill(self.diagonal, -torch.inf).softmax(-1)
            neighbors = adjacency @ self.message(h)
            ball = x[:, 22:] - x
            dest = (
                x[torch.arange(batch, device=x.device), inputs.receiver.clamp_min(0), None, :] - x
            )
            state = self.state(
                torch.cat(
                    [
                        h,
                        neighbors,
                        v / 6,
                        ball / 12,
                        dest * inputs.action[:, None, None] / 12,
                        v[:, 22:].expand_as(x) / 10,
                        x.new_full((batch, 23, 1), (k + 1) / 16),
                    ],
                    -1,
                )
            )
            mu, std = self.gaussian(self.prior(state))
            drift = 0.85 * v
            if future is not None:
                next_x = future[:, 4 * k + 3]
                target = ((next_x - x) / 0.4 - drift) / self.scale
                q, s = self.gaussian(self.posterior(torch.cat([state, target], -1)))
                kl = (
                    torch.log(std / s) + (s.square() + (q - mu).square()) / (2 * std.square()) - 0.5
                ).sum(-1)
                mu, std = q, s
            latent = mu + std * noise[:, k, :, :6]
            loc, spread = self.gaussian(self.decoder(torch.cat([state, latent], -1)))
            if future is not None:
                nll = (0.5 * ((target - loc) / spread).square() + spread.log()).sum(-1)
                err = (nll + 0.1 * kl) * (0.3 + 0.7 * detected[:, 4 * k + 3].float())
                cost = cost + err[:, :22].mean() + 0.13 * err[:, 22].mean()
            else:
                sampled = drift + self.scale * (loc + spread * noise[:, k, :, 6:])
                bounded = torch.cat(
                    [speed_limit(sampled[:, :22], 9.0), speed_limit(sampled[:, 22:], 35.0)], 1
                )
                next_x = x + 0.4 * bounded
                if control is not None:
                    slot, offsets = control
                    next_x[1:, slot] = next_x[:1, slot] + offsets[:, k]
                path.append(next_x)
            v = (next_x - x) / 0.4
            x = next_x
            obs = torch.cat([state, latent, (v - drift) / self.scale], -1)
            h = self.gru(obs.flatten(0, 1), h.flatten(0, 1)).reshape_as(h)
        if future is not None:
            return cost / steps
        start = inputs.history[:, -1:]
        return start + expand_knots(torch.stack(path, 1) - start)

    def loss(self, inputs, future, detected, rng=None):
        eps = torch.randn((len(future), *self.noise_shape), device=future.device, generator=rng)
        return self.rollout(inputs, eps, future, detected)

    def generate(self, inputs, noise):
        return self.rollout(inputs, noise)

    def react(self, inputs, noise, defender, offsets):
        shifts = offsets[:, 4::4]
        count = len(offsets) + 1
        eps = noise[:, : shifts.size(1)].expand(count, -1, -1, -1)
        paths = self.rollout(inputs.repeat(count), eps, control=(defender, shifts))
        return paths[1:] - paths[:1]
