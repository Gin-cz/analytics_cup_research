"""Paired conditional flow on 23 joint trajectories. No measured future in generate()."""

import torch
import torch.nn.functional as F
from torch import nn

from .base import Generator, speed_limit, velocity
from .attack import Attack
from .transformer import EventTransformer, TrajectoryTransformer

STEPS = 12
K = 16


def interval_v(pos, start):
    # 400 ms velocities, anchored at the decision frame
    q = pos[:, 3::4]
    return (q - torch.cat([start[:, None], q[:, :-1]], 1)) / 0.4


class LambdaFlow(Generator):
    """Rectified flow of velocity residuals around a frozen Transformer."""

    noise_shape = (K, 23, 2)
    needs_prior = True
    prior_class = TrajectoryTransformer
    prior_name = "transformer"
    event_model = False
    epochs, patience, seed = 46, 10, 72238
    lr, min_lr = 0.001, 0.00006

    def __init__(self, width=128):
        super().__init__()
        self.prior = self.prior_class().requires_grad_(False)
        self.embed = nn.Sequential(
            nn.Linear(32 + 32 + 32 + 32 + 32 + 16 + 12, width), nn.GELU(), nn.Linear(width, width)
        )
        self.tau = nn.Sequential(nn.Linear(5, width), nn.SiLU(), nn.Linear(width, width))
        modes = 3 if self.event_model else 2
        self.action = nn.Parameter(torch.randn(modes, width) * 0.1)
        if self.event_model:
            self.timing = nn.Linear(1, width, bias=False)
        self.layers = nn.ModuleList(
            [
                nn.TransformerEncoderLayer(
                    width, 4, 256, 0.05, "gelu", batch_first=True, norm_first=True
                )
                for _ in range(3)
            ]
        )
        # Separate learned scale/offset and velocity fields per event type.
        self.mod = nn.Parameter(torch.randn(3, modes, 2, width) * 0.05)
        self.head = nn.Sequential(
            nn.LayerNorm(width), nn.Linear(width, width), nn.GELU(), nn.Linear(width, 32 * modes)
        )
        self.register_buffer("sigma", torch.ones(1, K, 23, 1))
        self.register_buffer("clock", torch.arange(1, 65).view(1, 64, 1, 1) * 0.1)
        self.register_buffer("smooth", self.prior.kernel.clone())

    @torch.no_grad()
    def context(self, x, mask, actor, receiver, lam):
        # Proposal uses the observed history and the requested condition alone.
        self.prior.eval()
        B = len(x)
        rows = torch.arange(B, device=x.device)
        event = Attack(receiver, lam) if self.event_model else None
        L = event.kick if event else lam[:, None, None]
        start = x[:, -1]
        proposal = self.prior(x, mask, actor, receiver, lam)
        v = interval_v(proposal, start)
        A = F.one_hot(actor, 23).float()[..., None]
        a = start[rows, actor, None, :]
        if event:
            r, R = event, receiver[..., None]
            target = event.destination(start[:, None])
        else:
            r = receiver.clamp_min(0)
            R = F.one_hot(r, 23).float()[..., None] * L
            target = start[rows, r, None, :]
        desc = torch.cat(
            [
                start / self.prior.scale,
                velocity(x) / 6,
                self.prior.side.expand(B, -1, -1),
                A,
                R,
                ((target - a) * L / 20).expand(-1, 23, -1),
                L.expand(-1, 23, -1),
            ],
            -1,
        )
        return proposal, start, v, desc, rows, actor, r, L

    def residual(self, y, c):
        return (interval_v(y, c[1]) - c[2]) / self.sigma

    def field(self, z, t, c):
        p, x, pv, desc, rows, a, r, L = c
        # Rebuild the current candidate future and read its ball/carrier/target
        # trajectories at all 16 knots. Every player's token sees that same play.
        cand = p[:, 3::4] + 0.4 * torch.cumsum(z * self.sigma, dim=1)
        ball = cand[:, :, 22:23]
        av = cand[rows, :, a][:, :, None]
        rv = (r.destination(cand) if self.event_model else cand[rows, :, r])[:, :, None]
        to_ball = ball - cand
        rel = torch.cat(
            [
                z,
                pv / 5,
                (to_ball / 10).clamp(-3, 3),
                ((av - cand) / 10).clamp(-3, 3),
                ((rv - cand) / 10).clamp(-3, 3) * L.unsqueeze(1),
                torch.exp(-to_ball.norm(dim=-1, keepdim=True) / 7),
            ],
            -1,
        )
        u = self.embed(torch.cat([rel.transpose(1, 2).flatten(2), desc], -1))
        time = self.tau(torch.cat([t, t * t, (t * 3.14159).sin(), (t * 3.14159).cos(), 1 - t], 1))
        if self.event_model:
            g = r.modes
            u = u + time[:, None] + g @ self.action + self.timing(r.timing)
            for layer, mod in zip(self.layers, self.mod):
                scale, bias = (g @ mod.flatten(1)).chunk(2, -1)
                u = layer((1 + scale) * u + bias)
            fields = self.head(u).reshape(len(u), 23, 3, K, 2)
            return (g[..., None, None] * fields).sum(2).transpose(1, 2)
        g = L
        u = u + time[:, None] + self.action[0] * (1 - g) + self.action[1] * g
        for layer, mod in zip(self.layers, self.mod):
            scale = (1 - g) * mod[0, 0] + g * mod[1, 0]
            bias = (1 - g) * mod[0, 1] + g * mod[1, 1]
            u = layer((1 + scale) * u + bias)
        vc, vp = self.head(u).chunk(2, -1)
        # The vector field is conditioned before each integration step.
        vel = (1 - g) * vc + g * vp
        return vel.reshape(-1, 23, K, 2).transpose(1, 2)

    def decode(self, z, c):
        p, x = c[:2]
        # Filter corrections in velocity space, preserve observed origins.
        res = (z * self.sigma).repeat_interleave(4, 1)
        add = (self.smooth @ res.flatten(2)).reshape_as(p)
        base = (p - torch.cat([x[:, None], p[:, :-1]], 1)) * 10
        v = base + add
        v = torch.cat([speed_limit(v[:, :, :22], 9.0), speed_limit(v[:, :, 22:], 35.0)], 2)
        return x[:, None] + v.cumsum(1) * 0.1

    @torch.no_grad()
    def calibrate(self, batches):
        # Per-interval RMS, estimated separately for players and ball.
        self.sigma.fill_(1.0)
        raw = torch.cat(
            [self.residual(y, self.context(*inputs)) for inputs, y, _ in batches]
        ).clamp(-12, 12)
        for ix in [slice(0, 22), slice(22, 23)]:
            self.sigma[:, :, ix, :] = (
                raw[:, :, ix].square().mean((0, 2, 3), keepdim=True).sqrt().clamp_min(0.25)
            )

    def loss(self, inputs, future, detected, rng=None):
        c = self.context(*inputs)
        end = self.residual(future, c).clamp(-6, 6)
        start = torch.randn(end.shape, device=end.device, generator=rng)
        t = torch.rand(len(end), 1, device=end.device, generator=rng)
        tau = t[:, :, None, None]
        v = self.field((1 - tau) * start + tau * end, t, c)
        weight = 0.3 + 0.7 * detected[:, 3::4].float()
        proximity = torch.exp(-(c[1] - c[1][:, 22:]).norm(dim=-1) / 9)
        e = (v - (end - start)).square().mean(-1) * weight * (1 + proximity[:, None])
        if self.event_model:
            item = e[:, :, :22].mean((1, 2)) + 0.13 * e[:, :, 22].mean(1)
            return (item * (1 + 3 * inputs.action[:, 2])).mean()
        return e[:, :, :22].mean() + 0.13 * e[:, :, 22].mean()

    def _solve(self, inputs, z, defender=None, delta=None):
        c = self.context(*inputs)
        for i in range(STEPS):
            tau = z.new_full((len(z), 1), i / STEPS)
            z = z + self.field(z, tau, c) / STEPS
            if delta is not None:
                # Row zero is a simultaneous unperturbed reference.
                knots = delta.shape[1]
                z[1:, :knots, defender] = z[:1, :knots, defender] + ((i + 1) / STEPS) * delta
        return self.decode(z, c)

    def generate(self, inputs, noise):
        return self._solve(inputs, noise)

    def react(self, inputs, noise, defender, offsets):
        change = offsets[:, ::4].diff(dim=1) / 0.4
        delta = change / self.sigma[:, : change.size(1), defender]
        count = len(offsets) + 1
        paths = self._solve(inputs.repeat(count), noise.expand(count, -1, -1, -1), defender, delta)
        return (paths[1:] - paths[:1])[:, : offsets.size(1) - 1]


class EventFlow(LambdaFlow):
    """Flow with action-specific fields, a kick clock and continuous outlet cues."""

    prior_class = EventTransformer
    prior_name = "event_transformer"
    event_model = True
    seed = 72239
