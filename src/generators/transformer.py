"""Action-conditioned joint Transformer. All model inputs stop at the decision frame."""

import torch
import torch.nn.functional as F
from torch import nn

from .base import Generator, speed_limit, velocity
from .attack import Attack


class TrajectoryTransformer(Generator):
    event_model = False

    def __init__(self, width=96):
        super().__init__()
        self.hist = nn.Sequential(nn.Linear(108 * 3, 64), nn.GELU(), nn.Linear(64, 32))
        self.state = nn.Sequential(nn.Linear(24, 96), nn.GELU(), nn.Linear(96, 64))
        self.proj = nn.Linear(96, width)
        self.action = nn.Parameter(torch.randn(3 if self.event_model else 2, width) * 0.055)
        if self.event_model:
            self.timing = nn.Linear(1, width, bias=False)
        layer = nn.TransformerEncoderLayer(
            width, 4, 192, 0.08, "gelu", batch_first=True, norm_first=True
        )
        self.blocks = nn.TransformerEncoder(
            layer, 3, norm=nn.LayerNorm(width), enable_nested_tensor=False
        )
        self.motion = nn.Sequential(nn.Linear(width, 96), nn.GELU(), nn.Linear(96, 32))
        self.ball = nn.Sequential(nn.Linear(width * 3, 128), nn.GELU(), nn.Linear(128, 34))
        side = torch.tensor([[1.0, 0.0, 0.0]] * 11 + [[0.0, 1.0, 0.0]] * 11 + [[0.0, 0.0, 1.0]])
        self.register_buffer("side", side)
        self.register_buffer("times", torch.arange(1, 65).float().view(1, 64, 1) / 10)
        # Geometric smoothing kernel integrates a bounded velocity decoder.
        idx = torch.arange(64)
        self.register_buffer(
            "kernel", 0.26 * torch.tril(0.74 ** (idx[:, None] - idx[None, :]).float())
        )
        self.register_buffer("scale", torch.tensor([52.5, 34.0]))

    def forward(self, x, detect, actor, target, lam):
        # x has shape B x 108 x 23 x 2, attacking left; input origin is field centre.
        B = len(x)
        assert x.shape[1:] == (108, 23, 2)
        row = torch.arange(B, device=x.device)
        event = Attack(target, lam) if self.event_model else None
        L = event.kick if event else lam.view(B, 1, 1)
        X = x[:, -1]
        V = velocity(x)
        A = F.one_hot(actor, 23).float().unsqueeze(-1)
        ia = X[row, actor].unsqueeze(1)
        if event:
            R = target[..., None]
            ir = event.destination(X[:, None])
        else:
            R = F.one_hot(target.clamp_min(0), 23).float().unsqueeze(-1) * L
            ir = X[row, target.clamp_min(0)].unsqueeze(1)
        delta = (x - X[:, None]).transpose(1, 2)
        hh = self.hist(
            torch.cat(
                [(delta / 15).clamp(-3, 3), detect.transpose(1, 2).unsqueeze(-1).float()], -1
            ).flatten(2)
        )
        dx = X - X[:, 22:]
        dr = X - ir
        state = torch.cat(
            [
                X / self.scale,
                V / 5,
                (dx / 20).clamp(-3, 3),
                ((X - ia) / 8).clamp(-2, 2),
                ((dr / 10).clamp(-2, 2)) * L,
                (ir - ia).expand_as(X) * L / 20,
                dx.norm(dim=-1, keepdim=True).neg().div(7).exp(),
                dr.norm(dim=-1, keepdim=True).neg().div(7).exp() * L,
                self.side.expand(B, -1, -1),
                A,
                R,
                L.expand(-1, 23, 1),
                detect[:, -1, :, None].float(),
                (V - V[:, 22:]).clamp(-10, 10) / 6,
                ((x[:, -1] - x[:, -11]).norm(dim=-1, keepdim=True) / 8),
            ],
            -1,
        )
        tok = self.proj(torch.cat([hh, self.state(state)], -1))
        if event:
            tok = tok + event.modes @ self.action + self.timing(event.timing)
        else:
            tok = tok + self.action[0] * (1 - L) + self.action[1] * L
        enc = self.blocks(tok)
        # Player output: 16 velocity corrections per entity, expanded to 10 Hz.
        t = self.times
        knots = self.motion(enc[:, :22]).reshape(B, 22, 16, 2).transpose(1, 2)
        target_v = V[:, None, :22] * torch.exp(
            -t.unsqueeze(-1) / 2.5
        ) + 3.2 * knots.repeat_interleave(4, 1)
        speed = speed_limit(target_v, 9.0)
        vp = (self.kernel @ speed.flatten(2)).reshape(B, 64, 22, 2) + V[:, None, :22] * (
            0.74 ** (t * 10)
        ).unsqueeze(-1)
        players = X[:, None, :22] + 0.1 * vp.cumsum(dim=1)
        # A moving-origin ball decoder. Learn residual motion, flight speed and range.
        va = enc[row, actor]
        if event:
            receive = (enc * R).sum(1) + va * (1 - event.modes[:, 0, 1:2])
            future_target = event.destination(players)
            release = event.release
        else:
            vr = enc[row, target.clamp_min(0)]
            receive = va + (vr - va) * lam[:, None]
            future_target = players[row, :, target.clamp_min(0)]
            release = 1.0
        out = self.ball(torch.cat([enc[:, 22], va, receive], -1))
        carry = players[row, :, actor]
        origin = carry + (X[:, 22:] - ia) * torch.exp(-t / 0.65)
        delta_target = future_target - origin
        span = delta_target.norm(dim=-1, keepdim=True).clamp_min(1.0)
        speed = 7 + 18 * torch.sigmoid(out[:, 32:33, None])
        range_factor = 0.45 + 0.85 * torch.sigmoid(out[:, 33:34, None])
        flight = 1 - torch.exp(-(((t - release).clamp_min(0) * speed / span) ** 1.4))
        residual = 4.5 * torch.tanh(out[:, :32].reshape(B, 16, 2)).repeat_interleave(4, 1)
        ball = origin + L * range_factor * flight * delta_target + 0.1 * residual.cumsum(dim=1)
        return torch.cat((players, ball.unsqueeze(2)), 2)

    def generate(self, inputs, noise):
        return self(*inputs)

    def loss(self, inputs, future, detected, rng=None):
        pred = self(*inputs)
        err = (pred - future).norm(dim=-1)
        cost = torch.sqrt(err**2 + 0.15**2) - 0.15
        wt = 1 / (torch.arange(1, 65, device=pred.device) * 0.1 + 0.5)
        v = cost * (0.25 + 0.75 * detected.float()) * wt[None, :, None]
        if self.event_model:
            weight = 1 + 3 * inputs.action[:, 2]
            item = v[:, :, :22].mean((1, 2)) + 0.24 * v[:, :, 22].mean(1)
            return (item * weight).mean()
        return v[:, :, :22].mean() + 0.24 * v[:, :, 22].mean()


class EventTransformer(TrajectoryTransformer):
    """Prior trained on carries, targeted passes and shot attempts at three delays."""

    event_model = True
    seed = 71128
