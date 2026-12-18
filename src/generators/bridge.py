"""Gaussian baseline with a random endpoint and a multivariate Brownian bridge."""

import torch

from .base import Generator, expand_knots
from .transformer import TrajectoryTransformer


class GaussianBridge(Generator):
    """Fit both covariance factors once, using only training residuals.

    At fractions t,s of the horizon the covariance is
    ts C_endpoint + (min(t,s) - ts) C_bridge. Team slots are shared across
    scenarios. This simple baseline assumes the same covariance across actions.
    """

    needs_prior = True
    epochs = 0
    noise_shape = (16, 23, 2)

    def __init__(self):
        super().__init__()
        self.prior = TrajectoryTransformer().requires_grad_(False)
        self.register_buffer("endpoint", torch.eye(46))
        self.register_buffer("bridge", torch.eye(46))
        self.register_buffer("t", torch.arange(1, 17).float() / 16)

    @torch.no_grad()
    def calibrate(self, batches):
        self.prior.eval()
        residual = torch.cat(
            [(future - self.prior(*inputs))[:, 3::4].flatten(2) for inputs, future, _ in batches]
        )
        last = residual[:, -1:]
        deviations = residual - self.t[:, None] * last

        def factor(values, scale):
            a = values.reshape(-1, 46).double()
            cov = (a.T @ a) / (len(residual) * scale)
            return torch.linalg.cholesky(cov + 1e-5 * torch.eye(46, device=a.device))

        self.endpoint.copy_(factor(last, 1))
        self.bridge.copy_(factor(deviations, (self.t * (1 - self.t)).sum()))

    def generate(self, inputs, noise):
        # The Wiener endpoint and the tied-down process are independent.
        walk = noise.flatten(2).cumsum(1) / 4
        end = self.t[:, None] * walk[:, -1:]
        delta = end @ self.endpoint.T + (walk - end) @ self.bridge.T
        return self.prior(*inputs) + expand_knots(delta)

    def react(self, inputs, noise, defender, offsets):
        # Conditional Gaussian shift C[:,D] C[D,D]^{-1} delta_D.
        delta = offsets[:, 4::4].flatten(1)
        t = self.t[: delta.size(1) // 2]
        outer = t[:, None] * t
        tied = torch.minimum(t[:, None], t) - outer
        cov = torch.kron(outer, self.endpoint @ self.endpoint.T) + torch.kron(
            tied, self.bridge @ self.bridge.T
        )
        idx = (
            46 * torch.arange(len(t), device=t.device)[:, None]
            + 2 * defender
            + torch.arange(2, device=t.device)
        )
        cross = cov[:, idx.flatten()]
        adjustment = torch.linalg.solve(cross[idx.flatten()], delta.T).T @ cross.T
        return expand_knots(adjustment.reshape(len(delta), len(t), 46))
