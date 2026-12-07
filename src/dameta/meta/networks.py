"""
Meta-learner networks for L63 (milestone 4).

StretchNet = S_theta of Meta-B, the L63 port of bice `meta_learner/network_s.py::UNetMetaGrad2D` (delta inner-loss
mode). bice uses a 2-D UNet over ocean fields; L63 has no spatial dimensions (d = 3 strong, 3 + 3 (n_obs - 1) weak),
so S is an MLP on the concatenation [x_std, g_std, emb(k)] -> s in R^d. Kept from bice:
    - iteration embedding emb(k) = Linear(1, e) -> SiLU -> Linear(e, e)
    - output bound  s = output_scale * tanh(out / output_scale)   (|s| < output_scale)
Changes vs bice (feature flags, see memory/branches/m4-meta-b/decisions.md):
    - emb input is log1p(k) instead of raw k (k runs to ~1000 outer iterations here; raw k saturates the SiLU MLP)
    - zero_init: last layer initialised to 0, so s = 0 exactly at start (the chain then IS the teacher step)
"""

from typing import Union

import torch
import torch.nn as nn


class IterationEmbedding(nn.Module):
    """emb(k): small MLP on log1p(k) (bice: on raw k)."""

    def __init__(self, dim: int = 8, log_input: bool = True):
        super().__init__()
        self.log_input = log_input
        self.net = nn.Sequential(nn.Linear(1, dim), nn.SiLU(), nn.Linear(dim, dim))

    def forward(self, k: Union[int, torch.Tensor], n: int) -> torch.Tensor:
        """Return [n, dim]. k: scalar (same outer iteration for the whole batch) or [n] (one k per sample)."""
        w = self.net[0].weight
        k = torch.as_tensor(k, dtype=w.dtype, device=w.device)
        k = k.reshape(1, 1) if k.numel() == 1 else k.reshape(n, 1)
        k = torch.log1p(k) if self.log_input else k
        return self.net(k).expand(n, -1)


class StretchNet(nn.Module):
    """S_theta(x_std, g_std, k) -> s [n, d], bounded by output_scale (bice delta mode recommends ~5)."""

    def __init__(self, d: int, hidden: int = 64, n_layers: int = 2, emb_dim: int = 8, output_scale: float = 5.0,
                 zero_init: bool = True, log_k: bool = True):
        super().__init__()
        self.d, self.output_scale = d, float(output_scale)
        self.emb = IterationEmbedding(emb_dim, log_input=log_k)
        layers, width = [], 2 * d + emb_dim
        for _ in range(n_layers):
            layers += [nn.Linear(width, hidden), nn.SiLU()]
            width = hidden
        self.body = nn.Sequential(*layers)
        self.head = nn.Linear(width, d)
        if zero_init:
            nn.init.zeros_(self.head.weight)
            nn.init.zeros_(self.head.bias)

    def forward(self, x_std: torch.Tensor, g_std: torch.Tensor, k: Union[int, torch.Tensor]) -> torch.Tensor:
        h = torch.cat([x_std, g_std, self.emb(k, x_std.shape[0])], dim=1)
        out = self.head(self.body(h))
        return self.output_scale * torch.tanh(out / self.output_scale)


class GradNet(nn.Module):
    """
    Supervised Meta-B network (pilot 2026-11-11): G_theta(x_std, emb(k)) -> predicted running gradient, in
    standardised units (multiply by the per-component gradient scale of the training pairs). Inputs = running
    state + iteration embedding (no gradient); d_obs > 0 (M5 flag obs_input) appends the case observations + mask.
    Unbounded linear output.
    """

    def __init__(self, d: int, hidden: int = 128, n_layers: int = 3, emb_dim: int = 8, log_k: bool = True,
                 d_obs: int = 0):
        super().__init__()
        self.d, self.d_obs = d, d_obs
        self.emb = IterationEmbedding(emb_dim, log_input=log_k)
        layers, width = [], d + d_obs + emb_dim
        for _ in range(n_layers):
            layers += [nn.Linear(width, hidden), nn.SiLU()]
            width = hidden
        self.body = nn.Sequential(*layers)
        self.head = nn.Linear(width, d)

    def forward(self, x_std: torch.Tensor, k: Union[int, torch.Tensor], obs=None) -> torch.Tensor:
        parts = [x_std] + ([obs] if self.d_obs else []) + [self.emb(k, x_std.shape[0])]
        return self.head(self.body(torch.cat(parts, dim=1)))


class FreeUpdateNet(nn.Module):
    """
    Free update rule (M5 cells 3, 5, 7): U_theta(x_std [, g_std], emb(k) [, obs]) -> out [n, d], bounded by
    output_scale * tanh(. / output_scale). The caller turns it into a physical step Delta = scale * out.
    use_grad=False drops the gradient input (no backward needed at inference); d_obs > 0 appends case observations
    (flag obs_input). Zero-initialised head: Delta = 0 at start.
    """

    def __init__(self, d: int, use_grad: bool = True, d_obs: int = 0, hidden: int = 64, n_layers: int = 2,
                 emb_dim: int = 8, output_scale: float = 5.0, zero_init: bool = True, log_k: bool = True,
                 prev_input: bool = False, use_k: bool = True):
        super().__init__()
        self.d, self.use_grad, self.d_obs, self.output_scale = d, use_grad, d_obs, float(output_scale)
        self.use_k = bool(use_k)                     # M9 grid v4 input (x): False drops emb(k) from the input
        self.prev_input = bool(prev_input)           # M9 UO-C(a): own previous update as input (d extra inputs)
        self.emb = IterationEmbedding(emb_dim, log_input=log_k)
        layers, width = [], d * (2 if use_grad else 1) + d_obs + (d if self.prev_input else 0) + (emb_dim if self.use_k else 0)
        for _ in range(n_layers):
            layers += [nn.Linear(width, hidden), nn.SiLU()]
            width = hidden
        self.body = nn.Sequential(*layers)
        self.head = nn.Linear(width, d)
        if zero_init:
            nn.init.zeros_(self.head.weight)
            nn.init.zeros_(self.head.bias)

    def forward(self, x_std: torch.Tensor, g_std, k, obs=None, prev=None) -> torch.Tensor:
        if self.prev_input and prev is None:         # no previous move (iteration 0): zero input
            prev = torch.zeros_like(x_std)
        parts = [x_std] + ([g_std] if self.use_grad else []) + ([obs] if self.d_obs else []) \
            + ([prev] if self.prev_input else [])
        h = torch.cat(parts + ([self.emb(k, x_std.shape[0])] if self.use_k else []), dim=1)
        out = self.head(self.body(h))
        return self.output_scale * torch.tanh(out / self.output_scale)
