"""Observation features for meta-learner inputs (2026-11-18, pilot: "observation value and its time")."""

import torch


def obs_time_features(cost, ctrl_mean: torch.Tensor, ctrl_std: torch.Tensor) -> torch.Tensor:
    """[n, (2 nx + 1) n_obs] per case (7 n_obs for L63): y standardised by the x0 block of ctrl_mean / ctrl_std and
    masked (nx n_obs), the observation mask (nx n_obs), the observation times t_i / L (n_obs; same for all cases).
    nx = the state dimension of the cost (M10 coupled L63: 6)."""
    n, nx = cost.y.shape[0], cost.y.shape[-1]
    m = cost.mask.expand(n, -1, -1)
    y = (cost.y - ctrl_mean[:nx]) / ctrl_std[:nx] * m
    t = (cost.t_obs.to(cost.y.dtype) / cost.cfg.window).expand(n, -1)
    return torch.cat([y.flatten(1), m.flatten(1), t], 1)
