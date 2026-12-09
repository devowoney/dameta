"""
M10 — coupled slow-fast Lorenz-63 (CL63, branch m10-coupled-l63): a FAST L63 (x, y, z) coupled to a SLOW L63 (X, Y, Z),
Pena & Kalnay (2004)-type tropical-atmosphere / ocean pair, symmetric form (no offsets k):

    fast  dx/dt = sigma (y - x)                  - c (S X)
          dy/dt = rho x - y - x z                + c (S Y)
          dz/dt = x y - beta z                   + c_z Z
    slow  dX/dt = tau sigma (Y - X)              - c x
          dY/dt = tau rho X - tau Y - tau S X Z  + c y
          dZ/dt = tau S X Y - tau beta Z         - c_z z

tau = time-scale ratio (slow / fast), S = amplitude ratio, c / c_z = coupling strengths. RK4, dt = 0.01, float64.
State convention: [..., 6] = (x, y, z, X, Y, Z); FAST = first 3 components, SLOW = last 3.
TL / adjoint: autodiff through the exact RK4 step (as the L63 model, src/dameta/dynamics/l63.py).
"""

from dataclasses import asdict, dataclass

import torch

from ..dynamics.l63 import rk4_step

NX = 6
FAST, SLOW = slice(0, 3), slice(3, 6)
VARS = ["x", "y", "z", "X", "Y", "Z"]


@dataclass(frozen=True)
class CL63Params:
    sigma: float = 10.0
    rho: float = 28.0
    beta: float = 8.0 / 3.0
    tau: float = 0.1          # slow / fast time-scale ratio
    S: float = 1.0            # amplitude scale of the slow system
    c: float = 0.15           # x-y coupling (weak)
    cz: float = 0.15          # z coupling
    dt: float = 0.01

    def to_dict(self) -> dict:
        return asdict(self)


def cl63_tendency(u: torch.Tensor, p: CL63Params) -> torch.Tensor:
    """dx/dt of the coupled model for a batch of states u [..., 6]."""
    x, y, z, X, Y, Z = (u[..., i] for i in range(6))
    s, r, b, t, S, c, cz = p.sigma, p.rho, p.beta, p.tau, p.S, p.c, p.cz
    return torch.stack([
        s * (y - x) - c * S * X,
        r * x - y - x * z + c * S * Y,
        x * y - b * z + cz * Z,
        t * s * (Y - X) - c * x,
        t * r * X - t * Y - t * S * X * Z + c * y,
        t * S * X * Y - t * b * Z - cz * z,
    ], dim=-1)


class CL63Model:
    """Discrete resolvent M: u_t -> u_{t+1} (one RK4 step); differentiable end to end."""

    def __init__(self, params: CL63Params = CL63Params()):
        self.params = params

    def tendency(self, u: torch.Tensor) -> torch.Tensor:
        return cl63_tendency(u, self.params)

    def step(self, u: torch.Tensor) -> torch.Tensor:
        return rk4_step(self.tendency, u, self.params.dt)

    def rollout(self, u0: torch.Tensor, n_steps: int) -> torch.Tensor:
        """[..., n_steps + 1, 6] (index 0 = u0); keeps the graph."""
        states, u = [u0], u0
        for _ in range(n_steps):
            u = self.step(u)
            states.append(u)
        return torch.stack(states, dim=-2)

    def final_state(self, u0: torch.Tensor, n_steps: int) -> torch.Tensor:
        u = u0
        for _ in range(n_steps):
            u = self.step(u)
        return u


def perturbed(base: CL63Params, direction, eps: float) -> CL63Params:
    """(sigma, rho, beta) * (1 + eps d), d = direction / |direction| (relative); coupling and tau unchanged.
    Same rule as the L63 rectangle (src/dameta/dynamics/models.py): the same physical constants in both subsystems."""
    d = torch.tensor(list(direction), dtype=torch.float64)
    d = d / d.norm()
    th = torch.tensor([base.sigma, base.rho, base.beta], dtype=torch.float64) * (1.0 + float(eps) * d)
    return CL63Params(**{**asdict(base), "sigma": float(th[0]), "rho": float(th[1]), "beta": float(th[2])})


@torch.no_grad()
def rollout_nograd(step, u0: torch.Tensor, n_steps: int, every: int = 1) -> torch.Tensor:
    """Trajectory [..., n_steps // every + 1, 6] without graph (data generation, attractor clouds)."""
    states, u = [u0], u0
    for t in range(1, n_steps + 1):
        u = step(u)
        if t % every == 0:
            states.append(u)
    return torch.stack(states, dim=-2)
