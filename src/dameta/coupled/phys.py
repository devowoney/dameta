"""
M10 physical-consistency diagnostics of an analysed initial condition on the coupled L63 (M9 findings §10 / §11 ported
to the 6-D state; post hoc, the stored analyses are re-integrated).

(1) Attractor distance. D_true / D_est = distance of a state to the nearest point of a cloud of the TRUTH (L1) /
    ESTIMATION model attractor: 100 trajectories from val true states, 2000 steps discarded, 20 000 kept every 2nd step
    (10^6 points, k-d tree). Sampling floor = the true state's D_true.
(2) Unstable / stable split of the analysis error e = x0_a - x_t(0), in the TRUTH dynamics (exact RK4 Jacobian):
        U = span of the first k backward Lyapunov vectors at x_t(0) (forward QR along the stored 1000-step past),
        S = span of the last 6 - k forward Lyapunov vectors at x_t(0) (QR of the transposed TL model backward along the
            stored 1000-step future).
    By Oseledets, U = span of the first k covariant vectors and S = span of the last 6 - k, so e = e_U + e_S (6 x 6
    solve) is the covariant split. k = number of non-contracting exponents (lambda > -0.5 / TU, from the model check).
    |e_S| = unbalanced (attractor-normal, decaying) error; s_share = |e_S|^2 / (|e_U|^2 + |e_S|^2).
(3) Relaxation. x_a(t) = M_est^t(x0_a) (initial condition only); D_est(t); t_relax = first step with D_est <= thr
    (thr = 4 x median floor of the true states); blown = non-finite or |x| > 1e3 within the run.
(4) Initialization shock. f_M(x) = (M_est(x) - x) / dt; r_f = |f_M(x0_a) - f_M(x_nn)| / |f_M(x_nn)| with x_nn the
    nearest estimation-attractor point, on the fast and the slow components separately.
"""

from pathlib import Path

import numpy as np
import torch
from scipy.spatial import cKDTree

from .cl63 import rollout_nograd


class Cloud:
    def __init__(self, pts: np.ndarray):
        self.pts, self.tree = pts, cKDTree(pts)

    def query(self, x: np.ndarray):
        d, i = self.tree.query(np.nan_to_num(x, nan=1e6, posinf=1e6, neginf=-1e6), workers=1)
        return d, self.pts[i]


@torch.no_grad()
def cloud(step, seeds: torch.Tensor, cache: Path, n_skip=2000, n_keep=20000, every=2) -> Cloud:
    if cache.exists():
        return Cloud(np.load(cache))
    u = seeds.clone()
    for _ in range(n_skip):
        u = step(u)
    tr = rollout_nograd(step, u, n_keep, every)[:, 1:]                    # [n_traj, n_keep / every, 6]
    ok = torch.isfinite(tr).all((1, 2)) & (tr.abs().amax((1, 2)) < 1e3)
    pts = tr[ok].reshape(-1, tr.shape[-1]).numpy()
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.save(cache, pts)
    return Cloud(pts)


def _jac(step):
    return torch.func.vmap(torch.func.jacrev(step))


def lyapunov_bases(step, past: torch.Tensor, future: torch.Tensor):
    """past [n, P + 1, 6] (time order, last = t0), future [n, F + 1, 6] (first = t0). Returns BLV, FLV [n, 6, 6]
    (columns ordered by decreasing exponent)."""
    jac = _jac(step)
    n, d = past.shape[0], past.shape[-1]
    Q = torch.eye(d).expand(n, d, d).clone()
    for t in range(past.shape[1] - 1):                                   # forward along the past -> BLV at t0
        Q, R = torch.linalg.qr(jac(past[:, t]) @ Q)
        Q = Q * torch.sign(torch.diagonal(R, dim1=1, dim2=2))[:, None, :]
    blv = Q
    Q = torch.eye(d).expand(n, d, d).clone()
    for t in range(future.shape[1] - 2, -1, -1):                         # backward with J^T -> FLV at t0
        Q, R = torch.linalg.qr(jac(future[:, t]).transpose(1, 2) @ Q)
        Q = Q * torch.sign(torch.diagonal(R, dim1=1, dim2=2))[:, None, :]
    # column i of the backward QR of M^T = i-th right singular vector of M(t0 -> T) = FLV i (decreasing exponent)
    return blv, Q


def covariant_split(e: torch.Tensor, blv: torch.Tensor, flv: torch.Tensor, k: int):
    """e [n, 6] -> (e_U, e_S) with e_U in span(blv[:, :, :k]), e_S in span(flv[:, :, k:])."""
    A = torch.cat([blv[:, :, :k], flv[:, :, k:]], 2)
    a = torch.linalg.solve(A, e[..., None])[..., 0]
    eu = (blv[:, :, :k] @ a[:, :k, None])[..., 0]
    es = (flv[:, :, k:] @ a[:, k:, None])[..., 0]
    return eu, es, torch.linalg.cond(A)


def clv_tail(blv: torch.Tensor, flv: torch.Tensor):
    """Covariant vectors 5 and 6 (the two contracting directions of the coupled L63: slow-stable lambda_5 ~ -1.47,
    fast-stable lambda_6 ~ -14.5 / TU). CLV_6 = FLV_6; CLV_5 = span(BLV_1..5) ∩ span(FLV_5..6) (1-D: null vector of
    [BLV_1..5, -FLV_5..6], 6 x 7). Unit vectors [n, 6]."""
    v6 = flv[:, :, 5]
    M = torch.cat([blv[:, :, :5], -flv[:, :, 4:6]], 2)                  # [n, 6, 7]
    a = torch.linalg.svd(M).Vh[:, -1, :5]                                # null vector, BLV coefficients
    v5 = (blv[:, :, :5] @ a[..., None])[..., 0]
    return v5 / v5.norm(dim=1, keepdim=True), v6


def split3(e: torch.Tensor, blv: torch.Tensor, flv: torch.Tensor):
    """e = e_U (span BLV_1..4) + a5 CLV_5 + a6 CLV_6 -> (|e_U|, |a5| slow-stable, |a6| fast-stable)."""
    v5, v6 = clv_tail(blv, flv)
    A = torch.cat([blv[:, :, :4], v5[..., None], v6[..., None]], 2)
    c = torch.linalg.solve(A, e[..., None])[..., 0]
    eu = (blv[:, :, :4] @ c[:, :4, None])[..., 0]
    return eu.norm(dim=1), c[:, 4].abs(), c[:, 5].abs()


def tendency_terms(u: torch.Tensor, p):
    """L1 tendency split into each subsystem's own terms and its coupling terms: (own [n, 6], coupling [n, 6])."""
    x, y, z, X, Y, Z = (u[:, i] for i in range(6))
    s, r, b, t, S, c, cz = p.sigma, p.rho, p.beta, p.tau, p.S, p.c, p.cz
    own = torch.stack([s * (y - x), r * x - y - x * z, x * y - b * z,
                       t * s * (Y - X), t * r * X - t * Y - t * S * X * Z, t * S * X * Y - t * b * Z], 1)
    cpl = torch.stack([-c * S * X, c * S * Y, cz * Z, -c * x, c * y, -cz * z], 1)
    return own, cpl


def energy_terms(u: torch.Tensor, p):
    """L63 energy function per subsystem, V = x^2 + y^2 + (z - sigma - rho)^2 (fast) and the same on (X, Y, Z) / S
    (slow), and the coupling flux = the part of dV/dt due to the coupling terms (energy exchanged with the other
    subsystem). Returns dict of [n] tensors: E_f, E_s, flux_f, flux_s."""
    own, cpl = tendency_terms(u, p)
    zf = u[:, :3] - torch.tensor([0.0, 0.0, p.sigma + p.rho])
    zs = u[:, 3:] / p.S - torch.tensor([0.0, 0.0, p.sigma + p.rho])
    return {"E_f": (zf ** 2).sum(1), "E_s": (zs ** 2).sum(1),
            "flux_f": 2 * (zf * cpl[:, :3]).sum(1), "flux_s": 2 * (zs * cpl[:, 3:] / p.S).sum(1)}


def ftle(step, x0: torch.Tensor, n: int) -> torch.Tensor:
    """Leading finite-time Lyapunov exponent (per TU) over n steps of `step` from x0: log of the largest singular
    value of the n-step TL propagator / (n dt) (no initial-vector dependence)."""
    jac = _jac(step)
    u, M = x0.clone(), torch.eye(x0.shape[1]).expand(len(x0), -1, -1).clone()
    for _ in range(n):
        M = jac(u) @ M
        u = step(u)
    return torch.log(torch.linalg.matrix_norm(M, ord=2)) / (n * 0.01)


@torch.no_grad()
def relaxation(step, x0: torch.Tensor, cl: Cloud, thr: float, n_steps: int = 1160, every: int = 2):
    tr = rollout_nograd(step, x0, n_steps, every).numpy()                # [n, n_steps / every + 1, 6]
    n, T = tr.shape[:2]
    blown = ~np.isfinite(tr).all((1, 2)) | (np.nan_to_num(np.abs(tr), nan=1e9).max((1, 2)) > 1e3)
    D = np.full((n, T), np.inf)
    good = ~blown
    if good.any():
        D[good] = cl.query(tr[good].reshape(-1, tr.shape[-1]))[0].reshape(good.sum(), T)
    below = D <= thr
    t_relax = np.where(below.any(1), below.argmax(1) * every, np.nan)
    t_relax[blown] = np.nan
    return {"D": D, "t_relax": t_relax, "blown": blown, "t": np.arange(T) * every}


@torch.no_grad()
def shock(step, x0: np.ndarray, cl: Cloud, dt: float = 0.01):
    _, nn = cl.query(x0)
    xa, xn = torch.tensor(x0), torch.tensor(nn)
    fa, fn = (step(xa) - xa) / dt, (step(xn) - xn) / dt
    df = (fa - fn).numpy()
    fn = fn.numpy()
    return {"rf_fast": np.linalg.norm(df[:, :3], axis=1) / np.linalg.norm(fn[:, :3], axis=1),
            "rf_slow": np.linalg.norm(df[:, 3:], axis=1) / np.linalg.norm(fn[:, 3:], axis=1)}


C1_TS, C2_TS = (0, 40), (40, 160, 320)
C_KEYS = ([f"a{j}_{t}" for t in C1_TS for j in (5, 6)] + [f"a{j}sh_{t}" for t in C1_TS for j in (5, 6)]
          + [f"{k}{t}" for t in C2_TS for k in ("f2s", "s2f")])


@torch.no_grad()
def coupled_consistency(step, x0: torch.Tensor, xt: torch.Tensor, bases: dict) -> dict:
    """Coupled consistency (decisions.md 2026-12-08 / 2026-12-14) of ICs x0 [n, 6]; xt [n, >= 321, 6] truth
    trajectory; bases {t: (blv, flv)} = truth-dynamics BLV / FLV at x_t(t) for t in C1_TS.
    C1  e(t) = M_est^t(x0) - x_t(t) (IC only) split on the truth CLVs: |a5| slow-stable (CLV 5), |a6| fast-stable
        (CLV 6) and their shares of |e(t)|, t in C1_TS;
    C2  cross-component transfer: estimation model from (fast of x0, slow of x_t(0)) -> slow error [f2s], and from
        (fast of x_t(0), slow of x0) -> fast error [s2f], against the estimation model from x_t(0), t in C2_TS."""
    out = {}
    traj = torch.nan_to_num(rollout_nograd(step, x0, max(C1_TS)), nan=1e6)
    for t in C1_TS:
        e = traj[:, t] - xt[:, t]
        _, a5, a6 = split3(e, *bases[t])
        ne = e.norm(dim=1)
        out[f"a5_{t}"], out[f"a6_{t}"] = a5.numpy(), a6.numpy()
        out[f"a5sh_{t}"], out[f"a6sh_{t}"] = (a5 / ne).numpy(), (a6 / ne).numpy()
    x_t0 = xt[:, 0]
    T = max(C2_TS)
    ref = rollout_nograd(step, x_t0, T)
    tf = torch.nan_to_num(rollout_nograd(step, torch.cat([x0[:, :3], x_t0[:, 3:]], 1), T), nan=1e6)
    ts = torch.nan_to_num(rollout_nograd(step, torch.cat([x_t0[:, :3], x0[:, 3:]], 1), T), nan=1e6)
    for t in C2_TS:
        out[f"f2s{t}"] = (tf[:, t, 3:] - ref[:, t, 3:]).norm(dim=1).numpy()
        out[f"s2f{t}"] = (ts[:, t, :3] - ref[:, t, :3]).norm(dim=1).numpy()
    return out
