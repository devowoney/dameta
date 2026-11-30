"""
M8-R cost geometry (pilot 2026-11-29): how does model error change the 4D-Var cost J_M compared with the perfect-model
cost J_ref of the same truth (same observations, first guess x_b and B)? Post-hoc on the L-BFGS full-obs runs of
tmp/results/m8r/<sub>/ (no new 4D-Var analysis is fitted; the analyses x_a are read from the records).

Geometry is that of J as a function of x0. Strong: J(x0). Weak: the reduced cost J_red(x0) = min_eta J(x0, eta)
(eta re-optimized at every point by batched Levenberg-Marquardt Newton, |grad_eta| < 1e-7; its Hessian = Schur complement
H_xx - H_xe H_ee^-1 H_ex of the full 27 x 27 Hessian). Reference = truth model, strong (J_ref = J_red when Q = 0).

(a) Where is the minimum?
    shift_d2     (x_a^M - x_a^ref)^T H_ref (x_a^M - x_a^ref)      model-induced shift in the reference analysis metric
                 (H_ref^-1 ~ analysis-error covariance; > 7.81 = chi2_3 95 %: larger than the analysis uncertainty)
    pen_M        2 [J_M(x_true) - J_M(x_a^M)]     how strongly the model's cost rejects the truth (pen_ref: reference)
    misfit_M     2 J_M(x_a^M) / p, p = number of scalar observations (misfit_ref: reference)
(b) Local shape at the minimum (3 x 3 Hessian of J or J_red)
    hdyn_min/max eigenvalues of H_dyn = H - B^-1 - R^-1 H_0  (the t0 observation and the background add the same
                 floor B^-1 + R^-1 to every model's Hessian, which hides model effects in lambda_min(H))
    D_tot        || log eig(H_ref^-1/2 H_M H_ref^-1/2) ||_2,  H_M at x_a^M, H_ref at x_a^ref (0 = same shape;
                 log 2 = 0.69 = one axis twice as stiff); logmu_min / logmu_max = its extreme log eigenvalues
    ang_valley   angle (deg) between the soft axes (lambda_min eigenvectors) of H_M and H_ref; ang_stiff: stiff axes
    D_model      D(H_M(x_a^ref), H_ref(x_a^ref))   model effect at the same point
    D_point      D(H_M(x_a^M), H_M(x_a^ref))       effect of evaluating at the moved minimum
    nl_share     ||H - H_GN||_F / ||H||_F at x_a^M (reduced; 0 = Gauss-Newton quadratic, i.e. no curvature of M)
(c) Shape over a fixed region (same points for every model of a truth)
    region       ball around x_b in the B metric, radius = 1.25 x max_M ||{x_true, x_a^M} - x_b||_B over all models
                 and schemes of the truth; n_region points, uniform in the ball, seed per (truth, case)
    ncv_vol      share of region points where H (strong) / H_red (weak) is not positive definite (weak: over the
                 points where eta* was solved, |grad_eta| < 1e-5; region_eta_ok = that share)
    multistart   n_starts damped-Newton minimizations (exact Hessian, Levenberg shift; a geometry probe, not the
                 study's optimizer) from x0 ~ N(x_b, B) (weak: eta = 0); minima = converged x0 within 0.1:
                 n_min (distinct minima), frac_global (share of starts reaching the lowest-J minimum),
                 a_is_global (the smoke analysis is that minimum), dJ_a = J(x_a) - J_lowest, J_gap2 (2nd - lowest)
    rho_truth    quadraticity along x_a -> x_true: rho(s) = [J(x_a + s d) - J(x_a)] / (1/2 s^2 d^T H d);
                 rho_truth = rho(1); sq_truth = largest s in 0.1..1 up to which |rho - 1| <= 0.1 (0: never);
                 rho_xb / sq_xb: same along x_a -> x_b
Optimization hardness (copied per case from the smoke record): evals, nonpd_it, kappa_H_a, cos_it.

Usage (project root; via sbatch, src/scripts/lists/m8r_geom_smoke.txt):
    python src/geom_rect_4dv.py --truth L1 --model f2 --constraint strong [--sub smoke]
        [--smoke-root <worktree with tmp/results/m8r>] -> tmp/results/m8r_geom/<sub>/<truth>_<model>_<constraint>.nc
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import xarray as xr
from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from dameta.da import FourDVarCost  # noqa: E402
from dameta.da.cost import window_trajectory  # noqa: E402
from dameta.eval.landscape import hessian_batch  # noqa: E402
from report_rect_4dv import per_case  # noqa: E402
from run_4dvar_v2 import setup_problem  # noqa: E402

MODELS = {"L1": ["l1", "f1", "f2", "e1", "e2", "e1b", "e2b"], "F1": ["f1", "e1", "e1b"], "F2": ["f2", "e2", "e2b"]}
TRUTH_ID = {"L1": 0, "F1": 1, "F2": 2}
DEFAULT_SMOKE_ROOT = "/Odyssey/private/j25lee/dameta/.claude/worktrees/m8-classic-4dv"   # M8-R smoke records
CLUSTER_TOL = 0.1
ETA_OK = 1e-5                     # |grad_eta| below which eta*(x0) counts as solved (weak region points)
S_GRID = np.round(np.linspace(0.1, 1.0, 10), 2)


# ---------------------------------------------------------------------------------------------------------------------
# records and costs
# ---------------------------------------------------------------------------------------------------------------------
def rec_path(root: Path, sub: str, truth: str, model: str, constraint: str) -> Path:
    return root / f"tmp/results/m8r/{sub}/{truth}/{model}/bice_{constraint}_full_lbfgs_wolfe_lr1_val.nc"


def load(root, sub, truth, model, constraint):
    f = rec_path(root, sub, truth, model, constraint)
    ds = xr.load_dataset(f)
    cfg = OmegaConf.create(json.loads(ds.attrs["config"]))
    P = setup_problem(cfg, cfg.split, cfg.n_cases)
    return f, ds, P


def sub_cost(cost: FourDVarCost, idx: torch.Tensor) -> FourDVarCost:
    return FourDVarCost(cost.step, cost.y[idx], cost.mask, cost.x0_b[idx], cost.cfg, weak=cost.weak,
                        b_inv=cost.b_inv[idx])


class EtaCost(FourDVarCost):
    """
    J(x0 fixed, eta) - J_b(x0) as a cost of eta alone (control = eta flattened [m, 3 (n_obs - 1)]). The x0_b slot
    carries the FIXED x0 (J_b is constant in eta and dropped).
    """

    def __init__(self, step, y, mask, x0_b, cfg, weak=False, b_inv=None):
        # weak=False: no x0 / eta split of this control (grad / hessian_batch); the eta forcing is applied in __call__
        super().__init__(step, y, mask, x0_b, cfg, weak=False, b_inv=b_inv)

    def __call__(self, control):
        eta = control.reshape(control.shape[0], self.cfg.n_obs - 1, 3)
        traj = window_trajectory(self.step, self.x0_b, self.cfg, eta)
        innov = (traj[:, self.t_obs] - self.y) * self.mask
        return 0.5 * (innov**2).sum((-1, -2)) / self.cfg.sigma_o2 + self.jq(eta)


def newton_min(fun, c0: torch.Tensor, max_iter: int = 200, gtol: float = 1e-7):
    """
    Batched Levenberg-Marquardt Newton for fun: [m, d] -> [m] (cases independent): exact Hessian H, step
    (H + (shift + mu) I)^-1 g with shift = max(0, -lambda_min(H)), per-case mu (x10 on a rejected step, /3 on an
    accepted one). A case stops at |grad| < gtol or when J no longer decreases (relative change < 1e-14).
    Returns c [m, d], |grad| [m], converged [m] (|grad| < gtol).
    """
    c = c0.detach().clone()
    m, dim = c.shape
    mu = torch.full((m,), 1e-3, dtype=c.dtype)
    done = torch.zeros(m, dtype=torch.bool)
    eye = torch.eye(dim, dtype=c.dtype)
    for _ in range(max_iter):
        idx = torch.nonzero(~done).flatten()
        if len(idx) == 0:
            break
        f = fun.sub(idx)
        ca = c[idx]
        ja, ga = f.grad(ca)
        conv = ga.norm(dim=1) < gtol
        done[idx[conv]] = True
        idx, ca, ja, ga, f = idx[~conv], ca[~conv], ja[~conv], ga[~conv], fun.sub(idx[~conv])
        if len(idx) == 0:
            break
        h = hessian_batch(f, ca)
        ev = torch.linalg.eigvalsh(h)
        w = ev[:, 0]
        scale = ev.abs().max(1).values.clamp_min(1.0)               # per case: mu is relative to |H|
        acc = torch.zeros(len(idx), dtype=torch.bool)
        for _ in range(12):                                       # raise mu until each case decreases J
            pend = ~acc
            lam = ((-w).clamp_min(0) + mu[idx] * scale)[pend]
            d = torch.linalg.solve(h[pend] + lam[:, None, None] * eye, ga[pend])
            cn = ca[pend] - d
            with torch.no_grad():
                jn = f.sub(torch.nonzero(pend).flatten())(cn)
            ok = torch.isfinite(jn) & (jn < ja[pend])
            pi = torch.nonzero(pend).flatten()
            rel = (ja[pend] - jn) / ja[pend].abs().clamp_min(1e-300)
            c[idx[pi[ok]]] = cn[ok]
            done[idx[pi[ok & (rel < 1e-14)]]] = True
            mu[idx[pi[ok]]] = (mu[idx[pi[ok]]] / 3).clamp_min(1e-12)
            mu[idx[pi[~ok]]] *= 10
            acc[pi[ok]] = True
            if acc.all():
                break
        done[idx[~acc]] = True                                     # no decrease at any mu: stationary to precision
    _, g = fun.grad(c)
    gn = g.norm(dim=1)
    return c, gn, gn < gtol


class _Batched:
    """Adapter: a FourDVarCost-like cost as fun for newton_min (eval_at evaluates a subset of cases)."""

    def __init__(self, cost):
        self.cost, self.grad = cost, cost.grad
        self.unpack = lambda c: (c,)

    def __call__(self, c):
        return self.cost(*self.cost.unpack(c))

    def eval_at(self, idx, c):
        return self.sub(idx)(c)

    def sub(self, idx):
        cs = self.cost
        if isinstance(cs, EtaCost):
            return _Batched(EtaCost(cs.step, cs.y[idx], cs.mask, cs.x0_b[idx], cs.cfg, b_inv=cs.b_inv[idx]))
        return _Batched(sub_cost(cs, idx))


def solve_eta(cost: FourDVarCost, idx, x0, eta0):
    """eta*(x0) per point (batched damped Newton from eta0); returns eta [m, n_obs - 1, 3] and |grad_eta| [m]."""
    ec = EtaCost(cost.step, cost.y[idx], cost.mask, x0.detach(), cost.cfg, b_inv=cost.b_inv[idx])
    e, gn, _ = newton_min(_Batched(ec), eta0.flatten(1))
    return e.reshape(eta0.shape), gn


def schur(h: torch.Tensor) -> torch.Tensor:
    hxx, hxe, hee = h[:, :3, :3], h[:, :3, 3:], h[:, 3:, 3:]
    return hxx - hxe @ torch.linalg.solve(hee, hxe.transpose(1, 2))


def reduced(cost: FourDVarCost, idx, x0, eta0=None, hess=True, chunk=2000):
    """J_red(x0) [m] and its 3 x 3 Hessian [m, 3, 3] (strong: plain J and H); eta* and |grad_eta| for weak."""
    J, H, E, G = [], [], [], []
    for s in range(0, len(idx), chunk):
        i, x = idx[s:s + chunk], x0[s:s + chunk]
        sc = sub_cost(cost, i)
        if cost.weak:
            e, gn = solve_eta(cost, i, x, eta0[s:s + chunk])
            c = sc.pack(x, e)
            E.append(e), G.append(gn)
        else:
            c = x
        with torch.no_grad():
            J.append(sc(*sc.unpack(c)))
        if hess:
            h = hessian_batch(sc, c)
            H.append(schur(h) if cost.weak else h)
    out = {"J": torch.cat(J), "H": torch.cat(H) if hess else None}
    if cost.weak:
        out["eta"], out["gnorm"] = torch.cat(E), torch.cat(G)
    return out


def gauss_newton(cost: FourDVarCost, c: torch.Tensor) -> torch.Tensor:
    """Gauss-Newton Hessian B^-1 (+ Q^-1) + J_r^T J_r of the full control (residuals r = (Hx - y) / sigma_o)."""
    x = c.detach().clone().requires_grad_(True)
    with torch.enable_grad():
        x0, eta = cost.unpack(x) if cost.weak else (x, None)
        traj = window_trajectory(cost.step, x0, cost.cfg, eta)
        r = ((traj[:, cost.t_obs] - cost.y) * cost.mask).flatten(1) / np.sqrt(cost.cfg.sigma_o2)
        rows = [torch.autograd.grad(r[:, k].sum(), x, retain_graph=True)[0] for k in range(r.shape[1])]
    jr = torch.stack(rows, 1)                                           # [m, R, d]
    hgn = jr.transpose(1, 2) @ jr
    hgn[:, :3, :3] += cost.b_inv
    if cost.weak:
        q = cost.cfg.q_var
        qinv = (1.0 / torch.as_tensor(q, dtype=c.dtype)).repeat(cost.cfg.n_obs - 1) if q is not None else \
            torch.full((c.shape[1] - 3,), 1.0 / cost.cfg.sigma_q**2, dtype=c.dtype)
        hgn[:, 3:, 3:] += torch.diag(qinv)
    return hgn


# ---------------------------------------------------------------------------------------------------------------------
# metrics
# ---------------------------------------------------------------------------------------------------------------------
def rel_logeig(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """log eig(B^-1/2 A B^-1/2) [m, 3] (NaN where A or B is not positive definite)."""
    w, v = torch.linalg.eigh(b)
    ok = (w > 0).all(1) & (torch.linalg.eigvalsh(a) > 0).all(1)
    bm = v @ torch.diag_embed(w.clamp_min(1e-300).rsqrt()) @ v.transpose(1, 2)
    mu = torch.linalg.eigvalsh(bm @ a @ bm)
    out = torch.log(mu.clamp_min(1e-300))
    out[~ok] = float("nan")
    return out


def dist(a, b):
    return rel_logeig(a, b).pow(2).sum(1).sqrt()


def axis_angle(a, b, which):
    va, vb = torch.linalg.eigh(a)[1][:, :, which], torch.linalg.eigh(b)[1][:, :, which]
    return torch.rad2deg(torch.arccos((va * vb).sum(1).abs().clamp(max=1.0)))


def quad_profile(cost, n, x_a, j_a, h_a, target, eta0):
    """rho(s) along x_a -> target (s in S_GRID) [n, S]; sq = largest s with |rho - 1| <= 0.1 for all s' <= s."""
    d = target - x_a
    s = torch.tensor(S_GRID)
    pts = (x_a[:, None] + s[None, :, None] * d[:, None]).reshape(-1, 3)
    idx = torch.arange(n).repeat_interleave(len(S_GRID))
    e0 = None if eta0 is None else eta0.repeat_interleave(len(S_GRID), 0)
    j = reduced(cost, idx, pts, e0, hess=False)["J"].reshape(n, -1)
    quad = 0.5 * s[None] ** 2 * torch.einsum("ni,nij,nj->n", d, h_a, d)[:, None]
    rho = ((j - j_a[:, None]) / quad).numpy()
    ok = np.abs(rho - 1) <= 0.1
    n_ok = np.where(ok.all(1), ok.shape[1], ok.argmin(1))          # leading run of valid s
    sq = np.where(n_ok > 0, S_GRID[np.maximum(n_ok - 1, 0)], 0.0)
    return rho, sq


def multistart(cost, n, n_starts, gen, x_a, j_a):
    l_b = torch.linalg.cholesky(torch.linalg.inv(cost.b_inv))
    idx = torch.arange(n).repeat_interleave(n_starts)
    z = torch.randn(n * n_starts, 3, generator=gen, dtype=x_a.dtype)
    x0s = cost.x0_b[idx] + (l_b[idx] @ z[:, :, None])[:, :, 0]
    sc = sub_cost(cost, idx)
    eta0 = torch.zeros(len(idx), cost.cfg.n_obs - 1, 3, dtype=x_a.dtype) if cost.weak else None
    c, _, conv = newton_min(_Batched(sc), sc.pack(x0s, eta0), max_iter=200, gtol=1e-6)
    with torch.no_grad():
        jf = sc(*sc.unpack(c)).reshape(n, n_starts).numpy()
    xf = c[:, :3].reshape(n, n_starts, 3).numpy()
    out = {k: np.full(n, np.nan) for k in ("n_min", "frac_global", "a_is_global", "dJ_a", "J_gap2")}
    for i in range(n):
        ok = np.isfinite(jf[i]) & np.isfinite(xf[i]).all(1)
        order = np.argsort(np.where(ok, jf[i], np.inf))
        mins, lab = [], np.full(n_starts, -1)
        for k in order[: ok.sum()]:
            hit = [m for m, (xm, _) in enumerate(mins) if np.linalg.norm(xf[i, k] - xm) < CLUSTER_TOL]
            if hit:
                lab[k] = hit[0]
            else:
                lab[k] = len(mins)
                mins.append((xf[i, k], jf[i, k]))
        if not mins:
            continue
        out["n_min"][i] = len(mins)
        out["frac_global"][i] = (lab == 0).mean()
        out["a_is_global"][i] = float(np.linalg.norm(x_a[i].numpy() - mins[0][0]) < CLUSTER_TOL)
        out["dJ_a"][i] = float(j_a[i]) - mins[0][1]
        out["J_gap2"][i] = mins[1][1] - mins[0][1] if len(mins) > 1 else np.nan
    out["start_conv"] = conv.double().reshape(n, n_starts).mean(1).numpy()
    return out


def region_radius(root, sub, truth, x_true, x_b, b_inv):
    """1.25 x max B-norm distance from x_b of x_true and every analysis of this truth (all models and schemes)."""
    pts = [x_true]
    for m in MODELS[truth]:
        for c in ("strong", "weak"):
            f = rec_path(root, sub, truth, m, c)
            if f.exists():
                pts.append(torch.tensor(xr.load_dataset(f).x0_a.values))
    d = torch.stack(pts, 1) - x_b[:, None]
    return 1.25 * torch.einsum("nki,nij,nkj->nk", d, b_inv, d).sqrt().max(1).values


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--truth", required=True, choices=list(MODELS))
    ap.add_argument("--model", required=True)
    ap.add_argument("--constraint", required=True, choices=["strong", "weak"])
    ap.add_argument("--sub", default="smoke")
    ap.add_argument("--smoke-root", default=DEFAULT_SMOKE_ROOT)
    ap.add_argument("--n-region", type=int, default=200)
    ap.add_argument("--n-starts", type=int, default=32)
    ap.add_argument("--n-cases", type=int, default=None, help="debug: first n cases only")
    a = ap.parse_args()
    torch.set_default_dtype(torch.float64)
    root, t0 = Path(a.smoke_root), time.perf_counter()

    f, ds, P = load(root, a.sub, a.truth, a.model, a.constraint)
    _, dsr, Pr = load(root, a.sub, a.truth, a.truth.lower(), "strong")
    cost, cref = P["cost"], Pr["cost"]
    n = cost.y.shape[0] if a.n_cases is None else a.n_cases
    ar = torch.arange(n)
    if a.n_cases is not None:
        cost, cref, ds, dsr = sub_cost(cost, ar), sub_cost(cref, ar), ds.isel(ic=ar.numpy()), dsr.isel(ic=ar.numpy())
    x_true = torch.tensor(P["ds"].x_true.values[:n, 0])
    x_a, x_ar = torch.tensor(ds.x0_a.values), torch.tensor(dsr.x0_a.values)
    eta_a = torch.tensor(np.nan_to_num(ds.eta_final.values)) if cost.weak else None
    assert torch.equal(cost.x0_b, cref.x0_b) and torch.equal(cost.y, cref.y), "model and reference must share x_b, y"
    p_obs = float(cost.mask.sum())
    r0 = torch.diag(cost.mask[0]) / cost.cfg.sigma_o2

    # (a) + (b): model at x_a, x_ar, x_true; reference at x_ar, x_true
    pts = torch.cat([x_a, x_ar, x_true])
    e0 = None if eta_a is None else torch.cat([eta_a] * 3)
    rm = reduced(cost, ar.repeat(3), pts, e0)
    j_a, j_ar_m, j_t = rm["J"].split(n)
    h_a, h_ar_m, _ = rm["H"].split(n)
    rr = reduced(cref, ar.repeat(2), torch.cat([x_ar, x_true]))
    jr_a, jr_t = rr["J"].split(n)
    hr_a = rr["H"][:n]
    # rebuilt cost == the record's cost (same model file, obs, B): J at the analysis must match the record's final J
    # (weak: eta re-optimized from eta_a can only lower J slightly)
    j_rec = torch.tensor(ds.J_iter.values[:, -1])
    rel = ((j_a - j_rec) / j_rec).numpy()
    print(f"J(x_a) rebuilt vs record: max rel diff {np.nanmax(np.abs(rel)):.2e} (weak: min {np.nanmin(rel):.2e})")
    if not cost.weak:
        assert np.nanmax(np.abs(rel)) < 1e-8, "rebuilt cost differs from the record's cost"
    dlt = x_a - x_ar
    out = {"shift_d2": torch.einsum("ni,nij,nj->n", dlt, hr_a, dlt), "shift_abs": dlt.norm(dim=1),
           "pen_M": 2 * (j_t - j_a), "pen_ref": 2 * (jr_t - jr_a), "misfit_M": 2 * j_a / p_obs,
           "misfit_ref": 2 * jr_a / p_obs}
    hdyn = torch.linalg.eigvalsh(h_a - cost.b_inv - r0)
    le = rel_logeig(h_a, hr_a)
    out.update({"lam_min_red": torch.linalg.eigvalsh(h_a)[:, 0], "hdyn_min": hdyn[:, 0], "hdyn_max": hdyn[:, -1],
                "hdyn_ref_min": torch.linalg.eigvalsh(hr_a - cref.b_inv - r0)[:, 0],
                "D_tot": dist(h_a, hr_a), "logmu_min": le[:, 0], "logmu_max": le[:, -1],
                "ang_valley": axis_angle(h_a, hr_a, 0), "ang_stiff": axis_angle(h_a, hr_a, -1),
                "D_model": dist(h_ar_m, hr_a), "D_point": dist(h_a, h_ar_m)})
    c_a = cost.pack(x_a, rm["eta"][:n]) if cost.weak else x_a
    hgn = gauss_newton(cost, c_a)
    h_full = hessian_batch(cost, c_a)
    s_gn = schur(hgn) if cost.weak else hgn
    s_h = schur(h_full) if cost.weak else h_full
    out["nl_share"] = (s_h - s_gn).flatten(1).norm(dim=1) / s_h.flatten(1).norm(dim=1)
    print(f"(a)(b) done {time.perf_counter() - t0:.0f}s", flush=True)

    # (c) fixed region: same points for every model of this truth
    rad = region_radius(root, a.sub, a.truth, x_true, cost.x0_b, cost.b_inv) if a.n_cases is None else \
        torch.full((n,), 3.0)
    l_b = torch.linalg.cholesky(torch.linalg.inv(cost.b_inv))
    regs = []
    for i in range(n):
        g = torch.Generator().manual_seed(1000 * TRUTH_ID[a.truth] + i)
        u = torch.randn(a.n_region, 3, generator=g)
        u = u / u.norm(dim=1, keepdim=True) * rad[i] * torch.rand(a.n_region, 1, generator=g) ** (1 / 3)
        regs.append(cost.x0_b[i] + u @ l_b[i].T)
    idx = ar.repeat_interleave(a.n_region)
    rg = reduced(cost, idx, torch.cat(regs), None if eta_a is None else eta_a[idx])
    lam = torch.linalg.eigvalsh(rg["H"])[:, 0].reshape(n, a.n_region)
    valid = (rg["gnorm"] < ETA_OK).reshape(n, a.n_region) if cost.weak else torch.ones_like(lam, dtype=torch.bool)
    out["ncv_vol"] = ((lam <= 0) & valid).double().sum(1) / valid.double().sum(1)   # over points with a solved eta
    out["region_eta_ok"] = valid.double().mean(1)
    out["radius_B"] = rad
    print(f"(c) region done {time.perf_counter() - t0:.0f}s", flush=True)
    gen = torch.Generator().manual_seed(7 + 1000 * TRUTH_ID[a.truth])
    ms = multistart(cost, n, a.n_starts, gen, x_a, j_a)
    print(f"(c) multistart done {time.perf_counter() - t0:.0f}s", flush=True)
    rho_t, sq_t = quad_profile(cost, n, x_a, j_a, h_a, x_true, eta_a)
    rho_b, sq_b = quad_profile(cost, n, x_a, j_a, h_a, cost.x0_b, eta_a)

    # optimization hardness from the smoke record
    hd = per_case(f).iloc[:n]
    data = {k: (("ic",), v.detach().numpy() if torch.is_tensor(v) else np.asarray(v)) for k, v in out.items()}
    data.update({k: (("ic",), np.asarray(v, float)) for k, v in ms.items()})
    data.update({"rho_truth": (("ic",), rho_t[:, -1]), "sq_truth": (("ic",), sq_t),
                 "rho_xb": (("ic",), rho_b[:, -1]), "sq_xb": (("ic",), sq_b),
                 "rho_seg_truth": (("ic", "s"), rho_t), "rho_seg_xb": (("ic", "s"), rho_b)})
    for k in ("evals", "nonpd_it", "kappa_H_a", "cos_it", "sol_deg"):
        data[k] = (("ic",), hd[k].values.astype(float))
    res = xr.Dataset(data, coords={"ic": ds.ic.values, "s": S_GRID})
    gmax = float(rm["gnorm"].max()) if cost.weak else 0.0          # eta solve at x_a, x_a^ref, x_true
    res["J_rel_vs_record"] = (("ic",), rel)
    res.attrs.update({"truth": a.truth, "model": a.model, "constraint": a.constraint, "record": str(f),
                      "n_region": a.n_region, "n_starts": a.n_starts, "cluster_tol": CLUSTER_TOL,
                      "eta_grad_max": gmax, "wall_s": time.perf_counter() - t0})
    od = ROOT / f"tmp/results/m8r_geom/{a.sub}{'_debug' if a.n_cases else ''}"
    od.mkdir(parents=True, exist_ok=True)
    res.to_netcdf(od / f"{a.truth}_{a.model}_{a.constraint}.nc")
    print(f"done {a.truth} {a.model} {a.constraint}: {time.perf_counter() - t0:.0f}s, eta grad max {gmax:.2e}, region eta solved {out['region_eta_ok'].mean():.3f}")


if __name__ == "__main__":
    main()
