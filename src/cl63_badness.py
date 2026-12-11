"""
M10 DA badness of the estimation models (pilot 2026-12-11): how bad a model is FOR 4D-Var, measured against the truth
of the setting, on the test cases of the grid (M10_GRID; v5: obs of x and X, 5 times, R = 4 I). Pairs = every
(truth, estimation model) of the grid: OSSE F1 | {f1, e1, e1b}, F2 | {f2, e2, e2b}; OSE L1 | {f1, f2, e1, e2, e1b, e2b}.

Per case, all runs start from the TRUE initial state x_t(0) (no analysis involved):
    chi2      r_M = 2 J_o(x_t(0); model) / p = mean over the observed values of ((H M^t(x_t(0)) - y) / sigma_o)^2
              (p = number of observed values, 10 in v5). A perfect model gives ~ 1 (observation noise only): r_M - 1 is
              the model-error misfit that strong 4D-Var has to absorb in x0. Split by the observed fast (x) / slow (X)
              components; chi2_true = the same with the truth model (noise reference).
    m, w      RMS over the 6 variables of M^t(x_t(0)) - x_t(t), / sigma_o, over 20 steps (m) and the 160-step window (w)
              (as model_quality.md, but against the truth of the setting); w_fast / w_slow on (x, y, z) / (X, Y, Z).
    t_valid   valid prediction time (TU): first step at which that RMS exceeds sigma_o (horizon 1160 steps; never = NaN,
              counted).
    cos_g_b   cos(grad J_o^model, grad J_o^truth) at the first guess x_b (observation term only: J_b is the same for
              both); relg_b = |g_model - g_truth| / |g_truth|. cos_g_t / relg_t: the same at x_t(0).
    tlm       |M'_model - M'_truth|_F / |M'_truth|_F, 40-step (one observation interval) tangent-linear propagators,
              each along its own model trajectory from x_t(0); dftle40 = ftle_model - ftle_truth (TU^-1, leading
              40-step finite-time Lyapunov exponent = log sigma_max(M') / 0.4).

    python src/cl63_badness.py run <truth> <model>     # -> <RES>/badness/<truth>_<model>.csv   (HPC)
    python src/cl63_badness.py table                   # -> <RES>/badness.md
"""

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from dameta.coupled.cl63 import CL63Model, rollout_nograd  # noqa: E402
from dameta.coupled.da import GRID, TRUTH_DIRS, CostD, setup, truth_params  # noqa: E402
from dameta.coupled.phys import _jac  # noqa: E402

RES = ROOT / os.environ.get("M10V4_RES", f"tmp/results/m10{GRID}")
OUT = RES / "badness"
SPLIT, HORIZON, N_TLM, N_M = "test", 1160, 40, 20
PAIRS = [("OSSE", "F1", "f1"), ("OSSE", "F1", "e1"), ("OSSE", "F1", "e1b"),
         ("OSSE", "F2", "f2"), ("OSSE", "F2", "e2"), ("OSSE", "F2", "e2b"),
         ("OSE", "L1", "f1"), ("OSE", "L1", "f2"), ("OSE", "L1", "e1"), ("OSE", "L1", "e2"),
         ("OSE", "L1", "e1b"), ("OSE", "L1", "e2b")]


def chi2(traj, y, mask, sigma_o2, t_obs):
    """Per case: mean of squared normalised innovations over the observed values, all / fast / slow components."""
    d2 = ((traj[:, t_obs] - y) ** 2 / sigma_o2) * mask                    # [n, n_obs, 6]
    out = {}
    for k, sl in (("", slice(0, 6)), ("_fast", slice(0, 3)), ("_slow", slice(3, 6))):
        p = mask[..., sl].sum((-1, -2))
        out[k] = (d2[..., sl].sum((-1, -2)) / p).numpy() if float(p.min()) > 0 else np.full(len(traj), np.nan)
    return out


def grad_jo(cost: CostD, x: torch.Tensor) -> torch.Tensor:
    c = x.detach().clone().requires_grad_(True)
    (g,) = torch.autograd.grad(cost.terms(c)["Jo"].sum(), c)
    return g


def tl_prop(step, x0, n):
    jac = _jac(step)
    u, M = x0.clone(), torch.eye(x0.shape[1]).expand(len(x0), -1, -1).clone()
    for _ in range(n):
        M = jac(u) @ M
        u = step(u)
    return M.detach()


def cosr(a, b):
    a, b = a.numpy(), b.numpy()
    return ((a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-300),
            np.linalg.norm(a - b, axis=1) / (np.linalg.norm(b, axis=1) + 1e-300))


def run(truth, model):
    torch.set_default_dtype(torch.float64)
    P = setup(model, "strong", SPLIT, data_dir=TRUTH_DIRS[truth])
    ds, cost, step = P["ds"], P["cost"], P["step"]
    tstep = CL63Model(truth_params(ds)).step
    cfg, so2 = cost.cfg, cost.cfg.sigma_o2
    xt = P["x_true"]                                                       # [n, 1161, 6]
    x0 = xt[:, 0]
    n = len(x0)
    zero = torch.zeros(n, 6, 6)                                             # J_o only (no background term)
    cm = CostD(step, cost.y, cost.mask, cost.x0_b, cfg, b_inv=zero)
    ct = CostD(tstep, cost.y, cost.mask, cost.x0_b, cfg, b_inv=zero)
    tr = rollout_nograd(step, x0, HORIZON)                                 # [n, HORIZON + 1, 6]
    trt = rollout_nograd(tstep, x0, cfg.window)
    t_obs = cost.t_obs
    c_m = chi2(tr[:, :cfg.window + 1], cost.y, cost.mask, so2, t_obs)
    c_t = chi2(trt, cost.y, cost.mask, so2, t_obs)
    e = (tr - xt[:, :HORIZON + 1]) / so2 ** 0.5
    e = torch.nan_to_num(e, nan=1e6, posinf=1e6, neginf=1e6)
    rms = e.pow(2).mean(2).sqrt()                                           # [n, T]
    rms_f = e[..., :3].pow(2).mean(2).sqrt()
    rms_s = e[..., 3:].pow(2).mean(2).sqrt()
    W = cfg.window
    over = rms > 1.0
    t_valid = np.where(over.any(1).numpy(), over.float().argmax(1).numpy() * 0.01, np.nan)
    cb, rb = cosr(grad_jo(cm, cost.x0_b), grad_jo(ct, cost.x0_b))
    cg, rg = cosr(grad_jo(cm, x0), grad_jo(ct, x0))
    Mm, Mt = tl_prop(step, x0, N_TLM), tl_prop(tstep, x0, N_TLM)
    tlm = (torch.linalg.matrix_norm(Mm - Mt) / torch.linalg.matrix_norm(Mt)).numpy()
    ftle = lambda M: torch.log(torch.linalg.matrix_norm(M, ord=2)) / (N_TLM * 0.01)   # noqa: E731
    df = pd.DataFrame({
        "truth": truth, "model": model, "ic_id": np.arange(n),
        "chi2": c_m[""], "chi2_fast": c_m["_fast"], "chi2_slow": c_m["_slow"], "chi2_true": c_t[""],
        "m": rms[:, 1:N_M + 1].mean(1).numpy(), "w": rms[:, 1:W + 1].mean(1).numpy(),
        "w_fast": rms_f[:, 1:W + 1].mean(1).numpy(), "w_slow": rms_s[:, 1:W + 1].mean(1).numpy(),
        "t_valid": t_valid, "cos_g_b": cb, "relg_b": rb, "cos_g_t": cg, "relg_t": rg,
        "tlm": tlm, "dftle40": (ftle(Mm) - ftle(Mt)).numpy()})
    OUT.mkdir(parents=True, exist_ok=True)
    f = OUT / f"{truth}_{model}.csv"
    df.to_csv(f, index=False)
    print(f"{truth} {model}: chi2 {df.chi2.mean():.3g} (truth model {df.chi2_true.mean():.3g}), w {df.w.mean():.3g}, "
          f"t_valid median {np.nanmedian(t_valid):.3g} TU, cos_g_b {df.cos_g_b.mean():.3g}, tlm {df.tlm.mean():.3g}"
          f" -> {f.relative_to(ROOT)}")


def ms(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return "·" if x.size == 0 else f"{x.mean():.3g} ± {x.std():.3g}"


def med(x):
    x = np.asarray(x, float)
    return f"{np.nanmedian(x):.3g}" + (f" (never: {int(np.isnan(x).sum())})" if np.isnan(x).any() else "")


def table():
    cols = [("chi2", "χ² at truth r_M", ms), ("chi2_fast", "r_M fast (x)", ms), ("chi2_slow", "r_M slow (X)", ms),
            ("chi2_true", "r (truth model)", ms), ("m", "m", ms), ("w", "w", ms), ("w_fast", "w fast", ms),
            ("w_slow", "w slow", ms), ("t_valid", "valid time (TU, median)", med),
            ("cos_g_b", "cos ∇J_o at x_b", ms), ("relg_b", "rel. err ∇J_o at x_b", ms),
            ("cos_g_t", "cos ∇J_o at x_t", ms), ("relg_t", "rel. err ∇J_o at x_t", ms),
            ("tlm", "TLM rel. err (40 steps)", ms), ("dftle40", "ΔFTLE 40 (model − truth)", ms)]
    lines = [f"# M10 grid {GRID} — DA badness of the estimation models ({SPLIT} split)", "",
             "Source: src/cl63_badness.py (definitions in its docstring). Every run starts from the true initial state "
             "x_t(0); errors vs the truth of the setting, / σ_o = 2 (m, w). χ² at truth r_M = 2 J_o(x_t(0)) / p "
             "(perfect model ≈ 1). Mean ± std over cases.", "",
             "| setting | truth | model | " + " | ".join(c[1] for c in cols) + " |",
             "|---|---|---|" + "---|" * len(cols)]
    for sc, t, m in PAIRS:
        f = OUT / f"{t}_{m}.csv"
        if not f.exists():
            lines.append(f"| {sc} | {t} | {m.upper()} | " + " | ".join("missing" for _ in cols) + " |")
            continue
        d = pd.read_csv(f)
        lines.append(f"| {sc} | {t} | {m.upper()} | " + " | ".join(fn(d[k]) for k, _, fn in cols) + " |")
    f = RES / "badness.md"
    f.write_text("\n".join(lines) + "\n")
    print(f"-> {f.relative_to(ROOT)}")


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(sys.argv[2], sys.argv[3])
    else:
        table()
