"""
Global minimum of the STRONG 4D-Var cost (x0 in R^3) per case, for the obs-gap test (pilot 2026-11-30): is the L-BFGS
analysis the global minimum, how many local minima exist, and where is the global minimum (vs truth, vs reference)?

Per case: J on a dense 3-D grid (n^3 points) over the box covering x_b, x_a, x_true (margin `--margin`, half-width at
least `--min-half`); grid local minima (26-neighbour) -> the `--top` lowest + x_a + x_true refined with scipy L-BFGS-B
(exact autograd gradient, no bounds); refined points merged within 1e-3.

    python src/global_min_4dv.py <result .nc> <out .json> [--n 61] [--top 30]
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import xarray as xr
from omegaconf import OmegaConf
from scipy.ndimage import minimum_filter
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from run_4dvar_v2 import setup_problem  # noqa: E402
from dameta.da import FourDVarCost  # noqa: E402

torch.set_default_dtype(torch.float64)


def case_cost(P, i, g):
    c = P["cost"]
    return FourDVarCost(c.step, P["y"][i:i + 1].expand(g, -1, -1), P["mask"], P["x0_b"][i:i + 1].expand(g, -1),
                        P["ccfg"], weak=False, b_inv=P["b_inv"][i:i + 1].expand(g, -1, -1))


@torch.no_grad()
def grid_j(P, i, axes, chunk=40000):
    pts = torch.tensor(np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3))
    out = []
    for s in range(0, len(pts), chunk):
        p = pts[s:s + chunk]
        out.append(case_cost(P, i, len(p))(p))
    return torch.cat(out).numpy().reshape([len(a) for a in axes])


def refine(P, i, x):
    c1 = case_cost(P, i, 1)

    def fg(v):
        xx = torch.tensor(v)[None].requires_grad_(True)
        j = c1(xx).sum()
        (g,) = torch.autograd.grad(j, xx)
        return float(j), g[0].numpy()

    r = minimize(fg, np.asarray(x, float), jac=True, method="L-BFGS-B",
                 options={"maxiter": 2000, "gtol": 1e-9, "ftol": 1e-14})
    return r.x, float(r.fun), float(np.linalg.norm(fg(r.x)[1]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("result")
    ap.add_argument("out")
    ap.add_argument("--n", type=int, default=61)
    ap.add_argument("--top", type=int, default=30)
    ap.add_argument("--margin", type=float, default=4.0)
    ap.add_argument("--min-half", type=float, default=6.0)
    a = ap.parse_args()
    ds = xr.load_dataset(a.result)
    cfg = json.loads(ds.attrs["config"])
    assert cfg["constraint"] == "strong"
    P = setup_problem(OmegaConf.create(cfg), cfg["split"], cfg.get("n_cases"))
    recs = []
    for i in range(len(ds.ic)):
        xb, xt, xa = P["x0_b"][i].numpy(), P["ds"].x_true.values[i, 0], ds.x0_a.values[i]
        pts = np.stack([xb, xt, xa])
        mid = 0.5 * (pts.min(0) + pts.max(0))
        half = np.maximum(0.5 * (pts.max(0) - pts.min(0)) + a.margin, a.min_half)
        axes = [np.linspace(mid[d] - half[d], mid[d] + half[d], a.n) for d in range(3)]
        J = grid_j(P, i, axes)
        locmin = (J == minimum_filter(J, size=3, mode="nearest"))
        idx = np.argwhere(locmin)
        idx = idx[np.argsort(J[tuple(idx.T)])][: a.top]
        starts = [np.array([axes[d][k[d]] for d in range(3)]) for k in idx] + [xa, xt]
        mins = []
        for s in starts:
            x, j, gn = refine(P, i, s)
            if not any(np.linalg.norm(x - m["x"]) < 1e-3 for m in mins):
                mins.append({"x": x, "J": j, "gnorm": gn})
        mins.sort(key=lambda m: m["J"])
        xg = mins[0]["x"]
        xa_ref, ja_ref, _ = refine(P, i, xa)                       # basin of the L-BFGS analysis
        with torch.no_grad():
            ja = float(case_cost(P, i, 1)(torch.tensor(xa)[None]))
        jt = float(case_cost(P, i, 1)(torch.tensor(xt)[None]).detach())
        recs.append({"ic": int(ds.ic.values[i]), "x_true": xt.tolist(), "x_b": xb.tolist(), "x_a": xa.tolist(),
                     "J_a": ja, "J_true": jt, "J_glob": mins[0]["J"], "x_glob": xg.tolist(),
                     "x_a_basin": xa_ref.tolist(), "J_a_basin": ja_ref,
                     "a_is_global": bool(np.linalg.norm(xa_ref - xg) < 1e-2),
                     "err_a": float(np.linalg.norm(xa - xt)), "err_glob": float(np.linalg.norm(xg - xt)),
                     "err_b": float(np.linalg.norm(xb - xt)), "n_min": len(mins),
                     "minima": [{"x": m["x"].tolist(), "J": m["J"], "gnorm": m["gnorm"],
                                 "err": float(np.linalg.norm(m["x"] - xt))} for m in mins],
                     "grid_min": float(J.min()), "box_half": half.tolist()})
        r = recs[-1]
        print(f"case {i}: n_min {r['n_min']}, J_a {ja:.3f} J_glob {r['J_glob']:.3f} global={r['a_is_global']} "
              f"err a {r['err_a']:.2f} glob {r['err_glob']:.2f} b {r['err_b']:.2f}", flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps({"result": a.result, "obs_every": int(P["ccfg"].obs_every),
                                       "model": cfg["model"], "cases": recs}, indent=1))
    print("wrote", a.out)


if __name__ == "__main__":
    main()
