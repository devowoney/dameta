"""
M10 runner on the coupled L63: classical 4D-Var (GD, strong-Wolfe L-BFGS) and the rollout meta learners SR / UR.

    python src/cl63_run.py classical --model f1 --constraint strong --method lbfgs_wolfe --split test
    python src/cl63_run.py classical --model f1 --constraint weak --method gd --lr 0.01 --split val --n 100 --out <nc>
    python src/cl63_run.py meta --model f1 --constraint strong --kind sr --split test      # train (1000 / 200) + test

Weak constraint: Q = q I, q from tmp/data_cl63/q_chi2_seed42.json (or --q). GD lr: --lr or gd_lr_seed42.json.
Record (NetCDF, tmp/results/m10/<group>/<model>_<constraint>_<method>_<split>.nc):
    x0_iter (ic, k, var) iterates of the initial condition, J_iter (ic, k), cos_step_grad (ic, kstep) = cos(move, -g),
    cos_truth (ic, k) = cos(x_true(0) - x0^k, -grad_x0 J), g1_move (ic, kstep) = cos(move, -grad J_true),
    n_grad_evals (ic), grad_cum (ic, k), control_final (ic, ctrl); attrs: config, wall_s, q, lr.
Metrics are computed post hoc by src/cl63_report.py. Training uses train / val only; the truth enters SR's loss on
train cases and the selection on val cases (never test).
"""

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
import torch
import xarray as xr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from dameta.coupled.cl63 import VARS  # noqa: E402
from dameta.coupled.da import SEED, TRUTH_DIRS, DirRecorder, run_fourdvar_d, setup, subset  # noqa: E402
from dameta.coupled.rollout import RollConfig, Rollout, control_stats, run_rollout  # noqa: E402

RES = ROOT / "tmp/results/m10"
CKPT = ROOT / "tmp/meta/m10"
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
log = logging.getLogger("cl63")


def to_record(res: dict, P: dict, attrs: dict) -> xr.Dataset:
    nx = P["x0_b"].shape[1]
    ci = res["c_iter"]
    n, K1 = ci.shape[0], ci.shape[1]
    out = xr.Dataset(
        {"x0_iter": (("ic", "k", "var"), ci[:, :, :nx]), "J_iter": (("ic", "k"), res["J_iter"]),
         "cos_step_grad": (("ic", "kstep"), res["cos_step_grad"][:, :K1 - 1]),
         "cos_truth": (("ic", "k"), res["cos_truth"][:, :K1]), "g1_move": (("ic", "kstep"), res["g1_move"][:, :K1 - 1]),
         "n_grad_evals": (("ic",), res["n_grad_evals"]), "grad_cum": (("ic", "k"), res["grad_cum"][:, :K1]),
         "control_final": (("ic", "ctrl"), res["control_final"])},
        coords={"ic": P["ds"].ic.values, "k": np.arange(K1), "kstep": np.arange(1, K1), "var": VARS},
        attrs={**{k: (json.dumps(v) if isinstance(v, (dict, list)) else v) for k, v in attrs.items()},
               "wall_s": float(res["wall_s"]), "q": float(P["q"]) if P["weak"] else -1.0, "n_steps": int(res["n_steps"])})
    return out


def trim(res: dict) -> dict:
    """Cut the padded iteration axis at the last active iterate (GD / L-BFGS records stay small)."""
    K = int(res["n_steps"])
    out = dict(res)
    for key in ("c_iter", "J_iter", "grad_cum", "cos_truth"):
        out[key] = res[key][:, :K + 1]
    for key in ("cos_step_grad", "g1_move"):
        out[key] = res[key][:, :K]
    return out


def classical(a):
    q = a.q
    P = setup(a.model, a.constraint, a.split, a.n, q=q, data_dir=TRUTH_DIRS[a.truth])
    lr = a.lr
    if a.method == "gd" and lr is None:
        lr = json.loads((TRUTH_DIRS[a.truth] / f"gd_lr_seed{SEED}.json").read_text())[f"{a.model}/{a.constraint}"]
    lr = 1.0 if a.method == "lbfgs_wolfe" else float(lr)
    rec = DirRecorder(P) if not a.no_diag else None
    res = run_fourdvar_d(P["cost"], a.method, lr, a.max_iter, a.tol, on_step=rec)
    n = P["x0_b"].shape[0]
    if rec is not None:
        res.update(rec.arrays(a.max_iter, n))
        res["wall_s"] -= rec.time_s
    else:
        res["cos_truth"] = np.full((n, a.max_iter + 1), np.nan)
        res["g1_move"] = np.full((n, a.max_iter), np.nan)
    out = to_record(trim(res), P, {"config": vars(a), "lr": lr, "method": a.method})
    return out


def meta(a):
    torch.manual_seed(0)
    tr = setup(a.model, a.constraint, "train", a.n_train, q=a.q)
    va = setup(a.model, a.constraint, "val", 200 if a.n_val is None else a.n_val, q=a.q)
    weak = a.constraint == "weak"
    nx, n_obs = tr["x0_b"].shape[1], tr["ccfg"].n_obs
    sq = tr["ccfg"].sigma_q
    cm, cs = control_stats(tr["x0_b"], n_obs, sq, weak)
    d = cm.shape[0]
    cfg = RollConfig(loss="state" if a.kind == "sr" else "raw", epochs=a.epochs)
    lrn = Rollout(cfg, nx, d, cm, cs)

    def c0(P):
        n = P["x0_b"].shape[0]
        return P["cost"].pack(P["x0_b"].clone(), torch.zeros(n, n_obs - 1, nx) if weak else None)

    sup = cfg.loss == "state"
    t0 = time.perf_counter()
    hist = lrn.fit(lambda idx: subset(tr, idx), c0(tr), tr["x_true"][:, 0] if sup else None, va["cost"], c0(va),
                   va["x_true"][:, 0] if sup else None, log=lambda h: log.info("epoch %s", h))
    train_s = time.perf_counter() - t0
    CKPT.mkdir(parents=True, exist_ok=True)
    torch.save(lrn.state_dict(), CKPT / f"{a.model}_{a.constraint}_{a.kind}.pt")
    P = setup(a.model, a.constraint, a.split, a.n, q=a.q)
    res = run_rollout(P["cost"], lrn, P["x_true"][:, 0], P["truth_cost"])
    return to_record(res, P, {"config": vars(a), "method": a.kind, "train_history": hist, "train_s": train_s})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["classical", "meta"])
    ap.add_argument("--model", required=True)
    ap.add_argument("--truth", default="L1", choices=list(TRUTH_DIRS))   # data: L1 (OSE) | F1, F2 (OSSE, grid v4)
    ap.add_argument("--constraint", default="strong")
    ap.add_argument("--method", default="lbfgs_wolfe")
    ap.add_argument("--kind", default="sr")
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--q", type=float, default=None)
    ap.add_argument("--split", default="test")
    ap.add_argument("--n", type=int, default=None)
    ap.add_argument("--n_train", type=int, default=None)
    ap.add_argument("--n_val", type=int, default=None)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--max_iter", type=int, default=1000)
    ap.add_argument("--tol", type=float, default=1e-6)
    ap.add_argument("--no_diag", action="store_true")
    ap.add_argument("--group", default="main")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    torch.set_default_dtype(torch.float64)
    out = classical(a) if a.mode == "classical" else meta(a)
    name = a.method if a.mode == "classical" else a.kind
    path = Path(a.out) if a.out else RES / a.group / f"{a.model}_{a.constraint}_{name}_{a.split}.nc"
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_netcdf(path)
    jf = out.J_iter.values[:, -1]
    log.info("%s %s %s %s | median J_final %.3f | median grads %.0f | non-finite %d | wall %.1fs -> %s", a.mode,
             a.model, a.constraint, name, float(np.nanmedian(jf)), float(np.median(out.n_grad_evals)),
             int((~np.isfinite(jf)).sum()), out.attrs["wall_s"], path)


if __name__ == "__main__":
    main()
