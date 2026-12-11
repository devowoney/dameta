"""
M10 grid v4 = the M9 grid-v4 meta tables (memory/branches/m9-meta-4dv/blueprint_v4.md) on the coupled L63
(memory/branches/m10-coupled-l63/decisions.md, 2026-12-08). Same learners and recipes as src/run_meta_b.py with the M9
grid-v4 cell overrides (src/dameta/meta/m9_grid.py), on the coupled problem (coupled.da.setup, any state dimension):

    python src/cl63_v4.py pairs --truth F1 --model e1 --constraint weak        # teacher pairs (train 1000 + val 200)
    python src/cl63_v4.py cell  --truth F1 --model e1 --constraint weak --learner SI-xkg     # train -> 3 records

Learners (--learner):
    <S>-<input>  rollout (coupled.rollout, K = 20, 2 x 64 SiLU + emb(k), 30 epochs, batch 100, best epoch on 200 val):
                 S = SR (state loss, truth of the train cases) | SI (teacher imitation of the L-BFGS updates) | UR (raw J);
                 input = x | xk | xkg | xkgo (obs y + mask)
    DS-xkgo      Delta-S = SO-D: meta_b_direct.DirectDelta (2 x 64, obs y + mask + t/L), teacher pairs, logmean loss and
                 selection, 30 epochs, batch 64; inference backtrack safeguard, up to 1000 iterations
    DH-xkgo      Delta-H: the same network, inner chain K = 10, perf loss only (w_align 0, lambda_reg 0), 10 epochs x
                 episodes of 20 iterations on 100 cases, best epoch = q90 J(x^10) over 200 val; inference backtrack
    LG-L         LG-S-local = SLG-L: learned nx x nx interval tangent-linear operators (3 x 128), supervised by the GOOD
                 emulator's one-interval Jacobians (family surrogate: F1 / E1 / E1b -> E1, F2 / E2 / E2b -> E2),
                 sampled B-shaped controls (64 / case), 50 epochs; drives strong-Wolfe L-BFGS (forward runs only)
    teacher      strong-Wolfe L-BFGS on the exact gradient (reference, J*_T)
Every learner is trained once (seed 0) on the train split and scored on test (200), sel (200, Table-2 selection only)
and the first 200 train cases. Input standardisation = train first-guess statistics. No truth at inference.
Records tmp/results/m10v4/<truth>/<model>_<constraint>_<learner>_<split>.nc; checkpoints tmp/meta/m10v4/<truth>/.
Grid v5 (env M10_GRID=v5, pilot 2026-12-09): data GRID_DIRS["v5"] (obs x, X; per-model first guess and B; q re-tuned),
UR loss J(c^K) / J(c^0) per case; outputs tmp/results/m10v5/, tmp/meta/m10v5/.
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
from dameta.coupled.da import GRID, TRUTH_DIRS, build_step, run_fourdvar_d, setup, subset  # noqa: E402
from dameta.coupled.rollout import RollConfig, Rollout, control_stats, run_rollout  # noqa: E402
from dameta.meta.learned_gradient import (LearnedGradient, LGConfig, build_lg, collect_sampled_pairs,  # noqa: E402
                                          run_learned_gradient)
from dameta.meta.meta_a import teacher_updates  # noqa: E402
from dameta.meta.meta_b_direct import (DirectConfig, DirectDelta, build_direct, collect_delta_pairs,  # noqa: E402
                                       run_direct)
from dameta.meta.meta_b_free import FreeDeltaConfig, train_free_delta  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
log = logging.getLogger("cl63_v4")
SURROGATE = {"f1": "e1", "e1": "e1", "e1b": "e1", "f2": "e2", "e2": "e2", "e2b": "e2"}
LOSS = {"SR": "state", "SI": "teacher_iter", "UR": "raw" if GRID == "v4" else "raw_rel"}   # v5: UR J(c^K)/J(c^0)
N_TRAIN, N_VAL, N_EVAL, MAX_ITER, TOL = None, 200, 200, 1000, 1e-6


class Budget:
    """Full budgets (M9 grid v4) or the smoke budgets (--smoke: tiny, separate output folders)."""

    def __init__(self, smoke: bool):
        self.smoke = smoke
        self.n_train, self.n_val, self.n_eval = (40, 20, 20) if smoke else (N_TRAIN, N_VAL, N_EVAL)
        self.max_iter = 30 if smoke else MAX_ITER
        self.roll_epochs, self.ds_epochs, self.dh_epochs, self.dh_iters = (1, 1, 1, 3) if smoke else (30, 30, 10, 20)
        self.lg_epochs, self.lg_samples = (1, 4) if smoke else (50, 64)
        sfx = "_smoke" if smoke else ""
        self.res, self.meta = ROOT / f"tmp/results/m10{GRID}{sfx}", ROOT / f"tmp/meta/m10{GRID}{sfx}"


def prob(a, split, n):
    return setup(a.model, a.constraint, split, n, data_dir=TRUTH_DIRS[a.truth])


def c0(P):
    n, nx = P["x0_b"].shape
    return P["cost"].pack(P["x0_b"].clone(), torch.zeros(n, P["ccfg"].n_obs - 1, nx) if P["weak"] else None)


def teacher_runner(cost, x0_b, method, lr, max_iter=1000, tol=1e-6, on_step=None):
    """run_fourdvar signature for collect_delta_pairs (starts from cost.x0_b = x0_b; eta = 0)."""
    return run_fourdvar_d(cost, method, lr, max_iter, tol, on_step=on_step)


def pairs_path(a, B, split):
    return B.meta / "pairs" / f"{a.truth}_{a.model}_{a.constraint}_{split}.pt"


def get_pairs(a, B, split, P):
    """Teacher pairs (x^k, g^k, k, case, target) of the strong-Wolfe L-BFGS teacher on P (cached)."""
    f = pairs_path(a, B, split)
    return collect_delta_pairs(P["cost"], P["x0_b"], "lbfgs_wolfe", 1.0, B.max_iter, TOL, cache=str(f),
                               runner=teacher_runner)


# ---- records --------------------------------------------------------------------------------------------------------
def record(res: dict, P: dict, attrs: dict) -> xr.Dataset:
    n, nx = P["x0_b"].shape
    J = np.asarray(res["J_iter"])
    ch = np.nan_to_num(J[:, 1:], nan=-1.2345e300) != np.nan_to_num(J[:, :-1], nan=-1.2345e300)
    L = int(np.where(ch.any(0))[0].max()) + 2 if ch.any() else 1          # keep up to the last change of J
    cf = np.asarray(res["control_final"])
    data = {"J_iter": (("ic", "k"), J[:, :L]), "control_final": (("ic", "ctrl"), cf),
            "x0_a": (("ic", "var"), cf[:, :nx]),
            "n_grad_evals": (("ic",), np.asarray(res.get("n_grad_evals", np.zeros(n))).astype(np.int64)),
            "n_fwd_evals": (("ic",), np.asarray(res.get("n_fwd_evals", np.zeros(n))).astype(np.int64))}
    for key in ("grad_cum", "fwd_cum"):
        if key in res:
            v = np.asarray(res[key])
            v = np.concatenate([v, np.repeat(v[:, -1:], max(0, L - v.shape[1]), 1)], 1)[:, :L]
            data[key] = (("ic", "k"), v)
    return xr.Dataset(data, coords={"ic": P["ds"].ic.values, "k": np.arange(L), "var": VARS},
                      attrs={k: (json.dumps(v, default=float) if isinstance(v, (dict, list)) else v)
                             for k, v in {**attrs, "wall_s": float(res.get("wall_s", np.nan))}.items()})


# ---- learners -------------------------------------------------------------------------------------------------------
def train(a, B, tr, va):
    """Train the learner on (tr, va). Returns (kind, learner, info)."""
    nx, n_obs, weak = tr["x0_b"].shape[1], tr["ccfg"].n_obs, tr["weak"]
    cm, cs = control_stats(tr["x0_b"], n_obs, tr["ccfg"].sigma_q, weak)
    d = cm.shape[0]
    lr = a.learner
    t0 = time.perf_counter()
    lg_ = lambda h: log.info("epoch %s", {k: round(v, 5) if isinstance(v, float) else v for k, v in h.items()})  # noqa: E731
    if lr.split("-")[0] in LOSS:
        s, x = lr.split("-")
        cfg = RollConfig(loss=LOSS[s], use_grad=x in ("xkg", "xkgo"), use_k=x != "x", obs_input=x == "xkgo",
                         epochs=B.roll_epochs, seed=0)
        lrn = Rollout(cfg, nx, d, cm, cs, n_obs=n_obs)
        if s == "SR":
            yt, yv = tr["x_true"][:, 0], va["x_true"][:, 0]
        elif s == "SI":
            pt, pv = get_pairs(a, B, "train", tr), get_pairs(a, B, "val", va)
            yt = teacher_updates(pt, tr["x0_b"].shape[0], d, cfg.K)
            yv = teacher_updates(pv, va["x0_b"].shape[0], d, cfg.K)
            log.info("teacher updates: train %s (%d active), val %s", tuple(yt.shape),
                     int(torch.isfinite(yt).all(2).sum()), tuple(yv.shape))
        else:
            yt = yv = None
        hist = lrn.fit(lambda idx: subset(tr, idx), c0(tr), yt, va["cost"], c0(va), yv, log=lg_)
        return "roll", lrn, {"train_history": hist, "train_s": time.perf_counter() - t0}
    if lr in ("DS-xkgo", "DH-xkgo"):
        pt = get_pairs(a, B, "train", tr)
        if lr == "DS-xkgo":                                   # SO-D (_DE64 + obs_input, obs_feat y)
            dcfg = DirectConfig(hidden=64, n_layers=2, batch_size=64, train_loss="logmean", select="logmean",
                                epochs=B.ds_epochs, obs_input=True, obs_feat="y", seed=0)
            lrn = build_direct(d, dcfg, cm, cs, n_obs=n_obs, nx=nx)
            pv = get_pairs(a, B, "val", va)
            ptp, pvp = lrn.prepare_pairs(pt, tr["cost"]), lrn.prepare_pairs(pv, va["cost"])
            log.info("direct-delta teacher pairs: train %d, val %d", len(ptp["k"]), len(pvp["k"]))
            hist = lrn.fit(ptp, pvp, log=lg_)
        else:                                                 # DH-xkgo (_DF64, w_align 0, K 10, lambda_reg 0)
            ncfg = DirectConfig(hidden=64, n_layers=2, emb_dim=8, log_k=True, K=10, seed=0, obs_input=True)
            lrn = build_direct(d, ncfg, cm, cs, n_obs=n_obs, nx=nx)
            lrn.init_magnitude(lrn.prepare_pairs(pt, tr["cost"]))
            fcfg = FreeDeltaConfig(w_perf_delta=2.5, w_align=0.0, lambda_reg=0.0, meta_lr=1e-3, grad_clip_norm=1.0,
                                   n_epochs=B.dh_epochs, batch=100, episode_iters=B.dh_iters, train_seed=0,
                                   select_epoch=True, select_k=10, select_stat="q90")
            hist = train_free_delta(lrn, lambda idx: subset(tr, idx), tr["x0_b"], "lbfgs_wolfe", 1.0, fcfg,
                                    cost_val=va["cost"], x0_val=va["x0_b"], log=lg_)
        return "direct", lrn, {"train_history": hist, "train_s": time.perf_counter() - t0}
    if lr == "LG-L":                                          # SLG-L
        emu = build_step(SURROGATE[a.model])
        tr_e = setup(a.model, a.constraint, "train", B.n_train, data_dir=TRUTH_DIRS[a.truth], step=emu)
        va_e = setup(a.model, a.constraint, "val", B.n_val, data_dir=TRUTH_DIRS[a.truth], step=emu)
        lcfg = LGConfig(arch="adjoint", data="sampled", loss="jacobian", samples_per_case=B.lg_samples,
                        perturb_scales=[0.5, 1.0, 2.0], traj_stride=0, hidden=128, n_layers=3, lr=1e-3,
                        epochs=B.lg_epochs, batch_size=1024, seed=0)
        pt = collect_sampled_pairs(tr["cost"], tr_e["cost"], tr["x0_b"], "lbfgs_wolfe", 1.0, lcfg, B.max_iter, TOL)
        pv = collect_sampled_pairs(va["cost"], va_e["cost"], va["x0_b"], "lbfgs_wolfe", 1.0, lcfg, B.max_iter, TOL)
        lrn = build_lg(d, n_obs, lcfg, cm, cs, pt, nx=nx)
        log.info("learned-gradient pairs: train %d, val %d (surrogate %s)", len(pt["k"]), len(pv["k"]),
                 SURROGATE[a.model])
        hist = lrn.fit(pt, pv, weak=weak, log=lg_)
        return "lg", lrn, {"train_history": hist, "train_s": time.perf_counter() - t0, "surrogate": SURROGATE[a.model]}
    raise ValueError(lr)


def load(kind, sd):
    return {"roll": Rollout.from_state_dict, "direct": DirectDelta.from_state_dict,
            "lg": LearnedGradient.from_state_dict}[kind](sd)


def infer(kind, lrn, P, B) -> dict:
    cost, x0b = P["cost"], P["x0_b"]
    if kind == "teacher":
        return run_fourdvar_d(cost, "lbfgs_wolfe", 1.0, B.max_iter, TOL)
    if kind == "roll":
        return run_rollout(cost, lrn, P["x_true"][:, 0], P["truth_cost"])
    if kind == "direct":
        return run_direct(cost, x0b, lrn, max_iter=B.max_iter, tol=TOL, safeguard="backtrack")
    return run_learned_gradient(cost, x0b, lrn, "lbfgs_wolfe", 1.0, B.max_iter, TOL, diag_exact=False)


def cell(a, B):
    out = {s: B.res / a.truth / f"{a.model}_{a.constraint}_{a.learner}_{s}.nc" for s in ("test", "sel", "train")}
    info = {}
    if a.learner == "teacher":
        kind, lrn = "teacher", None
    else:
        ck = B.meta / a.truth / f"{a.model}_{a.constraint}_{a.learner}.pt"
        if ck.exists():                                      # restart after a crash: no retraining
            blob = torch.load(ck, weights_only=False)
            kind, lrn, info = blob["kind"], load(blob["kind"], blob["sd"]), blob["info"]
            log.info("loaded %s", ck)
        else:
            tr, va = prob(a, "train", B.n_train), prob(a, "val", B.n_val)
            kind, lrn, info = train(a, B, tr, va)
            ck.parent.mkdir(parents=True, exist_ok=True)
            torch.save({"kind": kind, "sd": lrn.state_dict(), "info": info}, ck)
    for split, f in out.items():
        P = prob(a, split, B.n_eval)
        res = infer(kind, lrn, P, B)
        ds = record(res, P, {"truth": a.truth, "model": a.model, "constraint": a.constraint, "learner": a.learner,
                             "split": split, "kind": kind, "q": float(P["q"]) if P["weak"] else -1.0,
                             "train_info": info})
        f.parent.mkdir(parents=True, exist_ok=True)
        ds.to_netcdf(f)
        jf = ds.J_iter.values[:, -1]
        log.info("%s %s | median J %.3f | non-finite %d | grads %.1f fwd %.1f | wall %.1fs -> %s", a.learner, split,
                 float(np.nanmedian(jf)), int((~np.isfinite(jf)).sum()), float(ds.n_grad_evals.mean()),
                 float(ds.n_fwd_evals.mean()), ds.attrs["wall_s"], f.relative_to(ROOT))


def pairs(a, B):
    for split, n in (("train", B.n_train), ("val", B.n_val)):
        P = prob(a, split, n)
        p = get_pairs(a, B, split, P)
        log.info("%s: %d teacher pairs from %d cases -> %s", split, len(p["k"]), P["x0_b"].shape[0],
                 pairs_path(a, B, split).relative_to(ROOT))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["pairs", "cell"])
    ap.add_argument("--truth", required=True, choices=list(TRUTH_DIRS))
    ap.add_argument("--model", required=True)
    ap.add_argument("--constraint", default="strong")
    ap.add_argument("--learner", default="teacher")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(0)
    B = Budget(a.smoke)
    {"pairs": pairs, "cell": cell}[a.mode](a, B)


if __name__ == "__main__":
    main()
