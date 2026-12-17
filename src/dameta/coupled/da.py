"""
M10 4D-Var on the coupled L63 (generic state dimension nx = 6): registry, problem set-up, cost and classical loop.

Problem (decisions.md, same configuration as M8-R / M9): window 160 steps, obs every 40 (5 times), H = I, R = 4 I,
static truth-free B (6x6, train innovations) x b_infl 4, weak Q = q I (chi2-tuned, q per model), shared first guess.
Control: strong c = x0 [n, 6]; weak c = (x0, eta_1..4) [n, 6 + 6 * 4].

Files (data_dir = tmp/data_cl63):
    cl63_<split>_seed42.nc   x_true (ic, t, var) t = 0 .. L + F, x_true_past (ic, lag, var), y_obs, obs_mask, x0_b
    static_B_seed42.json     {"B": 6x6}
    q_chi2_seed42.json       {model: {"q": ...}}           (weak constraint)
    gd_lr_seed42.json        {"<model>/<constraint>": lr}  (GD learning rate, selected on val)
"""

import json
import os
import time
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import xarray as xr
from omegaconf import OmegaConf

from ..da.cost import CostConfig, FourDVarCost, window_trajectory
from ..da.reference_step import ReferenceStep
from .cl63 import NX, CL63Model, CL63Params, perturbed
from .emulator import CEmulator

ROOT = Path(__file__).resolve().parents[3]
REG_PATH = ROOT / "src/configs/cl63_models.yaml"
DATA_DIR = ROOT / "tmp/data_cl63"
# OSSE truths (M9-style grid v4, pilot 2026-12-08): truth = F1 / F2 generated, same seeds and recipe as L1
# Grid (env M10_GRID, default v4). v5 (pilot 2026-12-09): obs of x and X only; first guess = forecast of the problem's
# OWN estimation model (cl63_<split>_seed42_bg_<model>.nc); static B per model (static_B_seed42_bg_<model>.json);
# q re-tuned. Data: src/cl63_gen_data.py v5 <TRUTH>.
# v6 (pilot 2026-12-15): v5 problem with window 320 (obs x, X every 40, 9 times); weak Q = oracle Q_true = diag variance
# of the true model error per obs interval (q_true_seed42.json, train cases). Data: src/cl63_gen_data.py v6 <TRUTH>.
GRID = os.environ.get("M10_GRID", "v4")
GRID_DIRS = {"v4": {"L1": DATA_DIR, "F1": ROOT / "tmp/data_cl63_tF1", "F2": ROOT / "tmp/data_cl63_tF2"},
             "v5": {"L1": ROOT / "tmp/data_cl63v5", "F1": ROOT / "tmp/data_cl63v5_tF1",
                    "F2": ROOT / "tmp/data_cl63v5_tF2"},
             "v6": {"L1": ROOT / "tmp/data_cl63v6", "F1": ROOT / "tmp/data_cl63v6_tF1",
                    "F2": ROOT / "tmp/data_cl63v6_tF2"}}
TRUTH_DIRS = GRID_DIRS[GRID]
EMU_DIR = ROOT / "tmp/emulators_cl63"
SEED = 42


# ---- registry ---------------------------------------------------------------------------------------------------
def registry():
    return OmegaConf.load(REG_PATH)


def model_params(name: str, reg=None) -> CL63Params:
    reg = reg or registry()
    spec = reg.models[name]
    if spec.kind == "emulator":
        return model_params(spec.teacher, reg)
    return perturbed(CL63Params(**OmegaConf.to_container(reg.L1)), reg.direction, float(spec.eps))


def build_step(name: str, reg=None, emu_dir: Path = EMU_DIR, emu_file: Optional[str] = None):
    """One-step map of a rectangle model (emulators frozen). emu_file overrides the registry file (screen)."""
    reg = reg or registry()
    spec = reg.models[name]
    if spec.kind == "cl63":
        return CL63Model(model_params(name, reg)).step
    f = emu_file or spec.file
    if not f and (Path(emu_dir) / "selected.json").exists():          # screen pick (src/cl63_emulators.py select)
        f = json.loads((Path(emu_dir) / "selected.json").read_text()).get(name)
    assert f, f"emulator {name}: no file selected (cl63_models.yaml / selected.json)"
    return CEmulator.load(Path(emu_dir) / f"{f}.pt").step


# ---- cost -------------------------------------------------------------------------------------------------------
class CostD(FourDVarCost):
    """FourDVarCost with a state of dimension nx (= x0_b.shape[1]); same constructor (ReferenceStep re-instantiates
    it per case for the strong-Wolfe line search)."""

    @property
    def nx(self) -> int:
        return self.x0_b.shape[1]

    def pack(self, x0, eta=None):
        return torch.cat([x0, eta.flatten(1)], 1) if self.weak else x0

    def unpack(self, c):
        if not self.weak:
            return (c,)
        return c[:, :self.nx], c[:, self.nx:].reshape(c.shape[0], self.cfg.n_obs - 1, self.nx)


def truth_params(ds: xr.Dataset) -> CL63Params:
    """Parameters of the model that generated the data (stored in the attrs)."""
    import dataclasses
    return CL63Params(**{f.name: float(ds.attrs[f.name]) for f in dataclasses.fields(CL63Params)})


def load_split(split: str, n: Optional[int] = None, data_dir: Path = DATA_DIR) -> xr.Dataset:
    ds = xr.load_dataset(Path(data_dir) / f"cl63_{split}_seed{SEED}.nc")
    return ds.isel(ic=slice(0, n)) if n is not None else ds


def setup(model: str, constraint: str, split: str, n: Optional[int] = None, b_infl: float = 4.0, q: Optional[float] = None,
          data_dir: Path = DATA_DIR, step=None) -> dict:
    """Problem of `model` on `split`. q: weak-constraint Q variance (None = q_true file (v6, diagonal) or chi2 file)."""
    torch.set_default_dtype(torch.float64)
    ds = load_split(split, n, data_dir)
    bg = Path(data_dir) / f"cl63_{split}_seed{SEED}_bg_{model}.nc"             # grid v5: per-model first guess
    if bg.exists():
        xb = xr.load_dataset(bg).x0_b
        assert np.array_equal(xb.ic.values[:ds.sizes["ic"]], ds.ic.values), bg
        ds["x0_b"] = (("ic", "var"), xb.values[:ds.sizes["ic"]])
    bf = Path(data_dir) / f"static_B_seed{SEED}_bg_{model}.json"
    bf = bf if bf.exists() else Path(data_dir) / f"static_B_seed{SEED}.json"
    b = torch.tensor(json.loads(bf.read_text())["B"]) * b_infl
    nc = ds.sizes["ic"]
    b_inv = torch.linalg.inv(b).expand(nc, NX, NX).clone()
    weak = constraint == "weak"
    q_var = None
    qt = Path(data_dir) / f"q_true_seed{SEED}.json"                          # grid v6: oracle diagonal Q_true
    if weak and q is None and qt.exists():
        q_var = tuple(float(v) for v in json.loads(qt.read_text())[model]["q_var"])
        q = float(np.mean(q_var))                     # sigma_q^2 = mean variance: eta scaling / sampling only
    elif weak and q is None:
        q = float(json.loads((Path(data_dir) / f"q_chi2_seed{SEED}.json").read_text())[model]["q"])
    ccfg = CostConfig(window=int(ds.attrs["window"]), obs_every=int(ds.attrs["obs_every"]),
                      sigma_o2=float(ds.attrs["sigma_o2"]), sigma_q=float(np.sqrt(q)) if weak else 0.1, q_var=q_var)
    step = step or build_step(model)
    y = torch.tensor(ds.y_obs.values)
    mask = torch.tensor(ds.obs_mask.values)
    x0_b = torch.tensor(ds.x0_b.values)
    cost = CostD(step, y, mask, x0_b, ccfg, weak=weak, b_inv=b_inv)
    truth = CostD(CL63Model(truth_params(ds)).step, y, mask, x0_b, ccfg, weak=weak, b_inv=b_inv)
    return {"ds": ds, "ccfg": ccfg, "cost": cost, "truth_cost": truth, "x0_b": x0_b, "y": y, "mask": mask,
            "b_inv": b_inv, "weak": weak, "q": q, "x_true": torch.tensor(ds.x_true.values), "step": step}


def subset(P: dict, idx) -> CostD:
    c = P["cost"]
    return CostD(c.step, c.y[idx], c.mask, c.x0_b[idx], c.cfg, weak=c.weak, b_inv=c.b_inv[idx])


# ---- classical loop ---------------------------------------------------------------------------------------------
class DirRecorder:
    """Gradient-direction diagnostics at every iterate (reporting only, not counted):
        cos_truth[k] = cos(x_true(0) - x0^k, -grad_x0 J(c^k))     (the estimation-model gradient points to the truth?)
        g1_move[k]   = cos(c^{k+1} - c^k, -grad J_true(c^k))     (the move vs the true-model descent direction)
    J_true = same obs / B / Q with the truth model L1."""

    def __init__(self, P: dict):
        self.tc, self.xt = P["truth_cost"], P["x_true"][:, 0]
        self.ct, self.g1, self.prev, self.time_s = [], [], None, 0.0

    def __call__(self, k, c, g, active):
        t0 = time.perf_counter()
        nx = self.xt.shape[1]
        nan = torch.full((c.shape[0],), float("nan"), dtype=c.dtype)
        act = active.bool()
        cos = torch.nn.functional.cosine_similarity
        self.ct.append(torch.where(act, cos(self.xt - c[:, :nx], -g[:, :nx], dim=1), nan))
        if self.prev is not None:
            cp, gtp, ap = self.prev
            self.g1.append(torch.where(ap, cos(c - cp, -gtp, dim=1), nan))
        _, gt = self.tc.grad(c.detach())
        self.prev = (c.detach().clone(), gt, act)
        self.time_s += time.perf_counter() - t0

    def arrays(self, K: int, n: int) -> dict:
        def pad(lst, L):
            a = torch.stack(lst, 1).numpy() if lst else np.zeros((n, 0))
            return np.concatenate([a, np.full((n, L - a.shape[1]), np.nan)], 1)[:, :L]
        return {"cos_truth": pad(self.ct, K + 1), "g1_move": pad(self.g1, K)}


def run_fourdvar_d(cost: CostD, method: str, lr: float, max_iter: int = 1000, tol: float = 1e-6, on_step=None,
                   c_init: Optional[torch.Tensor] = None) -> dict:
    """Generic copy of dameta.da.fourdvar.run_fourdvar (state dimension nx; full control iterates stored).
    c_init: packed starting control (default: the first guess x0_b, eta = 0)."""
    n, nx = cost.x0_b.shape
    eta0 = torch.zeros(n, cost.cfg.n_obs - 1, nx) if cost.weak else None
    c = (cost.pack(cost.x0_b.clone(), eta0) if c_init is None else c_init).detach().clone()
    teacher = ReferenceStep(c, method=method, lr=lr, cost=cost if method == "lbfgs_wolfe" else None)
    outer, grad_hist = torch.zeros(n, dtype=torch.long), [torch.zeros(n, dtype=torch.long)]
    active = torch.ones(n, dtype=c.dtype)
    n_evals = torch.zeros(n, dtype=torch.long)
    c_hist, j_hist, cos_hist = [c.clone()], [], []
    t0, j_prev = time.perf_counter(), None
    t_hist = [0.0]                                           # wall-clock (s) at which iterate k exists (timing runs)
    for _ in range(max_iter):
        j, g = cost.grad(c)
        n_evals += active.long()
        outer += (active.bool() & ~teacher.is_free(c)).long()
        j_hist.append(j.clone() if j_prev is None else torch.where(active.bool(), j, j_hist[-1]))
        if j_prev is not None:
            rel = (j_prev - j).abs() / j_prev.abs().clamp_min(1e-300)
            done = active.bool() & ((rel < tol) | ~torch.isfinite(j))
            active = active * (~done).to(c.dtype)
        if active.sum() == 0:
            break
        if on_step is not None:
            on_step(len(c_hist) - 1, c, g, active)
        with torch.no_grad():
            f = teacher(c, g, active, j=j)
        grad_hist.append(outer + teacher.n_ls)
        cos_hist.append(torch.nn.functional.cosine_similarity(-f, -g, dim=1))
        c = c - f
        c_hist.append(c.clone())
        t_hist.append(time.perf_counter() - t0)
        j_prev = j
    wall = time.perf_counter() - t0
    with torch.no_grad():
        j_hist.append(cost(*cost.unpack(c)))
    k_run = len(c_hist) - 1
    pad = max_iter - k_run
    ci = torch.stack(c_hist, 1)
    ci = torch.cat([ci, ci[:, -1:].expand(n, pad, ci.shape[2])], 1) if pad > 0 else ci
    ji = torch.stack(j_hist[:k_run + 1], 1)
    ji = torch.cat([ji, ji[:, -1:].expand(n, pad)], 1) if pad > 0 else ji
    cs = torch.stack(cos_hist, 1) if cos_hist else torch.zeros(n, 0)
    cs = torch.cat([cs, torch.full((n, max_iter - cs.shape[1]), float("nan"))], 1)
    h = torch.stack(grad_hist, 1)
    gc = torch.cat([h, h[:, -1:].expand(-1, max_iter + 1 - h.shape[1])], 1)
    return {"c_iter": ci.numpy(), "J_iter": ji.numpy(), "cos_step_grad": cs.numpy(), "n_grad_evals": n_evals.numpy(),
            "grad_cum": gc.numpy(), "control_final": c.numpy(), "wall_s": wall, "n_steps": k_run,
            "t_iter": np.array(t_hist + [t_hist[-1]] * pad)}


@torch.no_grad()
def analysis_trajectory(step, c: torch.Tensor, cost: CostD, n_after: int) -> torch.Tensor:
    """Window trajectory of the analysis (eta included if weak), then a free forecast of n_after steps from the
    end of the window: [n, L + 1 + n_after, nx] for t = 0 .. L + n_after."""
    parts = cost.unpack(c)
    win = window_trajectory(step, parts[0], cost.cfg, parts[1] if cost.weak else None)
    u, fc = win[:, -1], []
    for _ in range(n_after):
        u = step(u)
        fc.append(u)
    return torch.cat([win, torch.stack(fc, 1)], 1) if fc else win
