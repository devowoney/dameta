"""
M10 data on the coupled slow-fast L63 (branch m10-coupled-l63; memory/branches/m10-coupled-l63/decisions.md).

    python src/cl63_gen_data.py check     # model check: L1 / F1 / F2 boundedness, climatology, Lyapunov spectrum,
                                          # autocorrelation times (fast x vs slow X) -> tmp/results/m10/model_check.{json,md}
    python src/cl63_gen_data.py data [TRUTH] [SPLITS]
                                          # truth + obs + first guess, static B -> TRUTH_DIRS[TRUTH] (L1: tmp/data_cl63/,
                                          # F1 / F2: tmp/data_cl63_tF1/, tmp/data_cl63_tF2/ = OSSE truths, grid v4);
                                          # SPLITS comma list (default all: train, val, test, sel)
    python src/cl63_gen_data.py v5 [TRUTH]    # grid v5 (2026-12-09): obs x, X only; per-model first guess + B
                                          # -> tmp/data_cl63v5{,_tF1,_tF2}/ (data_v5)
    python src/cl63_gen_data.py v6 [TRUTH]    # grid v6 (2026-12-15): v5 data, window 320, oracle Q_true per model
                                          # -> tmp/data_cl63v6{,_tF1,_tF2}/ (data_v6)

Data (truth L1, float64, one file per split, cl63_<split>_seed42.nc):
    x_true (ic, t, var)       t = 0 .. L + F (L = 160 window, F = 1000 forecast)
    x_true_past (ic, lag, var) lag = 0 .. 1000 (truth before t0; lag 0 = t0)
    y_obs (ic, t_obs, var)    t_obs = 0, 40, ..., 160; y = x_true + N(0, 4 I)
    obs_mask (t_obs, var)     all True (H = I)
    x0_b (ic, var)            first guess = TRUTH-model forecast of 50 steps from x_true(t0 - 55) + (0, N(0, 2 I3)): timing
                              error (fast, as M8-R) + slow perturbation, shared by every model
static_B_seed42.json: B = E[d d^T] - R, d = y_0 - x0_b over the TRAIN cases (truth-free), eigenvalues floored at
1 % of tr(B) / 6.
sel split (grid v4, 2026-12-08): 200 more cases, used only to select the Table-2 rollout row. The split seeds come from
SeedSequence(42).spawn by the index of the split, so adding "sel" last leaves train / val / test unchanged. OSSE truths
F1 / F2: the same recipe and seeds with the truth model's parameters (first guess = truth-model forecast, as for L1).
"""

import json
import sys
from pathlib import Path

import numpy as np
import torch
import xarray as xr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from dameta.coupled.cl63 import NX, VARS, CL63Model, rollout_nograd  # noqa: E402
from dameta.coupled.da import SEED, TRUTH_DIRS, model_params  # noqa: E402

WINDOW, FORECAST, OBS_EVERY, SIGMA_O2 = 160, 1000, 40, 4.0
HISTORY, SPINUP, TAU_B, SHIFT, FG_VAR = 1000, 5000, 50, 5, 2.0
N_IC = {"train": 1000, "val": 200, "test": 200, "sel": 200}
OUT = ROOT / "tmp/results/m10"


def split_seed(split: str) -> int:
    ss = np.random.SeedSequence(SEED).spawn(len(N_IC))
    return int(ss[list(N_IC).index(split)].generate_state(1)[0])


def spunup(model, n, gen):
    centre = torch.tensor([0.0, 0.0, 25.0, 0.0, 0.0, 25.0])
    return model.final_state(centre + 10.0 * torch.randn(n, NX, generator=gen), SPINUP)


@torch.no_grad()
def make_split(split: str, truth: str = "L1") -> xr.Dataset:
    return _make_split(split, truth)[1]


@torch.no_grad()
def _make_split(split: str, truth: str = "L1"):
    """(start of the first-guess forecast = x_true(t0 - TAU_B - SHIFT) + perturbation, dataset)."""
    torch.set_default_dtype(torch.float64)
    gen = torch.Generator().manual_seed(split_seed(split))
    model = CL63Model(model_params(truth.lower()))
    n = N_IC[split]
    past = rollout_nograd(model.step, spunup(model, n, gen), HISTORY)             # t0 - HISTORY .. t0
    x_true = rollout_nograd(model.step, past[:, -1], WINDOW + FORECAST)
    t_obs = np.arange(0, WINDOW + 1, OBS_EVERY)
    y = x_true[:, t_obs] + np.sqrt(SIGMA_O2) * torch.randn(n, len(t_obs), NX, generator=gen)
    pert = np.sqrt(FG_VAR) * torch.randn(n, NX, generator=gen)
    pert[:, :3] = 0.0                       # fast: pure timing error (as M8-R); slow: perturbation (decisions.md)
    start = past[:, -1 - TAU_B - SHIFT] + pert
    x0_b = model.final_state(start, TAU_B)
    nt = WINDOW + FORECAST
    return start, xr.Dataset(
        {"x_true": (("ic", "t", "var"), x_true.numpy()), "x_true_past": (("ic", "lag", "var"), past.flip(1).numpy()),
         "y_obs": (("ic", "t_obs", "var"), y.numpy()), "obs_mask": (("t_obs", "var"), np.ones((len(t_obs), NX), bool)),
         "x0_b": (("ic", "var"), x0_b.numpy())},
        coords={"ic": np.arange(n), "t": np.arange(nt + 1), "lag": np.arange(HISTORY + 1), "t_obs": t_obs, "var": VARS},
        attrs={**model.params.to_dict(), "window": WINDOW, "forecast": FORECAST, "obs_every": OBS_EVERY,
               "sigma_o2": SIGMA_O2, "history": HISTORY, "tau_b": TAU_B, "time_shift": SHIFT, "fg_var": FG_VAR,
               "split": split, "seed": SEED, "truth": truth, "dataset": "CL63 (M10)"})


V5_OBS = ("x", "X")                                  # grid v5 (pilot 2026-12-09): first variable of each subsystem
V5_MODELS = {"L1": ["f1", "f2", "e1", "e2", "e1b", "e2b"], "F1": ["f1", "e1", "e1b"], "F2": ["f2", "e2", "e2b"]}


@torch.no_grad()
def data_v5(truth: str = "L1"):
    """Grid v5 data from the v4 recipe (pilot 2026-12-09), into GRID_DIRS["v5"][truth]:
    cl63_<split>_seed42.nc          v4 truth / obs (regenerated, checked bit-identical to the v4 file), obs_mask = x, X
                                    only (y_obs keeps all 6 values: the unobserved ones are never used by the DA);
                                    x0_b = the v4 (truth-model) first guess, kept for reference only
    cl63_<split>_seed42_bg_<m>.nc   x0_b of estimation model m = m's forecast of TAU_B steps from the SAME perturbed
                                    start x_true(t0 - 55) + (0, N(0, 2 I3)) as v4 (first guess from the analysis model)
    static_B_seed42_bg_<m>.json     B = E[d d^T] - R, d = y_0(all 6, virtual full obs of the TRAIN cases, B only)
                                    - x0_b^m, eig floor 1 % of tr(B) / 6 (v4 rule, per model)"""
    from dameta.coupled.da import GRID_DIRS, build_step
    torch.set_default_dtype(torch.float64)
    src, dst = GRID_DIRS["v4"][truth], GRID_DIRS["v5"][truth]
    dst.mkdir(parents=True, exist_ok=True)
    steps = {m: build_step(m) for m in V5_MODELS[truth]}
    for split in N_IC:
        start, ds = _make_split(split, truth)
        v4 = xr.load_dataset(src / f"cl63_{split}_seed{SEED}.nc")
        same = all(np.array_equal(v4[v].values, ds[v].values) for v in ("x_true", "y_obs", "x0_b"))
        assert same, f"{truth} {split}: regenerated data differ from the v4 file"
        ds["obs_mask"] = (("t_obs", "var"), np.repeat(np.isin(VARS, V5_OBS)[None], ds.sizes["t_obs"], 0))
        ds.attrs.update({"grid": "v5", "obs_vars": ",".join(V5_OBS)})
        ds.to_netcdf(dst / f"cl63_{split}_seed{SEED}.nc")
        xt0 = ds.x_true.values[:, 0]
        for m, step in steps.items():
            x0_b = rollout_nograd(step, start, TAU_B)[:, -1].numpy()
            assert np.isfinite(x0_b).all() and np.abs(x0_b).max() < 1e3, f"{m} {split}: first guess blew up"
            xr.Dataset({"x0_b": (("ic", "var"), x0_b)}, coords={"ic": ds.ic.values, "var": VARS},
                       attrs={"model": m, "truth": truth, "tau_b": TAU_B, "rule": "estimation-model forecast"}
                       ).to_netcdf(dst / f"cl63_{split}_seed{SEED}_bg_{m}.nc")
            e = x0_b - xt0
            print(f"{truth} {split} {m}: fg error RMS fast {np.sqrt((e[:, :3] ** 2).mean()):.3f} "
                  f"slow {np.sqrt((e[:, 3:] ** 2).mean()):.3f}")
            if split == "train":
                d = ds.y_obs.values[:, 0] - x0_b
                b = d.T @ d / len(d) - SIGMA_O2 * np.eye(NX)
                w, v = np.linalg.eigh(b)
                w = np.maximum(w, 0.01 * np.trace(b) / NX)
                b = (v * w) @ v.T
                (dst / f"static_B_seed{SEED}_bg_{m}.json").write_text(json.dumps(
                    {"B": b.tolist(), "eig": w.tolist(), "model": m,
                     "rule": "E[d d^T] - R, d = virtual full obs y_0 - x0_b(model) over the train cases, eig floor 1 %"},
                    indent=1))
                print(f"{truth} {m} static B diag", np.round(np.diag(b), 3).tolist())


V6_WINDOW, V6_N_Q = 320, 200        # grid v6 window; Q_true from the first 200 train cases (= the v6 meta train set)


@torch.no_grad()
def data_v6(truth: str = "L1"):
    """Grid v6 data (pilot 2026-12-15) from the grid v5 files, into GRID_DIRS["v6"][truth]:
    cl63_<split>_seed42.nc          v5 truth (x_true to t = 1160 = 320 + 840 forecast steps), window 320, obs of x, X at
                                    t = 0, 40, .., 320 (9 times): y_obs at t <= 160 = the v5 values (bit-identical), t = 200
                                    .. 320 = x_true + N(0, 4 I) from a new generator per split (SeedSequence([42, 6, split]))
    cl63_<split>_seed42_bg_<m>.nc   copied from v5 (first guess at t0 does not depend on the window)
    static_B_seed42_bg_<m>.json     copied from v5
    q_true_seed42.json              {m: {"q_var": [6], "eta_rms"}} for every model with model error: oracle diagonal Q =
                                    mean over cases and intervals of eta_true^2, eta_true,i = x_t(t_i) - M_m^40(x_t(t_{i-1})),
                                    i = 1 .. 8, first V6_N_Q TRAIN cases (as cl63_v5_weak_sweep.q_true; L320 grid used the
                                    test cases themselves)"""
    import shutil
    from dameta.coupled.da import GRID_DIRS, build_step
    torch.set_default_dtype(torch.float64)
    src, dst = GRID_DIRS["v5"][truth], GRID_DIRS["v6"][truth]
    dst.mkdir(parents=True, exist_ok=True)
    t_obs = np.arange(0, V6_WINDOW + 1, OBS_EVERY)
    for split in N_IC:
        v5 = xr.load_dataset(src / f"cl63_{split}_seed{SEED}.nc")
        xt = v5.x_true.values
        assert xt.shape[1] >= V6_WINDOW + 500 + 1, "forecast too short for the v6 window"
        rng = np.random.default_rng(np.random.SeedSequence([SEED, 6, list(N_IC).index(split)]))
        new = t_obs[t_obs > WINDOW]
        y = np.concatenate([v5.y_obs.values, xt[:, new] + np.sqrt(SIGMA_O2) * rng.standard_normal(
            (len(xt), len(new), NX))], 1)
        mask = np.repeat(np.isin(VARS, V5_OBS)[None], len(t_obs), 0)
        ds = v5.drop_vars(["y_obs", "obs_mask", "t_obs"]).assign_coords(t_obs=t_obs)
        ds["y_obs"] = (("ic", "t_obs", "var"), y)
        ds["obs_mask"] = (("t_obs", "var"), mask)
        ds.attrs.update({"grid": "v6", "window": V6_WINDOW, "forecast": int(xt.shape[1] - 1 - V6_WINDOW)})
        assert np.array_equal(ds.y_obs.values[:, :len(v5.t_obs)], v5.y_obs.values)
        ds.to_netcdf(dst / f"cl63_{split}_seed{SEED}.nc")
        for f in src.glob(f"cl63_{split}_seed{SEED}_bg_*.nc"):
            shutil.copy2(f, dst / f.name)
        print(f"{truth} {split}: window {V6_WINDOW}, t_obs {t_obs.tolist()}")
    for f in src.glob(f"static_B_seed{SEED}_bg_*.json"):
        shutil.copy2(f, dst / f.name)
    xt = torch.tensor(xr.load_dataset(dst / f"cl63_train_seed{SEED}.nc").x_true.values[:V6_N_Q])
    qt = {}
    for m in V5_MODELS[truth]:
        if m == truth.lower():                              # perfect model: eta_true = 0, no weak problem
            continue
        step, eta = build_step(m), []
        for t in t_obs[1:]:
            u = xt[:, t - OBS_EVERY]
            for _ in range(OBS_EVERY):
                u = step(u)
            eta.append(xt[:, t] - u)
        eta = torch.stack(eta, 1)
        qt[m] = {"q_var": eta.pow(2).mean((0, 1)).tolist(), "eta_rms": float(eta.pow(2).mean().sqrt()),
                 "rule": f"diag mean eta_true^2 per obs interval ({OBS_EVERY} steps), first {V6_N_Q} train cases"}
        print(f"{truth} {m}: Q_true diag", np.round(qt[m]["q_var"], 4).tolist(), f"eta RMS {qt[m]['eta_rms']:.3f}")
    (dst / f"q_true_seed{SEED}.json").write_text(json.dumps(qt, indent=1))


def data(truth: str = "L1", splits=None):
    data_dir = TRUTH_DIRS[truth]
    data_dir.mkdir(parents=True, exist_ok=True)
    for split in splits or N_IC:
        f = data_dir / f"cl63_{split}_seed{SEED}.nc"
        ds = make_split(split, truth)
        if f.exists():                      # never overwrite: check reproducibility instead
            old = xr.load_dataset(f)
            same = all(np.array_equal(old[v].values, ds[v].values) for v in ("x_true", "y_obs", "x0_b"))
            print(f"{split}: exists, regenerated identical = {same}")
            continue
        ds.to_netcdf(f)
        e = ds.x0_b.values - ds.x_true.values[:, 0]
        print(f"{split}: {ds.sizes['ic']} cases | fg error RMS fast {np.sqrt((e[:, :3] ** 2).mean()):.3f} "
              f"slow {np.sqrt((e[:, 3:] ** 2).mean()):.3f}")
        if split == "train":
            d = ds.y_obs.values[:, 0] - ds.x0_b.values
            b = d.T @ d / len(d) - SIGMA_O2 * np.eye(NX)
            w, v = np.linalg.eigh(b)
            w = np.maximum(w, 0.01 * np.trace(b) / NX)
            b = (v * w) @ v.T
            (data_dir / f"static_B_seed{SEED}.json").write_text(json.dumps(
                {"B": b.tolist(), "eig": w.tolist(), "rule": "E[d d^T] - R over train t0 innovations, eig floor 1 %"},
                indent=1))
            print("static B diag", np.round(np.diag(b), 3).tolist())


def lyapunov(step, u0, n_steps, n_skip=2000):
    """Spectrum by the forward QR method on the exact RK4 Jacobian (autodiff), one trajectory."""
    u = u0.clone()
    for _ in range(n_skip):
        u = step(u)
    Q, acc = torch.eye(NX), torch.zeros(NX)
    for t in range(n_steps):
        J = torch.func.jacrev(step)(u)
        Q, R = torch.linalg.qr(J @ Q)
        s = torch.sign(torch.diagonal(R))
        Q, acc = Q * s, acc + torch.log(torch.diagonal(R).abs())
        u = step(u)
    return (acc / (n_steps * 0.01)).tolist()


def acf_time(x: np.ndarray, dt: float) -> float:
    """e-folding time of the autocorrelation of a long scalar series."""
    x = x - x.mean()
    f = np.fft.rfft(x, 2 * len(x))
    ac = np.fft.irfft(f * np.conj(f))[:len(x)]
    ac = ac / ac[0]
    k = np.argmax(ac < np.exp(-1))
    return float(k * dt)


@torch.no_grad()
def check():
    torch.set_default_dtype(torch.float64)
    OUT.mkdir(parents=True, exist_ok=True)
    res = {}
    gen = torch.Generator().manual_seed(0)
    for name in ("l1", "f1", "f2"):
        m = CL63Model(model_params(name))
        u0 = spunup(m, 20, gen)
        traj = rollout_nograd(m.step, u0, 50000, every=1)                    # 20 x 500 TU
        fin = bool(torch.isfinite(traj).all()) and float(traj.abs().max()) < 1e3
        flat = traj.reshape(-1, NX).numpy()
        with torch.enable_grad():
            lam = lyapunov(m.step, u0[0], 20000)
        res[name] = {"params": m.params.to_dict(), "bounded": fin, "mean": flat.mean(0).tolist(),
                     "std": flat.std(0).tolist(), "max_abs": float(np.abs(flat).max()),
                     "lyapunov": lam, "acf_x": acf_time(traj[0, :, 0].numpy(), 0.01),
                     "acf_X": acf_time(traj[0, :, 3].numpy(), 0.01),
                     "acf_z": acf_time(traj[0, :, 2].numpy(), 0.01), "acf_Z": acf_time(traj[0, :, 5].numpy(), 0.01),
                     "frac_X_pos": float((flat[:, 3] > 0).mean())}
        print(name, json.dumps({k: v for k, v in res[name].items() if k != "params"}))
    (OUT / "model_check.json").write_text(json.dumps(res, indent=1))
    md = ["# M10 coupled L63 — model check (20 trajectories x 500 TU after 50 TU spin-up)", "",
          "| model | bounded | std (x y z X Y Z) | Lyapunov spectrum (1/TU) | e-fold ACF x / X | ACF z / Z |",
          "|---|---|---|---|---|---|"]
    for k, r in res.items():
        md.append(f"| {k.upper()} | {r['bounded']} | {' '.join(f'{v:.2f}' for v in r['std'])} | "
                  f"{' '.join(f'{v:.3f}' for v in r['lyapunov'])} | {r['acf_x']:.2f} / {r['acf_X']:.2f} | "
                  f"{r['acf_z']:.2f} / {r['acf_Z']:.2f} |")
    (OUT / "model_check.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    if sys.argv[1] == "data":
        data(sys.argv[2] if len(sys.argv) > 2 else "L1", sys.argv[3].split(",") if len(sys.argv) > 3 else None)
    elif sys.argv[1] == "v5":
        data_v5(sys.argv[2] if len(sys.argv) > 2 else "L1")
    elif sys.argv[1] == "v6":
        data_v6(sys.argv[2] if len(sys.argv) > 2 else "L1")
    else:
        check()
