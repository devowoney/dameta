"""
M9 physical consistency of the analysed initial condition, DYNAMICAL diagnostics (pilot 2026-12-06, items 1-3), post-hoc
on the stored records (no new optimization run; the analysed ICs are re-integrated). Notation as in report_m9_phys.py:
x0_a analysis, x_t(t) truth, e(t) = x_a(t) - x_t(t), x_a(t) = M_est^t(x0_a) (estimation model = the 4D-Var model).

  1  COVARIANT LYAPUNOV DECOMPOSITION of the analysis error, in the TRUTH dynamics (truth parameters of the data).
     At the truth state x_t(t): u = unstable CLV (1st backward Lyapunov vector: forward QR along the truth from the
     past), f^ = neutral CLV (flow direction f(x_t)/|f(x_t)|), s = stable CLV (last forward Lyapunov vector: backward QR
     with the transposed Jacobians along the truth future). e = a_u u + a_0 f^ + a_s s (unit vectors, 3 x 3 solve).
     |a_s| = the off-attractor ("unbalanced", fast-decaying) part of the error; a_u = growing part; a_0 = along-flow
     (timing) part. s_share = a_s^2 / (a_u^2 + a_0^2 + a_s^2). Tracked at t = 0, 10, 20, 40, 160 steps along the analysed
     trajectory (linear decomposition: meaningful while |e(t)| stays small).
     Past: the stored truth history (105 steps, lag 0 = t0) preceded by a 500-step proxy past (truth-attractor cloud
     trajectory ending next to x_t(-105), re-integrated; backward L63 integration blows up); future: the
     stored truth (660 steps). Jacobians of the discrete RK4 map by autodiff.
  2  RELAXATION to the attractor: x_a(t) integrated with the ESTIMATION model over window + forecast (660 steps).
     D_est(t) / D_true(t) = distance to the estimation- / truth-model attractor cloud (report_m9_phys.py clouds);
     t_relax = first step with D_est <= TAU (within the window, 160 steps; else "not relaxed"); max D_est over the window;
     blown = trajectory non-finite or |x| > 1e3 within the 660 steps (later steps set to NaN).
  3  INITIALIZATION SHOCK, in the estimation model, along x_a(t) at t = 0, 10, 40, 160: effective tendency
     f_M(x) = (M_est(x) - x) / dt compared with the tendency at the nearest estimation-attractor point x_nn:
     rel. tendency anomaly r_f = |f_M(x) - f_M(x_nn)| / |f_M(x_nn)|; energy-rate anomaly dE = x.f_M(x) - x_nn.f_M(x_nn),
     E = |x|^2 / 2. An unbalanced state has abnormal tendencies / energy change at t0 that vanish once it has relaxed.
  Reference rows: first guess and true state (both integrated with the estimation model). Weak constraint: x0_a only,
  integrated without model error (eta not used). Diverged records (non-finite final J or x0_a) left out and counted.

Usage (project root):
  python src/report_m9_phys_dyn.py run <osse|ose> <framework key> [test]   -> tmp/results/m9/phys_dyn/<scope>_<fw>*.csv
  python src/report_m9_phys_dyn.py tables [all|strong|weak] [test]         -> tmp/results/m9/m9_physdyn_frameworks<OBS>[_con].md
  Framework keys / groups: GROUPS of report_m9_phys.py (7 groups).
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parent))
from report_m9_phys import (CLASSICAL, ESCAPE, FRAMEWORKS, GROUPS, ORDER, RES, STRIDE, T_ATT, Attractor, attractor,  # noqa: E402
                            geometry, label, ms, select, truth_data, truth_params)
from dameta.dynamics import L63Model  # noqa: E402
from scipy.spatial import cKDTree  # noqa: E402
from dameta.dynamics.models import build_model, load_registry  # noqa: E402
from m9_lists import OBS, PAT, grp  # noqa: E402
from report_m9_summary import SUMMARY_CELLS, teacher  # noqa: E402

torch.set_default_dtype(torch.float64)
OUT = RES / "phys_dyn"
EXTRA = 500                                   # proxy-past steps before the stored history (total past 6.05 TU)
WIN, FC = 160, 660                            # window end, forecast end (steps)
CLV_T = (0, 10, 20, 40, 160)                  # CLV decomposition times (need >= 500 future steps: ok up to 160)
D_T = (0, 5, 10, 20, 40, 80, 160, 360, 660)   # distance-to-attractor times
SHOCK_T = (0, 10, 40, 160)
TAU = 0.1                                     # relaxed when D_est <= TAU (~4x the cloud sampling floor 0.025)


# ---- 1: covariant Lyapunov vectors along the truth ------------------------------------------------------------------------
def _angle_cos(a, b):
    return np.abs(np.einsum("ni,ni->n", a, b)) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))


@torch.no_grad()
def _qr_pass(J, idx, Q0, store, transpose=False):
    """QR iteration over the Jacobians J[:, t] for t in idx (in that order); returns {t: Q at t} for t in store and the
    log|diag R| sum. Forward (transpose False): Q <- qr(J_t Q), stored AFTER the step at t + 1. Backward (transpose
    True): Q <- qr(J_t^T Q), stored at t."""
    Q, out, logr = Q0, {}, []
    for t in idx:
        A = J[:, t].transpose(1, 2) if transpose else J[:, t]
        Q, R = torch.linalg.qr(A @ Q)
        logr.append(torch.log(torch.abs(torch.diagonal(R, dim1=1, dim2=2))))
        key = t if transpose else t + 1
        if key in store:
            out[key] = Q.clone()
    return out, torch.stack(logr, 1)


_CLV = {}


def clv_frame(truth, split, n):
    """Per truth: unstable / neutral / stable unit CLVs at x_t(k), k in CLV_T, and checks."""
    if (truth, split) in _CLV:
        return _CLV[(truth, split)]
    ds, _ = truth_data(truth, split)
    p = truth_params(ds)
    M = L63Model(p)
    xt = torch.tensor(ds.x_true.values[:n])                                   # [n, 661, 3], index 0 = t0
    past = torch.tensor(ds.x_true_past.values[:n])                            # [n, 106, 3], lag 0 = t0
    res_data = float((M.step(past[:, 1]) - xt[:, 0]).abs().max())             # lag convention / truth-model check
    # proxy past (backward integration of L63 blows up in finite time): nearest truth-attractor cloud point to the
    # earliest stored state x_t(-105), taken EXTRA steps earlier on its cloud trajectory and re-integrated forward
    G = geometry(truth, split)
    cloud, m = G["att"].cloud, EXTRA // STRIDE
    elig = np.where(np.arange(cloud.shape[0]) % (T_ATT // STRIDE) >= m)[0]
    nn_d, k = cKDTree(cloud[elig]).query(past[:, -1].numpy())
    j = elig[k]
    proxy, x = [], torch.tensor(cloud[j - m])
    with torch.no_grad():
        for _ in range(EXTRA):
            proxy.append(x)
            x = M.step(x)
    res_proxy = float(np.abs(x.numpy() - cloud[j]).max())                    # re-integration reproduces the cloud
    proxy = torch.stack(proxy, 1)                                            # [n, EXTRA, 3], ends next to x_t(-105)
    full = torch.cat([proxy, torch.flip(past[:, 1:], [1]), xt], 1)           # [n, P + 661, 3]
    P = EXTRA + past.shape[1] - 1                                            # index of t0
    T = full.shape[1]
    jac = torch.func.vmap(torch.func.jacrev(M.step))
    J = jac(full[:, :-1].reshape(-1, 3)).reshape(n, T - 1, 3, 3)
    g = torch.Generator().manual_seed(0)
    Q0 = torch.linalg.qr(torch.randn(n, 3, 3, generator=g))[0]
    keys = {P + k for k in CLV_T}
    fwd, logr = _qr_pass(J, range(0, T - 1), Q0, keys)
    fwd_short, _ = _qr_pass(J, range(P - 150, T - 1), Q0, {P})                # u convergence: 1.5-TU past only
    bwd, _ = _qr_pass(J, range(T - 2, -1, -1), Q0, keys, transpose=True)
    bwd_short, _ = _qr_pass(J, range(P + 100, P - 1, -1), Q0, {P}, transpose=True)   # s convergence: 1-TU future
    lyap = (logr[:, P:].mean(1) / p.dt).mean(0).numpy()
    basis = {}
    for k in CLV_T:
        u = fwd[P + k][:, :, 0].numpy()
        f = M.tendency(xt[:, k]).numpy()
        s = bwd[P + k][:, :, 2].numpy()
        basis[k] = (u, f / np.linalg.norm(f, axis=1, keepdims=True), s)
    n_cloud = G["att"].normals(xt[:, 0].numpy())[0]
    B0 = np.stack(basis[0], -1)
    fin = np.isfinite(B0).all((1, 2))
    checks = {"truth": truth, "res_data_step": res_data, "proxy_nn_dist_med": float(np.median(nn_d)),
              "proxy_nn_dist_max": float(nn_d.max()), "res_proxy": res_proxy, "nonfinite_basis": int((~fin).sum()),
              "lyap_1": lyap[0], "lyap_2": lyap[1], "lyap_3": lyap[2],
              "cos_plane_normal_vs_cloud_normal_med": float(np.median(_angle_cos(fwd[P][:, :, 2].numpy(), n_cloud))),
              "cos_u_full_vs_1.5TU_med": float(np.median(_angle_cos(basis[0][0], fwd_short[P][:, :, 0].numpy()))),
              "cos_s_full_vs_1TU_med": float(np.median(_angle_cos(basis[0][2], bwd_short[P][:, :, 2].numpy()))),
              "cond_basis_med": float(np.median(np.linalg.cond(B0[fin]))) if fin.any() else np.nan}
    print("  CLV checks", checks, flush=True)
    _CLV[(truth, split)] = (basis, xt.numpy(), checks)
    return _CLV[(truth, split)]


def decompose(e, basis):
    """e [n, 3] -> coefficients (a_u, a_0, a_s) [n, 3] in the CLV basis (NaN rows kept NaN)."""
    a = np.full_like(e, np.nan)
    B = np.stack(basis, -1)                                                    # columns u, f^, s
    fin = np.isfinite(e).all(1)
    if fin.any():
        a[fin] = np.linalg.solve(B[fin], e[fin][..., None])[..., 0]
    return a


# ---- 2, 3: estimation-model integration -------------------------------------------------------------------------------------
_EST = {}


def est_model(truth, model, rec):
    if (truth, model) not in _EST:
        cfg = json.loads(rec.attrs["config"])
        step, _, _ = build_model(model, load_registry(), cfg.get("emulator_dir"))
        _EST[(truth, model)] = (step, Attractor(attractor(model, step, truth)))
    return _EST[(truth, model)]


@torch.no_grad()
def integrate(step, x0):
    """x0 [n, 3] -> trajectory [n, FC + 1, 3]; non-finite or |x| > ESCAPE -> NaN from then on; blow-up step."""
    x = torch.tensor(x0)
    traj, blown = [x.clone()], np.full(x0.shape[0], -1)
    bad = ~torch.isfinite(x).all(1)
    for t in range(1, FC + 1):
        x = step(torch.where(bad[:, None], torch.zeros_like(x), x))
        new = (~torch.isfinite(x).all(1)) | (x.abs().amax(1) > ESCAPE)
        blown[(new & ~bad).numpy()] = t
        bad = bad | new
        x = torch.where(bad[:, None], torch.full_like(x, np.nan), x)
        traj.append(x.clone())
    return torch.stack(traj, 1).numpy(), blown


@torch.no_grad()
def tendency_M(step, x, dt):
    out = np.full_like(x, np.nan)
    fin = np.isfinite(x).all(1)
    if fin.any():
        xx = torch.tensor(x[fin])
        out[fin] = ((step(xx) - xx) / dt).numpy()
    return out


def per_row(x0a, step, E, Gt, clv, dt):
    basis, xt, _ = clv
    n = x0a.shape[0]
    traj, blown = integrate(step, x0a)
    o = {"blown": (blown > 0).astype(float), "blow_step": np.where(blown > 0, blown, np.nan)}
    for k in CLV_T:                                                           # 1
        e = traj[:, k] - xt[:n, k]
        a = decompose(e, tuple(b[:n] for b in basis[k]))
        o[f"e_{k}"] = np.linalg.norm(e, axis=1)
        o[f"as_{k}"] = np.abs(a[:, 2])
        if k == 0:
            o["au_0"], o["a0_0"] = np.abs(a[:, 0]), np.abs(a[:, 1])
            with np.errstate(invalid="ignore", divide="ignore"):
                o["s_share"] = a[:, 2] ** 2 / (a**2).sum(1)
    Dw = np.stack([E.dist(traj[:, t]) for t in range(WIN + 1)], 1)           # 2
    for t in D_T:
        o[f"Dest_{t}"] = Dw[:, t] if t <= WIN else E.dist(traj[:, t])
    for t in (0, WIN, FC):
        o[f"Dtrue_{t}"] = Gt["att"].dist(traj[:, t])
    hit = np.nan_to_num(Dw, nan=np.inf) <= TAU
    o["relaxed"] = hit.any(1).astype(float)
    o["t_relax"] = np.where(hit.any(1), hit.argmax(1), np.nan)
    with np.errstate(invalid="ignore"):
        o["Dmax_win"] = np.where(np.isfinite(Dw).all(1), np.nanmax(Dw, 1), np.nan)
    for t in SHOCK_T:                                                         # 3
        x = traj[:, t]
        fin = np.isfinite(x).all(1)
        xn = np.full_like(x, np.nan)
        if fin.any():
            xn[fin] = E.cloud[E.tree.query(x[fin])[1]]
        fx, fn = tendency_M(step, x, dt), tendency_M(step, xn, dt)
        o[f"rf_{t}"] = np.linalg.norm(fx - fn, axis=1) / np.linalg.norm(fn, axis=1)
        o[f"dE_{t}"] = np.einsum("ni,ni->n", x, fx) - np.einsum("ni,ni->n", xn, fn)
    return o


def run_group(scope, fw, split):
    OUT.mkdir(parents=True, exist_ok=True)
    cases, checks = [], []
    for truth, model, con, _ in select(scope, "", fw):
        T = teacher(truth, model, con, split)
        if T is None:
            continue
        n = T.sizes["ic"]
        Gt = geometry(truth, split)
        clv = clv_frame(truth, split, n)
        if not any(c["truth"] == truth for c in checks):
            checks.append(clv[2])
        step, E = est_model(truth, model, T)
        dt = float(Gt["p"].dt)
        prob = f"{truth} {model.upper()} {con}"
        nan = np.full(n, np.nan)
        jT = T.J_iter.values[:, -1]
        rows = [("first guess", Gt["x_b"][:n], nan), ("truth", Gt["x_t"][:n], nan), ("L-BFGS teacher", T.x0_a.values, jT)]
        for meth, lab in CLASSICAL:
            h = sorted((RES / grp(truth) / "ref" / model).glob(f"bice_{con}_{PAT}_{meth}_lr*_{split}.nc"))
            if h:
                R = xr.load_dataset(h[0])
                rows.append((lab, R.x0_a.values, R.J_iter.values[:, -1]))
        for cell in SUMMARY_CELLS:
            pth = RES / grp(truth) / f"{model}_{con}_{PAT}_{cell}_s0_{split}.nc"
            if pth.exists():
                R = xr.load_dataset(pth)
                rows.append((cell, R.x0_a.values, R.J_iter.values[:, -1]))
        for name, x0a, jf in rows:
            ok = (np.isfinite(jf) | (name in ("first guess", "truth"))) & np.isfinite(x0a).all(1)
            o = per_row(np.where(ok[:, None], x0a, np.nan), step, E, Gt, clv, dt)
            cases.append(pd.DataFrame({"row": name, "problem": prob, "con": con, "case": np.arange(x0a.shape[0]),
                                       "ok": ok, **o}))
        print(f"  {prob}: {len(rows)} rows", flush=True)
    tag = f"{scope}{OBS}{'' if split == 'test' else '_' + split}_{fw}"
    pd.concat(cases, ignore_index=True).to_csv(OUT / f"{tag}_cases.csv", index=False)
    pd.DataFrame(checks).to_csv(OUT / f"{tag}_checks.csv", index=False)
    print(f"-> {OUT / tag}_cases.csv", flush=True)


# ---- tables -------------------------------------------------------------------------------------------------------------------
def pct(a):
    a = np.asarray(a, float)
    a = a[np.isfinite(a)]
    return "·" if a.size == 0 else f"{100 * a.mean():.1f} %"


TABLES = [
    ("1 — CLV decomposition of the analysis error e = x0_a − x_t (truth dynamics); |a_s| at later t along x_a(t)",
     [("e_0", "\\|e\\|", ms), ("au_0", "\\|a_u\\| unstable", ms), ("a0_0", "\\|a_0\\| neutral", ms),
      ("as_0", "\\|a_s\\| stable", ms), ("s_share", "s_share", ms), ("as_10", "\\|a_s\\| t=10", ms),
      ("as_40", "\\|a_s\\| t=40", ms), ("as_160", "\\|a_s\\| t=160", ms), ("e_160", "\\|e\\| t=160", ms)]),
    ("2 — relaxation of x_a(t) (estimation model) to the attractor",
     [("Dest_0", "D_est t=0", ms), ("Dest_10", "t=10", ms), ("Dest_20", "t=20", ms), ("Dest_40", "t=40", ms),
      ("Dest_160", "t=160", ms), ("Dest_660", "t=660", ms), ("relaxed", f"relaxed (D_est ≤ {TAU}) in window", pct),
      ("t_relax", "t_relax (steps)", ms), ("Dmax_win", "max D_est window", ms), ("blown", "blown (660)", pct),
      ("Dtrue_160", "D_true t=160", ms), ("Dtrue_660", "D_true t=660", ms)]),
    ("3 — initialization shock along x_a(t) (estimation model, vs nearest attractor point)",
     [("rf_0", "r_f t=0", ms), ("rf_10", "r_f t=10", ms), ("rf_40", "r_f t=40", ms), ("rf_160", "r_f t=160", ms),
      ("dE_0", "dE t=0", ms), ("dE_10", "dE t=10", ms), ("dE_40", "dE t=40", ms), ("dE_160", "dE t=160", ms)]),
]


def group_tables(c):
    out = []
    for title, cols in TABLES:
        out += [f"### {title}", "", "| row | " + " | ".join(h for _, h, _ in cols) + " | cases |",
                "|---|" + "---|" * (len(cols) + 1)]
        for name in ORDER:
            r = c[c.row == name]
            if r.empty or (title.startswith("1") and name == "truth"):
                continue
            ok = r.ok.values.astype(bool)
            div = f" ({int((~ok).sum())} diverged)" if (~ok).any() else ""
            out.append(f"| {label(name)} | " + " | ".join(f(r[k].values[ok]) for k, _, f in cols)
                       + f" | {ok.size}{div} |")
        out.append("")
    return out


def tables(con, split):
    sfx = f"{OBS}{'_' + con if con else ''}{'' if split == 'test' else '_' + split}"
    lines = [f"# M9 physical consistency of the analysed IC — dynamical diagnostics (CLV split, relaxation, "
             f"initialization shock) — {OBS or '9 obs'}, {split}{', ' + con if con else ''}", "",
             "Definitions: docstring of src/report_m9_phys_dyn.py. mean ± std [median] over the pooled cases; % = "
             "fraction of cases. Seed 0.", ""]
    chk = []
    for sc, fw, note in GROUPS:
        tag = f"{sc}{OBS}{'' if split == 'test' else '_' + split}_{fw}"
        f = OUT / f"{tag}_cases.csv"
        title = f"## {sc.upper()} — {'perfect model' if (sc, fw) == ('osse', 'spec') else FRAMEWORKS[fw][0]}"
        if not f.exists():
            lines += [title, "", "missing: " + str(f), ""]
            continue
        c = pd.read_csv(f)
        if con:
            c = c[c.con == con]
        if c.empty:
            lines += [title, "", f"{note}: no {con} problem.", ""]
            continue
        chk.append(pd.read_csv(OUT / f"{tag}_checks.csv"))
        probs = ", ".join(c.problem.unique())
        lines += [title, "", f"{note}. Problems: {probs}.", ""] + group_tables(c)
    if chk:
        k = pd.concat(chk).drop_duplicates("truth")
        lines += ["## Checks (CLV computation, per truth)", "", "| " + " | ".join(k.columns) + " |",
                  "|" + "---|" * len(k.columns)]
        for _, r in k.iterrows():
            lines.append("| " + " | ".join(f"{v:.3g}" if isinstance(v, float) else str(v) for v in r.values) + " |")
    out = RES / f"m9_physdyn_frameworks{sfx}.md"
    out.write_text("\n".join(lines) + "\n")
    print(f"-> {out}")


def main():
    mode = sys.argv[1]
    if mode == "run":
        run_group(sys.argv[2], sys.argv[3], sys.argv[4] if len(sys.argv) > 4 else "test")
    elif mode == "tables":
        con = sys.argv[2] if len(sys.argv) > 2 and sys.argv[2] != "all" else ""
        tables(con, sys.argv[3] if len(sys.argv) > 3 else "test")


if __name__ == "__main__":
    main()
