"""
M10 metrics and tables (coupled L63, test split, 200 cases per problem; post hoc on the records of src/cl63_run.py).

    python src/cl63_report.py cloud <model>             # attractor cloud cache (tmp/results/m10/clouds/<model>.npy)
    python src/cl63_report.py bases                      # BLV / FLV bases at the test true states (truth L1), cached
    python src/cl63_report.py case <model> <constraint>  # per-case metrics of every method -> phys/<m>_<c>_cases.csv
    python src/cl63_report.py tables                     # tmp/results/m10/m10_tables.md

Methods: GD, L-BFGS (strong Wolfe), SR, UR (+ reference rows: first guess, truth where meaningful).
Per case (fast = (x, y, z), slow = (X, Y, Z); Euclidean norms):
  accuracy   ic_err{,_fast,_slow} = |x0_a - x_t(0)|; fc{1,5}_{fast,slow} = RMSE of the estimation-model trajectory from
             the analysis (eta included in the window) vs truth, 1 / 5 TU after the window end
  cost       grads (gradient evaluations used; SR / UR: K = 20), reach = final J <= 1.01 J*_T (J*_T = L-BFGS final J),
             grads_to = gradient evaluations to the first iterate with J <= 1.01 J*_T (cases that reach it)
  direction  cos_t0 = cos(x_t - x0^0, -grad_x0 J) at the first guess (model property); cos_t = mean over iterations of
             cos(x_t - x0^k, -grad_x0 J(x^k)); cos_g = mean cos(move, -grad J); g1 = mean cos(move, -grad J_true);
             cos_inc{,_fast,_slow} = cos(x0_a - x_b, x_t - x_b) (analysis increment vs ideal increment)
  physical   D_true, D_est at t0; e_U, e_S, s_share (covariant unstable / stable split of the analysis error);
             e_S{10,40,160} = |e_S| of e(t) = M_est^t(x0_a) - x_t(t) (initial condition only); blown (re-integration with
             the estimation model, 1160 steps); rf_fast, rf_slow (initialization shock);
             inc_slow_ratio = |slow increment| / |ideal slow increment|
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import xarray as xr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from dameta.coupled.da import SEED, analysis_trajectory, build_step, load_split, model_params, setup  # noqa: E402
from dameta.coupled.cl63 import rollout_nograd  # noqa: E402
from dameta.coupled.phys import cloud, covariant_split, lyapunov_bases, relaxation, shock, split3, tendency_terms, energy_terms, ftle  # noqa: E402

RES = ROOT / "tmp/results/m10"
PHYS = RES / "phys"
METHODS = {"gd": "GD", "lbfgs_wolfe": "L-BFGS", "sr": "SR", "ur": "UR"}
SETTINGS = [("l1", "strong")] + [(m, c) for m in ("f1", "f2", "e1", "e2", "e1b", "e2b") for c in ("strong", "weak")]
LAM_STABLE = -0.5
L, F1, F5 = 160, 100, 500
torch.set_default_dtype(torch.float64)


def get_cloud(model):
    seeds = torch.tensor(load_split("val").x_true.values[:100, 0])
    return cloud(build_step(model), seeds, RES / "clouds" / f"{model}.npy")


def k_unstable():
    lam = json.loads((RES / "model_check.json").read_text())["l1"]["lyapunov"]
    return int(sum(v > LAM_STABLE for v in lam))


TS = (0, 10, 40, 160)                                                     # times of the covariant split (steps)


def bases():
    """BLV / FLV bases at x_t(t), t in TS: past = stored 1000-step history + truth to t, future = truth from t."""
    ds = load_split("test")
    past0 = torch.tensor(ds.x_true_past.values[:, ::-1].copy())          # time order, last = t0
    fut = torch.tensor(ds.x_true.values)
    k = k_unstable()
    out = {}
    for t in TS:
        past = torch.cat([past0, fut[:, 1:t + 1]], 1)
        blv, flv = lyapunov_bases(build_step("l1"), past, fut[:, t:])
        out[f"blv{t}"], out[f"flv{t}"] = blv.numpy(), flv.numpy()
        A = torch.cat([blv[:, :, :k], flv[:, :, k:]], 2)
        cond = torch.linalg.cond(A)
        print(f"t = {t}: k = {k} | cond median {float(cond.median()):.2f} max {float(cond.max()):.1f}", flush=True)
    np.savez(RES / "bases_test.npz", **out)


def cosv(a, b):
    return (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-300)


def case(model, constraint, group="main"):
    recs = {m: RES / group / f"{model}_{constraint}_{m}_test.nc" for m in METHODS}
    recs = {m: xr.load_dataset(f) for m, f in recs.items() if f.exists()}
    n = next(iter(recs.values())).sizes["ic"]                         # smoke records: fewer cases
    q0 = float(next(iter(recs.values())).attrs["q"])
    P = setup(model, constraint, "test", n, q=q0 if constraint == "weak" else None)
    ds, cost = P["ds"], P["cost"]
    xt = ds.x_true.values
    x_t0, x_b = xt[:, 0], P["x0_b"].numpy()
    cl_t, cl_e = get_cloud("l1"), get_cloud(model)
    floor = np.median(cl_t.query(x_t0)[0])
    thr = 4 * floor
    bz = np.load(RES / "bases_test.npz")
    bas = {t: (torch.tensor(bz[f"blv{t}"][:n]), torch.tensor(bz[f"flv{t}"][:n])) for t in TS}
    k = k_unstable()
    rows = []
    # C2 reference: estimation model from the TRUE IC (isolates the IC-error transfer from the model error)
    x_ref = rollout_nograd(P["step"], torch.tensor(x_t0), max(TS)).numpy()
    p1 = model_params("l1")
    own_t, cpl_t = (v.numpy() for v in tendency_terms(torch.tensor(x_t0), p1))
    # truth-referenced physics (group 5): Q(x_a) vs Q(x_t), both with the TRUE (L1) equations
    step1 = build_step("l1")
    def physq(x):
        u = torch.tensor(x)
        q = {k: v.numpy() for k, v in energy_terms(u, p1).items()}
        for nft in (10, 40):
            q[f"ftle{nft}"] = ftle(step1, u, nft).detach().numpy()
        return q
    Q_t = physq(x_t0)
    Q_sd = {kq: float(np.std(v)) for kq, v in Q_t.items()}
    f_t = own_t + cpl_t
    jstar = recs["lbfgs_wolfe"].J_iter.values[:, -1] if "lbfgs_wolfe" in recs else None
    entries = [("first guess", None), ("truth", None)] + list(recs.items())
    for name, r in entries:
        if r is None:
            x0 = x_b if name == "first guess" else x_t0
            c = torch.tensor(x0)
            if P["weak"]:
                c = cost.pack(c, torch.zeros(len(x0), cost.cfg.n_obs - 1, 6))
        else:
            c = torch.tensor(r.control_final.values)
        fin = (torch.isfinite(c).all(1) & (c[:, :6].abs().amax(1) < 1e3)).numpy()   # |x| > 1e3: diverged
        c = torch.where(torch.tensor(fin)[:, None], c, cost.pack(P["x0_b"], torch.zeros(len(x_b), cost.cfg.n_obs - 1, 6))
                        if P["weak"] else P["x0_b"])
        x0 = c[:, :6].numpy()
        tr = analysis_trajectory(P["step"], c, cost, F5).numpy()
        e = x0 - x_t0
        d, dstar = x0 - x_b, x_t0 - x_b
        # covariant split of e(t) = M_est^t(x0_a) - x_t(t) (initial condition only, as M9 §11), t in TS
        x_ic = rollout_nograd(P["step"], c[:, :6], max(TS)).numpy()
        split = {}
        for t in TS:
            et = torch.tensor(np.nan_to_num(x_ic[:, t] - xt[:, t], nan=1e6))
            a, b_, _ = covariant_split(et, *bas[t], k)
            split[f"e_U{t}"], split[f"e_S{t}"] = a.norm(dim=1).numpy(), b_.norm(dim=1).numpy()
            _, a5, a6 = split3(et, *bas[t])                              # C1: slow-stable / fast-stable parts
            split[f"s5_{t}"], split[f"s6_{t}"] = a5.numpy(), a6.numpy()
        # C2: cross-component transfer, estimation model from (fast_a, slow_t) and (fast_t, slow_a)
        mix_f = np.concatenate([x0[:, :3], x_t0[:, 3:]], 1)
        mix_s = np.concatenate([x_t0[:, :3], x0[:, 3:]], 1)
        tf = np.nan_to_num(rollout_nograd(P["step"], torch.tensor(mix_f), max(TS)).numpy(), nan=1e6)
        ts_ = np.nan_to_num(rollout_nograd(P["step"], torch.tensor(mix_s), max(TS)).numpy(), nan=1e6)
        xfer = {}
        for t in (40, 160):
            xfer[f"f2s{t}"] = np.linalg.norm(tf[:, t, 3:] - x_ref[:, t, 3:], axis=1)
            xfer[f"s2f{t}"] = np.linalg.norm(ts_[:, t, :3] - x_ref[:, t, :3], axis=1)
        # C4: L1 tendency error at t0, own and coupling terms per subsystem
        own, cpl = (v.numpy() for v in tendency_terms(torch.tensor(x0), p1))
        dow, dcp = own - own_t, cpl - cpl_t
        ftr = own_t + cpl_t
        tend = {}
        for nm, sl in (("fast", slice(0, 3)), ("slow", slice(3, 6))):
            tend[f"tend_{nm}"] = np.linalg.norm((dow + dcp)[:, sl], axis=1) / np.linalg.norm(ftr[:, sl], axis=1)
            no, nc = np.linalg.norm(dow[:, sl], axis=1) ** 2, np.linalg.norm(dcp[:, sl], axis=1) ** 2
            tend[f"cpl_{nm}"] = np.where(no + nc > 0, nc / (no + nc + 1e-300), np.nan)
        Q_a = physq(x0)
        pc = {f"dz_{kq}": np.abs(Q_a[kq] - Q_t[kq]) / Q_sd[kq] for kq in Q_t}
        f_a = own + cpl
        pc["cos_f_fast"], pc["cos_f_slow"] = cosv(f_a[:, :3], f_t[:, :3]), cosv(f_a[:, 3:], f_t[:, 3:])
        pc["lobe_fast"] = (np.sign(x0[:, 0]) == np.sign(x_t0[:, 0])).astype(float)
        pc["lobe_slow"] = (np.sign(x0[:, 3]) == np.sign(x_t0[:, 3])).astype(float)
        dn = (d ** 2).sum(1)
        inc_share = np.where(dn > 0, (d[:, 3:] ** 2).sum(1) / np.where(dn > 0, dn, 1), np.nan)   # C3
        eu, es = split["e_U0"], split["e_S0"]
        rel = relaxation(P["step"], c[:, :6], cl_e, thr)
        sh = shock(P["step"], x0, cl_e)


        def rmse(t, s):
            return np.sqrt(((tr[:, L + t, s] - xt[:, L + t, s]) ** 2).mean(1))

        df = pd.DataFrame({
            "method": METHODS.get(name, name), "ic": np.arange(len(x0)), "finite": fin,
            "ic_err": np.linalg.norm(e, axis=1), "ic_err_fast": np.linalg.norm(e[:, :3], axis=1),
            "ic_err_slow": np.linalg.norm(e[:, 3:], axis=1),
            "fc1_fast": rmse(F1, slice(0, 3)), "fc1_slow": rmse(F1, slice(3, 6)),
            "fc5_fast": rmse(F5, slice(0, 3)), "fc5_slow": rmse(F5, slice(3, 6)),
            "D_true": cl_t.query(x0)[0], "D_est": cl_e.query(x0)[0], "e_U": eu, "e_S": es,
            "s_share": es ** 2 / (eu ** 2 + es ** 2 + 1e-300), **{f"e_S{t}": split[f"e_S{t}"] for t in TS[1:]},
            "blown": rel["blown"],
            "rf_fast": sh["rf_fast"], "rf_slow": sh["rf_slow"],
            **{f"s{j}_{t}": split[f"s{j}_{t}"] for j in (5, 6) for t in (0, 40)}, **xfer,
            "inc_share_slow": inc_share, **tend, **pc})
        if r is not None:
            J = r.J_iter.values
            jf = J[:, -1]
            reach = jf <= 1.01 * jstar if jstar is not None else np.full(len(jf), np.nan)
            hit = J <= 1.01 * jstar[:, None] if jstar is not None else np.zeros_like(J, bool)
            gto = np.where(hit.any(1), r.grad_cum.values[np.arange(len(J)), hit.argmax(1)], np.nan)
            df = df.assign(grads=r.n_grad_evals.values, reach=reach, grads_to=gto,
                           cos_t0=r.cos_truth.values[:, 0], cos_t=np.nanmean(r.cos_truth.values, 1),
                           cos_g=np.nanmean(r.cos_step_grad.values, 1), g1=np.nanmean(r.g1_move.values, 1),
                           cos_inc=cosv(d, dstar), cos_inc_fast=cosv(d[:, :3], dstar[:, :3]),
                           cos_inc_slow=cosv(d[:, 3:], dstar[:, 3:]),
                           inc_slow_ratio=np.linalg.norm(d[:, 3:], axis=1) / np.linalg.norm(dstar[:, 3:], axis=1),
                           wall_s=float(r.attrs["wall_s"]))
        rows.append(df)
    out = pd.concat(rows)
    out.insert(0, "constraint", constraint)
    out.insert(0, "model", model)
    od = PHYS if group == "main" else RES / group / "phys"
    od.mkdir(parents=True, exist_ok=True)
    out.to_csv(od / f"{model}_{constraint}_cases.csv", index=False)
    print(out.groupby("method", sort=False).median(numeric_only=True).T.to_string())


GROUPS = {
    "1. Accuracy — IC error |x0_a − x_t(0)| and forecast RMSE (estimation model, after the window)":
        [("ic_err", "IC err"), ("ic_err_fast", "IC fast"), ("ic_err_slow", "IC slow"), ("fc1_fast", "fc 1 TU fast"),
         ("fc1_slow", "fc 1 TU slow"), ("fc5_fast", "fc 5 TU fast"), ("fc5_slow", "fc 5 TU slow")],
    "2. Cost and gradient direction":
        [("grads", "grads"), ("reach", "J ≤ 1.01 J*_T"), ("grads_to", "grads to 1.01 J*_T"),
         ("cos_t0", "cos(x_t − x_b, −∇J) at x_b"), ("cos_t", "mean cos(x_t − x^k, −∇J)"),
         ("cos_g", "mean cos(move, −∇J)"), ("g1", "mean cos(move, −∇J_true)"), ("cos_inc", "cos(inc, ideal inc)"),
         ("cos_inc_fast", "… fast"), ("cos_inc_slow", "… slow"), ("inc_slow_ratio", "|inc slow| / |ideal|")],
    "3. Physical consistency of the analysed IC":
        [("D_true", "D_true(t0)"), ("D_est", "D_est(t0)"), ("e_U", "|e_U(0)|"), ("e_S", "|e_S(0)|"),
         ("s_share", "stable share (0)"), ("e_S10", "|e_S(10)|"), ("e_S40", "|e_S(40)|"), ("e_S160", "|e_S(160)|"),
         ("blown", "blown"), ("rf_fast", "shock fast"), ("rf_slow", "shock slow")],
    "4. Coupled consistency — C1 stable error by time scale (|a5| slow-stable CLV 5, |a6| fast-stable CLV 6), "
    "C2 cross-component transfer (estimation model from (fast_a, slow_t) / (fast_t, slow_a) vs from x_t(0)), "
    "C3 slow share of the increment |d_slow|^2 / |d|^2 (truth row = ideal x_t − x_b), "
    "C4 L1 tendency error at t0 (relative) and coupling-term share of it":
        [("s5_0", "|a5(0)| slow-st"), ("s6_0", "|a6(0)| fast-st"), ("s5_40", "|a5(40)|"), ("s6_40", "|a6(40)|"),
         ("f2s40", "fast→slow err (40)"), ("f2s160", "fast→slow (160)"), ("s2f40", "slow→fast err (40)"),
         ("s2f160", "slow→fast (160)"), ("inc_share_slow", "inc slow share"), ("tend_fast", "tend err fast"),
         ("cpl_fast", "… coupling share"), ("tend_slow", "tend err slow"), ("cpl_slow", "… coupling share")],
    "5. Truth-referenced physical consistency — Q(x0_a) vs Q(x_t(0)), both with the true L1 equations; "
    "|ΔQ| / std_cases(Q(x_t)) for E (L63 energy function V = x² + y² + (z − σ − ρ)² per subsystem), flux (coupling "
    "part of dV/dt = energy exchanged between the subsystems), FTLE (leading finite-time Lyapunov exponent, 10 / 40 "
    "steps); cos of the L1 tendency per subsystem; lobe = same sign of x (fast) / X (slow) as the truth (%)":
        [("dz_E_f", "ΔE fast"), ("dz_E_s", "ΔE slow"), ("dz_flux_f", "Δflux →fast"), ("dz_flux_s", "Δflux →slow"),
         ("cos_f_fast", "cos(f_a, f_t) fast"), ("cos_f_slow", "cos(f_a, f_t) slow"), ("lobe_fast", "lobe fast"),
         ("lobe_slow", "lobe slow"), ("dz_ftle10", "ΔFTLE 10"), ("dz_ftle40", "ΔFTLE 40")],
}
FRACTION = {"reach", "blown", "lobe_fast", "lobe_slow"}


def fmt(s: pd.Series, key: str) -> str:
    s = s.astype(float)
    if key in FRACTION:
        return f"{100 * s.mean():.0f} %"
    v = s[np.isfinite(s)]
    if len(v) == 0:
        return "—"
    def g(x):
        return f"{x:.3g}"
    extra = f" ({len(v)})" if key in ("grads_to", "t_relax") else ""
    return f"{g(v.mean())} ± {g(v.std())} [{g(v.median())}]{extra}"


def tables(group="main"):
    pd_dir = PHYS if group == "main" else RES / group / "phys"
    df = pd.concat([pd.read_csv(f) for f in sorted(pd_dir.glob("*_cases.csv"))])
    md = ["# M10 — coupled slow-fast L63: classical 4D-Var (GD, L-BFGS) vs rollout meta learners (SR, UR)", "",
          "Test split, 200 cases per problem, truth L1 (OSE); cells: mean ± std [median] over cases (fractions in %). "
          "Definitions: src/cl63_report.py. Diverged analyses (non-finite or |x0| > 1e3) are replaced by the first guess and counted below.", ""]
    order = ["first guess", "truth"] + list(METHODS.values())
    for title, cols in GROUPS.items():
        md += [f"## {title}", ""]
        for constraint in ("strong", "weak"):
            sub = df[df.constraint == constraint]
            if sub.empty:
                continue
            md += [f"### {constraint}", "", "| model | method | " + " | ".join(c[1].replace("|", "\\|") for c in cols) + " |",
                   "|---|---|" + "---|" * len(cols)]
            for (m, c) in SETTINGS:
                if c != constraint:
                    continue
                g = sub[sub.model == m]
                for meth in order:
                    h = g[g.method == meth]
                    if h.empty or (meth in ("first guess", "truth") and not title.startswith(("3", "4", "5"))
                                   and not title.startswith("1")):
                        continue
                    if meth == "truth" and title.startswith("1"):
                        continue
                    cells = [fmt(h[k], k) if k in h and h[k].notna().any() else "—" for k, _ in cols]
                    md.append(f"| {m.upper()} | {meth} | " + " | ".join(cells) + " |")
            md.append("")
    nf = df.groupby(["model", "constraint", "method"])["finite"].apply(lambda s: int((~s.astype(bool)).sum()))
    bad = nf[nf > 0]
    md += ["Diverged analyses (non-finite or |x0| > 1e3): " + (", ".join(f"{k[0]}/{k[1]}/{k[2]} {v}" for k, v in bad.items()) or "none"), ""]
    (RES / ("m10_tables.md" if group == "main" else f"{group}/m10_tables.md")).write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "cloud":
        get_cloud(sys.argv[2])
    elif cmd == "bases":
        bases()
    elif cmd == "case":
        case(*sys.argv[2:5])
    else:
        tables(*sys.argv[2:3])
