"""
M10 grid v4 tables on the coupled L63 = src/report_m9_v4.py (M9 grid v4) on the records of src/cl63_v4.py.
Per SETTING (13 = M9 report_m9_phys.GROUPS x strong / weak; the OSSE perfect model is strong only), cases pooled over
the problems of the setting.

TABLE 1 — rollout learner (K = 20 unrolled, 2 x 64 MLP): rows = input (-x / -xk / -xkg / -xkgo), column groups =
training strategy (SR reconstruction | SI teacher imitation | UR minimise J).
TABLE 2 — architecture: rollout (best of the Table-1 cells, selected on the sel split) | Delta-H-xkgo | LG-S-local,
+ the L-BFGS teacher (Delta-S removed, pilot 2026-12-11). TABLE 3 — Delta-H-xkgo vs Delta-H-xkgm (own L-BFGS memory).

Metrics per case (then pooled over the cases of the setting; mean ± std, cost: median [fraction reached]):
    IC        |x0_a - x_true(0)|_2 (6 variables)
    fcst      forecast RMSE: estimation-model forecast from the analysis (eta in the window, weak) over the 5 TU after
              the window end, RMS over the 6 variables, averaged over leads 1..500; blow-ups (>= 1e3 or non-finite
              with a finite J) left out and counted (b = n)
    physical consistency (replaces M9's D_est, pilot 2026-12-08), Q evaluated with the TRUE equations of the setting's
    truth (L1 | F1 | F2) at x0_a and at x_true(0) (src/dameta/coupled/phys.py):
      ΔE fast   |V_f(x0_a) - V_f(x_t)| / std_cases(V_f(x_t)),  V_f = x² + y² + (z − σ − ρ)²  (fast L63 energy function)
      cos fast  cos(f_fast(x0_a), f_fast(x_t)) of the true tendency of the fast subsystem
      ΔFTLE     |λ(x0_a) - λ(x_t)| / std_cases(λ(x_t)),  λ = leading finite-time Lyapunov exponent over 10 steps
    (since 2026-12-11 in Table 2b only.) Balance / initialization shock (pilot 2026-12-11), the Table 1 / 2 physics:
      |a6|      fast-stable part of the analysis error at t = 0: e = x0_a - x_t(0) = e_U + a5 CLV_5 + a6 CLV_6
                (e_U in span BLV_1..4, CLV_5 slow-stable -1.47 / TU, CLV_6 fast-stable -14.5 / TU, unit vectors; TRUTH
                dynamics of the setting, BLV / FLV at x_t(0) from the stored 1000-step past and the 1160-step future,
                cached in <RES>/bases/<truth>_<split>.npz); a6 share = |a6| / |e| (the CLVs are not orthogonal: it
                can exceed 1); |a5| kept in the CSVs
      r_f fast / slow   tendency anomaly (initialization shock, M9 P3 / phys.shock): f_M(x) = (M_est(x) - x) / dt,
                r_f = |f_M(x0_a) - f_M(x_nn)| / |f_M(x_nn)| on the fast / slow components, x_nn = nearest point of the
                ESTIMATION model's attractor cloud (tmp/results/m10/clouds/<model>.npy, 10^6 points; 6-D sampling
                floor: the 'x_true' reference row)
    Reference rows 'no DA (x_b)' and 'floor (x_true)' = the same metrics at the first guess and at the true initial
    state (forecast: estimation-model forecast from it).
    cost      Table 1: model runs until J <= 1.01 J*_T (J*_T = final J of the L-BFGS teacher on the same case), median
              over the cases that reach it [fraction reached]; g = gradients, f = forward runs (LG-S-local, line-search
              trials included); learners without gradient input run no model (0)
    runs      Table 2: model runs per case to the method's own stopping point (gradient = 1 run; LG-S-local: forward
              runs incl. line-search trials), mean
Diverged cases (non-finite final J or |x0_a| > 1e3) are left out of every metric and counted (d = n).
Table-2 rollout row (pilot: forecast RMSE and computational cost), on the SELECTION split "sel" (never test): among
the 12 rollout cells whose mean runs per case <= the teacher's, the lowest median forecast RMSE; if none is that
cheap, the lowest median forecast RMSE overall (flagged †). Selection scores in the appendix.

    python src/cl63_v4_report.py cases <truth> <model> <constraint> [split ...]   # per-case CSVs (HPC)
    python src/cl63_v4_report.py tables [test|train]                              # -> tmp/results/m10v4/m10v4_tables_<split>.md
"""

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import xarray as xr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "src/scripts"))

from dameta.coupled.cl63 import CL63Model  # noqa: E402
from dameta.coupled.da import GRID, TRUTH_DIRS, analysis_trajectory, setup, truth_params  # noqa: E402
from dameta.coupled.phys import (C1_TS, C_KEYS, Cloud, coupled_consistency, energy_terms, ftle,  # noqa: E402
                                 lyapunov_bases, shock, split3, tendency_terms)
from m10v4_lists import INPUTS, LEARNERS, MEMORY, PROBLEMS, ST  # noqa: E402

RES = ROOT / os.environ.get("M10V4_RES", f"tmp/results/m10{GRID}")      # smoke: tmp/results/m10v4_smoke; M10_GRID=v5
GRID_NOTE = {"v4": "", "v5": " Grid v5: obs of x and X only (5 times, R = 4); first guess = forecast of the problem's own "
             "estimation model; static B per model (virtual full train obs); q re-tuned; UR loss J(c^K) / J(c^0) per "
             "case.",
             "v6": " Grid v6: v5 problem (obs x, X; own-model first guess; static B per model; UR J / J(c^0)) with a 320-step "
             "window (obs every 40, 9 times); weak Q = oracle diagonal Q_true (true model error per obs interval, 200 train "
             "cases); meta learners trained on 200 train / 50 val cases; 20 cases per cell. Table 4 = coupled consistency "
             "C1 / C2 (findings §10)."}[GRID]
CASES = RES / os.environ.get("M10_CASES", "cases")        # preview while cells run: M10_CASES=cases_preview
TABLE_SFX = os.environ.get("M10_TABLE_SFX", "")             # preview: _preview (tables file name)
BLOWUP, F_LEADS, N_EVAL = 1e3, 500, 20 if GRID == "v6" else 200
CPL = GRID == "v6"                                          # C1 / C2 columns (grid v6)
TEACHER = "teacher"
STRATS = {"SR": "reconstruction error ‖x₀ᴷ − x₀ᵗʳᵘᵉ‖²",
          "ST": "truth trajectory error Σ_{t ∈ {0} ∪ t_obs} ‖x^K(t) − x^true(t)‖²", "SI": "teacher imitation Σₖ ‖Δₖ − Δₖ_T‖² / ‖Δₖ_T‖²",
          "UR": "minimise J(x₀ᴷ)"}
INPUT_LAB = {"x": "(x)", "xk": "(x, k)", "xkg": "(x, k, ∇J)", "xkgo": "(x, k, ∇J, yᵒᵇˢ)"}
MEM_ROWS = ["DH-xkgo", "DH-xkgm"]      # Table 3: Delta-H without / with its own L-BFGS memory (pilot 2026-12-11)
ARCH = {"rollout": [f"{s}-{x}" for s in STRATS for x in INPUTS],      # Delta-S removed (pilot 2026-12-11)
        "delta hybrid (Delta-H)": ["DH-xkgo"], "local gradient estimation (LG-S)": ["LG-L"]}
LABEL = {"DH-xkgm": "Delta-H-xkgm", "DH-xkgo": "Delta-H-xkgo", "LG-L": "LG-S-local", TEACHER: "L-BFGS teacher"}
SETTINGS = [("OSSE", "perfect model", [("F1", "f1"), ("F2", "f2")], ("strong",),
             "analysis model = truth model (F1 | F1 truth, F2 | F2 truth)"),
            ("OSSE", "model approximation — good emulator", [("F1", "e1"), ("F2", "e2")], ("strong", "weak"),
             "good emulator of the truth model (E1 | F1 truth, E2 | F2 truth)"),
            ("OSSE", "model approximation — bad emulator", [("F1", "e1b"), ("F2", "e2b")], ("strong", "weak"),
             "bad emulator of the truth model (E1b | F1 truth, E2b | F2 truth)"),
            ("OSE", "model specification — good (F1, mild)", [("L1", "f1")], ("strong", "weak"),
             "mild misspecification: F1 (eps 0.03) vs the L1 truth"),
            ("OSE", "model specification — bad (F2, strong)", [("L1", "f2")], ("strong", "weak"),
             "strong misspecification: F2 (eps 0.18) vs the L1 truth"),
            ("OSE", "model approximation — good emulators (E1, E2)", [("L1", "e1"), ("L1", "e2")], ("strong", "weak"),
             "good emulators E1, E2 vs the L1 truth (approximation + teacher misspecification)"),
            ("OSE", "model approximation — bad emulators (E1b, E2b)", [("L1", "e1b"), ("L1", "e2b")],
             ("strong", "weak"), "bad emulators E1b, E2b vs the L1 truth")]
COLS = ("ic", "fc", "a6", "a6_share", "rf_fast", "rf_slow", "dE_fast", "cos_fast", "dftle", "cost", "runs") + (
    tuple(C_KEYS) if CPL else ())
REFS = {"x_b": "no DA (x_b)", "x_true": "floor (x_true)"}           # reference pseudo-learners of the case CSVs
CLOUDS = ROOT / "tmp/results/m10/clouds"


def rec_path(truth, model, con, learner, split) -> Path:
    return RES / truth / f"{model}_{con}_{learner}_{split}.nc"


def case_path(truth, model, con, split) -> Path:
    return CASES / f"{truth}_{model}_{con}_{split}.csv"


# ---- per-case metrics -----------------------------------------------------------------------------------------------
def to_target(ds, j_star):
    """Per-case model runs until J <= 1.01 J*_T (NaN = not reached) and the unit."""
    J = ds.J_iter.values
    hit = J <= 1.01 * j_star[:, None]
    k = np.where(hit.any(1), hit.argmax(1), -1)
    if "fwd_cum" in ds:
        cum, unit = ds.fwd_cum.values, "f"
    else:
        cum, unit = ds.grad_cum.values, "g"
    rows = np.arange(len(k))
    return np.where(k >= 0, cum[rows, np.clip(k, 0, cum.shape[1] - 1)], np.nan), unit


def runs(ds):
    if "fwd_cum" in ds:
        return ds.fwd_cum.values[:, -1].astype(float) + ds.n_grad_evals.values
    return ds.grad_cum.values[:, -1].astype(float) + ds.n_fwd_evals.values


@torch.no_grad()
def phys_q(x, p, step):
    u = torch.tensor(x)
    own, cpl = tendency_terms(u, p)
    with torch.enable_grad():
        lam = ftle(step, u, 10).detach()
    return {"E_f": energy_terms(u, p)["E_f"].numpy(), "f_fast": (own + cpl)[:, :3].numpy(), "ftle": lam.numpy()}


def truth_bases(truth, split, ds, p, t=0):
    """BLV / FLV [n, 6, 6] at x_t(t) in the TRUTH dynamics (cached per truth / split / t; t > 0: QR along the past +
    t steps, backward along the rest, as cl63_v5_weak_sweep.bases_at)."""
    f = RES / "bases" / (f"{truth}_{split}.npz" if t == 0 else f"{truth}_{split}_t{t}.npz")
    if f.exists():
        z = np.load(f)
        if len(z["blv"]) == ds.sizes["ic"]:
            return torch.tensor(z["blv"]), torch.tensor(z["flv"])
    past = torch.tensor(ds.x_true_past.values[:, ::-1].copy())             # time order, last = t0
    fut = torch.tensor(ds.x_true.values)
    blv, flv = lyapunov_bases(CL63Model(p).step, torch.cat([past, fut[:, 1:t + 1]], 1), fut[:, t:])
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_suffix(f".{os.getpid()}.npz")
    np.savez(tmp, blv=blv.numpy(), flv=flv.numpy())
    tmp.replace(f)
    return blv, flv


def balance(x, xt0, bas, step, cl):
    """|a5|, |a6|, a6 share of e = x - x_t(0) (truth CLVs) and the tendency anomaly r_f (estimation model)."""
    e = torch.tensor(x - xt0)
    _, a5, a6 = split3(e, *bas)
    ne = np.linalg.norm(x - xt0, axis=1)
    a6 = a6.numpy()
    sh = shock(step, x, cl)
    with np.errstate(invalid="ignore", divide="ignore"):
        share = np.where(ne > 0, a6 / ne, np.nan)
    return {"a5": a5.numpy(), "a6": a6, "a6_share": share, "rf_fast": sh["rf_fast"], "rf_slow": sh["rf_slow"]}


def cases(truth, model, con, splits=("test", "sel", "train")):
    """Per-case metrics of every learner record of one problem -> one CSV per split."""
    torch.set_default_dtype(torch.float64)
    CASES.mkdir(parents=True, exist_ok=True)
    for split in splits:
        tf = rec_path(truth, model, con, TEACHER, split)
        if not tf.exists():
            print("no teacher record", truth, model, con, split)
            continue
        T = xr.load_dataset(tf)
        P = setup(model, con, split, T.sizes["ic"], data_dir=TRUTH_DIRS[truth])
        ds0, cost, step = P["ds"], P["cost"], P["step"]
        p = truth_params(ds0)
        tstep = CL63Model(p).step
        xt = ds0.x_true.values
        L = cost.cfg.window
        Qt = phys_q(xt[:, 0], p, tstep)
        sd = {k: float(np.std(Qt[k])) for k in ("E_f", "ftle")}
        jstar = T.J_iter.values[:, -1]
        bas = truth_bases(truth, split, ds0, p)
        cbas = {t: truth_bases(truth, split, ds0, p, t) for t in C1_TS} if CPL else None
        xtt = torch.tensor(xt)

        def cpl(x0, ok):                                    # C1 / C2 (grid v6); diverged: NaN
            if not CPL:
                return {}
            c = coupled_consistency(step, torch.tensor(x0), xtt, cbas)
            return {k: np.where(ok, v, np.nan) for k, v in c.items()}
        cl = Cloud(np.load(CLOUDS / f"{model}.npy"))
        nc = len(xt)
        rows = []
        for ref in REFS:                                    # first guess / true initial state, same metrics
            x0 = P["x0_b"].numpy() if ref == "x_b" else xt[:, 0]
            c = torch.tensor(x0)
            if P["weak"]:
                c = cost.pack(c, torch.zeros(nc, cost.cfg.n_obs - 1, x0.shape[1]))
            tr = analysis_trajectory(step, c, cost, F_LEADS).numpy()
            err = tr[:, L + 1:L + 1 + F_LEADS] - xt[:, L + 1:L + 1 + F_LEADS]
            fc = np.sqrt((err ** 2).mean(2)).mean(1)
            Qa = phys_q(x0, p, tstep)
            fa, ft = Qa["f_fast"], Qt["f_fast"]
            nan = np.full(nc, np.nan)
            rows.append(pd.DataFrame({
                "learner": ref, "ic_id": np.arange(nc), "ok": True, "blown": ~(fc < BLOWUP), "unit": "",
                "ic": np.linalg.norm(x0 - xt[:, 0], axis=1), "fc": np.where(fc < BLOWUP, fc, nan),
                **balance(x0, xt[:, 0], bas, step, cl),
                "dE_fast": np.abs(Qa["E_f"] - Qt["E_f"]) / sd["E_f"],
                "cos_fast": (fa * ft).sum(1) / (np.linalg.norm(fa, axis=1) * np.linalg.norm(ft, axis=1) + 1e-300),
                "dftle": np.abs(Qa["ftle"] - Qt["ftle"]) / sd["ftle"], "cost": nan, "runs": nan,
                **cpl(x0, np.ones(nc, bool))}))
        for lr in LEARNERS + ST + MEMORY:
            f = rec_path(truth, model, con, lr, split)
            if not f.exists():
                continue
            ds = xr.load_dataset(f)
            c = torch.tensor(ds.control_final.values)
            x0 = ds.x0_a.values
            ok = np.isfinite(ds.J_iter.values[:, -1]) & np.isfinite(x0).all(1) & (np.abs(x0).max(1) < BLOWUP)
            cs = torch.where(torch.tensor(ok)[:, None], torch.nan_to_num(c), P["cost"].pack(
                P["x0_b"], torch.zeros(len(ok), cost.cfg.n_obs - 1, P["x0_b"].shape[1])) if P["weak"] else P["x0_b"])
            tr = analysis_trajectory(step, cs, cost, F_LEADS).numpy()
            err = tr[:, L + 1:L + 1 + F_LEADS] - xt[:, L + 1:L + 1 + F_LEADS]
            fc = np.sqrt((err ** 2).mean(2)).mean(1)
            blown = ok & ~(fc < BLOWUP)
            xs = np.where(ok[:, None], x0, xt[:, 0])                # diverged: placeholder (metrics masked below)
            Qa = phys_q(xs, p, tstep)
            cost_t, unit = to_target(ds, jstar)
            fa, ft = Qa["f_fast"], Qt["f_fast"]
            cosf = (fa * ft).sum(1) / (np.linalg.norm(fa, axis=1) * np.linalg.norm(ft, axis=1) + 1e-300)
            nan = np.full(len(ok), np.nan)
            rows.append(pd.DataFrame({
                "learner": lr, "ic_id": np.arange(len(ok)), "ok": ok, "blown": blown, "unit": unit,
                "ic": np.where(ok, np.linalg.norm(x0 - xt[:, 0], axis=1), nan),
                "fc": np.where(ok & ~blown, fc, nan),
                **{k: np.where(ok, v, nan) for k, v in balance(xs, xt[:, 0], bas, step, cl).items()},
                "dE_fast": np.where(ok, np.abs(Qa["E_f"] - Qt["E_f"]) / sd["E_f"], nan),
                "cos_fast": np.where(ok, cosf, nan),
                "dftle": np.where(ok, np.abs(Qa["ftle"] - Qt["ftle"]) / sd["ftle"], nan),
                "cost": np.where(ok, cost_t, nan), "runs": runs(ds),
                **cpl(np.where(ok[:, None], x0, P["x0_b"].numpy()), ok)}))
        out = pd.concat(rows)
        out.insert(0, "split", split)
        out.insert(0, "constraint", con)
        out.insert(0, "model", model)
        out.insert(0, "truth", truth)
        out.to_csv(case_path(truth, model, con, split), index=False)
        print(f"{truth} {model} {con} {split}: {out.learner.nunique()} learners -> {case_path(truth, model, con, split)}")


# ---- tables ---------------------------------------------------------------------------------------------------------
def load_setting(probs, con, split):
    fs = [case_path(t, m, con, split) for t, m in probs]
    if not all(f.exists() for f in fs):
        return None
    return pd.concat([pd.read_csv(f) for f in fs])


def ms(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return "·" if x.size == 0 else f"{x.mean():.3g} ± {x.std():.3g}"


def cell_fmt(g: pd.DataFrame) -> dict:
    """Formatted metrics of one learner (pooled cases)."""
    div, blown = int((~g.ok).sum()), int(g.blown.sum())
    c = g.cost.values[np.isfinite(g.cost.values)]
    frac = c.size / max(int(g.ok.sum()), 1)
    unit = g.unit.iloc[0]
    r = g.runs.values[np.isfinite(g.runs.values)]
    ref = g.learner.iloc[0] in REFS
    return {"ic": ms(g.ic) + (f" (d={div})" if div else ""), "fc": ms(g.fc) + (f" (b={blown})" if blown else ""),
            "a6": ms(g.a6), "a6_share": ms(g.a6_share), "rf_fast": ms(g.rf_fast), "rf_slow": ms(g.rf_slow),
            "dE_fast": ms(g.dE_fast), "cos_fast": ms(g.cos_fast), "dftle": ms(g.dftle),
            "cost": "·" if ref else "not reached [0.00]" if c.size == 0 else f"{np.median(c):.3g} {unit} [{frac:.2f}]",
            "runs": "·" if r.size == 0 else f"{r.mean():.3g}", **{k: ms(g[k]) for k in C_KEYS if k in g}}


PHYS = [("a6", "‖a6‖ (t=0)"), ("a6_share", "a6 share"), ("rf_fast", "r_f fast"), ("rf_slow", "r_f slow")]
T1_COLS = [("ic", "IC"), ("fc", "fcst")] + PHYS + [("cost", "cost")]
T2_COLS = [("ic", "IC"), ("fc", "fcst RMSE")] + PHYS + [("runs", "model runs / case")]
T2B_COLS = [("ic", "IC"), ("dE_fast", "ΔE fast"), ("cos_fast", "cos fast"), ("dftle", "ΔFTLE")]
T4_COLS = ([(f"a{j}_{t}", f"‖a{j}‖ (t={t})") for j in (5, 6) for t in C1_TS]           # grid v6: C1 / C2
           + [(f"{k}{t}", f"{lab} ({t})") for t in (40, 160, 320) for k, lab in (("s2f", "slow→fast"), ("f2s", "fast→slow"))])


def fmt_all(df) -> dict:
    """Formatted metrics of the learners whose records cover every case of the setting (= the teacher's); a learner
    with missing records (campaign still running) is left out and printed as 'running'."""
    n_t = int((df.learner == TEACHER).sum())
    return {lr: cell_fmt(g) for lr, g in df.groupby("learner") if len(g) == n_t}


RUN = "running"


def table1(df) -> list:
    head = "| input | " + " | ".join(f"{s}: {lab}" for s in STRATS for _, lab in T1_COLS) + " |"
    out = [head, "|---|" + "---|" * (len(T1_COLS) * len(STRATS))]
    F = fmt_all(df)
    for x in INPUTS:
        row = [f"-{x} {INPUT_LAB[x]}"]
        for s in STRATS:
            f = F.get(f"{s}-{x}")
            row += [f[k] for k, _ in T1_COLS] if f else [RUN] * len(T1_COLS)
        out.append("| " + " | ".join(row) + " |")
    t = F.get(TEACHER)
    if t:
        out.append("| L-BFGS teacher (ref.) | " + " | ".join([t[k] for k, _ in T1_COLS] * len(STRATS)) + " |")
    for ref, lab in REFS.items():
        if F.get(ref):
            out.append(f"| {lab} | " + " | ".join([F[ref][k] for k, _ in T1_COLS] * len(STRATS)) + " |")
    return out


def table3(df, cols=T2_COLS) -> list:
    """Delta-H without (xkgo) / with (xkgm: M9 UO-E law, own L-BFGS memory + L-BFGS base) memory."""
    out = ["| learner | " + " | ".join(lab for _, lab in cols) + " |", "|---|" + "---|" * len(cols)]
    F = fmt_all(df)
    for c in MEM_ROWS + [TEACHER]:
        f = F.get(c)
        out.append(f"| {LABEL.get(c, c)} | " + " | ".join(f[k] if f else RUN for k, _ in cols) + " |")
    return out


def select_rollout(sel):
    """(cell, flagged, score rows, teacher runs) on the selection split."""
    t_runs = float(sel[sel.learner == TEACHER].runs.mean())
    rows = []
    for c in ARCH["rollout"]:
        g = sel[sel.learner == c]
        if g.empty:
            continue
        fc, r = float(np.nanmedian(g.fc)) if g.fc.notna().any() else np.nan, float(g.runs.mean())
        rows.append((c, fc, r, r <= t_runs))
    ok = [r for r in rows if np.isfinite(r[1])]
    cheap = [r for r in ok if r[3]]
    best = min(cheap or ok, key=lambda r: r[1]) if ok else None
    return (best[0] if best else None), (not cheap), rows, t_runs


def table2(df, roll, flagged, cols=T2_COLS) -> list:
    out = ["| architecture | selected variant | " + " | ".join(lab for _, lab in cols) + " |",
           "|---|---|" + "---|" * len(cols)]
    F = fmt_all(df)
    for arch, cands in ARCH.items():
        c = roll if arch == "rollout" else cands[0]
        f = F.get(c) if c else None
        name = (LABEL.get(c, c) + (" †" if arch == "rollout" and flagged else "")) if c else RUN
        out.append(f"| {arch} | {name} | " + (" | ".join(f[k] for k, _ in cols) if f else
                                              " | ".join(RUN for _ in cols)) + " |")
    t = F.get(TEACHER)
    if t:
        out.append("| (reference) | L-BFGS teacher | " + " | ".join(t[k] for k, _ in cols) + " |")
    for ref, lab in REFS.items():
        if F.get(ref):
            out.append(f"| (reference) | {lab} | " + " | ".join(F[ref][k] for k, _ in cols) + " |")
    return out


def tables(split="test"):
    lines = [f"# M10 grid {GRID} — coupled L63, M9 tables ({split} split"
             f"{f', first {N_EVAL} train cases' if split == 'train' else ''})",
             "", "Source: src/cl63_v4_report.py (definitions in its docstring); learners src/cl63_v4.py. Cells: mean ± std "
             "over the pooled cases (cost: median [fraction reached]). Inputs -x (x) | -xk (x, k) | -xkg (x, k, ∇J) | "
             "-xkgo (x, k, ∇J, yᵒᵇˢ); SR / SI / UR = rollout trained on reconstruction error / teacher imitation / J; "
             "Delta-H = hybrid delta (-xkgm: + own L-BFGS memory, L-BFGS base, M9 UO-E law); LG-S-local = learned local tangent-linear operators + "
             "L-BFGS. Physical consistency (balance): |a6| = fast-stable CLV-6 part of the IC error at t = 0 (truth dynamics), "
             "a6 share = |a6| / |IC error|, r_f fast / slow = tendency anomaly vs the nearest estimation-attractor point "
             "(initialization shock); reference rows = first guess (no DA) and true initial state (sampling floor). "
             "Table 2b: truth-referenced ΔE fast, cos fast, ΔFTLE (10 steps). "
             "Seed 0. Table-2 rollout row selected on the sel split (appendix)." + GRID_NOTE, ""]
    appendix = ["## Appendix — Table-2 rollout selection on the sel split", "",
                "Median forecast RMSE and mean model runs per case of every rollout cell; eligible = runs <= teacher.", ""]
    for sc, label, probs, cons, note in SETTINGS:
        for con in cons:
            title = f"{sc} — {label} — {con}"
            df, sel = load_setting(probs, con, split), load_setting(probs, con, "sel")
            lines += [f"## {title}", ""]
            if df is None or sel is None:
                lines += ["(records incomplete)", ""]
                continue
            roll, flagged, rows, t_runs = select_rollout(sel)
            n_t = int((df.learner == TEACHER).sum())
            lines += [f"{note}. Problems: {', '.join(f'{m.upper()} | {t}' for t, m in probs)}; {n_t} cases.", "",
                      "**Table 1 — rollout learner: input x training strategy**", ""] + table1(df) + [
                      "", "**Table 2 — architecture (rollout row selected on sel)**", ""] + table2(df, roll, flagged) + [
                      "", "**Table 2b — truth-referenced physics (grid v4 / v5 columns)**", ""] + table2(
                          df, roll, flagged, T2B_COLS) + [
                      "", "**Table 3 — Delta-H memory: -xkgo vs -xkgm (+ 10 own L-BFGS (s, y) pairs, L-BFGS base direction)**",
                      ""] + table3(df) + [""] + ([
                      "**Table 4 — coupled consistency (C1: ‖a5‖ slow-stable / ‖a6‖ fast-stable CLV part of e(t) = "
                      "M_est^t(x₀) − x_t(t); C2: cross-subsystem transfer of the IC error, estimation model)**", ""]
                      + table2(df, roll, flagged, T4_COLS) + [""] if CPL else [])
            appendix += [f"### {title}", "", f"teacher runs / case on sel: {t_runs:.3g}", "",
                         "| rollout cell | median fcst RMSE (sel) | runs / case (sel) | eligible | selected |",
                         "|---|---|---|---|---|"]
            appendix += [f"| {c} | {fc:.3g} | {r:.3g} | {'yes' if e else 'no'} | "
                         f"{'**yes**' + (' †' if flagged else '') if c == roll else ''} |" for c, fc, r, e in rows] + [""]
    f = RES / f"m10{GRID}_tables_{split}{TABLE_SFX}.md"
    f.write_text("\n".join(lines + appendix) + "\n")
    print(f"-> {f.relative_to(ROOT)}")


if __name__ == "__main__":
    if sys.argv[1] == "cases":
        cases(sys.argv[2], sys.argv[3], sys.argv[4], tuple(sys.argv[5:]) or ("test", "sel", "train"))
    else:
        tables(sys.argv[2] if len(sys.argv) > 2 else "test")
