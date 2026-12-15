"""
M10 grid v5 — weak vs strong 4D-Var under model error (pilot 2026-12-14).

(a) PILOT SWEEP (done 2026-12-14): one factor at a time, OSSE truth F1, test cases 0..9.
    Baseline = v5 problem (window 160, obs of x and X every 40 steps, R = 4 I, static B per model x 4, own-model
    first guess). Configurations change ONE factor:
        base     L 160, obs x, X every 40, B x 4
        L320     window 320                  L480   window 480
        obs10    obs every 10 steps          all6   all 6 variables observed
        B1       B x 1 (no inflation)
    Models f1 (perfect, control), e1 (good emulator), e1b (bad). Runs: strong; weak Q = q I per obs interval,
    q in Q_GRID; weak Q_true (below; not for a perfect model, where eta_true = 0).
(b) GRID L320 (pilot decision 2026-12-14, set up, not run): the 22 v5 problems with window 320, strong vs weak Q_true
    (strong for the 12 (truth, model) pairs, weak Q_true for the 10 with model error).

Observations are regenerated from x_true with ONE shared noise draw per truth (seed NOISE_SEED, N(0, R) on a 10-step
grid up to t = 480, all 6 variables), so configurations differ only by the factor (the base is a new noise
realisation of the v5 problem). Q_true = diag variance of the true model error per obs interval,
eta_true_i = x_t(t_i) - M^obs_every(x_t(t_{i-1})), estimated on the same cases (oracle).
L-BFGS strong Wolfe, tol 1e-6, max 1000 iterations (Table-2 teacher settings).
Metrics per case: IC error |x0_a - x_t(0)|, forecast RMSE (leads 1..500 after the window end, 6 variables), a6 share
(truth CLVs at t0, as cl63_v4_report.balance), eta RMS, model runs. Diverged = non-finite or |x0| > 1e3 OR forecast
non-finite or |x| > 1e3 anywhere on the window + forecast trajectory (forecast check added 2026-12-14 after a
weak L480 forecast blew up unflagged).
Coupled consistency (L320 grid only; pilot 2026-12-14: the tendency / a6 metrics see the fast dynamics only):
C1 = slow-stable |a5| and fast-stable |a6| parts of e(t) = M_est^t(x0_a) − x_t(t) on the truth CLVs at t = 0, 40;
C2 = cross-component transfer: slow error from (fast_a, slow_t), fast error from (fast_t, slow_a), estimation model,
against the estimation model from x_t(0), t = 40, 160, 320 (definitions of cl63_report.py group 4); strong records
also hold the same metrics for x_b (no-DA row).

Records: pilot tmp/results/m10v5/weak_sweep/<cfg>/<truth>/<model>_<kind>[_q<q>].nc; grid (--grid) OUT_GRID/<truth>/

    python src/cl63_v5_weak_sweep.py lists [--n 10]       -> tmp/lists/m10v5_wsweep.txt        (pilot, truth F1)
    python src/cl63_v5_weak_sweep.py grid [--n 50]        -> tmp/lists/m10v5_wl320.txt         (22 problems, L320)
    python src/cl63_v5_weak_sweep.py run <cfg> <model> <strong|weak|qtrue> [q] [--truth F1] [--n N]
    python src/cl63_v5_weak_sweep.py report               -> tmp/results/m10v5/weak_sweep.md   (pilot)
    python src/cl63_v5_weak_sweep.py report_grid          -> tmp/results/m10v5/weak_l320_test.md
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dameta.coupled.cl63 import CL63Model, rollout_nograd  # noqa: E402
from dameta.coupled.da import (ROOT, SEED, CostD, analysis_trajectory, build_step, run_fourdvar_d,  # noqa: E402
                               truth_params)
from dameta.coupled.phys import lyapunov_bases, split3  # noqa: E402
from dameta.da.cost import CostConfig  # noqa: E402

SPLIT, N_PILOT, N_GRID = "test", 10, 50
DATA = {"L1": ROOT / "tmp/data_cl63v5", "F1": ROOT / "tmp/data_cl63v5_tF1", "F2": ROOT / "tmp/data_cl63v5_tF2"}
OUT = ROOT / "tmp/results/m10v5/weak_sweep"
OUT_GRID = ROOT / "tmp/results/m10v5/weak_l320"            # grid L320 records (with C1 / C2)
MODELS = ["f1", "e1", "e1b"]
Q_GRID = [0.3, 1, 3, 10, 30, 100]
NOISE_SEED, T_GRID, LMAX, N_AFTER, BLOWUP = 2026, 10, 480, 500, 1e3
CFGS = {"base": dict(L=160, every=40, obs="xX", binfl=4.0),
        "L320": dict(L=320, every=40, obs="xX", binfl=4.0),
        "L480": dict(L=480, every=40, obs="xX", binfl=4.0),
        "obs10": dict(L=160, every=10, obs="xX", binfl=4.0),
        "all6": dict(L=160, every=40, obs="all", binfl=4.0),
        "B1": dict(L=160, every=40, obs="xX", binfl=1.0)}
# grid L320: the 22 v5 problems (src/scripts/m10v4_lists.PROBLEMS) = strong for every pair, weak (Q_true) if model error
GRID_PAIRS = ([("F1", m) for m in ("f1", "e1", "e1b")] + [("F2", m) for m in ("f2", "e2", "e2b")]
              + [("L1", m) for m in ("f1", "f2", "e1", "e2", "e1b", "e2b")])
PERFECT = {("F1", "f1"), ("F2", "f2")}


def load_truth(truth: str, n: int):
    return xr.load_dataset(DATA[truth] / f"cl63_{SPLIT}_seed{SEED}.nc").isel(ic=slice(0, n))


def problem(cfg: str, truth: str, model: str, n: int, weak: bool, q=None, q_var=None):
    torch.set_default_dtype(torch.float64)
    c = CFGS[cfg]
    ds = load_truth(truth, n)
    xt = torch.tensor(ds.x_true.values)                                       # [n, 1161, 6], t = 0 .. 1160
    s2 = float(ds.attrs["sigma_o2"])
    gen = torch.Generator().manual_seed(NOISE_SEED)
    noise = torch.randn(ds.sizes["ic"], LMAX // T_GRID + 1, 6, generator=gen) * np.sqrt(s2)   # shared by every cfg
    t_obs = np.arange(0, c["L"] + 1, c["every"])
    y = xt[:, t_obs] + noise[:, t_obs // T_GRID]
    mask = torch.zeros(len(t_obs), 6)
    mask[:, [0, 3] if c["obs"] == "xX" else slice(None)] = 1.0
    y = y * mask                                                              # unobserved values unused (masked)
    d = DATA[truth]
    x0_b = torch.tensor(xr.load_dataset(d / f"cl63_{SPLIT}_seed{SEED}_bg_{model}.nc").x0_b.values[:n])
    b = torch.tensor(json.loads((d / f"static_B_seed{SEED}_bg_{model}.json").read_text())["B"]) * c["binfl"]
    b_inv = torch.linalg.inv(b).expand(len(x0_b), 6, 6).clone()
    ccfg = CostConfig(window=c["L"], obs_every=c["every"], sigma_o2=s2,
                      sigma_q=float(np.sqrt(q)) if q is not None else 0.1, q_var=q_var)
    step = build_step(model)
    return CostD(step, y, mask, x0_b, ccfg, weak=weak, b_inv=b_inv), step, xt


@torch.no_grad()
def q_true(cfg: str, truth: str, model: str, n: int):
    """Diagonal variance (6) of the true model error per obs interval on these cases (oracle), and its RMS."""
    c = CFGS[cfg]
    xt = torch.tensor(load_truth(truth, n).x_true.values)
    step = build_step(model)
    eta = []
    for t in range(c["every"], c["L"] + 1, c["every"]):
        u = xt[:, t - c["every"]]
        for _ in range(c["every"]):
            u = step(u)
        eta.append(xt[:, t] - u)
    eta = torch.stack(eta, 1)                                                 # [n, n_int, 6]
    return tuple(float(v) for v in (eta ** 2).mean((0, 1))), float(eta.pow(2).mean().sqrt())


C1_TS, C2_TS = (0, 40), (40, 160, 320)
C_KEYS = ([f"a{j}_{t}" for t in C1_TS for j in (5, 6)] + [f"a{j}sh_{t}" for t in C1_TS for j in (5, 6)]
          + [f"{k}{t}" for t in C2_TS for k in ("f2s", "s2f")])


def bases_at(truth: str, n: int, t: int):
    """Truth-dynamics BLV / FLV [n, 6, 6] at x_t(t) (t = 0: the v5 cache; else computed as cl63_report.bases and
    cached in tmp/results/m10v5/bases/<truth>_<split>_t<t>.npz, atomic write)."""
    if t == 0:
        z = np.load(ROOT / "tmp/results/m10v5/bases" / f"{truth}_{SPLIT}.npz")
        return torch.tensor(z["blv"][:n]), torch.tensor(z["flv"][:n])
    f = ROOT / "tmp/results/m10v5/bases" / f"{truth}_{SPLIT}_t{t}.npz"
    if f.exists():
        z = np.load(f)
        if len(z["blv"]) >= n:
            return torch.tensor(z["blv"][:n]), torch.tensor(z["flv"][:n])
    ds = load_truth(truth, n)
    past0 = torch.tensor(ds.x_true_past.values[:, ::-1].copy())             # time order, last = t0
    fut = torch.tensor(ds.x_true.values)
    blv, flv = lyapunov_bases(CL63Model(truth_params(ds)).step, torch.cat([past0, fut[:, 1:t + 1]], 1), fut[:, t:])
    tmp = f.with_suffix(f".{np.random.randint(1 << 30)}.npz")
    np.savez(tmp, blv=blv.numpy(), flv=flv.numpy())
    tmp.replace(f)
    return blv, flv


@torch.no_grad()
def coupled(truth: str, step, x0: torch.Tensor, xt: torch.Tensor) -> dict:
    """Coupled consistency (cl63_report.py group 4, decisions.md 2026-12-08) of an IC x0 [n, 6]:
    C1  e(t) = M_est^t(x0) − x_t(t) (IC only) split on the truth CLVs: |a5| slow-stable (CLV 5, −1.47 / TU),
        |a6| fast-stable (CLV 6, −14.5 / TU) and their shares of |e(t)|, t in C1_TS;
    C2  cross-component transfer: estimation model from (fast of x0, slow of x_t(0)) -> slow error, and from
        (fast of x_t(0), slow of x0) -> fast error, against the estimation model from x_t(0), t in C2_TS."""
    n = len(x0)
    out = {}
    traj = torch.nan_to_num(rollout_nograd(step, x0, max(C1_TS)), nan=1e6)
    for t in C1_TS:
        e = traj[:, t] - xt[:, t]
        _, a5, a6 = split3(e, *bases_at(truth, n, t))
        ne = e.norm(dim=1)
        out[f"a5_{t}"], out[f"a6_{t}"] = a5.numpy(), a6.numpy()
        out[f"a5sh_{t}"], out[f"a6sh_{t}"] = (a5 / ne).numpy(), (a6 / ne).numpy()
    x_t0 = xt[:, 0]
    T = max(C2_TS)
    ref = rollout_nograd(step, x_t0, T)
    tf = torch.nan_to_num(rollout_nograd(step, torch.cat([x0[:, :3], x_t0[:, 3:]], 1), T), nan=1e6)
    ts = torch.nan_to_num(rollout_nograd(step, torch.cat([x_t0[:, :3], x0[:, 3:]], 1), T), nan=1e6)
    for t in C2_TS:
        out[f"f2s{t}"] = (tf[:, t, 3:] - ref[:, t, 3:]).norm(dim=1).numpy()
        out[f"s2f{t}"] = (ts[:, t, :3] - ref[:, t, :3]).norm(dim=1).numpy()
    return out


def run(cfg, truth, model, kind, q, n, grid_run=False):
    weak = kind != "strong"
    assert not (kind == "qtrue" and (truth, model) in PERFECT), "Q_true = 0 for a perfect model"
    qv, eta_true_rms = (q_true(cfg, truth, model, n) if kind == "qtrue" else (None, np.nan))
    cost, step, xt = problem(cfg, truth, model, n, weak, q=q if kind == "weak" else None, q_var=qv)
    torch.set_num_threads(1)
    r = run_fourdvar_d(cost, "lbfgs_wolfe", 1.0, 1000, 1e-6)
    c = torch.tensor(r["control_final"])
    x0 = c[:, :6]
    L = cost.cfg.window
    traj = analysis_trajectory(step, c, cost, N_AFTER)
    fc = (traj[:, L + 1:] - xt[:, L + 1:L + 1 + N_AFTER]).pow(2).mean((1, 2)).sqrt().numpy()
    e = (x0 - xt[:, 0])
    ic = e.norm(dim=1).numpy()
    z = np.load(ROOT / "tmp/results/m10v5/bases" / f"{truth}_{SPLIT}.npz")
    _, _, a6 = split3(e, torch.tensor(z["blv"][:len(e)]), torch.tensor(z["flv"][:len(e)]))
    eta = c[:, 6:].pow(2).mean(1).sqrt().numpy() if weak else np.zeros(len(e))
    with torch.no_grad():
        t = cost.terms(*cost.unpack(c))
    tmax = torch.nan_to_num(traj.abs(), nan=np.inf).amax((1, 2)).numpy()
    bad = (~np.isfinite(ic) | (x0.abs().max(1).values.numpy() > BLOWUP)
           | ~np.isfinite(fc) | (tmax > BLOWUP))
    tag = f"{model}_{kind}" + (f"_q{q:g}" if kind == "weak" else "")
    d = (OUT_GRID if grid_run else OUT / cfg) / truth
    d.mkdir(parents=True, exist_ok=True)
    cpl = {}
    if grid_run:                                                # coupled consistency C1 / C2 (pilot 2026-12-14)
        x0c = torch.where(torch.tensor(bad)[:, None], cost.x0_b, x0)        # diverged -> first guess (as v4 report)
        cpl = {k: ("case", v) for k, v in coupled(truth, step, x0c, xt).items()}
        if kind == "strong":                                    # no-DA reference: the first guess, same metrics
            cpl.update({f"{k}_xb": ("case", v) for k, v in coupled(truth, step, cost.x0_b, xt).items()})
    xr.Dataset({"ic": ("case", ic), "fc": ("case", fc), "a6_share": ("case", (a6.numpy() / ic)),
                "eta_rms": ("case", eta), "J": ("case", t["J"].numpy()), "Jq": ("case", t["Jq"].numpy()),
                "runs": ("case", r["n_grad_evals"].astype(float)), "diverged": ("case", bad),
                "x0_a": (("case", "var"), x0.numpy()), **cpl},
               attrs={"cfg": cfg, "truth": truth, "model": model, "kind": kind, "q": -1.0 if q is None else q,
                      "q_var": json.dumps(qv), "eta_true_rms": eta_true_rms, "wall_s": r["wall_s"],
                      **{k: str(v) for k, v in CFGS[cfg].items()}}).to_netcdf(d / f"{tag}.nc")
    print(f"{cfg} {truth} {tag}: IC {np.nanmean(np.where(bad, np.nan, ic)):.3f} fc {np.nanmean(fc):.3f} "
          f"eta {eta.mean():.3f} (true {eta_true_rms:.3f}) diverged {bad.sum()} wall {r['wall_s']:.0f}s")


def _line(cfg, truth, m, kind, q, n, log, grid_run=False):
    tag = f"{cfg}_{truth}_{m}_{kind}" + (f"_q{q:g}" if q is not None else "")
    return (f"python src/cl63_v5_weak_sweep.py run {cfg} {m} {kind} {'' if q is None else q} --truth {truth} "
            f"--n {n}{' --grid' if grid_run else ''} > {log}/{tag}.log 2>&1")


def write_list(lines, name, log):
    f = ROOT / "tmp/lists" / name
    f.parent.mkdir(parents=True, exist_ok=True)
    (ROOT / log).mkdir(parents=True, exist_ok=True)
    f.write_text("\n".join(lines) + "\n")
    print(f"{len(lines)} lines -> {f}")


def lists(n):
    log = "tmp/logs/m10v5/wsweep"
    lines = []
    for cfg in CFGS:
        for m in MODELS:
            runs = [("strong", None)] + [("weak", q) for q in Q_GRID] + ([("qtrue", None)] if m != "f1" else [])
            lines += [_line(cfg, "F1", m, k, q, n, log) for k, q in runs]
    lines.sort(key=lambda s: -("L480" in s) * 2 - ("L320" in s) - ("obs10" in s))     # longest first
    write_list(lines, "m10v5_wsweep.txt", log)


def grid(n):
    log = "tmp/logs/m10v5/wl320"
    lines = [_line("L320", t, m, "strong", None, n, log, True) for t, m in GRID_PAIRS]
    lines += [_line("L320", t, m, "qtrue", None, n, log, True) for t, m in GRID_PAIRS if (t, m) not in PERFECT]
    write_list(sorted(lines, key=lambda s: "strong" in s), "m10v5_wl320.txt", log)      # weak (slower) first


def ms(a):
    a = a[np.isfinite(a)]
    return f"{a.mean():.2f} ± {a.std():.2f}" if len(a) else "·"


def dic(st, r):
    """Paired IC(strong) - IC(row), cases valid in both: mean ± standard error."""
    ok = ~st.diverged.values & ~r.diverged.values
    dd = st.ic.values[ok] - r.ic.values[ok]
    return f"{dd.mean():+.2f} ± {dd.std() / np.sqrt(len(dd)):.2f}" if len(dd) else "·"


def row(name, r, st=None):
    ok = ~r.diverged.values
    eta = ms(r.eta_rms.values[ok]) + (f" ({r.attrs['eta_true_rms']:.2f})" if r.attrs["kind"] == "qtrue" else "")
    return (f"| {name} | {ms(r.ic.values[ok])} | {dic(st, r) if st is not None else '·'} | {ms(r.fc.values[ok])} | "
            f"{ms(r.a6_share.values[ok])} | {eta} | {r.runs.values.mean():.0f} | {int((~ok).sum())} |")


HEAD = "| run | IC | dIC vs strong | fcst | a6 share | eta | runs | d |\n|---|---|---|---|---|---|---|---|"
LEGEND = ("Cells mean ± std over cases (diverged left out, count d). IC = |x0_a − x_t(0)|; fcst = RMSE leads 1..500 "
          "after the window end; a6 = fast-stable share of the IC error; eta = RMS of the weak control (Q_true row: "
          "true eta RMS in brackets); dIC = paired mean of IC(strong) − IC(row) with its standard error (> 0: row "
          "better than strong); runs = gradient evaluations per case.")


C_COLS = [("a5_0", "|a5(0)| slow-st"), ("a6_0", "|a6(0)| fast-st"), ("a5sh_0", "a5 share (0)"),
          ("a6sh_0", "a6 share (0)"), ("a5_40", "|a5(40)|"), ("a6_40", "|a6(40)|"),
          ("f2s40", "fast→slow (40)"), ("f2s160", "fast→slow (160)"), ("f2s320", "fast→slow (320)"),
          ("s2f40", "slow→fast (40)"), ("s2f160", "slow→fast (160)"), ("s2f320", "slow→fast (320)")]
C_HEAD = ("| run | " + " | ".join(h for _, h in C_COLS) + " |\n|---|" + "---|" * len(C_COLS))
C_LEGEND = ("C1: e(t) = M_est^t(x0) − x_t(t) (IC only) on the truth CLVs, |a5| slow-stable (CLV 5) and |a6| "
            "fast-stable (CLV 6) parts and their shares of |e(t)|, t = 0, 40 steps. C2: slow error at t of the "
            "estimation model run from (fast of x0, slow of x_t(0)) [fast→slow], fast error from (fast of x_t(0), "
            "slow of x0) [slow→fast], both against the estimation model run from x_t(0); t = 40, 160, 320 steps. "
            "Diverged analyses are replaced by x_b (as cl63_report). No-DA row = x_b.")


def crow(name, r, sfx=""):
    return f"| {name} | " + " | ".join(ms(r[k + sfx].values) for k, _ in C_COLS) + " |"


def report():
    out = ["# Pilot sweep — weak vs strong 4D-Var (L-BFGS), one factor at a time, OSSE truth F1, test cases 0..9", "",
           "Source: src/cl63_v5_weak_sweep.py, records tmp/results/m10v5/weak_sweep/<cfg>/F1/. Baseline = v5 problem "
           "(window 160, obs x, X every 40, B x 4) with a new shared obs-noise draw; each configuration changes one "
           "factor. " + LEGEND, ""]
    for cfg in CFGS:
        for m in MODELS:
            d = OUT / cfg / "F1"
            if not (d / f"{m}_strong.nc").exists():
                continue
            st = xr.load_dataset(d / f"{m}_strong.nc")
            out += [f"## {cfg} ({', '.join(f'{k}={v}' for k, v in CFGS[cfg].items())}) | model {m.upper()}", "", HEAD,
                    row("strong", st)]
            for q in Q_GRID:
                if (d / f"{m}_weak_q{q:g}.nc").exists():
                    out.append(row(f"weak q={q:g}", xr.load_dataset(d / f"{m}_weak_q{q:g}.nc"), st))
            if (d / f"{m}_qtrue.nc").exists():
                out.append(row("weak Q_true", xr.load_dataset(d / f"{m}_qtrue.nc"), st))
            out.append("")
    (ROOT / "tmp/results/m10v5/weak_sweep.md").write_text("\n".join(out) + "\n")
    print("\n".join(out))


def report_grid():
    out = ["# Grid L320 — strong vs weak (Q_true) 4D-Var (L-BFGS) on the 22 v5 problems, window 320 (test split)", "",
           "Source: src/cl63_v5_weak_sweep.py grid, records tmp/results/m10v5/weak_l320/<truth>/. v5 problem "
           "with window 320 (obs x, X every 40, B x 4, own-model first guess), shared obs-noise draw. " + LEGEND
           + " " + C_LEGEND, ""]
    for t, m in GRID_PAIRS:
        d = OUT_GRID / t
        if not (d / f"{m}_strong.nc").exists():
            continue
        st = xr.load_dataset(d / f"{m}_strong.nc")
        wk = xr.load_dataset(d / f"{m}_qtrue.nc") if (d / f"{m}_qtrue.nc").exists() else None
        out += [f"## truth {t} | model {m.upper()}", "", HEAD, row("strong", st)]
        if wk is not None:
            out.append(row("weak Q_true", wk, st))
        if "a5_0" in st:
            out += ["", "Coupled consistency (C1, C2):", "", C_HEAD, crow("no DA (x_b)", st, "_xb"), crow("strong", st)]
            if wk is not None:
                out.append(crow("weak Q_true", wk))
        out.append("")
    (ROOT / "tmp/results/m10v5/weak_l320_test.md").write_text("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["lists", "grid", "run", "report", "report_grid"])
    ap.add_argument("rest", nargs="*")
    ap.add_argument("--n", type=int, default=None)
    ap.add_argument("--truth", default="F1", choices=list(DATA))
    ap.add_argument("--grid", action="store_true", help="grid L320 run: records in OUT_GRID, C1 / C2 metrics")
    a = ap.parse_args()
    if a.mode == "lists":
        lists(a.n or N_PILOT)
    elif a.mode == "grid":
        grid(a.n or N_GRID)
    elif a.mode == "report":
        report()
    elif a.mode == "report_grid":
        report_grid()
    else:
        cfg, model, kind = a.rest[:3]
        run(cfg, a.truth, model, kind, float(a.rest[3]) if kind == "weak" else None, a.n or N_PILOT, a.grid)
