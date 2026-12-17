"""
README figures and tables for the coupled slow-fast L63 (branch m10-coupled-l63, grid v6).

    python src/fig_readme_cl63.py <part> --root <worktree with tmp/data_cl63v6*, tmp/emulators_cl63, tmp/results/m10v6>
                                  [--out docs/figures] [--tab <dir for the markdown tables>]

parts
    attractor  fast (x, z) and slow (X, Z) attractors of the 7 models (1000 TU after a 20-TU spin-up)  -> cl63_attractor.png
    sameic     x(t), X(t) of every model from the true state of L1 test case 0                       -> cl63_same_ic.png
    twin       |Δ fast|, |Δ slow| between runs from x0 and x0 + 1e-3 (1,..,1)/sqrt6, test cases 0, 1  -> cl63_twin_ic.png
    growth     ensemble error growth (200 windows x 10 members) + decorrelation time and model quality
               over the 3.2-TU window (markdown)                                                     -> cl63_error_growth.png
    scheme     strong vs weak 4D-Var (L-BFGS teacher records) on one OSSE truth-F1 test case        -> cl63_4dv_scheme.png
    landscape  strong J of F1 / E1 / E1b on one plane through x_true, OSSE truth F1, one test case  -> cl63_4dv_landscape.png
    impact     IC error / forecast RMSE: no DA, strong, weak per (truth, model) pair (case CSVs)     -> cl63_4dv_impact.png
    tables     README tables from the grid-v6 case CSVs (mean ± std over the pooled test cases)
Nothing is recomputed for the tables / impact / scheme metrics: they read tmp/results/m10v6 (records, cases/*.csv).
"""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import xarray as xr

from dameta.coupled.cl63 import rollout_nograd
from dameta.coupled.da import analysis_trajectory, build_step, run_fourdvar_d, setup, subset

torch.set_default_dtype(torch.float64)

MODELS = ["l1", "f1", "f2", "e1", "e2", "e1b", "e2b"]
LABEL = {"l1": "L1 (truth)", "f1": "F1", "f2": "F2", "e1": "E1", "e2": "E2", "e1b": "E1b", "e2b": "E2b"}
# L1 = neutral ink; the 6 imperfect models on categorical slots 1-6 in fixed order (validated, light mode)
COLOR = {"l1": "#4a4a4a", "f1": "#257de0", "f2": "#f47230", "e1": "#00b894", "e2": "#f2a600", "e1b": "#ee7fac",
         "e2b": "#008a17"}
STRONG, WEAK, FG = "#257de0", "#f47230", "#9c9c9c"
DT, WIN, SIG_O = 0.01, 320, 2.0
FAST, SLOW = slice(0, 3), slice(3, 6)

plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "axes.edgecolor": "#9c9c9c",
                     "axes.titlesize": 9, "legend.frameon": False})


def steps(root):
    emu = Path(root) / "tmp/emulators_cl63"
    return {m: build_step(m, emu_dir=emu) for m in MODELS}


def l1_test(root):
    return xr.load_dataset(Path(root) / "tmp/data_cl63v6/cl63_test_seed42.nc")


def shade(ax):
    ax.axvspan(0, WIN * DT, color="#f2f2f2", zorder=0, lw=0)


def save(fig, out, name):
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / name, dpi=150, bbox_inches="tight")
    print("wrote", out / name)


# ---- 1. models ---------------------------------------------------------------------------------------------------
def attractor(a):
    st, x0 = steps(a.root), torch.tensor(l1_test(a.root).x_true.values[0, 0])[None]
    fig, ax = plt.subplots(2, 7, figsize=(15, 4.6), sharex="row", sharey="row")
    for j, m in enumerate(MODELS):
        u = rollout_nograd(st[m], x0, 2000)[:, -1]
        tr = rollout_nograd(st[m], u, 100000, every=2)[0].numpy()
        for i, (p, q, lab) in enumerate([(0, 2, ("x", "z")), (3, 5, ("X", "Z"))]):
            ax[i, j].plot(tr[:, p], tr[:, q], lw=0.1 if i == 0 else 0.15, color=COLOR[m])
            ax[i, j].set_xlabel(lab[0])
            if j == 0:
                ax[i, j].set_ylabel(("fast  " if i == 0 else "slow  ") + lab[1])
        ax[0, j].set_title(LABEL[m])
    fig.tight_layout()
    save(fig, a.out, "cl63_attractor.png")


def same_ic(a):
    st, ds = steps(a.root), l1_test(a.root)
    xt = ds.x_true.values[0]
    x0 = torch.tensor(xt[0])[None]
    n = xt.shape[0] - 1
    t = np.arange(n + 1) * DT
    fam = {"F1 family": ["f1", "e1", "e1b"], "F2 family": ["f2", "e2", "e2b"]}
    fig, ax = plt.subplots(2, 2, figsize=(12, 5), sharex=True, sharey="row")
    for j, (name, ms) in enumerate(fam.items()):
        for i, (v, lab) in enumerate([(0, "x (fast)"), (3, "X (slow)")]):
            shade(ax[i, j])
            ax[i, j].plot(t, xt[:, v], color="#bdbdbd", lw=2.2, label="L1 (truth)")
            for m in ms:
                tr = rollout_nograd(st[m], x0, n)[0].numpy()
                ax[i, j].plot(t, tr[:, v], color=COLOR[m], lw=1.0, label=LABEL[m])
            ax[i, j].set_ylabel(lab)
        ax[0, j].set_title(name)
        ax[0, j].legend(ncol=4, loc="lower left", bbox_to_anchor=(0, 1.08), fontsize=8)
        ax[1, j].set_xlabel("t (TU); shaded = 3.2-TU assimilation window")
    fig.tight_layout()
    save(fig, a.out, "cl63_same_ic.png")


def twin(a):
    st, ds = steps(a.root), l1_test(a.root)
    n = 1160
    t = np.arange(n + 1) * DT
    d = torch.ones(6) / np.sqrt(6.0)
    fig, ax = plt.subplots(2, 2, figsize=(12, 5), sharex=True, sharey=True)
    for j, case in enumerate([0, 1]):
        x0 = torch.tensor(ds.x_true.values[case, 0])[None]
        for m in MODELS:
            e = (rollout_nograd(st[m], x0, n) - rollout_nograd(st[m], x0 + 1e-3 * d, n))[0].numpy()
            for i, sl in enumerate([FAST, SLOW]):
                ax[i, j].semilogy(t, np.linalg.norm(e[:, sl], axis=1), color=COLOR[m], lw=1.0, label=LABEL[m])
        for i, lab in enumerate(["|Δ fast| (x, y, z)", "|Δ slow| (X, Y, Z)"]):
            shade(ax[i, j])
            ax[i, j].set_ylabel(lab)
        ax[0, j].set_title(f"test case {case}")
        ax[1, j].set_xlabel("t (TU); shaded = 3.2-TU assimilation window")
    ax[0, 0].legend(ncol=4, loc="lower right", fontsize=8)
    fig.tight_layout()
    save(fig, a.out, "cl63_twin_ic.png")


def growth(a):
    """members = M^tau(x_t(t0 - tau) + eps), eps ~ N(0, 2 I6), tau = 0.5 TU; error = member - the model's own control
    M^tau(x_t(t0 - tau)); median over 200 windows x 10 members. Decorrelation per subsystem:
    rho(t) = 1 - |d_s(t)|^2 / (2 sum_{v in s} sigma_v^2) (sigma_v^2 = L1 climatological variance), T_dec = first lead
    with rho < 0.5 (TU after t0)."""
    st, ds = steps(a.root), l1_test(a.root)
    tau, n_mem, n_lead = 50, 10, 1160
    xp = torch.tensor(ds.x_true_past.values[:, tau])                       # x_t(t0 - tau), 200 windows
    g = torch.Generator().manual_seed(0)
    eps = torch.randn(xp.shape[0], n_mem, 6, generator=g) * np.sqrt(2.0)
    var = ds.x_true.values.reshape(-1, 6).var(0)
    sat = {s: 2 * var[sl].sum() for s, sl in [("fast", FAST), ("slow", SLOW)]}
    t = np.arange(n_lead + 1) * DT
    xt = ds.x_true.values                                                  # [200, 1161, 6] (L1 truth)
    fig, ax = plt.subplots(1, 2, figsize=(12, 3.8), sharey=True)
    rows_dec, rows_q = [], []
    for m in MODELS:
        ctrl = rollout_nograd(st[m], xp, tau + n_lead)[:, tau:]           # [200, n_lead + 1, 6]
        mem = rollout_nograd(st[m], (xp[:, None] + eps).reshape(-1, 6), tau + n_lead)[:, tau:]
        dd = (mem.reshape(xp.shape[0], n_mem, n_lead + 1, 6) - ctrl[:, None]).numpy()
        dec = {}
        for i, (s, sl) in enumerate([("fast", FAST), ("slow", SLOW)]):
            e2 = (dd[..., sl] ** 2).sum(-1)                                # [200, 10, T]
            rms = np.sqrt(e2 / 3)
            ax[i].semilogy(t, np.median(rms, axis=(0, 1)), color=COLOR[m], lw=1.2, label=LABEL[m])
            below = (1 - e2 / sat[s]) < 0.5
            td = np.where(below.any(-1), below.argmax(-1), n_lead) * DT
            dec[s] = np.percentile(td, [50, 5, 95])
        rows_dec.append((m, dec))
        # model quality from the TRUE state, against the L1 truth (200 test cases), / sigma_o
        fr = rollout_nograd(st[m], torch.tensor(xt[:, 0]), n_lead).numpy()
        err = fr - xt[:, :n_lead + 1]
        q = {}
        for s, sl in [("all", slice(0, 6)), ("fast", FAST), ("slow", SLOW)]:
            r = np.sqrt((err[..., sl] ** 2).mean(-1)) / SIG_O               # [200, T]
            q[s] = (r[:, 1:21].mean(1), r[:, 1:WIN + 1].mean(1))          # m (20 steps), w (window)
        r_all = np.sqrt((err ** 2).mean(-1)) / SIG_O
        exc = r_all[:, 1:] > 1.0
        valid = np.where(exc.any(1), exc.argmax(1) + 1, np.inf) * DT
        rows_q.append((m, q, np.median(valid)))
    for i, s in enumerate(["fast", "slow"]):
        shade(ax[i])
        ax[i].axhline(np.sqrt(sat[s] / 3), color="#9c9c9c", ls=":", lw=1)
        ax[i].set_title(f"{s} subsystem")
        ax[i].set_xlabel("lead after t0 (TU); shaded = window; dotted = saturation √(2σ²)")
    ax[0].set_ylabel("median RMS error (member − own control)")
    ax[0].legend(ncol=2, fontsize=8, loc="lower right")
    fig.tight_layout()
    save(fig, a.out, "cl63_error_growth.png")
    lines = ["| model | T_dec fast: median [5 %, 95 %] | T_dec slow: median [5 %, 95 %] |", "|---|---|---|"]
    fmt = lambda v: f"> {n_lead * DT:.1f}" if v >= n_lead * DT else f"{v:.2f}"
    lines += [f"| {LABEL[m]} | " + " | ".join("{} [{}, {}]".format(*map(fmt, d[s])) for s in ("fast", "slow")) + " |"
              for m, d in rows_dec]
    lines += ["", "| model | m vs L1 | m fast / slow | w vs L1 (3.2 TU) | w fast / slow | valid time (TU, median) |",
              "|---|---|---|---|---|---|"]
    for m, q, v in rows_q:
        if m == "l1":
            continue
        f = lambda x: f"{x.mean():.3f}"
        fw = lambda x: f"{x.mean():.2f} ± {x.std():.2f}"
        lines.append(f"| {LABEL[m]} | {f(q['all'][0])} | {f(q['fast'][0])} / {f(q['slow'][0])} | {fw(q['all'][1])} | "
                     f"{q['fast'][1].mean():.2f} / {q['slow'][1].mean():.2f} | {v:.2f} |")
    (Path(a.tab) / "growth.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


# ---- 2. 4D-Var -----------------------------------------------------------------------------------------------------
def scheme(a):
    root = Path(a.root)
    ddir, rdir = root / "tmp/data_cl63v6_tF1", root / "tmp/results/m10v6/F1"
    emu = root / "tmp/emulators_cl63"
    cs = pd.read_csv(root / "tmp/results/m10v6/cases/F1_e1b_strong_test.csv")
    cw = pd.read_csv(root / "tmp/results/m10v6/cases/F1_e1b_weak_test.csv")
    ics = cs[cs.learner == "teacher"].set_index("ic_id").ic
    icw = cw[cw.learner == "teacher"].set_index("ic_id").ic
    dic = (ics - icw).sort_values()
    case = int(dic.index[len(dic) // 2])                       # median strong - weak IC gain of the bad emulator
    print("case", case, "dIC", dic[case])
    n_after = 300
    rows = [("f1", ["strong"]), ("e1", ["strong", "weak"]), ("e1b", ["strong", "weak"])]
    fig, ax = plt.subplots(2, 3, figsize=(13, 5.4), sharex=True, sharey="row")
    for j, (m, cons) in enumerate(rows):
        step, errs = build_step(m, emu_dir=emu), {}
        for con in cons:
            P = setup(m, con, "test", n=20, data_dir=ddir, step=step)
            rec = xr.load_dataset(rdir / f"{m}_{con}_teacher_test.nc")
            assert rec.sizes["ic"] == 20
            c = torch.tensor(rec.control_final.values)
            tr = analysis_trajectory(step, c, P["cost"], n_after).numpy()
            xt = P["x_true"].numpy()
            fc = np.sqrt(((tr[:, WIN + 1:] - xt[:, WIN + 1:WIN + 1 + n_after]) ** 2).mean(2))
            ic = np.linalg.norm(tr[:, 0] - xt[:, 0], axis=1)
            csv = pd.read_csv(root / f"tmp/results/m10v6/cases/F1_{m}_{con}_test.csv")
            ref = csv[csv.learner == "teacher"].set_index("ic_id").ic.values
            assert np.allclose(ic, ref), (m, con)
            tt = np.arange(tr.shape[1]) * DT
            errs[con] = ic[case]
            for i, v in enumerate([0, 3]):
                ax[i, j].plot(tt, tr[case, :, v], color=STRONG if con == "strong" else WEAK, lw=1.4,
                              label=f"{con} 4D-Var analysis + forecast")
            if con == "strong":
                fg = rollout_nograd(step, P["x0_b"][case:case + 1], WIN + n_after)[0].numpy()
                for i, v in enumerate([0, 3]):
                    shade(ax[i, j])
                    ax[i, j].plot(tt, xt[case, :len(tt), v], color="#1f1f1f", lw=1.0, label="truth (F1)")
                    ax[i, j].plot(tt, fg[:, v], color=FG, lw=1.0, ls="--", label="free run from the first guess")
                    to = np.arange(0, WIN + 1, 40)
                    ax[i, j].plot(to * DT, P["y"][case, :, v].numpy(), "o", ms=4.5, mfc="white", mec="#1f1f1f",
                                  mew=1.0, label="observations")
                errs["fg"] = float(np.linalg.norm(fg[0] - xt[case, 0]))
        name = {"f1": "F1 (perfect model)", "e1": "E1 (good emulator)", "e1b": "E1b (bad emulator)"}[m]
        ax[0, j].set_title(name + "\nIC error: first guess {:.2f}, strong {:.2f}".format(errs["fg"], errs["strong"])
                           + (", weak {:.2f}".format(errs["weak"]) if "weak" in errs else ""))
        ax[1, j].set_xlabel("t (TU); shaded = window, then forecast")
    ax[0, 0].set_ylabel("x (fast)")
    ax[1, 0].set_ylabel("X (slow)")
    h, l = ax[0, 1].get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.legend(h, l, loc="lower center", ncol=5, fontsize=8)
    save(fig, a.out, "cl63_4dv_scheme.png")
    (Path(a.tab) / "scheme.txt").write_text(f"case {case} dIC {dic[case]:.3f}\n")


@torch.no_grad()
def _j_batch(P, case, x0, chunk=4096):
    out = []
    for k in range(0, x0.shape[0], chunk):
        xs = x0[k:k + chunk]
        out.append(subset(P, [case] * xs.shape[0])(xs))
    return torch.cat(out).numpy()


def landscape(a):
    """Strong-constraint J of F1 (perfect), E1 (good emulator), E1b (bad emulator) on ONE plane of the 6-D initial-state
    space, OSSE truth F1, one test case. Plane through x_true(0), spanned by u = unit(x_a[F1] - x_t) and v = the part of
    x_a[E1b] - x_t orthogonal to u (both analyses lie exactly in it; other points are projected, their off-plane
    distance is printed). Analyses = L-BFGS teacher re-run on this case (checked against the stored records). Bottom: J of the three models along the segments x_t -> x_a[E1b] and
    x_t -> x_a[F1]."""
    root = Path(a.root)
    ddir, rdir, emu = root / "tmp/data_cl63v6_tF1", root / "tmp/results/m10v6/F1", root / "tmp/emulators_cl63"
    case, ms_ = a.case, ["f1", "e1", "e1b"]
    P, res = {}, {}
    for m in ms_:
        P[m] = setup(m, "strong", "test", n=20, data_dir=ddir, step=build_step(m, emu_dir=emu))
        r = run_fourdvar_d(subset(P[m], [case]), "lbfgs_wolfe", 1.0, max_iter=1000, tol=1e-6)
        ref = xr.load_dataset(rdir / f"{m}_strong_teacher_test.nc").x0_a.values[case]
        xa = r["control_final"][0]
        print(m, "re-run vs record |dx_a| =", np.linalg.norm(xa - ref))
        path = r["c_iter"][0]
        keep = np.r_[True, np.any(np.diff(path, axis=0) != 0, axis=1)]
        res[m] = {"xa": xa, "path": path[keep], "xb": P[m]["x0_b"][case].numpy()}
    xt = P["f1"]["x_true"][case, 0].numpy()
    u = res["f1"]["xa"] - xt
    u /= np.linalg.norm(u)
    v = res["e1b"]["xa"] - xt
    v -= (v @ u) * u
    v /= np.linalg.norm(v)
    proj = lambda x: np.array([(x - xt) @ u, (x - xt) @ v])
    off = lambda x: float(np.linalg.norm((x - xt) - ((x - xt) @ u) * u - ((x - xt) @ v) * v))
    pts = np.array([proj(res[m][k]) for m in ms_ for k in ("xa", "xb")] + [[0, 0]])
    lo, hi = pts.min(0), pts.max(0)
    pad = 0.25 * (hi - lo).max()
    n = a.n_grid
    A = np.linspace(lo[0] - pad, hi[0] + pad, n)
    Bv = np.linspace(lo[1] - pad, hi[1] + pad, n)
    AA, BB = np.meshgrid(A, Bv)
    X = torch.tensor(xt[None] + AA.reshape(-1, 1) * u[None] + BB.reshape(-1, 1) * v[None])
    J = {m: np.log10(_j_batch(P[m], case, X)).reshape(n, n) for m in ms_}
    lv = np.linspace(min(j.min() for j in J.values()), np.percentile(np.concatenate([j.ravel() for j in J.values()]), 98),
                     25)
    fig = plt.figure(figsize=(14, 8.6))
    gs = fig.add_gridspec(2, 6, height_ratios=[1.15, 0.85], hspace=0.38, wspace=0.9)
    title = {"f1": "F1 (perfect model)", "e1": "E1 (good emulator)", "e1b": "E1b (bad emulator)"}
    for j, m in enumerate(ms_):
        ax = fig.add_subplot(gs[0, 2 * j:2 * j + 2])
        ax.grid(False)
        cf = ax.contourf(AA, BB, J[m], levels=lv, cmap="Blues_r", extend="max")
        ax.contour(AA, BB, J[m], levels=lv[::3], colors="white", linewidths=0.4, alpha=0.6)
        xa = proj(res[m]["xa"])
        ax.plot(*xa, "o", ms=9, mfc=WEAK, mec="white", mew=1.2,
                label="L-BFGS analysis x_a" + (f" (projected, {off(res[m]['xa']):.1f} off-plane)" if off(res[m]["xa"]) > 0.01 else ""))
        ax.plot(0, 0, "*", ms=15, mfc="#1f1f1f", mec="white", mew=1.0, label="truth x_true(0)")
        jt = 10 ** J[m][np.argmin(np.abs(Bv)), np.argmin(np.abs(A))]
        ja = float(subset(P[m], [case])(torch.tensor(res[m]["xa"])[None]))
        ax.set_title(f"{title[m]}\nIC err {np.linalg.norm(res[m]['xa'] - xt):.2f};  J(x_true) {jt:.0f},  J(x_a) {ja:.0f}")
        ax.set_xlabel("u: toward the F1 analysis")
        if j == 0:
            ax.set_ylabel("v: toward the E1b analysis (⊥ u)")
        ax.set_aspect("equal")
        print(m, "off-plane: x_b", round(off(res[m]["xb"]), 2), "x_a", round(off(res[m]["xa"]), 2))
    cb = fig.colorbar(cf, ax=fig.axes, location="right", shrink=0.45, anchor=(0, 1), pad=0.02)
    tk = [t for t in (5, 10, 20, 50, 100, 200, 500) if lv[0] <= np.log10(t) <= lv[-1]]
    cb.set_ticks(np.log10(tk))
    cb.set_ticklabels([str(t) for t in tk])
    cb.set_label("J (strong), log scale")
    for ax in fig.axes[:3]:
        ax.legend(loc="upper right", fontsize=7, framealpha=0.9, frameon=True)
    s = np.linspace(-0.4, 1.6, 401)
    for k, tgt in enumerate(["e1b", "f1"]):
        ax = fig.add_subplot(gs[1, 3 * k:3 * k + 3])
        d = res[tgt]["xa"] - xt
        Xs = torch.tensor(xt[None] + s[:, None] * d[None])
        for m in ms_:
            ax.semilogy(s, _j_batch(P[m], case, Xs), color=COLOR[m], lw=1.4, label=LABEL[m])
        for x0, lab in [(0, "truth"), (1, f"{LABEL[tgt]} analysis")]:
            ax.axvline(x0, color="#9c9c9c", lw=0.8, ls=":")
            ax.text(x0, 1.0, lab, transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=8)
        ax.set_xlabel(f"s along x_true(0) + s (x_a[{LABEL[tgt]}] − x_true(0)),  |x_a − x_true| = {np.linalg.norm(d):.2f}")
        ax.set_ylabel("J (strong)")
        if k == 0:
            ax.legend(fontsize=8, loc="upper left")
    save(fig, a.out, "cl63_4dv_landscape.png")


# ---- tables from the case CSVs ----------------------------------------------------------------------------------------
SETTINGS = [("OSSE perfect", [("F1", "f1"), ("F2", "f2")]),
            ("OSSE good emulator", [("F1", "e1"), ("F2", "e2")]),
            ("OSSE bad emulator", [("F1", "e1b"), ("F2", "e2b")]),
            ("OSE spec good (F1)", [("L1", "f1")]),
            ("OSE spec bad (F2)", [("L1", "f2")]),
            ("OSE approx good (E1, E2)", [("L1", "e1"), ("L1", "e2")]),
            ("OSE approx bad (E1b, E2b)", [("L1", "e1b"), ("L1", "e2b")])]
PAIRS = [("F1", "f1"), ("F1", "e1"), ("F1", "e1b"), ("F2", "f2"), ("F2", "e2"), ("F2", "e2b"),
         ("L1", "f1"), ("L1", "f2"), ("L1", "e1"), ("L1", "e2"), ("L1", "e1b"), ("L1", "e2b")]


def load_case(root, truth, model, con):
    f = Path(root) / f"tmp/results/m10v6/cases/{truth}_{model}_{con}_test.csv"
    return pd.read_csv(f) if f.exists() else None


def setting_df(root, probs, con):
    dfs = [load_case(root, t, m, con) for t, m in probs]
    return None if any(d is None for d in dfs) else pd.concat(dfs)


def ms(x, d=3):
    x = pd.to_numeric(x, errors="coerce")
    return f"{x.mean():.{d}g} ± {x.std(ddof=0):.{d}g}"


def impact(a):
    res = []
    for t, m in PAIRS:
        for con in ("strong", "weak"):
            d = load_case(a.root, t, m, con)
            if d is None:
                continue
            for lr in (["x_b"] if con == "strong" else []) + ["teacher"]:
                g = d[d.learner == lr]
                res.append((t, m, "no DA" if lr == "x_b" else con, g.ic.mean(), g.fc.mean()))
    df = pd.DataFrame(res, columns=["truth", "model", "kind", "ic", "fc"])
    lab = [f"{'OSSE' if t != 'L1' else 'OSE'}  {t} | {m.upper().replace('B', 'b')}" for t, m in PAIRS]
    y = np.arange(len(PAIRS))[::-1]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True)
    sty = {"no DA": dict(marker="s", color=FG), "strong": dict(marker="o", color=STRONG),
           "weak": dict(marker="D", color=WEAK)}
    for i, col in enumerate(["ic", "fc"]):
        for k, s in sty.items():
            v = [df[(df.truth == t) & (df.model == m) & (df.kind == k)][col] for t, m in PAIRS]
            yy = [yi for yi, vi in zip(y, v) if len(vi)]
            ax[i].plot([float(vi.iloc[0]) for vi in v if len(vi)], yy, ls="none", ms=7, mec="white", mew=1.0,
                       label=k + (" (L-BFGS)" if k != "no DA" else " (first guess)"), **s)
        ax[i].set_xlabel(["IC error |x0 − x_true(0)| (mean, 20 cases)", "forecast RMSE (mean, 20 cases)"][i])
    ax[0].set_yticks(y)
    ax[0].set_yticklabels(lab)
    ax[0].legend(loc="upper right", fontsize=8)
    for i in range(2):
        ax[i].axhline(5.5, color="#9c9c9c", lw=0.6)
    fig.tight_layout()
    save(fig, a.out, "cl63_4dv_impact.png")


def tables(a):
    out = []
    bad = []
    for t, m in PAIRS:
        for con in ("strong", "weak"):
            d = load_case(a.root, t, m, con)
            if d is not None and ((~d.ok.astype(bool)) | d.blown.astype(bool)).any():
                bad.append((t, m, con, int((~d.ok.astype(bool)).sum()), int(d.blown.astype(bool).sum())))
    out += [f"diverged / blown rows: {bad}", ""]
    # Table 2.1: per pair, teacher strong vs weak
    out += ["| setting | truth | model | IC: no DA | IC: strong | IC: weak | fcst: no DA | fcst: strong | fcst: weak | "
            "runs: strong | runs: weak |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for t, m in PAIRS:
        s, w = load_case(a.root, t, m, "strong"), load_case(a.root, t, m, "weak")
        xb, ts = s[s.learner == "x_b"], s[s.learner == "teacher"]
        tw = w[w.learner == "teacher"] if w is not None else None
        kind = "OSSE" if t != "L1" else "OSE"
        dash = "—"
        out.append(f"| {kind} | {t} | {m.upper().replace('B', 'b')} | {ms(xb.ic)} | {ms(ts.ic)} | "
                   f"{ms(tw.ic) if tw is not None else dash} | {ms(xb.fc)} | {ms(ts.fc)} | "
                   f"{ms(tw.fc) if tw is not None else dash} | {ms(ts.runs)} | {ms(tw.runs) if tw is not None else dash} |")
    out.append("")
    # Table 3.1: metrics per setting (no DA, L-BFGS strong, L-BFGS weak)
    cols = [("ic", "IC error"), ("fc", "fcst RMSE"), ("a5_0", "‖a5‖ t0"), ("a6_0", "‖a6‖ t0"), ("a5_40", "‖a5‖ t40"),
            ("a6_40", "‖a6‖ t40"), ("s2f40", "slow→fast 40"), ("f2s40", "fast→slow 40"), ("runs", "model runs")]
    out += ["| setting | method | " + " | ".join(c[1] for c in cols) + " |", "|---" * (len(cols) + 2) + "|"]
    for name, probs in SETTINGS:
        s, w = setting_df(a.root, probs, "strong"), setting_df(a.root, probs, "weak")
        rows = [("no DA (x_b)", s[s.learner == "x_b"]), ("L-BFGS strong", s[s.learner == "teacher"])]
        if w is not None:
            rows.append(("L-BFGS weak (Q_true)", w[w.learner == "teacher"]))
        for k, (lab, g) in enumerate(rows):
            vals = [ms(g[c]) if not (c == "runs" and lab.startswith("no DA")) else "·" for c, _ in cols]
            out.append(f"| {name if k == 0 else ''} | {lab} | " + " | ".join(vals) + " |")
    out.append("")
    # Table 4.x: rollout grid ST / UR / SI x inputs
    ins = ["x", "xk", "xkg", "xkgo"]
    for metric, mlab in [(("ic", "fc"), ("IC", "fcst")), (("a5_0", "a6_0"), ("‖a5‖ t0", "‖a6‖ t0"))]:
        out += ["| setting | input | " + " | ".join(f"{s}: {l}" for s in ("ST", "UR", "SI") for l in mlab) + " |",
                "|---" * 8 + "|"]
        for name, probs in SETTINGS:
            for con in ("strong", "weak"):
                d = setting_df(a.root, probs, con)
                if d is None:
                    continue
                lab = f"{name}, {con}"
                for k, i in enumerate(ins):
                    vals = [ms(d[d.learner == f"{s}-{i}"][c]) for s in ("ST", "UR", "SI") for c in metric]
                    out.append(f"| {lab if k == 0 else ''} | -{i} | " + " | ".join(vals) + " |")
                for ref, lr in [("L-BFGS", "teacher"), ("no DA", "x_b")]:
                    vals = [ms(d[d.learner == lr][c]) for c in metric]
                    out.append(f"| | *{ref}* | " + " | ".join(vals * 3) + " |")
        out.append("")
    # rollout cost check
    d = setting_df(a.root, SETTINGS[0][1], "strong")
    out.append("rollout runs: " + ", ".join(f"{s}-{i} {d[d.learner == f'{s}-{i}'].runs.mean():.3g}"
                                            for s in ("ST", "UR", "SI") for i in ins))
    (Path(a.tab) / "tables.md").write_text("\n".join(out) + "\n")
    print("wrote", Path(a.tab) / "tables.md")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("part", choices=["attractor", "sameic", "twin", "growth", "scheme", "impact", "tables", "landscape"])
    ap.add_argument("--case", type=int, default=11)
    ap.add_argument("--n-grid", type=int, default=121)
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", default="docs/figures")
    ap.add_argument("--tab", default="tmp/readme_cl63")
    a = ap.parse_args()
    a.out = Path(a.out)
    Path(a.tab).mkdir(parents=True, exist_ok=True)
    {"attractor": attractor, "sameic": same_ic, "twin": twin, "growth": growth, "scheme": scheme, "impact": impact,
     "tables": tables, "landscape": landscape}[a.part](a)
