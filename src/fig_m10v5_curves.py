"""
M10 grid v5 optimisation curves (pilot 2026-12-11): classical 4D-Var references, meta training and meta inference.

    M10_GRID=v5 python src/fig_m10v5_curves.py [classic|train|infer|all]

Panels = the 22 problems (rows: OSSE truth F1 | OSSE truth F2 | OSE L1 strong | OSE L1 weak; columns = estimation model).
Axes (pilot 2026-12-12): linear (no log) for the optimisation curves (classic, infer, ic); the ic figure's J / J*_T
axis is reversed (J decreases to the right, minimisation heads to the bottom right). Adam replaces Adagrad.
Cost axis (pilot 2026-12-11) = cumulative MODEL RUNS = forward + backward (adjoint) evaluations: a gradient = 2 (1 fwd +
1 adj; line-search / rejected trials included), a forward-only evaluation = 1 (LG-S), network evaluations not counted;
rollout learners without gradient input run no model (their final J is reached at cost 0: flat line). The value at
budget C is the J of the last iterate whose cumulative runs are <= C. J / J*_T = J of the iterate over the final J of the
strong-Wolfe L-BFGS teacher on the SAME case (1 = teacher minimum), median over the cases.
(1) classic  tmp/figs/m10v5_curves/classic.{png,pdf}: J^k / J*_T vs model runs, 200 test cases: median line, 25-75 % band. Methods: GD and Adam (step size per
    problem picked on 100 val cases, cl63_select.py lr5) and the strong-Wolfe L-BFGS teacher. J*_T = final J of the
    teacher on the same case; a run stopped by the tolerance keeps its last J.
(2) train    train_<family>.{png,pdf}: per-epoch training (dashed) and validation (solid) loss of every learner of a
    family as stored in the record's train_info (the loss each learner minimises; the val value is the selection
    statistic); dot = selected epoch. Families SR, ST, SI, UR (rollout; lines = input) and Delta-H (xkgo, xkgm), LG-S.
    Delta-H train = epoch mean of the per-batch perf loss, val = q90 J(x^10) over 200 val cases. LG-S: train loss,
    val MSE of the interval tangent-linear operators.
(4) ic       ic_<family>.{png,pdf}: IC reconstruction error |x0^k - x0_true| (y) vs J^k / J*_T (x), median over the test
    cases at every iteration (marginal medians), path from the first guess (open circle) to the final iterate; iterate
    records <res>/iters/ (cl63_v4.py iters); GD / Adam from their classic records (x0_iter).
(3) infer    infer_<family>.{png,pdf}: J^k / J*_T vs model runs on the 200 test cases (median, 25-75 % band) for
    every learner of the family; grey references = GD (dotted), Adam (dash-dot), L-BFGS teacher (dashed). Median only (25-75 % quantiles in the CSV). Non-finite J are left out of the quantiles.
(5) three    three_<group>.{png,pdf} (pilot 2026-12-12), groups osse_F1 | osse_F2 | ose_strong | ose_weak: rows J / J*_T,
    IC error |x0^k - x0_true|, a6 share = |a6| / |e| (e = x0^k - x0_true split on BLV_1..4, CLV_5, CLV_6 of the truth
    dynamics at t0, bases <res>/bases/<truth>_test.npz, as cl63_v4_report.balance) vs model runs (same budget rule as
    infer), median over the 200 test cases; columns = problems. Methods: L-BFGS teacher, GD, Adam (grey), SR-xkg,
    ST-xkg, Delta-H-xkgo, Delta-H-xkgm (iterate records). Fixed input -xkg for SR / ST (no per-setting selection).
    Not part of 'all': python src/fig_m10v5_curves.py three.
Table view: <figure>.csv next to every figure (the plotted medians / losses).
"""

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "src" / "scripts"))
os.environ.setdefault("M10_GRID", "v5")
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

from m10v4_lists import PROBLEMS  # noqa: E402

RES = ROOT / "tmp/results/m10v5"
OUT = ROOT / "tmp/figs/m10v5_curves"
SLOT = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]       # validated categorical slots 1-5 (light)
INK, INK2, GRID_C = "#191919", "#666666", "#e6e6e6"
MARK = ["o", "s", "^", "D", "v"]
INPUTS = {"x": "(x)", "xk": "(x, k)", "xkg": "(x, k, ∇J)", "xkgo": "(x, k, ∇J, yᵒᵇˢ)"}
FAMILIES = {                                                     # family -> [(learner, label)]
    "SR": [(f"SR-{x}", f"SR {lab}") for x, lab in INPUTS.items()],
    "ST": [(f"ST-{x}", f"ST {lab}") for x, lab in INPUTS.items()],
    "SI": [(f"SI-{x}", f"SI {lab}") for x, lab in INPUTS.items()],
    "UR": [(f"UR-{x}", f"UR {lab}") for x, lab in INPUTS.items()],
    "Delta-H": [("DH-xkgo", "Delta-H-xkgo"), ("DH-xkgm", "Delta-H-xkgm (own L-BFGS memory)")],
    "LG-S": [("LG-L", "LG-S-local")],
}
INFER_FAMILIES = {k: v for k, v in FAMILIES.items() if k in ("SR", "ST", "SI", "UR")}
INFER_FAMILIES["Delta / LG"] = FAMILIES["Delta-H"] + FAMILIES["LG-S"]
CLASSIC = [("gd", "GD", ":"), ("adam", "Adam", "-."), ("teacher", "L-BFGS (teacher)", "--")]   # Adam replaces Adagrad
STRAT = {"SR": "SR: ‖x₀ᴷ − x₀ᵗʳᵘᵉ‖²", "ST": "ST: Σ_{t∈{0}∪t_obs} ‖xᴷ(t) − xᵗʳᵘᵉ(t)‖²",
         "SI": "SI: Σₖ ‖Δₖ − Δₖ_T‖² / ‖Δₖ_T‖²", "UR": "UR: J(cᴷ) / J(c⁰)"}


def layout():
    """4 x 6 panel positions: row 0 OSSE F1, row 1 OSSE F2, row 2 OSE L1 strong, row 3 OSE L1 weak."""
    pos = {}
    for t, m, c in PROBLEMS:
        if t in ("F1", "F2"):
            r = 0 if t == "F1" else 1
            col = {"f1": 0, "f2": 0, "e1": 1, "e2": 1, "e1b": 3, "e2b": 3}[m] + (1 if c == "weak" else 0)
        else:
            r = 2 if c == "strong" else 3
            col = ["f1", "f2", "e1", "e2", "e1b", "e2b"].index(m)
        pos[(t, m, c)] = (r, col)
    return pos


def title(t, m, c):
    kind = "OSSE" if t in ("F1", "F2") else "OSE"
    return f"{kind} {t} · {m.upper()} {c}"


def grid_fig(suptitle, ylabel, xlabel, sharex=True):
    fig, axes = plt.subplots(4, 6, figsize=(22, 13.5), sharex=sharex)
    pos = layout()
    used = set(pos.values())
    for r in range(4):
        for c in range(6):
            ax = axes[r, c]
            if (r, c) not in used:
                ax.axis("off")
                continue
            ax.grid(True, color=GRID_C, lw=0.6)
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
            for s in ("left", "bottom"):
                ax.spines[s].set_color(INK2)
            ax.tick_params(colors=INK2, labelsize=8)
    for r in range(4):
        axes[r, 0].set_ylabel(ylabel, color=INK, fontsize=9)
    for c in range(6):
        axes[3, c].set_xlabel(xlabel, color=INK, fontsize=9)
    fig.suptitle(suptitle, color=INK, fontsize=13, x=0.01, ha="left")
    return fig, axes, pos


def save(fig, name, handles, labels, table):
    if not handles:                                       # no record yet (e.g. ic before the iters campaign)
        plt.close(fig)
        print("skip", name, "(no records)")
        return
    OUT.mkdir(parents=True, exist_ok=True)
    fig.legend(handles, labels, loc="upper left", ncol=len(labels), frameon=False, fontsize=10,
               labelcolor=INK, bbox_to_anchor=(0.005, getattr(fig, "_legend_y", 0.965)))
    for ax in fig.axes:
        if ax.get_yscale() == "log":
            ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
            ax.yaxis.set_minor_formatter(FuncFormatter(lambda v, _: f"{v:g}" if f"{v:g}"[0] in "25" else ""))
        ax.tick_params(which="both", labelsize=8, colors=INK2)
        if ax.get_xscale() in ("log", "symlog"):
            ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
            ax.xaxis.set_minor_formatter(FuncFormatter(lambda v, _: f"{v:g}" if f"{v:g}"[0] in "25" else ""))
    fig.tight_layout(rect=(0, 0, 1, getattr(fig, "_legend_y", 0.965) - 0.02))
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=150)
    plt.close(fig)
    pd.DataFrame(table).to_csv(OUT / f"{name}.csv", index=False)
    print("->", (OUT / f"{name}.png").relative_to(ROOT))


def rec(t, m, c, lr, split="test", sub=""):
    f = (RES / sub if sub else RES) / t / f"{m}_{c}_{lr}_{split}.nc"
    return xr.load_dataset(f) if f.exists() else None


def jstar(t, m, c):
    ds = rec(t, m, c, "teacher")
    return None if ds is None else ds.J_iter.values[:, -1]


def quant(R):
    """Median and 25 / 75 % over cases (axis 0), non-finite left out."""
    R = np.where(np.isfinite(R), R, np.nan)
    with np.errstate(all="ignore"):
        return np.nanmedian(R, 0), np.nanquantile(R, 0.25, 0), np.nanquantile(R, 0.75, 0)


def pad(J, L):
    """Pad the iteration axis with the last value (stopped runs keep their last J)."""
    return J if J.shape[1] >= L else np.concatenate([J, np.repeat(J[:, -1:], L - J.shape[1], 1)], 1)


COST = np.concatenate([np.arange(0, 200), np.arange(200, 3001, 5)])        # linear axis (pilot 2026-12-12)


def runs_cum(ds):
    """[n, K + 1] cumulative model runs per iterate = forward + backward (adjoint) evaluations: 2 per gradient
    (grad_cum: line-search / rejected trials included) + 1 per forward-only evaluation (fwd_cum, LG-S). Network
    evaluations are not counted. Rollout without gradient input: 0 (no model run)."""
    J = ds.J_iter.values
    z = np.zeros_like(J)
    g = ds.grad_cum.values.astype(float) if "grad_cum" in ds else z
    f = ds.fwd_cum.values.astype(float) if "fwd_cum" in ds else z
    return pad(2 * g, J.shape[1])[:, :J.shape[1]] + pad(f, J.shape[1])[:, :J.shape[1]]


def by_cost(ds, G=COST):
    """[n, len(G)] J at model-run budget G (J of the last iterate whose cumulative runs are <= G; stopped runs keep
    their last J)."""
    J = ds.J_iter.values
    gc = runs_cum(ds)
    out = np.empty((J.shape[0], len(G)))
    for i in range(J.shape[0]):
        idx = np.searchsorted(gc[i], G, side="right") - 1
        out[i] = np.where(idx >= 0, J[i, np.clip(idx, 0, None)], np.nan)
    return out


# ---- (1) classical ----------------------------------------------------------------------------------------------------
def classic():
    G = COST
    fig, axes, pos = grid_fig("Classical 4D-Var on grid v5: J / J*_T vs model runs (forward + adjoint; test, 200 "
                              "cases; median, 25–75 % band; y clipped at the first guess + 10 %, full values in the CSV)", "J / J*_T", "model runs (fwd + adj)")
    table, handles = [], {}
    for (t, m, c), (r, col) in pos.items():
        ax = axes[r, col]
        js = jstar(t, m, c)
        tops = []
        for i, (meth, lab, _) in enumerate(CLASSIC):
            ds = rec(t, m, c, meth)
            if ds is None or js is None:
                continue
            med, lo, hi = quant(by_cost(ds, G) / js[:, None])
            tops.append(med[0])
            ax.fill_between(G, lo, hi, color=SLOT[i], alpha=0.12, lw=0)
            h, = ax.plot(G, med, color=SLOT[i], lw=2, label=lab)
            handles[lab] = h
            table += [{"truth": t, "model": m, "constraint": c, "method": lab, "model_runs": g, "median": a, "q25": b,
                       "q75": d} for g, a, b, d in zip(G, med, lo, hi)]
        ax.set_xlim(left=0)
        if tops:                                               # first guess + 10 %: Adam's early excursion clipped
            hi_ = 1.1 * np.nanmax(tops)
            lo_ = min([np.nanmin(l.get_ydata()) for l in ax.get_lines() if len(l.get_ydata()) > 2] + [1.0])
            ax.set_ylim(lo_ - 0.03 * (hi_ - lo_), hi_)
        ax.axhline(1, color=INK2, lw=0.8)
        ax.set_title(title(t, m, c), fontsize=9, color=INK)
    save(fig, "classic", list(handles.values()), list(handles), table)


# ---- (2) training -----------------------------------------------------------------------------------------------------
def history(ds, lr):
    """(epochs, train, val, selected epoch) from train_info."""
    h = json.loads(ds.attrs.get("train_info", "{}")).get("train_history", [])
    if lr.startswith("DH-"):
        ep = sorted({e["epoch"] for e in h if "batch" in e})
        tr = [np.mean([e["L_perf_mean"] for e in h if "batch" in e and e["epoch"] == k]) for k in ep]
        vd = {e["epoch"]: e["val_score"] for e in h if "val_score" in e and e["epoch"] >= 0}
        va = [vd.get(k, np.nan) for k in ep]
        sel = [e.get("best_epoch") for e in h if "best_epoch" in e][-1:]
        return np.array(ep), np.array(tr), np.array(va), (sel[0] if sel else None)
    h = [e for e in h if e.get("epoch", -1) >= 0]
    ep = np.array([e["epoch"] for e in h])
    if lr.startswith("DS-"):
        tr, va = [e["train_rel"] for e in h], [e["val_rel_median"] for e in h]
    elif lr == "LG-L":
        tr, va = [e["train_loss"] for e in h], [e["val_mse"] for e in h]
    else:
        tr, va = [e["train"] for e in h], [e["val"] for e in h]
    va = np.array(va, float)
    sel = int(ep[np.nanargmin(va)]) if np.isfinite(va).any() else None
    return ep, np.array(tr, float), va, sel


def train_fig(fam):
    ylab = {"Delta-S": "relative step error (logmean)", "Delta-H": "loss (train perf; val q90 J(x¹⁰))",
            "LG-S": "loss (train; val MSE)"}.get(fam, "loss")
    sub = STRAT.get(fam, fam)
    fig, axes, pos = grid_fig(f"Meta training on grid v5 — {sub}: train (dashed) and validation (solid) loss per epoch; "
                              "dot = selected epoch", ylab, "epoch")
    table, handles = [], {}
    for (t, m, c), (r, col) in pos.items():
        ax = axes[r, col]
        for i, (lr, lab) in enumerate(FAMILIES[fam]):
            ds = rec(t, m, c, lr)
            if ds is None:
                continue
            ep, tr, va, sel = history(ds, lr)
            if not len(ep):
                continue
            ax.plot(ep, tr, color=SLOT[i], lw=1.2, ls="--")
            h, = ax.plot(ep, va, color=SLOT[i], lw=2, marker=MARK[i], ms=4, markevery=max(1, len(ep) // 6), label=lab)
            if sel is not None and sel in set(ep.tolist()):
                k = list(ep).index(sel)
                ax.plot([sel], [va[k]], "o", ms=8, color=SLOT[i], mec="white", mew=2, zorder=5)
            handles[lab] = h
            table += [{"truth": t, "model": m, "constraint": c, "learner": lr, "epoch": int(e), "train": a, "val": b,
                       "selected": int(e) == sel} for e, a, b in zip(ep, tr, va)]
        ax.set_yscale("log")
        ax.set_title(title(t, m, c), fontsize=9, color=INK)
    save(fig, f"train_{fam.replace(' ', '').replace('/', '')}", list(handles.values()), list(handles), table)


# ---- (3) inference ----------------------------------------------------------------------------------------------------
def infer_fig(fam):
    fig, axes, pos = grid_fig(f"Meta inference on grid v5 — {fam}: J / J*_T vs model runs (forward + adjoint; test, "
                              "200 cases; median); grey = classical references; flat from 0 = no model run; y clipped at the first guess "
                              "+ 10 %",
                              "J / J*_T", "model runs (fwd + adj)")
    table, handles = [], {}
    for (t, m, c), (r, col) in pos.items():
        ax = axes[r, col]
        js = jstar(t, m, c)
        if js is None:
            continue
        tops = []
        for i, (lr, lab) in enumerate(INFER_FAMILIES[fam]):
            ds = rec(t, m, c, lr)
            if ds is None:
                continue
            med, lo, hi = quant(by_cost(ds) / js[:, None])          # bands only in the CSV (overlap: unreadable)
            tops.append(med[0])
            h, = ax.plot(COST, med, color=SLOT[i], lw=2, marker=MARK[i], ms=4, markevery=0.1, label=lab)
            handles[lab] = h
            table += [{"truth": t, "model": m, "constraint": c, "learner": lr, "model_runs": int(a), "median": b,
                       "q25": d, "q75": e} for a, b, d, e in zip(COST, med, lo, hi)]
        for meth, lab, ls in CLASSIC:
            ds = rec(t, m, c, meth)
            if ds is None:
                continue
            med, _, _ = quant(by_cost(ds) / js[:, None])
            tops.append(med[0])
            h, = ax.plot(COST, med, color=INK2, lw=1.3, ls=ls, label=lab)
            handles[lab] = h
        ax.set_xlim(left=0)
        if tops:                                               # first guess + 10 %: Adam's early excursion clipped
            hi_ = 1.1 * np.nanmax(tops)
            lo_ = min([np.nanmin(l.get_ydata()) for l in ax.get_lines() if len(l.get_ydata()) > 2] + [1.0])
            ax.set_ylim(lo_ - 0.03 * (hi_ - lo_), hi_)
        ax.axhline(1, color=INK2, lw=0.8)
        ax.set_title(title(t, m, c), fontsize=9, color=INK)
    save(fig, f"infer_{fam.replace(' ', '').replace('/', '')}", list(handles.values()), list(handles), table)


# ---- (4) IC error vs J ------------------------------------------------------------------------------------------------
def ic_path(ds, js, xt):
    """(median J / J*_T, median IC error) per iterate; IC error = |x0^k - x0_true| (6 variables), marginal medians."""
    X = ds.x0_iter.values
    J = ds.J_iter.values
    L = min(X.shape[1], J.shape[1])
    e = np.linalg.norm(X[:, :L] - xt[:, None], axis=2)
    r = J[:, :L] / js[:, None]
    ok = np.isfinite(r) & np.isfinite(e)
    with np.errstate(all="ignore"):
        return (np.nanmedian(np.where(ok, r, np.nan), 0), np.nanmedian(np.where(ok, e, np.nan), 0))


def ic_fig(fam):
    fig, axes, pos = grid_fig(f"IC reconstruction error vs J / J*_T on grid v5 — {fam} (test, 200 cases; median over cases "
                              "at every iteration; path from the first guess (○) to the final iterate (●); grey = "
                              "classical references; x clipped at the first guess + 10 %)", "IC error |x₀ − x₀ᵗʳᵘᵉ|", "J / J*_T  (decreasing →)", sharex=False)
    table, handles = [], {}
    for (t, m, c), (r, col) in pos.items():
        ax = axes[r, col]
        tds = rec(t, m, c, "teacher", split="test", sub="iters")
        if tds is None:
            continue
        js, xt = tds.J_iter.values[:, -1], tds.x0_true.values
        start, xmin = None, []
        for meth, lab, ls in CLASSIC:
            ds = tds if meth == "teacher" else rec(t, m, c, meth)
            if ds is None or "x0_iter" not in ds:
                continue
            x, y = ic_path(ds, js, xt)
            xmin.append(np.nanmin(x))
            h, = ax.plot(x, y, color=INK2, lw=1.3, ls=ls, label=lab)
            ax.plot(x[-1:], y[-1:], "o", color=INK2, ms=6, mec="white", mew=1.5, zorder=4)
            handles[lab] = h
            start = (x[0], y[0])
            table += [{"truth": t, "model": m, "constraint": c, "learner": meth, "k": int(k), "J_ratio": a, "ic": b}
                      for k, (a, b) in enumerate(zip(x, y))]
        for i, (lr, lab) in enumerate(INFER_FAMILIES[fam]):
            ds = rec(t, m, c, lr, split="test", sub="iters")
            if ds is None:
                continue
            x, y = ic_path(ds, js, xt)
            xmin.append(np.nanmin(x))
            h, = ax.plot(x, y, color=SLOT[i], lw=2, label=lab, zorder=3)
            ax.plot(x[-1:], y[-1:], color=SLOT[i], marker=MARK[i], ls="none", ms=8, mec="white", mew=2, zorder=5)
            handles[lab] = h
            table += [{"truth": t, "model": m, "constraint": c, "learner": lr, "k": int(k), "J_ratio": a, "ic": b}
                      for k, (a, b) in enumerate(zip(x, y))]
        if start is not None:
            ax.plot([start[0]], [start[1]], "o", mfc="white", mec=INK, ms=8, mew=1.5, zorder=6)
        if start is not None:                                  # reversed: J decreases to the right (minimisation ->
            lo = min(np.nanmin(xmin), 1.0)                      # bottom right); left edge = first guess + 10 %
            ax.set_xlim(1.1 * start[0], lo - 0.03 * (1.1 * start[0] - lo))
        else:
            ax.invert_xaxis()
        ax.axvline(1, color=INK2, lw=0.8)
        ax.set_title(title(t, m, c), fontsize=9, color=INK)
    save(fig, f"ic_{fam.replace(' ', '').replace('/', '')}", list(handles.values()), list(handles), table)


# ---- (5) three quantities vs cost -------------------------------------------------------------------------------------
THREE_X = 400                                                  # x cut (model runs); full curves need the CSV / infer
THREE = [  # (learner, label, color, ls, sub): classical refs grey, meta learners in slots
    ("teacher", "L-BFGS (teacher)", INK2, "--", "iters"), ("gd", "GD", INK2, ":", ""), ("adam", "Adam", INK2, "-.", ""),
    ("SR-xkg", "SR-xkg", SLOT[0], "-", "iters"), ("ST-xkg", "ST-xkg (trajectory SR)", SLOT[1], "-", "iters"),
    ("DH-xkgo", "Delta-H-xkgo", SLOT[2], "-", "iters"), ("DH-xkgm", "Delta-H-xkgm (memory)", SLOT[3], "-", "iters")]
THREE_GROUPS = {"osse_F1": (0, "OSSE truth F1"), "osse_F2": (1, "OSSE truth F2"),
                "ose_strong": (2, "OSE truth L1 · strong"), "ose_weak": (3, "OSE truth L1 · weak")}
THREE_ROWS = [("J", "J / J*_T"), ("ic", "IC error |x₀ − x₀ᵗʳᵘᵉ|"), ("a6", "a6 share |a6| / |e|")]


def clv_matrix(truth):
    """[n, 6, 6] columns BLV_1..4, CLV_5, CLV_6 at x_t(0) in the truth dynamics (test bases cached by the report)."""
    import torch
    from dameta.coupled.phys import clv_tail
    z = np.load(RES / "bases" / f"{truth}_test.npz")
    blv, flv = torch.tensor(z["blv"]), torch.tensor(z["flv"])
    v5, v6 = clv_tail(blv, flv)
    return torch.cat([blv[:, :, :4], v5[..., None], v6[..., None]], 2).numpy()


def three_series(ds, js, xt, A, G):
    """[n, len(G)] J / J*_T, IC error and a6 share of the last iterate with cumulative runs <= G (as by_cost)."""
    X, J = ds.x0_iter.values, ds.J_iter.values
    L = min(X.shape[1], J.shape[1])
    gc = runs_cum(ds)[:, :L]
    n = len(J)
    idx = np.stack([np.searchsorted(gc[i], G, side="right") - 1 for i in range(n)])     # [n, G]
    ok = idx >= 0
    ii = np.clip(idx, 0, None)
    Xg = X[np.arange(n)[:, None], ii]                                                   # [n, G, 6]
    e = Xg - xt[:, None]
    ne = np.linalg.norm(e, axis=2)
    c = np.linalg.solve(A[:, None], e[..., None])[..., 0]                               # coefficients on A's columns
    with np.errstate(all="ignore"):
        a6 = np.where(ne > 0, np.abs(c[..., 5]) / ne, np.nan)
        out = {"J": J[np.arange(n)[:, None], ii] / js[:, None], "ic": ne, "a6": a6}
    return {k: np.where(ok, v, np.nan) for k, v in out.items()}


def three_fig(group):
    row, gname = THREE_GROUPS[group]
    pos = layout()
    probs = sorted([p for p, (r, _) in pos.items() if r == row], key=lambda p: pos[p][1])
    G = np.arange(0, THREE_X + 1)
    fig, axes = plt.subplots(3, len(probs), figsize=(3.7 * len(probs), 9.5), sharex=True, squeeze=False)
    table, handles = [], {}
    for j, (t, m, c) in enumerate(probs):
        tds = rec(t, m, c, "teacher", sub="iters")
        if tds is None:
            continue
        js, xt = tds.J_iter.values[:, -1], tds.x0_true.values
        A = clv_matrix(t)
        tops = []
        for lr, lab, col, ls, sub in THREE:
            ds = tds if lr == "teacher" else rec(t, m, c, lr, sub=sub)
            if ds is None or "x0_iter" not in ds:
                continue
            S = three_series(ds, js, xt, A, G)
            for r, (q, _) in enumerate(THREE_ROWS):
                med, lo, hi = quant(S[q])
                ax = axes[r, j]
                meta = col != INK2
                h, = ax.plot(G, med, color=col, ls=ls, lw=2 if meta else 1.3, label=lab, zorder=3 if meta else 2)
                handles[lab] = h
                if q == "J":
                    tops.append(med[0])
                table += [{"truth": t, "model": m, "constraint": c, "learner": lr, "quantity": q, "model_runs": int(g),
                           "median": a, "q25": b, "q75": d} for g, a, b, d in zip(G, med, lo, hi)]
        for r, (q, ylab) in enumerate(THREE_ROWS):
            ax = axes[r, j]
            ax.grid(True, color=GRID_C, lw=0.6)
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
            for s in ("left", "bottom"):
                ax.spines[s].set_color(INK2)
            ax.set_xlim(0, THREE_X)
            if j == 0:
                ax.set_ylabel(ylab, color=INK, fontsize=10)
            if q == "J":
                ax.set_title(title(t, m, c), fontsize=10, color=INK)
                ax.axhline(1, color=INK2, lw=0.8)
                if tops:                                       # first guess + 10 % (Adam's early excursion clipped)
                    hi_ = 1.1 * np.nanmax(tops)
                    lo_ = min([np.nanmin(l.get_ydata()) for l in ax.get_lines() if len(l.get_ydata()) > 2] + [1.0])
                    ax.set_ylim(lo_ - 0.03 * (hi_ - lo_), hi_)
            if q == "a6":
                ax.set_ylim(bottom=0)
        axes[2, j].set_xlabel("model runs (fwd + adj)", color=INK, fontsize=10)
    fig.suptitle(f"Optimisation on grid v5 — {gname}: J / J*_T, IC error and a6 share (fast-stable CLV-6 share of the "
                 f"IC error, truth dynamics)\nvs model runs (test, 200 cases, median; x cut at {THREE_X} runs; "
                 "J clipped at the first guess + 10 %; 25–75 % in the CSV)", color=INK, fontsize=11, x=0.01, ha="left")
    fig._legend_y = 0.93
    save(fig, f"three_{group}", list(handles.values()), list(handles), table)


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.titleweight": "regular"})
    if what == "three":
        for g in THREE_GROUPS:
            three_fig(g)
    if what in ("classic", "all"):
        classic()
    if what in ("train", "all"):
        for f in FAMILIES:
            train_fig(f)
    if what in ("infer", "all"):
        for f in INFER_FAMILIES:
            infer_fig(f)
    if what in ("ic", "all"):
        for f in INFER_FAMILIES:
            ic_fig(f)
