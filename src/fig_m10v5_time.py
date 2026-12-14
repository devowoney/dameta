"""
M10 grid v5 optimisation curves on a WALL-CLOCK TIME axis (pilot 2026-12-13). Remake of the classic / infer / ic / three
figures of fig_m10v5_curves.py (that script and its model-run figures are kept; train figures are per epoch and stay
there).

    M10_GRID=v5 python src/fig_m10v5_time.py [classic|infer|ic|three|all] [--tmax S]

Data: the controlled timing records <res>/timing/<truth>/<model>_<constraint>_<method>_test.nc (cl63_v4.py timing:
one case at a time, 1 thread, warm-up case discarded; t_iter = wall clock (s) since the start of the case's
optimisation at which iterate k exists, network evaluations / line searches / memory updates included). Iterates, J
and time come from the same run.
Pilot changes 2026-12-13:
  1. same x and y scale: every panel of every figure shares the x range (0 .. tmax s); IC error and a6 share have ONE
     y range over all panels / figures; J has one range PER CASE (2026-12-14: no DA + 10 % down to the lowest median of
     the case), the same for that case in every figure;
  2. raw J (no J / J*_T);
  3. reference line = no DA (first guess, median of the iterate-0 value of the problem) for J, IC error and a6 share;
  4. x = wall-clock time per case (s). Value at time T = value of the last iterate with t_iter <= T (stopped runs keep
     their last value); median over the cases (25-75 % in the CSV).
Figures -> tmp/figs/m10v5_time/:
  classic.{png,pdf,csv}          raw J vs time, GD / Adam / L-BFGS teacher (22 panels)
  infer_<family>.{png,pdf,csv}   raw J vs time, learners of the family + grey classical references
  ic_<family>.{png,pdf,csv}      IC error vs raw J (x reversed: minimisation to the right), path per method
  three_<group>.{png,pdf,csv}    rows raw J, IC error, a6 share vs time; L-BFGS / GD / Adam (grey), SR-xkg, ST-xkg,
                                 Delta-H-xkgo, Delta-H-xkgm
"""

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import xarray as xr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
os.environ.setdefault("M10_GRID", "v5")
import fig_m10v5_curves as C  # noqa: E402
from fig_m10v5_curves import (CLASSIC, INFER_FAMILIES, INK, INK2, MARK, SLOT, THREE, THREE_GROUPS,  # noqa: E402
                              clv_matrix, layout, plt, quant, title)

C.OUT = ROOT / "tmp/figs/m10v5_time"
TIM = C.RES / "timing"
NT = 400                                                         # points on the time grid
QTY = {"J": "J (raw)", "ic": "IC error |x₀ − x₀ᵗʳᵘᵉ|", "a6": "a6 share |a6| / |e|"}
REF_LS = "-"                                                     # no-DA reference: thin solid black (GD is grey dotted)


def trec(t, m, c, lr):
    """Timing record of one method: the full file or its case-range part files (_c<a>-<b>), joined along the cases;
    parts with fewer iterates are padded with their last iterate (stopped runs keep their last value)."""
    f = TIM / t / f"{m}_{c}_{lr}_test.nc"
    if f.exists():
        return xr.load_dataset(f)
    parts = sorted((TIM / t).glob(f"{m}_{c}_{lr}_test_c*.nc"), key=lambda p: int(p.stem.rsplit("_c", 1)[1].split("-")[0]))
    if not parts:
        return None
    ds = [xr.load_dataset(p) for p in parts]
    L = max(d.sizes["k"] for d in ds)
    ds = [d.reindex(k=np.arange(L), method="ffill") for d in ds]
    return xr.concat(ds, "ic", data_vars="minimal", coords="minimal", compat="override")


def at_time(ds, V, T):
    """[n, len(T)] value of V (per-iterate [n, K(, ...)]) at the last iterate with t_iter <= T."""
    t = ds.t_iter.values
    idx = np.stack([np.searchsorted(t[i], T, side="right") - 1 for i in range(len(t))])
    ii = np.clip(idx, 0, None)
    out = V[np.arange(len(t))[:, None], ii]
    return np.where((idx >= 0).reshape(idx.shape + (1,) * (out.ndim - 2)), out, np.nan)


def quantities(ds, A, T):
    """dict J / ic / a6 -> [n, len(T)] at time T (a6 share on the truth CLV basis A [n, 6, 6])."""
    X = at_time(ds, ds.x0_iter.values, T)
    e = X - ds.x0_true.values[:, None]
    ne = np.linalg.norm(e, axis=2)
    cf = np.linalg.solve(A[:len(e), None], e[..., None])[..., 0]
    with np.errstate(all="ignore"):
        a6 = np.where(ne > 0, np.abs(cf[..., 5]) / ne, np.nan)
    return {"J": at_time(ds, ds.J_iter.values, T), "ic": ne, "a6": a6}


def no_da(ds, A):
    """Median iterate-0 (first guess) value of J, IC error, a6 share."""
    e = ds.x0_iter.values[:, 0] - ds.x0_true.values
    ne = np.linalg.norm(e, axis=1)
    cf = np.linalg.solve(A[:len(e)], e[..., None])[..., 0]
    return {"J": np.nanmedian(ds.J_iter.values[:, 0]), "ic": np.nanmedian(ne),
            "a6": np.nanmedian(np.abs(cf[:, 5]) / ne)}


def style_ax(ax):
    ax.grid(True, color=C.GRID_C, lw=0.6)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=8)


# ---- data pass --------------------------------------------------------------------------------------------------------
def collect(methods, T):
    """{problem: {"ref": no-DA dict, method: {q: (med, lo, hi)}}} for every problem of the grid."""
    out = {}
    for p in layout():
        t, m, c = p
        A = clv_matrix(t)
        d = {}
        for lr in methods:
            ds = trec(t, m, c, lr)
            if ds is None:
                continue
            Q = quantities(ds, A, T)
            d[lr] = {q: quant(v) for q, v in Q.items()}
            d[lr]["path"] = (np.nanmedian(np.where(np.isfinite(ds.J_iter.values), ds.J_iter.values, np.nan), 0),
                             np.nanmedian(np.linalg.norm(ds.x0_iter.values - ds.x0_true.values[:, None], axis=2), 0))
            d.setdefault("ref", no_da(ds, A))
        out[p] = d
    return out


def limits(data):
    """Axis ranges. J: one range PER CASE (2026-12-14), the same for that case in every figure (classic, infer, ic,
    three): [min of the case's plotted medians, no-DA (first guess) level of the case x 1.1] (curves above the first
    guess + 10 % clipped, full values in the CSV). IC error, a6 share: one range over every panel: [min, max] of the
    medians and the no-DA levels (a6 from 0)."""
    lim = {"J": {}}
    for p, d in data.items():
        if "ref" not in d:
            continue
        ref = d["ref"]["J"]
        lo = min([np.nanmin(v["J"][0]) for k, v in d.items() if k != "ref"] + [ref])
        hi = 1.1 * ref
        lim["J"][p] = (lo - 0.03 * (hi - lo), hi)
    for q in ("ic", "a6"):
        meds = [v[q][0] for d in data.values() for k, v in d.items() if k != "ref"]
        refs = [d["ref"][q] for d in data.values() if "ref" in d]
        lo = min([np.nanmin(x) for x in meds] + refs)
        hi = max([np.nanmax(x) for x in meds] + refs)
        lim[q] = (0.0 if q == "a6" else lo - 0.03 * (hi - lo), hi)
    return lim


def qlim(lim, q, p):
    """Axis range of quantity q in the panel of problem p (J per case, ic / a6 shared)."""
    return lim[q].get(p) if q == "J" else lim[q]


def table_rows(p, lr, q, T, s):
    t, m, c = p
    return [{"truth": t, "model": m, "constraint": c, "method": lr, "quantity": q, "time_s": a, "median": b,
             "q25": d, "q75": e} for a, b, d, e in zip(T, *s)]


# ---- figures ------------------------------------------------------------------------------------------------------------
def curve_fig(name, sup, meths, data, T, lim):
    """raw J vs time on the 4 x 6 problem grid; meths = [(lr, label, color, ls, lw)]."""
    fig, axes, pos = C.grid_fig(sup, QTY["J"], "wall-clock time per case (s)")
    table, handles = [], {}
    for p, (r, col) in pos.items():
        ax, d = axes[r, col], data.get(p, {})
        for lr, lab, colr, ls, lw, mk in meths:
            if lr not in d:
                continue
            med = d[lr]["J"][0]
            h, = ax.plot(T, med, color=colr, ls=ls, lw=lw, marker=mk, ms=4, markevery=0.1, label=lab)
            handles[lab] = h
            table += table_rows(p, lr, "J", T, d[lr]["J"])
        if "ref" in d:
            h = ax.axhline(d["ref"]["J"], color=INK, lw=0.8, ls=REF_LS, alpha=0.7, label="no DA (first guess)")
            handles["no DA (first guess)"] = h
        ax.set_xlim(T[0], T[-1])
        if p in lim["J"]:
            ax.set_ylim(*lim["J"][p])
        ax.set_title(title(*p), fontsize=9, color=INK)
    C.save(fig, name, list(handles.values()), list(handles), table)


def classic(data, T, lim):
    meths = [(lr, lab, SLOT[i], "-", 2, None) for i, (lr, lab, _) in enumerate(CLASSIC)]
    curve_fig("classic", "Classical 4D-Var on grid v5: raw J vs wall-clock time per case (test, 200 cases, one case at a "
              "time, 1 thread; median); same x scale; J range per case (no DA + 10 %), shared by all figures; thin black = no DA", meths, data, T, lim)


def infer(fam, data, T, lim):
    meths = [(lr, lab, SLOT[i], "-", 2, MARK[i]) for i, (lr, lab) in enumerate(INFER_FAMILIES[fam])]
    meths += [(lr, lab, INK2, ls, 1.3, None) for lr, lab, ls in CLASSIC]
    curve_fig(f"infer_{fam.replace(' ', '').replace('/', '')}",
              f"Meta inference on grid v5 — {fam}: raw J vs wall-clock time per case (test, 200 cases, one case at a "
              "time, 1 thread; median); grey = classical references; same x scale; J range per case (no DA + 10 %); thin black = no DA", meths, data, T, lim)


def ic(fam, data, lim):
    fig, axes, pos = C.grid_fig(f"IC error vs raw J on grid v5 — {fam} (test, 200 cases; median over cases at every "
                                "iteration; ○ first guess, ● final iterate; grey = classical references; J range per "
                                "case (no DA + 10 %); x reversed: J decreases to the right)", QTY["ic"], "J (raw, decreasing →)",
                                sharex=False)
    meths = [(lr, lab, INK2, ls, 1.3, None) for lr, lab, ls in CLASSIC]
    meths += [(lr, lab, SLOT[i], "-", 2, MARK[i]) for i, (lr, lab) in enumerate(INFER_FAMILIES[fam])]
    table, handles = [], {}
    for p, (r, col) in pos.items():
        ax, d = axes[r, col], data.get(p, {})
        for lr, lab, colr, ls, lw, mk in meths:
            if lr not in d:
                continue
            x, y = d[lr]["path"]
            h, = ax.plot(x, y, color=colr, ls=ls, lw=lw, label=lab, zorder=3 if mk else 2)
            ax.plot(x[-1:], y[-1:], color=colr, marker=mk or "o", ls="none", ms=7 if mk else 5, mec="white", mew=1.5,
                    zorder=5)
            handles[lab] = h
            t, m, c = p
            table += [{"truth": t, "model": m, "constraint": c, "method": lr, "k": k, "J": a, "ic": b}
                      for k, (a, b) in enumerate(zip(x, y))]
        if "ref" in d:
            ax.plot([d["ref"]["J"]], [d["ref"]["ic"]], "o", mfc="white", mec=INK, ms=8, mew=1.5, zorder=6)
        if p in lim["J"]:
            ax.set_xlim(lim["J"][p][1], lim["J"][p][0])
        ax.set_ylim(*lim["ic"])
        ax.set_title(title(*p), fontsize=9, color=INK)
    C.save(fig, f"ic_{fam.replace(' ', '').replace('/', '')}", list(handles.values()), list(handles), table)


def three(group, data, T, lim):
    row, gname = THREE_GROUPS[group]
    pos = layout()
    probs = sorted([p for p, (r, _) in pos.items() if r == row], key=lambda p: pos[p][1])
    fig, axes = plt.subplots(3, len(probs), figsize=(3.7 * len(probs), 9.5), sharex=True, squeeze=False)
    table, handles = [], {}
    for j, p in enumerate(probs):
        d = data.get(p, {})
        for r, q in enumerate(QTY):
            ax = axes[r, j]
            style_ax(ax)
            for lr, lab, colr, ls, sub in THREE:
                if lr not in d:
                    continue
                meta = colr != INK2
                h, = ax.plot(T, d[lr][q][0], color=colr, ls=ls, lw=2 if meta else 1.3, label=lab, zorder=3 if meta else 2)
                handles[lab] = h
                table += table_rows(p, lr, q, T, d[lr][q])
            if "ref" in d:
                handles["no DA (first guess)"] = ax.axhline(d["ref"][q], color=INK, lw=0.8, ls=REF_LS, alpha=0.7,
                                                            label="no DA (first guess)")
            ax.set_xlim(T[0], T[-1])
            if qlim(lim, q, p) is not None:
                ax.set_ylim(*qlim(lim, q, p))
            if j == 0:
                ax.set_ylabel(QTY[q], color=INK, fontsize=10)
        axes[0, j].set_title(title(*p), fontsize=10, color=INK)
        axes[2, j].set_xlabel("wall-clock time per case (s)", color=INK, fontsize=10)
    fig.suptitle(f"Optimisation on grid v5 — {gname}: raw J, IC error and a6 share (fast-stable CLV-6 share of the IC "
                 "error, truth dynamics)\nvs wall-clock time per case (test, 200 cases, one case at a time, 1 thread; "
                 "median); same x scale; J range per case (no DA + 10 %), IC / a6 shared; thin black = no DA (first guess)", color=INK, fontsize=11,
                 x=0.01, ha="left")
    fig._legend_y = 0.93
    C.save(fig, f"three_{group}", list(handles.values()), list(handles), table)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", nargs="?", default="all")
    ap.add_argument("--tmax", type=float, required=True, help="common x range 0 .. tmax (s per case)")
    a = ap.parse_args()
    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.titleweight": "regular"})
    T = np.linspace(0, a.tmax, NT)
    meths = sorted({x[0] for x in CLASSIC} | {lr for f in INFER_FAMILIES.values() for lr, _ in f}
                   | {x[0] for x in THREE})
    data = collect(meths, T)
    lim = limits(data)
    print("limits", {k: tuple(round(float(x), 4) for x in v) for k, v in lim.items() if k != "J"}, "tmax", a.tmax)
    if a.what in ("classic", "all"):
        classic(data, T, lim)
    if a.what in ("infer", "all"):
        for f in INFER_FAMILIES:
            infer(f, data, T, lim)
    if a.what in ("ic", "all"):
        for f in INFER_FAMILIES:
            ic(f, data, lim)
    if a.what in ("three", "all"):
        for g in THREE_GROUPS:
            three(g, data, T, lim)
