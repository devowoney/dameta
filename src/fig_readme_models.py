"""
README figures: behaviour of the seven rectangle models (L1, F1, F2, E1, E2, E1b, E2b), drawn on the rectangle grid
(columns: physics | good emulator | bad emulator; rows: L1 | F1 family | F2 family).

    <out>_same_ic.png          same initial condition: x(t) of every model from the true state of test case `--case`;
                               grey: L1 (truth), light line: the emulator's teacher F
    <out>_twin_ic_case<k>.png  two initial conditions `--delta` apart (x0 and x0 + delta (1,1,1)/sqrt 3), test case k:
                               top x(t) (solid) and x'(t) (dashed) of each model; bottom |x(t) - x'(t)| (3-D norm),
                               grey: L1. One example per test case (no statistics).

Usage (project root):  python src/fig_readme_models.py --data-root <worktree with tmp/data and tmp/emulators> \
                           --out docs/figures/models --case 0 --cases 0 1
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dameta.dynamics.models import build_model, load_registry  # noqa: E402

torch.set_default_dtype(torch.float64)
MODELS = ["l1", "f1", "f2", "e1", "e2", "e1b", "e2b"]
NAMES = {"l1": "L1 (truth)", "f1": "F1", "f2": "F2", "e1": "E1", "e2": "E2", "e1b": "E1b", "e2b": "E2b"}
COL = {"l1": "#52514e", "f1": "#5598e7", "f2": "#184f95", "e1": "#eb6834", "e2": "#a8431a", "e1b": "#d6a21e",
       "e2b": "#7a5a10"}
LS = {"l1": "-", "f1": "-", "f2": "-", "e1": "--", "e2": "--", "e1b": ":", "e2b": ":"}
INK, MUTED, GRID, REF = "#0b0b0b", "#52514e", "#e6e5e0", "#b4b2ab"
WINDOW_TU = 1.6

# rectangle grid: rows L1 | F1 family | F2 family, columns physics | good emulator | bad emulator
RECT = [["l1", None, None], ["f1", "e1", "e1b"], ["f2", "e2", "e2b"]]
COLS = ["physics", "good emulator", "bad emulator"]
ROWS = ["truth", "F1 family", "F2 family"]
TEACHER = {"e1": "f1", "e1b": "f1", "e2": "f2", "e2b": "f2"}


def rect_axes(fig, spec=None, strip=False, ratios=(2.2, 1.0), hspace=0.32, wspace=0.12):
    """Rectangle grid inside `spec` (SubplotSpec; whole figure if None).
    Returns ({model: ax} or {model: (ax_top, ax_strip)}, [free axes of the L1 row, axis off])."""
    gs = (fig.add_gridspec(3, 3, hspace=hspace, wspace=wspace) if spec is None
          else spec.subgridspec(3, 3, hspace=hspace, wspace=wspace))
    axes, free, first = {}, [], None
    for i, row in enumerate(RECT):
        for j, m in enumerate(row):
            if m is None:
                ax = fig.add_subplot(gs[i, j])
                ax.axis("off")
                free.append(ax)
                continue
            if strip:
                sg = gs[i, j].subgridspec(2, 1, height_ratios=ratios, hspace=0.08)
                top = fig.add_subplot(sg[0], sharex=first[0] if first else None, sharey=first[0] if first else None)
                bot = fig.add_subplot(sg[1], sharex=top, sharey=first[1] if first else None)
                top.tick_params(labelbottom=False)
                axes[m] = (top, bot)
                first = first or (top, bot)
            else:
                ax = fig.add_subplot(gs[i, j], sharex=first, sharey=first)
                axes[m] = ax
                first = first or ax
    for m, ax in axes.items():
        i, j = next((i, row.index(m)) for i, row in enumerate(RECT) if m in row)
        top, bot = ax if strip else (ax, ax)
        top.text(0.02, 0.96, NAMES[m].split()[0], transform=top.transAxes, fontsize=8, fontweight="bold",
                 color=COL[m], va="top", ha="left", zorder=10)
        if i == 1:
            top.set_title(COLS[j], fontsize=7.5, color=MUTED)
        if j == 0:
            top.annotate(ROWS[i], xy=(-0.3, 0.5), xycoords="axes fraction", rotation=90, fontsize=7.5,
                         color=MUTED, ha="center", va="center")
        if i < 2:                                            # shared x: tick labels on the bottom row only
            bot.tick_params(labelbottom=False)
        if j > 0:                                            # shared y: tick labels in the physics column only
            top.tick_params(labelleft=False)
            bot.tick_params(labelleft=False)
    return axes, free


@torch.no_grad()
def run(step, x, n):
    out = [x]
    for _ in range(n):
        x = step(x)
        out.append(x)
    return torch.stack(out, 1)


def window_band(ax, label=False):
    ax.axvspan(0, WINDOW_TU, color=GRID, alpha=0.7, lw=0, zorder=0)
    if label:
        ax.text(WINDOW_TU + 0.05, 0.03, "DA window", transform=ax.get_xaxis_transform(), fontsize=6, color=MUTED)


def style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"], "font.size": 8,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.titlesize": 8,
        "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
        "axes.linewidth": 0.6, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5,
        "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
        "savefig.bbox": "tight", "savefig.pad_inches": 0.03, "lines.linewidth": 1.2, "mathtext.default": "regular"})
    return plt


def fig_same(plt, same, t, case, out):
    from matplotlib.lines import Line2D
    fig = plt.figure(figsize=(7.48, 5.0))
    axes, free = rect_axes(fig)
    for m, ax in axes.items():
        window_band(ax, label=m == "l1")
        if m != "l1":
            ax.plot(t, same["l1"][:, 0], color=REF, lw=1.6, zorder=1)
        if m in TEACHER:
            ax.plot(t, same[TEACHER[m]][:, 0], color=COL[TEACHER[m]], lw=0.9, alpha=0.45, zorder=2)
        ax.plot(t, same[m][:, 0], color=COL[m], ls=LS[m], lw=1.2, zorder=3)
    ax0 = axes["l1"]
    ax0.set(xlim=(0, t[-1]), ylabel="x")
    for m in ("f1", "f2"):
        axes[m].set_ylabel("x")
    for m in ("f2", "e2", "e2b"):
        axes[m].set_xlabel("time [TU]")
    handles = [Line2D([], [], color=REF, lw=1.6, label="L1 (truth)"),
               Line2D([], [], color=MUTED, lw=0.9, alpha=0.45, label="teacher F (emulator panels)"),
               Line2D([], [], color=MUTED, lw=1.2, label="model of the panel")]
    free[0].legend(handles=handles, loc="center left", fontsize=7)
    free[1].text(0.0, 0.5, f"same initial condition: true state of test case {case}\n"
                 f"shaded: {WINDOW_TU}-TU assimilation window", transform=free[1].transAxes, fontsize=7,
                 color=MUTED, va="center")
    fig.savefig(out, dpi=200)
    plt.close(fig)
    print("saved", out, flush=True)


def fig_twin(plt, a_traj, b_traj, t, case, delta, out):
    from matplotlib.lines import Line2D
    fig = plt.figure(figsize=(7.48, 6.2))
    axes, free = rect_axes(fig, strip=True, hspace=0.36)
    sep = {m: np.linalg.norm(a_traj[m] - b_traj[m], axis=-1) for m in MODELS}
    for m, (top, bot) in axes.items():
        window_band(top, label=m == "l1")
        window_band(bot)
        top.plot(t, a_traj[m][:, 0], color=COL[m], lw=1.1, zorder=3)
        top.plot(t, b_traj[m][:, 0], color=COL[m], lw=1.1, ls=(0, (2.5, 1.5)), alpha=0.8, zorder=3)
        if m != "l1":
            bot.semilogy(t, sep["l1"], color=REF, lw=1.0, zorder=2)
        bot.semilogy(t, sep[m], color=COL[m], lw=1.1, zorder=3)
    top0, bot0 = axes["l1"]
    top0.set(xlim=(0, t[-1]))
    bot0.set_ylim(delta / 3, 60)
    bot0.set_yticks([1e-3, 1e-1, 1e1])
    for m in ("l1", "f1", "f2"):
        axes[m][0].set_ylabel("x")
        axes[m][1].set_ylabel("|x − x'|")
    for m in ("f2", "e2", "e2b"):
        axes[m][1].set_xlabel("time [TU]")
    handles = [Line2D([], [], color=MUTED, lw=1.1, label="x(t) from x$_0$"),
               Line2D([], [], color=MUTED, lw=1.1, ls=(0, (2.5, 1.5)), label=f"x'(t) from x$_0$ + {delta:g}·(1,1,1)/√3"),
               Line2D([], [], color=REF, lw=1.0, label="|x − x'| of L1 (strips)")]
    free[0].legend(handles=handles, loc="center left", fontsize=7)
    free[1].text(0.0, 0.5, f"two initial conditions {delta:g} apart, test case {case}\n"
                 "top: x component of both runs; strip: 3-D distance (log)\none example, no statistics",
                 transform=free[1].transAxes, fontsize=7, color=MUTED, va="center")
    fig.savefig(out, dpi=200)
    plt.close(fig)
    print("saved", out, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--out", default="docs/figures/models")
    ap.add_argument("--case", type=int, default=0, help="test case of the same-IC figure")
    ap.add_argument("--cases", type=int, nargs="+", default=[0, 1], help="test cases of the two-IC figures")
    ap.add_argument("--delta", type=float, default=1e-3)
    ap.add_argument("--t-same", type=float, default=5.0)
    ap.add_argument("--t-pair", type=float, default=12.0)
    a = ap.parse_args()
    root = Path(a.data_root)
    reg = load_registry()
    steps = {m: build_model(m, reg, str(root / "tmp/emulators"))[0] for m in MODELS}
    ds = xr.load_dataset(root / "tmp/data/l63v2_test_seed42.nc")
    dt = float(ds.attrs["dt"])
    x0_all = torch.tensor(ds.x_true.values[:, 0])
    n_same, n_pair = int(round(a.t_same / dt)), int(round(a.t_pair / dt))
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    plt = style()

    same = {m: run(steps[m], x0_all[a.case][None], n_same)[0].numpy() for m in MODELS}
    fig_same(plt, same, np.arange(n_same + 1) * dt, a.case, out.parent / f"{out.name}_same_ic.png")

    d = torch.ones(3) / np.sqrt(3) * a.delta
    t_pair = np.arange(n_pair + 1) * dt
    for k in a.cases:
        x0 = x0_all[k][None]
        ta = {m: run(steps[m], x0, n_pair)[0].numpy() for m in MODELS}
        tb = {m: run(steps[m], x0 + d, n_pair)[0].numpy() for m in MODELS}
        fig_twin(plt, ta, tb, t_pair, k, a.delta, out.parent / f"{out.name}_twin_ic_case{k}.png")


if __name__ == "__main__":
    main()
