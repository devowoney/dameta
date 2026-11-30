"""
M8-R geometry dashboard (pilot 2026-11-29): one figure for the optimization hardness and the cost geometry of every
(model, truth) cell of the rectangle, from src/geom_rect_4dv.py records (tmp/results/m8r_geom/<sub>/*.nc).

Columns of every panel = the rectangle cells, grouped by twin stage:
    A1 misspecification     L1, F1, F2 on truth L1
    A2 approximation alone  F1, E1, E1b on truth F1 | F2, E2, E2b on truth F2
    B  both                 E1, E1b, E2, E2b on truth L1
Dots = cases (filled: strong, open: weak), bar = median. The reference cell of each truth (L1/L1, F1/F1, F2/F2) is
the perfect-model cost: the geometry rows measure the distance to it.

Usage (project root):  python src/fig_geom_rect_4dv.py [smoke]
    -> tmp/figs/m8r_geom_dashboard_<sub>.{png,pdf}, tmp/results/m8r_geom/geom_<sub>_table.md
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from fig_models import COL, GRID, INK, MUTED, NAMES, save, style  # noqa: E402

CELLS = [("A1", "L1", "l1"), ("A1", "L1", "f1"), ("A1", "L1", "f2"),
         ("A2", "F1", "f1"), ("A2", "F1", "e1"), ("A2", "F1", "e1b"),
         ("A2", "F2", "f2"), ("A2", "F2", "e2"), ("A2", "F2", "e2b"),
         ("B", "L1", "e1"), ("B", "L1", "e1b"), ("B", "L1", "e2"), ("B", "L1", "e2b")]
STAGE_NAME = {"A1": "A1: physics", "A2": "A2: emulator", "B": "B: both"}
CHI2_3 = 7.81
# metrics undefined when a Hessian is not positive definite: the number of such cases is printed at the panel top
NAN_MEANS = ("D_tot", "D_model", "D_point", "log_kappa")

# (key, title, subtitle, scale, reference line, line label)
ROWS = [
    ("How hard is it to optimize?", [
        ("evals", "Gradients to converge", "L-BFGS; fewer = easier", "log", None, None),
        ("nonpd_it", "Path through non-convex zones", "share of iterates with H not PD", "lin", 0, None),
        ("log_kappa", "Conditioning at the analysis", "log10 kappa(H); higher = narrower valley", "lin", None, None),
        ("cos_it", "Does descent aim at the truth?", "cos(x_true - x_k, -grad J); 1 = yes", "lin", 0, None)]),
    ("(a) Where is the minimum?", [
        ("shift_d2", "Minimum moved by the model", "shift in reference-analysis metric", "symlog", CHI2_3,
         "chi2 95 %: beyond analysis error"),
        ("pen_M", "How much the cost rejects the truth", "2 [J(x_true) - J(x_a)]", "log", CHI2_3, "chi2 95 %"),
        ("misfit_M", "Misfit left at the minimum", "2 J(x_a) / p; 1 = noise level", "log", 1, None),
        ("D_tot", "Shape change at the minimum", "Hessian distance to reference; 0 = same", "lin", np.log(2),
         "one axis x2 stiffer")]),
    ("(b) Why did the shape change?", [
        ("ang_valley", "Valley rotation", "angle of the soft axis vs reference [deg]", "lin", None, None),
        ("D_model", "Model effect, same point", "H_M vs H_ref, both at x_a^ref", "lin", np.log(2), None),
        ("D_point", "Effect of the moved point", "H_M at x_a^M vs at x_a^ref", "lin", np.log(2), None),
        ("nl_share", "Curvature from the dynamics", "|H - H_GaussNewton| / |H|; 0 = quadratic", "lin", 0, None)]),
    ("(c) Shape around the problem (same region for every model)", [
        ("ncv_vol", "Non-convex volume", "share of region where H is not PD", "lin", 0, None),
        ("n_min", "Distinct minima", "from 32 random starts", "lin", 1, None),
        ("frac_global", "Starts that reach the lowest minimum", "share of 32 starts", "lin", 1, None),
        ("rho_truth", "Is the bowl quadratic up to the truth?", "J rise / quadratic prediction; 1 = yes", "log", 1,
         None)])]


def load(sub):
    rows = []
    for stage, truth, model in CELLS:
        for c in ("strong", "weak"):
            f = ROOT / f"tmp/results/m8r_geom/{sub}/{truth}_{model}_{c}.nc"
            if not f.exists():
                continue
            ds = xr.load_dataset(f)
            d = ds.drop_dims("s").to_dataframe().reset_index()
            d["log_kappa"] = np.log10(d["kappa_H_a"])
            d["stage"], d["truth"], d["model"], d["constraint"] = stage, truth, model, c
            rows.append(d)
    return pd.concat(rows, ignore_index=True)


def table(df, sub):
    keys = [k for _, panels in ROWS for k, *_ in panels] + ["hdyn_min", "lam_min_red", "sq_truth", "dJ_a",
                                                            "a_is_global", "sol_deg"]
    g = df.groupby(["stage", "truth", "model", "constraint"], sort=False)
    med = g[keys].median()
    q1, q3 = g[keys].quantile(0.25), g[keys].quantile(0.75)
    lines = [f"# M8-R geometry — {sub} ({df.ic.nunique()} validation cases, L-BFGS, full obs)", "",
             "Median [IQR] per cell. Definitions: src/geom_rect_4dv.py docstring.", ""]
    for block in (keys[:8], keys[8:16], keys[16:]):
        lines += ["| stage | truth | model | scheme | " + " | ".join(block) + " |",
                  "|---" * (4 + len(block)) + "|"]
        for idx in med.index:
            cells = [f"{med.loc[idx, k]:.3g} [{q1.loc[idx, k]:.2g}, {q3.loc[idx, k]:.2g}]" for k in block]
            lines.append("| " + " | ".join(idx) + " | " + " | ".join(cells) + " |")
        lines.append("")
    out = ROOT / f"tmp/results/m8r_geom/geom_{sub}_table.md"
    out.write_text("\n".join(lines))
    print("wrote", out)


def panel(ax, df, key, title, subtitle, scale, ref, ref_label):
    rng = np.random.default_rng(0)
    for j, (stage, truth, model) in enumerate(CELLS):
        for c, dx, fill in (("strong", -0.17, True), ("weak", 0.17, False)):
            v = df[(df.stage == stage) & (df.truth == truth) & (df.model == model) & (df.constraint == c)][key]
            n_nan = int((~np.isfinite(v)).sum())
            if n_nan and key in NAN_MEANS:                     # undefined metric = information (e.g. H not PD)
                ax.text(j + dx, 0.985 if fill else 0.93, f"{n_nan}", transform=ax.get_xaxis_transform(),
                        ha="center", va="top", fontsize=5, color=COL[model], fontweight="bold")
            v = v[np.isfinite(v)].values
            if v.size == 0:
                continue
            x = j + dx + rng.uniform(-0.06, 0.06, v.size)
            ax.scatter(x, v, s=9, lw=0.7, zorder=3, edgecolor=COL[model],
                       facecolor=COL[model] if fill else "white", alpha=0.75)
            ax.plot([j + dx - 0.13, j + dx + 0.13], [np.median(v)] * 2, color=INK, lw=1.6, zorder=4,
                    solid_capstyle="butt")
    if scale == "log":
        ax.set_yscale("log")
    elif scale == "symlog":
        ax.set_yscale("symlog", linthresh=1)
    if ref is not None:
        ax.axhline(ref, color=MUTED, lw=0.8, ls="--", zorder=2)
        if ref_label:
            ax.text(0.99, ref, ref_label, transform=ax.get_yaxis_transform(), ha="right", va="bottom", fontsize=5.5,
                    color=MUTED)
    for x0, x1 in ((-0.5, 2.5), (8.5, 12.5)):
        ax.axvspan(x0, x1, color=GRID, alpha=0.45, lw=0, zorder=0)
    for xb in (2.5, 5.5, 8.5):
        ax.axvline(xb, color=MUTED, lw=0.5, zorder=1)
    ax.set_xlim(-0.5, len(CELLS) - 0.5)
    ax.set_xticks(range(len(CELLS)))
    ax.set_xticklabels([f"{NAMES[m]}\n{t}" for _, t, m in CELLS], fontsize=5.5)
    ax.grid(axis="x", visible=False)
    ax.set_title(title, loc="left", color=INK, fontsize=7.5, fontweight="bold", pad=11)
    ax.text(0, 1.015, subtitle, transform=ax.transAxes, fontsize=6, color=MUTED, va="bottom")


def main():
    sub = sys.argv[1] if len(sys.argv) > 1 else "smoke"
    df = load(sub)
    table(df, sub)
    plt = style()
    fig, axes = plt.subplots(len(ROWS), 4, figsize=(15, 14))
    fig.subplots_adjust(left=0.045, right=0.99, top=0.905, bottom=0.07, hspace=0.95, wspace=0.2)
    for r, (row_title, panels) in enumerate(ROWS):
        for col, spec in enumerate(panels):
            panel(axes[r, col], df, *spec)
        axes[r, 0].annotate(row_title, xy=(-0.12, 1.33), xycoords="axes fraction", fontsize=10, fontweight="bold",
                            color=INK, ha="left")
    for ax in axes[0]:
        for x, st in ((1, "A1"), (5.5, "A2"), (10.5, "B")):
            ax.text(x, -0.27, STAGE_NAME[st], transform=ax.get_xaxis_transform(), ha="center", fontsize=5.5,
                    color=MUTED)
    from matplotlib.lines import Line2D
    h = [Line2D([], [], ls="", marker="o", ms=4, mfc=MUTED, mec=MUTED, label="strong constraint (case)"),
         Line2D([], [], ls="", marker="o", ms=4, mfc="white", mec=MUTED, label="weak constraint (case)"),
         Line2D([], [], color=INK, lw=1.6, label="median"),
         Line2D([], [], color=MUTED, lw=0.8, ls="--", label="reference line (see panel)"),
         Line2D([], [], ls="", marker="$3$", ms=5, color=MUTED, label="number at top = cases with H not PD (metric undefined)")]
    h += [Line2D([], [], ls="", marker="s", ms=5, mfc=COL[m], mec=COL[m], label=NAMES[m])
          for m in ("l1", "f1", "f2", "e1", "e2", "e1b", "e2b")]
    fig.legend(handles=h, loc="lower center", ncol=6, fontsize=7, bbox_to_anchor=(0.5, 0.0))
    fig.suptitle(f"4D-Var on the model rectangle: optimization hardness and cost geometry "
                 f"({df.ic.nunique()} validation cases, L-BFGS, full obs). Tick = model / truth; shaded = truth L1",
                 x=0.01, y=0.985, ha="left", fontsize=10, color=INK)
    (ROOT / "tmp/figs").mkdir(parents=True, exist_ok=True)
    save(fig, f"m8r_geom_dashboard_{sub}")
    print("wrote", ROOT / f"tmp/figs/m8r_geom_dashboard_{sub}.png")


if __name__ == "__main__":
    main()
