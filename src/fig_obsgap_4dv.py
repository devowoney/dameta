"""
Obs-gap test (pilot 2026-11-30): M8-R smoke with observations every 20 steps (9 obs, tmp/results/m8r/smoke) vs every
40 steps (5 obs, tmp/results/m8r/smoke_o40); everything else identical (truth, noise draws on the kept times, x_b, B, Q,
lr). L-BFGS, 10 val cases, per-case values from report_rect_4dv.per_case.

    python src/fig_obsgap_4dv.py [full|x_only]   -> tmp/figs/m8r_obsgap_<pattern>.{png,pdf}

Rows = truth (L1, F1, F2); columns = IC error |x_a(0) - x_true(0)|, forecast RMSE at +1 TU, share of iterates with a
non-PD Hessian, gradient evaluations. Per model four boxes: strong 9 obs / strong 5 obs / weak 9 obs / weak 5 obs
(light = 9 obs, solid = 5 obs; hatched = weak; perfect-model reference strong only).
"""

import sys
from pathlib import Path

import numpy as np
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "src/scripts"))

from fig_models import COL, INK, MUTED, NAMES, save, style  # noqa: E402
from m8_lists import STAGES  # noqa: E402
from report_rect_4dv import per_case  # noqa: E402

SUBS = (("smoke", "9 obs (every 20)", 0.35), ("smoke_o40", "5 obs (every 40)", 0.95))
COLS = (("sol_deg", r"IC error $|x_a(0)-x_{true}(0)|$", False), ("fc1", "forecast RMSE, +1 TU", False),
        ("nonpd_it", "share of non-PD iterates", False), ("evals", "gradient evaluations", True))


def load(sub, tag, m, c, p):
    f = ROOT / "tmp/results/m8r" / sub / tag / m / f"bice_{c}_{p}_lbfgs_wolfe_lr1_val.nc"
    return per_case(f) if f.exists() else None


def main():
    p = sys.argv[1] if len(sys.argv) > 1 else "full"
    plt = style()
    fig, axes = plt.subplots(len(STAGES), len(COLS), figsize=(7.48, 2.1 * len(STAGES)),
                             gridspec_kw={"width_ratios": [1, 1, 1, 1]})
    for r, (tag, (_, _, ref, models)) in enumerate(STAGES.items()):
        ms = (ref,) + models
        for col, (key, title, logy) in enumerate(COLS):
            ax = axes[r, col]
            for i, m in enumerate(ms):
                for j, c in enumerate(("strong", "weak")):
                    if c == "weak" and m == ref:
                        continue
                    for k, (sub, _, alpha) in enumerate(SUBS):
                        df = load(sub, tag, m, c, p)
                        if df is None:
                            continue
                        v = df[key].to_numpy(float)
                        v = v[np.isfinite(v) & ~df.diverged.to_numpy()]
                        if v.size == 0:
                            continue
                        pos = i + (2 * j + k - 1.5) * 0.19
                        bp = ax.boxplot(v, positions=[pos], widths=0.16, showfliers=False, patch_artist=True,
                                        medianprops={"color": INK, "lw": 0.7}, whiskerprops={"lw": 0.5},
                                        capprops={"lw": 0.5})
                        bp["boxes"][0].set(facecolor=COL[m], alpha=alpha, lw=0.4,
                                           hatch="////" if c == "weak" else None, edgecolor=INK)
            ax.set_xticks(range(len(ms)), [NAMES[m] for m in ms], fontsize=6.5)
            ax.set_xlim(-0.6, len(ms) - 0.4)
            if logy:
                ax.set_yscale("log")
            ax.grid(axis="x", visible=False)
            ax.tick_params(axis="y", labelsize=6)
            if r == 0:
                ax.set_title(title, loc="left", color=INK, fontsize=7)
        axes[r, 0].set_ylabel(f"truth {tag}", fontsize=8, color=INK, fontweight="bold")
    proxy = [Patch(facecolor="#8a8984", alpha=a, edgecolor=INK, lw=0.4, label=f"strong, {lab}") for _, lab, a in SUBS]
    proxy += [Patch(facecolor="#8a8984", alpha=a, edgecolor=INK, lw=0.4, hatch="////", label=f"weak, {lab}")
              for _, lab, a in SUBS]
    fig.legend(handles=proxy, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.0), fontsize=6.5)
    fig.suptitle(f"M8-R smoke, L-BFGS, {p.replace('_', '-')} obs, 10 val cases: obs every 20 vs every 40 steps "
                 "(window 1.6 TU; same truth, x_b, B, Q, lr); first model of each row = perfect-model reference "
                 "(strong only)", x=0.01, ha="left", y=1.035, color=MUTED, fontsize=6.5)
    fig.tight_layout(rect=(0, 0, 1, 0.965))
    save(fig, f"m8r_obsgap_{p}")
    print(f"saved tmp/figs/m8r_obsgap_{p}.{{png,pdf}}")


if __name__ == "__main__":
    main()
