"""
B-inflation test at 5 obs (obs every 40 steps; pilot 2026-11-30): L-BFGS, 10 val cases, b_infl in {1, 4, 16}, strong +
weak (Q chi2-re-tuned for the 40-step gap), full + x-only obs. Runs: tmp/results/m8r/binfl_o40/b<infl>/<truth>/<model>/.

    python src/report_binfl_o40.py   -> tmp/results/m8r/binfl_o40.md, tmp/figs/m8r_binfl_o40_<pattern>.{png,pdf}

Figure: rows = truth, columns = IC error, forecast RMSE at +1 TU, share of non-PD iterates, gradient evaluations;
per model boxes b_infl 1 / 4 / 16 (light -> dark), strong plain, weak hatched.
"""

import sys
from pathlib import Path

import numpy as np
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "src/scripts"))

from fig_models import COL, INK, MUTED, NAMES, save, style  # noqa: E402
from m8_lists import BINFL, PATTERNS, STAGES  # noqa: E402
from report_rect_4dv import per_case  # noqa: E402

RES = ROOT / "tmp/results/m8r/binfl_o40"
ALPHA = {1.0: 0.3, 4.0: 0.6, 16.0: 0.95}
SHOW = (("sol_deg", "IC error"), ("fc1", "fc RMSE +1 TU"), ("nonpd_it", "non-PD share"), ("evals", "gradients"))


def load(b, tag, m, c, p):
    f = RES / f"b{b:g}" / tag / m / f"bice_{c}_{p}_lbfgs_wolfe_lr1_val.nc"
    return per_case(f) if f.exists() else None


def ms(df, k):
    v = df[k].to_numpy(float)
    v = v[np.isfinite(v)]
    return "—" if v.size == 0 else f"{v.mean():.2f} ± {v.std():.2f}"


def table():
    md = ["# B inflation at 5 obs (every 40 steps), L-BFGS, 10 val cases", "",
          "Q chi2-re-tuned for the 40-step gap (weak); mean ± std over cases (diverged excluded).", ""]
    for p in PATTERNS:
        md += [f"## {p}", "", "| truth | model | scheme | b_infl | div | " + " | ".join(t for _, t in SHOW) + " |",
               "|---" * (len(SHOW) + 5) + "|"]
        for tag, (_, _, ref, models) in STAGES.items():
            for m in (ref,) + models:
                for c in (("strong",) if m == ref else ("strong", "weak")):
                    for b in BINFL:
                        df = load(b, tag, m, c, p)
                        if df is None:
                            continue
                        md.append(f"| {tag} | {m} | {c} | {b:g} | {int(df.diverged.sum())}/{len(df)} | "
                                  + " | ".join(ms(df, k) for k, _ in SHOW) + " |")
        md.append("")
    (ROOT / "tmp/results/m8r/binfl_o40.md").write_text("\n".join(md))
    print("wrote tmp/results/m8r/binfl_o40.md")


def figure(plt, p):
    fig, axes = plt.subplots(len(STAGES), len(SHOW), figsize=(7.48, 2.1 * len(STAGES)))
    for r, (tag, (_, _, ref, models)) in enumerate(STAGES.items()):
        ms_ = (ref,) + models
        for col, (key, title) in enumerate(SHOW):
            ax = axes[r, col]
            for i, m in enumerate(ms_):
                slots = [(c, b) for c in ("strong", "weak") for b in BINFL if not (c == "weak" and m == ref)]
                for s, (c, b) in enumerate(slots):
                    df = load(b, tag, m, c, p)
                    if df is None:
                        continue
                    v = df[key].to_numpy(float)
                    v = v[np.isfinite(v) & ~df.diverged.to_numpy()]
                    if v.size == 0:
                        continue
                    pos = i + (s - 2.5) * 0.13
                    bp = ax.boxplot(v, positions=[pos], widths=0.11, showfliers=False, patch_artist=True,
                                    medianprops={"color": INK, "lw": 0.6}, whiskerprops={"lw": 0.5},
                                    capprops={"lw": 0.5})
                    bp["boxes"][0].set(facecolor=COL[m], alpha=ALPHA[b], lw=0.4, edgecolor=INK,
                                       hatch="////" if c == "weak" else None)
            ax.set_xticks(range(len(ms_)), [NAMES[m] for m in ms_], fontsize=6.5)
            ax.set_xlim(-0.6, len(ms_) - 0.4)
            if key == "evals":
                ax.set_yscale("log")
            ax.grid(axis="x", visible=False)
            ax.tick_params(axis="y", labelsize=6)
            if r == 0:
                ax.set_title(title, loc="left", color=INK, fontsize=7)
        axes[r, 0].set_ylabel(f"truth {tag}", fontsize=8, color=INK, fontweight="bold")
    proxy = [Patch(facecolor="#8a8984", alpha=ALPHA[b], edgecolor=INK, lw=0.4, hatch=h, label=f"{c}, B × {b:g}")
             for c, h in (("strong", None), ("weak", "////")) for b in BINFL]
    fig.legend(handles=proxy, ncol=6, loc="upper center", bbox_to_anchor=(0.5, 1.0), fontsize=6.5)
    fig.suptitle(f"B inflation at 5 obs (every 40 steps), L-BFGS, {p.replace('_', '-')} obs, 10 val cases; weak Q "
                 "re-tuned for the 40-step gap; first model of each row = perfect-model reference (strong only)",
                 x=0.01, ha="left", y=1.035, color=MUTED, fontsize=6.5)
    fig.tight_layout(rect=(0, 0, 1, 0.965))
    save(fig, f"m8r_binfl_o40_{p}")
    plt.close(fig)


def main():
    table()
    plt = style()
    for p in PATTERNS:
        figure(plt, p)
    print("saved tmp/figs/m8r_binfl_o40_{full,x_only}")


if __name__ == "__main__":
    main()
