"""
README figure: local minima of the strong 4D-Var cost in the default M8-R configuration (5 obs every 40 steps, B x 4,
full obs, L-BFGS, 10 validation cases). Reads the global-minimum search of src/global_min_4dv.py (m8-classic-4dv):

    python src/fig_readme_globalmin.py --data-root <m8 worktree> [--sub smoke_o40]
        reads <data-root>/tmp/results/m8r/globalmin/<sub>/<truth>_<model>.json -> docs/figures/m8r_globalmin.png

(a) number of local minima found per case; (b) cases whose L-BFGS analysis lies in the global-minimum basin vs in a
secondary minimum; (c) per case, IC error of the global minimum x* (o) and of the L-BFGS analysis (x); a vertical
segment = the analysis is trapped in a secondary minimum.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "src/scripts"))
from fig_models import COL, GRID, INK, MUTED, NAMES, style  # noqa: E402
from m8_lists import STAGES  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--sub", default="smoke_o40")
    ap.add_argument("--out", default="docs/figures/m8r_globalmin")
    a = ap.parse_args()
    g = Path(a.data_root) / "tmp/results/m8r/globalmin" / a.sub

    cols = []                                                    # (truth, model, cases), in rectangle order
    for tag, (_, _, ref, models) in STAGES.items():
        for m in (ref,) + models:
            cols.append((tag, m, json.loads((g / f"{tag}_{m}.json").read_text())["cases"]))
    obs_every = json.loads((g / f"{cols[0][0]}_{cols[0][1]}.json").read_text()).get("obs_every", "?")

    plt = style()
    fig, axs = plt.subplots(3, 1, figsize=(7.48, 6.4), sharex=True, gridspec_kw={"height_ratios": [1, 0.8, 1.3]})
    x = np.arange(len(cols))
    rng = np.random.default_rng(0)
    for i, (tag, m, cs) in enumerate(cols):
        c = COL[m]
        n = len(cs)
        jit = np.linspace(-0.28, 0.28, n)
        # (a) number of local minima per case
        nm = np.array([q["n_min"] for q in cs], float)
        axs[0].scatter(i + jit, nm + rng.uniform(-0.08, 0.08, n), s=12, color=c, edgecolor="white", lw=0.4, zorder=3)
        axs[0].hlines(nm.mean(), i - 0.34, i + 0.34, color=INK, lw=1.2, zorder=4)
        axs[0].text(i, 0.35, f"{nm.mean():.1f}", ha="center", va="bottom", fontsize=6.5, color=INK)
        # (b) L-BFGS outcome: global basin vs secondary minimum
        ng = sum(q["a_is_global"] for q in cs)
        axs[1].bar(i, ng, width=0.6, color=c, edgecolor="white", lw=0.8, zorder=3)
        if n - ng:
            axs[1].bar(i, n - ng, bottom=ng, width=0.6, color="white", edgecolor=c, hatch="////", lw=0.8, zorder=3)
        axs[1].text(i, n + 0.3, f"{ng}/{n}", ha="center", va="bottom", fontsize=6.5, color=INK)
        # (c) IC error: global minimum (o) vs L-BFGS analysis (x)
        eg = np.array([q["err_glob"] for q in cs])
        ea = np.array([q["err_a"] for q in cs])
        trap = ~np.array([q["a_is_global"] for q in cs])
        axs[2].vlines((i + jit)[trap], eg[trap], ea[trap], color=c, lw=1.0, zorder=2)
        axs[2].scatter(i + jit, eg, s=14, facecolor="white", edgecolor=c, lw=1.0, zorder=3)
        axs[2].scatter((i + jit)[trap], ea[trap], s=18, marker="x", color=c, lw=1.2, zorder=4)
        axs[2].scatter(i, np.mean([q["err_b"] for q in cs]), s=40, marker="_", color=MUTED, lw=1.4, zorder=1)

    axs[0].set_ylabel("# local minima\nper case")
    axs[0].set_ylim(0, None)
    axs[0].yaxis.get_major_locator().set_params(integer=True)
    axs[1].set_ylabel("L-BFGS analysis\n(cases)")
    axs[1].set_ylim(0, 12)
    axs[1].set_yticks([0, 5, 10])
    axs[2].set_ylabel("IC error |x − x_true(0)|")
    axs[2].set_ylim(0, None)
    titles = ("(a) local minima of J found per case (dots); bar = mean",
              "(b) L-BFGS analysis in the global-minimum basin (solid) or in a secondary minimum (hatched)",
              "(c) IC error per case: global minimum x* (○), L-BFGS analysis trapped in a secondary minimum (×); "
              "grey dash = mean first-guess error")
    for ax, t in zip(axs, titles):
        ax.set_title(t, loc="left", fontsize=7, color=MUTED)
        ax.grid(axis="x", visible=False)

    # truth groups: separators + labels
    edges = np.cumsum([1 + len(ms) for _, _, _, ms in STAGES.values()])[:-1] - 0.5
    for ax in axs:
        for e in edges:
            ax.axvline(e, color=GRID, lw=1.0, zorder=0)
    axs[2].set_xticks(x, [NAMES[m] for _, m, _ in cols])
    start = 0
    for tag, (_, _, ref, ms) in STAGES.items():
        k = 1 + len(ms)
        axs[2].annotate(f"truth {tag}", xy=(start + (k - 1) / 2, 0), xycoords=("data", "axes fraction"),
                        xytext=(0, -24), textcoords="offset points", ha="center", va="top", fontsize=7.5, color=INK)
        start += k
    axs[2].set_xlim(-0.6, len(cols) - 0.4)
    fig.suptitle(f"Local minima of the strong 4D-Var cost: {len(cols[0][2])} validation cases, obs every {obs_every} "
                 "steps, full obs, B × 4, L-BFGS", x=0.01, ha="left", fontsize=8, color=INK)
    fig.tight_layout()
    out = ROOT / a.out
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out.with_suffix(".png"), dpi=200)
    print(f"saved {out.with_suffix('.png')}")


if __name__ == "__main__":
    main()
