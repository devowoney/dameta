"""
Summary of src/global_min_4dv.py for the obs-gap test (9 obs = smoke, 5 obs = smoke_o40), strong, full obs, L-BFGS:

    python src/report_global_min.py   -> tmp/results/m8r/globalmin/global_min.md

Per (truth, model) and obs gap, mean ± std over cases: share of cases whose L-BFGS analysis lies in the global-minimum
basin, number of local minima found, IC error of the analysis / of the global minimum, and the model-error impact at
the global minimum: |x*_model - x*_ref| and err(x*_model) - err(x*_ref) (ref = perfect model of that truth, per case).
"""

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src/scripts"))
from m8_lists import STAGES  # noqa: E402

G = ROOT / "tmp/results/m8r/globalmin"
SUBS = (("smoke", "9"), ("smoke_o40", "5"))


def ms(a, f=".2f"):
    a = np.asarray(a, float)
    return f"{a.mean():{f}} ± {a.std():{f}}"


def load(sub, tag, m):
    p = G / sub / f"{tag}_{m}.json"
    return json.loads(p.read_text())["cases"] if p.exists() else None


def main():
    md = ["# Global minimum of the strong 4D-Var cost: 9 obs (every 20) vs 5 obs (every 40)", "",
          "Strong, full obs, 10 val cases, L-BFGS analysis vs dense-grid + multistart global search "
          "(src/global_min_4dv.py). Mean ± std over cases. glob = global minimum x*; ref = perfect model of the truth.",
          "", "| truth | model | obs | L-BFGS at global min | # local minima | IC err L-BFGS | IC err x* | "
          "IC err x_b | L-BFGS stopped short | J(x_a) − J(x*) | \\|x*_m − x*_ref\\| | err(x*_m) − err(x*_ref) |", "|---" * 12 + "|"]
    for tag, (_, _, ref, models) in STAGES.items():
        for m in (ref,) + models:
            for sub, lab in SUBS:
                c, r = load(sub, tag, m), load(sub, tag, ref)
                if c is None:
                    continue
                share = np.mean([x["a_is_global"] for x in c])
                dj = [x["J_a"] - x["J_glob"] for x in c]
                short = sum(x["J_a"] - x["J_a_basin"] > 0.01 * x["J_a_basin"] for x in c)   # not at a stationary pt
                if m != ref and r is not None:
                    dx = [np.linalg.norm(np.subtract(a["x_glob"], b["x_glob"])) for a, b in zip(c, r)]
                    de = [a["err_glob"] - b["err_glob"] for a, b in zip(c, r)]
                    imp = f"{ms(dx)} | {ms(de)}"
                else:
                    imp = "— | —"
                md.append(f"| {tag} | {m} | {lab} | {share:.0%} ({sum(x['a_is_global'] for x in c)}/{len(c)}) | "
                          f"{ms([x['n_min'] for x in c], '.1f')} | {ms([x['err_a'] for x in c])} | "
                          f"{ms([x['err_glob'] for x in c])} | {ms([x['err_b'] for x in c])} | {short}/{len(c)} | {ms(dj)} | {imp} |")
    (G / "global_min.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__" and "binfl" not in sys.argv:
    main()


# ---- B-inflation mode (pilot 2026-11-30): python src/report_global_min.py binfl -------------------------------------
# sets: (obs label, b_infl) -> globalmin sub-dir; B x 4 = the default smoke / smoke_o40 runs (same configuration)
BSETS = {("9", 1): "binfl/b1", ("9", 4): "smoke", ("9", 16): "binfl/b16",
         ("5", 1): "binfl_o40/b1", ("5", 4): "smoke_o40", ("5", 16): "binfl_o40/b16"}


def binfl():
    from fig_models import COL, INK, MUTED, NAMES, save, style
    bs = (1, 4, 16)
    md = ["# Global minimum of the strong 4D-Var cost vs B inflation, 9 vs 5 obs", "",
          "Strong, full obs, 10 val cases (src/global_min_4dv.py). Cell = mean # local minima | cases with the L-BFGS "
          "analysis in the global-minimum basin | mean IC error of the global minimum x*.", "",
          "| truth | model | " + " | ".join(f"{o} obs, B×{b}" for o in ("9", "5") for b in bs) + " |",
          "|---" * 8 + "|"]
    stats = {}
    for tag, (_, _, ref, models) in STAGES.items():
        for m in (ref,) + models:
            cells = []
            for o in ("9", "5"):
                for b in bs:
                    c = load(BSETS[(o, b)], tag, m)
                    if c is None:
                        cells.append("—")
                        continue
                    nm, ng = np.mean([x["n_min"] for x in c]), sum(x["a_is_global"] for x in c)
                    eg = np.mean([x["err_glob"] for x in c])
                    stats[(tag, m, o, b)] = (nm, ng / len(c))
                    cells.append(f"{nm:.1f} \\| {ng}/{len(c)} \\| {eg:.2f}")
            md.append(f"| {tag} | {m} | " + " | ".join(cells) + " |")
    (G / "global_min_binfl.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))

    plt = style()
    fig, axes = plt.subplots(2, len(STAGES), figsize=(7.48, 4.4), sharex=True)
    for col, (tag, (_, _, ref, models)) in enumerate(STAGES.items()):
        for m in (ref,) + models:
            for o, ls, mk in (("9", "-", "o"), ("5", "--", "s")):
                v = [stats.get((tag, m, o, b)) for b in bs]
                if any(x is None for x in v):
                    continue
                for r in (0, 1):
                    axes[r, col].plot(bs, [x[r] for x in v], ls=ls, marker=mk, ms=4, lw=1.4, color=COL[m],
                                      label=f"{NAMES[m]}, {o} obs")
        axes[0, col].set_title(f"truth {tag}", loc="left", color=INK, fontsize=8)
        for r in (0, 1):
            axes[r, col].set_xscale("log", base=2)
            axes[r, col].set_xticks(bs, [f"×{b}" for b in bs])
        axes[1, col].set_xlabel("B inflation")
        axes[1, col].set_ylim(-0.05, 1.05)
    axes[0, 0].set_ylabel("mean # local minima")
    axes[1, 0].set_ylabel("share of cases: L-BFGS\nin global-min basin")
    fig.suptitle("Strong 4D-Var cost, full obs, 10 val cases: solid = 9 obs (every 20), dashed = 5 obs (every 40)",
                 x=0.01, ha="left", color=MUTED, fontsize=7)
    from matplotlib.lines import Line2D
    seen = list(dict.fromkeys(m for tag, (_, _, ref, ms_) in STAGES.items() for m in (ref,) + ms_))
    hs = [Line2D([], [], color=COL[m], lw=2, label=NAMES[m]) for m in seen]
    hs += [Line2D([], [], color=MUTED, ls="-", marker="o", ms=4, label="9 obs"),
           Line2D([], [], color=MUTED, ls="--", marker="s", ms=4, label="5 obs")]
    fig.legend(handles=hs, ncol=len(hs), loc="lower center", bbox_to_anchor=(0.5, -0.02), fontsize=6.5)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    save(fig, "m8r_globalmin_binfl")
    print("saved tmp/figs/m8r_globalmin_binfl.{png,pdf}")


if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "binfl":
    sys.path.insert(0, str(ROOT / "src"))
    binfl()
