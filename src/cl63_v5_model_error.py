"""4D-Var distortion by model error and the meta learners' answer (pilot 2026-12-13), grid v5.

    M10_GRID=v5 python src/cl63_v5_model_error.py [--split test] [--truth pooled|F1|F2]

Reads the per-case records tmp/results/m10v5/cases/<truth>_<model>_<constraint>_<split>.csv (cl63_v4_report.py) and
writes tmp/results/m10v5/m10v5_model_error_<split>[_<truth>].md: per group one table per metric, columns = model-error
level (small -> large), rows = L-BFGS 4D-Var (the teacher), ST / SI / UR x every input (x, xk, xkg, xkgo), no DA,
floor. No input selection.
  --truth pooled (default): OSSE strong / weak (F1 + F2 truths pooled, 400 cases, = the v5 tables) and OSE strong / weak
  --truth F1 | F2: OSSE groups of that truth only (200 cases)
Cells mean ± std over cases (population std, as the tables; checked identical to m10v5_tables_test.md). Diverged
analyses (ok = False) are left out of every metric, as the tables, and counted (d=n).
IC error = |x0_a - x_true(0)|_2 over the 6 variables; forecast RMSE = RMS over the 6 variables of the estimation-model
forecast (window trajectory with eta if weak, then free forecast) over leads 1..500 after the window end.
Metrics: IC error, forecast RMSE, a6 share (fast-stable CLV-6 share of the IC error, truth dynamics), cost = model runs
per case as in Table 2 of the tables (gradient evaluations incl. line-search trials, + forward-only runs; mean).
Wall-clock time per case: from the timing run (cl63_v4.py timing), added when it is complete.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "tmp/results/m10v5"
INPUTS = ["x", "xk", "xkg", "xkgo"]
ROWS = [("4D-Var (L-BFGS)", "teacher")] + [(f"{f}-{x}", f"{f}-{x}") for f in ("ST", "SI", "UR") for x in INPUTS]
ROWS += [("no DA (x_b)", "x_b"), ("floor (x_true)", "x_true")]
METRICS = [("ic", "IC error |x₀ᵃ − x₀ᵗʳᵘᵉ|"), ("fc", "forecast RMSE"),
           ("a6_share", "physical consistency: a6 share |a6| / |e| (fast-stable CLV-6 share of the IC error)"),
           ("runs", "cost: model runs / case (as Table 2: gradient evaluations incl. line-search trials + forward-only "
                    "runs; mean)")]


def osse(truths, con):
    lv = [("perfect", "f"), ("good emulator", "e"), ("bad emulator", "eb")] if con == "strong" else \
        [("good emulator", "e"), ("bad emulator", "eb")]
    sfx = {"f": "", "e": "", "eb": "b"}
    return [(lab, [(t, ("f" if k == "f" else "e") + t[1] + sfx[k], con) for t in truths]) for lab, k in lv]


def ose(con):
    return [("spec F1 (mild)", [("L1", "f1", con)]), ("spec F2 (strong)", [("L1", "f2", con)]),
            ("good emulators", [("L1", "e1", con), ("L1", "e2", con)]),
            ("bad emulators", [("L1", "e1b", con), ("L1", "e2b", con)])]


def groups(truth):
    if truth == "pooled":
        return [("OSSE — strong (truths F1 + F2)", osse(["F1", "F2"], "strong")),
                ("OSSE — weak (truths F1 + F2)", osse(["F1", "F2"], "weak")),
                ("OSE — strong (truth L1)", ose("strong")), ("OSE — weak (truth L1)", ose("weak"))]
    return [(f"OSSE — strong (truth {truth})", osse([truth], "strong")),
            (f"OSSE — weak (truth {truth})", osse([truth], "weak"))]


def cell(d, lr, key):
    g = d[d.learner == lr]
    if g.empty:
        return "·"
    v = g[key].to_numpy(float)
    if key == "runs":
        return "0" if lr == "x_b" else ("·" if not np.isfinite(v).any() else f"{np.nanmean(v):.3g}")
    if not np.isfinite(v).any():
        return "·"
    nd = int((~g.ok.astype(bool)).sum())
    return f"{np.nanmean(v):.3g} ± {np.nanstd(v):.3g}" + (f" (d={nd})" if nd else "")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test")
    ap.add_argument("--truth", default="pooled", choices=["pooled", "F1", "F2"])
    a = ap.parse_args()
    load = lambda probs: pd.concat([pd.read_csv(RES / "cases" / f"{t}_{m}_{c}_{a.split}.csv") for t, m, c in probs])
    scope = "OSSE and OSE; OSSE pools the F1 and F2 truths (400 cases), OSE 200 cases" if a.truth == "pooled" else \
        f"OSSE with truth {a.truth} only (200 cases per column)"
    o = [f"# M10 grid v5 — 4D-Var distortion by model error and the meta learners ({a.split} split; {scope})", "",
         "Source: per-case records tmp/results/m10v5/cases/ (src/cl63_v5_model_error.py; same numbers as "
         "m10v5_tables_test.md for the pooled cells). Cells: mean ± std over cases; (d=n) = n diverged analyses (left out). IC "
         "error = ‖x₀ᵃ − x₀ᵗʳᵘᵉ‖₂ over the 6 variables (x, y, z, X, Y, Z); forecast RMSE = RMS over the 6 variables of "
         "the estimation-model forecast (window trajectory, η included if weak, then free forecast), leads 1..500 "
         "after the window end. Columns = model-error level, small -> large; rows = classical 4D-Var "
         "(strong-Wolfe L-BFGS, the teacher) and every rollout learner (ST = trajectory state error, SI = teacher "
         "imitation, UR = J(c^K) / J(c^0); inputs -x (x) | -xk (x, k) | -xkg (x, k, ∇J) | -xkgo (x, k, ∇J, yᵒᵇˢ); K = "
         "20), no input selection. Cost: model runs per case as in Table 2 (one per gradient evaluation); wall-clock "
         "time per case follows from the timing run.", ""]
    for gname, cols in groups(a.truth):
        D = [load(probs) for _, probs in cols]
        o += [f"## {gname}", "", "Problems (truth | estimation model): " + "; ".join(
            f"{lab} = " + " + ".join(f"{m.upper()} | {t}" for t, m, _ in probs) for lab, probs in cols), ""]
        for key, mname in METRICS:
            o += [f"**{mname}**", "", "| method | " + " | ".join(lab for lab, _ in cols) + " |", "|---|" + "---|" * len(cols)]
            for lab, lr in ROWS:
                o.append(f"| {lab} | " + " | ".join(cell(d, lr, key) for d in D) + " |")
            o.append("")
    out = RES / f"m10v5_model_error_{a.split}{'' if a.truth == 'pooled' else '_' + a.truth}.md"
    out.write_text("\n".join(o) + "\n")
    print(out)


if __name__ == "__main__":
    main()
