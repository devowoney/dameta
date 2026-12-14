"""Per-truth case tables (pilot 2026-12-14), grid v5: meta-learner input x configuration vs classical 4D-Var.

    M10_GRID=v5 python src/cl63_v5_case_tables.py [--constraint both|strong|weak]

-> tmp/results/m10v5/m10v5_case_tables_test_<constraint>.md, two tables:
  OSSE  truth F1, estimation models F1 (perfect), E1 (good emulator), E1b (bad emulator)
  OSE   truth L1, estimation models F1 (mild misspecification), F2 (strong misspecification)
Rows: 4D-Var (strong-Wolfe L-BFGS, the teacher), ST / SI / UR x inputs (x, xk, xkg, xkgo), no DA. Per model 4 metrics,
mean ± std over the 200 test cases:
  IC     |x0_a - x_true(0)|_2 over the 6 variables          (per-case records tmp/results/m10v5/cases/, as the tables)
  fcst   forecast RMSE, 6 variables, leads 1..500 after the window (same source)
  a6     a6 share |a6| / |e|, fast-stable CLV-6 share of the IC error (truth dynamics) (same source)
  time   wall-clock time per case (s) of the controlled timing run (tmp/results/m10v5/timing/: one case at a time,
         1 thread, 8 processes per exclusive node; load check 0.96-1.04 vs a lone process); model runs per case
         (Table-2 unit, one per gradient evaluation) in brackets.
Diverged analyses are left out of IC / fcst / a6 and counted (d=n).
--constraint both (default, 2026-12-14) -> tmp/results/m10v5/m10v5_case_tables_test.md: strong vs weak side by side,
one table per estimation model, every metric as a strong | weak column pair (the perfect model F1 | F1 has no weak
problem: strong only).
"""
import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
os.environ.setdefault("M10_GRID", "v5")
from fig_m10v5_time import trec  # noqa: E402

RES = ROOT / "tmp/results/m10v5"
INPUTS = ["x", "xk", "xkg", "xkgo"]
ROWS = [("4D-Var (L-BFGS)", "teacher")] + [(f"{f}-{x}", f"{f}-{x}") for f in ("ST", "SI", "UR") for x in INPUTS]
ROWS += [("no DA (x_b)", "x_b")]
TABLES = [("OSSE — truth F1", "F1", [("F1 (perfect)", "f1"), ("E1 (good emulator)", "e1"), ("E1b (bad emulator)", "e1b")]),
          ("OSE — truth L1", "L1", [("F1 (mild misspec.)", "f1"), ("F2 (strong misspec.)", "f2")])]


def ms(v):
    v = v[np.isfinite(v)]
    return f"{v.mean():.3g} ± {v.std():.3g}" if len(v) else "·"


def cells(d, t, m, con, lr):
    g = d[d.learner == lr]
    nd = int((~g.ok.astype(bool)).sum())
    out = [ms(g[k].to_numpy(float)) + (f" (d={nd})" if nd and k == "ic" else "") for k in ("ic", "fc", "a6_share")]
    if lr == "x_b":
        return out + ["0"]
    ds = trec(t, m, con, lr)
    runs = g.runs.to_numpy(float)
    tm = ms(ds.t_iter.values[:, -1]) if ds is not None else "·"
    return out + [f"{tm} [{np.nanmean(runs):.3g}]"]


def both():
    """Strong vs weak: one table per (truth, estimation model); columns = metric x constraint (S | W)."""
    o = ["# M10 grid v5 — meta-learner input x configuration vs 4D-Var, strong vs weak constraint (test split)", "",
         "Source: src/cl63_v5_case_tables.py (--constraint both). Cells: mean ± std over the 200 test cases. S = strong "
         "constraint, W = weak constraint (model-error forcing η estimated). IC = ‖x₀ᵃ − x₀ᵗʳᵘᵉ‖₂ (6 variables); fcst = "
         "forecast RMSE (6 variables, leads 1..500 after the window; η included in the window if weak); a6 = a6 share "
         "|a6| / |e| (fast-stable CLV-6 share of the IC error, truth dynamics); time = wall-clock time per case in s "
         "(controlled timing run: one case at a time, 1 thread), [model runs per case] in brackets. ST = trajectory "
         "state error, SI = teacher imitation, UR = J(c^K) / J(c^0); inputs -x (x) | -xk (x, k) | -xkg (x, k, ∇J) | "
         "-xkgo (x, k, ∇J, yᵒᵇˢ); K = 20. (d=n) = n diverged analyses, left out. The perfect model (truth F1, model F1) "
         "has no weak problem.", ""]
    keys = ("IC", "fcst", "a6", "time [runs]")
    for tname, t, models in TABLES:
        o += [f"## {tname}", ""]
        for lab, m in models:
            cons = ["strong"] if m == t.lower() else ["strong", "weak"]
            D = {c: pd.read_csv(RES / "cases" / f"{t}_{m}_{c}_test.csv") for c in cons}
            o += [f"### {lab}", "", "| method | " + " | ".join(f"{k} {c[0].upper()}" for k in keys for c in cons) + " |",
                  "|---|" + "---|" * (len(keys) * len(cons))]
            for rlab, lr in ROWS:
                C = {c: cells(D[c], t, m, c, lr) for c in cons}
                o.append(f"| {rlab} | " + " | ".join(C[c][i] for i in range(len(keys)) for c in cons) + " |")
            o.append("")
    out = RES / "m10v5_case_tables_test.md"
    out.write_text("\n".join(o) + "\n")
    print(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--constraint", default="both", choices=["both", "strong", "weak"])
    a = ap.parse_args()
    if a.constraint == "both":
        return both()
    o = [f"# M10 grid v5 — meta-learner input x configuration vs 4D-Var, per truth (test split, {a.constraint})", "",
         "Source: src/cl63_v5_case_tables.py. Cells: mean ± std over the 200 test cases. IC = ‖x₀ᵃ − x₀ᵗʳᵘᵉ‖₂ (6 "
         "variables); fcst = forecast RMSE (6 variables, leads 1..500 after the window); a6 = a6 share |a6| / |e| "
         "(fast-stable CLV-6 share of the IC error, truth dynamics); time = wall-clock time per case in s (controlled "
         "timing run: one case at a time, 1 thread), [model runs per case] in brackets. ST = trajectory state error, "
         "SI = teacher imitation, UR = J(c^K) / J(c^0); inputs -x (x) | -xk (x, k) | -xkg (x, k, ∇J) | -xkgo (x, k, ∇J, "
         "yᵒᵇˢ); K = 20. (d=n) = n diverged analyses, left out.", ""]
    for tname, t, models in TABLES:
        if a.constraint == "weak":
            models = [x for x in models if x[1] != t.lower()]         # no weak perfect-model problem
        D = {m: pd.read_csv(RES / "cases" / f"{t}_{m}_{a.constraint}_test.csv") for _, m in models}
        o += [f"## {tname}", "", "| method | " + " | ".join(f"{lab}: {k}" for lab, _ in models
                                                          for k in ("IC", "fcst", "a6", "time [runs]")) + " |",
              "|---|" + "---|" * (4 * len(models))]
        for lab, lr in ROWS:
            o.append(f"| {lab} | " + " | ".join(c for _, m in models for c in cells(D[m], t, m, a.constraint, lr)) + " |")
        o.append("")
    out = RES / f"m10v5_case_tables_test_{a.constraint}.md"
    out.write_text("\n".join(o) + "\n")
    print(out)


if __name__ == "__main__":
    main()
