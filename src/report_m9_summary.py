"""
M9 summary (pilot 2026-12-01): two tables, every meta module (SO / SR / UO / UR x input A-D, seed 0) with the
teacher reference, POOLED over all problems of a scope:
    TRAINING CASES  the first M9_NTRAIN (10) train cases of every problem (learners seen these cases in training;
                    records <exp>_train.nc of stage train_eval)
    INFERENCE       the test split (200 cases per problem; records <exp>_test.nc)
Columns, mean ± std over the pooled cases (same cases for every row):
    IC error      |x0_a - x0_true|_2
    traj. error   mean |x_model(t) - x_true(t)| over the window + 5 TU, trajectory of the estimation model from the analysis
    cost          model runs until J <= 1.01 J*_T, J*_T = final J of the L-BFGS teacher on the SAME case; g = gradients
                  (forward + adjoint, line search incl.), f = forward runs only (no adjoint); [fraction of cases reached]
    fwd / bwd     computational cost per case to the method's OWN stopping point: forward runs and backward (adjoint) runs
                  of the model (a gradient = 1 fwd + 1 bwd, line-search trials incl.; forward-only learners: fwd only;
                  rollouts A/B: 0; network evaluations, reporting J and diagnostics not counted)
    wall ms       optimizer wall-clock of the record / cases (one CPU thread). Depends on the IMPLEMENTATION: the L-BFGS
                  line search loops case by case, the rollouts run all cases in one batch; ‡ = the timer includes
                  diagnostic true gradients not needed by the method (greedy runner SO/UO-A/B: one per iteration;
                  gradient-free rollouts SR/UR-A/B: one per step) -> inflated. Use fwd / bwd to compare methods.
                  SO/UO-A/B forward runs = J for the STOPPING RULE only (the meta module needs no model run; with a
                  fixed iteration budget they would need 0, like the rollouts).
Diverged cases (non-finite final J) are left out of the statistics and counted; trajectory blow-ups (traj. error
> 1e3: forecast of the estimation model explodes from an off-attractor analysis) are left out of that column, counted.

Usage (project root):  python src/report_m9_summary.py [osse|ose] [strong|weak]   -> tmp/results/m9/m9_summary_<scope><OBS>[_<con>].md
"""

import glob
import sys
from pathlib import Path

import numpy as np
import xarray as xr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "src/scripts"))
from dameta.meta.m9_grid import ACTIVE_CELLS, CELLS, COLUMNS, DEFERRED_COLUMNS, ROWS  # noqa: E402

COLUMNS = {**COLUMNS, **DEFERRED_COLUMNS, "Ca": "x, ∇J, k, previous update", "Cy": "x, ∇J, k, gradient difference"}
SUMMARY_CELLS = ACTIVE_CELLS + ["SO-E", "UO-E"]   # pilot 2026-12-01: column E, SO only; 2026-12-04: + UO-E (M6 cell 2)
if "UO-Ca" in CELLS:                       # pilot 2026-12-03: UO-C(a) = UO-C + own previous update, row after UO-C
    SUMMARY_CELLS.insert(SUMMARY_CELLS.index("UO-C") + 1, "UO-Ca")
if "UO-Cy" in CELLS:                       # pilot 2026-12-04: UO-C(y) = UO-C(a) with y = g^k - g^{k-1} instead
    SUMMARY_CELLS.insert(SUMMARY_CELLS.index("UO-Ca") + 1 if "UO-Ca" in SUMMARY_CELLS else
                         SUMMARY_CELLS.index("UO-C") + 1, "UO-Cy")
from m9_lists import OBS, PAT, SCOPES, grp  # noqa: E402
from report_m9 import ms, to_target  # noqa: E402

RES = ROOT / "tmp/results/m9"
TRAJ_BLOWUP = 1e3              # trajectory error above this = forecast blow-up (excluded, counted)


def teacher(truth, model, con, split):
    h = sorted(glob.glob(str(RES / grp(truth) / "ref" / model / f"bice_{con}_{PAT}_lbfgs_wolfe_lr*_{split}.nc")))
    return xr.load_dataset(h[0]) if h else None


GREEDY_RUNNER = ("student_free", "greedy")   # run_greedy: its timer includes one diagnostic true gradient / iteration


def compute(ds):
    """Per case: forward runs, backward (adjoint) runs to the method's stopping point (line search incl.; reporting
    J evaluations and diagnostics not counted), and the record's optimizer wall-clock (batch total, s)."""
    n = ds.sizes["ic"]
    bwd = ds.grad_cum.values[:, -1].astype(float) if "grad_cum" in ds else ds.n_grad_evals.values.astype(float)
    fwd_only = ds.n_fwd_evals.values.astype(float) if "n_fwd_evals" in ds else np.zeros(n)
    return bwd + fwd_only, bwd, float(ds.attrs.get("wall_s", np.nan))


def pooled(split, scope):
    """{row name: dict of pooled arrays + unit}; first guess and teacher included."""
    acc = {}

    def add(name, ic, traj, cost, unit, ok, ds=None):
        a = acc.setdefault(name, {"ic": [], "traj": [], "cost": [], "div": 0, "n": 0, "unit": unit,
                                  "fwd": [], "bwd": [], "wall": 0.0})
        a["ic"].append(ic[ok]); a["traj"].append(traj[ok]); a["cost"].append(cost[ok])   # noqa: E702
        a["div"] += int((~ok).sum()); a["n"] += ok.size                                     # noqa: E702
        if ds is not None:                                  # computational cost: every case (diverged included)
            f, b, w = compute(ds)
            a["fwd"].append(f); a["bwd"].append(b); a["wall"] += w                           # noqa: E702
    for truth, model, con, _ in SCOPES[scope]:
        T = teacher(truth, model, con, split)
        if T is None:
            continue
        n = T.sizes["ic"]
        jt = T.J_iter.values[:, -1]
        ok_t = np.isfinite(jt)
        add("first guess", T.rmse_x0_b.values * np.sqrt(3.0), np.full(n, np.nan), np.zeros(n), "", np.ones(n, bool))
        c, u = to_target(T, jt, "lbfgs_wolfe")
        add("L-BFGS teacher", T.sol_deg.values, T.traj_deg.values, c, u, ok_t, T)
        for cell in SUMMARY_CELLS:
            p = RES / grp(truth) / f"{model}_{con}_{PAT}_{cell}_s0_{split}.nc"
            if not p.exists():
                continue
            L = xr.load_dataset(p)
            m = L.sizes["ic"]
            ok = np.isfinite(L.J_iter.values[:, -1])
            c, u = to_target(L, jt[:m], CELLS[cell][0])
            add(cell, L.sol_deg.values, L.traj_deg.values, c, u, ok, L)
    return acc


def table(split, scope, title) -> list:
    acc = pooled(split, scope)
    out = [f"## {title}", "", "| module | input | IC error | traj. error | cost to 1.01 J*_T [reached] | fwd runs / case "
           "| bwd (adjoint) runs / case | wall ms / case | cases |",
           "|---|---|---|---|---|---|---|---|---|"]
    order = ["first guess", "L-BFGS teacher"] + [c for c in SUMMARY_CELLS]
    for name in order:
        if name not in acc:
            r, c = name.split("-") if name in CELLS else (name, "")
            out.append(f"| {ROWS.get(r, r) if c else name} | {COLUMNS.get(c, '')} |" + " · |" * 7)
            continue
        a = acc[name]
        ic, tr, co = (np.concatenate(a[k]) for k in ("ic", "traj", "cost"))
        reached = np.isfinite(co).mean() if co.size else np.nan
        cost = "0" if name == "first guess" else (f"{ms(co)} {a['unit']} [{reached:.2f}]" if np.isfinite(co).any()
                                                   else f"not reached [0.00]")
        div = f" ({a['div']} diverged)" if a["div"] else ""
        if name in CELLS:
            r, c = name.split("-")
            label, inp = f"**{r}**", f"{({'Ca': 'C(a)', 'Cy': 'C(y)'}).get(c, c)}: {COLUMNS[c]}"
        else:
            label, inp = f"**{name}**", "—"
        # trajectory blow-up: the estimation-model forecast from an off-attractor analysis explodes (error > 1e3)
        # while J at the analysis is finite -> left out of the trajectory column and counted
        blow = tr > TRAJ_BLOWUP
        trs = "—" if name == "first guess" else ms(tr[~blow]) + (f" ({int(blow.sum())} blow-up)" if blow.any() else "")
        if name == "first guess":
            comp = "0 | 0 | 0"
        else:
            fw, bw = np.concatenate(a["fwd"]), np.concatenate(a["bwd"])
            # ‡ = timer includes diagnostic true gradients not needed by the method: greedy runner (SO/UO-A/B, one per
            # iteration) and gradient-free rollouts (SR/UR-A/B: run_meta_a diag=True, one per step)
            # (grid v2: greedy-runner cells with gradient input, C/D, use their own gradient: no extra diagnostic)
            flag = " ‡" if name in CELLS and name[-1] in "AB" and (CELLS[name][0] in GREEDY_RUNNER
                                                                    or CELLS[name][0] == "unroll") else ""
            comp = f"{ms(fw)} | {ms(bw)} | {1e3 * a['wall'] / max(fw.size, 1):.3g}{flag}"
        out.append(f"| {label} | {inp} | {ms(ic)} | {trs} | {cost} | {comp} | {a['n']}{div} |")
    return out + [""]


def main():
    scope = sys.argv[1] if len(sys.argv) > 1 else "osse"
    con = sys.argv[2] if len(sys.argv) > 2 else ""          # optional: strong | weak (pool only that constraint)
    if con:
        SCOPES[scope] = [p for p in SCOPES[scope] if p[2] == con]
    probs = ", ".join(f"{t} {m.upper()} {c}" for t, m, c, _ in SCOPES[scope])
    lines = [f"# M9 meta modules vs teacher — {scope.upper()}, {OBS or '9 obs'}", "",
             f"Pooled over the {len(SCOPES[scope])} problems ({probs}); seed 0; teacher = strong-Wolfe L-BFGS; same "
             "cases in every row. Rows: SO supervised student optimizer, SR supervised rollout (truth), UO "
             "unsupervised student optimizer, UR unsupervised rollout (K = 20). Definitions: docstring of "
             "src/report_m9_summary.py.", ""]
    lines += table("train", scope, "Training cases (first 10 train cases of every problem)")
    lines += table("test", scope, "Inference (test split, 200 cases per problem)")
    out = RES / f"m9_summary_{scope}{OBS}{'_' + con if con else ''}.md"
    out.write_text("\n".join(lines) + "\n")
    print(f"-> {out}")


if __name__ == "__main__":
    main()
