"""
M10 truth-free tuning on the coupled L63 (same rules as M8-R, src/select_q.py / src/select_lr.py).

    python src/cl63_select.py lists      # command lists tmp/lists/m10_qtune.txt, tmp/lists/m10_lrtune.txt
    python src/cl63_select.py q          # pick q per model     -> tmp/data_cl63/q_chi2_seed42.json, tmp/results/m10/qtune.md
    python src/cl63_select.py lr         # pick GD lr           -> tmp/data_cl63/gd_lr_seed42.json, tmp/results/m10/lrtune.md

Q (chi2 / Talagrand): weak L-BFGS on 50 TRAIN cases per q of the grid; r(q) = median 2 J_min / p, p = 5 x 6 = 30;
pick the q with r closest to 1 (|log r|); plateau rule (generalised 2026-12-08, B x 4 keeps r < 1): if r <= 1.05 already
at the smallest q, take the largest q with r >= 0.95 r(q_min) (M8 rule when r(q_min) ~ 1). GD lr: 100 VAL cases, 1000 iterations; lr = lowest median final J among the lrs with <= 2 % non-finite
cases (never test).
"""

import json
import sys
from pathlib import Path

import numpy as np
import xarray as xr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from dameta.coupled.da import GRID, SEED, TRUTH_DIRS  # noqa: E402

DATA_DIR = TRUTH_DIRS["L1"]
# grid v4 OSSE (2026-12-08): weak-constraint models per truth; records tmp/results/m10/qtune_t<T>/, picks in the truth dir
OSSE_WEAK = {"F1": ["e1", "e1b"], "F2": ["e2", "e2b"]}

RES = ROOT / "tmp/results/m10"
MODELS = ["f1", "f2", "e1", "e2", "e1b", "e2b"]
ALL = ["l1"] + MODELS
Q_GRID = [1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0]   # 10, 30: upper-edge extension
LR_GRID = [1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 0.1]
P_OBS = 30
LOG = "tmp/logs/m10"


def lists():
    (ROOT / "tmp/lists").mkdir(parents=True, exist_ok=True)
    q = [f"python src/cl63_run.py classical --model {m} --constraint weak --method lbfgs_wolfe --split train --n 50 "
         f"--q {v:g} --no_diag --out tmp/results/m10/qtune/{m}_q{v:g}.nc > {LOG}/qtune_{m}_q{v:g}.log 2>&1"
         for m in MODELS for v in Q_GRID]
    (ROOT / "tmp/lists/m10_qtune.txt").write_text("\n".join(q) + "\n")
    print(len(q), "q lines")


def lr_lists():
    lines = []
    for m in ALL:
        for c in (("strong",) if m == "l1" else ("strong", "weak")):
            for lr in LR_GRID:
                lines.append(f"python src/cl63_run.py classical --model {m} --constraint {c} --method gd --lr {lr:g} "
                             f"--split val --n 100 --no_diag --out tmp/results/m10/lrtune/{m}_{c}_lr{lr:g}.nc "
                             f"> {LOG}/lrtune_{m}_{c}_lr{lr:g}.log 2>&1")
    (ROOT / "tmp/lists/m10_lrtune.txt").write_text("\n".join(lines) + "\n")
    print(len(lines), "lr lines")


def pick_q(truth: str = "L1"):
    models = MODELS if truth == "L1" else OSSE_WEAK[truth]
    if GRID == "v4":
        res, p_obs = RES, P_OBS
        qdir = RES / ("qtune" if truth == "L1" else f"qtune_t{truth}")
    else:                                   # grid v5: records tmp/results/m10v5/qtune_t<T>/, p = number of observed values
        res = ROOT / f"tmp/results/m10{GRID}"
        qdir = res / f"qtune_t{truth}"
        p_obs = int(xr.load_dataset(TRUTH_DIRS[truth] / f"cl63_train_seed{SEED}.nc").obs_mask.values.sum())
    out, md = {}, [f"# M10 chi2-tuned q, truth {truth}, grid {GRID} (weak L-BFGS, 50 train cases): median 2 J_min / p, "
                   f"p = {p_obs}", "",
                   "| model | " + " | ".join(f"{v:g}" for v in Q_GRID) + " | pick | non-finite |",
                   "|---|" + "---|" * (len(Q_GRID) + 2)]
    for m in models:
        r, ndiv = {}, 0
        for v in Q_GRID:
            f = qdir / f"{m}_q{v:g}.nc"
            if not f.exists():
                continue
            j = xr.load_dataset(f).J_iter.values[:, -1]
            ndiv += int((~np.isfinite(j)).sum())
            r[v] = float(np.nanmedian(2 * j / p_obs))
        qs = sorted(r)
        if r[qs[0]] <= 1.05:          # chi2 cannot see the model error (r <= ~1 already at q -> 0): plateau edge
            q = max(v for v in qs if r[v] >= 0.95 * r[qs[0]])
            rule = "plateau"
        else:
            q = min(qs, key=lambda v: abs(np.log(r[v])))
            rule = "closest"
        edge = q in (qs[0], qs[-1])
        out[m] = {"q": q, "ratio": r[q], "rule": rule, "edge": edge, "grid": {f"{k:g}": v for k, v in r.items()},
                  "n_div": ndiv}
        md.append(f"| {m.upper()} | " + " | ".join(f"{r[v]:.2f}" if v in r else "—" for v in Q_GRID)
                  + f" | {q:g} ({rule}{', EDGE' if edge else ''}) | {ndiv} |")
    (TRUTH_DIRS[truth] / f"q_chi2_seed{SEED}.json").write_text(json.dumps(out, indent=1))
    (res / ("qtune.md" if truth == "L1" and GRID == "v4" else f"qtune_t{truth}.md")).write_text("\n".join(md) + "\n")
    print("\n".join(md))


def pick_lr():
    out, md = {}, ["# M10 GD learning rate (100 val cases, 1000 iterations): median final J [non-finite]", "",
                   "| model / constraint | " + " | ".join(f"{v:g}" for v in LR_GRID) + " | pick |",
                   "|---|" + "---|" * (len(LR_GRID) + 1)]
    for m in ALL:
        for c in (("strong",) if m == "l1" else ("strong", "weak")):
            cell, ok = {}, {}
            for lr in LR_GRID:
                f = RES / "lrtune" / f"{m}_{c}_lr{lr:g}.nc"
                if not f.exists():
                    continue
                j = xr.load_dataset(f).J_iter.values[:, -1]
                nd = int((~np.isfinite(j)).sum())
                cell[lr] = f"{np.nanmedian(j):.2f} [{nd}]"
                if nd <= 0.02 * len(j):
                    ok[lr] = float(np.nanmedian(j))
            lr = min(ok, key=ok.get)
            out[f"{m}/{c}"] = lr
            md.append(f"| {m.upper()} {c} | " + " | ".join(cell.get(v, "—") for v in LR_GRID) + f" | {lr:g} |")
    (DATA_DIR / f"gd_lr_seed{SEED}.json").write_text(json.dumps(out, indent=1))
    (RES / "lrtune.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


def pick_lr5():
    """Grid v5 (2026-12-11): GD and Adam (2026-12-12: replaces Adagrad) step size per problem (truth, model, constraint), same rule as pick_lr
    (100 VAL cases, 1000 iterations, lowest median final J among the step sizes with <= 2 % non-finite cases)
    -> <truth dir>/opt_lr_seed42.json {method: {"<model>/<constraint>": lr}}, tmp/results/m10v5/lrtune.md."""
    sys.path.insert(0, str(ROOT / "src" / "scripts"))
    from m10v4_lists import OPT_GRID, PROBLEMS, RES as RES5
    res = ROOT / RES5
    from m10v4_lists import N_LRTUNE
    md = [f"# M10 grid {GRID} GD / Adam step size ({N_LRTUNE} val cases, 1000 iterations): median final J [non-finite]", ""]
    picks = {t: {meth: {} for meth in OPT_GRID} for t in TRUTH_DIRS}
    for meth, grid in OPT_GRID.items():
        md += [f"## {meth}", "", "| problem | " + " | ".join(f"{v:g}" for v in grid) + " | pick |",
               "|---|" + "---|" * (len(grid) + 1)]
        for t, m, c in PROBLEMS:
            cell, ok = {}, {}
            for lr in grid:
                f = res / "lrtune" / f"{t}_{m}_{c}_{meth}_lr{lr:g}.nc"
                if not f.exists():
                    continue
                j = xr.load_dataset(f).J_iter.values[:, -1]
                nd = int((~np.isfinite(j)).sum())
                cell[lr] = f"{np.nanmedian(j):.2f} [{nd}]"
                if nd <= 0.02 * len(j):
                    ok[lr] = float(np.nanmedian(j))
            lr = min(ok, key=ok.get)
            picks[t][meth][f"{m}/{c}"] = lr
            edge = " EDGE" if lr in (grid[0], grid[-1]) else ""
            md.append(f"| {t} {m.upper()} {c} | " + " | ".join(cell.get(v, "—") for v in grid) + f" | {lr:g}{edge} |")
        md.append("")
    for t, p in picks.items():
        (TRUTH_DIRS[t] / f"opt_lr_seed{SEED}.json").write_text(json.dumps(p, indent=1))
    (res / "lrtune.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    if sys.argv[1] == "lr5":
        pick_lr5()
        sys.exit()
    if sys.argv[1] == "q":
        pick_q(sys.argv[2] if len(sys.argv) > 2 else "L1")
    else:
        {"lists": lambda: (lists(), lr_lists()), "lr": pick_lr}[sys.argv[1]]()
