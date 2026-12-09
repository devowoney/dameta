"""
M10 campaign task lists for the watchdog (tmp/scripts/campaign/m10_campaign.py: [{"id", "cmd", "outputs", "logs"}]).

    python src/scripts/m10_lists.py <stage>   -> tmp/lists/m10_<stage>.json
Stages (in order; each needs the outputs of the previous one):
    tuneA   chi2 q grid (weak L-BFGS, 50 train cases) + GD lr grid strong (100 val cases)
            + strong L-BFGS and strong SR / UR on test (no tuned quantity needed)
    tuneB   (after `cl63_select.py q`) GD lr grid weak + weak L-BFGS + weak SR / UR on test
    gd      (after `cl63_select.py lr`) GD on test, strong + weak
    report  clouds of the estimation models + per-case metrics of every (model, constraint)
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from cl63_select import LR_GRID, MODELS, Q_GRID  # noqa: E402

LOG = "tmp/logs/m10"
SETS = {"strong": ["l1"] + MODELS, "weak": MODELS}


def task(tid, cmd, out):
    lg = f"{LOG}/{tid}.log"
    return {"id": tid, "cmd": f"{cmd} > {lg} 2>&1", "outputs": [out], "logs": [lg]}


def main_run(m, c, meth):
    out = f"tmp/results/m10/main/{m}_{c}_{meth}_test.nc"
    if meth in ("sr", "ur"):
        return task(f"main_{m}_{c}_{meth}", f"python src/cl63_run.py meta --model {m} --constraint {c} --kind {meth}", out)
    return task(f"main_{m}_{c}_{meth}", f"python src/cl63_run.py classical --model {m} --constraint {c} --method {meth}",
                out)


def lr_task(m, c, lr):
    out = f"tmp/results/m10/lrtune/{m}_{c}_lr{lr:g}.nc"
    return task(f"lrtune_{m}_{c}_lr{lr:g}", f"python src/cl63_run.py classical --model {m} --constraint {c} --method gd "
                f"--lr {lr:g} --split val --n 100 --no_diag --out {out}", out)


def stage(name):
    T = []
    if name == "tuneA":
        # slowest first: meta trainings, then L-BFGS, then the grids
        T += [main_run(m, "strong", k) for k in ("sr", "ur") for m in SETS["strong"]]
        T += [main_run(m, "strong", "lbfgs_wolfe") for m in SETS["strong"]]
        for m in MODELS:
            for q in Q_GRID:
                out = f"tmp/results/m10/qtune/{m}_q{q:g}.nc"
                T.append(task(f"qtune_{m}_q{q:g}", f"python src/cl63_run.py classical --model {m} --constraint weak "
                              f"--method lbfgs_wolfe --split train --n 50 --q {q:g} --no_diag --out {out}", out))
        T += [lr_task(m, "strong", lr) for m in SETS["strong"] for lr in LR_GRID]
    elif name == "tuneB":
        T += [main_run(m, "weak", k) for k in ("sr", "ur") for m in MODELS]
        T += [main_run(m, "weak", "lbfgs_wolfe") for m in MODELS]
        T += [lr_task(m, "weak", lr) for m in MODELS for lr in LR_GRID]
    elif name == "qext":                                  # 2026-12-08: q grid extended at the upper edge
        for m in MODELS:
            for q in (10.0, 30.0):
                out = f"tmp/results/m10/qtune/{m}_q{q:g}.nc"
                T.append(task(f"qtune_{m}_q{q:g}", f"python src/cl63_run.py classical --model {m} --constraint weak "
                              f"--method lbfgs_wolfe --split train --n 50 --q {q:g} --no_diag --out {out}", out))
    elif name == "gd_weak":
        T += [main_run(m, "weak", "gd") for m in MODELS]
    elif name == "gd":
        T += [main_run(m, c, "gd") for c in SETS for m in SETS[c]]
    elif name == "report":
        for c in SETS:
            for m in SETS[c]:
                T.append(task(f"case_{m}_{c}", f"python src/cl63_report.py case {m} {c}",
                              f"tmp/results/m10/phys/{m}_{c}_cases.csv"))
    out = ROOT / f"tmp/lists/m10_{name}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(T, indent=1))
    print(name, len(T), "tasks ->", out.relative_to(ROOT))


if __name__ == "__main__":
    stage(sys.argv[1])
