"""
M10 grid v4 (M9 tables on the coupled L63) task lists for the watchdog (tmp/scripts/campaign/m10_campaign.py:
[{"id", "cmd", "outputs", "logs"}]).

    python src/scripts/m10v4_lists.py <stage> [smoke]   -> tmp/lists/m10v4_<stage>.json
Stages (in order):
    qtune   chi2 q grid for the OSSE weak problems (truth F1: e1, e1b; truth F2: e2, e2b), weak L-BFGS, 50 train cases
            -> then `python src/cl63_select.py q F1` / `... q F2`
    pairs   strong-Wolfe L-BFGS teacher pairs (train 1000 + first 200 val) of every problem (shared by SI, Delta-S,
            Delta-H)
    cells   per (problem, learner): train -> test / sel / train(200) records; learner = the 12 rollout cells,
            Delta-S-xkgo, Delta-H-xkgo, LG-S-local, and the L-BFGS teacher (reference, J*)
    report  per-case metrics (src/cl63_v4_report.py cases) of every problem -> then `cl63_v4_report.py tables`
Problems (M9 GROUPS): OSSE truth F1 (F1 strong = perfect model; E1, E1b strong + weak), truth F2 (F2; E2, E2b);
OSE truth L1 (F1, F2, E1, E2, E1b, E2b; strong + weak) = 22.
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from cl63_select import Q_GRID  # noqa: E402

LOG = "tmp/logs/m10v4"
RES = "tmp/results/m10v4"
OSE_MODELS = ["f1", "f2", "e1", "e2", "e1b", "e2b"]
PROBLEMS = ([("F1", "f1", "strong")] + [("F1", m, c) for m in ("e1", "e1b") for c in ("strong", "weak")]
            + [("F2", "f2", "strong")] + [("F2", m, c) for m in ("e2", "e2b") for c in ("strong", "weak")]
            + [("L1", m, c) for m in OSE_MODELS for c in ("strong", "weak")])
INPUTS = ["x", "xk", "xkg", "xkgo"]
ROLL = [f"{s}-{x}" for s in ("SR", "SI", "UR") for x in INPUTS]
LEARNERS = ROLL + ["DS-xkgo", "DH-xkgo", "LG-L", "teacher"]
SLOW_FIRST = ["DH-xkgo", "LG-L", "SI-xkgo", "SI-xkg", "DS-xkgo"]      # campaign order: slowest first
SMOKE = " --smoke"


def task(tid, cmd, outs):
    lg = f"{LOG}/{tid}.log"
    return {"id": tid, "cmd": f"{cmd} > {lg} 2>&1", "outputs": outs, "logs": [lg]}


def stage(name, smoke=False):
    T = []
    sm = SMOKE if smoke else ""
    res = RES + ("_smoke" if smoke else "")
    if name == "qtune":
        for t, models in (("F1", ("e1", "e1b")), ("F2", ("e2", "e2b"))):
            for m in models:
                for q in Q_GRID:
                    out = f"tmp/results/m10/qtune_t{t}/{m}_q{q:g}.nc"
                    T.append(task(f"qtune_t{t}_{m}_q{q:g}",
                                  f"python src/cl63_run.py classical --truth {t} --model {m} --constraint weak "
                                  f"--method lbfgs_wolfe --split train --n 50 --q {q:g} --no_diag --out {out}", [out]))
    elif name == "pairs":
        for t, m, c in PROBLEMS:
            pre = f"tmp/meta/m10v4{'_smoke' if smoke else ''}/pairs/{t}_{m}_{c}"
            T.append(task(f"pairs_{t}_{m}_{c}{'_smoke' if smoke else ''}",
                          f"python src/cl63_v4.py pairs --truth {t} --model {m} --constraint {c}{sm}",
                          [f"{pre}_train.pt", f"{pre}_val.pt"]))
    elif name == "cells":
        for lr in sorted(LEARNERS, key=lambda x: SLOW_FIRST.index(x) if x in SLOW_FIRST else len(SLOW_FIRST)):
            for t, m, c in PROBLEMS:
                outs = [f"{res}/{t}/{m}_{c}_{lr}_{s}.nc" for s in ("test", "sel", "train")]
                T.append(task(f"cell_{t}_{m}_{c}_{lr}{'_smoke' if smoke else ''}",
                              f"python src/cl63_v4.py cell --truth {t} --model {m} --constraint {c} --learner {lr}{sm}",
                              outs))
    elif name == "report":                                 # per-case metrics of every problem (test, sel, train)
        for t, m, c in PROBLEMS:
            outs = [f"{res}/cases/{t}_{m}_{c}_{s}.csv" for s in ("test", "sel", "train")]
            T.append(task(f"report_{t}_{m}_{c}", f"python src/cl63_v4_report.py cases {t} {m} {c}", outs))
    out = ROOT / f"tmp/lists/m10v4_{name}{'_smoke' if smoke else ''}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(T, indent=1))
    print(name, len(T), "tasks ->", out.relative_to(ROOT))


if __name__ == "__main__":
    stage(sys.argv[1], smoke=len(sys.argv) > 2 and sys.argv[2] == "smoke")
