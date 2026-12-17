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
    badness DA badness of every (truth, estimation model) pair (src/cl63_badness.py run) -> then `cl63_badness.py table`
Problems (M9 GROUPS): OSSE truth F1 (F1 strong = perfect model; E1, E1b strong + weak), truth F2 (F2; E2, E2b);
OSE truth L1 (F1, F2, E1, E2, E1b, E2b; strong + weak) = 22.
Grid v6 (M10_GRID=v6, pilot 2026-12-15): same 22 problems, window 320, weak Q = oracle Q_true (no qtune stage);
data = `cl63_gen_data.py v6`; cells = the full v5 learner set (rollouts SR / ST / SI / UR x 4 inputs, DH-xkgo, DH-xkgm,
LG-L, teacher) in one stage; GD / Adam step size on 50 val cases (the v6 val set); 20 cases per cell (cl63_v4.Budget).
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from cl63_select import Q_GRID  # noqa: E402
from dameta.coupled.da import GRID, TRUTH_DIRS  # noqa: E402   env M10_GRID (v4 default | v5: obs x, X; per-model fg / B; UR J/J0)

TAG = f"m10{GRID}"
LOG = f"tmp/logs/{TAG}"
RES = f"tmp/results/{TAG}"
ENV = "" if GRID == "v4" else f"M10_GRID={GRID} "        # every v5 command carries the grid
QTUNE = ({"F1": ("e1", "e1b"), "F2": ("e2", "e2b")} if GRID == "v4"
         else {"L1": ("f1", "f2", "e1", "e2", "e1b", "e2b"), "F1": ("e1", "e1b"), "F2": ("e2", "e2b")})
OSE_MODELS = ["f1", "f2", "e1", "e2", "e1b", "e2b"]
PROBLEMS = ([("F1", "f1", "strong")] + [("F1", m, c) for m in ("e1", "e1b") for c in ("strong", "weak")]
            + [("F2", "f2", "strong")] + [("F2", m, c) for m in ("e2", "e2b") for c in ("strong", "weak")]
            + [("L1", m, c) for m in OSE_MODELS for c in ("strong", "weak")])
INPUTS = ["x", "xk", "xkg", "xkgo"]
ROLL = [f"{s}-{x}" for s in ("SR", "SI", "UR") for x in INPUTS]
ST = [f"ST-{x}" for x in INPUTS]
MEMORY = ["DH-xkgm"]                      # Delta-H with own L-BFGS memory (M9 UO-E law; pilot 2026-12-11): stage mem                                    # SR modified (pilot 2026-12-11): stages st / smoke_st
LEARNERS = ROLL + ["DH-xkgo", "LG-L", "teacher"]    # Delta-S removed from the grid (pilot 2026-12-11)
ALL_LEARNERS = LEARNERS + ST + MEMORY                 # grid v6: one cells stage with every learner
N_LRTUNE = 50 if GRID == "v6" else 100               # GD / Adam step-size cases (val)
N_TEST = " --n 20" if GRID == "v6" else ""            # GD / Adam test cases (v6: 20 per cell)
OPT_GRID = {"gd": [1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 0.1],                   # classical references (2026-12-11)
            "adam": [1e-3, 3e-3, 1e-2, 3e-2, 0.1, 0.3, 1.0]}          # Adam replaces Adagrad (pilot 2026-12-12)
SLOW_FIRST = ["DH-xkgm", "DH-xkgo", "LG-L", "SI-xkgo", "SI-xkg"]      # campaign order: slowest first
SMOKE = " --smoke"


def task(tid, cmd, outs):
    lg = f"{LOG}/{tid}.log"
    return {"id": tid, "cmd": f"{ENV}{cmd} > {lg} 2>&1", "outputs": outs, "logs": [lg]}


SMOKE_PROBLEMS = [("L1", "e1b", "weak"), ("F1", "e1", "strong")]   # OSE weak emulator + OSSE strong (tiny budgets)


def stage(name, smoke=False):
    T = []
    probs = PROBLEMS
    learners = ALL_LEARNERS if GRID == "v6" else LEARNERS
    meths = list(OPT_GRID)
    if name in ("lrtune_adam", "classic_adam"):            # Adam only (GD records kept)
        name, meths = name[:-5], ["adam"]
    if name in ("st", "smoke_st"):                         # ST cells only (SR with the truth-trajectory loss)
        learners, name = ST, ("smoke_cells" if name == "smoke_st" else "cells")
    elif name in ("mem", "smoke_mem"):                     # DH-xkgm cells only (Delta-H with own L-BFGS memory)
        learners, name = MEMORY, ("smoke_cells" if name == "smoke_mem" else "cells")
    if name in ("smoke_pairs", "smoke_cells"):            # smoke: 2 problems, all 16 learners, --smoke budgets
        name, smoke, probs = name[6:], True, SMOKE_PROBLEMS
    sm = SMOKE if smoke else ""
    res = RES + ("_smoke" if smoke else "")
    if name == "data":                                     # grid v5 / v6 data (src/cl63_gen_data.py v5 | v6)
        from dameta.coupled.da import GRID_DIRS
        for t in ("L1", "F1", "F2"):
            d = GRID_DIRS[GRID][t].relative_to(ROOT)
            outs = [f"{d}/cl63_{s}_seed42.nc" for s in ("train", "val", "test", "sel")]
            T.append(task(f"data_{GRID}_{t}", f"python src/cl63_gen_data.py {GRID} {t}",
                          outs + ([f"{d}/q_true_seed42.json"] if GRID == "v6" else [])))
    elif name == "qtune":
        for t, models in QTUNE.items():
            for m in models:
                for q in Q_GRID:
                    out = (f"tmp/results/m10/qtune_t{t}/{m}_q{q:g}.nc" if GRID == "v4"
                           else f"{RES}/qtune_t{t}/{m}_q{q:g}.nc")
                    T.append(task(f"qtune_t{t}_{m}_q{q:g}",
                                  f"python src/cl63_run.py classical --truth {t} --model {m} --constraint weak "
                                  f"--method lbfgs_wolfe --split train --n 50 --q {q:g} --no_diag --out {out}", [out]))
    elif name == "pairs":
        for t, m, c in probs:
            pre = f"tmp/meta/{TAG}{'_smoke' if smoke else ''}/pairs/{t}_{m}_{c}"
            T.append(task(f"pairs_{t}_{m}_{c}{'_smoke' if smoke else ''}",
                          f"python src/cl63_v4.py pairs --truth {t} --model {m} --constraint {c}{sm}",
                          [f"{pre}_train.pt", f"{pre}_val.pt"]))
    elif name == "cells":
        for lr in sorted(learners, key=lambda x: SLOW_FIRST.index(x) if x in SLOW_FIRST else len(SLOW_FIRST)):
            for t, m, c in probs:
                outs = [f"{res}/{t}/{m}_{c}_{lr}_{s}.nc" for s in ("test", "sel", "train")]
                T.append(task(f"cell_{t}_{m}_{c}_{lr}{'_smoke' if smoke else ''}",
                              f"python src/cl63_v4.py cell --truth {t} --model {m} --constraint {c} --learner {lr}{sm}",
                              outs))
    elif name == "lrtune":                                 # GD / Adam step size: 100 val cases, 1000 iterations
        for t, m, c in probs:
            for meth in meths:
                grid = OPT_GRID[meth]
                for lr in grid:
                    out = f"{res}/lrtune/{t}_{m}_{c}_{meth}_lr{lr:g}.nc"
                    T.append(task(f"lrtune_{t}_{m}_{c}_{meth}_lr{lr:g}",
                                  f"python src/cl63_run.py classical --truth {t} --model {m} --constraint {c} "
                                  f"--method {meth} --lr {lr:g} --split val --n {N_LRTUNE} --no_diag --out {out}", [out]))
    elif name == "classic":                                # GD / Adam on test with the picked step (cl63_select lr5)
        for t, m, c in probs:
            picks = json.loads((TRUTH_DIRS[t] / "opt_lr_seed42.json").read_text())
            for meth in meths:
                lr = picks[meth][f"{m}/{c}"]
                out = f"{res}/{t}/{m}_{c}_{meth}_test.nc"
                T.append(task(f"classic_{t}_{m}_{c}_{meth}",
                              f"python src/cl63_run.py classical --truth {t} --model {m} --constraint {c} "
                              f"--method {meth} --lr {lr:g} --split test{N_TEST} --no_diag --out {out}", [out]))
    elif name == "iters":                                  # x0 iterates of every learner on test (IC error vs J figure)
        for t, m, c in probs:
            T.append(task(f"iters_{t}_{m}_{c}", f"python src/cl63_v4.py iters --truth {t} --model {m} --constraint {c}",
                          [f"{res}/iters/{t}/{m}_{c}_teacher_test.nc"]))
    elif name == "iters_mem":                              # top-up: iterate records of the MEMORY learners only
        for t, m, c in probs:
            T.append(task(f"itersmem_{t}_{m}_{c}", f"python src/cl63_v4.py iters --truth {t} --model {m} --constraint {c}",
                          [f"{res}/iters/{t}/{m}_{c}_{lr}_test.nc" for lr in MEMORY]))
    elif name == "report":                                 # per-case metrics of every problem (test, sel, train)
        for t, m, c in probs:
            outs = [f"{res}/cases/{t}_{m}_{c}_{s}.csv" for s in ("test", "sel", "train")]
            T.append(task(f"report_{t}_{m}_{c}", f"python src/cl63_v4_report.py cases {t} {m} {c}", outs))
    elif name == "badness":                                # DA badness per (truth, estimation model), test split
        from cl63_badness import PAIRS
        for _, t, m in PAIRS:
            T.append(task(f"badness_{t}_{m}", f"python src/cl63_badness.py run {t} {m}", [f"{res}/badness/{t}_{m}.csv"]))
    out = ROOT / f"tmp/lists/{TAG}_{name}{'_adam' if meths == ['adam'] else ''}{'_st' if learners is ST else '_mem' if learners is MEMORY else ''}{'_smoke' if smoke else ''}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(T, indent=1))
    print(name, len(T), "tasks ->", out.relative_to(ROOT))


if __name__ == "__main__":
    stage(sys.argv[1], smoke=len(sys.argv) > 2 and sys.argv[2] == "smoke")
