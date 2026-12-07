"""
M9 command lists (branch m9-meta-4dv): the meta tables of src/dameta/meta/m9_grid.py, filled bottom-up
(pilot 2026-11-30):

  scope osse  generated truth: F1-truth data (tmp/data_tF1<OBS>) with F1 (strong only: perfect model, Q = 0), E1, E1b
              (strong + weak); F2-truth data (tmp/data_tF2<OBS>) with F2, E2, E2b. Family only. SR target = generated truth.
  scope ose   real truth L1 (tmp/data<OBS>) with F1, F2, E1, E2, E1b, E2b (strong + weak). SR sees the L1 truth in
              training (flagged "cheating"); every other row uses the truth only in the metrics.
  Every learner trained per (truth, model, scheme) on the 1000 train ICs (best epoch on val), 3 seeds; scored on test
  (200 cases). Input standardisation = train first-guess statistics (ctrl_stats first_guess: truth-free).

Stages (python src/scripts/m9_lists.py <stage> <scope> [n_jobs] [cells]):
  FIRST TABLE (pilot 2026-11-30: reduced size)
    pairs     teacher (strong-Wolfe L-BFGS) pairs, one per problem                           -> before cells
    ref       classical exact-adjoint GD / Adagrad / Adam / L-BFGS on test (M8 lr): reference rows (L-BFGS = teacher, J*;
              GD / Adagrad kept to compare afterwards = EX row of the LG table)
    cells     main table, ACTIVE columns A-D (16 cells) x ONE seed (0) x problem: train (L-BFGS teacher) -> test
  DEFERRED (further steps)
    cells_seeds  seeds 1, 2 for the cells SELECTED after the first table (4th argument), so the rows show a seed spread
    cells_e      column E (L-BFGS memory input), same layout as cells
    transfer     hierarchy: a FROZEN learner of model A applied with model B on the same data; cells SELECTED after
                 the inference results (4th argument: comma list, e.g. SO-C,UO-C; default = all active cells)
    lg           LG 2 x 2 table: learner x seed x problem: train once (L-BFGS) -> frozen GD / Adagrad on test
    lg_transfer  hierarchy of the LG learners (same pairs as transfer)
  transfer pairs:
              osse: within family (approximation is not OOD for the learner; same generated obs): every ordered
                    pair of {F, E, Eb}; strong; weak only between emulators (F is strong only)
              ose:  across families (physics change = other obs in the OSSE, so only in the OSE): F2<->F1, E2<->E1,
                    E2b<->E1b, strong + weak
Lines run from the project root with src/scripts/sb_parallel.sh; logs tmp/logs/m9/, records tmp/results/m9/<truth>/,
learners tmp/meta/m9/<truth>/. Record name: <model>_<scheme>_<pattern>_<cell>_s<seed>[_<method>][_from<A>]_test.nc
"""

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from dameta.meta.m9_grid import (ACTIVE_CELLS, DEFERRED_CELLS, LG_LEARNERS, LG_STEPS, cell_overrides,  # noqa: E402
                                 lg_overrides, step_lr)

LISTS = ROOT / "src/scripts/lists"
SEEDS = (0, 1, 2)                                   # all seeds (LG, transfer; the report pools what exists)
CELL_SEEDS = (0,)                                   # first table: ONE training run per cell (pilot 2026-11-30);
                                                    # seeds 1, 2 added later for selected cells (stage cells_seeds)
REF_METHODS = ("gd", "adagrad", "adam", "lbfgs_wolfe")   # reference rows (pilot 2026-11-30: 4 runs per problem)
SPLIT = "test"                                      # pilot 2026-11-30: test only
PAT = "full"
# observation configuration (pilot 2026-12-01: DEFAULT = 5 obs, every 40 steps, t = 0, 40, .., 160; M8 obs-gap data
# src/make_obs_gap.py --k 2: same truth / noise draws on the kept times / x_b / static B x 4 / lr, Q chi2-re-tuned for
# 40-step intervals). OBS = data-folder suffix and output tag; M9_OBS="" -> the earlier 9-obs configuration.
OBS = os.environ.get("M9_OBS", "_o40")
# shared first guess per truth: the truth model's forecast (M8-R, first table) or, with the "_fg" data (grid v2, pilot
# 2026-12-02, src/m9_fg_data.py), an IMPERFECT model's forecast: L1 <- F1, F1 <- E1, F2 <- E2
_FG = {"L1": "f1", "F1": "e1", "F2": "e2"} if OBS.endswith("_fg") else {"L1": "l1", "F1": "f1", "F2": "f2"}
TRUTH = {t: (f"tmp/data{'' if t == 'L1' else '_t' + t}{OBS}", _FG[t]) for t in ("L1", "F1", "F2")}


def grp(truth: str) -> str:
    """Output group of a truth (records, learners, teacher pairs, logs): e.g. L1_o40."""
    return f"{truth}{OBS}"
FAMILY = {"F1": ("f1", "e1", "e1b"), "F2": ("f2", "e2", "e2b")}


def schemes(truth, model):
    """Perfect model in the OSSE (model = the truth model): strong only (Q = 0)."""
    return ("strong",) if truth != "L1" and model == truth.lower() else ("strong", "weak")   # truth model (not the first-guess model, grid v2)


SCOPES = {
    "osse": [(t, m, c, PAT) for t in ("F1", "F2") for m in FAMILY[t] for c in schemes(t, m)],
    "ose": [("L1", m, c, PAT) for m in ("f1", "f2", "e1", "e2", "e1b", "e2b") for c in ("strong", "weak")],
}
# transfer pairs (truth, source A, target B, scheme)
TRANSFER = {
    "osse": [(t, a, b, c) for t in ("F1", "F2") for a in FAMILY[t] for b in FAMILY[t] if a != b
             for c in ("strong", "weak") if c in schemes(t, a) and c in schemes(t, b)],
    "ose": [("L1", a, b, c) for x, y in (("f1", "f2"), ("e1", "e2"), ("e1b", "e2b")) for a, b in ((x, y), (y, x))
            for c in ("strong", "weak")],
}


def common(truth, model, con, pat=PAT) -> str:
    ddir, bg = TRUTH[truth]
    q = ""
    if con == "weak":                               # chi2-tuned Q = q I per (truth, model) (M8-R, src/select_q.py)
        qj = json.loads((ROOT / ddir / "q_chi2_seed42.json").read_text())
        q = f" cost.sigma_q={qj[model]['q'] ** 0.5:.10g}"
    return (f"model={model} constraint={con} pattern={pat} data_dir=${{PWD}}/{ddir} background={bg} "
            f"background_cov=static cost.q=null{q}")


def pairs_prefix(truth, model, con, pat=PAT) -> str:
    return f"tmp/meta/m9/pairs/{grp(truth)}_{model}_{con}_{pat}"


def selected_lr() -> dict:
    return json.loads((ROOT / "tmp/results/m8/selected_lr.json").read_text())   # M8 per-model lr (copied from m8)


def run(base, tag, name_root, extra="", split=SPLIT) -> str:
    name = f"{name_root}{tag}_{split}"
    return (f"{base} tag={tag} split={split}{extra} hydra.run.dir=tmp/hydra/m9/{name} "
            f"> tmp/logs/m9/{name}.log 2>&1")


N_TRAIN_EVAL = int(os.environ.get("M9_NTRAIN", 200))   # training-performance evaluation: first N TRAIN cases


def train_eval_lines(scope, cells=ACTIVE_CELLS):
    """Training performance (pilot 2026-12-01): the FROZEN learners and the L-BFGS teacher on the first N_TRAIN_EVAL
    train cases -> <exp>_train.nc (records next to the test ones; src/report_m9_train.py)."""
    out = []
    for p in SCOPES[scope]:
        truth, model, con, pat = p
        name = f"ref_{'_'.join(p)}{OBS}_lbfgs_wolfe_train"
        out.append(f"python src/run_4dvar_v2.py {common(*p)} method=lbfgs_wolfe lr=1 split=train "
                   f"n_cases={N_TRAIN_EVAL} out_dir=tmp/results/m9/{grp(truth)}/ref/{model} "
                   f"hydra.run.dir=tmp/hydra/m9/{name} > tmp/logs/m9/{name}.log 2>&1")
    for cell in sorted(cells, key=lambda c: c not in ("UO-C", "UO-D")):     # slow cells first
        for p in SCOPES[scope]:
            truth, model, con, pat = p
            for s in CELL_SEEDS:
                base = (f"python src/run_meta_b.py --config-name m9 {common(*p)} "
                        f"{cell_overrides(cell, model, s, pairs_prefix(*p))} result_group={grp(truth)} "
                        f"n_cases={N_TRAIN_EVAL}")
                out.append(run(base, f"_{cell}_s{s}", f"{grp(truth)}_{model}_{con}_{pat}",
                               f" checkpoint={ckpt(truth, model, con, f'_{cell}_s{s}')}", split="train"))
    return out


def qtune_lines(scope):
    """chi2 tuning of Q = q I per (truth, model) with the shared first guess of the data (src/select_q.py reads
    tmp/results/m8r/qtune<OBS>/<truth>/q<q>/<model>/bice_weak_full_lbfgs_wolfe_lr1_train.nc): weak L-BFGS,
    50 TRAIN cases, q grid of M8-R (+ edge extension for L1)."""
    from m8_lists import Q_EXTRA, Q_GRID
    out = []
    for truth, model, con, pat in SCOPES[scope]:
        if con != "weak":
            continue
        ddir, bg = TRUTH[truth]
        for q in sorted(Q_GRID + Q_EXTRA.get(truth, [])):
            name = f"qtune_{truth}_{model}_q{q:g}{OBS}"
            out.append(f"python src/run_4dvar_v2.py model={model} constraint=weak pattern={pat} method=lbfgs_wolfe "
                       f"lr=1 split=train n_cases=50 data_dir=${{PWD}}/{ddir} background={bg} background_cov=static "
                       f"cost.q=null cost.sigma_q={q ** 0.5:.10g} "
                       f"out_dir=tmp/results/m8r/qtune{OBS}/{truth}/q{q:g}/{model} hydra.run.dir=tmp/hydra/m9/{name} "
                       f"> tmp/logs/m9/{name}.log 2>&1")
    return out


def pairs_lines(scope):
    return [f"python src/m9_pairs.py --config-name m9 {common(*p)} +pairs_cache={pairs_prefix(*p)} "
            f"hydra.run.dir=tmp/hydra/m9/pairs_{'_'.join(p)}{OBS} > tmp/logs/m9/pairs_{'_'.join(p)}{OBS}.log 2>&1"
            for p in SCOPES[scope]]


def ref_lines(scope):
    """Reference rows: 4 classical optimizers per problem (exact adjoint, M8 lr; L-BFGS = the teacher, J*)."""
    out, sel = [], selected_lr()
    for p in SCOPES[scope]:
        truth, model, con, pat = p
        for method in REF_METHODS:
            name = f"ref_{'_'.join(p)}{OBS}_{method}_{SPLIT}"
            out.append(f"python src/run_4dvar_v2.py {common(*p)} method={method} "
                       f"lr={step_lr(sel, model, con, pat, method):g} split={SPLIT} "
                       f"out_dir=tmp/results/m9/{grp(truth)}/ref/{model} hydra.run.dir=tmp/hydra/m9/{name} "
                       f"> tmp/logs/m9/{name}.log 2>&1")
    return out


def ckpt(truth, model, con, tag, pat=PAT) -> str:
    return f"${{PWD}}/tmp/meta/m9/{grp(truth)}/{model}_{con}_{pat}{tag}.pt"


def cell_lines(scope, cells=ACTIVE_CELLS, seeds=CELL_SEEDS):
    # cell-major order (2026-12-01): the round-robin split into jobs then spreads the slow cells (UO-C / UO-D,
    # ~6 h each in the OSSE) over all jobs instead of stacking them in one job
    out = []
    for cell in sorted(cells, key=lambda c: c not in ("UO-C", "UO-D")):      # slow cells first: first wave
        for p in SCOPES[scope]:
            truth, model, con, pat = p
            for s in seeds:
                base = (f"python src/run_meta_b.py --config-name m9 {common(*p)} "
                        f"{cell_overrides(cell, model, s, pairs_prefix(*p))} result_group={grp(truth)}")
                out.append(run(base, f"_{cell}_s{s}", f"{grp(truth)}_{model}_{con}_{pat}"))
    return out


def lg_lines(scope):
    """Each gradient learner trained ONCE per seed (L-BFGS teacher; record = L-BFGS column), then FROZEN with GD and
    Adagrad (lr of the model, M8)."""
    out, sel = [], selected_lr()
    for p in SCOPES[scope]:
        truth, model, con, pat = p
        for lrn in LG_LEARNERS:
            for s in SEEDS:
                base = (f"python src/run_meta_b.py --config-name m9 {common(*p)} {lg_overrides(lrn, model, s)} "
                        f"result_group={grp(truth)}")
                ck = ckpt(truth, model, con, f"_{lrn}_s{s}_lbfgs_wolfe")
                cmds = []
                for method in ("lbfgs_wolfe",) + tuple(m for m in LG_STEPS if m != "lbfgs_wolfe"):   # train first
                    lr = step_lr(sel, model, con, pat, method)
                    extra = "" if method == "lbfgs_wolfe" else f" checkpoint={ck}"
                    cmds.append(run(f"{base} method={method} lr={lr:g}", f"_{lrn}_s{s}_{method}",
                                    f"{grp(truth)}_{model}_{con}_{pat}", extra))
                out.append(" && ".join(cmds))
    return out


def transfer_lines(scope, cells=ACTIVE_CELLS):
    """Frozen learner of source model A (same truth, scheme) applied with target model B: main-table cells."""
    out = []
    for truth, a, b, con in TRANSFER[scope]:
        p = (truth, b, con, PAT)
        for cell in cells:
            cmds = []
            for s in SEEDS:
                base = (f"python src/run_meta_b.py --config-name m9 {common(*p)} "
                        f"{cell_overrides(cell, b, s, pairs_prefix(*p))} result_group={grp(truth)}")
                cmds.append(run(base, f"_{cell}_s{s}_from{a}", f"{grp(truth)}_{b}_{con}_{PAT}",
                                f" checkpoint={ckpt(truth, a, con, f'_{cell}_s{s}')}"))
            out.append(" ; ".join(cmds))                # seeds independent: one failure does not skip the others
    return out


def lg_transfer_lines(scope):
    """DEFERRED LG table: frozen LG learner of model A applied with model B, every step rule (B's lr)."""
    out, sel = [], selected_lr()
    for truth, a, b, con in TRANSFER[scope]:
        p = (truth, b, con, PAT)
        for lrn in LG_LEARNERS:
            cmds = []
            for s in SEEDS:
                for method in LG_STEPS:
                    base = (f"python src/run_meta_b.py --config-name m9 {common(*p)} {lg_overrides(lrn, b, s)} "
                            f"result_group={grp(truth)} method={method} lr={step_lr(sel, b, con, PAT, method):g}")
                    cmds.append(run(base, f"_{lrn}_s{s}_{method}_from{a}", f"{grp(truth)}_{b}_{con}_{PAT}",
                                    f" checkpoint={ckpt(truth, a, con, f'_{lrn}_s{s}_lbfgs_wolfe')}"))
            out.append(" ; ".join(cmds))
    return out


def campaign_tasks(scope, cells=ACTIVE_CELLS, seed=0):
    """Watchdog tasks (tmp/scripts/campaign/m9_campaign.py, 2026-12-04): one task per (cell, problem) = train + test inference
    && frozen evaluation on the first N_TRAIN_EVAL train cases, with the records and logs it must produce."""
    out = []
    for cell in sorted(cells, key=lambda c: not c.startswith("UO")):          # slow UO cells first
        for p in SCOPES[scope]:
            truth, model, con, pat = p
            tag, root = f"_{cell}_s{seed}", f"{grp(truth)}_{model}_{con}_{pat}"
            base = (f"python src/run_meta_b.py --config-name m9 {common(*p)} "
                    f"{cell_overrides(cell, model, seed, pairs_prefix(*p))} result_group={grp(truth)}")
            test = run(base, tag, root)
            train = run(f"{base} n_cases={N_TRAIN_EVAL}", tag, root, f" checkpoint={ckpt(truth, model, con, tag)}",
                        split="train")
            rec = f"tmp/results/m9/{grp(truth)}/{model}_{con}_{pat}{tag}"
            out.append({"id": f"{root}{tag}", "cmd": f"{test} && {train}",
                        "outputs": [f"{rec}_test.nc", f"{rec}_train.nc"],
                        "logs": [f"tmp/logs/m9/{root}{tag}_test.log", f"tmp/logs/m9/{root}{tag}_train.log"]})
    return out


# ---- GRID v4 (pilot 2026-12-07, memory/branches/m9-meta-4dv/blueprint_v4.md) ----------------------------------------
V4_NTRAIN = 200            # train-case evaluation (pilot: "do train case evaluation"; >= 50 cases), first 200 train cases
V4_SEL = "sel"             # NEW model-selection split (src/m9_sel_data.py), Table-2 choice only


def v4_tasks(scope, seed=0, smoke=""):
    """Watchdog tasks of grid v4, one per (learner, problem):
      new rollout cells (V4_NEW_CELLS) and LG-S-local (SLG-L, strong-Wolfe L-BFGS): train -> test && sel && train
      reused candidates (V4_REUSE: SR/UR -xk/-xkg/-xkgo, Delta-S-xkgo = SO-D, Delta-H-xkgo = UO-D): frozen checkpoint
        -> sel && train
      L-BFGS teacher (reference, J*): sel && train
    smoke: extra overrides (tiny budgets) appended to every training command."""
    from dameta.meta.m9_grid import V4_NEW_CELLS, V4_REUSE
    out = []
    for p in SCOPES[scope]:
        truth, model, con, pat = p
        root, rdir = f"{grp(truth)}_{model}_{con}_{pat}", f"tmp/results/m9/{grp(truth)}"
        # teacher
        cmds, outs, logs = [], [], []
        for split, n in ((V4_SEL, ""), ("train", f" n_cases={V4_NTRAIN}")):
            name = f"ref_{'_'.join(p)}{OBS}_lbfgs_wolfe_{split}"
            cmds.append(f"python src/run_4dvar_v2.py {common(*p)} method=lbfgs_wolfe lr=1 split={split}{n} "
                        f"out_dir={rdir}/ref/{model} hydra.run.dir=tmp/hydra/m9/{name} > tmp/logs/m9/{name}.log 2>&1")
            outs.append(f"{rdir}/ref/{model}/bice_{con}_{pat}_lbfgs_wolfe_lr1_{split}.nc")
            logs.append(f"tmp/logs/m9/{name}.log")
        out.append({"id": f"{root}_ref_v4", "cmd": " && ".join(cmds), "outputs": outs, "logs": logs})
        # learners
        learners = [(c, f"{cell_overrides(c, model, seed, pairs_prefix(*p))}", f"_{c}_s{seed}", True)
                    for c in V4_NEW_CELLS]
        learners.append(("SLG-L", f"{lg_overrides('SLG-L', model, seed)} method=lbfgs_wolfe lr=1",
                         f"_SLG-L_s{seed}_lbfgs_wolfe", True))
        learners += [(c, cell_overrides(c, model, seed, pairs_prefix(*p)), f"_{c}_s{seed}", False) for c in V4_REUSE]
        for cell, ov, tag, train in learners:
            base = f"python src/run_meta_b.py --config-name m9 {common(*p)} {ov} result_group={grp(truth)}"
            ck = f" checkpoint={ckpt(truth, model, con, tag)}"
            rec = f"{rdir}/{model}_{con}_{pat}{tag}"
            cmds = [run(base + smoke, tag, root)] if train else []
            splits = (["test"] if train else []) + [V4_SEL, "train"]
            cmds += [run(f"{base}{' n_cases=' + str(V4_NTRAIN) if s == 'train' else ''}", tag, root, ck, split=s)
                     for s in (V4_SEL, "train")]
            out.append({"id": f"{root}{tag}_v4", "cmd": " && ".join(cmds),
                        "outputs": [f"{rec}_{s}.nc" for s in splits],
                        "logs": [f"tmp/logs/m9/{root}{tag}_{s}.log" for s in splits]})
    return out


def v4_rank(t, seed=0):
    """Campaign order (pilot 2026-12-07): slowest learners first; stable sort keeps the problem order within a rank."""
    from dameta.meta.m9_grid import V4_SLOW_FIRST
    for i, c in enumerate(V4_SLOW_FIRST):
        if f"_{c}_s{seed}" in t["id"]:
            return i
    return len(V4_SLOW_FIRST)


V4_SMOKE = (" unroll.epochs=1 learned_grad.epochs=1 learned_grad.samples_per_case=4 train.n_train=40 n_cases=20"
            " delta.n_epochs=1 delta.episode_iters=3 delta.select_n_val=20")


def write(lines, name, n_jobs):
    LISTS.mkdir(parents=True, exist_ok=True)
    n_jobs = max(1, min(n_jobs, len(lines)))
    for j in range(n_jobs):
        (LISTS / f"{name}_{j}.txt").write_text("\n".join(lines[j::n_jobs]) + "\n")
    print(f"{len(lines)} lines -> {n_jobs} x {LISTS.relative_to(ROOT)}/{name}_<j>.txt")


if __name__ == "__main__":
    stage, scope = sys.argv[1], sys.argv[2]
    n_jobs = int(sys.argv[3]) if len(sys.argv) > 3 else 12
    sel = sys.argv[4].split(",") if len(sys.argv) > 4 else None    # cells selected after inference (seeds, transfer)
    if stage in ("v4tasks", "v4smoke"):                             # grid v4 (pilot 2026-12-07)
        if stage == "v4tasks":
            tasks = sorted([t for sc in scope.split(",") for t in v4_tasks(sc)], key=v4_rank)   # slowest first
            f = LISTS / f"m9_v4_tasks_{scope.replace(',', '_')}{OBS}.json"
            LISTS.mkdir(parents=True, exist_ok=True)
            f.write_text(json.dumps(tasks, indent=1))
            print(f"{len(tasks)} tasks -> {f.relative_to(ROOT)}")
        else:   # smoke: E1 | F1-truth strong + weak, tiny budgets, group smoke_v4 (records / learners kept apart)
            tasks = [t for t in v4_tasks("osse", smoke=V4_SMOKE) if "_e1_" in t["id"] and t["id"].startswith("F1")]
            g = grp("F1")
            lines = []
            for t in tasks:   # records / logs / hydra dirs apart; checkpoints redirected only for learners trained here
                c = (t["cmd"].replace(f"result_group={g}", "result_group=smoke_v4")
                     .replace(f"tmp/results/m9/{g}/", "tmp/results/m9/smoke_v4/")
                     .replace("tmp/logs/m9/", "tmp/logs/m9/smoke_v4/").replace("tmp/hydra/m9/", "tmp/hydra/m9/smoke_v4/"))
                if any(o.endswith("_test.nc") for o in t["outputs"]):
                    c = c.replace(f"tmp/meta/m9/{g}/", "tmp/meta/m9/smoke_v4/")
                lines.append(c)
            write(lines, "m9_v4smoke", n_jobs)
        sys.exit(0)
    if stage == "tasks":                                            # watchdog task file (scope may be osse,ose)
        tasks = [t for sc in scope.split(",") for t in campaign_tasks(sc, sel or ACTIVE_CELLS)]
        f = LISTS / f"m9_tasks_{scope.replace(',', '_')}{OBS}.json"
        LISTS.mkdir(parents=True, exist_ok=True)
        f.write_text(json.dumps(tasks, indent=1))
        print(f"{len(tasks)} tasks -> {f.relative_to(ROOT)}")
        sys.exit(0)
    make = {"qtune": qtune_lines, "pairs": pairs_lines, "ref": ref_lines,
            "cells": lambda sc: cell_lines(sc, sel or ACTIVE_CELLS),         # 4th argument: selected cells (UO-Ca)
            "cells_seeds": lambda sc: cell_lines(sc, sel or ACTIVE_CELLS, tuple(s for s in SEEDS if s not in CELL_SEEDS)),
            "cells_e": lambda sc: cell_lines(sc, sel or DEFERRED_CELLS),      # pilot 2026-12-01: SO-E only first
            "train_eval": lambda sc: train_eval_lines(sc, sel or ACTIVE_CELLS),
            "transfer": lambda sc: transfer_lines(sc, sel or ACTIVE_CELLS),
            "lg": lg_lines, "lg_transfer": lg_transfer_lines}[stage]
    write(make(scope), f"m9_{stage}_{scope}", n_jobs)
