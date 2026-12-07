"""
M9 grid v4 tables (pilot 2026-12-07, memory/branches/m9-meta-4dv/blueprint_v4.md): per SETTING (13 = the 7 framework
groups of report_m9_phys.GROUPS x strong / weak; the OSSE perfect model is strong only), cases pooled over the
problems of the setting.

TABLE 1 — rollout learner (K = 20 unrolled, shared 2 x 64 MLP): rows = input (-x / -xk / -xkg / -xkgo), column groups
= training strategy (SR reconstruction | SI teacher imitation | UR minimise J), 4 metrics per group.
TABLE 2 — architecture: one row per architecture (rollout = best of the 12 Table-1 cells; Delta-S-xkgo; Delta-H-xkgo;
LG-S-local) + the L-BFGS teacher.

Metrics (per case, then pooled over the cases of the setting):
    IC       |x0_a - x0_true|_2, mean ± std
    fcst     forecast RMSE: estimation-model forecast from the analysis over the 5 TU after the window end, RMS over
             (x, y, z) and averaged over leads 1..500 (record rmse_fc), mean ± std; blow-ups (fcst >= 1e3 or non-finite
             with a finite J) are left out and counted (b = n)
    D_est    distance of x0_a to the estimation-model attractor (1e6-point cloud, report_m9_phys), MEDIAN (heavy tail)
    cost     Table 1: model runs until J <= 1.01 J*_T (J*_T = final J of the L-BFGS teacher on the same case),
             median over the cases that reach it [fraction reached]; g = gradients, f = forward runs
             Table 2: model runs per case to the method's own stopping point, forward + adjoint (mean)
Diverged cases (non-finite final J) are left out of every metric and counted (d = n).

Table-2 selection of the rollout row (pilot: forecast RMSE and computational cost), on the SELECTION split "sel"
(src/m9_sel_data.py; never test, never the val split that picked the best epoch), per setting: among the 12 rollout
cells whose mean model runs per case <= the teacher's, the lowest median forecast RMSE; if none is that cheap, the
lowest median forecast RMSE overall (flagged †). The selection scores are listed in an appendix.

Usage (project root, sbatch; M9_OBS=_o40_fg):  python src/report_m9_v4.py [test|train]
    -> tmp/results/m9/m9_v4_tables_<split><OBS>.md      (train = the first 200 train cases of every problem)
"""

import sys
from pathlib import Path

import numpy as np
import xarray as xr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "src/scripts"))
from dameta.meta.m9_grid import CELLS, V4_ARCH, V4_INPUTS, V4_LABEL, V4_STRATEGIES, V4_T1  # noqa: E402
from m9_lists import OBS, PAT, grp  # noqa: E402
from report_m9 import ms, to_target  # noqa: E402
from report_m9_phys import FRAMEWORKS, GROUPS, est_attractor, select  # noqa: E402
from report_m9_summary import compute, teacher  # noqa: E402

RES = ROOT / "tmp/results/m9"
BLOWUP = 1e3
SEL = "sel"
TEACHER = "L-BFGS teacher"
STATES = ("tmp/logs/m9/campaign_v4/state.json", "tmp/logs/m9/campaign_v4_si/state.json")


def unfinished() -> set:
    """Task ids (without the _v4 suffix) not yet done in the campaign watchdog states: shown as 'running'."""
    import json
    out = {}
    for s in STATES:                                   # later state files override earlier ones (SI re-run)
        p = ROOT / s
        if p.exists():
            for tid, t in json.loads(p.read_text())["tasks"].items():
                out[tid.removesuffix("_v4")] = t["status"] != "done"
    return {k for k, v in out.items() if v}


RUNNING = unfinished()


# ---- records and per-case metrics ----------------------------------------------------------------------------------
def rec_path(truth, model, con, cell, split) -> Path:
    tag = f"_{cell}_s0" + ("_lbfgs_wolfe" if cell == "SLG-L" else "")
    return RES / grp(truth) / f"{model}_{con}_{PAT}{tag}_{split}.nc"


def variant(cell) -> str:
    return "lbfgs_wolfe" if cell == TEACHER else ("learned_grad" if cell == "SLG-L" else CELLS[cell][0])


def case_metrics(ds, j_star, cell, truth, model) -> dict:
    n = ds.sizes["ic"]
    ok = np.isfinite(ds.J_iter.values[:, -1])
    fc = ds.rmse_fc.sel(lead=slice(1, None)).mean("lead").values
    blown = ok & ~(fc < BLOWUP)                         # finite J but forecast non-finite or exploding
    cost, unit = to_target(ds, j_star[:n], variant(cell))
    return {"ic": np.where(ok, ds.sol_deg.values, np.nan),
            "fc": np.where(ok & ~blown, fc, np.nan),
            "dest": np.where(ok, est_attractor(truth, model, ds).dist(ds.x0_a.values), np.nan),
            "cost": np.where(ok, cost, np.nan), "unit": unit,
            "runs": compute(ds)[0],                     # fwd + bwd per case (diverged cases included)
            "div": int((~ok).sum()), "blown": int(blown.sum()), "n": n}


def pool(problems, cells, split) -> dict:
    """{cell: pooled metrics} over the problems of a setting; the teacher under TEACHER."""
    acc = {}
    for truth, model, con, _ in problems:
        T = teacher(truth, model, con, split)
        if T is None:
            continue
        jt = T.J_iter.values[:, -1]
        root = f"{grp(truth)}_{model}_{con}_{PAT}"
        for c in cells:                                # unfinished task of any problem -> the whole cell 'running'
            if f"{root}_{c}_s0" + ("_lbfgs_wolfe" if c == "SLG-L" else "") in RUNNING:
                acc.setdefault(c, {})["running"] = True
        recs = [(TEACHER, T)] + [(c, xr.load_dataset(p)) for c in cells
                                 if not acc.get(c, {}).get("running")
                                 and (p := rec_path(truth, model, con, c, split)).exists()]
        for cell, ds in recs:
            m = case_metrics(ds, jt, cell, truth, model)
            a = acc.setdefault(cell, {})
            for k, v in {"unit": m["unit"], "div": 0, "blown": 0, "n": 0, "n_prob": 0,
                         **{k: [] for k in ("ic", "fc", "dest", "cost", "runs")}}.items():
                a.setdefault(k, v)
            for k in ("ic", "fc", "dest", "cost", "runs"):
                a[k].append(m[k])
            for k in ("div", "blown", "n"):
                a[k] += m[k]
            a["n_prob"] += 1
    for c, a in list(acc.items()):
        if a.get("running"):
            acc[c] = {"running": True}                 # never pool a partial set of problems
        else:
            for k in ("ic", "fc", "dest", "cost", "runs"):
                a[k] = np.concatenate(a[k])
    return acc


def is_running(a) -> bool:
    return bool(a) and a.get("running", False)


# ---- formatting ------------------------------------------------------------------------------------------------------
def med(x) -> float:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return float(np.median(x)) if x.size else np.nan


def f_ic(a):
    return ms(a["ic"]) + (f" (d={a['div']})" if a["div"] else "")


def f_fc(a):
    return ms(a["fc"]) + (f" (b={a['blown']})" if a["blown"] else "")


def f_dest(a):
    v = med(a["dest"])
    return "·" if np.isnan(v) else f"{v:.3g}"


def f_cost(a):
    c = a["cost"]
    ok = c[np.isfinite(c)]
    frac = ok.size / max(np.isfinite(a["ic"]).sum(), 1)
    return "not reached [0.00]" if ok.size == 0 else f"{np.median(ok):.3g} {a['unit']} [{frac:.2f}]"


def f_runs(a):
    v = a["runs"][np.isfinite(a["runs"])]
    return "·" if v.size == 0 else f"{v.mean():.3g}"


# ---- tables ----------------------------------------------------------------------------------------------------------
def table1(acc) -> list:
    groups = list(V4_STRATEGIES)
    head = "| input | " + " | ".join(f"{g}: IC | {g}: fcst | {g}: D_est | {g}: cost" for g in groups) + " |"
    out = [head, "|---|" + "---|" * (4 * len(groups))]
    for x, lab in V4_INPUTS.items():
        row = [f"-{x} {lab}"]
        for g in groups:
            a = acc.get(V4_T1[(g, x)])
            row += (["running"] * 4 if is_running(a) else [f_ic(a), f_fc(a), f_dest(a), f_cost(a)]) if a else ["·"] * 4
        out.append("| " + " | ".join(row) + " |")
    t = acc.get(TEACHER)
    if t:
        out.append("| L-BFGS teacher (ref.) | " + " | ".join([f_ic(t), f_fc(t), f_dest(t), f_cost(t)] * len(groups))
                   + " |")
    return out


def select_rollout(sel_acc):
    """(cell, flagged, score rows) on the selection split."""
    t_runs = sel_acc[TEACHER]["runs"].mean() if TEACHER in sel_acc else np.inf
    rows = []
    if any(is_running(sel_acc.get(c)) for c in V4_ARCH["rollout"]):
        return "running", False, [], t_runs           # selection only once every candidate is finished
    for c in V4_ARCH["rollout"]:
        a = sel_acc.get(c)
        if a is None:
            continue
        fc, runs = med(a["fc"]), float(np.nanmean(a["runs"]))
        rows.append((c, fc, runs, runs <= t_runs))
    ok = [r for r in rows if np.isfinite(r[1])]
    cheap = [r for r in ok if r[3]]
    best = min(cheap or ok, key=lambda r: r[1]) if ok else None
    return (best[0] if best else None), (not cheap), rows, t_runs


def table2(acc, roll_cell, flagged) -> list:
    out = ["| architecture | selected variant | IC | fcst RMSE | D_est | model runs / case (fwd + bwd) |",
           "|---|---|---|---|---|---|"]
    for arch, cands in V4_ARCH.items():
        cell = roll_cell if arch == "rollout" else cands[0]
        if cell == "running" or is_running(acc.get(cell)):
            out.append(f"| {arch} | {'running' if cell == 'running' else V4_LABEL.get(cell, cell)} | running | running "
                       f"| running | running |")
            continue
        a = acc.get(cell) if cell else None
        name = (V4_LABEL.get(cell, cell) + (" †" if arch == "rollout" and flagged else "")) if cell else "·"
        out.append(f"| {arch} | {name} | " + (" | ".join([f_ic(a), f_fc(a), f_dest(a), f_runs(a)]) if a
                                             else "· | · | · | ·") + " |")
    t = acc.get(TEACHER)
    if t:
        out.append(f"| (reference) | L-BFGS teacher | {f_ic(t)} | {f_fc(t)} | {f_dest(t)} | {f_runs(t)} |")
    return out


def settings():
    for sc, fw, note in GROUPS:
        for con in (("strong",) if (sc, fw) == ("osse", "spec") else ("strong", "weak")):
            label = "perfect model" if (sc, fw) == ("osse", "spec") else FRAMEWORKS[fw][0]
            yield sc, fw, con, f"{sc.upper()} — {label} — {con}", note


def main():
    split = sys.argv[1] if len(sys.argv) > 1 else "test"
    cells = sorted({c for v in V4_ARCH.values() for c in v})
    lines = [f"# M9 grid v4 — tables ({split} split{', first 200 train cases' if split == 'train' else ''})", "",
             "Source: src/report_m9_v4.py (definitions in its docstring). Names: input suffix -x (x) | -xk (x, k) | "
             "-xkg (x, k, ∇J) | -xkgo (x, k, ∇J, yᵒᵇˢ); SR / SI / UR = rollout trained on reconstruction error / "
             "teacher imitation / J; Delta-S, Delta-H = supervised / hybrid delta; LG-S-local = learned local "
             "tangent-linear operators + L-BFGS. Seed 0. Table-2 rollout row selected on the sel split (appendix).", ""]
    appendix = ["## Appendix — Table-2 rollout selection on the sel split", "",
                "Median forecast RMSE and mean model runs per case of every rollout cell; eligible = runs <= teacher.", ""]
    for sc, fw, con, title, note in settings():
        probs = select(sc, con, fw)
        acc, sel_acc = pool(probs, cells, split), pool(probs, cells, SEL)
        roll, flagged, rows, t_runs = select_rollout(sel_acc)
        n_t = acc.get(TEACHER, {}).get("n", 0)
        lines += [f"## {title}", "", f"{note}. Problems: {', '.join(p[1] for p in probs)}; {n_t} cases.", "",
                  "**Table 1 — rollout learner: input x training strategy**", ""] + table1(acc) + [
                  "", "**Table 2 — architecture (rollout row selected on sel)**", ""] + table2(acc, roll, flagged) + [""]
        if roll == "running":
            appendix += [f"### {title}", "", "running (selection once every rollout candidate is finished)", ""]
            continue
        appendix += [f"### {title}", "", f"teacher runs / case on sel: {t_runs:.3g}", "",
                     "| rollout cell | median fcst RMSE (sel) | runs / case (sel) | eligible | selected |",
                     "|---|---|---|---|---|"]
        appendix += [f"| {V4_LABEL.get(c, c)} | {fc:.3g} | {r:.3g} | {'yes' if e else 'no'} | "
                     f"{'**yes**' + (' †' if flagged else '') if c == roll else ''} |" for c, fc, r, e in rows] + [""]
    f = RES / f"m9_v4_tables_{split}{OBS}.md"
    f.write_text("\n".join(lines + appendix) + "\n")
    print(f"-> {f.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
