"""
M9 TRAINING performance of the meta learners (pilot 2026-12-01: "the meta learner itself, not inference"), from the
training histories stored in each record (attrs train_info: per-epoch / per-episode losses on TRAIN cases and the
validation score used for the best-epoch selection). No new run. One table per row SO / SR / UO / UR; lines =
problem (truth, model, scheme) x input column A-D; seed 0.

    SO  supervised student optimizer: relative error of the predicted update vs the teacher update,
        |Δ̂ − Δ|² / |Δ|² (0 = exact copy of the L-BFGS step; 1 = zero step), train pairs first -> last epoch;
        validation median (selection statistic) first -> best (best epoch)
    SR  supervised rollout: state loss mean_v ((x0^K − x0_true) / std_v)² on train cases first -> last epoch and its
        square root (normalised RMS IC error after K = 20 steps); validation loss best (epoch)
    UO  unsupervised student optimizer, online episodes (100 train cases, from the first guess, episode_iters
        iterations of the learner): median J at the episode start -> end, first and last episode; validation score
        (J after 10 frozen iterations: q90 for the Δ learner, median for the greedy learner) untrained -> best (epoch)
        greedy (column A, B): no J0 logged per episode -> J at the episode end only
    UR  unsupervised rollout: J(x^K) / J(x^0) on train cases (K = 20) first -> last epoch; validation ratio best (epoch)
Context column (not a training quantity): classical L-BFGS median J* / J0 on the TEST split of the same problem.

Usage (project root):  python src/report_m9_train.py [osse|ose]   -> tmp/results/m9/m9_train_<scope><OBS>.md
"""

import json
import sys
from pathlib import Path

import numpy as np
import xarray as xr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "src/scripts"))
from dameta.meta.m9_grid import COLUMNS  # noqa: E402
from m9_lists import OBS, PAT, SCOPES, grp  # noqa: E402

RES = ROOT / "tmp/results/m9"


def f(v, d=3):
    return "—" if v is None or not np.isfinite(v) else f"{v:.{d}g}"


def history(truth, model, con, cell):
    p = RES / grp(truth) / f"{model}_{con}_{PAT}_{cell}_s0_test.nc"
    if not p.exists():
        return None, None
    with xr.open_dataset(p) as ds:
        ti = json.loads(ds.attrs["train_info"])
    return ti.get("train_history", []), ti


def best(entries, key):
    v = [(e[key], e.get("epoch")) for e in entries if key in e and np.isfinite(e[key])]
    return min(v) if v else (np.nan, None)


def teacher_ratio(truth, model, con):
    hits = sorted((RES / grp(truth) / "ref" / model).glob(f"bice_{con}_{PAT}_lbfgs_wolfe_lr*_test.nc"))
    if not hits:
        return np.nan
    with xr.open_dataset(hits[0]) as ds:
        j = ds.J_iter.values
    return float(np.nanmedian(j[:, -1] / j[:, 0]))


def row_so(h, ti):
    ep = [e for e in h if "train_rel" in e]
    vk = "val_rel_median" if any("val_rel_median" in e for e in ep) else "val_rel_med"
    b, be = best(ep, vk)
    return [f"{f(ep[0]['train_rel'])} → {f(ep[-1]['train_rel'])}", f"{f(ep[0].get(vk))} → {f(b)} (ep {be})",
            f"{len(ep)}", f"{ti.get('train_wall_s', np.nan) / 60:.1f}"]


def row_roll(h, ti):
    ep = [e for e in h if "train_ratio" in e]
    b, be = best(ep, "val_ratio")
    return ep, b, be


def row_sr(h, ti):
    ep, b, be = row_roll(h, ti)
    t0, t1 = ep[0]["train_ratio"], ep[-1]["train_ratio"]
    return [f"{f(t0)} → {f(t1)}", f"{f(np.sqrt(t0))} → {f(np.sqrt(t1))}", f"{f(b)} (ep {be})", f"{len(ep)}",
            f"{ti.get('train_wall_s', np.nan) / 60:.1f}"]


def row_ur(h, ti, tr):
    ep, b, be = row_roll(h, ti)
    return [f"{f(ep[0]['train_ratio'])} → {f(ep[-1]['train_ratio'])}", f"{f(b)} (ep {be})", f(tr), f"{len(ep)}",
            f"{ti.get('train_wall_s', np.nan) / 60:.1f}"]


def row_uo(h, ti, tr):
    ep = [e for e in h if "J_end_med" in e]
    va = [e for e in h if "val_score" in e]

    def jj(e):
        return f"{f(e['J0_med'])} → {f(e['J_end_med'])}" if "J0_med" in e else f"→ {f(e['J_end_med'])}"
    v0 = next((e["val_score"] for e in va if e.get("epoch") == -1), np.nan)
    b, be = best([e for e in va if e.get("epoch", 0) >= 0], "val_score")
    n_it = ti.get("episode_iters", "—")
    return [jj(ep[0]), jj(ep[-1]), f"{n_it}", f"{f(v0)} → {f(b)} (ep {be})", f(tr), f"{len(ep)}",
            f"{ti.get('train_wall_s', np.nan) / 60:.1f}"]


TABLES = {
    "SO": ("supervised student optimizer — imitation of the teacher update Δ (truth-free)",
           ["train rel. error first → last", "val rel. error (median) first → best", "epochs", "train min"], row_so),
    "SR": ("supervised rollout — truth reconstruction after K = 20 steps",
           ["train state loss first → last", "√loss (norm. RMS IC error)", "val loss best", "epochs", "train min"],
           row_sr),
    "UO": ("unsupervised student optimizer — online episodes on train cases (J from the first guess)",
           ["J first episode (start → end)", "J last episode (start → end)", "iters / episode",
            "val score untrained → best", "L-BFGS J*/J₀ (test, context)", "episodes", "train min"], row_uo),
    "UR": ("unsupervised rollout — J(xᴷ)/J(x⁰) on train cases, K = 20",
           ["train J ratio first → last", "val J ratio best", "L-BFGS J*/J₀ (test, context)", "epochs", "train min"],
           row_ur),
}


CASE_CELLS = ("SO-C", "SO-D", "UO-C", "UO-D")      # pilot 2026-12-01: 10 train cases for these cells


def _cum(ds):
    """[ic, k] model runs to reach iterate k: grad_cum if recorded, else one gradient per iteration."""
    if "grad_cum" in ds:
        return ds.grad_cum.values.astype(float)
    return np.arange(ds.J_iter.shape[1])[None].repeat(ds.sizes["ic"], 0) + 1.0


def _runs_to(ds, target):
    hit = ds.J_iter.values <= target[:, None]
    k = np.where(hit.any(1), hit.argmax(1), -1)
    cum = _cum(ds)
    return np.where(k >= 0, cum[np.arange(len(k)), np.minimum(np.maximum(k, 0), cum.shape[1] - 1)], np.nan)


def case_lines(scope) -> list:
    """Case-by-case learner vs L-BFGS teacher on the first train cases (records <exp>_train.nc of stage train_eval)."""
    hdr = ["cases", "1. runs to 1.01 J*_T: learner / teacher [reached]", "2. final J: lower / ≈ / higher than teacher",
           "2. lower J in another basin", "3. IC error learner / teacher", "3. traj. error learner / teacher",
           "3. J under true model learner / teacher", "3. learner closer to the truth (IC)"]
    out = ["## Case by case on train cases — learner vs L-BFGS teacher (same cases, frozen learner)", "",
           "1 = acceleration: model runs (gradients, line search incl.) until J ≤ 1.01 × the teacher's final J of the "
           "case, median over cases that reached it. 2 = minima: final J < 0.99 / within ±1 % / > 1.01 × the "
           "teacher's; 'another basin' = lower J and |x₀ᵃ(learner) − x₀ᵃ(teacher)| > 1. 3 = model error (truth "
           "used for the metric only): mean IC error |x₀ᵃ − x₀ᵗʳᵘᵉ|, mean window + 5-TU trajectory error of the "
           "estimation model, median J of the analysis under the TRUE model; n/a when the model is the truth model.",
           "", "| problem | cell | " + " | ".join(hdr) + " |", "|---|---|" + "---|" * len(hdr)]
    for truth, model, con, _ in SCOPES[scope]:
        hits = sorted((RES / grp(truth) / "ref" / model).glob(f"bice_{con}_{PAT}_lbfgs_wolfe_lr*_train.nc"))
        if not hits:
            continue
        T = xr.load_dataset(hits[0])
        jt = T.J_iter.values[:, -1]
        rt = _runs_to(T, 1.01 * jt)
        perfect = truth != "L1" and model == {"F1": "f1", "F2": "f2"}[truth]
        for cell in CASE_CELLS:
            p = RES / grp(truth) / f"{model}_{con}_{PAT}_{cell}_s0_train.nc"
            if not p.exists():
                out.append(f"| {truth} {model.upper()} {con} | {cell} | " + " | ".join(["·"] * len(hdr)) + " |")
                continue
            L = xr.load_dataset(p)
            n = L.sizes["ic"]
            jl = L.J_iter.values[:, -1]
            rl = _runs_to(L, 1.01 * jt[:n])
            lo, hi = jl < 0.99 * jt[:n], jl > 1.01 * jt[:n]
            far = np.linalg.norm(L.x0_a.values - T.x0_a.values[:n], axis=-1) > 1.0
            ok = np.isfinite(rl)
            acc = f"{f(np.nanmedian(rl))} / {f(np.nanmedian(rt[:n]))} [{int(ok.sum())}/{n}]" if ok.any() \
                else f"not reached / {f(np.nanmedian(rt[:n]))} [0/{n}]"
            if perfect:
                m3 = ["n/a (perfect model)"] * 4
            else:
                icl, ict = L.sol_deg.values, T.sol_deg.values[:n]
                m3 = [f"{f(np.nanmean(icl))} / {f(np.nanmean(ict))}",
                      f"{f(np.nanmean(L.traj_deg.values))} / {f(np.nanmean(T.traj_deg.values[:n]))}",
                      f"{f(np.nanmedian(L.J_true_final.values))} / {f(np.nanmedian(T.J_true_final.values[:n]))}",
                      f"{int((icl < ict).sum())}/{n}"]
            out.append(f"| {truth} {model.upper()} {con} | {cell} | {n} | {acc} | "
                       f"{int(lo.sum())} / {int(n - lo.sum() - hi.sum())} / {int(hi.sum())} | {int((lo & far).sum())} | "
                       + " | ".join(m3) + " |")
    return out + [""]


def main():
    scope = sys.argv[1] if len(sys.argv) > 1 else "osse"
    lines = [f"# M9 training performance of the meta learners — {scope.upper()}, {OBS or '9 obs'}", "",
             "Source: the training histories stored in each learner's record (no new run); seed 0; columns A: x, k · "
             "B: x, k, obs · C: x, ∇J, k · D: x, ∇J, k, obs. Definitions: docstring of src/report_m9_train.py.", ""]
    for r, (title, cols, fn) in TABLES.items():
        lines += [f"## {r} — {title}", "", "| problem | input | " + " | ".join(cols) + " |",
                  "|---|---|" + "---|" * len(cols)]
        for truth, model, con, _ in SCOPES[scope]:
            tr = teacher_ratio(truth, model, con)
            for c in COLUMNS:
                h, ti = history(truth, model, con, f"{r}-{c}")
                if h is None:
                    vals = ["·"] * len(cols)
                else:
                    vals = fn(h, ti) if r in ("SO", "SR") else fn(h, ti, tr)
                lines.append(f"| {truth} {model.upper()} {con} | {c} | " + " | ".join(vals) + " |")
        lines.append("")
    lines += ["## What the training histories can and cannot answer", "",
              "| question | rows with a training quantity | not in the histories |",
              "|---|---|---|",
              "| 1. faster adaptation on a case | UO (J after `iters / episode` iterations from the first guess), UR (J "
              "after K = 20 steps) | SO, SR (no J during training); no per-case cost to the teacher's minimum |",
              "| 2. leaving local minima | — | per-case comparison of the final J with the teacher's minimum (not "
              "logged in training) |",
              "| 3. recovering the model error | SR (error to the true IC on train cases) | SO, UO, UR (the truth is "
              "not in their training) |", ""]
    lines += case_lines(scope)
    out = RES / f"m9_train_{scope}{OBS}.md"
    out.write_text("\n".join(lines) + "\n")
    print(f"-> {out}")


if __name__ == "__main__":
    main()
