"""
M9 step-by-step check (pilot 2026-12-01), OSSE, from the stored iterate histories (no new run):

  Q1  TRAINING cases  (first M9_NTRAIN = 10 train cases of every problem, frozen learner; <exp>_train.nc)
  Q2  INFERENCE       (test split, 200 cases per problem; <exp>_test.nc)
      Does the meta learner reduce the optimization cost?
        teacher-equivalent cost  E = gradients the L-BFGS teacher needs (line search incl.) to reach the learner's OWN
                                 final J on the same case (0 if the learner ends above the first-guess J);
                                 learner cost = its own gradients (fwd + adjoint) to its stopping point.
                                 saving = E - learner gradients; "cheaper" = fraction of cases with learner < E.
        gap at N gradients       (J_N - J*_T) / (J_0 - J*_T), J_N = J at the last iterate within N gradients,
                                 J*_T = teacher final J, J_0 = first-guess J (1 = no progress, 0 = teacher minimum).
                                 Gradient-free learners (A/B) use 0 gradients: their value at every N = their J after
                                 20 iterations (SO/UO-A/B forward runs only serve their stopping rule).
        geometry                 iterations to stop; path straightness |x_K - x_0| / sum_k |x_k+1 - x_k| (1 = straight);
                                 mean cos(step, -grad J) over the steps taken; displacement length / teacher's.
        wall ms / case           record wall-clock / cases; implementation-dependent (‡ = timer includes diagnostic
                                 gradients not needed by the method).
  Q2-2 gradient-free learners (input A: x, k / B: x, k, obs): does the update retrieve the teacher's update or a
       meaningful one? All methods start at the shared first guess x_b, so directions are compared case by case:
       cos(first step, teacher first step), cos(x_K - x_b, x*_T - x_b), |x_K - x_b| / |x*_T - x_b|,
       cos(x_K - x_b, x_true - x_b), cos(first step, -grad J(x_b)), fraction of cases with J_K < J_0, gap at end.
       (Weak constraint: directions on the initial condition only; J includes the model-error term.)
  Q3  F1-truth: model E1 vs E1b (F1 perfect model as reference), strong and weak, per problem.

mean ± std over cases (median in brackets where the distribution is skewed). Diverged cases (non-finite final J)
are left out and counted. Cells: SO / SR / UO / UR x A-D (+ SO-E when its records exist), seed 0.

Usage (project root):  python src/report_m9_steps.py  -> tmp/results/m9/m9_steps_osse<OBS>.md
"""

import sys
from pathlib import Path

import numpy as np
import xarray as xr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "src/scripts"))
from dameta.meta.m9_grid import ACTIVE_CELLS, CELLS  # noqa: E402
from m9_lists import OBS, PAT, SCOPES, TRUTH, grp  # noqa: E402

RES = ROOT / "tmp/results/m9"
SCOPE = "osse"
CELLS_ALL = ACTIVE_CELLS + ["SO-E"]
GRAD_FREE = [c for c in ACTIVE_CELLS if c[-1] in "AB"]
GRADIENT_LEARNERS = [c for c in CELLS_ALL if c[-1] in "CDE"]
FWD_ONLY = ("student_free", "greedy")          # SO/UO-A/B: forward runs for the stopping rule only
BUDGETS = (5, 10, 20, 40)
K_FREE = 20                                    # gradient-free learners compared after 20 iterations
SPLITS = {"train": "Q1 — training cases (10 train cases / problem, frozen learner)",
          "test": "Q2 — inference (test split, 200 cases / problem)"}


def ms(a, med=False) -> str:
    a = np.asarray(a, float)
    a = a[np.isfinite(a)]
    if a.size == 0:
        return "·"
    s = f"{a.mean():.3g} ± {a.std():.2g}"
    return s + (f" [{np.median(a):.2g}]" if med else "")


def load(p: Path):
    return xr.load_dataset(p) if p.exists() else None


def teacher(truth, model, con, split):
    h = sorted((RES / grp(truth) / "ref" / model).glob(f"bice_{con}_{PAT}_lbfgs_wolfe_lr*_{split}.nc"))
    return load(h[0]) if h else None


def x_true0(truth, split, n):
    d = xr.open_dataset(ROOT / TRUTH[truth][0] / f"l63v2_{split}_seed42.nc")
    return d.x_true.values[:n, 0]


def stop_index(x):
    """Per case: last iterate index that moved (histories are carried forward after the stop)."""
    mv = np.linalg.norm(np.diff(x, axis=1), axis=2) > 0
    k = np.where(mv.any(1), mv.shape[1] - np.argmax(mv[:, ::-1], axis=1), 0)
    return k


def gcum(ds, cell):
    """Cumulative gradients (fwd + adjoint pairs) per iterate; 0 for the gradient-free learners."""
    if cell is not None and (CELLS[cell][0] in FWD_ONLY or "grad_cum" not in ds):
        return np.zeros(ds.J_iter.shape)
    return ds.grad_cum.values.astype(float)


def metrics(ds, cell, T, xt):
    """Per-case metric arrays for one method on one problem (T = teacher record, same cases)."""
    n = ds.sizes["ic"]
    T = T.isel(ic=slice(0, n))
    J, x = ds.J_iter.values, ds.x0_iter.values
    J0, Js = T.J_iter.values[:, 0], T.J_iter.values[:, -1]
    ok = np.isfinite(J[:, -1])
    gc = gcum(ds, cell)
    K = stop_index(x)
    rows = np.arange(n)
    free = cell is not None and cell in GRAD_FREE
    kf = np.minimum(K_FREE, J.shape[1] - 1)
    denom = np.where(J0 - Js > 0, J0 - Js, np.nan)
    out = {"ok": ok, "n": n}
    # gap at equal gradient budgets
    for N in BUDGETS:
        if free:
            jn = J[:, kf]
        else:
            idx = (gc <= N).sum(1) - 1
            jn = J[rows, np.maximum(idx, 0)]
        out[f"gap{N}"] = (jn - Js) / denom
    out["gap_end"] = (J[:, -1] - Js) / denom
    # own cost and teacher-equivalent cost
    own = gc[:, -1]
    tJ, tg = T.J_iter.values, T.grad_cum.values.astype(float)
    hit = tJ <= J[:, -1][:, None]
    E = np.where(hit.any(1), tg[rows, hit.argmax(1)], np.nan)          # NaN: learner below the teacher minimum
    E = np.where(J[:, -1] >= J0, 0.0, E)
    out["own"], out["E"] = own, E
    out["cheaper"] = np.where(np.isfinite(E), own < E, True).astype(float)    # beyond the teacher minimum = cheaper
    out["saving"] = E - own
    out["fwd"] = ds.n_fwd_evals.values.astype(float) if "n_fwd_evals" in ds else own
    out["wall"] = 1e3 * float(ds.attrs.get("wall_s", np.nan)) / n
    # geometry
    steps = np.linalg.norm(np.diff(x, axis=1), axis=2)
    disp = x[rows, K] - x[:, 0]
    path = steps.sum(1)
    out["iters"] = K.astype(float)
    out["straight"] = np.where(path > 0, np.linalg.norm(disp, axis=1) / np.where(path > 0, path, 1), np.nan)
    cs = ds.cos_step_grad.values
    msk = np.arange(cs.shape[1])[None] < K[:, None]
    out["cos_grad"] = np.where(msk.any(1), np.nansum(np.where(msk, cs, 0), 1) / np.maximum(msk.sum(1), 1), np.nan)
    xT = T.x0_iter.values
    dT = xT[rows, stop_index(xT)] - xT[:, 0]
    nd, nT = np.linalg.norm(disp, axis=1), np.linalg.norm(dT, axis=1)
    out["len_ratio"] = nd / np.where(nT > 0, nT, np.nan)
    # directions (Q2-2)
    cos = lambda a, b: np.sum(a * b, 1) / np.maximum(np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1), 1e-30)
    s1, t1 = x[:, 1] - x[:, 0], xT[:, 1] - xT[:, 0]
    out["cos_first_T"] = cos(s1, t1)
    out["cos_disp_T"] = cos(disp, dT)
    out["cos_truth"] = cos(disp, xt[:n] - x[:, 0])
    out["cos_first_grad"] = cs[:, 0]
    out["J_down"] = (J[:, -1] < J0).astype(float)
    out["ic"] = ds.sol_deg.values
    return out


def collect(split):
    """{(truth, model, con): {name: metrics}}; name = 'L-BFGS teacher', 'Adam', ... or a cell."""
    res = {}
    for truth, model, con, _ in SCOPES[SCOPE]:
        T = teacher(truth, model, con, split)
        if T is None:
            continue
        xt = x_true0(truth, split, T.sizes["ic"])
        assert np.allclose(np.linalg.norm(T.x0_a.values - xt, axis=1), T.sol_deg.values, atol=1e-6), "truth index"
        d = {"L-BFGS teacher": metrics(T, None, T, xt)}
        if split == "test":
            for meth, lab in (("adam", "Adam"), ("adagrad", "Adagrad"), ("gd", "GD")):
                h = sorted((RES / grp(truth) / "ref" / model).glob(f"bice_{con}_{PAT}_{meth}_lr*_test.nc"))
                if h:
                    d[lab] = metrics(xr.load_dataset(h[0]), None, T, xt)
        for cell in CELLS_ALL:
            L = load(RES / grp(truth) / f"{model}_{con}_{PAT}_{cell}_s0_{split}.nc")
            if L is not None:
                d[cell] = metrics(L, cell, T, xt)
        res[(truth, model, con)] = d
    return res


def pool(res, name, key, probs=None):
    vals, div = [], 0
    for p, d in res.items():
        if (probs is None or p in probs) and name in d:
            m = d[name]
            v = m[key]
            vals.append(np.asarray(v, float)[m["ok"]] if np.ndim(v) else np.full(1, v))
            div += int((~m["ok"]).sum())
    return (np.concatenate(vals) if vals else np.array([])), div


def names_of(res):
    order = ["L-BFGS teacher", "Adam", "Adagrad", "GD"] + CELLS_ALL
    present = {n for d in res.values() for n in d}
    return [n for n in order if n in present]


def cost_table(res, probs=None):
    out = ["| method | gradients / case (own stop) | fwd runs / case | teacher-equivalent gradients E | saving E − own "
           "| cheaper than teacher (frac.) | wall ms / case | cases |", "|---|---|---|---|---|---|---|---|"]
    for nm in names_of(res):
        own, div = pool(res, nm, "own", probs)
        if own.size == 0:
            continue
        E, _ = pool(res, nm, "E", probs)
        sav, _ = pool(res, nm, "saving", probs)
        ch, _ = pool(res, nm, "cheaper", probs)
        fw, _ = pool(res, nm, "fwd", probs)
        wl, _ = pool(res, nm, "wall", probs)
        flag = " ‡" if nm in GRAD_FREE else ""
        out.append(f"| {nm} | {ms(own, True)} | {ms(fw, True)} | {ms(E, True)} | {ms(sav, True)} | {np.nanmean(ch):.2f} "
                   f"| {np.nanmean(wl):.3g}{flag} | {own.size}{f' ({div} div)' if div else ''} |")
    return out


def gap_table(res, probs=None):
    hdr = " | ".join(f"gap @ {N} g" for N in BUDGETS)
    out = [f"| method | {hdr} | gap at own stop |", "|---" * (len(BUDGETS) + 2) + "|"]
    for nm in names_of(res):
        cells = []
        for key in [f"gap{N}" for N in BUDGETS] + ["gap_end"]:
            v, _ = pool(res, nm, key, probs)
            cells.append(ms(v, True))
        if all(c == "·" for c in cells):
            continue
        out.append(f"| {nm} | " + " | ".join(cells) + " |")
    return out


def geom_table(res, probs=None):
    out = ["| method | iterations to stop | path straightness | mean cos(step, −∇J) | displacement / teacher's |",
           "|---|---|---|---|---|"]
    for nm in names_of(res):
        v = [pool(res, nm, k, probs)[0] for k in ("iters", "straight", "cos_grad", "len_ratio")]
        if v[0].size == 0:
            continue
        out.append(f"| {nm} | {ms(v[0], True)} | {ms(v[1])} | {ms(v[2])} | {ms(v[3], True)} |")
    return out


def dir_table(res, probs=None):
    out = ["| method | cos(1st step, teacher 1st step) | cos(x_K − x_b, x*_T − x_b) | |x_K − x_b| / |x*_T − x_b| "
           "| cos(x_K − x_b, x_true − x_b) | cos(1st step, −∇J(x_b)) | J_K < J_0 (frac.) | gap at end | IC error |",
           "|---|---|---|---|---|---|---|---|---|"]
    for nm in ["L-BFGS teacher"] + GRAD_FREE:
        keys = ("cos_first_T", "cos_disp_T", "len_ratio", "cos_truth", "cos_first_grad", "J_down", "gap_end", "ic")
        v = [pool(res, nm, k, probs)[0] for k in keys]
        if v[0].size == 0:
            continue
        out.append(f"| {nm} | {ms(v[0])} | {ms(v[1])} | {ms(v[2], True)} | {ms(v[3])} | {ms(v[4])} | {np.mean(v[5]):.2f} "
                   f"| {ms(v[6], True)} | {ms(v[7])} |")
    return out


def q3_table(res, split):
    probs = [p for p in res if p[0] == "F1"]
    lab = {p: f"{p[1].upper()} {p[2]}" for p in probs}
    hdr = " | ".join(lab[p] for p in probs)
    sep = "|---" * (len(probs) + 1) + "|"
    blocks = []
    for title, key, fmt in (
            ("Teacher difficulty — teacher gradients to its own stop", "own", "teacher"),
            ("Saving E − own gradients (mean ± std [median]; > 0 = learner reached its J cheaper than the teacher)",
             "saving", "sav"),
            ("Cheaper than the teacher at the learner's own final J (fraction of cases)", "cheaper", "frac"),
            ("Gap at 20 gradients (J_20 − J*_T) / (J_0 − J*_T), median; gradient-free learners after 20 iterations",
             "gap20", "med"),
            ("IC error |x₀ᵃ − x₀ᵗʳᵘᵉ| − teacher's on the same case (mean ± std; < 0 = closer to the truth than the "
             "teacher)", "dic", "mean")):
        out = [f"**{title}**", "", f"| method | {hdr} |", sep]
        rows = ["L-BFGS teacher"] if fmt == "teacher" else \
            [n for n in names_of(res) if n != "L-BFGS teacher" or fmt == "med"]
        for nm in rows:
            vals = []
            for p in probs:
                d = res[p]
                if nm not in d:
                    vals.append("·")
                    continue
                m = d[nm]
                if key == "dic":
                    v = (m["ic"] - d["L-BFGS teacher"]["ic"][:m["n"]])[m["ok"]]
                else:
                    v = np.asarray(m[key], float)[m["ok"]]
                vals.append({"teacher": ms(v, True), "sav": ms(v, True), "frac": f"{np.nanmean(v):.2f}",
                             "med": f"{np.nanmedian(v):.2g}", "mean": ms(v)}[fmt])
            out.append(f"| {nm} | " + " | ".join(vals) + " |")
        blocks += out + [""]
    return [f"### {SPLITS[split].split(' — ')[1].split(' (')[0]}", ""] + blocks


def main():
    lines = [f"# M9 step-by-step check — OSSE, {OBS or '9 obs'}", "",
             "Source: stored iterate histories of tmp/results/m9/{F1,F2}" + OBS + "/ (no new run except SO-E on the "
             "train cases). Teacher = strong-Wolfe L-BFGS (lr 1); seed 0; pooled over the 10 OSSE problems unless "
             "stated. g = gradient = 1 forward + 1 adjoint model run (line search incl.). See the docstring of "
             "src/report_m9_steps.py for every definition.", ""]
    res = {s: collect(s) for s in SPLITS}
    for split, title in SPLITS.items():
        r = res[split]
        lines += [f"## {title}", "", "### Cost: own gradients vs the teacher's gradients to the same J", ""]
        lines += cost_table(r) + ["", "### Equal budget: normalised J gap after N gradients", ""] + gap_table(r)
        lines += ["", "### Geometry of the iterate path", ""] + geom_table(r) + [""]
    lines += ["## Q2-2 — gradient-free learners (A: x, k / B: x, k, obs): teacher's update or a meaningful one?", ""]
    for split, title in SPLITS.items():
        lines += [f"### {title.split(' — ')[1]}", ""] + dir_table(res[split]) + [""]
    lines += ["## Q3 — F1-truth: E1 vs E1b (F1 = perfect-model reference)", ""]
    for split in SPLITS:
        lines += q3_table(res[split], split)
    out = RES / f"m9_steps_{SCOPE}{OBS}.md"
    out.write_text("\n".join(lines) + "\n")
    print(out)


if __name__ == "__main__":
    main()
