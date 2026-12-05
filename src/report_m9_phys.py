"""
M9 physical consistency of the analysed initial condition (pilot 2026-12-05), at t0 only, post-hoc on the stored records
(no new optimization run). Notation: x_b first guess, x0_a analysis, x_t = x_true(t0), increment d = x0_a - x_b,
analysis error e = x0_a - x_t; "truth increment" = x_t - x_b (the ideal increment, = - first-guess error).

  2  ERROR CORRELATION STRUCTURE — a physical increment respects the x-y coupling, an unphysical one corrects the
     components independently.
     2a  per problem: 3 x 3 correlation over the cases of the increments d; off-diagonals rho_xy, rho_xz, rho_yz and the
         distance to a reference correlation matrix, dist(C, C_ref) = RMS of the 3 off-diagonal differences, for
           B            the static B of the problem (prior balance)
           att. truth   covariance of the TRUTH-model attractor (long run)
           att. est.    covariance of the ESTIMATION-model attractor (long run of the model used in the 4D-Var)
           truth inc.   correlation of the truth increments of the same cases
         |d| = mean increment length (a correlation ignores size: a learner that barely moves can still correlate).
         Note: L63 is symmetric under (x, y) -> (-x, -y), so on the whole attractor rho_xz ~ rho_yz ~ 0; only rho_xy is
         informative globally (2c is the local, state-dependent version).
     2b  same for the analysis errors e (reference: the teacher's errors on the same cases, and B).
         Values = mean ± std over the problems of the scope (per-problem values in the CSV).
     2c  local sheet split (per case): the L63 attractor is locally ~ a 2-D sheet. Local covariance of the K_NN = 64
         truth-attractor points nearest to x_b; normal n = eigenvector of the smallest eigenvalue (planarity check
         lambda_3 / lambda_2 printed). n_frac = <d, n>^2 / |d|^2 = fraction of the increment NORMAL to the attractor
         (pushes the state off the attractor), |<d, n>| its length. Linear (tangent-plane) approximation at x_b.
  4  STAYING ON THE ATTRACTOR
         D_true  Euclidean distance of x0_a to the nearest point of the truth-model attractor cloud
         D_est   same for the estimation-model attractor cloud (the model that runs the window and the forecast)
         reference rows: "truth" (x_t; = sampling floor of D_true) and "first guess" (x_b, a model forecast)
         |x0_a - x0_a(teacher)|  distance to the L-BFGS teacher analysis of the same case; J <= 1.01 J*_T = fraction of
                 cases whose final J reaches the teacher's minimum (same minimum -> same physical consistency)
  Rows: first guess, truth, L-BFGS teacher, the other classical optimizers GD / Adagrad / Adam (exact adjoint, M8 lr,
  records ref/<model>/bice_*), then the meta cells.
         out ball  fraction of analyses outside the L63 trapping ball of the truth parameters,
                   x^2 + y^2 + (z - sigma - rho)^2 <= R^2, R^2 = beta^2 (sigma + rho)^2 / (4 (beta - 1)) (checked: the
                   whole truth cloud lies inside)
     2c and 4: mean ± std [median] over the pooled cases (same cases in every row).

Attractor clouds (cached in tmp/results/m9/phys_cache/): N_ATT = 100 runs from the val-split truth states x_true(t0),
SPIN = 2000 steps discarded, then T_ATT = 20000 steps kept every STRIDE = 2 (1e6 points); runs that leave |x| < 1e3 are
dropped and counted. Diverged cases (non-finite final J or x0_a) are left out and counted. Seed 0. Weak constraint:
the initial condition only (eta not used).

Usage (project root):  python src/report_m9_phys.py [osse|ose] [strong|weak|all] [test|train] [spec|approx]
                       -> tmp/results/m9/m9_phys_<scope><OBS>[_<con>][_train][_<fw>].md (+ _problems.csv, _cases.csv)
                       python src/report_m9_phys.py - [strong|weak|all] [test|train] frameworks
                       -> tmp/results/m9/m9_phys_frameworks<OBS>[_<con>][_train].md (OSSE + OSE x specification +
                          approximation in one file; spec = F1 / F2, approx = E1 / E2 / E1b / E2b)
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import xarray as xr
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "src/scripts"))
from dameta.dynamics import L63Model, L63Params  # noqa: E402
from dameta.dynamics.models import build_model, load_registry  # noqa: E402
from dameta.meta.m9_grid import CELLS  # noqa: E402
from m9_lists import OBS, PAT, SCOPES, TRUTH, grp  # noqa: E402
from report_m9_summary import SUMMARY_CELLS, teacher  # noqa: E402

torch.set_default_dtype(torch.float64)
RES = ROOT / "tmp/results/m9"
CACHE = RES / "phys_cache"
N_ATT, SPIN, T_ATT, STRIDE = 100, 2000, 20000, 2
K_NN = 64
ESCAPE = 1e3
OFF = [(0, 1), (0, 2), (1, 2)]                     # off-diagonal pairs xy, xz, yz


# ---- data, models, attractors ------------------------------------------------------------------------------------------
def truth_data(truth, split):
    d = ROOT / TRUTH[truth][0]
    ds = xr.load_dataset(d / f"l63v2_{split}_seed42.nc")
    bg = xr.load_dataset(d / f"l63v2_{split}_seed42_bg_{TRUTH[truth][1]}.nc")
    return ds, bg.x0_b.values


def truth_params(ds):
    a = ds.attrs
    return L63Params(sigma=float(a["sigma"]), rho=float(a["rho"]), beta=float(a["beta"]), dt=float(a["dt"]))


@torch.no_grad()
def attractor(tag, step, truth):
    """1e6-point attractor cloud of a one-step map (cached), started from the val-split truth states."""
    CACHE.mkdir(parents=True, exist_ok=True)
    f = CACHE / f"{grp(truth)}_{tag}_attractor.npy"
    if not f.exists():
        ds, _ = truth_data(truth, "val")
        x = torch.tensor(ds.x_true.values[:N_ATT, 0])
        for _ in range(SPIN):
            x = step(x)
        pts = []
        for t in range(T_ATT):
            x = step(x)
            if t % STRIDE == 0:
                pts.append(x.clone())
        cloud = torch.stack(pts, 1)                                          # [N_ATT, T_ATT / STRIDE, 3]
        good = torch.isfinite(cloud).all((1, 2)) & (cloud.abs().amax((1, 2)) < ESCAPE)
        print(f"  attractor {grp(truth)} {tag}: {int(good.sum())}/{N_ATT} runs kept")
        np.save(f, cloud[good].reshape(-1, 3).numpy())
    return np.load(f)


class Attractor:
    def __init__(self, cloud):
        self.cloud, self.tree = cloud, cKDTree(cloud)
        self.corr = np.corrcoef(cloud.T)

    def dist(self, x):
        out = np.full(x.shape[0], np.nan)
        fin = np.isfinite(x).all(1)
        if fin.any():
            out[fin] = self.tree.query(x[fin])[0]
        return out

    def normals(self, x):
        """Per point: unit normal of the local sheet (smallest-eigenvalue eigenvector of the K_NN local covariance),
        planarity lambda_3 / lambda_2 and neighbourhood radius."""
        r, idx = self.tree.query(x, k=K_NN)
        nb = self.cloud[idx]                                                  # [n, K, 3]
        c = nb - nb.mean(1, keepdims=True)
        w, v = np.linalg.eigh(np.einsum("nki,nkj->nij", c, c) / K_NN)        # ascending eigenvalues
        return v[:, :, 0], w[:, 0] / w[:, 1], r[:, -1]


_GEO, _EST = {}, {}


def geometry(truth, split):
    if (truth, split) not in _GEO:
        ds, x0b = truth_data(truth, split)
        p = truth_params(ds)
        att = Attractor(attractor("truth", L63Model(p).step, truth))
        R2 = p.beta**2 * (p.sigma + p.rho) ** 2 / (4 * (p.beta - 1))
        inside = ((att.cloud[:, 0] ** 2 + att.cloud[:, 1] ** 2 + (att.cloud[:, 2] - p.sigma - p.rho) ** 2) <= R2).mean()
        n, plan, rad = att.normals(x0b)
        print(f"  {grp(truth)} {split}: truth cloud inside trapping ball {inside:.4f}; local sheet at x_b: planarity "
              f"lambda3/lambda2 median {np.median(plan):.3g} (q90 {np.quantile(plan, 0.9):.3g}), radius median "
              f"{np.median(rad):.3g}")
        _GEO[(truth, split)] = dict(x_t=ds.x_true.values[:, 0], x_b=x0b, att=att, normal=n, plan=plan, p=p, R2=R2)
    return _GEO[(truth, split)]


def est_attractor(truth, model, rec):
    if (truth, model) not in _EST:
        cfg = json.loads(rec.attrs["config"])
        step, desc, _ = build_model(model, load_registry(), cfg.get("emulator_dir"))
        _EST[(truth, model)] = Attractor(attractor(model, step, truth))
    return _EST[(truth, model)]


# ---- diagnostics ---------------------------------------------------------------------------------------------------------
def offdiag(c):
    return np.array([c[i, j] for i, j in OFF])


def corr(v):
    v = v[np.isfinite(v).all(1)]
    return np.corrcoef(v.T) if v.shape[0] > 3 else np.full((3, 3), np.nan)


def cdist(a, b):
    return float(np.sqrt(np.mean((offdiag(a) - offdiag(b)) ** 2)))


def per_case(x0a, G, E, n):
    d, e = x0a - G["x_b"][:n], x0a - G["x_t"][:n]
    nrm = G["normal"][:n]
    dn = np.einsum("ni,ni->n", d, nrm)
    with np.errstate(invalid="ignore", divide="ignore"):
        nfrac = dn**2 / (d**2).sum(1)
    p = G["p"]
    ball = x0a[:, 0] ** 2 + x0a[:, 1] ** 2 + (x0a[:, 2] - p.sigma - p.rho) ** 2
    return d, e, {"n_frac": nfrac, "d_normal": np.abs(dn), "d_len": np.linalg.norm(d, axis=1),
                  "D_true": G["att"].dist(x0a), "D_est": E.dist(x0a),
                  "out_ball": np.where(np.isfinite(ball), (ball > G["R2"]).astype(float), np.nan)}


def run(scope, split):
    cases, probs = [], []
    for truth, model, con, _ in SCOPES[scope]:
        T = teacher(truth, model, con, split)
        if T is None:
            continue
        G = geometry(truth, split)
        E = est_attractor(truth, model, T)
        prob = f"{truth} {model.upper()} {con}"
        n = T.sizes["ic"]
        gap = np.abs(T.x0_iter.values[:, 0] - G["x_b"][:n]).max()
        assert gap < 1e-8, f"{prob}: teacher x^0 != stored first guess (max diff {gap})"
        B = np.array(json.loads(T.attrs["B_info"])["B"])
        refs = {"B": B / np.sqrt(np.outer(np.diag(B), np.diag(B))), "att. truth": G["att"].corr, "att. est.": E.corr,
                "truth inc.": corr(G["x_t"][:n] - G["x_b"][:n])}
        for name, c in refs.items():                                         # reference rows of 2a
            probs.append({"problem": prob, "row": name, "kind": "ref", **dict(zip(["inc_xy", "inc_xz", "inc_yz"],
                                                                                   offdiag(c)))})
        jT, xT = T.J_iter.values[:, -1], T.x0_a.values
        nan = np.full(n, np.nan)
        rows = [("first guess", G["x_b"][:n], nan), ("truth", G["x_t"][:n], nan), ("L-BFGS teacher", xT, jT)]
        for meth, lab in CLASSICAL:                  # other classical optimizers (exact adjoint, M8 lr), same cases
            h = sorted((RES / grp(truth) / "ref" / model).glob(f"bice_{con}_{PAT}_{meth}_lr*_{split}.nc"))
            if h:
                R = xr.load_dataset(h[0])
                rows.append((lab, R.x0_a.values, R.J_iter.values[:, -1]))
        for cell in SUMMARY_CELLS:
            p = RES / grp(truth) / f"{model}_{con}_{PAT}_{cell}_s0_{split}.nc"
            if p.exists():
                R = xr.load_dataset(p)
                rows.append((cell, R.x0_a.values, R.J_iter.values[:, -1]))
        c_err_teacher = corr((xT - G["x_t"][:n])[np.isfinite(jT)])
        for name, x0a, jf in rows:
            m = x0a.shape[0]
            ok = (np.isfinite(jf) | (name in ("first guess", "truth"))) & np.isfinite(x0a).all(1)
            d, e, pc = per_case(x0a, G, E, m)
            pc["d_teacher"] = np.linalg.norm(x0a - xT[:m], axis=1)              # distance to the teacher analysis
            with np.errstate(invalid="ignore"):
                pc["reached"] = np.where(np.isfinite(jf), (jf <= 1.01 * jT[:m]).astype(float), np.nan)
            cases.append(pd.DataFrame({"row": name, "problem": prob, "case": np.arange(m), "ok": ok, **pc}))
            if name == "first guess":
                rec = {"err": offdiag(corr(e[ok]))}
            else:
                ci, ce = corr(d[ok]), corr(e[ok]) if name != "truth" else np.full((3, 3), np.nan)
                rec = {"inc": offdiag(ci), "err": offdiag(ce), "inc_dB": cdist(ci, refs["B"]),
                       "inc_dAt": cdist(ci, refs["att. truth"]), "inc_dAe": cdist(ci, refs["att. est."]),
                       "inc_dTi": cdist(ci, refs["truth inc."]), "err_dT": cdist(ce, c_err_teacher),
                       "err_dB": cdist(ce, refs["B"]), "d_len": float(np.nanmean(pc["d_len"][ok]))}
            flat = {"problem": prob, "row": name, "kind": "method", "n_ok": int(ok.sum()), "n": m}
            for k, v in rec.items():
                if np.ndim(v):
                    flat.update({f"{k}_{s}": float(x) for s, x in zip(("xy", "xz", "yz"), v)})
                else:
                    flat[k] = v
            probs.append(flat)
    return pd.concat(cases, ignore_index=True), pd.DataFrame(probs)


# ---- tables --------------------------------------------------------------------------------------------------------------
def mp(a) -> str:
    """mean ± std over problems."""
    a = np.asarray(a, float)
    a = a[np.isfinite(a)]
    return "·" if a.size == 0 else f"{a.mean():.2f} ± {a.std():.2f}"


def ms(a) -> str:
    a = np.asarray(a, float)
    a = a[np.isfinite(a)]
    return "·" if a.size == 0 else f"{a.mean():.3g} ± {a.std():.2g} [{np.median(a):.2g}]"


def label(name):
    if name in CELLS:
        r, c = name.split("-")
        return f"**{r}-{({'Ca': 'C(a)', 'Cy': 'C(y)'}).get(c, c)}**"
    return f"**{name}**"


CLASSICAL = [("gd", "GD"), ("adagrad", "Adagrad"), ("adam", "Adam")]
ORDER = ["first guess", "truth", "L-BFGS teacher"] + [lab for _, lab in CLASSICAL] + SUMMARY_CELLS


def tables(cases, probs, n_prob):
    out = []
    g = probs[probs.kind == "ref"].groupby("row", sort=False)
    m = probs[probs.kind == "method"].groupby("row", sort=False)
    # 2a
    out += [f"## 2a — increment correlation d = x0_a − x_b (per problem, mean ± std over the {n_prob} problems)", "",
            "| row | ρ_xy | ρ_xz | ρ_yz | dist B | dist att. truth | dist att. est. | dist truth inc. | mean \\|d\\| |",
            "|---|---|---|---|---|---|---|---|---|"]
    for name, r in g:
        out.append(f"| *{name}* (reference) | " + " | ".join(mp(r[f"inc_{s}"]) for s in ("xy", "xz", "yz"))
                   + " | | | | | |")
    for name in ORDER:
        if name not in m.groups or name in ("first guess", "truth"):
            continue
        r = m.get_group(name)
        out.append(f"| {label(name)} | " + " | ".join(mp(r[f"inc_{s}"]) for s in ("xy", "xz", "yz")) + " | "
                   + " | ".join(mp(r[k]) for k in ("inc_dB", "inc_dAt", "inc_dAe", "inc_dTi", "d_len")) + " |")
    # 2b
    out += ["", f"## 2b — analysis error correlation e = x0_a − x_true (mean ± std over the {n_prob} problems)", "",
            "| row | ρ_xy | ρ_xz | ρ_yz | dist teacher errors | dist B |", "|---|---|---|---|---|---|"]
    for name in ORDER:
        if name not in m.groups or name == "truth":
            continue
        r = m.get_group(name)
        out.append(f"| {label(name)} | " + " | ".join(mp(r[f"err_{s}"]) for s in ("xy", "xz", "yz")) + " | "
                   + " | ".join(mp(r[k]) if k in r else "·" for k in ("err_dT", "err_dB")) + " |")
    # 2c + 4 (pooled cases)
    for title, cols in [("2c — local sheet split of the increment (truth attractor at x_b)",
                         [("n_frac", "n_frac = ⟨d, n⟩² / \\|d\\|²"), ("d_normal", "\\|⟨d, n⟩\\|"), ("d_len", "\\|d\\|")]),
                        ("4 — distance to the attractor at t0",
                         [("D_true", "D_true(x0_a)"), ("D_est", "D_est(x0_a)"), ("out_ball", "out ball"),
                          ("d_teacher", "\\|x0_a − x0_a(teacher)\\|"), ("reached", "J ≤ 1.01 J*_T")])]:
        out += ["", f"## {title}", "", "| row | " + " | ".join(h for _, h in cols) + " | cases |",
                "|---|" + "---|" * (len(cols) + 1)]
        for name in ORDER:
            c = cases[cases.row == name]
            if c.empty or (title.startswith("2c") and name == "first guess"):     # truth row = truth increment
                continue
            ok = c.ok.values
            div = f" ({int((~ok).sum())} diverged)" if (~ok).any() else ""
            show = "truth increment" if (title.startswith("2c") and name == "truth") else name
            out.append(f"| {label(show)} | " + " | ".join(ms(c[k].values[ok]) for k, _ in cols) + f" | {ok.size}{div} |")
    return out


# frameworks (model rectangle, src/dameta/dynamics/models.py): model SPECIFICATION = physical L63 models (Problem 1),
# good = F1 (mild, eps 0.03), bad = F2 (strong, eps 0.18); model APPROXIMATION = emulators (Problem 2), good = E1 / E2,
# bad = E1b / E2b (registry "BAD emulator"). In the OSSE the F models are the truth model -> perfect model (no error,
# no good / bad configuration; one reference group).
FRAMEWORKS = {"spec": ("model specification", ("f1", "f2")), "approx": ("model approximation", ("e1", "e2", "e1b", "e2b")),
              "spec_good": ("model specification — good (F1, mild)", ("f1",)),
              "spec_bad": ("model specification — bad (F2, strong)", ("f2",)),
              "approx_good": ("model approximation — good emulators (E1, E2)", ("e1", "e2")),
              "approx_bad": ("model approximation — bad emulators (E1b, E2b)", ("e1b", "e2b"))}
GROUPS = [("osse", "spec", "perfect model (no model error): analysis model = truth model (F1 | F1, F2 | F2), strong only"),
          ("osse", "approx_good", "good emulator of the truth model (E1 | F1 truth, E2 | F2 truth)"),
          ("osse", "approx_bad", "bad emulator of the truth model (E1b | F1 truth, E2b | F2 truth)"),
          ("ose", "spec_good", "mild misspecification: F1 (L63, wrong parameters, eps 0.03) vs the L1 truth"),
          ("ose", "spec_bad", "strong misspecification: F2 (L63, wrong parameters, eps 0.18) vs the L1 truth"),
          ("ose", "approx_good", "good emulators E1, E2 vs the L1 truth (approximation + misspecification of the "
                                 "emulator's teacher F1 / F2)"),
          ("ose", "approx_bad", "bad emulators E1b, E2b vs the L1 truth (approximation + teacher misspecification)")]


def select(scope, con, fw):
    return [p for p in SCOPES[scope] if (not con or p[2] == con) and (not fw or p[1] in FRAMEWORKS[fw][1])]


def report(scope, con, split, fw):
    """Markdown lines (tables under '##' headings) + per-problem / per-case frames for one scope x framework."""
    base = list(SCOPES[scope])
    sel = select(scope, con, fw)
    SCOPES[scope] = sel
    try:
        cases, probs = run(scope, split)
    finally:
        SCOPES[scope] = base
    n_prob = probs.problem.nunique()
    names = ", ".join(f"{t} {m.upper()} {c}" for t, m, c, _ in sel)
    head = f"{n_prob} problems ({names}); seed 0; teacher = strong-Wolfe L-BFGS; same cases in every row."
    return head, tables(cases, probs, n_prob), cases, probs


def main():
    scope = sys.argv[1] if len(sys.argv) > 1 else "osse"
    con = sys.argv[2] if len(sys.argv) > 2 and sys.argv[2] != "all" else ""
    split = sys.argv[3] if len(sys.argv) > 3 else "test"
    fw = sys.argv[4] if len(sys.argv) > 4 else ""           # a FRAMEWORKS key | frameworks (all GROUPS in one file)
    sfx = f"{OBS}{'_' + con if con else ''}{'' if split == 'test' else '_' + split}"
    if fw == "frameworks":                                   # scope argument ignored: the 7 GROUPS
        lines = [f"# M9 physical consistency of the analysed IC (t0) by framework and configuration — "
                 f"{OBS or '9 obs'}, {split}", "",
                 "Model specification = physical L63 models (good F1 mild / bad F2 strong); model approximation = "
                 "emulators (good E1, E2 / bad E1b, E2b); OSSE specification = perfect model. Definitions: docstring "
                 "of src/report_m9_phys.py.", ""]
        for sc, f, note in GROUPS:
            title = f"## {sc.upper()} — {'perfect model' if (sc, f) == ('osse', 'spec') else FRAMEWORKS[f][0]}"
            if not select(sc, con, f):
                lines += [title, "", f"{note}: no {con} problem.", ""]
                continue
            head, tab, _, probs = report(sc, con, split, f)
            lines += [title, "", f"{note}. {head}", ""]
            lines += [("#" + ln) if ln.startswith("## ") else ln for ln in tab] + [""]
            probs.to_csv(RES / f"m9_phys_{sc}{sfx}_{f}_problems.csv", index=False)
        out = RES / f"m9_phys_frameworks{sfx}.md"
        out.write_text("\n".join(lines) + "\n")
        print(f"-> {out}")
        return
    head, tab, cases, probs = report(scope, con, split, fw)
    title = f" — {FRAMEWORKS[fw][0]}" if fw else ""
    lines = [f"# M9 physical consistency of the analysed IC (t0) — {scope.upper()}{title}, {OBS or '9 obs'}, {split}",
             "", head + " Definitions: docstring of src/report_m9_phys.py.", ""] + tab + [""]
    tag = f"{scope}{sfx}{'_' + fw if fw else ''}"
    out = RES / f"m9_phys_{tag}.md"
    out.write_text("\n".join(lines) + "\n")
    probs.to_csv(RES / f"m9_phys_{tag}_problems.csv", index=False)
    cases.to_csv(RES / f"m9_phys_{tag}_cases.csv", index=False)
    print(f"-> {out}")


if __name__ == "__main__":
    main()
