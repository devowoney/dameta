"""
M9 tables (branch m9-meta-4dv; registry src/dameta/meta/m9_grid.py; runs src/scripts/m9_lists.py). Before any run it
prints the EXPECTED tables ("·" = pending); afterwards it fills them from the records. Split: test (200 cases).

Per scope (osse = generated truth F1 / F2, family only; ose = real truth L1) and problem (truth, model, scheme):
  MAIN TABLE  learned UPDATE rule: rows SO / SR / UO / UR (pilot's 2 x 2), columns = learner input A..E
              (OSE: SR is trained on the L1 truth -> flagged "cheating")
  LG TABLE    (deferred) learned GRADIENT + classical step rule: rows EX / SLG-G / SLG-L / ULG-G / ULG-L, columns
              GD / Adagrad / L-BFGS
  HIERARCHY   frozen learner of model A applied with model B on the same data: rows = cells, columns = B's own
              learner and each transferred one (osse: within family; ose: across families)
Metrics, mean ± std over cases (meta: cases x available seeds pooled; first table = seed 0 only):
    ic     IC error |x0_a - x_true(0)|_2 (sol_deg)          fc1   forecast RMSE 1 TU after the window, estimation model
    cost   model runs until J <= 1.01 J*, J* = final J of the classical strong-Wolfe L-BFGS of the same model and
           case; g = gradients (forward + adjoint, line search incl.), f = forward runs only; [fraction reached]

Usage (project root):  python src/report_m9.py [osse|ose]   -> tmp/results/m9/m9_table_<scope><OBS>.md (OBS = _o40: 5 obs)
"""

import sys
from pathlib import Path

import numpy as np
import xarray as xr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "src/scripts"))
from dameta.meta.m9_grid import (ACTIVE_CELLS, CELLS, COLUMNS, DEFERRED_COLUMNS, LG_LEARNERS, LG_ROWS,  # noqa: E402
                                 LG_STEPS, ROWS)
from m9_lists import OBS, PAT, REF_METHODS, SCOPES, SEEDS, SPLIT, TRANSFER, grp  # noqa: E402

REF_NAMES = {"gd": "GD", "adagrad": "Adagrad", "adam": "Adam", "lbfgs_wolfe": "L-BFGS (teacher)"}

RES = ROOT / "tmp/results/m9"
# pilot 2026-12-01: column E (L-BFGS memory input) shown next to A-D; only SO-E was launched (SR/UO/UR-E: "not run")
MAIN_COLS = {**COLUMNS, **DEFERRED_COLUMNS}
E_RUN = ("SO",)


def _missing(r, c):
    return "not run" if c in DEFERRED_COLUMNS and r not in E_RUN else "·"
METRICS = {"ic": "IC error |x₀ᵃ − x₀ᵗʳᵘᵉ|", "fc1": "forecast RMSE at 1 TU (estimation model)",
           "cost": "model runs to J ≤ 1.01 J* (g = gradients, f = forward runs) [reached]"}
FWD_VARIANTS = ("student_free", "greedy", "supervised", "learned_grad")     # adjoint-free at inference


def ms(a) -> str:
    a = np.asarray(a, float)
    a = a[np.isfinite(a)]
    return "·" if a.size == 0 else f"{a.mean():.3g} ± {a.std():.2g}"


def to_target(ds, j_star, variant):
    """Per-case model runs until J <= 1.01 J* (NaN = not reached) and its unit."""
    if variant in FWD_VARIANTS and "n_grad_evals" in ds and int(ds.n_grad_evals.max()) > 0:
        variant = "gradient-input greedy"           # grid v2: student_free / greedy with grad input = gradient units
    hit = ds.J_iter.values <= 1.01 * j_star[:, None]
    k = np.where(hit.any(1), hit.argmax(1), -1)
    if "fwd_cum" in ds:
        cum, unit = ds.fwd_cum.values, "f"
    elif "grad_cum" in ds:
        cum, unit = ds.grad_cum.values, "f" if variant in FWD_VARIANTS else "g"
    else:                                    # one model run per iteration: forward (greedy-type) or gradient (GD, ..)
        cum, unit = np.arange(ds.J_iter.shape[1])[None].repeat(len(k), 0) + 1.0, \
            "f" if variant in FWD_VARIANTS else "g"
    rows = np.arange(len(k))
    return np.where(k >= 0, cum[rows, np.minimum(np.maximum(k, 0), cum.shape[1] - 1)], np.nan), unit


def load(path: Path):
    return xr.load_dataset(path) if path.exists() else None


def ref_record(truth, model, con, method):
    hits = sorted((RES / grp(truth) / "ref" / model).glob(f"bice_{con}_{PAT}_{method}_lr*_{SPLIT}.nc"))
    return load(hits[0]) if hits else None


def summary(recs, j_star, variant) -> dict:
    recs = [r for r in recs if r is not None]
    if not recs:
        return {}
    # divergence = non-finite final J (the record's `diverged` flag only tests a finite control: an eta blow-up to
    # 1e152 passes it, 2026-12-01); statistics are over the non-diverged cases and the count is shown
    jf = np.concatenate([r.J_iter.values[:, -1] for r in recs])
    ok = np.isfinite(jf)
    div = "" if ok.all() else f" (div {int((~ok).sum())}/{ok.size})"
    out = {"ic": ms(np.concatenate([r.sol_deg.values for r in recs])[ok]) + div,
           "fc1": ms(np.concatenate([r.rmse_fc.sel(lead=100).values for r in recs])[ok]) + div, "cost": "·"}
    if j_star is not None:
        cs = [to_target(r, j_star, variant) for r in recs]
        c = np.concatenate([x for x, _ in cs])
        out["cost"] = (f"{ms(c)} {cs[0][1]} [{np.isfinite(c).mean():.2f}]" if np.isfinite(c).any()
                       else f"not reached [0.00]")             # no case reached 1.01 J* (not pending)
    return out


def header(cols) -> list:
    cols = list(cols)
    return ["| row | " + " | ".join(cols) + " |", "|---|" + "---|" * len(cols)]


def stem(truth, model, con):
    return RES / grp(truth) / f"{model}_{con}_{PAT}"


def j_star_of(truth, model, con):
    lb = ref_record(truth, model, con, "lbfgs_wolfe")
    return lb, (None if lb is None else lb.J_iter.values[:, -1])


def meta_summaries(truth, model, con, src: str = "") -> dict:
    """Cell / LG summaries of model's records; src = '_from<A>' for a transferred learner."""
    _, j_star = j_star_of(truth, model, con)
    st = stem(truth, model, con)
    out = {cell: summary([load(Path(f"{st}_{cell}_s{s}{src}_{SPLIT}.nc")) for s in SEEDS], j_star, v)
           for cell, (v, _, _, _) in CELLS.items()}
    for lrn, (v, _) in LG_LEARNERS.items():
        for m in LG_STEPS:
            out[f"{lrn}/{m}"] = summary([load(Path(f"{st}_{lrn}_s{s}_{m}{src}_{SPLIT}.nc")) for s in SEEDS], j_star, v)
    return out


def problem_tables(truth, model, con) -> list:
    lb, j_star = j_star_of(truth, model, con)
    fg = {} if lb is None else {"ic": ms(lb.rmse_x0_b.values * np.sqrt(3.0)),       # RMS per component -> 2-norm
                                "fc1": ms(lb.rmse_fc_b.sel(lead=100)), "cost": "0"}
    meta = meta_summaries(truth, model, con)
    ex = {m: summary([ref_record(truth, model, con, m)], j_star, m) for m in REF_METHODS}
    what = f"truth {truth}, model {model.upper()}, {con}, {PAT}, {SPLIT}"
    lines = [f"### {what}", ""]
    refs = [("first guess", fg)] + [(f"classical {REF_NAMES[m]}", ex[m]) for m in REF_METHODS]
    for metric, title in METRICS.items():
        lines += [f"**Main — {title}**", ""] + header(f"{c}: {d}" for c, d in MAIN_COLS.items())
        for name, d in refs:
            lines.append(f"| {name} | {d.get(metric, '·')} |" + " |" * (len(MAIN_COLS) - 1))
        for r in ROWS:
            flag = " (cheating: L1 truth)" if r == "SR" and truth == "L1" else ""
            lines.append(f"| {r}{flag} | " + " | ".join(meta[f"{r}-{c}"].get(metric, _missing(r, c))
                                                         for c in MAIN_COLS) + " |")
        lines += ["", f"**LG (deferred: after the main table) — {title}**", ""] + header(LG_STEPS.values())
        lines.append("| EX | " + " | ".join(ex[m].get(metric, "·") for m in LG_STEPS) + " |")
        for r in LG_ROWS:
            if r == "EX":
                continue
            vals = [meta[f"{r}/{m}"].get(metric, "·") if r in LG_LEARNERS else "to implement" for m in LG_STEPS]
            lines.append(f"| {r} | " + " | ".join(vals) + " |")
        lines.append("")
    return lines


def transfer_tables(scope) -> list:
    targets = {}
    for truth, a, b, con in TRANSFER[scope]:
        targets.setdefault((truth, b, con), []).append(a)
    lines = ["## Hierarchy (DEFERRED: cells selected after the inference results) — frozen learner of model A "
             "applied with model B (same truth, data, scheme)", ""]
    for (truth, b, con), sources in targets.items():
        own = meta_summaries(truth, b, con)
        tr = {a: meta_summaries(truth, b, con, f"_from{a}") for a in sources}
        keys = ACTIVE_CELLS                 # selected cells only appear once their transfer runs exist
        lines += [f"### target {b.upper()} ← sources {', '.join(a.upper() for a in sources)} — truth {truth}, {con}, "
                  f"{PAT}, {SPLIT}", ""]
        for metric, title in METRICS.items():
            cols = [f"own ({b.upper()})"] + [f"from {a.upper()}" for a in sources]
            lines += [f"**{title}**", ""] + header(cols)
            for k in keys:
                lines.append(f"| {k} | {own[k].get(metric, '·')} | "
                             + " | ".join(tr[a][k].get(metric, "·") for a in sources) + " |")
            lines.append("")
    return lines


def cell_map() -> list:
    lines = ["## Main table — learned update rule (meta module outputs the update)", "",
             "**Cell map** — variant (origin) · inference cost per analysis", ""]
    lines += header(f"{c}: {d}" for c, d in COLUMNS.items())
    for r, desc in ROWS.items():
        cells = [f"`{CELLS[f'{r}-{c}'][0]}` ({CELLS[f'{r}-{c}'][3]}) · {CELLS[f'{r}-{c}'][2]}" for c in COLUMNS]
        lines.append(f"| **{r}** {desc} | " + " | ".join(cells) + " |")
    lines += ["", "Deferred column (further step, like the LG table): "
              + "; ".join(f"{c}: {d}" for c, d in DEFERRED_COLUMNS.items()) + "."]
    lines += ["", "## LG table — learned gradient, DEFERRED until the main table is finished",
              "", "Meta module outputs ĝ ≈ ∇J (learned adjoint); a classical step rule makes the update: "
              "x^{k+1} = x^k − step(ĝ^k), GD lr ĝ; Adagrad; L-BFGS α_k H_k ĝ (H from (s, Δĝ) pairs, Wolfe line "
              "search on J of the forward run). 2 × 2 = supervision (SLG / ULG) × target (G global gradient / L local "
              "adjoint: one-interval tangent-linear action Aᵢᵀλ + exact adjoint recursion). lr = M8 per-model "
              "selection; learner trained once per seed, applied frozen with every step rule. Cost: EX in gradients "
              "(g), LG in forward runs (f, no adjoint).", ""]
    lines += header(LG_STEPS.values())
    for r, desc in LG_ROWS.items():
        st = "reference (run with the main table)" if r == "EX" else \
            ("deferred" if r in LG_LEARNERS else "to implement, deferred")
        lines.append(f"| **{r}** {desc} | " + " | ".join(st for _ in LG_STEPS) + " |")
    return lines + [""]


def main():
    scope = sys.argv[1] if len(sys.argv) > 1 else "osse"
    intro = {"osse": "OSSE — truth = data generated by F1 / F2; family only (F strong only: perfect model). SR is "
                     "trained on the generated truth.",
             "ose": "OSE — truth = L1 (real system). SR is trained on the L1 truth (cheating, flagged); every other "
                    "row uses the truth only in the metrics."}[scope]
    obs = {"_o40": "5 obs (every 40 steps: t = 0, 40, 80, 120, 160)", "": "9 obs (every 20 steps)"}.get(OBS, OBS)
    lines = [f"# M9 meta-learning tables — {scope.upper()}, {obs}", "", intro, "",
             "Teacher = strong-Wolfe L-BFGS (lr 1). Learners trained per (truth, model, scheme) on the 1000 train "
             "ICs, best epoch on val, input standardised by the train first guesses; one training seed (seed 0; "
             "seeds 1-2 later for selected cells); test = 200 cases. "
             "· = pending.", ""]
    lines += cell_map() + ["## Tables per problem", ""]
    for truth, model, con, _ in SCOPES[scope]:
        lines += problem_tables(truth, model, con)
    lines += transfer_tables(scope)
    RES.mkdir(parents=True, exist_ok=True)
    out = RES / f"m9_table_{scope}{OBS}.md"
    out.write_text("\n".join(lines) + "\n")
    print(f"-> {out}")


if __name__ == "__main__":
    main()
