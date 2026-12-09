"""
M10 emulators of the coupled L63 (model rectangle E1 / E2 good, E1b / E2b bad) and the model-quality table.

    python src/cl63_emulators.py train <teacher f1|f2> <n_traj> <width> <depth> <steps>   # one screen candidate
    python src/cl63_emulators.py select                                                   # pick + quality table

Screen candidate file: tmp/emulators_cl63/<teacher>_n<n_traj>w<width>d<depth>s<steps>.pt (teacher trajectories of 2000
steps = 20 TU from the first n_traj TRAIN true initial states; validation on 20 val states).

Quality (same definitions as the L63 rectangle, README §1), from the 200 VAL true states x_true(t0), / sigma_o (= 2):
    m = RMS error over steps 1..20 (0.2 TU) against the reference run from the same state
    w = RMS error over the 160-step window, per case, reported mean ± std over cases
    m_fast / m_slow: the same on the fast (x, y, z) / slow (X, Y, Z) components
Reference: L1 for F1 / F2; the teacher F for an emulator (and L1 in the "vs L1" columns).
Stability: 100 val states integrated 20 TU (2000 steps): finite and |u| < 1e3; attractor kept: per-variable std of the
last 10 TU within 30 % of the teacher's.
Selection rule (m7, decisions.md): over the stable candidates, ONE setting per role used for both teachers;
    good = setting minimising sum_teachers |log(m_vs_teacher / m(F1 vs L1))|
    bad  = setting minimising sum_teachers |log(m_vs_teacher / (3 m_good))|
-> tmp/emulators_cl63/selected.json, tmp/results/m10/emulator_screen.md, tmp/results/m10/model_quality.md
"""

import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from dameta.coupled.cl63 import CL63Model, rollout_nograd  # noqa: E402
from dameta.coupled.da import EMU_DIR, load_split, model_params  # noqa: E402
from dameta.coupled.emulator import CEmulator, EmuConfig, EmuTrainConfig, train_emulator  # noqa: E402

SIG_O = 2.0
OUT = ROOT / "tmp/results/m10"
SCREEN = [(n, w, 1, s) for n in (1, 10) for w in (8, 16, 32) for s in (3000, 10000)] + [(10, 64, 2, 20000)]
# extension at the bad edge (2026-12-07: width 16 distorts the attractor, width 32 is < 2x the good m)
SCREEN += [(n, w, 1, s) for n in (1, 10) for (w, s) in ((24, 3000), (24, 10000), (32, 1000), (32, 1500))]


def tag(teacher, n, w, d, s):
    return f"{teacher}_n{n}w{w}d{d}s{s}"


def train(teacher, n, w, d, s):
    torch.set_default_dtype(torch.float64)
    EMU_DIR.mkdir(parents=True, exist_ok=True)
    x0_tr = torch.tensor(load_split("train").x_true.values[:int(n), 0])
    x0_va = torch.tensor(load_split("val").x_true.values[:20, 0])
    step = CL63Model(model_params(teacher)).step
    emu, rec = train_emulator(step, x0_tr, x0_va, 2000, EmuConfig(width=int(w), depth=int(d)),
                              EmuTrainConfig(steps=int(s)))
    emu.save(EMU_DIR / f"{tag(teacher, n, w, d, s)}.pt", {"teacher": teacher, "n_traj": int(n), **rec})
    print("saved", tag(teacher, n, w, d, s), "best val", rec["best_val_rmse"])


@torch.no_grad()
def errors(step, ref_step, x0):
    """m (total, fast, slow) and w per case, / sigma_o."""
    a, b = rollout_nograd(step, x0, 160), rollout_nograd(ref_step, x0, 160)
    e2 = (a - b) ** 2
    out = {"m": float(e2[:, 1:21].mean().sqrt()) / SIG_O, "m_fast": float(e2[:, 1:21, :3].mean().sqrt()) / SIG_O,
           "m_slow": float(e2[:, 1:21, 3:].mean().sqrt()) / SIG_O}
    w = e2[:, 1:].mean((1, 2)).sqrt() / SIG_O
    w = torch.nan_to_num(w, nan=float("inf"))
    out.update({"w_mean": float(w.mean()), "w_std": float(w.std()), "w_fast": float(e2[:, 1:, :3].mean().sqrt()) / SIG_O,
                "w_slow": float(e2[:, 1:, 3:].mean().sqrt()) / SIG_O})
    return out


@torch.no_grad()
def stability(step, ref_step, x0):
    a = rollout_nograd(step, x0, 2000, every=10)
    ok = bool(torch.isfinite(a).all()) and float(a.abs().max()) < 1e3
    if not ok:
        return {"stable": False, "std_ratio_max": float("nan")}
    r = rollout_nograd(ref_step, x0, 2000, every=10)
    sa, sr = a[:, 100:].reshape(-1, 6).std(0), r[:, 100:].reshape(-1, 6).std(0)
    dev = float((sa / sr - 1).abs().max())
    return {"stable": dev <= 0.3, "std_ratio_max": dev}


def select():
    torch.set_default_dtype(torch.float64)
    OUT.mkdir(parents=True, exist_ok=True)
    x0 = torch.tensor(load_split("val").x_true.values[:, 0])
    l1 = CL63Model(model_params("l1")).step
    teach = {t: CL63Model(model_params(t)).step for t in ("f1", "f2")}
    m_f1 = errors(teach["f1"], l1, x0)["m"]
    rows = {}
    for (n, w, d, s) in SCREEN:
        for t in teach:
            f = EMU_DIR / f"{tag(t, n, w, d, s)}.pt"
            if not f.exists():
                continue
            emu = CEmulator.load(f)
            rows[(t, n, w, d, s)] = {**errors(emu.step, teach[t], x0), **stability(emu.step, teach[t], x0[:100])}
    md = ["# M10 emulator screen (val, 200 cases; m, w / sigma_o vs the teacher)", "",
          f"target good m = m(F1 vs L1) = {m_f1:.3f}", "",
          "| teacher | n_traj | width x depth | steps | m | m_fast | m_slow | w mean ± std | stable | max std dev |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for (t, n, w, d, s), r in rows.items():
        md.append(f"| {t.upper()} | {n} | {w}x{d} | {s} | {r['m']:.3f} | {r['m_fast']:.3f} | {r['m_slow']:.3f} | "
                  f"{r['w_mean']:.2f} ± {r['w_std']:.2f} | {r['stable']} | {r['std_ratio_max']:.2f} |")
    settings = sorted({k[1:] for k in rows if all((t,) + k[1:] in rows and rows[(t,) + k[1:]]["stable"]
                                                  for t in teach)})

    def score(st, target):
        return sum(abs(np.log(rows[(t,) + st]["m"] / target)) for t in teach)

    good = min(settings, key=lambda st: score(st, m_f1))
    m_good = np.mean([rows[(t,) + good]["m"] for t in teach])
    bad = min([st for st in settings if st != good], key=lambda st: score(st, 3 * m_good))
    sel = {"e1": tag("f1", *good), "e2": tag("f2", *good), "e1b": tag("f1", *bad), "e2b": tag("f2", *bad),
           "rule": "good: m ~ m(F1 vs L1); bad: m ~ 3 m_good; one setting per role, stable", "m_f1": m_f1}
    (EMU_DIR / "selected.json").write_text(json.dumps(sel, indent=1))
    md += ["", f"selected: good = {good} -> {sel['e1']}, {sel['e2']}; bad = {bad} -> {sel['e1b']}, {sel['e2b']}"]
    (OUT / "emulator_screen.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    quality(sel, x0)


def quality(sel, x0):
    """Model-rectangle quality table (as README §1)."""
    l1 = CL63Model(model_params("l1")).step
    steps = {k: CL63Model(model_params(k)).step for k in ("l1", "f1", "f2")}
    for k in ("e1", "e2", "e1b", "e2b"):
        steps[k] = CEmulator.load(EMU_DIR / f"{sel[k]}.pt").step
    ref = {"f1": "l1", "f2": "l1", "e1": "f1", "e2": "f2", "e1b": "f1", "e2b": "f2"}
    md = ["# M10 model rectangle (coupled L63) — model quality (val, 200 cases, / sigma_o = 2)", "",
          "m = RMS error over 20 steps from the true state; w = RMS error over the 1.6-TU window (mean ± std); "
          "fast / slow = (x, y, z) / (X, Y, Z).", "",
          "| model | ref | m vs ref | w vs ref | m vs L1 | m fast / slow vs L1 | w vs L1 | w fast / slow vs L1 |",
          "|---|---|---|---|---|---|---|---|"]
    for k, r in ref.items():
        a, b = errors(steps[k], steps[r], x0), errors(steps[k], l1, x0)
        md.append(f"| {k.upper()} | {r.upper()} | {a['m']:.3f} | {a['w_mean']:.2f} ± {a['w_std']:.2f} | {b['m']:.3f} | "
                  f"{b['m_fast']:.3f} / {b['m_slow']:.3f} | {b['w_mean']:.2f} ± {b['w_std']:.2f} | "
                  f"{b['w_fast']:.2f} / {b['w_slow']:.2f} |")
    (OUT / "model_quality.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    if sys.argv[1] == "train":
        train(sys.argv[2], *map(int, sys.argv[3:7]))
    else:
        select()
