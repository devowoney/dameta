"""
Attractor check of candidate emulators (pilot 2026-11-28: E2b = d1w6d1s5000 collapses onto one wing).

For each emulator file: free run from test ICs (spin-up discarded), x-z projection over the teacher's attractor
(grey), plus two wing statistics over `--n-ic` test ICs:
    frac_x>0   share of time with x > 0 (butterfly ~ 0.5, one wing -> 0 or 1)
    switches   number of wing changes (sign changes of x) per 10 TU (teacher as reference)

Usage (project root):
    python src/fig_emulator_attractor.py --teacher f2 --files e2_d1w6d1s5000 e2_d1w5d1 e2_d3w6d1 e2_d1w6d1 \
        e2_d1w6d1s3000 --tag _e2cand
Outputs: tmp/figs/m8emu_attr{tag}.png, tmp/results/models/attractor{tag}.md
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dameta.dynamics.emulator import L63Emulator  # noqa: E402
from dameta.dynamics.models import build_model, load_registry  # noqa: E402

torch.set_default_dtype(torch.float64)
ROOT = Path(__file__).resolve().parent.parent


@torch.no_grad()
def run(step, x, n):
    out = [x]
    for _ in range(n):
        x = step(x)
        out.append(x)
    return torch.stack(out, 1)


def wing_stats(traj, dt):
    """traj (n_ic, T, 3) -> per-IC frac x>0, wing switches per 10 TU."""
    s = np.sign(traj[..., 0])
    frac = (s > 0).mean(1)
    sw = (np.diff(s, axis=1) != 0).sum(1) / ((traj.shape[1] - 1) * dt) * 10
    return frac, sw


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", default="f2")
    ap.add_argument("--files", nargs="+", required=True, help="emulator files in tmp/emulators (no .pt)")
    ap.add_argument("--n-ic", type=int, default=50, help="test ICs for the wing statistics")
    ap.add_argument("--spinup", type=int, default=1000)
    ap.add_argument("--steps", type=int, default=10000, help="plotted / analysed steps (100 TU)")
    ap.add_argument("--case", type=int, default=0, help="IC of the plotted run")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()

    reg = load_registry()
    ds = xr.load_dataset(ROOT / "tmp/data/l63v2_test_seed42.nc")
    dt = float(ds.attrs["dt"])
    x0 = torch.tensor(ds.x_true.values[: a.n_ic, 0])
    models = {a.teacher.upper(): build_model(a.teacher, reg)[0]}
    for f in a.files:
        emu = L63Emulator.load(ROOT / "tmp/emulators" / f"{f}.pt")
        for q in emu.parameters():
            q.requires_grad_(False)
        models[f] = emu.step

    trajs, rows = {}, []
    for name, step in models.items():
        t = run(step, x0, a.spinup + a.steps)[:, a.spinup:].numpy()
        finite = np.isfinite(t).all((1, 2)) & (np.abs(t).max((1, 2)) < 100)
        frac, sw = wing_stats(t[finite], dt)
        one_wing = ((frac < 0.05) | (frac > 0.95)).mean()
        rows.append((name, int(finite.sum()), frac.mean(), frac.std(), one_wing, sw.mean(), sw.std()))
        trajs[name] = t[a.case]
        print(f"{name}: stable {finite.sum()}/{len(finite)}, frac x>0 {frac.mean():.2f} ± {frac.std():.2f}, "
              f"one-wing share {one_wing:.2f}, switches/10TU {sw.mean():.2f} ± {sw.std():.2f}", flush=True)

    out_md = ROOT / f"tmp/results/models/attractor{a.tag}.md"
    out_md.parent.mkdir(parents=True, exist_ok=True)
    with open(out_md, "w") as fh:
        fh.write(f"Attractor check, teacher {a.teacher.upper()}; {a.n_ic} test ICs, {a.steps * dt:g} TU after "
                 f"{a.spinup * dt:g} TU spin-up; stable = finite and |x| < 100.\n"
                 "one-wing share = fraction of ICs with frac x>0 < 0.05 or > 0.95.\n\n"
                 "| model | stable | frac x>0 (mean ± std) | one-wing share | wing switches / 10 TU (mean ± std) |\n"
                 "|---|---|---|---|---|\n")
        for r in rows:
            fh.write(f"| {r[0]} | {r[1]}/{a.n_ic} | {r[2]:.2f} ± {r[3]:.2f} | {r[4]:.2f} | {r[5]:.2f} ± {r[6]:.2f} |\n")
    print("saved", out_md)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    n = len(trajs)
    fig, axs = plt.subplots(1, n, figsize=(2.0 * n, 2.2), sharex=True, sharey=True)
    ref = trajs[a.teacher.upper()]
    for ax, (name, t) in zip(axs, trajs.items()):
        if name != a.teacher.upper():
            ax.plot(ref[:, 0], ref[:, 2], color="#c9c8c3", lw=0.25, rasterized=True)
        ax.plot(t[:, 0], t[:, 2], color="#7a5a10" if name != a.teacher.upper() else "#184f95", lw=0.25,
                rasterized=True)
        ax.set_title(name, fontsize=7)
        ax.set_xlabel("x", fontsize=7)
        ax.tick_params(labelsize=6)
    axs[0].set_ylabel("z", fontsize=7)
    fig.suptitle(f"x–z, {a.steps * dt:g}-TU free run from test case {a.case}; grey: {a.teacher.upper()}", fontsize=7)
    fig.tight_layout()
    out_png = ROOT / f"tmp/figs/m8emu_attr{a.tag}.png"
    fig.savefig(out_png, dpi=200)
    print("saved", out_png)


if __name__ == "__main__":
    main()
