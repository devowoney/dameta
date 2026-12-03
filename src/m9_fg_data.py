"""
M9 first-guess redesign (pilot 2026-12-02): the first guess must NOT be a truth-model forecast of the true state
(that made x0_b = x_true(t0 - 5) exactly, so the true x0 was a fixed 5-step map of x0_b: SR shortcut). New shared
first guess per truth = the forecast of an IMPERFECT model from the true past state, same lag / timing error:

    truth L1 -> F1 forecast     truth F1 -> E1 forecast     truth F2 -> E2 forecast
    x0_b = M_bg^50(x_true(t0 - 55)), used as the state at t0 (tau_b 50 = 0.5 TU, time_shift 5), shared by every
    estimation model of that truth; static B re-estimated (src/estimate_b.py, truth-free innovations at t0).

Writes new data folders (the old ones stay untouched): <ddir>_fg = truth / obs files copied from <ddir> (5 obs,
_o40), l63v2_<split>_seed42_bg_<bg>.nc, static_B_seed42.json. Q is re-tuned afterwards (m9_lists.py qtune + select_q.py).

Usage (project root):  python src/m9_fg_data.py [--suffix _o40]
"""

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
import xarray as xr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from dameta.data.background import lagged_background  # noqa: E402
from dameta.dynamics.models import build_model, load_registry  # noqa: E402

FG = {"data": "f1", "data_tF1": "e1", "data_tF2": "e2"}      # truth data folder -> first-guess model
SPLITS = ("train", "val", "test", "test_ood")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suffix", default="_o40")
    a = ap.parse_args()
    torch.set_default_dtype(torch.float64)
    reg = load_registry()
    for d, bg in FG.items():
        src, dst = ROOT / f"tmp/{d}{a.suffix}", ROOT / f"tmp/{d}{a.suffix}_fg"
        dst.mkdir(parents=True, exist_ok=True)
        ref = xr.load_dataset(next(src.glob("l63v2_train_seed42_bg_*.nc")))      # lag / timing of the old first guess
        lags, tau, shift = [int(x) for x in ref.lag_steps.values], int(ref.attrs["tau_b"]), int(ref.attrs["time_shift"])
        floor = float(ref.attrs["floor"])
        step, desc, _ = build_model(bg, reg, str(ROOT / "tmp/emulators"))
        for sp in SPLITS:
            f = src / f"l63v2_{sp}_seed42.nc"
            if not f.exists():
                continue
            shutil.copy2(f, dst / f.name)
            ds = xr.load_dataset(f)
            with torch.no_grad():
                b = lagged_background(ds, step, bg, lags, tau, floor, desc, shift)
            b.to_netcdf(dst / f"l63v2_{sp}_seed42_bg_{bg}.nc")
            xt = ds.x_true.values[:, 0]
            past = ds.x_true_past.values[:, shift]
            e0 = np.linalg.norm(b.x0_b.values - xt, axis=1)
            es = np.linalg.norm(b.x0_b.values - past, axis=1)
            print(f"{dst.relative_to(ROOT)} {sp}: bg {bg} ({desc}) | |x_b - x_true(t0)| mean {e0.mean():.2f} "
                  f"median {np.median(e0):.2f} | |x_b - x_true(t0-{shift})| mean {es.mean():.2f} min {es.min():.3f}")
        subprocess.run([sys.executable, str(ROOT / "src/estimate_b.py"), "--data-dir", str(dst.relative_to(ROOT)),
                        "--models", bg], check=True, cwd=ROOT)


if __name__ == "__main__":
    main()
