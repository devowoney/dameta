"""
M9 grid v4 (pilot 2026-12-07): NEW model-selection split "sel" (200 cases) for the Table-2 choice of the best meta
learner, disjoint from val (which already selects each learner's best epoch) and from test.

Same pipeline as the existing _o40_fg data, for each truth:
    truth L1 (tmp/data)    -> first guess F1     truth F1 (tmp/data_tF1) -> E1     truth F2 (tmp/data_tF2) -> E2
  1. truth + observations: generate_split_v2(200, "sel", seed 42) with the gen_data_v2.yaml data block and the truth
     model of that folder (L1: the l63 block; F1 / F2: registry theta, as gen_data_v2 truth_model=f1 / f2);
     own SeedSequence stream (SPLITS[4]), in-distribution region (r_xy >= ood_r_out) like val / test.
  2. observations subsampled every 2nd time (make_obs_gap --k 2: t_obs 0, 40, ..., 160).
  3. first guess: lagged_background of the first-guess model with the lag / tau_b / time_shift / floor of the train
     first-guess file (as src/m9_fg_data.py).
Static B and Q are NOT re-estimated (train-based static_B_seed42.json / q_chi2_seed42.json of the folder are used).
Only l63v2_sel_seed42.nc and l63v2_sel_seed42_bg_<fg>.nc are written into tmp/<ddir>_o40_fg; nothing else is touched.
Checks: the attributes / sizes of the new file match the val file of the same folder (except split / seeds).

Usage (project root, HPC):  python src/m9_sel_data.py [--n 200] [--suffix _o40_fg]
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import xarray as xr
from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from dameta.data.background import lagged_background  # noqa: E402
from dameta.data.generate_v2 import DataConfigV2, generate_split_v2  # noqa: E402
from dameta.dynamics import L63Params  # noqa: E402
from dameta.dynamics.models import build_model, load_registry, model_params  # noqa: E402

TRUTH = {"data": None, "data_tF1": "f1", "data_tF2": "f2"}   # folder -> truth registry model (None = l63 block)
FG = {"data": "f1", "data_tF1": "e1", "data_tF2": "e2"}      # folder -> first-guess model (src/m9_fg_data.py)
GAP = 2                                                      # make_obs_gap --k 2
SPLIT, SEED = "sel", 42


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--suffix", default="_o40_fg")
    a = ap.parse_args()
    torch.set_default_dtype(torch.float64)
    gcfg = OmegaConf.load(ROOT / "src/configs/gen_data_v2.yaml")
    dcfg = DataConfigV2(**gcfg.data)
    reg = load_registry()
    for d, tm in TRUTH.items():
        dst = ROOT / f"tmp/{d}{a.suffix}"
        out, bout = dst / f"l63v2_{SPLIT}_seed{SEED}.nc", dst / f"l63v2_{SPLIT}_seed{SEED}_bg_{FG[d]}.nc"
        if out.exists() or bout.exists():
            raise FileExistsError(f"{out} or {bout} exists: remove it first (no silent overwrite)")
        params = L63Params(**gcfg.l63) if tm is None else model_params(tm, reg)
        ds = generate_split_v2(a.n, SPLIT, SEED, dcfg, params)
        old = int(ds.attrs["obs_every"])                           # 2. observation gap (as make_obs_gap.py)
        ds = ds.isel(t_obs=slice(0, None, GAP))
        ds.attrs["obs_every"] = old * GAP
        ds.attrs["description"] += f"; obs subsampled every {GAP} (obs_every {old} -> {old * GAP})"
        val = xr.load_dataset(dst / f"l63v2_val_seed{SEED}.nc")   # consistency with the existing val split
        for k in ("sigma", "rho", "beta", "dt", "window", "forecast", "obs_every", "sigma_o2", "history", "region"):
            assert ds.attrs[k] == val.attrs[k] or np.isclose(ds.attrs[k], val.attrs[k]), (d, k, ds.attrs[k], val.attrs[k])
        assert {k: v for k, v in ds.sizes.items() if k != "ic"} == {k: v for k, v in val.sizes.items() if k != "ic"}
        assert (ds.t_obs.values == val.t_obs.values).all()
        ref = xr.load_dataset(dst / f"l63v2_train_seed{SEED}_bg_{FG[d]}.nc")   # 3. first guess (as m9_fg_data.py)
        lags, tau, shift = [int(x) for x in ref.lag_steps.values], int(ref.attrs["tau_b"]), int(ref.attrs["time_shift"])
        step, desc, _ = build_model(FG[d], reg, str(ROOT / "tmp/emulators"))
        with torch.no_grad():
            b = lagged_background(ds, step, FG[d], lags, tau, float(ref.attrs["floor"]), desc, shift)
        ds.to_netcdf(out)
        b.to_netcdf(bout)
        e0 = np.linalg.norm(b.x0_b.values - ds.x_true.values[:, 0], axis=1)
        vb = xr.load_dataset(dst / f"l63v2_val_seed{SEED}_bg_{FG[d]}.nc")
        ev = np.linalg.norm(vb.x0_b.values - val.x_true.values[:, 0], axis=1)
        print(f"{out.relative_to(ROOT)}: {a.n} cases, split_seed {ds.attrs['split_seed']} (val {val.attrs['split_seed']}) "
              f"| |x_b - x_true(t0)| mean {e0.mean():.2f} median {np.median(e0):.2f} (val {ev.mean():.2f} / "
              f"{np.median(ev):.2f})")


if __name__ == "__main__":
    main()
