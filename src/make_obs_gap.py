"""
Sparser-observation copy of the M8-R data (pilot 2026-11-30): keep every k-th observation time of the existing data,
so obs_every 20 -> 20 k (k = 2: t_obs = 0, 40, ..., 160, 9 -> 5 obs). Same truth, same noise draws on the kept times,
same first guess, static B and chi2-tuned Q (files copied unchanged); only y_obs / obs_mask / t_obs and the
obs_every attribute change.

    python src/make_obs_gap.py --k 2 --suffix _o40     # tmp/data -> tmp/data_o40, tmp/data_tF{1,2} -> tmp/data_tF{1,2}_o40
"""

import argparse
import shutil
from pathlib import Path

import xarray as xr

ROOT = Path(__file__).resolve().parent.parent
SRC_DIRS = ("tmp/data", "tmp/data_tF1", "tmp/data_tF2")
COPY = ("static_B_seed42.json", "q_chi2_seed42.json", "hybrid_B_seed42.json")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=2)
    ap.add_argument("--suffix", default="_o40")
    a = ap.parse_args()
    for d in SRC_DIRS:
        src, dst = ROOT / d, ROOT / (d + a.suffix)
        dst.mkdir(parents=True, exist_ok=True)
        for f in sorted(src.glob("l63v2_*_seed42.nc")):              # truth + obs files
            ds = xr.load_dataset(f)
            old = int(ds.attrs["obs_every"])
            ds = ds.isel(t_obs=slice(0, None, a.k))
            ds.attrs["obs_every"] = old * a.k
            assert int(ds.t_obs[-1]) == int(ds.attrs["window"]), "last obs must stay at the window end"
            assert (ds.t_obs.values == range(0, int(ds.attrs["window"]) + 1, old * a.k)).all()
            ds.attrs["description"] += f"; obs subsampled every {a.k} (obs_every {old} -> {old * a.k})"
            ds.to_netcdf(dst / f.name)
            print(f"{f.relative_to(ROOT)} -> {(dst / f.name).relative_to(ROOT)}: t_obs {ds.t_obs.values.tolist()}")
        for f in list(src.glob("l63v2_*_bg_*.nc")) + [src / n for n in COPY if (src / n).exists()]:
            shutil.copy2(f, dst / f.name)                            # first guess, B, Q unchanged
    print("done")


if __name__ == "__main__":
    main()
