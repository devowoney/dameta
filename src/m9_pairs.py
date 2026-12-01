"""
M9: teacher pairs of one problem (truth data dir x model x constraint x pattern), computed ONCE before the grid so
that the cells sharing them (SO-*, UO-C/D/E: collect_delta_pairs) and their seeds read one cache instead of racing to
write it. Teacher = cfg.method / cfg.lr (strong-Wolfe L-BFGS, lr 1), train split (cfg.train.n_train cases) and the
first cfg.train.n_val_pairs_ic val cases.

    python src/m9_pairs.py --config-name m9 model=f1 constraint=strong pattern=full \
        +pairs_cache=tmp/meta/m9/pairs/L1_f1_strong_full
"""

import logging
import sys
from pathlib import Path

import hydra
from omegaconf import DictConfig

sys.path.insert(0, str(Path(__file__).resolve().parent))

from dameta.meta.meta_b_direct import collect_delta_pairs  # noqa: E402
from run_meta_b import problem  # noqa: E402

log = logging.getLogger(__name__)


@hydra.main(version_base=None, config_path="configs", config_name="m9")
def main(cfg: DictConfig) -> None:
    import torch
    torch.set_default_dtype(torch.float64)
    prefix = str(cfg.pairs_cache)
    for split, n in (("train", cfg.train.n_train), ("val", cfg.train.n_val_pairs_ic)):
        pb = problem(cfg, split, n)
        p = collect_delta_pairs(pb.cost(), pb.x0_b, cfg.method, float(cfg.lr), int(cfg.max_iter), float(cfg.tol),
                                cache=f"{prefix}_{split}.pt")
        log.info("%s: %d teacher pairs from %d cases -> %s_%s.pt", split, len(p["k"]), pb.x0_b.shape[0], prefix, split)


if __name__ == "__main__":
    main()
