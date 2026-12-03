"""
M9 row "supervised student optimizer", input column WITHOUT gradient (2026-11-30, pilot: full factorial of the meta
grid). The supervised student with a gradient is delta_exact (meta_b_direct.py), whose output law is built on the
gradient (Delta_hat = -RMS(g) u); without a gradient there is no such scale, so this learner uses the free update of
the greedy / rollout cells, in state units:

    input:   x_std = (x^k - mean) / std, emb(k) [, obs: case observations y standardised and masked + mask]
    output:  Delta_hat = -step_scale * ctrl_std * U_theta(...)          (|U| <= output_scale; zero-initialised head)
    target:  the teacher update Delta_t = x^{k+1} - x^k (same teacher pairs as delta_exact, teacher forcing)
    loss:    mean_pairs |Delta_hat - Delta_t|^2 / |Delta_t|^2      (relative, scale-free; truth-free)

Best epoch = lowest median relative error on val-IC teacher pairs. Inference = run_greedy (frozen, classical stopping
rule): one FORWARD run per iteration (J for the stopping rule, n_fwd_evals), no gradient evaluation.

M9 grid v2 (pilot 2026-12-02: one architecture for every cell): use_grad=True replaces delta_exact in columns C / D
with this SAME free-update network + the standardised gradient of the teacher pair as input (g_std = g / RMS, as the
rollout cells); inference 1 gradient / iteration (run_greedy, use_grad).
"""

import copy
import time
from dataclasses import asdict, dataclass

import numpy as np
import torch

from ..da.cost import FourDVarCost
from .meta_a import obs_features
from .meta_greedy import GreedyConfig, GreedyOptimizer
from .networks import FreeUpdateNet

TINY = torch.finfo(torch.float64).tiny


@dataclass
class StudentFreeConfig(GreedyConfig):
    hidden: int = 64
    n_layers: int = 2
    output_scale: float = 5.0
    lr: float = 1e-3
    epochs: int = 50
    batch_size: int = 1024


class StudentFree(GreedyOptimizer):
    """Supervised free-update student; reuses GreedyOptimizer.delta / _obs and run_greedy for inference."""

    def pair_obs(self, cost: FourDVarCost, case: torch.Tensor):
        return obs_features(cost, self.ctrl_mean, self.ctrl_std)[case] if self.cfg.obs_input else None

    def _rel(self, p: dict, i) -> torch.Tensor:
        """Per-pair relative error of the predicted update (Delta_hat = -delta) vs the teacher update."""
        obs = None if p.get("obs") is None else p["obs"][i]
        pred = -self.delta(p["x"][i], p["k"][i], obs, p["g"][i] if self.net.use_grad else None)
        t = p["target"][i]
        return (pred - t).pow(2).sum(1) / t.pow(2).sum(1).clamp_min(TINY)

    def fit(self, train: dict, val: dict, log=None) -> list:
        cfg, gen = self.cfg, torch.Generator().manual_seed(self.cfg.seed)
        opt = torch.optim.Adam(self.net.parameters(), lr=cfg.lr)
        n, best, best_state, hist = train["x"].shape[0], float("inf"), None, []
        for ep in range(cfg.epochs):
            t0, tot = time.perf_counter(), 0.0
            self.net.train()
            perm = torch.randperm(n, generator=gen)
            for b0 in range(0, n, cfg.batch_size):
                i = perm[b0:b0 + cfg.batch_size]
                opt.zero_grad()
                loss = self._rel(train, i).mean()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.net.parameters(), cfg.grad_clip)
                opt.step()
                tot += float(loss.detach()) * len(i)
            self.net.eval()
            with torch.no_grad():
                vr = self._rel(val, slice(None))
            vmed = float(vr.median())
            h = {"epoch": ep, "train_rel": tot / n, "val_rel_med": vmed, "val_rel_mean": float(vr.mean()),
                 "s": time.perf_counter() - t0}
            hist.append(h)
            if log is not None:
                log(h)
            if np.isfinite(vmed) and vmed < best:
                best, best_state = vmed, copy.deepcopy(self.net.state_dict())
        if best_state is None:
            raise RuntimeError("student_free fit: validation error never finite")
        self.net.load_state_dict(best_state)
        self.net.eval()
        return hist

    @classmethod
    def from_state_dict(cls, sd: dict) -> "StudentFree":
        net = FreeUpdateNet(**sd["net_kwargs"], zero_init=False).to(sd["ctrl_mean"].dtype)
        net.load_state_dict(sd["net"])
        net.eval()
        return cls(net, StudentFreeConfig(**sd["cfg"]), sd["ctrl_mean"], sd["ctrl_std"])

    def state_dict(self) -> dict:
        sd = super().state_dict()
        sd["cfg"] = asdict(self.cfg)
        return sd


def build_student_free(d: int, cfg: StudentFreeConfig, ctrl_mean, ctrl_std, n_obs: int) -> StudentFree:
    torch.manual_seed(cfg.seed)
    net = FreeUpdateNet(d, use_grad=cfg.use_grad, d_obs=2 * n_obs * 3 if cfg.obs_input else 0, hidden=cfg.hidden,
                        n_layers=cfg.n_layers, output_scale=cfg.output_scale)
    return StudentFree(net.to(ctrl_mean.dtype), cfg, ctrl_mean, ctrl_std)


def prepare_pairs(learner: StudentFree, pairs: dict, cost: FourDVarCost) -> dict:
    """Teacher pairs (collect_delta_pairs) + per-pair observation features of their case."""
    return {**pairs, "obs": learner.pair_obs(cost, pairs["case"].long())}
