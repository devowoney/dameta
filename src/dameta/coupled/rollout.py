"""
M10 rollout meta learners SR / UR on the coupled L63 — the M9 grid-v4 rollout (src/dameta/meta/meta_a.py, variant
unroll) with a generic state dimension nx:

    c^0 = first guess (x0_b, eta = 0);  c^{m+1} = c^m - Delta_m,
    Delta_m = step_scale * ctrl_std * U_theta(c_std^m, g_std^m, emb(m)),  g^m = grad J(c^m)  (input (x, k, grad J))
    U_theta = FreeUpdateNet (2 x 64 SiLU + emb(k), zero-initialised head, output bound 5), K = 20 fixed steps.
    SR loss (state): mean_cases mean_v ((x0^K - x0_true) / std)^2        (truth of the train cases; x0 block only)
    ST loss (state_traj, pilot 2026-12-11, SR modified): mean_cases sum_{t in t_obs} mean_v ((x^K(t) - x_true(t)) / std)^2,
                     t_obs = IC (t = 0) and every observation time; x^K(t) = estimation-model window trajectory from c^K
                     (eta included if weak). Distance to the TRUTH state, not the cost J (no observation misfit)
    UR loss (raw):   mean_cases J(c^K)        (grid v5, raw_rel: mean_cases J(c^K) / J(c^0), c^0 = first guess)
    SI loss (teacher_iter, grid v4): mean_cases sum_k |Delta_k - Delta_T^k|^2 / sum_k |Delta_T^k|^2 over the teacher's
                     active iterations k < K (Delta_k = the free-running rollout's own update, Delta_T^k = k-th update
                     of the strong-Wolfe L-BFGS teacher on the same case; meta_a.py loss teacher_iter)
Inputs (grid v4, M9 V4_INPUTS): (x) use_k = use_grad = False | (x, k) use_grad = False | (x, k, grad J) |
(x, k, grad J, y_obs) obs_input = True: [(y - m_x) / s_x * mask, mask] flattened, 2 * n_obs * nx values per case
(meta_a.obs_features with nx). Without gradient input the learner runs NO model at inference (cost 0, as M9).
First order: g^m is data. Best epoch on the same loss over val cases. Inference: no teacher, no truth.
"""

import copy
import time
from dataclasses import asdict, dataclass

import numpy as np
import torch

from ..meta.networks import FreeUpdateNet
from ..da.cost import window_trajectory
from .da import CostD

TINY = torch.finfo(torch.float64).tiny


@dataclass
class RollConfig:
    loss: str = "state"          # state (SR) | state_traj (ST) | raw (UR) | raw_rel (UR grid v5: J(c^K) / J(c^0) per case) | teacher_iter (SI)
    use_grad: bool = True
    use_k: bool = True
    obs_input: bool = False
    K: int = 20
    step_scale: float = 0.1
    output_scale: float = 5.0
    hidden: int = 64
    n_layers: int = 2
    lr: float = 1e-3
    epochs: int = 30
    batch: int = 100
    grad_clip: float = 1.0
    seed: int = 0


def control_stats(x0_b_train: torch.Tensor, n_obs: int, sigma_q: float, weak: bool):
    """Input standardisation from the TRAIN FIRST GUESSES (M9 ctrl_stats first_guess); eta block: (0, sigma_q)."""
    m, s = x0_b_train.mean(0), x0_b_train.std(0)
    if not weak:
        return m, s
    ne = x0_b_train.shape[1] * (n_obs - 1)
    return torch.cat([m, torch.zeros(ne)]), torch.cat([s, torch.full((ne,), sigma_q)])


def obs_features(cost: CostD, ctrl_mean, ctrl_std) -> torch.Tensor:
    """[n, 2 * n_obs * nx]: standardised masked observations, then the mask (M9 meta_a.obs_features, any nx)."""
    n, nx = cost.x0_b.shape
    m = cost.mask.expand(n, -1, -1).to(cost.y.dtype)
    y = (cost.y - ctrl_mean[:nx]) / ctrl_std[:nx] * m
    return torch.cat([y.flatten(1), m.flatten(1)], 1)


def teacher_updates(c_iter: torch.Tensor, K: int) -> torch.Tensor:
    """Teacher updates Delta_T^k = c_T^k - c_T^{k+1} [n, K, d] from the teacher's control iterates [n, >= K + 1, d]
    (run_fourdvar_d c_iter, padded with the last iterate after the stop); NaN where the teacher did not move
    (stopped), as meta_a.teacher_updates."""
    D = c_iter[:, :K] - c_iter[:, 1:K + 1]
    act = (D != 0).any(2, keepdim=True)
    return torch.where(act, D, torch.full_like(D, float("nan")))


class Rollout:
    def __init__(self, cfg: RollConfig, nx: int, d: int, ctrl_mean, ctrl_std, net=None, n_obs: int = 5):
        self.cfg, self.nx, self.d, self.ctrl_mean, self.ctrl_std = cfg, nx, d, ctrl_mean, ctrl_std
        self.n_obs = n_obs
        self.d_obs = 2 * n_obs * nx if cfg.obs_input else 0
        torch.manual_seed(cfg.seed)
        self.net = net or FreeUpdateNet(d, use_grad=cfg.use_grad, d_obs=self.d_obs, hidden=cfg.hidden,
                                        n_layers=cfg.n_layers, output_scale=cfg.output_scale,
                                        use_k=cfg.use_k).double()

    def _gstd(self, g):
        out = torch.empty_like(g)
        for a, b in [(0, self.nx)] + ([(self.nx, self.d)] if self.d > self.nx else []):
            blk = g[:, a:b]
            out[:, a:b] = blk / blk.pow(2).mean(1, keepdim=True).sqrt().clamp_min(TINY)
        return out

    def unroll(self, cost: CostD, c0: torch.Tensor, diag: bool = False) -> dict:
        obs = obs_features(cost, self.ctrl_mean, self.ctrl_std) if self.cfg.obs_input else None
        c, cs, cg, js, gs = c0, [c0.detach()], [c0], [], []
        t0, ts = time.perf_counter(), [0.0]                     # wall-clock (s) at which iterate m exists
        for m in range(self.cfg.K):
            g = None
            if self.cfg.use_grad:
                j, g = cost.grad(c.detach())                     # first order: g is data
                js.append(j)
            if diag:
                gs.append(g if g is not None else cost.grad(c.detach())[1])   # diagnostics only (not counted)
            out = self.net((c - self.ctrl_mean) / self.ctrl_std, self._gstd(g) if g is not None else None, m, obs)
            c = c - self.cfg.step_scale * self.ctrl_std * out
            cs.append(c.detach())
            cg.append(c)
            ts.append(time.perf_counter() - t0)
        return {"c": c, "cs": cs, "c_graph": cg, "J_grad": js, "g": gs, "t": ts}

    def loss(self, cost: CostD, c0: torch.Tensor, x0_true=None) -> torch.Tensor:
        r = self.unroll(cost, c0)
        if self.cfg.loss == "teacher_iter":                     # SI: x0_true = teacher updates [n, K, d] (NaN inactive)
            cm = torch.stack(r["c_graph"], 1)
            dk = cm[:, :-1] - cm[:, 1:]
            act = torch.isfinite(x0_true).all(2)
            dt = torch.nan_to_num(x0_true)
            z = torch.zeros(dk.shape[:2], dtype=dk.dtype)
            num = torch.where(act, (dk - dt).pow(2).sum(2), z).sum(1)
            den = torch.where(act, dt.pow(2).sum(2), z).sum(1)
            ok = den > 0
            return (num[ok] / den[ok]).mean()
        if self.cfg.loss == "state":
            sd = self.ctrl_std[:self.nx]
            return ((r["c"][:, :self.nx] - x0_true) / sd).pow(2).mean(1).mean()
        if self.cfg.loss == "state_traj":                      # ST: x0_true = truth at t_obs [n, n_obs, nx] (t_obs[0] = 0)
            parts = cost.unpack(r["c"])                         # (x0,) strong | (x0, eta) weak
            traj = window_trajectory(cost.step, parts[0], cost.cfg, parts[1] if cost.weak else None)[:, cost.t_obs]
            sd = self.ctrl_std[:self.nx]
            return ((traj - x0_true) / sd).pow(2).mean(2).sum(1).mean()
        jk = cost(*cost.unpack(r["c"]))
        if self.cfg.loss == "raw_rel":                         # UR grid v5: per-case J(c^K) / J(c^0) (first guess)
            with torch.no_grad():
                j0 = cost(*cost.unpack(c0))
            return (jk / j0.clamp_min(TINY)).mean()
        return jk.mean()

    def fit(self, make_cost, c0_tr, xt_tr, val_cost, c0_va, xt_va, log=print) -> list:
        cfg = self.cfg
        torch.manual_seed(cfg.seed)
        rng = np.random.default_rng(cfg.seed)
        opt = torch.optim.Adam(self.net.parameters(), lr=cfg.lr)
        best, best_state, hist = float("inf"), None, []
        n = c0_tr.shape[0]
        for ep in range(cfg.epochs):
            t0, tot, skip = time.perf_counter(), 0.0, 0
            self.net.train()
            perm = rng.permutation(n)
            for b0 in range(0, n, cfg.batch):
                idx = np.sort(perm[b0:b0 + cfg.batch])
                opt.zero_grad()
                loss = self.loss(make_cost(idx), c0_tr[idx], None if xt_tr is None else xt_tr[idx])
                if not torch.isfinite(loss):
                    skip += 1
                    continue
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.net.parameters(), cfg.grad_clip)
                if all(torch.isfinite(p.grad).all() for p in self.net.parameters() if p.grad is not None):
                    opt.step()
                else:
                    skip += 1
                tot += float(loss.detach()) * len(idx)
            self.net.eval()
            vl = float(self.loss(val_cost, c0_va, xt_va).detach())
            h = {"epoch": ep, "train": tot / n, "val": vl, "skipped": skip, "s": round(time.perf_counter() - t0, 1)}
            hist.append(h)
            log(h)
            if np.isfinite(vl) and vl < best:
                best, best_state = vl, copy.deepcopy(self.net.state_dict())
        if best_state is None:
            raise RuntimeError("rollout fit: validation loss never finite")
        self.net.load_state_dict(best_state)
        self.net.eval()
        return hist

    def state_dict(self) -> dict:
        return {"net": self.net.state_dict(), "cfg": asdict(self.cfg), "nx": self.nx, "d": self.d,
                "ctrl_mean": self.ctrl_mean, "ctrl_std": self.ctrl_std, "n_obs": self.n_obs}

    @classmethod
    def from_state_dict(cls, sd: dict) -> "Rollout":
        r = cls(RollConfig(**sd["cfg"]), sd["nx"], sd["d"], sd["ctrl_mean"], sd["ctrl_std"], n_obs=sd.get("n_obs", 5))
        r.net.load_state_dict(sd["net"])
        r.net.eval()
        return r


def run_rollout(cost: CostD, learner: Rollout, x_true0: torch.Tensor, truth_cost: CostD, diag: bool = True) -> dict:
    """Frozen K-step inference. Record compatible with run_fourdvar_d + direction diagnostics (reporting only).
    diag=False (timing runs): no diagnostic gradients inside the unroll, no direction diagnostics; t_iter = wall-clock
    at which iterate m exists."""
    n, nx = cost.x0_b.shape
    eta0 = torch.zeros(n, cost.cfg.n_obs - 1, nx) if cost.weak else None
    c0 = cost.pack(cost.x0_b.clone(), eta0)
    t0 = time.perf_counter()
    r = learner.unroll(cost, c0, diag=diag)
    wall = time.perf_counter() - t0
    if not diag:
        with torch.no_grad():
            cs = torch.stack(r["cs"], 1)
            j = torch.stack([cost(*cost.unpack(cs[:, m])) for m in range(cs.shape[1])], 1)
        K, ug = cs.shape[1] - 1, int(learner.cfg.use_grad)
        return {"c_iter": cs.numpy(), "J_iter": j.numpy(), "n_grad_evals": np.full(n, K * ug),
                "grad_cum": np.tile(np.arange(K + 1) * ug, (n, 1)), "n_fwd_evals": np.zeros(n, dtype=np.int64),
                "control_final": cs[:, -1].numpy(), "wall_s": wall, "n_steps": K, "t_iter": np.array(r["t"])}
    with torch.no_grad():
        cs = torch.stack(r["cs"], 1)                                                  # [n, K + 1, d]
        j = torch.stack([cost(*cost.unpack(cs[:, m])) for m in range(cs.shape[1])], 1)
    g = torch.stack(r["g"], 1)                                                         # [n, K, d]
    steps = cs[:, 1:] - cs[:, :-1]
    cos = torch.nn.functional.cosine_similarity
    ct = cos((x_true0[:, None] - cs[:, :-1, :nx]), -g[:, :, :nx], dim=2)
    g1 = []
    for m in range(cs.shape[1] - 1):
        _, gt = truth_cost.grad(cs[:, m])
        g1.append(cos(steps[:, m], -gt, dim=1))
    K = cs.shape[1] - 1
    ug = int(learner.cfg.use_grad)                       # no gradient input: no model run at inference (M9)
    return {"c_iter": cs.numpy(), "J_iter": j.numpy(), "cos_step_grad": cos(steps, -g, dim=2).numpy(),
            "n_grad_evals": np.full(n, K * ug), "grad_cum": np.tile(np.arange(K + 1) * ug, (n, 1)),
            "n_fwd_evals": np.zeros(n, dtype=np.int64),
            "control_final": cs[:, -1].numpy(), "wall_s": wall, "n_steps": K,
            "cos_truth": np.concatenate([ct.numpy(), np.full((n, 1), np.nan)], 1),
            "g1_move": torch.stack(g1, 1).numpy()}
