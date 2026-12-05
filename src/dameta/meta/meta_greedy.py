"""
M5 cell 3 — learned OPTIMIZER, UNSUPERVISED, NO gradient input: a free update rule iterated like an optimizer,

    x^{k+1} = x^k - Delta_theta(x^k, k [, obs]),   Delta = step_scale * ctrl_std * U_theta(x_std, emb(k) [, obs])

trained ONLINE across training ICs (episodes as Meta-B: batch of cases x episode_iters iterations, theta and its
Adam state persist) on the greedy one-step cost ratio  l = mean_cases J(x^k - Delta_theta) / J(x^k)  — each meta
step backpropagates through the model once (training only). Inference: frozen theta, iterate until the classical
stopping rule (relative J decrease < tol) or max_iter; cost = one FORWARD run per iteration (J for the stopping rule),
counted in n_fwd_evals; no gradient evaluation. Best epoch on val: median J after select_k frozen iterations.

M9 grid v2 (pilot 2026-12-02: one architecture for every cell, UO = raw J one step ahead, teacher-free):
    use_grad=True  input + g_std = grad J(x^k) / RMS (as the rollout cells); the gradient is DATA (one gradient
                   evaluation per iteration, training and inference; at inference its J also drives the stopping rule,
                   so the cost is 1 gradient / iteration, counted in n_grad_evals / grad_cum, no extra forward run)
    loss="raw"     l = mean_cases J(x^k - Delta_theta)   (no division by J(x^k); "ratio" = the M5 cell-3 loss)
    loss="hybrid"  (pilot 2026-12-02: the UO row = the unsupervised-delta loss of M5 / M6, meta_b_free.py, on this
                   free-update network) per outer iteration k, one meta step on
                       l = w_perf <g^k, D^{k-1}(theta)> / <g^{k-1}, f^{k-1}> + w_align |D_theta(x^k) - (-f^k)|^2 / |f^k|^2
                           + lambda_reg mean(theta^2),          D = -Delta (the update actually applied)
                   l_perf: exact chain rule of J(x^k) through the stored graph of the previous move (g^k is needed
                   anyway); f^k = the teacher step (strong-Wolfe L-BFGS) at the learner's own state, TRAINING ONLY
                   (alignment target and l_perf denominator). Inference: the learner alone. Gradients enter the
                   training loss for every column; the network INPUT gets the gradient only with use_grad (C / D).
                   Not carried over from the delta network: the log-magnitude init l0 and the inner sub-step chain.
"""

import copy
import time
from dataclasses import asdict, dataclass
from typing import Callable, Optional

import numpy as np
import torch

from ..da.cost import FourDVarCost
from ..da.reference_step import ReferenceStep
from .meta_a import obs_features, standardize_grad
from .networks import FreeUpdateNet

TINY = torch.finfo(torch.float64).tiny


@dataclass
class GreedyConfig:
    obs_input: bool = False
    step_scale: float = 0.1
    meta_lr: float = 1e-3
    num_meta_steps: int = 1          # Adam steps on theta per outer iteration
    n_epochs: int = 3
    batch: int = 100
    episode_iters: int = 100
    grad_clip: float = 1.0
    select_k: int = 10
    seed: int = 0
    use_grad: bool = False           # grid v2: gradient input (data)
    loss: str = "ratio"              # ratio: J(x - Delta) / J(x) | raw: J(x - Delta) | hybrid (grid v2, UO row)
    w_perf_delta: float = 2.5        # hybrid: weights of the unsupervised-delta loss (M5 / M6 UO recipe)
    w_align: float = 0.1
    lambda_reg: float = 1e-4
    teacher_method: str = "lbfgs_wolfe"   # hybrid: teacher step (training only)
    teacher_lr: float = 1.0
    select_stat: str = "median"      # best epoch: median | q90 of J after select_k frozen iterations (diverged = inf)
    prev_input: bool = False         # M9 UO-C(a): own previous update x^k - x^{k-1} as input (detached data, as g)
    prev_kind: str = "move"          # prev_input content: move = x^k - x^{k-1} (UO-C(a)) | grad_diff = y^{k-1} =
                                     # g^k - g^{k-1} (UO-C(y), pilot 2026-12-04), detached data, zero at iteration 0


class GreedyOptimizer:
    def __init__(self, net: FreeUpdateNet, cfg: GreedyConfig, ctrl_mean, ctrl_std):
        self.net, self.cfg, self.ctrl_mean, self.ctrl_std = net, cfg, ctrl_mean, ctrl_std
        self.opt = torch.optim.Adam(net.parameters(), lr=cfg.meta_lr)

    def prev_feat(self, move, g, g_prev):
        """Raw extra input of the prev_input cells (None -> zero input at iteration 0).
        move:      the previous applied move x^k - x^{k-1} (UO-C(a)); scaled in delta().
        grad_diff: y^{k-1} = g^k - g^{k-1} per control block (x0 | eta), divided by max(RMS g^k, RMS g^{k-1}) of that
                   block (bounded by 2, scale-free like the g input; keeps the relative size of the change)."""
        if not getattr(self.cfg, "prev_input", False):
            return None
        if getattr(self.cfg, "prev_kind", "move") != "grad_diff":
            return move
        if g_prev is None:
            return None
        out, d = torch.empty_like(g), g.shape[1]
        for a, b in [(0, 3)] + ([(3, d)] if d > 3 else []):
            r = torch.maximum(g[:, a:b].pow(2).mean(1, keepdim=True).sqrt(),
                              g_prev[:, a:b].pow(2).mean(1, keepdim=True).sqrt()).clamp_min(TINY)
            out[:, a:b] = (g[:, a:b] - g_prev[:, a:b]) / r
        return out

    def delta(self, x, k, obs, g=None, prev=None):
        """prev = extra input from prev_feat (data, detached; None at iteration 0 -> zero input). A move enters the
        network in its own output units, prev / (step_scale * ctrl_std) (= -U^{k-1} for an unclipped move); a
        gradient difference (prev_kind grad_diff) is already standardised."""
        g_std = standardize_grad(g, self.net.d) if self.net.use_grad else None
        p_std = None
        if getattr(self.net, "prev_input", False) and prev is not None:
            p_std = prev if getattr(self.cfg, "prev_kind", "move") == "grad_diff" \
                else prev / (self.cfg.step_scale * self.ctrl_std)
        return self.cfg.step_scale * self.ctrl_std * self.net((x - self.ctrl_mean) / self.ctrl_std, g_std, k, obs,
                                                              p_std)

    def _obs(self, cost):
        return obs_features(cost, self.ctrl_mean, self.ctrl_std) if self.cfg.obs_input else None

    def episode_hybrid(self, cost: FourDVarCost, x0: torch.Tensor) -> dict:
        """Hybrid UO episode (loss "hybrid", see the module docstring); order per iteration as meta_b_free.py:
        g^k -> teacher f^k -> meta step (l_perf through the stored previous move + align + reg) -> new move."""
        cfg, net = self.cfg, self.net
        params = list(net.parameters())
        n_params = sum(p.numel() for p in params)
        obs, x = self._obs(cost), x0.detach().clone()
        teacher = ReferenceStep(x, method=cfg.teacher_method, lr=cfg.teacher_lr,
                                cost=cost if cfg.teacher_method == "lbfgs_wolfe" else None)
        ok = torch.ones(x.shape[0], dtype=torch.bool)
        prev, perf, align, j0 = None, [], [], None
        move, g_prev = None, None                            # UO-C(a) / UO-C(y): previous move / gradient (data)
        net.train()
        for k in range(cfg.episode_iters):
            j, g = cost.grad(x)
            j, g = j.detach(), g.detach()
            j0 = j if j0 is None else j0
            ok = ok & torch.isfinite(j) & torch.isfinite(g).all(1)
            if not ok.any():
                break
            with torch.no_grad():
                f = teacher(x, g, ok.to(x.dtype), j=j)
            gin = g if net.use_grad else None
            pin = self.prev_feat(move, g, g_prev)
            self.opt.zero_grad()
            l_meta = cfg.lambda_reg * sum(p.pow(2).sum() for p in params) / n_params
            den_a = f.pow(2).sum(1)
            a_ok = ok & torch.isfinite(den_a) & (den_a > 0)
            if a_ok.any():                                   # D_theta(x^k) = -delta vs teacher update -f^k
                o = obs[a_ok] if obs is not None else None
                l_align = ((self.delta(x[a_ok], k, o, gin[a_ok] if gin is not None else None,
                                       pin[a_ok] if pin is not None else None) - f[a_ok]).pow(2)
                           .sum(1) / den_a[a_ok]).mean()
                l_meta = l_meta + cfg.w_align * l_align
                align.append(float(l_align.detach()))
            if prev is not None:
                p_ok = ok & prev["ok"]
                if p_ok.any():
                    l_perf = ((g[p_ok] * prev["D"][p_ok]).sum(1) / prev["den"][p_ok]).mean()
                    l_meta = l_meta + cfg.w_perf_delta * l_perf
                    perf.append(float(l_perf.detach()))
            if torch.isfinite(l_meta):
                l_meta.backward()
                torch.nn.utils.clip_grad_norm_(params, cfg.grad_clip)
                if all(torch.isfinite(p.grad).all() for p in params if p.grad is not None):
                    self.opt.step()
            D = -self.delta(x, k, obs, gin, pin)             # move with the updated theta; graph kept for l_perf
            D_ok = ok & torch.isfinite(D).all(1)
            den = (g * f).sum(1)                             # <g, f> of the teacher step (descent cases only)
            den_ok = torch.isfinite(den) & (den > 1e-12 * g.norm(dim=1) * f.norm(dim=1)) & (f.norm(dim=1) > 0)
            prev = {"D": D, "ok": D_ok & den_ok, "den": torch.where(den_ok, den, torch.ones_like(den))}
            with torch.no_grad():
                move = torch.where(D_ok[:, None], D.detach(), torch.zeros_like(x))
                x = x + move
                g_prev = g
        net.eval()
        with torch.no_grad():
            j_end = cost(*cost.unpack(x))
        return {"L_perf_mean": float(np.mean(perf)) if perf else float("nan"),
                "L_align_mean": float(np.mean(align)) if align else float("nan"),
                "J0_med": float(j0.median()) if j0 is not None else float("nan"), "J_end_med": float(j_end.median())}

    def episode(self, cost: FourDVarCost, x0: torch.Tensor) -> dict:
        """One online training episode (theta updated before every move)."""
        if getattr(self.cfg, "loss", "ratio") == "hybrid":
            return self.episode_hybrid(cost, x0)
        if getattr(self.cfg, "prev_input", False):
            raise ValueError("prev_input (UO-C(a)) is implemented for loss=hybrid only")
        obs, x, ratios = self._obs(cost), x0.detach(), []
        self.net.train()
        raw = getattr(self.cfg, "loss", "ratio") == "raw"
        for k in range(self.cfg.episode_iters):
            g = None
            if self.net.use_grad:
                j, g = cost.grad(x)                          # data: no theta-gradient through g
                j, g = j.detach(), g.detach()
            else:
                with torch.no_grad():
                    j = cost(*cost.unpack(x))
            for _ in range(self.cfg.num_meta_steps):
                self.opt.zero_grad()
                jn = cost(*cost.unpack(x - self.delta(x, k, obs, g)))
                l = jn.mean() if raw else (jn / j.clamp_min(TINY)).mean()
                l.backward()
                torch.nn.utils.clip_grad_norm_(self.net.parameters(), self.cfg.grad_clip)
                self.opt.step()
            ratios.append(float(l.detach()))
            with torch.no_grad():
                x = x - self.delta(x, k, obs, g)
        self.net.eval()
        with torch.no_grad():
            j_end = cost(*cost.unpack(x))
        return {"ratio_mean": float(np.mean(ratios)), "J_end_med": float(j_end.median())}

    def fit(self, make_cost: Callable, x0_train, val_cost, x0_val, log=None) -> list:
        cfg = self.cfg
        torch.manual_seed(cfg.seed)
        rng = np.random.default_rng(cfg.seed)
        n, hist, best = x0_train.shape[0], [], (float("inf"), None, -1)
        for ep in range(cfg.n_epochs):
            perm = rng.permutation(n)
            for b0 in range(0, n, cfg.batch):
                idx = np.sort(perm[b0:b0 + cfg.batch])
                t0 = time.perf_counter()
                h = {"epoch": ep, "batch": b0 // cfg.batch, **self.episode(make_cost(idx), x0_train[idx]),
                     "s": time.perf_counter() - t0}
                hist.append(h)
                if log is not None:
                    log(h)
            r = run_greedy(val_cost, None, self, max_iter=cfg.select_k, tol=0.0, x0_ctrl=x0_val, diag=False)
            jk = r["J_iter"][:, -1]
            if getattr(cfg, "select_stat", "median") == "q90":   # diverged case = +inf (as the UO recipe)
                score = float(np.quantile(np.where(np.isfinite(jk), jk, 1e30), 0.9))
            else:
                score = float(np.nanmedian(jk))
            if score < best[0]:
                best = (score, copy.deepcopy(self.net.state_dict()), ep)
            row = {"epoch": ep, "val_score": score, "best_epoch": best[2]}
            hist.append(row)
            if log is not None:
                log(row)
        self.net.load_state_dict(best[1])
        self.net.eval()
        return hist

    def state_dict(self) -> dict:
        n = self.net
        return {"net": n.state_dict(), "cfg": asdict(self.cfg), "ctrl_mean": self.ctrl_mean, "ctrl_std": self.ctrl_std,
                "net_kwargs": dict(d=n.d, use_grad=n.use_grad, d_obs=n.d_obs, hidden=n.head.in_features,
                                   n_layers=sum(isinstance(l, torch.nn.Linear) for l in n.body),
                                   emb_dim=n.emb.net[2].out_features, output_scale=n.output_scale,
                                   log_k=n.emb.log_input, prev_input=getattr(n, "prev_input", False))}

    @classmethod
    def from_state_dict(cls, sd: dict) -> "GreedyOptimizer":
        net = FreeUpdateNet(**sd["net_kwargs"], zero_init=False).to(sd["ctrl_mean"].dtype)
        net.load_state_dict(sd["net"])
        net.eval()
        return cls(net, GreedyConfig(**sd["cfg"]), sd["ctrl_mean"], sd["ctrl_std"])


def build_greedy(d: int, cfg: GreedyConfig, ctrl_mean, ctrl_std, n_obs: int = 11, **net_kwargs) -> GreedyOptimizer:
    torch.manual_seed(cfg.seed)
    net = FreeUpdateNet(d, use_grad=cfg.use_grad, d_obs=2 * n_obs * 3 if cfg.obs_input else 0,
                        prev_input=cfg.prev_input, **net_kwargs)
    return GreedyOptimizer(net.to(ctrl_mean.dtype), cfg, ctrl_mean, ctrl_std)


@torch.no_grad()
def run_greedy(cost: FourDVarCost, x0_init, learner: GreedyOptimizer, max_iter: int = 1000, tol: float = 1e-6,
               eta_init=None, x0_ctrl: Optional[torch.Tensor] = None, diag: bool = True) -> dict:
    """Frozen inference with the classical stopping rule; record compatible with run_fourdvar (+ n_fwd_evals)."""
    if x0_ctrl is None:
        n = x0_init.shape[0]
        if cost.weak and eta_init is None:
            eta_init = torch.zeros(n, cost.cfg.n_obs - 1, 3, dtype=x0_init.dtype)
        x0_ctrl = cost.pack(x0_init, eta_init)
    x, n = x0_ctrl.detach().clone(), x0_ctrl.shape[0]
    obs = learner._obs(cost)
    use_grad = learner.net.use_grad
    active, n_fwd = torch.ones(n, dtype=x.dtype), torch.zeros(n, dtype=torch.long)
    n_grad = torch.zeros(n, dtype=torch.long)
    x0_hist, j_hist, cos_hist, gcum = [x[:, :3].clone()], [], [], [torch.zeros(n, dtype=torch.long)]
    t0, j_prev, move, g_prev = time.perf_counter(), None, None, None   # previous move / gradient (UO-C(a) / (y))
    for k in range(max_iter):
        g = None
        if use_grad:                                          # grid v2: 1 gradient / iteration (its J: stopping rule)
            with torch.enable_grad():
                j, g = cost.grad(x)
            j, g = j.detach(), g.detach()
            n_grad += active.long()
        else:
            j = cost(*cost.unpack(x))
            n_fwd += active.long()
        j_hist.append(j.clone() if j_prev is None else torch.where(active.bool(), j, j_hist[-1]))
        if j_prev is not None:
            rel = (j_prev - j).abs() / j_prev.abs().clamp_min(1e-300)
            active = active * (~(active.bool() & ((rel < tol) | ~torch.isfinite(j)))).to(x.dtype)
        if active.sum() == 0:
            break
        step = learner.delta(x, k, obs, g, learner.prev_feat(move, g, g_prev)) * active[:, None]
        if diag:                                              # G2 vs the true gradient: diagnostics, not counted
            gd = g
            if gd is None:
                with torch.enable_grad():
                    gd = cost.grad(x)[1]
            cos_hist.append(torch.nn.functional.cosine_similarity(step, gd, dim=1))
        x = x - step
        move = -step
        g_prev = g
        x0_hist.append(x[:, :3].clone())
        gcum.append(n_grad.clone())
        j_prev = j
    wall = time.perf_counter() - t0
    j_final = cost(*cost.unpack(x))
    j_hist.append(j_final)
    k_run = len(x0_hist) - 1
    pad = max_iter - k_run
    x0_iter = torch.stack(x0_hist, 1)
    x0_iter = torch.cat([x0_iter, x0_iter[:, -1:].expand(n, pad, 3)], 1) if pad > 0 else x0_iter
    j_iter = torch.stack(j_hist[: k_run + 1], 1)
    j_iter = torch.cat([j_iter, j_iter[:, -1:].expand(n, pad)], 1) if pad > 0 else j_iter
    cos = torch.stack(cos_hist, 1) if cos_hist else torch.zeros(n, 0, dtype=x.dtype)
    cos = torch.cat([cos, torch.full((n, max_iter - cos.shape[1]), float("nan"), dtype=x.dtype)], 1)
    out = {"x0_iter": x0_iter.numpy(), "J_iter": j_iter.numpy(), "cos_step_grad": cos.numpy(),
           "n_grad_evals": n_grad.numpy(), "n_fwd_evals": n_fwd.numpy(),
           "converged": ((active == 0) & (n_fwd < max_iter) & torch.isfinite(j_final)).numpy(),
           "x0_a": x[:, :3].numpy(), "wall_s": wall}
    if use_grad:                                              # gradients spent to reach iterate k (padded)
        gc = torch.stack(gcum, 1)
        gc = torch.cat([gc, gc[:, -1:].expand(n, max_iter + 1 - gc.shape[1])], 1) if gc.shape[1] < max_iter + 1 else gc
        out["grad_cum"] = gc.numpy()
    if cost.weak:
        out["eta_final"] = cost.unpack(x)[1].numpy()
    return out
