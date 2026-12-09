"""
M10 emulator of the coupled L63: MLP tendency + RK4 (same design as the L63 emulator, src/dameta/dynamics/emulator.py,
generic state dimension d = 6): du/dt = f_std * MLP((u - mean) / std), SiLU, float64.

Training (as src/dameta/dynamics/train_emulator.py): teacher trajectories from `n_traj` train initial conditions,
random (trajectory, t0) windows, rollout MSE of standardised states with a curriculum n_roll 1 -> n_roll_max over the
first half, Adam + cosine decay + clipping, best validation checkpoint (validation = 50-step rollout RMSE on val ICs).
"""

import math
import time
from dataclasses import asdict, dataclass

import torch
from torch import nn

from ..dynamics.l63 import rk4_step
from .cl63 import rollout_nograd


@dataclass(frozen=True)
class EmuConfig:
    d: int = 6
    width: int = 32
    depth: int = 1
    dt: float = 0.01


@dataclass(frozen=True)
class EmuTrainConfig:
    steps: int = 10000
    batch: int = 512
    n_roll_max: int = 10
    lr: float = 1e-3
    lr_min: float = 1e-5
    clip: float = 1.0
    val_every: int = 250
    val_roll: int = 50
    seed: int = 0


class CEmulator(nn.Module):
    def __init__(self, cfg: EmuConfig = EmuConfig()):
        super().__init__()
        self.cfg = cfg
        layers, d_in = [], cfg.d
        for _ in range(cfg.depth):
            layers += [nn.Linear(d_in, cfg.width), nn.SiLU()]
            d_in = cfg.width
        layers.append(nn.Linear(d_in, cfg.d))
        self.mlp = nn.Sequential(*layers).double()
        self.register_buffer("x_mean", torch.zeros(cfg.d, dtype=torch.float64))
        self.register_buffer("x_std", torch.ones(cfg.d, dtype=torch.float64))
        self.register_buffer("f_std", torch.ones(cfg.d, dtype=torch.float64))

    @torch.no_grad()
    def set_normalization(self, traj: torch.Tensor) -> None:
        d = self.cfg.d
        flat = traj.reshape(-1, d)
        self.x_mean.copy_(flat.mean(0))
        self.x_std.copy_(flat.std(0))
        self.f_std.copy_(((traj[:, 1:] - traj[:, :-1]) / self.cfg.dt).reshape(-1, d).std(0))

    def tendency(self, u: torch.Tensor) -> torch.Tensor:
        return self.f_std * self.mlp((u - self.x_mean) / self.x_std)

    def step(self, u: torch.Tensor) -> torch.Tensor:
        return rk4_step(self.tendency, u, self.cfg.dt)

    def save(self, path, meta: dict) -> None:
        torch.save({"state_dict": self.state_dict(), "cfg": asdict(self.cfg), "meta": meta}, path)

    @classmethod
    def load(cls, path) -> "CEmulator":
        ck = torch.load(path, map_location="cpu", weights_only=False)
        emu = cls(EmuConfig(**ck["cfg"]))
        emu.load_state_dict(ck["state_dict"])
        emu.meta = ck["meta"]
        for p in emu.parameters():
            p.requires_grad_(False)
        return emu.eval()


def train_emulator(teacher_step, x0_train: torch.Tensor, x0_val: torch.Tensor, n_steps_traj: int, ecfg: EmuConfig,
                   tcfg: EmuTrainConfig, log=print):
    torch.manual_seed(tcfg.seed)
    traj_tr = rollout_nograd(teacher_step, x0_train, n_steps_traj)       # [n, T + 1, d]
    traj_va = rollout_nograd(teacher_step, x0_val, n_steps_traj)
    emu = CEmulator(ecfg)
    emu.set_normalization(traj_tr)
    opt = torch.optim.Adam(emu.parameters(), lr=tcfg.lr)
    gen = torch.Generator().manual_seed(tcfg.seed)
    starts = torch.arange(0, traj_va.shape[1] - tcfg.val_roll, 50)
    v0 = traj_va[:, starts].reshape(-1, ecfg.d)
    vt = torch.stack([traj_va[:, s:s + tcfg.val_roll + 1] for s in starts], 1).reshape(-1, tcfg.val_roll + 1, ecfg.d)
    best, best_state, hist, t0 = math.inf, None, [], time.perf_counter()
    for it in range(1, tcfg.steps + 1):
        n_roll = max(1, round(min(1.0, it / (0.5 * tcfg.steps)) * tcfg.n_roll_max))
        lr = tcfg.lr_min + 0.5 * (tcfg.lr - tcfg.lr_min) * (1 + math.cos(math.pi * it / tcfg.steps))
        for g in opt.param_groups:
            g["lr"] = lr
        i_ic = torch.randint(0, traj_tr.shape[0], (tcfg.batch,), generator=gen)
        i_t = torch.randint(0, traj_tr.shape[1] - n_roll, (tcfg.batch,), generator=gen)
        u, loss = traj_tr[i_ic, i_t], 0.0
        for k in range(1, n_roll + 1):
            u = emu.step(u)
            loss = loss + (((u - traj_tr[i_ic, i_t + k]) / emu.x_std) ** 2).mean()
        loss = loss / n_roll
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(emu.parameters(), tcfg.clip)
        opt.step()
        if it % tcfg.val_every == 0 or it == tcfg.steps:
            with torch.no_grad():
                v = float(((rollout_nograd(emu.step, v0, tcfg.val_roll) - vt) ** 2).mean().sqrt())
            hist.append({"step": it, "loss": float(loss), "n_roll": n_roll, "val_rmse": v})
            log(f"step {it:6d} n_roll {n_roll:2d} loss {float(loss):.3e} val_rmse@{tcfg.val_roll} {v:.4f} "
                f"({time.perf_counter() - t0:.0f}s)")
            if math.isfinite(v) and v < best and n_roll == tcfg.n_roll_max:
                best, best_state = v, {k: t.clone() for k, t in emu.state_dict().items()}
    if best_state is not None:
        emu.load_state_dict(best_state)
    for p in emu.parameters():
        p.requires_grad_(False)
    return emu.eval(), {"history": hist, "best_val_rmse": best, "train_cfg": asdict(tcfg),
                        "wall_s": time.perf_counter() - t0}
