"""M10 correctness checks (run on HPC): python -m pytest -q src/tests/test_cl63.py"""

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dameta.coupled.cl63 import CL63Model, CL63Params, cl63_tendency  # noqa: E402
from dameta.coupled.da import CostD  # noqa: E402
from dameta.da.cost import CostConfig  # noqa: E402

torch.set_default_dtype(torch.float64)


def _state(n=4, seed=0):
    g = torch.Generator().manual_seed(seed)
    m = CL63Model()
    return m.final_state(torch.tensor([0, 0, 25, 0, 0, 25.0]) + 5 * torch.randn(n, 6, generator=g), 3000)


def test_reduces_to_l63_without_coupling():
    from dameta.dynamics.l63 import L63Params, l63_tendency
    p = CL63Params(c=0.0, cz=0.0, tau=1.0)
    u = _state()
    f = cl63_tendency(u, p)
    assert torch.allclose(f[:, :3], l63_tendency(u[:, :3], L63Params()))
    assert torch.allclose(f[:, 3:], l63_tendency(u[:, 3:], L63Params()))


def test_tl_taylor_and_adjoint_dot():
    m = CL63Model()
    u = _state(1)[0]
    f = lambda v: m.final_state(v, 160)  # noqa: E731
    du = torch.randn(6)
    _, tl = torch.func.jvp(f, (u,), (du,))
    errs = []
    for h in (1e-3, 1e-4, 1e-5):
        errs.append(float((f(u + h * du) - f(u) - h * tl).norm() / (h * tl.norm())))
    assert errs[2] < errs[1] < errs[0] and errs[2] < 1e-3
    dy = torch.randn(6)
    _, vjp = torch.func.vjp(f, u)
    (ad,) = vjp(dy)
    assert abs(float(tl @ dy - du @ ad)) <= 1e-10 * abs(float(tl @ dy))


def _cost(weak):
    m = CL63Model()
    n = 3
    x0 = _state(n, 1)
    y = torch.stack([m.final_state(x0, t) for t in range(0, 161, 40)], 1) + torch.randn(n, 5, 6)
    cfg = CostConfig(window=160, obs_every=40, sigma_o2=4.0, sigma_q=0.3)
    binv = (torch.eye(6) / 8.0).expand(n, 6, 6)
    return CostD(m.step, y, torch.ones(5, 6, dtype=torch.bool), x0 + torch.randn(n, 6), cfg, weak=weak, b_inv=binv)


def test_gradient_vs_fd():
    for weak in (False, True):
        c = _cost(weak)
        eta = torch.zeros(3, 4, 6) + 0.1 if weak else None
        ctrl = c.pack(c.x0_b.clone(), eta)
        j, g = c.grad(ctrl)
        d = torch.randn_like(ctrl)
        h = 1e-6
        fd = (c(*c.unpack(ctrl + h * d)) - c(*c.unpack(ctrl - h * d))) / (2 * h)
        assert torch.allclose(fd, (g * d).sum(1), rtol=1e-5), (weak, fd, (g * d).sum(1))
        assert ctrl.shape[1] == (30 if weak else 6)
