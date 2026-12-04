"""FullyNN: monotone cumulative intensity, derivative consistency, normalisation, gradients."""

import pytest
import torch

import torchpp as tpp
from torchpp.modules.nn.encoder import GRUEncoder
from torchpp.modules.nn.heads import FullyNNHead

D, N_IN = 3, 6


def _head(seed=0):
    torch.manual_seed(seed)
    head = FullyNNHead(N_IN, D, n_hidden=5).double()
    with torch.no_grad():  # move away from the symmetric start
        for p in (head.a_raw, head.b_raw, head.c_raw):
            p.add_(torch.randn_like(p) * 0.5)
    return head


def _params(head, n=4):
    return head(torch.randn(n, N_IN, dtype=torch.float64))  # (n, D, H)


def _integral(head, params, tau):
    zero = torch.zeros_like(tau)
    return head.integral(params, zero, tau)


def test_lambda_zero_at_origin_exactly():
    head = _head()
    params = _params(head)
    tau0 = torch.zeros(4, D, dtype=torch.float64)
    assert torch.equal(_integral(head, params, tau0), torch.zeros(4, D, dtype=torch.float64))


def test_monotone_and_positive_intensity():
    head = _head()
    params = _params(head)
    taus = torch.linspace(0, 20, 400, dtype=torch.float64)
    ci = torch.stack([_integral(head, params, t.expand(4, D)) for t in taus])  # (G, 4, D)
    assert (ci[1:] >= ci[:-1]).all()
    lam = torch.stack([head.intensity(params, t.expand(4)) for t in taus])
    assert (lam > 0).all()


def test_intensity_is_derivative_of_integral():
    head = _head()
    params = _params(head)
    tau = torch.rand(4, dtype=torch.float64) * 3 + 0.1
    eps = 1e-6
    hi = _integral(head, params, (tau + eps).unsqueeze(-1).expand(4, D))
    lo = _integral(head, params, (tau - eps).unsqueeze(-1).expand(4, D))
    torch.testing.assert_close(head.intensity(params, tau), (hi - lo) / (2 * eps), rtol=1e-4, atol=0)


def test_intensity_equals_autograd_of_phi():
    head = _head()
    params = _params(head)
    tau = (torch.rand(4, D, dtype=torch.float64) * 3).requires_grad_()
    (g,) = torch.autograd.grad(head._phi(params, tau).sum(), tau)
    per_type = torch.stack([head.intensity(params, tau[:, d])[:, d] for d in range(D)], dim=-1)
    torch.testing.assert_close(per_type, g, rtol=1e-10, atol=1e-12)


def test_next_event_density_integrates_to_one():
    head = _head()
    params = _params(head, n=2)
    grid = torch.linspace(0, 400, 400001, dtype=torch.float64)
    ci = torch.stack([_integral(head, params, t.expand(2, D)) for t in grid[::1000]])  # coarse check of Lambda -> inf
    assert (ci[-1].sum(-1) > 30).all()
    # density of the next event: lambda_total(tau) exp(-Lambda_total(tau)), summed over types
    lam = head.intensity(params[:, None].expand(2, grid.numel(), D, -1), grid[None].expand(2, -1)).sum(-1)
    big = _integral(head, params[:, None].expand(2, grid.numel(), D, -1), grid[None, :, None].expand(2, -1, D)).sum(-1)
    dens = lam * torch.exp(-big)
    mass = torch.trapezoid(dens, grid.expand(2, -1), dim=-1)
    torch.testing.assert_close(mass, torch.ones(2, dtype=torch.float64), atol=1e-3, rtol=0)


def test_finite_at_zero_params():
    head = _head()
    params = torch.zeros(2, D, 5, dtype=torch.float64)
    tau = torch.tensor([0.0, 2.0], dtype=torch.float64)
    assert torch.isfinite(head.intensity(params, tau)).all()
    assert torch.isfinite(head.integral(params, torch.zeros(2, D, dtype=torch.float64), tau[:, None].expand(2, D))).all()


def test_float32_integral_accurate_at_small_tau():
    head = _head()
    params = _params(head) * 3
    tau = torch.full((4, D), 1e-6, dtype=torch.float64)
    ref = _integral(head, params, tau)
    got = head.float().integral(params.float(), torch.zeros(4, D), tau.float())
    torch.testing.assert_close(got.double(), ref, rtol=1e-4, atol=0)


def test_log_intensity_gradient_reaches_all_parameters():
    head = _head()
    h = torch.randn(4, N_IN, dtype=torch.float64)
    tau = torch.rand(4, dtype=torch.float64) + 0.1
    head.intensity(head(h), tau).log().sum().backward()
    for name, p in head.named_parameters():
        assert p.grad is not None and p.grad.abs().sum() > 0, name


def _hawkes_like(n=12, seed=0):
    g = torch.Generator().manual_seed(seed)
    out = []
    for _ in range(n):
        gaps = torch.distributions.Exponential(torch.tensor(2.0)).sample((10,))
        gaps[1::2] *= 0.2  # clustered, Hawkes-like
        t = gaps.cumsum(0)
        out.append(tpp.MVEventData(t, torch.randint(0, 2, (10,), generator=g), T_obs=float(t[-1]) + 0.2))
    return out


def test_evaluate_under_no_grad_is_finite():
    model = tpp.create_model("fullynn", 2, seed=0, arch={"encoder": {"n_embd": 8}, "head": {"n_hidden": 8}})
    with torch.no_grad():
        res = tpp.evaluate_tpp(model, _hawkes_like(4), compute_marginals=False)
    assert all(torch.isfinite(torch.as_tensor(v)).all() for v in res.values() if isinstance(v, (int, float)) or torch.is_tensor(v))


def test_short_fit_decreases_loss():
    torch.manual_seed(0)
    model = tpp.create_model("fullynn", 2, seed=0, arch={"encoder": {"n_embd": 8}, "head": {"n_hidden": 8}})
    seqs = _hawkes_like()
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)

    def loss():
        return -torch.stack([model.likelihood(s) for s in seqs]).mean()

    first = float(loss())
    for _ in range(30):
        opt.zero_grad()
        l = loss()
        l.backward()
        opt.step()
    assert float(loss()) < first
