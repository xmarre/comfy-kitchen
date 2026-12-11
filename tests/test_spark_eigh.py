"""Numerics and dispatch for the optional grouped Spark basis solver."""
import pytest
import torch

from comfy_kitchen.backends import cuda
from comfy_kitchen.backends.cuda import _spark_eigh as solver


def _gram(device):
    g = torch.Generator(device=device).manual_seed(938)
    x = torch.randn(4, 512, 128, generator=g, device=device)
    return x.mT @ x


def test_cut_and_residual_guard():
    a = _gram("cpu")
    w, v = torch.linalg.eigh(a)
    info = torch.zeros(4, dtype=torch.int32)
    assert solver._valid(a, w, v, info, 16)
    assert not solver._valid(a, w, v, info + 129, 16)
    assert not solver._valid(a, w, v.roll(1, -2), info, 16)
    assert not solver._valid(a, w, v * 1.01, info, 16)
    for gap in (0., 1e-7):
        w = torch.zeros(1, 128)
        w[:, -17:] = 1
        w[:, -16:] += gap
        assert not solver._valid(w.diag_embed(), w, torch.eye(128)[None], info[:1], 16)


def test_reference_retry_preserves_original(monkeypatch):
    a = _gram("cpu")
    original = torch.linalg.eigh
    calls = []

    def fail_fp32(x):
        calls.append(x.dtype)
        if x.dtype == torch.float32:
            raise torch.linalg.LinAlgError("not converged")
        return original(x)

    monkeypatch.setattr(cuda, "_SPARK_BATCHED", True)
    monkeypatch.setattr(torch.linalg, "eigh", fail_fp32)
    result = cuda._basis_vectors(a, 16)
    assert calls == [torch.float32, torch.float64]
    torch.testing.assert_close(result, original(a.double())[1].float())


@pytest.mark.parametrize("kind", ["constant", "zero", "low_rank", "ill_conditioned"])
def test_metric_degeneracies(kind, monkeypatch):
    g = torch.Generator().manual_seed(7)
    q, k = torch.randn(2, 3, 384, 128, generator=g)
    if kind == "constant":
        q.fill_(1)
        k.fill_(2)
    elif kind == "zero":
        k.zero_()
    elif kind == "low_rank":
        k[..., 8:] = 0
    else:
        q.mul_(torch.logspace(-9, 0, 128))
    monkeypatch.setattr(cuda, "_SPARK_BATCHED", True)
    w = cuda._feature_basis(q.clone, k.clone, 16)
    assert w.shape == (3, 128, 16) and torch.isfinite(w).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA")
def test_batched_solver_and_permutation(monkeypatch):
    if not cuda._C or not solver._library():
        pytest.skip("native Sol and loaded XsyevBatched required")
    with torch.cuda.stream(torch.cuda.Stream()):
        a = _gram("cuda")
        saved = a.clone()
        v = solver.candidate(a, 16)
        assert v is not None and torch.equal(saved, a)
        ref = torch.linalg.eigh(a.double())[1][..., -16:]
        top = v[..., -16:].double()
        assert (top @ top.mT - ref @ ref.mT).norm(dim=(1, 2)).max() < 0.003
        assert torch.linalg.svdvals(top.mT @ ref).min() > 0.99999
        monkeypatch.setattr(cuda, "_SPARK_BATCHED", True)
        q, k = torch.randn(2, 1, 2179, 4, 128, device="cuda", dtype=torch.float16)
        order = cuda.sol_key_order(q, k, start=64)
        rows = torch.arange(2179, device="cuda").expand_as(order)
        assert torch.equal(order.sort().values, rows)
        assert torch.equal(order[..., :64], rows[..., :64])
