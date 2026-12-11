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
    # An unresolved or degenerate rank cut is a valid invariant subspace.
    for gap in (0., 1e-7):
        w = torch.zeros(1, 128)
        w[:, -17:] = 1
        w[:, -16:] += gap
        assert solver._valid(w.diag_embed(), w, torch.eye(128)[None], info[:1], 16)


@pytest.mark.parametrize("kind", ["zero", "rank8", "constant"])
def test_rank_deficient_gram_is_accepted(kind):
    """Few distinct key directions leave no gap at the cut; the checked
    eigenpairs are still exact, so they must not force the fallback."""
    g = torch.Generator().manual_seed(11)
    x = torch.randn(3, 512, 128, generator=g)
    if kind == "zero":
        x.zero_()
    elif kind == "rank8":
        x[..., 8:] = 0
    else:
        x[:] = torch.randn(3, 1, 128, generator=g)
    x /= x.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    a = x.mT @ x
    w, v = torch.linalg.eigh(a)
    assert solver._valid(a, w, v, torch.zeros(3, dtype=torch.int32), 16)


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
    torch.linalg.cholesky_ex(torch.eye(4, device="cuda"))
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


def test_packed_call_abi_and_workspace_lifetime(monkeypatch):
    """Simulate the in-place column-major API and a failed info entry."""
    import ctypes as ct
    from types import SimpleNamespace

    a = _gram("cpu")
    w, v = torch.linalg.eigh(a)
    fail = False

    class Library:
        def cusolverDnCreate(self, *args):
            return 0

        def cusolverDnCreateParams(self, *args):
            return 0

        def cusolverDnSetStream(self, handle, stream):
            assert stream == 72
            return 0

        def cusolverDnXsyevBatched_bufferSize(self, *args):
            args[-3]._obj.value = 128
            args[-2]._obj.value = 32
            return 0

        def cusolverDnXsyevBatched(self, handle, params, job, uplo, n, dtype, ptr, lda,
                                   wtype, values, compute, work, size, host, hsize, info, batch):
            assert (job, uplo, n, dtype, lda, wtype, compute, batch) == (1, 0, 128, 0, 128, 0, 0, 4)
            assert ptr != a.data_ptr() and work and host and (size, hsize) == (128, 32)
            ct.memmove(ptr, v.data_ptr(), 4 * v.numel())
            ct.memmove(values, w.data_ptr(), 4 * w.numel())
            ct.memset(info, 0, 4 * batch)
            if fail:
                ct.c_int.from_address(info + 4).value = n + 1
            return 0

    monkeypatch.setattr(torch.cuda, "current_stream", lambda: SimpleNamespace(cuda_stream=72))
    instance = solver._Solver(Library())
    torch.testing.assert_close(instance.solve(a, 16), v)
    fail = True
    with pytest.raises(solver._UnavailableError):
        instance.solve(a, 16)


def test_retained_keys_are_compared_in_original_coordinates():
    from samples.compare_spark_grouping import retained

    order = torch.arange(129).roll(64).view(1, 1, -1)
    workspace = torch.zeros(32, dtype=torch.uint8)
    workspace[:18].view(torch.int16).copy_(torch.tensor([2, -1, -1, 0, 2, -1, 1, -1, -1]))
    workspace[20:].view(torch.int32).copy_(torch.tensor([1, 2, 1]))
    counts, mask = retained(workspace, {"NQ": 3, "NTB": 3, "cnt": 20, "idx": 0}, order,
                            torch.tensor([65, 0, 64]))
    assert counts.tolist() == [[1, 2, 1]]
    assert mask.sum(-1).tolist() == [[1, 65, 64]]
    assert mask[0, 0, 64] and mask[0, 1, 65:].all() and mask[0, 2, :64].all()
