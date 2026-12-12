import pytest
import torch

from comfy_kitchen.backends import cuda


def _gram(device):
    g = torch.Generator(device=device).manual_seed(938)
    x = torch.randn(4, 512, 128, generator=g, device=device)
    return x.mT @ x


def test_reference_retry_preserves_original(monkeypatch):
    a = _gram("cpu")
    original = torch.linalg.eigh
    calls = []

    def fail_fp32(x):
        calls.append(x.dtype)
        if x.dtype == torch.float32:
            raise torch.linalg.LinAlgError("not converged")
        return original(x)

    monkeypatch.setattr(torch.linalg, "eigh", fail_fp32)
    result = cuda._basis_vectors(a)
    assert calls == [torch.float32, torch.float64]
    torch.testing.assert_close(result, original(a.double())[1].float())


@pytest.mark.parametrize("kind", ["constant", "zero", "low_rank", "ill_conditioned"])
def test_metric_degeneracies(kind):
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
    w = cuda._feature_basis(q.clone, k.clone, 16)
    assert w.shape == (3, 128, 16) and torch.isfinite(w).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA")
@pytest.mark.parametrize("rows", [2179, 192], ids=["recursive", "leaf_only"])
def test_native_leaf_permutation(rows):
    if torch.version.hip or torch.cuda.get_device_capability() < (8, 0) or not cuda._C:
        pytest.skip("native Sol leaf grouping requires CUDA sm_80 or newer")
    with torch.cuda.stream(torch.cuda.Stream()):
        if rows == 192:
            # Two blocks bypass recursive sorting. Only the leaf kernel can
            # separate the two alternating, antipodal clusters.
            q = torch.zeros(1, rows, 1, 128, device="cuda", dtype=torch.float16)
            q[:, 64::2, :, 0] = 1
            q[:, 65::2, :, 0] = -1
            k = q.clone()
        else:
            q, k = torch.randn(2, 1, rows, 4, 128, device="cuda", dtype=torch.float16)
        order = cuda.sol_key_order(q, k, start=64)
        expected = torch.arange(rows, device="cuda").expand_as(order)
        assert torch.equal(order.sort().values, expected)
        assert torch.equal(order[..., :64], expected[..., :64])
        if rows == 192:
            # |mean sign| is zero for a balanced block and one for a pure
            # block, independent of eigenvector sign and within-block ties.
            signs = k[0, order[0, 0, 64:].long(), 0, 0].view(2, 64)
            assert (signs.float().mean(dim=1).abs() > 0.95).all()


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


def test_native_basis_matches_fp64_subspace():
    gram = _gram("cpu")
    snapshot = gram.clone()
    v = cuda._basis_vectors(gram)[..., -16:].double()
    ref = torch.linalg.eigh(gram.double())[1][..., -16:]
    assert torch.equal(gram, snapshot)
    torch.testing.assert_close(v @ v.mT, ref @ ref.mT, atol=1e-4, rtol=0)


def test_feature_stages_are_distinct(monkeypatch):
    from contextlib import contextmanager

    labels = []

    @contextmanager
    def mark(label):
        labels.append(label)
        yield

    monkeypatch.setattr(cuda, "_spark_profile_range", mark)
    sample = torch.randn(2, 65, 16)
    basis = cuda._feature_basis(sample.clone, sample.clone, 8)
    assert basis.shape == (2, 16, 8)
    assert labels == ["query_covariance", "cholesky", "key_gram", "basis_eigh"]


def test_zero_gram_report(monkeypatch):
    import json

    from samples import compare_spark_grouping as grouping

    q = torch.zeros(1, 4, 2, 128)
    arm = dict(gram=torch.zeros(2, 128, 128), v=torch.eye(128, dtype=torch.double)[None, :, -16:].expand(2, -1, -1),
               counts=torch.ones(2), keys=torch.ones(2, 4, dtype=torch.bool), order=torch.arange(4),
               lse=torch.zeros(2), y=q)
    monkeypatch.setattr(grouping, "observe", lambda *args: arm)
    result = grouping.compare(q, q, q, 0.2, 4)
    for name in ("torch", "fp64_basis"):
        assert result[name]["max_relative_residual"] == 0
    json.dumps(result, allow_nan=False)


def test_benchmark_output_only_baseline(monkeypatch):
    import json
    from types import SimpleNamespace
    from unittest.mock import create_autospec

    from samples import benchmark_spark_lse as bench

    args = SimpleNamespace(seed=42, dtype="float16", heads=2, width=64, keep=0.2, repeats=1, query_samples=3)
    monkeypatch.setattr(bench, "measure", lambda run, repeats, device: (run(), {"first_call_ms": 1}))
    monkeypatch.setattr(bench.ck, "spark_attention_with_lse",
                        lambda q, k, v, **kw: (q, torch.zeros(1, 2, 8)))
    monkeypatch.setattr(cuda, "sol_attn", lambda q, k, v, **kw: q)
    baseline = create_autospec(bench.ck.int8_attention, side_effect=lambda q, k, v, *, scale: torch.zeros_like(q))
    monkeypatch.setattr(bench.ck, "int8_attention", baseline)
    result = bench.run_size(8, args, torch.device("cpu"))
    assert result["dense_int8"] == {"first_call_ms": 1, "image_output_relative_rms": 1.0}
    assert "image_lse_abs_error_nats" in result["spark"]
    json.dumps(result, allow_nan=False)
