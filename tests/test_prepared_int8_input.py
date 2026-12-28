# SPDX-FileCopyrightText: Copyright (c) 2026 Comfy Org. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import pytest
import torch

from comfy_kitchen.backends import cuda
from comfy_kitchen.registry import registry
from comfy_kitchen.tensor import QuantizedTensor, TensorWiseINT8Layout

from .conftest import requires_cuda_backend

EPS = 1e-5


def quantized(n, k, dtype, device="cpu"):
    return QuantizedTensor.from_float(
        torch.randn(n, k, dtype=dtype, device=device) * 0.02,
        "TensorWiseINT8Layout", per_channel=True, convrot=True, convrot_groupsize=256)


def rms_adaln(x, scale, shift, split):
    """Reference in float32, rounded once to the activation dtype."""
    segments = [slice(None)] if split is None else [slice(None, split), slice(split, None)]
    parts = []
    for i, rows in enumerate(segments):
        part = x[:, rows].float()
        part = part * torch.rsqrt(part.square().mean(-1, keepdim=True) + EPS)
        parts.append(part * (1 + scale[:, i:i + 1].float()) + shift[:, i:i + 1].float())
    return torch.cat(parts, 1).to(x.dtype)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@torch.inference_mode()
def test_projections_match_separate_linears(dtype):
    x = torch.randn(2, 11, 512, dtype=dtype)
    weights = [quantized(n, 512, dtype) for n in (256, 64, 512)]
    with registry.use_backend("eager"):
        rows = TensorWiseINT8Layout.prepare_input(x)
        for weight in weights:
            assert rows.accepts(weight)
            assert torch.equal(rows.linear(weight), torch.nn.functional.linear(x, weight))


@pytest.mark.parametrize("items", [1, 2])
@pytest.mark.parametrize("shared", [False, True])
@pytest.mark.parametrize("split", [None, 1, 7])
@torch.inference_mode()
def test_modulated_input_and_residual(items, shared, split):
    dtype, k, n = torch.bfloat16, 512, 256
    groups, segments = 1 if shared else items, 1 if split is None else 2
    x = torch.randn(items, 9, k, dtype=dtype) * 3
    scale, shift = torch.randn(2, groups, segments, k, dtype=dtype)
    weight = quantized(n, k, dtype)
    residual = torch.randn(items, 9, n, dtype=dtype)
    residual_scale = torch.randn(groups, segments, n, dtype=dtype)
    with registry.use_backend("eager"):
        rows = TensorWiseINT8Layout.prepare_rms_adaln_input(x, scale, shift, EPS, split)
        expected = torch.nn.functional.linear(rms_adaln(x, scale, shift, split), weight)
        projected = rows.linear(weight)
        assert (projected.float() - expected.float()).norm() < 2e-3 * expected.float().norm()
        cut = 9 if split is None else split
        expected = torch.cat([torch.addcmul(residual[:, :cut], projected[:, :cut], residual_scale[:, :1])]
                             + ([] if split is None else
                                [torch.addcmul(residual[:, cut:], projected[:, cut:], residual_scale[:, 1:])]), 1)
        before = residual.clone()
        out = rows.linear(weight, residual, residual_scale, split)
        assert torch.equal(out, expected) and torch.equal(residual, before)
        assert rows.linear(weight, residual, residual_scale, split, inplace=True) is residual
        assert torch.equal(residual, expected)


@pytest.mark.parametrize("transform", ["swiglu", "sigmoid_gate"])
@torch.inference_mode()
def test_gated_input(transform):
    x, other = torch.randn(2, 1, 9, 512, dtype=torch.bfloat16)
    weight = quantized(64, 512, torch.bfloat16)
    active = torch.nn.functional.silu(x) * other if transform == "swiglu" else x * other.sigmoid()
    with registry.use_backend("eager"):
        rows = TensorWiseINT8Layout.prepare_gated_input(x, other, transform)
        assert torch.equal(rows.linear(weight), torch.nn.functional.linear(active, weight))
        assert TensorWiseINT8Layout.prepare_gated_input(x, other[:, :4], transform) is NotImplemented
        assert TensorWiseINT8Layout.prepare_gated_input(x, other, "relu") is NotImplemented


@torch.inference_mode()
def test_unsupported_inputs_and_weights():
    dtype = torch.bfloat16
    x = torch.randn(1, 9, 512, dtype=dtype)
    prepare = TensorWiseINT8Layout.prepare_input
    with registry.use_backend("eager"):
        assert prepare(x.float()) is NotImplemented
        assert prepare(x[..., :300]) is NotImplemented
        assert prepare(x.mT) is NotImplemented
        with torch.inference_mode(False), torch.enable_grad():
            assert prepare(torch.zeros(1, 9, 512, dtype=dtype)) is NotImplemented
        rows = prepare(x)
        plain = torch.randn(64, 512, dtype=dtype)
        unrotated = QuantizedTensor.from_float(plain, "TensorWiseINT8Layout", per_channel=True)
        for weight in (plain, unrotated, quantized(64, 256, dtype), quantized(64, 512, dtype).t()):
            assert not rows.accepts(weight)
            with pytest.raises(ValueError, match="does not match"):
                rows.linear(weight)
        weight, one = quantized(64, 512, dtype), torch.ones(1, 1, 64, dtype=dtype)
        for residual, scale, split in (
                (torch.zeros(1, 9, 32, dtype=dtype), one, None),
                (torch.zeros(1, 9, 64), one, None),
                (torch.zeros(1, 9, 64, dtype=dtype), one.float(), None),
                (torch.zeros(1, 9, 64, dtype=dtype), one, 4),
                (torch.zeros(1, 9, 64, dtype=dtype), one.expand(1, 2, 64), 9)):
            with pytest.raises(ValueError):
                rows.linear(weight, residual, scale, split)


@torch.inference_mode()
def test_cuda_residual_ranges(monkeypatch):
    """Each range runs in the fused epilogue on its own views, or falls back for that range only."""
    q = torch.randint(-127, 128, (12, 512), dtype=torch.int8)
    scales, weight_scale = torch.rand(12, 1), torch.rand(64)
    weight = torch.randint(-127, 128, (64, 512), dtype=torch.int8)
    residual = torch.randn(12, 64, dtype=torch.bfloat16)
    ranges = [(first, last, torch.randn(64, dtype=torch.bfloat16)) for first, last in ((0, 1), (1, 6), (6, 12))]
    product = (q.float() @ weight.float().T * scales * weight_scale).bfloat16()
    expected = torch.cat([torch.addcmul(residual[a:b], product[a:b], scale) for a, b, scale in ranges])
    calls = []

    class Extension:
        @staticmethod
        def cutlass_int8_dequant_residual(a, b, xs, ws, bias, scale, source, out, code, stream):
            calls.append(("fused", len(a)))
            if len(a) == 6:
                return False
            value = (a.float() @ b.float().T * xs * ws).bfloat16()
            out.copy_(torch.addcmul(source, value, scale))
            return True

    def linear(x, w, ws, *, out_dtype, convrot, prepared):
        calls.append(("linear", len(x)))
        return (prepared[0].float() @ w.float().T * prepared[1] * ws).to(out_dtype)

    monkeypatch.setattr(cuda, "_C", Extension)
    monkeypatch.setattr(cuda, "_int8_linear", linear)
    monkeypatch.setattr(cuda, "_wrap_for_dlpack", lambda t: t)
    monkeypatch.setattr(cuda, "_empty_cuda_tensor", lambda device, dtype: torch.empty(0, dtype=dtype))
    monkeypatch.setattr(cuda, "_cuda_device_supports_cutlass_int8_dequant", lambda t: True)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device: type("Stream", (), {"cuda_stream": 0}))
    out = cuda._int8_rows_linear(q, scales, weight, weight_scale, torch.bfloat16, residual, ranges, torch.empty_like(residual))
    assert calls == [("linear", 1), ("fused", 5), ("fused", 6), ("linear", 6)] and torch.equal(out, expected)
    cuda._int8_rows_linear(q, scales, weight, weight_scale, torch.bfloat16, residual, ranges, residual)
    assert torch.equal(residual, expected)


@requires_cuda_backend
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("items,split", [(1, None), (1, 1), (1, 100), (2, None), (2, 100)])
@pytest.mark.parametrize("k", [3072, 5376, 6144])
@torch.inference_mode()
def test_cuda_matches_unfused_operators(dtype, items, split, k):
    import comfy_kitchen as ck

    if torch.cuda.get_device_capability() < (8, 6):
        pytest.skip("requires the fast ConvRot quantizer")
    segments = 1 if split is None else 2
    x = torch.randn(items, 257, k, dtype=dtype, device="cuda") * 3
    scale, shift = torch.randn(2, items, segments, k, dtype=dtype, device="cuda")
    weight = quantized(256, k, dtype, "cuda")
    residual = torch.randn(items, 257, 256, dtype=dtype, device="cuda")
    gate = torch.randn(items, segments, 256, dtype=dtype, device="cuda")
    with registry.use_backend("cuda"):
        bounds = [slice(None)] if split is None else [slice(None, split), slice(split, None)]
        modulated = torch.cat([ck.rms_adaln(x[:, b].contiguous(), scale[:, i:i + 1], shift[:, i:i + 1], EPS)
                               for i, b in enumerate(bounds)], 1)
        expected = TensorWiseINT8Layout.prepare_input(modulated)
        rows = TensorWiseINT8Layout.prepare_rms_adaln_input(x, scale, shift, EPS, split)
        assert rows is not NotImplemented
        # The two kernels sum the squares in a different order, so single codes can differ by one step.
        delta = (rows._rows.int() - expected._rows.int()).abs()
        assert delta.max() <= 1 and delta.float().mean() < 1e-2
        assert torch.allclose(rows._scales, expected._scales, rtol=1e-2, atol=0)
        projected = rows.linear(weight).float()
        reference = torch.cat([residual[:, b].float() + projected[:, b] * gate[:, i:i + 1].float()
                               for i, b in enumerate(bounds)], 1)
        out = rows.linear(weight, residual, gate, split)
        assert torch.allclose(out.float(), reference, rtol=1e-2, atol=1e-2)
        assert rows.linear(weight, residual, gate, split, inplace=True) is residual
        assert torch.equal(residual, out)


@requires_cuda_backend
@torch.inference_mode()
def test_gate_tables_during_capture():
    if torch.cuda.get_device_capability()[0] < 9:
        pytest.skip("requires SM90 or later")
    x, other = torch.randn(2, 1, 64, 6144, dtype=torch.bfloat16, device="cuda")
    weight = quantized(256, 6144, torch.bfloat16, "cuda")
    prepare = TensorWiseINT8Layout.prepare_gated_input
    cuda._gated_convrot_lut.cache_clear()
    cuda._gated_convrot_luts_ready.clear()
    with registry.use_backend("cuda"):
        with torch.cuda.graph(torch.cuda.CUDAGraph()):
            assert prepare(x, other, "swiglu") is NotImplemented
        TensorWiseINT8Layout.warm_gated_input(x.device, x.dtype)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = prepare(x, other, "swiglu").linear(weight)
        x.neg_()
        graph.replay()
        assert torch.equal(out, prepare(x, other, "swiglu").linear(weight))
