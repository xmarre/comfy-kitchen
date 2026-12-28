# SPDX-FileCopyrightText: Copyright (c) 2025 Comfy Org. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tensor-wise INT8 quantization layout.

This provides a QuantizedTensor layout for tensor-wise INT8 quantization.
"""

from __future__ import annotations

import contextlib
import dataclasses
import logging
import math
from dataclasses import dataclass

import torch

import comfy_kitchen as ck
from comfy_kitchen.exceptions import NoCapableBackendError
from comfy_kitchen.registry import registry

from .base import (
    BaseLayoutParams,
    QuantizedLayout,
    QuantizedTensor,
    dequantize_args,
    get_cuda_capability,
    register_layout_op,
)

logger = logging.getLogger(__name__)

_INT8_DEQUANT_DTYPE_TO_CODE = {
    torch.float32: 0,
    torch.float16: 1,
    torch.bfloat16: 2,
}


def _dtype_code(dtype: torch.dtype) -> int:
    try:
        return _INT8_DEQUANT_DTYPE_TO_CODE[dtype]
    except KeyError:
        raise ValueError(f"Unsupported INT8 output dtype: {dtype}") from None


def _row_major(qdata: torch.Tensor, params) -> torch.Tensor:
    """Row-major (N, K) codes; a copy when the resident weight is in the tiled B order."""
    if not params.tiled:
        return qdata
    n, k = qdata.shape
    return qdata.view(n // 256, k // 64, 256, 64).transpose(1, 2).reshape(n, k)


def _has_native_fusion(func_name: str, kwargs: dict) -> bool:
    """Whether ``func_name`` would dispatch to a native kernel for ``kwargs``.

    The eager fused ops only re-compose the unfused ops, so without a native
    kernel the caller's unfused path is at least as fast. An explicit backend
    override (e.g. ``use_backend("eager")`` in tests) is honored.
    """
    if getattr(registry._thread_local, "backend_override", None) is not None:
        return True
    try:
        return registry.get_capable_backend(func_name, kwargs) != "eager"
    except NoCapableBackendError:
        return False


class PreparedInt8Input:
    """INT8 ConvRot rows of one activation, ready for any number of projections.

    The rows do not depend on a weight. A caller can therefore resolve, patch and
    release one weight at a time, and can mix these projections with others that
    need the floating-point activation. The rows are valid on the stream that
    prepared them, and callers must not keep them across a change of the source.
    """

    __slots__ = ("_backend", "_rows", "_scales", "device", "dtype", "shape")

    def __init__(self, shape, dtype, rows, scales, backend):
        self.shape = shape
        self.dtype = dtype
        self.device = rows.device
        self._rows = rows
        self._scales = scales
        self._backend = backend

    def accepts(self, weight) -> bool:
        """Whether linear() can multiply by this weight."""
        return _convrot_operand(weight, self.shape, self.device) is not None

    def linear(self, weight: QuantizedTensor, residual: torch.Tensor | None = None,
               residual_scale: torch.Tensor | None = None, split: int | None = None,
               inplace: bool = False) -> torch.Tensor:
        """Bias-free projection of the prepared activation.

        With residual, the result is ``residual + residual_scale * projection``;
        inplace writes it to residual. residual_scale is [1 or B, S, N] in the
        activation dtype. S is 2 when split is given: rows of each item from
        split on use the second scale.
        """
        operand = _convrot_operand(weight, self.shape, self.device)
        if operand is None:
            raise ValueError("the weight does not match the prepared INT8 activation")
        weight, weight_scale = operand
        if residual is None:
            out = self._backend._int8_rows_linear(self._rows, self._scales, weight, weight_scale, self.dtype)
            return out.reshape(*self.shape[:-1], weight.shape[0])
        n = weight.shape[0]
        if (tuple(residual.shape) != (*self.shape[:-1], n) or residual.dtype != self.dtype
                or residual.device != self.device or not residual.is_contiguous()):
            raise ValueError("residual must be contiguous and match the projection's shape, dtype and device")
        if residual_scale.dtype != self.dtype or residual_scale.device != self.device:
            raise ValueError("residual_scale must match the activation's dtype and device")
        ranges = _modulation_ranges(residual_scale, self.shape, n, split)
        out = residual if inplace else torch.empty_like(residual)
        self._backend._int8_rows_linear(self._rows, self._scales, weight, weight_scale, self.dtype,
                                        residual.view(-1, n), ranges, out.view(-1, n))
        return out


def _device_scope(x):
    return torch.cuda.device(x.device) if x.is_cuda else contextlib.nullcontext()


def _modulation_segments(modulation, shape, width, split):
    """Validate [1 or items, segments, width] modulation of ``shape`` activations."""
    items, item_rows = shape[0], math.prod(shape[1:-1])
    segments = 1 if split is None else 2
    if split is not None and not 0 < split < item_rows:
        raise ValueError(f"split must be inside the {item_rows} rows of an item, got {split}")
    if modulation.ndim != 3 or modulation.shape[0] not in (1, items) or tuple(modulation.shape[1:]) != (segments, width):
        raise ValueError(f"modulation must be [1 or {items}, {segments}, {width}], got {tuple(modulation.shape)}")
    return items, item_rows


def _modulation_ranges(modulation, shape, width, split):
    items, item_rows = _modulation_segments(modulation, shape, width, split)
    if split is None and modulation.shape[0] == 1:
        return [(0, items * item_rows, modulation[0, 0])]
    bounds = [(0, item_rows)] if split is None else [(0, split), (split, item_rows)]
    return [(item * item_rows + first, item * item_rows + last,
             modulation[item if modulation.shape[0] > 1 else 0, segment])
            for item in range(items) for segment, (first, last) in enumerate(bounds)]


def _convrot_operand(weight, shape, device):
    """(codes, scale) when weight can multiply INT8 ConvRot rows of shape, else None."""
    if type(weight) is not QuantizedTensor or weight._layout_cls != "TensorWiseINT8Layout":
        return None
    p, w = weight._params, weight._qdata
    scale = p.scale
    rows = math.prod(shape[:-1])
    if (not p.is_weight or p.tiled or p.transposed or not p.convrot
            or p.convrot_groupsize != 256 or w.ndim != 2 or not w.numel()
            or tuple(p.orig_shape) != tuple(w.shape) or w.shape[0] % 16
            or w.shape[1] != shape[-1] or w.dtype != torch.int8
            or max(rows * shape[-1], w.numel(), rows * w.shape[0]) >= 2**31
            or w.device != device or not w.is_contiguous()
            or not isinstance(scale, torch.Tensor) or scale.device != device or scale.dtype != torch.float32
            or not scale.is_contiguous() or scale.numel() not in (1, w.shape[0])):
        return None
    if w.is_cuda:
        if w.data_ptr() % 16:
            return None
        if scale.data_ptr() % 16:
            scale = scale.clone()
    return w, scale


def _convrot_rows_backend(x):
    """The backend that runs INT8 linear on x, when it can also share prepared rows."""
    if (torch.compiler.is_compiling() or torch.is_grad_enabled() or type(x) is not torch.Tensor
            or x.ndim < 2 or not x.numel() or not x.is_contiguous() or x.shape[-1] % 256
            or x.dtype not in (torch.float16, torch.bfloat16) or torch.is_autocast_enabled(x.device.type)):
        return None
    if x.device.type == "cpu":
        from comfy_kitchen.backends.eager import quantization as backend
    elif x.is_cuda and not torch.version.hip:
        from comfy_kitchen.backends import cuda as backend
        if not backend._aligned16(x):
            return None
    else:
        return None
    k = x.shape[-1]
    # Empty tensors carry the dtypes and devices of the backend constraints without an allocation.
    kwargs = {"x": x, "weight": x.new_empty((0, k), dtype=torch.int8),
              "weight_scale": x.new_empty(0, dtype=torch.float32), "bias": None, "out_dtype": x.dtype,
              "convrot": True, "convrot_groupsize": 256, "input_act": None,
              "input_act_weight": None, "input_act_eps": 0., "residual": None, "residual_scale": None}
    try:
        if registry.get_implementation("int8_linear", kwargs=kwargs) is not backend.int8_linear:
            return None
    except NoCapableBackendError:
        return None
    return backend


class TensorWiseINT8Layout(QuantizedLayout):
    """Tensor-wise INT8 quantization (from dxqb/OneTrainer).

    Simpler approach than block-wise:
    - Weights: Single scale per tensor
    - Activations: Per-row scales (dynamic quantization)

    Uses torch._int_mm/cuBLASLt IMMA for fast matmul.

    Example:
        >>> w = torch.randn(512, 4096, device="cuda", dtype=torch.bfloat16)
        >>> qt = QuantizedTensor.from_float(w, "TensorWiseINT8Layout")
        >>> qt.shape
        torch.Size([512, 4096])

    Note:
        Requires SM >= 7.5 (Turing) for INT8 tensor core support.
    """

    MIN_SM_VERSION = (7, 5)

    @dataclass(frozen=True)
    class Params(BaseLayoutParams):
        """Tensor-wise INT8 layout parameters.

        Inherits scale, orig_dtype, orig_shape from BaseLayoutParams.
        """

        is_weight: bool = True
        convrot: bool = False
        convrot_groupsize: int = 256
        transposed: bool = False
        # qdata bytes are in the HIP big-tile GEMM's B order ([N/256][K/64][256][64])
        # instead of row-major; the tensor keeps its logical (N, K) shape.
        tiled: bool = False

        def _tensor_fields(self) -> list[str]:
            return ["scale"]

    @classmethod
    def quantize(
        cls,
        tensor: torch.Tensor,
        scale: torch.Tensor | float | str | None = None,
        stochastic_rounding: int | None = 0,
        inplace_ops: bool = False,
        is_weight: bool = True,
        per_channel: bool = False,
        convrot: bool = False,
        convrot_groupsize: int = 256,
        **kwargs,
    ) -> tuple[torch.Tensor, Params]:
        """Quantize a tensor to INT8 with tensorwise or rowwise scaling.

        Args:
            tensor: Input tensor to quantize.
            scale: Optional tensorwise scale. "recalculate" recomputes from tensor absmax.
            stochastic_rounding: Seed for stochastic rounding. Disabled when <= 0.
            inplace_ops: Kept for ComfyUI compatibility. INT8 quantization does not mutate input.
            is_weight: If True, use tensorwise or per-channel scale. If False, use per-row.
            per_channel: If True and is_weight, use per-channel (row-wise) scaling.
            convrot: If True, apply orthogonal group-wise Hadamard rotation to weight.
            convrot_groupsize: Group size for Hadamard rotation.
            **kwargs: Additional arguments (ignored).

        Returns:
            Tuple of (quantized_data, params).
        """
        orig_dtype = tensor.dtype
        orig_shape = tuple(tensor.shape)

        if convrot:
            if not is_weight:
                raise ValueError("convrot is only supported when is_weight is True")
            if not per_channel:
                raise ValueError("convrot is only supported when per_channel is True")

        if convrot:
            impl = registry.get_implementation(
                "quantize_int8_convrot_weight",
                kwargs={"weight": tensor, "group_size": convrot_groupsize, "stochastic_rounding": stochastic_rounding},
            )
            qdata, qscale = impl(tensor, convrot_groupsize, stochastic_rounding=stochastic_rounding)
        elif is_weight:
            if per_channel:
                impl = registry.get_implementation(
                    "quantize_int8_rowwise",
                    kwargs={"x": tensor, "stochastic_rounding": stochastic_rounding},
                )
                qdata, qscale = impl(tensor, stochastic_rounding=stochastic_rounding)
            else:
                impl = registry.get_implementation(
                    "quantize_int8_tensorwise",
                    kwargs={"x": tensor, "scale": scale, "stochastic_rounding": stochastic_rounding},
                )
                qdata, qscale = impl(tensor, scale=scale, stochastic_rounding=stochastic_rounding)
        else:
            impl = registry.get_implementation(
                "quantize_int8_rowwise",
                kwargs={"x": tensor, "stochastic_rounding": stochastic_rounding},
            )
            qdata, qscale = impl(tensor, stochastic_rounding=stochastic_rounding)

        params = cls.Params(
            scale=qscale,
            orig_dtype=orig_dtype,
            orig_shape=orig_shape,
            is_weight=is_weight,
            convrot=convrot,
            convrot_groupsize=convrot_groupsize,
        )
        return qdata, params

    @classmethod
    def dequantize(cls, qdata: torch.Tensor, params: Params) -> torch.Tensor:
        """Dequantize INT8 data back to original dtype.

        Args:
            qdata: Quantized INT8 data.
            params: Layout parameters including scale.

        Returns:
            Dequantized tensor.
        """
        output_dtype_code = _INT8_DEQUANT_DTYPE_TO_CODE.get(params.orig_dtype, 0)
        qdata = _row_major(qdata, params)
        if getattr(params, "convrot", False):
            result = torch.ops.comfy_kitchen.dequantize_int8_convrot_weight_dtype(
                qdata, params.scale, params.convrot_groupsize, output_dtype_code
            )
        else:
            result = torch.ops.comfy_kitchen.dequantize_int8_simple_dtype(qdata, params.scale, output_dtype_code)
        return result.to(params.orig_dtype)

    @classmethod
    def dequantize_embedding(cls, qdata: torch.Tensor, params: Params, indices: torch.Tensor) -> torch.Tensor:
        """Gather rows from an INT8 embedding table and dequantize only those rows.

        Embedding counterpart of ``dequantize``, which would materialize the whole ``[vocab, dim]``
        table to read a few rows. Un-rotates if ``params.convrot``. Returns ``[*indices.shape, dim]``.
        """
        output_dtype_code = _INT8_DEQUANT_DTYPE_TO_CODE.get(params.orig_dtype, 0)
        group_size = params.convrot_groupsize if getattr(params, "convrot", False) else 0
        result = torch.ops.comfy_kitchen.dequantize_int8_embedding(
            qdata, params.scale, indices, group_size, output_dtype_code, params.tiled
        )
        return result.to(params.orig_dtype)

    @classmethod
    def get_plain_tensors(cls, qtensor: QuantizedTensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Extract raw tensors for computation.

        Args:
            qtensor: Quantized tensor.

        Returns:
            Tuple of (row-major quantized_data, scale).
        """
        return _row_major(qtensor._qdata, qtensor._params), qtensor._params.scale

    @classmethod
    def optimize_for_gemm(cls, weight: QuantizedTensor, storage: torch.Tensor) -> QuantizedTensor:
        """Reorder a resident per-channel weight into the HIP big-tile GEMM's B layout.

        The relayout is in place: every 256-row group occupies the same bytes before
        and after, so the caller's buffer and neighbours are untouched. The tiled
        weight uses small-M or large-M kernels at execution time; other callers
        can obtain a row-major copy from get_plain_tensors."""
        qdata, params = weight._qdata, weight._params
        if (
            params.tiled
            or params.transposed
            or not params.is_weight
            or params.orig_dtype != torch.bfloat16
            or qdata.ndim != 2
            or qdata.numel() == 0
            or not qdata.is_cuda
            or torch.version.hip is None
            or not registry.is_available("hip")
        ):
            return weight
        n, k = qdata.shape
        if (
            n % 256 != 0 or k % 128 != 0
            or (params.convrot and params.convrot_groupsize != 256)
            or not qdata.is_contiguous()
        ):
            return weight
        from comfy_kitchen.backends.hip import _has_nonduplicated_wmma

        if not _has_nonduplicated_wmma(qdata.device):
            return weight
        if storage.dtype != torch.uint8 or storage.ndim != 1 or not storage.is_contiguous() or storage.device != qdata.device:
            raise ValueError("resident storage must be a contiguous byte buffer on the weight's device")
        start = qdata.data_ptr() - storage.data_ptr()
        if start < 0 or start + qdata.nbytes > storage.nbytes:
            return weight
        rows = qdata.view(n // 256, 256, k // 64, 64)
        groups = max(1, (16 << 20) // (256 * k))
        for g in range(0, n // 256, groups):
            src = rows[g:g + groups].clone()
            rows[g:g + groups].view(-1, k // 64, 256, 64).copy_(src.transpose(1, 2))
        return QuantizedTensor(qdata, weight._layout_cls, dataclasses.replace(params, tiled=True))

    @classmethod
    def _fusion_operand(cls, weight: QuantizedTensor):
        """Resolve row-major storage needed by compound INT8 operations."""
        if not isinstance(weight, QuantizedTensor) or weight._layout_cls != cls.__name__:
            return None
        params = weight._params
        if params.transposed or params.tiled:
            return None
        return (
            cls.get_plain_tensors(weight)[0].contiguous(),
            params.scale,
            bool(getattr(params, "convrot", False)),
            int(getattr(params, "convrot_groupsize", 256)),
        )

    @classmethod
    def linear_shared_input(cls, x: torch.Tensor, weights: tuple[QuantizedTensor, ...]):
        """Bias-free, inference-only projections of one contiguous input.

        Return NotImplemented before launching work if any member would
        require a different activation transform or execution provider.
        The caller must own the weights for the duration of this call.
        """
        if len(weights) < 2:
            return NotImplemented
        return cls._convrot_projections(x, weights)

    @classmethod
    def prepare_gated_linear(cls, x, other, weight, transform):
        """Prepare a separate-input SwiGLU or sigmoid-gated projection.

        The inputs have identical contiguous shape and dtype. The caller
        owns the weight through the returned callable's invocation, on the
        preparing stream. The callable keeps only the INT8 activation and
        scales alive. Unsupported cases return NotImplemented before GEMM.
        """
        if (transform not in ("swiglu", "sigmoid_gate") or type(other) is not torch.Tensor
                or other.shape != x.shape or other.device != x.device or other.dtype != x.dtype
                or not other.is_contiguous()):
            return NotImplemented
        return cls._convrot_projections(x, (weight,), other=other, transform=transform)

    @classmethod
    def prepare_input(cls, x: torch.Tensor):
        """Rotate and quantize x once for several projections.

        Returns a PreparedInt8Input, or NotImplemented before any launch when the
        installed INT8 linear cannot share its quantized rows.
        """
        backend = _convrot_rows_backend(x)
        if backend is None:
            return NotImplemented
        with _device_scope(x):
            rows = backend._quantize_int8_convrot_rows(x.view(-1, x.shape[-1]))
        return NotImplemented if rows is NotImplemented else PreparedInt8Input(x.shape, x.dtype, *rows, backend)

    @classmethod
    def prepare_rms_adaln_input(cls, x: torch.Tensor, scale: torch.Tensor, shift: torch.Tensor,
                                eps: float, split: int | None = None):
        """prepare_input(rms_adaln(x, scale, shift, eps)) without the intermediate.

        x is [B, ..., K]. scale and shift are [1 or B, S, K] in x's dtype. S is 2
        when split is given: rows of each item from split on use the second
        modulation row. The kernel rounds the modulated value to x's dtype, as
        rms_adaln does.
        """
        backend = _convrot_rows_backend(x)
        if backend is None or scale.dtype != x.dtype or shift.dtype != x.dtype or scale.shape != shift.shape:
            return NotImplemented
        k = x.shape[-1]
        _, item_rows = _modulation_segments(scale, x.shape, k, split)
        with _device_scope(x):
            rows = backend._quantize_int8_rms_affine_convrot(
                x.view(-1, k), scale.reshape(-1, k).contiguous(), shift.reshape(-1, k).contiguous(),
                item_rows, item_rows if split is None else split, eps)
        return NotImplemented if rows is NotImplemented else PreparedInt8Input(x.shape, x.dtype, *rows, backend)

    @staticmethod
    def warm_gated_input(device: torch.device, dtype: torch.dtype) -> None:
        """Build the gate tables, which prepare_gated_input() cannot build during CUDA graph capture."""
        if device.type == "cuda" and not torch.version.hip and dtype in (torch.float16, torch.bfloat16):
            from comfy_kitchen.backends import cuda

            with torch.cuda.device(device):
                if not torch.cuda.is_current_stream_capturing():
                    for transform in ("swiglu", "sigmoid_gate"):
                        cuda._gated_convrot_lut(torch.device("cuda", torch.cuda.current_device()), dtype, transform)

    @classmethod
    def prepare_gated_input(cls, x: torch.Tensor, other: torch.Tensor, transform: str):
        """prepare_input(silu(x) * other) for "swiglu", prepare_input(x * sigmoid(other)) for "sigmoid_gate"."""
        backend = _convrot_rows_backend(x)
        if (backend is None or transform not in ("swiglu", "sigmoid_gate") or type(other) is not torch.Tensor
                or other.shape != x.shape or other.device != x.device or other.dtype != x.dtype
                or not other.is_contiguous()):
            return NotImplemented
        k = x.shape[-1]
        with _device_scope(x):
            rows = backend._quantize_int8_gated_convrot(x.view(-1, k), other.view(-1, k), transform)
        return NotImplemented if rows is NotImplemented else PreparedInt8Input(x.shape, x.dtype, *rows, backend)

    @classmethod
    def _convrot_projections(cls, x, weights, *, other=None, transform=None):
        if (torch.compiler.is_compiling() or not torch.is_inference_mode_enabled()
                or type(x) is not torch.Tensor or not x.is_cuda or torch.version.hip
                or x.ndim < 2 or not x.numel() or not x.is_contiguous()
                or x.dtype not in (torch.float16, torch.bfloat16)
                or torch.is_autocast_enabled("cuda")):
            return NotImplemented
        from comfy_kitchen.backends import cuda

        with torch.cuda.device(x.device):
            if torch.cuda.is_current_stream_capturing() or not cuda._aligned16(x):
                return NotImplemented
            operands = []
            for weight in weights:
                operand = _convrot_operand(weight, x.shape, x.device)
                if operand is None:
                    return NotImplemented
                w, scale = operand
                kwargs = {"x": x, "weight": w, "weight_scale": scale, "bias": None, "out_dtype": x.dtype,
                          "convrot": True, "convrot_groupsize": 256, "input_act": None,
                          "input_act_weight": None, "input_act_eps": 0., "residual": None, "residual_scale": None}
                try:
                    if registry.get_implementation("int8_linear", kwargs=kwargs) is not cuda.int8_linear:
                        return NotImplemented
                except NoCapableBackendError:
                    return NotImplemented
                operands.append((w, scale))
            if other is not None:
                w, scale = operands[0]
                return cuda._prepare_gated_convrot_linear(x, other, transform, w, scale)
            return cuda._shared_convrot_linears(x, operands)

    @classmethod
    def fused_rms_modulated(
        cls,
        x: torch.Tensor,
        weight: QuantizedTensor,
        bias: torch.Tensor | None,
        norm_weight: torch.Tensor,
        norm_eps: float,
        modulation_scale: torch.Tensor,
    ):
        # The fused kernels apply one modulation row to every token; a batched
        # (e.g. CFG, B > 1) modulation falls back to the unfused composition.
        width = x.shape[-1]
        if modulation_scale.numel() != width or norm_weight.numel() != width:
            return NotImplemented
        operand = cls._fusion_operand(weight)
        if operand is None:
            return NotImplemented
        qdata, scale, convrot, group_size = operand
        if not _has_native_fusion("int8_linear_rms_modulated", {
            "x": x, "norm_weight": norm_weight,
            "modulation_scale": modulation_scale, "weight": qdata,
            "out_dtype": x.dtype,
        }):
            return NotImplemented
        from comfy_kitchen import int8_linear_rms_modulated

        return int8_linear_rms_modulated(
            x, norm_weight, norm_eps, modulation_scale, qdata, scale,
            bias, x.dtype, convrot=convrot,
            convrot_groupsize=group_size,
        )

    @classmethod
    def linear_input_act(cls, weight: QuantizedTensor, x: torch.Tensor, bias=None,
                         input_act=None, input_act_weight=None, input_act_eps=0.0,
                         residual=None, residual_scale=None):
        params = weight._params
        if params.transposed:
            return NotImplemented
        return ck.int8_linear(
            x, weight._qdata, params.scale, bias, x.dtype,
            convrot=params.convrot, convrot_groupsize=params.convrot_groupsize,
            input_act=input_act, input_act_weight=input_act_weight, input_act_eps=input_act_eps,
            residual=residual, residual_scale=residual_scale, weight_tiled=params.tiled,
        )

    @classmethod
    def state_dict_tensors(cls, qdata: torch.Tensor, params: Params) -> dict[str, torch.Tensor]:
        """Return key suffix → tensor mapping for serialization.

        Args:
            qdata: Quantized data.
            params: Layout parameters.

        Returns:
            Dictionary mapping suffix to tensor.
        """
        if params.tiled:
            raise ValueError("GEMM-optimized weights are resident-only; save the canonical layout")
        return {
            "": qdata,
            "_scale": params.scale,
        }

    @classmethod
    def requantize_kwargs(cls, qtensor: QuantizedTensor) -> dict[str, object]:
        """Return INT8 quantization options needed to preserve this layout."""
        params = qtensor._params
        is_weight = getattr(params, "is_weight", True)
        convrot = getattr(params, "convrot", False)
        return {
            "is_weight": is_weight,
            "per_channel": bool(is_weight and (convrot or params.scale.dim() > 0)),
            "convrot": convrot,
            "convrot_groupsize": getattr(params, "convrot_groupsize", 256),
        }

    @classmethod
    def supports_fast_matmul(cls) -> bool:
        """Check if fast INT8 matmul is available."""
        capability = get_cuda_capability()
        if capability is None:
            return False
        return capability >= cls.MIN_SM_VERSION


# =============================================================================
# INT8 Tensor-wise Operations
# =============================================================================


@register_layout_op(torch.ops.aten.t.default, TensorWiseINT8Layout)
def _handle_int8_transpose(qt, args, kwargs):
    """Handle transpose as a logical flag flip for INT8 tensors."""
    input_tensor = args[0]
    if not isinstance(input_tensor, QuantizedTensor):
        return torch.ops.aten.t.default(*args, **kwargs)

    old = input_tensor._params
    new_params = dataclasses.replace(
        old,
        orig_shape=(old.orig_shape[1], old.orig_shape[0]),
        transposed=not old.transposed,
    )
    return QuantizedTensor(input_tensor._qdata, "TensorWiseINT8Layout", new_params)


@register_layout_op(torch.ops.aten.linear.default, TensorWiseINT8Layout)
def _handle_int8_linear_tensorwise(qt, args, kwargs):
    """INT8 linear for tensor-wise layout: output = input @ weight.T + bias."""
    input_tensor = args[0]
    weight = args[1]
    bias = args[2] if len(args) > 2 else None

    # Fast path: weight is a TensorWiseINT8Layout QuantizedTensor
    if not isinstance(weight, QuantizedTensor) or weight._layout_cls != "TensorWiseINT8Layout":
        return torch.nn.functional.linear(*dequantize_args(args), **dequantize_args(kwargs))
    if getattr(weight._params, "transposed", False):
        return torch.nn.functional.linear(*dequantize_args(args), **dequantize_args(kwargs))

    # If input is already quantized, dequantize it (TensorWise needs dynamic row-wise quant)
    if isinstance(input_tensor, QuantizedTensor):
        input_tensor = input_tensor.dequantize()

    params = weight._params
    out_dtype = kwargs.get("out_dtype", input_tensor.dtype)

    return torch.ops.comfy_kitchen.int8_linear(
        input_tensor.contiguous(),
        weight._qdata.contiguous(),
        params.scale,
        bias,
        _dtype_code(out_dtype),
        params.convrot,
        params.convrot_groupsize,
        weight_tiled=params.tiled,
    )


@register_layout_op(torch.ops.aten.mm.default, TensorWiseINT8Layout)
def _handle_int8_mm_tensorwise(qt, args, kwargs):
    """INT8 matrix multiplication for tensor-wise layout: output = a @ b."""
    input_tensor = args[0]
    weight = args[1]

    # Usually mm is called with weight as the second argument
    if not isinstance(weight, QuantizedTensor) or weight._layout_cls != "TensorWiseINT8Layout":
        return torch.mm(*dequantize_args(args), **dequantize_args(kwargs))

    if isinstance(input_tensor, QuantizedTensor):
        input_tensor = input_tensor.dequantize()

    params = weight._params
    weight_scale = params.scale
    out_dtype = kwargs.get("out_dtype", input_tensor.dtype)

    convrot = getattr(weight._params, "convrot", False)
    convrot_groupsize = getattr(weight._params, "convrot_groupsize", 256)

    if params.transposed:
        # Common decomposition: linear(x, W) -> mm(x, W.t()). Storage is still
        # W [N, K], and logical RHS is W.T [K, N].
        int8_weight = weight._qdata.contiguous()
    elif weight_scale.numel() == 1 and not convrot:
        # A directly quantized RHS [K, N] with a scalar scale can be represented
        # as the [N, K] weight expected by int8_linear.
        int8_weight = TensorWiseINT8Layout.get_plain_tensors(weight)[0].t().contiguous()
    else:
        # Per-row scales belong to the rows of the logical RHS, not output
        # columns, so transposing qdata alone would apply the wrong scales.
        return torch.mm(*dequantize_args(args), **dequantize_args(kwargs))

    return torch.ops.comfy_kitchen.int8_linear(
        input_tensor.contiguous(),
        int8_weight,
        weight_scale,
        None,
        _dtype_code(out_dtype),
        convrot,
        convrot_groupsize,
        weight_tiled=params.tiled and params.transposed,
    )


@register_layout_op(torch.ops.aten.addmm.default, TensorWiseINT8Layout)
def _handle_int8_addmm_tensorwise(qt, args, kwargs):
    """INT8 addmm for tensor-wise layout: output = bias + input @ weight."""
    bias = args[0]
    input_tensor = args[1]
    weight = args[2]

    if not isinstance(weight, QuantizedTensor) or weight._layout_cls != "TensorWiseINT8Layout":
        return torch.addmm(*dequantize_args(args), **dequantize_args(kwargs))

    if isinstance(input_tensor, QuantizedTensor):
        input_tensor = input_tensor.dequantize()

    params = weight._params
    weight_scale = params.scale
    out_dtype = kwargs.get("out_dtype", input_tensor.dtype)

    convrot = getattr(weight._params, "convrot", False)
    convrot_groupsize = getattr(weight._params, "convrot_groupsize", 256)

    if params.transposed:
        int8_weight = weight._qdata.contiguous()
    elif weight_scale.numel() == 1 and not convrot:
        int8_weight = TensorWiseINT8Layout.get_plain_tensors(weight)[0].t().contiguous()
    else:
        return torch.addmm(*dequantize_args(args), **dequantize_args(kwargs))

    return torch.ops.comfy_kitchen.int8_linear(
        input_tensor.contiguous(),
        int8_weight,
        weight_scale,
        bias,
        _dtype_code(out_dtype),
        convrot,
        convrot_groupsize,
        weight_tiled=params.tiled and params.transposed,
    )
