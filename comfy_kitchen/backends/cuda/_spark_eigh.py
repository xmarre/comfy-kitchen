"""Opt-in FP32 grouped-key solver. Only bind the cuSOLVER already loaded by torch.

PyTorch 2.10's FP32 eigh dispatch uses one syevj per matrix for n=128.
XsyevBatched solves the entire packed batch, including all eigenvectors, in
one library call. The basis can change sign or rotate. Never infer routing
equivalence from a small residual.
"""
import ctypes as ct
import logging
import os
import sys
import threading
from collections import Counter
from functools import cache

import torch

API_VERSION = 1
_state = threading.local()
_log = logging.getLogger(__name__)


def counts():
    """Thread-local completed dispatches, for scoped benchmark deltas."""
    return dict(getattr(_state, "counts", {}))


class _UnavailableError(Exception):
    pass


def _check(status):
    if status:
        raise _UnavailableError(f"cuSOLVER status {status}")


@cache
def _library():
    # Avoid loading a different system toolkit into the torch process.
    if sys.platform != "linux" or not hasattr(os, "RTLD_NOLOAD"):
        return None
    try:
        with open("/proc/self/maps", encoding="utf-8", errors="replace") as maps:
            paths = {line.split(None, 5)[-1].strip() for line in maps if "/libcusolver.so." in line}
        if len(paths) != 1:
            return None
        lib = ct.CDLL(paths.pop(), mode=os.RTLD_NOLOAD | os.RTLD_LOCAL)
        p, i, n, z = ct.c_void_p, ct.c_int, ct.c_int64, ct.c_size_t
        common = [p, p, i, i, n, i, p, n, i, p, i]
        for name, args in {
            "Create": [ct.POINTER(p)], "Destroy": [p], "SetStream": [p, p],
            "CreateParams": [ct.POINTER(p)], "DestroyParams": [p],
            "XsyevBatched_bufferSize": [*common, ct.POINTER(z), ct.POINTER(z), n],
            "XsyevBatched": [*common, p, z, p, z, p, n],
        }.items():
            fn = getattr(lib, "cusolverDn" + name)
            fn.argtypes, fn.restype = args, i
        return lib
    except (OSError, AttributeError):
        return None


class _Solver:
    """One handle per thread and device. Workspaces and inputs never escape a solve."""

    def __init__(self, lib):
        self.lib = lib
        self.handle, self.params = ct.c_void_p(), ct.c_void_p()
        _check(lib.cusolverDnCreate(ct.byref(self.handle)))
        _check(lib.cusolverDnCreateParams(ct.byref(self.params)))

    def __del__(self):
        if self.params:
            self.lib.cusolverDnDestroyParams(self.params)
        if self.handle:
            self.lib.cusolverDnDestroy(self.handle)

    def solve(self, gram, rank):
        batch, n, _ = gram.shape
        _check(self.lib.cusolverDnSetStream(self.handle, torch.cuda.current_stream().cuda_stream))
        # Column-major, lower triangle, compute vectors. Clone even for a
        # transposed input: cuSOLVER overwrites A and a retry needs the original.
        a = gram.mT.clone(memory_format=torch.contiguous_format)
        w = gram.new_empty((batch, n))
        info = gram.new_empty((batch,), dtype=torch.int32)
        # CUSOLVER_EIG_MODE_VECTOR=1, CUBLAS_FILL_MODE_LOWER=0, CUDA_R_32F=0.
        args = (self.handle, self.params, 1, 0, n, 0, a.data_ptr(), n, 0, w.data_ptr(), 0)
        gpu, cpu = ct.c_size_t(), ct.c_size_t()
        _check(self.lib.cusolverDnXsyevBatched_bufferSize(
            *args, ct.byref(gpu), ct.byref(cpu), batch))
        work = gram.new_empty(gpu.value, dtype=torch.uint8)
        host = torch.empty(cpu.value, dtype=torch.uint8, device="cpu")
        _check(self.lib.cusolverDnXsyevBatched(
            *args, work.data_ptr(), gpu.value, host.data_ptr(), cpu.value, info.data_ptr(), batch))
        # One host decision for all heads, after device checks. Keeps both
        # workspaces alive through completion. This path is not capture-safe.
        if not bool(_valid(gram, w, a.mT, info, rank)):
            raise _UnavailableError("convergence, order or eigenpair check failed")
        return a.mT


def _valid(gram, w, vectors, info, rank):
    # Check the consumed eigenpairs independently of TF32 matmul settings.
    # Gram is symmetric by construction. A degenerate or unresolved rank cut
    # is accepted: grouping consumes only an orthonormal basis of a top-rank
    # invariant subspace, any such basis is as valid as the PyTorch result
    # (which chooses an equally arbitrary one), and a Gram matrix of rank
    # below the cut (few distinct key directions, zero or constant keys) has
    # no gap by construction.
    v = vectors[..., -rank:].double()
    residual = torch.bmm(gram.double(), v) - v * w[:, None, -rank:]
    orth = torch.bmm(v.mT, v) - torch.eye(rank, dtype=v.dtype, device=v.device)
    scale = w[:, -1]
    return ((info == 0).all() & torch.isfinite(w).all() & (w[:, 1:] >= w[:, :-1]).all()
            & (residual.norm(dim=(1, 2)) <= 2e-5 * scale).all()
            & (orth.norm(dim=(1, 2)) <= 2e-5).all())


def candidate(gram, rank):
    if not hasattr(_state, "counts"):
        _state.counts = Counter()
    try:
        if (gram.device.type != "cuda" or gram.dtype != torch.float32 or gram.requires_grad
                or gram.ndim != 3 or gram.shape[1:] != (128, 128)
                or not 1 < len(gram) <= 65535 or rank != 16 or torch.version.hip
                or torch.are_deterministic_algorithms_enabled()):
            raise _UnavailableError("unsupported input or deterministic mode")
        with torch.cuda.device(gram.device):
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("grouped Spark basis computation cannot be captured")
            lib = _library()
            if lib is None:
                raise _UnavailableError("no unique loaded cuSOLVER with XsyevBatched")
            if not hasattr(_state, "solvers"):
                _state.solvers = {}
            key = (os.getpid(), gram.device)
            if key not in _state.solvers:
                _state.solvers[key] = _Solver(lib)
            result = _state.solvers[key].solve(gram, rank)
    except _UnavailableError as exc:
        _state.counts["fallback"] += 1
        if _state.counts["fallback"] == 1:
            _log.warning("Spark basis falling back to torch.linalg.eigh: %s", exc)
        return None
    _state.counts["batched"] += 1
    if _state.counts["batched"] == 1:
        _log.info("Spark basis using cuSOLVER XsyevBatched v%d", API_VERSION)
    return result
