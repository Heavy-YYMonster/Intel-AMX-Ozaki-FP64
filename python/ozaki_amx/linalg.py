"""High-level linear algebra API for Intel Xeon AMX Ozaki-II FP64.

Works zero-copy with NumPy float64 / complex128 C- and F-contiguous arrays, and also
provides a pure-stdlib BufferMatrix path (array.array('d')) so every kernel and solver
can be used and tested without NumPy installed.
"""

from __future__ import annotations

import array
import ctypes
from contextlib import nullcontext
import inspect
import math
import operator
import os
import re
import threading
from typing import Any, Optional, Tuple, Union

from . import _native as _n

try:
    import numpy as _np  # type: ignore
except ImportError:  # pragma: no cover
    _np = None

_BaseLinAlgError = _np.linalg.LinAlgError if _np is not None else RuntimeError


class LinAlgError(_BaseLinAlgError):
    """Linear algebra error carrying exact 1-based LAPACK `info` when available."""

    def __init__(self, message: str, info: Optional[int] = None) -> None:
        super().__init__(message)
        self.info = info


# ============================================================================
# Pure-stdlib 2D Matrix Buffer (for NumPy-free environments & direct ctypes)
# ============================================================================

class BufferMatrix:
    """Lightweight stdlib 2D float64 / complex128 matrix backed by array.array('d').

    Layout:
      - order='C' (RowMajor): element (i, j) at i * ld + j
      - order='F' (ColMajor): element (i, j) at j * ld + i
    For is_complex=True, each complex element occupies 2 consecutive doubles (re, im).
    """

    def __init__(
        self,
        data: array.array,
        shape: Tuple[int, int],
        order: str = "C",
        is_complex: bool = False,
        ld: Optional[int] = None,
    ) -> None:
        if order not in ("C", "F"):
            raise ValueError(f"order must be 'C' or 'F', got {order!r}")
        if data.typecode != "d":
            raise TypeError(f"BufferMatrix requires array('d'), got typecode {data.typecode!r}")
        rows, cols = int(shape[0]), int(shape[1])
        if rows < 0 or cols < 0:
            raise ValueError(f"Invalid matrix shape {shape}")
        elem_stride = 2 if is_complex else 1
        min_ld = cols if order == "C" else rows
        actual_ld = min_ld if ld is None else int(ld)
        if actual_ld < min_ld:
            raise ValueError(f"ld={actual_ld} < minimum required {min_ld}")
        outer = rows if order == "C" else cols
        needed = outer * actual_ld * elem_stride
        if len(data) < needed:
            raise ValueError(f"Backing array has {len(data)} doubles, need >= {needed}")
        self.data = data
        self.shape = (rows, cols)
        self.order = order
        self.is_complex = is_complex
        self.ld = actual_ld

    @classmethod
    def zeros(
        cls,
        shape: Tuple[int, int],
        order: str = "C",
        is_complex: bool = False,
    ) -> "BufferMatrix":
        rows, cols = int(shape[0]), int(shape[1])
        elem_stride = 2 if is_complex else 1
        buf = array.array("d", [0.0]) * (rows * cols * elem_stride)
        return cls(buf, (rows, cols), order=order, is_complex=is_complex)

    def copy(self) -> "BufferMatrix":
        return BufferMatrix(
            array.array("d", self.data),
            self.shape,
            order=self.order,
            is_complex=self.is_complex,
            ld=self.ld,
        )

    def data_ptr(self) -> int:
        addr, _ = self.data.buffer_info()
        return int(addr)

    def _idx(self, i: int, j: int) -> int:
        return (i * self.ld + j) if self.order == "C" else (j * self.ld + i)

    def get(self, i: int, j: int) -> Union[float, complex]:
        idx = self._idx(i, j)
        if self.is_complex:
            return complex(self.data[2 * idx], self.data[2 * idx + 1])
        return float(self.data[idx])

    def set(self, i: int, j: int, val: Union[float, complex]) -> None:
        idx = self._idx(i, j)
        if self.is_complex:
            c = complex(val)
            self.data[2 * idx] = c.real
            self.data[2 * idx + 1] = c.imag
        else:
            self.data[idx] = float(val)


# ============================================================================
# Helpers: Enum Parsing & Zero-Copy Array Bridging
# ============================================================================

_WORKSPACE_MODES = ("performance", "balanced", "compact", "minimum")

_NUMA_MODES = {
    "auto": _n.OZAKI_NUMA_AUTO, "0": _n.OZAKI_NUMA_AUTO,
    "single": _n.OZAKI_NUMA_SINGLE, "off": _n.OZAKI_NUMA_SINGLE, "1": _n.OZAKI_NUMA_SINGLE,
    "dual": _n.OZAKI_NUMA_DUAL, "on": _n.OZAKI_NUMA_DUAL, "2": _n.OZAKI_NUMA_DUAL,
}
_DUAL_B_MODES = {
    "split": _n.OZAKI_DUAL_B_SPLIT, "split_fused": _n.OZAKI_DUAL_B_SPLIT, "0": _n.OZAKI_DUAL_B_SPLIT,
    "dup": _n.OZAKI_DUAL_B_DUP, "1": _n.OZAKI_DUAL_B_DUP,
}
_TRANS_REAL_STR = {"n": _n.OZAKI_NO_TRANS, "t": _n.OZAKI_TRANS, "c": _n.OZAKI_TRANS, "h": _n.OZAKI_TRANS}
_TRANS_REAL_INT = {
    _n.OZAKI_NO_TRANS: _n.OZAKI_NO_TRANS, _n.OZAKI_CBLAS_NO_TRANS: _n.OZAKI_NO_TRANS,
    _n.OZAKI_TRANS: _n.OZAKI_TRANS, _n.OZAKI_CBLAS_TRANS: _n.OZAKI_TRANS,
    _n.OZAKI_CONJ_TRANS: _n.OZAKI_TRANS,
}
_TRANS_COMPLEX_STR = {
    "n": _n.OZAKI_CBLAS_NO_TRANS, "t": _n.OZAKI_CBLAS_TRANS,
    "c": _n.OZAKI_CONJ_TRANS, "h": _n.OZAKI_CONJ_TRANS,
}
_TRANS_COMPLEX_INT = {
    _n.OZAKI_NO_TRANS: _n.OZAKI_CBLAS_NO_TRANS, _n.OZAKI_CBLAS_NO_TRANS: _n.OZAKI_CBLAS_NO_TRANS,
    _n.OZAKI_TRANS: _n.OZAKI_CBLAS_TRANS, _n.OZAKI_CBLAS_TRANS: _n.OZAKI_CBLAS_TRANS,
    _n.OZAKI_CONJ_TRANS: _n.OZAKI_CONJ_TRANS,
}
_ZGEMM_ALGOS = {
    "auto": _n.OZAKI_ZGEMM_ALGO_AUTO, "0": _n.OZAKI_ZGEMM_ALGO_AUTO,
    "2m": _n.OZAKI_ZGEMM_ALGO_2M, "1": _n.OZAKI_ZGEMM_ALGO_2M,
    "4m": _n.OZAKI_ZGEMM_ALGO_4M, "2": _n.OZAKI_ZGEMM_ALGO_4M,
}
_STAGE1_PRECS = {
    "auto": _n.OZAKI_MXP_PREC_AUTO,
    "bf16": _n.OZAKI_MXP_PREC_BF16, "amx-bf16": _n.OZAKI_MXP_PREC_BF16,
    "fp32": _n.OZAKI_MXP_PREC_FP32,
    "stage2": _n.OZAKI_MXP_PREC_STAGE2_ONLY, "stage2_only": _n.OZAKI_MXP_PREC_STAGE2_ONLY,
    "stage3": _n.OZAKI_MXP_PREC_STAGE3_ONLY, "stage3_only": _n.OZAKI_MXP_PREC_STAGE3_ONLY,
}


def _parse_enum(
    val: Union[str, int],
    str_map: dict[str, int],
    label: str,
    int_map: Optional[dict[int, int]] = None,
) -> int:
    if isinstance(val, int):
        if int_map is None:
            return val
        if val in int_map:
            return int_map[val]
        raise ValueError(f"Invalid {label}: {val!r}")
    key = val.strip().lower()
    if key in str_map:
        return str_map[key]
    raise ValueError(f"Unknown {label}: {val!r}")


def _parse_numa_mode(mode: Union[str, int]) -> int:
    return _parse_enum(mode, _NUMA_MODES, "numa_mode")


def _parse_dual_b_mode(mode: Union[str, int]) -> int:
    return _parse_enum(mode, _DUAL_B_MODES, "dual_b_mode")


def _parse_trans_real(t: Union[str, int]) -> int:
    return _parse_enum(t, _TRANS_REAL_STR, "trans flag", _TRANS_REAL_INT)


def _parse_trans_complex(t: Union[str, int]) -> int:
    return _parse_enum(t, _TRANS_COMPLEX_STR, "complex trans flag", _TRANS_COMPLEX_INT)


def _parse_zgemm_algo(algo: Union[str, int]) -> int:
    return _parse_enum(algo, _ZGEMM_ALGOS, "zgemm algo")


def _parse_stage1_prec(prec: Union[str, int]) -> int:
    return _parse_enum(prec, _STAGE1_PRECS, "stage1_prec")


def _ws_error_msg(
    op: str,
    ws: Optional[_n.OzakiWorkspace] = None,
    ctx: Optional["OzakiContext"] = None,
) -> str:
    req = int(ws.required_bytes) if ws is not None else 0
    mode, limit = ("performance", 0)
    if ws is not None:
        mode, limit = _WORKSPACE_MODES[ws.mode], int(ws.max_bytes)
    elif ctx is not None:
        required = getattr(ctx._lib, "ozaki_workspace_last_required_bytes", None)
        req = int(required()) if required else 0
        mode, limit = ctx.workspace_budget
    if not limit and ctx is not None:
        caps = (0, 18, 10, 6) if op == "ZGEMM" else (0, 8, 5, 3)
        limit = caps[_WORKSPACE_MODES.index(mode)] << (30 if ctx.sockets == 2 else 29)
    bound = f"{limit} B" if limit else "uncapped"
    need = f"{req} B" if req else "unavailable"
    return f"Ozaki {op} workspace ({mode}, limit={bound}, min_required={need})"


def _merge_ws_info(info: dict[str, Any], ws: Optional[_n.OzakiWorkspace]) -> dict[str, Any]:
    if ws is not None:
        info.update(m_tile=int(ws.m_tile), n_tile=int(ws.n_tile),
                    required_bytes=int(ws.required_bytes), retained_bytes=int(ws.retained_bytes))
    return info


def _parse_workspace_args(
    workspace: Union[str, int] = "performance",
    max_workspace_bytes: Optional[int] = None,
) -> Tuple[int, int]:
    if isinstance(workspace, int) and not isinstance(workspace, bool):
        if workspace < 0 or workspace >= len(_WORKSPACE_MODES):
            raise ValueError(f"Unknown workspace mode: {workspace!r}")
        mode = workspace
    elif isinstance(workspace, str):
        mode = _WORKSPACE_MODES.index(workspace.strip().lower())
    else:
        raise ValueError(f"Unknown workspace mode: {workspace!r}")
    if max_workspace_bytes is not None and (
        type(max_workspace_bytes) is not int
        or not 0 <= max_workspace_bytes <= ctypes.c_size_t(-1).value
    ):
        raise ValueError("max_workspace_bytes must be a valid size_t")
    return mode, int(max_workspace_bytes or 0)


_DLPACK_CPU_DEVICES = frozenset({1, 3, 11})  # kDLCPU, kDLCUDAHost, kDLROCMHost
_UNSET = object()


def _is_numpy_array(obj: Any) -> bool:
    return _np is not None and isinstance(obj, _np.ndarray)


def _is_real_numpy() -> bool:
    return getattr(_np, "__name__", "") == "numpy"


def _has_real_numpy_dlpack() -> bool:
    return _is_real_numpy() and hasattr(_np, "from_dlpack")


def _is_pure_dlpack_candidate(obj: Any) -> bool:
    if (
        obj is None
        or _is_numpy_array(obj)
        or isinstance(obj, (BufferMatrix, array.array, memoryview, list, tuple, bytes, bytearray, type))
        or not callable(getattr(obj, "__dlpack__", None))
        or hasattr(obj, "__array__")
        or hasattr(obj, "__array_interface__")
        or hasattr(obj, "__array_struct__")
    ):
        return False
    try:
        mv = memoryview(obj)
    except (TypeError, BufferError):
        return True
    mv.release()
    return False


def _strict_int_index(val: Any) -> int:
    if (
        isinstance(val, bool)
        or (_np is not None and isinstance(val, getattr(_np, "bool_", ())))
        or (type(val).__name__ == "bool_" and getattr(type(val), "__module__", "") == "numpy")
    ):
        raise TypeError(f"Boolean is not a valid DLPack device integer: {val!r}")
    res = operator.index(val)
    if isinstance(res, bool):
        raise TypeError(f"Boolean is not a valid DLPack device integer: {val!r}")
    return int(res)


def _check_dlpack_cpu_device(obj: Any, *, non_cpu_none: bool = False) -> Any:
    """Validate __dlpack_device__() -> (dev_type, dev_id); returns tuple, None (absent), or _UNSET."""
    dl_dev_fn = getattr(obj, "__dlpack_device__", None)
    if not callable(dl_dev_fn):
        return None
    try:
        dev = dl_dev_fn()
        if not isinstance(dev, tuple) or len(dev) != 2:
            raise TypeError(f"Invalid __dlpack_device__() result: {dev!r}")
        dev_type, dev_id = _strict_int_index(dev[0]), _strict_int_index(dev[1])
        if dev_type not in _DLPACK_CPU_DEVICES:
            raise BufferError(
                f"Unsupported DLPack device {dev!r}; CPU host memory "
                "(kDLCPU=1, kDLCUDAHost=3, kDLROCMHost=11) is required"
            )
        return (dev_type, dev_id)
    except Exception:
        if non_cpu_none:
            return _UNSET
        raise


class _SingleCallDLPackProxy:
    """Prevent NumPy's TypeError fallback from calling __dlpack__ twice when it accepts kwargs."""

    __slots__ = ("_fn", "_sig", "_inner_sig", "_called", "_exc")

    def __init__(self, obj: Any) -> None:
        self._fn = obj.__dlpack__
        try:
            self._sig: Optional[inspect.Signature] = inspect.signature(self._fn, follow_wrapped=False)
        except (ValueError, TypeError):
            self._sig = None
        self._inner_sig: Optional[inspect.Signature] = None
        if self._sig is not None and hasattr(self._fn, "__wrapped__"):
            has_var = any(
                p.kind in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)
                for p in self._sig.parameters.values()
            )
            if has_var:
                try:
                    inner_sig = inspect.signature(self._fn, follow_wrapped=True)
                except (ValueError, TypeError):
                    inner_sig = None
                if inner_sig is not None:
                    outer_explicit = {
                        name for name, p in self._sig.parameters.items()
                        if p.kind not in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)
                    }
                    inner_explicit = {
                        name for name, p in inner_sig.parameters.items()
                        if p.kind not in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)
                    }
                    if outer_explicit <= inner_explicit:
                        self._inner_sig = inner_sig
        self._called = False
        self._exc: Optional[BaseException] = None

    def __dlpack__(self, *args: Any, **kwargs: Any) -> Any:
        if self._called:
            if self._exc is not None:
                raise self._exc
            raise RuntimeError("DLPack exporter __dlpack__ may only be invoked once")
        if self._sig is not None:
            self._sig.bind(*args, **kwargs)
        if self._inner_sig is not None:
            self._inner_sig.bind(*args, **kwargs)
        self._called = True
        try:
            return self._fn(*args, **kwargs)
        except BaseException as exc:
            msg = str(exc)
            if (
                self._sig is None and (args or kwargs) and isinstance(exc, TypeError)
                and exc.__traceback__ is not None and exc.__traceback__.tb_next is None
                and (
                    "unexpected keyword argument" in msg
                    or "invalid keyword argument" in msg
                    or ("takes at most " in msg and "keyword argument" in msg)
                    or "takes no keyword" in msg
                    or "takes no arguments" in msg
                )
            ):
                self._called = False
                raise
            self._exc = exc
            raise


class _SingleCallDLPackProxyWithDevice(_SingleCallDLPackProxy):
    __slots__ = ("_dev",)

    def __init__(self, obj: Any, dev: Tuple[int, int]) -> None:
        super().__init__(obj)
        self._dev = dev

    def __dlpack_device__(self) -> Tuple[int, int]:
        return self._dev


def _unwrap_dlpack(obj: Any, *, non_cpu_none: bool = False) -> Any:
    """Convert a pure CPU DLPack provider via NumPy while guarding against double consumption.

    Note: deeply nested ``functools.wraps`` chains with extra non-DLPack parameters or
    signatureless third-party C extensions whose internal body raises a ``TypeError``
    resembling CPython keyword-argument rejection follow NumPy's ``from_dlpack``
    compatibility boundary.
    """
    if not (_has_real_numpy_dlpack() and _is_pure_dlpack_candidate(obj)):
        return obj
    dev = _check_dlpack_cpu_device(obj, non_cpu_none=non_cpu_none)
    if dev is _UNSET:
        return None
    proxy: Any = _SingleCallDLPackProxy(obj) if dev is None else _SingleCallDLPackProxyWithDevice(obj, dev)
    if not non_cpu_none:
        return _np.from_dlpack(proxy)
    try:
        return _np.from_dlpack(proxy)
    except Exception:
        return None


class _PyBuffer(ctypes.Structure):
    _fields_ = [
        ("buf", ctypes.c_void_p),
        ("obj", ctypes.py_object),
        ("len", ctypes.c_ssize_t),
        ("itemsize", ctypes.c_ssize_t),
        ("readonly", ctypes.c_int),
        ("ndim", ctypes.c_int),
        ("format", ctypes.c_char_p),
        ("shape", ctypes.POINTER(ctypes.c_ssize_t)),
        ("strides", ctypes.POINTER(ctypes.c_ssize_t)),
        ("suboffsets", ctypes.POINTER(ctypes.c_ssize_t)),
        ("internal", ctypes.c_void_p),
    ]


_PY_GETBUF = None
_PY_RELBUF = None
_PY_ERRCLR = None
if hasattr(ctypes, "pythonapi"):
    _PY_GETBUF = ctypes.pythonapi.PyObject_GetBuffer
    _PY_GETBUF.argtypes = [ctypes.py_object, ctypes.POINTER(_PyBuffer), ctypes.c_int]
    _PY_GETBUF.restype = ctypes.c_int
    _PY_RELBUF = ctypes.pythonapi.PyBuffer_Release
    _PY_RELBUF.argtypes = [ctypes.POINTER(_PyBuffer)]
    _PY_RELBUF.restype = None
    _PY_ERRCLR = ctypes.pythonapi.PyErr_Clear
    _PY_ERRCLR.argtypes = []
    _PY_ERRCLR.restype = None


def _pep3118_layout(mv: memoryview) -> Optional[Tuple[int, Tuple[int, ...], Tuple[int, ...], int]]:
    if mv.nbytes <= 0:
        return None
    if _PY_GETBUF is not None and _PY_RELBUF is not None and _PY_ERRCLR is not None:
        pb = _PyBuffer()
        # PyBUF_STRIDES = 0x0018 (PyBUF_ND | PyBUF_STRIDES, read-only permitted)
        rc = _PY_GETBUF(mv, ctypes.byref(pb), 0x0018)
        if rc != 0:
            _PY_ERRCLR()
            rc = _PY_GETBUF(mv, ctypes.byref(pb), 0)
            if rc != 0:
                _PY_ERRCLR()
                return None
        try:
            if bool(pb.suboffsets) or pb.len <= 0:
                return None
            base = int(pb.buf or 0)
            item = int(pb.itemsize) if pb.itemsize > 0 else 1
            if pb.ndim > 0 and bool(pb.shape):
                shape = tuple(int(pb.shape[i]) for i in range(pb.ndim))
                if any(d <= 0 for d in shape):
                    return None
                if bool(pb.strides):
                    strides = tuple(int(pb.strides[i]) for i in range(pb.ndim))
                else:
                    st_list = [item] * pb.ndim
                    for i in range(pb.ndim - 2, -1, -1):
                        st_list[i] = st_list[i + 1] * shape[i + 1]
                    strides = tuple(st_list)
            else:
                shape = (max(1, int(pb.len) // item),)
                strides = (item,)
            return (base, shape, strides, item) if base else None
        finally:
            _PY_RELBUF(ctypes.byref(pb))
    if _np is not None:
        arr = _np.asarray(mv)
        if _is_numpy_array(arr):
            return _buffer_layout(arr)
    return None


def _try_coerce_array(obj: Any) -> Any:
    if _has_real_numpy_dlpack() and _is_pure_dlpack_candidate(obj):
        return _unwrap_dlpack(obj, non_cpu_none=True)
    if _np is not None and any(
        hasattr(obj, attr) for attr in ("__array_interface__", "__array_struct__", "__array__")
    ):
        try:
            arr = _np.asarray(obj)
        except Exception:
            return None
        return arr if _is_numpy_array(arr) else None
    return None


def _buffer_layout(obj: Any) -> Optional[Tuple[int, Tuple[int, ...], Tuple[int, ...], int]]:
    if isinstance(obj, BufferMatrix):
        rows, cols = obj.shape
        if rows <= 0 or cols <= 0:
            return None
        addr, _ = obj.data.buffer_info()
        elem = 16 if obj.is_complex else 8
        strides = (obj.ld * elem, elem) if obj.order == "C" else (elem, obj.ld * elem)
        return (int(addr), (int(rows), int(cols)), strides, elem)
    if isinstance(obj, array.array):
        addr, count = obj.buffer_info()
        item = int(obj.itemsize)
        return (int(addr), (int(count),), (item,), item) if count > 0 and item > 0 else None
    if _is_numpy_array(obj):
        if obj.size == 0:
            return None
        return (
            int(obj.ctypes.data),
            tuple(int(d) for d in obj.shape),
            tuple(int(s) for s in obj.strides),
            int(obj.itemsize),
        )
    if isinstance(obj, memoryview):
        return _pep3118_layout(obj)
    try:
        mv = memoryview(obj)
    except TypeError:
        mv = None
    if mv is not None:
        return _pep3118_layout(mv)
    arr = _try_coerce_array(obj)
    return _buffer_layout(arr) if _is_numpy_array(arr) else None


def _layout_bounds(layout: Tuple[int, Tuple[int, ...], Tuple[int, ...], int]) -> Optional[Tuple[int, int]]:
    base, shape, strides, itemsize = layout
    lo = base
    hi = base
    for dim, st in zip(shape, strides):
        if dim > 1:
            delta = (dim - 1) * st
            if delta < 0:
                lo += delta
            else:
                hi += delta
    hi += itemsize
    return (lo, hi) if hi > lo else None


def _buffer_byte_bounds(obj: Any) -> Optional[Tuple[int, int]]:
    layout = _buffer_layout(obj)
    return _layout_bounds(layout) if layout is not None else None


def _normalize_strided(
    layout: Tuple[int, Tuple[int, ...], Tuple[int, ...], int]
) -> Tuple[int, int, list[Tuple[int, int]]]:
    base, shape, strides, itemsize = layout
    axes: list[Tuple[int, int]] = []
    for dim, st in zip(shape, strides):
        if dim <= 1 or st == 0:
            continue
        if st < 0:
            base += (dim - 1) * st
            st = -st
        axes.append((st, dim))
    axes.sort(key=lambda x: x[0])
    span = itemsize
    rem: list[Tuple[int, int]] = []
    for st, dim in axes:
        if not rem and st <= span:
            span += (dim - 1) * st
        elif rem and st == rem[-1][0] * rem[-1][1]:
            rem[-1] = (rem[-1][0], rem[-1][1] * dim)
        else:
            rem.append((st, dim))
    return base, span, rem


def _interval_hits_1d(lo: int, hi: int, base: int, span: int, st: int, cnt: int) -> bool:
    k_min = max(0, (lo - base - span) // st + 1)
    k_max = min(cnt - 1, (hi - base - 1) // st)
    return k_min <= k_max


def _expand_strided_intervals(base: int, span: int, rem: list[Tuple[int, int]]) -> list[Tuple[int, int]]:
    offsets = [base]
    for st, cnt in rem:
        offsets = [o + k * st for k in range(cnt) for o in offsets]
    offsets.sort()
    merged: list[Tuple[int, int]] = []
    for o in offsets:
        end = o + span
        if merged and o <= merged[-1][1]:
            if end > merged[-1][1]:
                merged[-1] = (merged[-1][0], end)
        else:
            merged.append((o, end))
    return merged


def _prune_strided_axes(
    base: int,
    span: int,
    rem: list[Tuple[int, int]],
    other_lo: int,
    other_hi: int,
) -> Optional[Tuple[int, list[Tuple[int, int]], Tuple[int, int]]]:
    total_span = span + sum((c - 1) * s for s, c in rem)
    if base >= other_hi or other_lo >= base + total_span:
        return None
    kept_rev: list[Tuple[int, int]] = []
    for st, cnt in reversed(rem):
        rest = total_span - (cnt - 1) * st
        k_min = max(0, (other_lo - base - rest) // st + 1)
        k_max = min(cnt - 1, (other_hi - base - 1) // st)
        if k_min > k_max:
            return None
        base += k_min * st
        new_cnt = k_max - k_min + 1
        total_span -= (cnt - new_cnt) * st
        if new_cnt > 1:
            kept_rev.append((st, new_cnt))
    kept_rev.reverse()
    return base, kept_rev, (base, base + total_span)


def _gcd_disjoint(
    base_a: int, span_a: int, rem_a: list[Tuple[int, int]],
    base_b: int, span_b: int, rem_b: list[Tuple[int, int]],
) -> bool:
    g = 0
    for st, _ in rem_a:
        g = math.gcd(g, st)
    for st, _ in rem_b:
        g = math.gcd(g, st)
    if g <= 1:
        return False
    delta = base_a - base_b
    return ((delta - span_b) // g + 1) > ((delta + span_a - 1) // g)


def _min_t_mod_interval(a: int, m: int, lo: int, hi: int) -> Optional[int]:
    """Smallest t >= 0 with (a * t) % m in [lo, hi], given 1 <= lo <= hi < m and 0 <= a < m."""
    frames: list[Tuple[int, int, int]] = []
    while True:
        a %= m
        if a == 0:
            return None
        t0 = (lo + a - 1) // a
        if a * t0 <= hi:
            res = t0
            break
        frames.append((a, m, lo))
        a, m, lo, hi = m % a, a, a - (hi % a), a - (lo % a)
    for fa, fm, flo in reversed(frames):
        res = (flo + res * fm + fa - 1) // fa
    return res


def _split_major_axis(
    base: int, rem: list[Tuple[int, int]]
) -> Tuple[list[int], Optional[Tuple[int, int]]]:
    if not rem:
        return [base], None
    major_idx = max(range(len(rem)), key=lambda idx: rem[idx][1])
    offs = [base]
    for idx, (st, cnt) in enumerate(rem):
        if idx != major_idx:
            offs = [o + k * st for o in offs for k in range(cnt)]
    return offs, rem[major_idx]


def _overlap_1d_exact(
    base_a: int, span_a: int, st_a: int, cnt_a: int,
    base_b: int, span_b: int, st_b: int, cnt_b: int,
) -> bool:
    """Exact byte-interval overlap for two 1D arithmetic progressions in O(log min(st_a, st_b))."""
    delta = base_b - base_a
    lo = delta - span_a + 1
    hi = delta + span_b - 1
    g = math.gcd(st_a, st_b)
    lo_g = -((-lo) // g)
    hi_g = hi // g
    if lo_g > hi_g:
        return False
    sa, sb = st_a // g, st_b // g
    i_lo = max(0, -((-lo_g) // sa))
    i_hi = min(cnt_a - 1, ((cnt_b - 1) * sb + hi_g) // sa)
    if i_lo > i_hi:
        return False
    width = hi_g - lo_g
    if width >= sb - 1:
        return True
    s0 = (i_lo * sa - lo_g) % sb
    if s0 <= width:
        return True
    t = _min_t_mod_interval(sa % sb, sb, sb - s0, sb - s0 + width)
    return t is not None and t <= i_hi - i_lo


def _strided_layouts_overlap(
    la: Tuple[int, Tuple[int, ...], Tuple[int, ...], int],
    lb: Tuple[int, Tuple[int, ...], Tuple[int, ...], int],
) -> bool:
    ba, bb = _layout_bounds(la), _layout_bounds(lb)
    if ba is None or bb is None or ba[0] >= bb[1] or bb[0] >= ba[1]:
        return False
    base_a, span_a, rem_a = _normalize_strided(la)
    base_b, span_b, rem_b = _normalize_strided(lb)
    if not rem_a and not rem_b:
        return True
    if _gcd_disjoint(base_a, span_a, rem_a, base_b, span_b, rem_b):
        return False
    for _ in range(2):
        pa = _prune_strided_axes(base_a, span_a, rem_a, bb[0], bb[1])
        if pa is None:
            return False
        base_a, rem_a, ba = pa
        pb = _prune_strided_axes(base_b, span_b, rem_b, ba[0], ba[1])
        if pb is None:
            return False
        base_b, rem_b, bb = pb
    if not rem_a and not rem_b:
        return True
    if _gcd_disjoint(base_a, span_a, rem_a, base_b, span_b, rem_b):
        return False
    if not rem_a and len(rem_b) == 1:
        return _interval_hits_1d(base_a, base_a + span_a, base_b, span_b, rem_b[0][0], rem_b[0][1])
    if not rem_b and len(rem_a) == 1:
        return _interval_hits_1d(base_b, base_b + span_b, base_a, span_a, rem_a[0][0], rem_a[0][1])
    if len(rem_a) == 1 and len(rem_b) == 1:
        return _overlap_1d_exact(
            base_a, span_a, rem_a[0][0], rem_a[0][1],
            base_b, span_b, rem_b[0][0], rem_b[0][1],
        )
    tot_a = math.prod(c for _, c in rem_a)
    tot_b = math.prod(c for _, c in rem_b)
    if tot_a <= 4096 and tot_b <= 4096:
        ia = _expand_strided_intervals(base_a, span_a, rem_a)
        ib = _expand_strided_intervals(base_b, span_b, rem_b)
        i = j = 0
        while i < len(ia) and j < len(ib):
            if ia[i][0] < ib[j][1] and ib[j][0] < ia[i][1]:
                return True
            if ia[i][1] <= ib[j][1]:
                i += 1
            else:
                j += 1
        return False
    if rem_a and rem_b and rem_a[-1][0] == rem_b[-1][0]:
        s_out = rem_a[-1][0]
        ca, cb = rem_a[-1][1], rem_b[-1][1]
        in_a, in_b = rem_a[:-1], rem_b[:-1]
        rspan_a = span_a + sum(s * (c - 1) for s, c in in_a)
        rspan_b = span_b + sum(s * (c - 1) for s, c in in_b)
        d_lo = max(-(ca - 1), (base_a - base_b - rspan_b) // s_out + 1)
        d_hi = min(cb - 1, (base_a + rspan_a - base_b - 1) // s_out)
        if d_lo > d_hi:
            return False
        if d_hi - d_lo <= 16:
            sh_a = tuple(c for _, c in in_a)
            st_a = tuple(s for s, _ in in_a)
            sh_b = tuple(c for _, c in in_b)
            st_b = tuple(s for s, _ in in_b)
            return any(
                _strided_layouts_overlap((base_a, sh_a, st_a, span_a), (base_b + d * s_out, sh_b, st_b, span_b))
                for d in range(d_lo, d_hi + 1)
            )
        if s_out > 1 and (tot_a // ca) * span_a <= 4096 and (tot_b // cb) * span_b <= 4096:
            ia = _expand_strided_intervals(base_a, span_a, in_a)
            ib = _expand_strided_intervals(base_b, span_b, in_b)
            res_a = {pos % s_out for lo, hi in ia for pos in range(lo, hi)}
            res_b = {pos % s_out for lo, hi in ib for pos in range(lo, hi)}
            if res_a.isdisjoint(res_b):
                return False
    inner_a = tot_a // max((c for _, c in rem_a), default=1)
    inner_b = tot_b // max((c for _, c in rem_b), default=1)
    if inner_a * inner_b <= 256:
        offs_a, maj_a = _split_major_axis(base_a, rem_a)
        offs_b, maj_b = _split_major_axis(base_b, rem_b)
        for oa in offs_a:
            for ob in offs_b:
                if maj_a is not None and maj_b is not None:
                    if _overlap_1d_exact(oa, span_a, maj_a[0], maj_a[1], ob, span_b, maj_b[0], maj_b[1]):
                        return True
                elif maj_b is not None:
                    if _interval_hits_1d(oa, oa + span_a, ob, span_b, maj_b[0], maj_b[1]):
                        return True
                elif maj_a is not None:
                    if _interval_hits_1d(ob, ob + span_b, oa, span_a, maj_a[0], maj_a[1]):
                        return True
        return False
    return True


def _coerce_overlap_obj(obj: Any, real_np: bool) -> Any:
    if not real_np or isinstance(obj, (BufferMatrix, array.array, memoryview)) or _is_numpy_array(obj):
        return obj
    if _has_real_numpy_dlpack() and _is_pure_dlpack_candidate(obj):
        return _unwrap_dlpack(obj, non_cpu_none=True)
    if any(hasattr(obj, attr) for attr in ("__array_interface__", "__array_struct__", "__array__")):
        return _try_coerce_array(obj)
    return obj


def _objects_overlap(a: Any, b: Any) -> bool:
    if a is None or b is None:
        return False
    real_np = _is_real_numpy()
    same = b is a
    a = _coerce_overlap_obj(a, real_np)
    if a is None:
        return False
    b = a if same else _coerce_overlap_obj(b, real_np)
    if b is None:
        return False
    if real_np and _is_numpy_array(a) and _is_numpy_array(b):
        return bool(a.size and b.size and _np.shares_memory(a, b))
    la = _buffer_layout(a)
    lb = _buffer_layout(b)
    if la is None or lb is None:
        return False
    if real_np:
        ba = _layout_bounds(la)
        bb = _layout_bounds(lb)
        if ba is None or bb is None or ba[0] >= bb[1] or bb[0] >= ba[1]:
            return False
        base_a, shape_a, strides_a, item_a = la
        base_b, shape_b, strides_b, item_b = lb
        if item_a <= 0 or item_b <= 0 or any(d <= 0 for d in shape_a) or any(d <= 0 for d in shape_b):
            return False
        min_addr = min(ba[0], bb[0])
        raw = (ctypes.c_uint8 * (max(ba[1], bb[1]) - min_addr)).from_address(min_addr)
        va = _np.ndarray(
            shape=(*shape_a, item_a), dtype=_np.uint8, buffer=raw,
            offset=base_a - min_addr, strides=(*strides_a, 1),
        )
        vb = _np.ndarray(
            shape=(*shape_b, item_b), dtype=_np.uint8, buffer=raw,
            offset=base_b - min_addr, strides=(*strides_b, 1),
        )
        return bool(_np.shares_memory(va, vb))
    return _strided_layouts_overlap(la, lb)


def _any_overlap(left: Tuple[Any, ...], right: Tuple[Any, ...]) -> bool:
    seen: set[Tuple[int, int]] = set()
    for a in left:
        if a is None:
            continue
        ia = id(a)
        for b in right:
            if b is None:
                continue
            key = (ia, id(b))
            if key not in seen:
                seen.add(key)
                if _objects_overlap(a, b):
                    return True
    return False


def _flip_trans(t: int) -> int:
    return _n.OZAKI_TRANS if t == _n.OZAKI_NO_TRANS else _n.OZAKI_NO_TRANS


def _extract_2d_info(
    obj: Any,
    prefer_order: str = "C",
    *,
    is_complex: bool = False,
) -> Tuple[Any, int, Tuple[int, int], str, int]:
    """Return (owner_obj, ptr, (rows, cols), order 'C'|'F', ld) with zero-copy when possible."""
    obj = _unwrap_dlpack(obj)
    if isinstance(obj, BufferMatrix):
        if obj.is_complex != is_complex:
            want = "complex128" if is_complex else "real float64"
            got = "complex" if obj.is_complex else "real"
            raise TypeError(f"Expected {want} BufferMatrix, got {got}")
        return obj, obj.data_ptr(), obj.shape, obj.order, obj.ld

    if _np is not None:
        dtype = _np.complex128 if is_complex else _np.float64
        elem = 16 if is_complex else 8
        arr = obj if isinstance(obj, _np.ndarray) else _np.asarray(obj)
        if arr.ndim != 2:
            raise ValueError(f"Expected 2D array, got shape {arr.shape}")
        if arr.dtype != dtype:
            arr = _np.array(arr, dtype=dtype, order=prefer_order)
        rows, cols = int(arr.shape[0]), int(arr.shape[1])
        if rows == 0 or cols == 0:
            f_ok = bool(getattr(arr.flags, "f_contiguous", False))
            c_ok = bool(getattr(arr.flags, "c_contiguous", False))
            if (prefer_order == "F" and f_ok) or (prefer_order == "C" and c_ok):
                order = prefer_order
            elif f_ok:
                order = "F"
            elif c_ok:
                order = "C"
            else:
                order = prefer_order
            ld = cols if order == "C" else rows
            return arr, int(arr.ctypes.data), (rows, cols), order, ld
        if arr.strides[1] == elem and arr.strides[0] >= cols * elem and (arr.strides[0] % elem == 0):
            return arr, int(arr.ctypes.data), (rows, cols), "C", int(arr.strides[0] // elem)
        if arr.strides[0] == elem and arr.strides[1] >= rows * elem and (arr.strides[1] % elem == 0):
            return arr, int(arr.ctypes.data), (rows, cols), "F", int(arr.strides[1] // elem)
        arr = _np.array(arr, dtype=dtype, order=prefer_order)
        ld = cols if prefer_order == "C" else rows
        return arr, int(arr.ctypes.data), (rows, cols), prefer_order, ld

    if isinstance(obj, (list, tuple)) and (len(obj) == 0 or isinstance(obj[0], (list, tuple))):
        rows = len(obj)
        cols = len(obj[0]) if rows > 0 else 0
        bm = BufferMatrix.zeros((rows, cols), order=prefer_order, is_complex=is_complex)
        conv = complex if is_complex else float
        for i in range(rows):
            row = obj[i]
            if len(row) != cols:
                raise ValueError("Ragged nested list is not a valid 2D matrix")
            for j in range(cols):
                bm.set(i, j, conv(row[j]))
        return bm, bm.data_ptr(), (rows, cols), prefer_order, bm.ld

    kind = "complex " if is_complex else ""
    raise TypeError(f"Unsupported {kind}matrix type {type(obj).__name__}; expected ndarray or BufferMatrix")


def _extract_real_2d_info(
    obj: Any,
    prefer_order: str = "C",
) -> Tuple[Any, int, Tuple[int, int], str, int]:
    return _extract_2d_info(obj, prefer_order=prefer_order, is_complex=False)


def _extract_complex_2d_info(
    obj: Any,
    prefer_order: str = "C",
) -> Tuple[Any, int, Tuple[int, int], str, int]:
    return _extract_2d_info(obj, prefer_order=prefer_order, is_complex=True)


def _to_order_copy(
    obj: Any,
    target_order: str,
    is_complex: bool = False,
    lower_triangle_only: bool = False,
) -> Tuple[Any, int, int]:
    """Ensure a matrix is in target_order ('C' or 'F'), returning (owner, ptr, ld)."""
    if isinstance(obj, BufferMatrix):
        if obj.order == target_order:
            return obj, obj.data_ptr(), obj.ld
        rows, cols = obj.shape
        dst = BufferMatrix.zeros((rows, cols), order=target_order, is_complex=is_complex)
        if lower_triangle_only:
            for j in range(cols):
                for i in range(j, rows):
                    dst.set(i, j, obj.get(i, j))
        else:
            for i in range(rows):
                for j in range(cols):
                    dst.set(i, j, obj.get(i, j))
        return dst, dst.data_ptr(), dst.ld

    if _np is not None and isinstance(obj, _np.ndarray):
        dtype = _np.complex128 if is_complex else _np.float64
        rows, cols = int(obj.shape[0]), int(obj.shape[1])
        elem_b = 16 if is_complex else 8
        if obj.dtype == dtype:
            if rows == 0 or cols == 0:
                return obj, int(obj.ctypes.data), (cols if target_order == "C" else rows)
            if target_order == "C" and obj.strides[1] == elem_b and obj.strides[0] >= cols * elem_b and (obj.strides[0] % elem_b == 0):
                return obj, int(obj.ctypes.data), int(obj.strides[0] // elem_b)
            if target_order == "F" and obj.strides[0] == elem_b and obj.strides[1] >= rows * elem_b and (obj.strides[1] % elem_b == 0):
                return obj, int(obj.ctypes.data), int(obj.strides[1] // elem_b)
        if lower_triangle_only and not is_complex and target_order == "F":
            dst = _np.zeros((rows, cols), dtype=_np.float64, order="F")
            # Copy strictly i >= j without reading strict upper triangle (i < j)
            for j in range(cols):
                dst[j:, j] = obj[j:, j]
            return dst, int(dst.ctypes.data), rows
        arr = _np.array(obj, dtype=dtype, order=target_order)
        ld = cols if target_order == "C" else rows
        return arr, int(arr.ctypes.data), ld

    raise TypeError(f"Unsupported matrix type {type(obj).__name__}")


def _profile_to_dict(prof: _n.OzakiAmxProfile) -> dict[str, float]:
    return {
        "scale_a_ms": float(prof.scale_a_ms),
        "encode_pack_a_ms": float(prof.encode_pack_a_ms),
        "scale_b_ms": float(prof.scale_b_ms),
        "encode_pack_b_ms": float(prof.encode_pack_b_ms),
        "amx_gemm_mod_ms": float(prof.amx_gemm_mod_ms),
        "ifma_crt_ms": float(prof.ifma_crt_ms),
        "total_ms": float(prof.total_ms),
    }


def _zgemm_info_to_dict(info: _n.OzakiZgemmInfo) -> dict[str, Any]:
    return {
        "total_ms": float(info.total_ms),
        "enc_a_ms": float(info.enc_a_ms),
        "scale_b_ms": float(info.scale_b_ms),
        "enc_b_ms": float(info.enc_b_ms),
        "amx_ms": float(info.amx_ms),
        "crt_ms": float(info.crt_ms),
        "amx_tops": float(info.amx_tops),
        "actual_s": int(info.actual_s),
        "actual_algo": "4M" if info.actual_algo == _n.OZAKI_ZGEMM_ALGO_4M else "2M",
        "fell_back_imbalance": bool(info.fell_back_imbalance),
    }


def _mxp_info_to_dict(info: _n.OzakiMxpInfo) -> dict[str, Any]:
    return {
        "total_ms": float(info.total_ms),
        "stage1_factor_ms": float(info.stage1_factor_ms),
        "stage1_krylov_ms": float(info.stage1_krylov_ms),
        "stage2_ms": float(info.stage2_ms),
        "stage3_ms": float(info.stage3_ms),
        "final_hpl_err": float(info.final_hpl_err),
        "trailing_ms": float(info.trailing_ms),
        "panel_ms": float(info.panel_ms),
        "trsm_ms": float(info.trsm_ms),
        "swap_ms": float(info.swap_ms),
        "cvt_bf16_ms": float(info.cvt_bf16_ms),
        "krylov_iters": int(info.krylov_iters),
        "stage2_iters": int(info.stage2_iters),
        "stage_used": int(info.stage_used),
        "stage1_prec_used": int(info.stage1_prec_used),
        "escalated_1_to_2": bool(info.escalated_1_to_2),
        "escalated_2_to_3": bool(info.escalated_2_to_3),
        "escalate_reason": int(info.escalate_reason),
    }


# ============================================================================
# Context & PrepackedB Lifecycle (Fork-Safe)
# ============================================================================

def _ctx_call(ctx: Optional["OzakiContext"], fn, *args, op=None, ws=None):
    # ctypes releases the GIL. Pin the handle through the native call and
    # read any thread-local failure details before releasing this context.
    with ctx._lock() if ctx is not None else nullcontext():
        if ctx is not None and op in ("dgesv", "dgetrf"):
            # LU lookahead can replace B internally with an equal-sized panel.
            ctx._packed_token = None
        rc = fn(ctx.handle if ctx is not None else None, *args)
        if op is not None and rc == _n.OZAKI_ERR_WORKSPACE:
            raise MemoryError(_ws_error_msg(op, ws, ctx))
        return rc


class OzakiContext:
    """Reusable NUMA-aware pinned Xeon AMX execution context (context manager)."""

    def __init__(
        self,
        nthreads: int = 0,
        numa_mode: Union[str, int] = "auto",
        max_m: int = 0,
        max_n: int = 0,
        max_k: int = 0,
        max_s: int = 16,
    ) -> None:
        self._lib = _n.load_core()
        self._packed_token = None
        self._guard = (os.getpid(), threading.RLock())
        self._handle: Optional[int] = self._lib.ozaki_blas_ctx_create(
            int(nthreads),
            _parse_numa_mode(numa_mode),
            int(max_m),
            int(max_n),
            int(max_k),
            int(max_s),
        )
        if not self._handle:
            raise RuntimeError("ozaki_blas_ctx_create() returned NULL")

    def _lock(self):
        pid = os.getpid()
        if self._guard[0] != pid:
            # Several threads can first use an inherited context at once.
            # This lock is recreated in the child before user code resumes.
            with _DEFAULT_CTX_LOCK:
                if self._guard[0] != pid:
                    self._packed_token = None
                    self._guard = (pid, threading.RLock())
        return self._guard[1]

    @property
    def handle(self) -> int:
        if not self._handle:
            raise RuntimeError("OzakiContext has been closed")
        return self._handle

    @property
    def threads(self) -> int:
        return int(_ctx_call(self, self._lib.ozaki_blas_ctx_num_threads))

    @property
    def sockets(self) -> int:
        return int(_ctx_call(self, self._lib.ozaki_blas_ctx_num_sockets))

    @property
    def threads_sock0(self) -> int:
        return int(_ctx_call(self, self._lib.ozaki_blas_ctx_threads_sock0))

    @property
    def threads_sock1(self) -> int:
        return int(_ctx_call(self, self._lib.ozaki_blas_ctx_threads_sock1))

    @property
    def workspace_bytes(self) -> int:
        return int(_ctx_call(self, self._lib.ozaki_blas_ctx_workspace_bytes))

    @property
    def plan_bytes(self) -> int:
        """Retained real AMX plan allocations including alignment."""
        return int(_ctx_call(self, self._lib.ozaki_blas_ctx_plan_bytes))

    @property
    def memory_stats(self) -> dict[str, int]:
        """Local plans and ZGEMM plus shared AVX-512 and BF16 caches, in bytes."""
        st = _n.OzakiBlasMemoryStats()
        avx, bf = ctypes.c_size_t(), ctypes.c_size_t()
        extended = getattr(self._lib, "ozaki_blas_ctx_memory_stats_ex", None)
        if extended:
            rc = _ctx_call(self, extended, ctypes.byref(st), ctypes.byref(avx), ctypes.byref(bf))
        else:
            rc = _ctx_call(self, self._lib.ozaki_blas_ctx_memory_stats, ctypes.byref(st))
        if rc != 0:
            raise RuntimeError(f"ozaki_blas_ctx_memory_stats() failed with code {rc}")
        return {
            "plan_bytes": int(st.plan_bytes),
            "worker_scratch_bytes": int(st.worker_scratch_bytes),
            "zgemm_bytes": int(st.zgemm_bytes),
            "avx512_bytes": avx.value,
            "bf16_bytes": bf.value,
            "total_retained_bytes": int(st.total_retained_bytes),
        }

    def set_workspace_budget(
        self,
        mode: Union[str, int] = "performance",
        max_bytes: Optional[int] = None,
    ) -> None:
        """Configure a persistent workspace budget on ctx.

        A positive max_bytes always overrides the mode default (up or down).
        max_bytes=0/None uses the mode default (2S/1S: balanced 8/4G real &
        18/9G complex, compact 5/2.5G real & 10/5G complex, minimum 3/1.5G
        real & 6/3G complex). Governs DGEMM/DSYRK/ZGEMM/PrepackedB and solver
        internal AMX/GEMM/SYRK/TRSM plans and auxiliary kernel scratch.
        Solver-owned matrix copies, pivots, RHS, residual and Krylov storage
        remain outside max_bytes. A solver error reports the failed stage.
        """
        m, mb = _parse_workspace_args(mode, max_bytes)
        rc = _ctx_call(self, self._lib.ozaki_blas_ctx_set_workspace_budget, m, mb)
        if rc != 0:
            raise RuntimeError(f"ozaki_blas_ctx_set_workspace_budget() failed with code {rc}")

    @property
    def workspace_budget(self) -> Tuple[str, int]:
        """Current (mode, max_bytes) context workspace budget."""
        mode = ctypes.c_int(0)
        mb = ctypes.c_size_t(0)
        rc = _ctx_call(self, self._lib.ozaki_blas_ctx_get_workspace_budget,
                       ctypes.byref(mode), ctypes.byref(mb))
        if rc != 0:
            raise RuntimeError(f"ozaki_blas_ctx_get_workspace_budget() failed with code {rc}")
        return _WORKSPACE_MODES[int(mode.value)], int(mb.value)

    def trim(self) -> None:
        with self._lock():
            if self._handle:
                self._lib.ozaki_blas_ctx_trim(self._handle)

    def set_tile_cap(self, max_m_tile: int, max_n_tile: int) -> None:
        """Invalidate prepacked B and release oversized real plans when tightening tiles."""
        _ctx_call(self, self._lib.ozaki_blas_ctx_set_tile_cap, int(max_m_tile), int(max_n_tile))

    def set_dual_b_mode(self, mode: Union[str, int]) -> None:
        _ctx_call(self, self._lib.ozaki_blas_ctx_set_dual_b_mode, _parse_dual_b_mode(mode))

    def prepack_b(
        self,
        B: Any,
        trans_b: Union[str, int] = "N",
        s: int = 16,
    ) -> "PrepackedB":
        return PrepackedB(self, B, trans_b=trans_b, s=s)

    def close(self) -> None:
        with self._lock():
            if self._handle:
                h, self._handle = self._handle, None
                self._lib.ozaki_blas_ctx_destroy(h)

    def __enter__(self) -> "OzakiContext":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


_DEFAULT_CTX_LOCK = threading.RLock()
_DEFAULT_CTX: Optional[OzakiContext] = None


def _reset_default_ctx_after_fork() -> None:
    global _DEFAULT_CTX, _DEFAULT_CTX_LOCK
    _DEFAULT_CTX_LOCK = threading.RLock()
    # Leave any user-held alias intact (C ozaki_blas_ctx_destroy/recovery guards via owner_pid)
    _DEFAULT_CTX = None


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_reset_default_ctx_after_fork)


def default_context() -> OzakiContext:
    """Return a lazily-initialized process-wide default OzakiContext (fork-safe)."""
    global _DEFAULT_CTX
    with _DEFAULT_CTX_LOCK:
        if _DEFAULT_CTX is None or _DEFAULT_CTX._handle is None:
            _DEFAULT_CTX = OzakiContext()
        return _DEFAULT_CTX


def _resolve_ctx(ctx: Optional[OzakiContext]) -> OzakiContext:
    return default_context() if ctx is None else ctx


def factor_cache_bytes() -> int:
    """Return bytes retained in the process-wide idle MXP factor/panel cache (0 if unloaded)."""
    if not _n.is_mxp_loaded():
        return 0
    mxp = _n.load_mxp(required=False)
    if mxp is None or not hasattr(mxp, "ozaki_mxp_factor_cache_bytes"):
        return 0
    return int(mxp.ozaki_mxp_factor_cache_bytes())


def trim_workspace(ctx: Optional[OzakiContext] = None) -> None:
    """Release cached AMX/ZGEMM buffers in ctx (or default ctx) and global AVX-512/BF16/MXP pools."""
    trimmed_core = False
    if ctx is not None:
        ctx.trim()
        trimmed_core = True
    else:
        with _DEFAULT_CTX_LOCK:
            if _DEFAULT_CTX is not None and _DEFAULT_CTX._handle is not None:
                _DEFAULT_CTX.trim()
                trimmed_core = True
    if not trimmed_core and _n._CORE_LIB is not None and hasattr(_n._CORE_LIB, "ozaki_avx512_trim_workspace"):
        _n._CORE_LIB.ozaki_avx512_trim_workspace()
    if _n.is_mxp_loaded():
        mxp = _n.load_mxp(required=False)
        if mxp is not None:
            mxp.ozaki_mxp_trim_workspace()
            if hasattr(mxp, "ozaki_bf16_trim_pool"):
                mxp.ozaki_bf16_trim_pool()


class PrepackedB:
    """Stationary prepacked B handle bound to an OzakiContext."""

    def __init__(
        self,
        ctx: OzakiContext,
        B: Any,
        trans_b: Union[str, int] = "N",
        s: int = 16,
    ) -> None:
        self._ctx = ctx
        self._lib = _n.load_core()
        tb = _parse_trans_real(trans_b)
        b_in = _unwrap_dlpack(B)
        b_own, b_ptr, b_shape, b_ord, ldb = _extract_real_2d_info(b_in, prefer_order="C")
        if tb == _n.OZAKI_NO_TRANS:
            K, N = b_shape
        else:
            N, K = b_shape

        # RowMajor prepack_b: if B is F-contiguous, its memory is B^T in RowMajor -> flip tb!
        tb_eff = tb if b_ord == "C" else _flip_trans(tb)
        eff_s = 16 if int(s) == 0 else int(s)
        self._token = object()
        with ctx._lock():
            ctx._packed_token = None
            rc = _ctx_call(ctx, self._lib.ozaki_numa_prepack_b, tb_eff, K, N, b_ptr, ldb,
                           eff_s, None, op="PrepackedB")
            if rc:
                raise RuntimeError(f"ozaki_numa_prepack_b() failed with code {rc}")
            ctx._packed_token = self._token
        self.K = K
        self.N = N
        self.s = eff_s
        self.trans_b = trans_b
        _ = b_own  # keep alive across call

    def gemm(
        self,
        A: Any,
        C: Any = None,
        alpha: float = 1.0,
        beta: float = 0.0,
        trans_a: Union[str, int] = "N",
        return_profile: bool = False,
    ) -> Any:
        ta = _parse_trans_real(trans_a)
        a_in = _unwrap_dlpack(A)
        a_own, a_ptr, a_shape, a_ord, lda = _extract_real_2d_info(a_in, prefer_order="C")
        if ta == _n.OZAKI_NO_TRANS:
            M, K_a = a_shape
        else:
            K_a, M = a_shape
        if K_a != self.K:
            raise ValueError(f"Inner dimension mismatch: op(A) has K={K_a}, prepacked B has K={self.K}")

        ta_eff = ta if a_ord == "C" else _flip_trans(ta)

        c_writeback_f = None
        if C is None:
            if _is_numpy_array(a_in):
                c_out = _np.zeros((M, self.N), dtype=_np.float64, order="C")
                c_own, c_ptr, ldc = c_out, int(c_out.ctypes.data), self.N
            else:
                c_out = BufferMatrix.zeros((M, self.N), order="C", is_complex=False)
                c_own, c_ptr, ldc = c_out, c_out.data_ptr(), c_out.ld
        else:
            if _has_real_numpy_dlpack() and _is_pure_dlpack_candidate(C):
                _check_dlpack_cpu_device(C)
            if not (isinstance(C, BufferMatrix) or _is_numpy_array(C)):
                raise TypeError("PrepackedB.gemm output C must be an ndarray or BufferMatrix")
            c_raw, c_raw_ptr, c_shape, c_ord, c_raw_ld = _extract_real_2d_info(C, prefer_order="C")
            if c_shape != (M, self.N):
                raise ValueError(f"C shape {c_shape} != expected {(M, self.N)}")
            c_out = C
            if _is_numpy_array(C) and not C.flags.writeable:
                raise ValueError("PrepackedB.gemm requires writable C")
            if _objects_overlap(C, a_in) or _objects_overlap(C, a_own):
                raise ValueError("PrepackedB.gemm output C must not alias input A")
            if c_ord == "C" and c_raw is C:
                c_own, c_ptr, ldc = c_raw, c_raw_ptr, c_raw_ld
            else:
                c_own, c_ptr, ldc = _to_order_copy(c_raw, "C", is_complex=False)
                c_writeback_f = (C, c_own)
            if _objects_overlap(c_own, a_own):
                raise ValueError("PrepackedB.gemm output C must not alias input A")

        prof = _n.OzakiAmxProfile()
        with self._ctx._lock():
            if self._ctx._packed_token is not self._token:
                raise RuntimeError("PrepackedB expired after repacking, LU or fork")
            rc = _ctx_call(
                self._ctx, self._lib.ozaki_numa_dgemm_prepacked_b, ta_eff, M, self.N,
                self.K, float(alpha), a_ptr, max(1, lda), float(beta), c_ptr, max(1, ldc), self.s, None,
                ctypes.byref(prof) if return_profile else None, op="PrepackedB.gemm",
            )
        _ = (a_own, c_own)
        if rc != 0:
            raise RuntimeError(f"ozaki_numa_dgemm_prepacked_b() failed with code {rc}")

        if c_writeback_f is not None:
            dst_f, src_c = c_writeback_f
            if _is_numpy_array(dst_f):
                dst_f[:, :] = src_c
            else:
                for i in range(M):
                    for j in range(self.N):
                        dst_f.set(i, j, src_c.get(i, j))

        return (c_out, _profile_to_dict(prof)) if return_profile else c_out


# ============================================================================
# BLAS Level-3 Operations: dgemm, zgemm, dsyrk_lower
# ============================================================================

def _gemm_output(C: Any, A: Any, B: Any, m: int, n: int, order: str, is_complex: bool):
    if C is None:
        if _is_numpy_array(A) or _is_numpy_array(B):
            C = _np.zeros((m, n), dtype=_np.complex128 if is_complex else _np.float64, order=order)
        else:
            C = BufferMatrix.zeros((m, n), order, is_complex)
        ptr = C.data_ptr() if isinstance(C, BufferMatrix) else int(C.ctypes.data)
        return C, ptr, order, n if order == "C" else m
    if _has_real_numpy_dlpack() and _is_pure_dlpack_candidate(C):
        _check_dlpack_cpu_device(C)
        kind = "complex128" if is_complex else "float64"
        raise ValueError(f"GEMM requires writable zero-copy {kind} output")
    owner, ptr, shape, order, ld = _extract_2d_info(C, prefer_order=order, is_complex=is_complex)
    if owner is not C or (_is_numpy_array(C) and not C.flags.writeable):
        kind = "complex128" if is_complex else "float64"
        raise ValueError(f"GEMM requires writable zero-copy {kind} output")
    if shape != (m, n):
        raise ValueError(f"C shape {shape} != expected {(m, n)}")
    return C, ptr, order, ld


def dgemm(
    A: Any,
    B: Any,
    C: Any = None,
    alpha: float = 1.0,
    beta: float = 0.0,
    trans_a: Union[str, int] = "N",
    trans_b: Union[str, int] = "N",
    s: int = 16,
    ctx: Optional[OzakiContext] = None,
    return_profile: bool = False,
    *,
    workspace: str = "performance",
    max_workspace_bytes: Optional[int] = None,
) -> Any:
    """FP64 DGEMM C := alpha * op(A) * op(B) + beta * C via Intel AMX Ozaki-II.

    The optional positive byte limit covers real plan allocations for this call.
    Balanced and compact use smaller outer tiles. See the profile for tile sizes.
    Zero-copy for both C-contiguous and F-contiguous float64 NumPy arrays (and BufferMatrix).
    """
    lib = _n.load_core()
    c_ctx = _resolve_ctx(ctx)

    mode, max_bytes = _parse_workspace_args(workspace, max_workspace_bytes)
    gemm = lib.ozaki_numa_dgemm_ex
    request = ws = None
    if mode or max_bytes:
        gemm = lib.ozaki_numa_dgemm_workspace
        ws = _n.OzakiWorkspace(mode, max_bytes)
        request = ctypes.byref(ws)

    ta = _parse_trans_real(trans_a)
    tb = _parse_trans_real(trans_b)

    a_in = _unwrap_dlpack(A)
    b_in = a_in if B is A else _unwrap_dlpack(B)
    a_own, a_ptr, a_shape, a_ord, lda = _extract_real_2d_info(a_in, prefer_order="C")
    b_own, b_ptr, b_shape, b_ord, ldb = _extract_real_2d_info(b_in, prefer_order="C")

    M, K_a = a_shape if ta == _n.OZAKI_NO_TRANS else (a_shape[1], a_shape[0])
    K_b, N = b_shape if tb == _n.OZAKI_NO_TRANS else (b_shape[1], b_shape[0])
    if K_a != K_b:
        raise ValueError(f"Inner dimension mismatch: op(A) is {M}x{K_a}, op(B) is {K_b}x{N}")
    K = K_a

    out_order = "F" if a_ord == b_ord == "F" else "C"
    c_out, c_ptr, c_ord, ldc = _gemm_output(C, a_in, b_in, M, N, out_order, False)
    if C is not None and _any_overlap((C, c_out), (a_in, b_in, a_own, b_own)):
        raise ValueError("dgemm output C must not alias input A or B")

    prof = _n.OzakiAmxProfile()
    prof_ptr = ctypes.byref(prof) if return_profile else None

    # C is row-major to the kernel. For F-order C evaluate B.T @ A.T.
    ta_eff = ta if a_ord == c_ord else _flip_trans(ta)
    tb_eff = tb if b_ord == c_ord else _flip_trans(tb)
    if c_ord == "F":
        M, N, ta_eff, tb_eff = N, M, tb_eff, ta_eff
        a_ptr, b_ptr, lda, ldb = b_ptr, a_ptr, ldb, lda
    rc = _ctx_call(
        c_ctx, gemm, ta_eff, tb_eff, M, N, K, float(alpha), a_ptr, max(1, lda), b_ptr, max(1, ldb),
        float(beta), c_ptr, max(1, ldc), int(s), request, prof_ptr, op="DGEMM", ws=ws,
    )
    _ = (a_own, b_own, c_out)
    if rc != 0:
        raise RuntimeError(f"ozaki_numa_dgemm_ex() failed with code {rc}")
    if not return_profile:
        return c_out
    info = _profile_to_dict(prof)
    if ws is not None:
        mt, nt = (ws.m_tile, ws.n_tile) if c_ord == "C" else (ws.n_tile, ws.m_tile)
        info.update(m_tile=mt, n_tile=nt, required_bytes=ws.required_bytes,
                    retained_bytes=ws.retained_bytes)
    return c_out, info


def zgemm(
    A: Any,
    B: Any,
    C: Any = None,
    alpha: complex = 1.0 + 0.0j,
    beta: complex = 0.0 + 0.0j,
    trans_a: Union[str, int] = "N",
    trans_b: Union[str, int] = "N",
    algo: Union[str, int] = "auto",
    s: int = 0,
    imbalance_delta_bits: int = 12,
    dual_b_mode: int = -1,
    ctx: Optional[OzakiContext] = None,
    return_info: bool = False,
    *,
    workspace: str = "performance",
    max_workspace_bytes: Optional[int] = None,
) -> Any:
    """Complex FP64 ZGEMM C := alpha * op(A) * op(B) + beta * C via 2M Gaussian-CRT / 4M."""
    lib = _n.load_core()
    c_ctx = _resolve_ctx(ctx)

    mode, max_bytes = _parse_workspace_args(workspace, max_workspace_bytes)
    ws = _n.OzakiWorkspace(mode, max_bytes) if (mode or max_bytes) else None

    ta = _parse_trans_complex(trans_a)
    tb = _parse_trans_complex(trans_b)

    a_in = _unwrap_dlpack(A)
    b_in = a_in if B is A else _unwrap_dlpack(B)
    a_own, a_ptr, a_shape, a_ord, lda = _extract_complex_2d_info(a_in, prefer_order="C")
    b_own, b_ptr, b_shape, b_ord, ldb = _extract_complex_2d_info(b_in, prefer_order="C")

    M, K_a = a_shape if ta == _n.OZAKI_CBLAS_NO_TRANS else (a_shape[1], a_shape[0])
    K_b, N = b_shape if tb == _n.OZAKI_CBLAS_NO_TRANS else (b_shape[1], b_shape[0])
    if K_a != K_b:
        raise ValueError(f"Inner dimension mismatch: op(A) is {M}x{K_a}, op(B) is {K_b}x{N}")
    K = K_a

    out_order = "F" if a_ord == b_ord == "F" else "C"
    c_out, c_ptr, c_ord, ldc = _gemm_output(C, a_in, b_in, M, N, out_order, True)
    if C is not None and _any_overlap((C, c_out), (a_in, b_in, a_own, b_own)):
        raise ValueError("zgemm output C must not alias input A or B")

    # Match input orders to C's order cleanly (zero-copy when orders already match!)
    if a_ord != c_ord:
        if ta != _n.OZAKI_CONJ_TRANS:
            ta = _n.OZAKI_CBLAS_TRANS if ta == _n.OZAKI_CBLAS_NO_TRANS else _n.OZAKI_CBLAS_NO_TRANS
        else:
            a_own, a_ptr, lda = _to_order_copy(a_own, c_ord, is_complex=True)
    if b_ord != c_ord:
        if tb != _n.OZAKI_CONJ_TRANS:
            tb = _n.OZAKI_CBLAS_TRANS if tb == _n.OZAKI_CBLAS_NO_TRANS else _n.OZAKI_CBLAS_NO_TRANS
        else:
            b_own, b_ptr, ldb = _to_order_copy(b_own, c_ord, is_complex=True)

    c_order = _n.OZAKI_ROW_MAJOR if c_ord == "C" else _n.OZAKI_COL_MAJOR
    zopts = _n.OzakiZgemmOptions()
    lib.ozaki_zgemm_options_init(ctypes.byref(zopts))
    zopts.s = int(s)
    zopts.algo = _parse_zgemm_algo(algo)
    zopts.imbalance_delta_bits = int(imbalance_delta_bits)
    zopts.dual_b_mode = int(dual_b_mode)

    ac = complex(alpha)
    bc = complex(beta)
    alpha_c = _n.OzakiComplex64(ac.real, ac.imag)
    beta_c = _n.OzakiComplex64(bc.real, bc.imag)
    zinfo = _n.OzakiZgemmInfo()
    zinfo_ptr = ctypes.byref(zinfo) if return_info else None

    gemm = lib.ozaki_blas_zgemm_workspace if ws is not None else lib.ozaki_blas_zgemm
    tail = (ctypes.byref(ws), zinfo_ptr) if ws is not None else (zinfo_ptr,)
    rc = _ctx_call(
        c_ctx, gemm, c_order, ta, tb, M, N, K, alpha_c, a_ptr, max(1, lda), b_ptr, max(1, ldb),
        beta_c, c_ptr, max(1, ldc), ctypes.byref(zopts), *tail, op="ZGEMM", ws=ws,
    )
    _ = (a_own, b_own, c_out)
    if rc != 0:
        raise RuntimeError(f"ozaki_blas_zgemm() failed with code {rc}")
    if not return_info:
        return c_out
    return c_out, _merge_ws_info(_zgemm_info_to_dict(zinfo), ws)


def dsyrk_lower(
    A: Any,
    C: Any = None,
    alpha: float = 1.0,
    beta: float = 0.0,
    s: int = 16,
    ctx: Optional[OzakiContext] = None,
    return_profile: bool = False,
    *,
    workspace: str = "performance",
    max_workspace_bytes: Optional[int] = None,
) -> Any:
    """Lower-triangle symmetric rank-k update: C_lower := alpha * A * A^T + beta * C_lower.

    Strictly updates ONLY the lower triangle (i >= j); strict upper triangle (i < j) is NEVER read or written.
    Zero-copy for F-contiguous float64 NumPy arrays and order='F' BufferMatrix.
    """
    lib = _n.load_core()
    c_ctx = _resolve_ctx(ctx)

    mode, max_bytes = _parse_workspace_args(workspace, max_workspace_bytes)
    ws = _n.OzakiWorkspace(mode, max_bytes) if (mode or max_bytes) else None

    a_in = _unwrap_dlpack(A)
    a_raw, a_raw_ptr, a_shape, a_ord, a_raw_ld = _extract_real_2d_info(a_in, prefer_order="F")
    N, K = a_shape
    if a_ord == "F":
        a_own, a_ptr, lda = a_raw, a_raw_ptr, a_raw_ld
    else:
        a_own, a_ptr, lda = _to_order_copy(a_raw, "F", is_complex=False)

    c_writeback_c = None
    if C is None:
        if _is_numpy_array(a_in):
            c_out = _np.zeros((N, N), dtype=_np.float64, order="F")
            c_own, c_ptr, ldc = c_out, int(c_out.ctypes.data), N
        else:
            c_out = BufferMatrix.zeros((N, N), order="F", is_complex=False)
            c_own, c_ptr, ldc = c_out, c_out.data_ptr(), c_out.ld
    else:
        if _has_real_numpy_dlpack() and _is_pure_dlpack_candidate(C):
            _check_dlpack_cpu_device(C)
        if not (isinstance(C, BufferMatrix) or _is_numpy_array(C)):
            raise TypeError("DSYRK output must be a BufferMatrix or ndarray")
        if C.shape != (N, N):
            raise ValueError(f"C shape {C.shape} != expected {(N, N)}")
        if _is_numpy_array(C):
            if not C.flags.writeable:
                raise ValueError("DSYRK requires writable C")
            if C.dtype != _np.float64 and (ws is not None or c_ctx.workspace_budget != ("performance", 0)):
                raise ValueError("Bounded DSYRK requires a float64 output array")
        elif C.is_complex:
            raise TypeError("DSYRK requires a real output matrix")
        if _any_overlap((C,), (a_in, a_raw, a_own)):
            raise ValueError("dsyrk_lower output C must not alias input A")
        # Convert only the lower triangle, even if C has a different dtype.
        c_out = C
        c_own, c_ptr, ldc = _to_order_copy(C, "F", lower_triangle_only=True)
        if c_own is not C:
            c_writeback_c = (C, c_own)
        if _any_overlap((c_own,), (a_in, a_raw, a_own)):
            raise ValueError("dsyrk_lower output C must not alias input A")

    prof = _n.OzakiAmxProfile()
    prof_ptr = ctypes.byref(prof) if return_profile else None
    syrk = lib.ozaki_numa_dsyrk_lower_workspace if ws is not None else lib.ozaki_numa_dsyrk_lower
    tail = (ctypes.byref(ws), prof_ptr) if ws is not None else (prof_ptr,)
    rc = _ctx_call(c_ctx, syrk, N, K, float(alpha), a_ptr, max(1, lda), float(beta), c_ptr, max(1, ldc),
                   int(s), *tail, op="DSYRK", ws=ws)
    _ = (a_own, c_own)
    if rc != 0:
        raise RuntimeError(f"ozaki_numa_dsyrk_lower() failed with code {rc}")

    if c_writeback_c is not None:
        dst_c, src_f = c_writeback_c
        if _is_numpy_array(dst_c):
            for j in range(N):
                dst_c[j:, j] = src_f[j:, j]
        else:
            for j in range(N):
                for i in range(j, N):
                    dst_c.set(i, j, src_f.get(i, j))

    if not return_profile:
        return c_out
    return c_out, _merge_ws_info(_profile_to_dict(prof), ws)


# ============================================================================
# Three-Stage Adaptive Precision Solvers: solve (LU) & cholesky_solve (Cholesky)
# ============================================================================

def _run_mxp_solve(
    is_sym_lower: bool,
    A: Any,
    B: Any,
    stage1_prec: Union[str, int] = "auto",
    stage2_s: int = 10,
    stage3_s: int = 16,
    max_krylov_iters: int = 24,
    max_stage2_iters: int = 8,
    nb: int = 0,
    nb_stage2: int = 0,
    nb_stage3: int = 0,
    disable_stage1: bool = False,
    disable_stage2: bool = False,
    target_hpl_err: float = 0.01,
    overwrite_b: bool = False,
    ctx: Optional[OzakiContext] = None,
    return_info: bool = False,
) -> Any:
    mxp = _n.load_mxp(required=True)
    if mxp is None:
        raise RuntimeError("MXP solver failed to load")
    precision = _parse_stage1_prec(stage1_prec)
    native = _n.is_native_mxp()
    if native:
        if precision not in (_n.OZAKI_MXP_PREC_AUTO, _n.OZAKI_MXP_PREC_STAGE3_ONLY):
            raise ValueError("The native solver supports auto and stage3 only. "
                             "Run `make phase35` and select the hybrid solver for Stage 1 or 2.")
        # Match a zero decimal prefix, as parsed by the C solver's strtol.
        intermediate = os.environ.get("OZAKI_MXP_NATIVE_INTERMEDIATE", "")
        if re.match(r"\s*[+-]?0+(?![0-9])", intermediate, flags=re.ASCII):
            raise ValueError("The native solver requires OZAKI_MXP_NATIVE_INTERMEDIATE to be enabled. "
                             "Enable it or run `make phase35` and select the hybrid solver.")

    a_in = _unwrap_dlpack(A)
    b_in = a_in if B is A else _unwrap_dlpack(B)
    a_raw, a_raw_ptr, a_shape, a_ord, a_raw_ld = _extract_real_2d_info(a_in, prefer_order="F")
    N, N_col = a_shape
    if N != N_col:
        raise ValueError(f"A must be square, got shape {a_shape}")

    # Zero-copy F-order fast path for read-only A; lower-triangle-only copy for Cholesky C-order A
    if a_ord == "F":
        a_own, a_ptr, lda = a_raw, a_raw_ptr, a_raw_ld
    else:
        a_own, a_ptr, lda = _to_order_copy(
            a_raw, "F", is_complex=False, lower_triangle_only=is_sym_lower
        )
    lda = max(1, lda)

    b_work, b_ptr, nrhs, ldb, b_is_1d = _prepare_rhs(b_in, N, overwrite_b, strict=False, _orig_b=B)
    if overwrite_b and _any_overlap((a_in, a_raw, a_own), (b_in, b_work)):
        b_work, b_ptr, nrhs, ldb, b_is_1d = _prepare_rhs(b_in, N, False, strict=False, _orig_b=B)

    opts = _n.OzakiMxpOptions()
    mxp.ozaki_mxp_options_init(ctypes.byref(opts))
    opts.stage1_prec = precision
    opts.stage2_s = int(stage2_s)
    opts.stage3_s = int(stage3_s)
    opts.max_krylov_iters = int(max_krylov_iters)
    opts.max_stage2_iters = int(max_stage2_iters)
    opts.nb = int(nb)
    opts.nb_stage2 = int(nb_stage2)
    opts.nb_stage3 = int(nb_stage3)
    opts.disable_stage1 = 1 if disable_stage1 else 0
    opts.disable_stage2 = 1 if disable_stage2 else 0
    opts.target_hpl_err = float(target_hpl_err)

    info = _n.OzakiMxpInfo()
    solve_fn = mxp.ozaki_dposv_mxp if is_sym_lower else mxp.ozaki_dgesv_mxp
    rc = _ctx_call(ctx, solve_fn, N, nrhs, a_ptr, lda, b_ptr, ldb, ctypes.byref(opts),
                   ctypes.byref(info), op="dposv" if is_sym_lower else "dgesv")
    _ = a_own

    if rc > 0:
        if is_sym_lower:
            raise LinAlgError(
                f"Matrix is not symmetric positive definite (leading minor {rc} is not positive definite)",
                info=int(rc),
            )
        raise LinAlgError(
            f"Matrix is singular (zero U diagonal pivot at 1-based index {rc})",
            info=int(rc),
        )
    if rc < 0:
        raise RuntimeError(f"ozaki_{'dposv' if is_sym_lower else 'dgesv'}_mxp() failed with code {rc}")

    if b_is_1d and isinstance(b_work, BufferMatrix):
        res: Any = list(b_work.data[:N])
    else:
        res = b_work

    return (res, _mxp_info_to_dict(info)) if return_info else res


def solve(
    A: Any,
    B: Any,
    stage1_prec: Union[str, int] = "auto",
    stage2_s: int = 10,
    stage3_s: int = 16,
    max_krylov_iters: int = 24,
    max_stage2_iters: int = 8,
    nb: int = 0,
    nb_stage2: int = 0,
    nb_stage3: int = 0,
    disable_stage1: bool = False,
    disable_stage2: bool = False,
    target_hpl_err: float = 0.01,
    overwrite_b: bool = False,
    ctx: Optional[OzakiContext] = None,
    return_info: bool = False,
) -> Any:
    """Solve A * X = B using native Stage 3 or hybrid adaptive-precision LU.

    Iterative refinement targets the normwise HPL backward error
    ``||B - A*X||_inf / ((||A||_inf * ||X||_inf + ||B||_inf) * N * eps)``.
    Like standard FP64 LAPACK ``dgesv``, extreme exponent spreads where
    intermediate triangular updates overflow/underflow or mixed-scale RHS
    vectors requiring componentwise relative accuracy fall outside the
    single-exponent scalar-scaling scope.
    """
    return _run_mxp_solve(
        False, A, B,
        stage1_prec=stage1_prec, stage2_s=stage2_s, stage3_s=stage3_s,
        max_krylov_iters=max_krylov_iters, max_stage2_iters=max_stage2_iters,
        nb=nb, nb_stage2=nb_stage2, nb_stage3=nb_stage3,
        disable_stage1=disable_stage1, disable_stage2=disable_stage2,
        target_hpl_err=target_hpl_err, overwrite_b=overwrite_b,
        ctx=ctx, return_info=return_info,
    )


def cholesky_solve(
    A: Any,
    B: Any,
    stage1_prec: Union[str, int] = "auto",
    stage2_s: int = 10,
    stage3_s: int = 16,
    max_krylov_iters: int = 24,
    max_stage2_iters: int = 8,
    nb: int = 0,
    nb_stage2: int = 0,
    nb_stage3: int = 0,
    disable_stage1: bool = False,
    disable_stage2: bool = False,
    target_hpl_err: float = 0.01,
    overwrite_b: bool = False,
    ctx: Optional[OzakiContext] = None,
    return_info: bool = False,
) -> Any:
    """Solve SPD A * X = B from its lower triangle using native or hybrid Cholesky."""
    return _run_mxp_solve(
        True, A, B,
        stage1_prec=stage1_prec, stage2_s=stage2_s, stage3_s=stage3_s,
        max_krylov_iters=max_krylov_iters, max_stage2_iters=max_stage2_iters,
        nb=nb, nb_stage2=nb_stage2, nb_stage3=nb_stage3,
        disable_stage1=disable_stage1, disable_stage2=disable_stage2,
        target_hpl_err=target_hpl_err, overwrite_b=overwrite_b,
        ctx=ctx, return_info=return_info,
    )


# ============================================================================
# In-Place LAPACK ColMajor Factor & Solve (dgetrf/dgetrs, dpotrf/dpotrs)
# ============================================================================

def _prep_f_square_mutable(A: Any, overwrite_a: bool, lower_only: bool) -> Tuple[Any, int, int, int]:
    a_in = _unwrap_dlpack(A)
    a_raw, a_ptr, (N, N2), a_ord, a_ld = _extract_real_2d_info(a_in, prefer_order="F")
    if N != N2:
        raise ValueError(f"A must be square, got shape {(N, N2)}")
    if overwrite_a:
        f_ok = (a_in is A) and (a_raw is A) and (
            a_ord == "F"
            or (
                _is_numpy_array(A)
                and A.dtype == _np.float64
                and (N == 0 or bool(getattr(A.flags, "f_contiguous", False)))
            )
        )
        if not f_ok:
            raise ValueError("overwrite_a=True requires an F-contiguous float64 ndarray or F-order BufferMatrix")
        if _is_numpy_array(a_raw) and not a_raw.flags.writeable:
            raise ValueError("overwrite_a=True requires a writeable ndarray")
        ld = int(a_raw.strides[1] // 8) if (_is_numpy_array(a_raw) and N > 1) else max(1, a_ld)
        return a_raw, a_ptr, N, max(1, ld)
    if a_ord == "F":
        if isinstance(a_raw, BufferMatrix):
            w = a_raw.copy()
            return w, w.data_ptr(), N, max(1, w.ld)
        assert _np is not None
        w = _np.array(a_raw, dtype=_np.float64, order="F", copy=True)
        return w, int(w.ctypes.data), N, max(1, N)
    w, ptr, ld = _to_order_copy(a_raw, "F", is_complex=False, lower_triangle_only=lower_only)
    if w is a_in or w is A:
        assert _np is not None
        w = _np.array(w, dtype=_np.float64, order="F", copy=True)
        ptr = int(w.ctypes.data)
        ld = max(1, N)
    return w, ptr, N, max(1, ld)


def _prepare_rhs(
    B: Any, N: int, overwrite_b: bool, *, strict: bool, _orig_b: Any = _UNSET
) -> Tuple[Any, int, int, int, bool]:
    """In-place LAPACK calls require a compatible RHS when overwrite_b is set.
    The adaptive solver also accepts inputs that require a private copy.
    """
    orig_b = B if _orig_b is _UNSET else _orig_b
    B = _unwrap_dlpack(B)
    is_dlpack = B is not orig_b
    if isinstance(B, BufferMatrix):
        if B.is_complex:
            raise TypeError("Expected real float64 BufferMatrix for B")
        if B.shape[0] != N:
            raise ValueError(f"B shape {B.shape} incompatible with N={N}")
        if overwrite_b and strict and B.order != "F":
            raise ValueError("overwrite_b=True requires an F-order BufferMatrix")
        w, _, _ = _to_order_copy(B, "F")
        if w is B and not overwrite_b:
            w = B.copy()
        return w, w.data_ptr(), B.shape[1], max(1, w.ld), False
    if _np is not None and (not strict or not isinstance(B, (list, tuple))):
        a = B if _is_numpy_array(B) else _np.asarray(B, dtype=_np.float64)
        if a.ndim not in (1, 2) or a.shape[0] != N:
            raise ValueError(f"RHS must have shape ({N},) or ({N}, nrhs), got {a.shape}")
        if overwrite_b and (strict or not is_dlpack) and not a.flags.writeable:
            raise ValueError("overwrite_b=True requires a writeable ndarray")
        vector = a.ndim == 1
        nrhs = 1 if vector else int(a.shape[1])
        padded = not vector and a.strides[0] == 8 and a.strides[1] >= N * 8 and a.strides[1] % 8 == 0
        eligible = (
            a is orig_b
            and a.dtype == _np.float64
            and (a.size == 0 or bool(getattr(a.flags, "f_contiguous", False)) or (strict and padded))
        )
        if overwrite_b and strict and not eligible:
            raise ValueError("overwrite_b=True requires a column-major float64 ndarray")
        w = a if overwrite_b and eligible else _np.array(a, dtype=_np.float64, order="F", copy=True)
        ldb = int(w.strides[1] // 8) if nrhs > 1 and N > 0 else max(1, N)
        return w, int(w.ctypes.data), nrhs, max(1, ldb), vector
    if overwrite_b and strict:
        raise ValueError("overwrite_b=True requires an F-contiguous float64 ndarray or F-order BufferMatrix")
    if isinstance(B, (list, tuple)) and (not B or not isinstance(B[0], (list, tuple))):
        if len(B) != N:
            raise ValueError(f"b length {len(B)} != N={N}")
        w = BufferMatrix(array.array("d", (float(v) for v in B)), (N, 1), order="F")
        return w, w.data_ptr(), 1, max(1, N), True
    w, ptr, shape, _, ldb = _extract_real_2d_info(B, prefer_order="F")
    if shape[0] != N:
        raise ValueError(f"B shape {shape} incompatible with N={N}")
    return w, ptr, shape[1], max(1, ldb), False


def _run_inplace_factor(
    is_sym_lower: bool, A: Any, *, overwrite_a: bool = False, stage3_s: int = 16,
    nb_stage3: int = 0, ctx: Optional[OzakiContext] = None, return_info: bool = False,
) -> Any:
    mxp = _n.load_mxp(required=True)
    if mxp is None:
        raise RuntimeError("MXP solver failed to load")
    a_work, a_ptr, N, lda = _prep_f_square_mutable(A, overwrite_a, lower_only=is_sym_lower)
    opts = _n.OzakiMxpOptions()
    mxp.ozaki_mxp_options_init(ctypes.byref(opts))
    opts.stage3_s, opts.nb_stage3 = int(stage3_s), int(nb_stage3)
    info = _n.OzakiMxpInfo()
    if is_sym_lower:
        rc = _ctx_call(ctx, mxp.ozaki_dpotrf, N, a_ptr, lda, ctypes.byref(opts), ctypes.byref(info), op="dpotrf")
        if rc > 0:
            raise LinAlgError(f"Matrix is not symmetric positive definite (leading minor {rc})", info=int(rc))
        if rc < 0:
            raise RuntimeError(f"ozaki_dpotrf() failed with code {rc}")
        return (a_work, _mxp_info_to_dict(info)) if return_info else a_work
    if _np is not None and not isinstance(a_work, BufferMatrix):
        ipiv: Any = _np.empty(N, dtype=_np.intc)
        ipiv_ptr = int(ipiv.ctypes.data)
    else:
        ipiv = array.array("i", [0]) * N
        ipiv_ptr = int(ipiv.buffer_info()[0])
    rc = _ctx_call(ctx, mxp.ozaki_dgetrf, N, a_ptr, lda, ipiv_ptr, ctypes.byref(opts), ctypes.byref(info), op="dgetrf")
    if rc > 0:
        raise LinAlgError(f"Matrix is singular (zero U diagonal pivot at 1-based index {rc})", info=int(rc))
    if rc < 0:
        raise RuntimeError(f"ozaki_dgetrf() failed with code {rc}")
    return (a_work, ipiv, _mxp_info_to_dict(info)) if return_info else (a_work, ipiv)


def _run_inplace_trsolve(
    is_sym_lower: bool, F: Any, ipiv: Any, B: Any, *,
    overwrite_b: bool = False, ctx: Optional[OzakiContext] = None,
) -> Any:
    mxp = _n.load_mxp(required=True)
    if mxp is None:
        raise RuntimeError("MXP solver failed to load")
    f_in = _unwrap_dlpack(F)
    b_in = f_in if B is F else _unwrap_dlpack(B)
    ipiv_in = None if is_sym_lower else (f_in if ipiv is F else (b_in if ipiv is B else _unwrap_dlpack(ipiv)))
    f_raw, f_ptr, (N, N2), f_ord, f_ld = _extract_real_2d_info(f_in, prefer_order="F")
    if N != N2:
        raise ValueError(f"Factor must be square, got shape {(N, N2)}")
    f_own, lda = (f_raw, max(1, f_ld)) if f_ord == "F" else (None, 0)
    if f_own is None:
        f_own, f_ptr, lda = _to_order_copy(f_raw, "F", is_complex=False, lower_triangle_only=is_sym_lower)
        lda = max(1, lda)
    b_work, b_ptr, nrhs, ldb, b_is_1d = _prepare_rhs(b_in, N, overwrite_b, strict=True, _orig_b=B)
    if _any_overlap((f_in, f_raw, f_own), (b_work, b_in) if overwrite_b else (b_work,)):
        op = "dpotrs" if is_sym_lower else "dgetrs"
        raise ValueError(f"{op} RHS B must not alias or share memory with factor F")
    if is_sym_lower:
        rc = _ctx_call(ctx, mxp.ozaki_dpotrs, N, nrhs, f_ptr, lda, b_ptr, ldb, op="dpotrs")
        _ = (f_own, f_in, b_in)
    else:
        if _np is not None and isinstance(ipiv_in, _np.ndarray):
            if ipiv_in.ndim != 1 or ipiv_in.shape[0] != N:
                raise ValueError(f"ipiv must have shape ({N},), got {ipiv_in.shape}")
            ip_own: Any = _np.ascontiguousarray(ipiv_in, dtype=_np.intc)
            ip_ptr = int(ip_own.ctypes.data)
        else:
            ip_own = (
                ipiv_in
                if (isinstance(ipiv_in, array.array) and ipiv_in.typecode == "i")
                else array.array("i", (int(v) for v in ipiv_in))
            )
            if len(ip_own) != N:
                raise ValueError(f"ipiv length {len(ip_own)} != N={N}")
            ip_ptr = int(ip_own.buffer_info()[0])
        if _any_overlap((ipiv_in, ip_own), (b_work, b_in) if overwrite_b else (b_work,)):
            raise ValueError("dgetrs RHS B must not alias or share memory with ipiv")
        rc = _ctx_call(ctx, mxp.ozaki_dgetrs, N, nrhs, f_ptr, lda, ip_ptr, b_ptr, ldb, op="dgetrs")
        _ = (f_own, ip_own, f_in, b_in, ipiv_in)
    if rc:
        op = "dpotrs" if is_sym_lower else "dgetrs"
        raise RuntimeError(f"ozaki_{op}() failed with code {rc}")
    return list(b_work.data[:N]) if (b_is_1d and isinstance(b_work, BufferMatrix)) else b_work


def dgetrf(A: Any, *, overwrite_a: bool = False, stage3_s: int = 16, nb_stage3: int = 0,
           ctx: Optional[OzakiContext] = None, return_info: bool = False) -> Any:
    """In-place ColMajor FP64 LU factorization P*A = L*U (1-based LAPACK ipiv)."""
    return _run_inplace_factor(False, A, overwrite_a=overwrite_a, stage3_s=stage3_s,
                               nb_stage3=nb_stage3, ctx=ctx, return_info=return_info)


def dgetrs(LU: Any, ipiv: Any, B: Any, *, overwrite_b: bool = False, ctx: Optional[OzakiContext] = None) -> Any:
    """Solve A*X = B using LU factors and 1-based LAPACK ipiv from dgetrf()."""
    return _run_inplace_trsolve(False, LU, ipiv, B, overwrite_b=overwrite_b, ctx=ctx)


def dpotrf(A: Any, *, overwrite_a: bool = False, stage3_s: int = 16, nb_stage3: int = 0,
           ctx: Optional[OzakiContext] = None, return_info: bool = False) -> Any:
    """In-place ColMajor FP64 lower Cholesky A = L*L^T (strict upper untouched)."""
    return _run_inplace_factor(True, A, overwrite_a=overwrite_a, stage3_s=stage3_s,
                               nb_stage3=nb_stage3, ctx=ctx, return_info=return_info)


def dpotrs(L: Any, B: Any, *, overwrite_b: bool = False, ctx: Optional[OzakiContext] = None) -> Any:
    """Solve A*X = B using lower Cholesky factor L from dpotrf() (strict upper unread)."""
    return _run_inplace_trsolve(True, L, None, B, overwrite_b=overwrite_b, ctx=ctx)


# ============================================================================
# Opt-in NumPy / SciPy Patcher
# ============================================================================

class _ScipyPatchHandle:
    """Restorable monkey-patch handle returned by patch_scipy()."""

    def __init__(self, patches: list[Tuple[Any, str, Any]]) -> None:
        self._patches = patches
        self._active = True

    def unpatch(self) -> None:
        if not self._active:
            return
        for mod, attr, orig in reversed(self._patches):
            setattr(mod, attr, orig)
        self._active = False

    def __call__(self) -> None:
        self.unpatch()

    def __enter__(self) -> "_ScipyPatchHandle":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.unpatch()


def patch_scipy(
    ctx: Optional[OzakiContext] = None,
    min_n: int = 512,
) -> _ScipyPatchHandle:
    """Opt-in monkey-patch of numpy.linalg.solve and scipy.linalg.solve for large FP64 systems.

    Returns a handle that can be used as a context manager or called as `handle.unpatch()`.
    """
    patches: list[Tuple[Any, str, Any]] = []

    if _np is not None:
        orig_np_solve = _np.linalg.solve

        def _ozaki_np_solve(a: Any, b: Any) -> Any:
            if (
                type(a) is _np.ndarray
                and type(b) is _np.ndarray
                and a.ndim == 2
                and a.shape[0] == a.shape[1]
                and a.shape[0] >= min_n
                and b.ndim in (1, 2)
                and b.shape[0] == a.shape[0]
                and a.dtype == _np.float64
                and b.dtype == _np.float64
                and _np.isfinite(a).all()
                and _np.isfinite(b).all()
            ):
                return solve(a, b, ctx=ctx)
            return orig_np_solve(a, b)

        _np.linalg.solve = _ozaki_np_solve
        patches.append((_np.linalg, "solve", orig_np_solve))

    try:
        import scipy.linalg as _sla  # type: ignore
    except ImportError:
        _sla = None

    if _sla is not None and _np is not None:
        orig_sp_solve = _sla.solve
        _allowed_sp_kwargs = frozenset(
            {"assume_a", "lower", "overwrite_a", "overwrite_b", "check_finite", "transposed"}
        )

        def _ozaki_sp_solve(a: Any, b: Any, *args: Any, **kwargs: Any) -> Any:
            assume_a = kwargs.get("assume_a", "gen")
            transposed = kwargs.get("transposed", False)
            lower = kwargs.get("lower", False)
            if (
                not args
                and not transposed
                and _allowed_sp_kwargs.issuperset(kwargs)
                and type(a) is _np.ndarray
                and type(b) is _np.ndarray
                and a.ndim == 2
                and a.shape[0] == a.shape[1]
                and a.shape[0] >= min_n
                and b.ndim in (1, 2)
                and b.shape[0] == a.shape[0]
                and a.dtype == _np.float64
                and b.dtype == _np.float64
            ):
                check_finite = bool(kwargs.get("check_finite", True))
                eff_overwrite_b = bool(kwargs.get("overwrite_b", False)) and b.flags.writeable
                if assume_a in ("gen", "general"):
                    if _np.isfinite(a).all() and _np.isfinite(b).all():
                        return solve(a, b, overwrite_b=eff_overwrite_b, ctx=ctx)
                elif assume_a in ("pos", "positive definite") and lower:
                    if check_finite:
                        finite_ok = bool(_np.isfinite(a).all() and _np.isfinite(b).all())
                    else:
                        finite_ok = bool(
                            _np.isfinite(b).all()
                            and all(_np.isfinite(a[j:, j]).all() for j in range(a.shape[0]))
                        )
                    if finite_ok:
                        return cholesky_solve(a, b, overwrite_b=eff_overwrite_b, ctx=ctx)
            return orig_sp_solve(a, b, *args, **kwargs)

        _sla.solve = _ozaki_sp_solve
        patches.append((_sla, "solve", orig_sp_solve))

    return _ScipyPatchHandle(patches)


def hpl_error(A: Any, X: Any, B: Any, symmetric_lower: bool = False) -> float:
    """Compute the FP64 Netlib HPL backward error with the selected solver."""
    mxp = _n.load_mxp(required=True)
    if mxp is None:
        raise RuntimeError("MXP solver failed to load")
    a_in = _unwrap_dlpack(A)
    x_in = a_in if X is A else _unwrap_dlpack(X)
    b_in = a_in if B is A else (x_in if B is X else _unwrap_dlpack(B))
    a_raw, _, a_shape, _, _ = _extract_real_2d_info(a_in, prefer_order="F")
    N, N2 = a_shape
    if N != N2:
        raise ValueError(f"A must be square, got {a_shape}")
    a_own, a_ptr, lda = _to_order_copy(a_raw, "F", is_complex=False, lower_triangle_only=symmetric_lower)

    def _prep_rhs(rhs: Any, name: str) -> Tuple[Any, int, int, int]:
        rhs = _unwrap_dlpack(rhs)
        if not isinstance(rhs, BufferMatrix) and _np is not None:
            arr = rhs if isinstance(rhs, _np.ndarray) else _np.asarray(rhs)
            if arr.ndim not in (1, 2) or _np.iscomplexobj(arr):
                raise ValueError(f"{name} must be a real vector or matrix")
            if arr.ndim == 1:
                arr = arr.reshape((-1, 1))
            rhs = arr
        elif not isinstance(rhs, BufferMatrix):
            if isinstance(rhs, (list, tuple)) and rhs and isinstance(rhs[0], (list, tuple)):
                rhs, _, _, _, _ = _extract_real_2d_info(rhs, prefer_order="F")
            else:
                values = array.array("d", (float(v) for v in rhs))
                rhs = BufferMatrix(values, (len(values), 1), order="F")
        if isinstance(rhs, BufferMatrix) and rhs.is_complex:
            raise ValueError(f"{name} must be a real vector or matrix")
        rows, cols = rhs.shape
        if rows != N:
            raise ValueError(f"{name} must have {N} rows, got {rows}")
        own, ptr, ld = _to_order_copy(rhs, "F", is_complex=False)
        return own, ptr, ld, cols

    x_own, x_ptr, ldx, nrhs_x = _prep_rhs(x_in, "X")
    b_own, b_ptr, ldb, nrhs_b = _prep_rhs(b_in, "B")
    if nrhs_x != nrhs_b:
        raise ValueError(f"nrhs mismatch: X has {nrhs_x}, B has {nrhs_b}")

    fn = mxp.ozaki_mxp_hpl_error_sym_lower if symmetric_lower else mxp.ozaki_mxp_hpl_error_general
    err = float(fn(N, nrhs_x, a_ptr, lda, x_ptr, ldx, b_ptr, ldb))
    _ = (a_own, x_own, b_own)
    return err if math.isfinite(err) else float("inf")
