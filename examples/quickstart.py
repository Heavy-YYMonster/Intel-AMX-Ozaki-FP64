#!/usr/bin/env python3
"""Minimal end-to-end quickstart for the ozaki_amx Python API.

Demonstrates:
  1. FP64 DGEMM with explicit s=16 and adaptive s=0
  2. Stationary PrepackedB reuse (bitwise identical to cold DGEMM)
  3. Complex FP64 ZGEMM (2M Gaussian-CRT, s=17)
  4. Lower-triangle DSYRK (strict upper triangle untouched)
  5. Three-stage adaptive-precision LU (`solve`) and Cholesky (`cholesky_solve`)
  6. Workspace memory release (`trim_workspace`)

Works with NumPy when installed and falls back cleanly to the built-in
stdlib `BufferMatrix` container otherwise. Uses explicit runtime checks
(never bare `assert`) so verification remains active under `python -O`.

Usage (from repository root after `make all`):
    python3 examples/quickstart.py
    python3 -O examples/quickstart.py
"""

from __future__ import annotations

import math
import random
import struct
import sys
from pathlib import Path
from typing import Any

# Allow running directly from the repository without editable install.
_REPO_PYTHON = Path(__file__).resolve().parents[1] / "python"
if _REPO_PYTHON.is_dir() and str(_REPO_PYTHON) not in sys.path:
    sys.path.insert(0, str(_REPO_PYTHON))

import ozaki_amx as oz  # noqa: E402
from ozaki_amx import BufferMatrix, OzakiContext  # noqa: E402

try:
    import numpy as np  # type: ignore
except ImportError:
    np = None


def _check(cond: bool, message: str) -> None:
    if not cond:
        raise RuntimeError(message)


def _f64_bits(x: float) -> int:
    return struct.unpack("<Q", struct.pack("<d", float(x)))[0]


def _make_real_matrix(rows: int, cols: int, seed: int, order: str = "C") -> Any:
    if np is not None:
        rng = np.random.default_rng(seed)
        arr = rng.uniform(-1.0, 1.0, size=(rows, cols))
        return np.array(arr, dtype=np.float64, order=order)
    rng = random.Random(seed)
    bm = BufferMatrix.zeros((rows, cols), order=order, is_complex=False)
    for i in range(rows):
        for j in range(cols):
            bm.set(i, j, rng.uniform(-1.0, 1.0))
    return bm


def _make_complex_matrix(rows: int, cols: int, seed: int, order: str = "C") -> Any:
    if np is not None:
        rng = np.random.default_rng(seed)
        re = rng.uniform(-1.0, 1.0, size=(rows, cols))
        im = rng.uniform(-1.0, 1.0, size=(rows, cols))
        return np.array(re + 1j * im, dtype=np.complex128, order=order)
    rng = random.Random(seed)
    bm = BufferMatrix.zeros((rows, cols), order=order, is_complex=True)
    for i in range(rows):
        for j in range(cols):
            bm.set(i, j, complex(rng.uniform(-1.0, 1.0), rng.uniform(-1.0, 1.0)))
    return bm


def _ref_dgemm_bm(A: BufferMatrix, B: BufferMatrix, C0: BufferMatrix, alpha: float, beta: float) -> BufferMatrix:
    M, K = A.shape
    N = B.shape[1]
    out = BufferMatrix.zeros((M, N), order=C0.order, is_complex=False)
    for i in range(M):
        for j in range(N):
            acc = 0.0
            for k in range(K):
                acc += float(A.get(i, k)) * float(B.get(k, j))
            out.set(i, j, alpha * acc + beta * float(C0.get(i, j)))
    return out


def _ref_zgemm_bm(A: BufferMatrix, B: BufferMatrix) -> BufferMatrix:
    M, K = A.shape
    N = B.shape[1]
    out = BufferMatrix.zeros((M, N), order="C", is_complex=True)
    for i in range(M):
        for j in range(N):
            acc = 0j
            for k in range(K):
                acc += complex(A.get(i, k)) * complex(B.get(k, j))
            out.set(i, j, acc)
    return out


def _rel_frob_real(got: Any, ref: Any, lower_only: bool = False) -> float:
    if np is not None and isinstance(got, np.ndarray):
        diff = np.tril(got - ref) if lower_only else (got - ref)
        base = np.tril(ref) if lower_only else ref
        if not np.all(np.isfinite(diff)):
            return float("inf")
        denom = float(np.linalg.norm(base, ord="fro"))
        num = float(np.linalg.norm(diff, ord="fro"))
        return num / denom if denom > 0.0 else num
    esq = 0.0
    rsq = 0.0
    rows, cols = got.shape
    for i in range(rows):
        j_end = (i + 1) if lower_only else cols
        for j in range(j_end):
            gv = float(got.get(i, j))
            rv = float(ref.get(i, j))
            if not math.isfinite(gv):
                return float("inf")
            d = gv - rv
            esq += d * d
            rsq += rv * rv
    return math.sqrt(esq / rsq) if rsq > 0.0 else math.sqrt(esq)


def _rel_frob_complex(got: Any, ref: Any) -> float:
    if np is not None and isinstance(got, np.ndarray):
        diff = got - ref
        if not np.all(np.isfinite(diff)):
            return float("inf")
        denom = float(np.linalg.norm(ref, ord="fro"))
        num = float(np.linalg.norm(diff, ord="fro"))
        return num / denom if denom > 0.0 else num
    esq = 0.0
    rsq = 0.0
    rows, cols = got.shape
    for i in range(rows):
        for j in range(cols):
            gv = complex(got.get(i, j))
            rv = complex(ref.get(i, j))
            if not (math.isfinite(gv.real) and math.isfinite(gv.imag)):
                return float("inf")
            dr = gv.real - rv.real
            di = gv.imag - rv.imag
            esq += dr * dr + di * di
            rsq += rv.real * rv.real + rv.imag * rv.imag
    return math.sqrt(esq / rsq) if rsq > 0.0 else math.sqrt(esq)


def _bitwise_equal_real(X: Any, Y: Any) -> bool:
    if np is not None and isinstance(X, np.ndarray):
        return bool(np.array_equal(X.view(np.uint64), Y.view(np.uint64)))
    rows, cols = X.shape
    for i in range(rows):
        for j in range(cols):
            if _f64_bits(X.get(i, j)) != _f64_bits(Y.get(i, j)):
                return False
    return True


def main() -> int:
    backend = "NumPy" if np is not None else "stdlib BufferMatrix"
    print(f"ozaki_amx v{oz.__version__} quickstart (array backend: {backend})")

    with OzakiContext(nthreads=0, numa_mode="auto", max_s=18) as ctx:
        print(
            f"Context: {ctx.threads} threads across {ctx.sockets} socket(s) "
            f"(S0={ctx.threads_sock0}, S1={ctx.threads_sock1})"
        )

        # 1. FP64 DGEMM: explicit s=16 and adaptive s=0
        M, N, K = 64, 64, 64
        A = _make_real_matrix(M, K, seed=11, order="C")
        B = _make_real_matrix(K, N, seed=22, order="C")
        C0 = _make_real_matrix(M, N, seed=33, order="C")
        alpha, beta = 1.25, -0.5

        if np is not None:
            C_ref = alpha * (A @ B) + beta * C0
            C_s16 = C0.copy()
        else:
            C_ref = _ref_dgemm_bm(A, B, C0, alpha, beta)
            C_s16 = C0.copy()

        _, prof_s16 = oz.dgemm(
            A, B, C=C_s16, alpha=alpha, beta=beta, s=16, ctx=ctx, return_profile=True
        )
        err_s16 = _rel_frob_real(C_s16, C_ref)
        _check(err_s16 < 1e-13, f"dgemm(s=16) residual too large: {err_s16:.3e}")
        print(f"[1/6] dgemm(s=16): rel_frob={err_s16:.2e}, total={prof_s16['total_ms']:.3f} ms")

        C_s0 = C0.copy()
        _, prof_s0 = oz.dgemm(
            A, B, C=C_s0, alpha=alpha, beta=beta, s=0, ctx=ctx, return_profile=True
        )
        err_s0 = _rel_frob_real(C_s0, C_ref)
        _check(err_s0 < 1e-12, f"dgemm(s=0) residual too large: {err_s0:.3e}")
        print(f"[2/6] dgemm(s=0):  rel_frob={err_s0:.2e}, total={prof_s0['total_ms']:.3f} ms")

        # 2. Stationary PrepackedB reuse (bitwise identical to cold s=16)
        C_cold = oz.dgemm(A, B, alpha=1.0, beta=0.0, s=16, ctx=ctx)
        prepacked = ctx.prepack_b(B, trans_b="N", s=16)
        C_pre, prof_pre = prepacked.gemm(A, alpha=1.0, beta=0.0, return_profile=True)
        _check(
            _bitwise_equal_real(C_cold, C_pre),
            "prepack_b().gemm() differed from cold dgemm(s=16)",
        )
        print(f"[3/6] prepack_b:   0 bit diffs vs cold dgemm, total={prof_pre['total_ms']:.3f} ms")

        # 3. Complex FP64 ZGEMM (2M Gaussian-CRT, s=17)
        Az = _make_complex_matrix(48, 48, seed=44, order="C")
        Bz = _make_complex_matrix(48, 48, seed=55, order="C")
        Cz, zinfo = oz.zgemm(Az, Bz, algo="2m", s=17, ctx=ctx, return_info=True)
        Cz_ref = (Az @ Bz) if np is not None else _ref_zgemm_bm(Az, Bz)
        err_z = _rel_frob_complex(Cz, Cz_ref)
        _check(err_z < 1e-13, f"zgemm(2m, s=17) residual too large: {err_z:.3e}")
        print(
            f"[4/6] zgemm(2M):   rel_frob={err_z:.2e}, algo={zinfo['actual_algo']}, "
            f"s={zinfo['actual_s']}, total={zinfo['total_ms']:.3f} ms"
        )

        # 4. Lower-triangle DSYRK
        Asym = _make_real_matrix(64, 48, seed=66, order="F")
        Csym, prof_syrk = oz.dsyrk_lower(Asym, alpha=1.0, beta=0.0, s=16, ctx=ctx, return_profile=True)
        if np is not None:
            Csym_ref = Asym @ Asym.T
        else:
            Csym_ref = BufferMatrix.zeros((64, 64), order="F", is_complex=False)
            for j in range(64):
                for i in range(j, 64):
                    acc = 0.0
                    for k in range(48):
                        acc += float(Asym.get(i, k)) * float(Asym.get(j, k))
                    Csym_ref.set(i, j, acc)
        err_syrk = _rel_frob_real(Csym, Csym_ref, lower_only=True)
        _check(err_syrk < 1e-13, f"dsyrk_lower residual too large: {err_syrk:.3e}")
        print(f"[5/6] dsyrk_lower: rel_frob_lower={err_syrk:.2e}, total={prof_syrk['total_ms']:.3f} ms")

        # 5. Three-stage adaptive-precision LU (`solve`) and Cholesky (`cholesky_solve`)
        Ns = 96
        A_gen = _make_real_matrix(Ns, Ns, seed=77, order="F")
        b_rhs = _make_real_matrix(Ns, 1, seed=88, order="F")
        if np is not None:
            A_gen[np.arange(Ns), np.arange(Ns)] += float(Ns)
            A_spd = _make_real_matrix(Ns, Ns, seed=99, order="F")
            A_spd = 0.5 * (A_spd + A_spd.T)
            A_spd[np.arange(Ns), np.arange(Ns)] = float(Ns + 4)
            A_spd = np.array(A_spd, dtype=np.float64, order="F")
        else:
            for i in range(Ns):
                A_gen.set(i, i, float(A_gen.get(i, i)) + float(Ns))
            A_spd = BufferMatrix.zeros((Ns, Ns), order="F", is_complex=False)
            rng_s = random.Random(99)
            for j in range(Ns):
                for i in range(j, Ns):
                    v = rng_s.uniform(-1.0, 1.0)
                    A_spd.set(i, j, v)
                    A_spd.set(j, i, v)
                A_spd.set(j, j, float(Ns + 4))

        X_lu, info_lu = oz.solve(A_gen, b_rhs, ctx=ctx, return_info=True)
        hpl_lu = oz.hpl_error(A_gen, X_lu, b_rhs, symmetric_lower=False)
        _check(hpl_lu < 1.0, f"solve() HPL backward error too large: {hpl_lu:.3e}")

        X_chol, info_chol = oz.cholesky_solve(A_spd, b_rhs, ctx=ctx, return_info=True)
        hpl_chol = oz.hpl_error(A_spd, X_chol, b_rhs, symmetric_lower=True)
        _check(hpl_chol < 1.0, f"cholesky_solve() HPL backward error too large: {hpl_chol:.3e}")
        print(
            f"[6/6] solvers:     LU stage={info_lu['stage_used']} hpl_err={hpl_lu:.2e} | "
            f"Chol stage={info_chol['stage_used']} hpl_err={hpl_chol:.2e}"
        )

        # 6. Trim cached workspace memory
        ws_before = ctx.workspace_bytes
        oz.trim_workspace(ctx)
        ws_after = ctx.workspace_bytes
        _check(ws_after <= ws_before, f"trim_workspace increased memory: {ws_before} -> {ws_after}")
        print(f"Workspace trimmed: {ws_before} -> {ws_after} bytes")

    print("ALL QUICKSTART CHECKS PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
