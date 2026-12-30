#!/usr/bin/env python3
"""End-to-end verification suite for the ozaki_amx Python package.

Runs cleanly on BOTH bare Python >= 3.9 stdlib (BufferMatrix) AND NumPy/SciPy environments.
Usage:
    python3 python/ozaki_amx/tests/test_ozaki_python.py
"""

from __future__ import annotations

import math
import os
import random
import struct
import sys
import threading
from pathlib import Path

# Allow direct invocation from repo root without editable install
_REPO_PYTHON = str(Path(__file__).resolve().parents[2])
if _REPO_PYTHON not in sys.path:
    sys.path.insert(0, _REPO_PYTHON)

import ozaki_amx as oz  # noqa: E402
from ozaki_amx import BufferMatrix, LinAlgError, OzakiContext  # noqa: E402
from ozaki_amx import _native  # noqa: E402

try:
    import numpy as np  # type: ignore
except ImportError:
    np = None


def _f64_bits(x: float) -> int:
    return struct.unpack("<Q", struct.pack("<d", float(x)))[0]


def _rand_bm_real(rows: int, cols: int, order: str = "C", seed: int = 1) -> BufferMatrix:
    rng = random.Random(seed)
    m = BufferMatrix.zeros((rows, cols), order=order, is_complex=False)
    for i in range(rows):
        for j in range(cols):
            m.set(i, j, rng.uniform(-1.0, 1.0))
    return m


def _rand_bm_complex(
    rows: int,
    cols: int,
    order: str = "C",
    seed: int = 1,
    re_scale: float = 1.0,
    im_scale: float = 1.0,
) -> BufferMatrix:
    rng = random.Random(seed)
    m = BufferMatrix.zeros((rows, cols), order=order, is_complex=True)
    for i in range(rows):
        for j in range(cols):
            m.set(
                i,
                j,
                complex(rng.uniform(-1.0, 1.0) * re_scale, rng.uniform(-1.0, 1.0) * im_scale),
            )
    return m


def _ref_dgemm(A: BufferMatrix, B: BufferMatrix, C0: BufferMatrix, alpha: float, beta: float, ta: str, tb: str) -> BufferMatrix:
    M = A.shape[0] if ta == "N" else A.shape[1]
    K = A.shape[1] if ta == "N" else A.shape[0]
    N = B.shape[1] if tb == "N" else B.shape[0]
    out = BufferMatrix.zeros((M, N), order=C0.order, is_complex=False)
    for i in range(M):
        for j in range(N):
            acc = 0.0
            for k in range(K):
                av = A.get(i, k) if ta == "N" else A.get(k, i)
                bv = B.get(k, j) if tb == "N" else B.get(j, k)
                acc += av * bv
            out.set(i, j, alpha * acc + beta * C0.get(i, j))
    return out


def _ref_zgemm(A: BufferMatrix, B: BufferMatrix, C0: BufferMatrix, alpha: complex, beta: complex, ta: str, tb: str) -> BufferMatrix:
    M = A.shape[0] if ta == "N" else A.shape[1]
    K = A.shape[1] if ta == "N" else A.shape[0]
    N = B.shape[1] if tb == "N" else B.shape[0]
    out = BufferMatrix.zeros((M, N), order=C0.order, is_complex=True)
    for i in range(M):
        for j in range(N):
            acc = 0j
            for k in range(K):
                if ta == "N":
                    av = A.get(i, k)
                elif ta == "T":
                    av = A.get(k, i)
                else:
                    av = A.get(k, i).conjugate()
                if tb == "N":
                    bv = B.get(k, j)
                elif tb == "T":
                    bv = B.get(j, k)
                else:
                    bv = B.get(j, k).conjugate()
                acc += av * bv
            out.set(i, j, alpha * acc + beta * C0.get(i, j))
    return out


def _bm_frob_rel_real(G: BufferMatrix, R: BufferMatrix, lower_only: bool = False) -> float:
    esq = 0.0
    rsq = 0.0
    rows, cols = G.shape
    for i in range(rows):
        j_end = (i + 1) if lower_only else cols
        for j in range(j_end):
            gv = float(G.get(i, j))
            rv = float(R.get(i, j))
            if not math.isfinite(gv):
                return float("inf")
            d = gv - rv
            esq += d * d
            rsq += rv * rv
    return math.sqrt(esq / rsq) if rsq > 0.0 else math.sqrt(esq)


def _bm_frob_rel_complex(G: BufferMatrix, R: BufferMatrix) -> tuple[float, float, float]:
    esq = rsq = esq_r = rsq_r = esq_i = rsq_i = 0.0
    rows, cols = G.shape
    for i in range(rows):
        for j in range(cols):
            gv = complex(G.get(i, j))
            rv = complex(R.get(i, j))
            if not (math.isfinite(gv.real) and math.isfinite(gv.imag)):
                return float("inf"), float("inf"), float("inf")
            dr = gv.real - rv.real
            di = gv.imag - rv.imag
            esq += dr * dr + di * di
            rsq += rv.real * rv.real + rv.imag * rv.imag
            esq_r += dr * dr
            rsq_r += rv.real * rv.real
            esq_i += di * di
            rsq_i += rv.imag * rv.imag
    f_all = math.sqrt(esq / rsq) if rsq > 0.0 else math.sqrt(esq)
    f_re = math.sqrt(esq_r / rsq_r) if rsq_r > 0.0 else math.sqrt(esq_r)
    f_im = math.sqrt(esq_i / rsq_i) if rsq_i > 0.0 else math.sqrt(esq_i)
    return f_all, f_re, f_im


def test_dgemm_and_prepack(ctx: OzakiContext) -> None:
    print("[1/8] Testing dgemm (C/F order, NN/NT/TN/TT, alpha/beta) & PrepackedB...")
    M, N, K = 43, 37, 51
    for order_c in ("C", "F"):
        for ta, tb in (("N", "N"), ("N", "T"), ("T", "N"), ("T", "T")):
            A = _rand_bm_real(M if ta == "N" else K, K if ta == "N" else M, order=order_c, seed=101)
            B = _rand_bm_real(K if tb == "N" else N, N if tb == "N" else K, order=order_c, seed=202)
            C0 = _rand_bm_real(M, N, order=order_c, seed=303)
            C = C0.copy()
            _, prof = oz.dgemm(A, B, C=C, alpha=-1.25, beta=0.75, trans_a=ta, trans_b=tb, s=16, ctx=ctx, return_profile=True)
            R = _ref_dgemm(A, B, C0, -1.25, 0.75, ta, tb)
            err = _bm_frob_rel_real(C, R)
            assert err < 1e-14, f"dgemm {order_c} {ta}{tb} err={err:.3e}"
            assert prof["total_ms"] >= 0.0

    # PrepackedB bitwise match vs dgemm
    A = _rand_bm_real(M, K, order="C", seed=401)
    B = _rand_bm_real(K, N, order="C", seed=402)
    C_direct = oz.dgemm(A, B, alpha=1.5, beta=0.0, s=16, ctx=ctx)
    pb = ctx.prepack_b(B, trans_b="N", s=16)
    C_pre = pb.gemm(A, alpha=1.5, beta=0.0)
    for i in range(M):
        for j in range(N):
            assert _f64_bits(C_direct.get(i, j)) == _f64_bits(C_pre.get(i, j)), "PrepackedB != dgemm bits!"
    print("      PASS: dgemm & PrepackedB (0 bit diffs)!")


def test_zgemm(ctx: OzakiContext) -> None:
    print("[2/8] Testing zgemm (2M, 4M, auto 1e12/1e-12 imbalance fallback, ConjTrans)...")
    M, N, K = 35, 31, 39
    A = _rand_bm_complex(K, M, order="C", seed=501)
    B = _rand_bm_complex(N, K, order="C", seed=502)
    C0 = _rand_bm_complex(M, N, order="C", seed=503)
    alpha = complex(-1.25, 0.5)
    beta = complex(0.75, -0.25)
    R = _ref_zgemm(A, B, C0, alpha, beta, "C", "T")

    for algo in ("2m", "4m"):
        C = C0.copy()
        _, info = oz.zgemm(A, B, C=C, alpha=alpha, beta=beta, trans_a="C", trans_b="T", algo=algo, ctx=ctx, return_info=True)
        err, _, _ = _bm_frob_rel_complex(C, R)
        assert err < 1e-14, f"zgemm {algo} err={err:.3e}"
        assert info["actual_algo"] == algo.upper()

    # Re=1e12 / Im=1e-12 auto-fallback to 4M
    Ai = _rand_bm_complex(M, K, order="C", seed=511, re_scale=1e12, im_scale=1e-12)
    Bi = _rand_bm_complex(K, N, order="C", seed=512, re_scale=1e12, im_scale=1e-12)
    C0i = BufferMatrix.zeros((M, N), order="C", is_complex=True)
    Ri = _ref_zgemm(Ai, Bi, C0i, 1 + 0j, 0j, "N", "N")
    Ci, info_i = oz.zgemm(Ai, Bi, algo="auto", ctx=ctx, return_info=True)
    err_all, err_re, err_im = _bm_frob_rel_complex(Ci, Ri)
    assert info_i["actual_algo"] == "4M" and info_i["fell_back_imbalance"], f"Expected 4M fallback, got {info_i}"
    assert err_all < 1e-14 and err_re < 1e-14 and err_im < 1e-14, f"Imbalance err: {err_all:.2e} {err_re:.2e} {err_im:.2e}"
    print("      PASS: zgemm (2M, 4M, auto 1e12/1e-12 fallback)!")


def test_dsyrk_lower(ctx: OzakiContext) -> None:
    print("[3/8] Testing dsyrk_lower (accuracy & strict upper NaN sentinel untouched)...")
    N, K = 45, 37
    A = _rand_bm_real(N, K, order="F", seed=601)
    C0 = _rand_bm_real(N, N, order="F", seed=602)
    # Poison strict upper triangle (i < j) with NaN
    for j in range(N):
        for i in range(j):
            C0.set(i, j, float("nan"))
    C = C0.copy()
    alpha, beta = -1.5, 0.5
    oz.dsyrk_lower(A, C=C, alpha=alpha, beta=beta, s=16, ctx=ctx)

    # Verify strict upper triangle bit-for-bit untouched
    for j in range(N):
        for i in range(j):
            assert math.isnan(float(C.get(i, j))), f"Strict upper ({i},{j}) modified!"
            assert _f64_bits(C.get(i, j)) == _f64_bits(C0.get(i, j))

    # Reference lower triangle
    R = BufferMatrix.zeros((N, N), order="F", is_complex=False)
    for j in range(N):
        for i in range(j, N):
            acc = 0.0
            for k in range(K):
                acc += float(A.get(i, k)) * float(A.get(j, k))
            R.set(i, j, alpha * acc + beta * float(C0.get(i, j)))
    err = _bm_frob_rel_real(C, R, lower_only=True)
    assert err < 1e-14, f"dsyrk_lower err={err:.3e}"
    print(f"      PASS: dsyrk_lower (frob_lower={err:.2e}, NaN upper untouched)!")


def test_solve_and_cholesky(ctx: OzakiContext) -> None:
    print("[4/8] Testing solve (LU) & cholesky_solve (SPD + NaN upper) + singular/non-SPD LinAlgError...")
    N = 96
    rng = random.Random(701)

    # Well-conditioned general system
    A = BufferMatrix.zeros((N, N), order="F")
    for j in range(N):
        for i in range(N):
            A.set(i, j, rng.uniform(-1.0, 1.0))
        A.set(j, j, float(A.get(j, j)) + float(N))
    A_snap = A.copy()
    B = _rand_bm_real(N, 2, order="F", seed=702)
    B_snap = B.copy()
    X, info = oz.solve(A, B, ctx=ctx, return_info=True)
    expected_stage = 3 if _native.is_native_mxp() else 1
    assert list(A.data) == list(A_snap.data), "solve() mutated read-only A!"
    assert list(B.data) == list(B_snap.data), "solve() mutated B without overwrite_b!"
    hpl = oz.hpl_error(A, X, B, symmetric_lower=False)
    assert hpl <= 0.01, f"LU R_HPL={hpl:.3e} > 0.01"
    assert info["stage_used"] == expected_stage

    # Check the RHS passed to HPL and solve with both layout and width changes.
    for nrhs, order in ((1, "C"), (9, "F")):
        rhs = _rand_bm_real(N, nrhs, order=order, seed=702 + nrhs)
        rhs_original = rhs.copy()
        solution, stages = oz.solve(A, rhs, stage1_prec="stage3", overwrite_b=True,
                                    ctx=ctx, return_info=True)
        assert stages["stage_used"] == 3
        assert (solution is rhs) == (order == "F")
        if order == "C":
            assert rhs.data == rhs_original.data
        assert oz.hpl_error(A, solution, rhs_original) <= 0.01

    for x_bad, b_bad in ((BufferMatrix.zeros((N - 1, 2)), B),
                         (X, BufferMatrix.zeros((N - 1, 2))),
                         (X, BufferMatrix.zeros((N, 1)))):
        try:
            oz.hpl_error(A, x_bad, b_bad)
        except ValueError:
            pass
        else:
            raise AssertionError("Expected HPL RHS shape check to raise ValueError")

    # Singular matrix -> LinAlgError with exact 1-based info == 37
    A_sing = A.copy()
    for i in range(N):
        A_sing.set(i, 36, 0.0)
    try:
        oz.solve(A_sing, B, ctx=ctx)
        raise AssertionError("Expected LinAlgError for singular matrix!")
    except LinAlgError as exc:
        assert exc.info == 37, f"Expected exact LAPACK info=37, got {exc.info}"

    # Well-conditioned SPD system with NaN-poisoned strict upper triangle
    S = BufferMatrix.zeros((N, N), order="F")
    for j in range(N):
        for i in range(j, N):
            S.set(i, j, rng.uniform(-1.0, 1.0))
        S.set(j, j, float(N + 4))
        for i in range(j):
            S.set(i, j, float("nan"))
    S_bits = [_f64_bits(v) for v in S.data]
    Xc, info_c = oz.cholesky_solve(S, B, ctx=ctx, return_info=True)
    assert [_f64_bits(v) for v in S.data] == S_bits, "cholesky_solve() mutated read-only S!"
    hpl_c = oz.hpl_error(S, Xc, B, symmetric_lower=True)
    assert hpl_c <= 0.01, f"Chol R_HPL={hpl_c:.3e} > 0.01"
    assert info_c["stage_used"] == expected_stage

    # Non-SPD matrix -> LinAlgError with exact 1-based info == 41
    S_bad = S.copy()
    S_bad.set(40, 40, -5.0)
    try:
        oz.cholesky_solve(S_bad, B, ctx=ctx)
        raise AssertionError("Expected LinAlgError for non-SPD matrix!")
    except LinAlgError as exc:
        assert exc.info == 41, f"Expected exact LAPACK info=41, got {exc.info}"

    # In-place LAPACK dgetrf/dgetrs & dpotrf/dpotrs (factor reuse, NaN upper, inversion)
    A_lu = A.copy()
    LU, ipiv = oz.dgetrf(A_lu, overwrite_a=True, ctx=ctx)
    assert LU is A_lu, "dgetrf(overwrite_a=True) must factor F-order BufferMatrix zero-copy"
    B2 = _rand_bm_real(N, 8, order="F", seed=711)
    assert oz.hpl_error(A, oz.dgetrs(LU, ipiv, B, ctx=ctx), B) <= 0.25
    assert oz.hpl_error(A, oz.dgetrs(LU, ipiv, B2, ctx=ctx), B2) <= 0.25
    eye = BufferMatrix.zeros((N, N), order="F")
    for i in range(N):
        eye.set(i, i, 1.0)
    assert oz.hpl_error(A, oz.dgetrs(LU, ipiv, eye, ctx=ctx), eye) <= 0.25
    try:
        oz.dgetrf(A_sing, ctx=ctx)
        raise AssertionError("Expected LinAlgError from dgetrf on singular matrix")
    except LinAlgError as exc:
        assert exc.info == 37, f"Expected dgetrf info=37, got {exc.info}"

    S_ch = S.copy()
    L = oz.dpotrf(S_ch, overwrite_a=True, ctx=ctx)
    assert L is S_ch, "dpotrf(overwrite_a=True) must factor F-order BufferMatrix zero-copy"
    for j in range(N):
        for i in range(j):
            assert _f64_bits(L.get(i, j)) == _f64_bits(S.get(i, j)), "dpotrf modified strict upper!"
    assert oz.hpl_error(S, oz.dpotrs(L, B, ctx=ctx), B, symmetric_lower=True) <= 0.25
    assert oz.hpl_error(S, oz.dpotrs(L, B2, ctx=ctx), B2, symmetric_lower=True) <= 0.25
    assert oz.hpl_error(S, oz.dpotrs(L, eye, ctx=ctx), eye, symmetric_lower=True) <= 0.25
    try:
        oz.dpotrf(S_bad, ctx=ctx)
        raise AssertionError("Expected LinAlgError from dpotrf on non-SPD matrix")
    except LinAlgError as exc:
        assert exc.info == 41, f"Expected dpotrf info=41, got {exc.info}"

    print(f"      PASS: solve/cholesky_solve + in-place dgetrf/dgetrs/dpotrf/dpotrs (R_HPL={hpl:.2e}/{hpl_c:.2e})!")


def test_workspace_and_trim(ctx: OzakiContext) -> None:
    print("[5/8] Testing workspace_bytes reporting & trim_workspace...")
    ws_before = ctx.workspace_bytes
    assert ws_before > 0, f"Expected workspace_bytes > 0 after GEMM/ZGEMM, got {ws_before}"
    oz.trim_workspace(ctx)
    ws_after = ctx.workspace_bytes
    assert ws_after < ws_before, f"Expected workspace_bytes to shrink after trim ({ws_after} vs {ws_before})"
    a = _rand_bm_real(131, 67, order="C", seed=17)
    b = _rand_bm_real(67, 133, order="C", seed=19)
    hints = dict(nthreads=2, numa_mode="single", max_m=131, max_n=133, max_k=67)
    with OzakiContext(**hints) as test, OzakiContext(**hints, max_s=16) as ref:
        assert test.workspace_bytes == ref.workspace_bytes > 0
        for s in (16, 17, 23, 25, 16, 0):
            expected = oz.dgemm(a, b, s=s, ctx=ref).data.tobytes()
            assert oz.dgemm(a, b, s=s, ctx=test).data.tobytes() == expected
        previous = test.workspace_bytes
        for caps in ((95, 0), (95, 65)):
            test.set_tile_cap(*caps)
            assert test.workspace_bytes == 0
            assert oz.dgemm(a, b, s=0, ctx=test).data.tobytes() == expected
            smaller = test.workspace_bytes
            assert 0 < smaller < previous
            test.set_tile_cap(*caps)
            assert test.workspace_bytes == smaller
            previous = smaller
        test.set_tile_cap(0, 0)
        assert test.workspace_bytes == previous
        packed = test.prepack_b(b, s=25)
        test.set_tile_cap(64, 64)
        assert test.workspace_bytes == 0
        try:
            packed.gemm(a)
        except RuntimeError:
            pass
        else:
            raise AssertionError("The cap change kept stale B data live")
        smallest, info = oz.dgemm(a, b, ctx=test, workspace="compact", return_profile=True)
        limit = info["required_bytes"]
        assert limit == test.plan_bytes == info["retained_bytes"]
        expected = oz.dgemm(a, b, ctx=ref).data.tobytes()
        assert smallest.data.tobytes() == expected
        test.set_tile_cap(0, 0)
        for policy in ("performance", "balanced", "compact", "minimum"):
            out, info = oz.dgemm(a, b, ctx=test, workspace=policy,
                                 max_workspace_bytes=limit, return_profile=True)
            assert (info["m_tile"], info["n_tile"]) == (64, 64)
            assert out.data.tobytes() == expected and test.plan_bytes == limit
        # Rule 1 widening: compact + explicit larger max_workspace_bytes overrides preset ceiling upward
        big_out, big_info = oz.dgemm(a, b, ctx=test, workspace="compact",
                                     max_workspace_bytes=16 * (1 << 30), return_profile=True)
        assert big_out.data.tobytes() == expected and big_info["m_tile"] == 131
        try:
            oz.dgemm(a, b, out, ctx=test, beta=1., max_workspace_bytes=limit - 1)
        except MemoryError as exc:
            assert out.data.tobytes() == expected
            assert "min_required=" in str(exc), f"Expected min_required in error: {exc}"
        else:
            raise AssertionError("Budget below the minimum tile was accepted")
        test.trim()
        assert not test.plan_bytes and test.memory_stats["total_retained_bytes"] == 0

        assert oz.dgemm(a, b, ctx=test, workspace="minimum", max_workspace_bytes=0).data.tobytes() == expected
        # Equal dimensions and s do not identify the contents of a packed B.
        old = test.prepack_b(b)
        current = test.prepack_b(_rand_bm_real(67, 133, order="C", seed=20))
        try:
            old.gemm(a)
        except RuntimeError:
            pass
        else:
            raise AssertionError("A stale PrepackedB consumed its replacement")
        test.set_workspace_budget("minimum", 64)
        assert test.workspace_budget == ("minimum", 64)
        for call in (lambda: current.gemm(a), lambda: test.prepack_b(b), lambda: oz.dgemm(a, b, ctx=test)):
            try:
                call()
            except MemoryError as exc:
                assert "limit=64 B" in str(exc) and "unavailable" not in str(exc)
            else:
                raise AssertionError("Over-budget operation was accepted")
        test.set_workspace_budget("performance", 0)

        # 4-ledger accounting + context-level budget + DSYRK/ZGEMM workspace governance
        sy_a = _rand_bm_real(64, 64, order="F", seed=23)
        sy_ref = oz.dsyrk_lower(sy_a, s=16, ctx=ref).data.tobytes()
        sy_out, sy_std = oz.dsyrk_lower(sy_a, s=16, ctx=test, workspace="compact", return_profile=True)
        assert sy_out.data.tobytes() == sy_ref
        st = test.memory_stats
        assert st["plan_bytes"] + st["worker_scratch_bytes"] == test.plan_bytes == st["total_retained_bytes"]
        assert st["worker_scratch_bytes"] > 0 and st["zgemm_bytes"] == 0
        # Stepping 1B below standard triggers compact-scratch downgrade; 1B below compact rejects cleanly
        sy_cmp, sy_min = oz.dsyrk_lower(sy_a, s=16, ctx=test,
                                        max_workspace_bytes=sy_std["required_bytes"] - 1, return_profile=True)
        assert sy_cmp.data.tobytes() == sy_ref and sy_min["required_bytes"] < sy_std["required_bytes"]
        try:
            oz.dsyrk_lower(sy_a, sy_cmp, beta=1., s=16, ctx=test,
                           max_workspace_bytes=sy_min["required_bytes"] - 1)
        except MemoryError as exc:
            assert sy_cmp.data.tobytes() == sy_ref
            assert "min_required=" in str(exc), f"Expected min_required in DSYRK error: {exc}"
        else:
            raise AssertionError("Over-budget DSYRK was accepted")

        # 64x64x64 ZGEMM has smaller_tile(64)==0: std -> compact -> MemoryError
        za = _rand_bm_complex(64, 64, order="C", seed=29)
        zb = _rand_bm_complex(64, 64, order="C", seed=31)
        zc_ref = oz.zgemm(za, zb, ctx=ref).data.tobytes()
        test.set_workspace_budget("minimum")
        assert test.workspace_budget == ("minimum", 0)
        zc_out, z_std = oz.zgemm(za, zb, ctx=test, workspace="minimum", return_info=True)
        assert zc_out.data.tobytes() == zc_ref
        zst = test.memory_stats
        assert zst["zgemm_bytes"] > 0 and zst["total_retained_bytes"] == test.plan_bytes + zst["zgemm_bytes"]
        zc_cmp, z_min = oz.zgemm(za, zb, ctx=test,
                                 max_workspace_bytes=z_std["required_bytes"] - 1, return_info=True)
        assert zc_cmp.data.tobytes() == zc_ref and z_min["required_bytes"] < z_std["required_bytes"]
        try:
            oz.zgemm(za, zb, zc_cmp, beta=1., ctx=test,
                     max_workspace_bytes=z_min["required_bytes"] - 1)
        except MemoryError:
            assert zc_cmp.data.tobytes() == zc_ref
        else:
            raise AssertionError("Over-budget ZGEMM was accepted")
        test.set_workspace_budget("performance", 0)
        assert test.workspace_budget == ("performance", 0)
        oz.trim_workspace(test)
        assert test.memory_stats["total_retained_bytes"] == 0 and oz.factor_cache_bytes() == 0

        # An unbounded ZGEMM replacing compact workers can discard packed B.
        test.set_workspace_budget("minimum", sy_min["required_bytes"])
        packed = test.prepack_b(sy_a, s=2)
        before = packed.gemm(sy_a).data.tobytes()
        test.set_workspace_budget()
        oz.zgemm(za, zb, ctx=test)
        try:
            after = packed.gemm(sy_a)
        except RuntimeError:
            pass  # A discarded prepack must be rejected.
        else:
            assert after.data.tobytes() == before
    print(f"      PASS: workspace_bytes {ws_before} -> {ws_after}, high s growth and M/N caps!")


def test_hpl_independent(ctx: OzakiContext) -> None:
    # Rounded product is exactly one, but the true residual is 2**-54.
    u = 2.0 ** -27
    for sym in (False, True):
        err = oz.hpl_error([[1 + u]], [1 - u], [1.0], symmetric_lower=sym)
        assert math.isclose(err, 0.25, rel_tol=1e-14)
        a0 = 2.0 ** 1023
        err = oz.hpl_error([[a0]], [1.0], [1.5 * a0], symmetric_lower=sym)
        assert math.isclose(err, 0.2 * 2.0 ** 53, rel_tol=1e-14)
        # A, X and B are normal. Each off-diagonal product is 2**-1076.
        # The exact residual equals 16 such terms in every row.
        n = 17
        a = BufferMatrix.zeros((n, n), order="F")
        for i in range(n):
            for j in range(n):
                v = 2.0 ** (-482 if i == j else -536)
                a.set(i, j, math.nan if sym and i < j else v)
        b = [2.0 ** -1022] * n
        err = oz.hpl_error(a, [2.0 ** -540] * n, b, symmetric_lower=sym)
        assert math.isclose(err, 4.0 / n, rel_tol=1e-14)
        solve = oz.cholesky_solve if sym else oz.solve
        x, info = solve(a, b, ctx=ctx, stage1_prec="stage3", return_info=True)
        assert info["final_hpl_err"] <= 0.01
        assert oz.hpl_error(a, x, b, symmetric_lower=sym) <= 0.01
    # An independent reduction catches a false pass when the solver and
    # the public error routine accumulate the same rounded product.
    n = 201
    a = BufferMatrix.zeros((n, n), order="F")
    rng = random.Random(701)
    for j in range(n):
        for i in range(n):
            a.set(i, j, rng.uniform(-1., 1.))
        a.set(j, j, a.get(j, j) + n)
    b = _rand_bm_real(n, 1, order="F", seed=703)
    x = oz.solve(a, b, ctx=ctx, stage1_prec="stage3")
    an = max(math.fsum(abs(a.get(i, j)) for j in range(n)) for i in range(n))
    r = max(abs(math.fsum([b.get(i, 0)] + [-a.get(i, j) * x.get(j, 0) for j in range(n)]))
            for i in range(n))
    assert r <= 0.01 * n * 2.0 ** -53 * (an * max(map(abs, x.data)) + max(map(abs, b.data)))


def test_context_lifetime() -> None:
    # Pause at the ctypes boundary without ever using a dangling pointer.
    from ozaki_amx.linalg import _ctx_call

    ctx = OzakiContext(nthreads=2, numa_mode="single")
    entered, resume, closing = threading.Event(), threading.Event(), threading.Event()
    history = []

    def blocked(handle):
        entered.set()
        resume.wait(5)
        history.append("returned")

    def close():
        closing.set()
        ctx.close()
        history.append("closed")

    worker = threading.Thread(target=_ctx_call, args=(ctx, blocked))
    closer = threading.Thread(target=close)
    worker.start()
    assert entered.wait(5)
    closer.start()
    assert closing.wait(5)
    closer.join(0.05)
    resume.set()
    worker.join(5)
    closer.join(5)
    assert history == ["returned", "closed"], history


def test_live_fork() -> None:
    print("[6/8] Testing live os.fork() child safety (dgemm + zgemm + solve)...")
    N = 64
    A = _rand_bm_real(N, N, order="C", seed=801)
    B = _rand_bm_real(N, N, order="C", seed=802)
    ZA = _rand_bm_complex(N, N, order="C", seed=803)
    ZB = _rand_bm_complex(N, N, order="C", seed=804)

    # Diagonal-dominant system for LU
    LA = _rand_bm_real(N, N, order="F", seed=805)
    for j in range(N):
        LA.set(j, j, float(LA.get(j, j)) + float(N))
    LB = _rand_bm_real(N, 1, order="F", seed=806)

    # Warm up default_context() and MXP solver in parent before fork()
    inherited = oz.default_context()
    C_parent = oz.dgemm(A, B)
    ZC_parent = oz.zgemm(ZA, ZB)
    _ = oz.solve(LA, LB)

    sys.stdout.flush()
    sys.stderr.flush()
    pid = os.fork()
    if pid == 0:
        try:
            # Aliases of the parent's context must agree on one new guard.
            from concurrent.futures import ThreadPoolExecutor
            barrier = threading.Barrier(4, timeout=5)
            def first_use(_):
                barrier.wait()
                return inherited._lock()
            with ThreadPoolExecutor(4) as pool:
                guards = list(pool.map(first_use, range(4)))
            assert all(g is guards[0] for g in guards)
            C_child = oz.dgemm(A, B, ctx=inherited)
            ZC_child = oz.zgemm(ZA, ZB)
            X_child = oz.solve(LA, LB)
            for i in range(N):
                for j in range(N):
                    if _f64_bits(C_child.get(i, j)) != _f64_bits(C_parent.get(i, j)):
                        os._exit(21)
                    z1, z2 = complex(ZC_child.get(i, j)), complex(ZC_parent.get(i, j))
                    if _f64_bits(z1.real) != _f64_bits(z2.real) or _f64_bits(z1.imag) != _f64_bits(z2.imag):
                        os._exit(22)
            if oz.hpl_error(LA, X_child, LB) > 0.01:
                os._exit(23)
            oz.trim_workspace()
            os._exit(0)
        except BaseException:
            os._exit(29)

    _, status = os.waitpid(pid, 0)
    assert os.WIFEXITED(status) and os.WEXITSTATUS(status) == 0, f"Child failed: status={status}"
    print("      PASS: forked child ran dgemm (0 bit diffs) + zgemm (0 bit diffs) + solve cleanly!")


def test_numpy_and_patch_scipy(ctx: OzakiContext) -> None:
    if np is None:
        print("[7/8] Skipping NumPy/patch_scipy checks (numpy not installed in this Python env).")
        print("[8/8] Bare Python 3.9 stdlib verification complete!")
        return

    print("[7/8] Testing zero-copy NumPy C/F-order dgemm/zgemm/dsyrk/solve...")
    rng = np.random.default_rng(901)
    M, N, K = 64, 52, 60
    A_c = rng.standard_normal((M, K))
    B_f = np.asfortranarray(rng.standard_normal((K, N)))
    C_f = np.asfortranarray(rng.standard_normal((M, N)))
    C_ref = -0.5 * (A_c @ B_f) + 1.25 * C_f
    oz.dgemm(A_c, B_f, C=C_f, alpha=-0.5, beta=1.25, ctx=ctx)
    assert np.linalg.norm(C_f - C_ref) / np.linalg.norm(C_ref) < 1e-14

    ZA = rng.standard_normal((M, K)) + 1j * rng.standard_normal((M, K))
    ZB = rng.standard_normal((K, N)) + 1j * rng.standard_normal((K, N))
    ZC = oz.zgemm(ZA, ZB, algo="auto", ctx=ctx)
    assert np.linalg.norm(ZC - (ZA @ ZB)) / np.linalg.norm(ZA @ ZB) < 1e-14

    # Non-float64 F-order dsyrk_lower: writes back lower triangle unbounded, rejects bounded
    A_sy = np.asfortranarray(rng.standard_normal((N, K)))
    C_f32 = np.asfortranarray(np.zeros((N, N), dtype=np.float32))
    upper = np.triu_indices(N, 1)
    C_f32[upper] = np.nan
    oz.dsyrk_lower(A_sy, C=C_f32, ctx=ctx)
    assert np.isnan(C_f32[upper]).all()
    readonly = C_f32.view()
    readonly.flags.writeable = False
    try:
        oz.dsyrk_lower(A_sy, C=readonly, ctx=ctx)
    except ValueError:
        pass
    else:
        raise AssertionError("Read-only DSYRK output was accepted")
    ref_sy = A_sy @ A_sy.T
    tril = np.tril_indices(N)
    assert np.linalg.norm(C_f32[tril] - ref_sy[tril]) / np.linalg.norm(ref_sy[tril]) < 1e-5
    try:
        oz.dsyrk_lower(A_sy, C=C_f32, ctx=ctx, workspace="compact")
    except ValueError:
        pass
    else:
        raise AssertionError("Bounded dsyrk_lower accepted non-float64 F-order C")

    S = rng.standard_normal((N, N))
    S = np.asfortranarray(S @ S.T + N * np.eye(N))
    b = rng.standard_normal(N)
    x = oz.cholesky_solve(S, b, ctx=ctx)
    assert x.shape == (N,)
    assert oz.hpl_error(S, x, b, symmetric_lower=True) <= 0.01
    for order, nrhs in (("C", 2), ("F", 9)):
        rhs = np.array(rng.standard_normal((N, nrhs)), order=order)
        rhs_original = rhs.copy()
        sol = oz.cholesky_solve(S, rhs, overwrite_b=True, ctx=ctx)
        assert (sol is rhs) == (order == "F")
        assert oz.hpl_error(S, np.array(sol, order=order), rhs_original, symmetric_lower=True) <= 0.01
        try:
            oz.hpl_error(S, sol, rhs_original[:-1], symmetric_lower=True)
        except ValueError:
            pass
        else:
            raise AssertionError("Expected HPL to reject NumPy RHS with too few rows")

    # Solver -3 -> MemoryError + B/upper-triangle preservation + recovery (N=2048 hits AMX DSYRK)
    N_s = 2048
    A_sp = np.asfortranarray(np.eye(N_s, dtype=np.float64) * 4.0)
    triu_i = np.triu_indices(N_s, k=1)
    A_sp[triu_i] = np.nan  # strict upper sentinel must remain untouched
    b_sp = np.ones(N_s, dtype=np.float64)
    b_orig = b_sp.copy()
    with OzakiContext() as sctx:
        sctx.set_workspace_budget("compact", 1)
        lu = np.eye(N_s, dtype=np.float64, order="F")
        piv = np.arange(1, N_s + 1, dtype=np.intc)
        for call, args in (
            (oz.cholesky_solve, (A_sp, b_sp)), (oz.solve, (lu, b_sp)),
            (oz.dpotrs, (A_sp, b_sp)), (oz.dgetrs, (lu, piv, b_sp)),
            (oz.dpotrf, (A_sp,)), (oz.dgetrf, (lu,)),
        ):
            kw = {"overwrite_a": True} if len(args) == 1 else {"overwrite_b": True}
            if call in (oz.cholesky_solve, oz.solve):
                kw["stage1_prec"] = "stage3"
            try:
                call(*args, ctx=sctx, **kw)
            except MemoryError as exc:
                assert "limit=1 B" in str(exc) and "unavailable" not in str(exc), str(exc)
                assert np.array_equal(b_sp, b_orig) and np.isnan(A_sp[triu_i]).all()
            else:
                raise AssertionError(f"{call.__name__} ignored the workspace limit")
        sctx.set_workspace_budget("performance", 0)
        x_sp = oz.cholesky_solve(A_sp, b_sp, stage1_prec="stage3", ctx=sctx)
        assert np.max(np.abs(x_sp - 0.25)) < 1e-12
    # A late -3 after a successful triangular sub-solve must not leak
    # even the first partially solved column into a caller's padded RHS.
    with OzakiContext(nthreads=8, numa_mode="single") as sctx:
        n = 4096
        L = np.eye(n, dtype=np.float64, order="F")
        np.fill_diagonal(L, 2.)
        rhs = np.ones((n + 1, 512), order="F")
        sctx.set_workspace_budget("compact", 20 << 20)
        try:
            oz.dpotrs(L, rhs[:n], overwrite_b=True, ctx=sctx)
        except MemoryError as exc:
            assert np.all(rhs == 1.) and "unavailable" not in str(exc)
        else:
            raise AssertionError("AMX update unexpectedly fit below its minimum")
        sctx.set_workspace_budget("minimum", 64 << 20)
        oz.dpotrs(L, rhs[:n], overwrite_b=True, ctx=sctx)
        assert np.all(rhs[:n] == .25) and np.all(rhs[n] == 1.)
        assert sctx.memory_stats["total_retained_bytes"] <= 64 << 20
    print("      PASS: NumPy zero-copy C/F dgemm/zgemm/cholesky_solve + solver budget!")

    print("[8/8] Testing opt-in patch_scipy() context manager...")
    G = np.asfortranarray(rng.standard_normal((64, 64)) + 64.0 * np.eye(64))
    bg = rng.standard_normal(64)
    with oz.patch_scipy(ctx=ctx, min_n=32):
        xp = np.linalg.solve(G, bg)
    assert oz.hpl_error(G, xp, bg) <= 0.01
    print("      PASS: patch_scipy() intercepted & restored cleanly!")


def main() -> int:
    print(f"ozaki_amx {oz.__version__} Python test suite (Python {sys.version.split()[0]}, numpy={'yes' if np else 'no'})")
    with OzakiContext() as ctx:
        print(f"  Context: sockets={ctx.sockets}, threads={ctx.threads} ({ctx.threads_sock0}+{ctx.threads_sock1})\n")
        test_dgemm_and_prepack(ctx)
        test_zgemm(ctx)
        test_dsyrk_lower(ctx)
        test_solve_and_cholesky(ctx)
        test_workspace_and_trim(ctx)
        test_hpl_independent(ctx)
        test_context_lifetime()
        test_live_fork()
        test_numpy_and_patch_scipy(ctx)
    oz.trim_workspace()
    print("\nALL OZAKI_AMX PYTHON TESTS PASSED!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
