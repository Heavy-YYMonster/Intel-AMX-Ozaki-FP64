"""Solver selection and Python-side validation without AMX or NumPy."""

import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, main, mock

_REPO_PYTHON = str(Path(__file__).resolve().parents[2])
if _REPO_PYTHON not in sys.path:
    sys.path.insert(0, _REPO_PYTHON)

import ozaki_amx as oz
from ozaki_amx import _native


class TestMxpBackend(TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)
        self.native = self.directory / "libozaki_mxp_native.so"
        self.hybrid = self.directory / "libozaki_mxp.so"
        core = mock.Mock()
        core._name = str(self.directory / "libozaki_core.so")
        self.enter_patch(mock.patch.object(_native, "_MXP_LIB", None))
        self.enter_patch(mock.patch.object(_native, "load_core", return_value=core))
        self.enter_patch(mock.patch.object(_native, "_bind_mxp_symbols"))
        self.open = self.enter_patch(mock.patch.object(_native.ctypes, "CDLL", side_effect=self.open_library))
        self.enter_patch(mock.patch.dict(os.environ, {"OZAKI_MXP_BACKEND": "auto"}))

    def enter_patch(self, patcher):
        result = patcher.start()
        self.addCleanup(patcher.stop)
        return result

    def open_library(self, path):
        if Path(path).read_text() == "broken":
            raise OSError("corrupt solver fixture")
        library = mock.Mock()
        library._name = path
        return library

    def test_native_only_and_cache(self):
        self.native.touch()
        library = _native.load_mxp()
        self.assertTrue(_native.is_native_mxp())
        os.environ["OZAKI_MXP_BACKEND"] = "hybrid"
        self.assertIs(_native.load_mxp(), library)
        self.open.assert_called_once_with(str(self.native))
        oz.trim_workspace()
        library.ozaki_mxp_trim_workspace.assert_called_once()

    def test_both_prefer_hybrid(self):
        self.hybrid.touch()
        self.native.touch()
        _native.load_mxp()
        self.assertFalse(_native.is_native_mxp())
        self.open.assert_called_once_with(str(self.hybrid))

    def test_both_can_select_native(self):
        self.hybrid.touch()
        self.native.touch()
        os.environ["OZAKI_MXP_BACKEND"] = "native"
        _native.load_mxp()
        self.open.assert_called_once_with(str(self.native))

    def test_hybrid_only(self):
        self.hybrid.touch()
        _native.load_mxp()
        self.open.assert_called_once_with(str(self.hybrid))

    def test_corrupt_hybrid_is_reported(self):
        self.hybrid.write_text("broken")
        self.native.touch()
        with self.assertRaisesRegex(OSError, "corrupt solver fixture"):
            _native.load_mxp(required=False)
        self.open.assert_called_once_with(str(self.hybrid))

    def test_solver_must_share_core_directory(self):
        other_directory = self.directory / "other"
        other_directory.mkdir()
        (other_directory / self.native.name).touch()
        os.environ["OZAKI_LIB_DIR"] = str(other_directory)
        self.assertIsNone(_native.load_mxp(required=False))
        with self.assertRaisesRegex(OSError, "make phase35"):
            _native.load_mxp()
        self.open.assert_not_called()

    def test_native_rejects_earlier_stages_and_disabled_intermediate(self):
        self.native.touch()
        library = _native.load_mxp()
        A = oz.BufferMatrix.zeros((2, 2))
        b = oz.BufferMatrix.zeros((2, 1))
        for precision in ("bf16", "fp32", "stage2"):
            with self.subTest(precision=precision), self.assertRaisesRegex(ValueError, "make phase35"):
                oz.solve(A, b, stage1_prec=precision)
        library.ozaki_dgesv_mxp.assert_not_called()
        with mock.patch.dict(os.environ, {"OZAKI_MXP_NATIVE_INTERMEDIATE": "  -00"}):
            with self.assertRaisesRegex(ValueError, "OZAKI_MXP_NATIVE_INTERMEDIATE"):
                oz.cholesky_solve(A, b)
        library.ozaki_dposv_mxp.assert_not_called()
        with mock.patch.dict(os.environ, {"OZAKI_MXP_NATIVE_INTERMEDIATE": "01"}):
            library.ozaki_dposv_mxp.return_value = -1
            with self.assertRaisesRegex(RuntimeError, "failed with code -1"):
                oz.cholesky_solve(A, b)

    def test_hpl_rejects_incompatible_rhs_before_call(self):
        self.native.touch()
        library = _native.load_mxp()
        A = oz.BufferMatrix.zeros((2, 2))
        rhs = oz.BufferMatrix.zeros((2, 1))
        with self.assertRaisesRegex(ValueError, "X must have 2 rows"):
            oz.hpl_error(A, [0.0, 1.0, 2.0], rhs)
        with self.assertRaisesRegex(ValueError, "B must have 2 rows"):
            oz.hpl_error(A, rhs, oz.BufferMatrix.zeros((1, 1)))
        with self.assertRaisesRegex(ValueError, "nrhs mismatch"):
            oz.hpl_error(A, rhs, oz.BufferMatrix.zeros((2, 9)))
        library.ozaki_mxp_hpl_error_general.assert_not_called()

    def test_zero_dim_solve_clamps_lda_and_aliasing_rejected(self):
        self.native.touch()
        library = _native.load_mxp()
        library.ozaki_dgesv_mxp.return_value = 0
        library.ozaki_dposv_mxp.return_value = 0

        a0 = oz.BufferMatrix.zeros((0, 0), order="F")
        b0 = oz.BufferMatrix.zeros((0, 1), order="F")
        oz.solve(a0, b0)
        self.assertEqual(library.ozaki_dgesv_mxp.call_args[0][4], 1)
        oz.cholesky_solve(a0, b0)
        self.assertEqual(library.ozaki_dposv_mxp.call_args[0][4], 1)

        # Output/input aliasing on BufferMatrix (including shared array backing).
        import array
        backing = array.array("d", [1.0, 2.0, 3.0, 4.0])
        m1 = oz.BufferMatrix(backing, (2, 2), order="C")
        m2 = oz.BufferMatrix(backing, (2, 2), order="C")
        f1 = oz.BufferMatrix(backing, (2, 2), order="F")
        f2 = oz.BufferMatrix(backing, (2, 2), order="F")
        other = oz.BufferMatrix.zeros((2, 2), order="C")
        zbuf = array.array("d", [1.0] * 8)
        zm1 = oz.BufferMatrix(zbuf, (2, 2), order="C", is_complex=True)
        zm2 = oz.BufferMatrix(zbuf, (2, 2), order="C", is_complex=True)
        zother = oz.BufferMatrix.zeros((2, 2), order="C", is_complex=True)

        from contextlib import nullcontext
        fake_ctx = mock.MagicMock()
        fake_ctx.handle = 1
        fake_ctx.workspace_budget = ("performance", 0)
        fake_ctx._packed_token = None
        fake_ctx._lock = lambda: nullcontext()
        with self.assertRaisesRegex(ValueError, "alias"):
            oz.dgemm(m1, other, C=m2, ctx=fake_ctx)
        with self.assertRaisesRegex(ValueError, "alias"):
            oz.dgemm(other, m1, C=m2, ctx=fake_ctx)
        with self.assertRaisesRegex(ValueError, "alias"):
            oz.zgemm(zm1, zother, C=zm2, ctx=fake_ctx)
        with self.assertRaisesRegex(ValueError, "alias"):
            oz.dsyrk_lower(f1, C=f2, ctx=fake_ctx)
        with self.assertRaisesRegex(ValueError, "alias"):
            oz.dpotrs(f1, f2, overwrite_b=True)
        with self.assertRaisesRegex(ValueError, "alias"):
            oz.dgetrs(f1, [1, 2], f2, overwrite_b=True)

        # PrepackedB.gemm rejects list/tuple C with TypeError and aliased C with ValueError.
        pb = object.__new__(oz.PrepackedB)
        pb._ctx = fake_ctx
        pb._lib = _native.load_core()
        pb._token = object()
        fake_ctx._packed_token = pb._token
        pb.K = 2
        pb.N = 2
        pb.s = 16
        with self.assertRaises(TypeError):
            pb.gemm(m1, C=[[0.0, 0.0], [0.0, 0.0]])
        with self.assertRaisesRegex(ValueError, "alias"):
            pb.gemm(m1, C=m2)

    def test_patch_scipy_contracts_with_fake_numpy_scipy(self):
        from ozaki_amx import linalg as _la
        import types

        class FakeFlags:
            def __init__(self, writeable=True):
                self.writeable = writeable

        class FakeArray:
            def __init__(self, data, dtype="f8", writeable=True):
                self._data = data
                self.dtype = dtype
                self.flags = FakeFlags(writeable=writeable)
                if isinstance(data[0], list):
                    self.ndim = 2
                    self.shape = (len(data), len(data[0]))
                else:
                    self.ndim = 1
                    self.shape = (len(data),)
                self.size = self.shape[0] * (self.shape[1] if self.ndim == 2 else 1)

            def __getitem__(self, key):
                r, c = key
                return FakeArray([row[c] for row in self._data[r]], dtype=self.dtype)

            def all(self):
                if self.ndim == 2:
                    return all(all(row) for row in self._data)
                return all(self._data)

        class FakeNP:
            ndarray = FakeArray
            float64 = "f8"

            @staticmethod
            def isfinite(arr):
                import math
                if arr.ndim == 2:
                    return FakeArray([[math.isfinite(x) for x in row] for row in arr._data], dtype="bool")
                return FakeArray([math.isfinite(x) for x in arr._data], dtype="bool")

            class linalg:
                calls = []
                @staticmethod
                def solve(a, b):
                    FakeNP.linalg.calls.append((a, b))
                    return "orig_np"

        orig_sp_calls = []
        fake_sla = types.ModuleType("scipy.linalg")
        def fake_sp_solve(a, b, *args, **kwargs):
            orig_sp_calls.append((args, kwargs))
            return "orig_sp"
        fake_sla.solve = fake_sp_solve
        fake_scipy = types.ModuleType("scipy")
        fake_scipy.linalg = fake_sla

        with mock.patch.object(_la, "_np", FakeNP), \
             mock.patch.dict(sys.modules, {"scipy": fake_scipy, "scipy.linalg": fake_sla}), \
             mock.patch.object(_la, "solve", return_value="oz_lu") as m_lu, \
             mock.patch.object(_la, "cholesky_solve", return_value="oz_chol") as m_chol:
            with _la.patch_scipy(min_n=2):
                a_ok = FakeArray([[2.0, 0.0], [0.0, 2.0]])
                a_nan = FakeArray([[2.0, float("nan")], [0.0, 2.0]])
                b_ok = FakeArray([1.0, 2.0])
                b_ro = FakeArray([1.0, 2.0], writeable=False)
                b_bad = FakeArray([1.0, float("inf")])

                # Non-finite delegates to orig_np / orig_sp
                self.assertEqual(FakeNP.linalg.solve(a_nan, b_ok), "orig_np")
                self.assertEqual(FakeNP.linalg.solve(a_ok, b_bad), "orig_np")
                self.assertEqual(FakeNP.linalg.solve(a_ok, b_ok), "oz_lu")

                # Unknown kwarg delegates to orig_sp
                self.assertEqual(fake_sla.solve(a_ok, b_ok, bogus=1), "orig_sp")
                # check_finite=True rejects upper-triangle NaN via orig_sp
                self.assertEqual(fake_sla.solve(a_nan, b_ok, assume_a="pos", lower=True), "orig_sp")
                # check_finite=False with lower=True allows NaN in strict upper triangle!
                self.assertEqual(
                    fake_sla.solve(a_nan, b_ok, assume_a="pos", lower=True, check_finite=False),
                    "oz_chol",
                )
                # overwrite_b=True on read-only b passes overwrite_b=False to oz.solve
                self.assertEqual(fake_sla.solve(a_ok, b_ro, overwrite_b=True), "oz_lu")
                self.assertFalse(m_lu.call_args[1]["overwrite_b"])
                m_chol.assert_called_once()

                # ndarray subclasses (e.g. MaskedArray / np.matrix) delegate safely
                class FakeMasked(FakeArray):
                    pass

                a_sub = FakeMasked([[2.0, 0.0], [0.0, 2.0]])
                self.assertEqual(FakeNP.linalg.solve(a_sub, b_ok), "orig_np")
                self.assertEqual(fake_sla.solve(a_sub, b_ok), "orig_sp")

    def test_numpy2_byte_bounds_and_mixed_dgetrs_aliasing(self):
        """Ensure _objects_overlap works without removed np.byte_bounds (NumPy 2.x)."""
        from ozaki_amx import linalg as _la
        import array

        self.native.touch()
        library = _native.load_mxp()
        library.ozaki_dgetrs.return_value = 0

        class FakeCtypes:
            def __init__(self, addr):
                self.data = addr

        class FakeFlags:
            def __init__(self, f_contiguous=True, writeable=True):
                self.f_contiguous = f_contiguous
                self.writeable = writeable

        class FakeNP2Array:
            def __init__(self, buf, shape, strides, offset=0, dtype="f8", itemsize=8,
                         f_contiguous=True, writeable=True):
                self._buf = buf
                self.shape = shape
                self.strides = strides
                self.ndim = len(shape)
                size = 1
                for d in shape:
                    size *= d
                self.size = size
                self.dtype = dtype
                self.itemsize = itemsize
                self.flags = FakeFlags(f_contiguous=f_contiguous, writeable=writeable)
                base, _ = buf.buffer_info()
                self.ctypes = FakeCtypes(base + offset)

        class FakeNP2:
            # Deliberately omit byte_bounds to mirror NumPy 2.0+.
            ndarray = FakeNP2Array
            float64 = "f8"
            intc = "i4"

            @staticmethod
            def shares_memory(a, b):
                ba = _la._buffer_byte_bounds(a)
                bb = _la._buffer_byte_bounds(b)
                return bool(ba and bb and ba[0] < bb[1] and bb[0] < ba[1])

        buf_a = array.array("d", [1.0, 2.0, 3.0, 4.0])
        buf_b = array.array("d", [5.0, 6.0, 7.0, 8.0])
        lu_np = FakeNP2Array(buf_a, (2, 2), (8, 16))
        b_np = FakeNP2Array(buf_b, (2, 2), (8, 16))
        bm_a = oz.BufferMatrix(buf_a, (2, 2), order="F")
        # Negative-stride reversed view starting at last element of buf_a.
        rev_a = FakeNP2Array(buf_a, (2, 2), (-8, -16), offset=24, f_contiguous=False)

        with mock.patch.object(_la, "_np", FakeNP2):
            self.assertFalse(hasattr(_la._np, "byte_bounds"))
            self.assertTrue(_la._objects_overlap(lu_np, bm_a))
            self.assertTrue(_la._objects_overlap(rev_a, bm_a))
            self.assertFalse(_la._objects_overlap(b_np, bm_a))

            # dgetrs with ndarray LU/B and Python list ipiv mixes ndarray + array('i').
            res = oz.dgetrs(lu_np, [1, 2], b_np, overwrite_b=True)
            self.assertIs(res, b_np)
            library.ozaki_dgetrs.assert_called_once()

            # Aliased ndarray B sharing backing buffer with ipiv array('i') raises ValueError.
            ip_alias = array.array("i", [1, 2])
            b_alias = FakeNP2Array(ip_alias, (2, 1), (8, 8))
            with self.assertRaisesRegex(ValueError, "alias"):
                oz.dgetrs(lu_np, ip_alias, b_alias, overwrite_b=True)

    @staticmethod
    def _make_mock_numpy():
        from ozaki_amx import linalg as _la
        import array

        class FakeCtypes:
            def __init__(self, addr):
                self.data = addr

        class FakeFlags:
            def __init__(self, c_contiguous=True, f_contiguous=True, writeable=True):
                self.c_contiguous = c_contiguous
                self.f_contiguous = f_contiguous
                self.writeable = writeable

        class MockNDArray:
            def __init__(self, buf, shape, strides=None, offset=0, dtype="f8", itemsize=None,
                         c_contiguous=None, f_contiguous=None, writeable=True):
                self._buf = buf
                self.shape = tuple(int(d) for d in shape)
                self.ndim = len(self.shape)
                size = 1
                for d in self.shape:
                    size *= d
                self.size = size
                self.dtype = dtype
                if itemsize is None:
                    itemsize = 16 if dtype == "c16" else (4 if dtype in ("i4", "f4") else 8)
                self.itemsize = itemsize
                if strides is None:
                    if self.ndim == 1:
                        strides = (itemsize,)
                    elif f_contiguous and not c_contiguous:
                        strides = (itemsize, self.shape[0] * itemsize)
                    else:
                        strides = (self.shape[1] * itemsize, itemsize)
                self.strides = tuple(int(s) for s in strides)
                if self.size == 0:
                    c_ok = True if c_contiguous is None else bool(c_contiguous)
                    f_ok = True if f_contiguous is None else bool(f_contiguous)
                else:
                    if c_contiguous is None:
                        if self.ndim == 1:
                            c_ok = self.strides[0] == itemsize
                        else:
                            c_ok = (self.strides[1] == itemsize and
                                    self.strides[0] == self.shape[1] * itemsize)
                    else:
                        c_ok = bool(c_contiguous)
                    if f_contiguous is None:
                        if self.ndim == 1:
                            f_ok = self.strides[0] == itemsize
                        else:
                            f_ok = (self.strides[0] == itemsize and
                                    self.strides[1] == self.shape[0] * itemsize)
                    else:
                        f_ok = bool(f_contiguous)
                self.flags = FakeFlags(c_contiguous=c_ok, f_contiguous=f_ok, writeable=writeable)
                base, _ = buf.buffer_info()
                self.ctypes = FakeCtypes(base + int(offset))

            def __getitem__(self, key):
                import ctypes
                r_sl, col = key
                rows = range(*r_sl.indices(self.shape[0]))
                return [
                    ctypes.c_double.from_address(
                        self.ctypes.data + i * self.strides[0] + int(col) * self.strides[1]
                    ).value
                    for i in rows
                ]

            def __setitem__(self, key, vals):
                import ctypes
                r_sl, col = key
                rows = range(*r_sl.indices(self.shape[0]))
                for i, val in zip(rows, vals):
                    ctypes.c_double.from_address(
                        self.ctypes.data + i * self.strides[0] + int(col) * self.strides[1]
                    ).value = float(val)

        class MockNP:
            ndarray = MockNDArray
            float64 = "f8"
            float32 = "f4"
            complex128 = "c16"
            intc = "i4"

            @staticmethod
            def shares_memory(a, b):
                ba = _la._buffer_byte_bounds(a)
                bb = _la._buffer_byte_bounds(b)
                return bool(ba and bb and ba[0] < bb[1] and bb[0] < ba[1])

            @staticmethod
            def zeros(shape, dtype="f8", order="C"):
                if isinstance(shape, int):
                    shape = (shape,)
                size = 1
                for d in shape:
                    size *= int(d)
                item = 16 if dtype == "c16" else (4 if dtype in ("i4", "f4") else 8)
                tc = "i" if dtype == "i4" else ("f" if dtype == "f4" else "d")
                mult = 2 if dtype == "c16" else 1
                buf = array.array(tc, [0] * max(1, size * mult))
                if len(shape) == 1:
                    return MockNDArray(buf, shape, (item,), dtype=dtype, itemsize=item)
                st = (shape[1] * item, item) if order == "C" else (item, shape[0] * item)
                return MockNDArray(buf, shape, st, dtype=dtype, itemsize=item,
                                   c_contiguous=(order == "C" or size == 0),
                                   f_contiguous=(order == "F" or size == 0))

            @staticmethod
            def empty(shape, dtype="f8", order="C"):
                return MockNP.zeros(shape, dtype=dtype, order=order)

            @staticmethod
            def array(obj, dtype="f8", order="C", copy=True):
                if isinstance(obj, MockNDArray) and not copy and obj.dtype == dtype:
                    return obj
                shape = obj.shape if isinstance(obj, MockNDArray) else (len(obj),)
                out = MockNP.zeros(shape, dtype=dtype, order=order)
                if isinstance(obj, MockNDArray) and obj.size > 0 and obj.dtype == dtype == "f8":
                    import ctypes
                    if obj.ndim == 1:
                        src = (ctypes.c_double * obj.shape[0]).from_address(obj.ctypes.data)
                        for i in range(obj.shape[0]):
                            out._buf[i] = src[i]
                    elif obj.ndim == 2:
                        r, c = obj.shape
                        for i in range(r):
                            for j in range(c):
                                addr = obj.ctypes.data + i * obj.strides[0] + j * obj.strides[1]
                                val = ctypes.c_double.from_address(addr).value
                                idx = (i * c + j) if order == "C" else (j * r + i)
                                out._buf[idx] = val
                return out

            @staticmethod
            def asarray(obj, dtype="f8"):
                if isinstance(obj, MockNDArray) and obj.dtype == dtype:
                    return obj
                if hasattr(obj, "__array__"):
                    arr = obj.__array__(dtype=dtype)
                    if isinstance(arr, MockNDArray):
                        return arr
                if isinstance(obj, memoryview):
                    layout = _la._buffer_layout(obj)
                    if layout is not None:
                        base, shape, strides, item = layout
                        fmt = (obj.format or "").lstrip("@=<>!")
                        dt = "f4" if fmt == "f" else ("i4" if fmt == "i" else ("c16" if item == 16 else "f8"))
                        raw_holder = array.array("B", [0])
                        nd = MockNDArray(raw_holder, shape, strides, dtype=dt, itemsize=item,
                                         writeable=not obj.readonly)
                        nd.ctypes.data = base
                        nd._mv_keepalive = obj
                        return nd
                if isinstance(obj, (list, tuple)):
                    if not obj or not isinstance(obj[0], (list, tuple)):
                        buf = array.array("i" if dtype == "i4" else "d", obj or [0])
                        item = 4 if dtype == "i4" else 8
                        return MockNDArray(buf, (len(obj),), (item,), dtype=dtype, itemsize=item)
                return MockNP.array(obj, dtype=dtype, copy=True)

            @staticmethod
            def ascontiguousarray(obj, dtype="i4"):
                if isinstance(obj, MockNDArray) and obj.dtype == dtype and obj.flags.c_contiguous:
                    return obj
                return MockNP.asarray(obj, dtype=dtype)

        return MockNP, MockNDArray

    def test_gpt3_solve_view_aliasing_preserves_a(self):
        """GPT #3: solve/cholesky_solve with B viewing A and overwrite_b=True never mutates A."""
        from ozaki_amx import linalg as _la
        import array
        import ctypes

        self.native.touch()
        library = _native.load_mxp()

        def fake_solver(_ctx, n, nrhs, a_ptr, _lda, b_ptr, ldb, _opts, _info):
            if n > 0 and nrhs > 0:
                self.assertNotEqual(a_ptr, b_ptr)
                a00 = ctypes.c_double.from_address(a_ptr).value
                for c in range(nrhs):
                    col = (ctypes.c_double * n).from_address(b_ptr + c * ldb * 8)
                    for i in range(n):
                        col[i] = col[i] / a00
            return 0

        library.ozaki_dgesv_mxp.side_effect = fake_solver
        library.ozaki_dposv_mxp.side_effect = fake_solver
        library.ozaki_dgetrs.return_value = 0
        library.ozaki_dpotrs.return_value = 0

        # 1. BufferMatrix: A and B share backing array('d')
        buf_bm = array.array("d", [2.0, 0.0, 0.0, 2.0])
        a_bm = oz.BufferMatrix(buf_bm, (2, 2), order="F")
        b_bm = oz.BufferMatrix(buf_bm, (2, 1), order="F")
        for fn in (oz.solve, oz.cholesky_solve):
            x = fn(a_bm, b_bm, overwrite_b=True)
            self.assertIsNot(x, b_bm)
            self.assertEqual([x.get(0, 0), x.get(1, 0)], [1.0, 0.0])
            self.assertEqual(list(buf_bm), [2.0, 0.0, 0.0, 2.0])

        # 2. Mock NumPy: F-order A=2I with B=A[:, 0] AND C-order A=2I with B=A[0, :]
        MockNP, MockNDArray = self._make_mock_numpy()
        with mock.patch.object(_la, "_np", MockNP):
            buf_f = array.array("d", [2.0, 0.0, 0.0, 2.0])
            a_f = MockNDArray(buf_f, (2, 2), (8, 16))
            b_col0 = MockNDArray(buf_f, (2,), (8,), offset=0)
            for fn in (oz.solve, oz.cholesky_solve):
                x = fn(a_f, b_col0, overwrite_b=True)
                self.assertIsNot(x, b_col0)
                self.assertEqual(list(x._buf[:2]), [1.0, 0.0])
                self.assertEqual(list(buf_f), [2.0, 0.0, 0.0, 2.0])

            # C-order A where a_own is an F-order copy, while B = A[0, :] views A directly
            buf_c = array.array("d", [2.0, 0.0, 0.0, 2.0])
            a_c = MockNDArray(buf_c, (2, 2), (16, 8))
            b_row0 = MockNDArray(buf_c, (2,), (8,), offset=0)
            for fn in (oz.solve, oz.cholesky_solve):
                x = fn(a_c, b_row0, overwrite_b=True)
                self.assertIsNot(x, b_row0)
                self.assertEqual(list(x._buf[:2]), [1.0, 0.0])
                self.assertEqual(list(buf_c), [2.0, 0.0, 0.0, 2.0])

            # Disjoint B with overwrite_b=True still overwrites B in-place
            buf_sep = array.array("d", [4.0, 6.0])
            b_sep = MockNDArray(buf_sep, (2,), (8,))
            x_sep = oz.solve(a_f, b_sep, overwrite_b=True)
            self.assertIs(x_sep, b_sep)
            self.assertEqual(list(buf_sep), [2.0, 3.0])

            # dgetrs / dpotrs reject aliased B when overwrite_b=True (even if F is C-order), allow overwrite_b=False
            with self.assertRaisesRegex(ValueError, "alias|share memory"):
                oz.dpotrs(a_c, b_row0, overwrite_b=True)
            with self.assertRaisesRegex(ValueError, "alias|share memory"):
                oz.dgetrs(a_c, [1, 2], b_row0, overwrite_b=True)
            x_copy = oz.dpotrs(a_f, b_col0, overwrite_b=False)
            self.assertIsNot(x_copy, b_col0)

        # 3. Real NumPy if installed
        try:
            import numpy as np  # type: ignore
        except ImportError:
            np = None
        if np is not None:
            a_np = np.asfortranarray(2.0 * np.eye(3, dtype=np.float64))
            b_view = a_np[:, 0]
            for fn in (oz.solve, oz.cholesky_solve):
                sol = fn(a_np, b_view, overwrite_b=True)
                self.assertFalse(np.shares_memory(sol, a_np))
                self.assertEqual(list(sol), [1.0, 0.0, 0.0])
                self.assertTrue(np.array_equal(a_np, 2.0 * np.eye(3)))

    def test_gpt8_buffer_matrix_disjoint_subrange_bounds(self):
        """GPT #8: BufferMatrix byte bounds cover only its logical matrix span, not full array('d')."""
        from ozaki_amx import linalg as _la
        import array

        self.native.touch()
        core = _native.load_core()
        core.ozaki_numa_dgemm_ex.return_value = 0
        core.ozaki_blas_zgemm.return_value = 0
        core.ozaki_numa_dsyrk_lower.return_value = 0
        mxp = _native.load_mxp()
        mxp.ozaki_dgesv_mxp.return_value = 0

        from contextlib import nullcontext
        fake_ctx = mock.MagicMock()
        fake_ctx.handle = 1
        fake_ctx.workspace_budget = ("performance", 0)
        fake_ctx._packed_token = None
        fake_ctx._lock = lambda: nullcontext()

        MockNP, MockNDArray = self._make_mock_numpy()

        # 8-double shared buffer: [0..3] in BufferMatrix, [4..7] in ndarray output
        shared = array.array("d", [1.0, 2.0, 3.0, 4.0, 0.0, 0.0, 0.0, 0.0])
        base_addr, _ = shared.buffer_info()
        bm_c = oz.BufferMatrix(shared, (2, 2), order="C")
        bm_f = oz.BufferMatrix(shared, (2, 2), order="F")
        self.assertEqual(_la._buffer_byte_bounds(bm_c), (base_addr, base_addr + 32))
        self.assertEqual(_la._buffer_byte_bounds(bm_f), (base_addr, base_addr + 32))

        # Padded ld=3 2x2 BufferMatrix spans indices 0..4 -> 40 bytes [base, base + 40)
        bm_ld3 = oz.BufferMatrix(shared, (2, 2), order="C", ld=3)
        self.assertEqual(_la._buffer_byte_bounds(bm_ld3), (base_addr, base_addr + 40))

        # Complex 16-double shared buffer: [0..7] (4 complex128 = 64B) in BufferMatrix, [8..15] in ndarray
        zshared = array.array("d", [1.0] * 16)
        zbase, _ = zshared.buffer_info()
        zbm = oz.BufferMatrix(zshared, (2, 2), order="C", is_complex=True)
        self.assertEqual(_la._buffer_byte_bounds(zbm), (zbase, zbase + 64))

        with mock.patch.object(_la, "_np", MockNP):
            c_disjoint = MockNDArray(shared, (2, 2), (16, 8), offset=32)
            c_disjoint_f = MockNDArray(shared, (2, 2), (8, 16), offset=32)
            c_overlap = MockNDArray(shared, (2, 2), (16, 8), offset=24)
            tail_after_ld3 = MockNDArray(shared, (3,), (8,), offset=40)
            tail_inside_ld3 = MockNDArray(shared, (3,), (8,), offset=32)
            zc_disjoint = MockNDArray(zshared, (2, 2), (32, 16), offset=64, dtype="c16", itemsize=16)
            zc_overlap = MockNDArray(zshared, (2, 2), (32, 16), offset=48, dtype="c16", itemsize=16)

            self.assertFalse(_la._objects_overlap(bm_c, c_disjoint))
            self.assertTrue(_la._objects_overlap(bm_c, c_overlap))
            self.assertFalse(_la._objects_overlap(bm_ld3, tail_after_ld3))
            self.assertTrue(_la._objects_overlap(bm_ld3, tail_inside_ld3))
            self.assertFalse(_la._objects_overlap(zbm, zc_disjoint))
            self.assertTrue(_la._objects_overlap(zbm, zc_overlap))

            self.assertIs(oz.dgemm(bm_c, bm_c, C=c_disjoint, ctx=fake_ctx), c_disjoint)
            self.assertIs(oz.zgemm(zbm, zbm, C=zc_disjoint, ctx=fake_ctx), zc_disjoint)
            self.assertIs(oz.dsyrk_lower(bm_f, C=c_disjoint_f, ctx=fake_ctx), c_disjoint_f)
            b_rhs_hi = MockNDArray(shared, (2,), (8,), offset=32)
            self.assertIs(oz.solve(bm_f, b_rhs_hi, overwrite_b=True), b_rhs_hi)

            with self.assertRaisesRegex(ValueError, "alias"):
                oz.dgemm(bm_c, bm_c, C=c_overlap, ctx=fake_ctx)
            with self.assertRaisesRegex(ValueError, "alias"):
                oz.zgemm(zbm, zbm, C=zc_overlap, ctx=fake_ctx)

        try:
            import numpy as np  # type: ignore
        except ImportError:
            np = None
        if np is not None:
            np_hi = np.frombuffer(shared, dtype=np.float64, count=4, offset=32).reshape(2, 2)
            self.assertIs(oz.dgemm(bm_c, bm_c, C=np_hi, ctx=fake_ctx), np_hi)

    def test_gpt9_zero_sized_arrays_all_entrypoints(self):
        """GPT #9: 0-sized arrays (including strides==(0, 0)) work zero-copy with valid C ld >= 1."""
        from ozaki_amx import linalg as _la
        import array

        self.native.touch()
        core = _native.load_core()
        core.ozaki_numa_dgemm_ex.return_value = 0
        core.ozaki_blas_zgemm.return_value = 0
        core.ozaki_numa_dsyrk_lower.return_value = 0
        mxp = _native.load_mxp()
        mxp.ozaki_dgetrf.return_value = 0
        mxp.ozaki_dpotrf.return_value = 0
        mxp.ozaki_dgetrs.return_value = 0
        mxp.ozaki_dpotrs.return_value = 0
        mxp.ozaki_dgesv_mxp.return_value = 0
        mxp.ozaki_dposv_mxp.return_value = 0

        from contextlib import nullcontext
        fake_ctx = mock.MagicMock()
        fake_ctx.handle = 1
        fake_ctx.workspace_budget = ("performance", 0)
        fake_ctx._packed_token = None
        fake_ctx._lock = lambda: nullcontext()

        # 1. Pure-stdlib BufferMatrix 0-sized shapes
        bm_0_3 = oz.BufferMatrix.zeros((0, 3), order="C")
        bm_3_4 = oz.BufferMatrix.zeros((3, 4), order="C")
        bm_0_4 = oz.BufferMatrix.zeros((0, 4), order="C")
        bm_3_0 = oz.BufferMatrix.zeros((3, 0), order="C")
        bm_0_0_f = oz.BufferMatrix.zeros((0, 0), order="F")
        self.assertIs(oz.dgemm(bm_0_3, bm_3_4, C=bm_0_4, ctx=fake_ctx), bm_0_4)
        self.assertIs(oz.dgemm(bm_3_0, bm_0_4, C=bm_3_4, ctx=fake_ctx), bm_3_4)
        self.assertIs(oz.dsyrk_lower(oz.BufferMatrix.zeros((0, 3), order="F"), C=bm_0_0_f, ctx=fake_ctx), bm_0_0_f)
        lu_bm, ipiv_bm = oz.dgetrf(bm_0_0_f, overwrite_a=True)
        self.assertIs(lu_bm, bm_0_0_f)
        self.assertEqual(len(ipiv_bm), 0)
        self.assertIs(oz.dpotrf(bm_0_0_f, overwrite_a=True), bm_0_0_f)

        # 2. NumPy zero-sized arrays with strides == (0, 0) via MockNP
        MockNP, MockNDArray = self._make_mock_numpy()
        buf = array.array("d", [1.0] * 16)
        buf_b = array.array("d", [2.0] * 8)
        buf_f32 = array.array("f", [1.0] * 4)
        with mock.patch.object(_la, "_np", MockNP):
            a_0_3 = MockNDArray(buf, (0, 3), (0, 0))
            b_3_4 = MockNDArray(buf, (3, 4), (32, 8))
            c_0_4 = MockNDArray(buf_b, (0, 4), (0, 0))
            a_3_0 = MockNDArray(buf, (3, 0), (0, 0))
            b_0_4 = MockNDArray(buf, (0, 4), (0, 0))
            c_3_4 = MockNDArray(buf_b, (3, 4), (32, 8)) if len(buf_b) >= 12 else MockNP.zeros((3, 4))
            c_0_0 = MockNDArray(buf_b, (0, 0), (0, 0))

            # dgemm: (0, 3) @ (3, 4) -> (0, 4), (3, 0) @ (0, 4) -> (3, 4), (0, 0) @ (0, 0) -> (0, 0)
            self.assertIs(oz.dgemm(a_0_3, b_3_4, C=c_0_4, ctx=fake_ctx), c_0_4)
            args_dgemm = core.ozaki_numa_dgemm_ex.call_args[0]
            self.assertGreaterEqual(args_dgemm[8], 1)
            self.assertGreaterEqual(args_dgemm[10], 1)
            self.assertGreaterEqual(args_dgemm[13], 1)
            self.assertIs(oz.dgemm(a_3_0, b_0_4, C=c_3_4, ctx=fake_ctx), c_3_4)
            self.assertIs(oz.dgemm(c_0_0, c_0_0, C=c_0_0, ctx=fake_ctx), c_0_0)

            # Wrong dtype or read-only empty output C still raises ValueError
            c_0_4_ro = MockNDArray(buf_b, (0, 4), (0, 0), writeable=False)
            c_0_4_f32 = MockNDArray(buf_f32, (0, 4), (0, 0), dtype="f4", itemsize=4)
            with self.assertRaisesRegex(ValueError, "writable zero-copy"):
                oz.dgemm(a_0_3, b_3_4, C=c_0_4_ro, ctx=fake_ctx)
            with self.assertRaisesRegex(ValueError, "writable zero-copy"):
                oz.dgemm(a_0_3, b_3_4, C=c_0_4_f32, ctx=fake_ctx)

            # zgemm with (0, 0) strides & ConjTrans
            za_3_0 = MockNDArray(buf, (3, 0), (0, 0), dtype="c16", itemsize=16)
            zb_3_4 = MockNDArray(array.array("d", [1.0] * 24), (3, 4), (64, 16), dtype="c16", itemsize=16)
            zc_0_4 = MockNDArray(buf_b, (0, 4), (0, 0), dtype="c16", itemsize=16)
            self.assertIs(oz.zgemm(za_3_0, zb_3_4, C=zc_0_4, trans_a="C", ctx=fake_ctx), zc_0_4)
            args_zgemm = core.ozaki_blas_zgemm.call_args[0]
            self.assertGreaterEqual(args_zgemm[9], 1)
            self.assertGreaterEqual(args_zgemm[11], 1)
            self.assertGreaterEqual(args_zgemm[14], 1)

            # dsyrk_lower with (0, 3) and explicit empty C (0, 0) with strides (0, 0)
            self.assertIs(oz.dsyrk_lower(a_0_3, C=c_0_0, ctx=fake_ctx), c_0_0)
            args_syrk = core.ozaki_numa_dsyrk_lower.call_args[0]
            self.assertGreaterEqual(args_syrk[5], 1)
            self.assertGreaterEqual(args_syrk[8], 1)

            # dgetrf / dpotrf (0, 0) with overwrite_a=True
            a_0_0 = MockNDArray(buf, (0, 0), (0, 0))
            lu, ipiv = oz.dgetrf(a_0_0, overwrite_a=True)
            self.assertIs(lu, a_0_0)
            self.assertEqual(ipiv.shape, (0,))
            self.assertEqual(mxp.ozaki_dgetrf.call_args[0][3], 1)
            chol = oz.dpotrf(a_0_0, overwrite_a=True)
            self.assertIs(chol, a_0_0)
            self.assertEqual(mxp.ozaki_dpotrf.call_args[0][3], 1)

            # dgetrs / dpotrs: N=0 and (N=3, nrhs=0) with strides==(0, 0) and (24, 8)
            b_0_3 = MockNDArray(buf_b, (0, 3), (0, 0))
            self.assertIs(oz.dpotrs(a_0_0, b_0_3, overwrite_b=True), b_0_3)
            self.assertEqual(mxp.ozaki_dpotrs.call_args[0][4], 1)
            self.assertEqual(mxp.ozaki_dpotrs.call_args[0][6], 1)
            self.assertIs(oz.dgetrs(a_0_0, [], b_0_3, overwrite_b=True), b_0_3)

            f_3_3 = MockNDArray(buf, (3, 3), (8, 24))
            b_3_0_z = MockNDArray(buf_b, (3, 0), (0, 0))
            b_3_0_c = MockNDArray(buf_b, (3, 0), (24, 8))
            self.assertIs(oz.dpotrs(f_3_3, b_3_0_z, overwrite_b=True), b_3_0_z)
            self.assertEqual(mxp.ozaki_dpotrs.call_args[0][6], 3)
            self.assertIs(oz.dgetrs(f_3_3, [1, 2, 3], b_3_0_c, overwrite_b=True), b_3_0_c)
            self.assertEqual(mxp.ozaki_dgetrs.call_args[0][7], 3)

            # solve / cholesky_solve: (0, 0) and (3, 0)
            self.assertIs(oz.solve(a_0_0, b_0_3, overwrite_b=True), b_0_3)
            self.assertIs(oz.cholesky_solve(f_3_3, b_3_0_z, overwrite_b=True), b_3_0_z)
            self.assertEqual(mxp.ozaki_dposv_mxp.call_args[0][6], 3)

        # 3. Real NumPy if installed
        try:
            import numpy as np  # type: ignore
        except ImportError:
            np = None
        if np is not None:
            e_0_3 = np.empty((0, 3), dtype=np.float64)
            e_3_4 = np.zeros((3, 4), dtype=np.float64)
            e_0_4 = np.empty((0, 4), dtype=np.float64)
            e_0_0 = np.empty((0, 0), dtype=np.float64)
            e_3_0 = np.empty((3, 0), dtype=np.float64)
            eye_3 = np.asfortranarray(np.eye(3, dtype=np.float64))
            self.assertIs(oz.dgemm(e_0_3, e_3_4, C=e_0_4, ctx=fake_ctx), e_0_4)
            self.assertIs(oz.dsyrk_lower(e_0_3, C=e_0_0, ctx=fake_ctx), e_0_0)
            self.assertIs(oz.dpotrf(e_0_0, overwrite_a=True), e_0_0)
            lu_np, ip_np = oz.dgetrf(e_0_0, overwrite_a=True)
            self.assertIs(lu_np, e_0_0)
            self.assertEqual(ip_np.shape, (0,))
            self.assertIs(oz.dpotrs(eye_3, e_3_0, overwrite_b=True), e_3_0)
            self.assertIs(oz.solve(eye_3, e_3_0, overwrite_b=True), e_3_0)
            ze_0_3 = np.empty((0, 3), dtype=np.complex128)
            ze_3_4 = np.zeros((3, 4), dtype=np.complex128)
            ze_0_4 = np.empty((0, 4), dtype=np.complex128)
            self.assertIs(oz.zgemm(ze_0_3, ze_3_4, C=ze_0_4, ctx=fake_ctx), ze_0_4)

    def test_readonly_memoryview_overlap_and_padded_strides(self):
        """Read-only memoryview inputs preserve shared buffers; padded ld holes do not false-alias."""
        from contextlib import nullcontext
        from ozaki_amx import linalg as _la
        import array
        import ctypes

        self.native.touch()
        core = _native.load_core()
        core.ozaki_numa_dgemm_ex.return_value = 0
        core.ozaki_blas_zgemm.return_value = 0
        core.ozaki_numa_dsyrk_lower.return_value = 0
        mxp = _native.load_mxp()

        def fake_solver(_ctx, n, nrhs, a_ptr, _lda, b_ptr, ldb, _opts, _info):
            if n > 0 and nrhs > 0:
                self.assertNotEqual(a_ptr, b_ptr)
                a00 = ctypes.c_double.from_address(a_ptr).value
                for c in range(nrhs):
                    col = (ctypes.c_double * n).from_address(b_ptr + c * ldb * 8)
                    for i in range(n):
                        col[i] = col[i] / a00
            return 0

        mxp.ozaki_dgesv_mxp.side_effect = fake_solver
        mxp.ozaki_dposv_mxp.side_effect = fake_solver
        mxp.ozaki_dgetrs.return_value = 0
        mxp.ozaki_dpotrs.return_value = 0

        fake_ctx = mock.MagicMock()
        fake_ctx.handle = 1
        fake_ctx.workspace_budget = ("performance", 0)
        fake_ctx._packed_token = None
        fake_ctx._lock = lambda: nullcontext()

        MockNP, MockNDArray = self._make_mock_numpy()
        with mock.patch.object(_la, "_np", MockNP):
            # 1. Read-only 2D memoryview over C-order A=2*I_2 with b viewing row 1 (elements {2, 3})
            raw_a = array.array("d", [2.0, 0.0, 0.0, 2.0])
            mv_a_ro = memoryview(raw_a).cast("B").cast("d", (2, 2)).toreadonly()
            b_row1 = MockNDArray(raw_a, (2,), (8,), offset=16)
            for fn in (oz.solve, oz.cholesky_solve):
                x = fn(mv_a_ro, b_row1, overwrite_b=True)
                self.assertIsNot(x, b_row1)
                self.assertEqual(list(x._buf[:2]), [0.0, 1.0])
                self.assertEqual(list(raw_a), [2.0, 0.0, 0.0, 2.0])

            # dpotrs / dgetrs reject shared RHS on overwrite_b=True even via read-only C-order memoryview
            with self.assertRaisesRegex(ValueError, "alias|share memory"):
                oz.dpotrs(mv_a_ro, b_row1, overwrite_b=True)
            with self.assertRaisesRegex(ValueError, "alias|share memory"):
                oz.dgetrs(mv_a_ro, [1, 2], b_row1, overwrite_b=True)

            # dgemm / dsyrk_lower also reject C overlapping a read-only memoryview A
            c_full = MockNDArray(raw_a, (2, 2), (16, 8), offset=0)
            with self.assertRaisesRegex(ValueError, "alias"):
                oz.dgemm(mv_a_ro, mv_a_ro, C=c_full, ctx=fake_ctx)
            with self.assertRaisesRegex(ValueError, "alias"):
                oz.dsyrk_lower(mv_a_ro, C=c_full, ctx=fake_ctx)

            # 2. Padded BufferMatrix(shape=(2, 1), ld=3) uses {0, 3}; output view uses {1, 2} (disjoint!)
            pad_real = array.array("d", [10.0, 0.0, 0.0, 20.0, 0.0, 0.0])
            bm_2x1_ld3 = oz.BufferMatrix(pad_real, (2, 1), order="C", ld=3)
            bm_1x1 = oz.BufferMatrix.zeros((1, 1), order="C")
            out_hole_real = MockNDArray(pad_real, (2, 1), (8, 8), offset=8)
            out_hit_row1 = MockNDArray(pad_real, (2, 1), (8, 8), offset=16)
            self.assertFalse(_la._objects_overlap(bm_2x1_ld3, out_hole_real))
            self.assertTrue(_la._objects_overlap(bm_2x1_ld3, out_hit_row1))
            self.assertIs(oz.dgemm(bm_2x1_ld3, bm_1x1, C=out_hole_real, ctx=fake_ctx), out_hole_real)
            with self.assertRaisesRegex(ValueError, "alias"):
                oz.dgemm(bm_2x1_ld3, bm_1x1, C=out_hit_row1, ctx=fake_ctx)

            # Complex BufferMatrix(shape=(2, 1), ld=3, is_complex=True) uses {0, 3}; output view uses {1, 2}
            pad_cplx = array.array("d", [1.0] * 12)
            zbm_2x1_ld3 = oz.BufferMatrix(pad_cplx, (2, 1), order="C", is_complex=True, ld=3)
            zbm_1x1 = oz.BufferMatrix.zeros((1, 1), order="C", is_complex=True)
            zout_hole = MockNDArray(pad_cplx, (2, 1), (16, 16), offset=16, dtype="c16", itemsize=16)
            zout_hit = MockNDArray(pad_cplx, (2, 1), (16, 16), offset=32, dtype="c16", itemsize=16)
            self.assertFalse(_la._objects_overlap(zbm_2x1_ld3, zout_hole))
            self.assertTrue(_la._objects_overlap(zbm_2x1_ld3, zout_hit))
            self.assertIs(oz.zgemm(zbm_2x1_ld3, zbm_1x1, C=zout_hole, ctx=fake_ctx), zout_hole)
            with self.assertRaisesRegex(ValueError, "alias"):
                oz.zgemm(zbm_2x1_ld3, zbm_1x1, C=zout_hit, ctx=fake_ctx)

            # 3. __array__-only object over a non-contiguous strided view whose internal copy
            #    would otherwise hide aliasing with RHS / output slices.
            full_backing = array.array("d", [0.0] * 16)
            full_backing[0] = 2.0
            full_backing[8] = 0.0
            full_backing[10] = 2.0
            full_backing[9] = 4.0
            sub_strided = MockNDArray(
                full_backing, (2, 2), (64, 16), offset=0, c_contiguous=False, f_contiguous=False
            )
            b_shared = MockNDArray(full_backing, (2,), (8,), offset=64)

            class ArrayOnlyWrapper:
                def __init__(self, arr):
                    self._arr = arr

                def __array__(self, dtype=None, copy=None):
                    return self._arr

            a_wrapped = ArrayOnlyWrapper(sub_strided)
            x_wrap = oz.solve(a_wrapped, b_shared, overwrite_b=True, ctx=fake_ctx)
            self.assertIsNot(x_wrap, b_shared)
            self.assertEqual(full_backing[8], 0.0)
            with self.assertRaisesRegex(ValueError, "alias|share memory"):
                oz.dgetrs(a_wrapped, [1, 2], b_shared, overwrite_b=True, ctx=fake_ctx)
            with self.assertRaisesRegex(ValueError, "alias|share memory"):
                oz.dpotrs(a_wrapped, b_shared, overwrite_b=True, ctx=fake_ctx)

        try:
            import numpy as np  # type: ignore
        except ImportError:
            np = None
        if np is not None:
            a_np = 2.0 * np.eye(2, dtype=np.float64)
            b_np = a_np[1, :]
            a_mv = memoryview(a_np).toreadonly()
            x_np = oz.solve(a_mv, b_np, overwrite_b=True, ctx=fake_ctx)
            self.assertTrue(np.array_equal(a_np, 2.0 * np.eye(2)))
            self.assertEqual(list(x_np), [0.0, 1.0])
            with self.assertRaisesRegex(ValueError, "alias|share memory"):
                oz.dpotrs(a_mv, b_np, overwrite_b=True, ctx=fake_ctx)
            with self.assertRaisesRegex(ValueError, "alias|share memory"):
                oz.dgetrs(a_mv, np.array([1, 2], dtype=np.intc), b_np, overwrite_b=True, ctx=fake_ctx)

            # Negative-stride read-only memoryview & __array__-only strided wrapper on real NumPy
            a_rev_base = 2.0 * np.eye(3, dtype=np.float64)
            b_rev_row = a_rev_base[1, :]
            a_rev_mv = memoryview(a_rev_base[::-1, ::-1]).toreadonly()
            _ = oz.solve(a_rev_mv, b_rev_row, overwrite_b=True, ctx=fake_ctx)
            self.assertTrue(np.array_equal(a_rev_base, 2.0 * np.eye(3)))

            a_full_np = np.zeros((4, 4), dtype=np.float64)
            a_sub_np = a_full_np[::2, ::2]
            a_sub_np[:] = 2.0 * np.eye(2)
            b_sub_np = a_full_np[2, :2]
            b_sub_np[1] = 4.0

            class NPArrayOnlyView:
                def __init__(self, arr):
                    self._arr = arr

                def __array__(self, dtype=None, copy=None):
                    return np.asarray(self._arr, dtype=dtype)

            _ = oz.solve(NPArrayOnlyView(a_sub_np), b_sub_np, overwrite_b=True, ctx=fake_ctx)
            self.assertTrue(np.array_equal(a_sub_np, 2.0 * np.eye(2)))
            with self.assertRaisesRegex(ValueError, "alias|share memory"):
                oz.dgetrs(
                    NPArrayOnlyView(a_sub_np),
                    np.array([1, 2], dtype=np.intc),
                    b_sub_np,
                    overwrite_b=True,
                    ctx=fake_ctx,
                )

            pad_np_buf = array.array("d", [10.0, 0.0, 0.0, 20.0, 0.0, 0.0])
            bm_np = oz.BufferMatrix(pad_np_buf, (2, 1), order="C", ld=3)
            hole_np = np.frombuffer(pad_np_buf, dtype=np.float64, count=2, offset=8).reshape(2, 1)
            self.assertIs(oz.dgemm(bm_np, oz.BufferMatrix.zeros((1, 1)), C=hole_np, ctx=fake_ctx), hole_np)

            zpad_buf = array.array("d", [1.0] * 12)
            zbm_np = oz.BufferMatrix(zpad_buf, (2, 1), order="C", is_complex=True, ld=3)
            zhole_np = np.frombuffer(zpad_buf, dtype=np.complex128, count=2, offset=16).reshape(2, 1)
            self.assertIs(
                oz.zgemm(zbm_np, oz.BufferMatrix.zeros((1, 1), is_complex=True), C=zhole_np, ctx=fake_ctx),
                zhole_np,
            )

    @staticmethod
    def _make_strided_memoryview(buf, shape, strides, offset_bytes=0, fmt_char=b"d", itemsize=8, readonly=1):
        """Build a genuine PEP 3118 strided memoryview over array.array without needing NumPy."""
        import ctypes
        from ozaki_amx import linalg as _la

        mk_mv = ctypes.pythonapi.PyMemoryView_FromBuffer
        mk_mv.argtypes = [ctypes.POINTER(_la._PyBuffer)]
        mk_mv.restype = ctypes.py_object

        base_addr, _ = buf.buffer_info()
        ndim = len(shape)
        sh_arr = (ctypes.c_ssize_t * ndim)(*(int(d) for d in shape))
        st_arr = (ctypes.c_ssize_t * ndim)(*(int(s) for s in strides))
        fmt_buf = ctypes.create_string_buffer(fmt_char)
        nitems = 1
        for d in shape:
            nitems *= int(d)
        pb = _la._PyBuffer()
        pb.buf = int(base_addr) + int(offset_bytes)
        pb.obj = None
        pb.len = nitems * int(itemsize)
        pb.itemsize = int(itemsize)
        pb.readonly = int(readonly)
        pb.ndim = ndim
        pb.format = ctypes.cast(fmt_buf, ctypes.c_char_p)
        pb.shape = sh_arr
        pb.strides = st_arr
        pb.suboffsets = None
        pb.internal = None
        mv = mk_mv(ctypes.byref(pb))
        keepalive = (buf, sh_arr, st_arr, fmt_buf, pb)
        return mv, keepalive

    def test_l1_large_strided_overlap_numpy_and_mock_np(self):
        """L1: >4096-element strided views & padded BufferMatrix avoid false-positive aliasing."""
        from contextlib import nullcontext
        from ozaki_amx import linalg as _la
        import array
        import ctypes

        self.native.touch()
        core = _native.load_core()
        core.ozaki_numa_dgemm_ex.return_value = 0
        mxp = _native.load_mxp()

        def fake_solver(_ctx, n, nrhs, a_ptr, _lda, b_ptr, ldb, _opts, _info):
            if n > 0 and nrhs > 0:
                self.assertNotEqual(a_ptr, b_ptr)
                a00 = ctypes.c_double.from_address(a_ptr).value
                denom = a00 if a00 != 0.0 else 1.0
                for c in range(nrhs):
                    col = (ctypes.c_double * n).from_address(b_ptr + c * ldb * 8)
                    for i in range(n):
                        col[i] = col[i] / denom
            return 0

        mxp.ozaki_dgesv_mxp.side_effect = fake_solver

        fake_ctx = mock.MagicMock()
        fake_ctx.handle = 1
        fake_ctx.workspace_budget = ("performance", 0)
        fake_ctx._packed_token = None
        fake_ctx._lock = lambda: nullcontext()

        # 1. MockNP path (exercises hardened pure-Python _strided_layouts_overlap on all interpreters)
        MockNP, MockNDArray = self._make_mock_numpy()
        v_buf = array.array("d", [0.0] * (130 * 130))
        for k in range(65):
            v_buf[(2 * k) * 130 + (2 * k)] = 2.0
        v_buf[1 * 130 + 0] = 6.0
        v_buf[2 * 130 + 0] = 8.0

        mv_even_even, ka1 = self._make_strided_memoryview(v_buf, (65, 65), (130 * 2 * 8, 2 * 8), offset_bytes=0)
        mv_even_odd, ka2 = self._make_strided_memoryview(v_buf, (65, 65), (130 * 2 * 8, 2 * 8), offset_bytes=8)
        mv_odd_even, ka3 = self._make_strided_memoryview(v_buf, (65, 65), (130 * 2 * 8, 2 * 8), offset_bytes=130 * 8)
        mv_odd_odd, ka4 = self._make_strided_memoryview(
            v_buf, (65, 65), (130 * 2 * 8, 2 * 8), offset_bytes=130 * 8 + 8
        )

        pad_5000 = array.array("d", [1.0] * (5000 * 3))
        bm_5000_ld3 = oz.BufferMatrix(pad_5000, (5000, 1), order="C", ld=3)
        mv_slot1_5000, ka5 = self._make_strided_memoryview(pad_5000, (5000, 1), (24, 8), offset_bytes=8, readonly=0)
        mv_slot12_5000, ka6 = self._make_strided_memoryview(pad_5000, (5000, 2), (24, 8), offset_bytes=8, readonly=0)
        mv_hit_5000, ka7 = self._make_strided_memoryview(
            pad_5000, (1, 1), (24, 8), offset_bytes=2500 * 24, readonly=0
        )

        with mock.patch.object(_la, "_np", MockNP):
            b_row1_mock = MockNDArray(v_buf, (65,), (8,), offset=1 * 130 * 8)
            b_row2_mock = MockNDArray(v_buf, (65,), (8,), offset=2 * 130 * 8)

            self.assertFalse(_la._objects_overlap(mv_even_even, b_row1_mock))
            self.assertFalse(_la._objects_overlap(mv_even_even, mv_even_odd))
            self.assertFalse(_la._objects_overlap(mv_even_even, mv_odd_even))
            self.assertFalse(_la._objects_overlap(mv_even_even, mv_odd_odd))
            self.assertTrue(_la._objects_overlap(mv_even_even, b_row2_mock))

            slot1_mock = MockNDArray(pad_5000, (5000, 1), (24, 8), offset=8, c_contiguous=False, f_contiguous=False)
            slot_single_mock = MockNDArray(pad_5000, (2, 1), (8, 8), offset=8)
            hit_mock = MockNDArray(pad_5000, (2, 1), (8, 8), offset=2500 * 24)
            self.assertFalse(_la._objects_overlap(bm_5000_ld3, mv_slot1_5000))
            self.assertFalse(_la._objects_overlap(bm_5000_ld3, mv_slot12_5000))
            self.assertFalse(_la._objects_overlap(bm_5000_ld3, slot1_mock))
            self.assertFalse(_la._objects_overlap(bm_5000_ld3, slot_single_mock))
            self.assertTrue(_la._objects_overlap(bm_5000_ld3, mv_hit_5000))
            self.assertTrue(_la._objects_overlap(bm_5000_ld3, hit_mock))

            # Non-overlapping odd row B is solved in-place; overlapping even row 2 B is copied safely
            sol_row1 = oz.solve(mv_even_even, b_row1_mock, overwrite_b=True, ctx=fake_ctx)
            self.assertIs(sol_row1, b_row1_mock)
            self.assertEqual(v_buf[1 * 130 + 0], 3.0)

            sol_row2 = oz.solve(mv_even_even, b_row2_mock, overwrite_b=True, ctx=fake_ctx)
            self.assertIsNot(sol_row2, b_row2_mock)
            self.assertEqual(v_buf[2 * 130 + 0], 8.0)
        _ = (ka1, ka2, ka3, ka4, ka5, ka6, ka7)

        # 2. Real NumPy path (zero-copy uint8 views + np.shares_memory) AND MockNP over real memoryviews
        try:
            import numpy as np  # type: ignore
        except ImportError:
            np = None
        if np is not None:
            v = np.zeros((130, 130), dtype=np.float64)
            v[::2, ::2] = 2.0 * np.eye(65, dtype=np.float64)
            v[1, 0] = 6.0
            A_mv = memoryview(v[::2, ::2])
            B_odd = v[1, :65]
            B_even = v[2, :65]
            chk_col = memoryview(v[::2, 1::2])
            chk_row = memoryview(v[1::2, ::2])

            self.assertFalse(_la._objects_overlap(A_mv, B_odd))
            self.assertFalse(_la._objects_overlap(A_mv, chk_col))
            self.assertFalse(_la._objects_overlap(A_mv, chk_row))
            self.assertTrue(_la._objects_overlap(A_mv, B_even))

            # Non-overlapping B_odd overwrites in-place; overlapping B_even preserves v[::2, ::2]
            sol_np_odd = oz.solve(A_mv, B_odd, overwrite_b=True, ctx=fake_ctx)
            self.assertIs(sol_np_odd, B_odd)
            self.assertEqual(float(v[1, 0]), 3.0)

            v[2, 1] = 10.0
            even_snap = v[::2, ::2].copy()
            sol_np_even = oz.solve(A_mv, B_even, overwrite_b=True, ctx=fake_ctx)
            self.assertFalse(np.shares_memory(sol_np_even, v))
            self.assertTrue(np.array_equal(v[::2, ::2], even_snap))

            # 5000x1 ld=3 padded BufferMatrix vs non-overlapping & overlapping NumPy slot views
            slot1_np = np.ndarray(
                shape=(5000, 1), dtype=np.float64, buffer=pad_5000, offset=8, strides=(24, 8)
            )
            slot12_np = np.ndarray(
                shape=(5000, 2), dtype=np.float64, buffer=pad_5000, offset=8, strides=(24, 8)
            )
            slot_one_np = np.frombuffer(pad_5000, dtype=np.float64, count=2, offset=8).reshape(2, 1)
            hit_np = np.frombuffer(pad_5000, dtype=np.float64, count=1, offset=2500 * 24).reshape(1, 1)
            self.assertFalse(_la._objects_overlap(bm_5000_ld3, slot1_np))
            self.assertFalse(_la._objects_overlap(bm_5000_ld3, slot12_np))
            self.assertFalse(_la._objects_overlap(bm_5000_ld3, slot_one_np))
            self.assertTrue(_la._objects_overlap(bm_5000_ld3, hit_np))

            # Also verify identical results on the exact same NumPy memoryviews when _la._np is MockNP
            with mock.patch.object(_la, "_np", MockNP):
                self.assertFalse(_la._objects_overlap(A_mv, memoryview(B_odd)))
                self.assertFalse(_la._objects_overlap(A_mv, chk_col))
                self.assertTrue(_la._objects_overlap(A_mv, memoryview(B_even)))
                self.assertFalse(_la._objects_overlap(bm_5000_ld3, memoryview(slot1_np)))
                self.assertFalse(_la._objects_overlap(bm_5000_ld3, memoryview(slot12_np)))
                self.assertTrue(_la._objects_overlap(bm_5000_ld3, memoryview(hit_np)))

    def test_m8_pure_dlpack_cpu_all_entrypoints_and_gpu_rejection(self):
        """M8: Pure DLPack CPU wrappers consume __dlpack__ at most once and reject kDLCUDA=2."""
        from contextlib import nullcontext
        from ozaki_amx import linalg as _la
        import array
        import ctypes

        self.native.touch()
        core = _native.load_core()
        core.ozaki_numa_dgemm_ex.return_value = 0
        core.ozaki_blas_zgemm.return_value = 0
        core.ozaki_numa_dsyrk_lower.return_value = 0
        core.ozaki_numa_prepack_b.return_value = 0
        core.ozaki_numa_dgemm_prepacked_b.return_value = 0
        mxp = _native.load_mxp()

        def fake_solver(_ctx, n, nrhs, a_ptr, _lda, b_ptr, ldb, _opts, _info):
            if n > 0 and nrhs > 0:
                self.assertNotEqual(a_ptr, b_ptr)
                a00 = ctypes.c_double.from_address(a_ptr).value
                denom = a00 if a00 != 0.0 else 1.0
                for c in range(nrhs):
                    col = (ctypes.c_double * n).from_address(b_ptr + c * ldb * 8)
                    for i in range(n):
                        col[i] = col[i] / denom
            return 0

        mxp.ozaki_dgesv_mxp.side_effect = fake_solver
        mxp.ozaki_dposv_mxp.side_effect = fake_solver
        mxp.ozaki_dpotrf.return_value = 0
        mxp.ozaki_dpotrs.return_value = 0
        mxp.ozaki_dgetrf.return_value = 0
        mxp.ozaki_dgetrs.return_value = 0
        mxp.ozaki_mxp_hpl_error_general.return_value = 1e-16
        mxp.ozaki_mxp_hpl_error_sym_lower.return_value = 1e-16

        fake_ctx = mock.MagicMock()
        fake_ctx.handle = 1
        fake_ctx.workspace_budget = ("performance", 0)
        fake_ctx._packed_token = None
        fake_ctx._lock = lambda: nullcontext()

        class PureSingleUseDLPack:
            """Pure DLPack object: no __array__, no __array_interface__, no PEP 3118 buffer."""

            def __init__(self, exporter, device=(1, 0)):
                self._exporter = exporter
                self._device = device
                self.dlpack_calls = 0

            def __dlpack_device__(self):
                return self._device

            def __dlpack__(self, *args, **kwargs):
                self.dlpack_calls += 1
                if self.dlpack_calls > 1:
                    raise RuntimeError("Single-use DLPack capsule consumed more than once")
                return self._exporter(*args, **kwargs)

        # 1. Mocked real-NumPy-named DLPack harness (runs even when NumPy is absent on /usr/bin/python3)
        MockNP, MockNDArray = self._make_mock_numpy()

        class MockRealNumpyWithDLPack(MockNP):
            uint8 = "u1"

            @staticmethod
            def from_dlpack(obj):
                return obj.__dlpack__()

            @staticmethod
            def iscomplexobj(arr):
                return getattr(arr, "dtype", None) == "c16"

            @staticmethod
            def shares_memory(a, b):
                la = _la._buffer_layout(a)
                lb = _la._buffer_layout(b)
                return bool(la is not None and lb is not None and _la._strided_layouts_overlap(la, lb))

        MockRealNumpyWithDLPack.__name__ = "numpy"
        with mock.patch.object(_la, "_np", MockRealNumpyWithDLPack):
            buf_a = array.array("d", [2.0, 0.0, 0.0, 2.0])
            buf_b = array.array("d", [4.0, 6.0])
            nd_a_c = MockNDArray(buf_a, (2, 2), (16, 8))
            nd_a_f = MockNDArray(buf_a, (2, 2), (8, 16))
            nd_b = MockNDArray(buf_b, (2, 1), (8, 16))

            # Single-use solve
            dl_a = PureSingleUseDLPack(lambda *a, **k: nd_a_f)
            dl_b = PureSingleUseDLPack(lambda *a, **k: nd_b)
            sol = oz.solve(dl_a, dl_b, ctx=fake_ctx)
            self.assertEqual(dl_a.dlpack_calls, 1)
            self.assertEqual(dl_b.dlpack_calls, 1)
            self.assertEqual(list(sol._buf[:2]), [2.0, 3.0])

            # solve(dlpack_A, shared_row_b, overwrite_b=True) preserves A with dlpack_calls == 1
            dl_a_sh = PureSingleUseDLPack(lambda *a, **k: nd_a_c)
            b_shared_row = MockNDArray(buf_a, (2,), (8,), offset=0)
            sol_sh = oz.solve(dl_a_sh, b_shared_row, overwrite_b=True, ctx=fake_ctx)
            self.assertEqual(dl_a_sh.dlpack_calls, 1)
            self.assertIsNot(sol_sh, b_shared_row)
            self.assertEqual(list(buf_a), [2.0, 0.0, 0.0, 2.0])

            # dgetrf / dgetrs with 1D pure-DLPack ipiv + dpotrf / dpotrs + hpl_error
            dl_f1 = PureSingleUseDLPack(lambda *a, **k: nd_a_f)
            lu_m, _ = oz.dgetrf(dl_f1, overwrite_a=False, ctx=fake_ctx)
            self.assertEqual(dl_f1.dlpack_calls, 1)
            self.assertIsNot(lu_m, nd_a_f)

            ip_buf = array.array("i", [1, 2])
            nd_ip = MockNDArray(ip_buf, (2,), (4,), dtype="i4", itemsize=4)
            dl_lu = PureSingleUseDLPack(lambda *a, **k: nd_a_f)
            dl_ip = PureSingleUseDLPack(lambda *a, **k: nd_ip)
            dl_rhs = PureSingleUseDLPack(lambda *a, **k: nd_b)
            _ = oz.dgetrs(dl_lu, dl_ip, dl_rhs, overwrite_b=False, ctx=fake_ctx)
            self.assertEqual(dl_lu.dlpack_calls, 1)
            self.assertEqual(dl_ip.dlpack_calls, 1)
            self.assertEqual(dl_rhs.dlpack_calls, 1)

            dl_chol_in = PureSingleUseDLPack(lambda *a, **k: nd_a_f)
            _ = oz.dpotrf(dl_chol_in, overwrite_a=False, ctx=fake_ctx)
            self.assertEqual(dl_chol_in.dlpack_calls, 1)
            dl_l = PureSingleUseDLPack(lambda *a, **k: nd_a_f)
            dl_pb = PureSingleUseDLPack(lambda *a, **k: nd_b)
            _ = oz.dpotrs(dl_l, dl_pb, overwrite_b=False, ctx=fake_ctx)
            self.assertEqual(dl_l.dlpack_calls, 1)
            self.assertEqual(dl_pb.dlpack_calls, 1)

            dl_ha = PureSingleUseDLPack(lambda *a, **k: nd_a_f)
            dl_hx = PureSingleUseDLPack(lambda *a, **k: nd_b)
            dl_hb = PureSingleUseDLPack(lambda *a, **k: nd_b)
            _ = oz.hpl_error(dl_ha, dl_hx, dl_hb)
            self.assertEqual(dl_ha.dlpack_calls, 1)
            self.assertEqual(dl_hx.dlpack_calls, 1)
            self.assertEqual(dl_hb.dlpack_calls, 1)

            # kDLCUDA = 2 rejected before consuming __dlpack__
            gpu_dl = PureSingleUseDLPack(lambda *a, **k: nd_a_f, device=(2, 0))
            self.assertIsNone(_la._buffer_layout(gpu_dl))
            self.assertEqual(gpu_dl.dlpack_calls, 0)
            for bad_call in (
                lambda: oz.solve(gpu_dl, nd_b, ctx=fake_ctx),
                lambda: oz.dgemm(gpu_dl, nd_a_c, ctx=fake_ctx),
                lambda: oz.dpotrf(gpu_dl, ctx=fake_ctx),
                lambda: oz.dgetrs(nd_a_f, gpu_dl, nd_b, ctx=fake_ctx),
                lambda: oz.hpl_error(gpu_dl, nd_b, nd_b),
            ):
                with self.assertRaises((TypeError, BufferError)):
                    bad_call()
            self.assertEqual(gpu_dl.dlpack_calls, 0)

        # 2. Real NumPy DLPack capsules (2D float64 & complex128, 1D ipiv, single-use, GPU rejection)
        try:
            import numpy as np  # type: ignore
        except ImportError:
            np = None
        if np is not None and hasattr(np, "from_dlpack"):
            def wrap_dlpack(arr, device=(1, 0)):
                return PureSingleUseDLPack(arr.__dlpack__, device=device)

            # Verify wrapper is truly pure DLPack (no PEP 3118 buffer or __array__)
            probe = wrap_dlpack(np.eye(2, dtype=np.float64))
            with self.assertRaises(TypeError):
                memoryview(probe)
            self.assertFalse(hasattr(probe, "__array__"))
            self.assertFalse(hasattr(probe, "__array_interface__"))

            # solve & cholesky_solve + host device types kDLCPU=1, kDLCUDAHost=3, kDLROCMHost=11
            base_a = 2.0 * np.eye(3, dtype=np.float64)
            base_b = np.array([[4.0], [6.0], [8.0]], dtype=np.float64)
            for dev_type in (1, 3, 11):
                da = wrap_dlpack(base_a, device=(dev_type, 0))
                db = wrap_dlpack(base_b, device=(dev_type, 0))
                out = oz.solve(da, db, ctx=fake_ctx)
                self.assertEqual(da.dlpack_calls, 1)
                self.assertEqual(db.dlpack_calls, 1)
                self.assertIsInstance(out, np.ndarray)
                self.assertTrue(np.allclose(out, base_b / 2.0))

            # solve(dlpack_A, shared_row_b, overwrite_b=True) preserves A (both contiguous & strided A!)
            a_sh_base = 2.0 * np.eye(3, dtype=np.float64)
            b_sh_row = a_sh_base[0, :]
            da_sh = wrap_dlpack(a_sh_base)
            sol_np_sh = oz.solve(da_sh, b_sh_row, overwrite_b=True, ctx=fake_ctx)
            self.assertEqual(da_sh.dlpack_calls, 1)
            self.assertFalse(np.shares_memory(sol_np_sh, a_sh_base))
            self.assertTrue(np.array_equal(a_sh_base, 2.0 * np.eye(3)))
            self.assertTrue(np.allclose(sol_np_sh, [1.0, 0.0, 0.0]))

            grid = np.zeros((6, 6), dtype=np.float64)
            grid[::2, ::2] = 2.0 * np.eye(3, dtype=np.float64)
            b_grid_row = grid[0, :3]
            da_strided = wrap_dlpack(grid[::2, ::2])
            sol_strided = oz.solve(da_strided, b_grid_row, overwrite_b=True, ctx=fake_ctx)
            self.assertEqual(da_strided.dlpack_calls, 1)
            self.assertFalse(np.shares_memory(sol_strided, grid))
            self.assertTrue(np.array_equal(grid[::2, ::2], 2.0 * np.eye(3)))

            # dgemm (float64) & zgemm (complex128), including same-object reuse & aliased C rejection
            da_g = wrap_dlpack(base_a)
            db_g = wrap_dlpack(base_a)
            c_gemm = oz.dgemm(da_g, db_g, ctx=fake_ctx)
            self.assertEqual(da_g.dlpack_calls, 1)
            self.assertEqual(db_g.dlpack_calls, 1)
            self.assertIsInstance(c_gemm, np.ndarray)

            da_same = wrap_dlpack(base_a)
            _ = oz.dgemm(da_same, da_same, ctx=fake_ctx)
            self.assertEqual(da_same.dlpack_calls, 1)

            da_alias = wrap_dlpack(base_a)
            with self.assertRaisesRegex(ValueError, "alias"):
                oz.dgemm(da_alias, np.eye(3), C=base_a, ctx=fake_ctx)
            self.assertEqual(da_alias.dlpack_calls, 1)

            za_base = np.eye(3, dtype=np.complex128) * (2.0 + 1.0j)
            zb_base = np.ones((3, 2), dtype=np.complex128)
            dza = wrap_dlpack(za_base)
            dzb = wrap_dlpack(zb_base)
            zc_out = oz.zgemm(dza, dzb, ctx=fake_ctx)
            self.assertEqual(dza.dlpack_calls, 1)
            self.assertEqual(dzb.dlpack_calls, 1)
            self.assertEqual(zc_out.dtype, np.complex128)
            self.assertEqual(zc_out.shape, (3, 2))

            dza_alias = wrap_dlpack(za_base)
            with self.assertRaisesRegex(ValueError, "alias"):
                oz.zgemm(dza_alias, np.eye(3, dtype=np.complex128), C=za_base, ctx=fake_ctx)
            self.assertEqual(dza_alias.dlpack_calls, 1)

            # dsyrk_lower & PrepackedB
            da_sy = wrap_dlpack(base_a)
            sy_out = oz.dsyrk_lower(da_sy, ctx=fake_ctx)
            self.assertEqual(da_sy.dlpack_calls, 1)
            self.assertIsInstance(sy_out, np.ndarray)

            pb_dl = oz.PrepackedB(fake_ctx, wrap_dlpack(base_a))
            da_pb = wrap_dlpack(base_a)
            pb_out = pb_dl.gemm(da_pb)
            self.assertEqual(da_pb.dlpack_calls, 1)
            self.assertIsInstance(pb_out, np.ndarray)

            # dpotrf / dpotrs (including 1x1 non-mutation check & overwrite_a/overwrite_b guards)
            a_1x1 = np.array([[4.0]], dtype=np.float64)
            da_1x1 = wrap_dlpack(a_1x1)
            chol_1x1 = oz.dpotrf(da_1x1, overwrite_a=False, ctx=fake_ctx)
            self.assertEqual(da_1x1.dlpack_calls, 1)
            self.assertFalse(np.shares_memory(chol_1x1, a_1x1))

            f_base = np.asfortranarray(2.0 * np.eye(3, dtype=np.float64))
            with self.assertRaisesRegex(ValueError, "overwrite_a=True"):
                oz.dpotrf(wrap_dlpack(f_base), overwrite_a=True, ctx=fake_ctx)

            dl_chol = wrap_dlpack(f_base)
            dl_rhs_p = wrap_dlpack(np.asfortranarray(base_b))
            xp = oz.dpotrs(dl_chol, dl_rhs_p, overwrite_b=False, ctx=fake_ctx)
            self.assertEqual(dl_chol.dlpack_calls, 1)
            self.assertEqual(dl_rhs_p.dlpack_calls, 1)
            self.assertFalse(np.shares_memory(xp, base_b))

            with self.assertRaisesRegex(ValueError, "overwrite_b=True"):
                oz.dpotrs(f_base, wrap_dlpack(np.asfortranarray(base_b)), overwrite_b=True, ctx=fake_ctx)
            with self.assertRaisesRegex(ValueError, "alias|share memory"):
                oz.dpotrs(wrap_dlpack(f_base), f_base[:, :1], overwrite_b=True, ctx=fake_ctx)

            # dgetrf / dgetrs with 1D pure-DLPack ipiv (int32 & int64) + ipiv aliasing rejection
            da_lu_in = wrap_dlpack(f_base)
            lu_out, ip_out = oz.dgetrf(da_lu_in, overwrite_a=False, ctx=fake_ctx)
            self.assertEqual(da_lu_in.dlpack_calls, 1)
            self.assertFalse(np.shares_memory(lu_out, f_base))
            self.assertEqual(ip_out.shape, (3,))

            for ip_dt in (np.intc, np.int64):
                ip_arr = np.array([1, 2, 3], dtype=ip_dt)
                dl_lu_s = wrap_dlpack(f_base)
                dl_ip_s = wrap_dlpack(ip_arr)
                dl_b_s = wrap_dlpack(base_b[:, 0])
                xg = oz.dgetrs(dl_lu_s, dl_ip_s, dl_b_s, overwrite_b=False, ctx=fake_ctx)
                self.assertEqual(dl_lu_s.dlpack_calls, 1)
                self.assertEqual(dl_ip_s.dlpack_calls, 1)
                self.assertEqual(dl_b_s.dlpack_calls, 1)
                self.assertEqual(xg.shape, (3,))

            shared_raw = np.zeros(6, dtype=np.int32)
            shared_raw[:3] = [1, 2, 3]
            dl_ip_sh = wrap_dlpack(shared_raw[:3])
            b_over_ip = shared_raw.view(np.float64)
            with self.assertRaisesRegex(ValueError, "ipiv"):
                oz.dgetrs(f_base, dl_ip_sh, b_over_ip, overwrite_b=True, ctx=fake_ctx)
            self.assertEqual(dl_ip_sh.dlpack_calls, 1)

            # hpl_error with pure-DLPack A, X (1D), B (1D)
            dl_h_a = wrap_dlpack(base_a)
            dl_h_x = wrap_dlpack(base_b[:, 0] / 2.0)
            dl_h_b = wrap_dlpack(base_b[:, 0])
            herr = oz.hpl_error(dl_h_a, dl_h_x, dl_h_b)
            self.assertEqual(dl_h_a.dlpack_calls, 1)
            self.assertEqual(dl_h_x.dlpack_calls, 1)
            self.assertEqual(dl_h_b.dlpack_calls, 1)
            self.assertEqual(herr, 1e-16)

            # Pure DLPack without __dlpack_device__ and legacy v0.x __dlpack__(stream=None)
            class NoDeviceLegacyDLPack:
                def __init__(self, arr):
                    self._arr = arr
                    self.dlpack_calls = 0

                def __dlpack__(self, stream=None):
                    self.dlpack_calls += 1
                    if self.dlpack_calls > 1:
                        raise RuntimeError("Legacy DLPack capsule consumed more than once")
                    return self._arr.__dlpack__(stream=stream)

            nd_leg_a = NoDeviceLegacyDLPack(base_a)
            nd_leg_b = NoDeviceLegacyDLPack(base_b)
            out_leg = oz.solve(nd_leg_a, nd_leg_b, overwrite_b=True, ctx=fake_ctx)
            self.assertEqual(nd_leg_a.dlpack_calls, 1)
            self.assertEqual(nd_leg_b.dlpack_calls, 1)
            self.assertTrue(np.allclose(out_leg, base_b / 2.0))

            # 0D / 2D pure-DLPack ipiv rejected with ValueError after single consumption
            dl_ip_0d = wrap_dlpack(np.array(1, dtype=np.intc))
            with self.assertRaisesRegex(ValueError, "ipiv must have shape"):
                oz.dgetrs(np.asfortranarray(np.array([[2.0]])), dl_ip_0d, np.array([4.0]), ctx=fake_ctx)
            self.assertEqual(dl_ip_0d.dlpack_calls, 1)

            # kDLCUDA = 2 GPU DLPack rejection across all public entry points without consuming __dlpack__
            gpu_a = wrap_dlpack(base_a, device=(2, 0))
            gpu_z = wrap_dlpack(za_base, device=(2, 0))
            gpu_ip = wrap_dlpack(np.array([1, 2, 3], dtype=np.intc), device=(2, 0))
            self.assertIsNone(_la._buffer_layout(gpu_a))
            self.assertFalse(_la._objects_overlap(gpu_a, base_a))
            self.assertEqual(gpu_a.dlpack_calls, 0)
            for fn_call in (
                lambda: oz.solve(gpu_a, base_b, ctx=fake_ctx),
                lambda: oz.cholesky_solve(base_a, gpu_a, ctx=fake_ctx),
                lambda: oz.dgemm(gpu_a, base_a, ctx=fake_ctx),
                lambda: oz.dgemm(base_a, base_a, C=gpu_a, ctx=fake_ctx),
                lambda: oz.zgemm(gpu_z, zb_base, ctx=fake_ctx),
                lambda: oz.zgemm(za_base, za_base, C=gpu_z, ctx=fake_ctx),
                lambda: oz.dsyrk_lower(gpu_a, ctx=fake_ctx),
                lambda: oz.dsyrk_lower(base_a, C=gpu_a, ctx=fake_ctx),
                lambda: oz.PrepackedB(fake_ctx, gpu_a),
                lambda: pb_dl.gemm(gpu_a),
                lambda: pb_dl.gemm(base_a, C=gpu_a),
                lambda: oz.dpotrf(gpu_a, ctx=fake_ctx),
                lambda: oz.dpotrs(gpu_a, base_b, ctx=fake_ctx),
                lambda: oz.dgetrf(gpu_a, ctx=fake_ctx),
                lambda: oz.dgetrs(f_base, gpu_ip, base_b, ctx=fake_ctx),
                lambda: oz.hpl_error(gpu_a, base_b, base_b),
                lambda: oz.hpl_error(base_a, gpu_a, base_b),
            ):
                with self.assertRaises((TypeError, BufferError)):
                    fn_call()
            self.assertEqual(gpu_a.dlpack_calls, 0)
            self.assertEqual(gpu_z.dlpack_calls, 0)
            self.assertEqual(gpu_ip.dlpack_calls, 0)

    def test_wave15_diophantine_and_dlpack_strictness(self):
        """Wave 15 L-2/L-3/L-4: exact 1D Diophantine overlap, strict __dlpack_device__, single-call proxy."""
        from contextlib import nullcontext
        from ozaki_amx import linalg as _la
        import random

        self.native.touch()
        fake_ctx = mock.MagicMock()
        fake_ctx.handle = 1
        fake_ctx.workspace_budget = ("performance", 0)
        fake_ctx._packed_token = None
        fake_ctx._lock = lambda: nullcontext()

        # L-2: exact bounded linear Diophantine solver above 4096 elements (stdlib / MockNP)
        MockNP, _ = self._make_mock_numpy()
        m = memoryview(bytearray(4108 * 4107))
        a_disjoint = m[::4108][:4101]
        b_disjoint = m[4106::4107][:4101]
        a_hit = m[::4108][:4107]
        b_hit = m[4106::4107][:4107]
        for patch_np in (None, MockNP):
            with mock.patch.object(_la, "_np", patch_np):
                self.assertFalse(_la._objects_overlap(a_disjoint, b_disjoint))
                self.assertFalse(_la._objects_overlap(b_disjoint, a_disjoint))
                self.assertTrue(_la._objects_overlap(a_hit, b_hit))
                self.assertTrue(_la._objects_overlap(b_hit, a_hit))

        # Fuzz _overlap_1d_exact against brute-force interval intersection
        rng = random.Random(20261226)
        for _ in range(300):
            base_a = rng.randint(0, 60)
            span_a = rng.randint(1, 8)
            st_a = rng.randint(span_a + 1, 50)
            cnt_a = rng.randint(1, 30)
            base_b = rng.randint(0, 60)
            span_b = rng.randint(1, 8)
            st_b = rng.randint(span_b + 1, 50)
            cnt_b = rng.randint(1, 30)
            exact = _la._overlap_1d_exact(base_a, span_a, st_a, cnt_a, base_b, span_b, st_b, cnt_b)
            brute = any(
                base_a + i * st_a < base_b + j * st_b + span_b
                and base_b + j * st_b < base_a + i * st_a + span_a
                for i in range(cnt_a)
                for j in range(cnt_b)
            )
            self.assertEqual(exact, brute)

        # L-3 & L-4 on real NumPy (when installed) + pure-Python device checks always
        class BadDevDLPack:
            def __init__(self, dev):
                self._dev = dev
                self.calls = 0

            def __dlpack_device__(self):
                return self._dev

            def __dlpack__(self, **kwargs):
                self.calls += 1
                raise AssertionError("__dlpack__ must not be called for invalid device")

        for bad_dev in ((True, 0), (1, False), (1, None), (1.0, 0), (1, 0.5), ("1", 0), (1,)):
            obj = BadDevDLPack(bad_dev)
            with self.assertRaises(TypeError):
                _la._check_dlpack_cpu_device(obj)
            self.assertIs(_la._check_dlpack_cpu_device(obj, non_cpu_none=True), _la._UNSET)
            self.assertEqual(obj.calls, 0)

        try:
            import numpy as np  # type: ignore
        except ImportError:
            np = None
        if np is not None and hasattr(np, "from_dlpack"):
            for bad_np_dev in (
                (np.float32(1.75), 0),
                (np.bool_(True), 0),
                (1, np.bool_(False)),
                (1, np.float64(0.0)),
                (1, None),
            ):
                obj = BadDevDLPack(bad_np_dev)
                with self.assertRaises(TypeError):
                    oz.solve(obj, np.ones((2, 1)), ctx=fake_ctx)
                self.assertIsNone(_la._buffer_layout(obj))
                self.assertFalse(_la._objects_overlap(obj, np.ones((2, 2))))
                self.assertEqual(obj.calls, 0)

            # Valid np.integer elements must be accepted
            good_base = 2.0 * np.eye(2, dtype=np.float64)

            class ValidNpIntDev:
                def __init__(self, arr):
                    self._arr = arr
                    self.calls = 0
                    self.dev_calls = 0

                def __dlpack_device__(self):
                    self.dev_calls += 1
                    return (np.int32(1), np.int64(0))

                def __dlpack__(self, **kwargs):
                    self.calls += 1
                    return self._arr.__dlpack__(**kwargs)

            v_obj = ValidNpIntDev(good_base)
            unwrapped = _la._unwrap_dlpack(v_obj)
            self.assertIsInstance(unwrapped, np.ndarray)
            self.assertEqual(v_obj.calls, 1)
            self.assertEqual(v_obj.dev_calls, 1)

            # L-4: **kwargs exporter raising TypeError inside __dlpack__ must only be called ONCE
            class RaisingKwargsDLPack:
                def __init__(self):
                    self.calls = 0

                def __dlpack_device__(self):
                    return (1, 0)

                def __dlpack__(self, **kwargs):
                    self.calls += 1
                    raise TypeError("exporter internal TypeError")

            rk = RaisingKwargsDLPack()
            with self.assertRaisesRegex(TypeError, "exporter internal TypeError"):
                oz.solve(rk, np.ones((2, 1)), ctx=fake_ctx)
            self.assertEqual(rk.calls, 1)

            rk2 = RaisingKwargsDLPack()
            self.assertIsNone(_la._unwrap_dlpack(rk2, non_cpu_none=True))
            self.assertEqual(rk2.calls, 1)

            # @functools.wraps exporters must bind against the wrapper's real signature (follow_wrapped=False)
            import functools

            def _tmpl_with_kwargs(self, **kwargs):
                pass

            class WrappedNoKwargsDLPack:
                def __init__(self, arr):
                    self._arr = arr
                    self.calls = 0

                def __dlpack_device__(self):
                    return (1, 0)

                @functools.wraps(_tmpl_with_kwargs)
                def __dlpack__(self):
                    self.calls += 1
                    return self._arr.__dlpack__()

            wnk = WrappedNoKwargsDLPack(good_base)
            out_wnk = _la._unwrap_dlpack(wnk)
            self.assertIsInstance(out_wnk, np.ndarray)
            self.assertEqual(wnk.calls, 1)

            # Transparent @functools.wraps decorator wrapping legacy __dlpack__(self, stream=None)
            def _transparent_dec(fn):
                @functools.wraps(fn)
                def wrapper(self, *args, **kwargs):
                    return fn(self, *args, **kwargs)
                return wrapper

            class TransparentDecoratedDLPack:
                def __init__(self, arr):
                    self._arr = arr
                    self.calls = 0

                def __dlpack_device__(self):
                    return (1, 0)

                @_transparent_dec
                def __dlpack__(self, stream=None):
                    self.calls += 1
                    return self._arr.__dlpack__(stream=stream)

            td = TransparentDecoratedDLPack(good_base)
            out_td = _la._unwrap_dlpack(td)
            self.assertIsInstance(out_td, np.ndarray)
            self.assertEqual(td.calls, 1)

            def _tmpl_no_kwargs(self):
                pass

            class WrappedWithKwargsDLPack:
                def __init__(self):
                    self.calls = 0
                    self.seen_kwargs = None

                def __dlpack_device__(self):
                    return (1, 0)

                @functools.wraps(_tmpl_no_kwargs)
                def __dlpack__(self, **kwargs):
                    self.calls += 1
                    self.seen_kwargs = dict(kwargs)
                    raise TypeError("wrapped kwargs internal error")

            wwk = WrappedWithKwargsDLPack()
            with self.assertRaisesRegex(TypeError, "wrapped kwargs internal error"):
                _la._unwrap_dlpack(wwk)
            self.assertEqual(wwk.calls, 1)
            self.assertIsNotNone(wwk.seen_kwargs)

            # Wave 17 M3: @functools.wraps(legacy) extending signature with max_version on readonly array
            ro_arr = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float64)
            ro_arr.setflags(write=False)

            def _legacy_sig(self, stream=None):
                return self._arr.__dlpack__(stream=stream)

            class ExtendedWrappedDLPack:
                def __init__(self, arr):
                    self._arr = arr
                    self.calls = 0

                def __dlpack_device__(self):
                    return (1, 0)

                @functools.wraps(_legacy_sig)
                def __dlpack__(self, stream=None, *, max_version=None, **kw):
                    self.calls += 1
                    return self._arr.__dlpack__(stream=stream, max_version=max_version, **kw)

            ew = ExtendedWrappedDLPack(ro_arr)
            # Proxy must keep outer extended signature unconditionally across all NumPy versions.
            self.assertIsNone(_la._SingleCallDLPackProxy(ew)._inner_sig)
            supports_versioned_ro = False
            try:
                ro_arr.__dlpack__(max_version=(1, 0))
                supports_versioned_ro = True
            except (TypeError, BufferError):
                supports_versioned_ro = False
            if supports_versioned_ro:
                out_ew = _la._unwrap_dlpack(ew)
                self.assertIsInstance(out_ew, np.ndarray)
                self.assertEqual(ew.calls, 1)
                self.assertTrue(np.shares_memory(out_ew, ro_arr))

            # Wave 17 M4: no-signature exporter raising internal TypeError mentioning 'keyword argument'
            class NoSigFailDLPack:
                def __init__(self):
                    self.calls = 0

                def __dlpack_device__(self):
                    return (1, 0)

                def __dlpack__(self, *args, **kwargs):
                    self.calls += 1
                    raise TypeError("internal keyword argument failure")

            nsf = NoSigFailDLPack()
            proxy = _la._SingleCallDLPackProxyWithDevice(nsf, (1, 0))
            proxy._sig = None
            with self.assertRaisesRegex(TypeError, "internal keyword argument failure"):
                np.from_dlpack(proxy)
            self.assertEqual(nsf.calls, 1)

            # Real CPython C-level PyArg_ParseTupleAndKeywords 'takes at most 2 keyword arguments (3 given)'
            # (tb_next is None) resets _called cleanly so legacy retry succeeds.
            class _FakeCExtObj:
                __dlpack__ = "".split

            proxy_l = _la._SingleCallDLPackProxyWithDevice(_FakeCExtObj(), (1, 0))
            proxy_l._sig = None
            with self.assertRaisesRegex(TypeError, "takes at most 2 keyword arguments"):
                proxy_l.__dlpack__(dl_device=None, copy=None, max_version=(1, 0))
            self.assertFalse(proxy_l._called)
            self.assertEqual(proxy_l.__dlpack__(), [])
            self.assertTrue(proxy_l._called)

        # Iterative _min_t_mod_interval handles deep Euclidean chains (Fibonacci strides) without RecursionError
        fib = [1, 2]
        while len(fib) < 1200:
            fib.append(fib[-1] + fib[-2])
        self.assertFalse(_la._overlap_1d_exact(0, 1, fib[-1], 1000, fib[-2] - 1, 1, fib[-2], 1000))
        self.assertTrue(_la._overlap_1d_exact(0, 1, fib[-1], 1000, fib[-1] - fib[-2], 1, fib[-2], 1000))

        # Exact 2D strided disjointness when inner axis expands to small offset count or matches outer stride
        self.assertFalse(_la._strided_layouts_overlap((0, (5000, 2), (33, 10), 1), (1, (5000, 2), (33, 10), 1)))
        self.assertTrue(_la._strided_layouts_overlap((0, (5000, 2), (33, 10), 1), (10, (5000, 2), (33, 10), 1)))
        # Wave 16 L2: matching outer stride with >256 inner pairs & padded BufferMatrix vs padding-only view
        self.assertFalse(_la._strided_layouts_overlap((0, (242, 17), (69, 2), 1), (1, (242, 17), (69, 2), 1)))
        self.assertTrue(_la._strided_layouts_overlap((0, (242, 17), (69, 2), 1), (2, (242, 17), (69, 2), 1)))
        self.assertFalse(_la._strided_layouts_overlap((0, (250, 20), (320, 8), 8), (160, (250, 20), (320, 8), 8)))
        self.assertTrue(_la._strided_layouts_overlap((0, (250, 20), (320, 8), 8), (152, (250, 20), (320, 8), 8)))
        # Wave 17 L2: equal outer stride with disjoint modulo-s_out residues
        self.assertFalse(_la._strided_layouts_overlap((0, (241, 17), (48, 47), 1), (20, (241, 17), (48, 47), 1)))
        self.assertTrue(_la._strided_layouts_overlap((0, (241, 17), (48, 47), 1), (47, (241, 17), (48, 47), 1)))

        # Reject custom __index__ returning bool (e.g. Python 3.9)
        class BoolIndex:
            def __index__(self):
                return True

        import operator as _op
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            if isinstance(_op.index(BoolIndex()), bool):
                with self.assertRaises(TypeError):
                    _la._strict_int_index(BoolIndex())
            else:
                self.assertIs(type(_la._strict_int_index(BoolIndex())), int)


if __name__ == "__main__":
    main()
