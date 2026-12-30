"""ctypes bindings to the core and the native or hybrid solver."""

from __future__ import annotations

import ctypes
import os
import threading
from pathlib import Path
from typing import Optional

# ============================================================================
# Constants matching src/ozaki_{amx,blas,zgemm,mxp}.h
# ============================================================================

OZAKI_NO_TRANS = 0
OZAKI_TRANS = 1

OZAKI_NUMA_AUTO = 0
OZAKI_NUMA_SINGLE = 1
OZAKI_NUMA_DUAL = 2

OZAKI_DUAL_B_SPLIT = 0
OZAKI_DUAL_B_DUP = 1

OZAKI_WS_PERFORMANCE = 0
OZAKI_WS_BALANCED = 1
OZAKI_WS_COMPACT = 2
OZAKI_WS_MINIMUM = 3
OZAKI_ERR_WORKSPACE = -3

OZAKI_ROW_MAJOR = 101
OZAKI_COL_MAJOR = 102
OZAKI_CBLAS_NO_TRANS = 111
OZAKI_CBLAS_TRANS = 112
OZAKI_CONJ_TRANS = 113

OZAKI_ZGEMM_ALGO_AUTO = 0
OZAKI_ZGEMM_ALGO_2M = 1
OZAKI_ZGEMM_ALGO_4M = 2

OZAKI_MXP_PREC_AUTO = 0
OZAKI_MXP_PREC_BF16 = 2
OZAKI_MXP_PREC_FP32 = 3
OZAKI_MXP_PREC_STAGE2_ONLY = 4
OZAKI_MXP_PREC_STAGE3_ONLY = 5

OZAKI_MXP_ESCALATE_NONE = 0
OZAKI_MXP_ESCALATE_RANGE_PREFLIGHT = 1
OZAKI_MXP_ESCALATE_FACTOR_GUARD = 2
OZAKI_MXP_ESCALATE_KRYLOV_NONCONVERGED = 3
OZAKI_MXP_ESCALATE_NON_SPD_RETRY = 4
OZAKI_MXP_ESCALATE_FORCED = 5


# ============================================================================
# C Struct Layouts (verified bit-for-bit against C11 headers)
# ============================================================================

class OzakiAmxConfig(ctypes.Structure):
    _fields_ = [
        ("mc", ctypes.c_int),
        ("nc", ctypes.c_int),
        ("kc", ctypes.c_int),
        ("stream_b", ctypes.c_int),
    ]


class OzakiWorkspace(ctypes.Structure):
    _fields_ = [
        ("mode", ctypes.c_int),
        ("max_bytes", ctypes.c_size_t),
        ("m_tile", ctypes.c_int),
        ("n_tile", ctypes.c_int),
        ("required_bytes", ctypes.c_size_t),
        ("retained_bytes", ctypes.c_size_t),
    ]


class OzakiBlasMemoryStats(ctypes.Structure):
    _fields_ = [
        ("plan_bytes", ctypes.c_size_t),
        ("worker_scratch_bytes", ctypes.c_size_t),
        ("zgemm_bytes", ctypes.c_size_t),
        ("total_retained_bytes", ctypes.c_size_t),
    ]


class OzakiAmxProfile(ctypes.Structure):
    _fields_ = [
        ("scale_a_ms", ctypes.c_double),
        ("encode_pack_a_ms", ctypes.c_double),
        ("scale_b_ms", ctypes.c_double),
        ("encode_pack_b_ms", ctypes.c_double),
        ("amx_gemm_mod_ms", ctypes.c_double),
        ("ifma_crt_ms", ctypes.c_double),
        ("total_ms", ctypes.c_double),
    ]


class OzakiComplex64(ctypes.Structure):
    _fields_ = [
        ("re", ctypes.c_double),
        ("im", ctypes.c_double),
    ]


class OzakiZgemmOptions(ctypes.Structure):
    _fields_ = [
        ("s", ctypes.c_int),
        ("algo", ctypes.c_int),
        ("imbalance_delta_bits", ctypes.c_int),
        ("dual_b_mode", ctypes.c_int),
    ]


class OzakiZgemmInfo(ctypes.Structure):
    _fields_ = [
        ("total_ms", ctypes.c_double),
        ("enc_a_ms", ctypes.c_double),
        ("scale_b_ms", ctypes.c_double),
        ("enc_b_ms", ctypes.c_double),
        ("amx_ms", ctypes.c_double),
        ("crt_ms", ctypes.c_double),
        ("amx_tops", ctypes.c_double),
        ("actual_s", ctypes.c_int),
        ("actual_algo", ctypes.c_int),
        ("fell_back_imbalance", ctypes.c_int),
    ]


class OzakiMxpOptions(ctypes.Structure):
    _fields_ = [
        ("stage1_prec", ctypes.c_int),
        ("stage2_s", ctypes.c_int),
        ("stage3_s", ctypes.c_int),
        ("max_krylov_iters", ctypes.c_int),
        ("max_stage2_iters", ctypes.c_int),
        ("nb", ctypes.c_int),
        ("nb_stage2", ctypes.c_int),
        ("nb_stage3", ctypes.c_int),
        ("disable_stage1", ctypes.c_int),
        ("disable_stage2", ctypes.c_int),
        ("target_hpl_err", ctypes.c_double),
    ]


class OzakiMxpInfo(ctypes.Structure):
    _fields_ = [
        ("total_ms", ctypes.c_double),
        ("stage1_factor_ms", ctypes.c_double),
        ("stage1_krylov_ms", ctypes.c_double),
        ("stage2_ms", ctypes.c_double),
        ("stage3_ms", ctypes.c_double),
        ("final_hpl_err", ctypes.c_double),
        ("trailing_ms", ctypes.c_double),
        ("panel_ms", ctypes.c_double),
        ("trsm_ms", ctypes.c_double),
        ("swap_ms", ctypes.c_double),
        ("cvt_bf16_ms", ctypes.c_double),
        ("krylov_iters", ctypes.c_int),
        ("stage2_iters", ctypes.c_int),
        ("stage_used", ctypes.c_int),
        ("stage1_prec_used", ctypes.c_int),
        ("escalated_1_to_2", ctypes.c_int),
        ("escalated_2_to_3", ctypes.c_int),
        ("escalate_reason", ctypes.c_int),
    ]


# ============================================================================
# Shared Library Discovery & Binding
# ============================================================================

_CORE_LIB: Optional[ctypes.CDLL] = None
_MXP_LIB: Optional[ctypes.CDLL] = None
_LIB_LOCK = threading.RLock()


def _reset_lib_lock_after_fork() -> None:
    global _LIB_LOCK
    _LIB_LOCK = threading.RLock()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_reset_lib_lock_after_fork)


def _candidate_paths(filename: str) -> list[Path]:
    paths: list[Path] = []
    env_dir = os.environ.get("OZAKI_LIB_DIR")
    if env_dir:
        paths.append(Path(env_dir) / filename)

    pkg_dir = Path(__file__).resolve().parent
    paths.append(pkg_dir / filename)
    paths.append(pkg_dir / "lib" / filename)

    # Repo layout: <repo>/python/ozaki_amx/_native.py -> <repo>/build/<filename>
    if len(pkg_dir.parents) >= 2:
        paths.append(pkg_dir.parents[1] / "build" / filename)

    paths.append(Path.cwd() / "build" / filename)
    return paths


def _open_cdll(filename: str) -> ctypes.CDLL:
    searched = []
    for p in _candidate_paths(filename):
        searched.append(str(p))
        if p.is_file():
            return ctypes.CDLL(str(p.absolute()))
    try:
        return ctypes.CDLL(filename)
    except OSError as exc:
        raise OSError(
            f"Could not locate {filename}. Searched: {searched} and system loader path. "
            "Run `make production` or set OZAKI_LIB_DIR."
        ) from exc


def _bind_core_symbols(lib: ctypes.CDLL) -> None:
    lib.ozaki_amx_request_perm.argtypes = []
    lib.ozaki_amx_request_perm.restype = ctypes.c_int

    lib.ozaki_blas_ctx_create.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int
    ]
    lib.ozaki_blas_ctx_create.restype = ctypes.c_void_p

    lib.ozaki_blas_ctx_destroy.argtypes = [ctypes.c_void_p]
    lib.ozaki_blas_ctx_destroy.restype = None

    lib.ozaki_blas_ctx_trim.argtypes = [ctypes.c_void_p]
    lib.ozaki_blas_ctx_trim.restype = None

    lib.ozaki_blas_ctx_set_tile_cap.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
    lib.ozaki_blas_ctx_set_tile_cap.restype = None

    lib.ozaki_blas_ctx_set_dual_b_mode.argtypes = [ctypes.c_void_p, ctypes.c_int]
    lib.ozaki_blas_ctx_set_dual_b_mode.restype = None

    lib.ozaki_blas_ctx_num_threads.argtypes = [ctypes.c_void_p]
    lib.ozaki_blas_ctx_num_threads.restype = ctypes.c_int

    lib.ozaki_blas_ctx_num_sockets.argtypes = [ctypes.c_void_p]
    lib.ozaki_blas_ctx_num_sockets.restype = ctypes.c_int

    lib.ozaki_blas_ctx_threads_sock0.argtypes = [ctypes.c_void_p]
    lib.ozaki_blas_ctx_threads_sock0.restype = ctypes.c_int

    lib.ozaki_blas_ctx_threads_sock1.argtypes = [ctypes.c_void_p]
    lib.ozaki_blas_ctx_threads_sock1.restype = ctypes.c_int

    lib.ozaki_blas_ctx_workspace_bytes.argtypes = [ctypes.c_void_p]
    lib.ozaki_blas_ctx_workspace_bytes.restype = ctypes.c_size_t

    lib.ozaki_numa_dgemm_ex.argtypes = [
        ctypes.c_void_p,                    # ctx
        ctypes.c_int, ctypes.c_int,         # trans_a, trans_b
        ctypes.c_int, ctypes.c_int, ctypes.c_int,  # M, N, K
        ctypes.c_double,                    # alpha
        ctypes.c_void_p, ctypes.c_int,      # A, lda
        ctypes.c_void_p, ctypes.c_int,      # B, ldb
        ctypes.c_double,                    # beta
        ctypes.c_void_p, ctypes.c_int,      # C, ldc
        ctypes.c_int,                       # s
        ctypes.POINTER(OzakiAmxConfig),     # cfg_override
        ctypes.POINTER(OzakiAmxProfile),    # prof
    ]
    lib.ozaki_numa_dgemm_ex.restype = ctypes.c_int
    if hasattr(lib, "ozaki_numa_dgemm_workspace"):
        lib.ozaki_numa_dgemm_workspace.argtypes = [
            *lib.ozaki_numa_dgemm_ex.argtypes[:-2], ctypes.POINTER(OzakiWorkspace),
            ctypes.POINTER(OzakiAmxProfile),
        ]
        lib.ozaki_numa_dgemm_workspace.restype = ctypes.c_int
        lib.ozaki_blas_ctx_plan_bytes.argtypes = [ctypes.c_void_p]
        lib.ozaki_blas_ctx_plan_bytes.restype = ctypes.c_size_t
    if hasattr(lib, "ozaki_blas_ctx_memory_stats"):
        lib.ozaki_blas_ctx_memory_stats.argtypes = [
            ctypes.c_void_p, ctypes.POINTER(OzakiBlasMemoryStats),
        ]
        lib.ozaki_blas_ctx_memory_stats.restype = ctypes.c_int
    if hasattr(lib, "ozaki_blas_ctx_memory_stats_ex"):
        lib.ozaki_blas_ctx_memory_stats_ex.argtypes = [
            *lib.ozaki_blas_ctx_memory_stats.argtypes,
            ctypes.POINTER(ctypes.c_size_t), ctypes.POINTER(ctypes.c_size_t),
        ]
        lib.ozaki_blas_ctx_memory_stats_ex.restype = ctypes.c_int
    if hasattr(lib, "ozaki_workspace_last_required_bytes"):
        lib.ozaki_workspace_last_required_bytes.argtypes = []
        lib.ozaki_workspace_last_required_bytes.restype = ctypes.c_size_t
    if hasattr(lib, "ozaki_blas_ctx_set_workspace_budget"):
        lib.ozaki_blas_ctx_set_workspace_budget.argtypes = [
            ctypes.c_void_p, ctypes.c_int, ctypes.c_size_t,
        ]
        lib.ozaki_blas_ctx_set_workspace_budget.restype = ctypes.c_int
        lib.ozaki_blas_ctx_get_workspace_budget.argtypes = [
            ctypes.c_void_p, ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_size_t),
        ]
        lib.ozaki_blas_ctx_get_workspace_budget.restype = ctypes.c_int
    if hasattr(lib, "ozaki_avx512_trim_workspace"):
        lib.ozaki_avx512_trim_workspace.argtypes = []
        lib.ozaki_avx512_trim_workspace.restype = None
    if hasattr(lib, "ozaki_avx512_workspace_bytes"):
        lib.ozaki_avx512_workspace_bytes.argtypes = []
        lib.ozaki_avx512_workspace_bytes.restype = ctypes.c_size_t

    lib.ozaki_numa_prepack_b.argtypes = [
        ctypes.c_void_p,                    # ctx
        ctypes.c_int,                       # trans_b
        ctypes.c_int, ctypes.c_int,         # K, N
        ctypes.c_void_p, ctypes.c_int,      # B, ldb
        ctypes.c_int,                       # s
        ctypes.POINTER(OzakiAmxConfig),     # cfg_override
    ]
    lib.ozaki_numa_prepack_b.restype = ctypes.c_int

    lib.ozaki_numa_dgemm_prepacked_b.argtypes = [
        ctypes.c_void_p,                    # ctx
        ctypes.c_int,                       # trans_a
        ctypes.c_int, ctypes.c_int, ctypes.c_int,  # M, N, K
        ctypes.c_double,                    # alpha
        ctypes.c_void_p, ctypes.c_int,      # A, lda
        ctypes.c_double,                    # beta
        ctypes.c_void_p, ctypes.c_int,      # C, ldc
        ctypes.c_int,                       # s
        ctypes.POINTER(OzakiAmxConfig),     # cfg_override
        ctypes.POINTER(OzakiAmxProfile),    # prof
    ]
    lib.ozaki_numa_dgemm_prepacked_b.restype = ctypes.c_int

    lib.ozaki_numa_dsyrk_lower.argtypes = [
        ctypes.c_void_p,                    # ctx
        ctypes.c_int, ctypes.c_int,         # N, K
        ctypes.c_double,                    # alpha
        ctypes.c_void_p, ctypes.c_int,      # A, lda
        ctypes.c_double,                    # beta
        ctypes.c_void_p, ctypes.c_int,      # C, ldc
        ctypes.c_int,                       # s
        ctypes.POINTER(OzakiAmxProfile),    # prof
    ]
    lib.ozaki_numa_dsyrk_lower.restype = ctypes.c_int
    if hasattr(lib, "ozaki_numa_dsyrk_lower_workspace"):
        lib.ozaki_numa_dsyrk_lower_workspace.argtypes = [
            *lib.ozaki_numa_dsyrk_lower.argtypes[:-1],
            ctypes.POINTER(OzakiWorkspace),
            ctypes.POINTER(OzakiAmxProfile),
        ]
        lib.ozaki_numa_dsyrk_lower_workspace.restype = ctypes.c_int

    lib.ozaki_zgemm_options_init.argtypes = [ctypes.POINTER(OzakiZgemmOptions)]
    lib.ozaki_zgemm_options_init.restype = None

    lib.ozaki_blas_zgemm.argtypes = [
        ctypes.c_void_p,                    # ctx
        ctypes.c_int, ctypes.c_int, ctypes.c_int,  # order, trans_a, trans_b
        ctypes.c_int, ctypes.c_int, ctypes.c_int,  # M, N, K
        OzakiComplex64,                     # alpha
        ctypes.c_void_p, ctypes.c_int,      # A, lda
        ctypes.c_void_p, ctypes.c_int,      # B, ldb
        OzakiComplex64,                     # beta
        ctypes.c_void_p, ctypes.c_int,      # C, ldc
        ctypes.POINTER(OzakiZgemmOptions),  # opts
        ctypes.POINTER(OzakiZgemmInfo),     # info
    ]
    lib.ozaki_blas_zgemm.restype = ctypes.c_int
    if hasattr(lib, "ozaki_blas_zgemm_workspace"):
        lib.ozaki_blas_zgemm_workspace.argtypes = [
            *lib.ozaki_blas_zgemm.argtypes[:-1],
            ctypes.POINTER(OzakiWorkspace),
            ctypes.POINTER(OzakiZgemmInfo),
        ]
        lib.ozaki_blas_zgemm_workspace.restype = ctypes.c_int


def _bind_mxp_symbols(lib: ctypes.CDLL) -> None:
    lib.ozaki_mxp_options_init.argtypes = [ctypes.POINTER(OzakiMxpOptions)]
    lib.ozaki_mxp_options_init.restype = None

    lib.ozaki_mxp_trim_workspace.argtypes = []
    lib.ozaki_mxp_trim_workspace.restype = None
    if hasattr(lib, "ozaki_mxp_factor_cache_bytes"):
        lib.ozaki_mxp_factor_cache_bytes.argtypes = []
        lib.ozaki_mxp_factor_cache_bytes.restype = ctypes.c_size_t

    lib.ozaki_mxp_hpl_error_general.argtypes = [
        ctypes.c_int, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_int,
    ]
    lib.ozaki_mxp_hpl_error_general.restype = ctypes.c_double

    lib.ozaki_mxp_hpl_error_sym_lower.argtypes = [
        ctypes.c_int, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_int,
    ]
    lib.ozaki_mxp_hpl_error_sym_lower.restype = ctypes.c_double

    lib.ozaki_dgesv_mxp.argtypes = [
        ctypes.c_void_p,                    # ctx (may be NULL)
        ctypes.c_int, ctypes.c_int,         # N, nrhs
        ctypes.c_void_p, ctypes.c_int,      # A, lda
        ctypes.c_void_p, ctypes.c_int,      # B, ldb
        ctypes.POINTER(OzakiMxpOptions),    # opts
        ctypes.POINTER(OzakiMxpInfo),       # out_info
    ]
    lib.ozaki_dgesv_mxp.restype = ctypes.c_int

    lib.ozaki_dposv_mxp.argtypes = [
        ctypes.c_void_p,                    # ctx (may be NULL)
        ctypes.c_int, ctypes.c_int,         # N, nrhs
        ctypes.c_void_p, ctypes.c_int,      # A, lda
        ctypes.c_void_p, ctypes.c_int,      # B, ldb
        ctypes.POINTER(OzakiMxpOptions),    # opts
        ctypes.POINTER(OzakiMxpInfo),       # out_info
    ]
    lib.ozaki_dposv_mxp.restype = ctypes.c_int

    if hasattr(lib, "ozaki_dgetrf"):
        lib.ozaki_dgetrf.argtypes = [
            ctypes.c_void_p,                    # ctx (may be NULL)
            ctypes.c_int,                       # N
            ctypes.c_void_p, ctypes.c_int,      # A, lda
            ctypes.c_void_p,                    # ipiv (int[N], 1-based)
            ctypes.POINTER(OzakiMxpOptions),    # opts
            ctypes.POINTER(OzakiMxpInfo),       # out_info
        ]
        lib.ozaki_dgetrf.restype = ctypes.c_int

        lib.ozaki_dgetrs.argtypes = [
            ctypes.c_void_p,                    # ctx (may be NULL)
            ctypes.c_int, ctypes.c_int,         # N, nrhs
            ctypes.c_void_p, ctypes.c_int,      # LU, lda
            ctypes.c_void_p,                    # ipiv (const int[N], 1-based)
            ctypes.c_void_p, ctypes.c_int,      # B, ldb
        ]
        lib.ozaki_dgetrs.restype = ctypes.c_int

        lib.ozaki_dpotrf.argtypes = [
            ctypes.c_void_p,                    # ctx (may be NULL)
            ctypes.c_int,                       # N
            ctypes.c_void_p, ctypes.c_int,      # A, lda
            ctypes.POINTER(OzakiMxpOptions),    # opts
            ctypes.POINTER(OzakiMxpInfo),       # out_info
        ]
        lib.ozaki_dpotrf.restype = ctypes.c_int

        lib.ozaki_dpotrs.argtypes = [
            ctypes.c_void_p,                    # ctx (may be NULL)
            ctypes.c_int, ctypes.c_int,         # N, nrhs
            ctypes.c_void_p, ctypes.c_int,      # L, lda
            ctypes.c_void_p, ctypes.c_int,      # B, ldb
        ]
        lib.ozaki_dpotrs.restype = ctypes.c_int
    if hasattr(lib, "ozaki_bf16_trim_pool"):
        lib.ozaki_bf16_trim_pool.argtypes = []
        lib.ozaki_bf16_trim_pool.restype = None
    if hasattr(lib, "ozaki_bf16_pool_bytes"):
        lib.ozaki_bf16_pool_bytes.argtypes = []
        lib.ozaki_bf16_pool_bytes.restype = ctypes.c_size_t


def load_core() -> ctypes.CDLL:
    """Load libozaki_core.so (cached) and request Linux AMX tile permissions."""
    global _CORE_LIB
    if _CORE_LIB is not None:
        return _CORE_LIB
    with _LIB_LOCK:
        if _CORE_LIB is not None:
            return _CORE_LIB
        lib = _open_cdll("libozaki_core.so")
        _bind_core_symbols(lib)
        rc = lib.ozaki_amx_request_perm()
        if rc != 0:
            raise RuntimeError(f"ozaki_amx_request_perm() failed with code {rc}")
        _CORE_LIB = lib
    return _CORE_LIB


_SOLVERS = {"hybrid": "libozaki_mxp.so", "native": "libozaki_mxp_native.so"}


def _core_directory(core: ctypes.CDLL) -> Path:
    if os.path.isabs(core._name):
        return Path(core._name).parent

    # CDLL keeps the input soname when the system loader finds the core.
    class DlInfo(ctypes.Structure):
        _fields_ = [("filename", ctypes.c_char_p), ("base", ctypes.c_void_p),
                    ("symbol", ctypes.c_char_p), ("address", ctypes.c_void_p)]

    try:
        dladdr = ctypes.CDLL(None).dladdr
    except AttributeError:
        dladdr = ctypes.CDLL("libdl.so.2").dladdr
    dladdr.argtypes = [ctypes.c_void_p, ctypes.POINTER(DlInfo)]
    dladdr.restype = ctypes.c_int
    info = DlInfo()
    if dladdr(core.ozaki_amx_request_perm, ctypes.byref(info)) and info.filename:
        return Path(os.fsdecode(info.filename)).absolute().parent
    raise OSError("Could not determine the loaded core library directory; set OZAKI_LIB_DIR.")


def load_mxp(required: bool = True) -> Optional[ctypes.CDLL]:
    """Prefer the existing hybrid behavior when both solvers are installed."""
    global _MXP_LIB
    with _LIB_LOCK:
        if _MXP_LIB is not None:
            return _MXP_LIB
        backend = os.environ.get("OZAKI_MXP_BACKEND", "auto").strip().lower()
        if backend != "auto" and backend not in _SOLVERS:
            raise ValueError("OZAKI_MXP_BACKEND must be auto, native or hybrid")

        directory = _core_directory(load_core())
        for kind, name in _SOLVERS.items():
            if backend not in ("auto", kind):
                continue
            path = directory / name
            try:
                path.lstat()
            except FileNotFoundError:
                continue
            lib = ctypes.CDLL(str(path))
            _bind_mxp_symbols(lib)
            _MXP_LIB = lib
            return lib
        if required:
            raise OSError(f"No {backend} MXP solver in {directory}. "
                          "Run `make production` for Stage 3 or `make phase35` for hybrid.")
        return None


def is_native_mxp() -> bool:
    return _MXP_LIB is not None and os.path.basename(_MXP_LIB._name) == _SOLVERS["native"]


def is_mxp_loaded() -> bool:
    return _MXP_LIB is not None
