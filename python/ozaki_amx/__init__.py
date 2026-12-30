"""Intel Xeon AMX Ozaki-II FP64 Python package (DGEMM, ZGEMM, DSYRK, LU/Cholesky)."""

from .linalg import (
    BufferMatrix,
    LinAlgError,
    OzakiContext,
    PrepackedB,
    cholesky_solve,
    default_context,
    dgemm,
    dgetrf,
    dgetrs,
    dpotrf,
    dpotrs,
    dsyrk_lower,
    factor_cache_bytes,
    hpl_error,
    patch_scipy,
    solve,
    trim_workspace,
    zgemm,
)

__version__ = "1.0.0"

__all__ = [
    "__version__",
    "BufferMatrix",
    "LinAlgError",
    "OzakiContext",
    "PrepackedB",
    "cholesky_solve",
    "default_context",
    "dgemm",
    "dgetrf",
    "dgetrs",
    "dpotrf",
    "dpotrs",
    "dsyrk_lower",
    "factor_cache_bytes",
    "hpl_error",
    "patch_scipy",
    "solve",
    "trim_workspace",
    "zgemm",
]
