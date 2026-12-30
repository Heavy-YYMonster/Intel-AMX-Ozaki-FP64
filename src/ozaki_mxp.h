#ifndef OZAKI_MXP_H
#define OZAKI_MXP_H

#include "ozaki_blas.h"

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ============================================================================
 * Phase 3.5: Xeon AMX Three-Stage Adaptive Precision Solvers (LU & Cholesky)
 *
 * Strictly additive C11 API (aligned with Metal-Ozaki-FP64 / CANN-Ozaki-FP64):
 *   Stage 1: Native Xeon AMX-BF16 (bf16 x bf16 -> fp32) right-looking blocked
 *            factorization + Carson-Higham true-FP64 FGMRES-IR (LU) / PCG-IR
 *            (Cholesky) with power-of-2 equilibration & strict range guards.
 *   Stage 2: Continuous-precision Ozaki-II IR (default s=10, full FP64 panel +
 *            ozaki_numa_dgemm_ex trailing + FP64 Krylov IR) for wide dynamic
 *            range (1e+-40) or moderate ill-conditioning (kappa ~ 1e6..1e8).
 *   Stage 3: Direct lossless full-precision Ozaki-II (s=16, full FP64 panel +
 *            ozaki_numa_dgemm_ex trailing + optional FP64 IR polish) for
 *            extreme ill-conditioning (kappa >= 1e12) and exact LAPACK info.
 *
 * Guarantees:
 *   - Caller's input matrix A is preserved bit-for-bit untouched.
 *   - ozaki_dposv_mxp NEVER reads the strict upper triangle of A (i < j).
 *   - Output solution X in B targets true-FP64 Netlib HPL backward error <= 0.01
 *     (configurable via target_hpl_err; Netlib pass threshold is < 16.0).
 *   - Exact 1-based LAPACK info > 0 on singular (LU) / non-SPD (Cholesky),
 *     0 on success, < 0 on invalid arguments or fatal error.
 * ============================================================================ */

typedef enum {
    OZAKI_MXP_PREC_AUTO        = 0, /* Auto-select fastest safe Stage 1 precision (AMX-BF16) */
    OZAKI_MXP_PREC_BF16        = 2, /* Xeon AMX-BF16 bf16 x bf16 -> fp32 trailing update */
    OZAKI_MXP_PREC_FP32        = 3, /* FP32 sgemm direct trailing update */
    OZAKI_MXP_PREC_STAGE2_ONLY = 4, /* Skip Stage 1, run Stage 2 (Ozaki-II IR) -> Stage 3 */
    OZAKI_MXP_PREC_STAGE3_ONLY = 5  /* Skip Stage 1 & 2, run Stage 3 (full s=16 FP64) */
} ozaki_mxp_stage1_prec_t;

typedef enum {
    OZAKI_MXP_ESCALATE_NONE                = 0, /* Stage 1 converged directly */
    OZAKI_MXP_ESCALATE_RANGE_PREFLIGHT     = 1, /* Wide dynamic range (>80 bits) or non-finite */
    OZAKI_MXP_ESCALATE_FACTOR_GUARD        = 2, /* Stage 1 LU pivot/growth/finiteness guard tripped */
    OZAKI_MXP_ESCALATE_KRYLOV_NONCONVERGED = 3, /* Stage 1 FGMRES-IR / PCG-IR did not hit target */
    OZAKI_MXP_ESCALATE_NON_SPD_RETRY       = 4, /* Stage 1 Cholesky diag<=0 or PCG p^T q <= 0 */
    OZAKI_MXP_ESCALATE_FORCED              = 5  /* Explicitly forced via options or env */
} ozaki_mxp_escalate_reason_t;

typedef struct {
    int    stage1_prec;       /* ozaki_mxp_stage1_prec_t (default AUTO=0 => AMX-BF16) */
    int    stage2_s;          /* Stage 2 Ozaki-II moduli count (0 => 10; 6..14) */
    int    stage3_s;          /* Stage 3 moduli count (0 => 16, 2..OZAKI_MAX_MODULI) */
    int    max_krylov_iters;  /* Max Stage 1 FGMRES/PCG iterations (0 => 24; 1..64) */
    int    max_stage2_iters;  /* Max Stage 2 IR/Krylov iterations (0 => 8; 1..32) */
    int    nb;                /* Stage 1 block width (0 => adaptive; env OZAKI_MXP_NB) */
    int    nb_stage2;         /* Stage 2 block width (0 => adaptive, e.g. 1024) */
    int    nb_stage3;         /* Stage 3 block width (0 => adaptive, e.g. 1024) */
    int    disable_stage1;    /* 0=enabled (default), 1=skip Stage 1 */
    int    disable_stage2;    /* 0=enabled (default), 1=skip Stage 2 (1->3 direct) */
    double target_hpl_err;    /* Target FP64 HPL backward error (<=0 => 0.01) */
} ozaki_mxp_options_t;

typedef struct {
    double total_ms;
    double stage1_factor_ms;
    double stage1_krylov_ms;
    double stage2_ms;
    double stage3_ms;
    double final_hpl_err;
    double trailing_ms;       /* Total trailing GEMM/SYRK time in winning/attempted stage */
    double panel_ms;          /* Total panel factorization time */
    double trsm_ms;           /* Total TRSM time */
    double swap_ms;           /* Total row-swap (LASWP) time */
    double cvt_bf16_ms;       /* Total FP32 -> BF16 conversion time */
    int    krylov_iters;      /* Stage 1 Krylov iterations executed (max across RHS) */
    int    stage2_iters;      /* Stage 2 IR/Krylov iterations executed (max across RHS) */
    int    stage_used;        /* 1, 2, or 3 (0 if invalid/failed before solving) */
    int    stage1_prec_used;  /* 2=BF16, 3=FP32, 0=skipped */
    int    escalated_1_to_2;  /* 1 if Stage 1 escalated to Stage 2 */
    int    escalated_2_to_3;  /* 1 if Stage 2 (or Stage 1) escalated to Stage 3 */
    int    escalate_reason;   /* ozaki_mxp_escalate_reason_t */
} ozaki_mxp_info_t;

/* Initialize ozaki_mxp_options_t with defaults for the selected solver library.
 * libozaki_mxp_native.so runs Stage 3 for AUTO or STAGE3_ONLY and rejects
 * BF16, FP32, STAGE2_ONLY, and OZAKI_MXP_NATIVE_INTERMEDIATE=0. */
void ozaki_mxp_options_init(ozaki_mxp_options_t *opts);

/* Release the process-wide cached idle MxP hugepage workspace buffers */
void ozaki_mxp_trim_workspace(void);

/* Return total bytes currently retained in the process-wide idle MxP factor/panel cache */
size_t ozaki_mxp_factor_cache_bytes(void);

/* Compute true FP64 Netlib HPL backward error:
 *   R_HPL = max_c ||A*x_c - b_c||_inf / ((||A||_inf * ||x_c||_inf + ||b_c||_inf) * N * eps)
 *   where eps = DBL_EPSILON / 2 = 1.1102230246251565e-16.
 * General version reads full ColMajor A; sym_lower NEVER reads strict upper triangle (i < j). */
double ozaki_mxp_hpl_error_general(
    int N, int nrhs,
    const double *A, int lda,
    const double *X, int ldx,
    const double *B, int ldb);

double ozaki_mxp_hpl_error_sym_lower(
    int N, int nrhs,
    const double *A, int lda,
    const double *X, int ldx,
    const double *B, int ldb);

/* Solve general linear system A * X = B (ColMajor, lda >= N, ldb >= N, nrhs >= 1)
 * using the Three-Stage Adaptive Precision Solver:
 *   Stage 1 (AMX-BF16 + FP64 FGMRES-IR) -> Stage 2 (Ozaki s=10 + IR) -> Stage 3 (Ozaki s=16).
 * Input A is strictly read-only; B is overwritten with FP64 solution X on success.
 * ctx may be NULL (a temporary context is created only if Stage 2/3 is entered).
 * Returns 0 on success, >0 (1-based index of zero pivot) if singular, <0 on error. */
int ozaki_dgesv_mxp(
    ozaki_blas_ctx_t *ctx, int N, int nrhs,
    const double *A, int lda, double *B, int ldb,
    const ozaki_mxp_options_t *opts, ozaki_mxp_info_t *out_info);

/* Solve symmetric positive-definite system A * X = B (ColMajor, lower triangle only,
 * lda >= N, ldb >= N, nrhs >= 1) using the Three-Stage Adaptive Precision Solver:
 *   Stage 1 (AMX-BF16 lower-strip + FP64 PCG-IR) -> Stage 2 (Ozaki s=10 + IR) -> Stage 3 (Ozaki s=16).
 * Input A is strictly read-only and strict upper triangle (i < j) is NEVER read.
 * ctx may be NULL (a temporary context is created only if Stage 2/3 is entered).
 * Returns 0 on success, >0 (1-based leading minor order) if non-SPD, <0 on error. */
int ozaki_dposv_mxp(
    ozaki_blas_ctx_t *ctx, int N, int nrhs,
    const double *A, int lda, double *B, int ldb,
    const ozaki_mxp_options_t *opts, ozaki_mxp_info_t *out_info);

/* In-place full-FP64 (Stage 3) LU factorization with partial pivoting: P*A = L*U
 * (ColMajor, lda >= max(1, N), zero Aw copy). ipiv[0..N-1] stores standard
 * 1-based LAPACK row interchange indices (1 <= ipiv[i] <= N).
 * opts may be NULL (defaults to Stage 3 s=16); out_info may be NULL.
 * Returns 0 on success, >0 (1-based index of first zero pivot) if singular,
 * <0 on invalid arguments or fatal error (without mutating A/ipiv on bad args). */
int ozaki_dgetrf(
    ozaki_blas_ctx_t *ctx, int N, double *A, int lda, int *ipiv,
    const ozaki_mxp_options_t *opts, ozaki_mxp_info_t *out_info);

/* Solve A * X = B in-place on B using LU factors and 1-based ipiv from
 * ozaki_dgetrf (ColMajor, lda >= max(1, N), ldb >= max(1, N), nrhs >= 0).
 * Active B entries must not overlap LU or ipiv.
 * Uses dual-socket BLAS-3 DTRSM for nrhs >= 4 (and AMX offload for large nrhs).
 * Returns 0 on success, <0 on invalid arguments (without mutating B) or error. */
int ozaki_dgetrs(
    ozaki_blas_ctx_t *ctx, int N, int nrhs,
    const double *LU, int lda, const int *ipiv,
    double *B, int ldb);

/* In-place full-FP64 (Stage 3) Lower Cholesky factorization: A = L * L^T
 * (ColMajor, lda >= max(1, N), zero Aw copy). The strict upper triangle (i < j)
 * is NEVER read or written (preserved bit-for-bit, NaN-upper safe).
 * opts may be NULL (defaults to Stage 3 s=16); out_info may be NULL.
 * Returns 0 on success, >0 (1-based leading minor order) if non-SPD,
 * <0 on invalid arguments or fatal error (without mutating A on bad args). */
int ozaki_dpotrf(
    ozaki_blas_ctx_t *ctx, int N, double *A, int lda,
    const ozaki_mxp_options_t *opts, ozaki_mxp_info_t *out_info);

/* Solve A * X = B in-place on B using lower Cholesky factor L from
 * ozaki_dpotrf (ColMajor, lda >= max(1, N), ldb >= max(1, N), nrhs >= 0).
 * Active B entries must not overlap L. Strict upper triangle (i < j) of L
 * is NEVER read (NaN-upper safe).
 * Returns 0 on success, <0 on invalid arguments (without mutating B) or error. */
int ozaki_dpotrs(
    ozaki_blas_ctx_t *ctx, int N, int nrhs,
    const double *L, int lda, double *B, int ldb);

/* Return and reset the count of MKL intermediate BLAS/LAPACK calls made on
 * the calling thread during the most recent Tier 3 (Stage 3 s=16) solve. */
uint64_t ozaki_mxp_last_tier3_mkl_calls(void);
void     ozaki_mxp_reset_tier3_mkl_calls(void);

#ifdef __cplusplus
}
#endif

#endif /* OZAKI_MXP_H */
