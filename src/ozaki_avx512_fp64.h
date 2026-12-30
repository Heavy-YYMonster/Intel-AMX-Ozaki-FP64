#ifndef OZAKI_AVX512_FP64_H
#define OZAKI_AVX512_FP64_H

#include <stddef.h>
#include "ozaki_amx.h"

/*
 * Zero-MKL, Zero-OpenMP Persistent-Thread AVX-512 FP64 BLAS/LAPACK Kernels.
 *
 * Uses ozaki_amx_plan_t worker pools and native AVX-512 .S microkernels.
 * Enum/flag values accept both ozaki_trans_t (0/1) and CBLAS values (101..132).
 */

#ifndef OZAKI_ROW_MAJOR
#define OZAKI_ROW_MAJOR 101
#endif
#ifndef OZAKI_COL_MAJOR
#define OZAKI_COL_MAJOR 102
#endif

#ifndef OZAKI_CBLAS_NO_TRANS
#define OZAKI_CBLAS_NO_TRANS 111
#endif
#ifndef OZAKI_CBLAS_TRANS
#define OZAKI_CBLAS_TRANS 112
#endif
#ifndef OZAKI_CONJ_TRANS
#define OZAKI_CONJ_TRANS 113
#endif

#ifndef OZAKI_UPPER
#define OZAKI_UPPER 121
#endif
#ifndef OZAKI_LOWER
#define OZAKI_LOWER 122
#endif

#ifndef OZAKI_NON_UNIT
#define OZAKI_NON_UNIT 131
#endif
#ifndef OZAKI_UNIT
#define OZAKI_UNIT 132
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* =========================================================================
 * Real FP64 GEMM: C = alpha * op(A) * op(B) + beta * C
 * layout: OZAKI_ROW_MAJOR (101) or OZAKI_COL_MAJOR (102)
 * transa, transb: 0/1 (ozaki_trans_t) or 111/112/113 (CBLAS)
 * When beta == 0.0, C is overwritten without reading prior C contents.
 * ========================================================================= */
int ozaki_avx512_dgemm_plan(ozaki_amx_plan_t *plan,
                            int layout, int transa, int transb,
                            size_t M, size_t N, size_t K,
                            double alpha,
                            const double *A, size_t lda,
                            const double *B, size_t ldb,
                            double beta,
                            double *C, size_t ldc);

int ozaki_avx512_dgemm_dual(ozaki_amx_plan_t *plan0, ozaki_amx_plan_t *plan1,
                            int layout, int transa, int transb,
                            size_t M, size_t N, size_t K,
                            double alpha,
                            const double *A, size_t lda,
                            const double *B, size_t ldb,
                            double beta,
                            double *C, size_t ldc);

/* =========================================================================
 * Complex FP64 GEMM: C = alpha * op(A) * op(B) + beta * C
 * A, B, C point to interleaved (re, im) double pairs (ozaki_complex64_t /
 * double _Complex). transa, transb support NoTrans, Trans, ConjTrans.
 * When beta_re == 0.0 && beta_im == 0.0, C is not read before store.
 * ========================================================================= */
int ozaki_avx512_zgemm_plan(ozaki_amx_plan_t *plan,
                            int layout, int transa, int transb,
                            size_t M, size_t N, size_t K,
                            double alpha_re, double alpha_im,
                            const void *A, size_t lda,
                            const void *B, size_t ldb,
                            double beta_re, double beta_im,
                            void *C, size_t ldc);

int ozaki_avx512_zgemm_dual(ozaki_amx_plan_t *plan0, ozaki_amx_plan_t *plan1,
                            int layout, int transa, int transb,
                            size_t M, size_t N, size_t K,
                            double alpha_re, double alpha_im,
                            const void *A, size_t lda,
                            const void *B, size_t ldb,
                            double beta_re, double beta_im,
                            void *C, size_t ldc);

/* =========================================================================
 * ColMajor Triangular Solve (TRSM)
 *
 * 1) Left Lower Unit:     solve L * X = alpha * B (strict lower i > j read)
 * 2) Left Lower NonUnit:  solve L * X = alpha * B (strictly lower i >= j read)
 * 3) Left Upper NonUnit:  solve U * X = alpha * B (strictly upper i <= j read)
 * 4) Left Lower Trans:    solve L^T * X = alpha * B (strictly lower i >= j read)
 * 5) Right Lower Trans:   solve X * L^T = alpha * B (strictly lower i >= j read)
 * All lower variants NEVER read the strict upper triangle (i < j).
 * ========================================================================= */
int ozaki_avx512_dtrsm_left_lower_unit_plan(ozaki_amx_plan_t *plan,
                                            size_t M, size_t N,
                                            double alpha,
                                            const double *A, size_t lda,
                                            double *B, size_t ldb);

int ozaki_avx512_dtrsm_left_lower_unit_dual(ozaki_amx_plan_t *plan0,
                                            ozaki_amx_plan_t *plan1,
                                            size_t M, size_t N,
                                            double alpha,
                                            const double *A, size_t lda,
                                            double *B, size_t ldb);

int ozaki_avx512_dtrsm_left_lower_nonunit_plan(ozaki_amx_plan_t *plan,
                                               size_t M, size_t N,
                                               double alpha,
                                               const double *A, size_t lda,
                                               double *B, size_t ldb);

int ozaki_avx512_dtrsm_left_lower_nonunit_dual(ozaki_amx_plan_t *plan0,
                                               ozaki_amx_plan_t *plan1,
                                               size_t M, size_t N,
                                               double alpha,
                                               const double *A, size_t lda,
                                               double *B, size_t ldb);

int ozaki_avx512_dtrsm_left_upper_nonunit_plan(ozaki_amx_plan_t *plan,
                                               size_t M, size_t N,
                                               double alpha,
                                               const double *A, size_t lda,
                                               double *B, size_t ldb);

int ozaki_avx512_dtrsm_left_upper_nonunit_dual(ozaki_amx_plan_t *plan0,
                                               ozaki_amx_plan_t *plan1,
                                               size_t M, size_t N,
                                               double alpha,
                                               const double *A, size_t lda,
                                               double *B, size_t ldb);

int ozaki_avx512_dtrsm_left_lower_trans_plan(ozaki_amx_plan_t *plan,
                                             size_t M, size_t N,
                                             double alpha,
                                             const double *A, size_t lda,
                                             double *B, size_t ldb);

int ozaki_avx512_dtrsm_left_lower_trans_dual(ozaki_amx_plan_t *plan0,
                                             ozaki_amx_plan_t *plan1,
                                             size_t M, size_t N,
                                             double alpha,
                                             const double *A, size_t lda,
                                             double *B, size_t ldb);

int ozaki_avx512_dtrsm_right_lower_trans_plan(ozaki_amx_plan_t *plan,
                                              size_t M, size_t N,
                                              double alpha,
                                              const double *A, size_t lda,
                                              double *B, size_t ldb);

int ozaki_avx512_dtrsm_right_lower_trans_dual(ozaki_amx_plan_t *plan0,
                                              ozaki_amx_plan_t *plan1,
                                              size_t M, size_t N,
                                              double alpha,
                                              const double *A, size_t lda,
                                              double *B, size_t ldb);

/* =========================================================================
 * ColMajor Symmetric Matrix-Matrix Multiply (Left, Lower):
 *   C = alpha * A * B + beta * C
 * A is M x M ColMajor symmetric; strictly reads lower triangle i >= j
 * (strict upper triangle i < j is NEVER read). B and C are M x N ColMajor.
 * When beta == 0.0, C is overwritten without reading prior C contents.
 * ========================================================================= */
int ozaki_avx512_dsymm_lower_plan(ozaki_amx_plan_t *plan,
                                  size_t M, size_t N,
                                  double alpha,
                                  const double *A, size_t lda,
                                  const double *B, size_t ldb,
                                  double beta,
                                  double *C, size_t ldc);

int ozaki_avx512_dsymm_lower_dual(ozaki_amx_plan_t *plan0,
                                  ozaki_amx_plan_t *plan1,
                                  size_t M, size_t N,
                                  double alpha,
                                  const double *A, size_t lda,
                                  const double *B, size_t ldb,
                                  double beta,
                                  double *C, size_t ldc);

/* =========================================================================
 * ColMajor Symmetric Rank-K Update (Lower):
 *   C = alpha * A * A^T + beta * C   (trans = NoTrans, A is N x K)
 *   C = alpha * A^T * A + beta * C   (trans = Trans,   A is K x N)
 * Strictly updates lower triangle i >= j of C; upper triangle i < j is
 * NEVER read or written.
 * ========================================================================= */
int ozaki_avx512_dsyrk_lower_plan(ozaki_amx_plan_t *plan,
                                  int trans,
                                  size_t N, size_t K,
                                  double alpha,
                                  const double *A, size_t lda,
                                  double beta,
                                  double *C, size_t ldc);

int ozaki_avx512_dsyrk_lower_dual(ozaki_amx_plan_t *plan0,
                                  ozaki_amx_plan_t *plan1,
                                  int trans,
                                  size_t N, size_t K,
                                  double alpha,
                                  const double *A, size_t lda,
                                  double beta,
                                  double *C, size_t ldc);

/* =========================================================================
 * Level-2 BLAS (Persistent-Thread Parallel)
 *
 * dgemv: y = alpha * op(A) * x + beta * y
 * dsymv: ColMajor y = alpha * A * x + beta * y (reads strictly requested
 *        uplo triangle of A; never reads opposite triangle).
 * ========================================================================= */
int ozaki_avx512_dgemv_plan(ozaki_amx_plan_t *plan,
                            int layout, int trans,
                            size_t M, size_t N,
                            double alpha,
                            const double *A, size_t lda,
                            const double *x, ptrdiff_t incx,
                            double beta,
                            double *y, ptrdiff_t incy);

int ozaki_avx512_dsymv_plan(ozaki_amx_plan_t *plan,
                            int uplo, size_t N,
                            double alpha,
                            const double *A, size_t lda,
                            const double *x, ptrdiff_t incx,
                            double beta,
                            double *y, ptrdiff_t incy);

/* =========================================================================
 * ColMajor LAPACK Panel Factorization, Row Pivoting & Blocked TRSV
 *
 * panel_getf2_plan: P * A = L * U on M x N ColMajor panel, 1-based ipiv.
 *   Returns 0 on success, 1-based info > 0 on first zero/non-finite pivot,
 *   or < 0 on invalid parameters. Single plan wakeup with spin barrier.
 * panel_potf2: single-thread cache-blocked Cholesky A = L * L^T (strictly
 *   lower triangle i >= j read/written). Returns 0 or 1-based info > 0.
 * panel_potrf_plan: multi-thread persistent-pool Cholesky A = L * L^T
 *   (strictly lower triangle i >= j read/written). Returns 0 or info > 0.
 * dlaswp_plan: parallel ColMajor row swap matching Netlib DLASWP
 *   (1-based k1 <= k2, 1-based ipiv values, nonzero incx).
 * dtrsv_blocked_plan: ColMajor op(A) * x = b blocked solve inside ONE
 *   plan_run_parallel call with atomic spin barrier (blk_size == 0 -> 512).
 *   Strictly reads requested uplo triangle (Unit skips diagonal read).
 * ========================================================================= */
int ozaki_avx512_panel_getf2_plan(ozaki_amx_plan_t *plan,
                                  size_t M, size_t N,
                                  double *A, size_t lda,
                                  int *ipiv);

int ozaki_avx512_panel_potf2(size_t N, double *A, size_t lda);

int ozaki_avx512_panel_potrf_plan(ozaki_amx_plan_t *plan,
                                  size_t N, double *A, size_t lda);

int ozaki_avx512_dlaswp_plan(ozaki_amx_plan_t *plan,
                             size_t N,
                             double *A, size_t lda,
                             size_t k1, size_t k2,
                             const int *ipiv, int incx);

int ozaki_avx512_dlaswp_dual(ozaki_amx_plan_t *plan0,
                             ozaki_amx_plan_t *plan1,
                             size_t N,
                             double *A, size_t lda,
                             size_t k1, size_t k2,
                             const int *ipiv, int incx);

int ozaki_avx512_dtrsv_blocked_plan(ozaki_amx_plan_t *plan,
                                    int uplo, int trans, int diag,
                                    size_t N,
                                    const double *A, size_t lda,
                                    double *x, ptrdiff_t incx,
                                    size_t blk_size);

#ifdef __cplusplus
}
#endif

#endif /* OZAKI_AVX512_FP64_H */
