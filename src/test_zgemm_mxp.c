#define _GNU_SOURCE
#if defined(__clang__)
#pragma STDC FP_CONTRACT OFF
#endif

/*
 * Phase 3.5 Comprehensive Verification Suite:
 *   1. ZGEMM 2M (s=17, 18) & 4M (s=16): 9 transpose combos x Row/ColMajor x
 *      complex alpha/beta x odd strided shapes vs exact __float128 complex & MKL
 *   2. ZGEMM 2M -> 4M auto-imbalance fallback stress suite (1e12/1e-12, 1e-12/1e12,
 *      phi=3.0, pure real, pure imag, non-finite C-atomicity with beta != 0)
 *   3. ZGEMM 1T..64T cross-topology bitwise identity (0 bit diffs)
 *   4. Three-Stage LU (ozaki_dgesv_mxp) escalation ladder:
 *      well-conditioned -> Stage 1, scaled 1e30 -> Stage 1, wide_1e+-40 -> Stage 2,
 *      kappa=1e7 & 1e8 -> Stage 2, kappa=1e12 -> Stage 3, singular -> exact 1-based info
 *   5. Three-Stage Cholesky (ozaki_dposv_mxp) escalation ladder + strict upper-triangle
 *      NaN sentinel guard (proves strict upper triangle i < j is NEVER read!)
 */

#include "ozaki_amx.h"
#include "ozaki_blas.h"
#include "ozaki_mxp.h"
#include "ozaki_mxp_internal.h"
#include "ozaki_zgemm.h"

#ifdef _OPENMP
#include <omp.h>
#endif

#include <fenv.h>
#include <float.h>
#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static double ws2_small_entry(int chol, int n, int i, int j) {
    const int pivot = chol ? j : (j + n / 2) % n;
    const int pattern = chol ? abs(i - j) : 3 * i + 7 * j;
    return (i == pivot ? n : 0) + ((pattern % 19) - 9) * 0x1p-8;
}

static int test_ws2_known_system(ozaki_blas_ctx_t *ctx, int chol, int stage) {
    enum { N = 35, LDA = 39, NRHS = 2, LDB = 41, CANARY = 203 };
    double a[LDA * N], before[LDA * N], b[LDB * NRHS], rhs[LDB * NRHS];
    double known[N * NRHS];
    for (int j = 0; j < N; ++j) {
        for (int i = 0; i < N; ++i) a[(size_t)j * LDA + i] = chol && i < j ? NAN : ws2_small_entry(chol, N, i, j);
        for (int i = N; i < LDA; ++i) a[(size_t)j * LDA + i] = CANARY;
    }
    memcpy(before, a, sizeof(a));
    for (int k = 0; k < NRHS; ++k) {
        for (int j = 0; j < N; ++j) known[(size_t)k * N + j] = ((j + 2 * k) % 11 - 5) * 0x1p-3;
        for (int i = 0; i < LDB; ++i) {
            long double dot = 0.0L;
            if (i < N) {
                for (int j = 0; j < N; ++j) dot += (long double)ws2_small_entry(chol, N, i, j) * known[(size_t)k * N + j];
            }
            rhs[(size_t)k * LDB + i] = i < N ? (double)dot : CANARY;
        }
    }
    memcpy(b, rhs, sizeof(rhs));
    ozaki_mxp_options_t opts;
    ozaki_mxp_options_init(&opts);
    opts.stage1_prec = stage == 1 ? OZAKI_MXP_PREC_BF16 :
                       stage == 2 ? OZAKI_MXP_PREC_STAGE2_ONLY : OZAKI_MXP_PREC_STAGE3_ONLY;
    opts.nb = opts.nb_stage2 = opts.nb_stage3 = 16;
    ozaki_mxp_info_t info = {0};
    const int rc = chol ? ozaki_dposv_mxp(ctx, N, NRHS, a, LDA, b, LDB, &opts, &info)
                        : ozaki_dgesv_mxp(ctx, N, NRHS, a, LDA, b, LDB, &opts, &info);
    const uint64_t mkl = stage == 3 ? ozaki_mxp_last_tier3_mkl_calls() : 0;
    if (rc != 0 || info.stage_used != stage || mkl != 0 || memcmp(a, before, sizeof(a)) != 0) {
        fprintf(stderr, "WS2_SMALL_FAIL chol=%d requested=%d actual=%d rc=%d tier3_mkl=%llu\n",
                chol, stage, info.stage_used, rc, (unsigned long long)mkl);
        return 1;
    }
    long double norm_a = 0.0L, worst = 0.0L;
    for (int i = 0; i < N; ++i) {
        long double row = 0.0L;
        for (int j = 0; j < N; ++j) row += fabs(ws2_small_entry(chol, N, i, j));
        norm_a = fmaxl(norm_a, row);
    }
    for (int k = 0; k < NRHS; ++k) {
        long double nx = 0.0L, nr = 0.0L;
        for (int i = 0; i < N; ++i) {
            const double x = b[(size_t)k * LDB + i];
            if (!isfinite(x) || fabs(x - known[(size_t)k * N + i]) > 1e-10) return 1;
            nx = fmaxl(nx, fabsl(x));
            long double dot = 0.0L;
            for (int j = 0; j < N; ++j) dot += (long double)ws2_small_entry(chol, N, i, j) * b[(size_t)k * LDB + j];
            nr = fmaxl(nr, fabsl(dot - rhs[(size_t)k * LDB + i]));
        }
        for (int i = N; i < LDB; ++i) if (b[(size_t)k * LDB + i] != CANARY) return 1;
        worst = fmaxl(worst, nr / (norm_a * nx * (N * 0x1p-53L)));
    }
    printf("WS2_SMALL solver=%s N=%d nrhs=%d stage=%d r_plan=%.9Le tier3_mkl=%llu\n",
           chol ? "CHOL" : "LU", N, NRHS, stage, worst, (unsigned long long)mkl);
    return isfinite(worst) && worst < 16.0L ? 0 : 1;
}

static int test_ws2_huge_extents(void) {
    const double a = 1.0;
    double b = 2.0;
    ozaki_mxp_options_t opts;
    ozaki_mxp_options_init(&opts);
    opts.stage1_prec = OZAKI_MXP_PREC_STAGE3_ONLY;
    const int lu = ozaki_dgesv_mxp(NULL, INT_MAX, 1, &a, INT_MAX, &b, INT_MAX, &opts, NULL);
    const int chol = ozaki_dposv_mxp(NULL, INT_MAX, 1, &a, INT_MAX, &b, INT_MAX, &opts, NULL);
    const int many_rhs = ozaki_dgesv_mxp(NULL, 8, INT_MAX, &a, 8, &b, INT_MAX, &opts, NULL);
    printf("WS2_HUGE_EXTENTS int_max=%d lu=%d chol=%d many_rhs=%d rhs_untouched=%d\n",
           INT_MAX, lu, chol, many_rhs, b == 2.0);
    return lu != -10 || chol != -10 || many_rhs != -10 || b != 2.0;
}

static int test_stage3_polish_multi_rhs(void) {
    enum { LDA = 2, LDB = 2, NRHS = 2 };
    const double a[LDA] = {11.0, 201.0};
    ozaki_mxp_options_t opts;
    ozaki_mxp_options_init(&opts);
    opts.stage1_prec = OZAKI_MXP_PREC_STAGE3_ONLY;
    opts.target_hpl_err = 0.01;

    for (int chol = 0; chol <= 1; ++chol) {
        /* The first RHS misses the HPL target with a smaller error than the second. */
        double b[LDB * NRHS] = {15.0, 203.0, 25.0, 205.0};
        ozaki_mxp_info_t info = {0};
        const int rc = chol ? ozaki_dposv_mxp(NULL, 1, NRHS, a, LDA, b, LDB, &opts, &info)
                            : ozaki_dgesv_mxp(NULL, 1, NRHS, a, LDA, b, LDB, &opts, &info);
        if (rc != 0 || info.stage_used != 3 ||
            !(fabs(b[0] - 15.0 / 11.0) <= 8 * DBL_EPSILON) ||
            !(fabs(b[LDB] - 25.0 / 11.0) <= 8 * DBL_EPSILON) ||
            b[1] != 203.0 || b[LDB + 1] != 205.0) {
            fprintf(stderr, "Stage 3 multi-RHS solve failed: chol=%d rc=%d stage=%d x=[%.17g,%.17g]\n",
                    chol, rc, info.stage_used, b[0], b[LDB]);
            return 1;
        }
    }
    return 0;
}

static int test_multirhs_blas3(ozaki_blas_ctx_t *ctx, int stage) {
    const int N = 260, LDA = N + 11, LDB = N + 7;
    const int nrhs_list[] = {1, 2, 3, 4, 7, 16, 64};
    const double CANARY = 317.25;
    double *A = (double *)malloc((size_t)LDA * N * sizeof(double));
    double *A0 = (double *)malloc((size_t)LDA * N * sizeof(double));
    double *B0 = (double *)malloc((size_t)LDB * 64 * sizeof(double));
    double *X = (double *)malloc((size_t)LDB * 64 * sizeof(double));
    if (!A || !A0 || !B0 || !X) { free(A); free(A0); free(B0); free(X); return 1; }

    ozaki_mxp_options_t opts;
    ozaki_mxp_options_init(&opts);
    opts.stage1_prec = (stage == 1) ? OZAKI_MXP_PREC_FP32 : OZAKI_MXP_PREC_STAGE3_ONLY;
    opts.nb = opts.nb_stage2 = opts.nb_stage3 = 64;

    int rc_out = 0;
    for (int chol = 0; chol <= 1 && !rc_out; ++chol) {
        uint64_t rng = chol ? 0x9102ULL : 0x9101ULL;
        for (int j = 0; j < N; ++j) {
            for (int i = 0; i < LDA; ++i) {
                if (i >= N) A[(size_t)j * LDA + i] = CANARY;
                else if (chol && i < j) A[(size_t)j * LDA + i] = NAN;
                else if (i == j) A[(size_t)j * LDA + i] = (double)(N + 5);
                else {
                    rng = rng * 6364136223846793005ULL + 1ULL;
                    A[(size_t)j * LDA + i] = ((double)(rng >> 11) * 0x1p-53) * 2.0 - 1.0;
                }
            }
        }
        memcpy(A0, A, (size_t)LDA * N * sizeof(double));
        for (size_t ni = 0; ni < sizeof(nrhs_list) / sizeof(*nrhs_list) && !rc_out; ++ni) {
            int nrhs = nrhs_list[ni];
            for (int c = 0; c < nrhs; ++c) {
                double sc = (c == 0 && nrhs > 1) ? 0.0 : ((c % 3 == 1) ? 1e-4 : ((c % 3 == 2) ? 1e4 : 1.0));
                for (int i = 0; i < LDB; ++i) {
                    if (i >= N) B0[(size_t)c * LDB + i] = CANARY;
                    else {
                        rng = rng * 6364136223846793005ULL + 1ULL;
                        B0[(size_t)c * LDB + i] = (((double)(rng >> 11) * 0x1p-53) * 2.0 - 1.0) * sc;
                    }
                }
            }
            memcpy(X, B0, (size_t)LDB * (size_t)nrhs * sizeof(double));
            ozaki_mxp_info_t info = {0};
            int rc = chol ? ozaki_dposv_mxp(ctx, N, nrhs, A, LDA, X, LDB, &opts, &info)
                          : ozaki_dgesv_mxp(ctx, N, nrhs, A, LDA, X, LDB, &opts, &info);
            uint64_t mkl = (stage == 3) ? ozaki_mxp_last_tier3_mkl_calls() : 0;
            double hpl = chol ? ozaki_mxp_hpl_error_sym_lower(N, nrhs, A, LDA, X, LDB, B0, LDB)
                              : ozaki_mxp_hpl_error_general(N, nrhs, A, LDA, X, LDB, B0, LDB);
            if (rc != 0 || info.stage_used != stage || mkl != 0 ||
                memcmp(A, A0, (size_t)LDA * N * sizeof(double)) != 0 ||
                !isfinite(hpl) || hpl > 0.05) {
                fprintf(stderr, "MULTIRHS_FAIL stage=%d got_stage=%d chol=%d nrhs=%d rc=%d mkl=%llu hpl=%.3e\n",
                        stage, info.stage_used, chol, nrhs, rc, (unsigned long long)mkl, hpl);
                rc_out = 1;
            }
            for (int c = 0; c < nrhs && !rc_out; ++c) {
                for (int i = N; i < LDB; ++i)
                    if (X[(size_t)c * LDB + i] != CANARY) rc_out = 1;
                if (c == 0 && nrhs > 1) {
                    for (int i = 0; i < N; ++i) if (X[i] != 0.0) rc_out = 1;
                }
            }
        }

        /* Mixed well+ill-conditioned RHS columns (batched classic-IR deflation + Krylov fallback). */
        if (!rc_out && stage == 3) {
            const int M = 96, NR = 12;
            for (int j = 0; j < M; ++j)
                for (int i = 0; i < M; ++i)
                    A[(size_t)j * M + i] = (chol && i < j) ? NAN : (i == j ? ((i < 2) ? 1e-10 : 1.0) : 0.0);
            for (int c = 0; c < NR; ++c)
                for (int i = 0; i < M; ++i)
                    B0[(size_t)c * M + i] = (c < 6 && i < 2) ? 0.0 : ((i == (c % M)) ? 1.0 : 0.1 * ((i + c) % 5 - 2));
            memcpy(X, B0, (size_t)M * NR * sizeof(double));
            ozaki_mxp_info_t info = {0};
            int rc = chol ? ozaki_dposv_mxp(ctx, M, NR, A, M, X, M, &opts, &info)
                          : ozaki_dgesv_mxp(ctx, M, NR, A, M, X, M, &opts, &info);
            double hpl = chol ? ozaki_mxp_hpl_error_sym_lower(M, NR, A, M, X, M, B0, M)
                              : ozaki_mxp_hpl_error_general(M, NR, A, M, X, M, B0, M);
            if (rc != 0 || !isfinite(hpl) || hpl > 0.05) {
                fprintf(stderr, "MULTIRHS_MIXED_FAIL chol=%d rc=%d hpl=%.3e\n", chol, rc, hpl);
                rc_out = 1;
            }
        }
    }
    free(A); free(A0); free(B0); free(X);
    if (!rc_out) printf("MULTIRHS_BLAS3 stage=%d nrhs={1,2,3,4,7,16,64}+mixed PASS\n", stage);
    return rc_out;
}

static int test_inplace_lapack(ozaki_blas_ctx_t *ctx) {
    const double CANARY = 509.5;
    /* Invalid-arg checks (< 0) must not touch buffers; N==0 / nrhs==0 quick-return 0 */
    double d1 = 7.0, b1 = 9.0;
    int p1 = 1, bad_ipiv = 0;
    if (ozaki_dgetrf(ctx, 0, NULL, 1, NULL, NULL, NULL) != 0 ||
        ozaki_dpotrf(ctx, 0, NULL, 1, NULL, NULL) != 0 ||
        ozaki_dgetrs(ctx, 0, 0, NULL, 1, NULL, NULL, 1) != 0 ||
        ozaki_dpotrs(ctx, 0, 0, NULL, 1, NULL, 1) != 0 ||
        ozaki_dgetrf(ctx, -1, &d1, 1, &p1, NULL, NULL) >= 0 ||
        ozaki_dgetrf(ctx, 2, &d1, 1, &p1, NULL, NULL) >= 0 ||
        ozaki_dgetrf(ctx, 1, &d1, 1, NULL, NULL, NULL) >= 0 ||
        ozaki_dpotrf(ctx, -1, &d1, 1, NULL, NULL) >= 0 ||
        ozaki_dpotrf(ctx, 2, &d1, 1, NULL, NULL) >= 0 ||
        ozaki_dgetrs(ctx, 1, 1, &d1, 1, &bad_ipiv, &b1, 1) >= 0 ||
        ozaki_dpotrs(ctx, 1, -1, &d1, 1, &b1, 1) >= 0 ||
        d1 != 7.0 || b1 != 9.0 || p1 != 1) {
        fprintf(stderr, "INPLACE_ARG_FAIL\n");
        return 1;
    }

    const int N = 135;
    for (int pad = 0; pad <= 1; ++pad) {
        const int lda = pad ? (N + 13) : N, ldb = pad ? (N + 9) : N;
        double *A0 = (double *)malloc((size_t)lda * N * sizeof(double));
        double *F  = (double *)malloc((size_t)lda * N * sizeof(double));
        double *B0 = (double *)malloc((size_t)ldb * N * sizeof(double));
        double *X  = (double *)malloc((size_t)ldb * N * sizeof(double));
        int *ipiv  = (int *)calloc((size_t)N, sizeof(int));
        if (!A0 || !F || !B0 || !X || !ipiv) { free(A0); free(F); free(B0); free(X); free(ipiv); return 1; }

        ozaki_mxp_options_t opts;
        ozaki_mxp_options_init(&opts);
        opts.nb_stage3 = 48;

        for (int chol = 0; chol <= 1; ++chol) {
            uint64_t rng = chol ? 0x3B02ULL : 0x3B01ULL;
            for (int j = 0; j < N; ++j) {
                for (int i = 0; i < lda; ++i) {
                    if (i >= N) A0[(size_t)j * lda + i] = CANARY;
                    else if (chol && i < j) A0[(size_t)j * lda + i] = NAN;
                    else if (i == j) A0[(size_t)j * lda + i] = (double)(N + 6);
                    else {
                        rng = rng * 6364136223846793005ULL + 1ULL;
                        A0[(size_t)j * lda + i] = ((double)(rng >> 11) * 0x1p-53) * 2.0 - 1.0;
                    }
                }
            }
            memcpy(F, A0, (size_t)lda * N * sizeof(double));
            ozaki_mxp_info_t info = {0};
            int rc = chol ? ozaki_dpotrf(ctx, N, F, lda, &opts, &info)
                          : ozaki_dgetrf(ctx, N, F, lda, ipiv, &opts, &info);
            if (rc != 0 || ozaki_mxp_last_tier3_mkl_calls() != 0) {
                fprintf(stderr, "INPLACE_FACT_FAIL chol=%d pad=%d rc=%d\n", chol, pad, rc);
                free(A0); free(F); free(B0); free(X); free(ipiv); return 1;
            }
            for (int j = 0; j < N; ++j) {
                for (int i = N; i < lda; ++i)
                    if (F[(size_t)j * lda + i] != CANARY) return 1;
                if (chol) {
                    for (int i = 0; i < j; ++i)
                        if (memcmp(&F[(size_t)j * lda + i], &A0[(size_t)j * lda + i], sizeof(double)) != 0)
                            return 1;
                }
            }

            /* Factor reuse across nrhs=1, 7 and full matrix inversion (nrhs=N, B=I) */
            const int nrhs_set[3] = {1, 7, N};
            for (int ri = 0; ri < 3; ++ri) {
                int nrhs = nrhs_set[ri];
                for (int c = 0; c < nrhs; ++c) {
                    for (int i = 0; i < ldb; ++i) {
                        if (i >= N) B0[(size_t)c * ldb + i] = CANARY;
                        else if (nrhs == N) B0[(size_t)c * ldb + i] = (i == c) ? 1.0 : 0.0;
                        else {
                            rng = rng * 6364136223846793005ULL + 1ULL;
                            B0[(size_t)c * ldb + i] = ((double)(rng >> 11) * 0x1p-53) * 2.0 - 1.0;
                        }
                    }
                }
                memcpy(X, B0, (size_t)ldb * (size_t)nrhs * sizeof(double));
                rc = chol ? ozaki_dpotrs(ctx, N, nrhs, F, lda, X, ldb)
                          : ozaki_dgetrs(ctx, N, nrhs, F, lda, ipiv, X, ldb);
                double hpl = chol ? ozaki_mxp_hpl_error_sym_lower(N, nrhs, A0, lda, X, ldb, B0, ldb)
                                  : ozaki_mxp_hpl_error_general(N, nrhs, A0, lda, X, ldb, B0, ldb);
                if (rc != 0 || ozaki_mxp_last_tier3_mkl_calls() != 0 || !isfinite(hpl) || hpl > 0.25) {
                    fprintf(stderr, "INPLACE_SOLVE_FAIL chol=%d pad=%d nrhs=%d rc=%d hpl=%.3e\n",
                            chol, pad, nrhs, rc, hpl);
                    free(A0); free(F); free(B0); free(X); free(ipiv); return 1;
                }
                for (int c = 0; c < nrhs; ++c)
                    for (int i = N; i < ldb; ++i)
                        if (X[(size_t)c * ldb + i] != CANARY) return 1;
            }

            /* Exact 1-based LAPACK info > 0 on singular LU (col 36) / non-SPD Chol (diag 40) */
            memcpy(F, A0, (size_t)lda * N * sizeof(double));
            if (chol) {
                F[(size_t)40 * lda + 40] = -2.0;
                int rneg = ozaki_dpotrf(ctx, N, F, lda, &opts, NULL);
                memcpy(F, A0, (size_t)lda * N * sizeof(double));
                F[(size_t)40 * lda + 40] = NAN;
                int rnan = ozaki_dpotrf(ctx, N, F, lda, &opts, NULL);
                if (rneg != 41 || rnan != 41) {
                    fprintf(stderr, "INPLACE_POTRF_INFO_FAIL rneg=%d rnan=%d\n", rneg, rnan);
                    free(A0); free(F); free(B0); free(X); free(ipiv); return 1;
                }
            } else {
                for (int i = 0; i < N; ++i) F[(size_t)36 * lda + i] = 0.0;
                int rsing = ozaki_dgetrf(ctx, N, F, lda, ipiv, &opts, NULL);
                if (rsing != 37) {
                    fprintf(stderr, "INPLACE_GETRF_INFO_FAIL rsing=%d\n", rsing);
                    free(A0); free(F); free(B0); free(X); free(ipiv); return 1;
                }
            }
        }
        free(A0); free(F); free(B0); free(X); free(ipiv);
    }
    printf("INPLACE_LAPACK dgetrf/dgetrs/dpotrf/dpotrs (padded+unpadded+reuse+inv+info) PASS\n");
    return 0;
}

static int test_extreme_boundary_regressions(ozaki_blas_ctx_t *ctx, int has_hybrid) {
    const double T = 0x1p+1023;
    const double d_trsm = 0x1.a4p-1;
    const double b_trsm = 0x1.a3fffffffffffp+1023;

    /* 1. TRSM reciprocal overflow boundary across scalar, 24-wide, and fused paths */
    const int trsm_ns[3] = {1, 17, 129};
    const int trsm_nrhs[3] = {4, 24, 65};
    for (int ti = 0; ti < 3; ++ti) {
        int n = trsm_ns[ti], nr = trsm_nrhs[ti];
        double *LU = (double *)calloc((size_t)n * (size_t)n, sizeof(double));
        double *B  = (double *)malloc((size_t)n * (size_t)nr * sizeof(double));
        int *ipiv  = (int *)malloc((size_t)n * sizeof(int));
        if (!LU || !B || !ipiv) { free(LU); free(B); free(ipiv); return 1; }
        for (int i = 0; i < n; ++i) {
            LU[(size_t)i * (size_t)n + (size_t)i] = d_trsm;
            ipiv[i] = i + 1;
        }
        for (size_t idx = 0; idx < (size_t)n * (size_t)nr; ++idx) B[idx] = b_trsm;
        feclearexcept(FE_ALL_EXCEPT);
        int trc = ozaki_dgetrs(ctx, n, nr, LU, n, ipiv, B, n);
        int tov = fetestexcept(FE_OVERFLOW);
        if (trc != 0 || tov != 0) {
            fprintf(stderr, "TRSM_RECIP_EXC_FAIL n=%d nr=%d rc=%d ov=0x%x\n", n, nr, trc, tov);
            free(LU); free(B); free(ipiv); return 1;
        }
        for (size_t idx = 0; idx < (size_t)n * (size_t)nr; ++idx) {
            if (B[idx] != DBL_MAX) {
                fprintf(stderr, "TRSM_RECIP_FAIL n=%d nr=%d got=%.17g\n", n, nr, B[idx]);
                free(LU); free(B); free(ipiv); return 1;
            }
        }
        free(LU); free(B); free(ipiv);
    }

    /* 2. Negative-shift mixed-scale HPL residual (small component 2^-45 preserved alongside 2^1023,
     *    plus subnormal-product lossy case where x[i] and b[i] alone stay normal after shift) */
    {
        const double A3[4] = {T, 0.0, 0.0, 1.0};
        const double A3_sym[4] = {T, 0.0, NAN, 1.0};
        const double x3[2] = {0x1p-45, T};
        const double b3_nz[2] = {0.0, T};
        const double b3_ex[2] = {0x1p+978, T};
        double h_gen_nz = ozaki_mxp_hpl_error_general(2, 1, A3, 2, x3, 2, b3_nz, 2);
        double h_sym_nz = ozaki_mxp_hpl_error_sym_lower(2, 1, A3_sym, 2, x3, 2, b3_nz, 2);
        double h_gen_ex = ozaki_mxp_hpl_error_general(2, 1, A3, 2, x3, 2, b3_ex, 2);
        double h_sym_ex = ozaki_mxp_hpl_error_sym_lower(2, 1, A3_sym, 2, x3, 2, b3_ex, 2);
        if (fabs(h_gen_nz - 0x1p-1016) > 0x1p-1064 || fabs(h_sym_nz - 0x1p-1016) > 0x1p-1064 ||
            h_gen_ex != 0.0 || h_sym_ex != 0.0) {
            fprintf(stderr, "NEG_SHIFT_SMALL_COMP_FAIL gen_nz=%a sym_nz=%a gen_ex=%a sym_ex=%a\n",
                    h_gen_nz, h_sym_nz, h_gen_ex, h_sym_ex);
            return 1;
        }

        /* 5x5 exact solution where x[i] * 2^shift and b[i] * 2^shift are all normal (>= 2^-957),
         * while A[0, 2..3] * (x[2..3] * 2^shift) = -2^-1075 would underflow to 0 without A-check. */
        double A5[25];
        memset(A5, 0, sizeof(A5));
        A5[0 * 5 + 0] = 0x1.0000004p-115;
        A5[1 * 5 + 0] = -0x1.0000008p-1015;
        A5[2 * 5 + 0] = -0x1p-118;
        A5[3 * 5 + 0] = -0x1p-118;
        A5[1 * 5 + 1] = 1.0;
        A5[2 * 5 + 2] = 1.0;
        A5[3 * 5 + 3] = 1.0;
        A5[4 * 5 + 4] = T;
        const double x5[5] = {0x1.0000004p+50, 0x1p+950, 1.0, 1.0, 1.0};
        const double b5[5] = {0.0, 0x1p+950, 1.0, 1.0, T};
        feclearexcept(FE_ALL_EXCEPT);
        double h5_ex = ozaki_mxp_hpl_error_general(5, 1, A5, 5, x5, 5, b5, 5);
        int f5 = fetestexcept(FE_OVERFLOW | FE_INVALID);
        if (h5_ex != 0.0 || f5 != 0) {
            fprintf(stderr, "NEG_SHIFT_APROD_EXACT_FAIL h5=%a flags=0x%x\n", h5_ex, f5);
            return 1;
        }
    }

    /* 3. Directed rounding (FE_DOWNWARD, FE_TOWARDZERO) matrix infinity-norm overflow protection,
     *    including |r_true| = 2*T > DBL_MAX without spurious FE_OVERFLOW / FE_INVALID */
    {
        double A7[16];
        memset(A7, 0, sizeof(A7));
        for (int j = 0; j < 4; ++j) A7[j * 4 + 0] = T;
        for (int i = 1; i < 4; ++i) A7[i * 4 + i] = 1.0;
        const double x7[4] = {1.0, 0.0, 0.0, 0.0};
        const double x7_2t[4] = {1.0, 1.0, 0.0, 0.0};
        const double b7[4] = {0.0, 0.0, 0.0, 0.0};
        int saved_rd = fegetround();
        const int rmodes[4] = {FE_TONEAREST, FE_DOWNWARD, FE_UPWARD, FE_TOWARDZERO};
        for (int ri = 0; ri < 4; ++ri) {
            if (fesetround(rmodes[ri]) != 0) { fesetround(saved_rd); return 1; }
            feclearexcept(FE_ALL_EXCEPT);
            double h7 = ozaki_mxp_hpl_error_general(4, 1, A7, 4, x7, 4, b7, 4);
            double h7_2t = ozaki_mxp_hpl_error_general(4, 1, A7, 4, x7_2t, 4, b7, 4);
            int f7 = fetestexcept(FE_OVERFLOW | FE_INVALID);
            if (h7 != 0x1p+49 || h7_2t != 0x1p+50 || f7 != 0) {
                fesetround(saved_rd);
                fprintf(stderr, "DIRECTED_NORM_INF_FAIL mode=%d got=%a got2t=%a flags=0x%x\n",
                        ri, h7, h7_2t, f7);
                return 1;
            }
        }
        fesetround(saved_rd);
    }

    /* 4. Pre-residual overflow guard: single- & multi-RHS exact cancelling 2*T - T = T
     *    mixed with normal RHS raises no FE_OVERFLOW / FE_INVALID across all 4 rounding modes */
    {
        const double A8[4] = {2.0, 0.0, -1.0, 1.0};
        const double X8[6] = {1.0, 1.0,  T, T,  -T, -T};
        const double B8[6] = {1.0, 1.0,  T, T,  -T, -T};
        int saved_rd = fegetround();
        const int rmodes[4] = {FE_TONEAREST, FE_DOWNWARD, FE_UPWARD, FE_TOWARDZERO};
        for (int ri = 0; ri < 4; ++ri) {
            if (fesetround(rmodes[ri]) != 0) { fesetround(saved_rd); return 1; }
            feclearexcept(FE_ALL_EXCEPT);
            double h8 = ozaki_mxp_hpl_error_general(2, 3, A8, 2, X8, 2, B8, 2);
            int flags8 = fetestexcept(FE_OVERFLOW | FE_INVALID);
            if (h8 != 0.0 || flags8 != 0) {
                fesetround(saved_rd);
                fprintf(stderr, "RES_PRE_SCALE_FENV_FAIL mode=%d h8=%a flags=0x%x\n", ri, h8, flags8);
                return 1;
            }
        }
        fesetround(saved_rd);
    }

    /* 5. Tiny 2^-1022 systems across Stage 3 (and Stage 1/2 + pure Krylov when hybrid is linked) */
    {
        const double s_tiny = 0x1p-1022;
        const double A_spd[4] = {2.0 * s_tiny, 0.5 * s_tiny, NAN, 2.0 * s_tiny};
        const double A_gen[4] = {2.0 * s_tiny, -0.5 * s_tiny, 0.5 * s_tiny, 2.0 * s_tiny};
        const double b_spd[2] = {2.5 * s_tiny, 2.5 * s_tiny};
        const double b_gen[2] = {2.5 * s_tiny, 1.5 * s_tiny};
        const int precs[3] = {
            OZAKI_MXP_PREC_STAGE3_ONLY,
            OZAKI_MXP_PREC_FP32,
            OZAKI_MXP_PREC_STAGE2_ONLY
        };
        int n_precs = has_hybrid ? 3 : 1;
        for (int ir_mode = 0; ir_mode < 2; ++ir_mode) {
            if (ir_mode == 1 && setenv("OZAKI_MXP_CLASSIC_IR", "0", 1) != 0) return 1;
            for (int pi = 0; pi < n_precs; ++pi) {
                ozaki_mxp_options_t opts;
                ozaki_mxp_options_init(&opts);
                opts.stage1_prec = precs[pi];
                double xs[2] = {b_spd[0], b_spd[1]};
                double xg[2] = {b_gen[0], b_gen[1]};
                ozaki_mxp_info_t is_info = {0}, ig_info = {0};
                if (ozaki_dposv_mxp(ctx, 2, 1, A_spd, 2, xs, 2, &opts, &is_info) != 0 ||
                    !isfinite(is_info.final_hpl_err) || is_info.final_hpl_err > 0.01 ||
                    ozaki_dgesv_mxp(ctx, 2, 1, A_gen, 2, xg, 2, &opts, &ig_info) != 0 ||
                    !isfinite(ig_info.final_hpl_err) || ig_info.final_hpl_err > 0.01) {
                    if (ir_mode == 1) unsetenv("OZAKI_MXP_CLASSIC_IR");
                    fprintf(stderr, "TINY_KRYLOV_FAIL ir=%d prec=%d hpl_s=%g hpl_g=%g\n",
                            ir_mode, precs[pi], is_info.final_hpl_err, ig_info.final_hpl_err);
                    return 1;
                }
            }
            if (ir_mode == 1) unsetenv("OZAKI_MXP_CLASSIC_IR");
        }
    }

    /* 6. Wave 14 M3: 64-bit & 80-bit exponent-separated HPL denominator (2^-600^2 underflow
     *    and 2^1019 + DBL_MAX overflow immunity) */
    {
        const double a_u = 0x1p-600, x_u = 0x1p-600, b_u = 0.0;
        double hu_g = ozaki_mxp_hpl_error_general(1, 1, &a_u, 1, &x_u, 1, &b_u, 1);
        double hu_s = ozaki_mxp_hpl_error_sym_lower(1, 1, &a_u, 1, &x_u, 1, &b_u, 1);
        if (hu_g != 0x1p+53 || hu_s != 0x1p+53) {
            fprintf(stderr, "M3_UNDERFLOW_DENOM_FAIL g=%a s=%a\n", hu_g, hu_s);
            return 1;
        }
        const double a_o = 0x1p+1019, x_o = 1.0, b_o = DBL_MAX;
        feclearexcept(FE_ALL_EXCEPT);
        double ho_g = ozaki_mxp_hpl_error_general(1, 1, &a_o, 1, &x_o, 1, &b_o, 1);
        double ho_s = ozaki_mxp_hpl_error_sym_lower(1, 1, &a_o, 1, &x_o, 1, &b_o, 1);
        int fo = fetestexcept(FE_OVERFLOW | FE_INVALID);
        if (!isfinite(ho_g) || ho_g <= 0.0 || !isfinite(ho_s) || ho_s <= 0.0 || fo != 0) {
            fprintf(stderr, "M3_OVERFLOW_DENOM_FAIL g=%a s=%a flags=0x%x\n", ho_g, ho_s, fo);
            return 1;
        }
    }

    /* 7. Wave 14 M1 + M2: Lossless residual TwoProd + TwoSum + Boldo-Melquiond round-to-odd
     *    on A = diag(2^1020*(1+2^-52), 2^-1022), x = (1-2^-52, 1), b = (2^1020, 2^-1022) */
    {
        const double A_m1[4] = {0x1p+1020 * (1.0 + 0x1p-52), 0.0, 0.0, 0x1p-1022};
        const double A_m1_sym[4] = {0x1p+1020 * (1.0 + 0x1p-52), 0.0, NAN, 0x1p-1022};
        const double x_m1[2] = {1.0 - 0x1p-52, 1.0};
        const double b_m1[2] = {0x1p+1020, 0x1p-1022};
        int saved_rd = fegetround();
        const int rmodes[2] = {FE_TONEAREST, FE_DOWNWARD};
        for (int ri = 0; ri < 2; ++ri) {
            if (fesetround(rmodes[ri]) != 0) { fesetround(saved_rd); return 1; }
            feclearexcept(FE_ALL_EXCEPT);
            double hm1_g = ozaki_mxp_hpl_error_general(2, 1, A_m1, 2, x_m1, 2, b_m1, 2);
            double hm1_s = ozaki_mxp_hpl_error_sym_lower(2, 1, A_m1_sym, 2, x_m1, 2, b_m1, 2);
            int fm1 = fetestexcept(FE_OVERFLOW | FE_INVALID);
            if (!(hm1_g >= 0x1p-55 && hm1_g <= 0x1p-52) ||
                !(hm1_s >= 0x1p-55 && hm1_s <= 0x1p-52) || fm1 != 0) {
                fesetround(saved_rd);
                fprintf(stderr, "M1_LOSSLESS_RES_FAIL mode=%d g=%a s=%a flags=0x%x\n",
                        ri, hm1_g, hm1_s, fm1);
                return 1;
            }
        }
        fesetround(saved_rd);
    }

    /* 8. Wave 14 M5: Zero-overhead nr==0 tiny-component FMA underflow recompute */
    {
        const double A_m5[4] = {1.0, 0.0, 0.0, DBL_MIN};
        const double A_m5_sym[4] = {1.0, 0.0, NAN, DBL_MIN};
        const double A_m5_nxb[4] = {1.0, DBL_MIN, 0.0, -DBL_MIN};
        const double x_m5[2] = {1.0, nextafter(1.0, 0.0)};
        const double b_m5[2] = {1.0, DBL_MIN};
        const double b_m5_nxb[2] = {1.0, 0.0};
        double hm5_g = ozaki_mxp_hpl_error_general(2, 1, A_m5, 2, x_m5, 2, b_m5, 2);
        double hm5_s = ozaki_mxp_hpl_error_sym_lower(2, 1, A_m5_sym, 2, x_m5, 2, b_m5, 2);
        double hm5_a = ozaki_mxp_hpl_error_general(2, 1, A_m5_nxb, 2, x_m5, 2, b_m5_nxb, 2);
        if (hm5_g != 0x1p-1024 || hm5_s != 0x1p-1024 || hm5_a != 0x1p-1024) {
            fprintf(stderr, "M5_TINY_UNDERFLOW_FAIL g=%a s=%a a=%a\n", hm5_g, hm5_s, hm5_a);
            return 1;
        }
    }

    /* 9. Wave 14 H1: Deep-subnormal (2^-1074) & near-overflow (2^1022..2^1023) equilibration,
     *    per-column RHS scaling, FGMRES basis exponents, polish, and Stage 3 rc==0 contract */
    {
        const double s_sub = 0x1p-1074;
        const double A_s21[4] = {2.0 * s_sub, 1.0 * s_sub, 1.0 * s_sub, 2.0 * s_sub};
        const double A_s21_sym[4] = {2.0 * s_sub, 1.0 * s_sub, NAN, 2.0 * s_sub};
        const double b_s21[2] = {4.0 * s_sub, 5.0 * s_sub};
        const double A_slu[4] = {4.0 * s_sub, 1.0 * s_sub, 2.0 * s_sub, 1.0 * s_sub};
        const double b_slu[2] = {8.0 * s_sub, 3.0 * s_sub};
        const double A_sch[4] = {36.0 * s_sub, 8.0 * s_sub, NAN, 2.0 * s_sub};
        const double b_sch[2] = {52.0 * s_sub, 12.0 * s_sub};
        const int h1_precs[3] = {
            OZAKI_MXP_PREC_STAGE3_ONLY,
            OZAKI_MXP_PREC_AUTO,
            OZAKI_MXP_PREC_STAGE2_ONLY
        };
        int n_h1_precs = has_hybrid ? 3 : 1;
        for (int ir_mode = 0; ir_mode < 2; ++ir_mode) {
            if (ir_mode == 1 && setenv("OZAKI_MXP_CLASSIC_IR", "0", 1) != 0) return 1;
            for (int pi = 0; pi < n_h1_precs; ++pi) {
                ozaki_mxp_options_t opts;
                ozaki_mxp_options_init(&opts);
                opts.stage1_prec = h1_precs[pi];

                double xg[2] = {b_s21[0], b_s21[1]}, xs[2] = {b_s21[0], b_s21[1]};
                double xlu[2] = {b_slu[0], b_slu[1]}, xch[2] = {b_sch[0], b_sch[1]};
                ozaki_mxp_info_t ig = {0}, is = {0}, ilu = {0}, ich = {0};
                if (ozaki_dgesv_mxp(ctx, 2, 1, A_s21, 2, xg, 2, &opts, &ig) != 0 ||
                    xg[0] != 1.0 || xg[1] != 2.0 || ig.final_hpl_err != 0.0 ||
                    ozaki_dposv_mxp(ctx, 2, 1, A_s21_sym, 2, xs, 2, &opts, &is) != 0 ||
                    xs[0] != 1.0 || xs[1] != 2.0 || is.final_hpl_err != 0.0 ||
                    ozaki_dgesv_mxp(ctx, 2, 1, A_slu, 2, xlu, 2, &opts, &ilu) != 0 ||
                    xlu[0] != 1.0 || xlu[1] != 2.0 || ilu.final_hpl_err != 0.0 ||
                    ozaki_dposv_mxp(ctx, 2, 1, A_sch, 2, xch, 2, &opts, &ich) != 0 ||
                    xch[0] != 1.0 || xch[1] != 2.0 || ich.final_hpl_err != 0.0) {
                    if (ir_mode == 1) unsetenv("OZAKI_MXP_CLASSIC_IR");
                    fprintf(stderr, "H1_SUBNORMAL_FAIL ir=%d prec=%d\n", ir_mode, h1_precs[pi]);
                    return 1;
                }

                /* Near-overflow orthogonal 2^1022 * [[2,-2],[2,2]] (Schur complement 2^1024 without eq) */
                const double s_hi = 0x1p+1022;
                const double A_orth[4] = {2.0 * s_hi, 2.0 * s_hi, -2.0 * s_hi, 2.0 * s_hi};
                double x_orth[2] = {0.0, 2.0 * s_hi};
                ozaki_mxp_info_t ior = {0};
                feclearexcept(FE_ALL_EXCEPT);
                int rcor = ozaki_dgesv_mxp(ctx, 2, 1, A_orth, 2, x_orth, 2, &opts, &ior);
                int for_ex = fetestexcept(FE_OVERFLOW | FE_INVALID);
                if (rcor != 0 || x_orth[0] != 0.5 || x_orth[1] != 0.5 ||
                    ior.final_hpl_err != 0.0 || for_ex != 0) {
                    if (ir_mode == 1) unsetenv("OZAKI_MXP_CLASSIC_IR");
                    fprintf(stderr, "H1_NEAR_OVERFLOW_ORTH_FAIL ir=%d prec=%d rc=%d flags=0x%x\n",
                            ir_mode, h1_precs[pi], rcor, for_ex);
                    return 1;
                }

                /* Near-overflow coupled 2^1023 * [[1,-0.99],[-0.99,1]], B = 2^1023 * [1,1] (1- & 4-RHS) */
                const double A_cp[4] = {T, -0.99 * T, -0.99 * T, T};
                const double A_cp_sym[4] = {T, -0.99 * T, NAN, T};
                const double B_cp[8] = {T, T, 0.5 * T, 0.5 * T, -T, -T, 0.25 * T, 0.25 * T};
                for (int nr = 1; nr <= 4; nr += 3) {
                    for (int chol = 0; chol <= 1; ++chol) {
                        double X_cp[8];
                        memcpy(X_cp, B_cp, sizeof(B_cp));
                        ozaki_mxp_info_t icp = {0};
                        feclearexcept(FE_ALL_EXCEPT);
                        int rccp = chol
                            ? ozaki_dposv_mxp(ctx, 2, nr, A_cp_sym, 2, X_cp, 2, &opts, &icp)
                            : ozaki_dgesv_mxp(ctx, 2, nr, A_cp, 2, X_cp, 2, &opts, &icp);
                        int fcp = fetestexcept(FE_OVERFLOW | FE_INVALID);
                        if (rccp != 0 || !isfinite(icp.final_hpl_err) || icp.final_hpl_err > 0.01 ||
                            fabs(X_cp[0] - 100.0) > 1e-11 || fabs(X_cp[1] - 100.0) > 1e-11 || fcp != 0) {
                            if (ir_mode == 1) unsetenv("OZAKI_MXP_CLASSIC_IR");
                            fprintf(stderr, "H1_COUPLED_1023_FAIL ir=%d prec=%d chol=%d nr=%d rc=%d flags=0x%x\n",
                                    ir_mode, h1_precs[pi], chol, nr, rccp, fcp);
                            return 1;
                        }
                    }
                }
            }
            if (ir_mode == 1) unsetenv("OZAKI_MXP_CLASSIC_IR");
        }

        /* Stage 3 LAPACK rc==0 return contract on ill-conditioned nonsingular system with finite X */
        const double A_ill[4] = {1.0, 1.0, 1.0, 1.0 + 0x1p-50};
        double b_ill[2] = {1.0, 2.0};
        ozaki_mxp_options_t s3_opts;
        ozaki_mxp_options_init(&s3_opts);
        s3_opts.stage1_prec = OZAKI_MXP_PREC_STAGE3_ONLY;
        ozaki_mxp_info_t iill = {0};
        if (ozaki_dgesv_mxp(ctx, 2, 1, A_ill, 2, b_ill, 2, &s3_opts, &iill) != 0 ||
            !isfinite(b_ill[0]) || !isfinite(b_ill[1])) {
            fprintf(stderr, "H1_STAGE3_ILLCOND_CONTRACT_FAIL\n");
            return 1;
        }
    }

    /* 10. Wave 14 M4 + M6 + M7: Hybrid AUTO 2^200 preflight fenv hygiene (N=1 & N=25 AVX-512),
     *     subnormal beta0 FGMRES fenv hygiene, and pure-PCG extreme subnormal dot products */
    if (has_hybrid) {
        const double a200 = 0x1p+200;
        ozaki_mxp_options_t hopts;
        ozaki_mxp_options_init(&hopts);
        hopts.stage1_prec = OZAKI_MXP_PREC_AUTO;
        for (int chol = 0; chol <= 1; ++chol) {
            double b1 = a200;
            feclearexcept(FE_ALL_EXCEPT);
            int rc1 = chol ? ozaki_dposv_mxp(ctx, 1, 1, &a200, 1, &b1, 1, &hopts, NULL)
                           : ozaki_dgesv_mxp(ctx, 1, 1, &a200, 1, &b1, 1, &hopts, NULL);
            int f1 = fetestexcept(FE_OVERFLOW | FE_INVALID);
            if (rc1 != 0 || b1 != 1.0 || f1 != 0) {
                fprintf(stderr, "M7_AUTO_2P200_N1_FAIL chol=%d rc=%d b=%g flags=0x%x\n",
                        chol, rc1, b1, f1);
                return 1;
            }
            double A25[25 * 25], B25[25];
            for (int j = 0; j < 25; ++j)
                for (int i = 0; i < 25; ++i)
                    A25[j * 25 + i] = (chol && i < j) ? NAN : ((i == j) ? a200 : 0.0);
            for (int i = 0; i < 25; ++i) B25[i] = a200;
            feclearexcept(FE_ALL_EXCEPT);
            int rc25 = chol ? ozaki_dposv_mxp(ctx, 25, 1, A25, 25, B25, 25, &hopts, NULL)
                            : ozaki_dgesv_mxp(ctx, 25, 1, A25, 25, B25, 25, &hopts, NULL);
            int f25 = fetestexcept(FE_OVERFLOW | FE_INVALID);
            if (rc25 != 0 || B25[0] != 1.0 || B25[24] != 1.0 || f25 != 0) {
                fprintf(stderr, "M7_AUTO_2P200_N25_FAIL chol=%d rc=%d flags=0x%x\n",
                        chol, rc25, f25);
                return 1;
            }
        }

        /* Pure Krylov (CLASSIC_IR=0) with BF16 perturbation (1 + 2^-8 rounds to 1 in BF16)
         * and tiny RHS 2^-1050 exercises subnormal beta0 (M6) and deep-subnormal PCG (M4). */
        if (setenv("OZAKI_MXP_CLASSIC_IR", "0", 1) != 0) return 1;
        {
            const double A_k[4] = {1.0 + 0x1p-8, 0.5, 0.5, 1.25};
            const double A_k_sym[4] = {1.0 + 0x1p-8, 0.5, NAN, 1.25};
            ozaki_mxp_options_t kopts;
            ozaki_mxp_options_init(&kopts);
            kopts.stage1_prec = OZAKI_MXP_PREC_AUTO;
            kopts.target_hpl_err = 1e-6;
            for (int chol = 0; chol <= 1; ++chol) {
                double bk[2] = {(1.5 + 0x1p-7) * 0x1p-1050, -0.25 * 0x1p-1050};
                ozaki_mxp_info_t kinfo = {0};
                feclearexcept(FE_ALL_EXCEPT);
                int rck = chol ? ozaki_dposv_mxp(ctx, 2, 1, A_k_sym, 2, bk, 2, &kopts, &kinfo)
                               : ozaki_dgesv_mxp(ctx, 2, 1, A_k, 2, bk, 2, &kopts, &kinfo);
                int fk = fetestexcept(FE_OVERFLOW | FE_DIVBYZERO | FE_INVALID);
                if (rck != 0 || bk[0] != 0x1p-1049 || bk[1] != -0x1p-1050 ||
                    kinfo.final_hpl_err != 0.0 || fk != 0) {
                    unsetenv("OZAKI_MXP_CLASSIC_IR");
                    fprintf(stderr, "M4_M6_SUBNORMAL_KRYLOV_FAIL chol=%d rc=%d x=[%a,%a] hpl=%g flags=0x%x\n",
                            chol, rck, bk[0], bk[1], kinfo.final_hpl_err, fk);
                    return 1;
                }
            }
        }
        unsetenv("OZAKI_MXP_CLASSIC_IR");
    }

    /* 11. Wave 15 H-1, H-2, M-1, M-2, M-4 regressions across all 4 IEEE-754 rounding modes */
    {
        const int rmodes[4] = {FE_TONEAREST, FE_UPWARD, FE_DOWNWARD, FE_TOWARDZERO};
        const int w15_precs[3] = {
            OZAKI_MXP_PREC_STAGE3_ONLY,
            OZAKI_MXP_PREC_AUTO,
            OZAKI_MXP_PREC_STAGE2_ONLY
        };
        int n_w15_precs = has_hybrid ? 3 : 1;
        int saved_rd = fegetround();

        /* H-1: A = diag(2^1023, 2^-60), b = (2^1023, 2^-60) -> exact (1, 1) */
        /* H-2: A = I_2, b = (2^1023, 2^-60) -> exact b; A = diag(2^500, 2^-600), b = (2^500, 2^-600) -> (1, 1) */
        /* M-4: A = diag(2^500, 2^-600), b = (0, 1) -> (0, 2^600); A = diag(2^600, 2^-800), b = (0, 1) -> (0, 2^800) */
        const struct {
            const char *name;
            double d0, d1, b0, b1, x0, x1;
        } diag_cases[] = {
            {"H1_diag_1023_m60",  0x1p+1023, 0x1p-60,  0x1p+1023, 0x1p-60,  1.0,       1.0},
            {"H2_eye_1023_m60",   1.0,       1.0,      0x1p+1023, 0x1p-60,  0x1p+1023, 0x1p-60},
            {"H2_diag_500_m600",  0x1p+500,  0x1p-600, 0x1p+500,  0x1p-600, 1.0,       1.0},
            {"M4_diag_500_m600",  0x1p+500,  0x1p-600, 0.0,       1.0,      0.0,       0x1p+600},
            {"M4_diag_600_m800",  0x1p+600,  0x1p-800, 0.0,       1.0,      0.0,       0x1p+800},
            {"W16_H1_2pm4_I2",    0x1p-4,    0x1p-4,   0x1p+1018, 0x1p-1022,0x1p+1022, 0x1p-1018},
            {"W16_H2_2p128_I2",   0x1p+128,  0x1p+128, 0x1p+1022, 0x1p-894, 0x1p+894,  0x1p-1022},
        };
        for (int ri = 0; ri < 4; ++ri) {
            if (fesetround(rmodes[ri]) != 0) { fesetround(saved_rd); return 1; }
            ozaki_blas_ctx_t *rctx = (ri == 0) ? ctx : NULL;
            for (size_t ci = 0; ci < sizeof(diag_cases) / sizeof(*diag_cases); ++ci) {
                double Ag[4] = {diag_cases[ci].d0, 0.0, 0.0, diag_cases[ci].d1};
                double As[4] = {diag_cases[ci].d0, 0.0, NAN, diag_cases[ci].d1};
                for (int pi = 0; pi < n_w15_precs; ++pi) {
                    ozaki_mxp_options_t opts;
                    ozaki_mxp_options_init(&opts);
                    opts.stage1_prec = w15_precs[pi];
                    for (int chol = 0; chol <= 1; ++chol) {
                        double x[2] = {diag_cases[ci].b0, diag_cases[ci].b1};
                        ozaki_mxp_info_t info = {0};
                        int rc = chol ? ozaki_dposv_mxp(rctx, 2, 1, As, 2, x, 2, &opts, &info)
                                      : ozaki_dgesv_mxp(rctx, 2, 1, Ag, 2, x, 2, &opts, &info);
                        int ok;
                        if (chol && ci == 0) {
                            /* 2^1023 and 2^-60 have opposite exponent parity, so FP64 Cholesky
                             * takes sqrt(2^odd) (irrational) -> <= 4 ULP forward error & HPL <= 2^-1070. */
                            ok = (rc == 0 &&
                                  fabs(x[0] - diag_cases[ci].x0) <= 4.0 * DBL_EPSILON &&
                                  fabs(x[1] - diag_cases[ci].x1) <= 4.0 * DBL_EPSILON &&
                                  info.final_hpl_err <= 0x1p-1070);
                        } else {
                            ok = (rc == 0 &&
                                  x[0] == diag_cases[ci].x0 &&
                                  x[1] == diag_cases[ci].x1 &&
                                  info.final_hpl_err == 0.0);
                        }
                        if (!ok) {
                            fesetround(saved_rd);
                            fprintf(stderr, "W15_DIAG_FAIL case=%s rm=%d prec=%d chol=%d rc=%d x=[%a,%a] hpl=%g\n",
                                    diag_cases[ci].name, ri, w15_precs[pi], chol, rc,
                                    x[0], x[1], info.final_hpl_err);
                            return 1;
                        }
                    }
                }
            }

            /* M-1: subnormal nonzero residual on A = diag(1, DBL_MIN), b = (1, DBL_MIN) */
            const double A_m1[4] = {1.0, 0.0, 0.0, DBL_MIN};
            const double A_m1_s[4] = {1.0, 0.0, NAN, DBL_MIN};
            const double b_m1[2] = {1.0, DBL_MIN};
            const double x_m1a[2] = {1.0, 1.0 - 0x1p-53};
            const double x_m1b[2] = {1.0, 1.0 - 3.0 * 0x1p-53};
            double h1g = ozaki_mxp_hpl_error_general(2, 1, A_m1, 2, x_m1a, 2, b_m1, 2);
            double h1s = ozaki_mxp_hpl_error_sym_lower(2, 1, A_m1_s, 2, x_m1a, 2, b_m1, 2);
            double h3g = ozaki_mxp_hpl_error_general(2, 1, A_m1, 2, x_m1b, 2, b_m1, 2);
            double h3s = ozaki_mxp_hpl_error_sym_lower(2, 1, A_m1_s, 2, x_m1b, 2, b_m1, 2);
            if (h1g != 0x1p-1024 || h1s != 0x1p-1024 ||
                h3g != 3.0 * 0x1p-1024 || h3s != 3.0 * 0x1p-1024) {
                fesetround(saved_rd);
                fprintf(stderr, "W15_M1_SUBNORMAL_RES_FAIL rm=%d h1=[%a,%a] h3=[%a,%a]\n",
                        ri, h1g, h1s, h3g, h3s);
                return 1;
            }

            /* M-2: multi-tier cancellation in lossless residual (row 0 = [-Hu, -Hv, Hu, H]) */
            const double H = 0x1p+1020, u = 0x1p-70, v = 0x1p-140;
            double A_m2[16];
            memset(A_m2, 0, sizeof(A_m2));
            A_m2[0 * 4 + 0] = -H * u;
            A_m2[1 * 4 + 0] = -H * v;
            A_m2[2 * 4 + 0] =  H * u;
            A_m2[3 * 4 + 0] =  H;
            A_m2[1 * 4 + 1] = DBL_MIN;
            A_m2[2 * 4 + 2] = 1.0;
            A_m2[3 * 4 + 3] = 1.0;
            const double x_m2[4] = {1.0, 1.0, 1.0, 1.0};
            const double b_m2[4] = {H, DBL_MIN, 1.0, 1.0};
            double hm2 = ozaki_mxp_hpl_error_general(4, 1, A_m2, 4, x_m2, 4, b_m2, 4);
            if (!(hm2 >= 0x1p-91 && hm2 <= 0x1p-89)) {
                fesetround(saved_rd);
                fprintf(stderr, "W15_M2_MULTITIER_CANCEL_FAIL rm=%d hpl=%a\n", ri, hm2);
                return 1;
            }

            /* Wave 16 M5: normal-scale 3-tier cancellation without DBL_MIN */
            double A_m5[16];
            memset(A_m5, 0, sizeof(A_m5));
            A_m5[0 * 4 + 0] = -u;
            A_m5[1 * 4 + 0] = -v;
            A_m5[2 * 4 + 0] =  u;
            A_m5[3 * 4 + 0] =  1.0;
            A_m5[1 * 4 + 1] = 1.0;
            A_m5[2 * 4 + 2] = 1.0;
            A_m5[3 * 4 + 3] = 1.0;
            const double b_m5[4] = {1.0, 1.0, 1.0, 1.0};
            double hm5 = ozaki_mxp_hpl_error_general(4, 1, A_m5, 4, x_m2, 4, b_m5, 4);
            if (!(hm5 >= 0x1p-91 && hm5 <= 0x1p-89)) {
                fesetround(saved_rd);
                fprintf(stderr, "W16_M5_NORMAL_CANCEL_FAIL rm=%d hpl=%a\n", ri, hm5);
                return 1;
            }
            /* Wave 16 H1/H2: 4-RHS check with fenv overflow guard */
            {
                const double Ah1_g[4] = {0x1p-4, 0.0, 0.0, 0x1p-4};
                const double Ah1_s[4] = {0x1p-4, 0.0, NAN, 0x1p-4};
                for (int chol = 0; chol <= 1; ++chol) {
                    double Bh1[8];
                    for (int c = 0; c < 4; ++c) { Bh1[2 * c] = 0x1p+1018; Bh1[2 * c + 1] = 0x1p-1022; }
                    ozaki_mxp_options_t hopts;
                    ozaki_mxp_options_init(&hopts);
                    hopts.stage1_prec = OZAKI_MXP_PREC_STAGE3_ONLY;
                    feclearexcept(FE_ALL_EXCEPT);
                    int rch = chol ? ozaki_dposv_mxp(rctx, 2, 4, Ah1_s, 2, Bh1, 2, &hopts, NULL)
                                   : ozaki_dgesv_mxp(rctx, 2, 4, Ah1_g, 2, Bh1, 2, &hopts, NULL);
                    int fh = fetestexcept(FE_OVERFLOW | FE_INVALID);
                    int hok = (rch == 0 && fh == 0);
                    for (int c = 0; c < 4 && hok; ++c) {
                        if (Bh1[2 * c] != 0x1p+1022 || Bh1[2 * c + 1] != 0x1p-1018) hok = 0;
                    }
                    if (!hok) {
                        fesetround(saved_rd);
                        fprintf(stderr, "W16_H1_4RHS_FAIL rm=%d chol=%d rc=%d flags=0x%x\n",
                                ri, chol, rch, fh);
                        return 1;
                    }
                }
            }

            /* Wave 17 H1/H2/H3/M2: off-diagonal back-sub overflow, near-unit underflow,
             * wide-spread diag(2^+-1000,1,1), and H=2^1020 pre-scaled cancellation HPL. */
            {
                ozaki_mxp_options_t hopts;
                ozaki_mxp_options_init(&hopts);
                hopts.stage1_prec = OZAKI_MXP_PREC_STAGE3_ONLY;

                /* H1 LU: [[4,-16],[0,4]], b=(2^-1022, 2^1020), 1-RHS & 4-RHS.
                 * Exact x = (2^1020 + 2^-1024, 2^1018); FE_UPWARD rounds x[0] up by 1 ULP. */
                const double A_w17h1_lu[4] = {4.0, 0.0, -16.0, 4.0};
                double B_w17h1_lu[8];
                for (int c = 0; c < 4; ++c) { B_w17h1_lu[2 * c] = 0x1p-1022; B_w17h1_lu[2 * c + 1] = 0x1p+1020; }
                ozaki_mxp_info_t iw17 = {0};
                feclearexcept(FE_ALL_EXCEPT);
                int rc1 = ozaki_dgesv_mxp(rctx, 2, 4, A_w17h1_lu, 2, B_w17h1_lu, 2, &hopts, &iw17);
                int f1 = fetestexcept(FE_OVERFLOW | FE_INVALID);
                const double exp_h1lu0 = (rmodes[ri] == FE_UPWARD) ? nextafter(0x1p+1020, INFINITY) : 0x1p+1020;
                if (rc1 != 0 || f1 != 0 || B_w17h1_lu[0] != exp_h1lu0 || B_w17h1_lu[1] != 0x1p+1018 ||
                    B_w17h1_lu[6] != exp_h1lu0 || B_w17h1_lu[7] != 0x1p+1018) {
                    fesetround(saved_rd);
                    fprintf(stderr, "W17_H1_LU_FAIL rm=%d rc=%d f=0x%x x=[%a,%a]\n",
                            ri, rc1, f1, B_w17h1_lu[0], B_w17h1_lu[1]);
                    return 1;
                }

                /* H1 Cholesky: [[4,-12],[-12,40]], b=(2^1020, 2^-1022).
                 * Exact x = (2.5*2^1020 + 0.75*2^-1022, 0.75*2^1020 + 0.25*2^-1022). */
                const double A_w17h1_ch[4] = {4.0, -12.0, NAN, 40.0};
                double B_w17h1_ch[2] = {0x1p+1020, 0x1p-1022};
                feclearexcept(FE_ALL_EXCEPT);
                int rc2 = ozaki_dposv_mxp(rctx, 2, 1, A_w17h1_ch, 2, B_w17h1_ch, 2, &hopts, &iw17);
                int f2 = fetestexcept(FE_OVERFLOW | FE_INVALID);
                const double exp_h1ch0 = (rmodes[ri] == FE_UPWARD) ? nextafter(2.5 * 0x1p+1020, INFINITY) : (2.5 * 0x1p+1020);
                const double exp_h1ch1 = (rmodes[ri] == FE_UPWARD) ? nextafter(0.75 * 0x1p+1020, INFINITY) : (0.75 * 0x1p+1020);
                if (rc2 != 0 || f2 != 0 || B_w17h1_ch[0] != exp_h1ch0 || B_w17h1_ch[1] != exp_h1ch1) {
                    fesetround(saved_rd);
                    fprintf(stderr, "W17_H1_CHOL_FAIL rm=%d rc=%d f=0x%x x=[%a,%a]\n",
                            ri, rc2, f2, B_w17h1_ch[0], B_w17h1_ch[1]);
                    return 1;
                }

                /* Globally equilibrated 2^600 * H1 (LU & Cholesky) and diag(2^657, 2^401) */
                {
                    const double s600 = 0x1p+600;
                    const double A_eq_lu[4] = {4.0 * s600, 0.0, -16.0 * s600, 4.0 * s600};
                    double B_eq_lu[2] = {0x1p-1022, 0x1p+1021};
                    feclearexcept(FE_ALL_EXCEPT);
                    int rce1 = ozaki_dgesv_mxp(rctx, 2, 1, A_eq_lu, 2, B_eq_lu, 2, &hopts, &iw17);
                    int fe1 = fetestexcept(FE_OVERFLOW | FE_INVALID);
                    const double exp_eq_lu0 = (rmodes[ri] == FE_UPWARD) ? nextafter(0x1p+421, INFINITY) : 0x1p+421;
                    if (rce1 != 0 || fe1 != 0 || B_eq_lu[0] != exp_eq_lu0 || B_eq_lu[1] != 0x1p+419) {
                        fesetround(saved_rd);
                        fprintf(stderr, "W17_EQ_H1_LU_FAIL rm=%d rc=%d f=0x%x x=[%a,%a]\n",
                                ri, rce1, fe1, B_eq_lu[0], B_eq_lu[1]);
                        return 1;
                    }
                    const double A_eq_ch[4] = {4.0 * s600, -12.0 * s600, NAN, 40.0 * s600};
                    double B_eq_ch[2] = {0x1p+1020, 0x1p-1022};
                    feclearexcept(FE_ALL_EXCEPT);
                    int rce2 = ozaki_dposv_mxp(rctx, 2, 1, A_eq_ch, 2, B_eq_ch, 2, &hopts, &iw17);
                    int fe2 = fetestexcept(FE_OVERFLOW | FE_INVALID);
                    /* Odd eq_exp=-603 scales diagonal to 0.5 -> irrational sqrt(0.5) in Cholesky. */
                    const double ref_eq_ch0 = 2.5 * 0x1p+420;
                    const double ref_eq_ch1 = 0.75 * 0x1p+420;
                    if (rce2 != 0 || fe2 != 0 ||
                        fabs(B_eq_ch[0] - ref_eq_ch0) > 4.0 * DBL_EPSILON * ref_eq_ch0 ||
                        fabs(B_eq_ch[1] - ref_eq_ch1) > 4.0 * DBL_EPSILON * ref_eq_ch1 ||
                        iw17.final_hpl_err > 1.0) {
                        fesetround(saved_rd);
                        fprintf(stderr, "W17_EQ_H1_CHOL_FAIL rm=%d rc=%d f=0x%x x=[%a,%a]\n",
                                ri, rce2, fe2, B_eq_ch[0], B_eq_ch[1]);
                        return 1;
                    }
                    const double A_eq_dg[4] = {0x1p+657, 0.0, 0.0, 0x1p+401};
                    const double A_eq_ds[4] = {0x1p+657, 0.0, NAN, 0x1p+401};
                    for (int chol = 0; chol <= 1; ++chol) {
                        double B_eq_d[2] = {0x1p-950, 0x1p+1022};
                        feclearexcept(FE_ALL_EXCEPT);
                        int rce3 = chol ? ozaki_dposv_mxp(rctx, 2, 1, A_eq_ds, 2, B_eq_d, 2, &hopts, &iw17)
                                        : ozaki_dgesv_mxp(rctx, 2, 1, A_eq_dg, 2, B_eq_d, 2, &hopts, &iw17);
                        int fe3 = fetestexcept(FE_OVERFLOW | FE_INVALID);
                        if (rce3 != 0 || fe3 != 0 ||
                            fabs(B_eq_d[1] - 0x1p+621) > 4.0 * DBL_EPSILON * 0x1p+621) {
                            fesetround(saved_rd);
                            fprintf(stderr, "W17_EQ_DIAG_FAIL rm=%d chol=%d rc=%d f=0x%x x=[%a,%a]\n",
                                    ri, chol, rce3, fe3, B_eq_d[0], B_eq_d[1]);
                            return 1;
                        }
                    }
                }

                /* H2 LU: [[1,-2^-960],[0,1]], b=(0, 2^960) -> exact (1, 2^960) */
                const double A_w17h2[4] = {1.0, 0.0, -0x1p-960, 1.0};
                double B_w17h2[2] = {0.0, 0x1p+960};
                int rc3 = ozaki_dgesv_mxp(rctx, 2, 1, A_w17h2, 2, B_w17h2, 2, &hopts, &iw17);
                if (rc3 != 0 || B_w17h2[0] != 1.0 || B_w17h2[1] != 0x1p+960 || iw17.final_hpl_err != 0.0) {
                    fesetround(saved_rd);
                    fprintf(stderr, "W17_H2_NEAR_UNIT_FAIL rm=%d rc=%d x=[%a,%a] hpl=%g\n",
                            ri, rc3, B_w17h2[0], B_w17h2[1], iw17.final_hpl_err);
                    return 1;
                }

                /* H3 LU & Cholesky: diag(2^+-1000, 1, 1), b=(0, 2^-900, 2^900) */
                const double d0_vals[2] = {0x1p+1000, 0x1p-1000};
                for (int di = 0; di < 2; ++di) {
                    const double A_h3g[9] = {d0_vals[di], 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0};
                    const double A_h3s[9] = {d0_vals[di], 0.0, 0.0, NAN, 1.0, 0.0, NAN, NAN, 1.0};
                    for (int chol = 0; chol <= 1; ++chol) {
                        double B_h3[3] = {0.0, 0x1p-900, 0x1p+900};
                        int rc4 = chol ? ozaki_dposv_mxp(rctx, 3, 1, A_h3s, 3, B_h3, 3, &hopts, &iw17)
                                       : ozaki_dgesv_mxp(rctx, 3, 1, A_h3g, 3, B_h3, 3, &hopts, &iw17);
                        if (rc4 != 0 || B_h3[0] != 0.0 || B_h3[1] != 0x1p-900 || B_h3[2] != 0x1p+900 ||
                            iw17.final_hpl_err != 0.0) {
                            fesetround(saved_rd);
                            fprintf(stderr, "W17_H3_DIAG_FAIL rm=%d di=%d chol=%d rc=%d x=[%a,%a,%a]\n",
                                    ri, di, chol, rc4, B_h3[0], B_h3[1], B_h3[2]);
                            return 1;
                        }
                    }
                }

                /* M2: H=2^1020 pre-scaled cancellation without DBL_MIN */
                double A_w17m2[16];
                memset(A_w17m2, 0, sizeof(A_w17m2));
                A_w17m2[0 * 4 + 0] = -H * u;
                A_w17m2[1 * 4 + 0] = -H * v;
                A_w17m2[2 * 4 + 0] =  H * u;
                A_w17m2[3 * 4 + 0] =  H;
                A_w17m2[1 * 4 + 1] =  H;
                A_w17m2[2 * 4 + 2] =  H;
                A_w17m2[3 * 4 + 3] =  H;
                const double b_w17m2[4] = {H, H, H, H};
                double hm17 = ozaki_mxp_hpl_error_general(4, 1, A_w17m2, 4, x_m2, 4, b_w17m2, 4);
                if (!(hm17 >= 0x1p-91 && hm17 <= 0x1p-89)) {
                    fesetround(saved_rd);
                    fprintf(stderr, "W17_M2_PRESCALED_CANCEL_FAIL rm=%d hpl=%a\n", ri, hm17);
                    return 1;
                }
            }

            /* Wave 15 review: coupled extreme-spread SPD/general + nrhs=4 batched IR/Krylov +
             * mixed-range multi-RHS Stage-1 escalation (only last column >80-bit spread). */
            {
                const double Ac1_g[4] = {0x1p+500, 0x1p-51, 0x1p-51, 0x1p-600};
                const double Ac1_s[4] = {0x1p+500, 0x1p-51, NAN,     0x1p-600};
                const double Bc1[8] = {
                    1.5 * 0x1p+500, 1.5 * 0x1p-50,
                    1.5 * 0x1p-50,  1.5 * 0x1p-600,
                    0x1p+50 + 0.5,  0x1p-501 + 0x1p-550,
                    0x1p+510 + 0x1p+499, 0x1p-41 + 0x1p-50
                };
                const double Xc1_ref[8] = {
                    1.0,      0x1p+550,
                    0x1p-550, 1.0,
                    0x1p-450, 0x1p+50,
                    0x1p+10,  0x1p+550
                };
                const double Ac2_g[4] = {0x1p+1022, 0x1p+480, 0x1p+480, 0x1p-60};
                const double Ac2_s[4] = {0x1p+1022, 0x1p+480, NAN,      0x1p-60};
                const double Bc2[4] = {1.25 * 0x1p+1022, 0x1p+481, 1.25 * 0x1p+482, 0x1p-59};
                const double Xc2_ref[4] = {1.0, 0x1p+540, 0x1p-540, 1.0};
                const double Am4_g[4] = {0x1p+500, 0.0, 0.0, 0x1p-700};
                const double Am4_s[4] = {0x1p+500, 0.0, NAN, 0x1p-700};
                const double Bm4[8] = {
                    0x1p+50,  0x1p-500,
                    0x1p+500, 0x1p-700,
                    0.0,      1.0,
                    0x1p-200, 0x1p-700
                };
                const double Xm4_ref[8] = {
                    0x1p-450, 0x1p+200,
                    1.0,      1.0,
                    0.0,      0x1p+700,
                    0x1p-700, 1.0
                };
                const double I2_g[4] = {1.0, 0.0, 0.0, 1.0};
                const double I2_s[4] = {1.0, 0.0, NAN, 1.0};
                const double Bmix[8] = {1.0, 1.0, 2.0, 3.0, 4.0, 5.0, 0x1p+1023, 0x1p-60};

                for (int pi = 0; pi < n_w15_precs; ++pi) {
                    ozaki_mxp_options_t opts;
                    ozaki_mxp_options_init(&opts);
                    opts.stage1_prec = w15_precs[pi];
                    for (int chol = 0; chol <= 1; ++chol) {
                        double X1[8], X2[4], X4[8], Xm[8];
                        memcpy(X1, Bc1, sizeof(X1));
                        memcpy(X2, Bc2, sizeof(X2));
                        memcpy(X4, Bm4, sizeof(X4));
                        memcpy(Xm, Bmix, sizeof(Xm));
                        ozaki_mxp_info_t i1 = {0}, i2 = {0}, i4 = {0}, im = {0};
                        int rc1 = chol ? ozaki_dposv_mxp(rctx, 2, 4, Ac1_s, 2, X1, 2, &opts, &i1)
                                       : ozaki_dgesv_mxp(rctx, 2, 4, Ac1_g, 2, X1, 2, &opts, &i1);
                        int rc2 = chol ? ozaki_dposv_mxp(rctx, 2, 2, Ac2_s, 2, X2, 2, &opts, &i2)
                                       : ozaki_dgesv_mxp(rctx, 2, 2, Ac2_g, 2, X2, 2, &opts, &i2);
                        int rc4 = chol ? ozaki_dposv_mxp(rctx, 2, 4, Am4_s, 2, X4, 2, &opts, &i4)
                                       : ozaki_dgesv_mxp(rctx, 2, 4, Am4_g, 2, X4, 2, &opts, &i4);
                        int rcm = chol ? ozaki_dposv_mxp(rctx, 2, 4, I2_s,  2, Xm, 2, &opts, &im)
                                       : ozaki_dgesv_mxp(rctx, 2, 4, I2_g,  2, Xm, 2, &opts, &im);
                        if (rc1 != 0 || rc2 != 0 || rc4 != 0 || rcm != 0 ||
                            !isfinite(i1.final_hpl_err) || i1.final_hpl_err > 1.0 ||
                            !isfinite(i2.final_hpl_err) || i2.final_hpl_err > 1.0 ||
                            i4.final_hpl_err != 0.0 || im.final_hpl_err != 0.0) {
                            fesetround(saved_rd);
                            fprintf(stderr, "W15_COUPLED_RC_FAIL rm=%d prec=%d chol=%d rcs=%d,%d,%d,%d\n",
                                    ri, w15_precs[pi], chol, rc1, rc2, rc4, rcm);
                            return 1;
                        }
                        for (int k = 0; k < 8; ++k) {
                            double r1 = fabs(X1[k] - Xc1_ref[k]) / fabs(Xc1_ref[k]);
                            if (!(r1 <= 16.0 * DBL_EPSILON) || X4[k] != Xm4_ref[k] || Xm[k] != Bmix[k]) {
                                fesetround(saved_rd);
                                fprintf(stderr, "W15_COUPLED_VAL_FAIL rm=%d prec=%d chol=%d k=%d r1=%g x4=%a xm=%a\n",
                                        ri, w15_precs[pi], chol, k, r1, X4[k], Xm[k]);
                                return 1;
                            }
                        }
                        for (int k = 0; k < 4; ++k) {
                            double r2 = fabs(X2[k] - Xc2_ref[k]) / fabs(Xc2_ref[k]);
                            if (!(r2 <= 16.0 * DBL_EPSILON)) {
                                fesetround(saved_rd);
                                fprintf(stderr, "W15_COUPLED2_VAL_FAIL rm=%d prec=%d chol=%d k=%d r2=%g\n",
                                        ri, w15_precs[pi], chol, k, r2);
                                return 1;
                            }
                        }
                    }
                }
            }
        }
        fesetround(saved_rd);
    }

    printf("EXTREME_BOUNDARY_REGRESSIONS (TRSM recip + neg-shift + directed norm + fenv + Wave 14-15) PASS\n");
    return 0;
}

static uint64_t hash_f64_buf(const double *buf, size_t n) {
    uint64_t h = 0xcbf29ce484222325ULL;
    for (size_t i = 0; i < n; ++i) {
        uint64_t u = 0;
        memcpy(&u, &buf[i], sizeof(u));
        h ^= u;
        h *= 0x100000001b3ULL;
    }
    return h;
}

static int test_single_rhs_residual_4096(ozaki_blas_ctx_t *ctx, int has_hybrid) {
    const int n_list[2] = {4096, 4103};
    const int N_MAX = 4103, LDA_MAX = N_MAX + 13, LDB_MAX = N_MAX + 7, NRHS_MAX = 4;
    const double CANARY = 421.75;
    double *A  = (double *)malloc((size_t)LDA_MAX * (size_t)N_MAX * sizeof(double));
    double *B0 = (double *)malloc((size_t)LDB_MAX * (size_t)NRHS_MAX * sizeof(double));
    double *X  = (double *)malloc((size_t)LDB_MAX * (size_t)NRHS_MAX * sizeof(double));
    if (!A || !B0 || !X) {
        free(A); free(B0); free(X);
        return 1;
    }

    int saved_rd = fegetround();
    int rc_out = 0;

    for (int ni = 0; ni < 2 && !rc_out; ++ni) {
        const int N = n_list[ni];
        const int LDA = N + 13;
        const int LDB = N + 7;
        const size_t n_a = (size_t)LDA * (size_t)N;
        const int nrhs_cases[3] = {1, 2, 3};
        const int n_nrhs = 3;

        for (int chol = 0; chol <= 1 && !rc_out; ++chol) {
            uint64_t rng = (chol ? 0x19B2ULL : 0x19A1ULL) + (uint64_t)ni * 0x100ULL;
            for (int j = 0; j < N; ++j) {
                for (int i = 0; i < LDA; ++i) {
                    if (i >= N) A[(size_t)j * (size_t)LDA + (size_t)i] = CANARY;
                    else if (chol && i < j) A[(size_t)j * (size_t)LDA + (size_t)i] = NAN;
                    else if (i == j) A[(size_t)j * (size_t)LDA + (size_t)i] = (double)(N + 5);
                    else {
                        rng = rng * 6364136223846793005ULL + 1ULL;
                        A[(size_t)j * (size_t)LDA + (size_t)i] = ((double)(rng >> 11) * 0x1p-53) * 2.0 - 1.0;
                    }
                }
            }
            const uint64_t a_hash = hash_f64_buf(A, n_a);

            for (int ci = 0; ci < n_nrhs && !rc_out; ++ci) {
                const int nrhs = nrhs_cases[ci];
                for (int c = 0; c < nrhs; ++c) {
                    const double sc = (c == 1) ? 1e-3 : ((c == 2) ? 1e3 : 1.0);
                    for (int i = 0; i < LDB; ++i) {
                        if (i >= N) B0[(size_t)c * (size_t)LDB + (size_t)i] = CANARY;
                        else {
                            rng = rng * 6364136223846793005ULL + 1ULL;
                            B0[(size_t)c * (size_t)LDB + (size_t)i] =
                                (((double)(rng >> 11) * 0x1p-53) * 2.0 - 1.0) * sc;
                        }
                    }
                }

                const int precs[2] = {OZAKI_MXP_PREC_STAGE3_ONLY, OZAKI_MXP_PREC_FP32};
                const int exp_st[2] = {3, 1};
                const int n_st = has_hybrid ? 2 : 1;
                for (int si = 0; si < n_st && !rc_out; ++si) {
                    ozaki_mxp_options_t opts;
                    ozaki_mxp_options_init(&opts);
                    opts.stage1_prec = precs[si];
                    opts.target_hpl_err = 0.01;
                    memcpy(X, B0, (size_t)LDB * (size_t)nrhs * sizeof(double));
                    ozaki_mxp_info_t info = {0};
                    feclearexcept(FE_ALL_EXCEPT);
                    int rc = chol ? ozaki_dposv_mxp(ctx, N, nrhs, A, LDA, X, LDB, &opts, &info)
                                  : ozaki_dgesv_mxp(ctx, N, nrhs, A, LDA, X, LDB, &opts, &info);
                    int fex = fetestexcept(FE_OVERFLOW | FE_INVALID);
                    uint64_t mkl = (exp_st[si] == 3) ? ozaki_mxp_last_tier3_mkl_calls() : 0;
                    double hpl_exact = chol
                        ? ozaki_mxp_hpl_error_sym_lower(N, nrhs, A, LDA, X, LDB, B0, LDB)
                        : ozaki_mxp_hpl_error_general(N, nrhs, A, LDA, X, LDB, B0, LDB);
                    const double margin_bound = (16.0 + 2.0) / (double)N + 1e-12;
                    if (rc != 0 || info.stage_used != exp_st[si] || mkl != 0 || fex != 0 ||
                        hash_f64_buf(A, n_a) != a_hash ||
                        !isfinite(hpl_exact) || hpl_exact > 0.01 ||
                        !isfinite(info.final_hpl_err) || info.final_hpl_err > 0.01 ||
                        fabs(info.final_hpl_err - hpl_exact) > margin_bound) {
                        fprintf(stderr,
                                "SINGLE_RHS_4096_FAIL N=%d chol=%d nrhs=%d st=%d(got=%d) rc=%d "
                                "mkl=%llu fex=0x%x hpl=%.3e info_hpl=%.3e\n",
                                N, chol, nrhs, exp_st[si], info.stage_used, rc,
                                (unsigned long long)mkl, fex, hpl_exact, info.final_hpl_err);
                        rc_out = 1;
                    }
                    for (int c = 0; c < nrhs && !rc_out; ++c) {
                        for (int i = N; i < LDB; ++i) {
                            if (X[(size_t)c * (size_t)LDB + (size_t)i] != CANARY) {
                                fprintf(stderr, "SINGLE_RHS_4096_CANARY_FAIL N=%d chol=%d c=%d i=%d\n",
                                        N, chol, c, i);
                                rc_out = 1;
                                break;
                            }
                        }
                    }
                }
            }

            /* Boundary recheck near target=0.01 (s=14) and g=8 (target=0.005) + directed rounding bypass */
            if (ni == 0 && !rc_out) {
                for (int i = 0; i < LDB; ++i) {
                    if (i >= N) B0[i] = CANARY;
                    else {
                        rng = rng * 6364136223846793005ULL + 1ULL;
                        B0[i] = ((double)(rng >> 11) * 0x1p-53) * 2.0 - 1.0;
                    }
                }
                const struct { int s3; double target; } bnd_cases[2] = {
                    {14, 0.01},
                    {16, 0.005},
                };
                for (int bi = 0; bi < 2 && !rc_out; ++bi) {
                    ozaki_mxp_options_t opts;
                    ozaki_mxp_options_init(&opts);
                    opts.stage1_prec = OZAKI_MXP_PREC_STAGE3_ONLY;
                    opts.stage3_s = bnd_cases[bi].s3;
                    opts.target_hpl_err = bnd_cases[bi].target;
                    memcpy(X, B0, (size_t)LDB * sizeof(double));
                    ozaki_mxp_info_t info = {0};
                    feclearexcept(FE_ALL_EXCEPT);
                    int rc = chol ? ozaki_dposv_mxp(ctx, N, 1, A, LDA, X, LDB, &opts, &info)
                                  : ozaki_dgesv_mxp(ctx, N, 1, A, LDA, X, LDB, &opts, &info);
                    int fex = fetestexcept(FE_OVERFLOW | FE_INVALID);
                    uint64_t mkl = ozaki_mxp_last_tier3_mkl_calls();
                    double hpl_exact = chol
                        ? ozaki_mxp_hpl_error_sym_lower(N, 1, A, LDA, X, LDB, B0, LDB)
                        : ozaki_mxp_hpl_error_general(N, 1, A, LDA, X, LDB, B0, LDB);
                    const double margin_bound = (16.0 + 2.0) / (double)N + 1e-12;
                    if (rc != 0 || info.stage_used != 3 || mkl != 0 || fex != 0 ||
                        hash_f64_buf(A, n_a) != a_hash ||
                        !isfinite(hpl_exact) || hpl_exact > bnd_cases[bi].target ||
                        !isfinite(info.final_hpl_err) || info.final_hpl_err > bnd_cases[bi].target ||
                        fabs(info.final_hpl_err - hpl_exact) > margin_bound) {
                        fprintf(stderr,
                                "SINGLE_RHS_4096_BND_FAIL chol=%d s3=%d tgt=%.4f rc=%d mkl=%llu "
                                "fex=0x%x hpl=%.3e info=%.3e\n",
                                chol, bnd_cases[bi].s3, bnd_cases[bi].target, rc,
                                (unsigned long long)mkl, fex, hpl_exact, info.final_hpl_err);
                        rc_out = 1;
                    }
                    for (int i = N; i < LDB && !rc_out; ++i) {
                        if (X[i] != CANARY) rc_out = 1;
                    }
                }

                const int rmodes[3] = {FE_UPWARD, FE_DOWNWARD, FE_TOWARDZERO};
                for (int ri = 0; ri < 3 && !rc_out; ++ri) {
                    if (fesetround(rmodes[ri]) != 0) { rc_out = 1; break; }
                    ozaki_mxp_options_t opts;
                    ozaki_mxp_options_init(&opts);
                    opts.stage1_prec = OZAKI_MXP_PREC_STAGE3_ONLY;
                    opts.target_hpl_err = 0.01;
                    memcpy(X, B0, (size_t)LDB * sizeof(double));
                    ozaki_mxp_info_t info = {0};
                    feclearexcept(FE_ALL_EXCEPT);
                    int rc = chol ? ozaki_dposv_mxp(NULL, N, 1, A, LDA, X, LDB, &opts, &info)
                                  : ozaki_dgesv_mxp(NULL, N, 1, A, LDA, X, LDB, &opts, &info);
                    int fex = fetestexcept(FE_OVERFLOW | FE_INVALID);
                    uint64_t mkl = ozaki_mxp_last_tier3_mkl_calls();
                    double hpl_exact = chol
                        ? ozaki_mxp_hpl_error_sym_lower(N, 1, A, LDA, X, LDB, B0, LDB)
                        : ozaki_mxp_hpl_error_general(N, 1, A, LDA, X, LDB, B0, LDB);
                    if (rc != 0 || info.stage_used != 3 || mkl != 0 || fex != 0 ||
                        hash_f64_buf(A, n_a) != a_hash ||
                        !isfinite(hpl_exact) || hpl_exact > 0.01 ||
                        !isfinite(info.final_hpl_err) || info.final_hpl_err > 0.01 ||
                        fabs(info.final_hpl_err - hpl_exact) > 1e-4) {
                        fprintf(stderr,
                                "SINGLE_RHS_4096_RMODE_FAIL chol=%d rm=%d rc=%d mkl=%llu "
                                "fex=0x%x hpl=%.3e info=%.3e\n",
                                chol, ri, rc, (unsigned long long)mkl, fex, hpl_exact,
                                info.final_hpl_err);
                        rc_out = 1;
                    }
                    for (int i = N; i < LDB && !rc_out; ++i) {
                        if (X[i] != CANARY) rc_out = 1;
                    }
                }
                fesetround(saved_rd);
            }
        }
    }

    /* A1 regression: diagonal A = 3*I, b = 1 (LU gives x=fl(1/3), HPL=6.103515625e-5;
     * Cholesky via sqrt(3) gives HPL=1.220703125e-4) AND A = 9*I, b = 3 (exact sqrt(9)=3,
     * so BOTH LU and Cholesky give x=fl(1/3) with fl(9*x)-3==0 in fast grouped FMA and
     * exact HPL=6.103515625e-5). Tests nc=1 (col_grouped) and nc=4 (panel), sym=0/1. */
    if (!rc_out) {
        const int N = 4096, LDA = N + 13, LDB = N + 7;
        const int a1_nrhs[2] = {1, 4};
        const int precs[2] = {OZAKI_MXP_PREC_STAGE3_ONLY, OZAKI_MXP_PREC_FP32};
        const int n_st = has_hybrid ? 2 : 1;
        const struct { double d, rhs; } a1_mats[2] = {{3.0, 1.0}, {9.0, 3.0}};
        for (int mi = 0; mi < 2 && !rc_out; ++mi) {
            for (int chol = 0; chol <= 1 && !rc_out; ++chol) {
                for (int j = 0; j < N; ++j) {
                    for (int i = 0; i < LDA; ++i) {
                        if (i >= N) A[(size_t)j * (size_t)LDA + (size_t)i] = CANARY;
                        else if (chol && i < j) A[(size_t)j * (size_t)LDA + (size_t)i] = NAN;
                        else A[(size_t)j * (size_t)LDA + (size_t)i] = (i == j) ? a1_mats[mi].d : 0.0;
                    }
                }
                for (int ci = 0; ci < 2 && !rc_out; ++ci) {
                    const int nrhs = a1_nrhs[ci];
                    for (int c = 0; c < nrhs; ++c) {
                        for (int i = 0; i < LDB; ++i) {
                            B0[(size_t)c * (size_t)LDB + (size_t)i] = (i < N) ? a1_mats[mi].rhs : CANARY;
                        }
                    }
                    for (int si = 0; si < n_st && !rc_out; ++si) {
                        ozaki_mxp_options_t opts;
                        ozaki_mxp_options_init(&opts);
                        opts.stage1_prec = precs[si];
                        opts.target_hpl_err = 0.01;
                        memcpy(X, B0, (size_t)LDB * (size_t)nrhs * sizeof(double));
                        ozaki_mxp_info_t info = {0};
                        feclearexcept(FE_ALL_EXCEPT);
                        int rc = chol ? ozaki_dposv_mxp(ctx, N, nrhs, A, LDA, X, LDB, &opts, &info)
                                      : ozaki_dgesv_mxp(ctx, N, nrhs, A, LDA, X, LDB, &opts, &info);
                        int fex = fetestexcept(FE_OVERFLOW | FE_INVALID);
                        double hpl_exact = chol
                            ? ozaki_mxp_hpl_error_sym_lower(N, nrhs, A, LDA, X, LDB, B0, LDB)
                            : ozaki_mxp_hpl_error_general(N, nrhs, A, LDA, X, LDB, B0, LDB);
                        const double exp_hpl = 6.103515625e-5;
                        const int exact_third = (si == 0) && (mi == 1 || !chol);
                        const double hpl_tol = exact_third ? 1e-10 : ((16.0 + 2.0) / (double)N + 1e-12);
                        if (rc != 0 || fex != 0 ||
                            !isfinite(hpl_exact) || hpl_exact <= 5e-5 ||
                            (exact_third && fabs(hpl_exact - exp_hpl) > 1e-10) ||
                            !isfinite(info.final_hpl_err) || info.final_hpl_err <= 0.0 ||
                            fabs(info.final_hpl_err - hpl_exact) > hpl_tol) {
                            fprintf(stderr,
                                    "SINGLE_RHS_A1_DIAG3_FAIL mi=%d chol=%d nrhs=%d st=%d rc=%d fex=0x%x "
                                    "info_hpl=%.12e exact=%.12e\n",
                                    mi, chol, nrhs, precs[si], rc, fex, info.final_hpl_err, hpl_exact);
                            rc_out = 1;
                        }
                    }
                }
            }
        }
    }

    fesetround(saved_rd);
    free(A); free(B0); free(X);
    if (!rc_out) {
        printf("SINGLE_RHS_RESIDUAL_4096 (N=4096/4103 sym=0/1 NaN-upper nc=1/2/3 A1+bnd+rmodes+fenv) PASS\n");
    }
    return rc_out;
}

#ifdef TEST_MXP_NATIVE_ONLY

int main(void) {
    if (test_ws2_huge_extents() || test_stage3_polish_multi_rhs() ||
        test_ws2_known_system(NULL, 0, 3) || test_ws2_known_system(NULL, 1, 3) ||
        test_multirhs_blas3(NULL, 3) || test_inplace_lapack(NULL) ||
        test_extreme_boundary_regressions(NULL, 0) ||
        test_single_rhs_residual_4096(NULL, 0)) return 1;

    /* N=35, nb=16 forces both native TRSM paths to process a trailing block. */
    const char *const invalid[] = {"0", "-1"};
    for (size_t i = 0; i < sizeof(invalid) / sizeof(*invalid); ++i) {
        if (setenv("OZAKI_MXP_LU_AVX_LEAF", invalid[i], 1) ||
            setenv("OZAKI_MXP_CHOL_AVX_LEAF", invalid[i], 1) ||
            test_ws2_known_system(NULL, 0, 3) || test_ws2_known_system(NULL, 1, 3)) return 1;
    }
    return 0;
}

#else

#include <mkl.h>
#include <sys/wait.h>
#include <unistd.h>

#if defined(__SIZEOF_FLOAT128__) || defined(__FLOAT128__)
typedef __float128 test_quad_t;
#else
typedef long double test_quad_t;
#endif

static int test_stage3_nonfinite_hybrid(void) {
    const char *env = "OZAKI_MXP_NATIVE_INTERMEDIATE";
    const char *old = getenv(env);
    char *saved = old ? strdup(old) : NULL;
    if (old && !saved) return 1;
    if (setenv(env, "0", 1) != 0) {
        free(saved);
        return 1;
    }

    enum { LDB = 2 };
    const double a = 0.5;
    ozaki_mxp_options_t opts;
    ozaki_mxp_options_init(&opts);
    opts.stage1_prec = OZAKI_MXP_PREC_STAGE3_ONLY;
    int failed = 0;
    for (int chol = 0; chol <= 1; ++chol) {
        double b[LDB] = {DBL_MAX, 203.0};
        ozaki_mxp_info_t info = {0};
        const int rc = chol ? ozaki_dposv_mxp(NULL, 1, 1, &a, 1, b, LDB, &opts, &info)
                            : ozaki_dgesv_mxp(NULL, 1, 1, &a, 1, b, LDB, &opts, &info);
        if (rc != -10 || info.stage_used != 3 || info.final_hpl_err != INFINITY ||
            ozaki_mxp_last_tier3_mkl_calls() == 0 || b[0] != DBL_MAX || b[1] != 203.0) {
            fprintf(stderr, "Stage 3 hybrid overflow check failed: chol=%d rc=%d stage=%d hpl=%g b=%g\n",
                    chol, rc, info.stage_used, info.final_hpl_err, b[0]);
            failed = 1;
        }
    }
    const int restore_rc = saved ? setenv(env, saved, 1) : unsetenv(env);
    free(saved);
    return failed || restore_rc != 0;
}

static uint64_t g_rng = 0x9e3779b97f4a7c15ULL;

static uint64_t splitmix64(void) {
    uint64_t z = (g_rng += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static double rand_u(void) {
    return ((double)(splitmix64() >> 11) * (1.0 / 9007199254740992.0)) * 2.0 - 1.0;
}

static double rand_n(void) {
    double u1 = ((double)(splitmix64() >> 11) + 1.0) / 9007199254740993.0;
    double u2 = ((double)(splitmix64() >> 11)) / 9007199254740992.0;
    return sqrt(-2.0 * log(u1)) * cos(6.28318530717958647692 * u2);
}

static inline uint64_t f64_bits(double x) {
    uint64_t u = 0;
    memcpy(&u, &x, sizeof(u));
    return u;
}

static size_t count_f64_bit_diffs(const double *a, const double *b, size_t n) {
    size_t d = 0;
    for (size_t i = 0; i < n; ++i) {
        if (f64_bits(a[i]) != f64_bits(b[i])) d++;
    }
    return d;
}

static size_t count_c64_bit_diffs(const ozaki_complex64_t *a, const ozaki_complex64_t *b, size_t n) {
    size_t d = 0;
    for (size_t i = 0; i < n; ++i) {
        if (f64_bits(a[i].re) != f64_bits(b[i].re) || f64_bits(a[i].im) != f64_bits(b[i].im)) d++;
    }
    return d;
}

static ozaki_complex64_t *alloc_c64(size_t n) {
    size_t bytes = n * sizeof(ozaki_complex64_t);
    if (bytes == 0) bytes = 64;
    size_t r = ((bytes + 63u) / 64u) * 64u;
    ozaki_complex64_t *p = (ozaki_complex64_t *)aligned_alloc(64u, r);
    if (p) memset(p, 0, r);
    return p;
}

static double *alloc_f64(size_t n) {
    size_t bytes = n * sizeof(double);
    if (bytes == 0) bytes = 64;
    size_t r = ((bytes + 63u) / 64u) * 64u;
    double *p = (double *)aligned_alloc(64u, r);
    if (p) memset(p, 0, r);
    return p;
}

static void fill_c64_uniform(int order, int rows, int cols, ozaki_complex64_t *buf, int ld, uint64_t seed) {
    g_rng = seed;
    if (order == OZAKI_ROW_MAJOR) {
        for (int i = 0; i < rows; ++i) {
            for (int j = 0; j < cols; ++j) {
                buf[(size_t)i * ld + j].re = rand_u();
                buf[(size_t)i * ld + j].im = rand_u();
            }
            for (int j = cols; j < ld; ++j) {
                buf[(size_t)i * ld + j].re = 77777.5;
                buf[(size_t)i * ld + j].im = -88888.25;
            }
        }
    } else {
        for (int j = 0; j < cols; ++j) {
            for (int i = 0; i < rows; ++i) {
                buf[(size_t)j * ld + i].re = rand_u();
                buf[(size_t)j * ld + i].im = rand_u();
            }
            for (int i = rows; i < ld; ++i) {
                buf[(size_t)j * ld + i].re = 77777.5;
                buf[(size_t)j * ld + i].im = -88888.25;
            }
        }
    }
}

static int check_c64_canaries(int order, int rows, int cols, const ozaki_complex64_t *buf, int ld) {
    uint64_t er = f64_bits(77777.5), ei = f64_bits(-88888.25);
    if (order == OZAKI_ROW_MAJOR) {
        for (int i = 0; i < rows; ++i) {
            for (int j = cols; j < ld; ++j) {
                ozaki_complex64_t v = buf[(size_t)i * ld + j];
                if (f64_bits(v.re) != er || f64_bits(v.im) != ei) return -1;
            }
        }
    } else {
        for (int j = 0; j < cols; ++j) {
            for (int i = rows; i < ld; ++i) {
                ozaki_complex64_t v = buf[(size_t)j * ld + i];
                if (f64_bits(v.re) != er || f64_bits(v.im) != ei) return -1;
            }
        }
    }
    return 0;
}

static ozaki_complex64_t get_op_elem(int order, int trans, const ozaki_complex64_t *X, int ld, int r, int c) {
    int rr = (trans == OZAKI_CBLAS_NO_TRANS) ? r : c;
    int cc = (trans == OZAKI_CBLAS_NO_TRANS) ? c : r;
    ozaki_complex64_t v = (order == OZAKI_ROW_MAJOR)
        ? X[(size_t)rr * (size_t)ld + (size_t)cc]
        : X[(size_t)cc * (size_t)ld + (size_t)rr];
    if (trans == OZAKI_CONJ_TRANS) v.im = -v.im;
    return v;
}

static void ref_zgemm_quad(int order, int ta, int tb, int M, int N, int K,
                           ozaki_complex64_t alpha, const ozaki_complex64_t *A, int lda,
                           const ozaki_complex64_t *B, int ldb,
                           ozaki_complex64_t beta, ozaki_complex64_t *C, int ldc) {
    test_quad_t ar = (test_quad_t)alpha.re, ai = (test_quad_t)alpha.im;
    test_quad_t br = (test_quad_t)beta.re,  bi = (test_quad_t)beta.im;
    for (int i = 0; i < M; ++i) {
        for (int j = 0; j < N; ++j) {
            test_quad_t sr = (test_quad_t)0.0, si = (test_quad_t)0.0;
            for (int k = 0; k < K; ++k) {
                ozaki_complex64_t av = get_op_elem(order, ta, A, lda, i, k);
                ozaki_complex64_t bv = get_op_elem(order, tb, B, ldb, k, j);
                test_quad_t a_r = (test_quad_t)av.re, a_i = (test_quad_t)av.im;
                test_quad_t b_r = (test_quad_t)bv.re, b_i = (test_quad_t)bv.im;
                sr += a_r * b_r - a_i * b_i;
                si += a_r * b_i + a_i * b_r;
            }
            size_t idx = (order == OZAKI_ROW_MAJOR)
                ? ((size_t)i * (size_t)ldc + (size_t)j)
                : ((size_t)j * (size_t)ldc + (size_t)i);
            test_quad_t cr = (test_quad_t)C[idx].re, ci = (test_quad_t)C[idx].im;
            test_quad_t out_r = (ar * sr - ai * si) + (br * cr - bi * ci);
            test_quad_t out_i = (ar * si + ai * sr) + (br * ci + bi * cr);
            C[idx].re = (double)out_r;
            C[idx].im = (double)out_i;
        }
    }
}

static double c64_frob_diff(int order, int M, int N,
                            const ozaki_complex64_t *G, int ldg,
                            const ozaki_complex64_t *R, int ldr,
                            double *out_re_diff, double *out_im_diff) {
    double esq = 0.0, rsq = 0.0;
    double esq_r = 0.0, rsq_r = 0.0, esq_i = 0.0, rsq_i = 0.0;
    for (int i = 0; i < M; ++i) {
        for (int j = 0; j < N; ++j) {
            size_t ig = (order == OZAKI_ROW_MAJOR) ? ((size_t)i * ldg + j) : ((size_t)j * ldg + i);
            size_t ir = (order == OZAKI_ROW_MAJOR) ? ((size_t)i * ldr + j) : ((size_t)j * ldr + i);
            double dr = G[ig].re - R[ir].re;
            double di = G[ig].im - R[ir].im;
            if (!isfinite(dr) || !isfinite(di)) return INFINITY;
            esq_r += dr * dr; rsq_r += R[ir].re * R[ir].re;
            esq_i += di * di; rsq_i += R[ir].im * R[ir].im;
            esq += dr * dr + di * di;
            rsq += R[ir].re * R[ir].re + R[ir].im * R[ir].im;
        }
    }
    if (out_re_diff) *out_re_diff = (rsq_r > 0.0) ? sqrt(esq_r / rsq_r) : sqrt(esq_r);
    if (out_im_diff) *out_im_diff = (rsq_i > 0.0) ? sqrt(esq_i / rsq_i) : sqrt(esq_i);
    return (rsq > 0.0) ? sqrt(esq / rsq) : sqrt(esq);
}

/* Overflow/underflow-safe relative Frobenius diff for extreme scales (1e-150, 1e+150) */
static double c64_frob_diff_scaled(int order, int M, int N,
                                   const ozaki_complex64_t *G, int ldg,
                                   const ozaki_complex64_t *R, int ldr,
                                   double *out_re_diff, double *out_im_diff) {
    double max_r = 0.0, max_re = 0.0, max_im = 0.0;
    for (int i = 0; i < M; ++i) {
        for (int j = 0; j < N; ++j) {
            size_t ig = (order == OZAKI_ROW_MAJOR) ? ((size_t)i * ldg + j) : ((size_t)j * ldg + i);
            size_t ir = (order == OZAKI_ROW_MAJOR) ? ((size_t)i * ldr + j) : ((size_t)j * ldr + i);
            if (!isfinite(G[ig].re) || !isfinite(G[ig].im) ||
                !isfinite(R[ir].re) || !isfinite(R[ir].im)) return INFINITY;
            double ar = fabs(R[ir].re), ai = fabs(R[ir].im);
            if (ar > max_re) max_re = ar;
            if (ai > max_im) max_im = ai;
            if (ar > max_r)  max_r  = ar;
            if (ai > max_r)  max_r  = ai;
        }
    }
    double sc = (max_r > 0.0) ? ldexp(1.0, -ilogb(max_r)) : 1.0;
    double sc_r = (max_re > 0.0) ? ldexp(1.0, -ilogb(max_re)) : 1.0;
    double sc_i = (max_im > 0.0) ? ldexp(1.0, -ilogb(max_im)) : 1.0;
    double esq = 0.0, rsq = 0.0, esq_r = 0.0, rsq_r = 0.0, esq_i = 0.0, rsq_i = 0.0;
    for (int i = 0; i < M; ++i) {
        for (int j = 0; j < N; ++j) {
            size_t ig = (order == OZAKI_ROW_MAJOR) ? ((size_t)i * ldg + j) : ((size_t)j * ldg + i);
            size_t ir = (order == OZAKI_ROW_MAJOR) ? ((size_t)i * ldr + j) : ((size_t)j * ldr + i);
            double gr = G[ig].re * sc, gi = G[ig].im * sc;
            double rr = R[ir].re * sc, ri = R[ir].im * sc;
            double dr = gr - rr, di = gi - ri;
            esq += dr * dr + di * di;
            rsq += rr * rr + ri * ri;

            double dr2 = G[ig].re * sc_r - R[ir].re * sc_r;
            double rr2 = R[ir].re * sc_r;
            esq_r += dr2 * dr2; rsq_r += rr2 * rr2;

            double di2 = G[ig].im * sc_i - R[ir].im * sc_i;
            double ri2 = R[ir].im * sc_i;
            esq_i += di2 * di2; rsq_i += ri2 * ri2;
        }
    }
    if (out_re_diff) *out_re_diff = (rsq_r > 0.0) ? sqrt(esq_r / rsq_r) : sqrt(esq_r);
    if (out_im_diff) *out_im_diff = (rsq_i > 0.0) ? sqrt(esq_i / rsq_i) : sqrt(esq_i);
    return (rsq > 0.0) ? sqrt(esq / rsq) : sqrt(esq);
}

static const char *tr_ch(int t) {
    if (t == OZAKI_CBLAS_NO_TRANS) return "N";
    if (t == OZAKI_CBLAS_TRANS)    return "T";
    return "C";
}

/* ============================================================================
 * Test 1: ZGEMM 9 Transposes x Row/ColMajor x Complex alpha/beta x 2M/4M
 * ============================================================================ */

static int test_zgemm_matrix(int test_nt) {
    printf("[1/8] Testing ZGEMM 2M(s=17,18) & 4M(s=16): 9 transposes x Row/ColMajor x complex alpha/beta vs quad & MKL...\n");

    /* 1a. Verify Gaussian-CRT 4k+1 moduli algebraic identities */
    const int s_checks[3] = {15, 17, 18};
    for (int si = 0; si < 3; ++si) {
        ozaki_z2m_moduli_table_t tbl;
        if (ozaki_z2m_moduli_init(s_checks[si], &tbl) != 0) {
            fprintf(stderr, "FAIL: ozaki_z2m_moduli_init(%d) failed\n", s_checks[si]);
            return 1;
        }
        for (int t = 0; t < tbl.s; ++t) {
            uint32_t m = tbl.m[t], r = tbl.r[t], i2 = tbl.inv2[t], i2r = tbl.inv2r[t];
            if (((r * r) % m) != (m - 1u) || ((2u * i2) % m) != 1u || ((2u * r * i2r) % m) != 1u) {
                fprintf(stderr, "FAIL: Gaussian-CRT identity failed at s=%d t=%d m=%u r=%u\n",
                        s_checks[si], t, m, r);
                return 1;
            }
        }
    }

    ozaki_blas_ctx_t *ctx = ozaki_blas_ctx_create(test_nt, OZAKI_NUMA_AUTO, 0, 0, 0, 18);
    if (!ctx) {
        fprintf(stderr, "FAIL: ctx create failed in test_zgemm_matrix\n");
        return 1;
    }
    mkl_set_dynamic(0);
    mkl_set_num_threads(test_nt);

    const int orders[2] = {OZAKI_ROW_MAJOR, OZAKI_COL_MAJOR};
    const int trans[3]  = {OZAKI_CBLAS_NO_TRANS, OZAKI_CBLAS_TRANS, OZAKI_CONJ_TRANS};
    const ozaki_complex64_t alphas[3] = {{0.0, 0.0}, {1.0, 0.0}, {-1.25, 0.75}};
    const ozaki_complex64_t betas[3]  = {{0.0, 0.0}, {1.0, 0.0}, {0.5, -1.5}};

    const int M = 97, N = 89, K = 113;
    const int pad = 11;
    double worst_2m17 = 0.0, worst_2m18 = 0.0, worst_4m = 0.0, worst_mkl_q = 0.0, worst_2m18_q = 0.0;
    int total_cases = 0;

    for (int oi = 0; oi < 2; ++oi) {
        int ord = orders[oi];
        int ldc = ((ord == OZAKI_ROW_MAJOR) ? N : M) + pad;
        size_t szC = (size_t)((ord == OZAKI_ROW_MAJOR) ? M : N) * (size_t)ldc;
        ozaki_complex64_t *C_init = alloc_c64(szC);
        ozaki_complex64_t *C_mkl  = alloc_c64(szC);
        ozaki_complex64_t *C_quad = alloc_c64(szC);
        ozaki_complex64_t *C_oz   = alloc_c64(szC);
        if (!C_init || !C_mkl || !C_quad || !C_oz) return 1;
        fill_c64_uniform(ord, M, N, C_init, ldc, 0xA001ULL + (uint64_t)oi * 71ULL);

        for (int tai = 0; tai < 3; ++tai) {
            for (int tbi = 0; tbi < 3; ++tbi) {
                int ta = trans[tai], tb = trans[tbi];
                int ar = (ta == OZAKI_CBLAS_NO_TRANS) ? M : K;
                int ac = (ta == OZAKI_CBLAS_NO_TRANS) ? K : M;
                int br = (tb == OZAKI_CBLAS_NO_TRANS) ? K : N;
                int bc = (tb == OZAKI_CBLAS_NO_TRANS) ? N : K;
                int lda = ((ord == OZAKI_ROW_MAJOR) ? ac : ar) + pad;
                int ldb = ((ord == OZAKI_ROW_MAJOR) ? bc : br) + pad;
                size_t szA = (size_t)((ord == OZAKI_ROW_MAJOR) ? ar : ac) * (size_t)lda;
                size_t szB = (size_t)((ord == OZAKI_ROW_MAJOR) ? br : bc) * (size_t)ldb;

                ozaki_complex64_t *A = alloc_c64(szA);
                ozaki_complex64_t *B = alloc_c64(szB);
                if (!A || !B) return 1;
                fill_c64_uniform(ord, ar, ac, A, lda, 0xB001ULL + (uint64_t)(oi * 31 + tai * 7 + tbi));
                fill_c64_uniform(ord, br, bc, B, ldb, 0xC001ULL + (uint64_t)(oi * 37 + tai * 11 + tbi));

                /* Check all 3x3 alpha/beta on (N,N) & (C,T); representative complex alpha/beta on all 9 */
                for (int ai = 0; ai < 3; ++ai) {
                    for (int bi = 0; bi < 3; ++bi) {
                        if (!((tai == 0 && tbi == 0) || (tai == 2 && tbi == 1)) && !(ai == 2 && bi == 2)) {
                            continue;
                        }
                        ozaki_complex64_t alpha = alphas[ai], beta = betas[bi];

                        memcpy(C_mkl, C_init, szC * sizeof(ozaki_complex64_t));
                        cblas_zgemm((CBLAS_LAYOUT)ord, (CBLAS_TRANSPOSE)ta, (CBLAS_TRANSPOSE)tb,
                                    M, N, K, &alpha, A, lda, B, ldb, &beta, C_mkl, ldc);

                        int do_quad = (ai == 2 && bi == 2 && (tai == 0 || tai == 2));
                        if (do_quad) {
                            memcpy(C_quad, C_init, szC * sizeof(ozaki_complex64_t));
                            ref_zgemm_quad(ord, ta, tb, M, N, K, alpha, A, lda, B, ldb, beta, C_quad, ldc);
                            double qm = c64_frob_diff(ord, M, N, C_mkl, ldc, C_quad, ldc, NULL, NULL);
                            if (qm > worst_mkl_q) worst_mkl_q = qm;
                        }

                        const struct { int algo; int s; const char *name; } modes[3] = {
                            {OZAKI_ZGEMM_ALGO_2M, 17, "2M_s17"},
                            {OZAKI_ZGEMM_ALGO_2M, 18, "2M_s18"},
                            {OZAKI_ZGEMM_ALGO_4M, 16, "4M_s16"}
                        };
                        for (int mi = 0; mi < 3; ++mi) {
                            ozaki_zgemm_options_t zopts;
                            ozaki_zgemm_options_init(&zopts);
                            zopts.algo = modes[mi].algo;
                            zopts.s    = modes[mi].s;
                            ozaki_zgemm_info_t zinfo;
                            memcpy(C_oz, C_init, szC * sizeof(ozaki_complex64_t));
                            if (ozaki_blas_zgemm(ctx, ord, ta, tb, M, N, K,
                                                 alpha, A, lda, B, ldb, beta, C_oz, ldc,
                                                 &zopts, &zinfo) != 0) {
                                fprintf(stderr, "FAIL: zgemm %s %s%s ord=%d failed\n",
                                        modes[mi].name, tr_ch(ta), tr_ch(tb), ord);
                                return 1;
                            }
                            if (check_c64_canaries(ord, M, N, C_oz, ldc) != 0) {
                                fprintf(stderr, "FAIL: zgemm canary overwritten %s\n", modes[mi].name);
                                return 1;
                            }
                            double fd = c64_frob_diff(ord, M, N, C_oz, ldc, C_mkl, ldc, NULL, NULL);
                            if (mi == 0 && fd > worst_2m17) worst_2m17 = fd;
                            if (mi == 1 && fd > worst_2m18) worst_2m18 = fd;
                            if (mi == 2 && fd > worst_4m)   worst_4m   = fd;
                            if (isnan(fd) || fd >= 1e-14) {
                                fprintf(stderr, "FAIL: zgemm %s %s%s ord=%d a=(%.2f,%.2f) b=(%.2f,%.2f) FrobDiff=%.3e\n",
                                        modes[mi].name, tr_ch(ta), tr_ch(tb), ord,
                                        alpha.re, alpha.im, beta.re, beta.im, fd);
                                return 1;
                            }
                            if (do_quad && mi == 1) {
                                double fq = c64_frob_diff(ord, M, N, C_oz, ldc, C_quad, ldc, NULL, NULL);
                                if (fq > worst_2m18_q) worst_2m18_q = fq;
                                if (isnan(fq) || fq >= 1e-14) {
                                    fprintf(stderr, "FAIL: zgemm 2M_s18 vs quad FrobDiff=%.3e\n", fq);
                                    return 1;
                                }
                            }
                            total_cases++;
                        }
                    }
                }
                free(A); free(B);
            }
        }
        free(C_init); free(C_mkl); free(C_quad); free(C_oz);
    }

    ozaki_blas_ctx_destroy(ctx);
    printf("      PASS: %d ZGEMM cases (9 trans x Row/Col x alpha/beta, canaries OK) — "
           "worst vs MKL: 2M17=%.2e 2M18=%.2e 4M16=%.2e; vs quad: 2M18=%.2e (MKL=%.2e)!\n",
           total_cases, worst_2m17, worst_2m18, worst_4m, worst_2m18_q, worst_mkl_q);
    return 0;
}

/* ============================================================================
 * Test 2: ZGEMM 2M -> 4M Auto-Imbalance Fallback & Non-Finite C-Atomicity
 * ============================================================================ */

static int test_zgemm_imbalance_and_nonfinite(int test_nt) {
    printf("[2/8] Testing ZGEMM 2M->4M auto-imbalance fallback (1e12/1e-12, phi=3, pure Re/Im) & NaN atomicity...\n");
    const int M = 192, N = 160, K = 224;
    ozaki_blas_ctx_t *ctx = ozaki_blas_ctx_create(test_nt, OZAKI_NUMA_AUTO, 0, 0, 0, 18);
    if (!ctx) return 1;

    ozaki_complex64_t *A      = alloc_c64((size_t)M * K);
    ozaki_complex64_t *B      = alloc_c64((size_t)K * N);
    ozaki_complex64_t *C_orig = alloc_c64((size_t)M * N);
    ozaki_complex64_t *C_oz   = alloc_c64((size_t)M * N);
    ozaki_complex64_t *C_ref  = alloc_c64((size_t)M * N);
    if (!A || !B || !C_orig || !C_oz || !C_ref) return 1;

    fill_c64_uniform(OZAKI_ROW_MAJOR, M, N, C_orig, N, 0xD001ULL);
    ozaki_complex64_t alpha = {1.25, -0.5}, beta = {-0.75, 0.25};
    ozaki_zgemm_options_t zopts;
    ozaki_zgemm_options_init(&zopts);
    ozaki_zgemm_info_t zinfo;

    const struct {
        const char *name;
        double re_scale, im_scale, phi;
        int expect_fallback;
        double tol;
    } cases[5] = {
        {"imbalance_Re1e12_Im1e-12", 1e12,  1e-12, 0.0, 1, 1e-14},
        {"imbalance_Re1e-12_Im1e12", 1e-12, 1e12,  0.0, 1, 1e-14},
        {"pure_real",                1.0,   0.0,   0.0, 0, 1e-14},
        {"pure_imag",                0.0,   1.0,   0.0, 0, 1e-14},
        {"wide_phi3",                1.0,   1.0,   3.0, -1, 1e-13},
    };

    for (int ci = 0; ci < 5; ++ci) {
        g_rng = 0xE100ULL + (uint64_t)ci * 97ULL;
        for (size_t i = 0; i < (size_t)M * K; ++i) {
            if (cases[ci].phi > 0.0) {
                A[i].re = (rand_u() * 0.5) * exp(cases[ci].phi * rand_n());
                A[i].im = (rand_u() * 0.5) * exp(cases[ci].phi * rand_n());
            } else {
                A[i].re = rand_u() * cases[ci].re_scale;
                A[i].im = rand_u() * cases[ci].im_scale;
            }
        }
        for (size_t i = 0; i < (size_t)K * N; ++i) {
            if (cases[ci].phi > 0.0) {
                B[i].re = (rand_u() * 0.5) * exp(cases[ci].phi * rand_n());
                B[i].im = (rand_u() * 0.5) * exp(cases[ci].phi * rand_n());
            } else {
                B[i].re = rand_u() * cases[ci].re_scale;
                B[i].im = rand_u() * cases[ci].im_scale;
            }
        }

        memcpy(C_ref, C_orig, (size_t)M * N * sizeof(ozaki_complex64_t));
        memcpy(C_oz,  C_orig, (size_t)M * N * sizeof(ozaki_complex64_t));
        cblas_zgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, M, N, K,
                    &alpha, A, K, B, N, &beta, C_ref, N);
        if (ozaki_blas_zgemm(ctx, OZAKI_ROW_MAJOR, OZAKI_CBLAS_NO_TRANS, OZAKI_CBLAS_NO_TRANS,
                             M, N, K, alpha, A, K, B, N, beta, C_oz, N, &zopts, &zinfo) != 0) {
            fprintf(stderr, "FAIL: zgemm %s returned error\n", cases[ci].name);
            return 1;
        }

        if (cases[ci].expect_fallback == 1 &&
            (zinfo.fell_back_imbalance != 1 || zinfo.actual_algo != OZAKI_ZGEMM_ALGO_4M)) {
            fprintf(stderr, "FAIL: %s did not fall back to 4M (fb=%d algo=%d)\n",
                    cases[ci].name, zinfo.fell_back_imbalance, zinfo.actual_algo);
            return 1;
        }
        if (cases[ci].expect_fallback == 0 &&
            (zinfo.fell_back_imbalance != 0 || zinfo.actual_algo != OZAKI_ZGEMM_ALGO_2M)) {
            fprintf(stderr, "FAIL: %s unexpectedly fell back from 2M (fb=%d algo=%d)\n",
                    cases[ci].name, zinfo.fell_back_imbalance, zinfo.actual_algo);
            return 1;
        }

        double dre = 0.0, dim = 0.0;
        double fd = c64_frob_diff(OZAKI_ROW_MAJOR, M, N, C_oz, N, C_ref, N, &dre, &dim);
        if (isnan(fd) || fd >= cases[ci].tol || dre >= cases[ci].tol || dim >= cases[ci].tol) {
            fprintf(stderr, "FAIL: %s accuracy failed (frob=%.3e re=%.3e im=%.3e tol=%.1e)\n",
                    cases[ci].name, fd, dre, dim, cases[ci].tol);
            return 1;
        }
        printf("      - %-24s: algo=%s fb_imb=%d s=%d frob=%.2e (re=%.2e im=%.2e)\n",
               cases[ci].name,
               zinfo.actual_algo == OZAKI_ZGEMM_ALGO_4M ? "4M" : "2M",
               zinfo.fell_back_imbalance, zinfo.actual_s, fd, dre, dim);
    }

    /* Non-finite C-atomicity with beta != 0 (both 2M AUTO and forced 4M) */
    fill_c64_uniform(OZAKI_ROW_MAJOR, M, K, A, K, 0xF101ULL);
    fill_c64_uniform(OZAKI_ROW_MAJOR, K, N, B, N, 0xF102ULL);
    A[(size_t)(M - 3) * K + 17].im = NAN;
    const int algos[2] = {OZAKI_ZGEMM_ALGO_AUTO, OZAKI_ZGEMM_ALGO_4M};
    for (int ai = 0; ai < 2; ++ai) {
        ozaki_zgemm_options_t ao;
        ozaki_zgemm_options_init(&ao);
        ao.algo = algos[ai];
        memcpy(C_oz, C_orig, (size_t)M * N * sizeof(ozaki_complex64_t));
        int rc = ozaki_blas_zgemm(ctx, OZAKI_ROW_MAJOR, OZAKI_CBLAS_NO_TRANS, OZAKI_CBLAS_NO_TRANS,
                                  M, N, K, alpha, A, K, B, N, beta, C_oz, N, &ao, NULL);
        if (rc == 0 || count_c64_bit_diffs(C_oz, C_orig, (size_t)M * N) != 0) {
            fprintf(stderr, "FAIL: zgemm non-finite atomicity failed (algo=%d rc=%d)\n", algos[ai], rc);
            return 1;
        }
    }

    free(A); free(B); free(C_orig); free(C_oz); free(C_ref);
    ozaki_blas_ctx_destroy(ctx);
    printf("      PASS: ZGEMM 2M->4M auto-imbalance fallback & NaN C-atomicity PASS!\n");
    return 0;
}

/* ============================================================================
 * Test 3: ZGEMM 1T..64T Cross-Topology Bitwise Identity (0 Bit Diffs)
 * ============================================================================ */

static int test_zgemm_bitwise_identity(const ozaki_numa_topo_t *topo) {
    printf("[3/8] Testing ZGEMM 1T..64T bitwise identity (2M s=17 & s=18, ConjTrans x Trans)...\n");
    const int N = 512;
    size_t nn = (size_t)N * (size_t)N;
    ozaki_complex64_t *A      = alloc_c64(nn);
    ozaki_complex64_t *B      = alloc_c64(nn);
    ozaki_complex64_t *C_init = alloc_c64(nn);
    ozaki_complex64_t *C_ref  = alloc_c64(nn);
    ozaki_complex64_t *C_got  = alloc_c64(nn);
    if (!A || !B || !C_init || !C_ref || !C_got) return 1;

    fill_c64_uniform(OZAKI_ROW_MAJOR, N, N, A, N, 0x7101ULL);
    fill_c64_uniform(OZAKI_ROW_MAJOR, N, N, B, N, 0x7102ULL);
    fill_c64_uniform(OZAKI_ROW_MAJOR, N, N, C_init, N, 0x7103ULL);
    ozaki_complex64_t alpha = {-1.5, 0.75}, beta = {0.25, -0.5};

    const struct { const char *name; int nt0, nt1; } configs[] = {
        {"1c",       1,  0},
        {"2c",       2,  0},
        {"4c",       4,  0},
        {"8c",       8,  0},
        {"16c",     16,  0},
        {"32c_S0",  32,  0},
        {"32c_16x2",16, 16},
        {"64c_32x2",32, 32},
    };
    const int ncfg = (int)(sizeof(configs) / sizeof(configs[0]));
    const int ss[2] = {17, 18};
    int configs_tested = 0;

    for (int si = 0; si < 2; ++si) {
        ozaki_zgemm_options_t zopts;
        ozaki_zgemm_options_init(&zopts);
        zopts.algo = OZAKI_ZGEMM_ALGO_2M;
        zopts.s = ss[si];

        int have_ref = 0;
        for (int ci = 0; ci < ncfg; ++ci) {
            if (configs[ci].nt0 > topo->n_sock0 || configs[ci].nt1 > topo->n_sock1) continue;
            ozaki_blas_ctx_t *ctx = ozaki_blas_ctx_create_explicit(
                configs[ci].nt0, topo->cpus_sock0,
                configs[ci].nt1, configs[ci].nt1 > 0 ? topo->cpus_sock1 : NULL,
                N, N, N, 18);
            if (!ctx) return 1;

            memcpy(C_got, C_init, nn * sizeof(ozaki_complex64_t));
            if (ozaki_blas_zgemm(ctx, OZAKI_ROW_MAJOR, OZAKI_CONJ_TRANS, OZAKI_CBLAS_TRANS,
                                 N, N, N, alpha, A, N, B, N, beta, C_got, N, &zopts, NULL) != 0) {
                fprintf(stderr, "FAIL: zgemm bitwise %s s=%d failed\n", configs[ci].name, ss[si]);
                ozaki_blas_ctx_destroy(ctx);
                return 1;
            }
            if (!have_ref) {
                memcpy(C_ref, C_got, nn * sizeof(ozaki_complex64_t));
                have_ref = 1;
            } else {
                size_t bd = count_c64_bit_diffs(C_got, C_ref, nn);
                if (bd != 0) {
                    fprintf(stderr, "FAIL: zgemm bitwise %s vs 1c s=%d: %zu bit diffs!\n",
                            configs[ci].name, ss[si], bd);
                    ozaki_blas_ctx_destroy(ctx);
                    return 1;
                }
            }
            ozaki_blas_ctx_destroy(ctx);
            if (si == 0) configs_tested++;
        }
    }

    free(A); free(B); free(C_init); free(C_ref); free(C_got);
    printf("      PASS: ZGEMM 2M (s=17, 18) 0 bit diffs across all %d tested topologies (up to %d+%d)!\n",
           configs_tested, topo->n_sock0, topo->n_sock1);
    return 0;
}

/* ============================================================================
 * Matrix Generators for Three-Stage Solver Escalation Stress Ladder
 * ============================================================================ */

/* Apply left Householder reflection A <- (I - 2 v v^T) A (ColMajor N x N) */
static void apply_householder_left(int N, double *A, const double *v) {
    for (int j = 0; j < N; ++j) {
        double *col = A + (size_t)j * (size_t)N;
        double dot = 0.0;
        for (int i = 0; i < N; ++i) dot += v[i] * col[i];
        double s = 2.0 * dot;
        for (int i = 0; i < N; ++i) col[i] -= s * v[i];
    }
}

/* Apply right Householder reflection A <- A (I - 2 v v^T) (ColMajor N x N) */
static void apply_householder_right(int N, double *A, const double *v) {
    double *w = (double *)calloc((size_t)N, sizeof(double));
    for (int j = 0; j < N; ++j) {
        const double *col = A + (size_t)j * (size_t)N;
        double vj = v[j];
        for (int i = 0; i < N; ++i) w[i] += col[i] * vj;
    }
    for (int j = 0; j < N; ++j) {
        double *col = A + (size_t)j * (size_t)N;
        double s = 2.0 * v[j];
        for (int i = 0; i < N; ++i) col[i] -= w[i] * s;
    }
    free(w);
}

static void make_unit_vec(int N, double *v) {
    double nrm2 = 0.0;
    for (int i = 0; i < N; ++i) {
        v[i] = rand_n();
        nrm2 += v[i] * v[i];
    }
    double inv = 1.0 / sqrt(nrm2);
    for (int i = 0; i < N; ++i) v[i] *= inv;
}

/* Dense general matrix with EXACT singular values sigma_i = 10^(-log10_kappa * i / (N-1)) */
static void make_gen_kappa(int N, double *A, double log10_kappa, uint64_t seed) {
    g_rng = seed;
    memset(A, 0, (size_t)N * (size_t)N * sizeof(double));
    for (int i = 0; i < N; ++i) {
        double t = (N > 1) ? ((double)i / (double)(N - 1)) : 0.0;
        A[(size_t)i * (size_t)N + (size_t)i] = pow(10.0, -log10_kappa * t);
    }
    double *v = (double *)malloc((size_t)N * sizeof(double));
    for (int r = 0; r < 8; ++r) {
        make_unit_vec(N, v);
        apply_householder_left(N, A, v);
        make_unit_vec(N, v);
        apply_householder_right(N, A, v);
    }
    free(v);
}

/* Dense SPD matrix with EXACT eigenvalues lambda_i = 10^(-log10_kappa * i / (N-1)),
 * strict upper triangle poisoned with NAN to prove dposv NEVER reads i < j! */
static void make_spd_kappa_nan_upper(int N, double *A, double log10_kappa, uint64_t seed) {
    g_rng = seed;
    memset(A, 0, (size_t)N * (size_t)N * sizeof(double));
    for (int i = 0; i < N; ++i) {
        double t = (N > 1) ? ((double)i / (double)(N - 1)) : 0.0;
        A[(size_t)i * (size_t)N + (size_t)i] = pow(10.0, -log10_kappa * t);
    }
    double *v = (double *)malloc((size_t)N * sizeof(double));
    for (int r = 0; r < 8; ++r) {
        make_unit_vec(N, v);
        apply_householder_left(N, A, v);
        apply_householder_right(N, A, v);
    }
    free(v);
    /* Enforce exact symmetry in lower triangle and poison strict upper with NAN */
    for (int j = 0; j < N; ++j) {
        for (int i = j + 1; i < N; ++i) {
            double sym = 0.5 * (A[(size_t)j * N + i] + A[(size_t)i * N + j]);
            A[(size_t)j * N + i] = sym;
        }
        for (int i = 0; i < j; ++i) {
            A[(size_t)j * N + i] = NAN;
        }
    }
}

static void make_diag_dom_gen(int N, double *A, double scale, uint64_t seed) {
    g_rng = seed;
    for (int j = 0; j < N; ++j) {
        for (int i = 0; i < N; ++i) {
            A[(size_t)j * N + i] = rand_u() * scale;
        }
        A[(size_t)j * N + j] += (double)N * scale;
    }
}

static void make_diag_dom_spd_nan_upper(int N, double *A, double scale, uint64_t seed) {
    g_rng = seed;
    for (int j = 0; j < N; ++j) {
        for (int i = j; i < N; ++i) {
            A[(size_t)j * N + i] = rand_u() * scale;
        }
        A[(size_t)j * N + j] = (double)(N + 2) * scale;
        for (int i = 0; i < j; ++i) {
            A[(size_t)j * N + i] = NAN;
        }
    }
}

static void fill_rhs(int N, int nrhs, double *B, uint64_t seed) {
    g_rng = seed;
    for (size_t i = 0; i < (size_t)N * (size_t)nrhs; ++i) B[i] = rand_u();
}

/* LU and Cholesky share the escalation contract. Use explicit seeds so that
 * adding or reordering tests cannot change a different case's input. */
typedef enum { WELL, SCALED, WIDE, KAPPA7, KAPPA8, KAPPA12, KAPPA14, BREAKDOWN } matrix_kind_t;
typedef struct {
    const char *name;
    int n, nrhs;
    matrix_kind_t kind;
    uint64_t seed_a, seed_b;
    int min_stage, max_stage, expected_info, stage2_s;
} ladder_case_t;

static const ladder_case_t lu_cases[] = {
    {"well_cond_512_1rhs",       512, 1, WELL,      0x1100, 0x1200, 1, 1,   0, 0},
    {"well_cond_512_4rhs",       512, 4, WELL,      0x1101, 0x1201, 1, 1,   0, 0},
    {"well_cond_2048_1rhs",     2048, 1, WELL,      0x1102, 0x1202, 1, 1,   0, 0},
    {"scaled_1e30_512",          512, 1, SCALED,    0x1101, 0x1201, 1, 1,   0, 0},
    {"wide_1e+-40_512",          512, 2, WIDE,      0x1102, 0x1202, 2, 2,   0, 0},
    {"kappa_1e7_768_1rhs",       768, 1, KAPPA7,    0x1103, 0x1203, 2, 3,   0, 0},
    {"kappa_1e8_768_4rhs",       768, 4, KAPPA8,    0x1104, 0x1204, 2, 3,   0, 0},
    {"kappa_1e12_2048_s10",     2048, 1, KAPPA12,   0x1105, 0x1205, 2, 3,   0, 0},
    {"kappa_1e12_2048_1->2->3", 2048, 1, KAPPA12,   0x1105, 0x1205, 3, 3,   0, 6},
    {"singular_col137_256",      256, 1, BREAKDOWN, 0x1106, 0x1206, 3, 3, 137, 0}
};

static const ladder_case_t chol_cases[] = {
    {"spd_well_512_1rhs",        512, 1, WELL,      0x2100, 0x2200, 1, 1,   0, 0},
    {"spd_well_512_4rhs",        512, 4, WELL,      0x2101, 0x2201, 1, 1,   0, 0},
    {"spd_well_2048_1rhs",      2048, 1, WELL,      0x2102, 0x2202, 1, 1,   0, 0},
    {"spd_wide_1e+-40_512",      512, 2, WIDE,      0x2101, 0x2201, 2, 2,   0, 0},
    {"spd_kappa_1e7_768",        768, 1, KAPPA7,    0x2102, 0x2202, 2, 3,   0, 0},
    {"spd_kappa_1e8_768_4r",     768, 4, KAPPA8,    0x2103, 0x2203, 2, 3,   0, 0},
    {"spd_kappa_1e12_2048_s10", 2048, 1, KAPPA12,   0x2104, 0x2204, 2, 3,   0, 0},
    {"spd_kappa_1e12_1->2->3",  2048, 1, KAPPA12,   0x2104, 0x2204, 3, 3,   0, 6},
    {"nonspd_minor173_256",      256, 1, BREAKDOWN, 0x2105, 0x2205, 3, 3, 173, 0}
};

static void force_breakdown(int chol, double *a, int n, int info) {
    double *col = a + (size_t)(info - 1) * n;
    if (chol) col[info - 1] = -5.0;
    else memset(col, 0, (size_t)n * sizeof(*col));
}

static int prepare_ladder_case(const ladder_case_t *tc, int chol, double *a, double *b) {
    const int n = tc->n;
    const int exponents[] = {[KAPPA7] = 7, [KAPPA8] = 8, [KAPPA12] = 12, [KAPPA14] = 14};
    if (tc->kind >= KAPPA7 && tc->kind <= KAPPA14) {
        if (chol) make_spd_kappa_nan_upper(n, a, exponents[tc->kind], tc->seed_a);
        else make_gen_kappa(n, a, exponents[tc->kind], tc->seed_a);
    } else if (chol) {
        make_diag_dom_spd_nan_upper(n, a, 1.0, tc->seed_a);
    } else if (tc->kind == SCALED) {
        make_diag_dom_gen(n, a, 1e30, tc->seed_a);
    } else {
        make_diag_dom_gen(n, a, 1.0, tc->seed_a);
    }
    if (tc->kind == BREAKDOWN) force_breakdown(chol, a, n, tc->expected_info);
    fill_rhs(n, tc->nrhs, b, tc->seed_b);
    if (tc->kind != WIDE) return 0;

    /* Keep LU's row-at-a-time pow and Cholesky's separate scale vector.
     * ICX can round the vector and scalar pow calls differently. */
    if (!chol) {
        for (int i = 0; i < n; ++i) {
            double sc = pow(10.0, -40.0 + 80.0 * ((double)i / (double)(n - 1)));
            for (int j = 0; j < n; ++j) a[(size_t)j * n + i] *= sc;
            for (int c = 0; c < tc->nrhs; ++c) b[(size_t)c * n + i] *= sc;
        }
        return 0;
    }
    /* For SPD use D*A*D, preserving NaNs above the diagonal. */
    double *d = malloc((size_t)n * sizeof(*d));
    if (!d) return 1;
    for (int i = 0; i < n; ++i)
        d[i] = pow(10.0, -20.0 + 40.0 * ((double)i / (double)(n - 1)));
    for (int j = 0; j < n; ++j)
        for (int i = j; i < n; ++i) a[(size_t)j * n + i] *= d[i] * d[j];
    for (int c = 0; c < tc->nrhs; ++c)
        for (int i = 0; i < n; ++i) b[(size_t)c * n + i] *= d[i];
    free(d);
    return 0;
}

/* A nonzero forced block size selects a Stage 3 panel size. With a topology
 * label, repeat the same checks on the native Stage 3 path only. */
static int check_ladder_case(ozaki_blas_ctx_t *ctx, const ladder_case_t *tc, int chol,
                             const char *topology, int nb, int repeat_info, int require_panel) {
    const int n = tc->n, nrhs = tc->nrhs;
    const char *solver = chol ? "Chol" : "LU";
    const size_t na = (size_t)n * n, nr = (size_t)n * nrhs;
    double *a = alloc_f64(na), *ao = alloc_f64(na);
    double *b = alloc_f64(nr), *bo = alloc_f64(nr);
    int failed = 1;
    if (!a || !ao || !b || !bo || prepare_ladder_case(tc, chol, a, b)) goto done;
    memcpy(ao, a, na * sizeof(*a));
    memcpy(bo, b, nr * sizeof(*b));

    ozaki_mxp_options_t opt;
    ozaki_mxp_options_init(&opt);
    if (tc->stage2_s) opt.stage2_s = tc->stage2_s;
    if (topology) opt.stage1_prec = OZAKI_MXP_PREC_STAGE3_ONLY;
    if (nb) opt.nb_stage3 = nb;
    ozaki_mxp_info_t info = {0};
    int (*solve)(ozaki_blas_ctx_t *, int, int, const double *, int, double *, int,
                 const ozaki_mxp_options_t *, ozaki_mxp_info_t *) =
        chol ? ozaki_dposv_mxp : ozaki_dgesv_mxp;
    int rc = solve(ctx, n, nrhs, a, n, b, n, &opt, &info);
    uint64_t mkl = info.stage_used == 3 ? ozaki_mxp_last_tier3_mkl_calls() : 0;
    size_t changed = count_f64_bit_diffs(a, ao, na); /* Includes poisoned upper triangle. */
    if (changed || rc != tc->expected_info || mkl ||
        info.stage_used < tc->min_stage || info.stage_used > tc->max_stage ||
        (tc->stage2_s && (info.escalated_1_to_2 != 1 || info.escalated_2_to_3 != 1)) ||
        (tc->kind == WIDE && info.escalate_reason != OZAKI_MXP_ESCALATE_RANGE_PREFLIGHT)) {
        fprintf(stderr, "FAIL: %s %s %s rc=%d expected=%d stage=%d want=[%d,%d] "
                "esc=%d->%d reason=%d changed=%zu mkl=%llu\n", solver, topology ? topology : "",
                tc->name, rc, tc->expected_info, info.stage_used, tc->min_stage, tc->max_stage,
                info.escalated_1_to_2, info.escalated_2_to_3, info.escalate_reason, changed,
                (unsigned long long)mkl);
        goto done;
    }
    if (tc->expected_info) {
        printf("      - %-22s: exact info=%d (stage=%d, %s untouched)\n",
               tc->name, rc, info.stage_used, chol ? "NaN-upper" : "A");
    } else {
        double hpl = chol ? ozaki_mxp_hpl_error_sym_lower(n, nrhs, ao, n, b, n, bo, n)
                          : ozaki_mxp_hpl_error_general(n, nrhs, ao, n, b, n, bo, n);
        double tol = tc->kind == KAPPA12 || tc->kind == KAPPA14 ? 0.05 : 0.01;
        if (!isfinite(hpl) || hpl > tol) {
            fprintf(stderr, "FAIL: %s %s R_HPL=%.3e > tol=%.3e (stage=%d)\n",
                    solver, tc->name, hpl, tol, info.stage_used);
            goto done;
        }
        if (!topology)
            printf("      - %-22s: stage=%d prec=%d esc=%d->%d reason=%d kit=%d s2it=%d R_HPL=%.2e (%.1f ms%s)\n",
                   tc->name, info.stage_used, info.stage1_prec_used, info.escalated_1_to_2,
                   info.escalated_2_to_3, info.escalate_reason, info.krylov_iters, info.stage2_iters,
                   hpl, info.total_ms, chol ? ", NaN-upper OK" : "");
    }
    if (repeat_info) {
        force_breakdown(chol, a, n, repeat_info);
        memcpy(ao, a, na * sizeof(*a));
        memcpy(b, bo, nr * sizeof(*b));
        rc = solve(ctx, n, nrhs, a, n, b, n, &opt, &info);
        mkl = ozaki_mxp_last_tier3_mkl_calls();
        ozaki_mxp_stage_trace_t trace = {0};
        if (rc != repeat_info || mkl || count_f64_bit_diffs(a, ao, na) ||
            (require_panel && (ozaki_mxp_last_stage_trace(3, &trace) || trace.prefactored_panels < 1))) {
            fprintf(stderr, "FAIL: %s %s rc=%d expected=%d prefactored=%d mkl=%llu\n",
                    solver, topology, rc, repeat_info, trace.prefactored_panels, (unsigned long long)mkl);
            goto done;
        }
    }
    failed = 0;
done:
    free(a); free(ao); free(b); free(bo);
    return failed;
}

static int check_lu_lookahead(ozaki_blas_ctx_t *ctx) {
    int failed = 1;
    const int LN = 4096;
    double *A      = alloc_f64((size_t)LN * LN);
    double *A_orig = alloc_f64((size_t)LN * LN);
    double *B      = alloc_f64((size_t)LN);
    double *B_orig = alloc_f64((size_t)LN);
    if (!A || !A_orig || !B || !B_orig) goto done;
    make_diag_dom_gen(LN, A, 1.0, 0x3740ULL);
    fill_rhs(LN, 1, B, 0x3741ULL);
    memcpy(A_orig, A, (size_t)LN * LN * sizeof(double));
    memcpy(B_orig, B, (size_t)LN * sizeof(double));

    for (int st = 2; st <= 3; ++st) {
        ozaki_mxp_options_t lopts;
        ozaki_mxp_options_init(&lopts);
        lopts.stage1_prec = (st == 2) ? OZAKI_MXP_PREC_STAGE2_ONLY : OZAKI_MXP_PREC_STAGE3_ONLY;
        lopts.stage2_s = 10;
        lopts.stage3_s = 16;
        memcpy(B, B_orig, (size_t)LN * sizeof(double));
        ozaki_mxp_info_t linfo;
        int rc = ozaki_dgesv_mxp(ctx, LN, 1, A, LN, B, LN, &lopts, &linfo);
        if (rc != 0 || linfo.stage_used != st || count_f64_bit_diffs(A, A_orig, (size_t)LN * LN) != 0) {
            fprintf(stderr, "FAIL: LU lookahead_4096_s%d rc=%d stage=%d\n", st, rc, linfo.stage_used);
            goto done;
        }
        double vh = ozaki_mxp_hpl_error_general(LN, 1, A_orig, LN, B, LN, B_orig, LN);
        if (!isfinite(vh) || vh > 0.01) {
            fprintf(stderr, "FAIL: LU lookahead_4096_s%d R_HPL=%.3e\n", st, vh);
            goto done;
        }
        printf("      - lookahead_4096_stage%d : stage=%d s2it=%d R_HPL=%.2e (%.1f ms)\n",
               st, linfo.stage_used, linfo.stage2_iters, vh, linfo.total_ms);
    }

    /* Column 801 belongs to the first eligible lookahead panel at k_next=512. */
    memset(A + (size_t)800 * LN, 0, (size_t)LN * sizeof(double));
    memcpy(A_orig, A, (size_t)LN * LN * sizeof(double));
    memcpy(B, B_orig, (size_t)LN * sizeof(double));
    ozaki_mxp_options_t sopts;
    ozaki_mxp_options_init(&sopts);
    sopts.stage1_prec = OZAKI_MXP_PREC_STAGE3_ONLY;
    sopts.nb_stage3 = 512;
    ozaki_mxp_info_t sinfo;
    int src = ozaki_dgesv_mxp(ctx, LN, 1, A, LN, B, LN, &sopts, &sinfo);
    ozaki_mxp_stage_trace_t trace = {0};
    const int trace_rc = ozaki_mxp_last_stage_trace(3, &trace);
    if (src != 801 || count_f64_bit_diffs(A, A_orig, (size_t)LN * LN) != 0 ||
        (ozaki_blas_ctx_threads_sock0(ctx) >= 16 && (trace_rc != 0 || trace.prefactored_panels < 1)) ||
        ozaki_mxp_last_tier3_mkl_calls() != 0) {
        fprintf(stderr, "FAIL: LU lookahead_singular_4096 rc=%d expected=801 prefactored=%d mkl=%llu\n",
                src, trace.prefactored_panels, (unsigned long long)ozaki_mxp_last_tier3_mkl_calls());
        goto done;
    }
    printf("      - lookahead_sing_4096   : exact info=%d (stage=%d, prefactored=%d, mkl=0, A untouched)\n",
           src, sinfo.stage_used, trace.prefactored_panels);
    failed = 0;
done:
    free(A); free(A_orig); free(B); free(B_orig);
    return failed;
}


static const char *const lu_env[] = {"OZAKI_MXP_LOOKAHEAD", "OZAKI_MXP_LA_DESIGN"};
static const char *const chol_env[] = {
    "OZAKI_MXP_CHOL_TRSM_BASE", "OZAKI_MXP_CHOL_TRSM_MIN_REM",
    "OZAKI_MXP_CHOL_SPLIT_REM", "OZAKI_MXP_CHOL_REC_PANEL"
};

static int check_tier3(ozaki_blas_ctx_t *ctx, int chol, const char *name, int dual) {
    const uint64_t seed = chol ? 0x4800 : 0x3800;
    const ladder_case_t common[] = {
        {"1-RHS", 2048, 1, WELL, seed+1, seed+0x11, 3, 3, 0, 0},
        {"4-RHS", 2048, 4, WELL, seed+2, seed+0x12, 3, 3, 0, 0},
        {"kappa1e14", 1024, 1, KAPPA14, seed+0x20, seed+0x21, 3, 3, 0, 0}
    };
    for (size_t i = 0; i < sizeof(common)/sizeof(*common); ++i)
        if (check_ladder_case(ctx, &common[i], chol, name, 0, 0, 0)) return 1;

    const int modes = chol ? 2 : (dual ? 3 : 1);
    for (int mode = 0; mode < modes; ++mode) {
        int nb = 512;
        if (chol) {
            const char *values[] = {"1024", "2048", "2048", "1"};
            for (int i = 0; i < 4; ++i)
                if (mode ? setenv(chol_env[i], values[i], 1) : unsetenv(chol_env[i])) return 1;
            nb = mode ? 2048 : 0;
        } else {
            if (setenv(lu_env[0], mode ? "1" : "0", 1) ||
                setenv(lu_env[1], mode == 1 ? "1" : "2", 1)) return 1;
        }
        const ladder_case_t large = {"panel", 4096, 1, WELL, seed+0x30+mode, seed+0x40+mode, 3, 3, 0, 0};
        const int fail_at = mode == modes - 1 ? (chol ? 2317 : 801) : 0;
        if (check_ladder_case(ctx, &large, chol, name, nb, fail_at, !chol && mode)) return 1;
    }
    if (chol)
        printf("      - Tier3 Zero-MKL Chol (%s): N=1024/2048/4096 + Zero-UPI DTRSM + minor=2317 (mkl=0, hpl<=0.01)\n", name);
    else
        printf("      - Tier3 Zero-MKL LU (%s): N=1024/2048/4096 + LA D1/D2 + sing=801 (mkl=0, hpl<=0.01)\n", name);
    return 0;
}

static int check_tier3_topologies(int chol) {
    ozaki_numa_topo_t topo;
    if (ozaki_numa_detect_topology(&topo)) return 1;
    for (int dual = 0; dual <= (topo.n_sock1 > 0); ++dual) {
        int nt0 = dual || topo.n_sock0 < 32 ? topo.n_sock0 : 32;
        ozaki_blas_ctx_t *ctx = ozaki_blas_ctx_create_explicit(
            nt0, topo.cpus_sock0, dual ? topo.n_sock1 : 0, dual ? topo.cpus_sock1 : NULL, 0, 0, 0, 16);
        if (!ctx) return 1;
        int failed = check_tier3(ctx, chol, dual ? "dual" : "S0", dual);
        ozaki_blas_ctx_destroy(ctx);
        if (failed) return 1;
    }
    return 0;
}

static int test_mxp_ladder(ozaki_blas_ctx_t *ctx, int chol) {
    const ladder_case_t *cases = chol ? chol_cases : lu_cases;
    size_t count = (chol ? sizeof(chol_cases) : sizeof(lu_cases)) / sizeof(*cases);
    if (chol)
        printf("[5/8] Testing Three-Stage Cholesky (ozaki_dposv_mxp) escalation + strict upper NaN sentinel...\n");
    else
        printf("[4/8] Testing Three-Stage LU (ozaki_dgesv_mxp) escalation ladder (1-RHS & 4-RHS)...\n");
    for (size_t i = 0; i < count; ++i)
        if (check_ladder_case(ctx, &cases[i], chol, NULL, 0, 0, 0)) return 1;

    const char *const *env = chol ? chol_env : lu_env;
    const int nenv = chol ? 4 : 2;
    char *saved[4] = {0};
    for (int i = 0; i < nenv; ++i) {
        const char *value = getenv(env[i]);
        if (value && !(saved[i] = strdup(value))) {
            while (i) free(saved[--i]);
            return 1;
        }
    }
    int failed = 0;
    if (!chol) {
        failed = setenv(lu_env[0], "1", 1) || check_lu_lookahead(ctx);
        if (saved[0] ? setenv(lu_env[0], saved[0], 1) : unsetenv(lu_env[0])) failed = 1;
    }
    if (!failed) failed = check_tier3_topologies(chol);
    for (int i = 0; i < nenv; ++i) {
        if (saved[i] ? setenv(env[i], saved[i], 1) : unsetenv(env[i])) failed = 1;
        free(saved[i]);
    }
    if (failed) return 1;
    if (chol)
        printf("      PASS: Three-Stage Cholesky escalation ladder, exact LAPACK info & NaN-upper sentinel PASS!\n");
    else
        printf("      PASS: Three-Stage LU escalation ladder, lookahead & exact LAPACK info PASS!\n");
    return 0;
}

/* ============================================================================
 * Test 6 (Phase 3.6): Direct 4M ZGEMM Exhaustive Stress Suite
 * ============================================================================ */

static int test_zgemm_direct_4m(const ozaki_numa_topo_t *topo) {
    printf("[6/8] Testing Direct 4M ZGEMM (s=16): 9 trans x Row/Col x imbalance x 1e+-150 x 1T..64T bitwise x S1 NaN atomicity...\n");

    ozaki_blas_ctx_t *ctx = ozaki_blas_ctx_create(topo->total_cpus, OZAKI_NUMA_AUTO, 0, 0, 0, 18);
    if (!ctx) return 1;

    ozaki_zgemm_options_t zopts;
    ozaki_zgemm_options_init(&zopts);
    zopts.algo = OZAKI_ZGEMM_ALGO_4M;
    zopts.s = 16;

    /* 6a. All 9 transposes x Row/ColMajor x complex alpha/beta vs quad & MKL */
    const int orders[2] = {OZAKI_ROW_MAJOR, OZAKI_COL_MAJOR};
    const int trans[3]  = {OZAKI_CBLAS_NO_TRANS, OZAKI_CBLAS_TRANS, OZAKI_CONJ_TRANS};
    const int M = 83, N = 79, K = 67, pad = 9;
    ozaki_complex64_t alpha = {-1.375, 0.625}, beta = {0.25, -1.125};
    double worst_mkl = 0.0, worst_quad = 0.0;

    for (int oi = 0; oi < 2; ++oi) {
        int ord = orders[oi];
        int ldc = ((ord == OZAKI_ROW_MAJOR) ? N : M) + pad;
        size_t szC = (size_t)((ord == OZAKI_ROW_MAJOR) ? M : N) * (size_t)ldc;
        ozaki_complex64_t *C_init = alloc_c64(szC);
        ozaki_complex64_t *C_mkl  = alloc_c64(szC);
        ozaki_complex64_t *C_quad = alloc_c64(szC);
        ozaki_complex64_t *C_oz   = alloc_c64(szC);
        if (!C_init || !C_mkl || !C_quad || !C_oz) return 1;
        fill_c64_uniform(ord, M, N, C_init, ldc, 0x4A01ULL + (uint64_t)oi * 53ULL);

        for (int tai = 0; tai < 3; ++tai) {
            for (int tbi = 0; tbi < 3; ++tbi) {
                int ta = trans[tai], tb = trans[tbi];
                int ar = (ta == OZAKI_CBLAS_NO_TRANS) ? M : K;
                int ac = (ta == OZAKI_CBLAS_NO_TRANS) ? K : M;
                int br = (tb == OZAKI_CBLAS_NO_TRANS) ? K : N;
                int bc = (tb == OZAKI_CBLAS_NO_TRANS) ? N : K;
                int lda = ((ord == OZAKI_ROW_MAJOR) ? ac : ar) + pad;
                int ldb = ((ord == OZAKI_ROW_MAJOR) ? bc : br) + pad;
                size_t szA = (size_t)((ord == OZAKI_ROW_MAJOR) ? ar : ac) * (size_t)lda;
                size_t szB = (size_t)((ord == OZAKI_ROW_MAJOR) ? br : bc) * (size_t)ldb;
                ozaki_complex64_t *A = alloc_c64(szA);
                ozaki_complex64_t *B = alloc_c64(szB);
                if (!A || !B) return 1;
                fill_c64_uniform(ord, ar, ac, A, lda, 0x4B01ULL + (uint64_t)(oi * 19 + tai * 5 + tbi));
                fill_c64_uniform(ord, br, bc, B, ldb, 0x4C01ULL + (uint64_t)(oi * 23 + tai * 7 + tbi));

                memcpy(C_mkl,  C_init, szC * sizeof(ozaki_complex64_t));
                memcpy(C_quad, C_init, szC * sizeof(ozaki_complex64_t));
                memcpy(C_oz,   C_init, szC * sizeof(ozaki_complex64_t));

                cblas_zgemm((CBLAS_LAYOUT)ord, (CBLAS_TRANSPOSE)ta, (CBLAS_TRANSPOSE)tb,
                            M, N, K, &alpha, A, lda, B, ldb, &beta, C_mkl, ldc);
                ref_zgemm_quad(ord, ta, tb, M, N, K, alpha, A, lda, B, ldb, beta, C_quad, ldc);

                ozaki_zgemm_info_t zinfo;
                if (ozaki_blas_zgemm(ctx, ord, ta, tb, M, N, K, alpha, A, lda, B, ldb, beta, C_oz, ldc,
                                     &zopts, &zinfo) != 0 || zinfo.actual_algo != OZAKI_ZGEMM_ALGO_4M) {
                    fprintf(stderr, "FAIL: Direct 4M %s%s ord=%d failed\n", tr_ch(ta), tr_ch(tb), ord);
                    return 1;
                }
                if (check_c64_canaries(ord, M, N, C_oz, ldc) != 0) {
                    fprintf(stderr, "FAIL: Direct 4M canary overwritten\n");
                    return 1;
                }
                double fm = c64_frob_diff(ord, M, N, C_oz, ldc, C_mkl,  ldc, NULL, NULL);
                double fq = c64_frob_diff(ord, M, N, C_oz, ldc, C_quad, ldc, NULL, NULL);
                if (fm > worst_mkl) worst_mkl = fm;
                if (fq > worst_quad) worst_quad = fq;
                if (!isfinite(fm) || fm >= 1e-14 || !isfinite(fq) || fq >= 1e-14) {
                    fprintf(stderr, "FAIL: Direct 4M %s%s ord=%d fm=%.3e fq=%.3e\n",
                            tr_ch(ta), tr_ch(tb), ord, fm, fq);
                    return 1;
                }
                free(A); free(B);
            }
        }
        free(C_init); free(C_mkl); free(C_quad); free(C_oz);
    }

    /* 6b. Extreme scales (1e-150, 1e+150) & Re=1e12/Im=1e-12 imbalance */
    {
        const int Em = 128, En = 128, Ek = 64;
        ozaki_complex64_t *A     = alloc_c64((size_t)Em * Ek);
        ozaki_complex64_t *B     = alloc_c64((size_t)Ek * En);
        ozaki_complex64_t *C_oz  = alloc_c64((size_t)Em * En);
        ozaki_complex64_t *C_mkl = alloc_c64((size_t)Em * En);
        if (!A || !B || !C_oz || !C_mkl) return 1;

        const struct { const char *name; double re_sc, im_sc; } ec[] = {
            {"4M_imb_1e12_1e-12", 1e12,   1e-12},
            {"4M_scale_1e-150",   1e-150, 1e-150},
            {"4M_scale_1e+150",   1e149,  1e149}, /* entries ~0.1*1e150 => product ~1e299 < DBL_MAX */
        };
        ozaki_complex64_t a1 = {1.0, 0.0}, b0 = {0.0, 0.0};
        for (int ci = 0; ci < 3; ++ci) {
            g_rng = 0x5E01ULL + (uint64_t)ci * 37ULL;
            for (size_t i = 0; i < (size_t)Em * Ek; ++i) {
                A[i].re = rand_u() * ec[ci].re_sc;
                A[i].im = rand_u() * ec[ci].im_sc;
            }
            for (size_t i = 0; i < (size_t)Ek * En; ++i) {
                B[i].re = rand_u() * ec[ci].re_sc;
                B[i].im = rand_u() * ec[ci].im_sc;
            }
            memset(C_mkl, 0, (size_t)Em * En * sizeof(ozaki_complex64_t));
            memset(C_oz,  0, (size_t)Em * En * sizeof(ozaki_complex64_t));
            cblas_zgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, Em, En, Ek,
                        &a1, A, Ek, B, En, &b0, C_mkl, En);
            if (ozaki_blas_zgemm(ctx, OZAKI_ROW_MAJOR, OZAKI_CBLAS_NO_TRANS, OZAKI_CBLAS_NO_TRANS,
                                 Em, En, Ek, a1, A, Ek, B, En, b0, C_oz, En, &zopts, NULL) != 0) {
                fprintf(stderr, "FAIL: %s returned error\n", ec[ci].name);
                return 1;
            }
            double dre = 0.0, dim = 0.0;
            double fd = c64_frob_diff_scaled(OZAKI_ROW_MAJOR, Em, En, C_oz, En, C_mkl, En, &dre, &dim);
            if (!isfinite(fd) || fd >= 1e-14 || dre >= 1e-14 || dim >= 1e-14) {
                fprintf(stderr, "FAIL: %s frob=%.3e re=%.3e im=%.3e\n", ec[ci].name, fd, dre, dim);
                return 1;
            }
        }
        free(A); free(B); free(C_oz); free(C_mkl);
    }

    /* 6c. Direct 4M 1T..64T bitwise identity + S1 NaN atomicity with beta != 0 */
    {
        const int Bn = 512;
        size_t nn = (size_t)Bn * (size_t)Bn;
        ozaki_complex64_t *A      = alloc_c64(nn);
        ozaki_complex64_t *B      = alloc_c64(nn);
        ozaki_complex64_t *C_init = alloc_c64(nn);
        ozaki_complex64_t *C_ref  = alloc_c64(nn);
        ozaki_complex64_t *C_got  = alloc_c64(nn);
        if (!A || !B || !C_init || !C_ref || !C_got) return 1;
        fill_c64_uniform(OZAKI_ROW_MAJOR, Bn, Bn, A, Bn, 0x6401ULL);
        fill_c64_uniform(OZAKI_ROW_MAJOR, Bn, Bn, B, Bn, 0x6402ULL);
        fill_c64_uniform(OZAKI_ROW_MAJOR, Bn, Bn, C_init, Bn, 0x6403ULL);

        const struct { const char *name; int nt0, nt1; } configs[] = {
            {"1c", 1, 0}, {"4c", 4, 0}, {"16c", 16, 0},
            {"32c_S0", 32, 0}, {"32c_16x2", 16, 16}, {"64c_32x2", 32, 32},
        };
        int have_ref = 0;
        for (int ci = 0; ci < (int)(sizeof(configs) / sizeof(configs[0])); ++ci) {
            if (configs[ci].nt0 > topo->n_sock0 || configs[ci].nt1 > topo->n_sock1) continue;
            ozaki_blas_ctx_t *tctx = ozaki_blas_ctx_create_explicit(
                configs[ci].nt0, topo->cpus_sock0,
                configs[ci].nt1, configs[ci].nt1 > 0 ? topo->cpus_sock1 : NULL,
                Bn, Bn, Bn, 18);
            if (!tctx) return 1;
            memcpy(C_got, C_init, nn * sizeof(ozaki_complex64_t));
            if (ozaki_blas_zgemm(tctx, OZAKI_ROW_MAJOR, OZAKI_CONJ_TRANS, OZAKI_CBLAS_TRANS,
                                 Bn, Bn, Bn, alpha, A, Bn, B, Bn, beta, C_got, Bn, &zopts, NULL) != 0) {
                fprintf(stderr, "FAIL: Direct 4M bitwise %s failed\n", configs[ci].name);
                ozaki_blas_ctx_destroy(tctx);
                return 1;
            }
            if (!have_ref) {
                memcpy(C_ref, C_got, nn * sizeof(ozaki_complex64_t));
                have_ref = 1;
            } else {
                size_t bd = count_c64_bit_diffs(C_got, C_ref, nn);
                if (bd != 0) {
                    fprintf(stderr, "FAIL: Direct 4M bitwise %s vs 1c: %zu bit diffs!\n", configs[ci].name, bd);
                    ozaki_blas_ctx_destroy(tctx);
                    return 1;
                }
            }
            ozaki_blas_ctx_destroy(tctx);
        }

        /* NaN injected in S1 half (row Bn - 5) with beta != 0 must preserve C bit-for-bit */
        A[(size_t)(Bn - 5) * Bn + 13].re = NAN;
        memcpy(C_got, C_init, nn * sizeof(ozaki_complex64_t));
        int nrc = ozaki_blas_zgemm(ctx, OZAKI_ROW_MAJOR, OZAKI_CBLAS_NO_TRANS, OZAKI_CBLAS_NO_TRANS,
                                   Bn, Bn, Bn, alpha, A, Bn, B, Bn, beta, C_got, Bn, &zopts, NULL);
        if (nrc == 0 || count_c64_bit_diffs(C_got, C_init, nn) != 0) {
            fprintf(stderr, "FAIL: Direct 4M S1 NaN atomicity failed (rc=%d)\n", nrc);
            return 1;
        }
        free(A); free(B); free(C_init); free(C_ref); free(C_got);
    }

    /* 6d. Extreme ill-conditioned ZGEMM fallback check:
     *   (1) 1e12 + 1e-2 cancellation: verifies fallback triggers (+1) & stays within FMA ulp(1e12)
     *   (2) 1e20 * 0.0 + 1e-2 orthogonal spread: verifies fallback triggers (+1) & < 1e-14 vs MKL + quad */
    {
        const int Em = 128, En = 128, Ek = 128;
        size_t nn_a = (size_t)Em * Ek, nn_b = (size_t)Ek * En, nn_c = (size_t)Em * En;
        ozaki_complex64_t *A      = alloc_c64(nn_a);
        ozaki_complex64_t *B      = alloc_c64(nn_b);
        ozaki_complex64_t *C_oz   = alloc_c64(nn_c);
        ozaki_complex64_t *C_mkl  = alloc_c64(nn_c);
        ozaki_complex64_t *C_quad = alloc_c64(nn_c);
        if (!A || !B || !C_oz || !C_mkl || !C_quad) return 1;

        const int algos[3] = {OZAKI_ZGEMM_ALGO_2M, OZAKI_ZGEMM_ALGO_4M, OZAKI_ZGEMM_ALGO_AUTO};
        const int ords[2]  = {OZAKI_ROW_MAJOR, OZAKI_COL_MAJOR};
        ozaki_complex64_t a1 = {1.0, 0.25}, b0 = {0.5, -0.25};

        for (int kind = 0; kind < 2; ++kind) {
            for (int oi = 0; oi < 2; ++oi) {
                int ord = ords[oi];
                g_rng = 0x9901ULL + (uint64_t)(kind * 16 + oi);
                for (int i = 0; i < Em; ++i) {
                    for (int k = 0; k < Ek; ++k) {
                        ozaki_complex64_t val;
                        if (kind == 0) {
                            if (k == 0)      { val.re =  1e12; val.im = -1e12; }
                            else if (k == 1) { val.re = -1e12; val.im =  1e12; }
                            else             { val.re = rand_u() * 1e-2; val.im = rand_u() * 1e-2; }
                        } else {
                            if (k == 0)      { val.re = 1e20; val.im = -1e20; }
                            else             { val.re = rand_u() * 1e-2; val.im = rand_u() * 1e-2; }
                        }
                        if (ord == OZAKI_ROW_MAJOR) A[(size_t)i * Ek + k] = val;
                        else                        A[(size_t)k * Em + i] = val;
                    }
                }
                for (int k = 0; k < Ek; ++k) {
                    for (int j = 0; j < En; ++j) {
                        ozaki_complex64_t val;
                        if (kind == 0 && k <= 1) {
                            double c = 1.0 + 0.1 * sin((double)(j + 1));
                            val.re = c; val.im = 0.5 * c;
                        } else if (kind == 1 && k == 0) {
                            val.re = 0.0; val.im = 0.0;
                        } else {
                            val.re = rand_u(); val.im = rand_u();
                        }
                        if (ord == OZAKI_ROW_MAJOR) B[(size_t)k * En + j] = val;
                        else                        B[(size_t)j * Ek + k] = val;
                    }
                }

                int lda = (ord == OZAKI_ROW_MAJOR) ? Ek : Em;
                int ldb = (ord == OZAKI_ROW_MAJOR) ? En : Ek;
                int ldc = (ord == OZAKI_ROW_MAJOR) ? En : Em;
                fill_c64_uniform(ord, Em, En, C_mkl, ldc, 0x9910ULL);
                memcpy(C_quad, C_mkl, nn_c * sizeof(ozaki_complex64_t));
                cblas_zgemm((CBLAS_LAYOUT)ord, CblasNoTrans, CblasNoTrans,
                            Em, En, Ek, &a1, A, lda, B, ldb, &b0, C_mkl, ldc);
                if (kind == 1) {
                    ref_zgemm_quad(ord, OZAKI_CBLAS_NO_TRANS, OZAKI_CBLAS_NO_TRANS,
                                   Em, En, Ek, a1, A, lda, B, ldb, b0, C_quad, ldc);
                }

                for (int ai = 0; ai < 3; ++ai) {
                    ozaki_zgemm_options_t io;
                    ozaki_zgemm_options_init(&io);
                    io.algo = algos[ai];
                    io.s = (algos[ai] == OZAKI_ZGEMM_ALGO_2M) ? 17 : 16;
                    fill_c64_uniform(ord, Em, En, C_oz, ldc, 0x9910ULL);
                    uint64_t fb_before = ozaki_amx_fallback_count();
                    if (ozaki_blas_zgemm(ctx, ord, OZAKI_CBLAS_NO_TRANS, OZAKI_CBLAS_NO_TRANS,
                                         Em, En, Ek, a1, A, lda, B, ldb, b0, C_oz, ldc, &io, NULL) != 0) {
                        fprintf(stderr, "FAIL: ZGEMM kind=%d ord=%d algo=%d returned error\n",
                                kind, ord, algos[ai]);
                        return 1;
                    }
                    uint64_t fb_after = ozaki_amx_fallback_count();
                    if (fb_after <= fb_before) {
                        fprintf(stderr, "FAIL: ZGEMM kind=%d ord=%d algo=%d did NOT trigger fallback (%llu -> %llu)\n",
                                kind, ord, algos[ai], (unsigned long long)fb_before, (unsigned long long)fb_after);
                        return 1;
                    }
                    double fm = c64_frob_diff(ord, Em, En, C_oz, ldc, C_mkl, ldc, NULL, NULL);
                    double tol = (kind == 0) ? 1e-2 : 1e-14;
                    if (!isfinite(fm) || fm >= tol) {
                        fprintf(stderr, "FAIL: ZGEMM kind=%d ord=%d algo=%d frob=%.3e >= %.3e\n",
                                kind, ord, algos[ai], fm, tol);
                        return 1;
                    }
                    if (kind == 1) {
                        double fq = c64_frob_diff(ord, Em, En, C_oz, ldc, C_quad, ldc, NULL, NULL);
                        if (!isfinite(fq) || fq >= 1e-14) {
                            fprintf(stderr, "FAIL: ZGEMM orth-zero ord=%d algo=%d vs quad frob=%.3e\n",
                                    ord, algos[ai], fq);
                            return 1;
                        }
                    }
                }
            }
        }
        free(A); free(B); free(C_oz); free(C_mkl); free(C_quad);
    }

    ozaki_blas_ctx_destroy(ctx);
    printf("      PASS: Direct 4M ZGEMM (9 trans x Row/Col worst MKL=%.2e quad=%.2e, 1e+-150, 1e12+1e-2 fallback, 1T..64T 0 bit diffs, S1 NaN atomic)!\n",
           worst_mkl, worst_quad);
    return 0;
}

/* ============================================================================
 * Test 7 (Phase 3.6): ctx==NULL Cached Path, MKL State Preservation & Workspace Bytes
 * ============================================================================ */

static int test_mxp_mkl_state_and_workspace(const ozaki_numa_topo_t *topo) {
    printf("[7/8] Testing ctx==NULL cached path, MKL global thread/dynamic preservation & Z2M/4M workspace_bytes...\n");

    int orig_nt  = mkl_get_max_threads();
    int orig_dyn = mkl_get_dynamic();

    /* Force distinctive global MKL settings and verify MXP solvers NEVER mutate them! */
    mkl_set_num_threads(7);
    mkl_set_dynamic(1);
    if (mkl_get_max_threads() != 7 || mkl_get_dynamic() != 1) {
        fprintf(stderr, "FAIL: could not configure MKL test state (nt=%d dyn=%d)\n",
                mkl_get_max_threads(), mkl_get_dynamic());
        return 1;
    }

    const int N = 512;
    double *A      = alloc_f64((size_t)N * N);
    double *B      = alloc_f64((size_t)N);
    double *B_orig = alloc_f64((size_t)N);
    if (!A || !B || !B_orig) return 1;

    make_diag_dom_gen(N, A, 1.0, 0x7701ULL);
    fill_rhs(N, 1, B, 0x7702ULL);
    memcpy(B_orig, B, (size_t)N * sizeof(double));

    ozaki_mxp_info_t info;
    if (ozaki_dgesv_mxp(NULL, N, 1, A, N, B, N, NULL, &info) != 0) {
        fprintf(stderr, "FAIL: ozaki_dgesv_mxp(NULL) failed\n");
        return 1;
    }
    if (mkl_get_max_threads() != 7 || mkl_get_dynamic() != 1) {
        fprintf(stderr, "FAIL: ozaki_dgesv_mxp(NULL) mutated global MKL state (nt=%d dyn=%d, expected 7/1)!\n",
                mkl_get_max_threads(), mkl_get_dynamic());
        return 1;
    }

    make_diag_dom_spd_nan_upper(N, A, 1.0, 0x7703ULL);
    fill_rhs(N, 1, B, 0x7704ULL);
    if (ozaki_dposv_mxp(NULL, N, 1, A, N, B, N, NULL, &info) != 0) {
        fprintf(stderr, "FAIL: ozaki_dposv_mxp(NULL) failed\n");
        return 1;
    }
    if (mkl_get_max_threads() != 7 || mkl_get_dynamic() != 1) {
        fprintf(stderr, "FAIL: ozaki_dposv_mxp(NULL) mutated global MKL state (nt=%d dyn=%d, expected 7/1)!\n",
                mkl_get_max_threads(), mkl_get_dynamic());
        return 1;
    }

    /* Also exercise ctx == NULL Stage 2 cached default Ozaki ctx across two calls */
    {
        const int N2 = 1600;
        double *A2 = alloc_f64((size_t)N2 * N2);
        double *B2 = alloc_f64((size_t)N2);
        if (!A2 || !B2) return 1;
        make_diag_dom_gen(N2, A2, 1.0, 0x7705ULL);
        fill_rhs(N2, 1, B2, 0x7706ULL);
        ozaki_mxp_options_t s2opts;
        ozaki_mxp_options_init(&s2opts);
        s2opts.stage1_prec = OZAKI_MXP_PREC_STAGE2_ONLY;
        for (int rep = 0; rep < 2; ++rep) {
            fill_rhs(N2, 1, B2, 0x7706ULL + (uint64_t)rep);
            if (ozaki_dgesv_mxp(NULL, N2, 1, A2, N2, B2, N2, &s2opts, &info) != 0) {
                fprintf(stderr, "FAIL: ctx==NULL Stage2 rep=%d failed\n", rep);
                return 1;
            }
            if (mkl_get_max_threads() != 7 || mkl_get_dynamic() != 1) {
                fprintf(stderr, "FAIL: Stage2 ctx==NULL mutated MKL state (nt=%d dyn=%d)\n",
                        mkl_get_max_threads(), mkl_get_dynamic());
                return 1;
            }
        }
        free(A2); free(B2);
    }

    ozaki_mxp_trim_workspace();
    mkl_set_num_threads(orig_nt > 0 ? orig_nt : topo->total_cpus);
    mkl_set_dynamic(orig_dyn);
    free(A); free(B); free(B_orig);

    /* Verify ozaki_blas_ctx_workspace_bytes() reports Z2M & 4M workspace cleanly */
    ozaki_blas_ctx_t *zctx = ozaki_blas_ctx_create(topo->total_cpus, OZAKI_NUMA_AUTO, 0, 0, 0, 18);
    if (!zctx) return 1;
    const int Zn = 256;
    ozaki_complex64_t *ZA = alloc_c64((size_t)Zn * Zn);
    ozaki_complex64_t *ZB = alloc_c64((size_t)Zn * Zn);
    ozaki_complex64_t *ZC = alloc_c64((size_t)Zn * Zn);
    fill_c64_uniform(OZAKI_ROW_MAJOR, Zn, Zn, ZA, Zn, 0x7801ULL);
    fill_c64_uniform(OZAKI_ROW_MAJOR, Zn, Zn, ZB, Zn, 0x7802ULL);
    ozaki_complex64_t a1 = {1.0, 0.0}, b0 = {0.0, 0.0};

    ozaki_zgemm_options_t zo2, zo4;
    ozaki_zgemm_options_init(&zo2); zo2.algo = OZAKI_ZGEMM_ALGO_2M; zo2.s = 17;
    ozaki_zgemm_options_init(&zo4); zo4.algo = OZAKI_ZGEMM_ALGO_4M; zo4.s = 16;

    if (ozaki_blas_zgemm(zctx, OZAKI_ROW_MAJOR, OZAKI_CBLAS_NO_TRANS, OZAKI_CBLAS_NO_TRANS,
                         Zn, Zn, Zn, a1, ZA, Zn, ZB, Zn, b0, ZC, Zn, &zo2, NULL) != 0) return 1;
    size_t ws_2m = ozaki_blas_ctx_workspace_bytes(zctx);
    if (ws_2m == 0) {
        fprintf(stderr, "FAIL: workspace_bytes == 0 after 2M ZGEMM!\n");
        return 1;
    }
    if (ozaki_blas_zgemm(zctx, OZAKI_ROW_MAJOR, OZAKI_CBLAS_NO_TRANS, OZAKI_CBLAS_NO_TRANS,
                         Zn, Zn, Zn, a1, ZA, Zn, ZB, Zn, b0, ZC, Zn, &zo4, NULL) != 0) return 1;
    size_t ws_4m = ozaki_blas_ctx_workspace_bytes(zctx);
    if (ws_4m == 0) {
        fprintf(stderr, "FAIL: workspace_bytes == 0 after 4M ZGEMM!\n");
        return 1;
    }
    ozaki_blas_ctx_trim(zctx);
    size_t ws_trim = ozaki_blas_ctx_workspace_bytes(zctx);
    ozaki_blas_ctx_destroy(zctx);
    free(ZA); free(ZB); free(ZC);

    printf("      PASS: MKL global state preserved (nt=7, dyn=1), ctx==NULL cached OK, ws_2m=%zu B ws_4m=%zu B after_trim=%zu B!\n",
           ws_2m, ws_4m, ws_trim);
    return 0;
}

/* ============================================================================
 * Test 8 (Phase 3.6): Live fork() Child Safety (DGEMM + ZGEMM + MXP LU)
 * ============================================================================ */

static int test_live_fork_safety(const ozaki_numa_topo_t *topo) {
    printf("[8/8] Testing live fork() child safety after parent DGEMM + ZGEMM + LU...\n");
    const int N = 192;
    int nt = (topo->n_sock0 >= 4) ? 4 : topo->n_sock0;
    if (nt < 1) nt = 1;

    ozaki_blas_ctx_t *ctx = ozaki_blas_ctx_create(nt, OZAKI_NUMA_SINGLE, 0, 0, 0, 18);
    if (!ctx) return 1;

    double *DA = alloc_f64((size_t)N * N);
    double *DB = alloc_f64((size_t)N * N);
    double *DC = alloc_f64((size_t)N * N);
    double *DR = alloc_f64((size_t)N * N);
    ozaki_complex64_t *ZA = alloc_c64((size_t)N * N);
    ozaki_complex64_t *ZB = alloc_c64((size_t)N * N);
    ozaki_complex64_t *ZC = alloc_c64((size_t)N * N);
    ozaki_complex64_t *ZR = alloc_c64((size_t)N * N);
    double *LA = alloc_f64((size_t)N * N);
    double *LB = alloc_f64((size_t)N);
    double *LB_orig = alloc_f64((size_t)N);

    g_rng = 0x8F01ULL;
    for (size_t i = 0; i < (size_t)N * N; ++i) { DA[i] = rand_u(); DB[i] = rand_u(); }
    fill_c64_uniform(OZAKI_ROW_MAJOR, N, N, ZA, N, 0x8F02ULL);
    fill_c64_uniform(OZAKI_ROW_MAJOR, N, N, ZB, N, 0x8F03ULL);
    make_diag_dom_gen(N, LA, 1.0, 0x8F04ULL);
    fill_rhs(N, 1, LB_orig, 0x8F05ULL);

    /* Warm up DGEMM + ZGEMM + LU in parent BEFORE fork() */
    ozaki_complex64_t a1 = {1.0, 0.0}, b0 = {0.0, 0.0};
    if (ozaki_numa_dgemm_ex(ctx, OZAKI_NO_TRANS, OZAKI_NO_TRANS, N, N, N,
                            1.0, DA, N, DB, N, 0.0, DR, N, 16, NULL, NULL) != 0) return 1;
    if (ozaki_blas_zgemm(ctx, OZAKI_ROW_MAJOR, OZAKI_CBLAS_NO_TRANS, OZAKI_CBLAS_NO_TRANS,
                         N, N, N, a1, ZA, N, ZB, N, b0, ZR, N, NULL, NULL) != 0) return 1;
    memcpy(LB, LB_orig, (size_t)N * sizeof(double));
    if (ozaki_dgesv_mxp(ctx, N, 1, LA, N, LB, N, NULL, NULL) != 0) return 1;

    fflush(NULL);
    pid_t pid = fork();
    if (pid < 0) {
        perror("fork");
        return 1;
    }
    if (pid == 0) {
        /* Child process: run DGEMM + ZGEMM + LU using inherited ctx AND ctx==NULL! */
        if (ozaki_numa_dgemm_ex(ctx, OZAKI_NO_TRANS, OZAKI_NO_TRANS, N, N, N,
                                1.0, DA, N, DB, N, 0.0, DC, N, 16, NULL, NULL) != 0) _exit(11);
        if (count_f64_bit_diffs(DC, DR, (size_t)N * N) != 0) _exit(12);

        if (ozaki_blas_zgemm(ctx, OZAKI_ROW_MAJOR, OZAKI_CBLAS_NO_TRANS, OZAKI_CBLAS_NO_TRANS,
                             N, N, N, a1, ZA, N, ZB, N, b0, ZC, N, NULL, NULL) != 0) _exit(13);
        if (count_c64_bit_diffs(ZC, ZR, (size_t)N * N) != 0) _exit(14);

        memcpy(LB, LB_orig, (size_t)N * sizeof(double));
        ozaki_mxp_info_t cinfo;
        if (ozaki_dgesv_mxp(NULL, N, 1, LA, N, LB, N, NULL, &cinfo) != 0) _exit(15);
        double hpl = ozaki_mxp_hpl_error_general(N, 1, LA, N, LB, N, LB_orig, N);
        if (!isfinite(hpl) || hpl > 0.01) _exit(16);

        ozaki_blas_ctx_destroy(ctx);
        ozaki_mxp_trim_workspace();
        _exit(0);
    }

    int status = 0;
    if (waitpid(pid, &status, 0) < 0 || !WIFEXITED(status) || WEXITSTATUS(status) != 0) {
        fprintf(stderr, "FAIL: forked child failed (status=0x%x exit=%d)\n",
                status, WIFEXITED(status) ? WEXITSTATUS(status) : -1);
        return 1;
    }

    ozaki_blas_ctx_destroy(ctx);
    free(DA); free(DB); free(DC); free(DR);
    free(ZA); free(ZB); free(ZC); free(ZR);
    free(LA); free(LB); free(LB_orig);
    printf("      PASS: forked child ran DGEMM (0 bit diffs) + ZGEMM (0 bit diffs) + LU (R_HPL<=0.01) cleanly!\n");
    return 0;
}

static int test_single_rhs_residual_a2_omp(const ozaki_numa_topo_t *topo) {
    const int N = 4101, LDA = N + 13, LDB = N + 7;
    const int nt = (topo->total_cpus >= 36) ? 36 : topo->total_cpus;
    if (nt < 2) return 0;
    double *A  = (double *)malloc((size_t)LDA * (size_t)N * sizeof(double));
    double *B0 = (double *)malloc((size_t)LDB * sizeof(double));
    double *X  = (double *)malloc((size_t)LDB * sizeof(double));
    if (!A || !B0 || !X) { free(A); free(B0); free(X); return 1; }

    int saved_rd = fegetround();
    int rc_out = 0;

    for (int j = 0; j < N; ++j) {
        for (int i = 0; i < LDA; ++i) {
            if (i >= N) A[(size_t)j * (size_t)LDA + (size_t)i] = 421.75;
            else if (i < j) A[(size_t)j * (size_t)LDA + (size_t)i] = NAN;
            else A[(size_t)j * (size_t)LDA + (size_t)i] = (i == j) ? 1.0 : 0.0;
        }
    }
    for (int i = 0; i < LDB; ++i) B0[i] = (i < N) ? 1.0 : 421.75;

    /* (a) Persistent AMX context FP-control guard: eagerly allocate plans under FE_DOWNWARD
     * (non-zero hints ensure 1S and 2S both create plans immediately), then verify a
     * subsequent call under FE_TONEAREST is cleanly rejected (rc=-10, X untouched). */
    if (fesetround(FE_DOWNWARD) == 0) {
        ozaki_blas_ctx_t *dctx = ozaki_blas_ctx_create(nt, OZAKI_NUMA_AUTO, 64, 64, 64, 16);
        (void)fesetround(FE_TONEAREST);
        if (!dctx) {
            rc_out = 1;
        } else {
            memcpy(X, B0, (size_t)LDB * sizeof(double));
            ozaki_mxp_options_t opts;
            ozaki_mxp_options_init(&opts);
            opts.stage1_prec = OZAKI_MXP_PREC_STAGE3_ONLY;
            opts.target_hpl_err = 0.01;
            ozaki_mxp_info_t info = {0};
            int rc = ozaki_dposv_mxp(dctx, N, 1, A, LDA, X, LDB, &opts, &info);
            if (rc != -10 || X[683] != 1.0 || fegetround() != FE_TONEAREST) {
                fprintf(stderr,
                        "SINGLE_RHS_A2_PLAN_GUARD_FAIL N=%d nt=%d rc=%d(exp=-10) x683=%.17g\n",
                        N, nt, rc, X[683]);
                rc_out = 1;
            }
            ozaki_blas_ctx_destroy(dctx);
        }
    }
    (void)fesetround(saved_rd);

#ifdef _OPENMP
    /* (b) Stage 1 OpenMP heterogeneous worker rounding mode: poison worker tid with FE_DOWNWARD. */
    if (!rc_out) {
        const int poison_tid = (nt > 10) ? 10 : (nt - 1);
        ozaki_blas_ctx_t *octx = ozaki_blas_ctx_create(nt, OZAKI_NUMA_AUTO, 0, 0, 0, 16);
        if (!octx) {
            rc_out = 1;
        } else {
            #pragma omp parallel num_threads(nt)
            {
                if (omp_get_thread_num() == poison_tid) (void)fesetround(FE_DOWNWARD);
                else (void)fesetround(FE_TONEAREST);
            }
            memcpy(X, B0, (size_t)LDB * sizeof(double));
            ozaki_mxp_options_t opts;
            ozaki_mxp_options_init(&opts);
            opts.stage1_prec = OZAKI_MXP_PREC_FP32;
            opts.target_hpl_err = 0.01;
            ozaki_mxp_info_t info = {0};
            int rc = ozaki_dposv_mxp(octx, N, 1, A, LDA, X, LDB, &opts, &info);
            double hpl_exact = ozaki_mxp_hpl_error_sym_lower(N, 1, A, LDA, X, LDB, B0, LDB);

            int after_rm_poison = -1;
            int after_rm_ok = 1;
            #pragma omp parallel num_threads(nt)
            {
                int tid = omp_get_thread_num();
                int rm = fegetround();
                if (tid == poison_tid) {
                    #pragma omp critical
                    { after_rm_poison = rm; }
                } else if (rm != FE_TONEAREST) {
                    #pragma omp critical
                    { after_rm_ok = 0; }
                }
                (void)fesetround(FE_TONEAREST);
            }
            (void)fesetround(saved_rd);

            /* Intel libiomp5 may reset worker FP controls to master's RN on parallel entry,
             * while GNU libgomp preserves per-worker FE_DOWNWARD across our save/restore. */
            if (rc != 0 || info.final_hpl_err != 0.0 || hpl_exact != 0.0 ||
                X[683] != 1.0 ||
                (after_rm_poison != FE_DOWNWARD && after_rm_poison != FE_TONEAREST) ||
                !after_rm_ok) {
                fprintf(stderr,
                        "SINGLE_RHS_A2_OMP_FAIL N=%d nt=%d rc=%d info_hpl=%.3e exact=%.3e x683=%.17g "
                        "after_rm=%d(exp=%d) other_ok=%d\n",
                        N, nt, rc, info.final_hpl_err, hpl_exact, X[683],
                        after_rm_poison, FE_DOWNWARD, after_rm_ok);
                rc_out = 1;
            }
            ozaki_blas_ctx_destroy(octx);
        }
    }
#endif

    free(A); free(B0); free(X);
    if (!rc_out) {
        printf("SINGLE_RHS_A2_MIXED_RM (N=4101 nt=%d sym=1 persistent-plan+OMP restored) PASS\n", nt);
    }
    return rc_out;
}

static int test_single_rhs_residual_4096_bounded(const ozaki_numa_topo_t *topo) {
    const int N = 4096, LDA = N + 13, LDB = N + 7;
    ozaki_blas_ctx_t *bctx = ozaki_blas_ctx_create(topo->total_cpus, OZAKI_NUMA_AUTO, 0, 0, 0, 16);
    if (!bctx) return 1;
    if (ozaki_blas_ctx_set_workspace_budget(bctx, OZAKI_WS_MINIMUM, 0) != 0) {
        ozaki_blas_ctx_destroy(bctx);
        return 1;
    }
    double *A  = (double *)malloc((size_t)LDA * (size_t)N * sizeof(double));
    double *B0 = (double *)malloc((size_t)LDB * sizeof(double));
    double *X  = (double *)malloc((size_t)LDB * sizeof(double));
    int rc_out = (!A || !B0 || !X) ? 1 : 0;
    for (int chol = 0; chol <= 1 && !rc_out; ++chol) {
        if (ozaki_blas_ctx_set_workspace_budget(bctx, OZAKI_WS_MINIMUM, 0) != 0) {
            rc_out = 1;
            break;
        }
        uint64_t rng = chol ? 0x19D2ULL : 0x19C1ULL;
        for (int j = 0; j < N; ++j) {
            for (int i = 0; i < LDA; ++i) {
                if (i >= N) A[(size_t)j * (size_t)LDA + (size_t)i] = 421.75;
                else if (chol && i < j) A[(size_t)j * (size_t)LDA + (size_t)i] = NAN;
                else if (i == j) A[(size_t)j * (size_t)LDA + (size_t)i] = (double)(N + 5);
                else {
                    rng = rng * 6364136223846793005ULL + 1ULL;
                    A[(size_t)j * (size_t)LDA + (size_t)i] = ((double)(rng >> 11) * 0x1p-53) * 2.0 - 1.0;
                }
            }
        }
        for (int i = 0; i < LDB; ++i) {
            if (i >= N) B0[i] = 421.75;
            else {
                rng = rng * 6364136223846793005ULL + 1ULL;
                B0[i] = ((double)(rng >> 11) * 0x1p-53) * 2.0 - 1.0;
            }
        }
        memcpy(X, B0, (size_t)LDB * sizeof(double));
        ozaki_mxp_options_t opts;
        ozaki_mxp_options_init(&opts);
        opts.stage1_prec = OZAKI_MXP_PREC_STAGE3_ONLY;
        opts.target_hpl_err = 0.01;
        ozaki_mxp_info_t info = {0};
        feclearexcept(FE_ALL_EXCEPT);
        int rc = chol ? ozaki_dposv_mxp(bctx, N, 1, A, LDA, X, LDB, &opts, &info)
                      : ozaki_dgesv_mxp(bctx, N, 1, A, LDA, X, LDB, &opts, &info);
        int fex = fetestexcept(FE_OVERFLOW | FE_INVALID);
        uint64_t mkl = ozaki_mxp_last_tier3_mkl_calls();
        uint64_t grp_hits = 0, grp_fb = 0;
        ozaki_mxp_last_col_residual_stats(&grp_hits, &grp_fb);
        double hpl = chol ? ozaki_mxp_hpl_error_sym_lower(N, 1, A, LDA, X, LDB, B0, LDB)
                          : ozaki_mxp_hpl_error_general(N, 1, A, LDA, X, LDB, B0, LDB);
        if (rc != 0 || info.stage_used != 3 || mkl != 0 || fex != 0 ||
            !isfinite(hpl) || hpl > 0.01 || grp_hits < 1 || grp_fb != 0) {
            fprintf(stderr,
                    "SINGLE_RHS_4096_BOUNDED_MIN_FAIL chol=%d rc=%d mkl=%llu fex=0x%x hpl=%.3e "
                    "hits=%llu fb=%llu\n",
                    chol, rc, (unsigned long long)mkl, fex, hpl,
                    (unsigned long long)grp_hits, (unsigned long long)grp_fb);
            rc_out = 1;
            break;
        }

        /* Now clamp budget tightly above retained plans so grouped temp buffer
         * (nt * 2 * 4104 * 8 bytes) is explicitly denied and fallback executes. */
        ozaki_blas_memory_stats_t mstats;
        memset(&mstats, 0, sizeof(mstats));
        if (ozaki_blas_ctx_memory_stats(bctx, &mstats) != 0 || mstats.total_retained_bytes == 0) {
            rc_out = 1;
            break;
        }
        const size_t grp_need = (size_t)topo->total_cpus * 2u * 4104u * sizeof(double);
        const size_t headrooms[2] = {160u << 10, 32u << 10}; /* split64 fallback & rows fallback */
        int ran_deny = 0;
        for (int hi = 0; hi < 2 && !rc_out; ++hi) {
            if (headrooms[hi] >= grp_need) continue; /* low thread counts: only test strictly-denying caps */
            ran_deny = 1;
            const size_t tight = mstats.total_retained_bytes + headrooms[hi];
            if (ozaki_blas_ctx_set_workspace_budget(bctx, OZAKI_WS_BALANCED, tight) != 0) {
                rc_out = 1;
                break;
            }
            memcpy(X, B0, (size_t)LDB * sizeof(double));
            memset(&info, 0, sizeof(info));
            feclearexcept(FE_ALL_EXCEPT);
            rc = chol ? ozaki_dposv_mxp(bctx, N, 1, A, LDA, X, LDB, &opts, &info)
                      : ozaki_dgesv_mxp(bctx, N, 1, A, LDA, X, LDB, &opts, &info);
            fex = fetestexcept(FE_OVERFLOW | FE_INVALID);
            mkl = ozaki_mxp_last_tier3_mkl_calls();
            ozaki_mxp_last_col_residual_stats(&grp_hits, &grp_fb);
            hpl = chol ? ozaki_mxp_hpl_error_sym_lower(N, 1, A, LDA, X, LDB, B0, LDB)
                       : ozaki_mxp_hpl_error_general(N, 1, A, LDA, X, LDB, B0, LDB);
            if (rc != 0 || info.stage_used != 3 || mkl != 0 || fex != 0 ||
                !isfinite(hpl) || hpl > 0.01 || grp_hits != 0 || grp_fb < 1) {
                fprintf(stderr,
                        "SINGLE_RHS_4096_BOUNDED_DENY_FAIL chol=%d hi=%d rc=%d mkl=%llu fex=0x%x "
                        "hpl=%.3e hits=%llu fb=%llu retained=%zu tight=%zu\n",
                        chol, hi, rc, (unsigned long long)mkl, fex, hpl,
                        (unsigned long long)grp_hits, (unsigned long long)grp_fb,
                        mstats.total_retained_bytes, tight);
                rc_out = 1;
            }
        }
        if (!ran_deny) rc_out = 1;
    }
    free(A); free(B0); free(X);
    ozaki_blas_ctx_destroy(bctx);
    if (!rc_out) {
        printf("SINGLE_RHS_RESIDUAL_4096_BOUNDED (MIN hit + tight-BOUNDED alloc-deny fallback sym=0/1 mkl=0) PASS\n");
    }
    return rc_out;
}

int main(void) {
    if (ozaki_amx_request_perm() != 0) {
        fprintf(stderr, "ERROR: AMX permission request failed\n");
        return 1;
    }

    ozaki_numa_topo_t topo;
    if (ozaki_numa_detect_topology(&topo) != 0) {
        fprintf(stderr, "ERROR: ozaki_numa_detect_topology failed\n");
        return 1;
    }
    printf("Phase 3.5/3.6 ZGEMM + Three-Stage MXP Solver Test Suite (sockets=%d, CPUs=%d: S0=%d S1=%d)\n\n",
           topo.num_sockets, topo.total_cpus, topo.n_sock0, topo.n_sock1);

    int test_nt = (topo.n_sock0 >= 8) ? 8 : topo.n_sock0;
    if (test_nt < 1) test_nt = 1;

    if (test_zgemm_matrix(test_nt) != 0) return 1;
    if (test_zgemm_imbalance_and_nonfinite(test_nt) != 0) return 1;
    if (test_zgemm_bitwise_identity(&topo) != 0) return 1;
    if (test_ws2_huge_extents() != 0) return 1;
    if (test_stage3_polish_multi_rhs() != 0 || test_stage3_nonfinite_hybrid() != 0) return 1;

    /* Restore full MKL thread count after Suite 1's 8T cap so residual checks match solver_ctx */
    mkl_set_num_threads(topo.total_cpus);
    ozaki_blas_ctx_t *solver_ctx = ozaki_blas_ctx_create(topo.total_cpus, OZAKI_NUMA_AUTO, 0, 0, 0, 16);
    if (!solver_ctx) {
        fprintf(stderr, "ERROR: solver ctx create failed\n");
        return 1;
    }
    for (int stage = 1; stage <= 3; ++stage) {
        if (test_ws2_known_system(solver_ctx, 0, stage) != 0 || test_ws2_known_system(solver_ctx, 1, stage) != 0) {
            ozaki_blas_ctx_destroy(solver_ctx);
            return 1;
        }
    }
    if (test_multirhs_blas3(solver_ctx, 1) != 0 || test_multirhs_blas3(solver_ctx, 3) != 0 ||
        test_inplace_lapack(solver_ctx) != 0 ||
        test_extreme_boundary_regressions(solver_ctx, 1) != 0 ||
        test_single_rhs_residual_4096(solver_ctx, 1) != 0) {
        ozaki_blas_ctx_destroy(solver_ctx);
        return 1;
    }
    int rc_lu = test_mxp_ladder(solver_ctx, 0);
    int rc_ch = (rc_lu == 0) ? test_mxp_ladder(solver_ctx, 1) : 1;
    ozaki_blas_ctx_destroy(solver_ctx);

    if (rc_lu != 0 || rc_ch != 0) return 1;
    if (test_single_rhs_residual_a2_omp(&topo) != 0) return 1;
    if (test_single_rhs_residual_4096_bounded(&topo) != 0) return 1;
    if (test_zgemm_direct_4m(&topo) != 0) return 1;
    if (test_mxp_mkl_state_and_workspace(&topo) != 0) return 1;
    if (test_live_fork_safety(&topo) != 0) return 1;

    printf("\nALL 8 PHASE 3.5/3.6 ZGEMM & THREE-STAGE MXP SOLVER TESTS PASSED!\n");
    return 0;
}

#endif /* TEST_MXP_NATIVE_ONLY */
