#define _GNU_SOURCE

#include "ozaki_amx.h"
#include "ozaki_blas.h"

#include <math.h>
#include <mkl.h>
#include <sched.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>
#include <unistd.h>

/* Deterministic splitmix64 PRNG */
static uint64_t g_rng = 0x9e3779b97f4a7c15ULL;

static uint64_t splitmix64(void) {
    uint64_t z = (g_rng += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static double rand_uniform_f64(void) {
    return ((double)(splitmix64() >> 11) * (1.0 / 9007199254740992.0)) * 2.0 - 1.0;
}

static double rand_randn_f64(void) {
    double u1 = ((double)(splitmix64() >> 11) + 1.0) / 9007199254740993.0;
    double u2 = ((double)(splitmix64() >> 11)) / 9007199254740992.0;
    return sqrt(-2.0 * log(u1)) * cos(6.28318530717958647692 * u2);
}

static uint64_t f64_bits(double x) {
    uint64_t u = 0;
    memcpy(&u, &x, sizeof(u));
    return u;
}

static const char *trans_str(ozaki_trans_t ta, ozaki_trans_t tb) {
    if (ta == OZAKI_NO_TRANS && tb == OZAKI_NO_TRANS) return "NN";
    if (ta == OZAKI_NO_TRANS && tb == OZAKI_TRANS)    return "NT";
    if (ta == OZAKI_TRANS    && tb == OZAKI_NO_TRANS) return "TN";
    return "TT";
}

static void fill_strided_uniform(int rows, int cols, double *buf, int ld, uint64_t seed) {
    g_rng = seed;
    for (int i = 0; i < rows; ++i) {
        double *r = buf + (size_t)i * (size_t)ld;
        for (int j = 0; j < cols; ++j) {
            r[j] = rand_uniform_f64();
        }
        for (int j = cols; j < ld; ++j) {
            r[j] = 123456.789; /* canary padding */
        }
    }
}

static void fill_strided_phi(int rows, int cols, double *buf, int ld, double phi, uint64_t seed) {
    g_rng = seed;
    for (int i = 0; i < rows; ++i) {
        double *r = buf + (size_t)i * (size_t)ld;
        for (int j = 0; j < cols; ++j) {
            r[j] = (rand_uniform_f64() * 0.5) * exp(phi * rand_randn_f64());
        }
        for (int j = cols; j < ld; ++j) {
            r[j] = 0.0;
        }
    }
}

static double frob_rel_diff_strided(int M, int N,
                                    const double *got, int ldg,
                                    const double *ref, int ldr) {
    double esq = 0.0, rsq = 0.0;
    for (int i = 0; i < M; ++i) {
        const double *g = got + (size_t)i * (size_t)ldg;
        const double *r = ref + (size_t)i * (size_t)ldr;
        for (int j = 0; j < N; ++j) {
            double d = g[j] - r[j];
            esq += d * d;
            rsq += r[j] * r[j];
        }
    }
    return (rsq > 0.0) ? sqrt(esq / rsq) : sqrt(esq);
}

static size_t count_bit_diffs_strided(int M, int N,
                                      const double *a, int lda,
                                      const double *b, int ldb,
                                      int *first_i, int *first_j) {
    size_t diffs = 0;
    for (int i = 0; i < M; ++i) {
        const double *ra = a + (size_t)i * (size_t)lda;
        const double *rb = b + (size_t)i * (size_t)ldb;
        for (int j = 0; j < N; ++j) {
            if (f64_bits(ra[j]) != f64_bits(rb[j])) {
                if (diffs == 0 && first_i && first_j) {
                    *first_i = i;
                    *first_j = j;
                }
                diffs++;
            }
        }
    }
    return diffs;
}

static int check_canaries(int M, int N, const double *C, int ldc, double canary) {
    uint64_t expected = f64_bits(canary);
    for (int i = 0; i < M; ++i) {
        const double *r = C + (size_t)i * (size_t)ldc;
        for (int j = N; j < ldc; ++j) {
            if (f64_bits(r[j]) != expected) {
                fprintf(stderr, "FAIL: canary overwritten at row=%d col=%d (got=%a expected=%a)\n",
                        i, j, r[j], canary);
                return -1;
            }
        }
    }
    return 0;
}

static double *alloc_f64_zero(size_t count) {
    size_t bytes = count * sizeof(double);
    if (bytes == 0) bytes = 64;
    size_t r = ((bytes + 63u) / 64u) * 64u;
    double *p = (double *)aligned_alloc(64u, r);
    if (p) memset(p, 0, r);
    return p;
}

/* ============================================================================
 * Test 1: All 4 Transpose Combos x alpha x beta x Odd Shapes vs Intel MKL
 * ============================================================================ */

static int test_full_blas_matrix(int test_nt) {
    printf("[1/12] Testing NN/NT/TN/TT x alpha={0,1,-2.5} x beta={0,1,0.75} x odd shapes vs MKL...\n");
    const struct {
        int M, N, K;
        int pad_a, pad_b, pad_c;
    } shapes[2] = {
        { 317,  289,  413, 17, 23, 19},
        {1057, 1031, 1103, 13, 11,  7}
    };
    const ozaki_trans_t trans[4][2] = {
        {OZAKI_NO_TRANS, OZAKI_NO_TRANS},
        {OZAKI_NO_TRANS, OZAKI_TRANS},
        {OZAKI_TRANS,    OZAKI_NO_TRANS},
        {OZAKI_TRANS,    OZAKI_TRANS}
    };
    const double alphas[3] = {0.0, 1.0, -2.5};
    const double betas[3]  = {0.0, 1.0, 0.75};
    const int ss[2]        = {16, 14};

    ozaki_amx_plan_t *plan = ozaki_amx_plan_create(test_nt, 1, 1088, 1056, 1152, 16);
    ozaki_blas_ctx_t *ctx  = ozaki_blas_ctx_create(test_nt, OZAKI_NUMA_AUTO, 1088, 1056, 1152, 16);
    if (!plan || !ctx) {
        fprintf(stderr, "FAIL: plan/ctx create failed in test_full_blas_matrix\n");
        ozaki_amx_plan_destroy(plan);
        ozaki_blas_ctx_destroy(ctx);
        return 1;
    }

    mkl_set_dynamic(0);
    mkl_set_num_threads(test_nt);

    double worst_s16 = 0.0, worst_s14 = 0.0;
    int total_cases = 0;

    for (int sh = 0; sh < 2; ++sh) {
        int M = shapes[sh].M, N = shapes[sh].N, K = shapes[sh].K;
        int ldc = N + shapes[sh].pad_c;

        double *C_init = alloc_f64_zero((size_t)M * (size_t)ldc);
        double *C_mkl  = alloc_f64_zero((size_t)M * (size_t)ldc);
        double *C_ex   = alloc_f64_zero((size_t)M * (size_t)ldc);
        double *C_numa = alloc_f64_zero((size_t)M * (size_t)ldc);
        if (!C_init || !C_mkl || !C_ex || !C_numa) return 1;
        fill_strided_uniform(M, N, C_init, ldc, 0x33330001ULL + (uint64_t)sh * 97ULL);

        for (int ti = 0; ti < 4; ++ti) {
            ozaki_trans_t ta = trans[ti][0];
            ozaki_trans_t tb = trans[ti][1];
            CBLAS_TRANSPOSE mkl_ta = (ta == OZAKI_TRANS) ? CblasTrans : CblasNoTrans;
            CBLAS_TRANSPOSE mkl_tb = (tb == OZAKI_TRANS) ? CblasTrans : CblasNoTrans;

            int a_rows = (ta == OZAKI_NO_TRANS) ? M : K;
            int a_cols = (ta == OZAKI_NO_TRANS) ? K : M;
            int lda = a_cols + shapes[sh].pad_a;

            int b_rows = (tb == OZAKI_NO_TRANS) ? K : N;
            int b_cols = (tb == OZAKI_NO_TRANS) ? N : K;
            int ldb = b_cols + shapes[sh].pad_b;

            double *A = alloc_f64_zero((size_t)a_rows * (size_t)lda);
            double *B = alloc_f64_zero((size_t)b_rows * (size_t)ldb);
            if (!A || !B) return 1;
            fill_strided_uniform(a_rows, a_cols, A, lda, 0x11110001ULL + (uint64_t)(sh * 13 + ti * 7));
            fill_strided_uniform(b_rows, b_cols, B, ldb, 0x22220001ULL + (uint64_t)(sh * 17 + ti * 11));

            for (int ai = 0; ai < 3; ++ai) {
                for (int bi = 0; bi < 3; ++bi) {
                    double alpha = alphas[ai], beta = betas[bi];
                    memcpy(C_mkl, C_init, (size_t)M * (size_t)ldc * sizeof(double));
                    cblas_dgemm(CblasRowMajor, mkl_ta, mkl_tb, M, N, K,
                                alpha, A, lda, B, ldb, beta, C_mkl, ldc);

                    for (int si = 0; si < 2; ++si) {
                        int s = ss[si];
                        double tol = (s == 16) ? 1e-14 : 1e-13;

                        memcpy(C_ex, C_init, (size_t)M * (size_t)ldc * sizeof(double));
                        if (ozaki_amx_dgemm_ex(plan, ta, tb, M, N, K,
                                               alpha, A, lda, B, ldb, beta, C_ex, ldc,
                                               s, NULL, 0, -1, 11, NULL) != 0) {
                            fprintf(stderr, "FAIL: ozaki_amx_dgemm_ex returned error (%s %dx%dx%d a=%.2f b=%.2f s=%d)\n",
                                    trans_str(ta, tb), M, N, K, alpha, beta, s);
                            return 1;
                        }
                        if (check_canaries(M, N, C_ex, ldc, 123456.789) != 0) return 1;

                        double fdiff = frob_rel_diff_strided(M, N, C_ex, ldc, C_mkl, ldc);
                        if (s == 16 && fdiff > worst_s16) worst_s16 = fdiff;
                        if (s == 14 && fdiff > worst_s14) worst_s14 = fdiff;
                        if (isnan(fdiff) || fdiff >= tol) {
                            fprintf(stderr, "FAIL: dgemm_ex %s %dx%dx%d a=%.2f b=%.2f s=%d FrobDiff=%.3e (tol %.1e)\n",
                                    trans_str(ta, tb), M, N, K, alpha, beta, s, fdiff, tol);
                            return 1;
                        }

                        /* Also cross-check ozaki_numa_dgemm_ex on representative combos */
                        if (si == 0 && (ai == 2 || ai == 0) && (bi == 0 || bi == 2)) {
                            memcpy(C_numa, C_init, (size_t)M * (size_t)ldc * sizeof(double));
                            if (ozaki_numa_dgemm_ex(ctx, ta, tb, M, N, K,
                                                    alpha, A, lda, B, ldb, beta, C_numa, ldc,
                                                    s, NULL, NULL) != 0) {
                                fprintf(stderr, "FAIL: ozaki_numa_dgemm_ex failed (%s %dx%dx%d)\n",
                                        trans_str(ta, tb), M, N, K);
                                return 1;
                            }
                            if (check_canaries(M, N, C_numa, ldc, 123456.789) != 0) return 1;
                            double fn = frob_rel_diff_strided(M, N, C_numa, ldc, C_mkl, ldc);
                            if (isnan(fn) || fn >= tol) {
                                fprintf(stderr, "FAIL: numa_dgemm_ex %s %dx%dx%d a=%.2f b=%.2f FrobDiff=%.3e\n",
                                        trans_str(ta, tb), M, N, K, alpha, beta, fn);
                                return 1;
                            }
                        }
                        total_cases++;
                    }
                }
            }
            free(A);
            free(B);
        }
        free(C_init); free(C_mkl); free(C_ex); free(C_numa);
    }

    ozaki_amx_plan_destroy(plan);
    ozaki_blas_ctx_destroy(ctx);
    printf("      PASS: %d cases passed (worst FrobDiff s=16: %.2e < 1e-14, s=14: %.2e < 1e-13, canaries intact)!\n",
           total_cases, worst_s16, worst_s14);
    return 0;
}

/* ============================================================================
 * Test 2: Large-K int32 Overflow Guard (M=64, N=64, K=140000 > 131072)
 * ============================================================================ */

static int test_large_k_overflow(int test_nt) {
    printf("[2/12] Testing large-K int32 overflow guard (M=64, N=64, K=140000 > 131072)...\n");
    const int M = 64, N = 64, K = 140000;
    ozaki_amx_plan_t *plan = ozaki_amx_plan_create(test_nt, 1, M, N, K, 16);
    if (!plan) {
        fprintf(stderr, "FAIL: large-K plan create failed\n");
        return 1;
    }

    double *A = alloc_f64_zero((size_t)M * (size_t)K);
    double *B = alloc_f64_zero((size_t)K * (size_t)N);
    double *C_init = alloc_f64_zero((size_t)M * (size_t)N);
    double *C_mkl  = alloc_f64_zero((size_t)M * (size_t)N);
    double *C_oz   = alloc_f64_zero((size_t)M * (size_t)N);
    if (!A || !B || !C_init || !C_mkl || !C_oz) return 1;

    mkl_set_dynamic(0);
    mkl_set_num_threads(test_nt);
    fill_strided_uniform(M, N, C_init, N, 0xCAFE1400ULL);

    /* 2a. Worst-case same-sign (+1.0 / -1.0) across all 4 transposes and kc={1024, 0} */
    const ozaki_trans_t trans[4][2] = {
        {OZAKI_NO_TRANS, OZAKI_NO_TRANS},
        {OZAKI_NO_TRANS, OZAKI_TRANS},
        {OZAKI_TRANS,    OZAKI_NO_TRANS},
        {OZAKI_TRANS,    OZAKI_TRANS}
    };
    const int kcs[2] = {1024, 0};

    for (int ti = 0; ti < 4; ++ti) {
        ozaki_trans_t ta = trans[ti][0];
        ozaki_trans_t tb = trans[ti][1];
        CBLAS_TRANSPOSE mkl_ta = (ta == OZAKI_TRANS) ? CblasTrans : CblasNoTrans;
        CBLAS_TRANSPOSE mkl_tb = (tb == OZAKI_TRANS) ? CblasTrans : CblasNoTrans;
        int lda = (ta == OZAKI_NO_TRANS) ? K : M;
        int ldb = (tb == OZAKI_NO_TRANS) ? N : K;

        /* Fill A with +1.0 on even rows of op(A), -1.0 on odd rows of op(A) */
        for (int i = 0; i < M; ++i) {
            double v = (i & 1) ? -1.0 : 1.0;
            for (int k = 0; k < K; ++k) {
                if (ta == OZAKI_NO_TRANS) A[(size_t)i * (size_t)lda + (size_t)k] = v;
                else                      A[(size_t)k * (size_t)lda + (size_t)i] = v;
            }
        }
        /* Fill B with +1.0 on even cols of op(B), -1.0 on odd cols of op(B) */
        for (int j = 0; j < N; ++j) {
            double v = (j & 1) ? -1.0 : 1.0;
            for (int k = 0; k < K; ++k) {
                if (tb == OZAKI_NO_TRANS) B[(size_t)k * (size_t)ldb + (size_t)j] = v;
                else                      B[(size_t)j * (size_t)ldb + (size_t)k] = v;
            }
        }

        double alpha = (ti & 1) ? -1.5 : 1.0;
        double beta  = (ti & 1) ?  0.5 : 0.0;
        memcpy(C_mkl, C_init, (size_t)M * (size_t)N * sizeof(double));
        cblas_dgemm(CblasRowMajor, mkl_ta, mkl_tb, M, N, K, alpha, A, lda, B, ldb, beta, C_mkl, N);

        for (int ki = 0; ki < 2; ++ki) {
            ozaki_amx_config_t cfg = {64, 64, kcs[ki], 1};
            memcpy(C_oz, C_init, (size_t)M * (size_t)N * sizeof(double));
            if (ozaki_amx_dgemm_ex(plan, ta, tb, M, N, K,
                                   alpha, A, lda, B, ldb, beta, C_oz, N,
                                   16, &cfg, 0, -1, 11, NULL) != 0) {
                fprintf(stderr, "FAIL: large-K same-sign %s kc=%d returned error\n",
                        trans_str(ta, tb), kcs[ki]);
                return 1;
            }
            double fdiff = frob_rel_diff_strided(M, N, C_oz, N, C_mkl, N);
            if (isnan(fdiff) || fdiff >= 1e-14) {
                fprintf(stderr, "FAIL: large-K same-sign %s kc=%d FrobDiff=%.3e (C_oz[0]=%.6f MKL[0]=%.6f)\n",
                        trans_str(ta, tb), kcs[ki], fdiff, C_oz[0], C_mkl[0]);
                return 1;
            }
        }
    }

    /* 2b. Random entries at K=140000 (NN, NT, TN) */
    double worst_rand = 0.0;
    for (int ti = 0; ti < 3; ++ti) {
        ozaki_trans_t ta = trans[ti][0];
        ozaki_trans_t tb = trans[ti][1];
        CBLAS_TRANSPOSE mkl_ta = (ta == OZAKI_TRANS) ? CblasTrans : CblasNoTrans;
        CBLAS_TRANSPOSE mkl_tb = (tb == OZAKI_TRANS) ? CblasTrans : CblasNoTrans;
        int a_rows = (ta == OZAKI_NO_TRANS) ? M : K;
        int a_cols = (ta == OZAKI_NO_TRANS) ? K : M;
        int b_rows = (tb == OZAKI_NO_TRANS) ? K : N;
        int b_cols = (tb == OZAKI_NO_TRANS) ? N : K;
        fill_strided_uniform(a_rows, a_cols, A, a_cols, 0xFACE0001ULL + (uint64_t)ti * 19ULL);
        fill_strided_uniform(b_rows, b_cols, B, b_cols, 0xBEEF0001ULL + (uint64_t)ti * 23ULL);

        memcpy(C_mkl, C_init, (size_t)M * (size_t)N * sizeof(double));
        memcpy(C_oz,  C_init, (size_t)M * (size_t)N * sizeof(double));
        cblas_dgemm(CblasRowMajor, mkl_ta, mkl_tb, M, N, K, -1.25, A, a_cols, B, b_cols, 0.75, C_mkl, N);
        if (ozaki_amx_dgemm_ex(plan, ta, tb, M, N, K,
                               -1.25, A, a_cols, B, b_cols, 0.75, C_oz, N,
                               16, NULL, 0, -1, 11, NULL) != 0) {
            fprintf(stderr, "FAIL: large-K random %s returned error\n", trans_str(ta, tb));
            return 1;
        }
        double fdiff = frob_rel_diff_strided(M, N, C_oz, N, C_mkl, N);
        if (fdiff > worst_rand) worst_rand = fdiff;
        if (isnan(fdiff) || fdiff >= 1e-14) {
            fprintf(stderr, "FAIL: large-K random %s FrobDiff=%.3e\n", trans_str(ta, tb), fdiff);
            return 1;
        }
    }

    free(A); free(B); free(C_init); free(C_mkl); free(C_oz);
    ozaki_amx_plan_destroy(plan);
    printf("      PASS: Large-K (K=140000) same-sign (+1/-1) & random (worst FrobDiff=%.2e < 1e-14)!\n",
           worst_rand);
    return 0;
}

/* ============================================================================
 * Test 3: Prepack-B Bit-Exactness (0 bit diffs vs ozaki_amx_dgemm_ex & NUMA)
 * ============================================================================ */

static int test_prepack_b_bitexact(int test_nt) {
    printf("[3/12] Testing Prepack-B (single, split-col, stationary reuse & NUMA) 0 bit diffs...\n");
    const struct { int M, N, K; } shapes[2] = {
        {317, 289, 413},
        {512, 512, 512}
    };
    const ozaki_trans_t trans[4][2] = {
        {OZAKI_NO_TRANS, OZAKI_NO_TRANS},
        {OZAKI_NO_TRANS, OZAKI_TRANS},
        {OZAKI_TRANS,    OZAKI_NO_TRANS},
        {OZAKI_TRANS,    OZAKI_TRANS}
    };

    ozaki_amx_plan_t *plan = ozaki_amx_plan_create(test_nt, 1, 1024, 512, 512, 16);
    ozaki_blas_ctx_t *ctx  = ozaki_blas_ctx_create(test_nt, OZAKI_NUMA_SINGLE, 512, 512, 512, 16);
    if (!plan || !ctx) {
        fprintf(stderr, "FAIL: plan/ctx create failed in test_prepack_b_bitexact\n");
        ozaki_amx_plan_destroy(plan);
        ozaki_blas_ctx_destroy(ctx);
        return 1;
    }

    ozaki_amx_config_t cfg = {256, 256, 256, 1};

    for (int sh = 0; sh < 2; ++sh) {
        int M = shapes[sh].M, N = shapes[sh].N, K = shapes[sh].K;
        int Np = ((N + 31) / 32) * 32;
        int j_half = ((Np / 32) / 2) * 32;

        double *A1 = alloc_f64_zero((size_t)M * (size_t)K);
        double *A2 = alloc_f64_zero((size_t)M * (size_t)K);
        double *B  = alloc_f64_zero((size_t)K * (size_t)N);
        double *C_init = alloc_f64_zero((size_t)M * (size_t)N);
        double *C_ref  = alloc_f64_zero((size_t)M * (size_t)N);
        double *C_pre  = alloc_f64_zero((size_t)M * (size_t)N);
        double *C_col  = alloc_f64_zero((size_t)M * (size_t)N);
        double *C_numa = alloc_f64_zero((size_t)M * (size_t)N);
        int32_t *nu_ext = (int32_t *)calloc((size_t)Np, sizeof(int32_t));
        uint8_t *cf_ext = (uint8_t *)calloc((size_t)Np, sizeof(uint8_t));
        if (!A1 || !A2 || !B || !C_init || !C_ref || !C_pre || !C_col || !C_numa || !nu_ext || !cf_ext) return 1;

        for (int ti = 0; ti < 4; ++ti) {
            ozaki_trans_t ta = trans[ti][0];
            ozaki_trans_t tb = trans[ti][1];
            int lda = (ta == OZAKI_NO_TRANS) ? K : M;
            int ldb = (tb == OZAKI_NO_TRANS) ? N : K;
            int a_rows = (ta == OZAKI_NO_TRANS) ? M : K;
            int b_rows = (tb == OZAKI_NO_TRANS) ? K : N;

            fill_strided_uniform(a_rows, lda, A1, lda, 0x4100ULL + (uint64_t)(sh * 11 + ti));
            fill_strided_uniform(a_rows, lda, A2, lda, 0x4200ULL + (uint64_t)(sh * 13 + ti));
            fill_strided_uniform(b_rows, ldb, B,  ldb, 0x4300ULL + (uint64_t)(sh * 17 + ti));
            fill_strided_uniform(M, N, C_init, N,      0x4400ULL + (uint64_t)(sh * 19 + ti));

            const int ss[2] = {14, 16};
            for (int si = 0; si < 2; ++si) {
                int s = ss[si];

                /* Reference direct call with A1 */
                memcpy(C_ref, C_init, (size_t)M * (size_t)N * sizeof(double));
                if (ozaki_amx_dgemm_ex(plan, ta, tb, M, N, K, -1.5, A1, lda, B, ldb, 0.75, C_ref, N,
                                       s, &cfg, 0, -1, 11, NULL) != 0) return 1;

                /* 3a. Full prepack_b_ex + dgemm_prepacked_b_ex (A1) */
                if (ozaki_amx_scale_b_ex(plan, tb, K, N, B, ldb, s, nu_ext, cf_ext) != 0) return 1;
                if (ozaki_amx_prepack_b_ex(plan, tb, K, N, B, ldb, s, &cfg, nu_ext, cf_ext) != 0) return 1;

                memcpy(C_pre, C_init, (size_t)M * (size_t)N * sizeof(double));
                if (ozaki_amx_dgemm_prepacked_b_ex(plan, ta, M, N, K, -1.5, A1, lda, 0.75, C_pre, N,
                                                   s, &cfg, 0, -1, 11, NULL) != 0) return 1;

                int fi = 0, fj = 0;
                size_t diffs = count_bit_diffs_strided(M, N, C_ref, N, C_pre, N, &fi, &fj);
                if (diffs != 0) {
                    fprintf(stderr, "FAIL: prepack_b_ex %s %dx%dx%d s=%d diffs=%zu first=(%d,%d)\n",
                            trans_str(ta, tb), M, N, K, s, diffs, fi, fj);
                    return 1;
                }

                /* Reuse same prepacked B for A2! */
                memcpy(C_pre, C_init, (size_t)M * (size_t)N * sizeof(double));
                if (ozaki_amx_dgemm_prepacked_b_ex(plan, ta, M, N, K, 2.25, A2, lda, -0.5, C_pre, N,
                                                   s, &cfg, 0, -1, 11, NULL) != 0) return 1;
                memcpy(C_ref, C_init, (size_t)M * (size_t)N * sizeof(double));
                if (ozaki_amx_dgemm_ex(plan, ta, tb, M, N, K, 2.25, A2, lda, B, ldb, -0.5, C_ref, N,
                                       s, &cfg, 0, -1, 11, NULL) != 0) return 1;
                diffs = count_bit_diffs_strided(M, N, C_ref, N, C_pre, N, &fi, &fj);
                if (diffs != 0) {
                    fprintf(stderr, "FAIL: prepack_b_ex reuse A2 %s %dx%dx%d s=%d diffs=%zu\n",
                            trans_str(ta, tb), M, N, K, s, diffs);
                    return 1;
                }

                /* 3b. Split-column prepack_b_cols_ex ([0, j_half) + [j_half, Np)) */
                if (ozaki_amx_scale_b_ex(plan, tb, K, N, B, ldb, s,
                                         ozaki_amx_plan_nu_mut(plan),
                                         ozaki_amx_plan_col_fast_mut(plan)) != 0) return 1;
                if (ozaki_amx_prepack_b_cols_ex(plan, tb, K, N, 0, j_half, B, ldb, s, &cfg,
                                                ozaki_amx_plan_nu_mut(plan),
                                                ozaki_amx_plan_col_fast_mut(plan)) != 0) return 1;
                if (ozaki_amx_prepack_b_cols_ex(plan, tb, K, N, j_half, Np, B, ldb, s, &cfg,
                                                ozaki_amx_plan_nu_mut(plan),
                                                ozaki_amx_plan_col_fast_mut(plan)) != 0) return 1;
                memcpy(C_col, C_init, (size_t)M * (size_t)N * sizeof(double));
                if (ozaki_amx_dgemm_prepacked_b_ex(plan, ta, M, N, K, 2.25, A2, lda, -0.5, C_col, N,
                                                   s, &cfg, 0, -1, 11, NULL) != 0) return 1;
                diffs = count_bit_diffs_strided(M, N, C_ref, N, C_col, N, &fi, &fj);
                if (diffs != 0) {
                    fprintf(stderr, "FAIL: prepack_b_cols_ex %s %dx%dx%d s=%d diffs=%zu\n",
                            trans_str(ta, tb), M, N, K, s, diffs);
                    return 1;
                }

                /* 3c. High-level ozaki_numa_prepack_b + ozaki_numa_dgemm_prepacked_b */
                if (ozaki_numa_prepack_b(ctx, tb, K, N, B, ldb, s, &cfg) != 0) return 1;
                memcpy(C_numa, C_init, (size_t)M * (size_t)N * sizeof(double));
                if (ozaki_numa_dgemm_prepacked_b(ctx, ta, M, N, K, 2.25, A2, lda, -0.5, C_numa, N,
                                                 s, &cfg, NULL) != 0) return 1;
                diffs = count_bit_diffs_strided(M, N, C_ref, N, C_numa, N, &fi, &fj);
                if (diffs != 0) {
                    fprintf(stderr, "FAIL: ozaki_numa_prepack_b %s %dx%dx%d s=%d diffs=%zu\n",
                            trans_str(ta, tb), M, N, K, s, diffs);
                    return 1;
                }
            }
        }

        free(A1); free(A2); free(B); free(C_init); free(C_ref); free(C_pre); free(C_col); free(C_numa);
        free(nu_ext); free(cf_ext);
    }

    ozaki_amx_plan_destroy(plan);
    ozaki_blas_ctx_destroy(ctx);
    printf("      PASS: Prepack-B (direct, reuse, split-cols & NUMA) 0 bit diffs across NN/NT/TN/TT!\n");
    return 0;
}

/* ============================================================================
 * Test 4: Adaptive s == 0 Accuracy Across Uniform & High Dynamic Range (phi=3.0)
 * ============================================================================ */

static int test_adaptive_s(int test_nt) {
    printf("[4/12] Testing adaptive s == 0 accuracy (< 1e-14) on uniform & phi=3.0...\n");
    const int M = 512, N = 512, K = 512;
    ozaki_amx_plan_t *plan = ozaki_amx_plan_create(test_nt, 1, M, N, K, 16);
    ozaki_blas_ctx_t *ctx  = ozaki_blas_ctx_create(test_nt, OZAKI_NUMA_AUTO, M, N, K, 16);
    if (!plan || !ctx) return 1;

    double *A = alloc_f64_zero((size_t)M * (size_t)K);
    double *B = alloc_f64_zero((size_t)K * (size_t)N);
    double *C_init = alloc_f64_zero((size_t)M * (size_t)N);
    double *C_mkl  = alloc_f64_zero((size_t)M * (size_t)N);
    double *C_ex   = alloc_f64_zero((size_t)M * (size_t)N);
    double *C_numa = alloc_f64_zero((size_t)M * (size_t)N);
    if (!A || !B || !C_init || !C_mkl || !C_ex || !C_numa) return 1;

    mkl_set_dynamic(0);
    mkl_set_num_threads(test_nt);

    const char *dnames[2] = {"uniform", "phi=3.0"};
    const ozaki_trans_t tmodes[2][2] = {
        {OZAKI_NO_TRANS, OZAKI_NO_TRANS},
        {OZAKI_TRANS,    OZAKI_TRANS}
    };

    for (int di = 0; di < 2; ++di) {
        if (di == 0) {
            fill_strided_uniform(M, K, A, K, 0x5101ULL);
            fill_strided_uniform(K, N, B, N, 0x5202ULL);
            fill_strided_uniform(M, N, C_init, N, 0x5303ULL);
        } else {
            fill_strided_phi(M, K, A, K, 3.0, 0x5404ULL);
            fill_strided_phi(K, N, B, N, 3.0, 0x5505ULL);
            fill_strided_phi(M, N, C_init, N, 3.0, 0x5606ULL);
        }

        for (int ti = 0; ti < 2; ++ti) {
            ozaki_trans_t ta = tmodes[ti][0], tb = tmodes[ti][1];
            CBLAS_TRANSPOSE mta = (ta == OZAKI_TRANS) ? CblasTrans : CblasNoTrans;
            CBLAS_TRANSPOSE mtb = (tb == OZAKI_TRANS) ? CblasTrans : CblasNoTrans;

            memcpy(C_mkl,  C_init, (size_t)M * (size_t)N * sizeof(double));
            memcpy(C_ex,   C_init, (size_t)M * (size_t)N * sizeof(double));
            memcpy(C_numa, C_init, (size_t)M * (size_t)N * sizeof(double));

            cblas_dgemm(CblasRowMajor, mta, mtb, M, N, K, -2.0, A, K, B, N, 0.5, C_mkl, N);
            if (ozaki_amx_dgemm_ex(plan, ta, tb, M, N, K, -2.0, A, K, B, N, 0.5, C_ex, N,
                                   0, NULL, 0, -1, 11, NULL) != 0) {
                fprintf(stderr, "FAIL: adaptive s=0 dgemm_ex (%s %s) returned error\n",
                        dnames[di], trans_str(ta, tb));
                return 1;
            }
            if (ozaki_numa_dgemm_ex(ctx, ta, tb, M, N, K, -2.0, A, K, B, N, 0.5, C_numa, N,
                                    0, NULL, NULL) != 0) {
                fprintf(stderr, "FAIL: adaptive s=0 numa_dgemm_ex (%s %s) returned error\n",
                        dnames[di], trans_str(ta, tb));
                return 1;
            }
            double f_ex = frob_rel_diff_strided(M, N, C_ex, N, C_mkl, N);
            double f_nu = frob_rel_diff_strided(M, N, C_numa, N, C_mkl, N);
            printf("      %-8s %s: dgemm_ex=%.2e, numa_dgemm_ex=%.2e\n",
                   dnames[di], trans_str(ta, tb), f_ex, f_nu);
            if (isnan(f_ex) || f_ex >= 1e-14 || isnan(f_nu) || f_nu >= 1e-14) {
                fprintf(stderr, "FAIL: adaptive s=0 accuracy gate failed (%s %s: ex=%.3e numa=%.3e)\n",
                        dnames[di], trans_str(ta, tb), f_ex, f_nu);
                return 1;
            }
        }
    }

    free(A); free(B); free(C_init); free(C_mkl); free(C_ex); free(C_numa);
    ozaki_amx_plan_destroy(plan);
    ozaki_blas_ctx_destroy(ctx);
    printf("      PASS: Adaptive s == 0 achieved < 1e-14 on uniform & phi=3.0!\n");
    return 0;
}

/* ============================================================================
 * Test 5: Dual-Socket Zero-Dup B Collaboration Bit-Exactness (16+16 & 32+32)
 * ============================================================================ */

static int run_dual_config_bitexact(int nt_per_sock, const int *c0, const int *c1,
                                    int M, int N, int K,
                                    const double *A, const double *B, const double *C_init,
                                    double *const C_ref_1t[4]) {
    const ozaki_trans_t trans[4][2] = {
        {OZAKI_NO_TRANS, OZAKI_NO_TRANS},
        {OZAKI_NO_TRANS, OZAKI_TRANS},
        {OZAKI_TRANS,    OZAKI_NO_TRANS},
        {OZAKI_TRANS,    OZAKI_TRANS}
    };

    ozaki_blas_ctx_t *ctx = ozaki_blas_ctx_create_explicit(nt_per_sock, c0, nt_per_sock, c1,
                                                           M, N, K, 16);
    if (!ctx) {
        fprintf(stderr, "FAIL: dual ctx create (%d+%d) failed\n", nt_per_sock, nt_per_sock);
        return 1;
    }

    double *C_got = alloc_f64_zero((size_t)M * (size_t)N);
    if (!C_got) {
        ozaki_blas_ctx_destroy(ctx);
        return 1;
    }

    const ozaki_dual_b_mode_t modes[2] = {OZAKI_DUAL_B_SPLIT, OZAKI_DUAL_B_DUP};
    const char *mnames[2] = {"SPLIT", "DUP"};

    for (int mi = 0; mi < 2; ++mi) {
        ozaki_blas_ctx_set_dual_b_mode(ctx, modes[mi]);
        for (int ti = 0; ti < 4; ++ti) {
            ozaki_trans_t ta = trans[ti][0], tb = trans[ti][1];
            int lda = (ta == OZAKI_NO_TRANS) ? K : M;
            int ldb = (tb == OZAKI_NO_TRANS) ? N : K;

            memcpy(C_got, C_init, (size_t)M * (size_t)N * sizeof(double));
            if (ozaki_numa_dgemm_ex(ctx, ta, tb, M, N, K, -1.5, A, lda, B, ldb, 0.5, C_got, N,
                                    16, NULL, NULL) != 0) {
                fprintf(stderr, "FAIL: dual %d+%d %s %s %dx%dx%d returned error\n",
                        nt_per_sock, nt_per_sock, mnames[mi], trans_str(ta, tb), M, N, K);
                free(C_got);
                ozaki_blas_ctx_destroy(ctx);
                return 1;
            }
            int fi = 0, fj = 0;
            size_t diffs = count_bit_diffs_strided(M, N, C_got, N, C_ref_1t[ti], N, &fi, &fj);
            if (diffs != 0) {
                fprintf(stderr, "FAIL: dual %d+%d %s %s %dx%dx%d bit_diffs=%zu first=(%d,%d) got=%a ref=%a\n",
                        nt_per_sock, nt_per_sock, mnames[mi], trans_str(ta, tb), M, N, K,
                        diffs, fi, fj, C_got[(size_t)fi * (size_t)N + (size_t)fj],
                        C_ref_1t[ti][(size_t)fi * (size_t)N + (size_t)fj]);
                free(C_got);
                ozaki_blas_ctx_destroy(ctx);
                return 1;
            }
        }
    }

    /* Also verify dual-socket stationary prepack-B (NN and TT) */
    ozaki_blas_ctx_set_dual_b_mode(ctx, OZAKI_DUAL_B_SPLIT);
    for (int idx = 0; idx < 2; ++idx) {
        int ti = (idx == 0) ? 0 : 3;
        ozaki_trans_t ta = trans[ti][0], tb = trans[ti][1];
        int lda = (ta == OZAKI_NO_TRANS) ? K : M;
        int ldb = (tb == OZAKI_NO_TRANS) ? N : K;
        if (ozaki_numa_prepack_b(ctx, tb, K, N, B, ldb, 16, NULL) != 0) {
            fprintf(stderr, "FAIL: dual %d+%d prepack_b %s failed\n",
                    nt_per_sock, nt_per_sock, trans_str(ta, tb));
            free(C_got);
            ozaki_blas_ctx_destroy(ctx);
            return 1;
        }
        memcpy(C_got, C_init, (size_t)M * (size_t)N * sizeof(double));
        if (ozaki_numa_dgemm_prepacked_b(ctx, ta, M, N, K, -1.5, A, lda, 0.5, C_got, N,
                                         16, NULL, NULL) != 0) {
            fprintf(stderr, "FAIL: dual %d+%d dgemm_prepacked_b %s failed\n",
                    nt_per_sock, nt_per_sock, trans_str(ta, tb));
            free(C_got);
            ozaki_blas_ctx_destroy(ctx);
            return 1;
        }
        int fi = 0, fj = 0;
        size_t diffs = count_bit_diffs_strided(M, N, C_got, N, C_ref_1t[ti], N, &fi, &fj);
        if (diffs != 0) {
            fprintf(stderr, "FAIL: dual %d+%d prepack %s bit_diffs=%zu first=(%d,%d)\n",
                    nt_per_sock, nt_per_sock, trans_str(ta, tb), diffs, fi, fj);
            free(C_got);
            ozaki_blas_ctx_destroy(ctx);
            return 1;
        }
    }

    free(C_got);
    ozaki_blas_ctx_destroy(ctx);
    return 0;
}

static int test_dual_socket_zero_dup_b(const ozaki_numa_topo_t *topo) {
    printf("[5/12] Testing Dual-Socket Zero-Dup B bit-exactness vs 1T (topo: %d sockets, %d+%d CPUs)...\n",
           topo->num_sockets, topo->n_sock0, topo->n_sock1);
    if (topo->num_sockets < 2) {
        printf("      SKIP: Only 1 NUMA socket visible in current CPU affinity mask.\n");
        return 0;
    }

    const ozaki_trans_t trans[4][2] = {
        {OZAKI_NO_TRANS, OZAKI_NO_TRANS},
        {OZAKI_NO_TRANS, OZAKI_TRANS},
        {OZAKI_TRANS,    OZAKI_NO_TRANS},
        {OZAKI_TRANS,    OZAKI_TRANS}
    };

    /* 5a. Odd non-multiple-of-32 shape (317x289x413) in dual-socket SPLIT mode */
    {
        int M = 317, N = 289, K = 413;
        int min_nt = (topo->n_sock0 < topo->n_sock1) ? topo->n_sock0 : topo->n_sock1;
        int nt_odd = (min_nt >= 8) ? 8 : min_nt;

        ozaki_amx_plan_t *p1 = ozaki_amx_plan_create_pinned(1, topo->cpus_sock0, 1, M, N, K, 16);
        if (!p1) return 1;
        double *A = alloc_f64_zero((size_t)M * (size_t)K);
        double *B = alloc_f64_zero((size_t)K * (size_t)N);
        double *C_init = alloc_f64_zero((size_t)M * (size_t)N);
        double *C_ref[4];
        for (int ti = 0; ti < 4; ++ti) C_ref[ti] = alloc_f64_zero((size_t)M * (size_t)N);
        fill_strided_uniform(M, K, A, K, 0x6101ULL);
        fill_strided_uniform(K, N, B, N, 0x6202ULL);
        fill_strided_uniform(M, N, C_init, N, 0x6303ULL);

        for (int ti = 0; ti < 4; ++ti) {
            ozaki_trans_t ta = trans[ti][0], tb = trans[ti][1];
            int lda = (ta == OZAKI_NO_TRANS) ? K : M;
            int ldb = (tb == OZAKI_NO_TRANS) ? N : K;
            memcpy(C_ref[ti], C_init, (size_t)M * (size_t)N * sizeof(double));
            if (ozaki_amx_dgemm_ex(p1, ta, tb, M, N, K, -1.5, A, lda, B, ldb, 0.5, C_ref[ti], N,
                                   16, NULL, 0, -1, 11, NULL) != 0) return 1;
        }
        ozaki_amx_plan_destroy(p1);

        if (run_dual_config_bitexact(nt_odd, topo->cpus_sock0, topo->cpus_sock1,
                                     M, N, K, A, B, C_init, C_ref) != 0) return 1;

        free(A); free(B); free(C_init);
        for (int ti = 0; ti < 4; ++ti) free(C_ref[ti]);
        printf("      PASS: Dual %d+%d odd 317x289x413 (NN/NT/TN/TT, SPLIT/DUP/Prepack) == 1T (0 bit diffs)!\n",
               nt_odd, nt_odd);
    }

    /* 5b. Full N=4096 (NN/NT/TN/TT, alpha=-1.5, beta=0.5, s=16) for 16+16 and 32+32 */
    {
        const int N = 4096;
        const size_t elems = (size_t)N * (size_t)N;
        double *A = alloc_f64_zero(elems);
        double *B = alloc_f64_zero(elems);
        double *C_init = alloc_f64_zero(elems);
        double *C_ref[4];
        for (int ti = 0; ti < 4; ++ti) C_ref[ti] = alloc_f64_zero(elems);
        if (!A || !B || !C_init || !C_ref[0] || !C_ref[1] || !C_ref[2] || !C_ref[3]) return 1;

        fill_strided_uniform(N, N, A, N, 0x7101ULL);
        fill_strided_uniform(N, N, B, N, 0x7202ULL);
        fill_strided_uniform(N, N, C_init, N, 0x7303ULL);

        ozaki_amx_plan_t *p1 = ozaki_amx_plan_create_pinned(1, topo->cpus_sock0, 1, N, N, N, 16);
        if (!p1) return 1;
        for (int ti = 0; ti < 4; ++ti) {
            ozaki_trans_t ta = trans[ti][0], tb = trans[ti][1];
            memcpy(C_ref[ti], C_init, elems * sizeof(double));
            if (ozaki_amx_dgemm_ex(p1, ta, tb, N, N, N, -1.5, A, N, B, N, 0.5, C_ref[ti], N,
                                   16, NULL, 0, -1, 11, NULL) != 0) return 1;
        }
        ozaki_amx_plan_destroy(p1);

        int tested_any = 0;
        if (topo->n_sock0 >= 16 && topo->n_sock1 >= 16) {
            if (run_dual_config_bitexact(16, topo->cpus_sock0, topo->cpus_sock1,
                                         N, N, N, A, B, C_init, C_ref) != 0) return 1;
            printf("      PASS: Dual 16+16 N=4096 (NN/NT/TN/TT, SPLIT/DUP/Prepack) == 1T (0 bit diffs)!\n");
            tested_any = 1;
        }
        if (topo->n_sock0 >= 32 && topo->n_sock1 >= 32) {
            if (run_dual_config_bitexact(32, topo->cpus_sock0, topo->cpus_sock1,
                                         N, N, N, A, B, C_init, C_ref) != 0) return 1;
            printf("      PASS: Dual 32+32 N=4096 (NN/NT/TN/TT, SPLIT/DUP/Prepack) == 1T (0 bit diffs)!\n");
            tested_any = 1;
        }
        if (!tested_any) {
            int min_nt = (topo->n_sock0 < topo->n_sock1) ? topo->n_sock0 : topo->n_sock1;
            if (run_dual_config_bitexact(min_nt, topo->cpus_sock0, topo->cpus_sock1,
                                         N, N, N, A, B, C_init, C_ref) != 0) return 1;
            printf("      PASS: Dual %d+%d N=4096 (NN/NT/TN/TT, SPLIT/DUP/Prepack) == 1T (0 bit diffs)!\n",
                   min_nt, min_nt);
        }

        free(A); free(B); free(C_init);
        for (int ti = 0; ti < 4; ++ti) free(C_ref[ti]);
    }
    return 0;
}

/* ============================================================================
 * Test 6: Outer M_tile x N_tile Tiled Path Bit-Exactness (0 bit diffs vs Untiled)
 * ============================================================================ */

static int test_outer_tiling_bitexact(const ozaki_numa_topo_t *topo, int test_nt) {
    printf("[6/12] Testing outer M_tile x N_tile tiled path == untiled (0 bit diffs)...\n");
    const struct { int M, N, K, cap_m, cap_n; } cases[2] = {
        {1057, 1031,  640, 512, 512}, /* odd dims -> 3x3 outer tiles with tiny tail tiles */
        {2048, 2048, 1024, 512, 512}  /* aligned dims -> 4x4 outer tiles */
    };
    const ozaki_trans_t trans[4][2] = {
        {OZAKI_NO_TRANS, OZAKI_NO_TRANS},
        {OZAKI_NO_TRANS, OZAKI_TRANS},
        {OZAKI_TRANS,    OZAKI_NO_TRANS},
        {OZAKI_TRANS,    OZAKI_TRANS}
    };

    ozaki_blas_ctx_t *ctx_single = ozaki_blas_ctx_create(test_nt, OZAKI_NUMA_SINGLE, 0, 0, 0, 16);
    ozaki_blas_ctx_t *ctx_dual = (topo->num_sockets >= 2)
        ? ozaki_blas_ctx_create(topo->total_cpus, OZAKI_NUMA_DUAL, 0, 0, 0, 16)
        : NULL;
    if (!ctx_single || (topo->num_sockets >= 2 && !ctx_dual)) {
        fprintf(stderr, "FAIL: ctx create failed in test_outer_tiling_bitexact\n");
        ozaki_blas_ctx_destroy(ctx_single);
        ozaki_blas_ctx_destroy(ctx_dual);
        return 1;
    }

    for (int ci = 0; ci < 2; ++ci) {
        int M = cases[ci].M, N = cases[ci].N, K = cases[ci].K;
        double *A = alloc_f64_zero((size_t)M * (size_t)K);
        double *B = alloc_f64_zero((size_t)K * (size_t)N);
        double *C_init = alloc_f64_zero((size_t)M * (size_t)N);
        double *C_untiled = alloc_f64_zero((size_t)M * (size_t)N);
        double *C_tiled_s = alloc_f64_zero((size_t)M * (size_t)N);
        double *C_tiled_d = alloc_f64_zero((size_t)M * (size_t)N);
        if (!A || !B || !C_init || !C_untiled || !C_tiled_s || !C_tiled_d) return 1;

        for (int ti = 0; ti < 4; ++ti) {
            ozaki_trans_t ta = trans[ti][0], tb = trans[ti][1];
            int lda = (ta == OZAKI_NO_TRANS) ? K : M;
            int ldb = (tb == OZAKI_NO_TRANS) ? N : K;
            int a_rows = (ta == OZAKI_NO_TRANS) ? M : K;
            int b_rows = (tb == OZAKI_NO_TRANS) ? K : N;

            fill_strided_uniform(a_rows, lda, A, lda, 0x8100ULL + (uint64_t)(ci * 17 + ti));
            fill_strided_uniform(b_rows, ldb, B, ldb, 0x8200ULL + (uint64_t)(ci * 19 + ti));
            fill_strided_uniform(M, N, C_init, N,     0x8300ULL + (uint64_t)(ci * 23 + ti));

            /* Untiled reference */
            ozaki_blas_ctx_set_tile_cap(ctx_single, 0, 0);
            memcpy(C_untiled, C_init, (size_t)M * (size_t)N * sizeof(double));
            if (ozaki_numa_dgemm_ex(ctx_single, ta, tb, M, N, K, -1.5, A, lda, B, ldb, 0.5, C_untiled, N,
                                    16, NULL, NULL) != 0) return 1;

            /* Single-socket outer-tiled */
            ozaki_blas_ctx_set_tile_cap(ctx_single, cases[ci].cap_m, cases[ci].cap_n);
            memcpy(C_tiled_s, C_init, (size_t)M * (size_t)N * sizeof(double));
            if (ozaki_numa_dgemm_ex(ctx_single, ta, tb, M, N, K, -1.5, A, lda, B, ldb, 0.5, C_tiled_s, N,
                                    16, NULL, NULL) != 0) return 1;

            int fi = 0, fj = 0;
            size_t diffs = count_bit_diffs_strided(M, N, C_untiled, N, C_tiled_s, N, &fi, &fj);
            if (diffs != 0) {
                fprintf(stderr, "FAIL: outer-tiled single %s %dx%dx%d cap=%dx%d diffs=%zu first=(%d,%d)\n",
                        trans_str(ta, tb), M, N, K, cases[ci].cap_m, cases[ci].cap_n, diffs, fi, fj);
                return 1;
            }

            /* Dual-socket outer-tiled */
            if (ctx_dual) {
                ozaki_blas_ctx_set_tile_cap(ctx_dual, cases[ci].cap_m, cases[ci].cap_n);
                memcpy(C_tiled_d, C_init, (size_t)M * (size_t)N * sizeof(double));
                if (ozaki_numa_dgemm_ex(ctx_dual, ta, tb, M, N, K, -1.5, A, lda, B, ldb, 0.5, C_tiled_d, N,
                                        16, NULL, NULL) != 0) return 1;
                diffs = count_bit_diffs_strided(M, N, C_untiled, N, C_tiled_d, N, &fi, &fj);
                if (diffs != 0) {
                    fprintf(stderr, "FAIL: outer-tiled dual %s %dx%dx%d cap=%dx%d diffs=%zu first=(%d,%d)\n",
                            trans_str(ta, tb), M, N, K, cases[ci].cap_m, cases[ci].cap_n, diffs, fi, fj);
                    return 1;
                }
            }
        }
        free(A); free(B); free(C_init); free(C_untiled); free(C_tiled_s); free(C_tiled_d);
    }

    ozaki_blas_ctx_destroy(ctx_single);
    ozaki_blas_ctx_destroy(ctx_dual);
    printf("      PASS: Outer M_tile x N_tile tiling (1057x1031 & 2048x2048, NN/NT/TN/TT) == untiled (0 bit diffs)!\n");
    return 0;
}

/* ============================================================================
 * Test 7: Shape Routing Heuristic Verification
 * ============================================================================ */

static int test_shape_routing(void) {
    printf("[7/12] Testing ozaki_blas_should_use_amx routing heuristic...\n");
    const char *prev_env = getenv("OZAKI_MIN_DIM");
    char *saved = prev_env ? strdup(prev_env) : NULL;
    unsetenv("OZAKI_MIN_DIM");

    int ok = 1;
    if (ozaki_blas_should_use_amx(0, 4096, 4096, 32) != 0) ok = 0;
    if (ozaki_blas_should_use_amx(512, 512, 512, 32) != 0) ok = 0;
    if (ozaki_blas_should_use_amx(1024, 1024, 1024, 32) != 0) ok = 0;
    if (ozaki_blas_should_use_amx(4096, 4096, 256, 32) != 0) ok = 0;
    if (ozaki_blas_should_use_amx(1600, 1600, 1600, 32) != 0) ok = 0; /* vol < 2048^3 */
    if (ozaki_blas_should_use_amx(2048, 2048, 2048, 32) != 1) ok = 0;
    if (ozaki_blas_should_use_amx(4096, 4096, 4096, 32) != 1) ok = 0;
    if (ozaki_blas_should_use_amx(8192, 8192, 8192, 64) != 1) ok = 0;

    setenv("OZAKI_MIN_DIM", "512", 1);
    if (ozaki_blas_should_use_amx(256, 256, 256, 32) != 0) ok = 0;
    if (ozaki_blas_should_use_amx(512, 512, 512, 32) != 1) ok = 0;

    if (saved) {
        setenv("OZAKI_MIN_DIM", saved, 1);
        free(saved);
    } else {
        unsetenv("OZAKI_MIN_DIM");
    }

    if (!ok) {
        fprintf(stderr, "FAIL: ozaki_blas_should_use_amx routing check failed\n");
        return 1;
    }
    printf("      PASS: Shape routing heuristic verified (default & OZAKI_MIN_DIM override)!\n");
    return 0;
}

/* ============================================================================
 * Test 8: Exhaustive NaN / +Inf / -Inf + beta != 0 Atomicity Gate (#111)
 * ============================================================================ */

static int check_nonfinite_case(const char *label, ozaki_blas_ctx_t *ctx,
                                int M, int N, int K,
                                double alpha, const double *A,
                                const double *B, double beta,
                                const double *C_orig, double *C_work, double *C_mkl_ref) {
    size_t mn = (size_t)M * (size_t)N;
    memcpy(C_work, C_orig, mn * sizeof(double));
    int rc = ozaki_numa_dgemm_ex(ctx, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                 M, N, K, alpha, A, K, B, N, beta, C_work, N,
                                 16, NULL, NULL);
    if (rc == 0) {
        fprintf(stderr, "FAIL: nonfinite atomicity [%s] unexpectedly returned rc=0\n", label);
        return 1;
    }

    int fi = 0, fj = 0;
    size_t bdiffs = count_bit_diffs_strided(M, N, C_work, N, C_orig, N, &fi, &fj);
    if (bdiffs != 0) {
        fprintf(stderr, "FAIL: nonfinite atomicity [%s] mutated C (%zu bit diffs, first=(%d,%d) got=%a orig=%a)\n",
                label, bdiffs, fi, fj, C_work[(size_t)fi * N + fj], C_orig[(size_t)fi * N + fj]);
        return 1;
    }

    /* Simulate LD_PRELOAD MKL fallback on C_work and verify 0 bit diffs vs pure MKL on C_orig */
    memcpy(C_mkl_ref, C_orig, mn * sizeof(double));
    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, M, N, K,
                alpha, A, K, B, N, beta, C_work, N);
    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, M, N, K,
                alpha, A, K, B, N, beta, C_mkl_ref, N);
    for (size_t idx = 0; idx < mn; ++idx) {
        double g = C_work[idx], r = C_mkl_ref[idx];
        if (isnan(g) && isnan(r)) continue;
        if (f64_bits(g) != f64_bits(r)) {
            fprintf(stderr, "FAIL: nonfinite atomicity [%s] MKL fallback mismatch at idx=%zu (got=%a ref=%a)\n",
                    label, idx, g, r);
            return 1;
        }
    }
    return 0;
}

static int test_nonfinite_atomicity(const ozaki_numa_topo_t *topo, int test_nt) {
    printf("[8/12] Testing NaN/+Inf/-Inf + beta!=0 atomicity (S0, S1, B-split, outer-tiling, alpha/beta) & ctx_trim...\n");
    const int M = 1057, N = 1031, K = 256;
    const size_t szA = (size_t)M * (size_t)K;
    const size_t szB = (size_t)K * (size_t)N;
    const size_t szC = (size_t)M * (size_t)N;

    double *A_clean   = alloc_f64_zero(szA);
    double *B_clean   = alloc_f64_zero(szB);
    double *A_work    = alloc_f64_zero(szA);
    double *B_work    = alloc_f64_zero(szB);
    double *C_orig    = alloc_f64_zero(szC);
    double *C_work    = alloc_f64_zero(szC);
    double *C_mkl_ref = alloc_f64_zero(szC);
    if (!A_clean || !B_clean || !A_work || !B_work || !C_orig || !C_work || !C_mkl_ref) return 1;

    fill_strided_uniform(M, K, A_clean, K, 0x9100ULL);
    fill_strided_uniform(K, N, B_clean, N, 0x9200ULL);
    fill_strided_uniform(M, N, C_orig,  N, 0x9300ULL);

    ozaki_blas_ctx_t *ctx_s = ozaki_blas_ctx_create(test_nt, OZAKI_NUMA_SINGLE, 0, 0, 0, 16);
    ozaki_blas_ctx_t *ctx_d = NULL;
    if (topo->num_sockets >= 2 && topo->n_sock0 >= 4 && topo->n_sock1 >= 4) {
        int nt_per = (topo->n_sock0 >= 16 && topo->n_sock1 >= 16) ? 16 : 4;
        ctx_d = ozaki_blas_ctx_create_explicit(nt_per, topo->cpus_sock0,
                                               nt_per, topo->cpus_sock1, 0, 0, 0, 16);
    }
    if (!ctx_s) return 1;

    mkl_set_dynamic(0);
    mkl_set_num_threads(test_nt);

    const double poisons[3] = {NAN, INFINITY, -INFINITY};
    const char  *pnames[3]  = {"NaN", "+Inf", "-Inf"};
    const double betas[3]   = {0.0, 1.0, -2.5};
    int cases_checked = 0;

    ozaki_blas_ctx_t *ctxs[2] = {ctx_s, ctx_d};
    const char *cnames[2]     = {"single", "dual"};

    for (int ci = 0; ci < 2; ++ci) {
        ozaki_blas_ctx_t *ctx = ctxs[ci];
        if (!ctx) continue;

        /* Mode 0 = untiled; Mode 1 = forced outer M_tile x N_tile (cap 512x512 -> 3x3 tiles!) */
        for (int tiled = 0; tiled < 2; ++tiled) {
            ozaki_blas_ctx_set_tile_cap(ctx, tiled ? 512 : 0, tiled ? 512 : 0);

            for (int pi = 0; pi < 3; ++pi) {
                double poison = poisons[pi];
                for (int bi = 0; bi < 3; ++bi) {
                    double beta = betas[bi];
                    char lbl[128];

                    /* (a) A top half (Socket 0 rows) */
                    memcpy(A_work, A_clean, szA * sizeof(double));
                    memcpy(B_work, B_clean, szB * sizeof(double));
                    A_work[(size_t)7 * (size_t)K + 19] = poison;
                    snprintf(lbl, sizeof(lbl), "%s_%s_A_top_%s_b%.1f", cnames[ci], tiled ? "tiled" : "untiled", pnames[pi], beta);
                    if (check_nonfinite_case(lbl, ctx, M, N, K, 1.7, A_work, B_work, beta, C_orig, C_work, C_mkl_ref) != 0) return 1;
                    cases_checked++;

                    /* (b) A bottom half (Socket 1 rows / late M-tile!) */
                    memcpy(A_work, A_clean, szA * sizeof(double));
                    A_work[(size_t)(M - 5) * (size_t)K + 31] = poison;
                    snprintf(lbl, sizeof(lbl), "%s_%s_A_bot_%s_b%.1f", cnames[ci], tiled ? "tiled" : "untiled", pnames[pi], beta);
                    if (check_nonfinite_case(lbl, ctx, M, N, K, 1.7, A_work, B_work, beta, C_orig, C_work, C_mkl_ref) != 0) return 1;
                    cases_checked++;

                    /* (c1) B left half */
                    memcpy(A_work, A_clean, szA * sizeof(double));
                    memcpy(B_work, B_clean, szB * sizeof(double));
                    B_work[(size_t)13 * (size_t)N + 9] = poison;
                    snprintf(lbl, sizeof(lbl), "%s_%s_B_left_%s_b%.1f", cnames[ci], tiled ? "tiled" : "untiled", pnames[pi], beta);
                    if (check_nonfinite_case(lbl, ctx, M, N, K, 1.7, A_work, B_work, beta, C_orig, C_work, C_mkl_ref) != 0) return 1;
                    cases_checked++;

                    /* (c2) B right half / late N-tile */
                    memcpy(B_work, B_clean, szB * sizeof(double));
                    B_work[(size_t)(K - 9) * (size_t)N + (size_t)(N - 7)] = poison;
                    snprintf(lbl, sizeof(lbl), "%s_%s_B_right_%s_b%.1f", cnames[ci], tiled ? "tiled" : "untiled", pnames[pi], beta);
                    if (check_nonfinite_case(lbl, ctx, M, N, K, 1.7, A_work, B_work, beta, C_orig, C_work, C_mkl_ref) != 0) return 1;
                    cases_checked++;

                    /* (e) Non-finite alpha and non-finite beta */
                    memcpy(B_work, B_clean, szB * sizeof(double));
                    snprintf(lbl, sizeof(lbl), "%s_%s_alpha_%s_b%.1f", cnames[ci], tiled ? "tiled" : "untiled", pnames[pi], beta);
                    if (check_nonfinite_case(lbl, ctx, M, N, K, poison, A_work, B_work, beta, C_orig, C_work, C_mkl_ref) != 0) return 1;
                    cases_checked++;

                    if (bi == 0) {
                        snprintf(lbl, sizeof(lbl), "%s_%s_beta_%s", cnames[ci], tiled ? "tiled" : "untiled", pnames[pi]);
                        if (check_nonfinite_case(lbl, ctx, M, N, K, 1.7, A_work, B_work, poison, C_orig, C_work, C_mkl_ref) != 0) return 1;
                        cases_checked++;
                    }
                }
            }
        }

        /* Verify ozaki_blas_ctx_trim() releases workspace and cleanly rebuilds on next call */
        ozaki_blas_ctx_set_tile_cap(ctx, 0, 0);
        ozaki_blas_ctx_trim(ctx);
        if (ozaki_blas_ctx_workspace_bytes(ctx) != 0) {
            fprintf(stderr, "FAIL: ozaki_blas_ctx_trim(%s) left %zu bytes allocated\n",
                    cnames[ci], ozaki_blas_ctx_workspace_bytes(ctx));
            return 1;
        }
        memcpy(C_work, C_orig, szC * sizeof(double));
        if (ozaki_numa_dgemm_ex(ctx, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                M, N, K, 1.7, A_clean, K, B_clean, N, -2.5, C_work, N,
                                16, NULL, NULL) != 0) {
            fprintf(stderr, "FAIL: post-trim dgemm (%s) failed\n", cnames[ci]);
            return 1;
        }
        memcpy(C_mkl_ref, C_orig, szC * sizeof(double));
        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, M, N, K,
                    1.7, A_clean, K, B_clean, N, -2.5, C_mkl_ref, N);
        double fdiff = frob_rel_diff_strided(M, N, C_work, N, C_mkl_ref, N);
        if (isnan(fdiff) || fdiff >= 1e-14) {
            fprintf(stderr, "FAIL: post-trim dgemm (%s) FrobDiff=%.3e\n", cnames[ci], fdiff);
            return 1;
        }
    }

    free(A_clean); free(B_clean); free(A_work); free(B_work);
    free(C_orig); free(C_work); free(C_mkl_ref);
    ozaki_blas_ctx_destroy(ctx_s);
    ozaki_blas_ctx_destroy(ctx_d);
    printf("      PASS: %d NaN/+Inf/-Inf + beta!=0 atomicity cases (0 bit diffs on C, clean MKL fallback) & ctx_trim PASS!\n",
           cases_checked);
    return 0;
}

/* ============================================================================
 * Test 9: Native Ozaki-II Lower-Triangle DSYRK (ozaki_numa_dsyrk_lower) + Fork Safety
 * ============================================================================ */

static double make_sentinel_nan(size_t tag) {
    uint64_t bits = 0x7ff8000000000000ULL | ((uint64_t)(tag & 0x0003ffffffffffffULL) + 1ULL);
    double v = 0.0;
    memcpy(&v, &bits, sizeof(v));
    return v;
}

static void fill_colmajor_lower_with_upper_nan(int N, int ldc, double *C, uint64_t seed) {
    g_rng = seed;
    for (int j = 0; j < N; ++j) {
        for (int i = 0; i < N; ++i) {
            size_t off = (size_t)j * (size_t)ldc + (size_t)i;
            if (i < j) {
                C[off] = make_sentinel_nan(off);
            } else {
                C[off] = rand_uniform_f64();
            }
        }
    }
}

static int verify_upper_nan_untouched(const char *label, int N, int ldc, const double *C) {
    for (int j = 0; j < N; ++j) {
        for (int i = 0; i < j; ++i) {
            size_t off = (size_t)j * (size_t)ldc + (size_t)i;
            double exp_nan = make_sentinel_nan(off);
            if (f64_bits(C[off]) != f64_bits(exp_nan)) {
                fprintf(stderr, "FAIL: DSYRK [%s] mutated strict upper sentinel at ColMajor (%d,%d) got=0x%016llx exp=0x%016llx\n",
                        label, i, j, (unsigned long long)f64_bits(C[off]), (unsigned long long)f64_bits(exp_nan));
                return 1;
            }
        }
    }
    return 0;
}

static double frob_rel_diff_colmajor_lower(int N, int ldc, const double *C_got, const double *C_ref) {
    double num = 0.0, den = 0.0;
    for (int j = 0; j < N; ++j) {
        for (int i = j; i < N; ++i) {
            size_t off = (size_t)j * (size_t)ldc + (size_t)i;
            double d = C_got[off] - C_ref[off];
            num += d * d;
            den += C_ref[off] * C_ref[off];
        }
    }
    return (den > 0.0) ? sqrt(num / den) : sqrt(num);
}

static size_t count_bit_diffs_colmajor_lower(int N, int ldc, const double *A, const double *B,
                                             int *first_i, int *first_j) {
    size_t diffs = 0;
    for (int j = 0; j < N; ++j) {
        for (int i = j; i < N; ++i) {
            size_t off = (size_t)j * (size_t)ldc + (size_t)i;
            if (f64_bits(A[off]) != f64_bits(B[off])) {
                if (diffs == 0) {
                    if (first_i) *first_i = i;
                    if (first_j) *first_j = j;
                }
                diffs++;
            }
        }
    }
    return diffs;
}

static int test_dsyrk_lower(const ozaki_numa_topo_t *topo, int test_nt) {
    printf("[9/12] Testing ozaki_numa_dsyrk_lower (s=8,10,16; odd/rect; NaN-upper; atomicity; 1T==64T) & fork safety...\n");

    ozaki_blas_ctx_t *ctx1 = ozaki_blas_ctx_create_explicit(1, &topo->cpus_sock0[0], 0, NULL, 0, 0, 0, 16);
    ozaki_blas_ctx_t *ctx_s = ozaki_blas_ctx_create(test_nt, OZAKI_NUMA_SINGLE, 0, 0, 0, 16);
    ozaki_blas_ctx_t *ctx_d = NULL;
    if (topo->num_sockets >= 2) {
        ctx_d = ozaki_blas_ctx_create(topo->total_cpus, OZAKI_NUMA_DUAL, 0, 0, 0, 16);
    }
    if (!ctx1 || !ctx_s || (topo->num_sockets >= 2 && !ctx_d)) {
        fprintf(stderr, "FAIL: ctx create failed in test_dsyrk_lower\n");
        return 1;
    }

    mkl_set_dynamic(0);
    mkl_set_num_threads(test_nt);

    /* 1. Accuracy vs MKL + strict upper NaN untouched + 1T == dual bitwise identity across shapes & s */
    const struct { int N, K, lda_pad, ldc_pad; } shapes[] = {
        {1,    1,   0, 0},
        {31,   33,  5, 7},
        {65,   129, 3, 11},
        {257,  193, 0, 0},
        {320,  2048, 5, 7},
        {513,  640, 7, 9},
        {1057, 1024, 0, 0}
    };
    const int ss[3] = {8, 10, 16};
    const double tols[3] = {1e-5, 1e-9, 1e-14};
    const double alphas[4] = {1.0, -1.0, 1.7, 0.0};
    const double betas[4]  = {0.0,  1.0, -2.5, -2.5};

    int total_cases = 0;
    for (size_t sh = 0; sh < sizeof(shapes) / sizeof(shapes[0]); ++sh) {
        int N = shapes[sh].N, K = shapes[sh].K;
        int lda = N + shapes[sh].lda_pad;
        int ldc = N + shapes[sh].ldc_pad;

        double *A = alloc_f64_zero((size_t)K * (size_t)lda);
        double *C_init = alloc_f64_zero((size_t)N * (size_t)ldc);
        double *C_1t   = alloc_f64_zero((size_t)N * (size_t)ldc);
        double *C_dual = alloc_f64_zero((size_t)N * (size_t)ldc);
        double *C_mkl  = alloc_f64_zero((size_t)N * (size_t)ldc);
        if (!A || !C_init || !C_1t || !C_dual || !C_mkl) return 1;

        fill_strided_uniform(K, N, A, lda, 0xA100ULL + (uint64_t)sh * 31ULL);
        fill_colmajor_lower_with_upper_nan(N, ldc, C_init, 0xB200ULL + (uint64_t)sh * 37ULL);

        for (int si = 0; si < 3; ++si) {
            int s = ss[si];
            for (int ab = 0; ab < 4; ++ab) {
                /* Skip redundant combos on largest shape except primary (-1, 1) and (1.7, -2.5) */
                if (N >= 1000 && ab == 0 && si != 2) continue;
                double alpha = alphas[ab], beta = betas[ab];
                char lbl[128];
                snprintf(lbl, sizeof(lbl), "N=%d_K=%d_s=%d_a%.1f_b%.1f", N, K, s, alpha, beta);

                memcpy(C_1t, C_init, (size_t)N * (size_t)ldc * sizeof(double));
                if (ozaki_numa_dsyrk_lower(ctx1, N, K, alpha, A, lda, beta, C_1t, ldc, s, NULL) != 0) {
                    fprintf(stderr, "FAIL: DSYRK 1T [%s] returned error\n", lbl);
                    return 1;
                }
                if (verify_upper_nan_untouched(lbl, N, ldc, C_1t) != 0) return 1;

                memcpy(C_mkl, C_init, (size_t)N * (size_t)ldc * sizeof(double));
                cblas_dsyrk(CblasColMajor, CblasLower, CblasNoTrans, N, K, alpha, A, lda, beta, C_mkl, ldc);

                double fdiff = frob_rel_diff_colmajor_lower(N, ldc, C_1t, C_mkl);
                if (isnan(fdiff) || fdiff > tols[si]) {
                    fprintf(stderr, "FAIL: DSYRK 1T [%s] FrobDiff=%.3e > %.1e\n", lbl, fdiff, tols[si]);
                    return 1;
                }

                ozaki_blas_ctx_t *ctx_par = ctx_d ? ctx_d : ctx_s;
                memcpy(C_dual, C_init, (size_t)N * (size_t)ldc * sizeof(double));
                if (ozaki_numa_dsyrk_lower(ctx_par, N, K, alpha, A, lda, beta, C_dual, ldc, s, NULL) != 0) {
                    fprintf(stderr, "FAIL: DSYRK par [%s] returned error\n", lbl);
                    return 1;
                }
                if (verify_upper_nan_untouched(lbl, N, ldc, C_dual) != 0) return 1;

                int fi = 0, fj = 0;
                size_t diffs = count_bit_diffs_colmajor_lower(N, ldc, C_1t, C_dual, &fi, &fj);
                if (diffs != 0) {
                    fprintf(stderr, "FAIL: DSYRK 1T != par [%s] diffs=%zu first=(%d,%d)\n", lbl, diffs, fi, fj);
                    return 1;
                }
                total_cases++;
            }
        }

        /* Also test K == 0 quick exit on N=65 */
        if (N == 65) {
            memcpy(C_dual, C_init, (size_t)N * (size_t)ldc * sizeof(double));
            if (ozaki_numa_dsyrk_lower(ctx_s, N, 0, 1.5, NULL, lda, -2.0, C_dual, ldc, 16, NULL) != 0) return 1;
            if (verify_upper_nan_untouched("K=0", N, ldc, C_dual) != 0) return 1;
            memcpy(C_mkl, C_init, (size_t)N * (size_t)ldc * sizeof(double));
            cblas_dsyrk(CblasColMajor, CblasLower, CblasNoTrans, N, 0, 1.5, A, lda, -2.0, C_mkl, ldc);
            if (frob_rel_diff_colmajor_lower(N, ldc, C_dual, C_mkl) > 1e-15) return 1;
        }

        free(A); free(C_init); free(C_1t); free(C_dual); free(C_mkl);
    }

    /* 2. Tiled vs untiled and nonfinite atomicity. Profile B uses byte
     * partials in the larger untiled case, with one element in the last K block. */
    for (int large = 0; large <= 1; ++large) {
        const int N = large ? 2049 : 641, K = large ? 2049 : 320;
        double *A = alloc_f64_zero((size_t)K * (size_t)N);
        double *A_bad = alloc_f64_zero((size_t)K * (size_t)N);
        double *C_init = alloc_f64_zero((size_t)N * (size_t)N);
        double *C_unt = alloc_f64_zero((size_t)N * (size_t)N);
        double *C_til = alloc_f64_zero((size_t)N * (size_t)N);
        if (!A || !A_bad || !C_init || !C_unt || !C_til) return 1;

        fill_strided_uniform(K, N, A, N, 0xC300ULL);
        fill_colmajor_lower_with_upper_nan(N, N, C_init, 0xD400ULL);

        ozaki_blas_ctx_t *ctx_par = ctx_d ? ctx_d : ctx_s;
        ozaki_blas_ctx_set_tile_cap(ctx_par, 0, 0);
        memcpy(C_unt, C_init, (size_t)N * (size_t)N * sizeof(double));
        if (ozaki_numa_dsyrk_lower(ctx_par, N, K, -1.0, A, N, 1.0, C_unt, N, 16, NULL) != 0) return 1;
        if (verify_upper_nan_untouched("untiled", N, N, C_unt) != 0) return 1;

        ozaki_blas_ctx_set_tile_cap(ctx_par, 256, 256);
        memcpy(C_til, C_init, (size_t)N * (size_t)N * sizeof(double));
        if (ozaki_numa_dsyrk_lower(ctx_par, N, K, -1.0, A, N, 1.0, C_til, N, 16, NULL) != 0) return 1;
        if (verify_upper_nan_untouched("tiled", N, N, C_til) != 0) return 1;
        int fi = 0, fj = 0;
        if (count_bit_diffs_colmajor_lower(N, N, C_unt, C_til, &fi, &fj) != 0) {
            fprintf(stderr, "FAIL: DSYRK tiled != untiled at (%d,%d)\n", fi, fj);
            return 1;
        }

        /* Atomicity: NaN in late column of A, +Inf in early column, non-finite alpha/beta (both tiled & untiled) */
        for (int tiled = 0; tiled < 2; ++tiled) {
            ozaki_blas_ctx_set_tile_cap(ctx_par, tiled ? 256 : 0, tiled ? 256 : 0);
            memcpy(A_bad, A, (size_t)K * (size_t)N * sizeof(double));
            A_bad[(size_t)(K - 3) * (size_t)N + (size_t)(N - 5)] = NAN;
            memcpy(C_til, C_init, (size_t)N * (size_t)N * sizeof(double));
            if (ozaki_numa_dsyrk_lower(ctx_par, N, K, -1.0, A_bad, N, -2.5, C_til, N, 16, NULL) == 0) return 1;
            if (count_bit_diffs_strided(N, N, C_til, N, C_init, N, &fi, &fj) != 0) {
                fprintf(stderr, "FAIL: DSYRK atomicity mutated C (tiled=%d) at (%d,%d)\n", tiled, fi, fj);
                return 1;
            }

            memcpy(C_til, C_init, (size_t)N * (size_t)N * sizeof(double));
            if (ozaki_numa_dsyrk_lower(ctx_par, N, K, INFINITY, A, N, -2.5, C_til, N, 16, NULL) == 0) return 1;
            if (count_bit_diffs_strided(N, N, C_til, N, C_init, N, &fi, &fj) != 0) return 1;

            memcpy(C_til, C_init, (size_t)N * (size_t)N * sizeof(double));
            if (ozaki_numa_dsyrk_lower(ctx_par, N, K, 0.0, A, N, NAN, C_til, N, 16, NULL) == 0) return 1;
            if (count_bit_diffs_strided(N, N, C_til, N, C_init, N, &fi, &fj) != 0) return 1;
        }
        ozaki_blas_ctx_set_tile_cap(ctx_par, 0, 0);
        free(A); free(A_bad); free(C_init); free(C_unt); free(C_til);
    }

    /* 3. Fork-safety test: child safely uses, trims, and destroys inherited ctx without hang/crash */
    {
        ozaki_blas_ctx_t *ctx_f = ctx_d ? ctx_d : ctx_s;
        const int Nf = 128;
        double *Af = alloc_f64_zero((size_t)Nf * (size_t)Nf);
        double *Bf = alloc_f64_zero((size_t)Nf * (size_t)Nf);
        double *Cf = alloc_f64_zero((size_t)Nf * (size_t)Nf);
        if (!Af || !Bf || !Cf) return 1;
        fill_strided_uniform(Nf, Nf, Af, Nf, 0xE500ULL);
        fill_strided_uniform(Nf, Nf, Bf, Nf, 0xF600ULL);
        /* Warm parent ctx before fork */
        if (ozaki_numa_dgemm_ex(ctx_f, OZAKI_NO_TRANS, OZAKI_NO_TRANS, Nf, Nf, Nf,
                                1.0, Af, Nf, Bf, Nf, 0.0, Cf, Nf, 16, NULL, NULL) != 0) return 1;
        fflush(stdout);
        fflush(stderr);
        pid_t pid = fork();
        if (pid == 0) {
            double *C_child = alloc_f64_zero((size_t)Nf * (size_t)Nf);
            if (!C_child) _exit(2);
            int rc = ozaki_numa_dgemm_ex(ctx_f, OZAKI_NO_TRANS, OZAKI_NO_TRANS, Nf, Nf, Nf,
                                         1.0, Af, Nf, Bf, Nf, 0.0, C_child, Nf, 16, NULL, NULL);
            if (rc != 0) _exit(3);
            if (count_bit_diffs_strided(Nf, Nf, C_child, Nf, Cf, Nf, NULL, NULL) != 0) _exit(4);
            ozaki_blas_ctx_trim(ctx_f);
            ozaki_blas_ctx_destroy(ctx_f);
            free(C_child);
            _exit(0);
        } else if (pid > 0) {
            int st = 0;
            if (waitpid(pid, &st, 0) < 0 || !WIFEXITED(st) || WEXITSTATUS(st) != 0) {
                fprintf(stderr, "FAIL: fork-safety child failed (status=0x%x)\n", st);
                return 1;
            }
        }
        /* Verify parent ctx still works cleanly after child exit */
        double *Cp = alloc_f64_zero((size_t)Nf * (size_t)Nf);
        if (!Cp) return 1;
        if (ozaki_numa_dgemm_ex(ctx_f, OZAKI_NO_TRANS, OZAKI_NO_TRANS, Nf, Nf, Nf,
                                1.0, Af, Nf, Bf, Nf, 0.0, Cp, Nf, 16, NULL, NULL) != 0) return 1;
        if (count_bit_diffs_strided(Nf, Nf, Cp, Nf, Cf, Nf, NULL, NULL) != 0) return 1;
        free(Af); free(Bf); free(Cf); free(Cp);
    }

    ozaki_blas_ctx_destroy(ctx1);
    ozaki_blas_ctx_destroy(ctx_s);
    ozaki_blas_ctx_destroy(ctx_d);
    printf("      PASS: %d DSYRK-lower cases (s=8/10/16, NaN-upper untouched, tiled==untiled, 1T==par 0 bit diffs, atomicity) & fork safety PASS!\n",
           total_cases);
    return 0;
}

/* ============================================================================
 * Test 10: Disjoint Active-Worker Subset Window & ozaki_numa_dgemm_subset_ex
 * ============================================================================ */

typedef struct {
    int expected_start;
    int expected_nt;
    const int *cpus;
    _Atomic int seen_tid[64];
    _Atomic int observed_cpu[64];
    _Atomic int bad_meta;
} subset_probe_ctx_t;

static void task_probe_subset_window(ozaki_amx_plan_t *plan, int tid, void *raw) {
    subset_probe_ctx_t *p = (subset_probe_ctx_t *)raw;
    if (ozaki_amx_plan_active_start_tid(plan) != p->expected_start ||
        ozaki_amx_plan_active_nthreads(plan) != p->expected_nt ||
        tid < 0 || tid >= p->expected_nt) {
        atomic_store_explicit(&p->bad_meta, 1, memory_order_relaxed);
        return;
    }
    atomic_fetch_add_explicit(&p->seen_tid[tid], 1, memory_order_relaxed);
#ifdef __linux__
    int cur_cpu = sched_getcpu();
    atomic_store_explicit(&p->observed_cpu[tid], cur_cpu, memory_order_relaxed);
#else
    atomic_store_explicit(&p->observed_cpu[tid], p->cpus[p->expected_start + tid], memory_order_relaxed);
#endif
}

static int test_active_window_subset(const ozaki_numa_topo_t *topo) {
    printf("[10/12] Testing disjoint active-worker subset windows & ozaki_numa_dgemm_subset_ex (0 bit diffs)...\n");

    const int nt0 = topo->n_sock0;
    if (nt0 < 2) {
        printf("      SKIP: single CPU detected\n");
        return 0;
    }

    /* 1. Plan-level active window & exact CPU disjointness (incl. start_tid=16, active_nt=16 on 32c_S0) */
    {
        const int M = 1057, N = 1031, K = 640;
        ozaki_amx_plan_t *plan = ozaki_amx_plan_create_pinned(nt0, topo->cpus_sock0, 1, M, N, K, 16);
        ozaki_amx_plan_t *plan1t = ozaki_amx_plan_create_pinned(1, &topo->cpus_sock0[0], 1, M, N, K, 16);
        if (!plan || !plan1t) {
            fprintf(stderr, "FAIL: plan create failed in test_active_window_subset\n");
            return 1;
        }

        const int half = nt0 / 2;
        const int wins[4][2] = {
            {half, nt0 - half},         /* upper half: [16..31] on 32c_S0 */
            {half / 2, nt0 - half},     /* middle slice: [8..23] on 32c_S0 */
            {nt0 - 1, 1},               /* single last core: [31] */
            {0, half}                   /* lower half: [0..15] */
        };
        for (int wi = 0; wi < 4; ++wi) {
            int st = wins[wi][0];
            int cnt = wins[wi][1];
            if (cnt <= 0 || st + cnt > nt0) continue;

            subset_probe_ctx_t probe;
            probe.expected_start = st;
            probe.expected_nt = cnt;
            probe.cpus = topo->cpus_sock0;
            atomic_init(&probe.bad_meta, 0);
            for (int i = 0; i < 64; ++i) {
                atomic_init(&probe.seen_tid[i], 0);
                atomic_init(&probe.observed_cpu[i], -1);
            }

            ozaki_amx_plan_run_subset(plan, st, cnt, task_probe_subset_window, &probe);
            if (atomic_load(&probe.bad_meta) != 0) {
                fprintf(stderr, "FAIL: subset metadata mismatch for [%d, +%d)\n", st, cnt);
                return 1;
            }
            if (ozaki_amx_plan_active_start_tid(plan) != 0 ||
                ozaki_amx_plan_active_nthreads(plan) != nt0) {
                fprintf(stderr, "FAIL: ozaki_amx_plan_run_subset did not restore full window\n");
                return 1;
            }
            for (int t = 0; t < cnt; ++t) {
                int seen = atomic_load(&probe.seen_tid[t]);
                int got_cpu = atomic_load(&probe.observed_cpu[t]);
                int exp_cpu = topo->cpus_sock0[st + t];
                if (seen != 1 || got_cpu != exp_cpu) {
                    fprintf(stderr, "FAIL: subset [%d, +%d) tid=%d seen=%d cpu=%d exp_cpu=%d\n",
                            st, cnt, t, seen, got_cpu, exp_cpu);
                    return 1;
                }
            }
            for (int t = cnt; t < 64; ++t) {
                if (atomic_load(&probe.seen_tid[t]) != 0) {
                    fprintf(stderr, "FAIL: unexpected tid=%d woke outside [%d, +%d)\n", t, st, cnt);
                    return 1;
                }
            }
        }

        /* Bit-exact ozaki_amx_dgemm_ex under set_active_window(half, nt0 - half) across all_slices & L3_KB */
        double *A = alloc_f64_zero((size_t)M * (size_t)K);
        double *B = alloc_f64_zero((size_t)K * (size_t)N);
        double *C_init = alloc_f64_zero((size_t)M * (size_t)N);
        double *C_ref  = alloc_f64_zero((size_t)M * (size_t)N);
        double *C_sub  = alloc_f64_zero((size_t)M * (size_t)N);
        if (!A || !B || !C_init || !C_ref || !C_sub) return 1;
        fill_strided_uniform(M, K, A, K, 0x5101ULL);
        fill_strided_uniform(K, N, B, N, 0x5102ULL);
        fill_strided_uniform(M, N, C_init, N, 0x5103ULL);

        ozaki_amx_config_t cfg_ref = {256, 256, 256, 1};
        memcpy(C_ref, C_init, (size_t)M * (size_t)N * sizeof(double));
        if (ozaki_amx_dgemm_ex(plan1t, OZAKI_NO_TRANS, OZAKI_NO_TRANS, M, N, K,
                               -1.25, A, K, B, N, 0.75, C_ref, N, 16, &cfg_ref, 0, -1, 11, NULL) != 0) {
            return 1;
        }

        const int flag_modes[2] = {11 | 256 | 512, 11 | 256 | 512 | 1024};
        for (int fm = 0; fm < 2; ++fm) {
            ozaki_amx_plan_set_active_window(plan, half, nt0 - half);
            memcpy(C_sub, C_init, (size_t)M * (size_t)N * sizeof(double));
            int ml3 = (flag_modes[fm] & 1024) ? ((16 & 0xFFFF) | (16 << 16)) : -1;
            if (ozaki_amx_dgemm_ex(plan, OZAKI_NO_TRANS, OZAKI_NO_TRANS, M, N, K,
                                   -1.25, A, K, B, N, 0.75, C_sub, N, 16, &cfg_ref, 0, ml3,
                                   flag_modes[fm], NULL) != 0) {
                fprintf(stderr, "FAIL: plan-level subset dgemm_ex failed (fm=%d)\n", fm);
                return 1;
            }
            int fi = 0, fj = 0;
            size_t diffs = count_bit_diffs_strided(M, N, C_sub, N, C_ref, N, &fi, &fj);
            if (diffs != 0) {
                fprintf(stderr, "FAIL: plan-level subset [%d,+%d) fm=%d diffs=%zu first=(%d,%d)\n",
                        half, nt0 - half, fm, diffs, fi, fj);
                return 1;
            }
        }
        ozaki_amx_plan_set_active_window(plan, 0, 0);
        if (ozaki_amx_plan_active_start_tid(plan) != 0 || ozaki_amx_plan_active_nthreads(plan) != nt0) {
            fprintf(stderr, "FAIL: set_active_window(0,0) failed to reset\n");
            return 1;
        }
        free(A); free(B); free(C_init); free(C_ref); free(C_sub);
        ozaki_amx_plan_destroy(plan1t);
        ozaki_amx_plan_destroy(plan);
    }

    /* 2. ozaki_numa_dgemm_subset_ex: S0-only, S1-only, dual asymmetric lookahead (16+32), all NN/NT/TN/TT, tiled */
    {
        ozaki_blas_ctx_t *ctx1 = ozaki_blas_ctx_create_explicit(1, &topo->cpus_sock0[0], 0, NULL, 0, 0, 0, 16);
        ozaki_blas_ctx_t *ctx_full = ozaki_blas_ctx_create(topo->total_cpus,
                                                           (topo->num_sockets >= 2) ? OZAKI_NUMA_DUAL : OZAKI_NUMA_SINGLE,
                                                           0, 0, 0, 16);
        if (!ctx1 || !ctx_full) return 1;

        const int M = 1057, N = 1031, K = 640;
        const ozaki_trans_t trans[4][2] = {
            {OZAKI_NO_TRANS, OZAKI_NO_TRANS},
            {OZAKI_NO_TRANS, OZAKI_TRANS},
            {OZAKI_TRANS,    OZAKI_NO_TRANS},
            {OZAKI_TRANS,    OZAKI_TRANS}
        };
        double *A = alloc_f64_zero((size_t)M * (size_t)K);
        double *B = alloc_f64_zero((size_t)K * (size_t)N);
        double *C_init = alloc_f64_zero((size_t)M * (size_t)N);
        double *C_ref  = alloc_f64_zero((size_t)M * (size_t)N);
        double *C_got  = alloc_f64_zero((size_t)M * (size_t)N);
        if (!A || !B || !C_init || !C_ref || !C_got) return 1;

        const int half0 = nt0 / 2;
        const int nt1 = topo->n_sock1;
        const int half1 = nt1 / 2;

        for (int ti = 0; ti < 4; ++ti) {
            ozaki_trans_t ta = trans[ti][0], tb = trans[ti][1];
            int lda = (ta == OZAKI_NO_TRANS) ? K : M;
            int ldb = (tb == OZAKI_NO_TRANS) ? N : K;
            int a_rows = (ta == OZAKI_NO_TRANS) ? M : K;
            int b_rows = (tb == OZAKI_NO_TRANS) ? K : N;

            fill_strided_uniform(a_rows, lda, A, lda, 0x6100ULL + (uint64_t)ti * 13ULL);
            fill_strided_uniform(b_rows, ldb, B, ldb, 0x6200ULL + (uint64_t)ti * 17ULL);
            fill_strided_uniform(M, N, C_init, N,     0x6300ULL + (uint64_t)ti * 19ULL);

            memcpy(C_ref, C_init, (size_t)M * (size_t)N * sizeof(double));
            if (ozaki_numa_dgemm_ex(ctx1, ta, tb, M, N, K, -1.5, A, lda, B, ldb, 0.5, C_ref, N,
                                    16, NULL, NULL) != 0) return 1;

            /* Case A: S0 upper half [half0..nt0) only (s1_active_nt = 0) */
            memcpy(C_got, C_init, (size_t)M * (size_t)N * sizeof(double));
            if (ozaki_numa_dgemm_subset_ex(ctx_full, ta, tb, M, N, K, -1.5, A, lda, B, ldb, 0.5, C_got, N,
                                           16, half0, nt0 - half0, 0, 0, NULL, NULL) != 0) return 1;
            int fi = 0, fj = 0;
            if (count_bit_diffs_strided(M, N, C_got, N, C_ref, N, &fi, &fj) != 0) {
                fprintf(stderr, "FAIL: subset_ex S0-upper %s mismatch at (%d,%d)\n", trans_str(ta, tb), fi, fj);
                return 1;
            }

            /* Case B: S0 single last core [nt0-1] */
            if (ti == 0) {
                memcpy(C_got, C_init, (size_t)M * (size_t)N * sizeof(double));
                if (ozaki_numa_dgemm_subset_ex(ctx_full, ta, tb, M, N, K, -1.5, A, lda, B, ldb, 0.5, C_got, N,
                                               16, nt0 - 1, 1, 0, 0, NULL, NULL) != 0) return 1;
                if (count_bit_diffs_strided(M, N, C_got, N, C_ref, N, &fi, &fj) != 0) {
                    fprintf(stderr, "FAIL: subset_ex S0-1core mismatch at (%d,%d)\n", fi, fj);
                    return 1;
                }
            }

            if (topo->num_sockets >= 2 && nt1 >= 2) {
                /* Case C: Asymmetric dual-socket HPL lookahead split S0[half0..nt0) + S1[0..nt1) (e.g. 16+32=48c) */
                memcpy(C_got, C_init, (size_t)M * (size_t)N * sizeof(double));
                if (ozaki_numa_dgemm_subset_ex(ctx_full, ta, tb, M, N, K, -1.5, A, lda, B, ldb, 0.5, C_got, N,
                                               16, half0, nt0 - half0, 0, nt1, NULL, NULL) != 0) return 1;
                if (count_bit_diffs_strided(M, N, C_got, N, C_ref, N, &fi, &fj) != 0) {
                    fprintf(stderr, "FAIL: subset_ex dual-lookahead %s mismatch at (%d,%d)\n", trans_str(ta, tb), fi, fj);
                    return 1;
                }

                /* Case D: S1-only upper half [half1..nt1) (s0_active_nt = 0) + outer-tiled asymmetric dual */
                if (ti == 0) {
                    memcpy(C_got, C_init, (size_t)M * (size_t)N * sizeof(double));
                    if (ozaki_numa_dgemm_subset_ex(ctx_full, ta, tb, M, N, K, -1.5, A, lda, B, ldb, 0.5, C_got, N,
                                                   16, 0, 0, half1, nt1 - half1, NULL, NULL) != 0) return 1;
                    if (count_bit_diffs_strided(M, N, C_got, N, C_ref, N, &fi, &fj) != 0) {
                        fprintf(stderr, "FAIL: subset_ex S1-only mismatch at (%d,%d)\n", fi, fj);
                        return 1;
                    }

                    ozaki_blas_ctx_set_tile_cap(ctx_full, 512, 512);
                    memcpy(C_got, C_init, (size_t)M * (size_t)N * sizeof(double));
                    if (ozaki_numa_dgemm_subset_ex(ctx_full, ta, tb, M, N, K, -1.5, A, lda, B, ldb, 0.5, C_got, N,
                                                   16, half0, nt0 - half0, 0, nt1, NULL, NULL) != 0) return 1;
                    ozaki_blas_ctx_set_tile_cap(ctx_full, 0, 0);
                    if (count_bit_diffs_strided(M, N, C_got, N, C_ref, N, &fi, &fj) != 0) {
                        fprintf(stderr, "FAIL: subset_ex tiled dual-lookahead mismatch at (%d,%d)\n", fi, fj);
                        return 1;
                    }
                }
            }

            /* Case E: Follow-up full ozaki_numa_dgemm_ex confirms windows cleanly reset */
            if (ti == 3) {
                memcpy(C_got, C_init, (size_t)M * (size_t)N * sizeof(double));
                if (ozaki_numa_dgemm_ex(ctx_full, ta, tb, M, N, K, -1.5, A, lda, B, ldb, 0.5, C_got, N,
                                        16, NULL, NULL) != 0) return 1;
                if (count_bit_diffs_strided(M, N, C_got, N, C_ref, N, &fi, &fj) != 0) {
                    fprintf(stderr, "FAIL: post-subset full dgemm_ex mismatch at (%d,%d)\n", fi, fj);
                    return 1;
                }
            }
        }

        free(A); free(B); free(C_init); free(C_ref); free(C_got);
        ozaki_blas_ctx_destroy(ctx1);
        ozaki_blas_ctx_destroy(ctx_full);
    }

    printf("      PASS: Disjoint active-worker subset windows (exact CPU affinity, 0 overlap) & ozaki_numa_dgemm_subset_ex (0 bit diffs)!\n");
    return 0;
}

/* ============================================================================
 * Test 11: Extreme Ill-Conditioned Atomic AVX-512 Fallback & Safe Large-K s=15
 * ============================================================================ */

static int run_illcond_dgemm_check_s(const char *lbl,
                                     ozaki_blas_ctx_t *ctx,
                                     ozaki_trans_t ta, ozaki_trans_t tb,
                                     int M, int N, int K,
                                     double alpha, const double *A, int lda,
                                     const double *B, int ldb,
                                     double beta, const double *C_init, int ldc,
                                     double *C_work, const double *C_mkl,
                                     int s, int tiled, uint64_t expected_fb_delta)
{
    ozaki_blas_ctx_set_tile_cap(ctx, tiled ? 512 : 0, tiled ? 512 : 0);
    memcpy(C_work, C_init, (size_t)M * (size_t)ldc * sizeof(double));

    uint64_t fb0 = ozaki_amx_fallback_count();
    int rc = ozaki_numa_dgemm_ex(ctx, ta, tb, M, N, K,
                                 alpha, A, lda, B, ldb,
                                 beta, C_work, ldc, s, NULL, NULL);
    uint64_t fb1 = ozaki_amx_fallback_count();
    ozaki_blas_ctx_set_tile_cap(ctx, 0, 0);

    if (rc != 0) {
        fprintf(stderr, "FAIL: illcond DGEMM [%s] returned rc=%d\n", lbl, rc);
        return 1;
    }
    if ((fb1 - fb0) != expected_fb_delta) {
        fprintf(stderr, "FAIL: illcond DGEMM [%s] fallback_delta=%llu (expected %llu)\n",
                lbl, (unsigned long long)(fb1 - fb0), (unsigned long long)expected_fb_delta);
        return 1;
    }
    double fdiff = frob_rel_diff_strided(M, N, C_work, ldc, C_mkl, ldc);
    if (isnan(fdiff) || fdiff >= 1e-13) {
        fprintf(stderr, "FAIL: illcond DGEMM [%s] FrobDiff=%.3e >= 1e-13\n", lbl, fdiff);
        return 1;
    }
    return 0;
}

static int run_illcond_dgemm_check(const char *lbl,
                                   ozaki_blas_ctx_t *ctx,
                                   ozaki_trans_t ta, ozaki_trans_t tb,
                                   int M, int N, int K,
                                   double alpha, const double *A, int lda,
                                   const double *B, int ldb,
                                   double beta, const double *C_init, int ldc,
                                   double *C_work, const double *C_mkl,
                                   int tiled, uint64_t expected_fb_delta)
{
    return run_illcond_dgemm_check_s(lbl, ctx, ta, tb, M, N, K,
                                     alpha, A, lda, B, ldb, beta, C_init, ldc,
                                     C_work, C_mkl, 0, tiled, expected_fb_delta);
}

static int test_illcond_fallback_and_large_k_s15(const ozaki_numa_topo_t *topo, int test_nt) {
    printf("[11/12] Testing extreme ill-conditioned AVX-512 fallback (NN/NT/TN/TT, beta!=0, DSYRK, s=0 K>4096)...\n");

    unsetenv("OZAKI_ILLCOND_FALLBACK");
    unsetenv("OZAKI_MAX_ROW_SPREAD");
    if (ozaki_amx_illcond_spread_threshold() != 36) {
        fprintf(stderr, "FAIL: default spread threshold=%d != 36\n", ozaki_amx_illcond_spread_threshold());
        return 1;
    }

    ozaki_blas_ctx_t *ctx_s = ozaki_blas_ctx_create(test_nt, OZAKI_NUMA_SINGLE, 0, 0, 0, 16);
    ozaki_blas_ctx_t *ctx_d = (topo->num_sockets == 2)
                            ? ozaki_blas_ctx_create(topo->total_cpus, OZAKI_NUMA_DUAL, 0, 0, 0, 16)
                            : NULL;
    if (!ctx_s) {
        fprintf(stderr, "FAIL: ozaki_blas_ctx_create(single) in Test 11\n");
        return 1;
    }
    mkl_set_num_threads(test_nt);

    /* 1. Well-conditioned matrix triggers 0 fallbacks */
    {
        const int M = 513, N = 513, K = 513;
        double *A = alloc_f64_zero((size_t)M * (size_t)K);
        double *B = alloc_f64_zero((size_t)K * (size_t)N);
        double *C_init = alloc_f64_zero((size_t)M * (size_t)N);
        double *C_work = alloc_f64_zero((size_t)M * (size_t)N);
        double *C_mkl  = alloc_f64_zero((size_t)M * (size_t)N);
        if (!A || !B || !C_init || !C_work || !C_mkl) return 1;

        fill_strided_uniform(M, K, A, K, 0x11001ULL);
        fill_strided_uniform(K, N, B, N, 0x11002ULL);
        fill_strided_uniform(M, N, C_init, N, 0x11003ULL);

        ozaki_amx_reset_fallback_count();
        memcpy(C_work, C_init, (size_t)M * (size_t)N * sizeof(double));
        if (ozaki_numa_dgemm_ex(ctx_s, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                M, N, K, 1.25, A, K, B, N, 0.75, C_work, N, 16, NULL, NULL) != 0) return 1;
        if (ozaki_amx_fallback_count() != 0) {
            fprintf(stderr, "FAIL: normal uniform matrix triggered %llu fallbacks\n",
                    (unsigned long long)ozaki_amx_fallback_count());
            return 1;
        }
        memcpy(C_mkl, C_init, (size_t)M * (size_t)N * sizeof(double));
        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, M, N, K,
                    1.25, A, K, B, N, 0.75, C_mkl, N);
        if (frob_rel_diff_strided(M, N, C_work, N, C_mkl, N) >= 1e-14) return 1;
        free(A); free(B); free(C_init); free(C_work); free(C_mkl);
    }

    /* 2. Ill-conditioned A-only and B-only (late N-tile) across NN/NT/TN/TT, single/dual, tiled/untiled */
    {
        const int M = 640, N = 640, K = 513;
        const size_t szA = (size_t)M * (size_t)K;
        const size_t szB = (size_t)K * (size_t)N;
        const size_t szC = (size_t)M * (size_t)N;
        /* Use square-aligned max storage so NN/NT/TN/TT all fit cleanly */
        const int maxA_dim = (M > K) ? M : K;
        const int maxB_dim = (K > N) ? K : N;
        double *A = alloc_f64_zero((size_t)maxA_dim * (size_t)maxA_dim);
        double *B = alloc_f64_zero((size_t)maxB_dim * (size_t)maxB_dim);
        double *C_init = alloc_f64_zero(szC);
        double *C_work = alloc_f64_zero(szC);
        double *C_mkl  = alloc_f64_zero(szC);
        if (!A || !B || !C_init || !C_work || !C_mkl) return 1;
        (void)szA; (void)szB;

        const ozaki_trans_t tas[4] = {OZAKI_NO_TRANS, OZAKI_NO_TRANS, OZAKI_TRANS, OZAKI_TRANS};
        const ozaki_trans_t tbs[4] = {OZAKI_NO_TRANS, OZAKI_TRANS,    OZAKI_NO_TRANS, OZAKI_TRANS};
        const char *tnames[4]      = {"NN", "NT", "TN", "TT"};

        ozaki_blas_ctx_t *ctxs[2] = {ctx_s, ctx_d};
        const char *cnames[2]     = {"single", "dual"};
        int cases = 0;

        for (int ci = 0; ci < 2; ++ci) {
            ozaki_blas_ctx_t *ctx = ctxs[ci];
            if (!ctx) continue;

            for (int ti = 0; ti < 4; ++ti) {
                ozaki_trans_t ta = tas[ti], tb = tbs[ti];
                int a_rows = (ta == OZAKI_NO_TRANS) ? M : K;
                int a_cols = (ta == OZAKI_NO_TRANS) ? K : M;
                int lda = a_cols;
                int b_rows = (tb == OZAKI_NO_TRANS) ? K : N;
                int b_cols = (tb == OZAKI_NO_TRANS) ? N : K;
                int ldb = b_cols;
                enum CBLAS_TRANSPOSE cta = (ta == OZAKI_NO_TRANS) ? CblasNoTrans : CblasTrans;
                enum CBLAS_TRANSPOSE ctb = (tb == OZAKI_NO_TRANS) ? CblasNoTrans : CblasTrans;

                for (int mode = 0; mode < 2; ++mode) {
                    /* mode 0: A-only spike 1e20 with B exact 0 on that K-column (no FP64 cancellation noise) */
                    /* mode 1: B-only spike 1e20 in late column N-7 with A exact 0 on that K-column */
                    fill_strided_uniform(a_rows, a_cols, A, lda, 0x22001ULL + (uint64_t)(ti * 10 + mode));
                    fill_strided_uniform(b_rows, b_cols, B, ldb, 0x22101ULL + (uint64_t)(ti * 10 + mode));
                    fill_strided_uniform(M, N, C_init, N, 0x22201ULL);

                    if (mode == 0) {
                        /* Inject huge 1e20 in op(A) rows 5 & M-13 at k=0, and zero B's row 0 in op(B) */
                        if (ta == OZAKI_NO_TRANS) {
                            A[(size_t)5 * lda + 0] = 1e20;
                            A[(size_t)(M - 13) * lda + 0] = -1e20;
                        } else {
                            A[(size_t)0 * lda + 5] = 1e20;
                            A[(size_t)0 * lda + (M - 13)] = -1e20;
                        }
                        if (tb == OZAKI_NO_TRANS) {
                            for (int j = 0; j < N; ++j) B[j] = 0.0;
                        } else {
                            for (int j = 0; j < N; ++j) B[(size_t)j * ldb + 0] = 0.0;
                        }
                    } else {
                        /* Inject huge 1e20 in op(B) col N-7 at k=K-1, and zero A's col K-1 in op(A) */
                        if (tb == OZAKI_NO_TRANS) {
                            B[(size_t)(K - 1) * ldb + (N - 7)] = 1e20;
                        } else {
                            B[(size_t)(N - 7) * ldb + (K - 1)] = 1e20;
                        }
                        if (ta == OZAKI_NO_TRANS) {
                            for (int i = 0; i < M; ++i) A[(size_t)i * lda + (K - 1)] = 0.0;
                        } else {
                            for (int i = 0; i < M; ++i) A[(size_t)(K - 1) * lda + i] = 0.0;
                        }
                    }

                    memcpy(C_mkl, C_init, szC * sizeof(double));
                    cblas_dgemm(CblasRowMajor, cta, ctb, M, N, K,
                                -2.0, A, lda, B, ldb, 0.75, C_mkl, N);

                    for (int tiled = 0; tiled < 2; ++tiled) {
                        char lbl[96];
                        snprintf(lbl, sizeof(lbl), "%s_%s_mode%d_%s",
                                 cnames[ci], tnames[ti], mode, tiled ? "tiled" : "untiled");
                        if (run_illcond_dgemm_check(lbl, ctx, ta, tb, M, N, K,
                                                    -2.0, A, lda, B, ldb, 0.75,
                                                    C_init, N, C_work, C_mkl, tiled, 1ULL) != 0) {
                            return 1;
                        }
                        cases++;
                    }
                }
            }

            /* single_plan_ex + prepack_b / dgemm_prepacked_b checks on NN A-only mode */
            fill_strided_uniform(M, K, A, K, 0x22301ULL);
            fill_strided_uniform(K, N, B, N, 0x22302ULL);
            fill_strided_uniform(M, N, C_init, N, 0x22303ULL);
            A[(size_t)(M - 9) * K + 3] = 1e20;
            for (int j = 0; j < N; ++j) B[(size_t)3 * N + j] = 0.0;
            memcpy(C_mkl, C_init, szC * sizeof(double));
            cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, M, N, K,
                        1.5, A, K, B, N, 0.75, C_mkl, N);

            if (ci == 0) {
                uint64_t fb0 = ozaki_amx_fallback_count();
                memcpy(C_work, C_init, szC * sizeof(double));
                int sp_rc2 = ozaki_numa_dgemm_single_plan_ex(ctx, 0, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                                             M, N, K, 1.5, A, K, B, N, 0.75, C_work, N,
                                                             0, NULL, NULL);
                if (sp_rc2 != 0 || ozaki_amx_fallback_count() != fb0 + 1ULL ||
                    frob_rel_diff_strided(M, N, C_work, N, C_mkl, N) >= 1e-13) {
                    fprintf(stderr, "FAIL: single_plan_ex illcond rc=%d fb_delta=%llu diff=%.3e\n",
                            sp_rc2, (unsigned long long)(ozaki_amx_fallback_count() - fb0),
                            frob_rel_diff_strided(M, N, C_work, N, C_mkl, N));
                    return 1;
                }
                cases++;
            }

            /* prepack well-cond B, then prepacked_b with ill-cond A returns OZAKI_AMX_ERR_ILLCOND (-2)
             * WITHOUT mutating C (both untiled and forced M-chunk streaming!) */
            for (int pt = 0; pt < 2; ++pt) {
                int fi_p = 0, fj_p = 0;
                ozaki_blas_ctx_set_tile_cap(ctx, pt ? 256 : 0, 0);
                if (ozaki_numa_prepack_b(ctx, OZAKI_NO_TRANS, K, N, B, N, 16, NULL) != 0) {
                    fprintf(stderr, "FAIL: prepack_b well-cond B failed (%s pt=%d)\n", cnames[ci], pt);
                    ozaki_blas_ctx_set_tile_cap(ctx, 0, 0);
                    return 1;
                }
                uint64_t fb0 = ozaki_amx_fallback_count();
                memcpy(C_work, C_init, szC * sizeof(double));
                int prc = ozaki_numa_dgemm_prepacked_b(ctx, OZAKI_NO_TRANS, M, N, K,
                                                       1.5, A, K, 0.75, C_work, N,
                                                       16, NULL, NULL);
                ozaki_blas_ctx_set_tile_cap(ctx, 0, 0);
                if (prc != OZAKI_AMX_ERR_ILLCOND ||
                    ozaki_amx_fallback_count() != fb0 ||
                    count_bit_diffs_strided(M, N, C_work, N, C_init, N, &fi_p, &fj_p) != 0) {
                    fprintf(stderr, "FAIL: prepacked_b illcond A (%s tiled=%d) rc=%d fb_delta=%llu diff=(%d,%d)\n",
                            cnames[ci], pt, prc,
                            (unsigned long long)(ozaki_amx_fallback_count() - fb0), fi_p, fj_p);
                    return 1;
                }
                cases++;
            }

            /* Ill-cond B passed to prepack_b returns OZAKI_AMX_ERR_ILLCOND (-2) */
            fill_strided_uniform(K, N, B, N, 0x22302ULL);
            B[(size_t)(K - 5) * N + (N - 3)] = 1e20;
            if (ozaki_numa_prepack_b(ctx, OZAKI_NO_TRANS, K, N, B, N, 16, NULL) != OZAKI_AMX_ERR_ILLCOND) {
                fprintf(stderr, "FAIL: illcond prepack_b (%s) did not return OZAKI_AMX_ERR_ILLCOND\n", cnames[ci]);
                return 1;
            }
            cases++;
        }

        /* 3. Direct ozaki_amx_dgemm_ex transparently falls back cleanly on finite illcond;
         *    ozaki_amx_check_finite_and_spread_f64 & ozaki_amx_scale_b_ex return OZAKI_AMX_ERR_ILLCOND (-2);
         *    OZAKI_ILLCOND_FALLBACK=0 fails Ozaki accuracy */
        {
            fill_strided_uniform(M, K, A, K, 0x22401ULL);
            fill_strided_uniform(K, N, B, N, 0x22402ULL);
            fill_strided_uniform(M, N, C_init, N, 0x22403ULL);
            for (int r = 0; r < M; ++r) A[(size_t)r * K + 0] = 1e20;
            for (int j = 0; j < N; ++j) B[j] = 0.0;

            memcpy(C_mkl, C_init, szC * sizeof(double));
            cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, M, N, K,
                        1.5, A, K, B, N, 0.75, C_mkl, N);

            ozaki_amx_plan_t *p1 = ozaki_amx_plan_create_pinned(test_nt, topo->cpus_sock0, 1, M, N, K, 16);
            if (!p1) return 1;

            int obs_spread = 0;
            int sp_rc = ozaki_amx_check_finite_and_spread_f64(p1, M, K, K, 0, A, 36, &obs_spread);
            int32_t *nu_tmp = (int32_t *)malloc((size_t)(N + 32) * sizeof(int32_t));
            uint8_t *cf_tmp = (uint8_t *)malloc((size_t)(N + 32));
            double b_saved = B[(size_t)(K - 5) * N + (N - 3)];
            B[(size_t)(K - 5) * N + (N - 3)] = 1e20;
            int sb_rc = ozaki_amx_scale_b_ex(p1, OZAKI_NO_TRANS, K, N, B, N, 16, nu_tmp, cf_tmp);
            free(nu_tmp); free(cf_tmp);
            B[(size_t)(K - 5) * N + (N - 3)] = b_saved; /* exact restore before C_work vs C_mkl check */
            if (sp_rc != OZAKI_AMX_ERR_ILLCOND || obs_spread < 36 || sb_rc != OZAKI_AMX_ERR_ILLCOND) {
                fprintf(stderr, "FAIL: core -2 contract sp_rc=%d spread=%d sb_rc=%d\n", sp_rc, obs_spread, sb_rc);
                return 1;
            }

            /* Reuse one plan: a rejected adaptive scan must not bypass
             * the spread guard on the subsequent fixed-s call. */
            uint64_t fb0, fb1;
            for (int s = 0; s <= 16; s += 16) {
                fb0 = ozaki_amx_fallback_count();
                memcpy(C_work, C_init, szC * sizeof(double));
                int core_rc = ozaki_amx_dgemm_ex(p1, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                                 M, N, K, 1.5, A, K, B, N, 0.75, C_work, N,
                                                 s, NULL, 2, 0, 0, NULL);
                fb1 = ozaki_amx_fallback_count();
                double diff = frob_rel_diff_strided(M, N, C_work, N, C_mkl, N);
                if (core_rc != 0 || fb1 - fb0 != 1 || !(diff < 1e-13)) {
                    fprintf(stderr, "FAIL: direct fallback s=%d rc=%d fb=%llu diff=%.3e\n",
                            s, core_rc, (unsigned long long)(fb1 - fb0), diff);
                    ozaki_amx_plan_destroy(p1);
                    return 1;
                }
            }
            ozaki_amx_plan_destroy(p1);

            /* Compare vs OZAKI_ILLCOND_FALLBACK=0 (Ozaki drops rows to 0 -> FrobDiff ~ 1.0) */
            memcpy(C_mkl, C_init, szC * sizeof(double));
            cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, M, N, K,
                        1.5, A, K, B, N, 0.0, C_mkl, N);
            setenv("OZAKI_ILLCOND_FALLBACK", "0", 1);
            fb0 = ozaki_amx_fallback_count();
            memcpy(C_work, C_init, szC * sizeof(double));
            int rc_nofb = ozaki_numa_dgemm_ex(ctx_s, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                              M, N, K, 1.5, A, K, B, N, 0.0, C_work, N,
                                              16, NULL, NULL);
            fb1 = ozaki_amx_fallback_count();
            unsetenv("OZAKI_ILLCOND_FALLBACK");
            int fi = 0, fj = 0;
            double bad_diff = frob_rel_diff_strided(M, N, C_work, N, C_mkl, N);
            if (rc_nofb != 0 || fb1 != fb0 || bad_diff < 0.1) {
                fprintf(stderr, "FAIL: OZAKI_ILLCOND_FALLBACK=0 expected Ozaki loss, got rc=%d fb_delta=%llu diff=%.3e\n",
                        rc_nofb, (unsigned long long)(fb1 - fb0), bad_diff);
                return 1;
            }

            /* OZAKI_MAX_ROW_SPREAD=120 raises threshold above ~86-bit spread -> 0 fallbacks */
            setenv("OZAKI_MAX_ROW_SPREAD", "120", 1);
            if (ozaki_amx_illcond_spread_threshold() != 120) {
                fprintf(stderr, "FAIL: OZAKI_MAX_ROW_SPREAD=120 got %d\n", ozaki_amx_illcond_spread_threshold());
                unsetenv("OZAKI_MAX_ROW_SPREAD");
                return 1;
            }
            fb0 = ozaki_amx_fallback_count();
            int rc_120 = ozaki_numa_dgemm_ex(ctx_s, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                             M, N, K, 1.5, A, K, B, N, 0.0, C_work, N,
                                             16, NULL, NULL);
            fb1 = ozaki_amx_fallback_count();
            unsetenv("OZAKI_MAX_ROW_SPREAD");
            if (rc_120 != 0 || fb1 != fb0 || ozaki_amx_illcond_spread_threshold() != 36) {
                fprintf(stderr, "FAIL: OZAKI_MAX_ROW_SPREAD=120 rc=%d fb_delta=%llu thresh=%d\n",
                        rc_120, (unsigned long long)(fb1 - fb0), ozaki_amx_illcond_spread_threshold());
                return 1;
            }

            /* NaN + wide spread MUST still return -1 (not fallback!) with untouched C */
            A[(size_t)(M - 5) * K + (K - 3)] = NAN;
            for (int tiled = 0; tiled < 2; ++tiled) {
                ozaki_blas_ctx_set_tile_cap(ctx_s, tiled ? 512 : 0, tiled ? 512 : 0);
                fb0 = ozaki_amx_fallback_count();
                memcpy(C_work, C_init, szC * sizeof(double));
                int rc_nan = ozaki_numa_dgemm_ex(ctx_s, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                                 M, N, K, 1.5, A, K, B, N, 0.75, C_work, N,
                                                 0, NULL, NULL);
                ozaki_blas_ctx_set_tile_cap(ctx_s, 0, 0);
                if (rc_nan != -1 || ozaki_amx_fallback_count() != fb0 ||
                    count_bit_diffs_strided(M, N, C_work, N, C_init, N, &fi, &fj) != 0) {
                    fprintf(stderr, "FAIL: NaN+illcond override (tiled=%d) rc=%d fb_delta=%llu diff=(%d,%d)\n",
                            tiled, rc_nan, (unsigned long long)(ozaki_amx_fallback_count() - fb0), fi, fj);
                    return 1;
                }
            }
            cases += 5;
        }

        free(A); free(B); free(C_init); free(C_work); free(C_mkl);

        /* 4. Ill-conditioned DSYRK lower ColMajor (untiled & tiled, single & dual, upper NaN preserved) */
        {
            const int Nd = 641, Kd = 320;
            const int spike_col = 7; /* ColMajor column = row index in C; spike in A[k=0, col=7] */
            double *Ad = alloc_f64_zero((size_t)Kd * (size_t)Nd);
            double *C_dinit = alloc_f64_zero((size_t)Nd * (size_t)Nd);
            double *C_dwork = alloc_f64_zero((size_t)Nd * (size_t)Nd);
            double *C_dmkl  = alloc_f64_zero((size_t)Nd * (size_t)Nd);
            if (!Ad || !C_dinit || !C_dwork || !C_dmkl) return 1;

            fill_strided_uniform(Kd, Nd, Ad, Nd, 0x22501ULL);
            fill_colmajor_lower_with_upper_nan(Nd, Nd, C_dinit, 0x22502ULL);
            /* Make row k=0 zero across all columns except spike_col=7 = 1e14 */
            for (int c = 0; c < Nd; ++c) Ad[c] = 0.0;
            Ad[spike_col] = 1e14;

            memcpy(C_dmkl, C_dinit, (size_t)Nd * (size_t)Nd * sizeof(double));
            cblas_dsyrk(CblasColMajor, CblasLower, CblasNoTrans,
                        Nd, Kd, -1.5, Ad, Nd, 0.75, C_dmkl, Nd);

            for (int ci = 0; ci < 2; ++ci) {
                ozaki_blas_ctx_t *ctx = ctxs[ci];
                if (!ctx) continue;
                for (int tiled = 0; tiled < 2; ++tiled) {
                    ozaki_blas_ctx_set_tile_cap(ctx, tiled ? 256 : 0, tiled ? 256 : 0);
                    uint64_t fb0 = ozaki_amx_fallback_count();
                    memcpy(C_dwork, C_dinit, (size_t)Nd * (size_t)Nd * sizeof(double));
                    int rc_sy = ozaki_numa_dsyrk_lower(ctx, Nd, Kd, -1.5, Ad, Nd, 0.75, C_dwork, Nd, 16, NULL);
                    uint64_t fb1 = ozaki_amx_fallback_count();
                    ozaki_blas_ctx_set_tile_cap(ctx, 0, 0);

                    if (rc_sy != 0 || (fb1 - fb0) != 1ULL) {
                        fprintf(stderr, "FAIL: illcond DSYRK (%s tiled=%d) rc=%d fb_delta=%llu\n",
                                cnames[ci], tiled, rc_sy, (unsigned long long)(fb1 - fb0));
                        return 1;
                    }
                    if (verify_upper_nan_untouched("illcond_dsyrk", Nd, Nd, C_dwork) != 0) return 1;
                    double fdiff = frob_rel_diff_colmajor_lower(Nd, Nd, C_dwork, C_dmkl);
                    if (isnan(fdiff) || fdiff >= 1e-13) {
                        fprintf(stderr, "FAIL: illcond DSYRK (%s tiled=%d) FrobDiff=%.3e\n",
                                cnames[ci], tiled, fdiff);
                        return 1;
                    }
                    /* Verify off-diagonal elements on spike_col=7 (not masked by 1e28 diagonal!) */
                    double off_err_sq = 0.0, off_ref_sq = 0.0;
                    for (int row = spike_col + 1; row < Nd; ++row) {
                        double g = C_dwork[(size_t)spike_col * (size_t)Nd + (size_t)row];
                        double r = C_dmkl[(size_t)spike_col * (size_t)Nd + (size_t)row];
                        double d = g - r;
                        off_err_sq += d * d;
                        off_ref_sq += r * r;
                    }
                    double off_rel = sqrt(off_err_sq / (off_ref_sq + 1e-300));
                    if (isnan(off_rel) || off_rel >= 1e-13) {
                        fprintf(stderr, "FAIL: illcond DSYRK (%s tiled=%d) off-diag col=%d rel=%.3e\n",
                                cnames[ci], tiled, spike_col, off_rel);
                        return 1;
                    }
                    cases++;
                }
            }
            free(Ad); free(C_dinit); free(C_dwork); free(C_dmkl);
        }

        /* 5. Safe Large-K adaptive s=0 (K=5120 > 4096): uniform low-dyn-range AND hidden spike */
        {
            const int Ml = 256, Nl = 256, Kl = 5120;
            double *Al = alloc_f64_zero((size_t)Ml * (size_t)Kl);
            double *Bl = alloc_f64_zero((size_t)Kl * (size_t)Nl);
            double *C_linit = alloc_f64_zero((size_t)Ml * (size_t)Nl);
            double *C_lwork = alloc_f64_zero((size_t)Ml * (size_t)Nl);
            double *C_lmkl  = alloc_f64_zero((size_t)Ml * (size_t)Nl);
            if (!Al || !Bl || !C_linit || !C_lwork || !C_lmkl) return 1;

            for (int sp = 0; sp < 2; ++sp) {
                fill_strided_uniform(Ml, Kl, Al, Kl, 0x22601ULL);
                fill_strided_uniform(Kl, Nl, Bl, Nl, 0x22602ULL);
                fill_strided_uniform(Ml, Nl, C_linit, Nl, 0x22603ULL);
                if (sp == 1) {
                    /* Spike 1e4 at non-multiple-of-64 row & col (crest >> 5, spread ~25 < 36, upgrades s=15->16) */
                    Al[(size_t)129 * (size_t)Kl + 7] = 1e4;
                }
                memcpy(C_lmkl, C_linit, (size_t)Ml * (size_t)Nl * sizeof(double));
                cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                            Ml, Nl, Kl, 1.0, Al, Kl, Bl, Nl, 0.5, C_lmkl, Nl);

                uint64_t fb0 = ozaki_amx_fallback_count();
                memcpy(C_lwork, C_linit, (size_t)Ml * (size_t)Nl * sizeof(double));
                int rc_lk = ozaki_numa_dgemm_ex(ctx_s, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                                Ml, Nl, Kl, 1.0, Al, Kl, Bl, Nl, 0.5, C_lwork, Nl,
                                                0, NULL, NULL);
                if (rc_lk != 0) {
                    fprintf(stderr, "FAIL: large-K s=0 (spike=%d) rc=%d\n", sp, rc_lk);
                    return 1;
                }
                if (ozaki_amx_fallback_count() != fb0) {
                    fprintf(stderr, "FAIL: large-K s=0 (spike=%d) triggered unexpected fallback\n", sp);
                    return 1;
                }
                double fdiff = frob_rel_diff_strided(Ml, Nl, C_lwork, Nl, C_lmkl, Nl);
                if (isnan(fdiff) || fdiff >= 1e-14) {
                    fprintf(stderr, "FAIL: large-K s=0 (spike=%d) FrobDiff=%.3e >= 1e-14\n", sp, fdiff);
                    return 1;
                }
                cases++;
            }
            free(Al); free(Bl); free(C_linit); free(C_lwork); free(C_lmkl);
        }

        ozaki_blas_ctx_destroy(ctx_s);
        ozaki_blas_ctx_destroy(ctx_d);
        printf("      PASS: %d ill-conditioned AVX-512 fallback, NaN priority, DSYRK, & large-K s=0 cases passed (< 1e-13 vs MKL)!\n",
               cases);
    }

    unsetenv("OZAKI_ILLCOND_FALLBACK");
    unsetenv("OZAKI_MAX_ROW_SPREAD");
    return 0;
}

/* ============================================================================
 * Test 12: Phase 3.9 Overhaul (c_stride=64 + IFMA ASM CRT, Norm Cache, EncA||EncB)
 * ============================================================================ */

static void p39_restore_env(const char *name, const char *saved) {
    if (saved) setenv(name, saved, 1);
    else unsetenv(name);
}

static double p39_mkl_tol_for_s(int s) {
    if (s >= 16) return 1e-14;
    if (s >= 14) return 1e-13;
    return 1e-10; /* s=11..13 */
}

static void p39_init_c_canary(int M, int N, int ldc, double *C, const double *C_init, double canary) {
    for (int i = 0; i < M; ++i) {
        double *row = C + (size_t)i * (size_t)ldc;
        memcpy(row, C_init + (size_t)i * (size_t)ldc, (size_t)N * sizeof(double));
        for (int j = N; j < ldc; ++j) row[j] = canary;
    }
}

static int p39_assert_bit_exact(const char *lbl, int M, int N,
                                const double *got, int ldg,
                                const double *ref, int ldr) {
    int fi = 0, fj = 0;
    size_t diffs = count_bit_diffs_strided(M, N, got, ldg, ref, ldr, &fi, &fj);
    if (diffs != 0) {
        fprintf(stderr, "FAIL: [%s] %zu bit diffs at (%d,%d) got=%a ref=%a\n",
                lbl, diffs, fi, fj,
                got[(size_t)fi * (size_t)ldg + (size_t)fj],
                ref[(size_t)fi * (size_t)ldr + (size_t)fj]);
        return 1;
    }
    return 0;
}

static int test_p39_c64_and_ifma_crt(const ozaki_numa_topo_t *topo, int test_nt, int *out_cases) {
    int cases = 0;
    ozaki_amx_plan_t *p1 = ozaki_amx_plan_create_pinned(1, topo->cpus_sock0, 1, 1280, 1280, 832, 16);
    ozaki_amx_plan_t *pn = ozaki_amx_plan_create_pinned(test_nt, topo->cpus_sock0, 1, 1280, 1280, 832, 16);
    if (!p1 || !pn) {
        fprintf(stderr, "FAIL: p39 plan create failed\n");
        return 1;
    }

    mkl_set_dynamic(0);
    mkl_set_num_threads(test_nt);

    const double canary = 123456.789;
    const int ss[4] = {11, 14, 15, 16};

    /* 12A-1: Small full & partial edge tiles exercising ifma_crt_tile1024_asm (s=11..16, alpha/beta, NT vs cached) */
    {
        const struct { int M, N, K, ldc; } edge_shapes[] = {
            {1,   1,   64,  8},
            {1,   7,   65,  8},
            {7,   1,   65,  8},
            {17,  23,  73,  24},
            {33,  35,  131, 40},
            {128, 128, 128, 128}
        };
        const double alphas[3] = {1.0, -2.5, 0.0};
        const double betas[3]  = {0.0, 0.75, 1.0};
        const ozaki_amx_config_t cfg_macro = {128, 128, 128, 1};

        for (size_t sh = 0; sh < sizeof(edge_shapes) / sizeof(edge_shapes[0]); ++sh) {
            int M = edge_shapes[sh].M, N = edge_shapes[sh].N, K = edge_shapes[sh].K, ldc = edge_shapes[sh].ldc;
            double *A = alloc_f64_zero((size_t)M * (size_t)K);
            double *B = alloc_f64_zero((size_t)K * (size_t)N);
            double *C_init = alloc_f64_zero((size_t)M * (size_t)ldc);
            double *C_refb = alloc_f64_zero((size_t)M * (size_t)N);
            double *C_1t   = alloc_f64_zero((size_t)M * (size_t)ldc);
            double *C_nt   = alloc_f64_zero((size_t)M * (size_t)ldc);
            double *C_cch  = alloc_f64_zero((size_t)M * (size_t)ldc);
            double *C_mkl  = alloc_f64_zero((size_t)M * (size_t)ldc);
            if (!A || !B || !C_init || !C_refb || !C_1t || !C_nt || !C_cch || !C_mkl) return 1;

            fill_strided_uniform(M, K, A, K, 0x39001ULL + sh);
            fill_strided_uniform(K, N, B, N, 0x39101ULL + sh);
            fill_strided_uniform(M, N, C_init, ldc, 0x39201ULL + sh);

            for (int si = 0; si < 4; ++si) {
                int s = ss[si];
                /* Ref-B exactness on alpha=1, beta=0 */
                if (ozaki_ref_dgemm(M, N, K, A, B, C_refb, s) != 0) return 1;
                p39_init_c_canary(M, N, ldc, C_nt, C_init, canary);
                if (ozaki_amx_dgemm_ex(pn, OZAKI_NO_TRANS, OZAKI_NO_TRANS, M, N, K,
                                       1.0, A, K, B, N, 0.0, C_nt, ldc, s, &cfg_macro, 0, -1, 11 | 512, NULL) != 0) return 1;
                if (check_canaries(M, N, C_nt, ldc, canary) != 0) return 1;
                char lbl[128];
                snprintf(lbl, sizeof(lbl), "edge_refb_%dx%dx%d_s%d", M, N, K, s);
                if (p39_assert_bit_exact(lbl, M, N, C_nt, ldc, C_refb, N) != 0) return 1;

                /* Cached vs NT + alpha/beta + 1T==par */
                for (int ai = 0; ai < 3; ++ai) {
                    if (ai == 2 && si != 3) continue; /* test alpha=0 once at s=16 */
                    for (int bi = 0; bi < 2; ++bi) {
                        double alpha = alphas[ai], beta = betas[bi];
                        p39_init_c_canary(M, N, ldc, C_1t, C_init, canary);
                        p39_init_c_canary(M, N, ldc, C_nt, C_init, canary);
                        p39_init_c_canary(M, N, ldc, C_cch, C_init, canary);
                        p39_init_c_canary(M, N, ldc, C_mkl, C_init, canary);

                        if (ozaki_amx_dgemm_ex(p1, OZAKI_NO_TRANS, OZAKI_NO_TRANS, M, N, K,
                                               alpha, A, K, B, N, beta, C_1t, ldc, s, &cfg_macro, 0, -1, 11 | 512, NULL) != 0) return 1;
                        if (ozaki_amx_dgemm_ex(pn, OZAKI_NO_TRANS, OZAKI_NO_TRANS, M, N, K,
                                               alpha, A, K, B, N, beta, C_nt, ldc, s, &cfg_macro, 0, -1, 11 | 512, NULL) != 0) return 1;
                        if (ozaki_amx_dgemm_ex(pn, OZAKI_NO_TRANS, OZAKI_NO_TRANS, M, N, K,
                                               alpha, A, K, B, N, beta, C_cch, ldc, s, &cfg_macro, 0, -1, 10 | 512, NULL) != 0) return 1;
                        if (check_canaries(M, N, C_nt, ldc, canary) != 0) return 1;
                        if (check_canaries(M, N, C_cch, ldc, canary) != 0) return 1;

                        snprintf(lbl, sizeof(lbl), "edge_1T_par_%dx%d_s%d_a%.1f_b%.2f", M, N, s, alpha, beta);
                        if (p39_assert_bit_exact(lbl, M, N, C_nt, ldc, C_1t, ldc) != 0) return 1;
                        snprintf(lbl, sizeof(lbl), "edge_nt_cch_%dx%d_s%d_a%.1f_b%.2f", M, N, s, alpha, beta);
                        if (p39_assert_bit_exact(lbl, M, N, C_cch, ldc, C_1t, ldc) != 0) return 1;

                        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, M, N, K,
                                    alpha, A, K, B, N, beta, C_mkl, ldc);
                        double fd = frob_rel_diff_strided(M, N, C_nt, ldc, C_mkl, ldc);
                        if (isnan(fd) || fd >= p39_mkl_tol_for_s(s)) {
                            fprintf(stderr, "FAIL: [%s] FrobDiff=%.3e\n", lbl, fd);
                            return 1;
                        }
                        cases++;
                    }
                }
            }
            free(A); free(B); free(C_init); free(C_refb); free(C_1t); free(C_nt); free(C_cch); free(C_mkl);
        }
    }

    /* 12A-2: L3-kblocked c_stride_bytes==64 + ifma_crt_tile1024_asm (full + r_lim/c_lim in {1,7,17,23,32}) */
    {
        const struct { int M, N, K, ldc; } l3_shapes[] = {
            {1024, 1024, 769, 1024}, /* exact 32x32 aligned NT path */
            {1025, 1031, 769, 1039}, /* r_lim=1, c_lim=7 + canary */
            {1041, 1047, 769, 1056}  /* r_lim=17, c_lim=23 + canary */
        };
        const ozaki_amx_config_t cfg_l3 = {256, 256, 512, 1};
        const int flags_c64 = 11 | 512 | 1024 | 16384;
        const int flags_c64_nont = 10 | 512 | 1024 | 16384;
        const int flags_c128 = 11 | 1024 | 16384;

        for (size_t sh = 0; sh < sizeof(l3_shapes) / sizeof(l3_shapes[0]); ++sh) {
            int M = l3_shapes[sh].M, N = l3_shapes[sh].N, K = l3_shapes[sh].K, ldc = l3_shapes[sh].ldc;
            double *A = alloc_f64_zero((size_t)M * (size_t)K);
            double *B = alloc_f64_zero((size_t)K * (size_t)N);
            double *C_init = alloc_f64_zero((size_t)M * (size_t)ldc);
            double *C_1t   = alloc_f64_zero((size_t)M * (size_t)ldc);
            double *C_c64  = alloc_f64_zero((size_t)M * (size_t)ldc);
            double *C_cch  = alloc_f64_zero((size_t)M * (size_t)ldc);
            double *C_c128 = alloc_f64_zero((size_t)M * (size_t)ldc);
            double *C_pipe = alloc_f64_zero((size_t)M * (size_t)ldc);
            double *C_pre  = alloc_f64_zero((size_t)M * (size_t)ldc);
            double *C_mkl  = alloc_f64_zero((size_t)M * (size_t)ldc);
            if (!A || !B || !C_init || !C_1t || !C_c64 || !C_cch || !C_c128 || !C_pipe || !C_pre || !C_mkl) return 1;

            fill_strided_uniform(M, K, A, K, 0x39401ULL + sh);
            fill_strided_uniform(K, N, B, N, 0x39501ULL + sh);
            fill_strided_uniform(M, N, C_init, ldc, 0x39601ULL + sh);

            for (int si = 0; si < 4; ++si) {
                int s = ss[si];
                char lbl[128];

                /* alpha=1.0, beta=0.0: c_stride=64 + ASM CRT == c_stride=128 == crt_pipe=1 (C CRT) == 1T */
                p39_init_c_canary(M, N, ldc, C_1t, C_init, canary);
                p39_init_c_canary(M, N, ldc, C_c64, C_init, canary);
                p39_init_c_canary(M, N, ldc, C_cch, C_init, canary);
                p39_init_c_canary(M, N, ldc, C_c128, C_init, canary);
                p39_init_c_canary(M, N, ldc, C_pipe, C_init, canary);
                p39_init_c_canary(M, N, ldc, C_mkl, C_init, canary);

                if (ozaki_amx_dgemm_ex(p1, OZAKI_NO_TRANS, OZAKI_NO_TRANS, M, N, K,
                                       1.0, A, K, B, N, 0.0, C_1t, ldc, s, &cfg_l3, 0, -1, flags_c64, NULL) != 0) return 1;
                if (ozaki_amx_dgemm_ex(pn, OZAKI_NO_TRANS, OZAKI_NO_TRANS, M, N, K,
                                       1.0, A, K, B, N, 0.0, C_c64, ldc, s, &cfg_l3, 0, -1, flags_c64, NULL) != 0) return 1;
                if (ozaki_amx_dgemm_ex(pn, OZAKI_NO_TRANS, OZAKI_NO_TRANS, M, N, K,
                                       1.0, A, K, B, N, 0.0, C_cch, ldc, s, &cfg_l3, 0, -1, flags_c64_nont, NULL) != 0) return 1;
                if (ozaki_amx_dgemm_ex(pn, OZAKI_NO_TRANS, OZAKI_NO_TRANS, M, N, K,
                                       1.0, A, K, B, N, 0.0, C_c128, ldc, s, &cfg_l3, 0, -1, flags_c128, NULL) != 0) return 1;
                if (ozaki_amx_dgemm_ex(pn, OZAKI_NO_TRANS, OZAKI_NO_TRANS, M, N, K,
                                       1.0, A, K, B, N, 0.0, C_pipe, ldc, s, &cfg_l3, 1, -1, flags_c64, NULL) != 0) return 1;
                if (check_canaries(M, N, C_c64, ldc, canary) != 0) return 1;
                if (check_canaries(M, N, C_cch, ldc, canary) != 0) return 1;

                snprintf(lbl, sizeof(lbl), "l3_c64_1T_%dx%d_s%d", M, N, s);
                if (p39_assert_bit_exact(lbl, M, N, C_c64, ldc, C_1t, ldc) != 0) return 1;
                snprintf(lbl, sizeof(lbl), "l3_c64_nont_%dx%d_s%d", M, N, s);
                if (p39_assert_bit_exact(lbl, M, N, C_cch, ldc, C_1t, ldc) != 0) return 1;
                snprintf(lbl, sizeof(lbl), "l3_c64_vs_c128_%dx%d_s%d", M, N, s);
                if (p39_assert_bit_exact(lbl, M, N, C_c128, ldc, C_1t, ldc) != 0) return 1;
                snprintf(lbl, sizeof(lbl), "l3_c64_vs_crtpipe_%dx%d_s%d", M, N, s);
                if (p39_assert_bit_exact(lbl, M, N, C_pipe, ldc, C_1t, ldc) != 0) return 1;

                cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, M, N, K,
                            1.0, A, K, B, N, 0.0, C_mkl, ldc);
                double fd = frob_rel_diff_strided(M, N, C_c64, ldc, C_mkl, ldc);
                if (isnan(fd) || fd >= p39_mkl_tol_for_s(s)) {
                    fprintf(stderr, "FAIL: [%s] FrobDiff=%.3e\n", lbl, fd);
                    return 1;
                }
                cases++;

                /* alpha != 1, beta != 0 + Prepack-B l3_kblocked c_stride=64 */
                if (s == 11 || s == 16) {
                    p39_init_c_canary(M, N, ldc, C_1t, C_init, canary);
                    p39_init_c_canary(M, N, ldc, C_c64, C_init, canary);
                    p39_init_c_canary(M, N, ldc, C_pre, C_init, canary);
                    p39_init_c_canary(M, N, ldc, C_mkl, C_init, canary);
                    if (ozaki_amx_dgemm_ex(p1, OZAKI_NO_TRANS, OZAKI_NO_TRANS, M, N, K,
                                           -1.75, A, K, B, N, 0.625, C_1t, ldc, s, &cfg_l3, 0, -1, flags_c64, NULL) != 0) return 1;
                    if (ozaki_amx_dgemm_ex(pn, OZAKI_NO_TRANS, OZAKI_NO_TRANS, M, N, K,
                                           -1.75, A, K, B, N, 0.625, C_c64, ldc, s, &cfg_l3, 0, -1, flags_c64, NULL) != 0) return 1;
                    int32_t *nu_tmp = ozaki_amx_plan_nu_mut(pn);
                    uint8_t *cf_tmp = ozaki_amx_plan_col_fast_mut(pn);
                    if (ozaki_amx_scale_b_ex(pn, OZAKI_NO_TRANS, K, N, B, N, s, nu_tmp, cf_tmp) != 0) return 1;
                    if (ozaki_amx_prepack_b_ex(pn, OZAKI_NO_TRANS, K, N, B, N, s, &cfg_l3, nu_tmp, cf_tmp) != 0) return 1;
                    if (ozaki_amx_dgemm_prepacked_b_ex(pn, OZAKI_NO_TRANS, M, N, K,
                                                       -1.75, A, K, 0.625, C_pre, ldc, s, &cfg_l3, 0, -1, flags_c64, NULL) != 0) return 1;
                    if (check_canaries(M, N, C_c64, ldc, canary) != 0) return 1;
                    if (check_canaries(M, N, C_pre, ldc, canary) != 0) return 1;

                    snprintf(lbl, sizeof(lbl), "l3_c64_ab_%dx%d_s%d", M, N, s);
                    if (p39_assert_bit_exact(lbl, M, N, C_c64, ldc, C_1t, ldc) != 0) return 1;
                    snprintf(lbl, sizeof(lbl), "l3_c64_preb_%dx%d_s%d", M, N, s);
                    if (p39_assert_bit_exact(lbl, M, N, C_pre, ldc, C_1t, ldc) != 0) return 1;
                    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, M, N, K,
                                -1.75, A, K, B, N, 0.625, C_mkl, ldc);
                    fd = frob_rel_diff_strided(M, N, C_c64, ldc, C_mkl, ldc);
                    if (isnan(fd) || fd >= p39_mkl_tol_for_s(s)) {
                        fprintf(stderr, "FAIL: [%s] FrobDiff=%.3e\n", lbl, fd);
                        return 1;
                    }
                    cases++;
                }
            }
            free(A); free(B); free(C_init); free(C_1t); free(C_c64); free(C_cch);
            free(C_c128); free(C_pipe); free(C_pre); free(C_mkl);
        }
    }

    ozaki_amx_plan_destroy(p1);
    ozaki_amx_plan_destroy(pn);
    *out_cases += cases;
    return 0;
}

static int p39_run_and_verify_norm_step(const char *lbl,
                                        ozaki_blas_ctx_t *ctx_persist,
                                        ozaki_blas_ctx_t *ctx_fresh,
                                        ozaki_trans_t ta, ozaki_trans_t tb,
                                        int M, int N, int K,
                                        double alpha, const double *A, int lda,
                                        const double *B, int ldb,
                                        double beta, const double *C_init, int ldc,
                                        double *C_got, double *C_ref, double *C_mkl,
                                        int s, int tiled_cap, double tol) {
    if (tiled_cap > 0) ozaki_blas_ctx_set_tile_cap(ctx_persist, tiled_cap, tiled_cap);
    memcpy(C_got, C_init, (size_t)M * (size_t)ldc * sizeof(double));
    if (ozaki_numa_dgemm_ex(ctx_persist, ta, tb, M, N, K, alpha, A, lda, B, ldb, beta, C_got, ldc, s, NULL, NULL) != 0) {
        fprintf(stderr, "FAIL: [%s] persist call failed\n", lbl);
        return 1;
    }
    if (tiled_cap > 0) ozaki_blas_ctx_set_tile_cap(ctx_persist, 0, 0);

    if (tiled_cap > 0) ozaki_blas_ctx_set_tile_cap(ctx_fresh, tiled_cap, tiled_cap);
    memcpy(C_ref, C_init, (size_t)M * (size_t)ldc * sizeof(double));
    if (ozaki_numa_dgemm_ex(ctx_fresh, ta, tb, M, N, K, alpha, A, lda, B, ldb, beta, C_ref, ldc, s, NULL, NULL) != 0) {
        fprintf(stderr, "FAIL: [%s] fresh call failed\n", lbl);
        return 1;
    }
    if (tiled_cap > 0) ozaki_blas_ctx_set_tile_cap(ctx_fresh, 0, 0);

    if (p39_assert_bit_exact(lbl, M, N, C_got, ldc, C_ref, ldc) != 0) return 1;

    enum CBLAS_TRANSPOSE cta = (ta == OZAKI_TRANS) ? CblasTrans : CblasNoTrans;
    enum CBLAS_TRANSPOSE ctb = (tb == OZAKI_TRANS) ? CblasTrans : CblasNoTrans;
    memcpy(C_mkl, C_init, (size_t)M * (size_t)ldc * sizeof(double));
    cblas_dgemm(CblasRowMajor, cta, ctb, M, N, K, alpha, A, lda, B, ldb, beta, C_mkl, ldc);
    double fd = frob_rel_diff_strided(M, N, C_got, ldc, C_mkl, ldc);
    if (isnan(fd) || fd >= tol) {
        fprintf(stderr, "FAIL: [%s] FrobDiff=%.3e >= %.3e\n", lbl, fd, tol);
        return 1;
    }
    return 0;
}

static int test_p39_norm_cache_safety(const ozaki_numa_topo_t *topo, int test_nt, int *out_cases) {
    int cases = 0;
    const int max_dim = 641;
    const size_t max_elems = (size_t)max_dim * (size_t)max_dim;

    double *A      = alloc_f64_zero(max_elems);
    double *B      = alloc_f64_zero(max_elems);
    double *C_init = alloc_f64_zero(max_elems);
    double *C_got  = alloc_f64_zero(max_elems);
    double *C_ref  = alloc_f64_zero(max_elems);
    double *C_mkl  = alloc_f64_zero(max_elems);
    if (!A || !B || !C_init || !C_got || !C_ref || !C_mkl) return 1;

    mkl_set_dynamic(0);
    mkl_set_num_threads(test_nt);

    for (int ci = 0; ci < 2; ++ci) {
        if (ci == 1 && (topo->num_sockets < 2 || topo->n_sock0 < 4 || topo->n_sock1 < 4)) continue;
        int is_dual = (ci == 1);
        const char *cname = is_dual ? "2S" : "1S";
        int nt_ctx = is_dual ? topo->total_cpus : test_nt;
        ozaki_numa_mode_t nmode = is_dual ? OZAKI_NUMA_DUAL : OZAKI_NUMA_SINGLE;

        ozaki_blas_ctx_t *ctx_persist = ozaki_blas_ctx_create(nt_ctx, nmode, 0, 0, 0, 16);
        if (!ctx_persist) return 1;

        /* Step 1: s=0 on 257x263x319 NN uniform */
        {
            const int M = 257, N = 263, K = 319;
            fill_strided_uniform(M, K, A, K, 0x39701ULL + (uint64_t)ci);
            fill_strided_uniform(K, N, B, N, 0x39702ULL + (uint64_t)ci);
            fill_strided_uniform(M, N, C_init, N, 0x39703ULL + (uint64_t)ci);
            ozaki_blas_ctx_t *ctx_f = ozaki_blas_ctx_create(nt_ctx, nmode, 0, 0, 0, 16);
            if (!ctx_f) return 1;
            char lbl[64];
            snprintf(lbl, sizeof(lbl), "norm_%s_step1_s0", cname);
            if (p39_run_and_verify_norm_step(lbl, ctx_persist, ctx_f, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                             M, N, K, 1.0, A, K, B, N, 0.25, C_init, N,
                                             C_got, C_ref, C_mkl, 0, 0, 1e-14) != 0) return 1;
            ozaki_blas_ctx_destroy(ctx_f);
            cases++;

            /* Step 2: overwrite SAME (A, B) pointers with phi=3.0 * 1e6 at EXACT SAME shape -> s=16 */
            fill_strided_phi(M, K, A, K, 3.0, 0x39711ULL);
            fill_strided_phi(K, N, B, N, 3.0, 0x39712ULL);
            for (size_t idx = 0; idx < (size_t)M * (size_t)K; ++idx) A[idx] *= 1e6;
            for (size_t idx = 0; idx < (size_t)K * (size_t)N; ++idx) B[idx] *= 1e6;
            ctx_f = ozaki_blas_ctx_create(nt_ctx, nmode, 0, 0, 0, 16);
            if (!ctx_f) return 1;
            snprintf(lbl, sizeof(lbl), "norm_%s_step2_sameptr_s16", cname);
            if (p39_run_and_verify_norm_step(lbl, ctx_persist, ctx_f, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                             M, N, K, -1.25, A, K, B, N, 0.5, C_init, N,
                                             C_got, C_ref, C_mkl, 16, 0, 1e-14) != 0) return 1;
            ozaki_blas_ctx_destroy(ctx_f);
            cases++;

            /* Step 3: overwrite SAME (A, B) pointers with tiny 1e-6 uniform -> s=0 */
            fill_strided_uniform(M, K, A, K, 0x39721ULL);
            fill_strided_uniform(K, N, B, N, 0x39722ULL);
            for (size_t idx = 0; idx < (size_t)M * (size_t)K; ++idx) A[idx] *= 1e-6;
            for (size_t idx = 0; idx < (size_t)K * (size_t)N; ++idx) B[idx] *= 1e-6;
            ctx_f = ozaki_blas_ctx_create(nt_ctx, nmode, 0, 0, 0, 16);
            if (!ctx_f) return 1;
            snprintf(lbl, sizeof(lbl), "norm_%s_step3_sameptr_s0", cname);
            if (p39_run_and_verify_norm_step(lbl, ctx_persist, ctx_f, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                             M, N, K, 1.5, A, K, B, N, -0.5, C_init, N,
                                             C_got, C_ref, C_mkl, 0, 0, 1e-14) != 0) return 1;
            ozaki_blas_ctx_destroy(ctx_f);
            cases++;
        }

        /* Step 4: Transpose/shape hop 513x389x641 NT(s=0) -> TN(s=16, 1e8) -> TT(s=0, 1e-8) */
        {
            const int M = 513, N = 389, K = 641;
            const ozaki_trans_t tas[3] = {OZAKI_NO_TRANS, OZAKI_TRANS, OZAKI_TRANS};
            const ozaki_trans_t tbs[3] = {OZAKI_TRANS,    OZAKI_NO_TRANS, OZAKI_TRANS};
            const int s_seq[3] = {0, 16, 0};
            const double scales[3] = {1.0, 1e8, 1e-8};
            for (int st = 0; st < 3; ++st) {
                ozaki_trans_t ta = tas[st], tb = tbs[st];
                int ar = (ta == OZAKI_NO_TRANS) ? M : K;
                int ac = (ta == OZAKI_NO_TRANS) ? K : M;
                int br = (tb == OZAKI_NO_TRANS) ? K : N;
                int bc = (tb == OZAKI_NO_TRANS) ? N : K;
                fill_strided_uniform(ar, ac, A, ac, 0x39800ULL + (uint64_t)(ci * 10 + st));
                fill_strided_uniform(br, bc, B, bc, 0x39820ULL + (uint64_t)(ci * 10 + st));
                fill_strided_uniform(M, N, C_init, N, 0x39840ULL + (uint64_t)st);
                for (size_t idx = 0; idx < (size_t)ar * (size_t)ac; ++idx) A[idx] *= scales[st];
                for (size_t idx = 0; idx < (size_t)br * (size_t)bc; ++idx) B[idx] *= scales[st];

                ozaki_blas_ctx_t *ctx_f = ozaki_blas_ctx_create(nt_ctx, nmode, 0, 0, 0, 16);
                if (!ctx_f) return 1;
                char lbl[64];
                snprintf(lbl, sizeof(lbl), "norm_%s_hop%d_%s_s%d", cname, st, trans_str(ta, tb), s_seq[st]);
                if (p39_run_and_verify_norm_step(lbl, ctx_persist, ctx_f, ta, tb,
                                                 M, N, K, 1.0, A, ac, B, bc, 0.75, C_init, N,
                                                 C_got, C_ref, C_mkl, s_seq[st], 0, 1e-14) != 0) return 1;
                ozaki_blas_ctx_destroy(ctx_f);
                cases++;
            }
        }

        /* Step 5: Ill-cond s=0 at (A, B) -> overwrite same (A, B) cleanly -> s=16 -> s=0 + tiled s=0 */
        {
            const int M = 513, N = 389, K = 319;
            fill_strided_uniform(M, K, A, K, 0x39901ULL);
            fill_strided_uniform(K, N, B, N, 0x39902ULL);
            fill_strided_uniform(M, N, C_init, N, 0x39903ULL);
            A[(size_t)7 * (size_t)K + 0] = 1e20;
            for (int j = 0; j < N; ++j) B[j] = 0.0;
            memcpy(C_mkl, C_init, (size_t)M * (size_t)N * sizeof(double));
            cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, M, N, K, 1.0, A, K, B, N, 0.5, C_mkl, N);
            char lbl[64];
            snprintf(lbl, sizeof(lbl), "norm_%s_illcond_s0", cname);
            if (run_illcond_dgemm_check_s(lbl, ctx_persist, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                          M, N, K, 1.0, A, K, B, N, 0.5, C_init, N,
                                          C_got, C_mkl, 0, 0, 1ULL) != 0) return 1;
            cases++;

            fill_strided_uniform(M, K, A, K, 0x39911ULL);
            fill_strided_uniform(K, N, B, N, 0x39912ULL);
            int post_s[2] = {16, 0};
            int post_cap[2] = {0, 256};
            for (int pi = 0; pi < 2; ++pi) {
                ozaki_blas_ctx_t *ctx_f = ozaki_blas_ctx_create(nt_ctx, nmode, 0, 0, 0, 16);
                if (!ctx_f) return 1;
                snprintf(lbl, sizeof(lbl), "norm_%s_post_ill_cap%d_s%d", cname, post_cap[pi], post_s[pi]);
                if (p39_run_and_verify_norm_step(lbl, ctx_persist, ctx_f, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                                                 M, N, K, -0.75, A, K, B, N, 0.5, C_init, N,
                                                 C_got, C_ref, C_mkl, post_s[pi], post_cap[pi], 1e-14) != 0) return 1;
                ozaki_blas_ctx_destroy(ctx_f);
                cases++;
            }
        }

        ozaki_blas_ctx_destroy(ctx_persist);
    }

    free(A); free(B); free(C_init); free(C_got); free(C_ref); free(C_mkl);
    *out_cases += cases;
    return 0;
}

static int test_p39_concurrent_enca_encb(const ozaki_numa_topo_t *topo, int test_nt, int *out_cases) {
    int cases = 0;
    const char *prev_env = getenv("OZAKI_ENCB_SPLIT");
    char *saved_encb = prev_env ? strdup(prev_env) : NULL;

    const char *splits[4] = {NULL, "0", "16", "24"};
    const char *snames[4] = {"def20", "0", "16", "24"};
    const ozaki_trans_t tas[4] = {OZAKI_NO_TRANS, OZAKI_NO_TRANS, OZAKI_TRANS, OZAKI_TRANS};
    const ozaki_trans_t tbs[4] = {OZAKI_NO_TRANS, OZAKI_TRANS,    OZAKI_NO_TRANS, OZAKI_TRANS};

    mkl_set_dynamic(0);
    mkl_set_num_threads(test_nt);

    /* Always verify single-socket ctx ignores/handles OZAKI_ENCB_SPLIT cleanly */
    {
        ozaki_blas_ctx_t *ctx1 = ozaki_blas_ctx_create_explicit(1, topo->cpus_sock0, 0, NULL, 0, 0, 0, 16);
        ozaki_blas_ctx_t *ctxs = ozaki_blas_ctx_create(test_nt, OZAKI_NUMA_SINGLE, 0, 0, 0, 16);
        if (!ctx1 || !ctxs) return 1;
        const int M = 317, N = 289, K = 413;
        double *A = alloc_f64_zero((size_t)413 * 413);
        double *B = alloc_f64_zero((size_t)413 * 413);
        double *C_init = alloc_f64_zero((size_t)M * N);
        double *C_1t   = alloc_f64_zero((size_t)M * N);
        double *C_got  = alloc_f64_zero((size_t)M * N);
        if (!A || !B || !C_init || !C_1t || !C_got) return 1;
        for (int si = 0; si < 4; ++si) {
            if (splits[si]) setenv("OZAKI_ENCB_SPLIT", splits[si], 1);
            else unsetenv("OZAKI_ENCB_SPLIT");
            for (int ti = 0; ti < 4; ti += 3) { /* NN and TT */
                ozaki_trans_t ta = tas[ti], tb = tbs[ti];
                int ar = (ta == OZAKI_NO_TRANS) ? M : K;
                int ac = (ta == OZAKI_NO_TRANS) ? K : M;
                int br = (tb == OZAKI_NO_TRANS) ? K : N;
                int bc = (tb == OZAKI_NO_TRANS) ? N : K;
                fill_strided_uniform(ar, ac, A, ac, 0x39a01ULL + (uint64_t)ti);
                fill_strided_uniform(br, bc, B, bc, 0x39a11ULL + (uint64_t)ti);
                fill_strided_uniform(M, N, C_init, N, 0x39a21ULL);
                memcpy(C_1t, C_init, (size_t)M * N * sizeof(double));
                memcpy(C_got, C_init, (size_t)M * N * sizeof(double));
                if (ozaki_numa_dgemm_ex(ctx1, ta, tb, M, N, K, -1.5, A, ac, B, bc, 0.5, C_1t, N, 16, NULL, NULL) != 0) return 1;
                if (ozaki_numa_dgemm_ex(ctxs, ta, tb, M, N, K, -1.5, A, ac, B, bc, 0.5, C_got, N, 16, NULL, NULL) != 0) return 1;
                char lbl[64];
                snprintf(lbl, sizeof(lbl), "1S_encb_%s_%s", snames[si], trans_str(ta, tb));
                if (p39_assert_bit_exact(lbl, M, N, C_got, N, C_1t, N) != 0) return 1;
                cases++;
            }
        }
        free(A); free(B); free(C_init); free(C_1t); free(C_got);
        ozaki_blas_ctx_destroy(ctx1);
        ozaki_blas_ctx_destroy(ctxs);
    }

    /* Dual-socket concurrent EncA || EncB verification */
    if (topo->num_sockets >= 2 && topo->n_sock0 >= 4 && topo->n_sock1 >= 4) {
        ozaki_blas_ctx_t *ctx1 = ozaki_blas_ctx_create_explicit(1, topo->cpus_sock0, 0, NULL, 0, 0, 0, 16);
        ozaki_blas_ctx_t *ctxd = ozaki_blas_ctx_create(topo->total_cpus, OZAKI_NUMA_DUAL, 0, 0, 0, 16);
        if (!ctx1 || !ctxd) return 1;

        /* 1. Odd / tall / wide / multi-panel shapes x NN/NT/TN/TT x OZAKI_ENCB_SPLIT={def20,0,16,24} */
        const struct { int M, N, K; } shapes[4] = {
            {317,  289,  413},
            {701,  97,   513},
            {97,   701,  513},
            {1057, 1031, 513}
        };
        const int maxD = 1057;
        double *A = alloc_f64_zero((size_t)maxD * maxD);
        double *B = alloc_f64_zero((size_t)maxD * maxD);
        double *C_init = alloc_f64_zero((size_t)maxD * maxD);
        double *C_1t   = alloc_f64_zero((size_t)maxD * maxD);
        double *C_got  = alloc_f64_zero((size_t)maxD * maxD);
        double *C_mkl  = alloc_f64_zero((size_t)maxD * maxD);
        if (!A || !B || !C_init || !C_1t || !C_got || !C_mkl) return 1;

        for (int sh = 0; sh < 4; ++sh) {
            int M = shapes[sh].M, N = shapes[sh].N, K = shapes[sh].K;
            for (int ti = 0; ti < 4; ++ti) {
                ozaki_trans_t ta = tas[ti], tb = tbs[ti];
                int ar = (ta == OZAKI_NO_TRANS) ? M : K;
                int ac = (ta == OZAKI_NO_TRANS) ? K : M;
                int br = (tb == OZAKI_NO_TRANS) ? K : N;
                int bc = (tb == OZAKI_NO_TRANS) ? N : K;
                enum CBLAS_TRANSPOSE cta = (ta == OZAKI_TRANS) ? CblasTrans : CblasNoTrans;
                enum CBLAS_TRANSPOSE ctb = (tb == OZAKI_TRANS) ? CblasTrans : CblasNoTrans;

                fill_strided_uniform(ar, ac, A, ac, 0x39b00ULL + (uint64_t)(sh * 10 + ti));
                fill_strided_uniform(br, bc, B, bc, 0x39c00ULL + (uint64_t)(sh * 10 + ti));
                fill_strided_uniform(M, N, C_init, N, 0x39d00ULL + (uint64_t)(sh * 10 + ti));

                memcpy(C_1t, C_init, (size_t)M * N * sizeof(double));
                if (ozaki_numa_dgemm_ex(ctx1, ta, tb, M, N, K, -1.5, A, ac, B, bc, 0.5, C_1t, N, 16, NULL, NULL) != 0) return 1;
                memcpy(C_mkl, C_init, (size_t)M * N * sizeof(double));
                cblas_dgemm(CblasRowMajor, cta, ctb, M, N, K, -1.5, A, ac, B, bc, 0.5, C_mkl, N);

                for (int si = 0; si < 4; ++si) {
                    if (splits[si]) setenv("OZAKI_ENCB_SPLIT", splits[si], 1);
                    else unsetenv("OZAKI_ENCB_SPLIT");

                    memcpy(C_got, C_init, (size_t)M * N * sizeof(double));
                    if (ozaki_numa_dgemm_ex(ctxd, ta, tb, M, N, K, -1.5, A, ac, B, bc, 0.5, C_got, N, 16, NULL, NULL) != 0) return 1;
                    char lbl[64];
                    snprintf(lbl, sizeof(lbl), "encb_%s_%dx%dx%d_%s", snames[si], M, N, K, trans_str(ta, tb));
                    if (p39_assert_bit_exact(lbl, M, N, C_got, N, C_1t, N) != 0) return 1;
                    double fd = frob_rel_diff_strided(M, N, C_got, N, C_mkl, N);
                    if (isnan(fd) || fd >= 1e-14) {
                        fprintf(stderr, "FAIL: [%s] FrobDiff=%.3e >= 1e-14\n", lbl, fd);
                        return 1;
                    }
                    cases++;
                }
            }
        }

        /* 2. NaN/+Inf/-Inf atomicity under concurrent EncA || EncB */
        {
            const int Mn = 317, Nn = 289, Kn = 256;
            const double poisons[3] = {NAN, INFINITY, -INFINITY};
            const char *pnames[3]   = {"NaN", "+Inf", "-Inf"};
            double *Ac = alloc_f64_zero((size_t)Mn * Kn);
            double *Bc = alloc_f64_zero((size_t)Kn * Nn);
            if (!Ac || !Bc) return 1;
            fill_strided_uniform(Mn, Kn, Ac, Kn, 0x39e01ULL);
            fill_strided_uniform(Kn, Nn, Bc, Nn, 0x39e02ULL);
            fill_strided_uniform(Mn, Nn, C_init, Nn, 0x39e03ULL);

            for (int si = 0; si < 4; ++si) {
                if (si == 1) continue; /* test concurrent paths NULL/16/24 */
                if (splits[si]) setenv("OZAKI_ENCB_SPLIT", splits[si], 1);
                else unsetenv("OZAKI_ENCB_SPLIT");

                for (int pi = 0; pi < 3; ++pi) {
                    char lbl[96];
                    memcpy(A, Ac, (size_t)Mn * Kn * sizeof(double));
                    memcpy(B, Bc, (size_t)Kn * Nn * sizeof(double));
                    A[(size_t)5 * Kn + 11] = poisons[pi];
                    snprintf(lbl, sizeof(lbl), "encb_%s_A_top_%s", snames[si], pnames[pi]);
                    if (check_nonfinite_case(lbl, ctxd, Mn, Nn, Kn, 1.7, A, B, -2.5, C_init, C_got, C_mkl) != 0) return 1;

                    memcpy(A, Ac, (size_t)Mn * Kn * sizeof(double));
                    A[(size_t)(Mn - 7) * Kn + 19] = poisons[pi];
                    snprintf(lbl, sizeof(lbl), "encb_%s_A_bot_%s", snames[si], pnames[pi]);
                    if (check_nonfinite_case(lbl, ctxd, Mn, Nn, Kn, 1.7, A, B, -2.5, C_init, C_got, C_mkl) != 0) return 1;

                    memcpy(A, Ac, (size_t)Mn * Kn * sizeof(double));
                    B[(size_t)9 * Nn + 7] = poisons[pi];
                    snprintf(lbl, sizeof(lbl), "encb_%s_B_left_%s", snames[si], pnames[pi]);
                    if (check_nonfinite_case(lbl, ctxd, Mn, Nn, Kn, 1.7, A, B, -2.5, C_init, C_got, C_mkl) != 0) return 1;

                    memcpy(B, Bc, (size_t)Kn * Nn * sizeof(double));
                    B[(size_t)(Kn - 5) * Nn + (Nn - 9)] = poisons[pi];
                    snprintf(lbl, sizeof(lbl), "encb_%s_B_right_%s", snames[si], pnames[pi]);
                    if (check_nonfinite_case(lbl, ctxd, Mn, Nn, Kn, 1.7, A, B, -2.5, C_init, C_got, C_mkl) != 0) return 1;
                    cases += 4;
                }
            }
            free(Ac); free(Bc);
        }

        /* 3. Ill-conditioned spread C-atomicity across concurrent EncA || EncB (both s=16 and s=0) */
        {
            const int Mi = 640, Ni = 640, Ki = 513;
            for (int si = 0; si < 4; ++si) {
                if (si == 1) continue; /* test concurrent paths NULL/16/24 */
                if (splits[si]) setenv("OZAKI_ENCB_SPLIT", splits[si], 1);
                else unsetenv("OZAKI_ENCB_SPLIT");

                for (int ti = 0; ti < 4; ++ti) {
                    ozaki_trans_t ta = tas[ti], tb = tbs[ti];
                    int ar = (ta == OZAKI_NO_TRANS) ? Mi : Ki;
                    int ac = (ta == OZAKI_NO_TRANS) ? Ki : Mi;
                    int br = (tb == OZAKI_NO_TRANS) ? Ki : Ni;
                    int bc = (tb == OZAKI_NO_TRANS) ? Ni : Ki;
                    enum CBLAS_TRANSPOSE cta = (ta == OZAKI_TRANS) ? CblasTrans : CblasNoTrans;
                    enum CBLAS_TRANSPOSE ctb = (tb == OZAKI_TRANS) ? CblasTrans : CblasNoTrans;

                    for (int mode = 0; mode < 2; ++mode) {
                        fill_strided_uniform(ar, ac, A, ac, 0x39f00ULL + (uint64_t)(ti * 4 + mode));
                        fill_strided_uniform(br, bc, B, bc, 0x39f20ULL + (uint64_t)(ti * 4 + mode));
                        fill_strided_uniform(Mi, Ni, C_init, Ni, 0x39f40ULL);
                        if (mode == 0) {
                            if (ta == OZAKI_NO_TRANS) {
                                A[(size_t)5 * ac + 0] = 1e20;
                                A[(size_t)(Mi - 13) * ac + 0] = -1e20;
                            } else {
                                A[(size_t)0 * ac + 5] = 1e20;
                                A[(size_t)0 * ac + (Mi - 13)] = -1e20;
                            }
                            if (tb == OZAKI_NO_TRANS) {
                                for (int j = 0; j < Ni; ++j) B[j] = 0.0;
                            } else {
                                for (int j = 0; j < Ni; ++j) B[(size_t)j * bc + 0] = 0.0;
                            }
                        } else {
                            if (tb == OZAKI_NO_TRANS) {
                                B[(size_t)(Ki - 1) * bc + (Ni - 7)] = 1e20;
                            } else {
                                B[(size_t)(Ni - 7) * bc + (Ki - 1)] = 1e20;
                            }
                            if (ta == OZAKI_NO_TRANS) {
                                for (int i = 0; i < Mi; ++i) A[(size_t)i * ac + (Ki - 1)] = 0.0;
                            } else {
                                for (int i = 0; i < Mi; ++i) A[(size_t)(Ki - 1) * ac + i] = 0.0;
                            }
                        }
                        memcpy(C_mkl, C_init, (size_t)Mi * Ni * sizeof(double));
                        cblas_dgemm(CblasRowMajor, cta, ctb, Mi, Ni, Ki,
                                    1.25, A, ac, B, bc, 0.75, C_mkl, Ni);

                        for (int s_idx = 0; s_idx < 2; ++s_idx) {
                            int s_val = (s_idx == 0) ? 16 : 0;
                            char lbl[96];
                            snprintf(lbl, sizeof(lbl), "encb_%s_ill_%s_m%d_s%d",
                                     snames[si], trans_str(ta, tb), mode, s_val);
                            if (run_illcond_dgemm_check_s(lbl, ctxd, ta, tb, Mi, Ni, Ki,
                                                          1.25, A, ac, B, bc, 0.75, C_init, Ni,
                                                          C_got, C_mkl, s_val, 0, 1ULL) != 0) return 1;
                            cases++;
                        }
                    }
                }
            }
        }

        free(A); free(B); free(C_init); free(C_1t); free(C_got); free(C_mkl);
        ozaki_blas_ctx_destroy(ctx1);
        ozaki_blas_ctx_destroy(ctxd);
    }

    p39_restore_env("OZAKI_ENCB_SPLIT", saved_encb);
    free(saved_encb);
    *out_cases += cases;
    return 0;
}

static int test_phase39_overhaul(const ozaki_numa_topo_t *topo, int test_nt) {
    printf("[12/12] Testing Phase 3.9 paths (c_stride=64 + IFMA ASM CRT, norm cache, concurrent EncA||EncB)...\n");
    int cases = 0;
    if (test_p39_c64_and_ifma_crt(topo, test_nt, &cases) != 0) return 1;
    if (test_p39_norm_cache_safety(topo, test_nt, &cases) != 0) return 1;
    if (test_p39_concurrent_enca_encb(topo, test_nt, &cases) != 0) return 1;
    printf("      PASS: %d Phase 3.9 checks passed (c_stride=64 + IFMA ASM CRT 0 bit diffs vs Ref-B/1T/C-CRT, norm cache 0 bit diffs, EncA||EncB 0 bit diffs + atomicity)!\n",
           cases);
    return 0;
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
    printf("Detected NUMA topology: sockets=%d, total_cpus=%d (S0=%d, S1=%d)\n\n",
           topo.num_sockets, topo.total_cpus, topo.n_sock0, topo.n_sock1);

    int test_nt = (topo.n_sock0 >= 8) ? 8 : topo.n_sock0;
    if (test_nt < 1) test_nt = 1;

    if (test_full_blas_matrix(test_nt) != 0) return 1;
    if (test_large_k_overflow(test_nt) != 0) return 1;
    if (test_prepack_b_bitexact(test_nt) != 0) return 1;
    if (test_adaptive_s(test_nt) != 0) return 1;
    if (test_dual_socket_zero_dup_b(&topo) != 0) return 1;
    if (test_outer_tiling_bitexact(&topo, test_nt) != 0) return 1;
    if (test_shape_routing() != 0) return 1;
    if (test_nonfinite_atomicity(&topo, test_nt) != 0) return 1;
    if (test_dsyrk_lower(&topo, test_nt) != 0) return 1;
    if (test_active_window_subset(&topo) != 0) return 1;
    if (test_illcond_fallback_and_large_k_s15(&topo, test_nt) != 0) return 1;
    if (test_phase39_overhaul(&topo, test_nt) != 0) return 1;

    printf("\nALL FULL BLAS, DSYRK, SUBSET, ILLCOND FALLBACK & DUAL-NUMA TESTS PASSED!\n");
    return 0;
}
