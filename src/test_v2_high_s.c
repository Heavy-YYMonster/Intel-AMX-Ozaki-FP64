#include "ozaki_blas.h"
#include "ozaki_scaling.h"
#include "ozaki_zgemm.h"
#include "test_v2_refb.h"

#include <float.h>
#include <math.h>
#include <stdio.h>
#include <string.h>

typedef enum { REGULAR, EXTREME_NORM, WIDE_EXPONENTS, ILL_CONDITIONED } distribution_t;
static const char *const distribution_names[] = {
    "regular", "extreme_norm", "wide_exponents", "ill_conditioned"
};

static double random_value(unsigned row, unsigned col, unsigned seed) {
    uint64_t x = ((uint64_t)row << 32) | col;
    x ^= (uint64_t)seed * UINT64_C(0x9e3779b97f4a7c15);
    x = (x ^ (x >> 30)) * UINT64_C(0xbf58476d1ce4e5b9);
    x = (x ^ (x >> 27)) * UINT64_C(0x94d049bb133111eb);
    x ^= x >> 31;
    const double mag = 0.5 + (double)(x >> 12) * 0x1p-53;
    return (x & 1u) ? mag : -mag;
}

static double matrix_value(int outer, int k, int for_a, distribution_t dist) {
    const double v = random_value(outer, k, for_a ? 7u : 13u);
    if (dist == EXTREME_NORM) return scalbn(v, for_a ? 500 : -500);
    if (dist == WIDE_EXPONENTS) {
        if (outer == 0) return 0.0;
        if (k % 29 == 28) return scalbn(v, -1073);
        return scalbn(v, -17 * (k % 11));
    }
    if (dist == ILL_CONDITIONED) {
        /* Nearly rank-one operands with opposing dominant support across K. */
        double rank_one = random_value(0, k, for_a ? 3u : 11u);
        if ((k & 1) == for_a) rank_one = scalbn(rank_one, -18);
        return rank_one + scalbn(v, -44);
    }
    return v;
}

static void fill_inputs(int m, int n, int k, distribution_t dist, double *a, double *b) {
    for (int i = 0; i < m; ++i) {
        for (int p = 0; p < k; ++p) a[(size_t)i * k + p] = matrix_value(i, p, 1, dist);
    }
    for (int j = 0; j < n; ++j) {
        for (int p = 0; p < k; ++p) b[(size_t)p * n + j] = matrix_value(j, p, 0, dist);
    }
}

static int encode_aux_reference(int k, const double *row, size_t stride, uint8_t *q) {
    double xmax = 0.0;
    for (int i = 0; i < k; ++i) xmax = fmax(xmax, fabs(row[(size_t)i * stride]));
    const int shift = xmax == 0.0 ? 0 : 5 - ilogb(xmax);
    for (int i = 0; i < k; ++i) {
        long double mag = fabsl((long double)row[(size_t)i * stride]);
        q[i] = (uint8_t)ceill(scalbnl(mag, shift));
    }
    return shift;
}

/* The reference checks the exact integer limit one factor of four at a time. */
static int adjust_reference(const uint16_t *limit, uint64_t dot) {
    if (!dot) return 0;
    uint16_t value[OZAKI_MAX_LIMBS] = {0};
    for (size_t i = 0; i < sizeof(dot) / sizeof(*value); ++i) value[i] = (uint16_t)(dot >> (16 * i));
    for (int shift = 0;; ++shift) {
        uint32_t carry = 0;
        for (int i = 0; i < OZAKI_MAX_LIMBS; ++i) {
            uint32_t scaled = 4u * value[i] + carry;
            value[i] = (uint16_t)scaled;
            carry = scaled >> 16;
        }
        if (carry) return shift;
        for (int i = OZAKI_MAX_LIMBS - 1; i >= 0; --i) {
            if (value[i] > limit[i]) return shift;
            if (value[i] < limit[i]) break;
        }
    }
}

static int accu_reference(int m, int n, int k, const double *a, const double *b,
                          const ozaki_amx_moduli_t *tbl, int32_t *mu, int32_t *nu) {
    uint8_t *aq = malloc((size_t)m * k);
    uint8_t *bq = malloc((size_t)n * k);
    uint64_t *maxima = calloc((size_t)m + n, sizeof(*maxima));
    int rc = -1;
    if (!aq || !bq || !maxima) goto cleanup;
    for (int i = 0; i < m; ++i) mu[i] = encode_aux_reference(k, a + (size_t)i * k, 1, aq + (size_t)i * k);
    for (int j = 0; j < n; ++j) nu[j] = encode_aux_reference(k, b + j, (size_t)n, bq + (size_t)j * k);
    for (int i = 0; i < m; ++i) {
        for (int j = 0; j < n; ++j) {
            uint64_t dot = 0;
            const uint8_t *ai = aq + (size_t)i * k;
            const uint8_t *bj = bq + (size_t)j * k;
            for (int p = 0; p < k; ++p) dot += (unsigned)ai[p] * bj[p];
            if (dot > maxima[i]) maxima[i] = dot;
            if (dot > maxima[m + j]) maxima[m + j] = dot;
        }
    }
    uint16_t limit[OZAKI_MAX_LIMBS] = {0};
    memcpy(limit, tbl->M_half_limbs, (size_t)tbl->M_half_nlimbs * sizeof(*limit));
    /* M is even for the standard set, so floor((M-1)/2) = M/2 - 1. */
    for (int i = 0; i < OZAKI_MAX_LIMBS; ++i) {
        if (limit[i]-- != 0) break;
    }
    for (int i = 0; i < m; ++i) mu[i] += adjust_reference(limit, maxima[i]);
    for (int j = 0; j < n; ++j) nu[j] += adjust_reference(limit, maxima[m + j]);
    rc = 0;

cleanup:
    free(aq);
    free(bq);
    free(maxima);
    return rc;
}

static void pack_layout(int rows, int cols, const double *in, int trans, double *out, int ld) {
    for (int i = 0; i < (trans ? cols : rows); ++i) {
        for (int j = trans ? rows : cols; j < ld; ++j) out[(size_t)i * ld + j] = NAN;
    }
    for (int i = 0; i < rows; ++i) {
        for (int j = 0; j < cols; ++j) {
            const size_t idx = trans ? (size_t)j * ld + i : (size_t)i * ld + j;
            out[idx] = in[(size_t)i * cols + j];
        }
    }
}

static const double initial_c = -17.25;

static void reset_c(int m, int ldc, double *c) {
    for (int i = 0; i < m * ldc; ++i) c[i] = initial_c;
}

static int check_c(const char *path, distribution_t dist, int s, int ta, int tb,
                   int m, int n, int ldc, double alpha, double beta, int upper_only,
                   const double *ref, const double *got) {
    for (int i = 0; i < m; ++i) {
        for (int j = 0; j < ldc; ++j) {
            double expect = initial_c;
            if (j < n && (!upper_only || i <= j)) {
                const double prod = ref[(size_t)i * n + j];
                expect = (beta == 0.0) ? alpha * prod : fma(alpha, prod, beta * initial_c);
            }
            const double value = got[(size_t)i * ldc + j];
            if (memcmp(&expect, &value, sizeof(value)) != 0) {
                fprintf(stderr, "WS1_FAIL path=%s dist=%s s=%d trans=%d%d i=%d j=%d got=%a ref=%a\n",
                        path, distribution_names[dist], s, ta, tb, i, j, value, expect);
                return -1;
            }
        }
    }
    return 0;
}

static int check_scales(int s, int ta, int tb, int m, int n, const int32_t *mu, const int32_t *nu,
                        const int32_t *mgot, const int32_t *ngot) {
    for (int i = 0; i < m; ++i) {
        if (mgot[i] != mu[i]) {
            fprintf(stderr, "WS1_FAIL accu mu s=%d trans=%d%d i=%d got=%d ref=%d\n",
                    s, ta, tb, i, mgot[i], mu[i]);
            return -1;
        }
    }
    for (int j = 0; j < n; ++j) {
        if (ngot[j] != nu[j]) {
            fprintf(stderr, "WS1_FAIL accu nu s=%d trans=%d%d j=%d got=%d ref=%d\n",
                    s, ta, tb, j, ngot[j], nu[j]);
            return -1;
        }
    }
    return 0;
}

static int check_accu_scales_api(ozaki_amx_plan_t *plan) {
    enum { M = 3, N = 5, K = 7, S = OZAKI_MAX_MODULI };
    double a[M * K], b[K * N];
    int32_t mu[M], nu[N], mgot[M], ngot[N];
    uint8_t row_fast[M], col_fast[N];
    ozaki_amx_moduli_t tbl;
    fill_inputs(M, N, K, REGULAR, a, b);
    if (ozaki_amx_init_moduli(S, &tbl) != 0 || accu_reference(M, N, K, a, b, &tbl, mu, nu) != 0 ||
        ozaki_amx_accu_scales(plan, 0, 0, M, N, K, a, K, b, N, &tbl, NULL,
                             mgot, row_fast, ngot, col_fast) != 0 ||
        check_scales(S, 0, 0, M, N, mu, nu, mgot, ngot) != 0) return -1;
    printf("WS1_ACCU_SCALES_API s=%d shape=%dx%dx%d scale_diffs=0\n", S, M, N, K);
    return 0;
}

static int check_quick(int cpu) {
    enum { M = 35, N = 37, K = 65 };
    const int slices[] = {16, 23};
    double a[M * K], b[K * N], c[M * N], ref[M * N];
    ozaki_amx_plan_t *plan = ozaki_amx_plan_create_pinned(1, &cpu, 1, M, N, K, slices[1]);
    if (!plan) return 1;
    fill_inputs(M, N, K, REGULAR, a, b);
    ozaki_amx_reset_fallback_count();
    int rc = 1;
    for (size_t q = 0; q < sizeof(slices) / sizeof(slices[0]); ++q) {
        const int s = slices[q];
        ozaki_amx_moduli_t tbl;
        int32_t mu[M], nu[N];
        reset_c(M, N, c);
        if (ozaki_ref_dgemm(M, N, K, a, b, ref, s) != 0 ||
            ozaki_amx_dgemm_ex(plan, 0, 0, M, N, K, 1.0, a, K, b, N,
                               0.0, c, N, s, NULL, 0, 0, 11, NULL) != 0 ||
            check_c("quick_fast", REGULAR, s, 0, 0, M, N, N, 1.0, 0.0, 0, ref, c) != 0) goto cleanup;
        reset_c(M, N, c);
        if (ozaki_amx_init_moduli(s, &tbl) != 0 ||
            accu_reference(M, N, K, a, b, &tbl, mu, nu) != 0 ||
            test_refb_scaled(M, N, K, a, b, mu, nu, &tbl, ref) != 0 ||
            ozaki_amx_dgemm_accu_ex(plan, 0, 0, M, N, K, 1.0, a, K, b, N,
                                    0.0, c, N, s, NULL, 0, 0, 11, NULL) != 0 ||
            check_scales(s, 0, 0, M, N, mu, nu, ozaki_amx_plan_mu(plan), ozaki_amx_plan_nu(plan)) != 0 ||
            check_c("quick_accu", REGULAR, s, 0, 0, M, N, N, 1.0, 0.0, 0, ref, c) != 0 ||
            ozaki_amx_fallback_count() != 0) goto cleanup;
        printf("WS3_QUICK_GEMM cpu=%d s=%d modes=fast,accu outputs=%d bit_diffs=0 scale_diffs=0 fallback_count=0\n",
               cpu, s, 2 * M * N);
    }
    rc = 0;

cleanup:
    ozaki_amx_plan_destroy(plan);
    printf("WS3_QUICK_GEMM_EXIT=%d\n", rc);
    return rc;
}

static int check_gemm(ozaki_blas_ctx_t *ctx, ozaki_amx_plan_t *plan, distribution_t dist) {
    enum { M = 65, N = 97, K = 129, LDC = 103 };
    double a[M * K], b[K * N], c[M * LDC], fast_ref[M * N], accu_ref[M * N];
    double an[M * (K + 3)], at[K * (M + 3)], bn[K * (N + 3)], bt[N * (K + 3)];
    double *a_by_trans[] = {an, at};
    double *b_by_trans[] = {bn, bt};
    const int lda[] = {K + 3, M + 3}, ldb[] = {N + 3, K + 3};
    fill_inputs(M, N, K, dist, a, b);
    for (int trans = 0; trans < 2; ++trans) {
        pack_layout(M, K, a, trans, a_by_trans[trans], lda[trans]);
        pack_layout(K, N, b, trans, b_by_trans[trans], ldb[trans]);
    }
    for (int s = 8; s <= OZAKI_MAX_MODULI; ++s) {
        ozaki_amx_moduli_t tbl;
        int32_t mu[M], nu[N];
        if (ozaki_amx_init_moduli(s, &tbl) != 0 ||
            ozaki_ref_dgemm(M, N, K, a, b, fast_ref, s) != 0 ||
            accu_reference(M, N, K, a, b, &tbl, mu, nu) != 0 ||
            test_refb_scaled(M, N, K, a, b, mu, nu, &tbl, accu_ref) != 0) return -1;
        int mode_diffs = 0;
        int calls = 0;
        for (int q = 0; q < M * N; ++q) {
            mode_diffs += memcmp(fast_ref + q, accu_ref + q, sizeof(*fast_ref)) != 0;
        }
        ozaki_amx_reset_fallback_count();
        for (int ta = 0; ta < 2; ++ta) {
            for (int tb = 0; tb < 2; ++tb) {
                const double alpha = ta == tb ? 1.0 : 0.75;
                const double beta = ta == tb ? 0.0 : -0.5;
                const double *aa = a_by_trans[ta], *bb = b_by_trans[tb];
                const ozaki_amx_config_t alternate = {64, 64, 64, 0};
                const ozaki_amx_config_t *cfg = ta && tb ? &alternate : NULL;
                reset_c(M, LDC, c);
                int rc = ozaki_numa_dgemm_ex(ctx, ta, tb, M, N, K, alpha, aa, lda[ta],
                                             bb, ldb[tb], beta, c, LDC, s, cfg, NULL);
                if (rc != 0 || check_c("fast", dist, s, ta, tb, M, N, LDC, alpha, beta, 0, fast_ref, c)) {
                    fprintf(stderr, "WS1_FAIL fast rc=%d s=%d trans=%d%d\n", rc, s, ta, tb);
                    return -1;
                }
                reset_c(M, LDC, c);
                rc = ozaki_numa_prepack_b(ctx, tb, K, N, bb, ldb[tb], s, cfg);
                if (rc == 0) rc = ozaki_numa_dgemm_prepacked_b(ctx, ta, M, N, K, alpha, aa, lda[ta],
                                                               beta, c, LDC, s, cfg, NULL);
                if (rc != 0 || check_c("fast_prepacked_b", dist, s, ta, tb, M, N, LDC,
                                        alpha, beta, 0, fast_ref, c)) {
                    fprintf(stderr, "WS1_FAIL fast_prepacked_b rc=%d s=%d trans=%d%d\n", rc, s, ta, tb);
                    return -1;
                }
                if (s >= 19 && ta && tb) {
                    const double reuse_beta = 0.75;
                    reset_c(M, LDC, c);
                    rc = ozaki_numa_dgemm_prepacked_b(ctx, ta, M, N, K, alpha, aa, lda[ta],
                                                       reuse_beta, c, LDC, s, cfg, NULL);
                    if (rc != 0 || check_c("fast_prepacked_b_reuse", dist, s, ta, tb, M, N, LDC,
                                            alpha, reuse_beta, 0, fast_ref, c)) return -1;
                    ++calls;
                }
                reset_c(M, LDC, c);
                rc = ozaki_amx_dgemm_accu_ex(plan, ta, tb, M, N, K, alpha, aa, lda[ta],
                                              bb, ldb[tb], beta, c, LDC, s, cfg, 0, 0, 11, NULL);
                if (rc != 0 || check_scales(s, ta, tb, M, N, mu, nu,
                                            ozaki_amx_plan_mu(plan), ozaki_amx_plan_nu(plan)) != 0 ||
                    check_c("accu_prepacked_ab", dist, s, ta, tb, M, N, LDC,
                                        alpha, beta, 0, accu_ref, c)) {
                    fprintf(stderr, "WS1_FAIL accu rc=%d s=%d trans=%d%d\n", rc, s, ta, tb);
                    return -1;
                }
                calls += 3;
            }
        }
        const uint64_t fallbacks = ozaki_amx_fallback_count();
        printf("WS1_GEMM dist=%s s=%d modes=fast,accu transposes=4 shape=%dx%dx%d "
               "calls=%d outputs=%d bit_diffs=0 scale_diffs=0 mode_diffs=%d fallback_count=%llu\n",
               distribution_names[dist], s, M, N, K, calls, calls * M * N, mode_diffs,
               (unsigned long long)fallbacks);
        fflush(stdout);
        if (fallbacks != 0 || (dist == ILL_CONDITIONED && s == 8 && mode_diffs == 0)) return -1;
    }
    return 0;
}

static int check_dsyrk(ozaki_blas_ctx_t *ctx) {
    const int dual = ozaki_blas_ctx_num_sockets(ctx) == 2;
    const int N = dual ? 259 : 67;
    const int K = dual ? 67 : 131;
    const int LDA = N + 3, LDC = N + 6;
    double a[K * LDA], left[N * K], right[K * N], c[N * LDC], ref[N * N];
    for (int p = 0; p < K; ++p) {
        for (int i = N; i < LDA; ++i) a[(size_t)p * LDA + i] = NAN;
        for (int i = 0; i < N; ++i) {
            double v = random_value(i, p, 23u);
            a[(size_t)p * LDA + i] = right[(size_t)p * N + i] = left[(size_t)i * K + p] = v;
        }
    }
    for (int s = 8; s <= OZAKI_MAX_MODULI; ++s) {
        reset_c(N, LDC, c);
        ozaki_amx_reset_fallback_count();
        if (ozaki_ref_dgemm(N, N, K, left, right, ref, s) != 0 ||
            ozaki_numa_dsyrk_lower(ctx, N, K, 0.75, a, LDA, -0.5, c, LDC, s, NULL) != 0 ||
            check_c("fast_dsyrk_lower", REGULAR, s, 1, 0, N, N, LDC, 0.75, -0.5, 1, ref, c) != 0 ||
            ozaki_amx_fallback_count() != 0) return -1;
        printf("WS1_DSYRK s=%d scaling=fast n=%d k=%d outputs=%d bit_diffs=0 fallback_count=0\n",
               s, N, K, N * (N + 1) / 2);
    }
    return 0;
}

static int check_macro_row_tails(void) {
    enum { M = 193, N = 97, K = 4097, LDA = M + 2, LDB = K + 5, LDC = N + 7, S = 16, Q = 4 };
    const int rows[Q] = {0, M / 3, M / 2, M - 1};
    const int cols[Q] = {0, N / 3, N / 2, N - 1};
    const double alpha = 0.75, beta = -0.5;
    double *at = malloc((size_t)K * LDA * sizeof(*at));
    double *bt = malloc((size_t)N * LDB * sizeof(*bt));
    double *direct = malloc((size_t)M * LDC * sizeof(*direct));
    double *reuse = malloc((size_t)M * LDC * sizeof(*reuse));
    double a_ref[Q * K], b_ref[Q * K], ref[Q * Q];
    ozaki_blas_ctx_t *ctx = ozaki_blas_ctx_create(1, OZAKI_NUMA_SINGLE, 0, 0, 0, S);
    const int own_verbose = getenv("OZAKI_VERBOSE") == NULL;
    const int check_row_override = getenv("OZAKI_MACRO_ROW") == NULL;
    int rc = -1;
    if (!at || !bt || !direct || !reuse || !ctx || ozaki_blas_ctx_num_threads(ctx) != 1 ||
        (own_verbose && setenv("OZAKI_VERBOSE", "1", 1) != 0)) goto cleanup;
    for (int p = 0; p < K; ++p) {
        for (int i = 0; i < LDA; ++i) at[p * LDA + i] = i < M ? matrix_value(i, p, 1, REGULAR) : NAN;
    }
    for (int j = 0; j < N; ++j) {
        for (int p = 0; p < LDB; ++p) bt[j * LDB + p] = p < K ? matrix_value(j, p, 0, REGULAR) : NAN;
    }
    for (int i = 0; i < Q; ++i) {
        for (int p = 0; p < K; ++p) {
            a_ref[i * K + p] = at[p * LDA + rows[i]];
            b_ref[p * Q + i] = bt[cols[i] * LDB + p];
        }
    }
    reset_c(M, LDC, direct);
    ozaki_amx_reset_fallback_count();
    if (ozaki_ref_dgemm(Q, Q, K, a_ref, b_ref, ref, S) != 0 ||
        ozaki_numa_dgemm_ex(ctx, 1, 1, M, N, K, alpha, at, LDA, bt, LDB,
                            beta, direct, LDC, S, NULL, NULL) != 0 ||
        ozaki_numa_prepack_b(ctx, 1, K, N, bt, LDB, S, NULL) != 0) goto cleanup;
    for (int i = 0; i < Q; ++i) {
        for (int j = 0; j < Q; ++j) {
            const double want = fma(alpha, ref[i * Q + j], beta * initial_c);
            const double got = direct[rows[i] * LDC + cols[j]];
            if (memcmp(&got, &want, sizeof(got)) != 0) {
                fprintf(stderr, "WS3_ROW_TAILS (%d,%d) got=%a ref=%a\n", rows[i], cols[j], got, want);
                goto cleanup;
            }
        }
    }
    for (int i = 0; i < M; ++i) {
        for (int j = N; j < LDC; ++j) if (direct[i * LDC + j] != initial_c) goto cleanup;
    }
    for (int rep = 0; rep < 2; ++rep) {
        reset_c(M, LDC, reuse);
        if (ozaki_numa_dgemm_prepacked_b(ctx, 1, M, N, K, alpha, at, LDA, beta, reuse, LDC, S, NULL, NULL) != 0 ||
            memcmp(direct, reuse, (size_t)M * LDC * sizeof(*reuse)) != 0) goto cleanup;
    }
    if (check_row_override) {
        reset_c(M, LDC, reuse);
        if (setenv("OZAKI_MACRO_ROW", "0", 1) != 0 ||
            ozaki_numa_dgemm_ex(ctx, 1, 1, M, N, K, alpha, at, LDA, bt, LDB,
                                beta, reuse, LDC, S, NULL, NULL) != 0 ||
            memcmp(direct, reuse, (size_t)M * LDC * sizeof(*reuse)) != 0) goto cleanup;
    }
    if (ozaki_amx_fallback_count() != 0) goto cleanup;
    printf("WS3_ROW_TAILS s=%d shape=%dx%dx%d trans=TT refb_samples=%d full_k=%d "
           "prepacked_reuse=2 explicit_row0=%d output_and_padding_diffs=0 fallback_count=0\n",
           S, M, N, K, Q * Q, K, check_row_override);
    rc = 0;

cleanup:
    if (own_verbose) unsetenv("OZAKI_VERBOSE");
    if (check_row_override) unsetenv("OZAKI_MACRO_ROW");
    if (ctx) ozaki_blas_ctx_destroy(ctx);
    free(at); free(bt); free(direct); free(reuse);
    if (rc != 0) fprintf(stderr, "WS3_ROW_TAILS check failed\n");
    return rc;
}

static int check_accu_edge(int threads, const int *cpus, int m, int n, int k) {
    double *a = malloc((size_t)m * k * sizeof(*a));
    double *b = malloc((size_t)k * n * sizeof(*b));
    double *c = malloc((size_t)m * n * sizeof(*c));
    double *ref = malloc((size_t)m * n * sizeof(*ref));
    int32_t *mu = malloc((size_t)m * sizeof(*mu));
    int32_t *nu = malloc((size_t)n * sizeof(*nu));
    const int s = OZAKI_MAX_MODULI;
    ozaki_amx_moduli_t tbl;
    ozaki_amx_plan_t *plan = ozaki_amx_plan_create_pinned(threads, cpus, 1, m, n, k, s);
    int rc = -1;
    if (!a || !b || !c || !ref || !mu || !nu || !plan || ozaki_amx_init_moduli(s, &tbl) != 0) goto cleanup;
    fill_inputs(m, n, k, REGULAR, a, b);
    reset_c(m, n, c);
    if (accu_reference(m, n, k, a, b, &tbl, mu, nu) != 0 ||
        test_refb_scaled(m, n, k, a, b, mu, nu, &tbl, ref) != 0 ||
        ozaki_amx_dgemm_accu_ex(plan, 0, 0, m, n, k, 1.0, a, k, b, n,
                               0.0, c, n, s, NULL, 0, 0, 11, NULL) != 0 ||
        check_scales(s, 0, 0, m, n, mu, nu, ozaki_amx_plan_mu(plan), ozaki_amx_plan_nu(plan)) != 0 ||
        check_c("accu_block_edges", REGULAR, s, 0, 0, m, n, n, 1.0, 0.0, 0, ref, c) != 0) goto cleanup;
    printf("WS1_ACCU_AUX_EDGE s=%d shape=%dx%dx%d outputs=%d bit_diffs=0 scale_diffs=0\n", s, m, n, k, m * n);
    rc = 0;

cleanup:
    if (plan) ozaki_amx_plan_destroy(plan);
    free(a); free(b); free(c); free(ref); free(mu); free(nu);
    return rc;
}

static int check_accu_nonfinite(ozaki_amx_plan_t *plan) {
    const double values[] = {NAN, INFINITY};
    for (size_t q = 0; q < sizeof(values) / sizeof(values[0]); ++q) {
        double a[] = {1.0, 2.0, values[q], 3.0};
        double b[] = {1.0, 2.0, 3.0, 4.0};
        double c[4], original[4];
        reset_c(2, 2, c);
        memcpy(original, c, sizeof(c));
        if (ozaki_amx_dgemm_accu_ex(plan, 0, 0, 2, 2, 2, 1.0, a, 2, b, 2,
                                   0.0, c, 2, 25, NULL, 0, 0, 11, NULL) == 0 ||
            memcmp(c, original, sizeof(c)) != 0) return -1;
    }
    printf("WS1_ACCU_NONFINITE nan=reject inf=reject unchanged_outputs=8\n");
    return 0;
}

static int check_complex_limit(ozaki_blas_ctx_t *ctx) {
    const ozaki_complex64_t a[] = {{3, -2}, {-2, 1}, {5, 1}, {4, 3}};
    const ozaki_complex64_t b[] = {{-5, 4}, {1, 2}, {-4, -1}, {2, -4}};
    const ozaki_complex64_t initial[] = {{7, 8}, {9, -1}, {-3, 4}, {1, -8}};
    const ozaki_complex64_t one = {1, 0}, zero = {0, 0};
    ozaki_complex64_t c[4], ref[4] = {{0}};
    ozaki_zgemm_options_t options;
    ozaki_zgemm_options_init(&options);
    options.algo = OZAKI_ZGEMM_ALGO_4M;
    for (int i = 0; i < 2; ++i) {
        for (int j = 0; j < 2; ++j) {
            for (int k = 0; k < 2; ++k) {
                ozaki_complex64_t x = a[i * 2 + k], y = b[k * 2 + j];
                ref[i * 2 + j].re += x.re * y.re - x.im * y.im;
                ref[i * 2 + j].im += x.re * y.im + x.im * y.re;
            }
        }
    }
    for (int s = 18; s <= OZAKI_Z4M_MAX_MODULI; ++s) {
        options.s = s;
        ozaki_zgemm_info_t info;
        memcpy(c, initial, sizeof(c));
        const int rc = ozaki_blas_zgemm(ctx, OZAKI_ROW_MAJOR, 0, 0, 2, 2, 2, one, a, 2,
                                       b, 2, zero, c, 2, &options, &info);
        if (rc != 0 || info.actual_s != s || info.actual_algo != OZAKI_ZGEMM_ALGO_4M ||
            memcmp(c, ref, sizeof(c)) != 0) return -1;
    }
    options.algo = OZAKI_ZGEMM_ALGO_4M;
    options.s = OZAKI_Z4M_MAX_MODULI + 1;
    memcpy(c, initial, sizeof(c));
    if (ozaki_blas_zgemm(ctx, OZAKI_ROW_MAJOR, 0, 0, 2, 2, 2, one, a, 2,
                         b, 2, zero, c, 2, &options, NULL) != -1 ||
        memcmp(c, initial, sizeof(c)) != 0) return -1;
    options.algo = OZAKI_ZGEMM_ALGO_2M;
    options.s = OZAKI_Z2M_MAX_MODULI + 1;
    memcpy(c, initial, sizeof(c));
    if (ozaki_blas_zgemm(ctx, OZAKI_ROW_MAJOR, 0, 0, 2, 2, 2, one, a, 2,
                         b, 2, zero, c, 2, &options, NULL) != -1 ||
        memcmp(c, initial, sizeof(c)) != 0) return -1;
    printf("WS1_COMPLEX_4M s18_to_s25=exact s26_4m=rejected s19_2m=rejected unchanged_outputs=8\n");
    return 0;
}

static int check_fixed_b(ozaki_blas_ctx_t *ctx) {
    enum { M = 65, N = 37, K = 71, LD = 41 };
    const ozaki_complex64_t alpha = {1, -0.25}, beta = {0.5, 1};
    ozaki_complex64_t a[M * K], b[K * LD], c[M * LD], ref[M * LD];
    ozaki_zgemm_info_t info;
    ozaki_zgemm_options_t opts;
    ozaki_zgemm_options_init(&opts);
    opts.algo = OZAKI_ZGEMM_ALGO_2M;
    for (int i = 0; i < M * K; ++i) a[i] = (ozaki_complex64_t){i % 11 - 4, i % 7 - 1};
    for (int i = 0; i < M * LD; ++i) c[i] = (ozaki_complex64_t){17, -53};

    for (int s = 17; s <= 18; ++s) {
        opts.s = s;
        for (int i = 0; i < K * LD; ++i) b[i] = (ozaki_complex64_t){i % 5 - s, i % 13 + 1};
        memcpy(ref, c, sizeof(c));
        if (ozaki_blas_zgemm(ctx, OZAKI_ROW_MAJOR, 0, 0, M, N, K, alpha, a, K, b, LD,
                             beta, ref, LD, &opts, NULL) ||
            ozaki_blas_zgemm_2m_fixed_b(ctx, M, N, K, alpha, a, K, b, LD, beta, c, LD, s, &info) ||
            memcmp(c, ref, sizeof(c))) return -1;
        a[M * K - 1].im += 3;
        ozaki_complex64_t saved = b[0];
        b[0].re = NAN;
        if (ozaki_blas_zgemm_2m_fixed_b(ctx, M, N, K, alpha, a, K, NULL, 0, beta, c, LD, s, &info) ||
            info.actual_s != s || info.enc_b_ms != 0 || info.scale_b_ms != 0) return -1;
        b[0] = saved;
        if (ozaki_blas_zgemm(ctx, OZAKI_ROW_MAJOR, 0, 0, M, N, K, alpha, a, K, b, LD,
                             beta, ref, LD, &opts, NULL) || memcmp(c, ref, sizeof(c))) return -1;
        if (ozaki_blas_zgemm_2m_fixed_b(ctx, M, N, K, alpha, a, K, NULL, 0, beta, c, LD, s, NULL) != -1 ||
            memcmp(c, ref, sizeof(c))) return -1;
        if (ozaki_blas_zgemm_2m_fixed_b(ctx, M, N, K, alpha, a, K, b, LD, beta, c, LD, s, NULL)) return -1;
        memcpy(ref, c, sizeof(c));
        if (ozaki_blas_zgemm_2m_fixed_b(ctx, M, N, K, alpha, a, K, NULL, 0, beta, c, LD, s == 17 ? 18 : 17, NULL) != -1 ||
            memcmp(c, ref, sizeof(c))) return -1;
        ozaki_blas_ctx_trim(ctx);
        if (ozaki_blas_zgemm_2m_fixed_b(ctx, M, N, K, alpha, a, K, NULL, 0, beta, c, LD, s, NULL) != -1 ||
            memcmp(c, ref, sizeof(c))) return -1;
    }
    printf("FIXED_B s=17,18 changed_A=1 replaced_B=1 stale_rejected=1 bit_diffs=0\n");
    return 0;
}

int main(int argc, char **argv) {
    const int quick = argc == 2 && strcmp(argv[1], "--quick") == 0;
    const int threads = quick ? 1 : ((argc == 2) ? atoi(argv[1]) : 4);
    if (argc > 2 || threads < 1 || threads > 64) return 2;
    if (LDBL_MANT_DIG < 64 || LDBL_MIN_EXP > -2200) {
        fprintf(stderr, "WS1 accu reference requires extended precision for exact auxiliary ceilings.\n");
        return 1;
    }
    if (setenv("OZAKI_ADAPTIVE_CONCURRENCY", "0", 1) != 0 ||
        unsetenv("OZAKI_MAX_ROW_SPREAD") != 0 || unsetenv("OZAKI_ILLCOND_FALLBACK") != 0) return 1;
    int cpus[64];
    ozaki_numa_topo_t topo;
    if (ozaki_numa_detect_topology(&topo) != 0 || (!quick && topo.total_cpus != threads)) {
        fprintf(stderr, "WS1 test requires an affinity mask with exactly %d usable CPUs.\n", threads);
        return 1;
    }
    if (quick) {
        if (check_quick(topo.cpus_sock0[0])) return 1;
        ozaki_blas_ctx_t *one = ozaki_blas_ctx_create(1, OZAKI_NUMA_SINGLE, 0, 0, 0, 18);
        if (!one) return 1;
        int failed = check_fixed_b(one);
        ozaki_blas_ctx_destroy(one);
        return failed != 0;
    }
    memcpy(cpus, topo.cpus_sock0, (size_t)topo.n_sock0 * sizeof(*cpus));
    memcpy(cpus + topo.n_sock0, topo.cpus_sock1, (size_t)topo.n_sock1 * sizeof(*cpus));
    ozaki_blas_ctx_t *ctx = ozaki_blas_ctx_create(threads, OZAKI_NUMA_DUAL, 0, 0, 0, OZAKI_MAX_MODULI);
    ozaki_amx_plan_t *plan = ozaki_amx_plan_create_pinned(threads, cpus, 1, 65, 97, 129, OZAKI_MAX_MODULI);
    int rc = 1;
    if (!ctx || !plan || ozaki_blas_ctx_num_threads(ctx) != threads ||
        ozaki_amx_plan_nthreads(plan) != threads) goto cleanup;
    ozaki_blas_ctx_set_dual_b_mode(ctx, OZAKI_DUAL_B_SPLIT);
    printf("WS1_TEST_META threads=%d fast_numa=%d+%d accu_pool=%d\n",
           threads, ozaki_blas_ctx_threads_sock0(ctx), ozaki_blas_ctx_threads_sock1(ctx), threads);
    for (int dist = REGULAR; dist <= ILL_CONDITIONED; ++dist) {
        /* The wide-spread matrix deliberately exercises quantization past the default fallback guard. */
        if (dist == WIDE_EXPONENTS && setenv("OZAKI_ILLCOND_FALLBACK", "0", 1) != 0) goto cleanup;
        if (check_gemm(ctx, plan, (distribution_t)dist) != 0 || unsetenv("OZAKI_ILLCOND_FALLBACK") != 0) goto cleanup;
    }
    if (check_accu_scales_api(plan) != 0 || check_dsyrk(ctx) != 0 || check_macro_row_tails() != 0 ||
        check_accu_edge(threads, cpus, 3, 5, 65537) != 0 ||
        check_accu_edge(threads, cpus, 3, 2051, 67) != 0 || check_accu_nonfinite(plan) != 0 ||
        check_complex_limit(ctx) != 0 || check_fixed_b(ctx) != 0) goto cleanup;
    rc = 0;

cleanup:
    if (plan) ozaki_amx_plan_destroy(plan);
    if (ctx) ozaki_blas_ctx_destroy(ctx);
    printf("WS1_CORRECTNESS_EXIT=%d\n", rc);
    return rc;
}
