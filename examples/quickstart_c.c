/*
 * Minimal C11 quickstart for the Intel-AMX-Ozaki-FP64 NUMA BLAS API.
 *
 * Demonstrates:
 *   1. Creating a reusable NUMA-aware context (`ozaki_blas_ctx_create`)
 *   2. Executing FP64 DGEMM with explicit s=16 and adaptive s=0 (`ozaki_numa_dgemm_ex`)
 *   3. Stationary Prepack-B reuse (`ozaki_numa_prepack_b` + `ozaki_numa_dgemm_prepacked_b`)
 *   4. Checking numerical residuals against a long-double reference and bit-exact reuse
 *   5. Trimming workspace and destroying the context cleanly
 *
 * Build & run (from repository root after `make all`):
 *   cc -std=gnu11 -O3 -Wall -Wextra -Isrc examples/quickstart_c.c \
 *      -Lbuild -lozaki_core -Wl,-rpath,'$ORIGIN/../build' -lm -pthread -o build/quickstart_c
 *   ./build/quickstart_c
 */

#include "ozaki_blas.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint64_t splitmix64(uint64_t *state) {
    uint64_t z = (*state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static double rand_unit(uint64_t *state) {
    /* Deterministic uniform double in [-1.0, 1.0) */
    uint64_t r = splitmix64(state) >> 11;
    return (double)r * (2.0 / 9007199254740992.0) - 1.0;
}

static void ref_dgemm_ld(int M, int N, int K,
                         double alpha, const double *A, int lda,
                         const double *B, int ldb,
                         double beta, const double *C0, int ldc,
                         double *C_ref) {
    for (int i = 0; i < M; ++i) {
        for (int j = 0; j < N; ++j) {
            long double acc = 0.0L;
            for (int k = 0; k < K; ++k) {
                acc += (long double)A[(size_t)i * (size_t)lda + (size_t)k] *
                       (long double)B[(size_t)k * (size_t)ldb + (size_t)j];
            }
            long double c_val = (long double)alpha * acc +
                                (long double)beta * (long double)C0[(size_t)i * (size_t)ldc + (size_t)j];
            C_ref[(size_t)i * (size_t)ldc + (size_t)j] = (double)c_val;
        }
    }
}

static double rel_frob_err(size_t count, const double *got, const double *ref) {
    long double err_sq = 0.0L;
    long double ref_sq = 0.0L;
    for (size_t i = 0; i < count; ++i) {
        if (!isfinite(got[i])) {
            return INFINITY;
        }
        long double d = (long double)got[i] - (long double)ref[i];
        err_sq += d * d;
        ref_sq += (long double)ref[i] * (long double)ref[i];
    }
    if (ref_sq == 0.0L) {
        return sqrt((double)err_sq);
    }
    return sqrt((double)(err_sq / ref_sq));
}

int main(void) {
    const int M = 128;
    const int N = 128;
    const int K = 128;
    const double alpha = 1.25;
    const double beta = -0.5;
    const size_t n_a = (size_t)M * (size_t)K;
    const size_t n_b = (size_t)K * (size_t)N;
    const size_t n_c = (size_t)M * (size_t)N;

    int exit_code = 1;
    double *A = NULL;
    double *B = NULL;
    double *C0 = NULL;
    double *C_s16 = NULL;
    double *C_s0 = NULL;
    double *C_pre = NULL;
    double *C_ref = NULL;
    ozaki_blas_ctx_t *ctx = NULL;

    A = (double *)malloc(n_a * sizeof(double));
    B = (double *)malloc(n_b * sizeof(double));
    C0 = (double *)malloc(n_c * sizeof(double));
    C_s16 = (double *)malloc(n_c * sizeof(double));
    C_s0 = (double *)malloc(n_c * sizeof(double));
    C_pre = (double *)malloc(n_c * sizeof(double));
    C_ref = (double *)malloc(n_c * sizeof(double));
    if (!A || !B || !C0 || !C_s16 || !C_s0 || !C_pre || !C_ref) {
        fprintf(stderr, "ERROR: memory allocation failed\n");
        goto cleanup;
    }

    uint64_t rng = 0x20261208ULL;
    for (size_t i = 0; i < n_a; ++i) A[i] = rand_unit(&rng);
    for (size_t i = 0; i < n_b; ++i) B[i] = rand_unit(&rng);
    for (size_t i = 0; i < n_c; ++i) C0[i] = rand_unit(&rng);

    ref_dgemm_ld(M, N, K, alpha, A, K, B, N, beta, C0, N, C_ref);

    if (ozaki_amx_request_perm() != 0) {
        fprintf(stderr, "ERROR: ozaki_amx_request_perm() failed (AMX-INT8 Linux kernel support required)\n");
        goto cleanup;
    }

    ctx = ozaki_blas_ctx_create(0, OZAKI_NUMA_AUTO, 0, 0, 0, 16);
    if (!ctx) {
        fprintf(stderr, "ERROR: ozaki_blas_ctx_create() returned NULL\n");
        goto cleanup;
    }

    printf("Context: %d threads across %d socket(s) (S0=%d, S1=%d)\n",
           ozaki_blas_ctx_num_threads(ctx),
           ozaki_blas_ctx_num_sockets(ctx),
           ozaki_blas_ctx_threads_sock0(ctx),
           ozaki_blas_ctx_threads_sock1(ctx));

    /* 1. Explicit s=16 FP64 DGEMM */
    memcpy(C_s16, C0, n_c * sizeof(double));
    ozaki_amx_profile_t prof_s16;
    if (ozaki_numa_dgemm_ex(ctx, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                            M, N, K, alpha, A, K, B, N, beta, C_s16, N,
                            16, NULL, &prof_s16) != 0) {
        fprintf(stderr, "ERROR: ozaki_numa_dgemm_ex(s=16) failed\n");
        goto cleanup;
    }
    double err_s16 = rel_frob_err(n_c, C_s16, C_ref);
    printf("[1/3] ozaki_numa_dgemm_ex(s=16): rel_frob=%.3e, total=%.3f ms\n",
           err_s16, prof_s16.total_ms);
    if (!(err_s16 < 1e-13)) {
        fprintf(stderr, "ERROR: s=16 residual %.3e exceeds 1e-13\n", err_s16);
        goto cleanup;
    }

    /* 2. Adaptive s=0 FP64 DGEMM */
    memcpy(C_s0, C0, n_c * sizeof(double));
    ozaki_amx_profile_t prof_s0;
    if (ozaki_numa_dgemm_ex(ctx, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                            M, N, K, alpha, A, K, B, N, beta, C_s0, N,
                            0, NULL, &prof_s0) != 0) {
        fprintf(stderr, "ERROR: ozaki_numa_dgemm_ex(s=0) failed\n");
        goto cleanup;
    }
    double err_s0 = rel_frob_err(n_c, C_s0, C_ref);
    printf("[2/3] ozaki_numa_dgemm_ex(s=0):  rel_frob=%.3e, total=%.3f ms\n",
           err_s0, prof_s0.total_ms);
    if (!(err_s0 < 1e-12)) {
        fprintf(stderr, "ERROR: s=0 residual %.3e exceeds 1e-12\n", err_s0);
        goto cleanup;
    }

    /* 3. Stationary Prepack-B reuse (bitwise identical to cold s=16) */
    if (ozaki_numa_prepack_b(ctx, OZAKI_NO_TRANS, K, N, B, N, 16, NULL) != 0) {
        fprintf(stderr, "ERROR: ozaki_numa_prepack_b() failed\n");
        goto cleanup;
    }
    memcpy(C_pre, C0, n_c * sizeof(double));
    ozaki_amx_profile_t prof_pre;
    if (ozaki_numa_dgemm_prepacked_b(ctx, OZAKI_NO_TRANS,
                                     M, N, K, alpha, A, K, beta, C_pre, N,
                                     16, NULL, &prof_pre) != 0) {
        fprintf(stderr, "ERROR: ozaki_numa_dgemm_prepacked_b() failed\n");
        goto cleanup;
    }
    if (memcmp(C_s16, C_pre, n_c * sizeof(double)) != 0) {
        fprintf(stderr, "ERROR: prepacked-B output differs bitwise from cold s=16 DGEMM\n");
        goto cleanup;
    }
    printf("[3/3] prepack_b reuse:           0 bit diffs vs cold s=16, total=%.3f ms\n",
           prof_pre.total_ms);

    ozaki_blas_ctx_trim(ctx);
    printf("ALL C QUICKSTART CHECKS PASSED.\n");
    exit_code = 0;

cleanup:
    if (ctx) ozaki_blas_ctx_destroy(ctx);
    free(C_ref);
    free(C_pre);
    free(C_s0);
    free(C_s16);
    free(C0);
    free(B);
    free(A);
    return exit_code;
}
