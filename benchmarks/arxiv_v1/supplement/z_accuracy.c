/* Figure 5 distributions, complex NN. Accuracy only, no timing or autotuning. */
#define _GNU_SOURCE
#include "ozaki_zgemm.h"
#include "ozaki_amx.h"
#include <mkl.h>
#include <omp.h>
#include <dlfcn.h>
#include <fenv.h>
#include <inttypes.h>
#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <sched.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Exactly the SplitMix64 / Box-Muller generator from bench_accuracy_boundary.c. */
#include "distribution.inc"

typedef ozaki_complex64_t z64;
typedef __float128 quad;
extern quad sqrtq(quad); /* libquadmath */
typedef struct { quad re, im, norm; } reference_t;
enum { M = 128, N = 128, K = 16384, NT = 16 };
_Static_assert(sizeof(quad) == 16, "require IEEE binary128");

static void *alloc64(size_t n, size_t width) {
    void *p = aligned_alloc(64, n * width);
    if (!p) { perror("aligned_alloc"); exit(2); }
    return p;
}

static void check_image(void *symbol, const char *expected) {
    Dl_info lib;
    char path[PATH_MAX];
    if (!dladdr(symbol, &lib) || !realpath(lib.dli_fname, path)) exit(3);
    printf("LOAD path=%s expected=%s\n", path, expected);
    if (strcmp(path, expected) != 0) exit(4);
}

/* Keep the real panel's seeds for Re and use a distinct stream for Im. */
static void fill_z(z64 *a, int rows, int cols, double phi, uint64_t seed) {
    size_t n = (size_t)rows * cols;
    double *tmp = alloc64(n, sizeof(double));
    fill_matrix_dist(rows, cols, tmp, phi, seed);
    for (size_t i = 0; i < n; ++i) a[i].re = tmp[i];
    fill_matrix_dist(rows, cols, tmp, phi, seed ^ (UINT64_C(1) << 63));
    for (size_t i = 0; i < n; ++i) a[i].im = tmp[i];
    free(tmp);
}

/* Match the production test of nonzero exponents, separately per component. */
static int max_spread(const z64 *a, int outer, int step, int stride) {
    int peak = 0;
    for (int i = 0; i < outer; ++i) {
        int lo[2] = {INT_MAX, INT_MAX}, hi[2] = {INT_MIN, INT_MIN};
        for (int k = 0; k < K; ++k) {
            z64 x = a[i * step + k * stride];
            double part[2] = {x.re, x.im};
            for (int c = 0; c < 2; ++c) {
                if (!isfinite(part[c])) exit(5);
                if (part[c] == 0) continue;
                int e = ilogb(fabs(part[c]));
                if (e < lo[c]) lo[c] = e;
                if (e > hi[c]) hi[c] = e;
            }
        }
        for (int c = 0; c < 2; ++c)
            if (lo[c] != INT_MAX && hi[c] - lo[c] > peak) peak = hi[c] - lo[c];
    }
    return peak;
}

static void reference(const z64 *a, const z64 *b, reference_t *q) {
    quad *ma = alloc64(M * K, sizeof(quad));
    quad *mb = alloc64(N * K, sizeof(quad));
    z64 *bt = alloc64(N * K, sizeof(z64));
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < M * K; ++i) {
        quad u = a[i].re, v = a[i].im;
        ma[i] = sqrtq(u * u + v * v);
    }
    #pragma omp parallel for schedule(static)
    for (int j = 0; j < N; ++j) {
        for (int k = 0; k < K; ++k) {
            z64 z = b[k * N + j];
            bt[j * K + k] = z;
            quad u = z.re, v = z.im;
            mb[j * K + k] = sqrtq(u * u + v * v);
        }
    }
    #pragma omp parallel for schedule(static)
    for (int ij = 0; ij < M * N; ++ij) {
        int i = ij / N, j = ij % N;
        quad re = 0, im = 0, norm = 0;
        for (int k = 0; k < K; ++k) {
            z64 x = a[i * K + k], y = bt[j * K + k];
            re += (quad)x.re * y.re - (quad)x.im * y.im;
            im += (quad)x.re * y.im + (quad)x.im * y.re;
            norm += ma[i * K + k] * mb[j * K + k];
        }
        q[ij] = (reference_t){re, im, norm};
    }
    free(bt);
    free(mb);
    free(ma);
}

static void report(const char *method, int s, const z64 *c, const reference_t *ref,
                   const z64 *a, const z64 *b, const z64 *copy_a, const z64 *copy_b) {
    if (memcmp(a, copy_a, sizeof(z64) * M * K) || memcmp(b, copy_b, sizeof(z64) * K * N))
        { fprintf(stderr, "Input changed during %s\n", method); exit(6); }
    quad e2 = 0, r2 = 0, worst = 0, scaled = 0, rel = 0;
    int imax = 0, smax = 0;
    for (int i = 0; i < M * N; ++i) {
        if (!isfinite(c[i].re) || !isfinite(c[i].im)) exit(7);
        quad dr = (quad)c[i].re - ref[i].re, di = (quad)c[i].im - ref[i].im;
        quad err = dr * dr + di * di;
        quad mag = ref[i].re * ref[i].re + ref[i].im * ref[i].im;
        if (!(ref[i].norm > 0 && mag > 0)) exit(7);
        quad ab2 = err / (ref[i].norm * ref[i].norm);
        if (ab2 > scaled) { scaled = ab2; smax = i; }
        if (err > worst) { worst = err; imax = i; }
        if (err / mag > rel) rel = err / mag;
        e2 += err;
        r2 += mag;
    }
    printf("ZACC_ROW method=%s s=%d entries=%d inputs_unchanged=1 "
           "frob_rel_err=%.17g max_rel_ab=%.17g max_abs=%.17g "
           "frob_abs=%.17g max_rel_c=%.17g max_abs_ij=%d,%d max_scaled_ij=%d,%d\n",
           method, s, M * N, (double)sqrtq(e2/r2), (double)sqrtq(scaled), (double)sqrtq(worst),
           (double)sqrtq(e2), (double)sqrtq(rel), imax/N, imax%N, smax/N, smax%N);
    fflush(stdout);
}

int main(int argc, char **argv) {
    if (argc != 3 || fegetround() != FE_TONEAREST || ozaki_amx_request_perm()) return 1;
    check_image((void *)ozaki_blas_zgemm, argv[1]);
    check_image((void *)cblas_zgemm, argv[2]);
    volatile quad one = 1;
    if ((one + (quad)0x1p-112 - one) != (quad)0x1p-112 || (one + (quad)0x1p-113) != one)
        return 2;
    /* Save the taskset mask before oneMKL/libiomp pins the primary thread. */
    cpu_set_t mask;
    int cpu[NT], used = 0;
    if (sched_getaffinity(0, sizeof(mask), &mask) || CPU_COUNT(&mask) != NT) return 5;
    for (int i = 0; i < CPU_SETSIZE && used < NT; ++i)
        if (CPU_ISSET(i, &mask)) cpu[used++] = i;
    if (used != NT) return 5;
    char version[256];
    mkl_get_version_string(version, sizeof(version));
    printf("VENDOR %s\n", version);
    mkl_set_dynamic(0);
    mkl_set_num_threads(NT);
    omp_set_dynamic(0);
    omp_set_num_threads(NT);
    printf("ZACC_REF format=__float128 significand=113 M=%d N=%d K=%d threads=%d "
           "op=NN alpha=1 beta=0 real_seed=figure5 imag_seed_xor=8000000000000000\n", M,N,K,NT);
    printf("ZACC_METRICS frob_rel_err=normF(error)/normF(reference) "
           "max_rel_ab=max(abs(error)/(abs(A)@abs(B))) "
           "max_abs=max(abs(error)) max_rel_c=max(abs(error)/abs(reference))\n");
    const struct { int index; double phi; } dist[] = {{0,0}, {1,0.5}, {3,2}, {5,4}};
    const z64 alpha = {1,0}, beta = {0,0};
    z64 *a = alloc64(M*K, sizeof(z64)), *b = alloc64(K*N, sizeof(z64));
    z64 *copy_a = alloc64(M*K, sizeof(z64)), *copy_b = alloc64(K*N, sizeof(z64));
    z64 *c = alloc64(M*N, sizeof(z64));
    reference_t *q = alloc64(M*N, sizeof(reference_t));
    for (size_t d = 0; d < sizeof(dist)/sizeof(dist[0]); ++d) {
        uint64_t index = (uint64_t)dist[d].index << 20;
        uint64_t sa = UINT64_C(0x2026000100000000) + index + K * 131u;
        uint64_t sb = UINT64_C(0x2026000200000000) + index + K * 257u;
        double phi = dist[d].phi;
        fill_z(a, M, K, phi, sa);
        fill_z(b, K, N, phi, sb);
        memcpy(copy_a, a, M*K*sizeof(z64));
        memcpy(copy_b, b, K*N*sizeof(z64));
        int da = max_spread(a, M, K, 1), db = max_spread(b, N, 1, N);
        /* This is an algorithm-accuracy test. Do not measure the raw FP64
         * fallback in place of 2M when the 36-bit guard would reject inputs. */
        int bypass = da >= 36 || db >= 36;
        if (setenv("OZAKI_MAX_ROW_SPREAD", bypass ? "0" : "36", 1)) return 4;
        int limit = ozaki_amx_illcond_spread_threshold();
        if (limit != (bypass ? 0 : 36)) return 4;
        printf("ZACC_INPUT dist=%s phi=%.1f seed_a=%016" PRIx64 " seed_b=%016" PRIx64
               " max_spread_a=%d max_spread_b=%d threshold=%d guard_bypassed=%d\n",
               phi ? "lognormal" : "uniform", phi, sa, sb, da, db, limit, bypass);
        fflush(stdout);
        reference(a, b, q);
        memset(c, 0, sizeof(z64)*M*N);
        cblas_zgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, M, N, K, &alpha, a, K, b, N, &beta, c, N);
        report("oneMKL", 0, c, q, a, b, copy_a, copy_b);
        for (int s = 17; s <= 18; ++s) {
            ozaki_blas_ctx_t *ctx = ozaki_blas_ctx_create_explicit(NT, cpu, 0, NULL, 0, 0, 0, s);
            if (!ctx || ozaki_blas_ctx_num_threads(ctx) != NT) return 5;
            ozaki_zgemm_options_t opt;
            ozaki_zgemm_options_init(&opt);
            opt.algo = OZAKI_ZGEMM_ALGO_2M;
            opt.s = s;
            ozaki_zgemm_info_t info = {0};
            memset(c, 0, sizeof(z64)*M*N);
            ozaki_amx_reset_fallback_count();
            int rc = ozaki_blas_zgemm(ctx, OZAKI_ROW_MAJOR, OZAKI_CBLAS_NO_TRANS,
                    OZAKI_CBLAS_NO_TRANS, M, N, K, alpha, a, K, b, N, beta, c, N, &opt, &info);
            printf("ZACC_PATH s=%d rc=%d algo=%d actual_s=%d imbalance=%d fallback=%" PRIu64 "\n",
                   s, rc, info.actual_algo, info.actual_s, info.fell_back_imbalance, ozaki_amx_fallback_count());
            if (rc || info.actual_algo != opt.algo || info.actual_s != s ||
                info.fell_back_imbalance || ozaki_amx_fallback_count() || !(info.amx_ms > 0)) return 8;
            report("2M", s, c, q, a, b, copy_a, copy_b);
            ozaki_blas_ctx_destroy(ctx);
        }
    }
    free(q); free(c); free(copy_b); free(copy_a); free(b); free(a);
    return 0;
}
