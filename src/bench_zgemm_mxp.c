#define _GNU_SOURCE

#if defined(BENCH_PRELOAD_STANDALONE) || defined(BENCH_PRELOAD_ZGEMM_STANDALONE)
#include "bench_preload.inc"
#else

/* ============================================================================
 * Phase 3.5 Fair Benchmark Suite: ZGEMM 2M/4M & Three-Stage LU / Cholesky
 * ============================================================================ */

#include "bench_client.h"
#include "ozaki_blas.h"
#include "ozaki_mxp.h"
#include "ozaki_zgemm.h"
#if __has_include("ozaki_mxp_internal.h")
#include "ozaki_mxp_internal.h"
#define HAVE_MXP_STAGE_TRACE 1
#endif

#include <dlfcn.h>
#include <mkl.h>
#if __has_include("ozaki_bf16_amx.h") && !defined(BENCH_MXP_NATIVE_ONLY)
#include "ozaki_bf16_amx.h"
#include <fenv.h>
#include <float.h>
#include <immintrin.h>
#define HAVE_BF16_PROBE 1
#endif

typedef int  (*kmp_get_bt_t)(void);
typedef void (*kmp_set_bt_t)(int);

static void set_kmp_bt(int bt) {
    void *sym = dlsym(RTLD_DEFAULT, "kmp_set_blocktime");
    if (sym) {
        kmp_set_bt_t fn = NULL;
        memcpy(&fn, &sym, sizeof(fn));
        fn(bt);
    }
}

static double c64_frob_rel_diff(const ozaki_complex64_t *got, const ozaki_complex64_t *ref, size_t n) {
    double esq = 0.0, rsq = 0.0;
    for (size_t i = 0; i < n; ++i) {
        double dr = got[i].re - ref[i].re;
        double di = got[i].im - ref[i].im;
        esq += dr * dr + di * di;
        rsq += ref[i].re * ref[i].re + ref[i].im * ref[i].im;
    }
    return (rsq > 0.0) ? sqrt(esq / rsq) : sqrt(esq);
}

static void fill_diag_dom_gen_f64(int N, double *A, uint64_t seed) {
    audit_fill_rand_f64(A, (size_t)N * (size_t)N, seed);
    for (int i = 0; i < N; ++i) {
        A[(size_t)i * (size_t)N + (size_t)i] += (double)N;
    }
}

static void fill_pivoted_gen_f64(int N, double *A, uint64_t seed) {
    audit_fill_rand_f64(A, (size_t)N * (size_t)N, seed);
    /* A cyclic row permutation moves dominant pivots across panel boundaries. */
    for (int j = 0; j < N; ++j) {
        const int i = (j + N / 2) % N;
        A[(size_t)j * N + i] += (double)N;
    }
}

static void fill_diag_dom_spd_f64(int N, double *A, uint64_t seed) {
    audit_fill_rand_f64(A, (size_t)N * (size_t)N, seed);
    for (int j = 0; j < N; ++j) A[(size_t)j * N + j] = (double)(N + 1);
    enum { BLOCK = 32 };
    /* Visit each transpose pair once, preserving the original random stream. */
    for (int jb = 0; jb < N; jb += BLOCK) {
        const int j_end = jb + BLOCK < N ? jb + BLOCK : N;
        for (int ib = jb; ib < N; ib += BLOCK) {
            const int i_end = ib + BLOCK < N ? ib + BLOCK : N;
            for (int j = jb; j < j_end; ++j) {
                const int i_start = j + 1 > ib ? j + 1 : ib;
                for (int i = i_start; i < i_end; ++i) {
                    const double v = 0.5 * (A[(size_t)j * N + i] + A[(size_t)i * N + j]);
                    A[(size_t)j * N + i] = v;
                    A[(size_t)i * N + j] = v;
                }
            }
        }
    }
}

/* ============================================================================
 * Phase 40 E3: O(N^2) Householder kappa Matrix Generators (ported from test_zgemm_mxp.c,
 * accelerated via MKL Level-2 BLAS dgemv/dger with identical mathematical reflections)
 * ============================================================================ */

static uint64_t g_kappa_rng = 1ULL;

static double kappa_rand_u(void) {
    uint64_t x = g_kappa_rng;
    x ^= x >> 12; x ^= x << 25; x ^= x >> 27;
    g_kappa_rng = x;
    return ((double)((x * 0x2545F4914F6CDD1DULL) >> 11) * (1.0 / 9007199254740992.0)) * 2.0 - 1.0;
}

static double kappa_rand_n(void) {
    double s = 0.0;
    for (int k = 0; k < 6; ++k) s += kappa_rand_u();
    return s;
}

static void kappa_make_unit_vec(int N, double *v) {
    double nrm2 = 0.0;
    for (int i = 0; i < N; ++i) {
        v[i] = kappa_rand_n();
        nrm2 += v[i] * v[i];
    }
    double inv = 1.0 / sqrt(nrm2);
    for (int i = 0; i < N; ++i) v[i] *= inv;
}

static void kappa_householder_left(int N, double *A, const double *v, double *w) {
    cblas_dgemv(CblasColMajor, CblasTrans, N, N, 1.0, A, N, v, 1, 0.0, w, 1);
    cblas_dger(CblasColMajor, N, N, -2.0, v, 1, w, 1, A, N);
}

static void kappa_householder_right(int N, double *A, const double *v, double *w) {
    cblas_dgemv(CblasColMajor, CblasNoTrans, N, N, 1.0, A, N, v, 1, 0.0, w, 1);
    cblas_dger(CblasColMajor, N, N, -2.0, w, 1, v, 1, A, N);
}

static void make_kappa(int is_chol, int N, double *A, double log10_kappa, uint64_t seed,
                       double *v, double *w) {
    g_kappa_rng = seed;
    memset(A, 0, (size_t)N * (size_t)N * sizeof(double));
    for (int i = 0; i < N; ++i) {
        double t = (N > 1) ? ((double)i / (double)(N - 1)) : 0.0;
        A[(size_t)i * (size_t)N + (size_t)i] = pow(10.0, -log10_kappa * t);
    }
    for (int r = 0; r < 8; ++r) {
        kappa_make_unit_vec(N, v);
        kappa_householder_left(N, A, v, w);
        if (!is_chol) kappa_make_unit_vec(N, v);
        kappa_householder_right(N, A, v, w);
    }
    if (!is_chol) return;
    for (int j = 0; j < N; ++j) {
        for (int i = j + 1; i < N; ++i) {
            double sym = 0.5 * (A[(size_t)j * (size_t)N + (size_t)i] +
                                A[(size_t)i * (size_t)N + (size_t)j]);
            A[(size_t)j * (size_t)N + (size_t)i] = sym;
            A[(size_t)i * (size_t)N + (size_t)j] = sym;
        }
    }
}

/* Keep the first run nearest the median, including an even-count tie. */
static int representative_trial(const double *times, int n, double median) {
    int best = 0;
    for (int i = 1; i < n; ++i)
        if (fabs(times[i] - median) < fabs(times[best] - median)) best = i;
    return best;
}

static int run_bench_zgemm(ozaki_blas_ctx_t *ctx, const audit_cpu_topo_t *topo,
                           int threads, audit_mem_policy_t mem,
                           const int *sizes, int nsizes, int warmup, int iters,
                           const char *tag) {
    printf("\n## ZGEMM Benchmark (tag=%s threads=%d topo=%d+%d mem=%s)\n\n",
           tag, threads, ozaki_blas_ctx_threads_sock0(ctx), ozaki_blas_ctx_threads_sock1(ctx),
           audit_mem_policy_str(mem));

    for (int si = 0; si < nsizes; ++si) {
        int N = sizes[si];
        size_t nn = (size_t)N * (size_t)N;
        double ops = 8.0 * (double)N * (double)N * (double)N;

        audit_matrix_buf_t A = {0}, B = {0}, C_mkl = {0}, C_oz = {0};
        int failed = 1;
        if (audit_alloc_matrix(&A, nn * 2u, mem, topo) != 0 ||
            audit_alloc_matrix(&B, nn * 2u, mem, topo) != 0 ||
            audit_alloc_matrix(&C_mkl, nn * 2u, mem, topo) != 0 ||
            audit_alloc_matrix(&C_oz, nn * 2u, mem, topo) != 0) {
            fprintf(stderr, "ERROR: ZGEMM alloc failed N=%d\n", N);
            goto release_z;
        }
        audit_fill_rand_f64(A.data, nn * 2u, 0x123456789ABCDEF0ULL);
        audit_fill_rand_f64(B.data, nn * 2u, 0xFEDCBA9876543210ULL);
        memset(C_mkl.data, 0, nn * 2u * sizeof(double));
        memset(C_oz.data,  0, nn * 2u * sizeof(double));

        ozaki_complex64_t alpha = {1.0, 0.0}, beta = {0.0, 0.0};

        /* 1. oneMKL cblas_zgemm baseline (tuned KMP_BLOCKTIME=200) */
        mkl_set_dynamic(0);
        mkl_set_num_threads(threads);
        set_kmp_bt(200);
        double mkl_t[32];
        int nit = (iters > 32) ? 32 : iters;
        for (int r = 0; r < warmup + nit; ++r) {
            double t0 = audit_now_ms();
            cblas_zgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, N, N, N,
                        &alpha, A.data, N, B.data, N, &beta, C_mkl.data, N);
            double dt = audit_now_ms() - t0;
            if (r >= warmup) mkl_t[r - warmup] = dt;
        }
        audit_stats_t smkl = audit_compute_stats(mkl_t, nit);
        if (!(smkl.median_ms > 0.0)) goto release_z;
        double mkl_tf = ops / (smkl.median_ms * 1e9);

        printf("ZGEMM_ROW tag=%s threads=%d topo=%d+%d mem=%s N=%d engine=mkl_zgemm "
               "algo=FP64 s=0 med_ms=%.2f min_ms=%.2f tflops=%.3f vs_mkl=1.000x "
               "enc_a_ms=0.00 scb_ms=0.00 enc_b_ms=0.00 amx_ms=0.00 crt_ms=0.00 amx_tops=0.00 frob_diff=0.00e+00\n",
               tag, threads, ozaki_blas_ctx_threads_sock0(ctx), ozaki_blas_ctx_threads_sock1(ctx),
               audit_mem_policy_str(mem), N, smkl.median_ms, smkl.min_ms, mkl_tf);
        fflush(stdout);

        /* Put MKL threads to sleep immediately so Ozaki AMX runs with 0% OpenMP spin interference */
        set_kmp_bt(0);
        struct timespec pause_ts = {0, 20000000L}; /* 20 ms settle */
        nanosleep(&pause_ts, NULL);

        const struct { const char *name; int algo; int s; } zmodes[] = {
            {"ozaki_2m_s17", OZAKI_ZGEMM_ALGO_2M, 17},
            {"ozaki_2m_s18", OZAKI_ZGEMM_ALGO_2M, 18},
            {"ozaki_4m_s16", OZAKI_ZGEMM_ALGO_4M, 16},
        };
        for (int mi = 0; mi < 3; ++mi) {
            ozaki_zgemm_options_t zopts;
            ozaki_zgemm_options_init(&zopts);
            zopts.algo = zmodes[mi].algo;
            zopts.s    = zmodes[mi].s;

            double oz_t[32];
            ozaki_zgemm_info_t infos[32];
            for (int r = 0; r < warmup + nit; ++r) {
                ozaki_zgemm_info_t zi;
                memset(&zi, 0, sizeof(zi));
                double t0 = audit_now_ms();
                int rc = ozaki_blas_zgemm(ctx, OZAKI_ROW_MAJOR, OZAKI_CBLAS_NO_TRANS, OZAKI_CBLAS_NO_TRANS,
                                          N, N, N, alpha,
                                          (const ozaki_complex64_t *)A.data, N,
                                          (const ozaki_complex64_t *)B.data, N,
                                          beta, (ozaki_complex64_t *)C_oz.data, N,
                                          &zopts, &zi);
                double dt = audit_now_ms() - t0;
                if (rc != 0) {
                    fprintf(stderr, "ERROR: ozaki_blas_zgemm %s N=%d failed rc=%d\n", zmodes[mi].name, N, rc);
                    goto release_z;
                }
                if (r >= warmup) {
                    oz_t[r - warmup] = dt;
                    infos[r - warmup] = zi;
                }
            }
            audit_stats_t soz = audit_compute_stats(oz_t, nit);
            if (!(soz.median_ms > 0.0)) goto release_z;
            ozaki_zgemm_info_t zi = infos[representative_trial(oz_t, nit, soz.median_ms)];
            double oz_tf = ops / (soz.median_ms * 1e9);
            double fd = c64_frob_rel_diff((const ozaki_complex64_t *)C_oz.data,
                                          (const ozaki_complex64_t *)C_mkl.data, nn);

            printf("ZGEMM_ROW tag=%s threads=%d topo=%d+%d mem=%s N=%d engine=%s "
                   "algo=%s s=%d med_ms=%.2f min_ms=%.2f tflops=%.3f vs_mkl=%.3fx "
                   "enc_a_ms=%.2f scb_ms=%.2f enc_b_ms=%.2f amx_ms=%.2f crt_ms=%.2f amx_tops=%.2f frob_diff=%.2e\n",
                   tag, threads, ozaki_blas_ctx_threads_sock0(ctx), ozaki_blas_ctx_threads_sock1(ctx),
                   audit_mem_policy_str(mem), N, zmodes[mi].name,
                   (zi.actual_algo == OZAKI_ZGEMM_ALGO_4M) ? "4M" : "2M", zi.actual_s,
                   soz.median_ms, soz.min_ms, oz_tf, oz_tf / mkl_tf,
                   zi.enc_a_ms, zi.scale_b_ms, zi.enc_b_ms, zi.amx_ms, zi.crt_ms, zi.amx_tops, fd);
            fflush(stdout);
            if (isnan(fd) || fd >= 1e-14) {
                fprintf(stderr, "ERROR: ZGEMM %s N=%d accuracy failed (frob_diff=%.3e)\n",
                        zmodes[mi].name, N, fd);
                goto release_z;
            }
        }

        failed = 0;
release_z:
        audit_free_matrix(&A); audit_free_matrix(&B);
        audit_free_matrix(&C_mkl); audit_free_matrix(&C_oz);
        if (failed) return 1;
    }
    return 0;
}

static double vector_inf_norm(int n, const double *v) {
    double norm = 0.0;
    for (int i = 0; i < n; ++i) {
        if (!isfinite(v[i])) return INFINITY;
        norm = fmax(norm, fabs(v[i]));
    }
    return norm;
}

static int check_solver_residual(int is_chol, int n, int nrhs, const double *a, double anorm,
                                 const double *x, const double *b, double *r,
                                 const char *mode, int repeat, double *netlib_out) {
    long double worst_plan = 0.0L, worst_netlib = 0.0L;
    double norm_r = 0.0, norm_x = 0.0, norm_b = 0.0;
    const long double eps_n = 0x1p-53L * n;
    if (!isfinite(anorm) || anorm <= 0.0) return -1;
    for (int rhs = 0; rhs < nrhs; ++rhs) {
        const double *xc = x + (size_t)rhs * n;
        const double *bc = b + (size_t)rhs * n;
        memcpy(r, bc, (size_t)n * sizeof(*r));
        if (is_chol) {
            cblas_dsymv(CblasColMajor, CblasLower, n, -1.0, a, n, xc, 1, 1.0, r, 1);
        } else {
            cblas_dgemv(CblasColMajor, CblasNoTrans, n, n, -1.0, a, n, xc, 1, 1.0, r, 1);
        }
        const double nx = vector_inf_norm(n, xc);
        const double nb = vector_inf_norm(n, bc);
        const double nr = vector_inf_norm(n, r);
        if (!isfinite(nx) || !isfinite(nb) || !isfinite(nr)) return -1;
        const long double scale = (long double)anorm * nx;
        const long double plan = nr == 0.0 ? 0.0L : (scale > 0.0L ? nr / (scale * eps_n) : INFINITY);
        const long double netlib = nr == 0.0 ? 0.0L : (scale + nb > 0.0L ? nr / ((scale + nb) * eps_n) : INFINITY);
        if (plan >= worst_plan) {
            worst_plan = plan;
            norm_x = nx;
            norm_b = nb;
            norm_r = nr;
        }
        worst_netlib = fmaxl(worst_netlib, netlib);
    }
    if (netlib_out) *netlib_out = (double)worst_netlib;
    printf("WS2_RESIDUAL solver=%s N=%d mode=%s repeat=%d epsilon=0x1p-53 "
           "nA=%.17e nx=%.17e nb=%.17e nr=%.17e r_plan=%.9Le r_netlib=%.9Le\n",
           is_chol ? "CHOL" : "LU", n, mode, repeat, anorm, norm_x, norm_b, norm_r,
           worst_plan, worst_netlib);
    fflush(stdout);
    return isfinite(worst_plan) && isfinite(worst_netlib) && worst_plan < 16.0L ? 0 : -1;
}

enum { SOLVER_HYBRID_STAGES = 4 };

/* Allocate once per size. The condition sweep and the ordinary solver
 * pass share input restoration, timing and trial selection. */
typedef struct {
    ozaki_blas_ctx_t *ctx;
    const char *tag, *policy;
    int n, nrhs, threads, nt0, nt1, warmup, nit, is_chol, nb_override;
    double *a, *a_mkl, *b, *work, *x, *residual;
    lapack_int *ipiv;
    double norm_a, flops;
    int *sweep_failed;
} solver_case_t;

/* Copy outside the timer for both MKL variants. The mixed variant puts
 * the solution in X, while the FP64 driver overwrites the right-hand side. */
static int measure_mkl(const solver_case_t *w, double lk, int mixed, double *median) {
    const int N = w->n, nrhs = w->nrhs, is_chol = w->is_chol;
    const char *sname = is_chol ? "CHOL" : "LU";
    size_t rhs = (size_t)N * nrhs * sizeof(double);
    double times[16], error = 0.0;
    lapack_int ds_iter = 0, ds_info = 0;
    for (int r = 0; r < w->warmup + w->nit; ++r) {
        double copy_start = audit_now_ms();
        memcpy(w->a_mkl, w->a, (size_t)N * N * sizeof(double));
        memcpy(w->work, w->b, rhs);
        if (mixed) memset(w->x, 0, rhs);
        double copy_ms = audit_now_ms() - copy_start;
        MKL_INT n = N, count = nrhs, info = 0;
        char lower = 'L';
        double t0 = audit_now_ms();
        if (mixed) {
            ds_info = is_chol
                ? LAPACKE_dsposv(LAPACK_COL_MAJOR, lower, n, count, w->a_mkl, n, w->work, n, w->x, n, &ds_iter)
                : LAPACKE_dsgesv(LAPACK_COL_MAJOR, n, count, w->a_mkl, n, w->ipiv, w->work, n, w->x, n, &ds_iter);
        } else if (is_chol) {
            dposv_(&lower, &n, &count, w->a_mkl, &n, w->work, &n, &info);
        } else {
            dgesv_(&n, &count, w->a_mkl, &n, w->ipiv, w->work, &n, &info);
        }
        double dt = audit_now_ms() - t0;
        if (info != 0) {
            fprintf(stderr, "ERROR: MKL %s failed info=%d N=%d log10_kappa=%.0f\n", sname, (int)info, N, lk);
            return 1;
        }
        if (ds_info != 0) break;
        if (w->residual) {
            printf("WS2_MKL_COPY solver=%s N=%d repeat=%d measured=%d copy_ms=%.6f\n",
                   sname, N, r + 1, r >= w->warmup, copy_ms);
            if (check_solver_residual(is_chol, N, nrhs, w->a, w->norm_a, w->work, w->b, w->residual,
                                      "mkl_fp64", r + 1, &error)) return 1;
        }
        if (r >= w->warmup) times[r - w->warmup] = dt;
    }
    if (ds_info != 0) {
        if (lk) {
            printf("KAPPA_ROW solver=%s tag=%s N=%d kappa=1e%.0f engine=%s "
                   "stage=0 esc12=0 esc23=0 reason=%d med_ms=0.00 min_ms=0.00 eff_tf=0.000 "
                   "vs_fp64=0.000x vs_ds=0.000x s1_fac_ms=0.00 s1_kry_ms=0.00 s2_ms=0.00 s3_ms=0.00 "
                   "iters=%d hpl_err=nan\n",
                   sname, w->tag, N, lk, is_chol ? "mkl_dsposv" : "mkl_dsgesv",
                   (int)ds_info, (int)ds_iter);
            fflush(stdout);
        }
        return 0; /* The optional mixed reference did not converge. */
    }
    if (!w->residual) {
        const double *x = mixed ? w->x : w->work;
        error = is_chol ? ozaki_mxp_hpl_error_sym_lower(N, nrhs, w->a, N, x, N, w->b, N)
                        : ozaki_mxp_hpl_error_general(N, nrhs, w->a, N, x, N, w->b, N);
    }
    audit_stats_t stats = audit_compute_stats(times, w->nit);
    if (!(stats.median_ms > 0.0)) return 1;
    median[mixed] = stats.median_ms;
    double tf = w->flops / (stats.median_ms * 1e9);
    if (lk && mixed) {
        printf("KAPPA_ROW solver=%s tag=%s N=%d kappa=1e%.0f engine=%s "
               "stage=0 esc12=0 esc23=0 reason=0 med_ms=%.2f min_ms=%.2f eff_tf=%.3f "
               "vs_fp64=%.3fx vs_ds=1.000x s1_fac_ms=0.00 s1_kry_ms=0.00 s2_ms=0.00 s3_ms=0.00 "
               "iters=%d hpl_err=%.2e\n",
               sname, w->tag, N, lk, is_chol ? "mkl_dsposv" : "mkl_dsgesv",
               stats.median_ms, stats.min_ms, tf, median[0] / stats.median_ms, (int)ds_iter, error);
    } else if (lk) {
        printf("KAPPA_ROW solver=%s tag=%s N=%d kappa=1e%.0f engine=%s "
               "stage=0 esc12=0 esc23=0 reason=0 med_ms=%.2f min_ms=%.2f eff_tf=%.3f "
               "vs_fp64=1.000x vs_ds=0.000x s1_fac_ms=0.00 s1_kry_ms=0.00 s2_ms=0.00 s3_ms=0.00 "
               "iters=0 hpl_err=%.2e\n",
               sname, w->tag, N, lk, is_chol ? "mkl_dposv" : "mkl_dgesv",
               stats.median_ms, stats.min_ms, tf, error);
    } else if (mixed) {
        double mkl_tf = w->flops / (median[0] * 1e9);
        printf("SOLVER_ROW solver=%s tag=%s threads=%d topo=%d+%d mem=%s N=%d nrhs=%d mode=%s "
               "stage=0 med_ms=%.2f min_ms=%.2f eff_tf=%.3f vs_mkl=%.3fx "
               "factor_ms=%.2f krylov_ms=0.00 panel_ms=0.00 trsm_ms=0.00 swap_ms=0.00 cvt_ms=0.00 trail_ms=0.00 "
               "iters=%d hpl_err=%.2e\n",
               sname, w->tag, w->threads, w->nt0, w->nt1,
               w->policy, N, nrhs, is_chol ? "mkl_dsposv" : "mkl_dsgesv",
               stats.median_ms, stats.min_ms, tf, tf / mkl_tf,
               stats.median_ms, (int)ds_iter, error);
    } else {
        printf("SOLVER_ROW solver=%s tag=%s threads=%d topo=%d+%d mem=%s N=%d nrhs=%d mode=mkl_fp64 "
               "stage=0 med_ms=%.2f min_ms=%.2f eff_tf=%.3f vs_mkl=1.000x "
               "factor_ms=%.2f krylov_ms=0.00 panel_ms=0.00 trsm_ms=0.00 swap_ms=0.00 cvt_ms=0.00 trail_ms=0.00 "
               "iters=0 hpl_err=%.2e\n",
               sname, w->tag, w->threads, w->nt0, w->nt1,
               w->policy, N, nrhs, stats.median_ms, stats.min_ms, tf,
               stats.median_ms, error);
    }
    fflush(stdout);
    return 0;
}

static int measure_solver(solver_case_t *w, double lk, int solver_stage) {
    const int N = w->n, nrhs = w->nrhs, is_chol = w->is_chol;
    const char *sname = is_chol ? "CHOL" : "LU";
    const int hpl = w->residual != NULL, warmup = w->warmup, nit = w->nit;
    const int run_mkl = w->a_mkl != NULL;
    double median[2] = {NAN, 0.0};
    if (run_mkl && measure_mkl(w, lk, 0, median)) return 1;
    if (!hpl) {
        if (!lk) {
            size_t bytes = (size_t)N * nrhs * sizeof(double);
            w->x = aligned_alloc(64, (bytes + 63) & ~(size_t)63);
            if (!w->x) {
                fprintf(stderr, "ERROR: %s mixed reference alloc failed N=%d\n", sname, N);
                return 1;
            }
        }
        if (measure_mkl(w, lk, 1, median)) return 1;
        if (!lk) {
            free(w->x);
            w->x = NULL;
        }
    }
    if (lk) {
        set_kmp_bt(0);
        struct timespec pause_ts = {0, 20000000L};
        nanosleep(&pause_ts, NULL);
    }

    const struct {
        const char *name;
        int prec;
        int stage;
        int s2;
        int s3;
    } smodes[] = {
        {"stage1_bf16_ir",   OZAKI_MXP_PREC_AUTO,        1, 10, 16},
        {"stage2_oz_s8_ir",  OZAKI_MXP_PREC_STAGE2_ONLY, 2,  8, 16},
        {"stage2_oz_s10_ir", OZAKI_MXP_PREC_STAGE2_ONLY, 2, 10, 16},
        {"stage3_oz_s16",    OZAKI_MXP_PREC_STAGE3_ONLY, 3, 10, 16},
    };
    const int nmodes = (int)(sizeof(smodes) / sizeof(smodes[0]));

    for (int mi = 0; mi < (lk ? 1 : nmodes); ++mi) {
        const char *name = lk ? "ozaki_auto" : smodes[mi].name;
        const int requested_stage = smodes[mi].stage;
        if (hpl && requested_stage == 2 && smodes[mi].s2 != 8) continue;
        if (solver_stage == SOLVER_HYBRID_STAGES && requested_stage == 3) continue;
        if (!run_mkl && solver_stage != requested_stage) continue;
        ozaki_mxp_options_t mopts;
        ozaki_mxp_options_init(&mopts);
        if (lk) {
            mopts.stage1_prec = OZAKI_MXP_PREC_AUTO;
        } else {
            mopts.stage1_prec = hpl && requested_stage == 1 ? OZAKI_MXP_PREC_BF16 : smodes[mi].prec;
            mopts.stage2_s = smodes[mi].s2;
            mopts.stage3_s = smodes[mi].s3;
        }
        if (w->nb_override > 0) mopts.nb = w->nb_override;

        double times[16];
        ozaki_mxp_info_t minfos[16];
        int pass = 1;
        for (int r = 0; r < warmup + nit; ++r) {
            memcpy(w->work, w->b, (size_t)N * nrhs * sizeof(double));
            ozaki_mxp_info_t mi_cur = {0};
            double t0 = audit_now_ms();
            int rc = is_chol
                ? ozaki_dposv_mxp(w->ctx, N, nrhs, w->a, N, w->work, N, &mopts, &mi_cur)
                : ozaki_dgesv_mxp(w->ctx, N, nrhs, w->a, N, w->work, N, &mopts, &mi_cur);
            double dt = audit_now_ms() - t0;
            if (rc != 0) {
                fprintf(stderr, "ERROR: %s %s N=%d log10_kappa=%.0f failed rc=%d\n", sname, name, N, lk, rc);
                return 1;
            }
            if (hpl) {
                const uint64_t tier3_mkl = mi_cur.stage_used == 3 ? ozaki_mxp_last_tier3_mkl_calls() : 0;
                printf("WS2_ROUTE solver=%s N=%d repeat=%d measured=%d requested=%d actual=%d prec=%d "
                       "esc12=%d esc23=%d reason=%d tier3_mkl=%llu\n", sname, N, r + 1, r >= warmup,
                       requested_stage, mi_cur.stage_used, mi_cur.stage1_prec_used,
                       mi_cur.escalated_1_to_2, mi_cur.escalated_2_to_3, mi_cur.escalate_reason,
                       (unsigned long long)tier3_mkl);
#ifdef HAVE_MXP_STAGE_TRACE
                ozaki_mxp_stage_trace_t trace;
                if (ozaki_mxp_last_stage_trace(mi_cur.stage_used, &trace) != 0) return 1;
                printf("WS2_PHASES solver=%s N=%d repeat=%d stage=%d measured=%d wall_ms=%.6f "
                       "factor_ms=%.6f panel_visible_ms=%.6f trsm_ms=%.6f trailing_ms=%.6f "
                       "swap_ms=%.6f bf16_convert_ms=%.6f solve_ms=%.6f ir_ms=%.6f ir_iters=%d "
                       "overlap_ms=%.6f native_panels=%d lapack_panels=%d la_launches=%d prefactored=%d\n",
                       sname, N, r + 1, mi_cur.stage_used, r >= warmup, dt, trace.factor_ms,
                       mi_cur.panel_ms, mi_cur.trsm_ms, mi_cur.trailing_ms, mi_cur.swap_ms,
                       mi_cur.cvt_bf16_ms, trace.solve_ms, trace.ir_ms, trace.ir_iters,
                       trace.overlap_ms, trace.native_panels, trace.lapack_panels,
                       trace.lookahead_launches, trace.prefactored_panels);
#endif
                fflush(stdout);
                const int residual_rc = check_solver_residual(is_chol, N, nrhs, w->a, w->norm_a, w->work,
                                                             w->b, w->residual, name, r + 1, NULL);
                if (residual_rc != 0 || mi_cur.stage_used != requested_stage || tier3_mkl != 0 ||
                    (requested_stage == 1 && mi_cur.stage1_prec_used != OZAKI_MXP_PREC_BF16)) {
                    fprintf(stderr, "WS2_FAIL solver=%s N=%d mode=%s residual_rc=%d actual_stage=%d\n",
                            sname, N, name, residual_rc, mi_cur.stage_used);
                    return 1;
                }
            } else {
                /* Timing uses a representative trial. Accuracy covers every solve. */
                double err = mi_cur.final_hpl_err;
                if (!(err >= 0.0 && (lk ? err < 16.0 : err <= 0.05))) {
                    fprintf(stderr, "ERROR: %s %s N=%d log10_kappa=%.0f repeat=%d R_HPL=%.3e\n",
                            sname, name, N, lk, r + 1, err);
                    if (!lk) return 1;
                    pass = 0;
                }
            }
            if (r >= warmup) {
                times[r - warmup] = dt;
                minfos[r - warmup] = mi_cur;
            }
        }
        audit_stats_t sst = audit_compute_stats(times, nit);
        if (!(sst.median_ms > 0.0)) return 1;
        ozaki_mxp_info_t info = minfos[representative_trial(times, nit, sst.median_ms)];
        double tf = w->flops / (sst.median_ms * 1e9);
        int it_rep = info.stage_used == 1 ? info.krylov_iters : info.stage2_iters;
        if (lk) {
            if (!pass) *w->sweep_failed = 1;
            printf("KAPPA_ROW solver=%s tag=%s N=%d kappa=1e%.0f engine=ozaki_auto "
                   "stage=%d esc12=%d esc23=%d reason=%d med_ms=%.2f min_ms=%.2f eff_tf=%.3f "
                   "vs_fp64=%.3fx vs_ds=%.3fx s1_fac_ms=%.2f s1_kry_ms=%.2f s2_ms=%.2f s3_ms=%.2f "
                   "iters=%d hpl_err=%.2e gate_hpl16=%s\n",
                   sname, w->tag, N, lk,
                   info.stage_used, info.escalated_1_to_2, info.escalated_2_to_3, info.escalate_reason,
                   sst.median_ms, sst.min_ms, tf,
                   median[0] / sst.median_ms, (median[1] > 0.0) ? (median[1] / sst.median_ms) : 0.0,
                   info.stage1_factor_ms, info.stage1_krylov_ms, info.stage2_ms, info.stage3_ms,
                   it_rep, info.final_hpl_err,
                   pass ? "PASS" : "FAIL");
        } else {
            double mkl_tf = w->flops / (median[0] * 1e9);
            double fac_ms = info.stage_used == 1 ? info.stage1_factor_ms
                          : info.stage_used == 2 ? info.stage2_ms : info.stage3_ms;
            printf("SOLVER_ROW solver=%s tag=%s threads=%d topo=%d+%d mem=%s N=%d nrhs=%d mode=%s "
                   "stage=%d med_ms=%.2f min_ms=%.2f eff_tf=%.3f vs_mkl=%.3fx "
                   "factor_ms=%.2f krylov_ms=%.2f panel_ms=%.2f trsm_ms=%.2f swap_ms=%.2f cvt_ms=%.2f trail_ms=%.2f "
                   "iters=%d hpl_err=%.2e\n",
                   sname, w->tag, w->threads, w->nt0, w->nt1,
                   w->policy, N, nrhs, name,
                   info.stage_used, sst.median_ms, sst.min_ms, tf, tf / mkl_tf,
                   fac_ms, info.stage1_krylov_ms, info.panel_ms, info.trsm_ms, info.swap_ms,
                   info.cvt_bf16_ms, info.trailing_ms, it_rep, info.final_hpl_err);
        }
        fflush(stdout);
    }
    return 0;
}

static int run_bench_solver(int is_chol, ozaki_blas_ctx_t *ctx, const audit_cpu_topo_t *topo,
                            int threads, audit_mem_policy_t mem,
                            const int *sizes, int nsizes, int nrhs,
                            int warmup, int iters, int nb_override, const char *tag,
                            int hpl, int solver_stage, int sweep, int *sweep_failed) {
    const char *sname = is_chol ? "CHOL" : "LU";
    const int run_mkl = solver_stage == 0 || solver_stage == SOLVER_HYBRID_STAGES;
    const int nt0 = ozaki_blas_ctx_threads_sock0(ctx), nt1 = ozaki_blas_ctx_threads_sock1(ctx);
    const char *policy = audit_mem_policy_str(mem);
    printf(sweep
           ? "\n## Phase 40 E3: %s Condition-Number Escalation & dsgesv/dsposv Baseline (tag=%s threads=%d topo=%d+%d mem=%s nrhs=%d)\n\n"
           : "\n## %s Three-Stage Solver Benchmark (tag=%s threads=%d topo=%d+%d mem=%s nrhs=%d)\n\n",
           sname, tag, threads, nt0, nt1, policy, nrhs);
    fflush(stdout);
    for (int si = 0; si < nsizes; ++si) {
        int N = sizes[si], nit = iters > 16 ? 16 : iters;
        if (!sweep && N >= 24576 && nit > 2) nit = 2;
        solver_case_t w = {
            .ctx = ctx, .tag = tag, .policy = policy, .n = N, .nrhs = nrhs, .threads = threads,
            .nt0 = nt0, .nt1 = nt1, .warmup = warmup, .nit = nit, .is_chol = is_chol,
            .nb_override = nb_override, .sweep_failed = sweep_failed,
            .flops = (is_chol ? 1.0 / 3.0 : 2.0 / 3.0) * N * N * N
        };
        const size_t nn = (size_t)N * N, rhs = (size_t)N * nrhs;
        if (rhs > (SIZE_MAX - 63) / sizeof(double)) return 1;
        size_t bytes = (rhs * sizeof(double) + 63u) & ~(size_t)63u;
        double setup_start = audit_now_ms();
        int rc = 1;
        audit_matrix_buf_t A = {0}, A_mkl = {0};
        if (audit_alloc_matrix(&A, nn, mem, topo) ||
            (run_mkl && audit_alloc_matrix(&A_mkl, nn, mem, topo))) goto alloc_failed;
        w.a = A.data;
        w.a_mkl = A_mkl.data;
        w.b = aligned_alloc(64, bytes);
        w.work = aligned_alloc(64, bytes);
        if (sweep) w.x = aligned_alloc(64, bytes);
        if (run_mkl && !is_chol) w.ipiv = malloc((size_t)N * sizeof(*w.ipiv));
        if (hpl) w.residual = malloc((size_t)N * sizeof(double));
        if (!w.b || !w.work || (sweep && !w.x) || (run_mkl && !is_chol && !w.ipiv) ||
            (hpl && !w.residual)) goto alloc_failed;

        double gen_start = audit_now_ms();
        const uint64_t seed = (is_chol ? 0x55550001ULL : 0x44440001ULL) + (uint64_t)N;
        const uint64_t rhs_seed = (sweep ? 0x77770001ULL : 0x66660001ULL) + (uint64_t)N;
        if (!sweep) {
            if (is_chol) fill_diag_dom_spd_f64(N, w.a, seed);
            else if (hpl) fill_pivoted_gen_f64(N, w.a, seed);
            else fill_diag_dom_gen_f64(N, w.a, seed);
        }
        audit_fill_rand_f64(w.b, rhs, rhs_seed);
        double gen_ms = audit_now_ms() - gen_start;
        for (int i = 0; i < (sweep ? 6 : 1); ++i) {
            mkl_set_dynamic(0);
            mkl_set_num_threads(threads);
            (void)mkl_set_num_threads_local(0);
            if (!hpl) set_kmp_bt(200);
            const double lk = sweep ? 2.0 * (i + 1) : 0.0;
            if (sweep) {
                uint64_t kseed = (is_chol ? 0x220000ULL : 0x110000ULL) + (uint64_t)N + i * 13ULL;
                make_kappa(is_chol, N, w.a, lk, kseed, w.work, w.x);
            } else if (hpl) {
                w.norm_a = is_chol ? LAPACKE_dlansy_work(LAPACK_COL_MAJOR, 'I', 'L', N, w.a, N, w.residual)
                                   : LAPACKE_dlange_work(LAPACK_COL_MAJOR, 'I', N, N, w.a, N, w.residual);
                printf("WS2_INPUT solver=%s N=%d matrix=%s seed=%llu rhs_seed=%llu norm_a=%.17e "
                       "alloc_ms=%.6f generate_ms=%.6f setup_ms=%.6f\n",
                       sname, N, is_chol ? "symmetric_diag_dominant" : "row_permuted_diag_dominant",
                       (unsigned long long)seed, (unsigned long long)rhs_seed, w.norm_a,
                       gen_start - setup_start, gen_ms, audit_now_ms() - setup_start);
                fflush(stdout);
            }
            rc = measure_solver(&w, lk, solver_stage);
            if (rc) break;
        }
        goto cleanup;
alloc_failed:
        fprintf(stderr, "ERROR: %s alloc failed N=%d\n", sname, N);
        rc = 1;
cleanup:
        free(w.b); free(w.work); free(w.x); free(w.ipiv); free(w.residual);
        audit_free_matrix(&A); audit_free_matrix(&A_mkl);
        if (rc) return rc;
    }
    return 0;
}

#ifdef HAVE_BF16_PROBE
static uint16_t probe_bf16_bits(float value) {
    uint32_t bits;
    memcpy(&bits, &value, sizeof(bits));
    return (uint16_t)(bits >> 16);
}

static float probe_bf16_value(uint16_t value) {
    uint32_t bits = (uint32_t)value << 16;
    float out;
    memcpy(&out, &bits, sizeof(out));
    return out;
}

static int bf16_probe_arithmetic(void) {
    const struct {
        const char *name;
        uint16_t a[4], b[4];
        float start, expected;
        int rounding;
    } cases[] = {
        {"even_odd", {0x3f80,0x3f80,0x3f80,0x3f80}, {0x4b80,0x3f80,0xcb80,0x3f80}, 0.0f, -2.0f, FE_TONEAREST},
        {"rne", {0x3f80,0x3f80,0x3f80,0x3f80}, {0x4b80,0,0x3f80,0}, 0.0f, -0x1p24f, FE_UPWARD},
        {"daz", {0x0001,0,0,0}, {0x7f00,0,0,0}, 0.0f, 0.0f, FE_TONEAREST},
        {"ftz", {0x0080,0,0,0}, {0x3f00,0,0,0}, 0.0f, 0.0f, FE_TONEAREST},
        {"nan", {0x7fc1,0,0,0}, {0x3f80,0,0,0}, 0.0f, NAN, FE_TONEAREST},
        {"signed_zero", {0,0,0,0}, {0x3f80,0,0,0}, -0.0f, -0.0f, FE_TONEAREST},
    };
    fenv_t saved;
    if (fegetenv(&saved) != 0) return 1;
    int rc = 0;
    for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); ++i) {
        float c = cases[i].start;
        if (fesetround(cases[i].rounding) != 0) { rc = 1; break; }
        _mm_setcsr(_mm_getcsr() & ~0x8040u);
        const int call = ozaki_bf16_update(0, 1, 1, 4, cases[i].a, 1, cases[i].b, 4, &c, 1, 1);
        const int equal = isnan(cases[i].expected) ? isnan(c) : memcmp(&c, &cases[i].expected, sizeof(c)) == 0;
        printf("WS2_BF16_ARITH case=%s got=%a expected=%a rc=%d pass=%d\n",
               cases[i].name, c, cases[i].expected, call, call == 0 && equal);
        if (call != 0 || !equal) { rc = 1; break; }
    }
    return fesetenv(&saved) != 0 || rc;
}

static int bf16_probe_tails(int threads) {
    enum { M = 35, N = 49, K = 1057, LDA = M + 5, LDC = M + 7 };
    uint16_t a[LDA * K];
    float c[LDC * N];
    for (int k = 0; k < K; ++k) {
        for (int i = 0; i < LDA; ++i) a[(size_t)k * LDA + i] = i < M ? probe_bf16_bits((float)((i + 3 * k) % 9 - 4)) : 0x7fc1;
    }
    for (int trans = 0; trans <= 1; ++trans) {
        const int rows = trans ? N : K, cols = trans ? K : N, ldb = rows + 3;
        uint16_t b[(size_t)ldb * cols];
        for (int j = 0; j < cols; ++j) {
            for (int i = 0; i < ldb; ++i) b[(size_t)j * ldb + i] = i < rows ? probe_bf16_bits((float)((5 * i + j) % 7 - 3)) : 0x7fc1;
        }
        for (int i = 0; i < LDC * N; ++i) c[i] = 0.25f;
        if (ozaki_bf16_update(trans, M, N, K, a, LDA, b, ldb, c, LDC, threads) != 0) return 1;
        int bit_diffs = 0;
        for (int j = 0; j < N; ++j) {
            for (int i = 0; i < LDC; ++i) {
                float expected = 0.25f;
                if (i < M) {
                    int dot = 0;
                    for (int k = 0; k < K; ++k) {
                        const uint16_t bv = b[trans ? (size_t)k * ldb + j : (size_t)j * ldb + k];
                        dot += (int)probe_bf16_value(a[(size_t)k * LDA + i]) * (int)probe_bf16_value(bv);
                    }
                    expected -= (float)dot;
                }
                bit_diffs += memcmp(c + (size_t)j * LDC + i, &expected, sizeof(expected)) != 0;
            }
        }
        printf("WS2_BF16_TAIL trans=%d shape=%dx%dx%d threads=%d bit_diffs=%d\n", trans, M, N, K, threads, bit_diffs);
        if (bit_diffs != 0) return 1;
    }
    return 0;
}

static int bf16_probe_update(int order, int k, int threads, int warmup, int iters,
                            audit_mem_policy_t policy, const audit_cpu_topo_t *topo) {
    const int n = order - k, ldc = order;
    if (n <= 0 || k <= 0) return 2;
    const size_t ab = (size_t)n * k;
    const size_t cc = (size_t)ldc * n;
    audit_matrix_buf_t abuf = {0}, bbuf = {0}, cbuf[2] = {{0}, {0}};
    int rc = 1;
    if (audit_alloc_matrix(&abuf, (ab + 3) / 4, policy, topo) != 0 ||
        audit_alloc_matrix(&bbuf, (ab + 3) / 4, policy, topo) != 0 ||
        audit_alloc_matrix(cbuf, (cc + 1) / 2, policy, topo) != 0 ||
        audit_alloc_matrix(cbuf + 1, (cc + 1) / 2, policy, topo) != 0) goto cleanup;
    uint16_t *a = (uint16_t *)abuf.data, *b = (uint16_t *)bbuf.data;
    float *c[] = {(float *)cbuf[0].data, (float *)cbuf[1].data};
    uint32_t state = 17;
    for (size_t i = 0; i < ab; ++i) {
        state = state * UINT32_C(1664525) + UINT32_C(1013904223);
        a[i] = (uint16_t)(0x3e80u | ((state >> 8) & 0x807fu));
        state = state * UINT32_C(1664525) + UINT32_C(1013904223);
        b[i] = (uint16_t)(0x3e80u | ((state >> 8) & 0x807fu));
    }
    mkl_set_dynamic(0);
    mkl_set_num_threads(threads);
    const int sampled = iters < 16 ? iters : 16;
    double times[2][16];
    for (int r = 0; r < warmup + sampled; ++r) {
        for (int e = 0; e < 2; ++e) {
            const int engine = (r + e) % 2;
            memset(c[engine], 0, cc * sizeof(*c[engine]));
            const double start = audit_now_ms();
            if (engine == 0) {
                cblas_gemm_bf16bf16f32(CblasColMajor, CblasNoTrans, CblasNoTrans, n, n, k, -1.0f,
                                       (const MKL_BF16 *)a, n, (const MKL_BF16 *)b, k, 1.0f, c[engine], ldc);
            } else if (ozaki_bf16_update(0, n, n, k, a, n, b, k, c[engine], ldc, threads) != 0) {
                goto cleanup;
            }
            if (r >= warmup) times[engine][r - warmup] = audit_now_ms() - start;
        }
    }
    double max_error = 0.0;
    for (int j = 0; j < n; ++j) {
        for (int i = 0; i < n; ++i) {
            const size_t ij = (size_t)j * ldc + i;
            const double error = fabs((double)c[0][ij] - c[1][ij]);
            if (!isfinite(error)) goto cleanup;
            max_error = fmax(max_error, error);
        }
    }
    audit_stats_t mkl = audit_compute_stats(times[0], sampled);
    audit_stats_t native = audit_compute_stats(times[1], sampled);
    const double scale = (double)k * 0.25; /* Both input magnitudes are bounded by 1/2. */
    const double scaled_error = max_error / scale;
    const double flop = 2.0 * n * n * k;
    printf("WS2_BF16_UPDATE N=%d m=%d n=%d k=%d ldc=%d threads=%d warmup=%d samples=%d "
           "mkl_ms=%.6f native_ms=%.6f mkl_tf=%.4f native_tf=%.4f scaled_max_error=%.9e packing=inside_timer\n",
           order, n, n, k, ldc, threads, warmup, sampled, mkl.median_ms, native.median_ms,
           flop / (mkl.median_ms * 1e9), flop / (native.median_ms * 1e9), scaled_error);
    rc = !(scaled_error <= 32 * FLT_EPSILON);

cleanup:
    audit_free_matrix(cbuf + 1);
    audit_free_matrix(cbuf);
    audit_free_matrix(&bbuf);
    audit_free_matrix(&abuf);
    return rc;
}
#endif

int main(int argc, char **argv) {
    if (ozaki_amx_request_perm() != 0) {
        fprintf(stderr, "ERROR: AMX permission request failed\n");
        return 1;
    }

    audit_cpu_topo_t topo;
    audit_detect_cpu_topo(&topo);

    const char *mode = "all";
    const char *tag = "default";
    int threads = topo.total_cpus;
    ozaki_numa_mode_t numa_mode = OZAKI_NUMA_AUTO;
    audit_mem_policy_t mem = (topo.num_nodes >= 2) ? AUDIT_MEM_INTERLEAVE : AUDIT_MEM_NODE0;
    int sizes[16] = {4096, 8192, 16384};
    int nsizes = 3;
    int nrhs = 1;
    int warmup = 1;
    int iters = 3;
    int nb_override = 0;
    int hpl = 0;
    int bf16_probe = 0;
    int solver_stage = 0;

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--mode") == 0 && i + 1 < argc) mode = argv[++i];
        else if (strcmp(argv[i], "--tag") == 0 && i + 1 < argc) tag = argv[++i];
        else if (strcmp(argv[i], "--threads") == 0 && i + 1 < argc) {
            if (!client_int(argv[++i], &threads)) return 2;
        } else if (strcmp(argv[i], "--numa") == 0 && i + 1 < argc) {
            const char *v = argv[++i];
            if (strcmp(v, "single") == 0) numa_mode = OZAKI_NUMA_SINGLE;
            else if (strcmp(v, "dual") == 0) numa_mode = OZAKI_NUMA_DUAL;
            else if (strcmp(v, "auto") == 0) numa_mode = OZAKI_NUMA_AUTO;
            else return 2;
        } else if (strcmp(argv[i], "--mem") == 0 && i + 1 < argc) {
            if (audit_parse_mem_policy(argv[++i], &mem) != 0) return 2;
        } else if (strcmp(argv[i], "--sizes") == 0 && i + 1 < argc) {
            nsizes = client_list(argv[++i], sizes, 16, 1, INT_MAX);
            if (nsizes <= 0) return 2;
        } else if (strcmp(argv[i], "--nrhs") == 0 && i + 1 < argc) {
            if (!client_int(argv[++i], &nrhs)) return 2;
        } else if (strcmp(argv[i], "--warmup") == 0 && i + 1 < argc) {
            if (!client_int(argv[++i], &warmup)) return 2;
        } else if (strcmp(argv[i], "--iters") == 0 && i + 1 < argc) {
            if (!client_int(argv[++i], &iters)) return 2;
        } else if (strcmp(argv[i], "--nb") == 0 && i + 1 < argc) {
            if (!client_int(argv[++i], &nb_override)) return 2;
        } else if (strcmp(argv[i], "--hpl") == 0) hpl = 1;
        else if (strcmp(argv[i], "--bf16-probe") == 0) bf16_probe = 1;
        else if (strcmp(argv[i], "--solver-stage") == 0 && i + 1 < argc) {
            const char *arg = argv[++i];
            if (strcmp(arg, "hybrid") == 0) solver_stage = SOLVER_HYBRID_STAGES;
            else if (arg[0] >= '1' && arg[0] <= '3' && arg[1] == '\0') solver_stage = arg[0] - '0';
            else return 2;
        }
        else {
            fprintf(stderr, "Usage: %s [--mode zgemm|lu|chol|all|kappa_lu|kappa_chol|kappa_all] [--threads T] [--numa auto|single|dual] "
                            "[--mem node0|split|interleave] [--sizes N1,N2,...] [--nrhs R] "
                            "[--warmup W] [--iters I] [--nb NB] [--tag NAME]\n"
                            "       --hpl for lu/chol verifies the original system; --solver-stage 1|2|3|hybrid selects HPL rows.\n"
                            "       --bf16-probe tests AMX-BF16 and times a trailing update with --sizes N and --nb K.\n",
                    argv[0]);
            return 2;
        }
    }

    if ((solver_stage && !hpl) || (hpl && strcmp(mode, "lu") != 0 && strcmp(mode, "chol") != 0)) return 2;
#ifdef BENCH_MXP_NATIVE_ONLY
    if (!hpl || solver_stage != 3) return 2;
#endif
    if (threads < 1) threads = 1;
    if (nrhs < 1) nrhs = 1;
    if (warmup < 0) warmup = 0;
    if (iters < 1) iters = 1;

    if (warmup > INT_MAX - 32) return 2;
    for (int i = 0; i < nsizes; ++i) {
        size_t n = sizes[i];
        if (n > (SIZE_MAX - (4u << 20)) / sizeof(ozaki_complex64_t) / n) return 2;
    }
    if (bf16_probe) {
#ifdef HAVE_BF16_PROBE
        if (hpl || bf16_probe_arithmetic() != 0 || bf16_probe_tails(threads) != 0) return 1;
        for (int i = 0; i < nsizes; ++i) {
            const int k = nb_override > 0 ? nb_override : (sizes[i] > 2048 ? 1024 : sizes[i] / 2);
            if (bf16_probe_update(sizes[i], k, threads, warmup, iters, mem, &topo) != 0) return 1;
        }
        return 0;
#else
        return 2;
#endif
    }

    if (strcmp(mode, "all") && strcmp(mode, "zgemm") && strcmp(mode, "lu") &&
        strcmp(mode, "chol") && strcmp(mode, "kappa_all") && strcmp(mode, "kappa_lu") &&
        strcmp(mode, "kappa_chol")) return 2;

    /* Create reusable Ozaki BLAS ctx BEFORE MKL initializes OpenMP affinity! */
    const double ctx_start = audit_now_ms();
    ozaki_blas_ctx_t *ctx = ozaki_blas_ctx_create(threads, numa_mode, 0, 0, 0, 18);
    if (!ctx) {
        fprintf(stderr, "ERROR: ozaki_blas_ctx_create failed\n");
        return 1;
    }
    if (hpl) {
        Dl_info location;
        void *entry = strcmp(mode, "chol") == 0 ? (void *)ozaki_dposv_mxp : (void *)ozaki_dgesv_mxp;
        if (dladdr(entry, &location) == 0 || !location.dli_fname) {
            ozaki_blas_ctx_destroy(ctx);
            return 1;
        }
        const char *blocktime = getenv("KMP_BLOCKTIME");
        printf("WS2_SOLVER_META entry=%s ctx_ms=%.6f warmup=%d iters=%d kmp_blocktime=%s "
               "matrix_copy_ozaki=included matrix_copy_mkl=separate residual=outside_timer\n",
               location.dli_fname, audit_now_ms() - ctx_start, warmup, iters,
               blocktime ? blocktime : "unset");
    }

    int rc = 0;
    if (strcmp(mode, "zgemm") == 0 || strcmp(mode, "all") == 0) {
        rc |= run_bench_zgemm(ctx, &topo, threads, mem, sizes, nsizes, warmup, iters, tag);
    }
    /* Report every condition number even after a residual exceeds the bound. */
    int sweep_failed = 0;
    const int sweep = strncmp(mode, "kappa_", 6) == 0;
    const char *kind = sweep ? mode + 6 : mode;
    for (int chol = 0; !rc && chol < 2; ++chol) {
        if (!strcmp(kind, chol ? "chol" : "lu") || !strcmp(kind, "all"))
            rc = run_bench_solver(chol, ctx, &topo, threads, mem, sizes, nsizes, nrhs,
                                  warmup, iters, nb_override, tag, hpl, solver_stage, sweep, &sweep_failed);
    }

    ozaki_blas_ctx_destroy(ctx);
    return rc || sweep_failed ? 1 : 0;
}

#endif /* standalone preload clients */
