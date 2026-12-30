#define _GNU_SOURCE
/* Independent PIE Zero-BLAS In-Place LAPACK driver (ozaki_dgetrf/dgetrs & ozaki_dpotrf/dpotrs).
 * Links ONLY -lozaki_mxp_native -lozaki_core -ldl -lm -pthread (ZERO MKL/OMP).
 * Verifies zero factor copy (saves N^2*8 B = 32 GiB at 64k), mkl_calls=0, fb=0,
 * exact HPL residual, and unmultiplexed PMU.
 *
 * Usage: lapack_inplace_1a <expected_libozaki_mxp_native.so> <expected_libozaki_core.so>
 * Env:   SOLVER=LU|CHOL N=16384 NRHS=64 CORES=64 WARM_REPS=2 OZAKI_MAX_ROW_SPREAD=48
 */
#include "solver_bench_common_1a.h"
#include "ozaki_blas.h"
#include "ozaki_mxp.h"

#include <dlfcn.h>
#ifdef __linux__
#include <link.h>
#include <malloc.h>
#endif

#ifdef __linux__
static int check_no_vendor_blas(struct dl_phdr_info *p, size_t sz, void *data) {
    (void)sz; (void)data;
    if (p->dlpi_name &&
        (strstr(p->dlpi_name, "libmkl") || strstr(p->dlpi_name, "libiomp") ||
         strstr(p->dlpi_name, "libgomp") || strstr(p->dlpi_name, "libomp") ||
         strstr(p->dlpi_name, "libopenblas"))) {
        fprintf(stderr, "FORBIDDEN_DSO %s\n", p->dlpi_name);
        exit(4);
    }
    return 0;
}
#endif

int main(int argc, char **argv) {
    if (argc != 3) return 1;
    setbuf(stdout, NULL);
    if (getenv("LD_PRELOAD")) return 4;

    const char *sol_s = getenv("SOLVER") ? getenv("SOLVER") : "LU";
    int is_chol = (strcmp(sol_s, "CHOL") == 0 || strcmp(sol_s, "chol") == 0);
    if (!is_chol && strcmp(sol_s, "LU") != 0 && strcmp(sol_s, "lu") != 0) return 1;
    int n = sb_setting("N", 16384);
    int nrhs = sb_setting("NRHS", 1);
    int cores = sb_setting("CORES", 64);
    int warm_reps = sb_setting("WARM_REPS", n >= 49152 ? 1 : 2);
    int s3 = sb_setting("S3", 16);
    if (n < 64 || nrhs < 1 || cores < 1 || cores > 64 || warm_reps < 1 || warm_reps > 16)
        return 1;

    Dl_info l_mxp, l_core;
    char p_mxp[PATH_MAX], p_core[PATH_MAX];
    void *entry = is_chol ? (void *)ozaki_dpotrf : (void *)ozaki_dgetrf;
    if (!dladdr(entry, &l_mxp) || !realpath(l_mxp.dli_fname, p_mxp)) return 4;
    if (!dladdr((void *)ozaki_numa_dgemm_ex, &l_core) || !realpath(l_core.dli_fname, p_core)) return 4;
    printf("LOAD mxp=%s expected_mxp=%s core=%s expected_core=%s\n", p_mxp, argv[1], p_core, argv[2]);
    if (strcmp(p_mxp, argv[1]) || strcmp(p_core, argv[2])) return 4;
#ifdef __linux__
    dl_iterate_phdr(check_no_vendor_blas, NULL);
#endif
    sb_print_pl1();

    if (ozaki_amx_request_perm()) return 5;
    audit_cpu_topo_t topo;
    audit_detect_cpu_topo(&topo);
    int dual = cores > 32;
    if (topo.total_cpus != cores ||
        topo.n_sock0 != (cores < 32 ? cores : 32) ||
        topo.n_sock1 != cores - topo.n_sock0)
        return 5;

    audit_mem_policy_t mem = dual ? AUDIT_MEM_SPLIT : AUDIT_MEM_NODE0;
    if (audit_set_process_mempolicy(mem, &topo)) return 5;

    int spread_thr = ozaki_amx_illcond_spread_threshold();
    printf("INPUT kind=inplace solver=%s n=%d nrhs=%d nt=%d+%d mem=%s warm_reps=%d s3=%d spread_thr=%d\n",
           is_chol ? "CHOL" : "LU", n, nrhs, topo.n_sock0, topo.n_sock1,
           audit_mem_policy_str(mem), warm_reps, s3, spread_thr);

    /* Allocate ONLY ONE A matrix (in-place factor overwrites A -> zero 32 GiB Aw copy at 64k!) */
    size_t nn = (size_t)n * (size_t)n;
    size_t rhs = (size_t)n * (size_t)nrhs;
    audit_matrix_buf_t A_buf;
    if (sb_alloc_matrix_raw(&A_buf, nn, mem, &topo)) return 6;
    double *B0 = (double *)aligned_alloc(64u, ((rhs * sizeof(double) + 63u) / 64u) * 64u);
    double *X  = (double *)aligned_alloc(64u, ((rhs * sizeof(double) + 63u) / 64u) * 64u);
    int *ipiv = is_chol ? NULL : (int *)calloc((size_t)n, sizeof(int));
    if (!B0 || !X || (!is_chol && !ipiv)) return 6;

    uint64_t seed = (is_chol ? 0x55550001ULL : 0x44440001ULL) + (uint64_t)n;
    uint64_t rhs_seed = 0x66660001ULL + (uint64_t)n;
    audit_fill_rand_f64(B0, rhs, rhs_seed);

    ozaki_mxp_trim_workspace();
#ifdef __linux__
    malloc_trim(0);
#endif

    /* Initialize PMU before ctx spawns persistent worker threads */
    sb_pmu_t pmu;
    sb_pmu_init(&pmu);

    ozaki_blas_ctx_t *ctx = ozaki_blas_ctx_create(
        cores, dual ? OZAKI_NUMA_DUAL : OZAKI_NUMA_SINGLE, 0, 0, 0, s3);
    if (!ctx || ozaki_blas_ctx_num_threads(ctx) != cores ||
        ozaki_blas_ctx_num_sockets(ctx) != 1 + dual)
        return 7;

    ozaki_mxp_options_t opts;
    ozaki_mxp_options_init(&opts);
    opts.stage1_prec = OZAKI_MXP_PREC_STAGE3_ONLY;
    opts.stage3_s = s3;
    opts.target_hpl_err = 0.01;

    double fac_ms_arr[16], sol_ms_arr[16], tot_ms_arr[16];
    double ghz_arr[16], busy_arr[16], ocr_arr[16];
    double last_hpl = 0.0, min_mux = 1.0, agg_out_num = 0.0, agg_out_den = 0.0;
    uint64_t total_mkl = 0, total_fb = 0;
    int total_runs = 1 + warm_reps;

    for (int rep = 0; rep < total_runs; ++rep) {
        sb_fill_matrix_parallel(&topo, is_chol, n, A_buf.data, seed);
        memcpy(X, B0, rhs * sizeof(double));

        ozaki_amx_reset_fallback_count();
        ozaki_mxp_reset_tier3_mkl_calls();
        ozaki_mxp_info_t info;
        memset(&info, 0, sizeof(info));

        usleep(250000);
        double out0 = sb_outside_seconds();
        sb_pmu_start(&pmu);
        uint64_t t0 = sb_ns();
        int rc_f = is_chol
            ? ozaki_dpotrf(ctx, n, A_buf.data, n, &opts, &info)
            : ozaki_dgetrf(ctx, n, A_buf.data, n, ipiv, &opts, &info);
        uint64_t t1 = sb_ns();
        int rc_s = is_chol
            ? ozaki_dpotrs(ctx, n, nrhs, A_buf.data, n, X, n)
            : ozaki_dgetrs(ctx, n, nrhs, A_buf.data, n, ipiv, X, n);
        uint64_t t2 = sb_ns();
        double dt_s = (double)(t2 - t0) * 1e-9;
        sb_pmu_res_t pr = sb_pmu_stop(&pmu, dt_s);
        if (pr.mux < min_mux) min_mux = pr.mux;
        double d_out = sb_outside_seconds() - out0;
        double out = d_out / dt_s;
        agg_out_num += d_out;
        agg_out_den += dt_s;

        uint64_t fb = ozaki_amx_fallback_count();
        uint64_t mklc = ozaki_mxp_last_tier3_mkl_calls();
        total_fb += fb;
        total_mkl += mklc;
        if (rc_f != 0 || rc_s != 0 || fb != 0 || mklc != 0 || pr.mux < 0.99) {
            printf("INPLACE_FAIL rep=%d rc_f=%d rc_s=%d fb=%" PRIu64 " mkl=%" PRIu64 " mux=%.6f\n",
                   rep, rc_f, rc_s, fb, mklc, pr.mux);
            return 8;
        }

        /* Re-generate original A only on final rep to verify exact HPL residual without a 2nd A copy */
        double r_hpl = -1.0;
        if (rep == total_runs - 1) {
            sb_fill_matrix_parallel(&topo, is_chol, n, A_buf.data, seed);
            r_hpl = is_chol
                ? ozaki_mxp_hpl_error_sym_lower(n, nrhs, A_buf.data, n, X, n, B0, n)
                : ozaki_mxp_hpl_error_general(n, nrhs, A_buf.data, n, X, n, B0, n);
            last_hpl = r_hpl;
            if (!isfinite(r_hpl) || r_hpl > 0.05) {
                printf("INPLACE_HPL_FAIL R_HPL=%.3e\n", r_hpl);
                return 12;
            }
        }

        double fac_ms = (double)(t1 - t0) * 1e-6;
        double sol_ms = (double)(t2 - t1) * 1e-6;
        double tot_ms = dt_s * 1e3;
        if (rep > 0 && rep - 1 < 16) {
            int wi = rep - 1;
            fac_ms_arr[wi] = fac_ms;
            sol_ms_arr[wi] = sol_ms;
            tot_ms_arr[wi] = tot_ms;
            ghz_arr[wi]    = pr.ghz;
            busy_arr[wi]   = pr.amx_busy;
            ocr_arr[wi]    = pr.ocr_gb;
        }
        printf("INPLACE_REP solver=%s N=%d nrhs=%d kind=%s rep=%d fac_ms=%.2f solve_ms=%.2f tot_ms=%.2f "
               "GHz=%.4f amx_busy=%.5f ocrGB=%.2f mux=%.6f outside=%.4f rss_GiB=%.3f peak_rss_GiB=%.3f "
               "mkl=%" PRIu64 " fb=%" PRIu64 " R_HPL=%.3e\n",
               is_chol ? "CHOL" : "LU", n, nrhs, rep == 0 ? "cold" : "warm", rep,
               fac_ms, sol_ms, tot_ms, pr.ghz, pr.amx_busy, pr.ocr_gb, pr.mux, out,
               sb_rss_gib(), sb_peak_rss_gib(), mklc, fb, r_hpl);
    }

    audit_stats_t sf = audit_compute_stats(fac_ms_arr, warm_reps);
    audit_stats_t ss = audit_compute_stats(sol_ms_arr, warm_reps);
    audit_stats_t st = audit_compute_stats(tot_ms_arr, warm_reps);
    double flops = is_chol ? ((1.0 / 3.0) * (double)n * (double)n * (double)n)
                           : ((2.0 / 3.0) * (double)n * (double)n * (double)n);
    ozaki_blas_memory_stats_t mstats = {0};
    const size_t solver_cap = 0;
    size_t aux_avx=0, aux_bf=0;
    if (ozaki_blas_ctx_memory_stats_ex(ctx,&mstats,&aux_avx,&aux_bf)) return 9;
    size_t pbytes = ozaki_blas_ctx_plan_bytes(ctx);
    printf("SOLVER_MEMORY logical=%zu plan_alloc=%zu scratch=%zu zgemm_bytes=%zu aux_avx=%zu aux_bf=%zu retained=%zu factor_cache=%zu cap_bytes=%zu\n",
        ozaki_blas_ctx_workspace_bytes(ctx),pbytes,mstats.worker_scratch_bytes,
        mstats.zgemm_bytes,aux_avx,aux_bf,mstats.total_retained_bytes,
        ozaki_mxp_factor_cache_bytes(),solver_cap);
    if (pbytes!=mstats.worker_scratch_bytes+mstats.plan_bytes ||
        mstats.total_retained_bytes!=pbytes+mstats.zgemm_bytes+aux_avx+aux_bf ||
        (solver_cap && mstats.total_retained_bytes>solver_cap)) return 9;
    double agg_out = agg_out_den > 0.0 ? (agg_out_num / agg_out_den) : 0.0;
    printf("INPLACE_SUMMARY solver=%s N=%d nrhs=%d warm_fac_ms=%.2f warm_solve_ms=%.2f warm_tot_ms=%.2f "
           "tflops=%.4f R_HPL=%.3e ctx_ws_GiB=%.3f tot_ret_GiB=%.3f mxp_cache_GiB=%.3f "
           "rss_GiB=%.3f peak_rss_GiB=%.3f GHz=%.4f amx_busy=%.5f ocrGB=%.2f mux=%.6f "
           "outside=%.4f mkl_calls=%" PRIu64 " fb=%" PRIu64 "\n",
           is_chol ? "CHOL" : "LU", n, nrhs, sf.median_ms, ss.median_ms, st.median_ms,
           flops / (st.median_ms * 1e9), last_hpl,
           (double)ozaki_blas_ctx_workspace_bytes(ctx) / (double)(1ULL << 30),
           (double)mstats.total_retained_bytes / (double)(1ULL << 30),
           (double)ozaki_mxp_factor_cache_bytes() / (double)(1ULL << 30),
           sb_rss_gib(), sb_peak_rss_gib(),
           sb_median(ghz_arr, warm_reps), sb_median(busy_arr, warm_reps),
           sb_median(ocr_arr, warm_reps), min_mux, agg_out, total_mkl, total_fb);

    sb_pmu_destroy(&pmu);
    ozaki_blas_ctx_trim(ctx);
    ozaki_blas_ctx_destroy(ctx);
    ozaki_mxp_trim_workspace();
    free(ipiv);
    free(B0);
    free(X);
    audit_free_matrix(&A_buf);
    if (agg_out_den >= 3.0 && fabs(agg_out) > 0.5) {
        printf("VETO inplace agg outside=%.6f\n", agg_out);
        return 13;
    }
    return 0;
}
