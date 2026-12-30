#define _GNU_SOURCE
/* Independent PIE Ozaki MXP Solver driver for frozen arXiv v1 acceptance suite.
 * Two clean zero-RPATH PIE binaries:
 *   mxp_1a_native (-DNATIVE_ONLY): links ONLY -lozaki_mxp_native -lozaki_core -ldl -lm -pthread
 *   mxp_1a_full                  : links -lozaki_mxp -lozaki_core -ldl -lm -pthread
 * Adds unmultiplexed PMU (mux=1.000, GHz, amx_busy, ocrGB), exact spread_thr,
 * ALLOW_FB control, and optional context workspace budget (WS_MODE / WS_MAX_MIB).
 */
#include "solver_bench_common_1a.h"
#include "ozaki_blas.h"
#include "ozaki_mxp.h"

#include <dlfcn.h>
#ifdef __linux__
#include <link.h>
#include <malloc.h>
#endif

#if defined(__linux__) && defined(NATIVE_ONLY)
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

    const char *solver = getenv("SOLVER") ? getenv("SOLVER") : "LU";
    int is_chol = (strcmp(solver, "CHOL") == 0 || strcmp(solver, "chol") == 0);
    if (!is_chol && strcmp(solver, "LU") != 0 && strcmp(solver, "lu") != 0) return 1;
    int stage = sb_setting("STAGE", 3);
    int n = sb_setting("N", 16384);
    int nrhs = sb_setting("NRHS", 1);
    int cores = sb_setting("CORES", 64);
    int do_cold = sb_setting("COLD", 1);
    int warm_reps = sb_setting("WARM_REPS", n >= 32768 ? 2 : 3);
    int nb_opt = sb_setting("NB", 0);
    int s2 = sb_setting("S2", 10);
    int s3 = sb_setting("S3", 16);
    int allow_fb = sb_setting("ALLOW_FB", 0);
    int ws_mode = sb_setting("WS_MODE", 0);
    size_t ws_max_mib = (size_t)sb_setting("WS_MAX_MIB", 0);
    if (stage < 1 || stage > 3 || n < 64 || nrhs < 1 || cores < 1 || cores > 64 ||
        warm_reps < 1 || warm_reps > 16 || do_cold < 0 || ws_mode < 0 || ws_mode > 3)
        return 1;

    Dl_info lib_mxp, lib_core;
    char path_mxp[PATH_MAX], path_core[PATH_MAX];
    void *sym_mxp = is_chol ? (void *)ozaki_dposv_mxp : (void *)ozaki_dgesv_mxp;
    void *sym_core = (void *)ozaki_numa_dgemm_ex;
    if (!dladdr(sym_mxp, &lib_mxp) || !realpath(lib_mxp.dli_fname, path_mxp)) return 4;
    if (!dladdr(sym_core, &lib_core) || !realpath(lib_core.dli_fname, path_core)) return 4;
    printf("LOAD mxp=%s expected_mxp=%s core=%s expected_core=%s\n",
           path_mxp, argv[1], path_core, argv[2]);
    if (strcmp(path_mxp, argv[1]) || strcmp(path_core, argv[2])) return 4;
#if defined(__linux__) && defined(NATIVE_ONLY)
    dl_iterate_phdr(check_no_vendor_blas, NULL);
    if (stage != 3) {
        fprintf(stderr, "ERROR: mxp_1a_native only supports STAGE=3 (got %d)\n", stage);
        return 1;
    }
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
    printf("INPUT solver=%s stage=%d n=%d nrhs=%d nt=%d+%d mem=%s cold=%d warm_reps=%d "
           "nb_opt=%d s2=%d s3=%d spread_thr=%d allow_fb=%d ws_mode=%d ws_max_mib=%zu LU_ROWS=%s\n",
           is_chol ? "CHOL" : "LU", stage, n, nrhs, topo.n_sock0, topo.n_sock1,
           audit_mem_policy_str(mem), do_cold, warm_reps, nb_opt, s2, s3, spread_thr, allow_fb,
           ws_mode, ws_max_mib, is_chol ? "NA" : sb_lu_rows());

    size_t nn = (size_t)n * (size_t)n;
    size_t rhs = (size_t)n * (size_t)nrhs;
    audit_matrix_buf_t A;
    if (sb_alloc_matrix_raw(&A, nn, mem, &topo)) return 6;
    double *B0 = (double *)aligned_alloc(64u, ((rhs * sizeof(double) + 63u) / 64u) * 64u);
    double *X  = (double *)aligned_alloc(64u, ((rhs * sizeof(double) + 63u) / 64u) * 64u);
    if (!B0 || !X) return 6;

    uint64_t seed = (is_chol ? 0x55550001ULL : 0x44440001ULL) + (uint64_t)n;
    uint64_t rhs_seed = 0x66660001ULL + (uint64_t)n;
    uint64_t fi0 = sb_ns();
    sb_fill_matrix_parallel(&topo, is_chol, n, A.data, seed);
    audit_fill_rand_f64(B0, rhs, rhs_seed);
    printf("INIT fill_ms=%.2f rss_GiB=%.3f\n", (double)(sb_ns() - fi0) * 1e-6, sb_rss_gib());

    /* Open unmultiplexed inherit=1 PMU counters AFTER fill pthreads exit and BEFORE ctx/OMP spawn */
    sb_pmu_t pmu;
    sb_pmu_init(&pmu);

    ozaki_mxp_options_t opts;
    ozaki_mxp_options_init(&opts);
    if (stage == 1) {
        opts.stage1_prec = OZAKI_MXP_PREC_BF16;
        if (nb_opt > 0) opts.nb = nb_opt;
    } else if (stage == 2) {
        opts.stage1_prec = OZAKI_MXP_PREC_STAGE2_ONLY;
        opts.stage2_s = s2;
        if (nb_opt > 0) opts.nb_stage2 = nb_opt;
    } else {
        opts.stage1_prec = OZAKI_MXP_PREC_STAGE3_ONLY;
        opts.stage3_s = s3;
        if (nb_opt > 0) opts.nb_stage3 = nb_opt;
    }
    opts.target_hpl_err = 0.01;

    double flops = is_chol ? ((1.0 / 3.0) * (double)n * (double)n * (double)n)
                           : ((2.0 / 3.0) * (double)n * (double)n * (double)n);

    ozaki_mxp_trim_workspace();
#ifdef __linux__
    malloc_trim(0);
#endif

    double out_c0 = sb_outside_seconds();
    uint64_t t_ctx0 = sb_ns();
    ozaki_blas_ctx_t *ctx = ozaki_blas_ctx_create(
        cores, dual ? OZAKI_NUMA_DUAL : OZAKI_NUMA_SINGLE, 0, 0, 0, s3);
    uint64_t t_ctx1 = sb_ns();
    if (!ctx || ozaki_blas_ctx_num_threads(ctx) != cores ||
        ozaki_blas_ctx_num_sockets(ctx) != 1 + dual)
        return 7;
    if (ws_mode > 0 || ws_max_mib > 0) {
        if (ozaki_blas_ctx_set_workspace_budget(ctx, ws_mode, ws_max_mib << 20) != 0) {
            fprintf(stderr, "ERROR: ozaki_blas_ctx_set_workspace_budget(%d, %zu MiB) failed\n",
                    ws_mode, ws_max_mib);
            return 7;
        }
    }
    double ctx_ms = (double)(t_ctx1 - t_ctx0) * 1e-6;

    double cold1_ms = 0.0, cold_out = 0.0, worst_hpl = 0.0;
    double agg_out_num = 0.0, agg_out_den = 0.0;
    uint64_t total_mkl = 0;
    size_t cold_fb = 0, max_rep_fb = 0;
    int last_stage_used = 0;

    if (do_cold) {
        memcpy(X, B0, rhs * sizeof(double));
        ozaki_amx_reset_fallback_count();
        ozaki_mxp_reset_tier3_mkl_calls();
        ozaki_mxp_info_t cinfo;
        memset(&cinfo, 0, sizeof(cinfo));
        sb_pmu_start(&pmu);
        uint64_t c0 = sb_ns();
        int rc = is_chol
            ? ozaki_dposv_mxp(ctx, n, nrhs, A.data, n, X, n, &opts, &cinfo)
            : ozaki_dgesv_mxp(ctx, n, nrhs, A.data, n, X, n, &opts, &cinfo);
        uint64_t c1 = sb_ns();
        double call_s = (double)(c1 - c0) * 1e-9;
        sb_pmu_res_t pr = sb_pmu_stop(&pmu, call_s);
        double dt_s = (double)(c1 - t_ctx0) * 1e-9;
        double d_out = sb_outside_seconds() - out_c0;
        cold_out = d_out / dt_s;
        agg_out_num += d_out;
        agg_out_den += dt_s;
        uint64_t mkl_c = ozaki_mxp_last_tier3_mkl_calls();
        total_mkl += mkl_c;
        cold_fb = (size_t)ozaki_amx_fallback_count();
        if (cold_fb > max_rep_fb) max_rep_fb = cold_fb;
        double hpl = is_chol
            ? ozaki_mxp_hpl_error_sym_lower(n, nrhs, A.data, n, X, n, B0, n)
            : ozaki_mxp_hpl_error_general(n, nrhs, A.data, n, X, n, B0, n);
        if (hpl > worst_hpl) worst_hpl = hpl;
        cold1_ms = call_s * 1e3;
        last_stage_used = cinfo.stage_used;
        printf("SOLVER_REP kind=cold rep=0 stage=%d stage_used=%d ms=%.3f tflops=%.4f "
               "panel_ms=%.2f trsm_ms=%.2f trail_ms=%.2f swap_ms=%.2f s1_fac_ms=%.2f s1_kry_ms=%.2f "
               "iters=%d R_HPL=%.3e mkl_calls=%" PRIu64 " fb=%zu "
               "GHz=%.4f amx_busy=%.5f ocrGB=%.4f ocrGBps=%.2f mux=%.6f outside=%.6f rss_GiB=%.3f peak_rss_GiB=%.3f\n",
               stage, cinfo.stage_used, cold1_ms, flops / (cold1_ms * 1e9),
               cinfo.panel_ms, cinfo.trsm_ms, cinfo.trailing_ms, cinfo.swap_ms,
               cinfo.stage1_factor_ms, cinfo.stage1_krylov_ms,
               stage == 1 ? cinfo.krylov_iters : cinfo.stage2_iters,
               hpl, mkl_c, cold_fb, pr.ghz, pr.amx_busy, pr.ocr_gb, pr.ocr_gbps, pr.mux,
               cold_out, sb_rss_gib(), sb_peak_rss_gib());
        if (rc != 0 || cinfo.stage_used != stage || (stage == 3 && mkl_c != 0) ||
            !isfinite(hpl) || hpl > 0.01 || (!allow_fb && cold_fb != 0) || pr.mux < 0.99) {
            printf("FAILED cold rc=%d stage_used=%d expected=%d mkl=%" PRIu64 " hpl=%.3e fb=%zu mux=%.6f\n",
                   rc, cinfo.stage_used, stage, mkl_c, hpl, cold_fb, pr.mux);
            return 8;
        }
        if (dt_s >= 5.0 && fabs(cold_out) > 0.5) {
            printf("VETO cold outside=%.6f\n", cold_out);
            return 13;
        }
    }

    double w_ms[16], w_panel[16], w_trsm[16], w_trail[16], w_swap[16], w_s1f[16], w_s1k[16];
    double w_ghz[16], w_busy[16], w_ocr[16], w_ocrbw[16];
    double min_mux = 1.0;
    int last_iters = 0;
    for (int r = 0; r < warm_reps; ++r) {
        memcpy(X, B0, rhs * sizeof(double));
        ozaki_amx_reset_fallback_count();
        ozaki_mxp_reset_tier3_mkl_calls();
        ozaki_mxp_info_t winfo;
        memset(&winfo, 0, sizeof(winfo));
        /* Allow any prior KMP_BLOCKTIME=200 active spin to settle before sampling /proc/stat */
        usleep(250000);
        double out0 = sb_outside_seconds();
        sb_pmu_start(&pmu);
        uint64_t w0 = sb_ns();
        int rc = is_chol
            ? ozaki_dposv_mxp(ctx, n, nrhs, A.data, n, X, n, &opts, &winfo)
            : ozaki_dgesv_mxp(ctx, n, nrhs, A.data, n, X, n, &opts, &winfo);
        uint64_t w1 = sb_ns();
        double dt_s = (double)(w1 - w0) * 1e-9;
        sb_pmu_res_t pr = sb_pmu_stop(&pmu, dt_s);
        if (pr.mux < min_mux) min_mux = pr.mux;
        double d_out = sb_outside_seconds() - out0;
        double w_out = d_out / dt_s;
        agg_out_num += d_out;
        agg_out_den += dt_s;
        uint64_t mkl_w = ozaki_mxp_last_tier3_mkl_calls();
        total_mkl += mkl_w;
        size_t fb = (size_t)ozaki_amx_fallback_count();
        if (fb > max_rep_fb) max_rep_fb = fb;
        double hpl = is_chol
            ? ozaki_mxp_hpl_error_sym_lower(n, nrhs, A.data, n, X, n, B0, n)
            : ozaki_mxp_hpl_error_general(n, nrhs, A.data, n, X, n, B0, n);
        if (hpl > worst_hpl) worst_hpl = hpl;
        w_ms[r]    = dt_s * 1e3;
        w_panel[r] = winfo.panel_ms;
        w_trsm[r]  = winfo.trsm_ms;
        w_trail[r] = winfo.trailing_ms;
        w_swap[r]  = winfo.swap_ms;
        w_s1f[r]   = winfo.stage1_factor_ms;
        w_s1k[r]   = winfo.stage1_krylov_ms;
        w_ghz[r]   = pr.ghz;
        w_busy[r]  = pr.amx_busy;
        w_ocr[r]   = pr.ocr_gb;
        w_ocrbw[r] = pr.ocr_gbps;
        last_iters = (stage == 1) ? winfo.krylov_iters : winfo.stage2_iters;
        last_stage_used = winfo.stage_used;
        printf("SOLVER_REP kind=warm rep=%d stage=%d stage_used=%d ms=%.3f tflops=%.4f "
               "panel_ms=%.2f trsm_ms=%.2f trail_ms=%.2f swap_ms=%.2f s1_fac_ms=%.2f s1_kry_ms=%.2f "
               "iters=%d R_HPL=%.3e mkl_calls=%" PRIu64 " fb=%zu "
               "GHz=%.4f amx_busy=%.5f ocrGB=%.4f ocrGBps=%.2f mux=%.6f outside=%.6f rss_GiB=%.3f peak_rss_GiB=%.3f\n",
               r, stage, winfo.stage_used, w_ms[r], flops / (w_ms[r] * 1e9),
               w_panel[r], w_trsm[r], w_trail[r], w_swap[r], w_s1f[r], w_s1k[r],
               last_iters, hpl, mkl_w, fb, pr.ghz, pr.amx_busy, pr.ocr_gb, pr.ocr_gbps, pr.mux,
               w_out, sb_rss_gib(), sb_peak_rss_gib());
        if (rc != 0 || winfo.stage_used != stage || (stage == 3 && mkl_w != 0) ||
            !isfinite(hpl) || hpl > 0.01 || (!allow_fb && fb != 0) || pr.mux < 0.99) {
            printf("FAILED warm rep=%d rc=%d stage_used=%d expected=%d mkl=%" PRIu64 " hpl=%.3e fb=%zu mux=%.6f\n",
                   r, rc, winfo.stage_used, stage, mkl_w, hpl, fb, pr.mux);
            return 8;
        }
        if (dt_s >= 5.0 && fabs(w_out) > 0.5) {
            printf("VETO warm rep=%d outside=%.6f\n", r, w_out);
            return 13;
        }
    }

    double agg_out = agg_out_den > 0.0 ? (agg_out_num / agg_out_den) : 0.0;
    audit_stats_t ws = audit_compute_stats(w_ms, warm_reps);
    double ctx_ws_gib   = (double)ozaki_blas_ctx_workspace_bytes(ctx) / (double)(1ULL << 30);
    double ctx_plan_gib = (double)ozaki_blas_ctx_plan_bytes(ctx) / (double)(1ULL << 30);
    ozaki_blas_memory_stats_t mstats = {0};
    const size_t budgets_gib[4]={0,8,5,3};
    const size_t solver_cap = ws_max_mib ? (ws_max_mib << 20) :
        (budgets_gib[ws_mode] << (dual?30:29));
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
    double tot_ret_gib  = (double)mstats.total_retained_bytes / (double)(1ULL << 30);
    double mxp_cache_gib = (double)ozaki_mxp_factor_cache_bytes() / (double)(1ULL << 30);
    double rss_gib = sb_rss_gib(), peak_rss_gib = sb_peak_rss_gib();
    double tot_cold_ms = do_cold ? (ctx_ms + cold1_ms) : 0.0;

    printf("SOLVER_SUMMARY solver=%s stage=%d stage_used=%d n=%d nrhs=%d cores=%d spread_thr=%d s=%d ws_mode=%d "
           "ctx_ms=%.3f cold1_ms=%.3f tot_cold_ms=%.3f warm_med_ms=%.3f warm_min_ms=%.3f warm_max_ms=%.3f "
           "panel_ms=%.2f trsm_ms=%.2f trail_ms=%.2f swap_ms=%.2f s1_fac_ms=%.2f s1_kry_ms=%.2f iters=%d "
           "cold_tflops=%.4f tflops=%.4f R_HPL=%.3e mkl_calls=%" PRIu64 " fb=%zu "
           "GHz=%.4f amx_busy=%.5f ocrGB=%.4f ocrGBps=%.2f mux=%.6f "
           "peak_rss_GiB=%.3f rss_GiB=%.3f ctx_ws_GiB=%.3f ctx_plan_GiB=%.3f tot_ret_GiB=%.3f mxp_cache_GiB=%.3f outside=%.6f\n",
           is_chol ? "CHOL" : "LU", stage, last_stage_used, n, nrhs, cores, spread_thr,
           stage == 2 ? s2 : (stage == 3 ? s3 : 0), ws_mode,
           ctx_ms, cold1_ms, tot_cold_ms, ws.median_ms, ws.min_ms, ws.max_ms,
           sb_median(w_panel, warm_reps), sb_median(w_trsm, warm_reps),
           sb_median(w_trail, warm_reps), sb_median(w_swap, warm_reps),
           sb_median(w_s1f, warm_reps), sb_median(w_s1k, warm_reps), last_iters,
           do_cold ? (flops / (tot_cold_ms * 1e9)) : 0.0, flops / (ws.median_ms * 1e9),
           worst_hpl, total_mkl, max_rep_fb,
           sb_median(w_ghz, warm_reps), sb_median(w_busy, warm_reps),
           sb_median(w_ocr, warm_reps), sb_median(w_ocrbw, warm_reps), min_mux,
           peak_rss_gib, rss_gib, ctx_ws_gib, ctx_plan_gib, tot_ret_gib, mxp_cache_gib, agg_out);

    sb_pmu_destroy(&pmu);
    ozaki_blas_ctx_trim(ctx);
    ozaki_blas_ctx_destroy(ctx);
    ozaki_mxp_trim_workspace();
    free(B0);
    free(X);
    audit_free_matrix(&A);
    if (fabs(agg_out) > 0.5) {
        printf("VETO agg outside=%.6f\n", agg_out);
        return 13;
    }
    return 0;
}
