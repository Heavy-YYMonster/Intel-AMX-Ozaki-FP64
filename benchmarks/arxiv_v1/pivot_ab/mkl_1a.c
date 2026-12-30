#define _GNU_SOURCE
/* Independent PIE oneMKL 2025.3 solver benchmark driver for frozen arXiv v1 (1A) Job B acceptance.
 * Links ONLY oneMKL (-qopenmp -lmkl_rt -ldl -lm -pthread), ZERO RPATH, ZERO libozaki.
 * Includes unmultiplexed PMU (mux=1.000, GHz, ocrGB) matching mxp_1a.c.
 */
#include "solver_bench_common_1a.h"

#include <dlfcn.h>
#include <mkl.h>
#include <omp.h>
#ifdef __linux__
#include <link.h>
#endif

_Static_assert(sizeof(MKL_INT) == sizeof(int), "mkl_1a expects LP64 MKL_INT == int");

#ifdef __linux__
static int check_vendor_loaded(struct dl_phdr_info *p, size_t sz, void *data) {
    (void)sz; (void)data;
    if (p->dlpi_name && (strstr(p->dlpi_name, "libmkl") || strstr(p->dlpi_name, "libiomp"))) {
        char buf[PATH_MAX];
        if (!realpath(p->dlpi_name, buf)) exit(4);
        printf("VENDOR_PATH %s\n", buf);
    }
    if (p->dlpi_name && strstr(p->dlpi_name, "libozaki")) {
        fprintf(stderr, "FORBIDDEN_OZAKI_DSO %s\n", p->dlpi_name);
        exit(4);
    }
    return 0;
}
#endif

static double vec_inf_norm_checked(int n, const double *v, int *nonfinite) {
    double m = 0.0;
    for (int i = 0; i < n; ++i) {
        double a = fabs(v[i]);
        if (!isfinite(a)) { *nonfinite = 1; return INFINITY; }
        if (a > m) m = a;
    }
    return m;
}

static double mkl_hpl_error(int is_chol, int N, int nrhs, double norm_A,
                            const double *A, const double *X, const double *B) {
    double *R = (double *)malloc((size_t)N * sizeof(double));
    if (!R) return INFINITY;
    const double eps = DBL_EPSILON * 0.5;
    double worst = 0.0;
    for (int c = 0; c < nrhs; ++c) {
        const double *xc = X + (size_t)c * (size_t)N;
        const double *bc = B + (size_t)c * (size_t)N;
        int nfx = 0, nfb = 0, nfr = 0;
        double nx = vec_inf_norm_checked(N, xc, &nfx);
        double nb = vec_inf_norm_checked(N, bc, &nfb);
        if (nfx || nfb) { free(R); return INFINITY; }
        if (is_chol) {
            cblas_dsymv(CblasColMajor, CblasLower, N, -1.0, A, N, xc, 1, 0.0, R, 1);
        } else {
            cblas_dgemv(CblasColMajor, CblasNoTrans, N, N, -1.0, A, N, xc, 1, 0.0, R, 1);
        }
        for (int i = 0; i < N; ++i) R[i] += bc[i];
        double nr = vec_inf_norm_checked(N, R, &nfr);
        if (nfr) { free(R); return INFINITY; }
        double denom = (norm_A * nx + nb) * (double)N * eps;
        double err = denom > 0.0 ? (nr / denom) : (nr == 0.0 ? 0.0 : INFINITY);
        if (err > worst) worst = err;
    }
    free(R);
    return worst;
}

int main(int argc, char **argv) {
    if (argc != 2) return 1;
    setbuf(stdout, NULL);
    if (getenv("LD_PRELOAD")) return 4;

    const char *solver = getenv("SOLVER") ? getenv("SOLVER") : "LU";
    int is_chol = (strcmp(solver, "CHOL") == 0 || strcmp(solver, "chol") == 0);
    if (!is_chol && strcmp(solver, "LU") != 0 && strcmp(solver, "lu") != 0) return 1;
    int n = sb_setting("N", 16384);
    int nrhs = sb_setting("NRHS", 1);
    int cores = sb_setting("CORES", 64);
    int do_cold = sb_setting("COLD", 1);
    int warm_reps = sb_setting("WARM_REPS", n >= 32768 ? 2 : 3);
    if (n < 64 || nrhs < 1 || cores < 1 || cores > 64 || warm_reps < 1 || warm_reps > 16 || do_cold < 0)
        return 1;

    Dl_info lib;
    char path[PATH_MAX];
    void *entry = is_chol ? (void *)dposv_ : (void *)dgesv_;
    if (!dladdr(entry, &lib) || !realpath(lib.dli_fname, path)) return 4;
    printf("LOAD path=%s expected=%s\n", path, argv[1]);
    if (strcmp(path, argv[1])) return 4;
    sb_print_pl1();

    audit_cpu_topo_t topo;
    audit_detect_cpu_topo(&topo);
    int dual = cores > 32;
    if (topo.total_cpus != cores ||
        topo.n_sock0 != (cores < 32 ? cores : 32) ||
        topo.n_sock1 != cores - topo.n_sock0)
        return 5;

    audit_mem_policy_t mem = dual ? AUDIT_MEM_SPLIT : AUDIT_MEM_NODE0;
    if (audit_set_process_mempolicy(mem, &topo)) return 5;

    printf("INPUT solver=%s stage=0 n=%d nrhs=%d nt=%d+%d mem=%s cold=%d warm_reps=%d LU_ROWS=%s\n",
           is_chol ? "CHOL" : "LU", n, nrhs, topo.n_sock0, topo.n_sock1,
           audit_mem_policy_str(mem), do_cold, warm_reps, is_chol ? "NA" : sb_lu_rows());

    size_t nn = (size_t)n * (size_t)n;
    size_t rhs = (size_t)n * (size_t)nrhs;
    audit_matrix_buf_t A_orig, A_work;
    if (sb_alloc_matrix_raw(&A_orig, nn, mem, &topo) ||
        sb_alloc_matrix_raw(&A_work, nn, mem, &topo))
        return 6;
    double *B0 = (double *)aligned_alloc(64u, ((rhs * sizeof(double) + 63u) / 64u) * 64u);
    double *X  = (double *)aligned_alloc(64u, ((rhs * sizeof(double) + 63u) / 64u) * 64u);
    MKL_INT *ipiv = (MKL_INT *)calloc((size_t)n, sizeof(MKL_INT));
    if (!B0 || !X || !ipiv) return 6;

    uint64_t seed = (is_chol ? 0x55550001ULL : 0x44440001ULL) + (uint64_t)n;
    uint64_t rhs_seed = 0x66660001ULL + (uint64_t)n;
    uint64_t fi0 = sb_ns();
    sb_fill_matrix_parallel(&topo, is_chol, n, A_orig.data, seed);
    audit_fill_rand_f64(B0, rhs, rhs_seed);
    double norm_A = sb_norm_a_inf_parallel(&topo, is_chol, n, A_orig.data);
    printf("INIT fill_ms=%.2f norm_A=%.6e rss_GiB=%.3f\n",
           (double)(sb_ns() - fi0) * 1e-6, norm_A, sb_rss_gib());
    if (!isfinite(norm_A) || norm_A <= 0.0) return 6;

    /* Copy A_work for rep 0 before opening PMU counters so POSIX pthreads exit cleanly */
    uint64_t cp_init0 = sb_ns();
    sb_copy_matrix_parallel(&topo, n, A_work.data, A_orig.data);
    double copy0_ms = (double)(sb_ns() - cp_init0) * 1e-6;

    /* Open unmultiplexed inherit=1 PMU counters BEFORE MKL/libiomp5 team spawns */
    sb_pmu_t pmu;
    sb_pmu_init(&pmu);

    char ver[256];
    mkl_get_version_string(ver, (int)sizeof(ver));
    printf("VENDOR %s\n", ver);

    double flops = is_chol ? ((1.0 / 3.0) * (double)n * (double)n * (double)n)
                           : ((2.0 / 3.0) * (double)n * (double)n * (double)n);

    mkl_set_dynamic(0);
    mkl_set_num_threads(cores);
    omp_set_dynamic(0);
    omp_set_num_threads(cores);

    double cold1_ms = 0.0, worst_hpl = 0.0, min_mux = 1.0;
    double agg_out_num = 0.0, agg_out_den = 0.0;
    double w_ms[16], c_ms[16], w_ghz[16], w_ocr[16], w_ocrbw[16];
    int total_reps = (do_cold ? 1 : 0) + warm_reps;
    int warm_idx = 0;

    for (int rep = 0; rep < total_reps; ++rep) {
        int is_cold = (do_cold && rep == 0);
        double copy_ms = copy0_ms;
        if (rep > 0) {
            uint64_t cp0 = sb_ns();
            #pragma omp parallel for schedule(static) num_threads(cores)
            for (int j = 0; j < n; ++j) {
                memcpy(A_work.data + (size_t)j * (size_t)n,
                       A_orig.data + (size_t)j * (size_t)n, (size_t)n * sizeof(double));
            }
            copy_ms = (double)(sb_ns() - cp0) * 1e-6;
        }
        memcpy(X, B0, rhs * sizeof(double));

        MKL_INT mn = (MKL_INT)n, mnrhs = (MKL_INT)nrhs, info = 0;
        char uplo = 'L';
        usleep(250000);
        double out0 = sb_outside_seconds();
        sb_pmu_start(&pmu);
        uint64_t t0 = sb_ns();
        if (is_chol) {
            dposv_(&uplo, &mn, &mnrhs, A_work.data, &mn, X, &mn, &info);
        } else {
            dgesv_(&mn, &mnrhs, A_work.data, &mn, ipiv, X, &mn, &info);
        }
        uint64_t t1 = sb_ns();
        double dt_s = (double)(t1 - t0) * 1e-9;
        sb_pmu_res_t pr = sb_pmu_stop(&pmu, dt_s);
        if (pr.mux < min_mux) min_mux = pr.mux;
        double dt_ms = dt_s * 1e3;
        double d_out = sb_outside_seconds() - out0;
        double out = d_out / dt_s;
        agg_out_num += d_out;
        agg_out_den += dt_s;

        if (rep == 0) {
            int active = 0;
            #pragma omp parallel num_threads(cores) reduction(+:active)
            { active += 1; }
            printf("TEAM active=%d expected=%d\n", active, cores);
            if (active != cores) return 5;
#ifdef __linux__
            dl_iterate_phdr(check_vendor_loaded, NULL);
#endif
        }

        double hpl = mkl_hpl_error(is_chol, n, nrhs, norm_A, A_orig.data, X, B0);
        if (hpl > worst_hpl) worst_hpl = hpl;
        printf("MKL_REP kind=%s rep=%d ms=%.3f copy_ms=%.2f tflops=%.4f R_HPL=%.3e "
               "GHz=%.4f ocrGB=%.4f ocrGBps=%.2f mux=%.6f outside=%.6f rss_GiB=%.3f peak_rss_GiB=%.3f\n",
               is_cold ? "cold" : "warm", is_cold ? 0 : warm_idx, dt_ms, copy_ms,
               flops / (dt_ms * 1e9), hpl, pr.ghz, pr.ocr_gb, pr.ocr_gbps, pr.mux, out,
               sb_rss_gib(), sb_peak_rss_gib());
        if (info != 0 || !isfinite(hpl) || hpl > 0.01 || pr.mux < 0.99) {
            printf("FAILED mkl rep=%d info=%d hpl=%.3e mux=%.6f\n", rep, (int)info, hpl, pr.mux);
            return 8;
        }
        if (dt_s >= 5.0 && fabs(out) > 0.5) {
            printf("VETO mkl rep=%d outside=%.6f\n", rep, out);
            return 13;
        }
        if (is_cold) {
            cold1_ms = dt_ms;
        } else {
            w_ms[warm_idx] = dt_ms;
            c_ms[warm_idx] = copy_ms;
            w_ghz[warm_idx] = pr.ghz;
            w_ocr[warm_idx] = pr.ocr_gb;
            w_ocrbw[warm_idx] = pr.ocr_gbps;
            warm_idx++;
        }
    }

    double agg_out = agg_out_den > 0.0 ? (agg_out_num / agg_out_den) : 0.0;
    audit_stats_t ws = audit_compute_stats(w_ms, warm_reps);
    double copy_med = sb_median(c_ms, warm_reps);
    printf("MKL_SUMMARY solver=%s stage=0 n=%d nrhs=%d cores=%d cold1_ms=%.3f warm_med_ms=%.3f "
           "warm_min_ms=%.3f warm_max_ms=%.3f copy_ms=%.2f cold_tflops=%.4f tflops=%.4f "
           "R_HPL=%.3e GHz=%.4f ocrGB=%.4f ocrGBps=%.2f mux=%.6f "
           "peak_rss_GiB=%.3f rss_GiB=%.3f outside=%.6f\n",
           is_chol ? "CHOL" : "LU", n, nrhs, cores, cold1_ms, ws.median_ms, ws.min_ms, ws.max_ms,
           copy_med, do_cold ? (flops / (cold1_ms * 1e9)) : 0.0, flops / (ws.median_ms * 1e9),
           worst_hpl, sb_median(w_ghz, warm_reps), sb_median(w_ocr, warm_reps),
           sb_median(w_ocrbw, warm_reps), min_mux, sb_peak_rss_gib(), sb_rss_gib(), agg_out);

    sb_pmu_destroy(&pmu);
    free(ipiv);
    free(B0);
    free(X);
    audit_free_matrix(&A_work);
    audit_free_matrix(&A_orig);
    if (fabs(agg_out) > 0.5) {
        printf("VETO mkl agg outside=%.6f\n", agg_out);
        return 13;
    }
    return 0;
}
