#define _GNU_SOURCE

#include "bench_standalone.h"

#if defined(BLAS_ENGINE_MKL)
#include <mkl.h>
#define ENGINE_NAME "mkl"
#elif defined(BLAS_ENGINE_OPENBLAS)
#include <cblas.h>
#define ENGINE_NAME "openblas"
#else
#error "Compile with -DBLAS_ENGINE_MKL or -DBLAS_ENGINE_OPENBLAS"
#endif

static const char *env_or_unset(const char *k) {
    const char *v = getenv(k);
    return (v && *v) ? v : "unset";
}

static void print_engine_banner(int req_threads, int actual_threads,
                                const char *order_str, audit_mem_policy_t mem,
                                const audit_cpu_topo_t *topo,
                                const audit_telemetry_t *tel) {
#if defined(BLAS_ENGINE_MKL)
    char ver[256];
    MKL_Get_Version_String(ver, (int)sizeof(ver));
    printf("# AUDIT_META engine=mkl version=\"%s\"\n", ver);
    printf("# AUDIT_ENV KMP_AFFINITY=%s KMP_BLOCKTIME=%s OMP_PROC_BIND=%s OMP_PLACES=%s OMP_WAIT_POLICY=%s MKL_DYNAMIC=%s\n",
           env_or_unset("KMP_AFFINITY"), env_or_unset("KMP_BLOCKTIME"),
           env_or_unset("OMP_PROC_BIND"), env_or_unset("OMP_PLACES"),
           env_or_unset("OMP_WAIT_POLICY"), env_or_unset("MKL_DYNAMIC"));
#elif defined(BLAS_ENGINE_OPENBLAS)
    printf("# AUDIT_META engine=openblas corename=\"%s\" config=\"%s\"\n",
           openblas_get_corename(), openblas_get_config());
    printf("# AUDIT_ENV OPENBLAS_NUM_THREADS=%s OPENBLAS_CORETYPE=%s\n",
           env_or_unset("OPENBLAS_NUM_THREADS"), env_or_unset("OPENBLAS_CORETYPE"));
#endif
    printf("# AUDIT_TOPO req_threads=%d actual_threads=%d aff_cpus=%d nodes=%d s0_cpus=%d s1_cpus=%d "
           "order=%s mem=%s tsc_ghz=%.4f perf_hw=%d rapl=%d\n",
           req_threads, actual_threads, topo->total_cpus, topo->num_nodes,
           topo->n_sock0, topo->n_sock1, order_str, audit_mem_policy_str(mem),
           tel->tsc_ghz, tel->perf_ok, tel->rapl_readable);
    fflush(stdout);
}

int main(int argc, char **argv) {
    audit_cpu_topo_t topo;
    audit_detect_cpu_topo(&topo);

    const char *order_str = "row";
    standalone_options_t o = standalone_defaults(topo.total_cpus, 1e-13);

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--order") == 0 && i + 1 < argc) {
            order_str = argv[++i];
        } else if (i + 1 < argc && standalone_option(&o, argv[i], argv[i + 1])) {
            ++i;
        } else {
            fprintf(stderr, "Usage: %s [--order row|col] [--mem node0|split|interleave] "
                            "[--threads T] [--sizes N1,N2,...] [--warmup W] [--iters I] "
                            "[--steady-sec S] [--pre-steady-sec P] [--tag NAME] "
                            "[--save-ref FILE] [--check-ref FILE] [--tol E]\n", argv[0]);
            return 2;
        }
    }

    const double pre_steady_sec = standalone_settle(&o);

    CBLAS_LAYOUT layout = CblasRowMajor;
    if (strcmp(order_str, "col") == 0) {
        layout = CblasColMajor;
    } else if (strcmp(order_str, "row") != 0) {
        fprintf(stderr, "ERROR: invalid --order (use row|col)\n");
        return 2;
    }

    /* Set process NUMA policy BEFORE BLAS spawns threads or allocates internal pools */
    (void)audit_set_process_mempolicy(o.mem, &topo);

    /* Open perf_event_open (inherit=1) BEFORE BLAS worker pool creation */
    audit_telemetry_t tel;
    audit_telemetry_init(&tel, &topo);

#if defined(BLAS_ENGINE_MKL)
    mkl_set_dynamic(0);
    mkl_set_num_threads(o.threads);
    int actual_threads = mkl_get_max_threads();
#elif defined(BLAS_ENGINE_OPENBLAS)
    openblas_set_num_threads(o.threads);
    int actual_threads = openblas_get_num_threads();
#endif

    print_engine_banner(o.threads, actual_threads, order_str, o.mem, &topo, &tel);

    int exit_rc = 0;
    for (int si = 0; si < o.nsizes; ++si) {
        int N = o.sizes[si];
        size_t elems = (size_t)N * (size_t)N;
        double ops = 2.0 * (double)N * (double)N * (double)N;

        standalone_matrices_t mat;
        if (standalone_init(&mat, N, o.mem, &topo)) {
            exit_rc = 1;
            break;
        }

        /* Warmup iterations (also spawns BLAS worker threads so they inherit perf counters) */
        for (int w = 0; w < o.warmup; ++w) {
            cblas_dgemm(layout, CblasNoTrans, CblasNoTrans, N, N, N,
                        1.0, mat.a.data, N, mat.b.data, N, 0.0, mat.c.data, N);
        }

        /* Optional pre-steady settle window (lets PL2 -> PL1 clocks settle before sampling) */
        if (pre_steady_sec > 0.0) {
            double tp0 = audit_now_sec();
            while (audit_now_sec() - tp0 < pre_steady_sec) {
                cblas_dgemm(layout, CblasNoTrans, CblasNoTrans, N, N, N,
                            1.0, mat.a.data, N, mat.b.data, N, 0.0, mat.c.data, N);
            }
        }

        /* Timed window (fixed iters OR steady-state duration) */
        int cap = (o.steady_sec > 0.0) ? 4096 : o.iters;
        double *times_ms = (double *)malloc((size_t)cap * sizeof(double));
        if (!times_ms) {
            standalone_free(&mat);
            exit_rc = 1;
            break;
        }
        int n_done = 0;

        audit_telemetry_start(&tel, (o.steady_sec > 0.0) ? 1 : 0);
        double win0 = audit_now_sec();
        int failed = 0;
        do {
            double t0 = audit_now_ms();
            cblas_dgemm(layout, CblasNoTrans, CblasNoTrans, N, N, N,
                        1.0, mat.a.data, N, mat.b.data, N, 0.0, mat.c.data, N);
            double dt = audit_now_ms() - t0;
            if (n_done == cap) {
                if (cap > INT_MAX / 2) { failed = 1; break; }
                cap *= 2;
                double *t = realloc(times_ms, (size_t)cap * sizeof(*t));
                if (!t) { failed = 1; break; }
                times_ms = t;
            }
            times_ms[n_done++] = dt;
        } while (o.steady_sec > 0.0 ? audit_now_sec() - win0 < o.steady_sec : n_done < o.iters);
        double win_wall_s = audit_now_sec() - win0;
        audit_telemetry_stop(&tel);

        audit_stats_t st = audit_compute_stats(times_ms, n_done);
        if (failed || st.n != n_done) {
            free(times_ms);
            standalone_free(&mat);
            exit_rc = 1;
            break;
        }
        double gf_med  = (st.median_ms > 0.0) ? (ops / (st.median_ms * 1e6)) : 0.0;
        double gf_mean = (st.mean_ms > 0.0)   ? (ops / (st.mean_ms * 1e6))   : 0.0;
        double gf_max  = (st.min_ms > 0.0)    ? (ops / (st.min_ms * 1e6))    : 0.0;
        double c_fnorm = audit_frob_norm(mat.c.data, elems);

        char ref_buf[128];
        if (standalone_reference(&o, si == o.nsizes - 1, 1, 0, o.ref_tol,
                                 mat.c.data, elems, ref_buf)) exit_rc = 1;

        char rapl_buf[32];
        if (tel.rapl_valid) {
            snprintf(rapl_buf, sizeof(rapl_buf), "%.1f", tel.rapl_total_w);
        } else {
            snprintf(rapl_buf, sizeof(rapl_buf), "NA(root_only)");
        }

        printf("AUDIT_ROW engine=%s tag=%s threads=%d topo=%d+%d order=%s mem=%s N=%d "
               "calls=%d wall_s=%.3f min_ms=%.3f med_ms=%.3f mean_ms=%.3f p90_ms=%.3f max_ms=%.3f iqr_ms=%.3f "
               "gf_med=%.1f gf_mean=%.1f gf_peak=%.1f "
               "f_hw_ghz=%.3f aperf_ghz=%.3f temp_s0=%.1f temp_s1=%.1f rapl_w=%s "
               "c_norm=%.6e %s\n",
               ENGINE_NAME, o.tag, o.threads, topo.n_sock0, topo.n_sock1, order_str, audit_mem_policy_str(o.mem), N,
               n_done, win_wall_s, st.min_ms, st.median_ms, st.mean_ms, st.p90_ms, st.max_ms, st.iqr_ms,
               gf_med, gf_mean, gf_max,
               tel.f_hw_ghz, tel.aperf_mean_ghz, tel.temp_s0_c, tel.temp_s1_c, rapl_buf,
               c_fnorm, ref_buf);
        fflush(stdout);

        free(times_ms);
        standalone_free(&mat);
    }

    audit_telemetry_destroy(&tel);
    return exit_rc;
}
