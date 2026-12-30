#define _GNU_SOURCE
/* Independent PIE DSYRK benchmark driver for frozen arXiv v1 (1A) acceptance suite.
 * Compiles to two separate zero-RPATH PIE binaries:
 *   syrk_oz  : links ONLY -lozaki_core -ldl -lm -pthread
 *   syrk_mkl : links ONLY -qopenmp -lmkl_rt -ldl -lm -pthread
 *
 * ColMajor Lower NoTrans: C_lower := alpha * A * A^T + beta * C_lower
 *   A is N x K ColMajor (lda = N), C is N x N ColMajor (ldc = N).
 *   Canonical seeds: A=0x123456789abcdef0, C=0x31879.
 *   After timed window, resets C to C0 and runs one clean check call to verify
 *   both updated lower triangle and untouched upper triangle.
 *
 * Usage: syrk_oz|syrk_mkl <expected_so> <save:0|1> <ref_file>
 * Env:   N=20480 K=2048 S=16 CORES=64 ALPHA=-1 BETA=1 WARM=2 SETTLE=2 SECS=10.5 FORMAL=1
 */
#include "measure_1a.h"
#include <inttypes.h>
#include <sched.h>
#ifdef USE_MKL
#include <mkl.h>
#include <omp.h>
#include <link.h>
static int loaded(struct dl_phdr_info *p, size_t sz, void *data) {
    (void)sz;
    (void)data;
    if (p->dlpi_name && (strstr(p->dlpi_name, "libmkl") || strstr(p->dlpi_name, "libiomp"))) {
        char buf[PATH_MAX];
        if (!realpath(p->dlpi_name, buf)) exit(4);
        printf("VENDOR_PATH %s\n", buf);
    }
    if (p->dlpi_name && strstr(p->dlpi_name, "libozaki")) exit(4);
    return 0;
}
#endif

static uint64_t ns(void) {
    struct timespec t;
    if (clock_gettime(CLOCK_MONOTONIC, &t)) exit(3);
    return (uint64_t)t.tv_sec * 1000000000ULL + (uint64_t)t.tv_nsec;
}
static int setting(const char *k, int d) { return getenv(k) ? atoi(getenv(k)) : d; }
static double setting_d(const char *k, double d) { return getenv(k) ? atof(getenv(k)) : d; }

static int compare(const char *file, double *c, size_t count, int save) {
    if (strcmp(file, "/dev/null") == 0 && !save) {
        printf("CHECK fallback=0 ref=SKIP entries=%zu\n", count);
        return 0;
    }
    if (save) {
        if (audit_save_ref(file, c, count)) return 11;
        printf("CHECK fallback=0 ref=SAVE entries=%zu\n", count);
        return 0;
    }
    double rel;
    size_t diff;
    if (audit_check_ref(file, c, count, &rel, &diff)) return 12;
    printf("CHECK fallback=0 ref=CHECK entries=%zu bit_diffs=%zu frob_vs_R=%.17g\n", count, diff, rel);
#ifdef USE_MKL
    return (isfinite(rel) && rel < 1e-10) ? 0 : 12;
#else
    return (diff || rel != 0.0) ? 12 : 0;
#endif
}

int main(int argc, char **argv) {
    if (argc != 4) return 1;
    setbuf(stdout, NULL);
    if (getenv("LD_PRELOAD")) return 4;

    int n = setting("N", 20480);
    int k = setting("K", 2048);
    int s = setting("S", 16);
    int cores = setting("CORES", 64);
    double alpha = setting_d("ALPHA", -1.0);
    double beta  = setting_d("BETA", 1.0);
    int iters = setting("REPS", 0);
    int warm = setting("WARM", 2), settle = setting("SETTLE", 2);
    double seconds = setting_d("SECS", 10.5);
    int save = atoi(argv[2]);

    if (n < 64 || k < 64 || s < 0 || cores < 1 || cores > 64 || seconds <= 0 ||
        warm < 1 || settle < 0 || iters < 0)
        return 1;
    if (beta != 0.0 && fabs(beta) > 1.0 && iters != 1) {
        fprintf(stderr, "ERROR: |beta|>1 requires REPS=1 to avoid overflow\n");
        return 1;
    }

    audit_cpu_topo_t topo;
    audit_detect_cpu_topo(&topo);
    int dual = cores > 32;
    if (topo.total_cpus != cores ||
        topo.n_sock0 != (cores < 32 ? cores : 32) ||
        topo.n_sock1 != cores - topo.n_sock0)
        return 5;

    Dl_info lib;
    char path[PATH_MAX];
#ifdef USE_MKL
    if (save) return 5;
    void *entry = (void *)cblas_dsyrk;
#else
    void *entry = (void *)ozaki_numa_dsyrk_lower;
#endif
    if (!dladdr(entry, &lib) || !realpath(lib.dli_fname, path)) return 4;
    printf("LOAD path=%s expected=%s\n", path, argv[1]);
    if (strcmp(path, argv[1])) return 4;
#ifndef USE_MKL
    if (ozaki_amx_request_perm()) return 5;
#endif

    audit_mem_policy_t mem = dual ? AUDIT_MEM_SPLIT : AUDIT_MEM_NODE0;
    if (audit_set_process_mempolicy(mem, &topo)) return 5;

    printf("INPUT op=%s n=%d k=%d s=%d nt=%d+%d mem=%s alpha=%.6g beta=%.6g "
           "warm=%d settle=%d reps=%d target=%.3f\n",
#ifdef USE_MKL
           "MKL_DSYRK_L",
#else
           "DSYRK_L",
#endif
           n, k, s, topo.n_sock0, topo.n_sock1, audit_mem_policy_str(mem),
           alpha, beta, warm, settle, iters, seconds);

    size_t nn = (size_t)n * (size_t)n;
    size_t nk = (size_t)n * (size_t)k;
    audit_matrix_buf_t a, c;
    if (audit_alloc_matrix(&c, nn, mem, &topo) ||
        audit_alloc_matrix(&a, nk, mem, &topo))
        return 6;
    audit_fill_rand_f64(a.data, nk, 0x123456789abcdef0ULL);
    audit_fill_rand_f64(c.data, nn, 0x31879ULL);

    counters(topo.active_node_mask);
    double tsc = audit_calibrate_tsc_ghz();
    long base = rss_kib();
    numa_pages("AC");

    uint64_t plan0 = ns();
#ifdef USE_MKL
    char ver[256];
    mkl_get_version_string(ver, sizeof ver);
    printf("VENDOR %s\n", ver);
    mkl_set_dynamic(0);
    mkl_set_num_threads(cores);
    omp_set_dynamic(0);
    omp_set_num_threads(cores);
    if (mkl_get_dynamic() || mkl_get_max_threads() != cores || omp_get_dynamic()) return 7;
    mkl_verbose(1);
#else
    int s_ctx = s > 0 ? s : 16;
    requested = usable = 0;
    ozaki_blas_ctx_t *ctx = ozaki_blas_ctx_create(
        cores, dual ? OZAKI_NUMA_DUAL : OZAKI_NUMA_SINGLE, 0, 0, 0, s_ctx);
    if (!ctx || ozaki_blas_ctx_num_threads(ctx) != cores ||
        ozaki_blas_ctx_num_sockets(ctx) != 1 + dual)
        return 7;
#endif
    uint64_t plan_ns = ns() - plan0, t0 = 0, t1 = 0, cold = 0, pre = 0;
#ifndef USE_MKL
    size_t reserved = 0;
    double sb = 0, eb = 0, ea = 0, amx = 0, crt = 0;
#endif
    double outside = 0, cpu = 0;
    int calls = 0, done = 0;
    struct rusage ru;
    static uint64_t samples[8192];
    static double samples_ms[8192];

    for (;;) {
        if (done == warm) pre = ns();
        int hot = done >= warm && (t0 || ns() - pre >= (uint64_t)settle * 1000000000ULL);
        if (hot && !t0) {
#ifndef USE_MKL
            reserved = requested;
#endif
            outside = outside_seconds();
            if (getrusage(RUSAGE_SELF, &ru)) return 3;
            cpu = ru.ru_utime.tv_sec + 1e-6 * ru.ru_utime.tv_usec;
            for (int j = 0; j < nfds; j++)
                if (audit_read_perf_fd(fd[j], &start[j])) return 3;
            t0 = ns();
        }
        uint64_t begin = ns();
#ifdef USE_MKL
        cblas_dsyrk(CblasColMajor, CblasLower, CblasNoTrans, n, k, alpha, a.data, n, beta, c.data, n);
#else
        ozaki_amx_profile_t prof = {0};
        int rc = ozaki_numa_dsyrk_lower(ctx, n, k, alpha, a.data, n, beta, c.data, n, s, &prof);
        if (rc || !(prof.amx_gemm_mod_ms > 0) || ozaki_amx_fallback_count()) {
            printf("FAILED rc=%d fallback=%zu\n", rc, (size_t)ozaki_amx_fallback_count());
            return 8;
        }
        if (hot) {
            sb  += prof.scale_b_ms;
            eb  += prof.encode_pack_b_ms;
            ea  += prof.encode_pack_a_ms;
            amx += prof.amx_gemm_mod_ms;
            crt += prof.ifma_crt_ms;
        }
#endif
        t1 = ns();
        if (!done) {
            cold = t1 - begin;
#ifdef USE_MKL
            mkl_verbose(0);
            int active = 0;
            unsigned long long mask = 0;
            #pragma omp parallel reduction(+:active) reduction(|:mask)
            {
                active++;
                int cid = sched_getcpu();
                if (cid >= 0 && cid < 64) mask |= 1ULL << cid;
            }
            printf("TEAM active=%d mask=%llx dyn=%d max=%d\n",
                   active, mask, mkl_get_dynamic(), mkl_get_max_threads());
            if (active != cores || __builtin_popcountll(mask) != cores) return 7;
            dl_iterate_phdr(loaded, NULL);
#else
            unsetenv("OZAKI_VERBOSE");
#endif
        }
        done++;
        if (hot) {
            if (calls >= 8192) return 2;
            samples[calls] = t1 - begin;
            samples_ms[calls] = (double)(t1 - begin) * 1e-6;
            calls++;
            if (iters ? calls == iters : (double)(t1 - t0) >= seconds * 1e9) break;
        }
    }

    double sec = (double)(t1 - t0) * 1e-9;
    audit_stats_t st = audit_compute_stats(samples_ms, calls);
    double ops_t = 1e-12 * (double)n * (double)n * (double)k;
    double mean_tf = ops_t * (double)calls / sec;
    double med_tf  = (st.median_ms > 0.0) ? (ops_t / (st.median_ms * 1e-3)) : 0.0;
    measure(tsc, calls, sec);
    outside = (outside_seconds() - outside) / sec;
    if (getrusage(RUSAGE_SELF, &ru)) return 3;
    cpu = (ru.ru_utime.tv_sec + 1e-6 * ru.ru_utime.tv_usec - cpu) / sec;
    long end = rss_kib();
    printf("outside=%.9f cpu=%.5f calls=%d wall_ns=%" PRIu64 " plan_ns=%" PRIu64 " cold_ns=%" PRIu64
           " settle_calls=%d mean_ms=%.4f med_ms=%.4f tf=%.10f med_tf=%.10f base_KiB=%ld end_KiB=%ld peak_KiB=%ld\n",
           outside, cpu, calls, t1 - t0, plan_ns, cold, done - warm - calls,
           (sec * 1e3) / calls, st.median_ms, mean_tf, med_tf, base, end, ru.ru_maxrss);
#ifndef USE_MKL
    printf("TIME scaleB=%.10f packB=%.10f b2a=%.10f amx=%.10f crt=%.10f\n",
           sb / calls, eb / calls, ea / calls, amx / calls, crt / calls);
    size_t live = ozaki_blas_ctx_plan_bytes(ctx);
    ozaki_blas_memory_stats_t mstats = {0};
    (void)ozaki_blas_ctx_memory_stats(ctx, &mstats);
    size_t hot_alloc = (size_t)requested - reserved;
    printf("MEM logical=%zu aligned=%zu usable=%zu live=%zu tot_ret=%zu plan_only=%zu scratch=%zu hot_alloc=%zu\n",
           ozaki_blas_ctx_workspace_bytes(ctx), reserved, (size_t)usable, live,
           mstats.total_retained_bytes, mstats.plan_bytes, mstats.worker_scratch_bytes, hot_alloc);
    if (!reserved || hot_alloc != 0) return 9;
#endif
    printf("SAMPLES_NS");
    for (int i = 0; i < calls; i++) printf(" %" PRIu64, samples[i]);
    putchar('\n');
    numa_pages("hot");

    /* Single clean check call from canonical C0 to verify lower triangle + untouched upper triangle */
    if (beta != 0.0) {
        audit_fill_rand_f64(c.data, nn, 0x31879ULL);
#ifdef USE_MKL
        cblas_dsyrk(CblasColMajor, CblasLower, CblasNoTrans, n, k, alpha, a.data, n, beta, c.data, n);
#else
        int rc_chk = ozaki_numa_dsyrk_lower(ctx, n, k, alpha, a.data, n, beta, c.data, n, s, NULL);
        if (rc_chk || ozaki_amx_fallback_count()) return 8;
#endif
    }

#ifndef USE_MKL
    ozaki_blas_ctx_trim(ctx);
    if (ozaki_blas_ctx_workspace_bytes(ctx)) return 10;
    printf("TRIM KiB=%ld ", rss_kib());
    ozaki_blas_ctx_destroy(ctx);
    printf("free_KiB=%ld\n", rss_kib());
#endif
    int rc = compare(argv[3], c.data, nn, save);
    if (rc) return rc;
    if (!save && (fabs(outside) > 0.5 || (setting("FORMAL", 0) && sec < 10.0))) {
        printf("VETO sec=%.9f outside=%.9f\n", sec, outside);
        return 13;
    }
    return 0;
}
