#define _GNU_SOURCE
/* Independent PIE Complex ZGEMM driver for frozen arXiv v1 (1A) acceptance suite.
 * Supports ozaki_blas_zgemm (Performance) and ozaki_blas_zgemm_workspace (Balanced/Compact/Minimum).
 * Compiles to two separate zero-RPATH PIE binaries:
 *   z_oz  : links ONLY -lozaki_core -ldl -lm -pthread
 *   z_mkl : links ONLY -qopenmp -lmkl_rt -ldl -lm -pthread
 */
#include "measure_1a.h"
#include "ozaki_zgemm.h"
#include <inttypes.h>
#include <sched.h>
#ifdef USE_MKL
#include <mkl.h>
#include <omp.h>
#include <link.h>
static int loaded(struct dl_phdr_info *p, size_t sz, void *data) {
    (void)sz; (void)data;
    if (strstr(p->dlpi_name, "libmkl") || strstr(p->dlpi_name, "libiomp")) {
        char buf[PATH_MAX];
        if (!realpath(p->dlpi_name, buf)) exit(4);
        printf("VENDOR_PATH %s\n", buf);
    }
    if (strstr(p->dlpi_name, "libozaki")) exit(4);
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

static int parse_op(char c) {
    if (c == 'N' || c == 'n') return OZAKI_CBLAS_NO_TRANS;
    if (c == 'T' || c == 't') return OZAKI_CBLAS_TRANS;
    if (c == 'C' || c == 'c') return OZAKI_CONJ_TRANS;
    exit(1);
}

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
    double rel; size_t diff;
    if (audit_check_ref(file, c, count, &rel, &diff)) return 12;
    printf("CHECK fallback=0 ref=CHECK entries=%zu bit_diffs=%zu frob_vs_ZR=%.17g\n", count, diff, rel);
#ifdef USE_MKL
    return isfinite(rel) && rel < 1e-10 ? 0 : 12;
#else
    return diff || rel != 0.0 ? 12 : 0;
#endif
}

int main(int argc, char **argv) {
    if (argc != 4) return 1;
    setbuf(stdout, NULL);
    if (getenv("LD_PRELOAD")) return 4;
    int m = setting("M", setting("N", 16384));
    int n = setting("N", 16384), k = setting("K", n);
    int s = setting("S", 18), cores = setting("CORES", 64);
    int algo = setting("ALGO", OZAKI_ZGEMM_ALGO_2M);
    int mode = setting("WS_MODE", 0);
    size_t ws_max_mib = (size_t)setting("WS_MAX_MIB", 0);
    int use_ws = (getenv("WS_MODE") != NULL || ws_max_mib != 0);
    int iters = setting("REPS", 0);
    int warm = setting("WARM", 2), settle = setting("SETTLE", 2);
    double seconds = setting_d("SECS", 10.5);
    const char *op = getenv("OP") ? getenv("OP") : "NN";
    if (strlen(op) != 2) return 1;
    int ta = parse_op(op[0]), tb = parse_op(op[1]);
    ozaki_complex64_t alpha = {setting_d("ALPHA_RE", 1.0), setting_d("ALPHA_IM", 0.0)};
    ozaki_complex64_t beta  = {setting_d("BETA_RE", 0.0),  setting_d("BETA_IM", 0.0)};
    int save = atoi(argv[2]);
    if (m < 1 || n < 1 || k < 1 || cores < 1 || cores > 64 || seconds <= 0 || warm < 1 || settle < 0 || iters < 0)
        return 1;

    audit_cpu_topo_t topo;
    audit_detect_cpu_topo(&topo);
    int dual = cores > 32;
    if (topo.total_cpus != cores || topo.n_sock0 != (cores < 32 ? cores : 32) || topo.n_sock1 != cores - topo.n_sock0)
        return 5;
    Dl_info lib; char path[PATH_MAX];
#ifdef USE_MKL
    void *entry = (void *)cblas_zgemm;
    (void)use_ws;
    if (save || mode) return 5;
#else
    void *entry = use_ws ? (void *)ozaki_blas_zgemm_workspace : (void *)ozaki_blas_zgemm;
#endif
    if (!dladdr(entry, &lib) || !realpath(lib.dli_fname, path)) return 4;
    printf("LOAD path=%s expected=%s\n", path, argv[1]);
    if (strcmp(path, argv[1])) return 4;
#ifndef USE_MKL
    if (ozaki_amx_request_perm()) return 5;
#endif
    audit_mem_policy_t mem = dual ? AUDIT_MEM_SPLIT : AUDIT_MEM_NODE0;
    if (audit_set_process_mempolicy(mem, &topo)) return 5;
    printf("INPUT m=%d n=%d k=%d s=%d algo=%d mode=%d ws_max_mib=%zu nt=%d+%d mem=%s op=%s alpha=(%.3g,%.3g) beta=(%.3g,%.3g) prepack=0 warm=%d settle=%d reps=%d target=%.3f\n",
           m, n, k, s, algo, mode, ws_max_mib, topo.n_sock0, topo.n_sock1, audit_mem_policy_str(mem),
           op, alpha.re, alpha.im, beta.re, beta.im, warm, settle, iters, seconds);

    size_t mn2 = 2u * (size_t)m * (size_t)n;
    size_t mk2 = 2u * (size_t)m * (size_t)k;
    size_t kn2 = 2u * (size_t)k * (size_t)n;
    audit_matrix_buf_t a, b, c;
    if (audit_alloc_matrix(&c, mn2, mem, &topo) ||
        audit_alloc_matrix(&a, mk2, mem, &topo) ||
        audit_alloc_matrix(&b, kn2, mem, &topo)) return 6;
    audit_fill_rand_f64(a.data, mk2, 0x123456789abcdef0ULL);
    audit_fill_rand_f64(b.data, kn2, 0xfedcba9876543210ULL);
    audit_fill_rand_f64(c.data, mn2, 0x31879ULL);

    int lda = (ta == OZAKI_CBLAS_NO_TRANS) ? k : m;
    int ldb = (tb == OZAKI_CBLAS_NO_TRANS) ? n : k;
    counters(topo.active_node_mask);
    double tsc = audit_calibrate_tsc_ghz();
    long base = rss_kib();
    numa_pages("ABC");
    uint64_t plan0 = ns();
#ifdef USE_MKL
    char ver[256];
    mkl_get_version_string(ver, sizeof ver);
    printf("VENDOR %s\n", ver);
    mkl_set_dynamic(0); mkl_set_num_threads(cores);
    omp_set_dynamic(0); omp_set_num_threads(cores);
    if (mkl_get_dynamic() || mkl_get_max_threads() != cores || omp_get_dynamic()) return 7;
    mkl_verbose(1);
#else
    requested = usable = 0;
    ozaki_blas_ctx_t *ctx = ozaki_blas_ctx_create(cores, dual ? OZAKI_NUMA_DUAL : OZAKI_NUMA_SINGLE, 0, 0, 0, s);
    if (!ctx || ozaki_blas_ctx_num_threads(ctx) != cores || ozaki_blas_ctx_num_sockets(ctx) != 1 + dual) return 7;
    ozaki_zgemm_options_t opts;
    ozaki_zgemm_options_init(&opts);
    opts.s = s;
    opts.algo = algo;
    ozaki_workspace_t ws = {.mode = mode, .max_bytes = ws_max_mib << 20};
#endif
    uint64_t plan_ns = ns() - plan0, t0 = 0, t1 = 0, cold = 0, pre = 0;
#ifndef USE_MKL
    size_t reserved = 0;
    double ea = 0, sb = 0, eb = 0, amx = 0, crt = 0;
    int last_algo = -1, last_s = -1, last_fb = -1;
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
            for (int j = 0; j < nfds; ++j) if (audit_read_perf_fd(fd[j], &start[j])) return 3;
            t0 = ns();
        }
        uint64_t begin = ns();
#ifdef USE_MKL
        cblas_zgemm(CblasRowMajor, (CBLAS_TRANSPOSE)ta, (CBLAS_TRANSPOSE)tb,
                    m, n, k, &alpha, a.data, lda, b.data, ldb, &beta, c.data, n);
#else
        ozaki_zgemm_info_t info = {0};
        int rc = use_ws
            ? ozaki_blas_zgemm_workspace(ctx, OZAKI_ROW_MAJOR, ta, tb, m, n, k,
                                         alpha, (const ozaki_complex64_t *)a.data, lda,
                                         (const ozaki_complex64_t *)b.data, ldb,
                                         beta, (ozaki_complex64_t *)c.data, n, &opts, &ws, &info)
            : ozaki_blas_zgemm(ctx, OZAKI_ROW_MAJOR, ta, tb, m, n, k,
                               alpha, (const ozaki_complex64_t *)a.data, lda,
                               (const ozaki_complex64_t *)b.data, ldb,
                               beta, (ozaki_complex64_t *)c.data, n, &opts, &info);
        if (rc || !(info.amx_ms > 0) || ozaki_amx_fallback_count()) {
            printf("FAILED rc=%d amx=%.3f fallback=%zu\n", rc, info.amx_ms, (size_t)ozaki_amx_fallback_count());
            return 8;
        }
        last_algo = info.actual_algo; last_s = info.actual_s; last_fb = info.fell_back_imbalance;
        if (algo && (last_algo != algo || last_fb || (s && last_s != s))) {
            printf("VETO actual_algo=%d actual_s=%d fell_back=%d\n", last_algo, last_s, last_fb);
            return 8;
        }
        if (hot) {
            ea += info.enc_a_ms; sb += info.scale_b_ms; eb += info.enc_b_ms;
            amx += info.amx_ms; crt += info.crt_ms;
        }
#endif
        t1 = ns();
        if (!done) {
            cold = t1 - begin;
#ifdef USE_MKL
            mkl_verbose(0);
            int active = 0; unsigned long long mask = 0;
            #pragma omp parallel reduction(+:active) reduction(|:mask)
            { active++; int cid = sched_getcpu(); if (cid >= 0 && cid < 64) mask |= 1ULL << cid; }
            printf("TEAM active=%d mask=%llx dyn=%d max=%d\n", active, mask, mkl_get_dynamic(), mkl_get_max_threads());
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
    double ops_t = 8e-12 * (double)m * (double)n * (double)k;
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
    printf("TIME encA=%.10f scaleB=%.10f encB=%.10f amx=%.10f crt=%.10f actual_algo=%d actual_s=%d fell_back_imbalance=%d\n",
           ea / calls, sb / calls, eb / calls, amx / calls, crt / calls, last_algo, last_s, last_fb);
    ozaki_blas_memory_stats_t mstats = {0};
    if (ozaki_blas_ctx_memory_stats(ctx, &mstats)) return 9;
    size_t hot_alloc = (size_t)requested - reserved;
    printf("MEM logical=%zu aligned=%zu usable=%zu tot_ret=%zu zgemm_bytes=%zu plan_only=%zu scratch=%zu hot_alloc=%zu "
           "planM=%d planN=%d required=%zu retained=%zu\n",
           ozaki_blas_ctx_workspace_bytes(ctx), reserved, (size_t)usable,
           mstats.total_retained_bytes, mstats.zgemm_bytes, mstats.plan_bytes, mstats.worker_scratch_bytes, hot_alloc,
           ws.m_tile, ws.n_tile, ws.required_bytes, ws.retained_bytes);
    if (hot_alloc != 0 || !mstats.total_retained_bytes) return 9;
    /* Match the public single/dual-socket contract independently of max_bytes. */
    if (use_ws) {
        static const size_t gib[] = {0,18,10,6};
        if ((unsigned)mode > OZAKI_WS_MINIMUM) return 9;
        size_t cap = ws.max_bytes ? ws.max_bytes : (gib[mode] << (dual ? 30 : 29));
        printf("BUDGET mode=%d cap_bytes=%zu measured=%zu\n",
               mode, cap, mstats.total_retained_bytes);
        if (ws.retained_bytes != mstats.total_retained_bytes ||
            (cap && (ws.retained_bytes > cap || ws.required_bytes > cap))) return 9;
    }
#endif
    printf("SAMPLES_NS");
    for (int i = 0; i < calls; ++i) printf(" %" PRIu64, samples[i]);
    putchar('\n');
    numa_pages("hot");
#ifndef USE_MKL
    ozaki_blas_ctx_trim(ctx);
    printf("TRIM KiB=%ld ", rss_kib());
    ozaki_blas_ctx_destroy(ctx);
    printf("free_KiB=%ld\n", rss_kib());
#endif
    int rc = compare(argv[3], c.data, mn2, save);
    if (rc) return rc;
    if (!save && (fabs(outside) > 0.5 || (setting("FORMAL", 0) && sec < 10.0))) {
        printf("VETO sec=%.9f outside=%.9f\n", sec, outside);
        return 13;
    }
    return 0;
}
