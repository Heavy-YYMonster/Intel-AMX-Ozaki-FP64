#define _GNU_SOURCE
/* Standalone single-factor Fig. 8 ablation driver (links frozen CORE_STATIC_OBJS,
 * zero external BLAS, zero source edits).
 * Uses the exact production dual-socket split_fused encode path
 * (ozaki_amx_prepack_b_and_enca_cols_dual_ex + ozaki_amx_dgemm_prepacked_ab_ex)
 * so EVERY (kc, pm, m_sb_rows, n_sb_cols, use_bytes, force_l2_kib) point shares
 * identical encoding, CRT, PMU (mux=1.000), and bit-exact verification.
 *
 * Usage: ablation_1a <expected_exe> <save:0|1> <ref_file>
 * Env:   M=16384 N=16384 K=16384 S=16 CORES=64
 *        KC=1024 PM=1 M_SB_ROWS=2048 N_SB_COLS=16384 USE_BYTES=1 FORCE_L2_KIB=2048
 *        WARM=2 SETTLE=2 SECS=10.5 FORMAL=1 REPS=0
 */
#include "measure_1a.h"
#include "ozaki_asm_profile.h"

#include <inttypes.h>
#include <pthread.h>
#include <sched.h>

extern void ozaki_amx_set_l2_bytes(size_t l2_bytes);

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
    return (diff || rel != 0.0) ? 12 : 0;
}

typedef struct {
    ozaki_amx_plan_t *plan;
    int M, N, K, j_start, j_end, s, kb_workers, ml3, flags;
    const ozaki_amx_config_t *cfg;
    const double *A, *B;
    double *C;
    int8_t *peer_b_pack;
    int cpu_pin;
    pthread_barrier_t *bar_prep_go, *bar_prep_done;
    pthread_barrier_t *bar_gemm_go, *bar_gemm_done;
    volatile int stop;
    ozaki_amx_profile_t prep_prof;
    ozaki_amx_profile_t gemm_prof;
    int rc_prep, rc_gemm;
} s1_loop_t;

static void *s1_worker_thread(void *raw) {
    s1_loop_t *w = (s1_loop_t *)raw;
    if (w->cpu_pin >= 0) (void)ozaki_amx_pin_cpu(w->cpu_pin);
    for (;;) {
        pthread_barrier_wait(w->bar_prep_go);
        if (w->stop) break;
        memset(&w->prep_prof, 0, sizeof(w->prep_prof));
        w->rc_prep = ozaki_amx_prepack_b_and_enca_cols_dual_ex(
            w->plan, OZAKI_NO_TRANS, w->M, w->A, w->K,
            OZAKI_NO_TRANS, w->K, w->N, w->j_start, w->j_end, w->B, w->N,
            w->s, w->cfg, w->kb_workers, 0, w->peer_b_pack, &w->prep_prof);
        pthread_barrier_wait(w->bar_prep_done);

        pthread_barrier_wait(w->bar_gemm_go);
        memset(&w->gemm_prof, 0, sizeof(w->gemm_prof));
        w->rc_gemm = ozaki_amx_dgemm_prepacked_ab_ex(
            w->plan, w->M, w->N, w->K, 1.0, 0.0, w->C, w->N,
            w->s, w->cfg, 0, w->ml3, w->flags, &w->gemm_prof);
        pthread_barrier_wait(w->bar_gemm_done);
    }
    return NULL;
}

int main(int argc, char **argv) {
    if (argc != 4) return 1;
    setbuf(stdout, NULL);
    if (getenv("LD_PRELOAD")) return 4;

    int m = setting("M", 16384);
    int n = setting("N", 16384);
    int k = setting("K", 16384);
    int s = setting("S", 16);
    int cores = setting("CORES", 64);
    int kc = setting("KC", 1024);
    int pm = setting("PM", 1);
    int m_sb_rows = setting("M_SB_ROWS", 2048);
    int n_sb_cols = setting("N_SB_COLS", 16384);
    int use_bytes = setting("USE_BYTES", 1);
    int force_l2 = setting("FORCE_L2_KIB", 2048);
    int iters = setting("REPS", 0);
    int warm = setting("WARM", 2), settle = setting("SETTLE", 2);
    double seconds = setting_d("SECS", 10.5);
    int save = atoi(argv[2]);

    if (cores != 64 || (m % 64) != 0 || (n % 64) != 0 || (k % 64) != 0 ||
        (kc % 64) != 0 || kc < 64 || pm < 1 || pm > 15 ||
        (m_sb_rows % 32) != 0 || (n_sb_cols % 32) != 0)
        return 1;

    audit_cpu_topo_t topo;
    audit_detect_cpu_topo(&topo);
    if (topo.total_cpus != 64 || topo.n_sock0 != 32 || topo.n_sock1 != 32) return 5;

    Dl_info lib;
    char path[PATH_MAX];
    if (!dladdr((void *)ozaki_amx_dgemm_prepacked_ab_ex, &lib) || !realpath(lib.dli_fname, path)) return 4;
    printf("LOAD path=%s expected=%s\n", path, argv[1]);
    if (strcmp(path, argv[1])) return 4;
    if (ozaki_amx_request_perm()) return 5;

    if (audit_set_process_mempolicy(AUDIT_MEM_SPLIT, &topo)) return 5;
    if (force_l2 > 0) ozaki_amx_set_l2_bytes((size_t)force_l2 << 10);

    int ml3 = (m_sb_rows / 32) | ((n_sb_cols / 32) << 16);
    int flags = OZAKI_L3_GRID_FLAGS(pm) | (use_bytes ? OZAKI_BYTE_PARTIALS : 0);
    ozaki_amx_config_t cfg = ozaki_amx_default_config();
    cfg.kc = kc;
    cfg.stream_b = 1;

    printf("INPUT kind=ablation m=%d n=%d k=%d s=%d kc=%d pm=%d sb=%dx%d bytes=%d force_l2_kib=%d "
           "flags=%d ml3=%d warm=%d settle=%d reps=%d target=%.3f\n",
           m, n, k, s, kc, pm, m_sb_rows, n_sb_cols, use_bytes, force_l2,
           flags, ml3, warm, settle, iters, seconds);

    size_t mn = (size_t)m * (size_t)n;
    size_t mk = (size_t)m * (size_t)k;
    size_t kn = (size_t)k * (size_t)n;
    audit_matrix_buf_t a, b, c;
    if (audit_alloc_matrix(&c, mn, AUDIT_MEM_SPLIT, &topo) ||
        audit_alloc_matrix(&a, mk, AUDIT_MEM_SPLIT, &topo) ||
        audit_alloc_matrix(&b, kn, AUDIT_MEM_SPLIT, &topo))
        return 6;
    audit_fill_rand_f64(a.data, mk, 0x123456789abcdef0ULL);
    audit_fill_rand_f64(b.data, kn, 0xfedcba9876543210ULL);
    audit_fill_rand_f64(c.data, mn, 0x31879ULL);

    counters(topo.active_node_mask);
    double tsc = audit_calibrate_tsc_ghz();
    long base = rss_kib();
    numa_pages("ABC");

    int m0 = m / 2, m1 = m - m0;
    int np = ((n + 31) / 32) * 32;
    int j_half = ((np / 32) / 2) * 32;
    int kb_workers = 20; /* matches resolve_env_encb_split(32) */

    requested = usable = 0;
    uint64_t plan0 = ns();
    ozaki_amx_plan_t *p0 = ozaki_amx_plan_create_pinned(32, topo.cpus_sock0, 1, m0, n, k, s);
    ozaki_amx_plan_t *p1 = ozaki_amx_plan_create_pinned(32, topo.cpus_sock1, 1, m1, n, k, s);
    if (!p0 || !p1) return 7;
    int8_t  *bp0 = ozaki_amx_plan_b_pack_mut(p0);
    int8_t  *bp1 = ozaki_amx_plan_b_pack_mut(p1);
    int32_t *nu0 = ozaki_amx_plan_nu_mut(p0);
    int32_t *nu1 = ozaki_amx_plan_nu_mut(p1);
    uint8_t *cf0 = ozaki_amx_plan_col_fast_mut(p0);
    uint8_t *cf1 = ozaki_amx_plan_col_fast_mut(p1);
    if (!bp0 || !bp1 || !nu0 || !nu1 || !cf0 || !cf1) return 7;

    pthread_barrier_t b_pg, b_pd, b_gg, b_gd;
    pthread_barrier_init(&b_pg, NULL, 2);
    pthread_barrier_init(&b_pd, NULL, 2);
    pthread_barrier_init(&b_gg, NULL, 2);
    pthread_barrier_init(&b_gd, NULL, 2);

    s1_loop_t w1 = {
        .plan = p1, .M = m1, .N = n, .K = k, .j_start = j_half, .j_end = np, .s = s,
        .kb_workers = kb_workers, .ml3 = ml3, .flags = flags, .cfg = &cfg,
        .A = a.data + (size_t)m0 * (size_t)k, .B = b.data, .C = c.data + (size_t)m0 * (size_t)n,
        .peer_b_pack = bp0, .cpu_pin = topo.cpus_sock1[0],
        .bar_prep_go = &b_pg, .bar_prep_done = &b_pd,
        .bar_gemm_go = &b_gg, .bar_gemm_done = &b_gd, .stop = 0
    };
    pthread_t th1;
    if (pthread_create(&th1, NULL, s1_worker_thread, &w1) != 0) return 7;
    (void)ozaki_amx_pin_cpu(topo.cpus_sock0[0]);

    uint64_t plan_ns = ns() - plan0, t0 = 0, t1 = 0, cold = 0, pre = 0;
    size_t reserved = 0;
    double sa = 0, ea = 0, sb = 0, eb = 0, amx = 0, crt = 0;
    double outside = 0, cpu = 0;
    int calls = 0, done = 0;
    struct rusage ru;
    static uint64_t samples[8192];
    static double samples_ms[8192];

    for (;;) {
        if (done == warm) pre = ns();
        int hot = done >= warm && (t0 || ns() - pre >= (uint64_t)settle * 1000000000ULL);
        if (hot && !t0) {
            reserved = requested;
            outside = outside_seconds();
            if (getrusage(RUSAGE_SELF, &ru)) return 3;
            cpu = ru.ru_utime.tv_sec + 1e-6 * ru.ru_utime.tv_usec;
            for (int j = 0; j < nfds; j++)
                if (audit_read_perf_fd(fd[j], &start[j])) return 3;
            t0 = ns();
        }
        uint64_t begin = ns();
        ozaki_amx_profile_t prep0 = {0}, gemm0 = {0};

        pthread_barrier_wait(&b_pg);
        int rc0p = ozaki_amx_prepack_b_and_enca_cols_dual_ex(
            p0, OZAKI_NO_TRANS, m0, a.data, k,
            OZAKI_NO_TRANS, k, n, 0, j_half, b.data, n,
            s, &cfg, kb_workers, 0, bp1, &prep0);
        pthread_barrier_wait(&b_pd);
        if (rc0p || w1.rc_prep) return 8;

        /* Exchange nu/col_fast across sockets */
        if (n > j_half) {
            memcpy(nu0 + j_half, nu1 + j_half, (size_t)(n - j_half) * sizeof(int32_t));
            memcpy(cf0 + j_half, cf1 + j_half, (size_t)(n - j_half) * sizeof(uint8_t));
        }
        if (j_half > 0) {
            memcpy(nu1, nu0, (size_t)j_half * sizeof(int32_t));
            memcpy(cf1, cf0, (size_t)j_half * sizeof(uint8_t));
        }

        pthread_barrier_wait(&b_gg);
        int rc0g = ozaki_amx_dgemm_prepacked_ab_ex(
            p0, m0, n, k, 1.0, 0.0, c.data, n, s, &cfg, 0, ml3, flags, &gemm0);
        pthread_barrier_wait(&b_gd);
        if (rc0g || w1.rc_gemm || ozaki_amx_fallback_count()) return 8;

        t1 = ns();
        if (hot) {
            sa += fmax(prep0.scale_a_ms, w1.prep_prof.scale_a_ms);
            ea += fmax(prep0.encode_pack_a_ms, w1.prep_prof.encode_pack_a_ms);
            sb += fmax(prep0.scale_b_ms, w1.prep_prof.scale_b_ms);
            eb += fmax(prep0.encode_pack_b_ms, w1.prep_prof.encode_pack_b_ms);
            amx += fmax(gemm0.amx_gemm_mod_ms, w1.gemm_prof.amx_gemm_mod_ms);
            crt += fmax(gemm0.ifma_crt_ms, w1.gemm_prof.ifma_crt_ms);
        }
        if (!done) cold = t1 - begin;
        done++;
        if (hot) {
            if (calls >= 8192) return 2;
            samples[calls] = t1 - begin;
            samples_ms[calls] = (double)(t1 - begin) * 1e-6;
            calls++;
            if (iters ? calls == iters : (double)(t1 - t0) >= seconds * 1e9) break;
        }
    }

    w1.stop = 1;
    pthread_barrier_wait(&b_pg);
    pthread_join(th1, NULL);
    pthread_barrier_destroy(&b_pg);
    pthread_barrier_destroy(&b_pd);
    pthread_barrier_destroy(&b_gg);
    pthread_barrier_destroy(&b_gd);

    double sec = (double)(t1 - t0) * 1e-9;
    audit_stats_t st = audit_compute_stats(samples_ms, calls);
    double ops_t = 2e-12 * (double)m * (double)n * (double)k;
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
    printf("TIME scaleA=%.10f packA=%.10f scaleB=%.10f packB=%.10f amx=%.10f crt=%.10f\n",
           sa / calls, ea / calls, sb / calls, eb / calls, amx / calls, crt / calls);
    size_t hot_alloc = (size_t)requested - reserved;
    printf("MEM logical=%zu aligned=%zu usable=%zu hot_alloc=%zu\n",
           ozaki_amx_plan_workspace_bytes(p0) + ozaki_amx_plan_workspace_bytes(p1),
           reserved, (size_t)usable, hot_alloc);
    if (hot_alloc != 0) return 9;
    printf("SAMPLES_NS");
    for (int i = 0; i < calls; i++) printf(" %" PRIu64, samples[i]);
    putchar('\n');
    numa_pages("hot");

    ozaki_amx_plan_destroy(p0);
    ozaki_amx_plan_destroy(p1);
    int rc = compare(argv[3], c.data, mn, save);
    if (rc) return rc;
    if (!save && (fabs(outside) > 0.5 || (setting("FORMAL", 0) && sec < 10.0))) {
        printf("VETO sec=%.9f outside=%.9f\n", sec, outside);
        return 13;
    }
    return 0;
}
