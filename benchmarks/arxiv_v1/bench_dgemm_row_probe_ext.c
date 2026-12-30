#define _GNU_SOURCE
/* Extended in-full-call DGEMM per-row timing probe (same as bench_dgemm_row_probe
 * + mode 0 int32_16row_kc640_2x16 matching production Table 5/7 INT32 KC=640 baseline!).
 * Links build/ozaki_amx_kernels_rowprobe.o (compiled with -DOZAKI_ROW_TIMING_PROBE)
 * without touching production build/libozaki_core.so.
 */
#include "bench_audit_common.h"
#include "ozaki_amx.h"
#include "ozaki_asm_profile.h"
#include "ozaki_blas.h"

#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { OZAKI_ROW_PROBE_MAX = 512 };

typedef struct {
    const void *target_plan;
    int enabled;
    int force_l2_kib;
    int observed_bytes;
    int observed_m_sb;
    int observed_n_sb;
    int observed_cols;
    int observed_m_bands;
    int observed_k_blocks;
    int observed_s;
    uint64_t mid_tsc_sum[OZAKI_ROW_PROBE_MAX];
    uint64_t mid_count[OZAKI_ROW_PROBE_MAX];
    uint64_t mid_tsc_min[OZAKI_ROW_PROBE_MAX];
    uint64_t mid_tsc_max[OZAKI_ROW_PROBE_MAX];
    uint64_t fin_tsc_sum[OZAKI_ROW_PROBE_MAX];
    uint64_t fin_count[OZAKI_ROW_PROBE_MAX];
    uint64_t fin_tsc_min[OZAKI_ROW_PROBE_MAX];
    uint64_t fin_tsc_max[OZAKI_ROW_PROBE_MAX];
} ozaki_row_probe_t;

ozaki_row_probe_t g_ozaki_row_probe;

static void row_probe_reset(const void *target_plan, int enabled, int force_l2_kib) {
    memset(&g_ozaki_row_probe, 0, sizeof(g_ozaki_row_probe));
    g_ozaki_row_probe.target_plan = target_plan;
    g_ozaki_row_probe.enabled = enabled;
    g_ozaki_row_probe.force_l2_kib = force_l2_kib;
}

typedef struct {
    ozaki_amx_plan_t *plan;
    int M, N, K, s, ml3, flags;
    const ozaki_amx_config_t *cfg;
    const double *A, *B;
    double *C;
    ozaki_amx_profile_t prof;
    int rc;
    int cpu_pin;
    pthread_barrier_t *bar_start;
    pthread_barrier_t *bar_end;
} sock_worker_t;

static void *sock1_run_once(void *raw) {
    sock_worker_t *w = (sock_worker_t *)raw;
    if (w->cpu_pin >= 0) (void)ozaki_amx_pin_cpu(w->cpu_pin);
    pthread_barrier_wait(w->bar_start);
    w->rc = ozaki_amx_dgemm_coproc_tuned(
        w->plan, w->M, w->N, w->K,
        w->A, w->K, w->B, w->N, w->C, w->N,
        w->s, w->cfg, 0, w->ml3, w->flags, &w->prof);
    pthread_barrier_wait(w->bar_end);
    return NULL;
}

static int run_full_dgemm_dual(ozaki_amx_plan_t *p0, ozaki_amx_plan_t *p1,
                               int M0, int M1, int N, int K, int s,
                               const ozaki_amx_config_t *cfg, int ml3, int flags,
                               const double *A0, const double *A1,
                               const double *B0, const double *B1,
                               double *C0, double *C1, int cpu_s1,
                               ozaki_amx_profile_t *prof0) {
    if (!p1 || M1 <= 0) {
        return ozaki_amx_dgemm_coproc_tuned(
            p0, M0, N, K, A0, K, B0, N, C0, N, s, cfg, 0, ml3, flags, prof0);
    }
    pthread_barrier_t b_start, b_end;
    pthread_barrier_init(&b_start, NULL, 2);
    pthread_barrier_init(&b_end, NULL, 2);
    sock_worker_t w1 = {
        p1, M1, N, K, s, ml3, flags, cfg, A1, B1, C1, {0}, -1, cpu_s1, &b_start, &b_end
    };
    pthread_t th;
    if (pthread_create(&th, NULL, sock1_run_once, &w1) != 0) {
        pthread_barrier_destroy(&b_start);
        pthread_barrier_destroy(&b_end);
        return -1;
    }
    pthread_barrier_wait(&b_start);
    int rc0 = ozaki_amx_dgemm_coproc_tuned(
        p0, M0, N, K, A0, K, B0, N, C0, N, s, cfg, 0, ml3, flags, prof0);
    pthread_barrier_wait(&b_end);
    pthread_join(th, NULL);
    pthread_barrier_destroy(&b_start);
    pthread_barrier_destroy(&b_end);
    return (rc0 == 0 && w1.rc == 0) ? 0 : -1;
}

static void fill_matrix(double *dst, size_t n, uint64_t seed) {
    uint64_t x = seed;
    for (size_t i = 0; i < n; ++i) {
        x = x * 6364136223846793005ULL + 1442695040888963407ULL;
        dst[i] = ((double)(x >> 11) * 0x1p-53) * 2.0 - 1.0;
    }
}

static uint64_t count_bit_diffs(const double *a, const double *b, size_t n) {
    uint64_t diffs = 0;
    for (size_t i = 0; i < n; ++i) {
        uint64_t ua = 0, ub = 0;
        memcpy(&ua, &a[i], sizeof(ua));
        memcpy(&ub, &b[i], sizeof(ub));
        if (ua != ub) diffs++;
    }
    return diffs;
}

static double *alloc_node_buf(size_t bytes, int node) {
    void *p = mmap(NULL, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (p == MAP_FAILED) return NULL;
#ifdef __linux__
    if (node >= 0 && node < 64) {
        unsigned long mask = 1UL << (unsigned)node;
        (void)syscall(SYS_mbind, p, bytes, AUDIT_MPOL_BIND, &mask, 64UL, 0U);
    }
#else
    (void)node;
#endif
    return (double *)p;
}

int main(int argc, char **argv) {
    int M = (argc > 1) ? atoi(argv[1]) : 16384;
    int N = (argc > 2) ? atoi(argv[2]) : 16384;
    int K = (argc > 3) ? atoi(argv[3]) : 16384;
    int s = (argc > 4) ? atoi(argv[4]) : 16;
    int warm = (argc > 5) ? atoi(argv[5]) : 2;
    int reps = (argc > 6) ? atoi(argv[6]) : 5;

    if (ozaki_amx_request_perm() != 0) return 1;
    ozaki_numa_topo_t topo;
    if (ozaki_numa_detect_topology(&topo) != 0) return 1;
    const int nt0 = topo.n_sock0;
    const int nt1 = (topo.num_sockets >= 2 && topo.n_sock1 > 0) ? topo.n_sock1 : 0;
    const int dual = (nt1 > 0);
    const int M0 = dual ? (((M * nt0 / (nt0 + nt1)) + 31) & ~31) : M;
    const int M1 = dual ? (M - M0) : 0;

    printf("ROW_PROBE_EXT_INIT M=%d N=%d K=%d s=%d warm=%d reps=%d sockets=%d nt0=%d nt1=%d M0=%d M1=%d\n",
           M, N, K, s, warm, reps, dual ? 2 : 1, nt0, nt1, M0, M1);

    audit_cpu_topo_t atopo;
    audit_detect_cpu_topo(&atopo);
    audit_telemetry_t tel;
    audit_telemetry_init(&tel, &atopo);

    size_t a0_bytes = (size_t)M0 * (size_t)K * sizeof(double);
    size_t b_bytes  = (size_t)K * (size_t)N * sizeof(double);
    size_t c0_bytes = (size_t)M0 * (size_t)N * sizeof(double);
    double *A0 = alloc_node_buf(a0_bytes, 0);
    double *B0 = alloc_node_buf(b_bytes, 0);
    double *C0 = alloc_node_buf(c0_bytes, 0);
    double *C0_ref = alloc_node_buf(c0_bytes, 0);
    double *A1 = dual ? alloc_node_buf((size_t)M1 * (size_t)K * sizeof(double), 1) : NULL;
    double *B1 = dual ? alloc_node_buf(b_bytes, 1) : NULL;
    double *C1 = dual ? alloc_node_buf((size_t)M1 * (size_t)N * sizeof(double), 1) : NULL;
    double *C1_ref = dual ? alloc_node_buf((size_t)M1 * (size_t)N * sizeof(double), 1) : NULL;
    if (!A0 || !B0 || !C0 || !C0_ref || (dual && (!A1 || !B1 || !C1 || !C1_ref))) return 1;

    fill_matrix(A0, (size_t)M0 * (size_t)K, 0xA001ULL);
    fill_matrix(B0, (size_t)K * (size_t)N, 0xB002ULL);
    if (dual) {
        fill_matrix(A1, (size_t)M1 * (size_t)K, 0xA103ULL);
        memcpy(B1, B0, b_bytes);
    }

    ozaki_amx_plan_t *p0 = ozaki_amx_plan_create_pinned(nt0, topo.cpus_sock0, 1, M0, N, K, s);
    ozaki_amx_plan_t *p1 = dual ? ozaki_amx_plan_create_pinned(nt1, topo.cpus_sock1, 1, M1, N, K, s) : NULL;
    if (!p0 || (dual && !p1)) return 1;

    const int n_tiles = (N + 31) / 32;
    const struct {
        const char *name;
        int kc;
        int ml3;
        int flags;
        int force_l2_kib;
    } modes[4] = {
        /* Exact production INT32 KC=640 2x16 baseline (1024x8192 superblock, 16 rows x 16 cols/core) */
        {"int32_16row_kc640_2x16",  640,  32 | ((n_tiles / 2) << 16), OZAKI_L3_GRID_FLAGS(2),                       0},
        /* Same-k_c=1024 INT32 16-row control (512x16384 1x32 superblock) */
        {"int32_16row_kc1024_1x32", 1024, 16 | (n_tiles << 16),       OZAKI_L3_GRID_FLAGS(1),                       0},
        /* INT8 residue 64-row (2048x512, 1x32) */
        {"int8_64row_kc1024_1x32",  1024, 64 | (n_tiles << 16),       OZAKI_L3_GRID_FLAGS(1) | OZAKI_BYTE_PARTIALS, 1024},
        /* Production INT8 residue 86-row (2752x512, 1x32) */
        {"int8_86row_kc1024_1x32",  1024, 64 | (n_tiles << 16),       OZAKI_L3_GRID_FLAGS(1) | OZAKI_BYTE_PARTIALS, 0},
    };

    const double flops = 2.0 * (double)M * (double)N * (double)K;
    int rc_all = 0;

    for (int mi = 0; mi < 4; ++mi) {
        ozaki_amx_config_t cfg = ozaki_amx_default_config();
        cfg.kc = modes[mi].kc;
        cfg.stream_b = 1;

        row_probe_reset(p0, 0, modes[mi].force_l2_kib);
        for (int w = 0; w < warm; ++w) {
            if (run_full_dgemm_dual(p0, p1, M0, M1, N, K, s, &cfg,
                                    modes[mi].ml3, modes[mi].flags,
                                    A0, A1, B0, B1, C0, C1,
                                    dual ? topo.cpus_sock1[0] : -1, NULL) != 0) {
                fprintf(stderr, "ERROR: warmup failed for %s\n", modes[mi].name);
                return 1;
            }
        }

        double rep_ms[32];
        double amx_ms_sum = 0.0, crt_ms_sum = 0.0;
        int nreps = (reps > 32) ? 32 : (reps < 1 ? 1 : reps);
        row_probe_reset(p0, 1, modes[mi].force_l2_kib);
        audit_telemetry_start(&tel, 1);
        for (int r = 0; r < nreps; ++r) {
            ozaki_amx_profile_t prof0;
            memset(&prof0, 0, sizeof(prof0));
            double t0 = audit_now_ms();
            int rc = run_full_dgemm_dual(p0, p1, M0, M1, N, K, s, &cfg,
                                         modes[mi].ml3, modes[mi].flags,
                                         A0, A1, B0, B1, C0, C1,
                                         dual ? topo.cpus_sock1[0] : -1, &prof0);
            double t1 = audit_now_ms();
            if (rc != 0) return 1;
            rep_ms[r] = t1 - t0;
            amx_ms_sum += prof0.amx_gemm_mod_ms;
            crt_ms_sum += prof0.ifma_crt_ms;
        }
        audit_telemetry_stop(&tel);

        uint64_t bit_diffs = 0;
        if (mi == 0) {
            memcpy(C0_ref, C0, c0_bytes);
            if (dual) memcpy(C1_ref, C1, (size_t)M1 * (size_t)N * sizeof(double));
        } else {
            bit_diffs += count_bit_diffs(C0_ref, C0, (size_t)M0 * (size_t)N);
            if (dual) bit_diffs += count_bit_diffs(C1_ref, C1, (size_t)M1 * (size_t)N);
        }

        audit_stats_t st = audit_compute_stats(rep_ms, nreps);
        double med_tf = flops / (st.median_ms * 1e9);
        double tsc_per_us = tel.tsc_ghz * 1000.0;
        if (tsc_per_us <= 0.0) tsc_per_us = 2500.0;

        int nrows = g_ozaki_row_probe.observed_m_sb;
        if (nrows > OZAKI_ROW_PROBE_MAX) {
            fprintf(stderr, "ERROR: observed_m_sb=%d exceeds OZAKI_ROW_PROBE_MAX=%d for mode=%s\n",
                    nrows, (int)OZAKI_ROW_PROBE_MAX, modes[mi].name);
            rc_all = 1;
            break;
        }
        int cols = g_ozaki_row_probe.observed_cols;
        int kt = modes[mi].kc / 64;
        double steps_per_row = (double)cols * (double)kt;
        /* Weight by observed repetitions. With 86/86/84 the last two row
           positions occur only twice per three bands. Keep final slabs
           separate since the INT32 KC=640 tail has just six K steps. */
        unsigned long long total_ticks=0, total_n=0, final_ticks=0, final_n=0;
        for (int r=0; r<nrows; r++) {
            total_ticks += g_ozaki_row_probe.mid_tsc_sum[r];
            total_n     += g_ozaki_row_probe.mid_count[r];
            final_ticks += g_ozaki_row_probe.fin_tsc_sum[r];
            final_n     += g_ozaki_row_probe.fin_count[r];
        }
        uint64_t count0=g_ozaki_row_probe.mid_count[0];
        uint64_t ticks0=g_ozaki_row_probe.mid_tsc_sum[0];
        if (!count0 || total_n<=count0 || !final_n || !(steps_per_row>0.0)
            || !(tel.tsc_ghz>0.0) || !(tel.f_hw_ghz>0.0 || tel.aperf_mean_ghz>0.0)
            || g_ozaki_row_probe.observed_bytes != !!(modes[mi].flags & OZAKI_BYTE_PARTIALS))
            return 6;
        double row0_us=(double)ticks0/count0/tsc_per_us;
        double rest_us=(double)(total_ticks-ticks0)/(total_n-count0)/tsc_per_us;
        double mid_all_us=(double)total_ticks/total_n/tsc_per_us;
        double fin_avg_us=(double)final_ticks/final_n/tsc_per_us;
        printf("ROW_COUNTS mode=%s first=%llu middle_all=%llu final_all=%llu first_ticks=%llu mid_ticks=%llu fin_ticks=%llu\n",
               modes[mi].name,(unsigned long long)count0,total_n,final_n,
               (unsigned long long)ticks0,total_ticks,final_ticks);
        double row0_ns_step = steps_per_row > 0.0 ? (row0_us * 1e3 / steps_per_row) : 0.0;
        double rest_ns_step = steps_per_row > 0.0 ? (rest_us * 1e3 / steps_per_row) : 0.0;
        double mid_all_ns_step = steps_per_row > 0.0 ? (mid_all_us * 1e3 / steps_per_row) : 0.0;
        double eff_ghz = tel.f_hw_ghz > 0.0 ? tel.f_hw_ghz : tel.aperf_mean_ghz;

        printf("ROW_PROBE_EXT_SUMMARY mode=%s kc=%d bytes=%d m_sb=%d cols=%d m_bands=%d k_blks=%d s=%d "
               "med_ms=%.2f min_ms=%.2f med_tf=%.4f amx_ms=%.2f crt_ms=%.2f "
               "tsc_ghz=%.4f f_hw_ghz=%.4f aperf_ghz=%.4f bit_diffs=%llu "
               "mid_row0_us=%.3f mid_rest_us=%.3f mid_all_us=%.3f fin_avg_us=%.3f "
               "row0_ns_step=%.2f rest_ns_step=%.2f T1_cyc=%.2f Ts_cyc=%.2f mid_avg_cyc=%.2f\n",
               modes[mi].name, modes[mi].kc,
               g_ozaki_row_probe.observed_bytes, nrows, cols,
               g_ozaki_row_probe.observed_m_bands, g_ozaki_row_probe.observed_k_blocks,
               g_ozaki_row_probe.observed_s,
               st.median_ms, st.min_ms, med_tf,
               amx_ms_sum / (double)nreps, crt_ms_sum / (double)nreps,
               tel.tsc_ghz, tel.f_hw_ghz, tel.aperf_mean_ghz,
               (unsigned long long)bit_diffs,
               row0_us, rest_us, mid_all_us, fin_avg_us,
               row0_ns_step, rest_ns_step,
               row0_ns_step * eff_ghz, rest_ns_step * eff_ghz, mid_all_ns_step * eff_ghz);

        for (int r = 0; r < nrows && r < OZAKI_ROW_PROBE_MAX; ++r) {
            uint64_t mc = g_ozaki_row_probe.mid_count[r];
            uint64_t fc = g_ozaki_row_probe.fin_count[r];
            double m_cyc = mc ? ((double)g_ozaki_row_probe.mid_tsc_sum[r] / (double)mc) : 0.0;
            double m_us  = m_cyc / tsc_per_us;
            double f_cyc = fc ? ((double)g_ozaki_row_probe.fin_tsc_sum[r] / (double)fc) : 0.0;
            double f_us  = f_cyc / tsc_per_us;
            printf("ROW_EXT mode=%s row=%02d mid_n=%llu mid_us=%.3f mid_ref_cyc=%.1f fin_n=%llu fin_us=%.3f fin_ref_cyc=%.1f\n",
                   modes[mi].name, r,
                   (unsigned long long)mc, m_us, m_cyc,
                   (unsigned long long)fc, f_us, f_cyc);
        }
        fflush(stdout);
        if (bit_diffs != 0) rc_all = 1;
    }

    audit_telemetry_destroy(&tel);
    ozaki_amx_plan_destroy(p0);
    if (p1) ozaki_amx_plan_destroy(p1);
    munmap(A0, a0_bytes); munmap(B0, b_bytes); munmap(C0, c0_bytes); munmap(C0_ref, c0_bytes);
    if (dual) {
        munmap(A1, (size_t)M1 * (size_t)K * sizeof(double));
        munmap(B1, b_bytes);
        munmap(C1, (size_t)M1 * (size_t)N * sizeof(double));
        munmap(C1_ref, (size_t)M1 * (size_t)N * sizeof(double));
    }
    return rc_all;
}
