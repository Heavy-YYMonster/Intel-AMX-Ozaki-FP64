#define _GNU_SOURCE
/* Fig. 4 & Sec 3.3 Micro-benchmarks on build/amx_hetero_kernels.o:
 *   1) --pmu (run on single core: taskset -c 0):
 *      Unmultiplexed Emerald Rapids Core PMU counts (PORT_0=0x01b2, PORT_1=0x02b2,
 *      PORT_5_11=0x20b2, PORT_6=0x40b2, EXE.AMX_BUSY=0x02b7, CPU_CYCLES, REF_CPU_CYCLES)
 *      per 64-cycle k-step on the exact production amx_2x2_row_kc_asm (KC=1024 INT8-residue),
 *      amx_2x2_row_mod_asm (INT32 Barrett KC=640 & KC=1024), and amx_2x2_row_swpipe3_pf_asm
 *      (pure AMX), verifying bit_diffs=0 against scalar arithmetic.
 *   2) --serial-reduce (run on 1 core & 64 cores):
 *      Time the production KC_PAIR reducer and the original full Barrett control
 *      across 16384x16384x16384 s=16 KC=1024 (16 slabs x 16 moduli = 256 slabs, 262,144 tiles/slab).
 */
#include "bench_audit_common.h"
#include "ozaki_amx.h"
#include "amx_hetero_kernels.h"

#include <immintrin.h>
#include <sys/resource.h>

#ifndef ARCH_GET_XCOMP_PERM
#define ARCH_GET_XCOMP_PERM 0x1022
#define ARCH_REQ_XCOMP_PERM 0x1023
#endif
#ifndef XFEATURE_XTILEDATA
#define XFEATURE_XTILEDATA 18
#endif
#ifndef SYS_arch_prctl
#define SYS_arch_prctl 158
#endif

static int req_amx_perm(void) {
    unsigned long bitmask = 0;
    if (syscall(SYS_arch_prctl, ARCH_REQ_XCOMP_PERM, XFEATURE_XTILEDATA) != 0) return -1;
    if (syscall(SYS_arch_prctl, ARCH_GET_XCOMP_PERM, &bitmask) != 0) return -1;
    return (bitmask & (1UL << XFEATURE_XTILEDATA)) ? 0 : -1;
}

typedef struct __attribute__((packed, aligned(64))) {
    uint8_t  palette_id;
    uint8_t  start_row;
    uint8_t  reserved0[14];
    uint16_t colsb[16];
    uint8_t  rows[16];
} tilecfg_t;

static void init_tilecfg_16x64(tilecfg_t *cfg) {
    memset(cfg, 0, sizeof(*cfg));
    cfg->palette_id = 1;
    for (int t = 0; t < 8; ++t) {
        cfg->rows[t] = 16;
        cfg->colsb[t] = 64;
    }
}

/* Single-core PMU (7 events: 2 fixed + 5 GP -> guaranteed mux=1.000 on Emerald Rapids) */
enum {
    EV_CYC = 0, EV_REF, EV_P0, EV_P1, EV_P5, EV_P6, EV_AMX, EV_CNT
};

static int open_ev(uint32_t type, uint64_t config, int inherit) {
    struct perf_event_attr pe;
    memset(&pe, 0, sizeof(pe));
    pe.type = type;
    pe.size = sizeof(pe);
    pe.config = config;
    pe.disabled = 0;
    pe.exclude_kernel = 1;
    pe.exclude_hv = 1;
    pe.inherit = inherit ? 1 : 0;
    pe.read_format = PERF_FORMAT_TOTAL_TIME_ENABLED | PERF_FORMAT_TOTAL_TIME_RUNNING;
    return (int)syscall(__NR_perf_event_open, &pe, 0, -1, -1, 0);
}

static void open_pmu7(int fds[EV_CNT], int inherit) {
    fds[EV_CYC] = open_ev(PERF_TYPE_HARDWARE, PERF_COUNT_HW_CPU_CYCLES, inherit);
    fds[EV_REF] = open_ev(PERF_TYPE_HARDWARE, PERF_COUNT_HW_REF_CPU_CYCLES, inherit);
    fds[EV_P0]  = open_ev(PERF_TYPE_RAW, 0x01b2ULL, inherit); /* UOPS_DISPATCHED.PORT_0 */
    fds[EV_P1]  = open_ev(PERF_TYPE_RAW, 0x02b2ULL, inherit); /* UOPS_DISPATCHED.PORT_1 */
    fds[EV_P5]  = open_ev(PERF_TYPE_RAW, 0x20b2ULL, inherit); /* UOPS_DISPATCHED.PORT_5_11 */
    fds[EV_P6]  = open_ev(PERF_TYPE_RAW, 0x40b2ULL, inherit); /* UOPS_DISPATCHED.PORT_6 */
    fds[EV_AMX] = open_ev(PERF_TYPE_RAW, 0x02b7ULL, inherit); /* EXE.AMX_BUSY */
    for (int i = 0; i < EV_CNT; ++i) {
        if (fds[i] < 0) {
            fprintf(stderr, "PMU open failed idx=%d errno=%d\n", i, errno);
            exit(3);
        }
    }
}

static void read_pmu7(const int fds[EV_CNT], audit_perf_read_t out[EV_CNT]) {
    for (int i = 0; i < EV_CNT; ++i) {
        if (audit_read_perf_fd(fds[i], &out[i]) != 0) exit(3);
    }
}

static double outside_sec(void) {
    FILE *fp = fopen("/proc/stat", "r");
    double user = 0, nice = 0;
    struct rusage ru;
    if (!fp || fscanf(fp, "cpu %lf %lf", &user, &nice) != 2 || getrusage(RUSAGE_SELF, &ru)) exit(2);
    fclose(fp);
    return (user + nice) / (double)sysconf(_SC_CLK_TCK) - ru.ru_utime.tv_sec - 1e-6 * ru.ru_utime.tv_usec;
}

/* Scalar exact reference for a 32x32 INT8 AMX tile (A=[kt][2][16][64], B=[kt][2][16][64] VNNI4) */
static void ref_tile_i32(const int8_t *ap, const int8_t *bp, int k_tiles, int32_t out[32][32]) {
    memset(out, 0, 32 * 32 * sizeof(int32_t));
    for (int kt = 0; kt < k_tiles; ++kt) {
        const int8_t *a0 = ap + (size_t)kt * 2048u;
        const int8_t *a1 = a0 + 1024u;
        const int8_t *b0 = bp + (size_t)kt * 2048u;
        const int8_t *b1 = b0 + 1024u;
        for (int i = 0; i < 16; ++i) {
            for (int j = 0; j < 16; ++j) {
                int32_t s00 = 0, s01 = 0, s10 = 0, s11 = 0;
                for (int k4 = 0; k4 < 16; ++k4) {
                    for (int d = 0; d < 4; ++d) {
                        int k = k4 * 4 + d;
                        int32_t av0 = a0[i * 64 + k];
                        int32_t av1 = a1[i * 64 + k];
                        int32_t bv0 = b0[k4 * 64 + j * 4 + d];
                        int32_t bv1 = b1[k4 * 64 + j * 4 + d];
                        s00 += av0 * bv0;
                        s01 += av0 * bv1;
                        s10 += av1 * bv0;
                        s11 += av1 * bv1;
                    }
                }
                out[i][j]         += s00;
                out[i][j + 16]    += s01;
                out[i + 16][j]    += s10;
                out[i + 16][j+16] += s11;
            }
        }
    }
}

static uint8_t scalar_mod(int32_t x, int m) {
    if (m == 256) return (uint8_t)(x & 0xFF);
    int r = x % m;
    if (r < 0) r += m;
    return (uint8_t)r;
}

static int verify_byte_kernel(const ozaki_amx_moduli_t *tbl, int slice_idx,
                              int merge, int use_nt, int k_tiles, int n_sub) {
    int8_t *ap = aligned_alloc(64, (size_t)k_tiles * 2048u);
    int8_t *bp = aligned_alloc(64, (size_t)n_sub * (size_t)k_tiles * 2048u);
    int32_t *ping = aligned_alloc(64, 4096u);
    uint8_t *old_u8 = aligned_alloc(64, (size_t)n_sub * 1024u);
    uint8_t *out_u8 = aligned_alloc(64, (size_t)n_sub * 1024u);
    uint64_t rng = 0x13579bdf2468ace0ULL ^ (uint64_t)(slice_idx * 17 + merge * 3 + use_nt);
    for (size_t i = 0; i < (size_t)k_tiles * 2048u; ++i) {
        rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
        ap[i] = (int8_t)((int)(rng >> 56) - 128);
    }
    for (size_t i = 0; i < (size_t)n_sub * (size_t)k_tiles * 2048u; ++i) {
        rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
        bp[i] = (int8_t)((int)(rng >> 56) - 128);
    }
    int m = (int)tbl->m[slice_idx];
    for (size_t i = 0; i < (size_t)n_sub * 1024u; ++i) {
        rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
        old_u8[i] = (uint8_t)((rng >> 48) % (uint64_t)m);
        out_u8[i] = 0xAA;
    }
    /* No incoming dot on this first row, as in residue_block(). */
    amx_row_kc_args_t a = {
        .row = {
            .ap = ap, .bp = bp, .c_inout = ping,
            .k_tiles = k_tiles, .c_stride_bytes = 64, .load_c = 0,
            .stream_b = 1, .n_sub = n_sub, .bp_step = (int64_t)k_tiles * 2048LL, .c_step = 0,
            .prev_c_in = NULL, .prev_u8_in = NULL,
            .u8_out = out_u8, .u8_step = 1024, .u8_row_stride = 32,
            .mod_m = m, .mod_magic = tbl->magic_i32[slice_idx],
            .slice_idx = slice_idx, .use_nt_u8 = use_nt, .reduce_last = 1,
        },
        .old = merge ? old_u8 : NULL,
        .old_step = merge ? 1024 : 0,
        .prev_old = NULL,
        .ping_alt = ping
    };
    amx_2x2_row_kc_asm(&a);
    if (use_nt) _mm_sfence();

    int diffs = 0;
    for (int j = 0; j < n_sub; ++j) {
        int32_t ref[32][32];
        ref_tile_i32(ap, bp + (size_t)j * (size_t)k_tiles * 2048u, k_tiles, ref);
        for (int r = 0; r < 32; ++r) {
            for (int c = 0; c < 32; ++c) {
                int32_t x = ref[r][c] + (merge ? (int32_t)old_u8[j * 1024 + r * 32 + c] : 0);
                uint8_t exp = scalar_mod(x, m);
                if (out_u8[j * 1024 + r * 32 + c] != exp) diffs++;
            }
        }
    }
    free(ap); free(bp); free(ping); free(old_u8); free(out_u8);
    return diffs;
}

static void report_pmu_row(const char *tag, int k_tiles, int n_sub, int rows_per_iter, int iters,
                           double tsc, double wall_s,
                           const audit_perf_read_t s0[EV_CNT], const audit_perf_read_t s1[EV_CNT]) {
    double v[EV_CNT], mux = 1.0;
    for (int i = 0; i < EV_CNT; ++i) {
        double te = (double)(s1[i].time_enabled - s0[i].time_enabled);
        double tr = (double)(s1[i].time_running - s0[i].time_running);
        if (te <= 0 || tr <= 0) exit(3);
        mux = fmin(mux, tr / te);
        v[i] = (double)(s1[i].value - s0[i].value) * (te / tr);
    }
    double total_tiles = (double)iters * (double)rows_per_iter * (double)n_sub;
    double total_ksteps = total_tiles * (double)k_tiles;
    double ghz = tsc * v[EV_CYC] / v[EV_REF];
    printf("PMU_ROW tag=%s kt=%d nsub=%d rows=%d iters=%d ksteps=%.0f wall_ms=%.3f f_hw_ghz=%.4f mux=%.6f "
           "cyc_per_kstep=%.3f amx_busy_per_kstep=%.3f p0_per_kstep=%.3f p1_per_kstep=%.3f "
           "p5_11_per_kstep=%.3f p6_per_kstep=%.3f cyc_per_tile=%.2f amx_busy_pct=%.2f\n",
           tag, k_tiles, n_sub, rows_per_iter, iters, total_ksteps, wall_s * 1e3, ghz, mux,
           v[EV_CYC] / total_ksteps, v[EV_AMX] / total_ksteps,
           v[EV_P0] / total_ksteps, v[EV_P1] / total_ksteps,
           v[EV_P5] / total_ksteps, v[EV_P6] / total_ksteps,
           v[EV_CYC] / total_tiles, 100.0 * v[EV_AMX] / v[EV_CYC]);
    fflush(stdout);
    if (mux < 0.999) {
        fprintf(stderr, "ERROR: PMU multiplexed mux=%.6f for %s\n", mux, tag);
        exit(3);
    }
}

static int run_pmu_bench(void) {
    if (req_amx_perm() != 0) {
        fprintf(stderr, "ERROR: AMX perm failed\n");
        return 1;
    }
    double tsc = audit_calibrate_tsc_ghz();
    ozaki_amx_moduli_t tbl;
    if (ozaki_amx_init_moduli(16, &tbl) != 0) return 1;

    printf("PMU_SLICES m0=%u m1=%u\n", (unsigned)tbl.m[0], (unsigned)tbl.m[1]);
    if (tbl.m[0] != 256 || tbl.m[1] != 255) return 10;
    tilecfg_t tcfg;
    init_tilecfg_16x64(&tcfg);
    _tile_loadconfig(&tcfg);

    /* 1. Bit-exactness gate on frozen amx_2x2_row_kc_asm */
    int d1 = verify_byte_kernel(&tbl, 1, 0, 0, 16, 16);
    int d2 = verify_byte_kernel(&tbl, 1, 1, 0, 16, 16);
    int d3 = verify_byte_kernel(&tbl, 1, 1, 1, 16, 16);
    int d4 = verify_byte_kernel(&tbl, 0, 1, 0, 16, 16);
    printf("PMU_VERIFY m255_first=%d m255_merge_cached=%d m255_merge_nt=%d m256_merge_cached=%d\n",
           d1, d2, d3, d4);
    if (d1 || d2 || d3 || d4) return 2;

    int fds[EV_CNT];
    open_pmu7(fds, 0);

    /* Allocate hot L1/L2 buffers + L2-resident 86x16 (2752x512) core-block buffers */
    const int n_sub = 16;
    const int rows_l2 = 86; /* exact 2752/32 production core-block height */
    const int max_kt = 16;
    int8_t  *ap_l1 = aligned_alloc(64, (size_t)max_kt * 2048u);
    int8_t  *bp_l1 = aligned_alloc(64, (size_t)n_sub * (size_t)max_kt * 2048u); /* 512 KiB */
    int32_t *c_i32 = aligned_alloc(64, (size_t)n_sub * 4096u);                  /* 64 KiB */
    int32_t *ping = aligned_alloc(64, 4096u);
    uint8_t *u8_l1 = aligned_alloc(64, (size_t)n_sub * 1024u);                  /* 16 KiB */
    uint8_t *old_l1 = aligned_alloc(64, (size_t)n_sub * 1024u);                 /* 16 KiB */
    uint8_t *u8_l2 = aligned_alloc(64, (size_t)rows_l2 * (size_t)n_sub * 1024u);/* 1376 KiB */
    uint8_t *u8_nt = aligned_alloc(4096, (size_t)rows_l2 * (size_t)n_sub * 16u * 1024u); /* 22 MiB global-stride NT */
    int8_t  *ap_l2 = aligned_alloc(64, (size_t)rows_l2 * (size_t)max_kt * 2048u); /* 2752 KiB */
    memset(ap_l1, 3, (size_t)max_kt * 2048u);
    memset(bp_l1, 5, (size_t)n_sub * (size_t)max_kt * 2048u);
    memset(c_i32, 0, (size_t)n_sub * 4096u);
    memset(ping, 0, 4096u);
    memset(u8_l1, 1, (size_t)n_sub * 1024u);
    memset(old_l1, 7, (size_t)n_sub * 1024u);
    memset(u8_l2, 9, (size_t)rows_l2 * (size_t)n_sub * 1024u);
    memset(u8_nt, 0, (size_t)rows_l2 * (size_t)n_sub * 16u * 1024u);
    memset(ap_l2, 3, (size_t)rows_l2 * (size_t)max_kt * 2048u);

    /* Warmup core clock to steady 1-core turbo */
    amx_row_pf_args_t wargs = {
        .ap = ap_l1, .bp = bp_l1, .c_inout = c_i32,
        .k_tiles = 16, .c_stride_bytes = 64, .load_c = 0, .stream_b = 1,
        .n_sub = n_sub, .bp_step = 16 * 2048LL, .c_step = 4096
    };
    for (int i = 0; i < 4000; ++i) amx_2x2_row_swpipe3_pf_asm(&wargs);

    audit_perf_read_t s0[EV_CNT], s1[EV_CNT];
    double t0, t1;
    const int ITERS_L1 = 20000;

    /* Case A: Pure AMX (KC=1024, load_c=0, stream_b=1, L2-hot B=512KiB, L1-hot A=32KiB) */
    {
        amx_row_pf_args_t a = wargs;
        for (int i = 0; i < 1000; ++i) amx_2x2_row_swpipe3_pf_asm(&a);
        read_pmu7(fds, s0); t0 = audit_now_sec();
        for (int i = 0; i < ITERS_L1; ++i) amx_2x2_row_swpipe3_pf_asm(&a);
        t1 = audit_now_sec(); read_pmu7(fds, s1);
        report_pmu_row("pure_amx_kc1024_loadc0", 16, n_sub, 1, ITERS_L1, tsc, t1 - t0, s0, s1);
    }

    /* Case B: INT32 Full Barrett Fused Loop (KC=640, load_c=1, m=255, cached & NT, chained steady-state) */
    for (int nt = 0; nt <= 1; ++nt) {
        amx_row_mod_args_t a = {
            .ap = ap_l1, .bp = bp_l1, .c_inout = c_i32,
            .k_tiles = 10, .c_stride_bytes = 64, .load_c = 1, .stream_b = 1,
            .n_sub = n_sub, .bp_step = 10 * 2048LL, .c_step = 4096,
            .prev_c_in = c_i32 + (size_t)(n_sub - 1) * 1024u, .prev_u8_in = u8_l1 + (size_t)(n_sub - 1) * 1024u,
            .u8_out = u8_l1, .u8_step = 1024, .u8_row_stride = 32,
            .mod_m = (int)tbl.m[1], .mod_magic = tbl.magic_i32[1],
            .slice_idx = 1, .use_nt_u8 = nt, .reduce_last = 0
        };
        for (int i = 0; i < 1000; ++i) amx_2x2_row_mod_asm(&a);
        read_pmu7(fds, s0); t0 = audit_now_sec();
        for (int i = 0; i < ITERS_L1; ++i) amx_2x2_row_mod_asm(&a);
        if (nt) _mm_sfence();
        t1 = audit_now_sec(); read_pmu7(fds, s1);
        report_pmu_row(nt ? "int32_barrett_kc640_nt_m255" : "int32_barrett_kc640_cached_m255",
                       10, n_sub, 1, ITERS_L1, tsc, t1 - t0, s0, s1);
    }

    /* Case C: INT32 Full Barrett Fused Loop (KC=1024, load_c=1, m=255, NT, chained steady-state) */
    {
        amx_row_mod_args_t a = {
            .ap = ap_l1, .bp = bp_l1, .c_inout = c_i32,
            .k_tiles = 16, .c_stride_bytes = 64, .load_c = 1, .stream_b = 1,
            .n_sub = n_sub, .bp_step = 16 * 2048LL, .c_step = 4096,
            .prev_c_in = c_i32 + (size_t)(n_sub - 1) * 1024u, .prev_u8_in = u8_l1 + (size_t)(n_sub - 1) * 1024u,
            .u8_out = u8_l1, .u8_step = 1024, .u8_row_stride = 32,
            .mod_m = (int)tbl.m[1], .mod_magic = tbl.magic_i32[1],
            .slice_idx = 1, .use_nt_u8 = 1, .reduce_last = 0
        };
        for (int i = 0; i < 1000; ++i) amx_2x2_row_mod_asm(&a);
        read_pmu7(fds, s0); t0 = audit_now_sec();
        for (int i = 0; i < ITERS_L1; ++i) amx_2x2_row_mod_asm(&a);
        _mm_sfence();
        t1 = audit_now_sec(); read_pmu7(fds, s1);
        report_pmu_row("int32_barrett_kc1024_nt_m255", 16, n_sub, 1, ITERS_L1, tsc, t1 - t0, s0, s1);
    }

    /* Case D: Production INT8-Residue Fused Loop amx_2x2_row_kc_asm (KC=1024, L1/L2-hot chained steady-state) */
    const struct { const char *tag; int slice; int merge; int nt; } byte_cases[] = {
        {"byte_kc1024_first_cached_m255",  1, 0, 0},
        {"byte_kc1024_merge_cached_m255",  1, 1, 0},
        {"byte_kc1024_merge_nt_m255",      1, 1, 1},
        {"byte_kc1024_merge_cached_m256",  0, 1, 0},
    };
    for (size_t ci = 0; ci < sizeof(byte_cases) / sizeof(byte_cases[0]); ++ci) {
        int sl = byte_cases[ci].slice, mg = byte_cases[ci].merge, nt = byte_cases[ci].nt;
        amx_row_kc_args_t a = {
            .row = {
                .ap = ap_l1, .bp = bp_l1, .c_inout = ping,
                .k_tiles = 16, .c_stride_bytes = 64, .load_c = 0, .stream_b = 1,
                .n_sub = n_sub, .bp_step = 16 * 2048LL, .c_step = 0,
                .prev_c_in = ping, .prev_u8_in = u8_l1 + (size_t)(n_sub - 1) * 1024u,
                .u8_out = u8_l1, .u8_step = 1024, .u8_row_stride = 32,
                .mod_m = (int)tbl.m[sl], .mod_magic = tbl.magic_i32[sl],
                .slice_idx = sl, .use_nt_u8 = nt, .reduce_last = 0
            },
            .old = mg ? old_l1 : NULL,
            .old_step = mg ? 1024 : 0,
            .prev_old = mg ? (old_l1 + (size_t)(n_sub - 1) * 1024u) : NULL,
            .ping_alt = ping
        };
        for (int i = 0; i < 1000; ++i) amx_2x2_row_kc_asm(&a);
        read_pmu7(fds, s0); t0 = audit_now_sec();
        for (int i = 0; i < ITERS_L1; ++i) amx_2x2_row_kc_asm(&a);
        if (nt) _mm_sfence();
        t1 = audit_now_sec(); read_pmu7(fds, s1);
        report_pmu_row(byte_cases[ci].tag, 16, n_sub, 1, ITERS_L1, tsc, t1 - t0, s0, s1);
    }

    /* Case E: Exact production 86x16 (2752x512) core-block L2-resident slab pass (1376 KiB C + 512 KiB B) */
    const int ITERS_L2 = 200;
    const struct { const char *tag; int merge; int nt; } l2_cases[] = {
        {"byte_kc1024_l2_86x16_first_m255",    0, 0},
        {"byte_kc1024_l2_86x16_merge_m255",    1, 0},
        {"byte_kc1024_l2_86x16_final_nt_m255", 1, 1},
    };
    for (size_t ci = 0; ci < sizeof(l2_cases) / sizeof(l2_cases[0]); ++ci) {
        int mg = l2_cases[ci].merge, nt = l2_cases[ci].nt;
        int out_pitch = nt ? (16 * 1024) : 1024;
        for (int rep = -10; rep < ITERS_L2; ++rep) {
            if (rep == 0) { read_pmu7(fds, s0); t0 = audit_now_sec(); }
            amx_row_kc_args_t a = {
                .row = {
                    .k_tiles = 16, .c_stride_bytes = 64, .load_c = 0, .stream_b = 1,
                    .n_sub = n_sub, .u8_row_stride = 32,
                    .mod_m = (int)tbl.m[1], .mod_magic = tbl.magic_i32[1],
                    .slice_idx = 1, .use_nt_u8 = nt
                }
            };
            for (int r = 0; r < rows_l2; ++r) {
                int dir = (r & 1) ? -1 : 1;
                int first = (r & 1) ? (n_sub - 1) : 0;
                int last = n_sub - 1 - first;
                uint8_t *local = u8_l2 + (size_t)r * (size_t)n_sub * 1024u;
                uint8_t *out = nt ? (u8_nt + (size_t)r * (size_t)n_sub * (size_t)out_pitch) : local;
                a.row.ap = ap_l2 + (size_t)r * 16u * 2048u;
                a.row.bp = bp_l1 + (size_t)first * 16u * 2048u;
                a.row.bp_step = dir * 16 * 2048LL;
                a.row.c_inout = ping;
                a.ping_alt    = ping;
                a.old         = mg ? (local + (size_t)first * 1024u) : NULL;
                a.old_step    = mg ? (dir * 1024LL) : 0;
                a.row.u8_out  = out + (size_t)first * (size_t)out_pitch;
                a.row.u8_step = dir * (int64_t)out_pitch;
                a.row.reduce_last = (r + 1 == rows_l2);
                a.row.pf_l2 = (r + 1 < rows_l2) ? (ap_l2 + (size_t)(r + 1) * 16u * 2048u) : NULL;
                a.row.pf_l2_stride = a.row.pf_l2 ? 128 : 0;
                a.row.pf_l2_steps  = a.row.pf_l2 ? (16 * 2048 / 128) : 0;
                amx_2x2_row_kc_asm(&a);
                a.row.prev_c_in  = ping;
                a.row.prev_u8_in = out + (size_t)last * (size_t)out_pitch;
                a.prev_old       = mg ? (local + (size_t)last * 1024u) : NULL;
            }
            if (nt) _mm_sfence();
        }
        t1 = audit_now_sec(); read_pmu7(fds, s1);
        report_pmu_row(l2_cases[ci].tag, 16, n_sub, rows_l2, ITERS_L2, tsc, t1 - t0, s0, s1);
    }

    _tile_release();
    for (int i = 0; i < EV_CNT; ++i) close(fds[i]);
    free(ap_l1); free(bp_l1); free(c_i32); free(ping);
    free(u8_l1); free(old_l1); free(u8_l2); free(u8_nt); free(ap_l2);
    return 0;
}

/* ============================================================================
 * Part 2: Standalone Serial KC_PAIR vs 12-Instruction Barrett
 * ============================================================================ */

static inline __m512i reduce12_vec(__m512i x, __m512i vm, __m512i vmagic, __mmask16 k_odd) {
    __m512i hi  = _mm512_srli_epi64(x, 32);
    __m512i p0  = _mm512_mul_epi32(x, vmagic);
    __m512i p1  = _mm512_mul_epi32(hi, vmagic);
    __m512i q   = _mm512_mask_blend_epi32(k_odd, _mm512_srli_epi64(p0, 32), p1);
    __m512i r   = _mm512_sub_epi32(x, _mm512_mullo_epi32(q, vm));
    __mmask16 kn = _mm512_movepi32_mask(r);
    r = _mm512_mask_add_epi32(r, kn, r, vm);
    __mmask16 kp = _mm512_cmpge_epi32_mask(r, vm);
    r = _mm512_mask_sub_epi32(r, kp, r, vm);
    return r;
}

/* Reduce one 32x32 tile (c64 layout: col0 at 0..2047B, col1 at 2048..4095B) */
static void serial_reduce_tile_barrett12(const int32_t *src, const uint8_t *old, uint8_t *dst,
                                         int odd, int merge, int nt,
                                         __m512i vm, __m512i vmagic) {
    const __mmask16 k_odd = 0xAAAA;
    for (int r = 0; r < 32; r += 2) {
        const int32_t *s0 = src + (size_t)r * 16u;
        const int32_t *s1 = s0 + 16u;
        __m512i a0 = _mm512_load_si512(s0);
        __m512i b0 = _mm512_load_si512(s0 + 512u);
        __m512i a1 = _mm512_load_si512(s1);
        __m512i b1 = _mm512_load_si512(s1 + 512u);
        if (merge) {
            a0 = _mm512_add_epi32(a0, _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i *)(old + r * 32))));
            b0 = _mm512_add_epi32(b0, _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i *)(old + r * 32 + 16))));
            a1 = _mm512_add_epi32(a1, _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i *)(old + (r + 1) * 32))));
            b1 = _mm512_add_epi32(b1, _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i *)(old + (r + 1) * 32 + 16))));
        }
        if (odd) {
            a0 = reduce12_vec(a0, vm, vmagic, k_odd);
            b0 = reduce12_vec(b0, vm, vmagic, k_odd);
            a1 = reduce12_vec(a1, vm, vmagic, k_odd);
            b1 = reduce12_vec(b1, vm, vmagic, k_odd);
        }
        __m128i x0 = _mm512_cvtepi32_epi8(a0);
        __m128i x1 = _mm512_cvtepi32_epi8(b0);
        __m128i x2 = _mm512_cvtepi32_epi8(a1);
        __m128i x3 = _mm512_cvtepi32_epi8(b1);
        if (nt) {
            __m512i z = _mm512_castsi128_si512(x0);
            z = _mm512_inserti32x4(z, x1, 1);
            z = _mm512_inserti32x4(z, x2, 2);
            z = _mm512_inserti32x4(z, x3, 3);
            _mm512_stream_si512((__m512i *)(dst + r * 32), z);
        } else {
            _mm_store_si128((__m128i *)(dst + r * 32), x0);
            _mm_store_si128((__m128i *)(dst + r * 32 + 16), x1);
            _mm_store_si128((__m128i *)(dst + (r + 1) * 32), x2);
            _mm_store_si128((__m128i *)(dst + (r + 1) * 32 + 16), x3);
        }
    }
}

typedef struct {
    int tid, cpu_id, mode, iters;
    const ozaki_amx_moduli_t *tbl;
    pthread_barrier_t *bar;
    uint64_t checksum;
} sr_worker_t;

/* Flags 0, 1, 3: first, cached merge, streaming final merge. */
extern void serial_reduce_pair(const int32_t *, const uint8_t *, uint8_t *,
                               int, int32_t, int);

/* Exercise the actual timed entry points before any warm-up. Each input tile
 * has two contiguous 32 x 16 halves. The scalar oracle uses signed remainder. */
static int verify_serial(const ozaki_amx_moduli_t *tbl, int cores) {
    _Alignas(64) int32_t src[1024];
    _Alignas(64) uint8_t old[1024], pair[1024], full[1024], stream[1024], ref[1024];
    int diffs = 0;
    for (int i = 0; i < 1024; ++i)
        src[i] = (i * 7919 % 300000) - 150000;
    for (int t = 0; t < 16; ++t) {
        int m = (int)tbl->m[t];
        __m512i vm = _mm512_set1_epi32(m);
        __m512i vmu = _mm512_set1_epi32(tbl->magic_i32[t]);
        for (int i = 0; i < 1024; ++i) old[i] = (uint8_t)(i % 251);
        for (int pass = 0; pass < 3; ++pass) {
            int merge = pass != 0, nt = pass == 2;
            for (int i = 0; i < 1024; ++i) {
                int idx = (i / 32) * 16 + (i % 16) + ((i & 16) ? 512 : 0);
                ref[i] = scalar_mod(src[idx] + (merge ? old[i] : 0), m);
            }
            memcpy(pair, old, sizeof(pair));
            memcpy(full, old, sizeof(full));
            uint8_t *dst = nt ? stream : pair;
            serial_reduce_pair(src, pair, dst, m, tbl->magic_i32[t], merge | (nt << 1));
            if (nt) _mm_sfence();
            for (int i = 0; i < 1024; ++i) diffs += dst[i] != ref[i];
            dst = nt ? stream : full;
            if (nt) memset(stream, 0, sizeof(stream));
            serial_reduce_tile_barrett12(src, full, dst, t != 0, merge, nt, vm, vmu);
            if (nt) _mm_sfence();
            for (int i = 0; i < 1024; ++i) diffs += dst[i] != ref[i];
        }
    }
    printf("SERIAL_REDUCE_VERIFY bit_diffs=%d cores=%d entries=%d modes=first,cached,nt\n",
           diffs, cores, 2 * 16 * 3 * 1024);
    return diffs;
}

static void *sr_worker_fn(void *raw) {
    sr_worker_t *w = (sr_worker_t *)raw;
    cpu_set_t cs;
    CPU_ZERO(&cs);
    CPU_SET(w->cpu_id, &cs);
    if (sched_setaffinity(0, sizeof(cs), &cs)) exit(9);

    const int tiles_per_core = 4096; /* 262,144 / 64 = 4096 tiles per core for 16384^2 */
    const int band_tiles = 1376;     /* 86x16 = 1376 KiB L2-resident byte-partial block */
    int32_t *src = aligned_alloc(64, 4096u);
    uint8_t *u8  = aligned_alloc(64, (size_t)band_tiles * 1024u);
    for (int i = 0; i < 1024; ++i) src[i] = ((i * 7919 + w->tid * 31) % 300000) - 150000;
    for (size_t i = 0; i < (size_t)band_tiles * 1024u; ++i) u8[i] = (uint8_t)(i % 251);

    /* Allocate NUMA-local global c_rem slice (4096 tiles * 16 moduli * 1024 B = 64 MiB/core -> 4 GiB total) */
    size_t grem_bytes = (size_t)tiles_per_core * 16u * 1024u;
    uint8_t *grem = mmap(NULL, grem_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (grem == MAP_FAILED) exit(6);
#ifdef MADV_HUGEPAGE
    (void)madvise(grem, grem_bytes, MADV_HUGEPAGE);
#endif
    memset(grem, 0, grem_bytes);

    const int use_b12 = w->mode >= 2;
    const int use_l2 = w->mode & 1;
    uint64_t sum = 0;

    /* 2 warmup reps + measured reps */
    for (int rep = -2; rep < w->iters; ++rep) {
        if (rep == 0) {
            pthread_barrier_wait(w->bar);
            pthread_barrier_wait(w->bar); /* wait for the measurement start */
        }
        for (int t = 0; t < 16; ++t) {
            int odd = (t != 0);
            __m512i vm = _mm512_set1_epi32((int)w->tbl->m[t]);
            __m512i vmu = _mm512_set1_epi32(w->tbl->magic_i32[t]);
            for (int b0 = 0; b0 < tiles_per_core; b0 += band_tiles) {
                int bcnt = tiles_per_core - b0;
                if (bcnt > band_tiles) bcnt = band_tiles;
                for (int slab = 0; slab < 16; ++slab) {
                    int merge = (slab > 0);
                    int nt = use_l2 && (slab == 15);
                    for (int ti = 0; ti < bcnt; ++ti) {
                        uint8_t *loc = use_l2 ? (u8 + (size_t)ti * 1024u) : u8;
                        uint8_t *dst = nt ? (grem + ((size_t)(b0 + ti) * 16u + (size_t)t) * 1024u) : loc;
                        if (use_b12)
                            serial_reduce_tile_barrett12(src, loc, dst, odd, merge, nt, vm, vmu);
                        else
                            serial_reduce_pair(src, loc, dst, (int)w->tbl->m[t],
                                               w->tbl->magic_i32[t], merge | (nt << 1));
                    }
                }
            }
            if (use_l2) _mm_sfence();
        }
        sum += u8[0] + grem[0];
    }
    pthread_barrier_wait(w->bar);
    w->checksum = sum;
    munmap(grem, grem_bytes);
    free(u8);
    free(src);
    return NULL;
}

static int run_serial_reduce_bench(void) {
    audit_cpu_topo_t topo;
    audit_detect_cpu_topo(&topo);
    int nt = topo.total_cpus;
    int cpus[64];
    int cidx = 0;
    for (int i = 0; i < topo.n_sock0 && cidx < 64; ++i) cpus[cidx++] = topo.cpus_sock0[i];
    for (int i = 0; i < topo.n_sock1 && cidx < 64; ++i) cpus[cidx++] = topo.cpus_sock1[i];
    double tsc = audit_calibrate_tsc_ghz();
    ozaki_amx_moduli_t tbl;
    if (ozaki_amx_init_moduli(16, &tbl) != 0) return 1;

    if (nt != 1 && nt != 64) return 1;
    if (verify_serial(&tbl, nt)) return 2;
    const char *names[4] = {
        "kc_pair_l1_hot", "kc_pair_l2_plus_nt15", "barrett12_l1_hot", "barrett12_l2_nt15"
    };
    const int iters = (nt >= 32) ? 16 : 4;

    for (int mode = 0; mode < 4; ++mode) {
        int fd_cyc = open_ev(PERF_TYPE_HARDWARE, PERF_COUNT_HW_CPU_CYCLES, 1);
        int fd_ref = open_ev(PERF_TYPE_HARDWARE, PERF_COUNT_HW_REF_CPU_CYCLES, 1);
        if (fd_cyc < 0 || fd_ref < 0) exit(3);

        pthread_barrier_t bar;
        pthread_barrier_init(&bar, NULL, (unsigned)(nt + 1));
        pthread_t th[64];
        sr_worker_t args[64];
        for (int t = 0; t < nt; ++t) {
            args[t] = (sr_worker_t){
                .tid = t, .cpu_id = cpus[t], .mode = mode, .iters = iters,
                .tbl = &tbl, .bar = &bar
            };
            if (pthread_create(&th[t], NULL, sr_worker_fn, &args[t]) != 0) exit(9);
        }

        pthread_barrier_wait(&bar);
        double out0 = outside_sec();
        audit_perf_read_t c0, c1, r0, r1;
        if (audit_read_perf_fd(fd_cyc, &c0) || audit_read_perf_fd(fd_ref, &r0)) exit(3);
        double t0 = audit_now_sec();
        pthread_barrier_wait(&bar); /* start only after counters and clock */
        pthread_barrier_wait(&bar);
        double t1 = audit_now_sec();
        if (audit_read_perf_fd(fd_cyc, &c1) || audit_read_perf_fd(fd_ref, &r1)) exit(3);
        double out = (outside_sec() - out0) / (t1 - t0);

        uint64_t chk = 0;
        for (int t = 0; t < nt; ++t) {
            pthread_join(th[t], NULL);
            chk += args[t].checksum;
        }
        pthread_barrier_destroy(&bar);
        close(fd_cyc);
        close(fd_ref);

        double d_cyc = (double)(c1.value - c0.value);
        double d_ref = (double)(r1.value - r0.value);
        double mux = fmin((double)(c1.time_running - c0.time_running) / (double)(c1.time_enabled - c0.time_enabled),
                          (double)(r1.time_running - r0.time_running) / (double)(r1.time_enabled - r0.time_enabled));
        double ghz = tsc * d_cyc / d_ref;
        double call_ms = ((t1 - t0) * 1e3) / (double)iters;
        double slab_ms = call_ms / 16.0;
        double tiles_total = (double)iters * (double)nt * 4096.0 * 16.0 * 16.0;
        printf("SERIAL_REDUCE_ROW cores=%d mode=%s iters=%d total_16slabs_ms=%.3f per_slab_16mod_ms=%.3f "
               "cyc_per_tile=%.2f f_hw_ghz=%.4f mux=%.6f outside=%.4f chk=%llu\n",
               nt, names[mode], iters, call_ms, slab_ms, d_cyc / tiles_total, ghz, mux, out,
               (unsigned long long)chk);
        fflush(stdout);
    }
    return 0;
}

/* ============================================================================
 * Part 3: 64-Core Real-Scale Per-Slab First-Row vs Remaining-Rows Step Latency
 * (Paper #408 Sec 0.4a / Sec 3.3: INT32 KC=640 r=16 vs INT8-residue KC=1024 r=16,64,86)
 * ============================================================================ */

typedef struct {
    const char *tag;
    int is_byte;   /* 0 = INT32 KC=640 (swpipe3 + mod on last), 1 = INT8 KC=1024 (kc_asm) */
    int kt;        /* 10 for KC=640, 16 for KC=1024 */
    int num_kb;    /* 25 for KC=640, 16 for KC=1024 */
    int pm, pn;    /* 2x16 for INT32, 1x32 for INT8 */
    int rows_sb;   /* per-core rows per strip: 16, 64, or 86 */
    int n_sub;     /* 16 cols/core */
    int num_n_sb;  /* 2 for INT32 2x16, 1 for INT8 1x32 */
} rl_cfg_t;

typedef struct {
    int tid, cpu_id, sock, ltid;
    int warmup, iters;
    const rl_cfg_t *cfg;
    const ozaki_amx_moduli_t *tbl;
    const int8_t *a_sock;
    const int8_t *b_sock;
    uint8_t *u8_nt_sock;
    pthread_barrier_t *bar;
    uint64_t row0_tsc, rest_tsc;
    uint64_t row0_ksteps, rest_ksteps;
    uint64_t checksum;
} rl_worker_t;

static void *rl_worker_fn(void *raw) {
    rl_worker_t *w = (rl_worker_t *)raw;
    cpu_set_t cs;
    CPU_ZERO(&cs);
    CPU_SET(w->cpu_id, &cs);
    if (sched_setaffinity(0, sizeof(cs), &cs)) exit(9);
    if (req_amx_perm() != 0) exit(5);

    tilecfg_t tcfg;
    init_tilecfg_16x64(&tcfg);
    _tile_loadconfig(&tcfg);

    const rl_cfg_t *c = w->cfg;
    const int mr = w->ltid / c->pn;
    const int mc = w->ltid % c->pn;
    const int n_sub = c->n_sub;
    const int kt = c->kt;
    const size_t strip_bytes = (size_t)kt * 2048u;

    /* Per-core L2-resident C accumulator buffer + single L1 handoff buffer */
    int32_t *c_i32 = aligned_alloc(64, (size_t)16u * (size_t)n_sub * 4096u); /* 1 MiB */
    int32_t *ping = aligned_alloc(64, 4096u);
    uint8_t *u8_l2 = aligned_alloc(64, (size_t)86u * (size_t)n_sub * 1024u); /* 1376 KiB */
    memset(c_i32, 0, (size_t)16u * (size_t)n_sub * 4096u);
    memset(ping, 0, 4096u);
    memset(u8_l2, 0, (size_t)86u * (size_t)n_sub * 1024u);

    /* Socket-local NT sink slice: 4096 tiles * 1024 B = 4 MiB per core (128 MiB/socket) */
    uint8_t *u8_nt = w->u8_nt_sock + (size_t)w->ltid * 4096u * 1024u;

    uint64_t r0_tsc = 0, rs_tsc = 0, r0_ks = 0, rs_ks = 0;
    uint64_t chk = 0;
    const int m255 = (int)w->tbl->m[1];
    const int32_t magic255 = w->tbl->magic_i32[1];
    const int total_m_tiles = 256; /* 8192 rows per socket */

    for (int rep = -w->warmup; rep < w->iters; ++rep) {
        if (rep == 0) {
            pthread_barrier_wait(w->bar);
            pthread_barrier_wait(w->bar); /* wait for the measurement start */
            r0_tsc = rs_tsc = r0_ks = rs_ks = 0;
        }
        const int meas = (rep >= 0);
        if (!c->is_byte) {
            /* Exact INT32 KC=640 2x16 layout: 8 M-strips x 2 N-bands, 16x16 tiles/core */
            const int m_sb_stride = c->pm * c->rows_sb; /* 32 tile-rows */
            const int n_sb_stride = c->pn * n_sub;      /* 256 tile-cols */
            for (int n_sb = 0; n_sb < c->num_n_sb; ++n_sb) {
                const int g_col0 = n_sb * n_sb_stride + mc * n_sub;
                for (int m_base = 0; m_base < total_m_tiles; m_base += m_sb_stride) {
                    const int row_base = m_base + mr * c->rows_sb;
                    const int r_cnt = c->rows_sb;
                    for (int kb = 0; kb < c->num_kb; ++kb) {
                        const int8_t *a_kb = w->a_sock + (size_t)kb * 256u * strip_bytes;
                        const int8_t *b_kb = w->b_sock + ((size_t)kb * 512u + (size_t)g_col0) * strip_bytes;
                        const int last_kb = (kb == c->num_kb - 1);
                        unsigned aux = 0;
                        uint64_t t_a = 0, t_b = 0;
                        if (!last_kb) {
                            for (int r = 0; r < r_cnt; ++r) {
                                int dir = (r & 1) ? -1 : 1;
                                int first = (r & 1) ? (n_sub - 1) : 0;
                                amx_row_pf_args_t a = {
                                    .ap = a_kb + (size_t)(row_base + r) * strip_bytes,
                                    .bp = b_kb + (size_t)first * strip_bytes,
                                    .c_inout = c_i32 + ((size_t)r * (size_t)n_sub + (size_t)first) * 1024u,
                                    .k_tiles = kt, .c_stride_bytes = 64,
                                    .load_c = (kb > 0), .stream_b = 1,
                                    .n_sub = n_sub,
                                    .bp_step = (int64_t)dir * (int64_t)strip_bytes,
                                    .c_step = (int64_t)dir * 4096LL,
                                    .pf_l2 = (r + 1 < r_cnt) ? (a_kb + (size_t)(row_base + r + 1) * strip_bytes) : NULL,
                                    .pf_l2_stride = (r + 1 < r_cnt) ? 128 : 0,
                                    .pf_l2_steps = (r + 1 < r_cnt) ? (int)(strip_bytes / 128u) : 0
                                };
                                if (meas) t_a = __rdtscp(&aux);
                                amx_2x2_row_swpipe3_pf_asm(&a);
                                if (meas) {
                                    t_b = __rdtscp(&aux);
                                    if (r == 0) { r0_tsc += t_b - t_a; r0_ks += (uint64_t)n_sub * (uint64_t)kt; }
                                    else        { rs_tsc += t_b - t_a; rs_ks += (uint64_t)n_sub * (uint64_t)kt; }
                                }
                            }
                        } else {
                            amx_row_mod_args_t a = {
                                .k_tiles = kt, .c_stride_bytes = 64, .load_c = 1, .stream_b = 1,
                                .n_sub = n_sub, .u8_row_stride = 32,
                                .mod_m = m255, .mod_magic = magic255, .slice_idx = 1, .use_nt_u8 = 1
                            };
                            for (int r = 0; r < r_cnt; ++r) {
                                int dir = (r & 1) ? -1 : 1;
                                int first = (r & 1) ? (n_sub - 1) : 0;
                                int last = n_sub - 1 - first;
                                uint8_t *out = u8_nt + ((size_t)((m_base / m_sb_stride) * r_cnt + r) * (size_t)n_sub) * 1024u;
                                a.ap = a_kb + (size_t)(row_base + r) * strip_bytes;
                                a.bp = b_kb + (size_t)first * strip_bytes;
                                a.c_inout = c_i32 + ((size_t)r * (size_t)n_sub + (size_t)first) * 1024u;
                                a.bp_step = (int64_t)dir * (int64_t)strip_bytes;
                                a.c_step = (int64_t)dir * 4096LL;
                                a.u8_out = out + (size_t)first * 1024u;
                                a.u8_step = (int64_t)dir * 1024LL;
                                a.reduce_last = (r + 1 == r_cnt);
                                a.pf_l2 = (r + 1 < r_cnt) ? (a_kb + (size_t)(row_base + r + 1) * strip_bytes) : NULL;
                                a.pf_l2_stride = a.pf_l2 ? 128 : 0;
                                a.pf_l2_steps = a.pf_l2 ? (int)(strip_bytes / 128u) : 0;
                                if (meas) t_a = __rdtscp(&aux);
                                amx_2x2_row_mod_asm(&a);
                                if (meas) {
                                    t_b = __rdtscp(&aux);
                                    if (r == 0) { r0_tsc += t_b - t_a; r0_ks += (uint64_t)n_sub * (uint64_t)kt; }
                                    else        { rs_tsc += t_b - t_a; rs_ks += (uint64_t)n_sub * (uint64_t)kt; }
                                }
                                a.prev_c_in = c_i32 + ((size_t)r * (size_t)n_sub + (size_t)last) * 1024u;
                                a.prev_u8_in = out + (size_t)last * 1024u;
                            }
                            _mm_sfence();
                        }
                    }
                }
            }
            chk += (uint64_t)(uint32_t)c_i32[0] + u8_nt[0];
        } else {
            /* Exact INT8-residue KC=1024 1x32 layout: rows_sb in {16, 64, 86} covering 256 tile-rows */
            const int g_col0 = w->ltid * n_sub;
            for (int row_base = 0; row_base < total_m_tiles; row_base += c->rows_sb) {
                int r_cnt = total_m_tiles - row_base;
                if (r_cnt > c->rows_sb) r_cnt = c->rows_sb;
                for (int kb = 0; kb < c->num_kb; ++kb) {
                    const int8_t *a_kb = w->a_sock + (size_t)kb * 256u * strip_bytes;
                    const int8_t *b_kb = w->b_sock + ((size_t)kb * 512u + (size_t)g_col0) * strip_bytes;
                    const int mg = (kb > 0);
                    const int nt = (kb == c->num_kb - 1);
                    amx_row_kc_args_t a = {
                        .row = {
                            .k_tiles = kt, .c_stride_bytes = 64, .load_c = 0, .stream_b = 1,
                            .n_sub = n_sub, .u8_row_stride = 32,
                            .mod_m = m255, .mod_magic = magic255, .slice_idx = 1, .use_nt_u8 = nt
                        }
                    };
                    unsigned aux = 0;
                    uint64_t t_a = 0, t_b = 0;
                    for (int r = 0; r < r_cnt; ++r) {
                        int dir = (r & 1) ? -1 : 1;
                        int first = (r & 1) ? (n_sub - 1) : 0;
                        int last = n_sub - 1 - first;
                        uint8_t *local = u8_l2 + (size_t)r * (size_t)n_sub * 1024u;
                        uint8_t *out = nt ? (u8_nt + (size_t)(row_base + r) * (size_t)n_sub * 1024u) : local;
                        a.row.ap = a_kb + (size_t)(row_base + r) * strip_bytes;
                        a.row.bp = b_kb + (size_t)first * strip_bytes;
                        a.row.bp_step = (int64_t)dir * (int64_t)strip_bytes;
                        a.row.c_inout = ping;
                        a.ping_alt    = ping;
                        a.old         = mg ? (local + (size_t)first * 1024u) : NULL;
                        a.old_step    = mg ? ((int64_t)dir * 1024LL) : 0;
                        a.row.u8_out  = out + (size_t)first * 1024u;
                        a.row.u8_step = (int64_t)dir * 1024LL;
                        a.row.reduce_last = (r + 1 == r_cnt);
                        a.row.pf_l2 = (r + 1 < r_cnt) ? (a_kb + (size_t)(row_base + r + 1) * strip_bytes) : NULL;
                        a.row.pf_l2_stride = a.row.pf_l2 ? 128 : 0;
                        a.row.pf_l2_steps = a.row.pf_l2 ? (int)(strip_bytes / 128u) : 0;
                        if (meas) t_a = __rdtscp(&aux);
                        amx_2x2_row_kc_asm(&a);
                        if (meas) {
                            t_b = __rdtscp(&aux);
                            if (r == 0) { r0_tsc += t_b - t_a; r0_ks += (uint64_t)n_sub * (uint64_t)kt; }
                            else        { rs_tsc += t_b - t_a; rs_ks += (uint64_t)n_sub * (uint64_t)kt; }
                        }
                        a.row.prev_c_in  = ping;
                        a.row.prev_u8_in = out + (size_t)last * 1024u;
                        a.prev_old       = mg ? (local + (size_t)last * 1024u) : NULL;
                    }
                    if (nt) _mm_sfence();
                }
            }
            chk += u8_l2[0] + u8_nt[0];
        }
    }
    pthread_barrier_wait(w->bar);
    _tile_release();
    w->row0_tsc = r0_tsc;
    w->rest_tsc = rs_tsc;
    w->row0_ksteps = r0_ks;
    w->rest_ksteps = rs_ks;
    w->checksum = chk;
    free(u8_l2); free(ping); free(c_i32);
    return NULL;
}

typedef struct {
    int cpu_id, sock, ltid;
    int8_t *a_sock, *b_sock;
    uint8_t *u8_nt_sock;
} rl_touch_t;

static void *rl_touch_fn(void *raw) {
    rl_touch_t *t = (rl_touch_t *)raw;
    cpu_set_t cs;
    CPU_ZERO(&cs);
    CPU_SET(t->cpu_id, &cs);
    if (sched_setaffinity(0, sizeof(cs), &cs)) exit(9);
    size_t a_chunk = (128ULL << 20) / 32u;
    size_t b_chunk = (256ULL << 20) / 32u;
    size_t n_chunk = (128ULL << 20) / 32u;
    memset(t->a_sock + (size_t)t->ltid * a_chunk, 3 + t->sock, a_chunk);
    memset(t->b_sock + (size_t)t->ltid * b_chunk, 5 + t->sock, b_chunk);
    memset(t->u8_nt_sock + (size_t)t->ltid * n_chunk, 0, n_chunk);
    return NULL;
}

static int open_ev_ext(uint32_t type, uint64_t config, uint64_t config1, int inherit) {
    struct perf_event_attr pe;
    memset(&pe, 0, sizeof(pe));
    pe.type = type;
    pe.size = sizeof(pe);
    pe.config = config;
    pe.config1 = config1;
    pe.disabled = 0;
    pe.exclude_kernel = 1;
    pe.exclude_hv = 1;
    pe.inherit = inherit ? 1 : 0;
    pe.read_format = PERF_FORMAT_TOTAL_TIME_ENABLED | PERF_FORMAT_TOTAL_TIME_RUNNING;
    return (int)syscall(__NR_perf_event_open, &pe, 0, -1, -1, 0);
}

static int run_row_latency_bench(void) {
    audit_cpu_topo_t topo;
    audit_detect_cpu_topo(&topo);
    if (topo.total_cpus != 64 || topo.n_sock0 != 32 || topo.n_sock1 != 32) {
        fprintf(stderr, "ERROR: --row-latency requires 64c (32+32), got %d (%d+%d)\n",
                topo.total_cpus, topo.n_sock0, topo.n_sock1);
        return 5;
    }
    int cpus[64];
    for (int i = 0; i < 32; ++i) cpus[i] = topo.cpus_sock0[i];
    for (int i = 0; i < 32; ++i) cpus[32 + i] = topo.cpus_sock1[i];

    double tsc = audit_calibrate_tsc_ghz();
    ozaki_amx_moduli_t tbl;
    if (ozaki_amx_init_moduli(16, &tbl) != 0) return 1;

    /* Allocate 128 MiB A + 256 MiB B + 128 MiB NT-sink per socket, NUMA first-touched */
    int8_t  *a_sock[2], *b_sock[2];
    uint8_t *nt_sock[2];
    for (int s = 0; s < 2; ++s) {
        a_sock[s]  = mmap(NULL, 128ULL << 20, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        b_sock[s]  = mmap(NULL, 256ULL << 20, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        nt_sock[s] = mmap(NULL, 128ULL << 20, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (a_sock[s] == MAP_FAILED || b_sock[s] == MAP_FAILED || nt_sock[s] == MAP_FAILED) exit(6);
#ifdef MADV_HUGEPAGE
        (void)madvise(a_sock[s], 128ULL << 20, MADV_HUGEPAGE);
        (void)madvise(b_sock[s], 256ULL << 20, MADV_HUGEPAGE);
        (void)madvise(nt_sock[s], 128ULL << 20, MADV_HUGEPAGE);
#endif
    }
    {
        pthread_t th[64];
        rl_touch_t ta[64];
        for (int t = 0; t < 64; ++t) {
            int s = t / 32;
            ta[t] = (rl_touch_t){ cpus[t], s, t % 32, a_sock[s], b_sock[s], nt_sock[s] };
            if (pthread_create(&th[t], NULL, rl_touch_fn, &ta[t]) != 0) exit(9);
        }
        for (int t = 0; t < 64; ++t) pthread_join(th[t], NULL);
    }

    const rl_cfg_t cfgs[] = {
        {"int32_kc640_r16_2x16", 0, 10, 25, 2, 16, 16, 16, 2},
        {"byte_kc1024_r16_1x32", 1, 16, 16, 1, 32, 16, 16, 1},
        {"byte_kc1024_r64_1x32", 1, 16, 16, 1, 32, 64, 16, 1},
        {"byte_kc1024_r86_1x32", 1, 16, 16, 1, 32, 86, 16, 1},
    };
    const int WARMUP = 16;
    const int ITERS  = 64; /* 64 full 1-modulus passes (~3 s steady-state PL1=250W) */

    for (size_t ci = 0; ci < sizeof(cfgs) / sizeof(cfgs[0]); ++ci) {
        /* 4 process-wide unmultiplexed events: OCR(GP0), AMX(GP), CYC(Fix), REF(Fix) */
        int fd_ocr = open_ev_ext(PERF_TYPE_RAW, 0x012aULL, 0x73c004477ULL, 1);
        int fd_amx = open_ev_ext(PERF_TYPE_RAW, 0x02b7ULL, 0ULL, 1);
        int fd_cyc = open_ev_ext(PERF_TYPE_HARDWARE, PERF_COUNT_HW_CPU_CYCLES, 0ULL, 1);
        int fd_ref = open_ev_ext(PERF_TYPE_HARDWARE, PERF_COUNT_HW_REF_CPU_CYCLES, 0ULL, 1);
        if (fd_ocr < 0 || fd_amx < 0 || fd_cyc < 0 || fd_ref < 0) exit(3);

        pthread_barrier_t bar;
        pthread_barrier_init(&bar, NULL, 65u);
        pthread_t th[64];
        rl_worker_t args[64];
        for (int t = 0; t < 64; ++t) {
            int s = t / 32;
            args[t] = (rl_worker_t){
                .tid = t, .cpu_id = cpus[t], .sock = s, .ltid = t % 32,
                .warmup = WARMUP, .iters = ITERS, .cfg = &cfgs[ci], .tbl = &tbl,
                .a_sock = a_sock[s], .b_sock = b_sock[s], .u8_nt_sock = nt_sock[s],
                .bar = &bar
            };
            if (pthread_create(&th[t], NULL, rl_worker_fn, &args[t]) != 0) exit(9);
        }

        pthread_barrier_wait(&bar);
        double out0 = outside_sec();
        audit_perf_read_t o0, o1, a0, a1, c0, c1, r0, r1;
        if (audit_read_perf_fd(fd_ocr, &o0) || audit_read_perf_fd(fd_amx, &a0) ||
            audit_read_perf_fd(fd_cyc, &c0) || audit_read_perf_fd(fd_ref, &r0)) exit(3);
        double t0 = audit_now_sec();
        pthread_barrier_wait(&bar); /* start only after counters and clock */
        pthread_barrier_wait(&bar);
        double t1 = audit_now_sec();
        if (audit_read_perf_fd(fd_ocr, &o1) || audit_read_perf_fd(fd_amx, &a1) ||
            audit_read_perf_fd(fd_cyc, &c1) || audit_read_perf_fd(fd_ref, &r1)) exit(3);
        double wall_s = t1 - t0;
        double out = (outside_sec() - out0) / wall_s;

        uint64_t sum_r0_tsc = 0, sum_rs_tsc = 0, sum_r0_ks = 0, sum_rs_ks = 0, chk = 0;
        for (int t = 0; t < 64; ++t) {
            pthread_join(th[t], NULL);
            sum_r0_tsc += args[t].row0_tsc;
            sum_rs_tsc += args[t].rest_tsc;
            sum_r0_ks  += args[t].row0_ksteps;
            sum_rs_ks  += args[t].rest_ksteps;
            chk += args[t].checksum;
        }
        pthread_barrier_destroy(&bar);
        close(fd_ocr); close(fd_amx); close(fd_cyc); close(fd_ref);

        double m_ocr = (double)(o1.time_running - o0.time_running) / (double)(o1.time_enabled - o0.time_enabled);
        double m_amx = (double)(a1.time_running - a0.time_running) / (double)(a1.time_enabled - a0.time_enabled);
        double m_cyc = (double)(c1.time_running - c0.time_running) / (double)(c1.time_enabled - c0.time_enabled);
        double m_ref = (double)(r1.time_running - r0.time_running) / (double)(r1.time_enabled - r0.time_enabled);
        double mux = fmin(fmin(m_ocr, m_amx), fmin(m_cyc, m_ref));
        double d_ocr = (double)(o1.value - o0.value) / m_ocr;
        double d_amx = (double)(a1.value - a0.value) / m_amx;
        double d_cyc = (double)(c1.value - c0.value) / m_cyc;
        double d_ref = (double)(r1.value - r0.value) / m_ref;
        double ghz = tsc * d_cyc / d_ref;

        double r0_ns   = ((double)sum_r0_tsc / tsc) / (double)sum_r0_ks;
        double rs_ns   = ((double)sum_rs_tsc / tsc) / (double)sum_rs_ks;
        double tot_ks  = (double)(sum_r0_ks + sum_rs_ks);
        double avg_ns  = ((double)(sum_r0_tsc + sum_rs_tsc) / tsc) / tot_ks;
        double r0_cyc  = r0_ns * ghz;
        double rs_cyc  = rs_ns * ghz;
        double avg_cyc_tsc = avg_ns * ghz;
        double hw_cyc  = d_cyc / tot_ks;
        double amx_pct = 100.0 * d_amx / d_cyc;
        double ocr_gb_per_16mod = (d_ocr * 64.0 * 1e-9) * (16.0 / (double)ITERS);

        printf("ROW_LAT tag=%s rows=%d kt=%d slabs=%d wall_s=%.3f f_hw_ghz=%.4f mux=%.6f outside=%.4f "
               "row0_ns=%.3f rest_ns=%.3f avg_ns=%.3f row0_cyc=%.2f rest_cyc=%.2f avg_cyc_tsc=%.2f "
               "hw_cyc_per_step=%.2f amx_busy_pct=%.2f ocrGB_16mod=%.2f chk=%llu\n",
               cfgs[ci].tag, cfgs[ci].rows_sb, cfgs[ci].kt, cfgs[ci].num_kb, wall_s, ghz, mux, out,
               r0_ns, rs_ns, avg_ns, r0_cyc, rs_cyc, avg_cyc_tsc, hw_cyc, amx_pct, ocr_gb_per_16mod,
               (unsigned long long)chk);
        fflush(stdout);
        if (mux < 0.999) {
            fprintf(stderr, "ERROR: ROW_LAT mux=%.6f < 0.999\n", mux);
            return 3;
        }
    }

    for (int s = 0; s < 2; ++s) {
        munmap(a_sock[s], 128ULL << 20);
        munmap(b_sock[s], 256ULL << 20);
        munmap(nt_sock[s], 128ULL << 20);
    }
    return 0;
}

int main(int argc, char **argv) {
    setbuf(stdout, NULL);
    if (argc >= 2 && strcmp(argv[1], "--pmu") == 0) return run_pmu_bench();
    if (argc >= 2 && strcmp(argv[1], "--serial-reduce") == 0) return run_serial_reduce_bench();
    if (argc >= 2 && strcmp(argv[1], "--row-latency") == 0) return run_row_latency_bench();
    fprintf(stderr, "Usage: %s --pmu | --serial-reduce | --row-latency\n", argv[0]);
    return 2;
}
