#ifndef SOLVER_BENCH_COMMON_1A_H
#define SOLVER_BENCH_COMMON_1A_H

/* Shared POSIX-only helpers + unmultiplexed PMU (OCR, CYC, REF, AMX) for
 * mxp_1a.c and mkl_1a.c (frozen arXiv v1 1A Job B acceptance). */

#include "bench_audit_common.h"

#include <float.h>
#include <inttypes.h>
#include <limits.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>

static inline uint64_t sb_ns(void) {
    struct timespec t;
    if (clock_gettime(CLOCK_MONOTONIC, &t)) exit(3);
    return (uint64_t)t.tv_sec * 1000000000ULL + (uint64_t)t.tv_nsec;
}

static inline int sb_setting(const char *k, int d) {
    const char *v = getenv(k);
    return (v && *v) ? atoi(v) : d;
}

static inline double sb_outside_seconds(void) {
#ifdef __linux__
    FILE *fp = fopen("/proc/stat", "r");
    double user = 0.0, nice = 0.0;
    struct rusage ru;
    if (!fp || fscanf(fp, "cpu %lf %lf", &user, &nice) != 2 || getrusage(RUSAGE_SELF, &ru)) exit(2);
    fclose(fp);
    return (user + nice) / (double)sysconf(_SC_CLK_TCK)
           - (double)ru.ru_utime.tv_sec - 1e-6 * (double)ru.ru_utime.tv_usec;
#else
    return 0.0;
#endif
}

static inline double sb_rss_gib(void) {
#ifdef __linux__
    FILE *fp = fopen("/proc/self/smaps_rollup", "r");
    char line[256];
    long rss = -1;
    if (!fp) return -1.0;
    while (fgets(line, (int)sizeof(line), fp))
        if (sscanf(line, "Rss: %ld", &rss) == 1) break;
    fclose(fp);
    return rss >= 0 ? (double)rss / 1048576.0 : -1.0;
#else
    return 0.0;
#endif
}

static inline double sb_peak_rss_gib(void) {
#ifdef __linux__
    FILE *fp = fopen("/proc/self/status", "r");
    char line[256];
    long hwm = -1;
    if (!fp) return -1.0;
    while (fgets(line, (int)sizeof(line), fp))
        if (sscanf(line, "VmHWM: %ld", &hwm) == 1) break;
    fclose(fp);
    return hwm >= 0 ? (double)hwm / 1048576.0 : -1.0;
#else
    return 0.0;
#endif
}

static inline void sb_print_pl1(void) {
    unsigned long long uw0 = 0, uw1 = 0;
    int ok0 = 0, ok1 = 0;
    FILE *fp = fopen("/sys/class/powercap/intel-rapl:0/constraint_0_power_limit_uw", "r");
    if (fp) { ok0 = (fscanf(fp, "%llu", &uw0) == 1); fclose(fp); }
    fp = fopen("/sys/class/powercap/intel-rapl:1/constraint_0_power_limit_uw", "r");
    if (fp) { ok1 = (fscanf(fp, "%llu", &uw1) == 1); fclose(fp); }
    if (ok0 || ok1) {
        printf("PL1 pkg0=%lluW pkg1=%lluW\n", ok0 ? uw0 / 1000000ULL : 0ULL,
               ok1 ? uw1 / 1000000ULL : 0ULL);
    } else {
        printf("PL1 pkg0=NA pkg1=NA\n");
    }
}

/* Unmultiplexed 4-event PMU (2 Fixed + 2 GP -> guaranteed mux == 1.000000 on EMR) */
enum { SB_EV_OCR = 0, SB_EV_AMX, SB_EV_CYC, SB_EV_REF, SB_EV_CNT };

typedef struct {
    int fds[SB_EV_CNT];
    double tsc_ghz;
    audit_perf_read_t s0[SB_EV_CNT];
    audit_perf_read_t s1[SB_EV_CNT];
} sb_pmu_t;

typedef struct {
    double mux;
    double ghz;
    double amx_busy;
    double ocr_gb;
    double ocr_gbps;
} sb_pmu_res_t;

static inline int sb_open_pmu_ev(uint32_t type, uint64_t config, uint64_t config1) {
#ifdef __linux__
    struct perf_event_attr p;
    memset(&p, 0, sizeof(p));
    p.type = type;
    p.size = sizeof(p);
    p.config = config;
    p.config1 = config1;
    p.exclude_kernel = 1;
    p.exclude_hv = 1;
    p.inherit = 1;
    p.read_format = PERF_FORMAT_TOTAL_TIME_ENABLED | PERF_FORMAT_TOTAL_TIME_RUNNING;
    return (int)syscall(__NR_perf_event_open, &p, 0, -1, -1, 0);
#else
    (void)type; (void)config; (void)config1;
    return -1;
#endif
}

static inline void sb_pmu_init(sb_pmu_t *pmu) {
    memset(pmu, 0, sizeof(*pmu));
    pmu->tsc_ghz = audit_calibrate_tsc_ghz();
    pmu->fds[SB_EV_OCR] = sb_open_pmu_ev(PERF_TYPE_RAW, 0x012aULL, 0x73c004477ULL);
    pmu->fds[SB_EV_AMX] = sb_open_pmu_ev(PERF_TYPE_RAW, 0x02b7ULL, 0ULL);
    pmu->fds[SB_EV_CYC] = audit_open_perf_hw(PERF_COUNT_HW_CPU_CYCLES);
    pmu->fds[SB_EV_REF] = audit_open_perf_hw(PERF_COUNT_HW_REF_CPU_CYCLES);
    for (int i = 0; i < SB_EV_CNT; ++i) {
        if (pmu->fds[i] < 0) {
            printf("PERF_ERROR idx=%d errno=%d\n", i, errno);
            exit(3);
        }
    }
}

static inline void sb_pmu_destroy(sb_pmu_t *pmu) {
    for (int i = 0; i < SB_EV_CNT; ++i) {
        if (pmu->fds[i] >= 0) { close(pmu->fds[i]); pmu->fds[i] = -1; }
    }
}

static inline void sb_pmu_start(sb_pmu_t *pmu) {
    for (int i = 0; i < SB_EV_CNT; ++i) {
        if (audit_read_perf_fd(pmu->fds[i], &pmu->s0[i])) exit(3);
    }
}

static inline sb_pmu_res_t sb_pmu_stop(sb_pmu_t *pmu, double wall_s) {
    double vals[SB_EV_CNT];
    double mux = 1.0;
    for (int i = 0; i < SB_EV_CNT; ++i) {
        if (audit_read_perf_fd(pmu->fds[i], &pmu->s1[i])) exit(3);
        double te = (double)(pmu->s1[i].time_enabled - pmu->s0[i].time_enabled);
        double tr = (double)(pmu->s1[i].time_running - pmu->s0[i].time_running);
        if (te <= 0.0 || tr <= 0.0) exit(3);
        double m = tr / te;
        if (m < mux) mux = m;
        vals[i] = (double)(pmu->s1[i].value - pmu->s0[i].value) * (te / tr);
    }
    sb_pmu_res_t r;
    r.mux = mux;
    r.ghz = (vals[SB_EV_REF] > 0.0) ? (pmu->tsc_ghz * vals[SB_EV_CYC] / vals[SB_EV_REF]) : 0.0;
    r.amx_busy = (vals[SB_EV_CYC] > 0.0) ? (vals[SB_EV_AMX] / vals[SB_EV_CYC]) : 0.0;
    r.ocr_gb = vals[SB_EV_OCR] * 64e-9;
    r.ocr_gbps = (wall_s > 0.0) ? (r.ocr_gb / wall_s) : 0.0;
    return r;
}

static inline int sb_alloc_matrix_raw(audit_matrix_buf_t *out, size_t elems,
                                      audit_mem_policy_t mem, const audit_cpu_topo_t *topo) {
    memset(out, 0, sizeof(*out));
    const size_t align = 2u << 20;
    size_t bytes = elems * sizeof(double);
    size_t r = ((bytes + align - 1u) / align) * align;
    if (r == 0) r = align;
    size_t map_bytes = r + align;
    void *raw = mmap(NULL, map_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (raw == MAP_FAILED) return -1;

    uintptr_t aligned = ((uintptr_t)raw + (align - 1u)) & ~(uintptr_t)(align - 1u);
    void *p = (void *)aligned;
#ifdef MADV_HUGEPAGE
    (void)madvise(p, r, MADV_HUGEPAGE);
#endif
#ifdef __linux__
    unsigned long mask0 = 1UL << 0, mask1 = 1UL << 1;
    unsigned long mask_all = (topo && topo->active_node_mask) ? topo->active_node_mask : 1UL;
    if (mem == AUDIT_MEM_INTERLEAVE) {
        (void)syscall(SYS_mbind, p, r, AUDIT_MPOL_INTERLEAVE, &mask_all, 64UL, AUDIT_MPOL_MF_MOVE);
    } else if (mem == AUDIT_MEM_SPLIT && topo && topo->n_sock0 > 0 && topo->n_sock1 > 0 && r >= 2u * align) {
        size_t half = ((r / 2u) / align) * align;
        if (half < align) half = align;
        (void)syscall(SYS_mbind, p, half, AUDIT_MPOL_BIND, &mask0, 64UL, AUDIT_MPOL_MF_MOVE);
        (void)syscall(SYS_mbind, (char *)p + half, r - half, AUDIT_MPOL_BIND, &mask1, 64UL, AUDIT_MPOL_MF_MOVE);
    } else {
        unsigned long m_first = (topo && topo->n_sock0 == 0 && topo->n_sock1 > 0) ? mask1 : mask0;
        (void)syscall(SYS_mbind, p, r, AUDIT_MPOL_BIND, &m_first, 64UL, AUDIT_MPOL_MF_MOVE);
    }
#else
    (void)mem;
    (void)topo;
#endif
    out->raw_ptr = raw;
    out->raw_bytes = map_bytes;
    out->data = (double *)p;
    out->data_bytes = r;
    return 0;
}

static inline uint64_t sb_splitmix64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

static inline double sb_u64_to_unit(uint64_t v) {
    return ((double)(v >> 11) * (1.0 / 9007199254740992.0)) * 2.0 - 1.0;
}

static inline const char *sb_lu_rows(void) {
    const char *v = getenv("LU_ROWS");
    if (!v || !*v || !strcmp(v, "shift")) return "shift";
    if (!strcmp(v, "random")) return "random";
    fprintf(stderr, "Invalid LU_ROWS=%s\n", v);
    exit(1);
}

#define SB_PERM_SEED UINT64_C(0x5049564f545f4142)

/* Fisher-Yates, with a private SplitMix64 stream independent of A and B.
 * Construct once before starting the column workers. NULL retains the shift. */
static inline int *sb_lu_permutation(int n) {
    if (!strcmp(sb_lu_rows(), "shift")) return NULL;
    int *p = malloc((size_t)n * sizeof(*p));
    if (!p) exit(6);
    for (int j = 0; j < n; ++j) p[j] = j;
    uint64_t state = SB_PERM_SEED;
    for (int j = n - 1; j > 0; --j) {
        uint64_t bound = (uint64_t)j + 1, x;
        do {
            x = sb_splitmix64(state);
            state += 0x9E3779B97F4A7C15ULL;
        } while (x < -bound % bound);
        int k = (int)(x % bound);
        int tmp = p[j];
        p[j] = p[k];
        p[k] = tmp;
    }
    return p;
}

/* FNV-1a over perm[0..n-1], each zero-based row encoded as uint32 LE. */
static inline uint64_t sb_perm_checksum(const int *perm, int n) {
    uint64_t h = UINT64_C(0xcbf29ce484222325);
    for (int j = 0; j < n; ++j) {
        uint32_t row = (uint32_t)perm[j];
        for (int shift = 0; shift < 32; shift += 8) {
            h ^= (row >> shift) & 255u;
            h *= UINT64_C(0x100000001b3);
        }
    }
    return h;
}

static inline void sb_pin_cpu(int cpu) {
#ifdef __linux__
    if (cpu >= 0 && cpu < CPU_SETSIZE) {
        cpu_set_t cs;
        CPU_ZERO(&cs);
        CPU_SET(cpu, &cs);
        (void)sched_setaffinity(0, sizeof(cs), &cs);
    }
#else
    (void)cpu;
#endif
}

typedef struct {
    int mode;
    int is_chol;
    int N;
    int col0, col1;
    int cpu_id;
    uint64_t seed;
    double *dst;
    const double *src;
    double *row_sum;
    const int *perm;
} sb_job_t;

static void *sb_worker(void *raw) {
    sb_job_t *jb = (sb_job_t *)raw;
    sb_pin_cpu(jb->cpu_id);
    const int N = jb->N;
    if (jb->mode == 0) {
        for (int j = jb->col0; j < jb->col1; ++j) {
            double *col = jb->dst + (size_t)j * (size_t)N;
            uint64_t x = sb_splitmix64(jb->seed ^ ((uint64_t)j * 0xD6E8FEB86659FD93ULL));
            if (!x) x = 0x9E3779B97F4A7C15ULL;
            for (int i = 0; i < N; ++i) {
                x ^= x >> 12;
                x ^= x << 25;
                x ^= x >> 27;
                col[i] = sb_u64_to_unit(x * 0x2545F4914F6CDD1DULL);
            }
            col[jb->perm ? jb->perm[j] : (j + N / 2) % N] += (double)N;
        }
    } else if (jb->mode == 1) {
        for (int j = jb->col0; j < jb->col1; ++j) {
            double *col = jb->dst + (size_t)j * (size_t)N;
            for (int i = 0; i < j; ++i) {
                uint64_t key = jb->seed ^ (((uint64_t)j << 32) | (uint64_t)i);
                col[i] = sb_u64_to_unit(sb_splitmix64(key));
            }
            col[j] = (double)(N + 1);
            for (int i = j + 1; i < N; ++i) {
                uint64_t key = jb->seed ^ (((uint64_t)i << 32) | (uint64_t)j);
                col[i] = sb_u64_to_unit(sb_splitmix64(key));
            }
        }
    } else if (jb->mode == 2) {
        size_t off = (size_t)jb->col0 * (size_t)N;
        size_t cnt = (size_t)(jb->col1 - jb->col0) * (size_t)N;
        if (cnt > 0) memcpy(jb->dst + off, jb->src + off, cnt * sizeof(double));
    } else if (jb->mode == 3) {
        double *rs = jb->row_sum;
        for (int j = jb->col0; j < jb->col1; ++j) {
            const double *col = jb->src + (size_t)j * (size_t)N;
            if (jb->is_chol) {
                rs[j] += fabs(col[j]);
                for (int i = j + 1; i < N; ++i) {
                    double v = fabs(col[i]);
                    rs[i] += v;
                    rs[j] += v;
                }
            } else {
                for (int i = 0; i < N; ++i) rs[i] += fabs(col[i]);
            }
        }
    }
    return NULL;
}

static inline int sb_build_cpus(const audit_cpu_topo_t *topo, int cpus[64]) {
    int nt = 0;
    for (int i = 0; i < topo->n_sock0 && nt < 64; ++i) cpus[nt++] = topo->cpus_sock0[i];
    for (int i = 0; i < topo->n_sock1 && nt < 64; ++i) cpus[nt++] = topo->cpus_sock1[i];
    if (nt <= 0) { cpus[0] = 0; nt = 1; }
    return nt;
}

static inline void sb_run_col_jobs(const audit_cpu_topo_t *topo, int mode, int is_chol,
                                   int N, uint64_t seed, double *dst, const double *src,
                                   double *rs_all, int *out_nt) {
    int cpus[64];
    int nt = sb_build_cpus(topo, cpus);
    if (nt > N) nt = N;
    if (nt < 1) nt = 1;
    if (out_nt) *out_nt = nt;

    sb_job_t jobs[64];
    int *perm = mode == 0 ? sb_lu_permutation(N) : NULL;
    if (perm)
        printf("LU_PERM N=%d perm_seed=0x%016" PRIx64 " perm_fnv1a64=0x%016" PRIx64
               " matrix_seed=0x%016" PRIx64 "\n",
               N, SB_PERM_SEED, sb_perm_checksum(perm, N), seed);
    pthread_t th[64];
    int chunk = N / nt, rem = N % nt, cur = 0;
    for (int t = 0; t < nt; ++t) {
        int take = chunk + (t < rem ? 1 : 0);
        jobs[t].mode = mode;
        jobs[t].is_chol = is_chol;
        jobs[t].N = N;
        jobs[t].col0 = cur;
        jobs[t].col1 = cur + take;
        jobs[t].cpu_id = cpus[t];
        jobs[t].seed = seed;
        jobs[t].perm = perm;
        jobs[t].dst = dst;
        jobs[t].src = src;
        jobs[t].row_sum = rs_all ? (rs_all + (size_t)t * (size_t)N) : NULL;
        cur += take;
    }
    cpu_set_t prev;
    int had_aff = (pthread_getaffinity_np(pthread_self(), sizeof(prev), &prev) == 0);
    for (int t = 1; t < nt; ++t) {
        if (pthread_create(&th[t], NULL, sb_worker, &jobs[t]) != 0) exit(9);
    }
    sb_worker(&jobs[0]);
    for (int t = 1; t < nt; ++t) (void)pthread_join(th[t], NULL);
    free(perm);
    if (had_aff) (void)pthread_setaffinity_np(pthread_self(), sizeof(prev), &prev);
}

static inline void sb_fill_matrix_parallel(const audit_cpu_topo_t *topo, int is_chol,
                                           int N, double *A, uint64_t seed) {
    sb_run_col_jobs(topo, is_chol ? 1 : 0, is_chol, N, seed, A, NULL, NULL, NULL);
}

static inline void sb_copy_matrix_parallel(const audit_cpu_topo_t *topo,
                                           int N, double *dst, const double *src) {
    sb_run_col_jobs(topo, 2, 0, N, 0, dst, src, NULL, NULL);
}

static inline double sb_norm_a_inf_parallel(const audit_cpu_topo_t *topo, int is_chol,
                                            int N, const double *A) {
    int cpus[64];
    int nt = sb_build_cpus(topo, cpus);
    if (nt > N) nt = N;
    if (nt < 1) nt = 1;
    double *rs_all = (double *)calloc((size_t)nt * (size_t)N, sizeof(double));
    if (!rs_all) return INFINITY;
    int used_nt = 0;
    sb_run_col_jobs(topo, 3, is_chol, N, 0, NULL, A, rs_all, &used_nt);
    double max_row = 0.0;
    for (int i = 0; i < N; ++i) {
        double s = 0.0;
        for (int t = 0; t < used_nt; ++t) s += rs_all[(size_t)t * (size_t)N + (size_t)i];
        if (s > max_row) max_row = s;
    }
    free(rs_all);
    return max_row;
}

static inline double sb_median(const double *vals, int n) {
    audit_stats_t st = audit_compute_stats(vals, n);
    return st.median_ms;
}

#endif /* SOLVER_BENCH_COMMON_1A_H */
