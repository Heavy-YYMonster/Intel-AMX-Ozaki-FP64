#ifndef BENCH_AUDIT_COMMON_H
#define BENCH_AUDIT_COMMON_H

#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#include <ctype.h>
#include <errno.h>
#include <math.h>
#include <pthread.h>
#include <sched.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>

#ifdef __linux__
#include <linux/perf_event.h>
#endif

#if defined(__x86_64__) || defined(__i386__)
#include <x86intrin.h>
#endif

/* ============================================================================
 * 1. Direct Linux NUMA Syscall Constants (No libnuma-dev / numactl Required)
 * ============================================================================ */

#ifndef AUDIT_MPOL_DEFAULT
#define AUDIT_MPOL_DEFAULT    0
#define AUDIT_MPOL_PREFERRED  1
#define AUDIT_MPOL_BIND       2
#define AUDIT_MPOL_INTERLEAVE 3
#define AUDIT_MPOL_MF_STRICT  (1U << 0)
#define AUDIT_MPOL_MF_MOVE    (1U << 1)
#endif

#ifndef SYS_mbind
#define SYS_mbind 237
#endif
#ifndef SYS_set_mempolicy
#define SYS_set_mempolicy 238
#endif

typedef enum {
    AUDIT_MEM_NODE0      = 0,
    AUDIT_MEM_SPLIT      = 1,
    AUDIT_MEM_INTERLEAVE = 2
} audit_mem_policy_t;

static inline const char *audit_mem_policy_str(audit_mem_policy_t m) {
    if (m == AUDIT_MEM_SPLIT)      return "split";
    if (m == AUDIT_MEM_INTERLEAVE) return "interleave";
    return "node0";
}

static inline int audit_parse_mem_policy(const char *s, audit_mem_policy_t *out) {
    if (!s || !out) return -1;
    if (strcmp(s, "node0") == 0)      { *out = AUDIT_MEM_NODE0;      return 0; }
    if (strcmp(s, "split") == 0)      { *out = AUDIT_MEM_SPLIT;      return 0; }
    if (strcmp(s, "interleave") == 0) { *out = AUDIT_MEM_INTERLEAVE; return 0; }
    return -1;
}

static inline double audit_now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static inline double audit_now_ms(void) {
    return audit_now_sec() * 1e3;
}

static inline int audit_cmp_double(const void *a, const void *b) {
    double da = *(const double *)a;
    double db = *(const double *)b;
    return (da > db) - (da < db);
}

typedef struct {
    int n;
    double min_ms;
    double p10_ms;
    double median_ms;
    double mean_ms;
    double p90_ms;
    double max_ms;
    double iqr_ms;
    double stdev_ms;
} audit_stats_t;

static inline audit_stats_t audit_compute_stats(const double *vals, int n) {
    audit_stats_t st;
    memset(&st, 0, sizeof(st));
    if (!vals || n <= 0) return st;

    double *tmp = (double *)malloc((size_t)n * sizeof(double));
    if (!tmp) return st;
    double sum = 0.0;
    for (int i = 0; i < n; ++i) {
        tmp[i] = vals[i];
        sum += vals[i];
    }
    qsort(tmp, (size_t)n, sizeof(double), audit_cmp_double);

    st.n = n;
    st.min_ms = tmp[0];
    st.max_ms = tmp[n - 1];
    st.mean_ms = sum / (double)n;
    st.median_ms = (n & 1) ? tmp[n / 2] : 0.5 * (tmp[n / 2 - 1] + tmp[n / 2]);
    st.p10_ms = tmp[(int)((double)(n - 1) * 0.10 + 0.5)];
    st.p90_ms = tmp[(int)((double)(n - 1) * 0.90 + 0.5)];
    double q25 = tmp[(int)((double)(n - 1) * 0.25 + 0.5)];
    double q75 = tmp[(int)((double)(n - 1) * 0.75 + 0.5)];
    st.iqr_ms = q75 - q25;

    if (n > 1) {
        double var = 0.0;
        for (int i = 0; i < n; ++i) {
            double d = tmp[i] - st.mean_ms;
            var += d * d;
        }
        st.stdev_ms = sqrt(var / (double)(n - 1));
    }
    free(tmp);
    return st;
}

/* ============================================================================
 * 2. Initial CPU/NUMA Affinity Snapshot (Captured Before OpenMP Modifies It)
 * ============================================================================ */

typedef struct {
    cpu_set_t aff_mask;
    int total_cpus;
    int num_nodes;
    unsigned long active_node_mask; /* bit 0 = node0, bit 1 = node1 */
    int n_sock0;
    int n_sock1;
    int cpus_sock0[64];
    int cpus_sock1[64];
} audit_cpu_topo_t;

static inline int audit_parse_cpulist_file(const char *path, cpu_set_t *out_set) {
    FILE *fp = fopen(path, "r");
    if (!fp) return -1;
    char buf[1024];
    if (!fgets(buf, (int)sizeof(buf), fp)) {
        fclose(fp);
        return -1;
    }
    fclose(fp);

    CPU_ZERO(out_set);
    int found = 0;
    const char *p = buf;
    while (*p) {
        while (*p && (isspace((unsigned char)*p) || *p == ',')) ++p;
        if (!*p) break;
        char *end = NULL;
        long lo = strtol(p, &end, 10);
        if (end == p) break;
        long hi = lo;
        p = end;
        if (*p == '-') {
            ++p;
            hi = strtol(p, &end, 10);
            if (end == p) break;
            p = end;
        }
        if (lo < 0) lo = 0;
        if (hi >= CPU_SETSIZE) hi = CPU_SETSIZE - 1;
        for (long c = lo; c <= hi; ++c) {
            CPU_SET((int)c, out_set);
            found++;
        }
    }
    return (found > 0) ? 0 : -1;
}

static inline void audit_detect_cpu_topo(audit_cpu_topo_t *t) {
    memset(t, 0, sizeof(*t));
    CPU_ZERO(&t->aff_mask);
    if (sched_getaffinity(0, sizeof(t->aff_mask), &t->aff_mask) != 0) {
        long nproc = sysconf(_SC_NPROCESSORS_ONLN);
        if (nproc < 1) nproc = 1;
        if (nproc > 64) nproc = 64;
        for (int c = 0; c < (int)nproc; ++c) CPU_SET(c, &t->aff_mask);
    }

    cpu_set_t n0, n1;
    int has0 = (audit_parse_cpulist_file("/sys/devices/system/node/node0/cpulist", &n0) == 0);
    int has1 = (audit_parse_cpulist_file("/sys/devices/system/node/node1/cpulist", &n1) == 0);
    int max_scan = (CPU_SETSIZE < 1024) ? CPU_SETSIZE : 1024;

    if (has0) {
        for (int c = 0; c < max_scan; ++c) {
            if (!CPU_ISSET(c, &t->aff_mask)) continue;
            if (CPU_ISSET(c, &n0)) {
                if (t->n_sock0 < 64) t->cpus_sock0[t->n_sock0++] = c;
            } else if (has1 && CPU_ISSET(c, &n1)) {
                if (t->n_sock1 < 64) t->cpus_sock1[t->n_sock1++] = c;
            }
        }
    } else {
        for (int c = 0; c < 64 && c < CPU_SETSIZE; ++c) {
            if (!CPU_ISSET(c, &t->aff_mask)) continue;
            if (c < 32) {
                if (t->n_sock0 < 64) t->cpus_sock0[t->n_sock0++] = c;
            } else {
                if (t->n_sock1 < 64) t->cpus_sock1[t->n_sock1++] = c;
            }
        }
    }

    t->active_node_mask = 0UL;
    if (t->n_sock0 > 0) t->active_node_mask |= (1UL << 0);
    if (t->n_sock1 > 0) t->active_node_mask |= (1UL << 1);
    if (t->active_node_mask == 0UL) {
        t->active_node_mask = 1UL;
        t->n_sock0 = 1;
        t->cpus_sock0[0] = 0;
    }
    t->num_nodes = ((t->n_sock0 > 0) ? 1 : 0) + ((t->n_sock1 > 0) ? 1 : 0);
    t->total_cpus = t->n_sock0 + t->n_sock1;
}

static inline int audit_set_process_mempolicy(audit_mem_policy_t mem, const audit_cpu_topo_t *topo) {
#ifdef __linux__
    if (mem == AUDIT_MEM_INTERLEAVE) {
        unsigned long mask = (topo && topo->active_node_mask) ? topo->active_node_mask : 1UL;
        long rc = syscall(SYS_set_mempolicy, AUDIT_MPOL_INTERLEAVE, &mask, 64UL);
        return (rc == 0) ? 0 : -1;
    }
    long rc = syscall(SYS_set_mempolicy, AUDIT_MPOL_DEFAULT, NULL, 0UL);
    return (rc == 0) ? 0 : -1;
#else
    (void)mem;
    (void)topo;
    return 0;
#endif
}

typedef struct {
    void *raw_ptr;
    size_t raw_bytes;
    double *data;
    size_t data_bytes;
} audit_matrix_buf_t;

static inline int audit_alloc_matrix(audit_matrix_buf_t *out, size_t elems,
                                     audit_mem_policy_t mem, const audit_cpu_topo_t *topo) {
    memset(out, 0, sizeof(*out));
    const size_t align = 2u << 20;
    size_t bytes = elems * sizeof(double);
    size_t r = ((bytes + align - 1u) / align) * align;
    if (r == 0) r = align;

    /* Reserve extra 2 MiB so we can align cleanly to 2 MiB boundary for THP + mbind */
    size_t map_bytes = r + align;
    void *raw = mmap(NULL, map_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (raw == MAP_FAILED) return -1;

    uintptr_t base = (uintptr_t)raw;
    uintptr_t aligned = (base + (align - 1u)) & ~(uintptr_t)(align - 1u);
    void *p = (void *)aligned;

#ifdef MADV_HUGEPAGE
    (void)madvise(p, r, MADV_HUGEPAGE);
#endif

#ifdef __linux__
    unsigned long mask0 = 1UL << 0;
    unsigned long mask1 = 1UL << 1;
    unsigned long mask_all = (topo && topo->active_node_mask) ? topo->active_node_mask : 1UL;

    if (mem == AUDIT_MEM_INTERLEAVE) {
        (void)syscall(SYS_mbind, p, r, AUDIT_MPOL_INTERLEAVE, &mask_all, 64UL, AUDIT_MPOL_MF_MOVE);
        memset(p, 0, r);
    } else if (mem == AUDIT_MEM_SPLIT && topo && topo->n_sock0 > 0 && topo->n_sock1 > 0 && r >= 2u * align) {
        /* 50/50 split on 2 MiB boundary: top half of RowMajor rows / left half of ColMajor cols on Node 0, rest Node 1 */
        size_t half = ((r / 2u) / align) * align;
        if (half < align) half = align;
        size_t rest = r - half;
        (void)syscall(SYS_mbind, p, half, AUDIT_MPOL_BIND, &mask0, 64UL, AUDIT_MPOL_MF_MOVE);
        (void)syscall(SYS_mbind, (char *)p + half, rest, AUDIT_MPOL_BIND, &mask1, 64UL, AUDIT_MPOL_MF_MOVE);
        memset(p, 0, half);
        memset((char *)p + half, 0, rest);
    } else {
        /* node0 (or single-node fallback): bind to first active node */
        unsigned long m_first = (topo && topo->n_sock0 == 0 && topo->n_sock1 > 0) ? mask1 : mask0;
        (void)syscall(SYS_mbind, p, r, AUDIT_MPOL_BIND, &m_first, 64UL, AUDIT_MPOL_MF_MOVE);
        memset(p, 0, r);
    }
#else
    (void)mem;
    (void)topo;
    memset(p, 0, r);
#endif

    out->raw_ptr = raw;
    out->raw_bytes = map_bytes;
    out->data = (double *)p;
    out->data_bytes = r;
    return 0;
}

static inline void audit_free_matrix(audit_matrix_buf_t *m) {
    if (m && m->raw_ptr) {
        munmap(m->raw_ptr, m->raw_bytes);
    }
    if (m) memset(m, 0, sizeof(*m));
}

static inline void audit_fill_rand_f64(double *buf, size_t n, uint64_t seed) {
    uint64_t x = seed ? seed : 0x9E3779B97F4A7C15ULL;
    for (size_t i = 0; i < n; ++i) {
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        uint64_t v = x * 0x2545F4914F6CDD1DULL;
        buf[i] = ((double)(v >> 11) * (1.0 / 9007199254740992.0)) * 2.0 - 1.0;
    }
}

static inline double audit_frob_norm(const double *buf, size_t n) {
    double s = 0.0;
    for (size_t i = 0; i < n; ++i) s += buf[i] * buf[i];
    return sqrt(s);
}

static inline int audit_save_ref(const char *path, const double *buf, size_t n) {
    FILE *fp = fopen(path, "wb");
    if (!fp) return -1;
    uint64_t cnt = (uint64_t)n;
    int ok = (fwrite(&cnt, sizeof(cnt), 1, fp) == 1 && fwrite(buf, sizeof(double), n, fp) == n);
    fclose(fp);
    return ok ? 0 : -1;
}

static inline int audit_check_ref(const char *path, const double *got, size_t n,
                                  double *out_frob_rel, size_t *out_bit_diffs) {
    FILE *fp = fopen(path, "rb");
    if (!fp) return -1;
    uint64_t cnt = 0;
    if (fread(&cnt, sizeof(cnt), 1, fp) != 1 || cnt != (uint64_t)n) {
        fclose(fp);
        return -1;
    }
    const size_t chunk = 1u << 20;
    double *ref = (double *)malloc(chunk * sizeof(double));
    if (!ref) {
        fclose(fp);
        return -1;
    }
    double esq = 0.0, rsq = 0.0;
    size_t bdiffs = 0;
    size_t pos = 0;
    while (pos < n) {
        size_t todo = (n - pos < chunk) ? (n - pos) : chunk;
        if (fread(ref, sizeof(double), todo, fp) != todo) {
            free(ref);
            fclose(fp);
            return -1;
        }
        for (size_t i = 0; i < todo; ++i) {
            double g = got[pos + i], r = ref[i];
            double d = g - r;
            esq += d * d;
            rsq += r * r;
            uint64_t ug = 0, ur = 0;
            memcpy(&ug, &g, sizeof(ug));
            memcpy(&ur, &r, sizeof(ur));
            if (ug != ur) bdiffs++;
        }
        pos += todo;
    }
    free(ref);
    fclose(fp);
    if (out_frob_rel) *out_frob_rel = (rsq > 0.0) ? sqrt(esq / rsq) : sqrt(esq);
    if (out_bit_diffs) *out_bit_diffs = bdiffs;
    return 0;
}

/* ============================================================================
 * 3. Hardware Frequency (perf_event_open + /proc/cpuinfo aperf), coretemp, RAPL
 * ============================================================================ */

static inline double audit_calibrate_tsc_ghz(void) {
#if defined(__x86_64__) || defined(__i386__)
    double t0 = audit_now_sec();
    uint64_t c0 = __rdtsc();
    struct timespec req = {0, 20000000L}; /* 20 ms */
    nanosleep(&req, NULL);
    uint64_t c1 = __rdtsc();
    double t1 = audit_now_sec();
    double dt = t1 - t0;
    if (dt > 0.005 && c1 > c0) {
        double ghz = (double)(c1 - c0) / (dt * 1e9);
        if (ghz > 0.5 && ghz < 10.0) return ghz;
    }
#endif
    return 2.500;
}

typedef struct {
    uint64_t value;
    uint64_t time_enabled;
    uint64_t time_running;
} audit_perf_read_t;

typedef struct {
    /* Constant calibration & static hardware discovery */
    double tsc_ghz;
    audit_cpu_topo_t topo;
    char temp_path_s0[128];
    char temp_path_s1[128];
    int rapl_readable;
    char rapl_path_s0[128];
    char rapl_path_s1[128];
    uint64_t rapl_max_s0;
    uint64_t rapl_max_s1;

    /* perf_event_open fds (separate fds with inherit=1 for exact HW cycles / ref-cycles) */
    int fd_cycles;
    int fd_ref_cycles;
    int perf_ok;

    /* Background 200 ms sampler for /proc/cpuinfo aperf MHz & coretemp */
    pthread_t sampler_thread;
    int sampler_alive;
    pthread_mutex_t mu;
    pthread_cond_t cv;
    int sampler_stop;
    int sampling_active;

    /* Window accumulators */
    audit_perf_read_t cyc0, cyc1;
    audit_perf_read_t ref0, ref1;
    uint64_t rapl0_s0, rapl0_s1, rapl1_s0, rapl1_s1;
    double win_t0, win_t1;

    double aperf_sum_ghz;
    double aperf_min_ghz;
    double aperf_max_ghz;
    int aperf_samples;
    double temp_s0_max_c;
    double temp_s1_max_c;
    int temp_samples;

    /* Computed results after stop() */
    double f_hw_ghz;
    double aperf_mean_ghz;
    double temp_s0_c;
    double temp_s1_c;
    double rapl_total_w;
    int rapl_valid;
} audit_telemetry_t;

static inline int audit_read_u64_file(const char *path, uint64_t *out) {
    if (!path || !*path || !out) return -1;
    FILE *fp = fopen(path, "r");
    if (!fp) return -1;
    unsigned long long v = 0;
    int ok = (fscanf(fp, "%llu", &v) == 1);
    fclose(fp);
    if (!ok) return -1;
    *out = (uint64_t)v;
    return 0;
}

static inline void audit_discover_hwmon_coretemp(audit_telemetry_t *tel) {
    tel->temp_path_s0[0] = '\0';
    tel->temp_path_s1[0] = '\0';
    for (int idx = 0; idx < 16; ++idx) {
        char npath[128], name[64];
        snprintf(npath, sizeof(npath), "/sys/class/hwmon/hwmon%d/name", idx);
        FILE *fp = fopen(npath, "r");
        if (!fp) continue;
        if (!fgets(name, (int)sizeof(name), fp)) {
            fclose(fp);
            continue;
        }
        fclose(fp);
        if (strncmp(name, "coretemp", 8) != 0) continue;

        char lpath[128], label[64];
        snprintf(lpath, sizeof(lpath), "/sys/class/hwmon/hwmon%d/temp1_label", idx);
        int pkg = -1;
        fp = fopen(lpath, "r");
        if (fp) {
            if (fgets(label, (int)sizeof(label), fp)) {
                if (strstr(label, "id 0") != NULL) pkg = 0;
                else if (strstr(label, "id 1") != NULL) pkg = 1;
            }
            fclose(fp);
        }
        char tpath[128];
        snprintf(tpath, sizeof(tpath), "/sys/class/hwmon/hwmon%d/temp1_input", idx);
        uint64_t dummy = 0;
        if (audit_read_u64_file(tpath, &dummy) != 0) continue;
        if (pkg == 0 || (pkg < 0 && tel->temp_path_s0[0] == '\0')) {
            snprintf(tel->temp_path_s0, sizeof(tel->temp_path_s0), "%s", tpath);
        } else if (pkg == 1 || (pkg < 0 && tel->temp_path_s1[0] == '\0')) {
            snprintf(tel->temp_path_s1, sizeof(tel->temp_path_s1), "%s", tpath);
        }
    }
}

static inline void audit_discover_rapl(audit_telemetry_t *tel) {
    tel->rapl_readable = 0;
    snprintf(tel->rapl_path_s0, sizeof(tel->rapl_path_s0), "/sys/class/powercap/intel-rapl:0/energy_uj");
    snprintf(tel->rapl_path_s1, sizeof(tel->rapl_path_s1), "/sys/class/powercap/intel-rapl:1/energy_uj");
    uint64_t v0 = 0;
    if (audit_read_u64_file(tel->rapl_path_s0, &v0) == 0) {
        tel->rapl_readable = 1;
        if (audit_read_u64_file("/sys/class/powercap/intel-rapl:0/max_energy_range_uj", &tel->rapl_max_s0) != 0) {
            tel->rapl_max_s0 = 0;
        }
        if (audit_read_u64_file("/sys/class/powercap/intel-rapl:1/max_energy_range_uj", &tel->rapl_max_s1) != 0) {
            tel->rapl_max_s1 = 0;
        }
    }
}

static inline double audit_sample_cpuinfo_aperf_ghz(const cpu_set_t *active_mask) {
    FILE *fp = fopen("/proc/cpuinfo", "r");
    if (!fp) return 0.0;
    char line[256];
    int cur_cpu = -1;
    double sum_mhz = 0.0;
    int cnt = 0;
    while (fgets(line, (int)sizeof(line), fp)) {
        if (strncmp(line, "processor", 9) == 0) {
            const char *c = strchr(line, ':');
            if (c) cur_cpu = atoi(c + 1);
        } else if (strncmp(line, "cpu MHz", 7) == 0) {
            if (cur_cpu >= 0 && cur_cpu < CPU_SETSIZE && CPU_ISSET(cur_cpu, active_mask)) {
                const char *c = strchr(line, ':');
                if (c) {
                    double mhz = atof(c + 1);
                    if (mhz > 100.0) {
                        sum_mhz += mhz;
                        cnt++;
                    }
                }
            }
        }
    }
    fclose(fp);
    return (cnt > 0) ? (sum_mhz / (double)cnt / 1000.0) : 0.0;
}

static inline void audit_take_env_sample(audit_telemetry_t *tel) {
    double ghz = audit_sample_cpuinfo_aperf_ghz(&tel->topo.aff_mask);
    uint64_t t0 = 0, t1 = 0;
    int has_t0 = (tel->temp_path_s0[0] && audit_read_u64_file(tel->temp_path_s0, &t0) == 0);
    int has_t1 = (tel->temp_path_s1[0] && audit_read_u64_file(tel->temp_path_s1, &t1) == 0);

    pthread_mutex_lock(&tel->mu);
    if (ghz > 0.0) {
        tel->aperf_sum_ghz += ghz;
        if (tel->aperf_samples == 0 || ghz < tel->aperf_min_ghz) tel->aperf_min_ghz = ghz;
        if (tel->aperf_samples == 0 || ghz > tel->aperf_max_ghz) tel->aperf_max_ghz = ghz;
        tel->aperf_samples++;
    }
    if (has_t0) {
        double c0 = (double)t0 / 1000.0;
        if (tel->temp_samples == 0 || c0 > tel->temp_s0_max_c) tel->temp_s0_max_c = c0;
    }
    if (has_t1) {
        double c1 = (double)t1 / 1000.0;
        if (tel->temp_samples == 0 || c1 > tel->temp_s1_max_c) tel->temp_s1_max_c = c1;
    }
    if (has_t0 || has_t1) tel->temp_samples++;
    pthread_mutex_unlock(&tel->mu);
}

static void *audit_sampler_main(void *raw) {
    audit_telemetry_t *tel = (audit_telemetry_t *)raw;
    for (;;) {
        pthread_mutex_lock(&tel->mu);
        while (!tel->sampler_stop && !tel->sampling_active) {
            pthread_cond_wait(&tel->cv, &tel->mu);
        }
        if (tel->sampler_stop) {
            pthread_mutex_unlock(&tel->mu);
            break;
        }
        pthread_mutex_unlock(&tel->mu);

        audit_take_env_sample(tel);
        struct timespec req = {0, 200000000L}; /* 200 ms */
        nanosleep(&req, NULL);
    }
    return NULL;
}

static inline int audit_open_perf_hw(uint64_t config) {
#ifdef __linux__
    struct perf_event_attr pe;
    memset(&pe, 0, sizeof(pe));
    pe.type = PERF_TYPE_HARDWARE;
    pe.size = sizeof(pe);
    pe.config = config;
    pe.disabled = 0;
    pe.exclude_kernel = 1;
    pe.exclude_hv = 1;
    pe.inherit = 1;
    pe.read_format = PERF_FORMAT_TOTAL_TIME_ENABLED | PERF_FORMAT_TOTAL_TIME_RUNNING;
    long fd = syscall(__NR_perf_event_open, &pe, 0, -1, -1, 0);
    return (fd >= 0) ? (int)fd : -1;
#else
    (void)config;
    return -1;
#endif
}

static inline int audit_read_perf_fd(int fd, audit_perf_read_t *out) {
    memset(out, 0, sizeof(*out));
    if (fd < 0) return -1;
    ssize_t n = read(fd, out, sizeof(*out));
    return (n == (ssize_t)sizeof(*out)) ? 0 : -1;
}

/*
 * Initialize telemetry BEFORE spawning OpenMP / OpenBLAS / Ozaki / FMA worker threads!
 * 1. Spawns the sleeping background sampler thread FIRST (so it does NOT inherit perf fds).
 * 2. Opens perf_event_open fds with inherit=1 so all subsequent compute worker threads ARE counted.
 */
static inline void audit_telemetry_init(audit_telemetry_t *tel, const audit_cpu_topo_t *topo) {
    memset(tel, 0, sizeof(*tel));
    tel->fd_cycles = -1;
    tel->fd_ref_cycles = -1;
    tel->topo = *topo;
    tel->tsc_ghz = audit_calibrate_tsc_ghz();
    audit_discover_hwmon_coretemp(tel);
    audit_discover_rapl(tel);

    pthread_mutex_init(&tel->mu, NULL);
    pthread_cond_init(&tel->cv, NULL);
    if (pthread_create(&tel->sampler_thread, NULL, audit_sampler_main, tel) == 0) {
        tel->sampler_alive = 1;
    }

#ifdef __linux__
    tel->fd_cycles = audit_open_perf_hw(PERF_COUNT_HW_CPU_CYCLES);
    tel->fd_ref_cycles = audit_open_perf_hw(PERF_COUNT_HW_REF_CPU_CYCLES);
    if (tel->fd_cycles >= 0 && tel->fd_ref_cycles >= 0) {
        tel->perf_ok = 1;
    }
#endif
}

static inline void audit_telemetry_destroy(audit_telemetry_t *tel) {
    if (!tel) return;
    if (tel->sampler_alive) {
        pthread_mutex_lock(&tel->mu);
        tel->sampler_stop = 1;
        tel->sampling_active = 0;
        pthread_cond_broadcast(&tel->cv);
        pthread_mutex_unlock(&tel->mu);
        pthread_join(tel->sampler_thread, NULL);
        tel->sampler_alive = 0;
    }
    pthread_cond_destroy(&tel->cv);
    pthread_mutex_destroy(&tel->mu);
    if (tel->fd_cycles >= 0) close(tel->fd_cycles);
    if (tel->fd_ref_cycles >= 0) close(tel->fd_ref_cycles);
    tel->fd_cycles = -1;
    tel->fd_ref_cycles = -1;
}

static inline void audit_telemetry_start(audit_telemetry_t *tel, int enable_bg_sampler) {
    pthread_mutex_lock(&tel->mu);
    tel->aperf_sum_ghz = 0.0;
    tel->aperf_min_ghz = 0.0;
    tel->aperf_max_ghz = 0.0;
    tel->aperf_samples = 0;
    tel->temp_s0_max_c = 0.0;
    tel->temp_s1_max_c = 0.0;
    tel->temp_samples = 0;
    if (enable_bg_sampler && tel->sampler_alive) {
        tel->sampling_active = 1;
        pthread_cond_broadcast(&tel->cv);
    }
    pthread_mutex_unlock(&tel->mu);

    tel->win_t0 = audit_now_sec();
    if (tel->perf_ok) {
        (void)audit_read_perf_fd(tel->fd_cycles, &tel->cyc0);
        (void)audit_read_perf_fd(tel->fd_ref_cycles, &tel->ref0);
    }
    if (tel->rapl_readable) {
        (void)audit_read_u64_file(tel->rapl_path_s0, &tel->rapl0_s0);
        (void)audit_read_u64_file(tel->rapl_path_s1, &tel->rapl0_s1);
    }
}

static inline void audit_telemetry_stop(audit_telemetry_t *tel) {
    if (tel->perf_ok) {
        (void)audit_read_perf_fd(tel->fd_cycles, &tel->cyc1);
        (void)audit_read_perf_fd(tel->fd_ref_cycles, &tel->ref1);
    }
    if (tel->rapl_readable) {
        (void)audit_read_u64_file(tel->rapl_path_s0, &tel->rapl1_s0);
        (void)audit_read_u64_file(tel->rapl_path_s1, &tel->rapl1_s1);
    }
    tel->win_t1 = audit_now_sec();

    pthread_mutex_lock(&tel->mu);
    tel->sampling_active = 0;
    int had_samples = (tel->aperf_samples > 0 || tel->temp_samples > 0);
    pthread_mutex_unlock(&tel->mu);

    if (!had_samples) {
        audit_take_env_sample(tel);
    }

    tel->f_hw_ghz = 0.0;
    if (tel->perf_ok) {
        uint64_t dc = (tel->cyc1.value >= tel->cyc0.value) ? (tel->cyc1.value - tel->cyc0.value) : 0;
        uint64_t dr = (tel->ref1.value >= tel->ref0.value) ? (tel->ref1.value - tel->ref0.value) : 0;
        uint64_t dte_c = tel->cyc1.time_enabled - tel->cyc0.time_enabled;
        uint64_t dtr_c = tel->cyc1.time_running - tel->cyc0.time_running;
        uint64_t dte_r = tel->ref1.time_enabled - tel->ref0.time_enabled;
        uint64_t dtr_r = tel->ref1.time_running - tel->ref0.time_running;
        double sc = (dtr_c > 0 && dte_c > 0) ? ((double)dc * ((double)dte_c / (double)dtr_c)) : (double)dc;
        double sr = (dtr_r > 0 && dte_r > 0) ? ((double)dr * ((double)dte_r / (double)dtr_r)) : (double)dr;
        if (sr > 0.0 && sc > 0.0) {
            tel->f_hw_ghz = tel->tsc_ghz * (sc / sr);
        }
    }

    pthread_mutex_lock(&tel->mu);
    tel->aperf_mean_ghz = (tel->aperf_samples > 0) ? (tel->aperf_sum_ghz / (double)tel->aperf_samples) : 0.0;
    tel->temp_s0_c = tel->temp_s0_max_c;
    tel->temp_s1_c = tel->temp_s1_max_c;
    pthread_mutex_unlock(&tel->mu);

    tel->rapl_valid = 0;
    tel->rapl_total_w = 0.0;
    double dt = tel->win_t1 - tel->win_t0;
    if (tel->rapl_readable && dt > 0.0) {
        uint64_t d0 = (tel->rapl1_s0 >= tel->rapl0_s0)
            ? (tel->rapl1_s0 - tel->rapl0_s0)
            : (tel->rapl_max_s0 > 0 ? (tel->rapl_max_s0 - tel->rapl0_s0 + tel->rapl1_s0) : 0);
        uint64_t d1 = (tel->rapl1_s1 >= tel->rapl0_s1)
            ? (tel->rapl1_s1 - tel->rapl0_s1)
            : (tel->rapl_max_s1 > 0 ? (tel->rapl_max_s1 - tel->rapl0_s1 + tel->rapl1_s1) : 0);
        tel->rapl_total_w = ((double)d0 + (double)d1) * 1e-6 / dt;
        tel->rapl_valid = 1;
    }
}

/* Parse comma-separated positive integers (e.g. "2048,4096,8192,16384") */
static inline int audit_parse_int_list(const char *str, int *out, int max_n) {
    if (!str || !out || max_n <= 0) return 0;
    int cnt = 0;
    const char *p = str;
    while (*p && cnt < max_n) {
        while (*p && (isspace((unsigned char)*p) || *p == ',')) ++p;
        if (!*p) break;
        char *end = NULL;
        long v = strtol(p, &end, 10);
        if (end == p) break;
        if (v > 0) out[cnt++] = (int)v;
        p = end;
    }
    return cnt;
}

#endif /* BENCH_AUDIT_COMMON_H */
