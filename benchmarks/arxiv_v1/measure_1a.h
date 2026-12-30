/* Audited PMU + NUMA + Outside-Load measurement header for arXiv v1 frozen (1A) runs.
 * Opens constrained GP0-3 events (OCR, L1, L2, L3) before unconstrained GP4-7 events
 * (AMX_BUSY, LLC_MISS) alongside Fixed CPU_CYCLES and REF_CPU_CYCLES so mux == 1.000
 * and L3 stall counts are valid on Intel Emerald Rapids (Family 6, Model 207). */
#define _GNU_SOURCE
#include "bench_audit_common.h"
#include "ozaki_blas.h"

#include <dlfcn.h>
#include <limits.h>
#include <malloc.h>
#include <sys/resource.h>

#ifndef USE_MKL
static _Atomic size_t requested, usable;
void *aligned_alloc(size_t alignment, size_t size) {
    void *(*allocate)(size_t, size_t) = dlsym(RTLD_NEXT, "aligned_alloc");
    if (!allocate) abort();
    void *p = allocate(alignment, size);
    if (p) {
        requested += size;
        usable += malloc_usable_size(p);
    }
    return p;
}
#endif

static long rss_kib(void) {
    FILE *fp = fopen("/proc/self/smaps_rollup", "r");
    char line[256];
    long rss = -1;
    if (!fp) exit(2);
    while (fgets(line, sizeof line, fp))
        if (sscanf(line, "Rss: %ld", &rss) == 1) break;
    fclose(fp);
    if (rss < 0) exit(2);
    return rss;
}

static void numa_pages(const char *stage) {
    FILE *fp = fopen("/proc/self/numa_maps", "r");
    char line[2048];
    long pages[2] = {0};
    if (!fp) exit(2);
    while (fgets(line, sizeof line, fp)) {
        if (!strstr(line, " anon=")) continue;
        for (int i = 0; i < 2; ++i) {
            char *p = strstr(line, i ? " N1=" : " N0=");
            if (p) pages[i] += strtol(p + 4, NULL, 10);
        }
    }
    fclose(fp);
    printf("NUMA %s anon_pages=%ld+%ld\n", stage, pages[0], pages[1]);
}

enum { OCR, L1, L2, L3, AMX, MISS, CYC, REF, CORE_EVENTS, EVENTS = CORE_EVENTS + 32 };
static int fd[EVENTS], nfds;
static audit_perf_read_t start[EVENTS];

static int counter(int type, unsigned config, uint64_t filter, int cpu) {
    struct perf_event_attr p = {
        .type = type, .size = sizeof p, .config = config, .config1 = filter,
        .read_format = PERF_FORMAT_TOTAL_TIME_ENABLED | PERF_FORMAT_TOTAL_TIME_RUNNING,
        .exclude_kernel = cpu < 0, .exclude_hv = cpu < 0, .inherit = cpu < 0
    };
    return (int)syscall(__NR_perf_event_open, &p, cpu < 0 ? 0 : -1, cpu, -1, 0);
}

static void counters(unsigned long nodes) {
    /* Constrained GP0-3 events first: OCR, CYCLE_ACTIVITY.{L1D,L2,L3} */
    fd[OCR]  = counter(PERF_TYPE_RAW, 0x012a, 0x73c004477ULL, -1);
    fd[L1]   = counter(PERF_TYPE_RAW, 0x0c000ca3, 0, -1);
    fd[L2]   = counter(PERF_TYPE_RAW, 0x050005a3, 0, -1);
    fd[L3]   = counter(PERF_TYPE_RAW, 0x060006a3, 0, -1);
    /* Unconstrained GP4-7 events: EXE.AMX_BUSY, LONGEST_LAT_CACHE.MISS */
    fd[AMX]  = counter(PERF_TYPE_RAW, 0x02b7, 0, -1);
    fd[MISS] = counter(PERF_TYPE_RAW, 0x412e, 0, -1);
    /* Fixed counters 1 & 2 */
    fd[CYC]  = audit_open_perf_hw(PERF_COUNT_HW_CPU_CYCLES);
    fd[REF]  = audit_open_perf_hw(PERF_COUNT_HW_REF_CPU_CYCLES);
    for (int i = 0; i < CORE_EVENTS; i++) {
        if (fd[i] < 0) {
            printf("PERF_ERROR %d errno=%d\n", i, errno);
            exit(3);
        }
    }
    nfds = CORE_EVENTS;
    for (int i = 0; i < 8; ++i) {
        char path[128];
        uint64_t type;
        snprintf(path, sizeof path, "/sys/devices/uncore_imc_%d/type", i);
        if (audit_read_u64_file(path, &type)) goto unavailable;
        for (int node = 0; node < 2; ++node) {
            if (!(nodes & (1ul << node))) continue;
            for (int wr = 0; wr < 2; ++wr) {
                fd[nfds] = counter((int)type, wr ? 0xf005 : 0xcf05, 0, node * 32);
                if (fd[nfds] < 0) goto unavailable;
                ++nfds;
            }
        }
    }
    return;
unavailable:
    printf("IMC unavailable errno=%d\n", errno);
    while (nfds > CORE_EVENTS) close(fd[--nfds]);
}

static double outside_seconds(void) {
    FILE *fp = fopen("/proc/stat", "r");
    double user, nice;
    struct rusage ru;
    if (!fp || fscanf(fp, "cpu %lf %lf", &user, &nice) != 2 ||
        getrusage(RUSAGE_SELF, &ru)) exit(2);
    fclose(fp);
    return (user + nice) / (double)sysconf(_SC_CLK_TCK) - ru.ru_utime.tv_sec - 1e-6 * ru.ru_utime.tv_usec;
}

static void measure(double tsc, int calls, double sec) {
    double mux = 1.0, values[EVENTS], imc[2] = {0};
    for (int i = 0; i < nfds; ++i) {
        audit_perf_read_t end;
        if (audit_read_perf_fd(fd[i], &end)) exit(3);
        double te = (double)(end.time_enabled - start[i].time_enabled);
        double tr = (double)(end.time_running - start[i].time_running);
        if (te <= 0 || tr <= 0) exit(3);
        mux = fmin(mux, tr / te);
        values[i] = (double)(end.value - start[i].value) * te / tr;
        if (i >= CORE_EVENTS) imc[(i - CORE_EVENTS) % 2] += values[i] * 64e-9;
    }
    double gb = values[OCR] * 64e-9;
    printf("EVENTS cycles=%.0f ref=%.0f amx=%.0f busy=%.9f l1=%.9f l2=%.9f l3=%.9f llc_miss=%.0f ocr=%.0f tsc=%.9f\n",
           values[CYC] / calls, values[REF] / calls, values[AMX] / calls,
           values[AMX] / values[CYC], values[L1] / values[CYC],
           values[L2] / values[CYC], values[L3] / values[CYC],
           values[MISS] / calls, values[OCR] / calls, tsc);
    printf("ROW mux=%.9f GHz=%.4f ocrGB=%.12f ocrGBps=%.12f imc_fds=%d ",
           mux, tsc * values[CYC] / values[REF], gb / calls, gb / sec, nfds - CORE_EVENTS);
    if (nfds > CORE_EVENTS)
        printf("imcRdGB=%.6f imcWrGB=%.6f imcRdGBps=%.6f imcWrGBps=%.6f ",
               imc[0] / calls, imc[1] / calls, imc[0] / sec, imc[1] / sec);
    if (!(gb > 0 && mux >= 0.99 && values[REF] > 0)) exit(3);
}
