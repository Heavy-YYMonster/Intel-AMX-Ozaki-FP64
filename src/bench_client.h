#ifndef BENCH_CLIENT_H
#define BENCH_CLIENT_H

#include "bench_audit_common.h"
#include <limits.h>

static inline int client_int(const char *v, int *out) {
    char *end;
    long n = strtol(v, &end, 10);
    if (end == v || *end || n < INT_MIN || n > INT_MAX) return 0;
    *out = (int)n;
    return 1;
}

static inline int client_list(const char *v, int *out, int capacity, int min, int max) {
    int count = 0;
    while (*v) {
        while (isspace((unsigned char)*v) || *v == ',') ++v;
        if (!*v) break;
        char *end;
        long n = strtol(v, &end, 10);
        if (n < min || n > max || count == capacity ||
            end == v || (*end && !isspace((unsigned char)*end) && *end != ',')) return 0;
        out[count++] = (int)n;
        v = end;
    }
    return count;
}

static inline double client_now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec * 1e-6;
}

/* These clients have always used the upper middle value for even counts. */
static inline double client_median(double *values, int n) {
    qsort(values, (size_t)n, sizeof(double), audit_cmp_double);
    return values[n / 2];
}

enum { CLIENT_PAGE_BYTES = 2u << 20 };

static inline size_t client_aligned_size(size_t bytes) {
    size_t mask = CLIENT_PAGE_BYTES - 1u;
    return bytes ? (bytes + mask) & ~mask : CLIENT_PAGE_BYTES;
}

static inline void *client_alloc(size_t bytes) {
    if (bytes > SIZE_MAX - (CLIENT_PAGE_BYTES - 1u)) return NULL;
    size_t size = client_aligned_size(bytes);
    void *p = aligned_alloc(CLIENT_PAGE_BYTES, size);
#ifdef MADV_HUGEPAGE
    if (p) (void)madvise(p, size, MADV_HUGEPAGE);
#endif
    return p;
}

/* Each saved block starts with the number of doubles, also for ZGEMM. */
static inline int client_write_ref(FILE *fp, const double *buf, size_t n) {
    uint64_t count = n;
    return fwrite(&count, sizeof(count), 1, fp) == 1 && fwrite(buf, sizeof(*buf), n, fp) == n;
}

/* Only the complex preload suite treats two NaNs as equal and also
 * checks finite values bit-for-bit for its atomicity cases. */
static inline double client_difference(const double *got, const double *ref,
                                       size_t n, size_t *non_nan_diffs) {
    double esq = 0.0, rsq = 0.0;
    size_t diffs = 0;
    for (size_t i = 0; i < n; ++i) {
        if (non_nan_diffs) {
            if (isnan(got[i]) && isnan(ref[i])) continue;
            diffs += memcmp(&got[i], &ref[i], sizeof(double)) != 0;
        }
        double d = got[i] - ref[i];
        esq += d * d;
        rsq += ref[i] * ref[i];
    }
    if (non_nan_diffs) *non_nan_diffs = diffs;
    return rsq > 0.0 ? sqrt(esq / rsq) : sqrt(esq);
}

#endif
