#ifndef OZAKI_UTIL_H
#define OZAKI_UTIL_H

#include <limits.h>
#include <stdlib.h>
#include <time.h>

static inline double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec * 1e-6;
}

static inline int min_int(int a, int b) { return a < b ? a : b; }

/* Input dimensions have already been checked for padding headroom. */
static inline int round_up_i(int x, int align) {
    return ((x + (align - 1)) / align) * align;
}

static inline int normalize_tile_cap(int value) {
    if (value <= 0) return 0;
    if (value >= INT_MAX - 31) return INT_MAX - 31;
    return round_up_i(value < 64 ? 64 : value, 32);
}

static inline int ozaki_parse_env_int(const char *name, int fallback, int *present) {
    const char *v = getenv(name);
    if (present) *present = 0;
    if (!v || !*v) return fallback;
    char *end;
    long val = strtol(v, &end, 10);
    if (end == v || val < INT_MIN || val > INT_MAX) return fallback;
    if (present) *present = 1;
    return (int)val;
}

#endif
