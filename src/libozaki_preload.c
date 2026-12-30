#define _GNU_SOURCE

#include "ozaki_x86_baseline.h"

/* Also apply the baseline to this entire file when built by the release
 * Makefile, which uses the accelerated flags for every translation unit. */
#if defined(__x86_64__) && defined(__AVX__)
#if defined(__clang__)
#pragma clang attribute push(OZAKI_X86_BASELINE, apply_to = function)
#elif defined(__GNUC__)
#define OZAKI_PRAGMA_INNER(x) _Pragma(#x)
#define OZAKI_PRAGMA(x) OZAKI_PRAGMA_INNER(x)
OZAKI_PRAGMA(GCC target(OZAKI_X86_BASELINE_ARCH))
#endif
#endif

#include "ozaki_blas_internal.h"
#include "ozaki_zgemm.h"

#include <ctype.h>
#include <dlfcn.h>
#include <limits.h>
#include <pthread.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>

#ifdef __linux__
#include <link.h>
#endif

#if defined(__linux__) && defined(__x86_64__)
#include <cpuid.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif

/* Standard CBLAS constants (identical across MKL, OpenBLAS, BLIS, Netlib) */
enum {
    OZ_CBLAS_ROW_MAJOR  = 101,
    OZ_CBLAS_COL_MAJOR  = 102,
    OZ_CBLAS_NO_TRANS   = 111,
    OZ_CBLAS_TRANS      = 112,
    OZ_CBLAS_CONJ_TRANS = 113
};

/* Keep the integer and scalar ABI visible at each definition. Generic
 * x86-64 CBLAS interceptors take full register/stack slots, then narrow
 * their low 32 bits only on the LP64 path. Fortran passes all pointers on. */
#define DGEMM_ARGS(I) int layout, int ta, int tb, I m, I n, I k, \
    double alpha, const double *a, I lda, const double *b, I ldb, double beta, double *c, I ldc
#define ZGEMM_ARGS(I) int layout, int ta, int tb, I m, I n, I k, \
    const void *alpha, const void *a, I lda, const void *b, I ldb, const void *beta, void *c, I ldc
#define F77_ARGS(I, T) const char *ta, const char *tb, const I *m, const I *n, const I *k, \
    const T *alpha, const T *a, const I *lda, const T *b, const I *ldb, \
    const T *beta, T *c, const I *ldc
#define GEMM_VALUES ta, tb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc

typedef void dgemm_lp64(DGEMM_ARGS(int));
typedef void zgemm_lp64(ZGEMM_ARGS(int));
typedef void dgemm_ilp64(DGEMM_ARGS(int64_t));
typedef void zgemm_ilp64(ZGEMM_ARGS(int64_t));
typedef void dgemm_byref(F77_ARGS(void, double));
typedef void zgemm_byref(F77_ARGS(void, void));
typedef void dgemm64_byref(F77_ARGS(int64_t, double));
typedef void zgemm64_byref(F77_ARGS(int64_t, void));
typedef int (*mkl_get_max_threads_fn_t)(void);
typedef int (*omp_in_parallel_fn_t)(void);

extern dgemm_ilp64 cblas_dgemm, cblas_dgemm64_, scipy_cblas_dgemm64_;
extern zgemm_ilp64 cblas_zgemm, cblas_zgemm64_, scipy_cblas_zgemm64_;
extern dgemm_byref dgemm_, DGEMM, dgemm;
extern zgemm_byref zgemm_, ZGEMM, zgemm;
extern dgemm64_byref dgemm64_, DGEMM64_, scipy_dgemm64_;
extern zgemm64_byref zgemm64_, ZGEMM64_, scipy_zgemm64_;

static pthread_once_t g_init_once = PTHREAD_ONCE_INIT;
static pthread_mutex_t g_ctx_mu = PTHREAD_MUTEX_INITIALIZER;

/* A lazy cache per symbol supports late RTLD_LOCAL dlopen. Bind the name,
 * cache and address together so an alias cannot resolve back to itself. */
typedef struct {
    void **slot;
    const char *name;
    const void *self;
} host_blas_t;

static void *host_cblas_dgemm, *host_cblas_dgemm64_, *host_scipy_cblas_dgemm64_;
static void *host_cblas_zgemm, *host_cblas_zgemm64_, *host_scipy_cblas_zgemm64_;
static void *host_dgemm_, *host_DGEMM, *host_dgemm;
static void *host_zgemm_, *host_ZGEMM, *host_zgemm;
static void *host_dgemm64_, *host_DGEMM64_, *host_scipy_dgemm64_;
static void *host_zgemm64_, *host_ZGEMM64_, *host_scipy_zgemm64_;
#define OZ_SELF_ADDR(fn) \
    ({ const void *_oz_p = NULL; __typeof__(&(fn)) _oz_f = &(fn); memcpy(&_oz_p, &_oz_f, sizeof(_oz_p)); _oz_p; })
#define HOST_BLAS(fn) ((host_blas_t){&host_##fn, #fn, OZ_SELF_ADDR(fn)})


static void *g_real_mkl_max_threads_sym = NULL;
static void *g_omp_in_parallel_sym      = NULL;

static int g_amx_hw_available = 0;
static int g_amx_permission = 0;
static int g_disable        = 0;
static int g_disable_zgemm  = 0;
static int g_ilp64_detected = 0;
static int g_ilp64_warned   = 0;
static int g_verbose        = 0;
static int g_s              = 16;
static int g_zgemm_s        = 0;  /* 0 => default 17 (2M) / 16 (4M) */
static int g_zgemm_s_unsupported = 0;
static int g_zgemm_algo     = OZAKI_ZGEMM_ALGO_AUTO;
static int g_zgemm_delta    = 12;
static int g_threads        = 0;
static ozaki_numa_mode_t g_numa_mode = OZAKI_NUMA_AUTO;

static unsigned long long g_last_phdr_key = 0;

static ozaki_blas_ctx_t *g_ctx = NULL;
static int g_ctx_failed = 0;

static ozaki_numa_topo_t g_init_topo;
static int g_has_init_topo = 0;

static __thread int tls_preload_depth = 0;

/* This DSO links the Sapphire Rapids backend, including its AVX-512 encoder
 * and IFMA CRT. Check both CPU features and OS-enabled register state before
 * calling any backend code. Linux manages XTILEDATA permission separately. */
static int preload_has_amx_hardware(void) {
#if defined(__linux__) && defined(__x86_64__)
    unsigned int eax, ebx, ecx, edx;
    const unsigned int required_1_ecx = bit_SSE3 | bit_SSSE3 | bit_FMA |
        bit_SSE4_1 | bit_SSE4_2 | bit_MOVBE | bit_POPCNT |
        bit_XSAVE | bit_OSXSAVE | bit_AVX | bit_F16C;
    const unsigned int required_7_ebx = bit_BMI | bit_AVX2 | bit_BMI2 |
        bit_AVX512F | bit_AVX512DQ | bit_AVX512IFMA | bit_AVX512CD |
        bit_AVX512BW | bit_AVX512VL;
    /* The optimized packing loops can also compile to AVX-512 VPDPWSSD. */
    const unsigned int required_7_ecx = bit_AVX512VBMI | bit_AVX512VBMI2 | bit_AVX512VNNI;
    const unsigned int required_7_edx = (1u << 24) | (1u << 25); /* AMX-TILE, AMX-INT8 */
    const unsigned int required_ext_ecx = bit_LZCNT | (1u << 8); /* PREFETCHW */
    const unsigned int xcr0_required = 0xe6u | (1u << 17) | (1u << 18);

    if (!__get_cpuid(1, &eax, &ebx, &ecx, &edx) ||
        (ecx & required_1_ecx) != required_1_ecx ||
        !__get_cpuid_count(7, 0, &eax, &ebx, &ecx, &edx) ||
        (ebx & required_7_ebx) != required_7_ebx ||
        (ecx & required_7_ecx) != required_7_ecx ||
        (edx & required_7_edx) != required_7_edx ||
        !__get_cpuid(0x80000001u, &eax, &ebx, &ecx, &edx) ||
        (ecx & required_ext_ecx) != required_ext_ecx) {
        return 0;
    }

    /* XGETBV is legal only after the OSXSAVE check above. XCR0 includes
     * SSE, YMM, opmask, ZMM state and both tile components. */
    __asm__ volatile ("xgetbv" : "=a"(eax), "=d"(edx) : "c"(0));
    return (eax & xcr0_required) == xcr0_required;
#else
    return 0;
#endif
}

static int preload_has_amx_permission(void) {
#if defined(__linux__) && defined(__x86_64__)
    if (__atomic_load_n(&g_amx_permission, __ATOMIC_ACQUIRE)) return 1;

    const unsigned long tile_mask = (1ul << 17) | (1ul << 18);
    const unsigned long tiledata = 18;
    const unsigned long get_xcomp_perm = 0x1022;
    const unsigned long req_xcomp_perm = 0x1023;
    unsigned long permitted = 0;
    if (syscall(SYS_arch_prctl, get_xcomp_perm, &permitted) != 0) return 0;
    if ((permitted & tile_mask) != tile_mask) {
        if (syscall(SYS_arch_prctl, req_xcomp_perm, tiledata) != 0 ||
            syscall(SYS_arch_prctl, get_xcomp_perm, &permitted) != 0 ||
            (permitted & tile_mask) != tile_mask) {
            return 0;
        }
    }

    /* Linux permission is process-wide. Leave failures retryable, since an
     * application can change its alternate signal stacks after a denial. */
    __atomic_store_n(&g_amx_permission, 1, __ATOMIC_RELEASE);
    return 1;
#else
    return 0;
#endif
}

/* Case-insensitive substring helper (portable across glibc/BSD) */
static int contains_ci(const char *haystack, const char *needle) {
    if (!haystack || !needle || !*needle) return 0;
    size_t nlen = strlen(needle);
    for (const char *p = haystack; *p; ++p) {
        size_t i = 0;
        while (i < nlen && p[i] &&
               tolower((unsigned char)p[i]) == tolower((unsigned char)needle[i])) {
            ++i;
        }
        if (i == nlen) return 1;
    }
    return 0;
}

#ifdef __linux__
static int is_self_dso_name(const char *name) {
    if (!name || !name[0]) return 1;
    return contains_ci(name, "libozaki_dgemm") || contains_ci(name, "ozaki_preload");
}

static int is_blas_dso_name(const char *name) {
    return contains_ci(name, "mkl") ||
           contains_ci(name, "openblas") ||
           contains_ci(name, "blis") ||
           contains_ci(name, "blas");
}

static int is_omp_dso_name(const char *name) {
    return contains_ci(name, "iomp") ||
           contains_ci(name, "gomp") ||
           contains_ci(name, "libomp");
}

typedef struct {
    const char *sym_name;
    const void *self_addr;
    void       *found_sym;
    int       (*accept)(const char *);
} symbol_search_t;

static int find_symbol_cb(struct dl_phdr_info *info, size_t size, void *data) {
    (void)size;
    symbol_search_t *s = (symbol_search_t *)data;
    if (!info || !info->dlpi_name || !info->dlpi_name[0]) return 0;
    const char *name = info->dlpi_name;
    if (is_self_dso_name(name)) return 0;
    if (s->accept && !s->accept(name)) return 0;
    void *h = dlopen(name, RTLD_LAZY | RTLD_NOLOAD);
    if (h) {
        void *sym = dlsym(h, s->sym_name);
        dlclose(h);
        if (sym && sym != s->self_addr) {
            s->found_sym = sym;
            return 1;
        }
    }
    return 0;
}

static int ilp64_phdr_cb(struct dl_phdr_info *info, size_t size, void *data) {
    (void)size;
    int *found = (int *)data;
    if (info && info->dlpi_name && info->dlpi_name[0]) {
        const char *name = info->dlpi_name;
        if (contains_ci(name, "mkl_intel_ilp64") ||
            contains_ci(name, "openblas64") ||
            contains_ci(name, "_ilp64")) {
            *found = 1;
            return 1;
        }
    }
    return 0;
}

static int phdr_quick_key_cb(struct dl_phdr_info *info, size_t size, void *data) {
    unsigned long long *key = (unsigned long long *)data;
#if defined(__GLIBC__) && (__GLIBC__ > 2 || (__GLIBC__ == 2 && __GLIBC_MINOR__ >= 4))
    if (info && size >= offsetof(struct dl_phdr_info, dlpi_adds) + sizeof(info->dlpi_adds)) {
        *key = info->dlpi_adds + 1ULL;
        return 1; /* O(1): stop immediately after reading dlpi_adds */
    }
#endif
    (void)info;
    (void)size;
    (*key)++;
    return 0;
}
#endif /* __linux__ */

static int detect_ilp64_runtime(void) {
    const char *layer = getenv("MKL_INTERFACE_LAYER");
    if (layer && contains_ci(layer, "ILP64")) {
        return 1;
    }
#ifdef __linux__
    int found = 0;
    dl_iterate_phdr(ilp64_phdr_cb, &found);
    if (found) return 1;
#endif
    return 0;
}

static void *resolve_real_blas_sym(const char *name, const void *self_addr) {
    if (!name || !*name) return NULL;

    void *sym = dlsym(RTLD_NEXT, name);
    if (sym && sym != self_addr) return sym;

    sym = dlsym(RTLD_DEFAULT, name);
    if (sym && sym != self_addr) return sym;

#ifdef __linux__
    symbol_search_t s = {name, self_addr, NULL, is_blas_dso_name};
    dl_iterate_phdr(find_symbol_cb, &s);
    if (s.found_sym) return s.found_sym;

    /* Secondary pass across all loaded non-self DSOs (e.g., RTLD_LOCAL Python wheels) */
    s.accept = NULL;
    dl_iterate_phdr(find_symbol_cb, &s);
    if (s.found_sym) return s.found_sym;
#endif
    return NULL;
}

static void *resolve_real_blas_cached(void **cache_slot, const char *name, const void *self_addr) {
    void *sym = __atomic_load_n(cache_slot, __ATOMIC_ACQUIRE);
    if (sym) return sym;
    sym = resolve_real_blas_sym(name, self_addr);
    if (sym) {
        __atomic_store_n(cache_slot, sym, __ATOMIC_RELEASE);
    }
    return sym;
}

static void *resolve_omp_in_parallel_sym(void) {
    void *sym = dlsym(RTLD_DEFAULT, "omp_in_parallel");
    if (sym) return sym;
#ifdef __linux__
    symbol_search_t s = {"omp_in_parallel", NULL, NULL, is_omp_dso_name};
    dl_iterate_phdr(find_symbol_cb, &s);
    sym = s.found_sym;
#endif
    return sym;
}

static void mark_ilp64_detected_once(void) {
    __atomic_store_n(&g_ilp64_detected, 1, __ATOMIC_RELEASE);
    if (__atomic_exchange_n(&g_ilp64_warned, 1, __ATOMIC_ACQ_REL) == 0) {
        fprintf(stderr,
                "[ozaki-preload] ILP64 BLAS detected; disabling Ozaki LP64 interception and forwarding to native BLAS\n");
    }
}

/* Re-check ILP64 DSOs and omp_in_parallel whenever new shared libraries are dlopen()ed */
static void refresh_dynamic_runtime_state(int check_ilp64) {
    int cur_ilp64 = __atomic_load_n(&g_ilp64_detected, __ATOMIC_ACQUIRE);
    void *cur_omp = __atomic_load_n(&g_omp_in_parallel_sym, __ATOMIC_ACQUIRE);
    if ((!check_ilp64 || cur_ilp64) && cur_omp != NULL) return;

#ifdef __linux__
    unsigned long long key = 0;
    dl_iterate_phdr(phdr_quick_key_cb, &key);
    unsigned long long prev_key = __atomic_load_n(&g_last_phdr_key, __ATOMIC_ACQUIRE);
    if (key != 0 && key == prev_key) return;
#endif

    if (!cur_ilp64 && detect_ilp64_runtime()) {
        mark_ilp64_detected_once();
    }
    if (!cur_omp) {
        void *osym = resolve_omp_in_parallel_sym();
        if (osym) {
            __atomic_store_n(&g_omp_in_parallel_sym, osym, __ATOMIC_RELEASE);
        }
    }
#ifdef __linux__
    if (key != 0) {
        __atomic_store_n(&g_last_phdr_key, key, __ATOMIC_RELEASE);
    }
#endif
}

/*
 * Capture initial process CPU/NUMA affinity BEFORE main() and BEFORE Intel libiomp5
 * (under KMP_AFFINITY=granularity=fine,compact,1,0) can shrink the main thread's
 * sched_setaffinity mask to a single core on an early small-GEMM MKL fallback.
 */
__attribute__((constructor))
static void ozaki_preload_ctor(void) {
    if (ozaki_numa_detect_topology(&g_init_topo) == 0) {
        g_has_init_topo = 1;
    }
}

/* Fork safety: reset parent context pointers & mutex WITHOUT touching dead parent threads */
static void ozaki_preload_after_fork_child(void) {
    pthread_mutex_init(&g_ctx_mu, NULL);
    g_ctx = NULL;
    g_ctx_failed = 0;
    __atomic_store_n(&g_amx_permission, 0, __ATOMIC_RELAXED);
    tls_preload_depth = 0;
}

static int preload_env_enabled(const char *name) {
    const char *v = getenv(name);
    return v && *v && strcmp(v, "0") && strcasecmp(v, "false") && strcasecmp(v, "no");
}

static int preload_env_pos_int(const char *name) {
    const char *v = getenv(name);
    if (!v || !*v) return 0;
    char *end = NULL;
    long val = strtol(v, &end, 10);
    if (end == v || val <= 0) return 0;
    return (int)val;
}

static void *resolve_host(host_blas_t host) {
    return resolve_real_blas_cached(host.slot, host.name, host.self);
}

static void init_preload_once(void) {
    if (!g_has_init_topo && ozaki_numa_detect_topology(&g_init_topo) == 0) {
        g_has_init_topo = 1;
    }
    (void)pthread_atfork(NULL, NULL, ozaki_preload_after_fork_child);
    const host_blas_t initial[] = {
        HOST_BLAS(cblas_dgemm), HOST_BLAS(cblas_zgemm),
        HOST_BLAS(dgemm_), HOST_BLAS(DGEMM), HOST_BLAS(dgemm),
        HOST_BLAS(zgemm_), HOST_BLAS(ZGEMM), HOST_BLAS(zgemm)
    };
    for (size_t i = 0; i < sizeof(initial) / sizeof(initial[0]); ++i)
        (void)resolve_host(initial[i]);
    (void)resolve_real_blas_cached(&g_real_mkl_max_threads_sym, "mkl_get_max_threads", NULL);

    /* Lazily resolve OpenMP nested-parallel query (ZERO static OpenMP link dep!) */
    void *osym = resolve_omp_in_parallel_sym();
    if (osym) {
        __atomic_store_n(&g_omp_in_parallel_sym, osym, __ATOMIC_RELEASE);
    }

    if (detect_ilp64_runtime()) {
        mark_ilp64_detected_once();
    }

#ifdef __linux__
    unsigned long long key = 0;
    dl_iterate_phdr(phdr_quick_key_cb, &key);
    if (key != 0) {
        __atomic_store_n(&g_last_phdr_key, key, __ATOMIC_RELEASE);
    }
#endif

    g_disable = preload_env_enabled("OZAKI_DISABLE");
    g_amx_hw_available = !g_disable && preload_has_amx_hardware();
    g_disable_zgemm = preload_env_enabled("OZAKI_DISABLE_ZGEMM");
    g_verbose = preload_env_enabled("OZAKI_VERBOSE");

    const char *v = getenv("OZAKI_S");
    if (v && *v) {
        if (strcasecmp(v, "auto") == 0) {
            g_s = 0;
        } else {
            char *end = NULL;
            long sv = strtol(v, &end, 10);
            if (end != v && (sv == 0 || (sv >= 2 && sv <= OZAKI_MAX_MODULI))) {
                g_s = (int)sv;
            }
        }
    }

    v = getenv("OZAKI_ZGEMM_ALGO");
    if (v && *v) {
        if (strcasecmp(v, "2m") == 0 || strcmp(v, "1") == 0) {
            g_zgemm_algo = OZAKI_ZGEMM_ALGO_2M;
        } else if (strcasecmp(v, "4m") == 0 || strcmp(v, "2") == 0) {
            g_zgemm_algo = OZAKI_ZGEMM_ALGO_4M;
        } else {
            g_zgemm_algo = OZAKI_ZGEMM_ALGO_AUTO;
        }
    }

    v = getenv("OZAKI_ZGEMM_S");
    if (v && *v) {
        char *end = NULL;
        long sv = strtol(v, &end, 10);
        int max_s = (g_zgemm_algo == OZAKI_ZGEMM_ALGO_2M)
                  ? OZAKI_Z2M_MAX_MODULI
                  : OZAKI_Z4M_MAX_MODULI;
        if (end != v) {
            if (sv > max_s) {
                g_zgemm_s_unsupported = 1;
            } else if (sv == 0 || sv >= 2) {
                g_zgemm_s = (int)sv;
            } else {
                g_zgemm_s_unsupported = -1;
            }
        }
    }

    v = getenv("OZAKI_ZGEMM_DELTA");
    if (v && *v) {
        char *end = NULL;
        long dv = strtol(v, &end, 10);
        if (end != v && dv >= 0 && dv <= 64) {
            g_zgemm_delta = (int)dv;
        }
    }

    g_threads = preload_env_pos_int("OZAKI_THREADS");

    v = getenv("OZAKI_NUMA");
    if (v && *v) {
        if (strcmp(v, "0") == 0 || strcasecmp(v, "single") == 0 || strcasecmp(v, "off") == 0) {
            g_numa_mode = OZAKI_NUMA_SINGLE;
        } else if (strcmp(v, "1") == 0 || strcasecmp(v, "dual") == 0 || strcasecmp(v, "on") == 0) {
            g_numa_mode = OZAKI_NUMA_DUAL;
        } else {
            g_numa_mode = OZAKI_NUMA_AUTO;
        }
    }

    if (g_verbose) {
        const char *numa_str = (g_numa_mode == OZAKI_NUMA_SINGLE) ? "single"
                             : (g_numa_mode == OZAKI_NUMA_DUAL)   ? "dual"
                                                                  : "auto";
        fprintf(stderr,
                "[ozaki-preload] init: disable=%d amx_hw=%d ilp64=%d s=%d zgemm_s=%d zgemm_algo=%d "
                "threads=%d numa=%s omp_guard=%s cblas_d=%s dgemm_=%s cblas_z=%s zgemm_=%s\n",
                g_disable, g_amx_hw_available,
                __atomic_load_n(&g_ilp64_detected, __ATOMIC_ACQUIRE),
                g_s, g_zgemm_s, g_zgemm_algo,
                g_threads, numa_str,
                __atomic_load_n(&g_omp_in_parallel_sym, __ATOMIC_ACQUIRE) ? "ok" : "none",
                __atomic_load_n(&host_cblas_dgemm, __ATOMIC_ACQUIRE) ? "ok" : "lazy",
                __atomic_load_n(&host_dgemm_, __ATOMIC_ACQUIRE) ? "ok" : "lazy",
                __atomic_load_n(&host_cblas_zgemm, __ATOMIC_ACQUIRE) ? "ok" : "lazy",
                __atomic_load_n(&host_zgemm_, __ATOMIC_ACQUIRE) ? "ok" : "lazy");
    }
}

static inline int in_nested_omp_parallel(void) {
    void *sym = __atomic_load_n(&g_omp_in_parallel_sym, __ATOMIC_ACQUIRE);
    if (!sym) return 0;
    omp_in_parallel_fn_t fn = NULL;
    memcpy(&fn, &sym, sizeof(fn));
    return (fn() != 0);
}

static inline int preload_can_try_amx(void) {
    return g_amx_hw_available && tls_preload_depth == 0 && !in_nested_omp_parallel();
}

static inline int is_ilp64_detected(void) {
    return (__atomic_load_n(&g_ilp64_detected, __ATOMIC_ACQUIRE) != 0);
}

static inline int i64_fits_pos_int(int64_t v) {
    return (v > 0 && v <= (int64_t)INT_MAX);
}

static inline int effective_preload_threads(void) {
    if (g_threads > 0) return g_threads;
    int nt = preload_env_pos_int("MKL_NUM_THREADS");
    if (nt > 0) return nt;
    nt = preload_env_pos_int("OMP_NUM_THREADS");
    if (nt > 0) return nt;
    if (g_has_init_topo && g_init_topo.total_cpus > 0) return g_init_topo.total_cpus;
    return 0;
}

static ozaki_blas_ctx_t *get_ctx_locked(int min_s_cap) {
    if (g_ctx) return g_ctx;
    if (g_ctx_failed) return NULL;

    ozaki_numa_topo_t topo;
    if (g_has_init_topo && g_init_topo.total_cpus > 0) {
        topo = g_init_topo;
    } else if (ozaki_numa_detect_topology(&topo) != 0) {
        g_ctx_failed = 1;
        return NULL;
    }

    int req_nt = g_threads;
    if (req_nt <= 0) req_nt = preload_env_pos_int("OZAKI_THREADS");
    if (req_nt <= 0) req_nt = preload_env_pos_int("MKL_NUM_THREADS");
    if (req_nt <= 0) req_nt = preload_env_pos_int("OMP_NUM_THREADS");
    if (req_nt <= 0) {
        void *msym = resolve_real_blas_cached(&g_real_mkl_max_threads_sym, "mkl_get_max_threads", NULL);
        if (msym) {
            mkl_get_max_threads_fn_t fn = NULL;
            memcpy(&fn, &msym, sizeof(fn));
            int mt = fn();
            if (mt > 0) req_nt = mt;
        }
    }

    int s_cap = (g_s > 0) ? g_s : 16;
    if (min_s_cap > s_cap) s_cap = min_s_cap;
    if (s_cap > OZAKI_MAX_MODULI) s_cap = OZAKI_MAX_MODULI;

    g_ctx = ozaki_ctx_from_topology(&topo, req_nt, g_numa_mode, 0, 0, 0, s_cap);
    if (!g_ctx) {
        g_ctx_failed = 1;
        if (g_verbose) {
            fprintf(stderr, "[ozaki-preload] WARN: ozaki_blas_ctx_create_explicit failed; falling back to host BLAS\n");
        }
        return NULL;
    }
    if (g_verbose) {
        fprintf(stderr,
                "[ozaki-preload] ctx ready: sockets=%d threads=%d (%d+%d) s_cap=%d\n",
                ozaki_blas_ctx_num_sockets(g_ctx),
                ozaki_blas_ctx_num_threads(g_ctx),
                ozaki_blas_ctx_threads_sock0(g_ctx),
                ozaki_blas_ctx_threads_sock1(g_ctx),
                s_cap);
    }
    return g_ctx;
}

__attribute__((destructor))
static void ozaki_preload_fini(void) {
    pthread_mutex_lock(&g_ctx_mu);
    if (g_ctx) {
        ozaki_blas_ctx_destroy(g_ctx);
        g_ctx = NULL;
    }
    pthread_mutex_unlock(&g_ctx_mu);
}

static int parse_cblas_trans_real(int t, ozaki_trans_t *out) {
    if (t == OZ_CBLAS_NO_TRANS) {
        *out = OZAKI_NO_TRANS;
        return 0;
    }
    if (t == OZ_CBLAS_TRANS || t == OZ_CBLAS_CONJ_TRANS) {
        *out = OZAKI_TRANS;
        return 0;
    }
    return -1;
}

static int parse_cblas_trans_complex(int t, int *out) {
    if (t == OZ_CBLAS_NO_TRANS || t == OZ_CBLAS_TRANS || t == OZ_CBLAS_CONJ_TRANS) {
        *out = t;
        return 0;
    }
    return -1;
}

/* ============================================================================
 * Real DGEMM Interception (LP64 + Explicit ILP64 64_ / scipy_*64_)
 * ============================================================================ */

static int try_ozaki_dgemm_rowmajor(const char *tag,
                                    ozaki_trans_t ta, ozaki_trans_t tb,
                                    int M, int N, int K,
                                    double alpha, const double *A, int lda,
                                    const double *B, int ldb,
                                    double beta, double *C, int ldc) {
    if (!preload_has_amx_permission()) return -1;
    if (!ozaki_blas_should_use_amx(M, N, K, effective_preload_threads())) {
        if (g_verbose) {
            fprintf(stderr, "[ozaki-preload] %s %dx%dx%d -> native BLAS (shape heuristic)\n", tag, M, N, K);
        }
        return -1;
    }

    pthread_mutex_lock(&g_ctx_mu);
    ozaki_blas_ctx_t *ctx = get_ctx_locked(16);
    if (!ctx) {
        pthread_mutex_unlock(&g_ctx_mu);
        return -1;
    }

    ozaki_amx_profile_t prof;
    memset(&prof, 0, sizeof(prof));
    tls_preload_depth++;
    int rc = ozaki_numa_dgemm_ex(ctx, ta, tb, M, N, K,
                                 alpha, A, lda, B, ldb, beta, C, ldc,
                                 g_s, NULL, g_verbose ? &prof : NULL);
    tls_preload_depth--;
    pthread_mutex_unlock(&g_ctx_mu);

    if (rc == 0 && g_verbose) {
        double gf = (prof.total_ms > 0.0)
            ? ((2.0 * (double)M * (double)N * (double)K) / (prof.total_ms * 1e6))
            : 0.0;
        fprintf(stderr,
                "[ozaki-preload] %s %c%c %dx%dx%d s=%d -> AMX %.2f ms (%.1f GF) "
                "[EncA=%.2f ScB=%.2f EncB=%.2f AMX=%.2f CRT=%.2f]\n",
                tag,
                ta == OZAKI_TRANS ? 'T' : 'N',
                tb == OZAKI_TRANS ? 'T' : 'N',
                M, N, K, g_s, prof.total_ms, gf,
                prof.encode_pack_a_ms, prof.scale_b_ms, prof.encode_pack_b_ms,
                prof.amx_gemm_mod_ms, prof.ifma_crt_ms);
    } else if (rc != 0 && g_verbose) {
        fprintf(stderr, "[ozaki-preload] %s %dx%dx%d -> native BLAS fallback (rc=%d)\n", tag, M, N, K, rc);
    }
    return rc;
}

static int try_cblas_dgemm_args(const char *tag_row, const char *tag_col,
                                int layout, int transa, int transb,
                                int M, int N, int K,
                                const double *alpha, const double *A, int lda,
                                const double *B, int ldb,
                                const double *beta, double *C, int ldc) {
    if (M <= 0 || N <= 0 || K <= 0 || !A || !B || !C) return -1;
    ozaki_trans_t ta = OZAKI_NO_TRANS, tb = OZAKI_NO_TRANS;
    if (parse_cblas_trans_real(transa, &ta) != 0 || parse_cblas_trans_real(transb, &tb) != 0) {
        return -1;
    }
    if (layout == OZ_CBLAS_ROW_MAJOR) {
        int min_lda = (ta == OZAKI_NO_TRANS) ? K : M;
        int min_ldb = (tb == OZAKI_NO_TRANS) ? N : K;
        if (lda >= min_lda && ldb >= min_ldb && ldc >= N) {
            return try_ozaki_dgemm_rowmajor(tag_row, ta, tb, M, N, K,
                                            *alpha, A, lda, B, ldb, *beta, C, ldc);
        }
    } else if (layout == OZ_CBLAS_COL_MAJOR) {
        int min_lda = (ta == OZAKI_NO_TRANS) ? M : K;
        int min_ldb = (tb == OZAKI_NO_TRANS) ? K : N;
        if (lda >= min_lda && ldb >= min_ldb && ldc >= M) {
            return try_ozaki_dgemm_rowmajor(tag_col, tb, ta, N, M, K,
                                            *alpha, B, ldb, A, lda, *beta, C, ldc);
        }
    }
    return -1;
}

/* Complex ZGEMM interception. */
static int try_ozaki_zgemm(const char *tag,
                           int order, int trans_a, int trans_b,
                           int M, int N, int K,
                           ozaki_complex64_t alpha,
                           const ozaki_complex64_t *A, int lda,
                           const ozaki_complex64_t *B, int ldb,
                           ozaki_complex64_t beta,
                           ozaki_complex64_t *C, int ldc) {
    if (g_zgemm_s_unsupported) {
        if (g_verbose) {
            int max_s = (g_zgemm_algo == OZAKI_ZGEMM_ALGO_2M)
                      ? OZAKI_Z2M_MAX_MODULI
                      : OZAKI_Z4M_MAX_MODULI;
            fprintf(stderr,
                    g_zgemm_s_unsupported > 0
                        ? "[ozaki-preload] %s %dx%dx%d -> native BLAS fallback (unsupported OZAKI_ZGEMM_S, maximum %d)\n"
                        : "[ozaki-preload] %s %dx%dx%d -> native BLAS fallback (unsupported OZAKI_ZGEMM_S, valid 0 or 2..%d)\n",
                    tag, M, N, K, max_s);
        }
        return -1;
    }
    if (!preload_has_amx_permission()) return -1;
    if (!ozaki_blas_should_use_amx_zgemm(M, N, K, effective_preload_threads())) {
        if (g_verbose) {
            fprintf(stderr, "[ozaki-preload] %s %dx%dx%d -> native BLAS (shape heuristic)\n", tag, M, N, K);
        }
        return -1;
    }

    int need_s = (g_zgemm_s > 0) ? g_zgemm_s : 18;
    pthread_mutex_lock(&g_ctx_mu);
    ozaki_blas_ctx_t *ctx = get_ctx_locked(need_s);
    if (!ctx) {
        pthread_mutex_unlock(&g_ctx_mu);
        return -1;
    }

    ozaki_zgemm_options_t zopts;
    ozaki_zgemm_options_init(&zopts);
    zopts.s = g_zgemm_s;
    zopts.algo = g_zgemm_algo;
    zopts.imbalance_delta_bits = g_zgemm_delta;

    ozaki_zgemm_info_t zinfo;
    memset(&zinfo, 0, sizeof(zinfo));

    tls_preload_depth++;
    int rc = ozaki_blas_zgemm(ctx, order, trans_a, trans_b, M, N, K,
                              alpha, A, lda, B, ldb, beta, C, ldc,
                              &zopts, g_verbose ? &zinfo : NULL);
    tls_preload_depth--;
    pthread_mutex_unlock(&g_ctx_mu);

    if (rc == 0 && g_verbose) {
        double gf = (zinfo.total_ms > 0.0)
            ? ((8.0 * (double)M * (double)N * (double)K) / (zinfo.total_ms * 1e6))
            : 0.0;
        fprintf(stderr,
                "[ozaki-preload] %s %dx%dx%d algo=%s s=%d fb_imb=%d -> AMX %.2f ms (%.1f GF) "
                "[EncA=%.2f ScB=%.2f EncB=%.2f AMX=%.2f CRT=%.2f]\n",
                tag, M, N, K,
                (zinfo.actual_algo == OZAKI_ZGEMM_ALGO_4M) ? "4M" : "2M",
                zinfo.actual_s, zinfo.fell_back_imbalance,
                zinfo.total_ms, gf,
                zinfo.enc_a_ms, zinfo.scale_b_ms, zinfo.enc_b_ms, zinfo.amx_ms, zinfo.crt_ms);
    } else if (rc != 0 && g_verbose) {
        fprintf(stderr, "[ozaki-preload] %s %dx%dx%d -> native BLAS fallback (rc=%d)\n", tag, M, N, K, rc);
    }
    return rc;
}

static int try_cblas_zgemm_args(const char *tag_row, const char *tag_col,
                                int layout, int transa, int transb,
                                int M, int N, int K,
                                const void *alpha, const void *A, int lda,
                                const void *B, int ldb,
                                const void *beta, void *C, int ldc) {
    if (M <= 0 || N <= 0 || K <= 0 || !alpha || !beta || !A || !B || !C) return -1;
    int ta = 0, tb = 0;
    if ((layout != OZ_CBLAS_ROW_MAJOR && layout != OZ_CBLAS_COL_MAJOR) ||
        parse_cblas_trans_complex(transa, &ta) != 0 ||
        parse_cblas_trans_complex(transb, &tb) != 0) {
        return -1;
    }
    ozaki_complex64_t a_val, b_val;
    memcpy(&a_val, alpha, sizeof(a_val));
    memcpy(&b_val, beta, sizeof(b_val));
    const char *tag = (layout == OZ_CBLAS_ROW_MAJOR) ? tag_row : tag_col;
    return try_ozaki_zgemm(tag, layout, ta, tb, M, N, K,
                           a_val, (const ozaki_complex64_t *)A, lda,
                           (const ozaki_complex64_t *)B, ldb,
                           b_val, (ozaki_complex64_t *)C, ldc);
}

/* CBLAS and Fortran share the column-major validation and transpose rules.
 * A generic symbol with an ILP64 provider must always pass through unchanged.
 * With an explicit 64-bit API only positive, losslessly narrowable sizes can
 * take the accelerated path. SciPy symbols never fall through to other names. */
typedef enum { GENERIC_ABI, EXPLICIT_64, SCIPY_64 } blas_abi_t;
typedef enum { REAL_GEMM, COMPLEX_GEMM } gemm_kind_t;

static int prepare_call(blas_abi_t abi) {
    pthread_once(&g_init_once, init_preload_once);
    refresh_dynamic_runtime_state(abi == GENERIC_ABI);
    return abi != GENERIC_ABI || is_ilp64_detected();
}

static int fits_gemm(int64_t m, int64_t n, int64_t k, int64_t lda, int64_t ldb, int64_t ldc) {
    return i64_fits_pos_int(m) && i64_fits_pos_int(n) && i64_fits_pos_int(k) &&
           i64_fits_pos_int(lda) && i64_fits_pos_int(ldb) && i64_fits_pos_int(ldc);
}

static void *require_symbol(host_blas_t host, const host_blas_t *aliases, int count) {
    void *sym = resolve_host(host);
    for (int i = 0; !sym && i < count; ++i) {
        if (aliases[i].slot != host.slot) sym = resolve_host(aliases[i]);
    }
    if (!sym) {
        fprintf(stderr, "[ozaki-preload] FATAL: could not resolve real %s\n", host.name);
        abort();
    }
    return sym;
}

static void dispatch_cblas_d(host_blas_t host, blas_abi_t abi, DGEMM_ARGS(int64_t)) {
    int wide = prepare_call(abi);
    if ((!wide || abi != GENERIC_ABI) && preload_can_try_amx() &&
        (!wide || fits_gemm(m, n, k, lda, ldb, ldc)) &&
        try_cblas_dgemm_args(wide ? host.name : "cblas_dgemm_row",
                             wide ? host.name : "cblas_dgemm_col",
                             layout, ta, tb, (int)m, (int)n, (int)k,
                             &alpha, a, (int)lda, b, (int)ldb, &beta, c, (int)ldc) == 0) return;

    void *sym = require_symbol(host, NULL, 0);
    tls_preload_depth++;
    if (wide) {
        dgemm_ilp64 *fn;
        memcpy(&fn, &sym, sizeof(fn));
        fn(layout, GEMM_VALUES);
    } else {
        dgemm_lp64 *fn;
        memcpy(&fn, &sym, sizeof(fn));
        fn(layout, ta, tb, (int)m, (int)n, (int)k, alpha, a, (int)lda, b, (int)ldb, beta, c, (int)ldc);
    }
    tls_preload_depth--;
}

static void dispatch_cblas_z(host_blas_t host, blas_abi_t abi, ZGEMM_ARGS(int64_t)) {
    int wide = prepare_call(abi);
    if ((!wide || abi != GENERIC_ABI) && !g_disable_zgemm && preload_can_try_amx() &&
        (!wide || fits_gemm(m, n, k, lda, ldb, ldc)) &&
        try_cblas_zgemm_args(wide ? host.name : "cblas_zgemm_row",
                             wide ? host.name : "cblas_zgemm_col",
                             layout, ta, tb, (int)m, (int)n, (int)k,
                             alpha, a, (int)lda, b, (int)ldb, beta, c, (int)ldc) == 0) return;

    void *sym = require_symbol(host, NULL, 0);
    tls_preload_depth++;
    if (wide) {
        zgemm_ilp64 *fn;
        memcpy(&fn, &sym, sizeof(fn));
        fn(layout, GEMM_VALUES);
    } else {
        zgemm_lp64 *fn;
        memcpy(&fn, &sym, sizeof(fn));
        fn(layout, ta, tb, (int)m, (int)n, (int)k, alpha, a, (int)lda, b, (int)ldb, beta, c, (int)ldc);
    }
    tls_preload_depth--;
}

#define OZ_PUBLIC __attribute__((visibility("default")))

OZ_PUBLIC void cblas_dgemm(DGEMM_ARGS(int64_t)) {
    dispatch_cblas_d(HOST_BLAS(cblas_dgemm), GENERIC_ABI, layout, GEMM_VALUES);
}
OZ_PUBLIC void cblas_dgemm64_(DGEMM_ARGS(int64_t)) {
    dispatch_cblas_d(HOST_BLAS(cblas_dgemm64_), EXPLICIT_64, layout, GEMM_VALUES);
}
OZ_PUBLIC void scipy_cblas_dgemm64_(DGEMM_ARGS(int64_t)) {
    dispatch_cblas_d(HOST_BLAS(scipy_cblas_dgemm64_), SCIPY_64, layout, GEMM_VALUES);
}
OZ_PUBLIC void cblas_zgemm(ZGEMM_ARGS(int64_t)) {
    dispatch_cblas_z(HOST_BLAS(cblas_zgemm), GENERIC_ABI, layout, GEMM_VALUES);
}
OZ_PUBLIC void cblas_zgemm64_(ZGEMM_ARGS(int64_t)) {
    dispatch_cblas_z(HOST_BLAS(cblas_zgemm64_), EXPLICIT_64, layout, GEMM_VALUES);
}
OZ_PUBLIC void scipy_cblas_zgemm64_(ZGEMM_ARGS(int64_t)) {
    dispatch_cblas_z(HOST_BLAS(scipy_cblas_zgemm64_), SCIPY_64, layout, GEMM_VALUES);
}

static int64_t fortran_size(const void *p, int wide) {
    return wide ? *(const int64_t *)p : *(const int *)p;
}

static int fortran_trans(char ch) {
    switch (toupper((unsigned char)ch)) {
        case 'N': return OZ_CBLAS_NO_TRANS;
        case 'T': return OZ_CBLAS_TRANS;
        case 'C': return OZ_CBLAS_CONJ_TRANS;
        default: return -1;
    }
}

static int try_fortran(const char *name, gemm_kind_t kind, int wide, F77_ARGS(void, void)) {
    if ((kind == COMPLEX_GEMM && g_disable_zgemm) || !preload_can_try_amx() ||
        !ta || !tb || !m || !n || !k || !alpha || !a || !lda || !b || !ldb ||
        !beta || !c || !ldc) return -1;

    int64_t M = fortran_size(m, wide), N = fortran_size(n, wide), K = fortran_size(k, wide);
    int64_t LDA = fortran_size(lda, wide), LDB = fortran_size(ldb, wide), LDC = fortran_size(ldc, wide);
    if (M <= 0 || N <= 0 || K <= 0 || (wide && !fits_gemm(M, N, K, LDA, LDB, LDC))) return -1;
    int transa = fortran_trans(*ta), transb = fortran_trans(*tb);
    if (transa < 0 || transb < 0) return -1;
    if (kind == COMPLEX_GEMM) {
        return try_cblas_zgemm_args(name, name, OZ_CBLAS_COL_MAJOR, transa, transb,
                                    (int)M, (int)N, (int)K, alpha, a, (int)LDA, b, (int)LDB,
                                    beta, c, (int)LDC);
    }
    return try_cblas_dgemm_args(name, name, OZ_CBLAS_COL_MAJOR, transa, transb,
                                (int)M, (int)N, (int)K, alpha, a, (int)LDA,
                                b, (int)LDB, beta, c, (int)LDC);
}

/* Return NULL for a completed AMX call. Otherwise try the exact spelling
 * before any compatible Fortran aliases, in the historical lookup order. */
static void *dispatch_fortran(host_blas_t host, gemm_kind_t kind, blas_abi_t abi, F77_ARGS(void, void)) {
    int wide = prepare_call(abi);
    if ((!wide || abi != GENERIC_ABI) && try_fortran(host.name, kind, wide, GEMM_VALUES) == 0)
        return NULL;
    if (abi == SCIPY_64) return require_symbol(host, NULL, 0);
    if (abi == EXPLICIT_64) {
        const host_blas_t real[] = {HOST_BLAS(dgemm64_), HOST_BLAS(DGEMM64_)};
        const host_blas_t z[] = {HOST_BLAS(zgemm64_), HOST_BLAS(ZGEMM64_)};
        return require_symbol(host, kind == REAL_GEMM ? real : z, 2);
    }
    const host_blas_t real[] = {HOST_BLAS(dgemm_), HOST_BLAS(DGEMM), HOST_BLAS(dgemm)};
    const host_blas_t z[] = {HOST_BLAS(zgemm_), HOST_BLAS(ZGEMM), HOST_BLAS(zgemm)};
    return require_symbol(host, kind == REAL_GEMM ? real : z, 3);
}

/* Only the ABI thunks are generated. Always call the host with the exact
 * exported prototype and the original pointers, even for wide dimensions. */
#define FORTRAN_ENTRY(name, I, T, kind, abi)                                    \
    OZ_PUBLIC void name(F77_ARGS(I, T)) {                                       \
        void *sym = dispatch_fortran(HOST_BLAS(name), kind, abi, GEMM_VALUES);   \
        if (!sym) return;                                                       \
        __typeof__(&name) fn;                                                   \
        memcpy(&fn, &sym, sizeof(fn));                                          \
        tls_preload_depth++;                                                    \
        fn(GEMM_VALUES);                                                        \
        tls_preload_depth--;                                                    \
    }

FORTRAN_ENTRY(dgemm_,         void,    double, REAL_GEMM,    GENERIC_ABI)
FORTRAN_ENTRY(DGEMM,          void,    double, REAL_GEMM,    GENERIC_ABI)
FORTRAN_ENTRY(dgemm,          void,    double, REAL_GEMM,    GENERIC_ABI)
FORTRAN_ENTRY(zgemm_,         void,    void,   COMPLEX_GEMM, GENERIC_ABI)
FORTRAN_ENTRY(ZGEMM,          void,    void,   COMPLEX_GEMM, GENERIC_ABI)
FORTRAN_ENTRY(zgemm,          void,    void,   COMPLEX_GEMM, GENERIC_ABI)
FORTRAN_ENTRY(dgemm64_,       int64_t, double, REAL_GEMM,    EXPLICIT_64)
FORTRAN_ENTRY(DGEMM64_,       int64_t, double, REAL_GEMM,    EXPLICIT_64)
FORTRAN_ENTRY(zgemm64_,       int64_t, void,   COMPLEX_GEMM, EXPLICIT_64)
FORTRAN_ENTRY(ZGEMM64_,       int64_t, void,   COMPLEX_GEMM, EXPLICIT_64)
FORTRAN_ENTRY(scipy_dgemm64_, int64_t, double, REAL_GEMM,    SCIPY_64)
FORTRAN_ENTRY(scipy_zgemm64_, int64_t, void,   COMPLEX_GEMM, SCIPY_64)


#if defined(__x86_64__) && defined(__AVX__) && defined(__clang__)
#pragma clang attribute pop
#endif
