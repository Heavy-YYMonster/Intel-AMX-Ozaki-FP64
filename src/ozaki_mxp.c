#define _GNU_SOURCE

#include "ozaki_mxp.h"
#include "ozaki_blas_internal.h"
#include "ozaki_mxp_internal.h"
#include "ozaki_avx512_fp64.h"

#include <fenv.h>
#include <float.h>
#include <immintrin.h>
#include <math.h>
#ifndef OZAKI_MXP_ENABLE_MKL
#define OZAKI_MXP_ENABLE_MKL 0
#endif
#if OZAKI_MXP_ENABLE_MKL
#include "ozaki_bf16_amx.h"
#include <cpuid.h>
#include <dlfcn.h>
#include <mkl.h>
_Static_assert(_Generic((MKL_INT)0, int: 1, default: 0), "MxP requires the MKL LP64 pivot ABI");
_Static_assert(sizeof(MKL_BF16) == sizeof(uint16_t), "MxP requires 16-bit BF16 storage");
#endif
#if OZAKI_MXP_ENABLE_MKL && defined(_OPENMP)
#define OZAKI_MXP_USE_OPENMP 1
#include <omp.h>
#else
#define OZAKI_MXP_USE_OPENMP 0
#endif
#include <pthread.h>
#include <sched.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include "ozaki_util.h"
#include <unistd.h>

/* ============================================================================
 * 1. Low-Level Timing, Reusable NUMA-Interleaved THP Cache & OpenMP Hygiene
 * ============================================================================ */

#ifndef MXP_MPOL_INTERLEAVE
#define MXP_MPOL_INTERLEAVE 3
#define MXP_MPOL_MF_MOVE    (1U << 1)
#endif
#ifndef SYS_mbind
#define SYS_mbind 237
#endif

typedef struct {
    void  *raw;
    size_t raw_bytes;
    void  *ptr;
    size_t usable_bytes;
    int    is_mmap;
} mxp_buf_t;

/* Capture initial process CPU/NUMA topology BEFORE main() and BEFORE Intel libiomp5
 * (KMP_AFFINITY=granularity=fine,compact,1,0) shrinks main thread affinity to CPU 0. */
static ozaki_numa_topo_ex_t g_mxp_init_topo;
static int g_mxp_has_init_topo = 0;

__attribute__((constructor))
static void mxp_init_topo_ctor(void) {
    if (ozaki_numa_detect_topology_ex_internal(&g_mxp_init_topo) == 0 &&
        g_mxp_init_topo.total_cpus > 0) {
        g_mxp_has_init_topo = 1;
    }
}

static void mxp_get_init_topo(ozaki_numa_topo_ex_t *out) {
    if (g_mxp_has_init_topo && g_mxp_init_topo.total_cpus > 0) {
        *out = g_mxp_init_topo;
        return;
    }
    if (ozaki_numa_detect_topology_ex_internal(out) != 0 || out->total_cpus <= 0) {
        memset(out, 0, sizeof(*out));
        out->total_cpus = 1;
        out->num_sockets = 1;
        out->num_numa_nodes = 1;
        out->n_sock0 = 1;
        out->cpus_sock0[0] = 0;
    }
}

static int mxp_build_worker_cpus(int nt, int *cpus_out) {
    ozaki_numa_topo_ex_t topo;
    mxp_get_init_topo(&topo);
    int n = 0;
    for (int i = 0; i < topo.n_sock0 && n < nt && n < OZAKI_MAX_TOTAL_CPUS; ++i) {
        cpus_out[n++] = topo.cpus_sock0[i];
    }
    for (int i = 0; i < topo.n_sock1 && n < nt && n < OZAKI_MAX_TOTAL_CPUS; ++i) {
        cpus_out[n++] = topo.cpus_sock1[i];
    }
    if (n <= 0) {
        cpus_out[0] = 0;
        n = 1;
    }
    return n;
}

static int mxp_spawn_pinned(pthread_t *th, int cpu_id, void *(*fn)(void *), void *arg) {
    pthread_attr_t attr;
    pthread_attr_init(&attr);
#if defined(__linux__) && !defined(__APPLE__)
    if (cpu_id >= 0 && cpu_id < CPU_SETSIZE) {
        cpu_set_t cs;
        CPU_ZERO(&cs);
        CPU_SET(cpu_id, &cs);
        (void)pthread_attr_setaffinity_np(&attr, sizeof(cs), &cs);
    }
#else
    (void)cpu_id;
#endif
    int rc = pthread_create(th, &attr, fn, arg);
    pthread_attr_destroy(&attr);
    return rc;
}

static inline void mxp_pin_worker_self(int tid, int cpu_id) {
#ifdef __linux__
    if (tid > 0 && cpu_id >= 0 && cpu_id < CPU_SETSIZE) {
        cpu_set_t cs;
        CPU_ZERO(&cs);
        CPU_SET(cpu_id, &cs);
        (void)sched_setaffinity(0, sizeof(cs), &cs);
    }
#else
    (void)tid;
    (void)cpu_id;
#endif
}

typedef void (*mxp_indexed_fn_t)(int tid, int nt, void *user_ctx);

typedef struct {
    int tid_base;
    int nt_total;
    mxp_indexed_fn_t fn;
    void *user_ctx;
    ozaki_amx_plan_t *plan;
    int run_nt;
} mxp_plan_wrap_t;

static void mxp_plan_trampoline(ozaki_amx_plan_t *plan, int tid, void *raw) {
    (void)plan;
    mxp_plan_wrap_t *w = (mxp_plan_wrap_t *)raw;
    w->fn(w->tid_base + tid, w->nt_total, w->user_ctx);
}

static void *mxp_plan_run_pthread(void *raw) {
    mxp_plan_wrap_t *w = (mxp_plan_wrap_t *)raw;
    int cap = ozaki_amx_plan_nthreads(w->plan);
    if (w->run_nt > 0 && w->run_nt < cap) {
        ozaki_amx_plan_run_subset(w->plan, 0, w->run_nt, mxp_plan_trampoline, (void *)w);
    } else {
        ozaki_amx_plan_run(w->plan, mxp_plan_trampoline, (void *)w);
    }
    return NULL;
}

static int mxp_plan_calc_workers(ozaki_amx_plan_t *plan0, ozaki_amx_plan_t *plan1,
                                 int max_nt, int *out_r0, int *out_r1) {
    int nt0 = plan0 ? ozaki_amx_plan_nthreads(plan0) : 0;
    int nt1 = plan1 ? ozaki_amx_plan_nthreads(plan1) : 0;
    if (nt0 <= 0) {
        if (out_r0) *out_r0 = 0;
        if (out_r1) *out_r1 = 0;
        return 0;
    }
    int limit = max_nt;
    if (limit <= 0 || limit > OZAKI_MAX_TOTAL_CPUS) limit = OZAKI_MAX_TOTAL_CPUS;
    int r0 = (limit < nt0) ? limit : nt0;
    int rem = limit - r0;
    int r1 = (nt1 > 0 && rem > 0) ? ((rem < nt1) ? rem : nt1) : 0;
    if (out_r0) *out_r0 = r0;
    if (out_r1) *out_r1 = r1;
    return r0 + r1;
}

static int mxp_run_on_plans(ozaki_amx_plan_t *plan0, ozaki_amx_plan_t *plan1,
                            int max_nt, mxp_indexed_fn_t fn, void *user_ctx) {
    int r0 = 0, r1 = 0;
    int tot = mxp_plan_calc_workers(plan0, plan1, max_nt, &r0, &r1);
    if (tot <= 0) return -1;
    mxp_plan_wrap_t w0 = {0, tot, fn, user_ctx, plan0, r0};
    if (r1 > 0) {
        mxp_plan_wrap_t w1 = {r0, tot, fn, user_ctx, plan1, r1};
        pthread_t th1;
        if (pthread_create(&th1, NULL, mxp_plan_run_pthread, &w1) == 0) {
            (void)mxp_plan_run_pthread(&w0);
            (void)pthread_join(th1, NULL);
            return tot;
        }
    }
    w0.nt_total = r0;
    (void)mxp_plan_run_pthread(&w0);
    return r0;
}

typedef struct {
    int tid, nt, cpu_id;
    mxp_indexed_fn_t fn;
    void *ctx;
} mxp_pth_job_t;

static void *mxp_pth_trampoline(void *raw) {
    mxp_pth_job_t *j = (mxp_pth_job_t *)raw;
    if (j->cpu_id >= 0) mxp_pin_worker_self(j->tid, j->cpu_id);
    j->fn(j->tid, j->nt, j->ctx);
    return NULL;
}

static int mxp_run_pthreads(int max_nt, mxp_indexed_fn_t fn, void *ctx) {
    int cpus[OZAKI_MAX_TOTAL_CPUS];
    int nt = (max_nt > 1) ? mxp_build_worker_cpus(max_nt, cpus) : 1;
    if (nt > max_nt) nt = max_nt;
    if (nt <= 1) {
        fn(0, 1, ctx);
        return 1;
    }
    pthread_t th[OZAKI_MAX_TOTAL_CPUS];
    uint8_t spawned[OZAKI_MAX_TOTAL_CPUS];
    mxp_pth_job_t jobs[OZAKI_MAX_TOTAL_CPUS];
    memset(spawned, 0, (size_t)nt);
    for (int t = 0; t < nt; ++t) {
        jobs[t] = (mxp_pth_job_t){t, nt, cpus[t], fn, ctx};
        if (t > 0 && mxp_spawn_pinned(&th[t], cpus[t], mxp_pth_trampoline, &jobs[t]) == 0) {
            spawned[t] = 1;
        }
    }
    fn(0, nt, ctx);
    for (int t = 1; t < nt; ++t) {
        if (!spawned[t]) fn(t, nt, ctx);
    }
    for (int t = 1; t < nt; ++t) {
        if (spawned[t]) (void)pthread_join(th[t], NULL);
    }
    return nt;
}

enum { MXP_BUF_HUGE_ALIGN = 2u << 20 };
/* Reserve room for both size rounding and aligning a NUMA mmap. */
static const size_t mxp_workspace_byte_limit = (size_t)PTRDIFF_MAX - 2u * MXP_BUF_HUGE_ALIGN;

static int mxp_matrix_fits(int rows, int cols, int ld) {
    const size_t limit = (size_t)PTRDIFF_MAX / sizeof(double);
    return (size_t)rows <= limit &&
           (size_t)(cols - 1) <= (limit - (size_t)rows) / (size_t)ld;
}

static int mxp_buf_alloc_raw(mxp_buf_t *b, size_t bytes, int interleave_numa) {
    memset(b, 0, sizeof(*b));
    if (bytes == 0) bytes = 64;
    if (bytes > mxp_workspace_byte_limit) return -1;

    if (interleave_numa && bytes >= (4u << 20)) {
        const size_t align = MXP_BUF_HUGE_ALIGN;
        size_t r = ((bytes + align - 1u) / align) * align;
        size_t map_bytes = r + align;
        void *raw = mmap(NULL, map_bytes, PROT_READ | PROT_WRITE,
                         MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (raw != MAP_FAILED) {
            uintptr_t base = (uintptr_t)raw;
            uintptr_t aligned = (base + (align - 1u)) & ~(uintptr_t)(align - 1u);
            void *p = (void *)aligned;
#ifdef MADV_HUGEPAGE
            (void)madvise(p, r, MADV_HUGEPAGE);
#endif
#ifdef __linux__
            unsigned long nodemask = ozaki_online_numa_mask();
            if (nodemask)
                (void)syscall(SYS_mbind, p, r, MXP_MPOL_INTERLEAVE,
                              &nodemask, 65UL, MXP_MPOL_MF_MOVE);
#endif
            b->raw = raw;
            b->raw_bytes = map_bytes;
            b->ptr = p;
            b->usable_bytes = r;
            b->is_mmap = 1;
            return 0;
        }
    }

    size_t r = ((bytes + 63u) / 64u) * 64u;
    void *p = aligned_alloc(64u, r);
    if (!p) return -1;
    b->raw = p;
    b->raw_bytes = r;
    b->ptr = p;
    b->usable_bytes = r;
    b->is_mmap = 0;
    return 0;
}

static void mxp_buf_free_raw(mxp_buf_t *b) {
    if (!b || !b->raw) return;
    if (b->is_mmap) {
        munmap(b->raw, b->raw_bytes);
    } else {
        free(b->raw);
    }
    memset(b, 0, sizeof(*b));
}

/* Thread-safe borrow/return hugepage cache (eliminates ~200 ms mmap/page-fault per solve):
 *   slot 0: main matrix scratch (Af / Aw, up to 2+ GiB)
 *   slot 1: BF16 packed panel scratch (L_bf16 + U_bf16 / L_ba_bf16) */
static pthread_mutex_t g_mxp_cache_mu = PTHREAD_MUTEX_INITIALIZER;
static mxp_buf_t g_mxp_cache[2];

/* Cached default Ozaki BLAS context (used when user_ctx == NULL and N >= 1536),
 * protected by borrow/return + pthread_atfork child reset (never touches dead parent threads). */
static pthread_mutex_t   g_mxp_ctx_mu         = PTHREAD_MUTEX_INITIALIZER;
static pthread_once_t    g_mxp_fork_once      = PTHREAD_ONCE_INIT;
static ozaki_blas_ctx_t *g_mxp_default_ctx    = NULL;
static int               g_mxp_default_ctx_nt = 0;
static ozaki_amx_plan_t *g_mxp_la_panel_plan  = NULL;
static int               g_mxp_la_panel_nt    = 0;
static unsigned          g_mxp_la_panel_fp    = 0;
static int               g_mxp_la_panel_cpus[OZAKI_MAX_CPUS_PER_SOCK];

static inline unsigned mxp_fp_controls(void) {
    return _mm_getcsr() & (_MM_ROUND_MASK | _MM_FLUSH_ZERO_MASK | _MM_DENORMALS_ZERO_MASK);
}

/* AVX-512 panel GETF2 and DLASWP take 32-bit pivots. */
_Static_assert(sizeof(int) == sizeof(int32_t), "MxP pivots require 32-bit int");

/* Per-thread Tier 3 MKL intermediate call instrumentation */
static _Thread_local uint64_t g_mxp_tier3_mkl_calls = 0;
static _Thread_local ozaki_mxp_stage_trace_t g_mxp_trace[3];
static _Thread_local uint64_t g_mxp_col_grp_hits = 0;
static _Thread_local uint64_t g_mxp_col_grp_alloc_fallbacks = 0;
#if OZAKI_MXP_ENABLE_MKL
static _Thread_local int      g_mxp_in_tier3        = 0;
#endif

uint64_t ozaki_mxp_last_tier3_mkl_calls(void) {
    return g_mxp_tier3_mkl_calls;
}

int ozaki_mxp_last_stage_trace(int stage, ozaki_mxp_stage_trace_t *out) {
    if (stage < 1 || stage > 3 || !out) return -1;
    *out = g_mxp_trace[stage - 1];
    return 0;
}

void ozaki_mxp_last_col_residual_stats(uint64_t *hits, uint64_t *alloc_fallbacks) {
    if (hits) *hits = g_mxp_col_grp_hits;
    if (alloc_fallbacks) *alloc_fallbacks = g_mxp_col_grp_alloc_fallbacks;
}

void ozaki_mxp_reset_tier3_mkl_calls(void) {
    g_mxp_tier3_mkl_calls = 0;
}

#if OZAKI_MXP_ENABLE_MKL
static inline void mxp_record_tier3_mkl(void) {
    if (g_mxp_in_tier3) {
        g_mxp_tier3_mkl_calls++;
    }
}

#endif

static void mxp_prefork(void) {
    pthread_mutex_lock(&g_mxp_cache_mu);
    pthread_mutex_lock(&g_mxp_ctx_mu);
}

static void mxp_postfork_parent(void) {
    pthread_mutex_unlock(&g_mxp_ctx_mu);
    pthread_mutex_unlock(&g_mxp_cache_mu);
}

static void mxp_after_fork_child(void) {
    g_mxp_cache_mu = (pthread_mutex_t)PTHREAD_MUTEX_INITIALIZER;
    g_mxp_ctx_mu = (pthread_mutex_t)PTHREAD_MUTEX_INITIALIZER;
    /* Both caches were locked across fork. Keep idle matrix allocations
     * reachable by trim. Worker handles must be retired before reuse. */
    g_mxp_default_ctx_nt = 0;
    g_mxp_la_panel_nt = 0;
}

static void mxp_register_atfork_once(void) {
    (void)pthread_atfork(mxp_prefork, mxp_postfork_parent, mxp_after_fork_child);
}

__attribute__((constructor)) static void mxp_cache_init(void) {
    pthread_once(&g_mxp_fork_once, mxp_register_atfork_once);
}

static ozaki_blas_ctx_t *mxp_create_ctx_from_init_topo(int req_nt) {
    ozaki_numa_topo_ex_t topo;
    mxp_get_init_topo(&topo);
    return ozaki_ctx_from_topology_ex(&topo, req_nt, OZAKI_NUMA_AUTO, 0, 0, 0, 16);
}

static ozaki_blas_ctx_t *mxp_default_ctx_acquire(int req_nt) {
    pthread_once(&g_mxp_fork_once, mxp_register_atfork_once);
    ozaki_blas_ctx_t *old = NULL;
    pthread_mutex_lock(&g_mxp_ctx_mu);
    if (g_mxp_default_ctx && g_mxp_default_ctx_nt == req_nt &&
        ozaki_blas_ctx_controls_match_internal(g_mxp_default_ctx)) {
        ozaki_blas_ctx_t *ctx = g_mxp_default_ctx;
        g_mxp_default_ctx = NULL;
        g_mxp_default_ctx_nt = 0;
        pthread_mutex_unlock(&g_mxp_ctx_mu);
        return ctx;
    }
    if (g_mxp_default_ctx) {
        old = g_mxp_default_ctx;
        g_mxp_default_ctx = NULL;
        g_mxp_default_ctx_nt = 0;
    }
    pthread_mutex_unlock(&g_mxp_ctx_mu);
    if (old) ozaki_blas_ctx_destroy(old);
    return mxp_create_ctx_from_init_topo(req_nt);
}

static void mxp_default_ctx_release(ozaki_blas_ctx_t *ctx, int req_nt) {
    if (!ctx) return;
    pthread_mutex_lock(&g_mxp_ctx_mu);
    if (!g_mxp_default_ctx) {
        g_mxp_default_ctx = ctx;
        g_mxp_default_ctx_nt = req_nt;
        pthread_mutex_unlock(&g_mxp_ctx_mu);
        return;
    }
    pthread_mutex_unlock(&g_mxp_ctx_mu);
    ozaki_blas_ctx_destroy(ctx);
}

static void mxp_capture_cpu(ozaki_amx_plan_t *plan, int tid, void *raw) {
    (void)plan;
    int *cpus = raw;
    cpus[tid] = -1;
#ifdef __linux__
    cpu_set_t affinity;
    int cpu = sched_getcpu();
    if (cpu >= 0 && cpu < CPU_SETSIZE &&
        sched_getaffinity(0, sizeof(affinity), &affinity) == 0 &&
        CPU_COUNT(&affinity) == 1 && CPU_ISSET(cpu, &affinity)) {
        cpus[tid] = cpu;
    }
#endif
}

static int mxp_plan_cpus(ozaki_amx_plan_t *plan, int start, int count, int *cpus) {
    if (count == 0) return 0;
    if (!plan || count < 0 || count > OZAKI_MAX_CPUS_PER_SOCK || start < 0 ||
        start > ozaki_amx_plan_nthreads(plan) - count) return -1;
    for (int i = 0; i < count; ++i) cpus[i] = -1;
    ozaki_amx_plan_run_subset(plan, start, count, mxp_capture_cpu, cpus);
    for (int i = 0; i < count; ++i) {
        if (cpus[i] < 0) return -1;
    }
    return 0;
}

static ozaki_amx_plan_t *mxp_la_panel_plan_acquire(int req_nt, const int *cpus) {
    pthread_once(&g_mxp_fork_once, mxp_register_atfork_once);
    if (req_nt < 1 || req_nt > OZAKI_MAX_CPUS_PER_SOCK) return NULL;

    const unsigned cur_fp = mxp_fp_controls();
    ozaki_amx_plan_t *old = NULL;
    pthread_mutex_lock(&g_mxp_ctx_mu);
    if (g_mxp_la_panel_plan && g_mxp_la_panel_nt == req_nt &&
        g_mxp_la_panel_fp == cur_fp &&
        memcmp(g_mxp_la_panel_cpus, cpus, (size_t)req_nt * sizeof(*cpus)) == 0) {
        ozaki_amx_plan_t *p = g_mxp_la_panel_plan;
        g_mxp_la_panel_plan = NULL;
        g_mxp_la_panel_nt = 0;
        pthread_mutex_unlock(&g_mxp_ctx_mu);
        return p;
    }
    if (g_mxp_la_panel_plan) {
        old = g_mxp_la_panel_plan;
        g_mxp_la_panel_plan = NULL;
        g_mxp_la_panel_nt = 0;
    }
    pthread_mutex_unlock(&g_mxp_ctx_mu);
    if (old) ozaki_amx_plan_destroy(old);

    return ozaki_amx_plan_create_pinned(req_nt, cpus, 1, 64, 64, 64, 2);
}

static void mxp_la_panel_plan_release(ozaki_amx_plan_t *plan, int req_nt, const int *cpus) {
    if (!plan) return;
    ozaki_amx_plan_set_active_window(plan, 0, 0);
    pthread_mutex_lock(&g_mxp_ctx_mu);
    if (!g_mxp_la_panel_plan) {
        g_mxp_la_panel_plan = plan;
        g_mxp_la_panel_nt = req_nt;
        g_mxp_la_panel_fp = mxp_fp_controls();
        memcpy(g_mxp_la_panel_cpus, cpus, (size_t)req_nt * sizeof(*cpus));
        pthread_mutex_unlock(&g_mxp_ctx_mu);
        return;
    }
    pthread_mutex_unlock(&g_mxp_ctx_mu);
    ozaki_amx_plan_destroy(plan);
}

static int mxp_buf_acquire(int slot, mxp_buf_t *out, size_t bytes, int interleave_numa) {
    pthread_once(&g_mxp_fork_once, mxp_register_atfork_once);
    memset(out, 0, sizeof(*out));
    const int want_interleave = (interleave_numa && bytes >= (4u << 20));
    if (slot >= 0 && slot < 2) {
        pthread_mutex_lock(&g_mxp_cache_mu);
        if (g_mxp_cache[slot].raw) {
            if (g_mxp_cache[slot].usable_bytes >= bytes &&
                (!want_interleave || g_mxp_cache[slot].is_mmap)) {
                *out = g_mxp_cache[slot];
                memset(&g_mxp_cache[slot], 0, sizeof(g_mxp_cache[slot]));
                pthread_mutex_unlock(&g_mxp_cache_mu);
                return 0;
            }
            mxp_buf_t old = g_mxp_cache[slot];
            memset(&g_mxp_cache[slot], 0, sizeof(g_mxp_cache[slot]));
            pthread_mutex_unlock(&g_mxp_cache_mu);
            mxp_buf_free_raw(&old);
            return mxp_buf_alloc_raw(out, bytes, interleave_numa);
        }
        pthread_mutex_unlock(&g_mxp_cache_mu);
    }
    return mxp_buf_alloc_raw(out, bytes, interleave_numa);
}

static void mxp_buf_release(int slot, mxp_buf_t *b) {
    if (!b || !b->raw) return;
    if (slot >= 0 && slot < 2) {
        pthread_mutex_lock(&g_mxp_cache_mu);
        if (!g_mxp_cache[slot].raw) {
            g_mxp_cache[slot] = *b;
            memset(b, 0, sizeof(*b));
            pthread_mutex_unlock(&g_mxp_cache_mu);
            return;
        }
        if (g_mxp_cache[slot].usable_bytes < b->usable_bytes ||
            (!g_mxp_cache[slot].is_mmap && b->is_mmap &&
             g_mxp_cache[slot].usable_bytes == b->usable_bytes)) {
            mxp_buf_t old = g_mxp_cache[slot];
            g_mxp_cache[slot] = *b;
            memset(b, 0, sizeof(*b));
            pthread_mutex_unlock(&g_mxp_cache_mu);
            mxp_buf_free_raw(&old);
            return;
        }
        pthread_mutex_unlock(&g_mxp_cache_mu);
    }
    mxp_buf_free_raw(b);
}

void ozaki_mxp_trim_workspace(void) {
    mxp_buf_t old[2];
    pthread_mutex_lock(&g_mxp_cache_mu);
    old[0] = g_mxp_cache[0];
    old[1] = g_mxp_cache[1];
    memset(g_mxp_cache, 0, sizeof(g_mxp_cache));
    pthread_mutex_unlock(&g_mxp_cache_mu);
    mxp_buf_free_raw(&old[0]);
    mxp_buf_free_raw(&old[1]);

    ozaki_blas_ctx_t *old_ctx = NULL;
    ozaki_amx_plan_t *old_la = NULL;
    pthread_mutex_lock(&g_mxp_ctx_mu);
    old_ctx = g_mxp_default_ctx;
    g_mxp_default_ctx = NULL;
    g_mxp_default_ctx_nt = 0;
    old_la = g_mxp_la_panel_plan;
    g_mxp_la_panel_plan = NULL;
    g_mxp_la_panel_nt = 0;
    pthread_mutex_unlock(&g_mxp_ctx_mu);
    if (old_ctx) ozaki_blas_ctx_destroy(old_ctx);
    if (old_la) ozaki_amx_plan_destroy(old_la);
}

size_t ozaki_mxp_factor_cache_bytes(void) {
    size_t total = 0u;
    pthread_mutex_lock(&g_mxp_cache_mu);
    total += g_mxp_cache[0].raw_bytes + g_mxp_cache[1].raw_bytes;
    pthread_mutex_unlock(&g_mxp_cache_mu);

    pthread_mutex_lock(&g_mxp_ctx_mu);
    /* This private context is only used for real solves. Don't query
     * global AVX/BF16 pools under the MXP cache lock. */
    if (g_mxp_default_ctx && g_mxp_default_ctx_nt)
        total += ozaki_blas_ctx_plan_bytes(g_mxp_default_ctx);
    if (g_mxp_la_panel_plan) {
        total += ozaki_amx_plan_allocated_bytes(g_mxp_la_panel_plan);
    }
    pthread_mutex_unlock(&g_mxp_ctx_mu);
    return total;
}

__attribute__((destructor))
static void mxp_cache_fini(void) {
    ozaki_mxp_trim_workspace();
}

/* Dynamically control Intel OpenMP blocktime so MKL OpenMP workers do not
 * spin-contend with Ozaki's persistent AMX pthread pool during Stage 2/3. */
#if OZAKI_MXP_ENABLE_MKL
typedef int  (*kmp_get_bt_fn_t)(void);
typedef void (*kmp_set_bt_fn_t)(int);

static pthread_once_t g_kmp_once = PTHREAD_ONCE_INIT;
static kmp_get_bt_fn_t g_kmp_get_bt = NULL;
static kmp_set_bt_fn_t g_kmp_set_bt = NULL;

static void resolve_kmp_blocktime_once(void) {
    void *s_get = dlsym(RTLD_DEFAULT, "kmp_get_blocktime");
    void *s_set = dlsym(RTLD_DEFAULT, "kmp_set_blocktime");
    memcpy(&g_kmp_get_bt, &s_get, sizeof(g_kmp_get_bt));
    memcpy(&g_kmp_set_bt, &s_set, sizeof(g_kmp_set_bt));
}

/* libiomp keeps blocktime on the calling thread/team. A global
 * refcount can restore another thread's value. Each scope owns its
 * previous value and nested scopes see zero until the outer restore. */
static int mxp_kmp_enter_zero_blocktime(void) {
    pthread_once(&g_kmp_once, resolve_kmp_blocktime_once);
    if (!g_kmp_get_bt || !g_kmp_set_bt) return 0;
    int old = g_kmp_get_bt();
    if (old <= 0) return 0;
    g_kmp_set_bt(0);
    return old;
}

static void mxp_kmp_restore_blocktime(int *old) {
    if (*old) {
        g_kmp_set_bt(*old);
        *old = 0;
    }
}
#else
static int mxp_kmp_enter_zero_blocktime(void) { return 0; }
static void mxp_kmp_restore_blocktime(int *old) { (void)old; }
#endif

static int mxp_env_int(const char *name, int fallback) {
    return ozaki_parse_env_int(name, fallback, NULL);
}

static int mxp_env_pos_int(const char *name) {
    int v = mxp_env_int(name, 0);
    return v > 0 ? v : 0;
}

static inline int mxp_native_tier3_enabled(void) {
    return mxp_env_int("OZAKI_MXP_NATIVE_INTERMEDIATE", 1) != 0;
}

static int mxp_effective_threads(const ozaki_blas_ctx_t *ctx, int use_mkl) {
    if (ctx) {
        int nt = ozaki_blas_ctx_num_threads(ctx);
        if (nt > 0) return nt;
    }
#if OZAKI_MXP_ENABLE_MKL
    if (use_mkl) {
        int nt = mkl_get_max_threads();
        if (nt > 0) return nt;
    }
#else
    (void)use_mkl;
#endif
    ozaki_numa_topo_ex_t topo;
    mxp_get_init_topo(&topo);
    return (topo.total_cpus > 0) ? topo.total_cpus : 1;
}

#include "solver/prepare.inc"
#include "solver/refine.inc"
#include "solver/mixed.inc"
#include "solver/factor.inc"
/* ============================================================================
 * 8. Public Options & Three-Stage Adaptive Solvers (DGESV & DPOSV)
 * ============================================================================ */

void ozaki_mxp_options_init(ozaki_mxp_options_t *opts) {
    if (!opts) return;
    memset(opts, 0, sizeof(*opts));
    opts->stage1_prec      = OZAKI_MXP_ENABLE_MKL ? OZAKI_MXP_PREC_AUTO : OZAKI_MXP_PREC_STAGE3_ONLY;
    opts->stage2_s         = 10;
    opts->stage3_s         = 16;
    opts->max_krylov_iters = 24;
    opts->max_stage2_iters = 8;
    opts->nb               = 0;
    opts->nb_stage2        = 0;
    opts->nb_stage3        = 0;
    opts->disable_stage1   = 0;
    opts->disable_stage2   = 0;
    opts->target_hpl_err   = mxp_default_target;
}

static void normalize_mxp_opts(const ozaki_mxp_options_t *in, ozaki_mxp_options_t *out) {
    ozaki_mxp_options_init(out);
    if (in) {
        *out = *in;
        if (out->stage2_s <= 0) out->stage2_s = 10;
        if (out->stage2_s < 6)  out->stage2_s = 6;
        if (out->stage2_s > 14) out->stage2_s = 14;
        if (out->stage3_s <= 0) out->stage3_s = 16;
        if (out->stage3_s < 2)  out->stage3_s = 2;
        if (out->stage3_s > OZAKI_MAX_MODULI) out->stage3_s = OZAKI_MAX_MODULI;
        if (out->max_krylov_iters <= 0) out->max_krylov_iters = 24;
        if (out->max_krylov_iters > 64) out->max_krylov_iters = 64;
        if (out->max_stage2_iters <= 0) out->max_stage2_iters = 8;
        if (out->max_stage2_iters > 32) out->max_stage2_iters = 32;
        if (!isfinite(out->target_hpl_err) || out->target_hpl_err <= 0.0) out->target_hpl_err = mxp_default_target;
    }
    if (out->stage1_prec == OZAKI_MXP_PREC_STAGE2_ONLY) {
        out->disable_stage1 = 1;
    } else if (out->stage1_prec == OZAKI_MXP_PREC_STAGE3_ONLY) {
        out->disable_stage1 = 1;
        out->disable_stage2 = 1;
    }
}

#if OZAKI_MXP_ENABLE_MKL
static int mxp_try_krylov_stage(const mxp_ir_problem_t *problem, mxp_precond_t *P,
                                 double *X, int max_iters, ozaki_mxp_info_t *info) {
    const int stage = P->is_f32 ? 1 : 2;
    ozaki_mxp_stage_trace_t *trace = &g_mxp_trace[stage - 1];
    double hpl = INFINITY;
    const double start = now_ms();
    int rc = solve_krylov_ir(problem, P, X, max_iters, &trace->ir_iters, &hpl);
    trace->ir_ms = now_ms() - start;
    int solved = rc == 0 && isfinite(hpl) && hpl <= problem->target;
    if (solved) {
        info->stage_used = stage;
        info->final_hpl_err = hpl;
    }
    if (stage == 1) {
        info->stage1_krylov_ms = trace->ir_ms;
        info->krylov_iters = trace->ir_iters;
        if (solved) info->escalate_reason = OZAKI_MXP_ESCALATE_NONE;
        else if (P->is_sym && rc == 1) info->escalate_reason = OZAKI_MXP_ESCALATE_NON_SPD_RETRY;
        else info->escalate_reason = OZAKI_MXP_ESCALATE_KRYLOV_NONCONVERGED;
    } else {
        info->stage2_iters = trace->ir_iters;
    }
    return solved;
}
#endif

static int mxp_factor_f64_stage(int stage, ozaki_blas_ctx_t *ctx, const mxp_ir_problem_t *problem,
                                mxp_precond_t *P, int preloaded,
                                const ozaki_mxp_options_t *opts, ozaki_mxp_info_t *info) {
    const int N = P->N, nt = P->full_nt, ld = P->ld_ad;
    const int s = stage == 2 ? opts->stage2_s : opts->stage3_s;
    const int nb = ozaki_stage_select_nb(P->is_sym, N, nt, s,
                                         stage == 2 ? opts->nb_stage2 : opts->nb_stage3,
                                         stage == 2 ? "OZAKI_MXP_NB2" : "OZAKI_MXP_NB3");
    const int record = info->stage1_prec_used == 0 && (stage == 2 || info->stage2_ms == 0.0);
    /* Stage 2 and Stage 3 share the same equilibrated factor copy. */
    if (!preloaded) {
        copy_matrix_parallel_ex(P->is_sym ? 3 : 2, N, problem->A, problem->lda, P->Ad, ld,
                                1.0, P->scale_exp, nt,
                                P->use_native, P->native_plan0, P->native_plan1);
    }
    ozaki_mxp_stage_trace_t *trace = &g_mxp_trace[stage - 1];
    const int native_panel = stage == 2 ? mxp_env_int("OZAKI_MXP_STAGE2_NATIVE_PANEL", 1) != 0
                                        : P->use_native;
    const double start = now_ms();
    int rc = P->is_sym
        ? ozaki_factor_chol_f64(ctx, N, P->Ad, ld, nb, s, nt, P->use_native, record, info, trace)
        : ozaki_factor_lu_f64(ctx, N, P->Ad, ld, P->ipiv, nb, s, nt,
                              P->use_native, native_panel, record, info, trace);
    trace->factor_ms = now_ms() - start;
    return rc;
}

static double mxp_stage3_hpl(const mxp_ir_problem_t *problem, const mxp_precond_t *P, const double *X) {
    return compute_all_rhs_hpl_err_ex(P->is_sym, P->N, problem->nrhs, problem->norm_A, problem->target,
                                      problem->A, problem->lda, X, P->N, problem->B, P->N,
                                      P->native_plan0, P->native_plan1, P->use_native);
}

static double mxp_stage3_polish(const mxp_ir_problem_t *problem, mxp_precond_t *P,
                               double *X, double hpl, ozaki_mxp_stage_trace_t *trace) {
    const size_t bytes = (size_t)P->N * problem->nrhs * sizeof(double);
    /* Retain residual shift and triangular-solve exponent per RHS. */
    size_t extra = 2u * (size_t)problem->nrhs * sizeof(int);
    if (bytes > (size_t)PTRDIFF_MAX - extra) return hpl;
    double *candidate = malloc(bytes + extra);
    if (!candidate) return hpl;
    int *shifts = (int *)(candidate + bytes / sizeof(*candidate));
    int *dx_exps = shifts + problem->nrhs;

    const double start = now_ms();
    int refine_iters = 0, krylov_iters = 0;
    const int n = P->N, nc = problem->nrhs;
    double check = mxp_residual_batch(P->native_plan0, P->native_plan1, P->use_native, P->is_sym,
                       n, nc, problem->A, problem->lda, X, n, problem->B, n, NULL, candidate,
                       problem->norm_A, 0.0, NULL, shifts);
    if (isfinite(check)) {
        for (int c = 0; c < nc; ++c) {
            mxp_backoff_res_shift(n, candidate + (size_t)c * n, &shifts[c]);
        }
    }
    int solve_ok = 0;
    if (isfinite(check)) {
        double *res_bak = (double *)malloc(bytes);
        if (res_bak) memcpy(res_bak, candidate, bytes);
        solve_ok = (mxp_solve_f64_factors_scaled_ex(P, nc, res_bak, candidate, dx_exps) == 0);
        free(res_bak);
    }
    if (solve_ok) {
        for (int c = 0; c < nc; ++c) {
            double *dx = candidate + (size_t)c * n;
            const double *xc = X + (size_t)c * n;
            int tot_exp = dx_exps[c] - shifts[c];
            if (tot_exp != 0) {
                for (int i = 0; i < n; ++i) dx[i] = mxp_add_scaled_prod(xc[i], dx[i], 1.0, tot_exp);
            } else {
                for (int i = 0; i < n; ++i) dx[i] += xc[i];
            }
        }
        refine_iters = 1;
        double refined = mxp_stage3_hpl(problem, P, candidate);
        if (isfinite(refined) && refined < hpl) {
            memcpy(X, candidate, bytes);
            hpl = refined;
        }
    }
    if (refine_iters && hpl > problem->target) {
        double polished = INFINITY;
        int rc = solve_krylov_ir(problem, P, candidate, 6, &krylov_iters, &polished);
        /* A failed polish may leave later RHS columns unwritten. */
        if (rc == 0 || (problem->nrhs == 1 && isfinite(polished) && polished < hpl)) {
            polished = mxp_stage3_hpl(problem, P, candidate);
            if (isfinite(polished) && polished < hpl) {
                memcpy(X, candidate, bytes);
                hpl = polished;
            }
        }
    }
    trace->ir_ms = now_ms() - start;
    trace->ir_iters = refine_iters + krylov_iters;
    free(candidate);
    return hpl;
}

static int run_mxp_solver(int is_sym_lower,
                          ozaki_blas_ctx_t *user_ctx,
                          int N, int nrhs,
                          const double *A, int lda,
                          double *B, int ldb,
                          const ozaki_mxp_options_t *user_opts,
                          ozaki_mxp_info_t *out_info) {
    ozaki_mxp_info_t local_info;
    memset(&local_info, 0, sizeof(local_info));
    memset(g_mxp_trace, 0, sizeof(g_mxp_trace));
    g_mxp_col_grp_hits = 0;
    g_mxp_col_grp_alloc_fallbacks = 0;
    double t_total0 = now_ms();

    if (N < 0) return -2;
    if (nrhs < 0) return -9;
    if (N > 0 && !A) return -4;
    if (lda < (N > 1 ? N : 1)) return -5;
    if (!B && nrhs > 0 && N > 0) return -6;
    if (ldb < (N > 1 ? N : 1)) return -7;
    if (N == 0 || nrhs == 0) {
        if (out_info) *out_info = local_info;
        return 0;
    }

    ozaki_mxp_options_t opts;
    normalize_mxp_opts(user_opts, &opts);

    const int native_tier3_opt = mxp_native_tier3_enabled();
#if !OZAKI_MXP_ENABLE_MKL
    if (!native_tier3_opt ||
        (opts.stage1_prec != OZAKI_MXP_PREC_AUTO && opts.stage1_prec != OZAKI_MXP_PREC_STAGE3_ONLY)) {
        if (out_info) *out_info = local_info;
        return -1;
    }
    opts.disable_stage1 = 1;
    opts.disable_stage2 = 1;
#endif
    const int pad_ldw = mxp_env_int("OZAKI_MXP_PAD_LDW", 1);
    /* The alignment condition leaves at least 511 int values above N. */
    const int ldw = pad_ldw && N >= 1024 && (N & 511) == 0 ? N + 24 : N;
    const int ld_af = pad_ldw && N >= 1024 && (N & 511) == 0 ? N + 48 : N;
    if (!mxp_matrix_fits(N, N, lda) || !mxp_matrix_fits(N, nrhs, ldb) ||
        (size_t)N > mxp_workspace_byte_limit / sizeof(double) / (size_t)ldw) {
        if (out_info) *out_info = local_info;
        return -10;
    }

    const int pure_native_s3_only = (opts.disable_stage1 && opts.disable_stage2 && native_tier3_opt);
    int nt = mxp_effective_threads(user_ctx, !pure_native_s3_only);
#if OZAKI_MXP_ENABLE_MKL
    int solve_nt = mxp_env_pos_int("OZAKI_MXP_SOLVE_NT");
    if (solve_nt <= 0) {
        solve_nt = (nt > 24) ? 24 : nt;
    }
    if (solve_nt > nt) solve_nt = nt;
#else
    const int solve_nt = 0;
#endif
    int trsv_blk = mxp_env_int("OZAKI_MXP_TRSV_BLK", 512);
    if (trsv_blk < 0) trsv_blk = 0;
#if OZAKI_MXP_ENABLE_MKL
    /* Thread-local MKL threads ONLY (zero global mutation; skipped on pure-native Tier 3!) */
    int prev_mkl_local = pure_native_s3_only ? 0 : mkl_set_num_threads_local(nt);
#endif

    ozaki_blas_ctx_t *oz_ctx = user_ctx;
    ozaki_amx_plan_t *pf_plan0 = NULL, *pf_plan1 = NULL;
    mxp_buf_t factor_buf = {0};
    int solved = 0, final_ret = -10;
    int preflight_ok = 0;
    double *B_orig = NULL;
    double *X_work = NULL;
    if (pure_native_s3_only && N >= 512) {
        if (!oz_ctx) {
            oz_ctx = mxp_default_ctx_acquire(nt);
        }
        if (oz_ctx) {
            int grc = ozaki_numa_get_plans_internal(oz_ctx, 1, &pf_plan0, &pf_plan1);
            if (grc == OZAKI_ERR_WORKSPACE) {
                final_ret = OZAKI_ERR_WORKSPACE;
                goto cleanup;
            }
        }
    }

    B_orig = (double *)malloc((size_t)N * (size_t)nrhs * sizeof(double));
    X_work = (double *)malloc((size_t)N * (size_t)nrhs * sizeof(double));
    if (!B_orig || !X_work) goto cleanup;
    for (int c = 0; c < nrhs; ++c) {
        memcpy(B_orig + (size_t)c * (size_t)N, B + (size_t)c * (size_t)ldb, (size_t)N * sizeof(double));
    }

    /* The preflight scan can fill the first factor buffer. Retry a failed allocation at use. */
    const size_t af_bytes = (size_t)ld_af * (size_t)N * sizeof(float);
    const size_t aw_bytes = (size_t)ldw * N * sizeof(double);
    int pre_copy_mode = opts.disable_stage1 ? 2 : 1;
    if (mxp_buf_acquire(0, &factor_buf, opts.disable_stage1 ? aw_bytes : af_bytes, 1) != 0)
        pre_copy_mode = 0;

    mxp_preflight_t pf;
    int pre_ld = (pre_copy_mode == 2) ? ldw : ld_af;
    int pf_rc = preflight_scan_impl_ex(is_sym_lower, N, A, lda, nt, &pf,
                                       pre_copy_mode, pre_copy_mode ? factor_buf.ptr : NULL, pre_ld,
                                       pure_native_s3_only, pf_plan0, pf_plan1);
    if (pf_rc != 0) goto cleanup;
    preflight_ok = 1;
    final_ret = 0;

    const mxp_ir_problem_t problem = {A, B_orig, lda, nrhs, pf.norm_A_inf, pf.min_nz_abs, opts.target_hpl_err};
    int try_stage1 = !opts.disable_stage1;
    int skip_stage2_direct3 = opts.disable_stage2;

    if (!try_stage1) {
        local_info.escalate_reason = OZAKI_MXP_ESCALATE_FORCED;
    } else if (pf.has_nonfinite || pf.range_bits > 80) {
        try_stage1 = 0;
        local_info.escalate_reason = OZAKI_MXP_ESCALATE_RANGE_PREFLIGHT;
    } else if (pf.max_abs == 0.0 || (is_sym_lower && pf.min_diag <= 0.0)) {
        try_stage1 = 0;
        skip_stage2_direct3 = 1;
        local_info.escalate_reason = is_sym_lower ? OZAKI_MXP_ESCALATE_NON_SPD_RETRY
                                                  : OZAKI_MXP_ESCALATE_FACTOR_GUARD;
    }
    if (try_stage1) {
        for (int c = 0; c < nrhs; ++c) {
            int b_nf = 0;
            double b_min = 0.0;
            double b_max = vec_abs_range(N, B_orig + (size_t)c * (size_t)N, &b_min, &b_nf);
            if (b_nf || (b_max > 0.0 && b_min > 0.0 && ilogb(b_max) - ilogb(b_min) > 80)) {
                try_stage1 = 0;
                local_info.escalate_reason = OZAKI_MXP_ESCALATE_RANGE_PREFLIGHT;
                break;
            }
        }
    }

    /* ======================================================================
     * STAGE 1: Native Xeon AMX-BF16 (or FP32) Factorization + True-FP64 Krylov IR
     * ====================================================================== */
#if OZAKI_MXP_ENABLE_MKL
    if (try_stage1) {
        int use_bf16 = (opts.stage1_prec != OZAKI_MXP_PREC_FP32);
        local_info.stage1_prec_used = use_bf16 ? OZAKI_MXP_PREC_BF16 : OZAKI_MXP_PREC_FP32;
        int nb1 = stage1_select_nb(is_sym_lower, N, opts.nb);

        int *ipiv1 = NULL;
        /* Keep the mixed triangular-solve vector equally aligned across
         * cold and warm calls. The result of threaded sgemv may depend on it. */
        size_t tmp_bytes = ((size_t)N * sizeof(float) + 63u) & ~(size_t)63u;
        float *tmp_f32 = (float *)aligned_alloc(64u, tmp_bytes);
        int alloc_ok = (factor_buf.raw || mxp_buf_acquire(0, &factor_buf, af_bytes, 1) == 0) && tmp_f32;
        if (alloc_ok && !is_sym_lower) {
            ipiv1 = (int *)malloc((size_t)N * sizeof(int));
            if (!ipiv1) alloc_ok = 0;
        }

        if (alloc_ok) {
            float *Af = factor_buf.ptr;
            double scale_fac = (pf.scale_exp != 0) ? ldexp(1.0, pf.scale_exp) : 1.0;
            double max_abs_sc = pf.max_abs * scale_fac;

            double tf0 = now_ms();
            /* Skip redundant copy when fused preflight already populated Af with scale_fac==1.0! */
            if (pre_copy_mode != 1 || pf.scale_exp != 0 || pf.f32_aborted) {
                copy_matrix_parallel(is_sym_lower ? 1 : 0, N, A, lda, Af, ld_af, scale_fac, nt);
            }

            ozaki_mxp_stage_trace_t *trace = &g_mxp_trace[0];
            const double factor_start = now_ms();
            int f_rc = is_sym_lower
                ? stage1_factor_chol(N, Af, ld_af, nb1, use_bf16, nt, &local_info, trace)
                : stage1_factor_lu(N, Af, ld_af, ipiv1, nb1, use_bf16, max_abs_sc, nt, &local_info, trace);
            trace->factor_ms = now_ms() - factor_start;
            local_info.stage1_factor_ms = now_ms() - tf0;

            if (f_rc != 0) {
                local_info.escalate_reason = is_sym_lower ? OZAKI_MXP_ESCALATE_NON_SPD_RETRY
                                                          : OZAKI_MXP_ESCALATE_FACTOR_GUARD;
            } else {
                mxp_precond_t P1 = {
                    .is_sym = is_sym_lower, .is_f32 = 1, .N = N, .ld_ad = ld_af,
                    .scale_exp = pf.scale_exp, .solve_nt = solve_nt, .full_nt = nt,
                    .trsv_blk = trsv_blk, .Af = Af, .ipiv = ipiv1, .tmp_f32 = tmp_f32
                };
                solved = mxp_try_krylov_stage(&problem, &P1, X_work, opts.max_krylov_iters, &local_info);
            }
        } else {
            local_info.escalate_reason = OZAKI_MXP_ESCALATE_FACTOR_GUARD;
        }

        free(tmp_f32);
        free(ipiv1);
    }
    if (!opts.disable_stage1) mxp_buf_release(0, &factor_buf);
    if (ozaki_solver_denied_internal()) {
        final_ret = OZAKI_ERR_WORKSPACE;
        goto cleanup;
    }
#endif

    if (!solved) {
        if (skip_stage2_direct3) local_info.escalated_2_to_3 = 1;
        else local_info.escalated_1_to_2 = 1;
        if (!oz_ctx && N >= 1536) oz_ctx = mxp_default_ctx_acquire(nt);

        int eq_exp = 0;
        if (!pf.has_nonfinite && pf.max_abs > 0.0 && pf.min_nz_abs > 0.0) {
            int emax = ilogb(pf.max_abs);
            int emin = ilogb(pf.min_nz_abs);
            /* Only globally equilibrate when the entire non-zero dynamic range of A
             * sits far outside normal FP64 scale (narrow spread, no normal-scale entries). */
            if ((emax < -400 || emax > 400) && (emax - emin) <= 256) {
                eq_exp = -((emax + emin) / 2);
            }
        }
        int aw_preloaded = (pre_copy_mode == 2 && eq_exp == 0);
        int *ipiv_d = NULL;
        if (!factor_buf.raw && mxp_buf_acquire(0, &factor_buf, aw_bytes, 1) != 0) {
            final_ret = -10;
            goto cleanup;
        }
        if (!is_sym_lower && !(ipiv_d = malloc((size_t)N * sizeof(int)))) {
            final_ret = -10;
            mxp_buf_release(0, &factor_buf);
            goto cleanup;
        }
        mxp_precond_t P = {
            .is_sym = is_sym_lower, .N = N, .ld_ad = ldw, .scale_exp = eq_exp,
            .solve_nt = solve_nt, .full_nt = nt, .trsv_blk = trsv_blk,
            .Ad = factor_buf.ptr, .ipiv = ipiv_d, .oz_ctx = oz_ctx
        };

#if OZAKI_MXP_ENABLE_MKL
        if (!skip_stage2_direct3 && !pf.has_nonfinite) {
            const double start = now_ms();
            int s2_rc = mxp_factor_f64_stage(2, oz_ctx, &problem, &P, aw_preloaded, &opts, &local_info);
            if (s2_rc == OZAKI_ERR_WORKSPACE || ozaki_solver_denied_internal()) {
                final_ret = OZAKI_ERR_WORKSPACE;
                local_info.stage2_ms = now_ms() - start;
                free(ipiv_d);
                mxp_buf_release(0, &factor_buf);
                goto cleanup;
            }
            if (s2_rc == 0) {
                solved = mxp_try_krylov_stage(&problem, &P, X_work, opts.max_stage2_iters, &local_info);
                if (ozaki_solver_denied_internal()) {
                    final_ret = OZAKI_ERR_WORKSPACE;
                    local_info.stage2_ms = now_ms() - start;
                    free(ipiv_d);
                    mxp_buf_release(0, &factor_buf);
                    goto cleanup;
                }
            }
            aw_preloaded = 0; /* Stage 2 consumed the copy even if factorization failed. */
            local_info.stage2_ms = now_ms() - start;
            if (!solved) local_info.escalated_2_to_3 = 1;
        }
#endif

        if (!solved) {
            const double start = now_ms();
            ozaki_mxp_stage_trace_t *trace = &g_mxp_trace[2];
            P.use_native = native_tier3_opt;
            if (!oz_ctx && P.use_native) oz_ctx = mxp_default_ctx_acquire(nt);
            P.oz_ctx = oz_ctx;
            int saved_bt = 0;
            g_mxp_tier3_mkl_calls = 0;
            int grc = (P.use_native && oz_ctx) ? ozaki_numa_get_plans_internal(oz_ctx, 1, &P.native_plan0, &P.native_plan1) : 0;
            if (P.use_native && (!oz_ctx || grc != 0 || !P.native_plan0)) {
                final_ret = (grc == OZAKI_ERR_WORKSPACE) ? OZAKI_ERR_WORKSPACE : -10;
                goto stage3_failure;
            }
#if OZAKI_MXP_ENABLE_MKL
            /* Park the MKL team before switching to the native persistent workers. */
            if (P.use_native) {
                saved_bt = mxp_kmp_enter_zero_blocktime();
#if OZAKI_MXP_USE_OPENMP
                if (saved_bt) {
                    #pragma omp parallel num_threads(nt)
                    { (void)0; }
                }
#endif
            }
            g_mxp_in_tier3 = 1;
#endif
            final_ret = mxp_factor_f64_stage(3, oz_ctx, &problem, &P, aw_preloaded, &opts, &local_info);
            if (final_ret != 0) goto stage3_failure;
            int grc2 = P.use_native ? ozaki_numa_get_plans_internal(oz_ctx, 1, &P.native_plan0, &P.native_plan1) : 0;
            if (P.use_native && (grc2 != 0 || !P.native_plan0)) {
                final_ret = (grc2 == OZAKI_ERR_WORKSPACE) ? OZAKI_ERR_WORKSPACE : -10;
                goto stage3_failure;
            }
            memcpy(X_work, B_orig, (size_t)N * nrhs * sizeof(double));
            const double solve_start = now_ms();
            final_ret = mxp_solve_f64_factors(&P, nrhs, X_work);
            trace->solve_ms = now_ms() - solve_start;
            if (final_ret != 0) goto stage3_failure;

            double hpl = mxp_stage3_hpl(&problem, &P, X_work);
            if (!isfinite(hpl)) {
                final_ret = -10;
                goto stage3_failure;
            }
            if (hpl > opts.target_hpl_err) hpl = mxp_stage3_polish(&problem, &P, X_work, hpl, trace);
            solved = 1;
            local_info.stage_used = 3;
            local_info.final_hpl_err = hpl;
            goto stage3_done;

stage3_failure:
            local_info.stage_used = 3;
            local_info.final_hpl_err = INFINITY;
stage3_done:
#if OZAKI_MXP_ENABLE_MKL
            g_mxp_in_tier3 = 0;
#endif
            mxp_kmp_restore_blocktime(&saved_bt);
            local_info.stage3_ms = now_ms() - start;
        }
        free(ipiv_d);
        mxp_buf_release(0, &factor_buf);
    }
cleanup:
    if (!user_ctx && oz_ctx) mxp_default_ctx_release(oz_ctx, nt);
    mxp_buf_release(0, &factor_buf);

#if OZAKI_MXP_ENABLE_MKL
    if (!pure_native_s3_only) (void)mkl_set_num_threads_local(prev_mkl_local);
#endif

    if (ozaki_solver_denied_internal()) final_ret = OZAKI_ERR_WORKSPACE;
    if (solved && final_ret == 0) {
        for (int c = 0; c < nrhs; ++c) {
            memcpy(B + (size_t)c * (size_t)ldb, X_work + (size_t)c * (size_t)N, (size_t)N * sizeof(double));
        }
    }

    free(B_orig);
    free(X_work);

    if (preflight_ok) local_info.total_ms = now_ms() - t_total0;
    if (out_info) *out_info = local_info;
    return final_ret;
}

int ozaki_dgesv_mxp(ozaki_blas_ctx_t *ctx, int N, int nrhs,
                    const double *A, int lda, double *B, int ldb,
                    const ozaki_mxp_options_t *opts, ozaki_mxp_info_t *out_info) {
    if (ozaki_solver_enter_internal(ctx)) return -10;
    int rc = run_mxp_solver(0, ctx, N, nrhs, A, lda, B, ldb, opts, out_info);
    return ozaki_solver_leave_internal(ctx, rc);
}

int ozaki_dposv_mxp(ozaki_blas_ctx_t *ctx, int N, int nrhs,
                    const double *A, int lda, double *B, int ldb,
                    const ozaki_mxp_options_t *opts, ozaki_mxp_info_t *out_info) {
    if (ozaki_solver_enter_internal(ctx)) return -10;
    int rc = run_mxp_solver(1, ctx, N, nrhs, A, lda, B, ldb, opts, out_info);
    return ozaki_solver_leave_internal(ctx, rc);
}

/* ============================================================================
 * 9. In-Place LAPACK Factor & Solve API (dgetrf/dgetrs, dpotrf/dpotrs)
 * ============================================================================ */

static int run_inplace_factor(int is_sym_lower, ozaki_blas_ctx_t *user_ctx,
                              int N, double *A, int lda, int *ipiv,
                              const ozaki_mxp_options_t *opts_in,
                              ozaki_mxp_info_t *out_info) {
    ozaki_mxp_info_t local_info;
    memset(&local_info, 0, sizeof(local_info));
    if (out_info) *out_info = local_info;
    if (N < 0) return -2;
    if (lda < (N > 0 ? N : 1)) return -4;
    if (N > 0 && !A) return -9;
    if (!is_sym_lower && N > 0 && !ipiv) return -5;
    if (N == 0) return 0;
    if (!mxp_matrix_fits(N, N, lda)) return -10;

    ozaki_mxp_options_t opts;
    normalize_mxp_opts(opts_in, &opts);

    const int use_native = mxp_native_tier3_enabled();
#if !OZAKI_MXP_ENABLE_MKL
    if (!use_native ||
        (opts.stage1_prec != OZAKI_MXP_PREC_AUTO && opts.stage1_prec != OZAKI_MXP_PREC_STAGE3_ONLY)) {
        return -1;
    }
#endif
    const int s = opts.stage3_s;
    const int nt = mxp_effective_threads(user_ctx, !use_native);
    const int nb = ozaki_stage_select_nb(is_sym_lower, N, nt, s,
                                         opts.nb_stage3 ? opts.nb_stage3 : opts.nb,
                                         "OZAKI_MXP_NB3");

    ozaki_blas_ctx_t *oz_ctx = user_ctx ? user_ctx : mxp_default_ctx_acquire(nt);
    if (!oz_ctx) return -10;

    ozaki_amx_plan_t *p0 = NULL, *p1 = NULL;
    int rc = -10;
    int saved_bt = 0;
    const double t0 = now_ms();
    ozaki_mxp_stage_trace_t *trace = &g_mxp_trace[2];
    memset(trace, 0, sizeof(*trace));
    g_mxp_tier3_mkl_calls = 0;

    int grc = use_native ? ozaki_numa_get_plans_internal(oz_ctx, 1, &p0, &p1) : 0;
    if (use_native && (grc != 0 || !p0)) {
        rc = (grc == OZAKI_ERR_WORKSPACE) ? OZAKI_ERR_WORKSPACE : -10;
        goto cleanup;
    }
#if OZAKI_MXP_ENABLE_MKL
    if (use_native) {
        saved_bt = mxp_kmp_enter_zero_blocktime();
#if OZAKI_MXP_USE_OPENMP
        if (saved_bt) {
            #pragma omp parallel num_threads(nt)
            { (void)0; }
        }
#endif
    }
    g_mxp_in_tier3 = 1;
#endif

    rc = is_sym_lower
        ? ozaki_factor_chol_f64(oz_ctx, N, A, lda, nb, s, nt, use_native, 1, &local_info, trace)
        : ozaki_factor_lu_f64(oz_ctx, N, A, lda, ipiv, nb, s, nt, use_native, use_native, 1, &local_info, trace);

#if OZAKI_MXP_ENABLE_MKL
    g_mxp_in_tier3 = 0;
#endif
    mxp_kmp_restore_blocktime(&saved_bt);

    trace->factor_ms = now_ms() - t0;
    local_info.stage3_ms = trace->factor_ms;
    local_info.total_ms = trace->factor_ms;
    local_info.stage_used = 3;

cleanup:
    if (!user_ctx) mxp_default_ctx_release(oz_ctx, nt);
    if (out_info) *out_info = local_info;
    return rc;
}

static int run_inplace_trsolve(int is_sym_lower, ozaki_blas_ctx_t *user_ctx,
                               int N, int nrhs, const double *F, int lda,
                               const int *ipiv, double *B, int ldb) {
    if (N < 0) return -2;
    if (nrhs < 0) return -9;
    if (lda < (N > 0 ? N : 1)) return -5;
    if (ldb < (N > 0 ? N : 1)) return is_sym_lower ? -7 : -8;
    if (N > 0 && !F) return -4;
    if (!is_sym_lower && N > 0 && !ipiv) return -6;
    if (N > 0 && nrhs > 0 && !B) return is_sym_lower ? -6 : -7;
    if (N == 0 || nrhs == 0) return 0;
    if (!mxp_matrix_fits(N, N, lda) || !mxp_matrix_fits(N, nrhs, ldb)) return -10;
    if (!is_sym_lower) {
        for (int i = 0; i < N; ++i) {
            if (ipiv[i] < 1 || ipiv[i] > N) return -6;
        }
    }

    const int use_native = mxp_native_tier3_enabled();
#if !OZAKI_MXP_ENABLE_MKL
    if (!use_native) return -1;
#endif
    const int nt = mxp_effective_threads(user_ctx, !use_native);
    int trsv_blk = mxp_env_int("OZAKI_MXP_TRSV_BLK", 512);
    if (trsv_blk < 0) trsv_blk = 0;
    ozaki_blas_ctx_t *oz_ctx = NULL;
    ozaki_amx_plan_t *p0 = NULL, *p1 = NULL;
    int saved_bt = 0;
    int rc = -10;

    g_mxp_tier3_mkl_calls = 0;
    if (use_native) {
        oz_ctx = user_ctx ? user_ctx : mxp_default_ctx_acquire(nt);
        int grc = oz_ctx ? ozaki_numa_get_plans_internal(oz_ctx, 1, &p0, &p1) : 0;
        if (!oz_ctx || grc != 0 || !p0) {
            rc = (grc == OZAKI_ERR_WORKSPACE) ? OZAKI_ERR_WORKSPACE : -10;
            goto cleanup;
        }
#if OZAKI_MXP_ENABLE_MKL
        saved_bt = mxp_kmp_enter_zero_blocktime();
#if OZAKI_MXP_USE_OPENMP
        if (saved_bt) {
            #pragma omp parallel num_threads(nt)
            { (void)0; }
        }
#endif
        g_mxp_in_tier3 = 1;
#endif
        /* A late GEMM budget miss can follow pivoting or a partial forward
         * solve. Publish only a complete result, including for padded RHS. */
        double *work = B;
        int ldwork = ldb;
        if (ozaki_solver_bounded_internal()) {
            ldwork = N;
            work = malloc((size_t)N * nrhs * sizeof(double));
            if (work) for (int j = 0; j < nrhs; ++j)
                memcpy(work + (size_t)j * N, B + (size_t)j * ldb, (size_t)N * sizeof(double));
        }
        rc = work ? mxp_solve_factors_native_ex(oz_ctx, &p0, &p1, is_sym_lower,
                                                N, nrhs, F, lda, ipiv, work, ldwork, trsv_blk) : -10;
        if (work && work != B) {
            if (!rc && !ozaki_solver_denied_internal())
                for (int j = 0; j < nrhs; ++j)
                    memcpy(B + (size_t)j * ldb, work + (size_t)j * N, (size_t)N * sizeof(double));
            free(work);
        }
#if OZAKI_MXP_ENABLE_MKL
        g_mxp_in_tier3 = 0;
#endif
        mxp_kmp_restore_blocktime(&saved_bt);
    } else {
#if OZAKI_MXP_ENABLE_MKL
        int solve_nt = mxp_env_pos_int("OZAKI_MXP_SOLVE_NT");
        if (solve_nt <= 0) solve_nt = (nt > 24) ? 24 : nt;
        if (solve_nt > nt) solve_nt = nt;
        rc = mxp_solve_factors_mkl_ex(is_sym_lower, N, nrhs, F, lda, ipiv, B, ldb,
                                      nt, solve_nt, trsv_blk);
#endif
    }

cleanup:
    if (!user_ctx && oz_ctx) mxp_default_ctx_release(oz_ctx, nt);
    return rc;
}

int ozaki_dgetrf(ozaki_blas_ctx_t *ctx, int N, double *A, int lda, int *ipiv,
                 const ozaki_mxp_options_t *opts, ozaki_mxp_info_t *out_info) {
    if (ozaki_solver_enter_internal(ctx)) return -10;
    int rc = run_inplace_factor(0, ctx, N, A, lda, ipiv, opts, out_info);
    return ozaki_solver_leave_internal(ctx, rc);
}

int ozaki_dgetrs(ozaki_blas_ctx_t *ctx, int N, int nrhs,
                 const double *LU, int lda, const int *ipiv,
                 double *B, int ldb) {
    if (ozaki_solver_enter_internal(ctx)) return -10;
    int rc = run_inplace_trsolve(0, ctx, N, nrhs, LU, lda, ipiv, B, ldb);
    return ozaki_solver_leave_internal(ctx, rc);
}

int ozaki_dpotrf(ozaki_blas_ctx_t *ctx, int N, double *A, int lda,
                 const ozaki_mxp_options_t *opts, ozaki_mxp_info_t *out_info) {
    if (ozaki_solver_enter_internal(ctx)) return -10;
    int rc = run_inplace_factor(1, ctx, N, A, lda, NULL, opts, out_info);
    return ozaki_solver_leave_internal(ctx, rc);
}

int ozaki_dpotrs(ozaki_blas_ctx_t *ctx, int N, int nrhs,
                 const double *L, int lda, double *B, int ldb) {
    if (ozaki_solver_enter_internal(ctx)) return -10;
    int rc = run_inplace_trsolve(1, ctx, N, nrhs, L, lda, NULL, B, ldb);
    return ozaki_solver_leave_internal(ctx, rc);
}
