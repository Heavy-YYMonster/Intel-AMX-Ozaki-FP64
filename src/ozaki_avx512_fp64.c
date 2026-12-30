#define _GNU_SOURCE
#include "ozaki_avx512_fp64.h"
#include "ozaki_blas_internal.h"
/* Standalone arithmetic tests link only CORE_OBJS. */
#pragma weak ozaki_solver_current_internal
#pragma weak ozaki_solver_bind_internal
#pragma weak ozaki_solver_bounded_internal
#pragma weak ozaki_solver_charge_internal
#pragma weak ozaki_solver_try_charge_internal
#pragma weak ozaki_solver_uncharge_internal
#include "amx_hetero_kernels.h"
#include "ozaki_asm_profile.h"

#include <float.h>
#include <immintrin.h>
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

/* =========================================================================
 * Normalization Helpers & Spin Barrier
 * ========================================================================= */

static inline int norm_trans_real(int t) {
    if (t == 0 || t == OZAKI_CBLAS_NO_TRANS) return 0;
    if (t == 1 || t == OZAKI_CBLAS_TRANS || t == OZAKI_CONJ_TRANS) return 1;
    return -1;
}

static inline int norm_trans_complex(int t) {
    if (t == 0 || t == OZAKI_CBLAS_NO_TRANS) return 0;
    if (t == 1 || t == OZAKI_CBLAS_TRANS) return 1;
    if (t == 2 || t == OZAKI_CONJ_TRANS) return 2;
    return -1;
}

static inline int norm_uplo(int u) {
    if (u == OZAKI_UPPER) return OZAKI_UPPER;
    if (u == OZAKI_LOWER) return OZAKI_LOWER;
    return -1;
}

static inline int norm_diag(int d) {
    if (d == OZAKI_NON_UNIT) return OZAKI_NON_UNIT;
    if (d == OZAKI_UNIT) return OZAKI_UNIT;
    return -1;
}

static inline int plan_active_nt(const ozaki_amx_plan_t *plan) {
    int nt = ozaki_amx_plan_active_nthreads(plan);
    return (nt > 0) ? nt : ozaki_amx_plan_nthreads(plan);
}

typedef struct __attribute__((aligned(64))) {
    _Atomic uint64_t arrived;
    uint64_t         pad0[7];
    _Atomic uint64_t sense;
    uint64_t         pad1[7];
    int              nthreads;
} fp64_spin_bar_t;

static inline void fp64_spin_bar_init(fp64_spin_bar_t *b, int nt) {
    atomic_store_explicit(&b->arrived, 0ULL, memory_order_relaxed);
    atomic_store_explicit(&b->sense, 0ULL, memory_order_relaxed);
    b->nthreads = (nt > 0) ? nt : 1;
}

static inline void fp64_spin_bar_wait(fp64_spin_bar_t *b, uint64_t *local_sense) {
    if (b->nthreads <= 1) return;
    uint64_t s = *local_sense ^ 1ULL;
    *local_sense = s;
    uint64_t prev = atomic_fetch_add_explicit(&b->arrived, 1ULL, memory_order_acq_rel);
    if (prev + 1ULL == (uint64_t)b->nthreads) {
        atomic_store_explicit(&b->arrived, 0ULL, memory_order_relaxed);
        atomic_store_explicit(&b->sense, s, memory_order_release);
    } else {
        while (atomic_load_explicit(&b->sense, memory_order_acquire) != s) {
            _mm_pause();
        }
    }
}

static inline size_t min_sz(size_t a, size_t b) { return a < b ? a : b; }
static inline size_t max_sz(size_t a, size_t b) { return a > b ? a : b; }

static inline void split_range(size_t total, int nt, int ltid, size_t *out0, size_t *out1) {
    size_t base = total / (size_t)nt;
    size_t rem  = total % (size_t)nt;
    size_t s = (size_t)ltid * base + ((size_t)ltid < rem ? (size_t)ltid : rem);
    size_t n = base + ((size_t)ltid < rem ? 1u : 0u);
    *out0 = s;
    *out1 = s + n;
}

/* =========================================================================
 * Cached NUMA-Local Scratch Buffer Pool (Hugepage-backed, Fork-Safe)
 * ========================================================================= */

#define FP64_WS_SLOTS 8
#define FP64_WS_MAX_CACHED_BYTES ((size_t)256u << 20)

typedef struct {
    void       *ptr;
    size_t      cap;
    int         home_node;
    pid_t       pid;
    int         in_use;
} fp64_ws_slot_t;

static fp64_ws_slot_t  g_ws_slots[FP64_WS_SLOTS];
static pthread_mutex_t g_ws_mu = PTHREAD_MUTEX_INITIALIZER;

/* =========================================================================
 * Persistent Socket-1 Dual Helper (Fork-Safe)
 * ========================================================================= */

static pthread_mutex_t g_s1_mu      = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t  g_s1_cv_go   = PTHREAD_COND_INITIALIZER;
static pthread_cond_t  g_s1_cv_done = PTHREAD_COND_INITIALIZER;
static pthread_t       g_s1_thr;
static pid_t           g_s1_pid     = 0;
static int             g_s1_started = 0;
enum { S1_IDLE, S1_RUNNING, S1_DONE };
static int             g_s1_busy    = S1_IDLE;
static int             g_s1_stop    = 0;
static void          (*g_s1_fn)(void *) = NULL;
static void           *g_s1_arg     = NULL;
static ozaki_blas_ctx_t *g_s1_scope;
static unsigned g_s1_control;
static pthread_once_t  g_avx512_fork_once = PTHREAD_ONCE_INIT;

static void avx512_prefork(void) {
    pthread_mutex_lock(&g_s1_mu);
    pthread_mutex_lock(&g_ws_mu);
}

static void avx512_postfork_parent(void) {
    pthread_mutex_unlock(&g_ws_mu);
    pthread_mutex_unlock(&g_s1_mu);
}

static void avx512_after_fork_child(void) {
    g_ws_mu = (pthread_mutex_t)PTHREAD_MUTEX_INITIALIZER;
    /* The parent held the pool lock. Preserve reachable buffers for
     * reuse or trim in the child without inheriting any active lease. */
    for (int i = 0; i < FP64_WS_SLOTS; ++i) {
        g_ws_slots[i].in_use = 0;
        g_ws_slots[i].pid = getpid();
    }
    g_s1_mu = (pthread_mutex_t)PTHREAD_MUTEX_INITIALIZER;
    g_s1_cv_go = (pthread_cond_t)PTHREAD_COND_INITIALIZER;
    g_s1_cv_done = (pthread_cond_t)PTHREAD_COND_INITIALIZER;
    g_s1_pid = 0;
    g_s1_started = 0;
    g_s1_busy = 0;
    g_s1_stop = 0;
    g_s1_scope = NULL;
    g_s1_fn = NULL;
    g_s1_arg = NULL;
}

static void avx512_reg_atfork(void) {
    (void)pthread_atfork(avx512_prefork, avx512_postfork_parent, avx512_after_fork_child);
}

__attribute__((constructor)) static void avx512_init(void) {
    pthread_once(&g_avx512_fork_once, avx512_reg_atfork);
}

void ozaki_avx512_trim_workspace(void) {
    void *to_free[FP64_WS_SLOTS];
    int nfree = 0;
    pthread_mutex_lock(&g_ws_mu);
    for (int i = 0; i < FP64_WS_SLOTS; ++i) {
        if (!g_ws_slots[i].in_use && g_ws_slots[i].ptr != NULL) {
            to_free[nfree++] = g_ws_slots[i].ptr;
            g_ws_slots[i].ptr = NULL;
            g_ws_slots[i].cap = 0;
            g_ws_slots[i].home_node = -1;
            g_ws_slots[i].pid = 0;
        }
    }
    pthread_mutex_unlock(&g_ws_mu);
    for (int i = 0; i < nfree; ++i) free(to_free[i]);
}

size_t ozaki_avx512_workspace_bytes(void) {
    size_t total = 0;
    pthread_mutex_lock(&g_ws_mu);
    for (int i = 0; i < FP64_WS_SLOTS; ++i) {
        if (g_ws_slots[i].ptr != NULL) total += g_ws_slots[i].cap;
    }
    pthread_mutex_unlock(&g_ws_mu);
    return total;
}

static int acquire_ws_buf(ozaki_amx_plan_t *plan, size_t needed, void **out_ptr, int *out_slot) {
    int home_node = plan ? ozaki_amx_plan_home_node(plan) : -1;
    if (ozaki_solver_bounded_internal && ozaki_solver_bounded_internal()) {
        void *idle = ozaki_amx_idle_scratch(plan, needed);
        if (idle) {
            *out_ptr = idle;
            *out_slot = -3;
            return 0;
        }
    }
    pthread_once(&g_avx512_fork_once, avx512_reg_atfork);
    if (needed > SIZE_MAX - 127u) return -1;
    const size_t exact = (needed + 127u) & ~(size_t)63u;
    int bounded = ozaki_solver_charge_internal ? ozaki_solver_charge_internal(exact) : 0;
    if (bounded < 0) return -1;
    if (bounded) {
        /* Keep the size in the private cache line before a scoped allocation. */
        size_t *p = aligned_alloc(64, exact);
        if (!p) { ozaki_solver_uncharge_internal(exact); return -1; }
        *p = exact;
        *out_ptr = (unsigned char *)p + 64;
        *out_slot = -2;
        return 0;
    }
    pid_t me = getpid();
    int best = -1;
    int slot = -1;
    void *old_ptr = NULL;

    pthread_mutex_lock(&g_ws_mu);
    for (int i = 0; i < FP64_WS_SLOTS; ++i) {
        if (g_ws_slots[i].ptr != NULL && g_ws_slots[i].pid != me) {
            g_ws_slots[i].ptr = NULL;
            g_ws_slots[i].cap = 0;
            g_ws_slots[i].in_use = 0;
            g_ws_slots[i].pid = 0;
        }
        if (g_ws_slots[i].in_use) continue;
        if (g_ws_slots[i].ptr != NULL && g_ws_slots[i].home_node == home_node &&
            g_ws_slots[i].cap >= needed) {
            if (best < 0 || g_ws_slots[i].cap < g_ws_slots[best].cap) best = i;
        } else if (slot < 0 || (!g_ws_slots[i].ptr && g_ws_slots[slot].ptr) ||
                   (g_ws_slots[i].ptr && g_ws_slots[slot].ptr &&
                    g_ws_slots[i].cap < g_ws_slots[slot].cap)) {
            slot = i;
        }
    }
    if (best >= 0) {
        g_ws_slots[best].in_use = 1;
        *out_ptr = g_ws_slots[best].ptr;
        *out_slot = best;
        pthread_mutex_unlock(&g_ws_mu);
        return 0;
    }
    size_t alloc_bytes = max_sz(needed, (12ULL << 20));
    const size_t mask = (2ULL << 20) - 1;
    if (alloc_bytes <= SIZE_MAX - mask) alloc_bytes = (alloc_bytes + mask) & ~mask;
    if (slot >= 0 && alloc_bytes <= FP64_WS_MAX_CACHED_BYTES) {
        old_ptr = g_ws_slots[slot].ptr;
        g_ws_slots[slot].ptr = NULL;
        g_ws_slots[slot].cap = 0;
        g_ws_slots[slot].home_node = home_node;
        g_ws_slots[slot].pid = me;
        g_ws_slots[slot].in_use = 1;
    } else {
        slot = -1;
    }
    pthread_mutex_unlock(&g_ws_mu);

    free(old_ptr);

    if (slot >= 0) {
        void *p = ozaki_amx_alloc_huge_node(alloc_bytes, home_node);
        if (!p) {
            if (posix_memalign(&p, 64, alloc_bytes) != 0) p = NULL;
        }
        pthread_mutex_lock(&g_ws_mu);
        if (p) {
            g_ws_slots[slot].ptr = p;
            g_ws_slots[slot].cap = alloc_bytes;
            g_ws_slots[slot].home_node = home_node;
            g_ws_slots[slot].pid = me;
            pthread_mutex_unlock(&g_ws_mu);
            *out_ptr = p;
            *out_slot = slot;
            return 0;
        }
        g_ws_slots[slot].in_use = 0;
        pthread_mutex_unlock(&g_ws_mu);
    }

    size_t tmp_bytes = max_sz(needed, 64u);
    void *tmp = ozaki_amx_alloc_huge_node(tmp_bytes, home_node);
    if (!tmp) {
        if (posix_memalign(&tmp, 64, tmp_bytes) != 0) return -1;
    }
    *out_ptr = tmp;
    *out_slot = -1;
    return 0;
}

static int try_acquire_pad_buf(ozaki_amx_plan_t *plan, size_t needed, void **out_ptr, int *out_slot) {
    if (ozaki_solver_bounded_internal && ozaki_solver_bounded_internal()) {
        if (needed > SIZE_MAX - 127u) return -1;
        const size_t exact = (needed + 127u) & ~(size_t)63u;
        int rc = ozaki_solver_try_charge_internal ? ozaki_solver_try_charge_internal(exact) : -1;
        if (rc < 0) return -1;
        if (rc > 0) {
            size_t *p = aligned_alloc(64, exact);
            if (!p) { ozaki_solver_uncharge_internal(exact); return -1; }
            *p = exact;
            *out_ptr = (unsigned char *)p + 64;
            *out_slot = -2;
            return 0;
        }
    }
    return acquire_ws_buf(plan, needed, out_ptr, out_slot);
}

static void release_ws_buf(void *ptr, int slot) {
    if (!ptr) return;
    if (slot == -3) return; /* borrowed scratch */
    if (slot == -2) {
        size_t *p = (size_t *)((unsigned char *)ptr - 64);
        size_t bytes = *p;
        free(p);
        ozaki_solver_uncharge_internal(bytes);
        return;
    }
    void *to_free = NULL;
    if (slot >= 0 && slot < FP64_WS_SLOTS) {
        pthread_mutex_lock(&g_ws_mu);
        if (g_ws_slots[slot].ptr == ptr) {
            size_t total = 0;
            for (int i = 0; i < FP64_WS_SLOTS; ++i) {
                if (i != slot && g_ws_slots[i].ptr != NULL) total += g_ws_slots[i].cap;
            }
            if (total + g_ws_slots[slot].cap > FP64_WS_MAX_CACHED_BYTES) {
                to_free = g_ws_slots[slot].ptr;
                g_ws_slots[slot].ptr = NULL;
                g_ws_slots[slot].cap = 0;
                g_ws_slots[slot].home_node = -1;
                g_ws_slots[slot].pid = 0;
            }
            g_ws_slots[slot].in_use = 0;
        } else {
            to_free = ptr;
        }
        pthread_mutex_unlock(&g_ws_mu);
    } else {
        to_free = ptr;
    }
    free(to_free);
}

static void *s1_helper_main(void *unused) {
    (void)unused;
    for (;;) {
        pthread_mutex_lock(&g_s1_mu);
        while (g_s1_busy != S1_RUNNING && !g_s1_stop) {
            pthread_cond_wait(&g_s1_cv_go, &g_s1_mu);
        }
        if (g_s1_stop && g_s1_busy != S1_RUNNING) {
            pthread_mutex_unlock(&g_s1_mu);
            break;
        }
        void (*fn)(void *) = g_s1_fn;
        void *arg = g_s1_arg;
        ozaki_blas_ctx_t *scope = g_s1_scope;
        unsigned control = g_s1_control;
        pthread_mutex_unlock(&g_s1_mu);

        _mm_setcsr(control);
        if (scope) ozaki_solver_bind_internal(scope);
        if (fn) fn(arg);
        if (scope) ozaki_solver_bind_internal(NULL);

        pthread_mutex_lock(&g_s1_mu);
        /* The submitter alone returns DONE to IDLE. A second caller
         * cannot steal its completion or strand a condition waiter. */
        g_s1_busy = S1_DONE;
        pthread_cond_signal(&g_s1_cv_done);
        pthread_mutex_unlock(&g_s1_mu);
    }
    return NULL;
}

__attribute__((destructor)) static void avx512_pool_destroy(void) {
    pthread_t thr = 0;
    int join_thr = 0;
    pid_t me = getpid();
    pthread_mutex_lock(&g_s1_mu);
    if (g_s1_started && g_s1_pid == me) {
        g_s1_stop = 1;
        pthread_cond_broadcast(&g_s1_cv_go);
        thr = g_s1_thr;
        join_thr = 1;
        g_s1_started = 0;
    }
    pthread_mutex_unlock(&g_s1_mu);
    if (join_thr) (void)pthread_join(thr, NULL);
    ozaki_avx512_trim_workspace();
}

typedef struct {
    void (*fn)(void *);
    void *arg;
    ozaki_blas_ctx_t *scope;
} dual_transient_t;

static void *dual_transient_entry(void *p) {
    dual_transient_t *dt = (dual_transient_t *)p;
    if (dt->scope) ozaki_solver_bind_internal(dt->scope);
    dt->fn(dt->arg);
    if (dt->scope) ozaki_solver_bind_internal(NULL);
    return NULL;
}

static void dispatch_dual_pair(void (*fn)(void *), void *arg0, void *arg1) {
    pthread_once(&g_avx512_fork_once, avx512_reg_atfork);
    pid_t me = getpid();
    ozaki_blas_ctx_t *scope = ozaki_solver_current_internal ? ozaki_solver_current_internal() : NULL;
    if (pthread_mutex_trylock(&g_s1_mu) == 0) {
        if (!g_s1_started || g_s1_pid != me) {
            if (g_s1_started && g_s1_pid != me) {
                pthread_cond_init(&g_s1_cv_go, NULL);
                pthread_cond_init(&g_s1_cv_done, NULL);
            }
            g_s1_busy = 0;
            g_s1_stop = 0;
            g_s1_pid = me;
            if (pthread_create(&g_s1_thr, NULL, s1_helper_main, NULL) == 0) {
                g_s1_started = 1;
            }
        }
        if (g_s1_started && !g_s1_busy && !g_s1_stop) {
            g_s1_fn = fn;
            g_s1_arg = arg1;
            g_s1_scope = scope;
            g_s1_control = _mm_getcsr();
            g_s1_busy = S1_RUNNING;
            pthread_cond_signal(&g_s1_cv_go);
            pthread_mutex_unlock(&g_s1_mu);

            fn(arg0);

            pthread_mutex_lock(&g_s1_mu);
            while (g_s1_busy != S1_DONE) {
                pthread_cond_wait(&g_s1_cv_done, &g_s1_mu);
            }
            g_s1_busy = S1_IDLE;
            g_s1_scope = NULL;
            pthread_mutex_unlock(&g_s1_mu);
            return;
        }
        pthread_mutex_unlock(&g_s1_mu);
    }

    dual_transient_t dt = {fn, arg1, scope};
    pthread_t th;
    if (pthread_create(&th, NULL, dual_transient_entry, &dt) == 0) {
        fn(arg0);
        pthread_join(th, NULL);
    } else {
        fn(arg0);
        fn(arg1);
    }
}

/* =========================================================================
 * AVX-512 In-Register 8x8 Transpose & Packing Primitives
 * ========================================================================= */

static inline void avx512_transpose_8x8(__m512d *r0, __m512d *r1, __m512d *r2, __m512d *r3,
                                        __m512d *r4, __m512d *r5, __m512d *r6, __m512d *r7) {
    __m512d t0 = _mm512_unpacklo_pd(*r0, *r1);
    __m512d t1 = _mm512_unpackhi_pd(*r0, *r1);
    __m512d t2 = _mm512_unpacklo_pd(*r2, *r3);
    __m512d t3 = _mm512_unpackhi_pd(*r2, *r3);
    __m512d t4 = _mm512_unpacklo_pd(*r4, *r5);
    __m512d t5 = _mm512_unpackhi_pd(*r4, *r5);
    __m512d t6 = _mm512_unpacklo_pd(*r6, *r7);
    __m512d t7 = _mm512_unpackhi_pd(*r6, *r7);

    __m512d u0 = _mm512_shuffle_f64x2(t0, t2, 0x88);
    __m512d u2 = _mm512_shuffle_f64x2(t0, t2, 0xDD);
    __m512d u1 = _mm512_shuffle_f64x2(t1, t3, 0x88);
    __m512d u3 = _mm512_shuffle_f64x2(t1, t3, 0xDD);
    __m512d u4 = _mm512_shuffle_f64x2(t4, t6, 0x88);
    __m512d u6 = _mm512_shuffle_f64x2(t4, t6, 0xDD);
    __m512d u5 = _mm512_shuffle_f64x2(t5, t7, 0x88);
    __m512d u7 = _mm512_shuffle_f64x2(t5, t7, 0xDD);

    *r0 = _mm512_shuffle_f64x2(u0, u4, 0x88);
    *r1 = _mm512_shuffle_f64x2(u1, u5, 0x88);
    *r2 = _mm512_shuffle_f64x2(u2, u6, 0x88);
    *r3 = _mm512_shuffle_f64x2(u3, u7, 0x88);
    *r4 = _mm512_shuffle_f64x2(u0, u4, 0xDD);
    *r5 = _mm512_shuffle_f64x2(u1, u5, 0xDD);
    *r6 = _mm512_shuffle_f64x2(u2, u6, 0xDD);
    *r7 = _mm512_shuffle_f64x2(u3, u7, 0xDD);
}

#if OZAKI_ASM_PROFILE == OZAKI_ASM_A
#define fp64_kernel_8x24 avx512_f64_8x24_asm
#define cfp64_kernel_6x16 avx512_c64_6x16_asm
#else
static void fp64_kernel_8x24(const avx512_f64_8x24_args_t *args) {
    __m512d sum[8][3] = {0};
    const double *a = args->a_pack;
    const double *b = args->b_pack;
    for (int64_t k = 0; k < args->k; ++k, a += 8, b += 24) {
        const __m512d b0 = _mm512_loadu_pd(b);
        const __m512d b1 = _mm512_loadu_pd(b + 8);
        const __m512d b2 = _mm512_loadu_pd(b + 16);
#pragma GCC unroll 8
        for (int r = 0; r < 8; ++r) {
            const __m512d ar = _mm512_set1_pd(a[r]);
            sum[r][0] = _mm512_fmadd_pd(ar, b0, sum[r][0]);
            sum[r][1] = _mm512_fmadd_pd(ar, b1, sum[r][1]);
            sum[r][2] = _mm512_fmadd_pd(ar, b2, sum[r][2]);
        }
    }
    if (args->alpha != 1.0) {
        const __m512d alpha = _mm512_set1_pd(args->alpha);
        for (int r = 0; r < 8; ++r) {
            for (int v = 0; v < 3; ++v) sum[r][v] = _mm512_mul_pd(sum[r][v], alpha);
        }
    }
    const int64_t ldc = args->ldc_b / (int64_t)sizeof(double);
    const __m512d beta = _mm512_set1_pd(args->beta);
    const int load_c = (args->flags & 2) != 0;
    if (args->flags & 1) {
#pragma GCC unroll 3
        for (int v = 0; v < 3; ++v) {
            avx512_transpose_8x8(&sum[0][v], &sum[1][v], &sum[2][v], &sum[3][v],
                                &sum[4][v], &sum[5][v], &sum[6][v], &sum[7][v]);
            for (int c = 0; c < 8; ++c) {
                double *dst = args->c + (8 * v + c) * ldc;
                __m512d val = sum[c][v];
                if (load_c) val = _mm512_fmadd_pd(beta, _mm512_loadu_pd(dst), val);
                _mm512_storeu_pd(dst, val);
            }
        }
    } else {
        for (int r = 0; r < 8; ++r) {
            for (int v = 0; v < 3; ++v) {
                double *dst = args->c + r * ldc + 8 * v;
                __m512d val = sum[r][v];
                if (load_c) val = _mm512_fmadd_pd(beta, _mm512_loadu_pd(dst), val);
                _mm512_storeu_pd(dst, val);
            }
        }
    }
}

static void cfp64_kernel_6x16(const avx512_c64_6x16_args_t *args) {
    __m512d real[6][2] = {0}, imag[6][2] = {0};
    for (int64_t k = 0; k < args->k; ++k) {
        const double *a_re = args->a_re_pack + k * 8;
        const double *a_im = args->a_im_pack + k * 8;
        const double *b_re = args->b_re_pack + k * 16;
        const double *b_im = args->b_im_pack + k * 16;
        const __m512d br[2] = {_mm512_loadu_pd(b_re), _mm512_loadu_pd(b_re + 8)};
        const __m512d bi[2] = {_mm512_loadu_pd(b_im), _mm512_loadu_pd(b_im + 8)};
#pragma GCC unroll 6
        for (int r = 0; r < 6; ++r) {
            const __m512d ar = _mm512_set1_pd(a_re[r]);
            const __m512d ai = _mm512_set1_pd(a_im[r]);
            for (int v = 0; v < 2; ++v) {
                real[r][v] = _mm512_fmadd_pd(ar, br[v], real[r][v]);
                imag[r][v] = _mm512_fmadd_pd(ar, bi[v], imag[r][v]);
                real[r][v] = _mm512_fnmadd_pd(ai, bi[v], real[r][v]);
                imag[r][v] = _mm512_fmadd_pd(ai, br[v], imag[r][v]);
            }
        }
    }
    for (int r = 0; r < 6; ++r) {
        for (int v = 0; v < 2; ++v) {
            _mm512_storeu_pd(args->c_re_out + r * 16 + v * 8, real[r][v]);
            _mm512_storeu_pd(args->c_im_out + r * 16 + v * 8, imag[r][v]);
        }
    }
}
#endif

/*
 * Pack a strip A(mr x kc) into Ap[kc][8].
 * If row_contig != 0: A(i, k) = src[i * ld + k] (contiguous along k).
 * If row_contig == 0: A(i, k) = src[k * ld + i] (contiguous along i).
 */
static void pack_strip_m8(size_t mr, size_t kc,
                          const double *src, size_t ld, int row_contig,
                          double * restrict dst) {
    if (!row_contig) {
        if (mr == 8) {
            for (size_t k = 0; k < kc; ++k) {
                __m512d v = _mm512_loadu_pd(src + k * ld);
                _mm512_store_pd(dst + k * 8, v);
            }
        } else {
            __mmask8 mk = (__mmask8)((1u << mr) - 1u);
            for (size_t k = 0; k < kc; ++k) {
                __m512d v = _mm512_maskz_loadu_pd(mk, src + k * ld);
                _mm512_store_pd(dst + k * 8, v);
            }
        }
        return;
    }

    size_t k = 0;
    if (mr == 8) {
        for (; k + 8 <= kc; k += 8) {
            __m512d r0 = _mm512_loadu_pd(src + 0 * ld + k);
            __m512d r1 = _mm512_loadu_pd(src + 1 * ld + k);
            __m512d r2 = _mm512_loadu_pd(src + 2 * ld + k);
            __m512d r3 = _mm512_loadu_pd(src + 3 * ld + k);
            __m512d r4 = _mm512_loadu_pd(src + 4 * ld + k);
            __m512d r5 = _mm512_loadu_pd(src + 5 * ld + k);
            __m512d r6 = _mm512_loadu_pd(src + 6 * ld + k);
            __m512d r7 = _mm512_loadu_pd(src + 7 * ld + k);
            avx512_transpose_8x8(&r0, &r1, &r2, &r3, &r4, &r5, &r6, &r7);
            double *d = dst + k * 8;
            _mm512_store_pd(d +  0, r0);
            _mm512_store_pd(d +  8, r1);
            _mm512_store_pd(d + 16, r2);
            _mm512_store_pd(d + 24, r3);
            _mm512_store_pd(d + 32, r4);
            _mm512_store_pd(d + 40, r5);
            _mm512_store_pd(d + 48, r6);
            _mm512_store_pd(d + 56, r7);
        }
    }
    for (; k < kc; ++k) {
        double *d = dst + k * 8;
        for (size_t i = 0; i < mr; ++i) d[i] = src[i * ld + k];
        for (size_t i = mr; i < 8; ++i) d[i] = 0.0;
    }
}

/*
 * Pack strip A[i : i+mr, pc : pc+kc] of a ColMajor symmetric lower matrix A
 * into Ap[kc][8]. Strictly reads lower triangle (row >= col) ONLY; strict
 * upper triangle (row < col) is NEVER read (NaN-upper safe).
 */
static void pack_strip_m8_sym_lower(size_t i, size_t mr, size_t pc, size_t kc,
                                    const double *A, size_t lda,
                                    double * restrict dst) {
    if (i >= pc + kc) {
        pack_strip_m8(mr, kc, A + pc * lda + i, lda, 0, dst);
        return;
    }
    if (i + mr <= pc) {
        pack_strip_m8(mr, kc, A + i * lda + pc, lda, 1, dst);
        return;
    }
    for (size_t k = 0; k < kc; ++k) {
        size_t col = pc + k;
        double *d = dst + k * 8u;
        for (size_t r = 0; r < mr; ++r) {
            size_t row = i + r;
            d[r] = (row >= col) ? A[col * lda + row] : A[row * lda + col];
        }
        for (size_t r = mr; r < 8u; ++r) d[r] = 0.0;
    }
}

/*
 * Pack a strip B(kc x nr) into Bp[kc][24].
 * If col_contig != 0: B(k, j) = src[k * ld + j] (contiguous along j).
 * If col_contig == 0: B(k, j) = src[j * ld + k] (contiguous along k).
 */
static void pack_strip_n24(size_t kc, size_t nr,
                           const double *src, size_t ld, int col_contig,
                           double * restrict dst) {
    if (col_contig) {
        if (nr == 24) {
            for (size_t k = 0; k < kc; ++k) {
                const double *s = src + k * ld;
                double *d = dst + k * 24;
                _mm512_store_pd(d +  0, _mm512_loadu_pd(s +  0));
                _mm512_store_pd(d +  8, _mm512_loadu_pd(s +  8));
                _mm512_store_pd(d + 16, _mm512_loadu_pd(s + 16));
            }
        } else {
            __mmask8 mk0 = (nr >= 8)  ? 0xFF : (__mmask8)((1u << nr) - 1u);
            __mmask8 mk1 = (nr >= 16) ? 0xFF : (nr > 8  ? (__mmask8)((1u << (nr - 8))  - 1u) : 0);
            __mmask8 mk2 = (nr >= 24) ? 0xFF : (nr > 16 ? (__mmask8)((1u << (nr - 16)) - 1u) : 0);
            for (size_t k = 0; k < kc; ++k) {
                const double *s = src + k * ld;
                double *d = dst + k * 24;
                _mm512_store_pd(d +  0, _mm512_maskz_loadu_pd(mk0, s +  0));
                _mm512_store_pd(d +  8, _mm512_maskz_loadu_pd(mk1, s +  8));
                _mm512_store_pd(d + 16, _mm512_maskz_loadu_pd(mk2, s + 16));
            }
        }
        return;
    }

    size_t k = 0;
    if (nr == 24) {
        for (; k + 8 <= kc; k += 8) {
            double *d = dst + k * 24;
            for (size_t g = 0; g < 3; ++g) {
                const double *sg = src + g * 8 * ld + k;
                __m512d r0 = _mm512_loadu_pd(sg + 0 * ld);
                __m512d r1 = _mm512_loadu_pd(sg + 1 * ld);
                __m512d r2 = _mm512_loadu_pd(sg + 2 * ld);
                __m512d r3 = _mm512_loadu_pd(sg + 3 * ld);
                __m512d r4 = _mm512_loadu_pd(sg + 4 * ld);
                __m512d r5 = _mm512_loadu_pd(sg + 5 * ld);
                __m512d r6 = _mm512_loadu_pd(sg + 6 * ld);
                __m512d r7 = _mm512_loadu_pd(sg + 7 * ld);
                avx512_transpose_8x8(&r0, &r1, &r2, &r3, &r4, &r5, &r6, &r7);
                _mm512_store_pd(d + 0 * 24 + g * 8, r0);
                _mm512_store_pd(d + 1 * 24 + g * 8, r1);
                _mm512_store_pd(d + 2 * 24 + g * 8, r2);
                _mm512_store_pd(d + 3 * 24 + g * 8, r3);
                _mm512_store_pd(d + 4 * 24 + g * 8, r4);
                _mm512_store_pd(d + 5 * 24 + g * 8, r5);
                _mm512_store_pd(d + 6 * 24 + g * 8, r6);
                _mm512_store_pd(d + 7 * 24 + g * 8, r7);
            }
        }
    }
    for (; k < kc; ++k) {
        double *d = dst + k * 24;
        for (size_t j = 0; j < nr; ++j) d[j] = src[j * ld + k];
        for (size_t j = nr; j < 24; ++j) d[j] = 0.0;
    }
}

/* =========================================================================
 * Real FP64 GEMM (Internal Kernel + Persistent-Thread Orchestrator)
 * ========================================================================= */

static inline void edge_store_f64_8x24(int col_major, size_t mr, size_t nr,
                                       const double *tmp, double beta,
                                       double *C, size_t ldc) {
    if (col_major) {
        if (beta == 0.0) {
            for (size_t j = 0; j < nr; ++j)
                for (size_t i = 0; i < mr; ++i)
                    C[j * ldc + i] = tmp[i * 24 + j];
        } else if (beta == 1.0) {
            for (size_t j = 0; j < nr; ++j)
                for (size_t i = 0; i < mr; ++i)
                    C[j * ldc + i] += tmp[i * 24 + j];
        } else {
            for (size_t j = 0; j < nr; ++j)
                for (size_t i = 0; i < mr; ++i)
                    C[j * ldc + i] = tmp[i * 24 + j] + beta * C[j * ldc + i];
        }
    } else {
        if (beta == 0.0) {
            for (size_t i = 0; i < mr; ++i)
                for (size_t j = 0; j < nr; ++j)
                    C[i * ldc + j] = tmp[i * 24 + j];
        } else if (beta == 1.0) {
            for (size_t i = 0; i < mr; ++i)
                for (size_t j = 0; j < nr; ++j)
                    C[i * ldc + j] += tmp[i * 24 + j];
        } else {
            for (size_t i = 0; i < mr; ++i)
                for (size_t j = 0; j < nr; ++j)
                    C[i * ldc + j] = tmp[i * 24 + j] + beta * C[i * ldc + j];
        }
    }
}

static void scale_f64_line(double *p, size_t n, double beta) {
    if (beta == 0.0) {
        memset(p, 0, n * sizeof(double));
    } else {
        __m512d vb = _mm512_set1_pd(beta);
        size_t i = 0;
        for (; i + 8 <= n; i += 8)
            _mm512_storeu_pd(p + i, _mm512_mul_pd(_mm512_loadu_pd(p + i), vb));
        for (; i < n; ++i) p[i] *= beta;
    }
}

/* =========================================================================
 * Complex FP64 ZGEMM (Exact 4M Re/Im Packing + 6x16 ASM Microkernel)
 * ========================================================================= */

static void pack_c64_a_m6(size_t mr, size_t kc,
                          const double *src, size_t ld, int row_contig, int conj,
                          double * restrict d_re, double * restrict d_im) {
    double im_sgn = conj ? -1.0 : 1.0;
    if (!row_contig) {
        for (size_t k = 0; k < kc; ++k) {
            const double *s = src + 2u * k * ld;
            double *rp = d_re + k * 8u;
            double *ip = d_im + k * 8u;
            size_t i = 0;
            for (; i < mr; ++i) {
                rp[i] = s[2u * i + 0];
                ip[i] = s[2u * i + 1] * im_sgn;
            }
            for (; i < 8u; ++i) { rp[i] = 0.0; ip[i] = 0.0; }
        }
    } else {
        for (size_t k = 0; k < kc; ++k) {
            double *rp = d_re + k * 8u;
            double *ip = d_im + k * 8u;
            size_t i = 0;
            for (; i < mr; ++i) {
                const double *s = src + 2u * (i * ld + k);
                rp[i] = s[0];
                ip[i] = s[1] * im_sgn;
            }
            for (; i < 8u; ++i) { rp[i] = 0.0; ip[i] = 0.0; }
        }
    }
}

static void pack_c64_b_n16(size_t kc, size_t nr,
                           const double *src, size_t ld, int col_contig, int conj,
                           double * restrict d_re, double * restrict d_im) {
    double im_sgn = conj ? -1.0 : 1.0;
    if (col_contig) {
        const __m512i idx_re = _mm512_set_epi64(14, 12, 10, 8, 6, 4, 2, 0);
        const __m512i idx_im = _mm512_set_epi64(15, 13, 11, 9, 7, 5, 3, 1);
        const __m512d vneg = _mm512_set1_pd(-0.0);
        for (size_t k = 0; k < kc; ++k) {
            const double *s = src + 2u * k * ld;
            double *rp = d_re + k * 16u;
            double *ip = d_im + k * 16u;
            if (nr == 16) {
                for (size_t g = 0; g < 16; g += 8) {
                    __m512d v0 = _mm512_loadu_pd(s + 2u * g);
                    __m512d v1 = _mm512_loadu_pd(s + 2u * g + 8);
                    __m512d vre = _mm512_permutex2var_pd(v0, idx_re, v1);
                    __m512d vim = _mm512_permutex2var_pd(v0, idx_im, v1);
                    if (conj) vim = _mm512_xor_pd(vim, vneg);
                    _mm512_store_pd(rp + g, vre);
                    _mm512_store_pd(ip + g, vim);
                }
            } else {
                size_t j = 0;
                for (; j < nr; ++j) {
                    rp[j] = s[2u * j + 0];
                    ip[j] = s[2u * j + 1] * im_sgn;
                }
                for (; j < 16u; ++j) { rp[j] = 0.0; ip[j] = 0.0; }
            }
        }
    } else {
        for (size_t k = 0; k < kc; ++k) {
            double *rp = d_re + k * 16u;
            double *ip = d_im + k * 16u;
            size_t j = 0;
            for (; j < nr; ++j) {
                const double *s = src + 2u * (j * ld + k);
                rp[j] = s[0];
                ip[j] = s[1] * im_sgn;
            }
            for (; j < 16u; ++j) { rp[j] = 0.0; ip[j] = 0.0; }
        }
    }
}

static inline void zgemm_store_tile(int col_major, size_t mr, size_t nr,
                                    const double *c_re, const double *c_im,
                                    double alpha_re, double alpha_im,
                                    double beta_re, double beta_im,
                                    double *C, size_t ldc) {
    int beta_zero = (beta_re == 0.0 && beta_im == 0.0);
    int alpha_one = (alpha_re == 1.0 && alpha_im == 0.0);
    int beta_one  = (beta_re == 1.0 && beta_im == 0.0);

    for (size_t i = 0; i < mr; ++i) {
        const double *rr = c_re + i * 16u;
        const double *ri = c_im + i * 16u;
        for (size_t j = 0; j < nr; ++j) {
            double xr = rr[j], xi = ri[j];
            double yr = alpha_one ? xr : (alpha_re * xr - alpha_im * xi);
            double yi = alpha_one ? xi : (alpha_re * xi + alpha_im * xr);
            double *dst = col_major ? (C + 2u * (j * ldc + i)) : (C + 2u * (i * ldc + j));
            if (beta_zero) {
                dst[0] = yr;
                dst[1] = yi;
            } else if (beta_one) {
                dst[0] += yr;
                dst[1] += yi;
            } else {
                double cr = dst[0], ci = dst[1];
                dst[0] = yr + (beta_re * cr - beta_im * ci);
                dst[1] = yi + (beta_re * ci + beta_im * cr);
            }
        }
    }
}

/* Shared panel scheduling for GEMM, symmetric updates, TRSM and panel LU. */
static void choose_2d_grid(int nt, size_t m_panels, size_t n_panels, int *pm_out, int *pn_out) {
    if (nt <= 1 || m_panels == 0 || n_panels == 0) { *pm_out = 1; *pn_out = 1; return; }
    int best_pm = 1, best_pn = nt;
    double best_cost = 1e300;
    uint64_t best_max_tiles = UINT64_MAX;
    uint64_t best_perim = UINT64_MAX;
    uint64_t best_full_perim = UINT64_MAX;
    for (int pm = 1; pm <= nt; ++pm) {
        if (nt % pm != 0) continue;
        int pn = nt / pm;
        if (m_panels < (size_t)pm || n_panels < (size_t)pn) continue;
        uint64_t m_blk = (uint64_t)((m_panels + (size_t)pm - 1u) / (size_t)pm);
        uint64_t n_blk = (uint64_t)((n_panels + (size_t)pn - 1u) / (size_t)pn);
        uint64_t max_tiles = m_blk * n_blk;
        uint64_t perim = m_blk + 3u * n_blk;
        uint64_t full_perim = (uint64_t)pm * m_blk + (uint64_t)pn * n_blk;
        /* Balance load-imbalance (max_tiles) against physical 8x24 L2 working-set aspect ratio */
        double r = (double)m_blk / (double)(3u * n_blk);
        double cost = (double)max_tiles * (1.0 + 0.03 * (r + 1.0 / r));
        if (cost < best_cost ||
            (cost == best_cost &&
             (max_tiles < best_max_tiles ||
              (max_tiles == best_max_tiles &&
               (perim < best_perim || (perim == best_perim && full_perim < best_full_perim)))))) {
            best_cost = cost;
            best_max_tiles = max_tiles;
            best_perim = perim;
            best_full_perim = full_perim;
            best_pm = pm;
            best_pn = pn;
        }
    }
    if (best_max_tiles == UINT64_MAX) { *pm_out = 1; *pn_out = 1; return; }
    *pm_out = best_pm;
    *pn_out = best_pn;
}

typedef struct {
    size_t i0, i1, j0, j1;
} panel_range_t;

typedef enum { GRID_GEMM, GRID_SYRK, GRID_TRSM, GRID_LU } grid_kind_t;

typedef struct {
    int pm, pn;
    size_t tm, tn, bm, bn;
} panel_grid_t;

static inline panel_grid_t begin_panels(grid_kind_t kind, size_t m, size_t n,
                                       int nt, int ltid, _Atomic size_t *next,
                                       fp64_spin_bar_t *bar, uint64_t *sense) {
    panel_grid_t g = {0};
    /* SYRK always steals work to balance the skipped upper triangle. */
    if (kind != GRID_SYRK) choose_2d_grid(nt, m, n, &g.pm, &g.pn);
    if (g.pm * g.pn != nt || m < (size_t)g.pm || n < (size_t)g.pn) {
        g.pm = 0;
        if (ltid == 0) atomic_store_explicit(next, 0u, memory_order_relaxed);
    }
    fp64_spin_bar_wait(bar, sense);
    if (g.pm) return g;

    /* GEMM/SYRK start at 8x4, TRSM at 4x4, LU at 2x2. */
    size_t aspect = (kind == GRID_GEMM || kind == GRID_SYRK) ? 2u : 1u;
    g.tn = kind == GRID_LU ? 2u : 4u;
    g.tm = aspect * g.tn;
    for (;;) {
        g.bm = (m + g.tm - 1u) / g.tm;
        g.bn = (n + g.tn - 1u) / g.tn;
        if (g.bm * g.bn >= (size_t)nt * 2u || (g.tm == 1u && g.tn == 1u)) break;
        if (g.tm >= g.tn * aspect) g.tm >>= 1;
        else g.tn >>= 1;
    }
    return g;
}

/* Static grids return exactly one range per thread. Dynamic grids share next. */
static inline int next_panels(const panel_grid_t *g, size_t m, size_t n,
                              int col_major, int ltid, _Atomic size_t *next,
                              panel_range_t *p) {
    if (g->pm) {
        split_range(m, g->pm, ltid / g->pn, &p->i0, &p->i1);
        split_range(n, g->pn, ltid % g->pn, &p->j0, &p->j1);
        return 1;
    }
    size_t blk = atomic_fetch_add_explicit(next, 1u, memory_order_relaxed);
    if (blk >= g->bm * g->bn) return 0;
    p->i0 = (col_major ? blk % g->bm : blk / g->bn) * g->tm;
    p->j0 = (col_major ? blk / g->bm : blk % g->bn) * g->tn;
    p->i1 = min_sz(p->i0 + g->tm, m);
    p->j1 = min_sz(p->j0 + g->tn, n);
    return 1;
}

typedef struct {
    const double *a, *b;
    double *c;
    size_t m, n, k, ldc;
    int col_major;
    double alpha, beta;
} packed_f64_region_t;

/* Triangular updates keep their own edge store, even on a diagonal 8x24 tile.
 * i0 and j0 locate the region relative to the diagonal. */
static inline void update_packed_f64_tile(const packed_f64_region_t *r,
                                          size_t ip, size_t jp, double *tmp,
                                          int lower, size_t i0, size_t j0) {
    size_t i = ip * 8u, j = jp * 24u;
    size_t mr = min_sz(8u, r->m - i), nr = min_sz(24u, r->n - j);
    if (lower && i0 + i + mr <= j0 + j) return;
    const double *ap = r->a + i * r->k;
    const double *bp = r->b + j * r->k;
    double *cp = r->c + (r->col_major ? j * r->ldc + i : i * r->ldc + j);
    if (mr == 8u && nr == 24u && (!lower || i0 + i >= j0 + j + nr)) {
        avx512_f64_8x24_args_t args = {
            ap, bp, cp, (int64_t)r->k, (int64_t)(r->ldc * sizeof(double)),
            r->alpha, r->beta, r->col_major | (r->beta != 0.0 ? 2 : 0)
        };
        fp64_kernel_8x24(&args);
    } else {
        avx512_f64_8x24_args_t args = {
            ap, bp, tmp, (int64_t)r->k, (int64_t)(24u * sizeof(double)), r->alpha, 0.0, 0
        };
        fp64_kernel_8x24(&args);
        if (!lower) {
            edge_store_f64_8x24(r->col_major, mr, nr, tmp, r->beta, cp, r->ldc);
        } else {
            for (size_t col = 0; col < nr; ++col) {
                for (size_t row = 0; row < mr; ++row) {
                    if (i0 + i + row < j0 + j + col) continue;
                    double v = tmp[row * 24u + col];
                    double *dst = cp + col * r->ldc + row;
                    if (r->beta == 0.0) *dst = v;
                    else if (r->beta == 1.0) *dst += v;
                    else *dst = v + r->beta * (*dst);
                }
            }
        }
    }
}

static inline void update_packed_f64_region(const packed_f64_region_t *r, panel_range_t p,
                                            int row_first, double *tmp) {
    if (row_first) {
        for (size_t ip = p.i0; ip < p.i1; ++ip)
            for (size_t jp = p.j0; jp < p.j1; ++jp)
                update_packed_f64_tile(r, ip, jp, tmp, 0, 0, 0);
    } else {
        for (size_t jp = p.j0; jp < p.j1; ++jp)
            for (size_t ip = p.i0; ip < p.i1; ++ip)
                update_packed_f64_tile(r, ip, jp, tmp, 0, 0, 0);
    }
}

static inline void update_lower_region(const packed_f64_region_t *r, panel_range_t p,
                                       size_t ic, size_t jc, double *tmp) {
    if (ic + p.i1 * 8u <= jc + p.j0 * 24u) return;
    for (size_t jp = p.j0; jp < p.j1; ++jp)
        for (size_t ip = p.i0; ip < p.i1; ++ip)
            update_packed_f64_tile(r, ip, jp, tmp, 1, ic, jc);
}

static void update_trailing_matrix(const packed_f64_region_t *r, grid_kind_t kind,
                                   int nt, int ltid, _Atomic size_t *next,
                                   fp64_spin_bar_t *bar, uint64_t *sense, double *tmp) {
    size_t m = (r->m + 7u) / 8u, n = (r->n + 23u) / 24u;
    panel_grid_t g = begin_panels(kind, m, n, nt, ltid, next, bar, sense);
    panel_range_t p;
    while (next_panels(&g, m, n, 1, ltid, next, &p)) {
        update_packed_f64_region(r, p, 0, tmp);
        if (g.pm) break;
    }
    fp64_spin_bar_wait(bar, sense);
}

/* Real GEMM, lower DSYRK and lower DSYMM share the K/N/M blocking order.
 * Keep the kind constant at each worker entry to specialize the packing loops. */
typedef enum { PRODUCT_D, PRODUCT_Z, PRODUCT_SYRK, PRODUCT_SYMM } product_kind_t;

typedef struct {
    size_t M, N, K;
    const double *A; size_t lda;
    const double *B; size_t ldb;
    double *C; size_t ldc;
    double alpha_re, alpha_im, beta_re, beta_im;
    int col_major, a_row_contig, b_col_contig, a_conj, b_conj;
    size_t row0; /* SYRK uses absolute rows [row0, M) */
} product_t;

typedef struct {
    product_t op;
    double *a_ws, *b_ws;
    size_t mc, nc, kc;
    fp64_spin_bar_t bar;
    _Alignas(64) _Atomic size_t next_blk;
} product_ctx_t;

static void scale_product(const product_t *a, product_kind_t kind, int nt, int ltid) {
    if (a->beta_re == 1.0 && a->beta_im == 0.0) return;
    size_t i0, i1;
    split_range(a->M - a->row0, nt, ltid, &i0, &i1);
    i0 += a->row0;
    i1 += a->row0;
    size_t start = a->col_major ? 0 : i0;
    size_t end = a->col_major ? a->N : i1;
    if (kind == PRODUCT_SYRK) end = i1;
    for (size_t j = start; j < end; ++j) {
        size_t base = a->col_major ? i0 : 0;
        if (kind == PRODUCT_SYRK) base = max_sz(base, j);
        size_t n = a->col_major ? i1 - base : a->N;
        size_t off = j * a->ldc + base;
        scale_f64_line(a->C + off, n, a->beta_re);
    }
}

/* Keep separate static and dynamic call sites for the complex epilogue.
 * Merging them changes ICX contraction and the last bits of the result. */
static void scale_c_z64_range(int col_major, size_t i0, size_t i1, size_t N,
                              double beta_re, double beta_im,
                              double *C, size_t ldc) {
    int beta_zero = (beta_re == 0.0 && beta_im == 0.0);
    if (beta_re == 1.0 && beta_im == 0.0) return;
    if (col_major) {
        size_t mr = i1 - i0;
        for (size_t j = 0; j < N; ++j) {
            double *col = C + 2u * (j * ldc + i0);
            if (beta_zero) {
                memset(col, 0, 2u * mr * sizeof(double));
            } else {
                for (size_t i = 0; i < mr; ++i) {
                    double cr = col[2u * i + 0], ci = col[2u * i + 1];
                    col[2u * i + 0] = beta_re * cr - beta_im * ci;
                    col[2u * i + 1] = beta_re * ci + beta_im * cr;
                }
            }
        }
    } else {
        for (size_t i = i0; i < i1; ++i) {
            double *row = C + 2u * (i * ldc);
            if (beta_zero) {
                memset(row, 0, 2u * N * sizeof(double));
            } else {
                for (size_t j = 0; j < N; ++j) {
                    double cr = row[2u * j + 0], ci = row[2u * j + 1];
                    row[2u * j + 0] = beta_re * cr - beta_im * ci;
                    row[2u * j + 1] = beta_re * ci + beta_im * cr;
                }
            }
        }
    }
}

typedef struct {
    int            col_major;
    int            a_row_contig, a_conj;
    int            b_col_contig, b_conj;
    size_t         M, N, K;
    double         alpha_re, alpha_im;
    const double  *A;
    size_t         lda;
    const double  *B;
    size_t         ldb;
    double         beta_re, beta_im;
    double        *C;
    size_t         ldc;
    double        *a_re_ws, *a_im_ws;
    double        *b_re_ws, *b_im_ws;
    size_t         mc_l3, nc_l3, kc_l3;
    fp64_spin_bar_t bar;
    _Atomic size_t next_blk;
} zgemm_mt_ctx_t;

static inline __attribute__((always_inline)) void update_packed_c64_region(const zgemm_mt_ctx_t *ctx,
                                            size_t ic, size_t jc, size_t mc, size_t nc, size_t kc,
                                            size_t ip_s, size_t ip_e, size_t jp_s, size_t jp_e,
                                            double be_re, double be_im,
                                            double *c_re_tile, double *c_im_tile) {
    for (size_t jp = jp_s; jp < jp_e; ++jp) {
        size_t j = jc + jp * 16u;
        size_t nr = min_sz(16u, jc + nc - j);
        const double *bre = ctx->b_re_ws + jp * kc * 16u;
        const double *bim = ctx->b_im_ws + jp * kc * 16u;

        for (size_t ip = ip_s; ip < ip_e; ++ip) {
            size_t i = ic + ip * 6u;
            size_t mr = min_sz(6u, ic + mc - i);
            avx512_c64_6x16_args_t args = {
                ctx->a_re_ws + ip * kc * 8u,
                ctx->a_im_ws + ip * kc * 8u,
                bre, bim, c_re_tile, c_im_tile, (int64_t)kc
            };
            cfp64_kernel_6x16(&args);
            double *c_ptr = ctx->col_major
                ? (ctx->C + 2u * (j * ctx->ldc + i))
                : (ctx->C + 2u * (i * ctx->ldc + j));
            zgemm_store_tile(ctx->col_major, mr, nr, c_re_tile, c_im_tile,
                             ctx->alpha_re, ctx->alpha_im, be_re, be_im, c_ptr, ctx->ldc);
        }
    }
}

static void zgemm_mt_worker(ozaki_amx_plan_t *plan, int tid, void *raw_ctx) {
    zgemm_mt_ctx_t *ctx = (zgemm_mt_ctx_t *)raw_ctx;
    int nt = plan ? plan_active_nt(plan) : 1;
    int ltid = tid;
    uint64_t sense = 0;

    const size_t M = ctx->M, N = ctx->N, K = ctx->K;
    if (K == 0 || (ctx->alpha_re == 0.0 && ctx->alpha_im == 0.0)) {
        size_t i0, i1;
        split_range(M, nt, ltid, &i0, &i1);
        scale_c_z64_range(ctx->col_major, i0, i1, N, ctx->beta_re, ctx->beta_im, ctx->C, ctx->ldc);
        return;
    }

    const size_t MC = ctx->mc_l3, NC = ctx->nc_l3, KC = ctx->kc_l3;
    double c_re_tile[6 * 16] __attribute__((aligned(64)));
    double c_im_tile[6 * 16] __attribute__((aligned(64)));

    for (size_t pc = 0; pc < K; pc += KC) {
        size_t kc = min_sz(KC, K - pc);
        double be_re = (pc == 0) ? ctx->beta_re : 1.0;
        double be_im = (pc == 0) ? ctx->beta_im : 0.0;

        for (size_t jc = 0; jc < N; jc += NC) {
            size_t nc = min_sz(NC, N - jc);
            size_t n_panels = (nc + 15u) / 16u;

            size_t jp0, jp1;
            split_range(n_panels, nt, ltid, &jp0, &jp1);
            for (size_t jp = jp0; jp < jp1; ++jp) {
                size_t j = jc + jp * 16u;
                size_t nr = min_sz(16u, jc + nc - j);
                const double *b_ptr = ctx->b_col_contig
                    ? (ctx->B + 2u * (pc * ctx->ldb + j))
                    : (ctx->B + 2u * (j * ctx->ldb + pc));
                pack_c64_b_n16(kc, nr, b_ptr, ctx->ldb, ctx->b_col_contig, ctx->b_conj,
                               ctx->b_re_ws + jp * kc * 16u,
                               ctx->b_im_ws + jp * kc * 16u);
            }

            for (size_t ic = 0; ic < M; ic += MC) {
                size_t mc = min_sz(MC, M - ic);
                size_t m_panels = (mc + 5u) / 6u;

                size_t ip0, ip1;
                split_range(m_panels, nt, ltid, &ip0, &ip1);
                for (size_t ip = ip0; ip < ip1; ++ip) {
                    size_t i = ic + ip * 6u;
                    size_t mr = min_sz(6u, ic + mc - i);
                    const double *a_ptr = ctx->a_row_contig
                        ? (ctx->A + 2u * (i * ctx->lda + pc))
                        : (ctx->A + 2u * (pc * ctx->lda + i));
                    pack_c64_a_m6(mr, kc, a_ptr, ctx->lda, ctx->a_row_contig, ctx->a_conj,
                                  ctx->a_re_ws + ip * kc * 8u,
                                  ctx->a_im_ws + ip * kc * 8u);
                }

                int pm = 1, pn = 1;
                choose_2d_grid(nt, m_panels, n_panels, &pm, &pn);
                int use_static = (pm * pn == nt && m_panels >= (size_t)pm && n_panels >= (size_t)pn);
                if (!use_static && ltid == 0) {
                    atomic_store_explicit(&ctx->next_blk, 0u, memory_order_relaxed);
                }
                fp64_spin_bar_wait(&ctx->bar, &sense);

                if (use_static) {
                    int tm_id = ltid / pn;
                    int tn_id = ltid % pn;
                    size_t ip_s, ip_e, jp_s, jp_e;
                    split_range(m_panels, pm, tm_id, &ip_s, &ip_e);
                    split_range(n_panels, pn, tn_id, &jp_s, &jp_e);

                    update_packed_c64_region(ctx, ic, jc, mc, nc, kc, ip_s, ip_e, jp_s, jp_e,
                                             be_re, be_im, c_re_tile, c_im_tile);
                } else {
                    size_t tm = 8, tn = 4;
                    while (((m_panels + tm - 1u) / tm) * ((n_panels + tn - 1u) / tn) < (size_t)nt * 2u &&
                           (tm > 1u || tn > 1u)) {
                        if (tm >= tn * 2u && tm > 1u) tm >>= 1;
                        else if (tn > 1u) tn >>= 1;
                        else if (tm > 1u) tm >>= 1;
                    }
                    size_t bm = (m_panels + tm - 1u) / tm;
                    size_t bn = (n_panels + tn - 1u) / tn;
                    size_t total_blks = bm * bn;

                    for (;;) {
                        size_t blk = atomic_fetch_add_explicit(&ctx->next_blk, 1u, memory_order_relaxed);
                        if (blk >= total_blks) break;

                        size_t bi = ctx->col_major ? (blk % bm) : (blk / bn);
                        size_t bj = ctx->col_major ? (blk / bm) : (blk % bn);
                        size_t ip_s = bi * tm, ip_e = min_sz(ip_s + tm, m_panels);
                        size_t jp_s = bj * tn, jp_e = min_sz(jp_s + tn, n_panels);

                        update_packed_c64_region(ctx, ic, jc, mc, nc, kc, ip_s, ip_e, jp_s, jp_e,
                                                 be_re, be_im, c_re_tile, c_im_tile);
                    }
                }
                fp64_spin_bar_wait(&ctx->bar, &sense);
            }
        }
    }
}

static inline __attribute__((always_inline)) void product_blocks(product_ctx_t *ctx,
        int nt, int ltid, product_kind_t kind, int tiny) {
    const product_t *a = &ctx->op;
    if (a->K == 0 || (a->alpha_re == 0.0 && a->alpha_im == 0.0)) {
        scale_product(a, kind, nt, ltid);
        return;
    }
    const int lower = kind == PRODUCT_SYRK;
    const int symm = kind == PRODUCT_SYMM;
    const int dbl_a = (kind == PRODUCT_D || kind == PRODUCT_SYMM);
    const size_t MR = 8u, NR = 24u;
    const size_t MC = ctx->mc, NC = ctx->nc, KC = ctx->kc;
    _Alignas(64) double tmp[8 * 24];
    uint64_t sense = 0;
    size_t a_offset = 0;
    for (size_t pc = 0; pc < a->K; pc += KC) {
        size_t kc = min_sz(KC, a->K - pc);
        double beta = pc ? 1.0 : a->beta_re;
        for (size_t jc = 0; jc < a->N; jc += NC) {
            size_t nc = min_sz(NC, a->N - jc);
            size_t n = (nc + NR - 1u) / NR;
            /* Static DGEMM/DSYMM retains the previous A half but reuses B here. */
            if (!tiny && dbl_a && (pc || jc)) fp64_spin_bar_wait(&ctx->bar, &sense);
            size_t jp0, jp1;
            split_range(n, nt, ltid, &jp0, &jp1);
            for (size_t jp = jp0; jp < jp1; ++jp) {
                size_t j = jc + jp * NR, nr = min_sz(NR, jc + nc - j);
                size_t off = a->b_col_contig ? pc * a->ldb + j : j * a->ldb + pc;
                size_t dst = jp * kc * NR;
                pack_strip_n24(kc, nr, a->B + off, a->ldb, a->b_col_contig, ctx->b_ws + dst);
            }

            size_t first = a->row0;
            if (lower) {
                if (tiny) first = max_sz(first, jc / MC * MC);
                else if (first + MC <= jc) first += (jc - first) / MC * MC;
            }
            for (size_t ic = first; ic < a->M; ic += MC) {
                size_t mc = min_sz(MC, a->M - ic);
                if (lower && ic + mc <= jc) continue;
                size_t m = (mc + MR - 1u) / MR;
                double *aw = ctx->a_ws + a_offset;
                if (!tiny && dbl_a) a_offset = MC * KC - a_offset;
                size_t ip0, ip1;
                split_range(m, nt, ltid, &ip0, &ip1);
                for (size_t ip = ip0; ip < ip1; ++ip) {
                    size_t i = ic + ip * MR, mr = min_sz(MR, ic + mc - i);
                    size_t dst = ip * kc * 8u;
                    if (symm) {
                        pack_strip_m8_sym_lower(i, mr, pc, kc, a->A, a->lda, aw + dst);
                    } else {
                        size_t off = a->a_row_contig ? i * a->lda + pc : pc * a->lda + i;
                        pack_strip_m8(mr, kc, a->A + off, a->lda, a->a_row_contig, aw + dst);
                    }
                }

                panel_grid_t g = { .pm = 1, .pn = 1 };
                if (!tiny) g = begin_panels(lower ? GRID_SYRK : GRID_GEMM, m, n, nt, ltid,
                                            &ctx->next_blk, &ctx->bar, &sense);
                panel_range_t p;
                double *c = a->C + (a->col_major ? jc * a->ldc + ic : ic * a->ldc + jc);
                packed_f64_region_t r = {aw, ctx->b_ws, c, mc, nc, kc, a->ldc,
                                         a->col_major, a->alpha_re, beta};
                while (next_panels(&g, m, n, a->col_major, ltid, &ctx->next_blk, &p)) {
                    if (lower) update_lower_region(&r, p, ic, jc, tmp);
                    else update_packed_f64_region(&r, p, !tiny && g.pm && !a->col_major, tmp);
                    if (g.pm) break;
                }
                /* Only static double-buffered DGEMM/DSYMM may overlap the next A pack. */
                if (!tiny && (!dbl_a || !g.pm)) fp64_spin_bar_wait(&ctx->bar, &sense);
            }
        }
    }
}

static void dgemm_mt_worker(ozaki_amx_plan_t *plan, int tid, void *raw) {
    int nt = plan ? plan_active_nt(plan) : 1;
    product_blocks(raw, nt, tid, PRODUCT_D, 0);
}

static void dsyrk_mt_worker(ozaki_amx_plan_t *plan, int tid, void *raw) {
    int nt = plan_active_nt(plan);
    product_blocks(raw, nt, tid, PRODUCT_SYRK, 0);
}

static void dsymm_mt_worker(ozaki_amx_plan_t *plan, int tid, void *raw) {
    int nt = plan ? plan_active_nt(plan) : 1;
    product_blocks(raw, nt, tid, PRODUCT_SYMM, 0);
}

/* Stack buffers for small real products and subproblems in TRSM / POTF2. */
static __attribute__((noinline)) void serial_product(const product_t *a, product_kind_t kind) {
    enum { MC = 64, NC = 48, KC = 128 };
    _Alignas(64) double ap[MC * KC], bp[KC * NC];
    product_ctx_t ctx = { .op = *a, .mc = MC, .nc = NC, .kc = KC, .a_ws = ap, .b_ws = bp };
    if (kind == PRODUCT_SYRK) product_blocks(&ctx, 1, 0, PRODUCT_SYRK, 1);
    else if (kind == PRODUCT_SYMM) product_blocks(&ctx, 1, 0, PRODUCT_SYMM, 1);
    else product_blocks(&ctx, 1, 0, PRODUCT_D, 1);
}

static inline size_t padded_dim(size_t n, size_t tile) {
    return (n + tile - 1u) / tile * tile;
}

static inline int valid_product_args(const product_t *a) {
    int multiply = a->K && (a->alpha_re != 0.0 || a->alpha_im != 0.0);
    if (!a->C || a->ldc < (a->col_major ? a->M : a->N)) return 0;
    if (multiply && (!a->A || !a->B || a->lda < (a->a_row_contig ? a->K : a->M) ||
                     a->ldb < (a->b_col_contig ? a->N : a->K))) return 0;
    return 1;
}

static int run_product(ozaki_amx_plan_t *plan, const product_t *a, product_kind_t kind) {
    int z = kind == PRODUCT_Z, lower = kind == PRODUCT_SYRK;
    int multiply = a->K && (a->alpha_re != 0.0 || a->alpha_im != 0.0);
    if (!valid_product_args(a)) return -1;

    int nt = plan ? plan_active_nt(plan) : 1;
    double flops = lower ? (double)(a->M * a->M - a->row0 * a->row0) * (double)a->K
                         : (z ? 8.0 : 2.0) * (double)(a->M - a->row0) * (double)a->N * (double)a->K;
    int small = multiply && flops < (z ? 4.0e5 : 2.0e5);
    if (!z && (small || (lower && nt <= 1))) {
        serial_product(a, kind);
        return 0;
    }

    int serial = nt <= 1 || (z && small);
    size_t mc_cap = serial ? 192u : ((nt >= 16 && (a->M - a->row0) >= 1024u) ? 1024u : 384u);
    size_t nc_cap = serial ? 384u : 4128u;
    if (z) {
        mc_cap = serial ? 144u : 384u;
        nc_cap = serial ? 256u : 2064u;
    } else if (lower) {
        mc_cap = 1024u;
        nc_cap = 1536u;
    }

    size_t kc = min_sz(max_sz(a->K, 1u), 256u);
    size_t mc = min_sz(padded_dim(a->M - a->row0, z ? 6u : 8u), mc_cap);
    size_t nc = min_sz(padded_dim(a->N, z ? 16u : 24u), nc_cap);
    /* Each plane holds whole 8-double vectors. DGEMM/DSYMM alternates two A
     * planes, ZGEMM has separate real/imaginary planes, SYRK uses one. */
    size_t ap = (z ? mc / 6u * 8u : mc) * kc;
    size_t bp = nc * kc;
    size_t b_start = lower ? ap : 2u * ap;
    size_t bytes = (b_start + (z ? 2u : 1u) * bp) * sizeof(double);
    int slot = -1;
    void *ws = NULL;
    if (multiply) {
        if (acquire_ws_buf(plan, bytes, &ws, &slot) != 0) return -1;
    }
    double *aw = ws, *bw = ws ? aw + b_start : NULL;
    if (z) {
        zgemm_mt_ctx_t ctx = {
            .col_major = a->col_major, .a_row_contig = a->a_row_contig, .a_conj = a->a_conj,
            .b_col_contig = a->b_col_contig, .b_conj = a->b_conj,
            .M = a->M, .N = a->N, .K = a->K, .alpha_re = a->alpha_re, .alpha_im = a->alpha_im,
            .A = a->A, .lda = a->lda, .B = a->B, .ldb = a->ldb, .beta_re = a->beta_re,
            .beta_im = a->beta_im, .C = a->C, .ldc = a->ldc,
            .a_re_ws = aw, .b_re_ws = bw, .a_im_ws = ws ? aw + ap : NULL, .b_im_ws = ws ? bw + bp : NULL,
            .mc_l3 = mc, .nc_l3 = nc, .kc_l3 = kc
        };
        fp64_spin_bar_init(&ctx.bar, serial ? 1 : nt);
        if (serial) zgemm_mt_worker(NULL, 0, &ctx);
        else ozaki_amx_plan_run(plan, zgemm_mt_worker, &ctx);
    } else {
        product_ctx_t ctx = { .op = *a, .mc = mc, .nc = nc, .kc = kc, .a_ws = aw, .b_ws = bw };
        fp64_spin_bar_init(&ctx.bar, serial ? 1 : nt);
        if (serial) {
            if (kind == PRODUCT_SYMM) dsymm_mt_worker(NULL, 0, &ctx);
            else dgemm_mt_worker(NULL, 0, &ctx);
        } else {
            ozaki_amx_plan_run(plan, lower ? dsyrk_mt_worker
                                           : (kind == PRODUCT_SYMM ? dsymm_mt_worker : dgemm_mt_worker),
                               &ctx);
        }
    }
    if (ws) release_ws_buf(ws, slot);
    return 0;
}

static size_t aligned_split(size_t total, size_t split, size_t gran) {
    split = max_sz(gran, split / gran * gran);
    return split >= total ? total - gran : split;
}

static size_t split_by_threads(size_t total, size_t gran, ozaki_amx_plan_t *p0, ozaki_amx_plan_t *p1) {
    int nt0 = plan_active_nt(p0), nt1 = plan_active_nt(p1);
    size_t split = (size_t)(((double)total * (double)nt0) / (double)(nt0 + nt1));
    return aligned_split(total, split, gran);
}

typedef struct {
    ozaki_amx_plan_t *plan;
    product_t op;
    product_kind_t kind;
    int rc;
} product_job_t;

static void product_tramp(void *raw) {
    product_job_t *job = raw;
    job->rc = run_product(job->plan, &job->op, job->kind);
}

static int dispatch_gemm(ozaki_amx_plan_t *plan0, ozaki_amx_plan_t *plan1, product_kind_t kind,
                         int layout, int transa, int transb, product_t a) {
    int z = kind == PRODUCT_Z;
    int ta = z ? norm_trans_complex(transa) : norm_trans_real(transa);
    int tb = z ? norm_trans_complex(transb) : norm_trans_real(transb);
    if ((layout != OZAKI_ROW_MAJOR && layout != OZAKI_COL_MAJOR) || ta < 0 || tb < 0) return -1;
    if (!a.M || !a.N) return 0;
    if (!a.C) return -1;
    a.col_major = layout == OZAKI_COL_MAJOR;
    a.a_row_contig = a.col_major ? ta != 0 : ta == 0;
    a.b_col_contig = a.col_major ? tb != 0 : tb == 0;
    a.a_conj = ta == 2;
    a.b_conj = tb == 2;
    if (!valid_product_args(&a)) return -1;

    int split_rows = !a.col_major || (!z && a.M >= 4u * a.N && a.M >= 192u);
    size_t dim = split_rows ? a.M : a.N;
    if (!plan1 || !plan0 || dim < (z ? 64u : 96u) ||
        (z ? 8.0 : 2.0) * (double)a.M * (double)a.N * (double)a.K < 1.0e8)
        return run_product(plan0 ? plan0 : plan1, &a, kind);
    size_t stride = z ? 2u : 1u;
    product_job_t left = {plan0, a, kind, 0}, right = {plan1, a, kind, 0};
    if (split_rows) {
        size_t m = split_by_threads(a.M, z ? 6u : 8u, plan0, plan1);
        left.op.M = m;
        right.op.M -= m;
        if (a.A) right.op.A += stride * m * (a.a_row_contig ? a.lda : 1u);
        right.op.C += stride * m * (a.col_major ? 1u : a.ldc);
    } else {
        size_t n = split_by_threads(a.N, z ? 16u : 24u, plan0, plan1);
        left.op.N = n;
        right.op.N -= n;
        if (a.B) right.op.B += stride * n * (a.b_col_contig ? 1u : a.ldb);
        right.op.C += stride * n * a.ldc;
    }
    dispatch_dual_pair(product_tramp, &left, &right);
    return left.rc ? left.rc : right.rc;
}

int ozaki_avx512_dgemm_plan(ozaki_amx_plan_t *plan,
                            int layout, int transa, int transb,
                            size_t M, size_t N, size_t K,
                            double alpha,
                            const double *A, size_t lda,
                            const double *B, size_t ldb,
                            double beta,
                            double *C, size_t ldc) {
    return ozaki_avx512_dgemm_dual(plan, NULL, layout, transa, transb, M, N, K,
                                   alpha, A, lda, B, ldb, beta, C, ldc);
}

int ozaki_avx512_dgemm_dual(ozaki_amx_plan_t *plan0, ozaki_amx_plan_t *plan1,
                            int layout, int transa, int transb,
                            size_t M, size_t N, size_t K,
                            double alpha,
                            const double *A, size_t lda,
                            const double *B, size_t ldb,
                            double beta,
                            double *C, size_t ldc) {
    product_t a = { .M = M, .N = N, .K = K, .A = A, .lda = lda, .B = B, .ldb = ldb,
                    .C = C, .ldc = ldc, .alpha_re = alpha, .beta_re = beta };
    return dispatch_gemm(plan0, plan1, PRODUCT_D, layout, transa, transb, a);
}

int ozaki_avx512_zgemm_plan(ozaki_amx_plan_t *plan,
                            int layout, int transa, int transb,
                            size_t M, size_t N, size_t K,
                            double alpha_re, double alpha_im,
                            const void *A, size_t lda,
                            const void *B, size_t ldb,
                            double beta_re, double beta_im,
                            void *C, size_t ldc) {
    return ozaki_avx512_zgemm_dual(plan, NULL, layout, transa, transb, M, N, K,
                                   alpha_re, alpha_im, A, lda, B, ldb, beta_re, beta_im, C, ldc);
}

int ozaki_avx512_zgemm_dual(ozaki_amx_plan_t *plan0, ozaki_amx_plan_t *plan1,
                            int layout, int transa, int transb,
                            size_t M, size_t N, size_t K,
                            double alpha_re, double alpha_im,
                            const void *A, size_t lda,
                            const void *B, size_t ldb,
                            double beta_re, double beta_im,
                            void *C, size_t ldc) {
    product_t a = { .M = M, .N = N, .K = K, .A = A, .lda = lda, .B = B, .ldb = ldb,
                    .C = C, .ldc = ldc, .alpha_re = alpha_re, .alpha_im = alpha_im,
                    .beta_re = beta_re, .beta_im = beta_im };
    return dispatch_gemm(plan0, plan1, PRODUCT_Z, layout, transa, transb, a);
}

#include "native/trsm.inc"
/* =========================================================================
 * Symmetric Rank-K Update (Lower Triangle ONLY, NaN-Upper Safe)
 * ========================================================================= */

int ozaki_avx512_dsyrk_lower_plan(ozaki_amx_plan_t *plan,
                                  int trans,
                                  size_t N, size_t K,
                                  double alpha,
                                  const double *A, size_t lda,
                                  double beta,
                                  double *C, size_t ldc) {
    return ozaki_avx512_dsyrk_lower_dual(plan, NULL, trans, N, K, alpha, A, lda, beta, C, ldc);
}

int ozaki_avx512_dsyrk_lower_dual(ozaki_amx_plan_t *plan0,
                                  ozaki_amx_plan_t *plan1,
                                  int trans,
                                  size_t N, size_t K,
                                  double alpha,
                                  const double *A, size_t lda,
                                  double beta,
                                  double *C, size_t ldc) {
    int t = norm_trans_real(trans);
    if (t < 0) return -1;
    if (!N) return 0;
    product_t a = {
        .M = N, .N = N, .K = K, .A = A, .lda = lda, .B = A, .ldb = lda,
        .C = C, .ldc = ldc, .alpha_re = alpha, .beta_re = beta,
        .col_major = 1, .a_row_contig = t, .b_col_contig = !t
    };
    if (!valid_product_args(&a)) return -1;
    if (!plan0 || !plan1 || (double)N * (double)N * (double)K < 1.0e8 || N < 192u)
        return run_product(plan0 ? plan0 : plan1, &a, PRODUCT_SYRK);

    int nt0 = plan_active_nt(plan0), nt1 = plan_active_nt(plan1);
    double frac0 = (double)nt0 / (double)(nt0 + nt1);
    size_t split_row = (size_t)llround((double)N * sqrt(frac0));
    split_row = aligned_split(N, split_row, 64u);
    product_job_t left = {plan0, a, PRODUCT_SYRK, 0}, right = {plan1, a, PRODUCT_SYRK, 0};
    left.op.M = left.op.N = split_row;
    right.op.row0 = split_row;
    dispatch_dual_pair(product_tramp, &left, &right);
    return left.rc ? left.rc : right.rc;
}

/* =========================================================================
 * Symmetric Matrix-Matrix Multiply (Left, Lower ONLY, NaN-Upper Safe)
 * ========================================================================= */

int ozaki_avx512_dsymm_lower_plan(ozaki_amx_plan_t *plan,
                                  size_t M, size_t N,
                                  double alpha,
                                  const double *A, size_t lda,
                                  const double *B, size_t ldb,
                                  double beta,
                                  double *C, size_t ldc) {
    return ozaki_avx512_dsymm_lower_dual(plan, NULL, M, N, alpha, A, lda, B, ldb, beta, C, ldc);
}

int ozaki_avx512_dsymm_lower_dual(ozaki_amx_plan_t *plan0,
                                  ozaki_amx_plan_t *plan1,
                                  size_t M, size_t N,
                                  double alpha,
                                  const double *A, size_t lda,
                                  const double *B, size_t ldb,
                                  double beta,
                                  double *C, size_t ldc) {
    if (!M || !N) return 0;
    if (!C || ldc < M) return -1;
    if (alpha != 0.0 && (!A || !B || lda < M || ldb < M)) return -1;
    product_t a = {
        .M = M, .N = N, .K = M, .A = A, .lda = lda, .B = B, .ldb = ldb,
        .C = C, .ldc = ldc, .alpha_re = alpha, .beta_re = beta,
        .col_major = 1, .a_row_contig = 0, .b_col_contig = 0, .row0 = 0
    };
    int split_rows = (M >= 4u * N && M >= 192u);
    size_t dim = split_rows ? M : N;
    if (!plan0 || !plan1 || dim < 96u || 2.0 * (double)M * (double)N * (double)M < 1.0e8) {
        return run_product(plan0 ? plan0 : plan1, &a, PRODUCT_SYMM);
    }
    product_job_t left = {plan0, a, PRODUCT_SYMM, 0}, right = {plan1, a, PRODUCT_SYMM, 0};
    if (split_rows) {
        size_t m = split_by_threads(M, 8u, plan0, plan1);
        left.op.M = m;
        right.op.row0 = m;
    } else {
        size_t n = split_by_threads(N, 24u, plan0, plan1);
        left.op.N = n;
        right.op.N -= n;
        if (a.B) right.op.B += n * a.ldb;
        right.op.C += n * a.ldc;
    }
    dispatch_dual_pair(product_tramp, &left, &right);
    return left.rc ? left.rc : right.rc;
}

#include "native/matvec.inc"
#include "native/panels.inc"
#include "native/trsv.inc"
