#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include "ozaki_bf16_amx.h"
#include "ozaki_util.h"
#include "ozaki_amx.h"

#include <cpuid.h>
#include <immintrin.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>
#ifdef _OPENMP
#include <omp.h>
#endif
#ifdef __linux__
#include <sched.h>
#include <sys/mman.h>
#endif

/* KC=1536 accumulates up to 1536 K-steps in AMX FP32 tiles before a single
 * read/write pass over C while keeping the MC=512 packed working set
 * (1.50 MiB right + 96 KiB left = 1.59 MiB) inside each core's 2 MiB L2. */
enum { TILE_MN = 16, TILE_K = 32, TILE_STRIDE = 64, STEP_MN = 32,
       MC = 512, NC = 512, KC = 1536, BF16_POOL_SLOTS = 4, BF16_MAX_TEAM = 256 };

#define BF16_POOL_MAX_BYTES ((size_t)512u << 20)

typedef struct { _Alignas(64) uint16_t data[TILE_MN][TILE_K]; } left_tile;
typedef struct { _Alignas(64) uint32_t data[TILE_K / 2][TILE_MN]; } right_tile;
typedef struct { _Alignas(64) float data[TILE_MN][TILE_MN]; } accum_tile;

typedef struct { void *ptr; size_t cap; int in_use; } bf16_pool_slot_t;
typedef struct { void *ptr; size_t cap; int slot; } bf16_scratch_t;

static pthread_mutex_t g_bf16_pool_mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_once_t g_bf16_fork_once = PTHREAD_ONCE_INIT;
static bf16_pool_slot_t g_bf16_pool[BF16_POOL_SLOTS];

static void bf16_team_shutdown_locked(void);
static void bf16_team_after_fork_child(void);
static pthread_mutex_t g_bf16_team_mu = PTHREAD_MUTEX_INITIALIZER;

#if defined(__ELF__)
extern void ozaki_blas_set_extra_trim_hook(void (*fn)(void), size_t (*bytes)(void)) __attribute__((weak));
extern int ozaki_solver_charge_internal(size_t) __attribute__((weak));
extern void ozaki_solver_uncharge_internal(size_t) __attribute__((weak));
#endif

void ozaki_bf16_trim_pool(void) {
    void *to_free[BF16_POOL_SLOTS];
    int nfree = 0;
    pthread_mutex_lock(&g_bf16_pool_mu);
    for (int i = 0; i < BF16_POOL_SLOTS; ++i) {
        if (!g_bf16_pool[i].in_use && g_bf16_pool[i].ptr) {
            to_free[nfree++] = g_bf16_pool[i].ptr;
            g_bf16_pool[i].ptr = NULL;
            g_bf16_pool[i].cap = 0;
        }
    }
    pthread_mutex_unlock(&g_bf16_pool_mu);
    for (int i = 0; i < nfree; ++i) free(to_free[i]);
}

size_t ozaki_bf16_pool_bytes(void) {
    size_t total = 0;
    pthread_mutex_lock(&g_bf16_pool_mu);
    for (int i = 0; i < BF16_POOL_SLOTS; ++i) {
        if (g_bf16_pool[i].ptr) total += g_bf16_pool[i].cap;
    }
    pthread_mutex_unlock(&g_bf16_pool_mu);
    return total;
}

static void bf16_pool_prefork(void) {
    pthread_mutex_lock(&g_bf16_team_mu);
    pthread_mutex_lock(&g_bf16_pool_mu);
}
static void bf16_pool_postfork_parent(void) {
    pthread_mutex_unlock(&g_bf16_pool_mu);
    pthread_mutex_unlock(&g_bf16_team_mu);
}
static void bf16_pool_after_fork_child(void) {
    g_bf16_pool_mu = (pthread_mutex_t)PTHREAD_MUTEX_INITIALIZER;
    for (int i = 0; i < BF16_POOL_SLOTS; ++i) g_bf16_pool[i].in_use = 0;
    bf16_team_after_fork_child();
}
static void bf16_pool_reg_atfork(void) {
    (void)pthread_atfork(bf16_pool_prefork, bf16_pool_postfork_parent,
                         bf16_pool_after_fork_child);
#if defined(__ELF__)
    if (ozaki_blas_set_extra_trim_hook)
        ozaki_blas_set_extra_trim_hook(ozaki_bf16_trim_pool, ozaki_bf16_pool_bytes);
#endif
}

__attribute__((constructor)) static void bf16_pool_init(void) {
    pthread_once(&g_bf16_fork_once, bf16_pool_reg_atfork);
}

static size_t bf16_rounded_size(size_t bytes) {
    const size_t huge = (size_t)2u << 20;
    const size_t gran = (bytes >= huge) ? huge : 64u;
    if (bytes > SIZE_MAX - (gran - 1u)) return 0;
    return bytes ? ((bytes + gran - 1u) / gran) * gran : 64u;
}

static void *bf16_alloc_buf(size_t cap) {
    const size_t huge = (size_t)2u << 20;
    const size_t gran = cap >= huge ? huge : 64u;
    void *p = aligned_alloc(gran, cap);
    if (!p && gran > 64u) p = aligned_alloc(64u, cap);
    if (!p) return NULL;
#if defined(__linux__) && defined(MADV_HUGEPAGE)
    if (cap >= huge) (void)madvise(p, cap, MADV_HUGEPAGE);
#endif
    return p;
}

static int bf16_scratch_acquire(size_t bytes, bf16_scratch_t *out) {
    pthread_once(&g_bf16_fork_once, bf16_pool_reg_atfork);
    size_t cap = bf16_rounded_size(bytes);
    if (!cap) return -1;
#if defined(__ELF__)
    if (ozaki_solver_charge_internal) {
        int bounded = ozaki_solver_charge_internal(cap);
        if (bounded < 0) return -1;
        if (bounded) {
            out->ptr = bf16_alloc_buf(cap);
            out->cap = cap;
            if (!out->ptr) { ozaki_solver_uncharge_internal(cap); return -1; }
            out->slot = -2;
            return 0;
        }
    }
#endif
    int best = -1, slot = -1;
    void *old_ptr = NULL;

    pthread_mutex_lock(&g_bf16_pool_mu);
    for (int i = 0; i < BF16_POOL_SLOTS; ++i) {
        if (g_bf16_pool[i].in_use) continue;
        if (g_bf16_pool[i].ptr && g_bf16_pool[i].cap >= bytes) {
            if (best < 0 || g_bf16_pool[i].cap < g_bf16_pool[best].cap) best = i;
        } else if (slot < 0 || (!g_bf16_pool[i].ptr && g_bf16_pool[slot].ptr) ||
                   (g_bf16_pool[i].ptr && g_bf16_pool[slot].ptr &&
                    g_bf16_pool[i].cap < g_bf16_pool[slot].cap)) {
            slot = i;
        }
    }
    if (best >= 0) {
        g_bf16_pool[best].in_use = 1;
        out->ptr = g_bf16_pool[best].ptr;
        out->cap = g_bf16_pool[best].cap;
        out->slot = best;
        pthread_mutex_unlock(&g_bf16_pool_mu);
        return 0;
    }
    if (slot >= 0) {
        old_ptr = g_bf16_pool[slot].ptr;
        g_bf16_pool[slot].ptr = NULL;
        g_bf16_pool[slot].cap = 0;
        g_bf16_pool[slot].in_use = 1;
    }
    pthread_mutex_unlock(&g_bf16_pool_mu);

    free(old_ptr);
    void *p = bf16_alloc_buf(cap);
    if (!p) {
        if (slot >= 0) {
            pthread_mutex_lock(&g_bf16_pool_mu);
            g_bf16_pool[slot].in_use = 0;
            pthread_mutex_unlock(&g_bf16_pool_mu);
        }
        out->ptr = NULL;
        out->cap = 0;
        out->slot = -1;
        return -1;
    }
    if (slot >= 0) {
        pthread_mutex_lock(&g_bf16_pool_mu);
        g_bf16_pool[slot].ptr = p;
        g_bf16_pool[slot].cap = cap;
        pthread_mutex_unlock(&g_bf16_pool_mu);
    }
    out->ptr = p;
    out->cap = cap;
    out->slot = slot;
    return 0;
}

static void bf16_scratch_release(bf16_scratch_t *s) {
    if (!s || !s->ptr) return;
    void *to_free = s->ptr;
    if (s->slot >= 0) {
        pthread_mutex_lock(&g_bf16_pool_mu);
        size_t total_cached = 0;
        for (int i = 0; i < BF16_POOL_SLOTS; ++i) {
            if (i != s->slot) total_cached += g_bf16_pool[i].cap;
        }
        if (total_cached <= BF16_POOL_MAX_BYTES &&
            s->cap <= BF16_POOL_MAX_BYTES - total_cached) to_free = NULL;
        g_bf16_pool[s->slot] = (bf16_pool_slot_t){
            .ptr = to_free ? NULL : s->ptr, .cap = to_free ? 0 : s->cap
        };
        pthread_mutex_unlock(&g_bf16_pool_mu);
    }
    free(to_free);
#if defined(__ELF__)
    if (s->slot == -2) ozaki_solver_uncharge_internal(s->cap);
#endif
    s->ptr = NULL;
    s->cap = 0;
    s->slot = -1;
}

__attribute__((destructor)) static void bf16_pool_destroy(void) {
#if defined(__ELF__)
    if (ozaki_blas_set_extra_trim_hook)
        ozaki_blas_set_extra_trim_hook(NULL, NULL);
#endif
    pthread_mutex_lock(&g_bf16_team_mu);
    bf16_team_shutdown_locked();
    pthread_mutex_unlock(&g_bf16_team_mu);
    ozaki_bf16_trim_pool();
}

static inline size_t isqrt_u64(size_t x) {
    size_t r = 0, bit = (size_t)1u << 62;
    while (bit > x) bit >>= 2;
    while (bit != 0) {
        if (x >= r + bit) { x -= r + bit; r = (r >> 1) + bit; }
        else r >>= 1;
        bit >>= 2;
    }
    return r;
}

static const _Alignas(64) struct {
    uint8_t palette, start_row, reserved[14];
    uint16_t col_bytes[16];
    uint8_t rows[16];
} tilecfg = {
    .palette = 1,
    .col_bytes = {64, 64, 64, 64, 64, 64, 64, 64},
    .rows = {16, 16, 16, 16, 16, 16, 16, 16}
};

static inline int blocks(int extent, int width) { return 1 + (extent - 1) / width; }
static inline __mmask16 row_mask(int count) { return (__mmask16)((1u << count) - 1u); }

#ifndef __AVX512BF16__
static inline __m256i cvt_f32x16_bf16(__m512 v) {
    __m512i u = _mm512_castps_si512(v);
    __mmask16 is_nan = _mm512_cmpgt_epu32_mask(
        _mm512_and_si512(u, _mm512_set1_epi32(0x7FFFFFFF)),
        _mm512_set1_epi32(0x7F800000));
    __m512i lsb = _mm512_and_si512(_mm512_srli_epi32(u, 16), _mm512_set1_epi32(1));
    __m512i rounded = _mm512_srli_epi32(
        _mm512_add_epi32(u, _mm512_add_epi32(_mm512_set1_epi32(0x00007FFF), lsb)), 16);
    __m512i nan_val = _mm512_or_si512(_mm512_srli_epi32(u, 16), _mm512_set1_epi32(0x0040));
    return _mm512_cvtepi32_epi16(_mm512_mask_blend_epi32(is_nan, rounded, nan_val));
}
#endif

/* Converts two 16-float vectors into 32 BF16 lanes: lo -> [0..15], hi -> [16..31]. */
static inline __m512i cvt_f32x32_bf16(__m512 lo, __m512 hi) {
#ifdef __AVX512BF16__
    return (__m512i)_mm512_cvtne2ps_pbh(hi, lo);
#else
    return _mm512_inserti64x4(_mm512_castsi256_si512(cvt_f32x16_bf16(lo)),
                              cvt_f32x16_bf16(hi), 1);
#endif
}

/* Transposes 16x32 BF16 columns a[0..15] (lo256=col k, hi256=col k+16) into
 * left_tile (row-major 16x32). When rt != NULL, also emits right_tile (VNNI
 * 16x16 uint32) directly from Stage-1 t0[] registers (zero extra loads/converts). */
static inline __attribute__((always_inline)) void transpose_16x32_bf16(
    left_tile *lt, right_tile *rt, const __m512i a[16]) {
    __m512i t0[16], t1[16], t2[16];
    for (int p = 0; p < 8; ++p) {
        t0[2 * p]     = _mm512_unpacklo_epi16(a[2 * p], a[2 * p + 1]);
        t0[2 * p + 1] = _mm512_unpackhi_epi16(a[2 * p], a[2 * p + 1]);
    }
    if (rt) {
        const __m512i r_lo = _mm512_setr_epi64(0, 1, 8, 9, 2, 3, 10, 11);
        const __m512i r_hi = _mm512_setr_epi64(4, 5, 12, 13, 6, 7, 14, 15);
        for (int p = 0; p < 8; ++p) {
            _mm512_store_si512(rt->data[p],
                               _mm512_permutex2var_epi64(t0[2 * p], r_lo, t0[2 * p + 1]));
            _mm512_store_si512(rt->data[p + 8],
                               _mm512_permutex2var_epi64(t0[2 * p], r_hi, t0[2 * p + 1]));
        }
    }
    for (int q = 0; q < 4; ++q) {
        t1[4 * q]     = _mm512_unpacklo_epi32(t0[4 * q],     t0[4 * q + 2]);
        t1[4 * q + 1] = _mm512_unpackhi_epi32(t0[4 * q],     t0[4 * q + 2]);
        t1[4 * q + 2] = _mm512_unpacklo_epi32(t0[4 * q + 1], t0[4 * q + 3]);
        t1[4 * q + 3] = _mm512_unpackhi_epi32(t0[4 * q + 1], t0[4 * q + 3]);
    }
    for (int u = 0; u < 2; ++u) {
        for (int v = 0; v < 4; ++v) {
            t2[8 * u + 2 * v]     = _mm512_unpacklo_epi64(t1[8 * u + v], t1[8 * u + 4 + v]);
            t2[8 * u + 2 * v + 1] = _mm512_unpackhi_epi64(t1[8 * u + v], t1[8 * u + 4 + v]);
        }
    }
    const __m512i idx_lo = _mm512_setr_epi64(0, 1, 8, 9, 4, 5, 12, 13);
    const __m512i idx_hi = _mm512_setr_epi64(2, 3, 10, 11, 6, 7, 14, 15);
    for (int r = 0; r < 8; ++r) {
        _mm512_store_si512(lt->data[r],
                           _mm512_permutex2var_epi64(t2[r], idx_lo, t2[r + 8]));
        _mm512_store_si512(lt->data[r + 8],
                           _mm512_permutex2var_epi64(t2[r], idx_hi, t2[r + 8]));
    }
}

/* C^T -= op(B)^T * A^T lets AMX and the epilogue use contiguous C rows. */
static void pack_left_u16(left_tile *lt, right_tile *rt, const uint16_t *B, int ldb,
                          int trans_b, int cols, int depth) {
    if (trans_b) {
        const __mmask16 cmask = row_mask(cols);
        __m512i a[16];
        for (int k = 0; k < 16; ++k) {
            __m256i lo = k < depth
                ? _mm256_maskz_loadu_epi16(cmask, B + (size_t)k * ldb)
                : _mm256_setzero_si256();
            __m256i hi = k + 16 < depth
                ? _mm256_maskz_loadu_epi16(cmask, B + (size_t)(k + 16) * ldb)
                : _mm256_setzero_si256();
            a[k] = _mm512_inserti64x4(_mm512_castsi256_si512(lo), hi, 1);
        }
        transpose_16x32_bf16(lt, rt, a);
    } else {
        const __mmask32 dmask = (depth >= TILE_K) ? (__mmask32)0xffffffffu
                                                  : (__mmask32)((1u << depth) - 1u);
        for (int j = 0; j < cols; ++j) {
            _mm512_store_si512(lt->data[j],
                               _mm512_maskz_loadu_epi16(dmask, B + (size_t)j * ldb));
        }
        for (int j = cols; j < TILE_MN; ++j) {
            _mm512_store_si512(lt->data[j], _mm512_setzero_si512());
        }
    }
}

static void pack_left_f32(left_tile *lt, right_tile *rt, const float *B, int ldb,
                          int trans_b, int cols, int depth) {
    if (trans_b) {
        const __mmask16 cmask = row_mask(cols);
        __m512i a[16];
        for (int k = 0; k < 16; ++k) {
            __m512 lo = k < depth
                ? _mm512_maskz_loadu_ps(cmask, B + (size_t)k * ldb)
                : _mm512_setzero_ps();
            __m512 hi = k + 16 < depth
                ? _mm512_maskz_loadu_ps(cmask, B + (size_t)(k + 16) * ldb)
                : _mm512_setzero_ps();
            a[k] = cvt_f32x32_bf16(lo, hi);
        }
        transpose_16x32_bf16(lt, rt, a);
    } else {
        const __mmask16 m_lo = row_mask(min_int(depth, TILE_MN));
        const __mmask16 m_hi = depth > TILE_MN ? row_mask(depth - TILE_MN) : (__mmask16)0;
        for (int j = 0; j < cols; ++j) {
            const float *src = B + (size_t)j * ldb;
            __m512 lo = _mm512_maskz_loadu_ps(m_lo, src);
            __m512 hi = m_hi ? _mm512_maskz_loadu_ps(m_hi, src + TILE_MN) : _mm512_setzero_ps();
            _mm512_store_si512(lt->data[j], cvt_f32x32_bf16(lo, hi));
        }
        for (int j = cols; j < TILE_MN; ++j) {
            _mm512_store_si512(lt->data[j], _mm512_setzero_si512());
        }
    }
}

static void pack_right_u16(right_tile *tile, const uint16_t *A, int lda,
                           int rows, int depth) {
    const __mmask16 mask = row_mask(rows);
    const int pairs = blocks(depth, 2);
    for (int p = 0; p < pairs; ++p) {
        const uint16_t *src = A + (size_t)(2 * p) * lda;
        __m256i even = _mm256_maskz_loadu_epi16(mask, src);
        __m256i odd = 2 * p + 1 < depth ? _mm256_maskz_loadu_epi16(mask, src + lda)
                                       : _mm256_setzero_si256();
        __m512i low = _mm512_cvtepu16_epi32(even);
        __m512i high = _mm512_slli_epi32(_mm512_cvtepu16_epi32(odd), 16);
        _mm512_store_si512(tile->data[p], _mm512_or_si512(low, high));
    }
    memset(tile->data + pairs, 0, (size_t)(TILE_K / 2 - pairs) * TILE_STRIDE);
}

static void pack_right_f32(right_tile *tile, const float *A, int lda,
                           int rows, int depth) {
    static const _Alignas(64) uint16_t vnni_tbl[32] = {
        0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23,
        8, 24, 9, 25, 10, 26, 11, 27, 12, 28, 13, 29, 14, 30, 15, 31
    };
    const __mmask16 mask = row_mask(rows);
    const int pairs = blocks(depth, 2);
    const __m512i vnni_idx = _mm512_load_si512(vnni_tbl);
    for (int p = 0; p < pairs; ++p) {
        const float *src = A + (size_t)(2 * p) * lda;
        __m512 even = _mm512_maskz_loadu_ps(mask, src);
        __m512 odd = 2 * p + 1 < depth ? _mm512_maskz_loadu_ps(mask, src + lda)
                                       : _mm512_setzero_ps();
        __m512i bh = cvt_f32x32_bf16(even, odd);
        _mm512_store_si512(tile->data[p], _mm512_permutexvar_epi16(vnni_idx, bh));
    }
    memset(tile->data + pairs, 0, (size_t)(TILE_K / 2 - pairs) * TILE_STRIDE);
}

static inline void subtract_tile(const accum_tile *product, float *C, int ldc,
                                 int rows, int cols, int lower_diag) {
    const __mmask16 base_mask = row_mask(rows);
    for (int j = 0; j < cols; ++j) {
        const __mmask16 mask = lower_diag ? (__mmask16)(base_mask & ~((1u << j) - 1u))
                                          : base_mask;
        float *dst = C + (size_t)j * ldc;
        __m512 c = _mm512_maskz_loadu_ps(mask, dst);
        __m512 p = _mm512_load_ps(product->data[j]);
        _mm512_mask_storeu_ps(dst, mask, _mm512_maskz_sub_ps(mask, c, p));
    }
}

static void update_2x2(const left_tile *left, const right_tile *right, int k_tiles,
                       float *C, int ldc, int rows, int cols, int lower_diag) {
    accum_tile product[4];
    _tile_zero(0);
    _tile_zero(1);
    _tile_zero(2);
    _tile_zero(3);

    /* Three-tile preload. Replace each operand after its final use so the
     * next K step starts with TMM4, TMM5 and TMM6 already loaded. */
    _tile_loadd(4, left[0].data, TILE_STRIDE);
    _tile_stream_loadd(6, right[0].data, TILE_STRIDE);
    _tile_loadd(5, left[1].data, TILE_STRIDE);
    for (int k = 1; k < k_tiles; ++k) {
        _tile_stream_loadd(7, right[1].data, TILE_STRIDE);
        _tile_dpbf16ps(0, 4, 6);
        _tile_dpbf16ps(2, 5, 6);
        _tile_stream_loadd(6, right[2].data, TILE_STRIDE);
        _tile_dpbf16ps(1, 4, 7);
        _tile_loadd(4, left[2].data, TILE_STRIDE);
        _tile_dpbf16ps(3, 5, 7);
        _tile_loadd(5, left[3].data, TILE_STRIDE);
        left += 2;
        right += 2;
    }
    _tile_stream_loadd(7, right[1].data, TILE_STRIDE);
    _tile_dpbf16ps(0, 4, 6);
    _tile_dpbf16ps(2, 5, 6);
    _tile_dpbf16ps(1, 4, 7);
    _tile_dpbf16ps(3, 5, 7);

    const int r0 = min_int(rows, TILE_MN);
    const int c0 = min_int(cols, TILE_MN);
    _tile_stored(0, product[0].data, TILE_STRIDE);
    subtract_tile(&product[0], C, ldc, r0, c0, lower_diag);
    if (rows > TILE_MN) {
        _tile_stored(1, product[1].data, TILE_STRIDE);
        subtract_tile(&product[1], C + TILE_MN, ldc, rows - TILE_MN, c0, 0);
    }
    if (cols > TILE_MN) {
        float *C1 = C + (size_t)TILE_MN * ldc;
        if (!lower_diag) {
            _tile_stored(2, product[2].data, TILE_STRIDE);
            subtract_tile(&product[2], C1, ldc, r0, cols - TILE_MN, 0);
        }
        if (rows > TILE_MN) {
            _tile_stored(3, product[3].data, TILE_STRIDE);
            subtract_tile(&product[3], C1 + TILE_MN, ldc, rows - TILE_MN,
                          cols - TILE_MN, lower_diag);
        }
    }
}

static inline void run_macroblock(const left_tile *left, const right_tile *right,
                                  size_t pack_stride, int k_tiles, float *C, int ldc,
                                  int M, int N, int ic, int jc, int mc, int nc,
                                  int reverse_j, int lower_tri) {
    const int nj = blocks(min_int(N - jc, nc), STEP_MN);
    const int ni = blocks(min_int(M - ic, mc), STEP_MN);
    /* Serpentine right-operand reuse within each 512x512 macroblock. */
    for (int jstep = 0; jstep < nj; ++jstep) {
        const int j = jc + (reverse_j ? nj - 1 - jstep : jstep) * STEP_MN;
        const left_tile *lp = left + (size_t)(j / STEP_MN) * pack_stride;
        for (int istep = 0; istep < ni; ++istep) {
            const int i = ic + ((jstep & 1) ? ni - 1 - istep : istep) * STEP_MN;
            if (lower_tri && i < j) continue;
            const right_tile *rp = right + (size_t)(i / STEP_MN) * pack_stride;
            update_2x2(lp, rp, k_tiles, C + (size_t)j * ldc + i, ldc,
                       min_int(M - i, STEP_MN), min_int(N - j, STEP_MN),
                       lower_tri && i == j);
        }
    }
}

static int fits_matrix(int rows, int cols, int ld, size_t elem_bytes) {
    size_t extent = (size_t)(cols - 1) * (size_t)ld + (size_t)rows;
    return ld >= rows && extent <= (size_t)PTRDIFF_MAX / elem_bytes;
}

typedef struct {
    int nt;
    _Alignas(64) _Atomic int arrived;
    _Alignas(64) _Atomic uint64_t gen;
} bf16_bar_t;

static inline void bf16_bar_wait(bf16_bar_t *b, uint64_t *sense) {
    if (!b || b->nt <= 1) return;
    uint64_t cur = *sense + 1u;
    *sense = cur;
    if (atomic_fetch_add_explicit(&b->arrived, 1, memory_order_acq_rel) + 1 == b->nt) {
        atomic_store_explicit(&b->arrived, 0, memory_order_relaxed);
        atomic_store_explicit(&b->gen, cur, memory_order_release);
        return;
    }
    while (atomic_load_explicit(&b->gen, memory_order_acquire) != cur) {
#if defined(__x86_64__) || defined(__i386__)
        __builtin_ia32_pause();
#endif
    }
}

typedef struct {
    int M, N, K, lda, ldb, ldc;
    int mt, nt_blk, mc, nc, imacros;
    int is_f32, is_trans_b, lower_tri, sym_pack;
    size_t offdiag_jobs, jobs;
    const void *A, *B;
    float *C;
    left_tile *left;
    right_tile *right;
    bf16_bar_t *bar;
    _Atomic size_t *next_job;
} bf16_job_t;

static void bf16_worker_exec(const bf16_job_t *job, int tid, int nthreads, int use_omp) {
    const uint16_t *A_u16 = (const uint16_t *)job->A, *B_u16 = (const uint16_t *)job->B;
    const float *A_f32 = (const float *)job->A, *B_f32 = (const float *)job->B;
    uint64_t sense = 0;

    _tile_loadconfig(&tilecfg);
    for (int k0 = 0; k0 < job->K;) {
        const int kb = min_int(job->K - k0, KC);
        const int k_tiles = blocks(kb, TILE_K);
        const size_t pack_stride = (size_t)2 * k_tiles;

        if (job->sym_pack) {
            int t0 = (int)((int64_t)job->mt * tid / nthreads);
            int t1 = (int)((int64_t)job->mt * (tid + 1) / nthreads);
            for (int t = t0; t < t1; ++t) {
                left_tile *lpack = job->left + (size_t)t * pack_stride;
                right_tile *rpack = job->right + (size_t)t * pack_stride;
                for (int k = 0; k < k_tiles; ++k) {
                    int kp = k0 + k * TILE_K;
                    int depth = min_int(TILE_K, k0 + kb - kp);
                    for (int half = 0; half < 2; ++half) {
                        int idx = t * STEP_MN + half * TILE_MN;
                        left_tile *ldst = lpack + 2 * k + half;
                        right_tile *rdst = rpack + 2 * k + half;
                        if (idx < job->M) {
                            int cnt = min_int(job->M - idx, TILE_MN);
                            if (job->is_f32)
                                pack_left_f32(ldst, rdst, A_f32 + (size_t)kp * job->lda + idx,
                                              job->lda, 1, cnt, depth);
                            else
                                pack_left_u16(ldst, rdst, A_u16 + (size_t)kp * job->lda + idx,
                                              job->lda, 1, cnt, depth);
                        } else {
                            memset(ldst, 0, sizeof(*ldst));
                            memset(rdst, 0, sizeof(*rdst));
                        }
                    }
                }
            }
        } else {
            int jt0 = (int)((int64_t)job->nt_blk * tid / nthreads);
            int jt1 = (int)((int64_t)job->nt_blk * (tid + 1) / nthreads);
            for (int jt = jt0; jt < jt1; ++jt) {
                left_tile *pack = job->left + (size_t)jt * pack_stride;
                for (int k = 0; k < k_tiles; ++k) {
                    int kp = k0 + k * TILE_K;
                    int depth = min_int(TILE_K, k0 + kb - kp);
                    for (int half = 0; half < 2; ++half) {
                        int j = jt * STEP_MN + half * TILE_MN;
                        left_tile *dst = pack + 2 * k + half;
                        if (j < job->N) {
                            int cnt = min_int(job->N - j, TILE_MN);
                            size_t off = job->is_trans_b ? (size_t)kp * job->ldb + j
                                                         : (size_t)j * job->ldb + kp;
                            if (job->is_f32)
                                pack_left_f32(dst, NULL, B_f32 + off, job->ldb, job->is_trans_b, cnt, depth);
                            else
                                pack_left_u16(dst, NULL, B_u16 + off, job->ldb, job->is_trans_b, cnt, depth);
                        } else {
                            memset(dst, 0, sizeof(*dst));
                        }
                    }
                }
            }
            int it0 = (int)((int64_t)job->mt * tid / nthreads);
            int it1 = (int)((int64_t)job->mt * (tid + 1) / nthreads);
            for (int it = it0; it < it1; ++it) {
                right_tile *pack = job->right + (size_t)it * pack_stride;
                for (int k = 0; k < k_tiles; ++k) {
                    int kp = k0 + k * TILE_K;
                    int depth = min_int(TILE_K, k0 + kb - kp);
                    for (int half = 0; half < 2; ++half) {
                        int i = it * STEP_MN + half * TILE_MN;
                        right_tile *dst = pack + 2 * k + half;
                        if (i < job->M) {
                            int cnt = min_int(job->M - i, TILE_MN);
                            size_t off = (size_t)kp * job->lda + i;
                            if (job->is_f32) pack_right_f32(dst, A_f32 + off, job->lda, cnt, depth);
                            else             pack_right_u16(dst, A_u16 + off, job->lda, cnt, depth);
                        } else {
                            memset(dst, 0, sizeof(*dst));
                        }
                    }
                }
            }
        }
        if (tid == 0 && job->lower_tri) atomic_store_explicit(job->next_job, 0u, memory_order_relaxed);
        if (use_omp) {
#ifdef _OPENMP
            #pragma omp barrier
#endif
        } else if (nthreads > 1) {
            bf16_bar_wait(job->bar, &sense);
        }

        const int reverse_j = ((job->K - 1 - k0) / KC) & 1;
        if (job->lower_tri) {
            for (;;) {
                size_t j_idx = atomic_fetch_add_explicit(job->next_job, 1u, memory_order_relaxed);
                if (j_idx >= job->jobs) break;
                int bi, bj;
                if (j_idx < job->offdiag_jobs) {
                    const size_t u = job->offdiag_jobs - 1u - j_idx;
                    const size_t m = (isqrt_u64(8u * u + 1u) - 1u) / 2u;
                    const size_t rem_u = u - m * (m + 1u) / 2u;
                    bj = (job->imacros - 2) - (int)m;
                    bi = bj + 1 + (int)(m - rem_u);
                } else {
                    bi = bj = (int)(j_idx - job->offdiag_jobs);
                }
                run_macroblock(job->left, job->right, pack_stride, k_tiles, job->C, job->ldc,
                               job->M, job->N, bi * job->mc, bj * job->nc, job->mc, job->nc, reverse_j, 1);
            }
        } else {
            size_t j0 = (job->jobs * (size_t)tid) / (size_t)nthreads;
            size_t j1 = (job->jobs * (size_t)(tid + 1)) / (size_t)nthreads;
            for (size_t j_idx = j0; j_idx < j1; ++j_idx) {
                const int bj = (int)(j_idx / (size_t)job->imacros);
                const int bi = (int)(j_idx % (size_t)job->imacros);
                run_macroblock(job->left, job->right, pack_stride, k_tiles, job->C, job->ldc,
                               job->M, job->N, bi * job->mc, bj * job->nc, job->mc, job->nc, reverse_j, 0);
            }
        }
        k0 += kb;
        if (k0 < job->K) {
            if (use_omp) {
#ifdef _OPENMP
                #pragma omp barrier
#endif
            } else if (nthreads > 1) {
                bf16_bar_wait(job->bar, &sense);
            }
        }
    }
    _tile_release();
}

typedef struct {
    pthread_mutex_t   mu;
    pthread_cond_t    cv_work;
    pthread_cond_t    cv_done;
    pthread_t         threads[BF16_MAX_TEAM];
    int               cpus[BF16_MAX_TEAM];
    int               count;
    uint64_t          epoch;
    int               done_count;
    int               shutdown;
    unsigned          mxcsr;
    const bf16_job_t *job;
} bf16_team_t;

typedef struct { bf16_team_t *team; int tid; int cpu; } bf16_worker_arg_t;

static bf16_team_t g_bf16_team = {
    .mu = PTHREAD_MUTEX_INITIALIZER,
    .cv_work = PTHREAD_COND_INITIALIZER,
    .cv_done = PTHREAD_COND_INITIALIZER,
};

static void bf16_pin_current_cpu(int cpu) {
#ifdef __linux__
    if (cpu >= 0 && cpu < CPU_SETSIZE) {
        cpu_set_t set;
        CPU_ZERO(&set);
        CPU_SET(cpu, &set);
        (void)sched_setaffinity(0, sizeof(set), &set);
    }
#else
    (void)cpu;
#endif
}

static void *bf16_team_worker(void *raw) {
    bf16_worker_arg_t arg = *(bf16_worker_arg_t *)raw;
    free(raw);
    bf16_pin_current_cpu(arg.cpu);
    bf16_team_t *t = arg.team;
    uint64_t my_epoch = 0;
    for (;;) {
        pthread_mutex_lock(&t->mu);
        while (t->epoch == my_epoch && !t->shutdown)
            pthread_cond_wait(&t->cv_work, &t->mu);
        if (t->shutdown) {
            pthread_mutex_unlock(&t->mu);
            break;
        }
        my_epoch = t->epoch;
        const bf16_job_t *job = t->job;
        int nt = t->count;
        unsigned mxcsr = t->mxcsr;
        pthread_mutex_unlock(&t->mu);

        _mm_setcsr(mxcsr);
        bf16_worker_exec(job, arg.tid, nt, 0);

        pthread_mutex_lock(&t->mu);
        if (++t->done_count == nt - 1) pthread_cond_signal(&t->cv_done);
        pthread_mutex_unlock(&t->mu);
    }
    return NULL;
}

static void bf16_team_shutdown_locked(void) {
    bf16_team_t *t = &g_bf16_team;
    if (t->count <= 1) { t->count = 0; return; }
    pthread_mutex_lock(&t->mu);
    t->shutdown = 1;
    pthread_cond_broadcast(&t->cv_work);
    pthread_mutex_unlock(&t->mu);
    for (int i = 1; i < t->count; ++i) (void)pthread_join(t->threads[i], NULL);
    t->count = 0;
    t->shutdown = 0;
    t->epoch = 0;
    t->done_count = 0;
    t->job = NULL;
}

static void bf16_team_after_fork_child(void) {
    g_bf16_team_mu = (pthread_mutex_t)PTHREAD_MUTEX_INITIALIZER;
    memset(&g_bf16_team, 0, sizeof(g_bf16_team));
    pthread_mutex_init(&g_bf16_team.mu, NULL);
    pthread_cond_init(&g_bf16_team.cv_work, NULL);
    pthread_cond_init(&g_bf16_team.cv_done, NULL);
}

static int bf16_team_run(const bf16_job_t *job, int nthreads, const int *cpu_ids) {
    pthread_once(&g_bf16_fork_once, bf16_pool_reg_atfork);
    pthread_mutex_lock(&g_bf16_team_mu);
    bf16_team_t *t = &g_bf16_team;

    if (t->count != nthreads ||
        (nthreads > 1 && memcmp(t->cpus + 1, cpu_ids + 1, (size_t)(nthreads - 1) * sizeof(int)) != 0)) {
        bf16_team_shutdown_locked();
        t->shutdown = 0;
        t->epoch = 0;
        t->cpus[0] = cpu_ids[0];
        int spawned = 1;
        for (int i = 1; i < nthreads; ++i) {
            bf16_worker_arg_t *arg = (bf16_worker_arg_t *)malloc(sizeof(*arg));
            if (!arg) break;
            arg->team = t; arg->tid = i; arg->cpu = cpu_ids[i];
            t->cpus[i] = cpu_ids[i];
            if (pthread_create(&t->threads[i], NULL, bf16_team_worker, arg) != 0) {
                free(arg);
                break;
            }
            spawned = i + 1;
        }
        t->count = spawned;
        if (spawned != nthreads) {
            bf16_team_shutdown_locked();
            pthread_mutex_unlock(&g_bf16_team_mu);
            return -1;
        }
    }

#ifdef __linux__
    cpu_set_t orig_set;
    int have_orig = (sched_getaffinity(0, sizeof(orig_set), &orig_set) == 0);
    bf16_pin_current_cpu(cpu_ids[0]);
#endif
    if (nthreads > 1) {
        unsigned caller_mxcsr = _mm_getcsr();
        pthread_mutex_lock(&t->mu);
        t->job = job;
        t->mxcsr = caller_mxcsr;
        t->done_count = 0;
        t->epoch++;
        pthread_cond_broadcast(&t->cv_work);
        pthread_mutex_unlock(&t->mu);
    }

    bf16_worker_exec(job, 0, nthreads, 0);

    if (nthreads > 1) {
        pthread_mutex_lock(&t->mu);
        while (t->done_count < nthreads - 1) pthread_cond_wait(&t->cv_done, &t->mu);
        t->job = NULL;
        pthread_mutex_unlock(&t->mu);
    }
#ifdef __linux__
    if (have_orig) (void)sched_setaffinity(0, sizeof(orig_set), &orig_set);
#endif
    pthread_mutex_unlock(&g_bf16_team_mu);
    return 0;
}

static int bf16_update_impl(int trans_b, int M, int N, int K,
                            const void *A, int lda, const void *B, int ldb,
                            int is_f32, float *C, int ldc, int nthreads,
                            const int *cpu_ids) {
    if (trans_b < 0 || trans_b > 2 || (trans_b == 2 && M != N) ||
        M < 0 || N < 0 || K < 0 || nthreads < 1) return -1;
    if (!M || !N || !K) return 0;
    if (cpu_ids && nthreads > BF16_MAX_TEAM) nthreads = BF16_MAX_TEAM;
#ifndef _OPENMP
    if (!cpu_ids) nthreads = 1;
#endif
    const int lower_tri = (trans_b == 2);
    const int is_trans_b = (trans_b != 0);
    const size_t elem_bytes = is_f32 ? sizeof(float) : sizeof(uint16_t);
    if (!A || !B || !C || !fits_matrix(M, K, lda, elem_bytes) ||
        !fits_matrix(is_trans_b ? N : K, is_trans_b ? K : N, ldb, elem_bytes) ||
        !fits_matrix(M, N, ldc, sizeof(*C))) return -1;

    unsigned eax, ebx, ecx, edx;
    const unsigned amx = (1u << 22) | (1u << 24); /* AMX_BF16 | AMX_TILE */
    if (!__get_cpuid_count(7, 0, &eax, &ebx, &ecx, &edx) || (edx & amx) != amx ||
        ozaki_amx_request_perm() != 0) return -1;

    const int mt = blocks(M, STEP_MN);
    const int nt = blocks(N, STEP_MN);
    const int max_k_tiles = blocks(min_int(K, KC), TILE_K);
    const size_t left_bytes = (size_t)nt * 2u * (size_t)max_k_tiles * sizeof(left_tile);
    const size_t right_bytes = (size_t)mt * 2u * (size_t)max_k_tiles * sizeof(right_tile);
    const size_t pad_bytes = 192u; /* 3 cache lines break power-of-2 L1d/L2 set aliasing */
    if (left_bytes > SIZE_MAX - pad_bytes ||
        left_bytes + pad_bytes > SIZE_MAX - right_bytes) return -1;

    bf16_scratch_t scratch = {NULL, 0, -1};
    if (bf16_scratch_acquire(left_bytes + pad_bytes + right_bytes, &scratch) != 0) return -1;
    left_tile *left = (left_tile *)scratch.ptr;
    right_tile *right = (right_tile *)((char *)scratch.ptr + left_bytes + pad_bytes);

    int mc = MC, nc = NC;
    if (lower_tri) {
        const size_t target_jobs = (size_t)nthreads * 4u;
        while (mc > STEP_MN) {
            size_t im = (size_t)blocks(M, mc);
            if (im * (im + 1u) / 2u >= target_jobs) break;
            mc /= 2;
            nc = mc;
        }
    } else {
        while ((size_t)blocks(M, mc) * (size_t)blocks(N, nc) < (size_t)nthreads) {
            if (mc > STEP_MN && (min_int(M, mc) >= min_int(N, nc) || nc == STEP_MN)) mc /= 2;
            else if (nc > STEP_MN) nc /= 2;
            else break;
        }
    }
    const int imacros = blocks(M, mc), jmacros = blocks(N, nc);
    const size_t offdiag_jobs = lower_tri ? (size_t)imacros * (size_t)(imacros - 1) / 2u : 0u;
    const size_t jobs = lower_tri ? offdiag_jobs + (size_t)imacros
                                  : (size_t)imacros * (size_t)jmacros;
    if (jobs < (size_t)nthreads) nthreads = (int)jobs;

    bf16_bar_t bar = { .nt = nthreads, .arrived = 0, .gen = 0 };
    _Atomic size_t next_job = 0;
    const bf16_job_t job = {
        .M = M, .N = N, .K = K, .lda = lda, .ldb = ldb, .ldc = ldc,
        .mt = mt, .nt_blk = nt, .mc = mc, .nc = nc, .imacros = imacros,
        .is_f32 = is_f32, .is_trans_b = is_trans_b, .lower_tri = lower_tri,
        .sym_pack = (is_trans_b && M == N && A == B && lda == ldb),
        .offdiag_jobs = offdiag_jobs, .jobs = jobs,
        .A = A, .B = B, .C = C, .left = left, .right = right,
        .bar = &bar, .next_job = &next_job,
    };

    int rc = 0;
    if (cpu_ids) {
        rc = bf16_team_run(&job, nthreads, cpu_ids);
    } else {
#ifdef _OPENMP
        unsigned caller_mxcsr = _mm_getcsr();
        #pragma omp parallel num_threads(nthreads)
        {
            int omp_tid = omp_get_thread_num();
            unsigned prev_mxcsr = 0;
            if (omp_tid != 0) {
                prev_mxcsr = _mm_getcsr();
                _mm_setcsr(caller_mxcsr);
            }
            bf16_worker_exec(&job, omp_tid, omp_get_num_threads(), 1);
            if (omp_tid != 0) _mm_setcsr(prev_mxcsr);
        }
#else
        bf16_worker_exec(&job, 0, 1, 0);
#endif
    }
    bf16_scratch_release(&scratch);
    return rc;
}

int ozaki_bf16_update(int trans_b, int M, int N, int K,
                      const uint16_t *A, int lda, const uint16_t *B, int ldb,
                      float *C, int ldc, int nthreads) {
    return bf16_update_impl(trans_b, M, N, K, A, lda, B, ldb, 0, C, ldc, nthreads, NULL);
}

int ozaki_bf16_update_f32(int trans_b, int M, int N, int K,
                          const float *A, int lda, const float *B, int ldb,
                          float *C, int ldc, int nthreads) {
    return bf16_update_impl(trans_b, M, N, K, A, lda, B, ldb, 1, C, ldc, nthreads, NULL);
}

int ozaki_bf16_update_f32_pinned(int trans_b, int M, int N, int K,
                                 const float *A, int lda, const float *B, int ldb,
                                 float *C, int ldc, int nthreads, const int *cpu_ids) {
    return bf16_update_impl(trans_b, M, N, K, A, lda, B, ldb, 1, C, ldc, nthreads, cpu_ids);
}
