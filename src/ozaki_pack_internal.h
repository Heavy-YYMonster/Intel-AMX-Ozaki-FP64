#ifndef OZAKI_PACK_INTERNAL_H
#define OZAKI_PACK_INTERNAL_H

#include "ozaki_amx.h"
#include <immintrin.h>
#include <stdbool.h>
#include "ozaki_util.h"

enum { INTERLEAVE_NODES = -2, HUGE_BYTES = 2u << 20 };

__attribute__((visibility("hidden")))
void ozaki_amx_set_l2_bytes(size_t l2_bytes);
__attribute__((visibility("hidden")))
size_t ozaki_amx_l2_kib(void);

/* One padded row of 64 values, or four padded rows of 16 for VNNI.
 * Default visibility is required because test_arch_parity includes
 * complex/pack.inc directly while linking against libozaki_core.so. */
void ozaki_amx_encode_wide64(
    ozaki_amx_plan_t *plan, const ozaki_amx_moduli_t *tbl, const double *src, size_t pitch,
    __m512d lo, __m512d hi, const __m512i *perm, int8_t *dst, size_t stride);

/* Keep reusable norms for deep products. Bound the extra storage
 * by both the inner dimension and eight panels of columns. */
static inline size_t scan_cols(size_t n, size_t k) {
    return k <= n ? n : k < 8 * n ? k : 8 * n;
}

static inline size_t kcslab_tile_off(int dim_pad, int kb, int kc_tiles, int K_tiles, int panel_idx) {
    int kb_blk = kb / kc_tiles;
    int kt = kb - kb_blk * kc_tiles;
    int k_rem = K_tiles - kb_blk * kc_tiles;
    int cur_kt = (k_rem < kc_tiles) ? k_rem : kc_tiles;
    size_t slab_base = (size_t)dim_pad * (size_t)(kb_blk * kc_tiles) * 64u;
    return slab_base + ((size_t)panel_idx * (size_t)cur_kt + (size_t)kt) * 2048u;
}

static inline ozaki_amx_config_t ozaki_normalize_cfg(const ozaki_amx_config_t *in) {
    ozaki_amx_config_t cfg = in ? *in : ozaki_amx_default_config();
    if (cfg.mc < 32) cfg.mc = 32;
    if (cfg.mc > 1024) cfg.mc = 1024;
    cfg.mc = (cfg.mc / 32) * 32;
    if (cfg.nc < 32) cfg.nc = 32;
    if (cfg.nc > 512) cfg.nc = 512;
    cfg.nc = (cfg.nc / 32) * 32;
    if (cfg.kc > 0) {
        if (cfg.kc < 64) cfg.kc = 64;
        cfg.kc = (cfg.kc / 64) * 64;
    }
    cfg.stream_b = cfg.stream_b ? 1 : 0;
    return cfg;
}

/* All fast packers use the same two 16-bit digit pairs and residue reduction.
 * Adding 1.5*2^23 rounds the quotient to an integer. This operation must use
 * nearest-even regardless of the caller's MXCSR rounding mode. */
enum { ENCODE_RN = _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC };

typedef struct {
    __m512i c01, c23, bias, b16;
    __m512i neg_m;
    __m512 inv;
} encode_modulus_t;

static inline encode_modulus_t encode_modulus(const ozaki_amx_moduli_t *tbl, int t) {
    return (encode_modulus_t){
        _mm512_set1_epi32(tbl->enc_c01_i32[t]), _mm512_set1_epi32(tbl->enc_c23_i32[t]),
        _mm512_set1_epi32(tbl->enc_bias_i32[t]), _mm512_set1_epi32(tbl->enc_b16_i32[t]),
        _mm512_set1_epi32((uint16_t)-tbl->m[t]), _mm512_set1_ps(tbl->inv_m_ps[t])
    };
}

static inline __m512i enc_digit_sum16(__m512i p01, __m512i p23, encode_modulus_t d) {
    __m512i v = _mm512_dpwssd_epi32(d.bias, p01, d.c01);
    return _mm512_dpwssd_epi32(v, p23, d.c23);
}

/* verify_v2_moduli.py bounds the real and Gaussian digit sums by
 * 11179022 < 2^24 and |v|*|m*inv-1| < 3/8, below the gap to any
 * non-tie. Callers normalize exact halves for even custom moduli.
 * Since |v/m| < 2^22, the rounded quotient plus
 * 1.5*2^23 has unit spacing, so its low byte is q mod 256. A signed
 * low-word multiply by -m thus gives the same byte as v - q*m. */
static inline __m128i residue_bytes16(__m512i v, encode_modulus_t d) {
    __m512 x = _mm512_cvt_roundepi32_ps(v, ENCODE_RN);
    __m512 q = _mm512_fmadd_round_ps(x, d.inv, _mm512_set1_ps(0x1.8p23f), ENCODE_RN);
    return _mm512_cvtepi32_epi8(_mm512_dpwssd_epi32(v, _mm512_castps_si512(q), d.neg_m));
}

static inline __m512i encode_four_byte_groups(__m128i a, __m128i b, __m128i c, __m128i d) {
    __m512i bytes = _mm512_castsi128_si512(a);
    bytes = _mm512_inserti32x4(bytes, b, 1);
    bytes = _mm512_inserti32x4(bytes, c, 2);
    return _mm512_inserti32x4(bytes, d, 3);
}

/* Split 16 scaled values into byte residues (m=256) and the two
 * interleaved pairs of 16-bit digits used by every other modulus. */
static inline __m128i encode_digits16(__m512d x0, __m512d x1, __m512i *p01, __m512i *p23) {
    const __m512i sign = _mm512_set1_epi64(0x0000800080008000LL);
    const __m512i even = _mm512_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30);
    const __m512i odd = _mm512_setr_epi32(1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31);
    __m512i a = _mm512_cvttpd_epi64(x0);
    __m512i b = _mm512_cvttpd_epi64(x1);
    __m128i bytes = _mm_unpacklo_epi64(_mm512_cvtepi64_epi8(a), _mm512_cvtepi64_epi8(b));
    a = _mm512_xor_si512(a, sign);
    b = _mm512_xor_si512(b, sign);
    *p01 = _mm512_permutex2var_epi32(a, even, b);
    *p23 = _mm512_permutex2var_epi32(a, odd, b);
    return bytes;
}

/* Peer writes always stream. The caller fences before publishing packed B. */
static inline void ozaki_transpose_16x16_epi32_store_dual(
    const int8_t *src1024, int8_t *dst1024, int8_t *peer_dst1024, bool use_nt) {
    const __m512i *src = (const __m512i *)src1024;
    __m512i *dst = (__m512i *)dst1024;
    __m512i r[16], t[16], u[16], v[16], o[16];
    for (int i = 0; i < 16; ++i) r[i] = _mm512_load_si512(src + i);

    for (int i = 0; i < 16; i += 2) {
        t[i]     = _mm512_unpacklo_epi32(r[i], r[i + 1]);
        t[i + 1] = _mm512_unpackhi_epi32(r[i], r[i + 1]);
    }
    for (int g = 0; g < 16; g += 4) {
        u[g + 0] = _mm512_unpacklo_epi64(t[g + 0], t[g + 2]);
        u[g + 1] = _mm512_unpackhi_epi64(t[g + 0], t[g + 2]);
        u[g + 2] = _mm512_unpacklo_epi64(t[g + 1], t[g + 3]);
        u[g + 3] = _mm512_unpackhi_epi64(t[g + 1], t[g + 3]);
    }
    for (int m = 0; m < 4; ++m) {
        v[0 + m]  = _mm512_shuffle_i32x4(u[0 + m], u[4 + m], 0x88);
        v[4 + m]  = _mm512_shuffle_i32x4(u[0 + m], u[4 + m], 0xDD);
        v[8 + m]  = _mm512_shuffle_i32x4(u[8 + m], u[12 + m], 0x88);
        v[12 + m] = _mm512_shuffle_i32x4(u[8 + m], u[12 + m], 0xDD);
    }
    for (int m = 0; m < 4; ++m) {
        o[0 + m]  = _mm512_shuffle_i32x4(v[0 + m], v[8 + m], 0x88);
        o[8 + m]  = _mm512_shuffle_i32x4(v[0 + m], v[8 + m], 0xDD);
        o[4 + m]  = _mm512_shuffle_i32x4(v[4 + m], v[12 + m], 0x88);
        o[12 + m] = _mm512_shuffle_i32x4(v[4 + m], v[12 + m], 0xDD);
    }
    if (use_nt) {
        for (int i = 0; i < 16; ++i) _mm512_stream_si512(dst + i, o[i]);
    } else {
        for (int i = 0; i < 16; ++i) _mm512_store_si512(dst + i, o[i]);
    }
    if (peer_dst1024) {
        __m512i *pdst = (__m512i *)peer_dst1024;
        for (int i = 0; i < 16; ++i) _mm512_stream_si512(pdst + i, o[i]);
    }
}

typedef struct {
    uint8_t *ptr;
    size_t bytes;
} ozaki_zero_range_t;

__attribute__((visibility("hidden")))
void *ozaki_amx_alloc_huge_node_raw(size_t bytes, int home_node, size_t *out_raw_sz);
__attribute__((visibility("hidden")))
void ozaki_amx_zero_range_task(ozaki_amx_plan_t *plan, int tid, void *raw_ctx);

#endif
