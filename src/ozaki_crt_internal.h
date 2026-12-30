#ifndef OZAKI_CRT_INTERNAL_H
#define OZAKI_CRT_INTERNAL_H

#include <immintrin.h>
#include <stdint.h>

/* Eight 156-bit fixed-point accumulators in radix 2^52. Real and complex
 * reconstruction share the integer steps. The real wide conversion also
 * needs the unreduced signed limbs for a rounding-boundary check. */
typedef struct {
    __m512i lo, mid, hi;
} crt156_t;

static inline crt156_t crt156_broadcast(const uint64_t limbs[3]) {
    return (crt156_t){_mm512_set1_epi64(limbs[0]), _mm512_set1_epi64(limbs[1]), _mm512_set1_epi64(limbs[2])};
}

static inline void crt156_add(crt156_t *a, __m512i x, crt156_t w) {
    a->lo  = _mm512_madd52lo_epu64(a->lo, x, w.lo);
    a->mid = _mm512_madd52hi_epu64(a->mid, x, w.lo);
    a->mid = _mm512_madd52lo_epu64(a->mid, x, w.mid);
    a->hi  = _mm512_madd52hi_epu64(a->hi, x, w.mid);
    a->hi  = _mm512_madd52lo_epu64(a->hi, x, w.hi);
}

static inline __attribute__((always_inline)) crt156_t crt156_magnitude(
    crt156_t a, crt156_t m, __mmask8 *negative, crt156_t *raw) {
    const __m512i v_mask52 = _mm512_set1_epi64((1LL << 52) - 1);
    const __m512i v_round2 = _mm512_set1_epi64(1LL << 51);
    const __m512i v_one = _mm512_set1_epi64(1);
    __m512i r0 = _mm512_and_si512(a.lo, v_mask52);
    __m512i t1 = _mm512_add_epi64(a.mid, _mm512_srli_epi64(a.lo, 52));
    __m512i r1 = _mm512_and_si512(t1, v_mask52);
    __m512i r2 = _mm512_and_si512(_mm512_add_epi64(a.hi, _mm512_srli_epi64(t1, 52)), v_mask52);

    __mmask8 k_neg = _mm512_cmpge_epu64_mask(r2, v_round2);
    *negative = k_neg;
    if (raw) *raw = (crt156_t){r0, r1, r2};

    __m512i inv0 = _mm512_xor_si512(r0, v_mask52);
    __m512i inv1 = _mm512_xor_si512(r1, v_mask52);
    __m512i inv2 = _mm512_xor_si512(r2, v_mask52);
    __m512i n0 = _mm512_add_epi64(inv0, v_one);
    __m512i n1 = _mm512_add_epi64(inv1, _mm512_srli_epi64(n0, 52));
    n0 = _mm512_and_si512(n0, v_mask52);
    __m512i n2 = _mm512_and_si512(_mm512_add_epi64(inv2, _mm512_srli_epi64(n1, 52)), v_mask52);
    n1 = _mm512_and_si512(n1, v_mask52);

    __m512i rm0 = _mm512_mask_mov_epi64(r0, k_neg, n0);
    __m512i rm1 = _mm512_mask_mov_epi64(r1, k_neg, n1);
    __m512i rm2 = _mm512_mask_mov_epi64(r2, k_neg, n2);

    __m512i p1 = _mm512_madd52hi_epu64(_mm512_setzero_si512(), rm0, m.lo);
    p1 = _mm512_madd52lo_epu64(p1, rm0, m.mid);
    p1 = _mm512_madd52lo_epu64(p1, rm1, m.lo);

    __m512i p2 = _mm512_add_epi64(v_round2, _mm512_srli_epi64(p1, 52));
    p2 = _mm512_madd52hi_epu64(p2, rm0, m.mid);
    p2 = _mm512_madd52hi_epu64(p2, rm1, m.lo);
    p2 = _mm512_madd52lo_epu64(p2, rm0, m.hi);
    p2 = _mm512_madd52lo_epu64(p2, rm1, m.mid);
    p2 = _mm512_madd52lo_epu64(p2, rm2, m.lo);

    __m512i p3 = _mm512_srli_epi64(p2, 52);
    p3 = _mm512_madd52hi_epu64(p3, rm0, m.hi);
    p3 = _mm512_madd52hi_epu64(p3, rm1, m.mid);
    p3 = _mm512_madd52hi_epu64(p3, rm2, m.lo);
    p3 = _mm512_madd52lo_epu64(p3, rm1, m.hi);
    p3 = _mm512_madd52lo_epu64(p3, rm2, m.mid);

    __m512i z0 = _mm512_and_si512(p3, v_mask52);
    __m512i p4 = _mm512_srli_epi64(p3, 52);
    p4 = _mm512_madd52hi_epu64(p4, rm1, m.hi);
    p4 = _mm512_madd52hi_epu64(p4, rm2, m.mid);
    p4 = _mm512_madd52lo_epu64(p4, rm2, m.hi);

    __m512i z1 = _mm512_and_si512(p4, v_mask52);
    __m512i z2 = _mm512_madd52hi_epu64(_mm512_srli_epi64(p4, 52), rm2, m.hi);
    return (crt156_t){z0, z1, z2};
}

#endif
