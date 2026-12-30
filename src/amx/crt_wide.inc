/* ============================================================================
 * L2-Resident AVX-512 IFMA 156-bit Fixed-Point Mod-1 CRT (0-ULP RNE)
 * ============================================================================ */

enum { CRT_PACK128_MAX_S = 16, CRT208_MIN_S = 19, CRT_LIMB_BITS = 52 };

typedef struct {
    __m512i d0, d1, d2, d3;
} crt208_digits_t;

static inline __m512d crt208_to_f64(crt208_digits_t z, __m512i scale, __mmask8 neg);

static inline __m512d crt156_to_f64_wide(
    __m512i z0, __m512i z1, __m512i z2, __m512i scale,
    __m512i r0, __m512i r1, __m512i r2, __mmask8 neg) {
    /* With at most 18 moduli, weight rounding displaces an exact half by
     * less than 2^12 units. Other points are farther than 2^13 units
     * before that error. Ref-B takes the positive representative at half. */
    __m512i away_from_half = _mm512_or_si512(_mm512_xor_si512(r2, _mm512_set1_epi64(1LL << 51)),
                                            _mm512_srli_epi64(r0, 12));
    away_from_half = _mm512_or_si512(away_from_half, r1);
    __mmask8 output_neg = neg & _mm512_test_epi64_mask(away_from_half, away_from_half);
    return crt208_to_f64((crt208_digits_t){z0, z1, z2, _mm512_setzero_si512()}, scale, output_neg);
}

static inline crt208_digits_t crt208_zero(void) {
    const __m512i zero = _mm512_setzero_si512();
    return (crt208_digits_t){zero, zero, zero, zero};
}

static inline crt208_digits_t crt208_broadcast(const uint64_t *digits) {
    return (crt208_digits_t){
        _mm512_set1_epi64((long long)digits[0]),
        _mm512_set1_epi64((long long)digits[1]),
        _mm512_set1_epi64((long long)digits[2]),
        _mm512_set1_epi64((long long)digits[3])
    };
}

/* At most 25 byte residues keep each accumulator below 2^57. */
static inline __attribute__((always_inline)) void crt208_accumulate(
    crt208_digits_t *a, __m512i r, crt208_digits_t w) {
    a->d0 = _mm512_madd52lo_epu64(a->d0, r, w.d0);
    a->d1 = _mm512_madd52hi_epu64(a->d1, r, w.d0);
    a->d1 = _mm512_madd52lo_epu64(a->d1, r, w.d1);
    a->d2 = _mm512_madd52hi_epu64(a->d2, r, w.d1);
    a->d2 = _mm512_madd52lo_epu64(a->d2, r, w.d2);
    a->d3 = _mm512_madd52hi_epu64(a->d3, r, w.d2);
    a->d3 = _mm512_madd52lo_epu64(a->d3, r, w.d3);
}

/* Take the high half of |fraction| * M + 2^207, including carries from
 * the discarded half. Each diagonal holds at most seven 52-bit pieces. */
static inline crt208_digits_t crt208_round_product(
    crt208_digits_t a, crt208_digits_t m, __m512i mask52) {
    __m512i p1 = _mm512_madd52hi_epu64(_mm512_setzero_si512(), a.d0, m.d0);
    p1 = _mm512_madd52lo_epu64(p1, a.d0, m.d1);
    p1 = _mm512_madd52lo_epu64(p1, a.d1, m.d0);

    __m512i p2 = _mm512_srli_epi64(p1, CRT_LIMB_BITS);
    p2 = _mm512_madd52hi_epu64(p2, a.d0, m.d1);
    p2 = _mm512_madd52hi_epu64(p2, a.d1, m.d0);
    p2 = _mm512_madd52lo_epu64(p2, a.d0, m.d2);
    p2 = _mm512_madd52lo_epu64(p2, a.d1, m.d1);
    p2 = _mm512_madd52lo_epu64(p2, a.d2, m.d0);

    __m512i p3 = _mm512_add_epi64(_mm512_srli_epi64(p2, CRT_LIMB_BITS),
                                 _mm512_set1_epi64(1LL << 51));
    p3 = _mm512_madd52hi_epu64(p3, a.d0, m.d2);
    p3 = _mm512_madd52hi_epu64(p3, a.d1, m.d1);
    p3 = _mm512_madd52hi_epu64(p3, a.d2, m.d0);
    p3 = _mm512_madd52lo_epu64(p3, a.d0, m.d3);
    p3 = _mm512_madd52lo_epu64(p3, a.d1, m.d2);
    p3 = _mm512_madd52lo_epu64(p3, a.d2, m.d1);
    p3 = _mm512_madd52lo_epu64(p3, a.d3, m.d0);

    __m512i p4 = _mm512_srli_epi64(p3, CRT_LIMB_BITS);
    p4 = _mm512_madd52hi_epu64(p4, a.d0, m.d3);
    p4 = _mm512_madd52hi_epu64(p4, a.d1, m.d2);
    p4 = _mm512_madd52hi_epu64(p4, a.d2, m.d1);
    p4 = _mm512_madd52hi_epu64(p4, a.d3, m.d0);
    p4 = _mm512_madd52lo_epu64(p4, a.d1, m.d3);
    p4 = _mm512_madd52lo_epu64(p4, a.d2, m.d2);
    p4 = _mm512_madd52lo_epu64(p4, a.d3, m.d1);

    __m512i p5 = _mm512_srli_epi64(p4, CRT_LIMB_BITS);
    p5 = _mm512_madd52hi_epu64(p5, a.d1, m.d3);
    p5 = _mm512_madd52hi_epu64(p5, a.d2, m.d2);
    p5 = _mm512_madd52hi_epu64(p5, a.d3, m.d1);
    p5 = _mm512_madd52lo_epu64(p5, a.d2, m.d3);
    p5 = _mm512_madd52lo_epu64(p5, a.d3, m.d2);

    __m512i p6 = _mm512_srli_epi64(p5, CRT_LIMB_BITS);
    p6 = _mm512_madd52hi_epu64(p6, a.d2, m.d3);
    p6 = _mm512_madd52hi_epu64(p6, a.d3, m.d2);
    p6 = _mm512_madd52lo_epu64(p6, a.d3, m.d3);

    __m512i p7 = _mm512_madd52hi_epu64(_mm512_srli_epi64(p6, CRT_LIMB_BITS), a.d3, m.d3);
    return (crt208_digits_t){
        _mm512_and_si512(p4, mask52), _mm512_and_si512(p5, mask52),
        _mm512_and_si512(p6, mask52), p7
    };
}

/* Build binary64 with one round-to-nearest-even, including subnormals.
 * A valid 25-modulus product is < 2^193: at most six moduli have a prime
 * factor <= 13, and the others are distinct primes <= 256. So |Z| < 2^192. */
typedef struct {
    __m512i u0, u1, u2;
    __mmask8 neg;
} crt208_words_t;

static inline crt208_words_t crt208_pack_words(crt208_digits_t z, __mmask8 neg) {
    const __m512i u0 = _mm512_or_si512(z.d0, _mm512_slli_epi64(z.d1, 52));
    const __m512i u1 = _mm512_or_si512(_mm512_srli_epi64(z.d1, 12), _mm512_slli_epi64(z.d2, 40));
    const __m512i u2 = _mm512_or_si512(_mm512_srli_epi64(z.d2, 24), _mm512_slli_epi64(z.d3, 28));
    return (crt208_words_t){u0, u1, u2, neg};
}

static inline __m512d crt208_round_binary64(crt208_words_t magnitude, __m512i scale) {
    const __m512i zero = _mm512_setzero_si512();
    const __m512i one = _mm512_set1_epi64(1);
    const __m512i u0 = magnitude.u0, u1 = magnitude.u1, u2 = magnitude.u2;
    const __mmask8 neg = magnitude.neg;
    const __mmask8 k1 = _mm512_test_epi64_mask(u1, u1);
    const __mmask8 k2 = _mm512_test_epi64_mask(u2, u2);
    __m512i high = _mm512_mask_mov_epi64(u0, k1, u1);
    high = _mm512_mask_mov_epi64(high, k2, u2);
    __m512i next = _mm512_maskz_mov_epi64(k1, u0);
    next = _mm512_mask_mov_epi64(next, k2, u1);
    __m512i lower = _mm512_maskz_mov_epi64(k2, u0);
    __m512i top_bit = _mm512_mask_mov_epi64(_mm512_set1_epi64(63), k1, _mm512_set1_epi64(127));
    top_bit = _mm512_mask_mov_epi64(top_bit, k2, _mm512_set1_epi64(191));

    __m512i lz = _mm512_lzcnt_epi64(high);
    __m512i head = _mm512_shldv_epi64(high, next, lz);
    lower = _mm512_or_si512(lower, _mm512_sllv_epi64(next, lz));
    __m512i exp = _mm512_sub_epi64(_mm512_sub_epi64(top_bit, lz), scale);
    __m512i exp_from_min = _mm512_add_epi64(exp, _mm512_set1_epi64(1022));
    __m512i subnormal_shift = _mm512_max_epi64(zero, _mm512_sub_epi64(zero, exp_from_min));
    __m512i shift = _mm512_add_epi64(_mm512_set1_epi64(11), subnormal_shift);
    __m512i significand = _mm512_srlv_epi64(head, shift);
    __m512i guard = _mm512_and_si512(one, _mm512_srlv_epi64(head, _mm512_sub_epi64(shift, one)));
    lower = _mm512_or_si512(lower, _mm512_sllv_epi64(head, _mm512_sub_epi64(_mm512_set1_epi64(65), shift)));
    lower = _mm512_or_si512(lower, _mm512_and_si512(significand, one));
    __mmask8 round = _mm512_test_epi64_mask(guard, guard) & _mm512_test_epi64_mask(lower, lower);
    significand = _mm512_mask_add_epi64(significand, round, significand, one);

    /* Adding the leading bit completes the exponent and handles a carry. */
    __m512i biased = _mm512_max_epi64(zero, exp_from_min);
    __m512i bits = _mm512_add_epi64(_mm512_slli_epi64(biased, 52), significand);
    __mmask8 overflow = _mm512_cmp_epi64_mask(exp, _mm512_set1_epi64(1024), _MM_CMPINT_NLT);
    bits = _mm512_mask_mov_epi64(bits, overflow, _mm512_set1_epi64(0x7ff0000000000000LL));
    __mmask8 nonzero = _mm512_test_epi64_mask(high, high);
    bits = _mm512_maskz_mov_epi64(nonzero, bits);
    bits = _mm512_mask_or_epi64(bits, neg & nonzero, bits, _mm512_set1_epi64(INT64_MIN));
    return _mm512_castsi512_pd(bits);
}

static inline __m512d crt208_to_f64(crt208_digits_t z, __m512i scale, __mmask8 neg) {
    return crt208_round_binary64(crt208_pack_words(z, neg), scale);
}

static inline crt208_words_t crt208_recover(crt208_digits_t a, crt208_digits_t m) {
    const __m512i mask52 = _mm512_set1_epi64((1LL << CRT_LIMB_BITS) - 1);
    a.d1 = _mm512_add_epi64(a.d1, _mm512_srli_epi64(a.d0, CRT_LIMB_BITS));
    a.d2 = _mm512_add_epi64(a.d2, _mm512_srli_epi64(a.d1, CRT_LIMB_BITS));
    a.d3 = _mm512_add_epi64(a.d3, _mm512_srli_epi64(a.d2, CRT_LIMB_BITS));
    a.d0 = _mm512_and_si512(a.d0, mask52);
    a.d1 = _mm512_and_si512(a.d1, mask52);
    a.d2 = _mm512_and_si512(a.d2, mask52);
    a.d3 = _mm512_and_si512(a.d3, mask52);
    const __m512i half = _mm512_set1_epi64(1LL << 51);
    __mmask8 neg = _mm512_test_epi64_mask(a.d3, half);

    /* CRT weights can move an exact half by at most 25*255/2 < 2^12
     * units. Every other result is at least 2^207/M > 2^14 units from
     * the midpoint before this error. Ref-B assigns the exact half +M/2. */
    __m512i away_from_half = _mm512_or_si512(_mm512_xor_si512(a.d3, half),
                                            _mm512_srli_epi64(a.d0, 12));
    away_from_half = _mm512_or_si512(away_from_half, _mm512_or_si512(a.d1, a.d2));
    __mmask8 output_neg = neg & _mm512_test_epi64_mask(away_from_half, away_from_half);

    a.d0 = _mm512_add_epi64(_mm512_mask_xor_epi64(a.d0, neg, a.d0, mask52),
                           _mm512_maskz_set1_epi64(neg, 1));
    a.d1 = _mm512_add_epi64(_mm512_mask_xor_epi64(a.d1, neg, a.d1, mask52),
                           _mm512_srli_epi64(a.d0, CRT_LIMB_BITS));
    a.d2 = _mm512_add_epi64(_mm512_mask_xor_epi64(a.d2, neg, a.d2, mask52),
                           _mm512_srli_epi64(a.d1, CRT_LIMB_BITS));
    a.d3 = _mm512_add_epi64(_mm512_mask_xor_epi64(a.d3, neg, a.d3, mask52),
                           _mm512_srli_epi64(a.d2, CRT_LIMB_BITS));
    a.d0 = _mm512_and_si512(a.d0, mask52);
    a.d1 = _mm512_and_si512(a.d1, mask52);
    a.d2 = _mm512_and_si512(a.d2, mask52);
    a.d3 = _mm512_and_si512(a.d3, mask52);
    return crt208_pack_words(crt208_round_product(a, m, mask52), output_neg);
}

static inline __m512d crt208_finish(crt208_digits_t a, crt208_digits_t m, __m512i scale) {
    return crt208_round_binary64(crt208_recover(a, m), scale);
}

static void crt208_row(const ozaki_amx_moduli_t *tbl, int cols,
                       const uint8_t *const *rem_ptrs, int32_t mu_i,
                       const int32_t *nu, double *C_row) {
    const crt208_digits_t m = crt208_broadcast(tbl->M_52);
    const __m512i mu = _mm512_set1_epi64(mu_i);
    for (int j = 0; j < cols; j += 8) {
        const __mmask8 lanes = (cols - j >= 8) ? 0xff : (__mmask8)((1U << (cols - j)) - 1U);
        crt208_digits_t a = crt208_zero();
        for (int t = 0; t < tbl->s; ++t) {
            __m128i b = _mm_maskz_loadu_epi8((__mmask16)lanes, rem_ptrs[t] + j);
            crt208_accumulate(&a, _mm512_cvtepu8_epi64(b), crt208_broadcast(tbl->w208[t]));
        }
        __m256i shifts = _mm256_maskz_loadu_epi32(lanes, nu + j);
        __m512i scale = _mm512_add_epi64(mu, _mm512_cvtepi32_epi64(shifts));
        _mm512_mask_storeu_pd(C_row + j, lanes, crt208_finish(a, m, scale));
    }
}
