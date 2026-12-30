/* Single-rounding integer binary64 packing (round-to-nearest-even,
 * including subnormals and overflow) independent of MXCSR rounding mode. */
static inline __attribute__((always_inline)) __m512d crt_pack128(
    __m512i Z_lo, __m512i Z_hi, __m512i v_scale_i64, __mmask8 k_neg) {
    const __m512i zero = _mm512_setzero_si512();
    const __m512i one = _mm512_set1_epi64(1);
    const __mmask8 k_hi = _mm512_test_epi64_mask(Z_hi, Z_hi);
    __m512i high = _mm512_mask_mov_epi64(Z_lo, k_hi, Z_hi);
    __m512i next = _mm512_maskz_mov_epi64(k_hi, Z_lo);
    __m512i top_bit = _mm512_mask_mov_epi64(_mm512_set1_epi64(63), k_hi, _mm512_set1_epi64(127));

    __m512i lz = _mm512_lzcnt_epi64(high);
    __m512i head = _mm512_shldv_epi64(high, next, lz);
    __m512i lower = _mm512_sllv_epi64(next, lz);
    __m512i exp = _mm512_sub_epi64(_mm512_sub_epi64(top_bit, lz), v_scale_i64);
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
    bits = _mm512_mask_or_epi64(bits, (__mmask8)(k_neg & nonzero), bits, _mm512_set1_epi64(INT64_MIN));
    return _mm512_castsi512_pd(bits);
}

static inline __attribute__((always_inline)) __m512d crt156_finish8(
    crt156_t a, const ozaki_amx_moduli_t *tbl, int s, __m512i scale) {
    __mmask8 negative;
    crt156_t raw;
    crt156_t z = crt156_magnitude(a, crt156_broadcast(tbl->M_52), &negative, &raw);
    if (s > CRT_PACK128_MAX_S)
        return crt156_to_f64_wide(z.lo, z.mid, z.hi, scale, raw.lo, raw.mid, raw.hi, negative);
    __m512i away_from_half = _mm512_or_si512(_mm512_xor_si512(raw.hi, _mm512_set1_epi64(1LL << 51)),
                                             _mm512_srli_epi64(raw.lo, 12));
    away_from_half = _mm512_or_si512(away_from_half, raw.mid);
    __mmask8 output_neg = (__mmask8)(negative & _mm512_test_epi64_mask(away_from_half, away_from_half));
    __m512i lo = _mm512_or_si512(z.lo, _mm512_slli_epi64(z.mid, 52));
    __m512i hi = _mm512_or_si512(_mm512_srli_epi64(z.mid, 12), _mm512_slli_epi64(z.hi, 40));
    return crt_pack128(lo, hi, scale, output_neg);
}

/* A production tile has one 1024-byte plane per modulus. The direct row
 * API supplies independent planes, with no padding on the final vector.
 * Each call site fixes the layout so the address choice folds away. */
typedef struct {
    const uint8_t *tile;
    const uint8_t *const *rows;
    size_t offset;
} crt_input_t;

static inline crt_input_t crt_tile_input(const uint8_t *tile, size_t offset) {
    return (crt_input_t){.tile = tile, .offset = offset};
}

static inline const uint8_t *crt_plane(crt_input_t src, int t) {
    return (src.rows ? src.rows[t] : src.tile + (size_t)t * 1024u) + src.offset;
}

static inline __attribute__((always_inline)) __m512d crt156_vec8(
    const ozaki_amx_moduli_t *tbl, crt_input_t src, __mmask8 lanes, __m512i scale) {
    crt156_t a = {0};
    for (int t = 0; t < tbl->s; ++t) {
        __m128i x = _mm_maskz_loadu_epi8((__mmask16)lanes, crt_plane(src, t));
        crt156_add(&a, _mm512_cvtepu8_epi64(x), crt156_broadcast(tbl->w156[t]));
    }
    return crt156_finish8(a, tbl, tbl->s, scale);
}

static inline __attribute__((always_inline)) void crt156_pair(
    const ozaki_amx_moduli_t *tbl, crt_input_t src, __m512i sa, __m512i sb,
    __m512d *out_a, __m512d *out_b) {
    crt156_t a = {0}, b = {0};
    for (int t = 0; t < tbl->s; ++t) {
        __m128i x = _mm_loadu_si128((const __m128i *)crt_plane(src, t));
        crt156_t w = crt156_broadcast(tbl->w156[t]);
        crt156_add(&a, _mm512_cvtepu8_epi64(x), w);
        crt156_add(&b, _mm512_cvtepu8_epi64(_mm_bsrli_si128(x, 8)), w);
    }
    *out_a = crt156_finish8(a, tbl, tbl->s, sa);
    *out_b = crt156_finish8(b, tbl, tbl->s, sb);
}

static inline __attribute__((always_inline)) __m512d crt104_finish8(
    __m512i acc0, __m512i acc1, __m512i scale, const ozaki_amx_moduli_t *tbl) {
    const __m512i v_m0 = _mm512_set1_epi64(tbl->M_52[0]);
    const __m512i v_m1 = _mm512_set1_epi64(tbl->M_52[1]);
    const __m512i v_mask52 = _mm512_set1_epi64((1LL << 52) - 1);
    const __m512i v_round2 = _mm512_set1_epi64(1LL << 51);
    const __m512i v_half_lim = _mm512_set1_epi64((1LL << 51) - 1);
    const __m512i v_one = _mm512_set1_epi64(1);
    __m512i r0 = _mm512_and_si512(acc0, v_mask52);
    __m512i r1 = _mm512_and_si512(_mm512_add_epi64(acc1, _mm512_srli_epi64(acc0, 52)), v_mask52);

    __mmask8 k_neg = _mm512_cmp_epu64_mask(r1, v_half_lim, _MM_CMPINT_NLE);
    __m512i away_from_half = _mm512_or_si512(_mm512_xor_si512(r1, v_round2),
                                             _mm512_srli_epi64(r0, 12));
    __mmask8 output_neg = (__mmask8)(k_neg & _mm512_test_epi64_mask(away_from_half, away_from_half));
    __m512i n0 = _mm512_add_epi64(_mm512_xor_si512(r0, v_mask52), v_one);
    __m512i n1 = _mm512_and_si512(_mm512_add_epi64(_mm512_xor_si512(r1, v_mask52), _mm512_srli_epi64(n0, 52)), v_mask52);
    n0 = _mm512_and_si512(n0, v_mask52);

    __m512i rm0 = _mm512_mask_mov_epi64(r0, k_neg, n0);
    __m512i rm1 = _mm512_mask_mov_epi64(r1, k_neg, n1);

    __m512i p1 = _mm512_madd52hi_epu64(v_round2, rm0, v_m0);
    p1 = _mm512_madd52lo_epu64(p1, rm0, v_m1);
    p1 = _mm512_madd52lo_epu64(p1, rm1, v_m0);

    __m512i p2 = _mm512_srli_epi64(p1, 52);
    p2 = _mm512_madd52hi_epu64(p2, rm0, v_m1);
    p2 = _mm512_madd52hi_epu64(p2, rm1, v_m0);
    p2 = _mm512_madd52lo_epu64(p2, rm1, v_m1);

    __m512i z0 = _mm512_and_si512(p2, v_mask52);
    __m512i z1 = _mm512_madd52hi_epu64(_mm512_srli_epi64(p2, 52), rm1, v_m1);

    __m512i Z_lo = _mm512_or_si512(z0, _mm512_slli_epi64(z1, 52));
    __m512i Z_hi = _mm512_srli_epi64(z1, 12);
    return crt_pack128(Z_lo, Z_hi, scale, output_neg);
}

static inline __attribute__((always_inline)) __m512d crt104_vec8(
    const ozaki_amx_moduli_t *tbl,
    crt_input_t src, __mmask8 lanes,
    __m512i v_scale_i64) {
    const int s = tbl->s;
    __m512i acc0 = _mm512_setzero_si512();
    __m512i acc1 = _mm512_setzero_si512();

    for (int t = 0; t < s; ++t) {
        __m128i b8 = _mm_maskz_loadu_epi8((__mmask16)lanes, crt_plane(src, t));
        __m512i rt = _mm512_cvtepu8_epi64(b8);
        __m512i w0 = _mm512_set1_epi64((long long)tbl->w104[t][0]);
        __m512i w1 = _mm512_set1_epi64((long long)tbl->w104[t][1]);
        acc0 = _mm512_madd52lo_epu64(acc0, rt, w0);
        acc1 = _mm512_madd52hi_epu64(acc1, rt, w0);
        acc1 = _mm512_madd52lo_epu64(acc1, rt, w1);
    }

    return crt104_finish8(acc0, acc1, v_scale_i64, tbl);
}

static inline __attribute__((always_inline)) void crt104_pair(
    const ozaki_amx_moduli_t *tbl,
    crt_input_t src,
    __m512i v_scale_a, __m512i v_scale_b,
    __m512d *out_a, __m512d *out_b) {
    const int s = tbl->s;
    __m512i acc0a = _mm512_setzero_si512(), acc1a = _mm512_setzero_si512();
    __m512i acc0b = _mm512_setzero_si512(), acc1b = _mm512_setzero_si512();

    for (int t = 0; t < s; ++t) {
        __m128i b16 = _mm_loadu_si128((const __m128i *)crt_plane(src, t));
        __m512i rta = _mm512_cvtepu8_epi64(b16);
        __m512i rtb = _mm512_cvtepu8_epi64(_mm_bsrli_si128(b16, 8));
        __m512i w0 = _mm512_set1_epi64((long long)tbl->w104[t][0]);
        __m512i w1 = _mm512_set1_epi64((long long)tbl->w104[t][1]);
        acc0a = _mm512_madd52lo_epu64(acc0a, rta, w0);
        acc0b = _mm512_madd52lo_epu64(acc0b, rtb, w0);
        acc1a = _mm512_madd52hi_epu64(acc1a, rta, w0);
        acc1b = _mm512_madd52hi_epu64(acc1b, rtb, w0);
        acc1a = _mm512_madd52lo_epu64(acc1a, rta, w1);
        acc1b = _mm512_madd52lo_epu64(acc1b, rtb, w1);
    }

    *out_a = crt104_finish8(acc0a, acc1a, v_scale_a, tbl);
    *out_b = crt104_finish8(acc0b, acc1b, v_scale_b, tbl);
}

void ozaki_amx_crt_ifma_row(const ozaki_amx_moduli_t *tbl, int cols,
                            const uint8_t *const *rem_ptrs, int32_t mu_i, const int32_t *nu,
                            double *C_row) {
    const int s = tbl->s;
    if (s >= CRT208_MIN_S) {
        crt208_row(tbl, cols, rem_ptrs, mu_i, nu, C_row);
        return;
    }
    const bool use_2limb = (s <= 10 && tbl->M_52[2] == 0ULL);
    const __m512i v_mui = _mm512_set1_epi64((long long)mu_i);

    int j = 0;
    for (; j + 16 <= cols; j += 16) {
        crt_input_t src = {.rows = rem_ptrs, .offset = (size_t)j};
        __m512i v_sa = _mm512_add_epi64(v_mui, _mm512_cvtepi32_epi64(_mm256_loadu_si256((const __m256i *)(nu + j))));
        __m512i v_sb = _mm512_add_epi64(v_mui, _mm512_cvtepi32_epi64(_mm256_loadu_si256((const __m256i *)(nu + j + 8))));
        __m512d res_a, res_b;
        if (use_2limb) {
            crt104_pair(tbl, src, v_sa, v_sb, &res_a, &res_b);
        } else {
            crt156_pair(tbl, src, v_sa, v_sb, &res_a, &res_b);
        }
        _mm512_storeu_pd(C_row + j, res_a);
        _mm512_storeu_pd(C_row + j + 8, res_b);
    }
    for (; j < cols; j += 8) {
        const __mmask8 lanes = cols - j >= 8 ? 0xff : (__mmask8)((1U << (cols - j)) - 1U);
        crt_input_t src = {.rows = rem_ptrs, .offset = (size_t)j};
        __m256i shifts = _mm256_maskz_loadu_epi32(lanes, nu + j);
        __m512i scale = _mm512_add_epi64(v_mui, _mm512_cvtepi32_epi64(shifts));
        __m512d res = use_2limb
            ? crt104_vec8(tbl, src, lanes, scale)
            : crt156_vec8(tbl, src, lanes, scale);
        _mm512_mask_storeu_pd(C_row + j, lanes, res);
    }
}

static inline void store_crt_vec8(double *dst, __m512d res,
                                  bool unit_ab, bool read_c, bool nt_ok,
                                  __m512d v_alpha, __m512d v_beta) {
    if (!unit_ab) {
        if (read_c) {
            __m512d c_old = _mm512_loadu_pd(dst);
            res = _mm512_fmadd_pd(v_alpha, res, _mm512_mul_pd(v_beta, c_old));
        } else {
            res = _mm512_mul_pd(v_alpha, res);
        }
    }
    if (nt_ok) {
        _mm512_stream_pd(dst, res);
    } else {
        _mm512_storeu_pd(dst, res);
    }
}

static inline void prefetchw_c_tile_row(const double *row_ptr, int c_lim) {
    const char *cp = (const char *)row_ptr;
    __builtin_prefetch(cp + 0, 1, 3);
    if (c_lim > 8)  __builtin_prefetch(cp + 64, 1, 3);
    if (c_lim > 16) __builtin_prefetch(cp + 128, 1, 3);
    if (c_lim > 24) __builtin_prefetch(cp + 192, 1, 3);
}

static inline void prefetch_next_rem_row(const uint8_t *next_rem, int r, int s) {
    const int half = (s + 1) >> 1;
    const int t0 = (r & 1) * half;
    const int limit = (t0 + half < s) ? (t0 + half) : s;
    const size_t line_off = (size_t)(r >> 1) * 64u;
    for (int t = t0; t < limit; ++t) {
        _mm_prefetch((const char *)(next_rem + (size_t)t * 1024u + line_off), _MM_HINT_T1);
    }
}

static inline __m512d crt208_tile_vec8(const ozaki_amx_moduli_t *tbl,
                                       const uint8_t *residues, __m512i scale) {
    crt208_digits_t a = crt208_zero();
    for (int t = 0; t < tbl->s; ++t) {
        __m128i b = _mm_loadl_epi64((const __m128i *)(residues + (size_t)t * 1024u));
        crt208_accumulate(&a, _mm512_cvtepu8_epi64(b), crt208_broadcast(tbl->w208[t]));
    }
    return crt208_finish(a, crt208_broadcast(tbl->M_52), scale);
}

typedef struct {
    double alpha, beta;
    bool nt, unit_ab, read_c;
} crt_tile_epilogue_t;

static inline void store_crt_tile_vec8(double *dst, __m512d value, const crt_tile_epilogue_t *e) {
    if (e->read_c) {
        __m512d alpha = _mm512_set1_pd(e->alpha);
        __m512d beta = _mm512_set1_pd(e->beta);
        value = _mm512_fmadd_pd(alpha, value, _mm512_mul_pd(beta, _mm512_loadu_pd(dst)));
    } else if (!e->unit_ab) {
        value = _mm512_mul_pd(_mm512_set1_pd(e->alpha), value);
    }
    if (e->nt) _mm512_stream_pd(dst, value);
    else _mm512_storeu_pd(dst, value);
}

#if OZAKI_ASM_PROFILE != OZAKI_ASM_A
static inline __attribute__((always_inline)) void crt156_accumulate(
    crt156_t *a, const uint8_t *r, crt156_t w) {
    crt156_add(a, _mm512_cvtepu8_epi64(_mm_loadl_epi64((const __m128i *)r)), w);
}

static inline __attribute__((always_inline)) void crt156_store_group(
    crt156_t a, const ozaki_amx_moduli_t *tbl, __m512i mu,
    const int32_t *nu, double *dst, const crt_tile_epilogue_t *epilogue) {
    const __m512i scale = _mm512_add_epi64(mu, _mm512_cvtepi32_epi64(
        _mm256_loadu_si256((const __m256i *)nu)));
    const __m512d result = crt156_finish8(a, tbl, CRT_PACK128_MAX_S, scale);
    store_crt_tile_vec8(dst, result, epilogue);
}

/* Four groups share three weight broadcasts per slice and keep 12
 * accumulators live. Each group follows the same finish as a partial tile. */
static __attribute__((noinline)) void crt156_tile_row32(
    const ozaki_amx_moduli_t *tbl, const uint8_t *residues,
    int32_t mu_i, const int32_t *nu, double *dst, const crt_tile_epilogue_t *epilogue) {
    const __m512i zero = _mm512_setzero_si512();
    crt156_t a = {zero, zero, zero};
    crt156_t b = a, c = a, d = a;
    for (int t = 0; t < tbl->s; ++t) {
        const uint8_t *r = residues + (size_t)t * 1024u;
        const crt156_t w = crt156_broadcast(tbl->w156[t]);
        crt156_accumulate(&a, r,      w);
        crt156_accumulate(&b, r +  8, w);
        crt156_accumulate(&c, r + 16, w);
        crt156_accumulate(&d, r + 24, w);
    }
    const __m512i mu = _mm512_set1_epi64(mu_i);
    crt156_store_group(a, tbl, mu, nu,      dst,      epilogue);
    crt156_store_group(b, tbl, mu, nu +  8, dst +  8, epilogue);
    crt156_store_group(c, tbl, mu, nu + 16, dst + 16, epilogue);
    crt156_store_group(d, tbl, mu, nu + 24, dst + 24, epilogue);
}

typedef struct {
    __m512i acc0, acc1;
} crt104_t;

static inline __attribute__((always_inline)) void crt104_accumulate(
    crt104_t *a, const uint8_t *r, __m512i w0, __m512i w1) {
    const __m512i rt = _mm512_cvtepu8_epi64(_mm_loadl_epi64((const __m128i *)r));
    a->acc0 = _mm512_madd52lo_epu64(a->acc0, rt, w0);
    a->acc1 = _mm512_madd52hi_epu64(a->acc1, rt, w0);
    a->acc1 = _mm512_madd52lo_epu64(a->acc1, rt, w1);
}

static inline __attribute__((always_inline)) void crt104_store_group(
    crt104_t a, const ozaki_amx_moduli_t *tbl, __m512i mu,
    const int32_t *nu, double *dst, const crt_tile_epilogue_t *epilogue) {
    const __m512i scale = _mm512_add_epi64(mu, _mm512_cvtepi32_epi64(
        _mm256_loadu_si256((const __m256i *)nu)));
    const __m512d result = crt104_finish8(a.acc0, a.acc1, scale, tbl);
    store_crt_tile_vec8(dst, result, epilogue);
}

/* Four groups share two weight broadcasts per slice with 8 live accumulators. */
static __attribute__((noinline)) void crt104_tile_row32(
    const ozaki_amx_moduli_t *tbl, const uint8_t *residues,
    int32_t mu_i, const int32_t *nu, double *dst, const crt_tile_epilogue_t *epilogue) {
    const __m512i zero = _mm512_setzero_si512();
    crt104_t a = {zero, zero};
    crt104_t b = a, c = a, d = a;
    for (int t = 0; t < tbl->s; ++t) {
        const uint8_t *r = residues + (size_t)t * 1024u;
        const __m512i w0 = _mm512_set1_epi64((long long)tbl->w104[t][0]);
        const __m512i w1 = _mm512_set1_epi64((long long)tbl->w104[t][1]);
        crt104_accumulate(&a, r,      w0, w1);
        crt104_accumulate(&b, r +  8, w0, w1);
        crt104_accumulate(&c, r + 16, w0, w1);
        crt104_accumulate(&d, r + 24, w0, w1);
    }
    const __m512i mu = _mm512_set1_epi64(mu_i);
    crt104_store_group(a, tbl, mu, nu,      dst,      epilogue);
    crt104_store_group(b, tbl, mu, nu +  8, dst +  8, epilogue);
    crt104_store_group(c, tbl, mu, nu + 16, dst + 16, epilogue);
    crt104_store_group(d, tbl, mu, nu + 24, dst + 24, epilogue);
}

static inline void emit_crt_row32_tile_1024(const ozaki_amx_moduli_t *tbl,
                                            const uint8_t *residues, const uint8_t *next_residues,
                                            const int32_t *mu, const int32_t *nu,
                                            double *dst, const double *next_dst, int ldc,
                                            const crt_tile_epilogue_t *epilogue, bool use_2limb) {
    for (int r = 0; r < 32; ++r) {
        if (next_residues) prefetch_next_rem_row(next_residues, r, tbl->s);
        if (epilogue->read_c) {
            const int ahead = r + 4;
            if (ahead < 32) prefetchw_c_tile_row(dst + (size_t)ahead * (size_t)ldc, 32);
            else if (next_dst) prefetchw_c_tile_row(next_dst + (size_t)(ahead - 32) * (size_t)ldc, 32);
        }
        if (use_2limb) {
            crt104_tile_row32(tbl, residues + (size_t)r * 32u, mu[r], nu,
                              dst + (size_t)r * (size_t)ldc, epilogue);
        } else {
            crt156_tile_row32(tbl, residues + (size_t)r * 32u, mu[r], nu,
                              dst + (size_t)r * (size_t)ldc, epilogue);
        }
    }
}
#endif

/* Four output groups share each weight broadcast and keep 16 ZMM
 * accumulators live. Each input slice contains a full 32 x 32 tile. */
static __attribute__((noinline)) void crt208_tile_row32(
    const ozaki_amx_moduli_t *tbl, const uint8_t *residues,
    int32_t mu_i, const int32_t *nu, double *dst, const crt_tile_epilogue_t *epilogue) {
    crt208_digits_t a = crt208_zero();
    crt208_digits_t b = crt208_zero();
    crt208_digits_t c = crt208_zero();
    crt208_digits_t d = crt208_zero();
    for (int t = 0; t < tbl->s; ++t) {
        const uint8_t *r = residues + (size_t)t * 1024u;
        const crt208_digits_t w = crt208_broadcast(tbl->w208[t]);
        crt208_accumulate(&a, _mm512_cvtepu8_epi64(_mm_loadl_epi64((const __m128i *)(r +  0))), w);
        crt208_accumulate(&b, _mm512_cvtepu8_epi64(_mm_loadl_epi64((const __m128i *)(r +  8))), w);
        crt208_accumulate(&c, _mm512_cvtepu8_epi64(_mm_loadl_epi64((const __m128i *)(r + 16))), w);
        crt208_accumulate(&d, _mm512_cvtepu8_epi64(_mm_loadl_epi64((const __m128i *)(r + 24))), w);
    }

    const crt208_digits_t m = crt208_broadcast(tbl->M_52);
#if defined(__GNUC__) && !defined(__clang__)
    /* GCC 11 spills the later groups when recovery and rounding are
     * interleaved, so retire all four accumulators before rounding. */
    const crt208_words_t words_a = crt208_recover(a, m);
    const crt208_words_t words_b = crt208_recover(b, m);
    const crt208_words_t words_c = crt208_recover(c, m);
    const crt208_words_t words_d = crt208_recover(d, m);
    const __m512i mu = _mm512_set1_epi64(mu_i);
    __m512i scale = _mm512_add_epi64(mu, _mm512_cvtepi32_epi64(_mm256_loadu_si256((const __m256i *)(nu + 0))));
    store_crt_tile_vec8(dst + 0, crt208_round_binary64(words_a, scale), epilogue);
    scale = _mm512_add_epi64(mu, _mm512_cvtepi32_epi64(_mm256_loadu_si256((const __m256i *)(nu + 8))));
    store_crt_tile_vec8(dst + 8, crt208_round_binary64(words_b, scale), epilogue);
    scale = _mm512_add_epi64(mu, _mm512_cvtepi32_epi64(_mm256_loadu_si256((const __m256i *)(nu + 16))));
    store_crt_tile_vec8(dst + 16, crt208_round_binary64(words_c, scale), epilogue);
    scale = _mm512_add_epi64(mu, _mm512_cvtepi32_epi64(_mm256_loadu_si256((const __m256i *)(nu + 24))));
    store_crt_tile_vec8(dst + 24, crt208_round_binary64(words_d, scale), epilogue);
#else
    const __m512i mu = _mm512_set1_epi64(mu_i);
    __m512i scale = _mm512_add_epi64(mu, _mm512_cvtepi32_epi64(_mm256_loadu_si256((const __m256i *)(nu + 0))));
    store_crt_tile_vec8(dst + 0, crt208_finish(a, m, scale), epilogue);
    scale = _mm512_add_epi64(mu, _mm512_cvtepi32_epi64(_mm256_loadu_si256((const __m256i *)(nu + 8))));
    store_crt_tile_vec8(dst + 8, crt208_finish(b, m, scale), epilogue);
    scale = _mm512_add_epi64(mu, _mm512_cvtepi32_epi64(_mm256_loadu_si256((const __m256i *)(nu + 16))));
    store_crt_tile_vec8(dst + 16, crt208_finish(c, m, scale), epilogue);
    scale = _mm512_add_epi64(mu, _mm512_cvtepi32_epi64(_mm256_loadu_si256((const __m256i *)(nu + 24))));
    store_crt_tile_vec8(dst + 24, crt208_finish(d, m, scale), epilogue);
#endif
}

static void emit_crt208_tile_1024_chunks(
    const ozaki_amx_moduli_t *tbl, int r_lim, int c_lim, int chunk_start,
    const uint8_t *tile_rem_base, const uint8_t *next_tile_rem,
    const int32_t *mu_row, const int32_t *nu_col, double *C_tile, int ldc,
    bool nt_ok, double alpha, double beta) {
    const bool unit_ab = alpha == 1.0 && beta == 0.0;
    const bool read_c = beta != 0.0;
    const crt_tile_epilogue_t epilogue = {alpha, beta, nt_ok, unit_ab, read_c};
    const __m512d va = _mm512_set1_pd(alpha);
    const __m512d vb = _mm512_set1_pd(beta);
    for (int r = chunk_start / 4; r < r_lim; ++r) {
        const uint8_t *residues = tile_rem_base + (size_t)r * 32u;
        double *dst = C_tile + (size_t)r * (size_t)ldc;
        int first_col = (r == chunk_start / 4) ? (chunk_start % 4) * 8 : 0;
        if (next_tile_rem && r < 32) {
            prefetch_next_rem_row(next_tile_rem, r, tbl->s);
        }
        if (first_col == 0 && c_lim == 32) {
            crt208_tile_row32(tbl, residues, mu_row[r], nu_col, dst, &epilogue);
            continue;
        }
        const __m512i mu = _mm512_set1_epi64(mu_row[r]);
        for (int c = first_col; c < c_lim; c += 8) {
            int cols = c_lim - c;
            const __mmask8 lanes = (cols >= 8) ? 0xff : (__mmask8)((1U << cols) - 1U);
            __m256i shifts = _mm256_maskz_loadu_epi32(lanes, nu_col + c);
            __m512i scale = _mm512_add_epi64(mu, _mm512_cvtepi32_epi64(shifts));
            __m512d res = crt208_tile_vec8(tbl, residues + c, scale);
            if (lanes == 0xff) {
                store_crt_vec8(dst + c, res, unit_ab, read_c, nt_ok, va, vb);
            } else {
                if (read_c) {
                    __m512d old = _mm512_maskz_loadu_pd(lanes, dst + c);
                    res = _mm512_fmadd_pd(va, res, _mm512_mul_pd(vb, old));
                } else if (!unit_ab) {
                    res = _mm512_mul_pd(va, res);
                }
                _mm512_mask_storeu_pd(dst + c, lanes, res);
            }
        }
    }
}

static inline void emit_crt_tile_1024_chunks(
    const ozaki_amx_moduli_t *tbl, int s, int r_lim, int c_lim, int chunk_start,
    const uint8_t *tile_rem_base, const uint8_t *next_tile_rem,
    const int32_t *mu_row, const int32_t *nu_col,
    double *C_tile, const double *next_C_tile, int ldc, int use_nt, double alpha, double beta) {
    const bool use_2limb = (s <= 10 && tbl->M_52[2] == 0ULL);
    const bool unit_ab = (alpha == 1.0 && beta == 0.0);
    const bool read_c = (beta != 0.0);
    const bool nt_ok = (!read_c) && (use_nt != 0) && (r_lim == 32) && (c_lim == 32) &&
                       ((((uintptr_t)C_tile) & 63u) == 0u) &&
                       ((((size_t)ldc * sizeof(double)) & 63u) == 0u);
    if (s >= CRT208_MIN_S) {
        emit_crt208_tile_1024_chunks(tbl, r_lim, c_lim, chunk_start, tile_rem_base,
                                    next_tile_rem, mu_row, nu_col, C_tile, ldc, nt_ok, alpha, beta);
        return;
    }
#if OZAKI_ASM_PROFILE == OZAKI_ASM_A
    if (chunk_start == 0 && s >= 11 && s <= CRT_PACK128_MAX_S &&
        r_lim > 0 && c_lim > 0 && r_lim <= 32 && c_lim <= 32) {
        ifma_crt_tile1024_args_t cargs = {
            tile_rem_base,
            next_tile_rem,
            C_tile,
            next_C_tile,
            mu_row,
            nu_col,
            &tbl->w156[0][0],
            &tbl->M_52[0],
            (int64_t)s,
            (int64_t)r_lim,
            (int64_t)c_lim,
            (int64_t)ldc * (int64_t)sizeof(double),
            (int64_t)(nt_ok ? 1 : 0),
            alpha,
            beta
        };
        ifma_crt_tile1024_asm(&cargs);
        return;
    }
#else
    if (chunk_start == 0 && r_lim == 32 && c_lim == 32 &&
        (use_2limb || (s >= 11 && s <= CRT_PACK128_MAX_S))) {
        const crt_tile_epilogue_t epilogue = {alpha, beta, nt_ok, unit_ab, read_c};
        emit_crt_row32_tile_1024(tbl, tile_rem_base, next_tile_rem, mu_row, nu_col,
                                 C_tile, next_C_tile, ldc, &epilogue, use_2limb);
        return;
    }
#endif
    const __m512d v_alpha = _mm512_set1_pd(alpha);
    const __m512d v_beta = _mm512_set1_pd(beta);

    if (chunk_start > 0 && r_lim == 32 && c_lim == 32) {
        for (int ch = chunk_start; ch < 128; ++ch) {
            int r = ch >> 2;
            int c = (ch & 3) * 8;
            if (next_tile_rem && (ch & 3) == 0) {
                prefetch_next_rem_row(next_tile_rem, r, s);
            }
            const __m512i v_mui = _mm512_set1_epi64((long long)mu_row[r]);
            __m256i v_nu32 = _mm256_loadu_si256((const __m256i *)(nu_col + c));
            __m512i v_scale = _mm512_add_epi64(v_mui, _mm512_cvtepi32_epi64(v_nu32));
            __m512d res = use_2limb
                ? crt104_vec8(tbl, crt_tile_input(tile_rem_base, (size_t)ch * 8u), 0xff, v_scale)
                : crt156_vec8(tbl, crt_tile_input(tile_rem_base, (size_t)ch * 8u), 0xff, v_scale);
            double *dst = C_tile + (size_t)r * (size_t)ldc + (size_t)c;
            store_crt_vec8(dst, res, unit_ab, read_c, nt_ok, v_alpha, v_beta);
        }
        return;
    }

    if (read_c) {
        int pre_rows = (r_lim < 4) ? r_lim : 4;
        for (int pr = 0; pr < pre_rows; ++pr) {
            prefetchw_c_tile_row(C_tile + (size_t)pr * (size_t)ldc, c_lim);
        }
    }

    for (int r = 0; r < r_lim; ++r) {
        if (next_tile_rem && r < 32) {
            prefetch_next_rem_row(next_tile_rem, r, s);
        }
        if (read_c) {
            if (r + 4 < r_lim) {
                prefetchw_c_tile_row(C_tile + (size_t)(r + 4) * (size_t)ldc, c_lim);
            } else if (next_C_tile != NULL && r_lim == 32) {
                prefetchw_c_tile_row(next_C_tile + (size_t)(r + 4 - r_lim) * (size_t)ldc, 32);
            }
        }
        const __m512i v_mui = _mm512_set1_epi64((long long)mu_row[r]);
        double *c_out_row = C_tile + (size_t)r * (size_t)ldc;
        const size_t row_off = (size_t)r * 32u;

        int c = 0;
        for (; c + 16 <= c_lim; c += 16) {
            __m512i v_sa = _mm512_add_epi64(v_mui, _mm512_cvtepi32_epi64(_mm256_loadu_si256((const __m256i *)(nu_col + c))));
            __m512i v_sb = _mm512_add_epi64(v_mui, _mm512_cvtepi32_epi64(_mm256_loadu_si256((const __m256i *)(nu_col + c + 8))));
            __m512d res_a, res_b;
            if (use_2limb) {
                crt104_pair(tbl, crt_tile_input(tile_rem_base, row_off + (size_t)c), v_sa, v_sb, &res_a, &res_b);
            } else {
                crt156_pair(tbl, crt_tile_input(tile_rem_base, row_off + (size_t)c), v_sa, v_sb, &res_a, &res_b);
            }
            store_crt_vec8(c_out_row + c, res_a, unit_ab, read_c, nt_ok, v_alpha, v_beta);
            store_crt_vec8(c_out_row + c + 8, res_b, unit_ab, read_c, nt_ok, v_alpha, v_beta);
        }
        for (; c < c_lim; c += 8) {
            __m256i v_nu32 = _mm256_loadu_si256((const __m256i *)(nu_col + c));
            __m512i v_scale = _mm512_add_epi64(v_mui, _mm512_cvtepi32_epi64(v_nu32));
            __m512d res = use_2limb
                ? crt104_vec8(tbl, crt_tile_input(tile_rem_base, row_off + (size_t)c), 0xff, v_scale)
                : crt156_vec8(tbl, crt_tile_input(tile_rem_base, row_off + (size_t)c), 0xff, v_scale);
            if (c + 8 <= c_lim) {
                store_crt_vec8(c_out_row + c, res, unit_ab, read_c, nt_ok, v_alpha, v_beta);
            } else {
                __mmask8 km = (__mmask8)((1U << (unsigned)(c_lim - c)) - 1U);
                if (!unit_ab) {
                    if (read_c) {
                        __m512d c_old = _mm512_maskz_loadu_pd(km, c_out_row + c);
                        res = _mm512_fmadd_pd(v_alpha, res, _mm512_mul_pd(v_beta, c_old));
                    } else {
                        res = _mm512_mul_pd(v_alpha, res);
                    }
                }
                _mm512_mask_storeu_pd(c_out_row + c, km, res);
            }
        }
    }
}

static inline void emit_crt_macro_tiled1024(
    const ozaki_amx_moduli_t *tbl, int s, int m_eff, int n_eff,
    int m_sub_cnt, int n_sub_cnt, const uint8_t *macro_rem_base,
    const int32_t *mu_base, const int32_t *nu_base, double *C_base, int ldc, int use_nt,
    double alpha, double beta) {
    const int total_tiles = m_sub_cnt * n_sub_cnt;
    for (int ms = 0; ms < m_sub_cnt; ++ms) {
        int i_sub = ms * 32;
        int r_lim = (m_eff - i_sub < 32) ? (m_eff - i_sub) : 32;
        for (int ns = 0; ns < n_sub_cnt; ++ns) {
            int j_sub = ns * 32;
            int c_lim = (n_eff - j_sub < 32) ? (n_eff - j_sub) : 32;
            int tile_idx = ms * n_sub_cnt + ns;
            const uint8_t *tile_rem_base = macro_rem_base + (size_t)tile_idx * (size_t)s * 1024u;
            const uint8_t *next_tile_rem = (tile_idx + 1 < total_tiles)
                ? (macro_rem_base + (size_t)(tile_idx + 1) * (size_t)s * 1024u)
                : NULL;
            double *c_tile_ptr = C_base + (size_t)i_sub * (size_t)ldc + (size_t)j_sub;
            const double *next_c_ptr = (ns + 1 < n_sub_cnt && r_lim == 32 && j_sub + 64 <= n_eff)
                ? (c_tile_ptr + 32) : NULL;
            emit_crt_tile_1024_chunks(
                tbl, s, r_lim, c_lim, 0, tile_rem_base, next_tile_rem,
                mu_base + i_sub, nu_base + j_sub,
                c_tile_ptr, next_c_ptr, ldc, use_nt, alpha, beta);
        }
    }
}
