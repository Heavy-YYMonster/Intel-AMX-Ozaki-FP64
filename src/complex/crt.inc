/* ============================================================================
 * 5. Complex CRT reconstruction and BLAS output
 * ============================================================================ */

typedef struct {
    int M, N, Mp, Np, ldc;
    ozaki_complex64_t alpha, beta;
    const ozaki_amx_moduli_t *tbl;
    const ozaki_z2m_moduli_table_t *ztbl;
    const z2m_sock_ws_t *ws;
    ozaki_complex64_t *C;
} z_crt_ctx_t;

static inline __attribute__((always_inline)) __m512d z2m_round_156(
    crt156_t z, __m512i v_scale_shift, __mmask8 k_neg) {
    const __m512i zero = _mm512_setzero_si512();
    const __m512i one = _mm512_set1_epi64(1);

    /* Pack full 156-bit unsigned integer into (Z_top [128..155], Z_mid [64..127], Z_lo [0..63])
     * and perform exact single-rounding integer RNE to binary64 (independent of MXCSR). */
    __m512i Z_lo  = _mm512_or_si512(z.lo, _mm512_slli_epi64(z.mid, 52));
    __m512i Z_mid = _mm512_or_si512(_mm512_srli_epi64(z.mid, 12), _mm512_slli_epi64(z.hi, 40));
    __m512i Z_top = _mm512_srli_epi64(z.hi, 24);

    const __mmask8 k1 = _mm512_test_epi64_mask(Z_mid, Z_mid);
    const __mmask8 k2 = _mm512_test_epi64_mask(Z_top, Z_top);
    __m512i high = _mm512_mask_mov_epi64(Z_lo, k1, Z_mid);
    high = _mm512_mask_mov_epi64(high, k2, Z_top);
    __m512i next = _mm512_maskz_mov_epi64(k1, Z_lo);
    next = _mm512_mask_mov_epi64(next, k2, Z_mid);
    __m512i lower = _mm512_maskz_mov_epi64(k2, Z_lo);
    __m512i top_bit = _mm512_mask_mov_epi64(_mm512_set1_epi64(63), k1, _mm512_set1_epi64(127));
    top_bit = _mm512_mask_mov_epi64(top_bit, k2, _mm512_set1_epi64(191));

    __m512i lz = _mm512_lzcnt_epi64(high);
    __m512i head = _mm512_shldv_epi64(high, next, lz);
    lower = _mm512_or_si512(lower, _mm512_sllv_epi64(next, lz));
    __m512i exp = _mm512_sub_epi64(_mm512_sub_epi64(top_bit, lz), v_scale_shift);
    __m512i exp_from_min = _mm512_add_epi64(exp, _mm512_set1_epi64(1022));
    /* For normal results the leading bit fixes the conversion ulp at 2^11.
     * Jam the lower bits so that exact midpoints remain distinguishable.
     * Adjusting the exponent after RN also handles carry to infinity. */
    __mmask8 normal = _mm512_cmplt_epu64_mask(exp_from_min, _mm512_set1_epi64(2046));
    if ((normal & _mm512_test_epi64_mask(high, high)) == 0xff) {
        head = _mm512_mask_or_epi64(head, _mm512_test_epi64_mask(lower, lower), head, one);
        __m512d rounded = _mm512_cvt_roundepu64_pd(head, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        __m512i bias = _mm512_slli_epi64(_mm512_sub_epi64(exp, _mm512_set1_epi64(63)), 52);
        __m512i value = _mm512_add_epi64(_mm512_castpd_si512(rounded), bias);
        return _mm512_castsi512_pd(_mm512_mask_or_epi64(value, k_neg, value, _mm512_set1_epi64(INT64_MIN)));
    }
    __m512i subnormal_shift = _mm512_max_epi64(zero, _mm512_sub_epi64(zero, exp_from_min));
    subnormal_shift = _mm512_min_epi64(subnormal_shift, _mm512_set1_epi64(54));
    __m512i shift = _mm512_add_epi64(_mm512_set1_epi64(11), subnormal_shift);
    __m512i significand = _mm512_srlv_epi64(head, shift);
    __m512i guard = _mm512_and_si512(one, _mm512_srlv_epi64(head, _mm512_sub_epi64(shift, one)));
    __m512i rem_shift = _mm512_max_epi64(zero, _mm512_sub_epi64(_mm512_set1_epi64(65), shift));
    lower = _mm512_or_si512(lower, _mm512_sllv_epi64(head, rem_shift));
    lower = _mm512_or_si512(lower, _mm512_and_si512(significand, one));
    __mmask8 round = (__mmask8)(_mm512_test_epi64_mask(guard, guard) & _mm512_test_epi64_mask(lower, lower));
    significand = _mm512_mask_add_epi64(significand, round, significand, one);

    __m512i biased = _mm512_max_epi64(zero, exp_from_min);
    __m512i bits = _mm512_add_epi64(_mm512_slli_epi64(biased, 52), significand);
    __mmask8 overflow = _mm512_cmp_epi64_mask(exp, _mm512_set1_epi64(1024), _MM_CMPINT_NLT);
    bits = _mm512_mask_mov_epi64(bits, overflow, _mm512_set1_epi64(0x7ff0000000000000LL));
    __mmask8 nonzero = _mm512_test_epi64_mask(high, high);
    bits = _mm512_maskz_mov_epi64(nonzero, bits);
    bits = _mm512_mask_or_epi64(bits, (__mmask8)(k_neg & nonzero), bits, _mm512_set1_epi64(INT64_MIN));
    return _mm512_castsi512_pd(bits);
}

static inline __attribute__((always_inline)) __m512d crt_ifma156_finish_8(
    crt156_t a, __m512i v_scale_shift, crt156_t modulus) {
    __mmask8 k_neg;
    crt156_t raw;
    crt156_t z = crt156_magnitude(a, modulus, &k_neg, &raw);
    __m512i away_from_half = _mm512_or_si512(
        _mm512_xor_si512(raw.hi, _mm512_set1_epi64(1LL << 51)),
        _mm512_srli_epi64(raw.lo, 12));
    away_from_half = _mm512_or_si512(away_from_half, raw.mid);
    k_neg = (__mmask8)(k_neg & _mm512_test_epi64_mask(away_from_half, away_from_half));
    return z2m_round_156(z, v_scale_shift, k_neg);
}

typedef struct {
    ozaki_complex64_t alpha, beta;
    bool alpha_is_one, beta_is_zero, beta_is_one, nt;
} z_output_t;

static inline z_output_t z_output_options(const z_crt_ctx_t *ctx) {
    bool beta_zero = ctx->beta.re == 0.0 && ctx->beta.im == 0.0;
    return (z_output_t){
        ctx->alpha, ctx->beta,
        ctx->alpha.re == 1.0 && ctx->alpha.im == 0.0,
        beta_zero,
        ctx->beta.re == 1.0 && ctx->beta.im == 0.0,
        beta_zero && (size_t)ctx->M * ctx->N * sizeof(*ctx->C) > (32u << 20)
    };
}

/* Single write to C, including the masked tail. Never read C for beta = 0. */
static inline __attribute__((always_inline)) void z_emit8(
    ozaki_complex64_t *dst_c, int count, __m512d qr_d, __m512d qi_d, const z_output_t *out) {
    const __m512i idx_lo = _mm512_setr_epi64(0, 8, 1, 9, 2, 10, 3, 11);
    const __m512i idx_hi = _mm512_setr_epi64(4, 12, 5, 13, 6, 14, 7, 15);
    __m512d pr_d, pi_d;
    if (out->alpha_is_one) {
        pr_d = qr_d;
        pi_d = qi_d;
    } else {
        __m512d ar = _mm512_set1_pd(out->alpha.re);
        __m512d ai = _mm512_set1_pd(out->alpha.im);
        pr_d = _mm512_fmsub_pd(ar, qr_d, _mm512_mul_pd(ai, qi_d));
        pi_d = _mm512_fmadd_pd(ar, qi_d, _mm512_mul_pd(ai, qr_d));
    }

    __m512d out_r, out_i;
    if (out->beta_is_zero) {
        out_r = pr_d;
        out_i = pi_d;
    } else {
        __m512d cr_d, ci_d;
        load_z8(dst_c, count, &cr_d, &ci_d);
        if (out->beta_is_one) {
            out_r = _mm512_add_pd(pr_d, cr_d);
            out_i = _mm512_add_pd(pi_d, ci_d);
        } else {
            __m512d br = _mm512_set1_pd(out->beta.re);
            __m512d bi = _mm512_set1_pd(out->beta.im);
            __m512d bcr = _mm512_fmsub_pd(br, cr_d, _mm512_mul_pd(bi, ci_d));
            __m512d bci = _mm512_fmadd_pd(br, ci_d, _mm512_mul_pd(bi, cr_d));
            out_r = _mm512_add_pd(pr_d, bcr);
            out_i = _mm512_add_pd(pi_d, bci);
        }
    }

    __m512d z0 = _mm512_permutex2var_pd(out_r, idx_lo, out_i);
    __m512d z1 = _mm512_permutex2var_pd(out_r, idx_hi, out_i);
    double *dst_d = (double *)dst_c;
    if (count < 8) {
        _mm512_mask_storeu_pd(dst_d, z_pair_mask(count < 4 ? count : 4), z0);
        if (count > 4) _mm512_mask_storeu_pd(dst_d + 8, z_pair_mask(count - 4), z1);
    } else if (out->nt && (((uintptr_t)dst_d & 63u) == 0u)) {
        _mm512_stream_pd(dst_d,     z0);
        _mm512_stream_pd(dst_d + 8, z1);
    } else {
        _mm512_storeu_pd(dst_d,     z0);
        _mm512_storeu_pd(dst_d + 8, z1);
    }
}

static inline void prefetchw_z_tile_row(const ozaki_complex64_t *row_ptr, int c_lim) {
    const char *cp = (const char *)row_ptr;
    __builtin_prefetch(cp + 0,   1, 3);
    if (c_lim > 4)  __builtin_prefetch(cp + 64,  1, 3);
    if (c_lim > 8)  __builtin_prefetch(cp + 128, 1, 3);
    if (c_lim > 12) __builtin_prefetch(cp + 192, 1, 3);
    if (c_lim > 16) __builtin_prefetch(cp + 256, 1, 3);
    if (c_lim > 20) __builtin_prefetch(cp + 320, 1, 3);
    if (c_lim > 24) __builtin_prefetch(cp + 384, 1, 3);
    if (c_lim > 28) __builtin_prefetch(cp + 448, 1, 3);
}

typedef struct {
    size_t begin, end;
} z_tile_range_t;

static inline z_tile_range_t z_crt_range(ozaki_amx_plan_t *plan, int tid, const z_crt_ctx_t *ctx) {
    size_t total = (size_t)(ctx->Mp / 32) * (ctx->Np / 32);
    size_t threads = ozaki_amx_plan_active_nthreads(plan);
    size_t count = total / threads, rem = total % threads;
    size_t id = (size_t)tid;
    size_t begin = id * count + (id < rem ? id : rem);
    return (z_tile_range_t){begin, begin + count + (id < rem)};
}

/* Continuous 64B prefetch of the next tile's 1024B residue planes, spread
 * across all 32 rows (matches real prefetch_next_rem_row in src/amx/crt.inc). */
static inline void z_prefetch_next_rem_row(const uint8_t *next_rem, int r, int s) {
    const int half = (s + 1) >> 1;
    const int t0 = (r & 1) * half;
    const int limit = (t0 + half < s) ? (t0 + half) : s;
    const size_t line_off = (size_t)(r >> 1) * 64u;
    for (int t = t0; t < limit; ++t) {
        _mm_prefetch((const char *)(next_rem + (size_t)t * 1024u + line_off), _MM_HINT_T1);
    }
}

typedef struct __attribute__((aligned(64))) {
    uint64_t m;
    uint64_t wr[3];
    uint64_t wi[3];
    uint64_t pad;
} z2m_crt_slice_t;

/* Exact base-2^52 CRT weight round(2^156 * (y mod m) / m) mod 2^156.
 * Folding inv2 and inv2r into wr/wi eliminates per-element Barrett reduction
 * while keeping |M * err| < 3e-5 << 0.5 for all s <= 18. */
static inline void z2m_weight156(uint32_t y, uint32_t m, uint64_t out[3]) {
    const uint64_t mask52 = (1ULL << 52) - 1ULL;
    uint64_t rem = (uint64_t)(y % m);
    for (int i = 2; i >= 0; --i) {
        uint64_t num = rem << 52;
        out[i] = num / (uint64_t)m;
        rem = num % (uint64_t)m;
    }
    if (rem * 2ULL >= (uint64_t)m) {
        uint64_t carry = 1ULL;
        for (int i = 0; i < 3; ++i) {
            uint64_t v = out[i] + carry;
            out[i] = v & mask52;
            carry = v >> 52;
        }
    }
}

/* Four independent 156-bit accumulators (ra, rb, ia, ib = 12 ZMMs) match
 * real crt156_tile_row32, hiding IFMA latency with zero ZMM spills. */
static __attribute__((noinline)) void z2m_crt_pair16(
    const uint8_t *plus, const uint8_t *minus, int s, const z2m_crt_slice_t *sl,
    int32_t mu_i, const int32_t *nu, const uint64_t M_52[3], const z_output_t *out,
    ozaki_complex64_t *dst) {
    const __m512i zero = _mm512_setzero_si512();
    crt156_t ra = {zero, zero, zero}, rb = ra, ia = ra, ib = ra;
    for (int t = 0; t < s; ++t) {
        const uint8_t *p = plus + (size_t)t * 1024u;
        const uint8_t *m = minus + (size_t)t * 1024u;
        const __m512i vm = _mm512_set1_epi64((long long)sl[t].m);
        const crt156_t wr = crt156_broadcast(sl[t].wr);
        const crt156_t wi = crt156_broadcast(sl[t].wi);
        const __m512i cpa = _mm512_cvtepu8_epi64(_mm_loadl_epi64((const __m128i *)(p + 0)));
        const __m512i cma = _mm512_cvtepu8_epi64(_mm_loadl_epi64((const __m128i *)(m + 0)));
        const __m512i cpb = _mm512_cvtepu8_epi64(_mm_loadl_epi64((const __m128i *)(p + 8)));
        const __m512i cmb = _mm512_cvtepu8_epi64(_mm_loadl_epi64((const __m128i *)(m + 8)));
        crt156_add(&ra, _mm512_add_epi64(cpa, cma), wr);
        crt156_add(&rb, _mm512_add_epi64(cpb, cmb), wr);
        crt156_add(&ia, _mm512_sub_epi64(_mm512_add_epi64(cpa, vm), cma), wi);
        crt156_add(&ib, _mm512_sub_epi64(_mm512_add_epi64(cpb, vm), cmb), wi);
    }
    const crt156_t modulus = crt156_broadcast(M_52);
    const __m512i mu = _mm512_set1_epi64((long long)mu_i);
    const __m512i sh0 = _mm512_add_epi64(mu, _mm512_cvtepi32_epi64(_mm256_loadu_si256((const __m256i *)(nu + 0))));
    const __m512d re0 = crt_ifma156_finish_8(ra, sh0, modulus);
    const __m512d im0 = crt_ifma156_finish_8(ia, sh0, modulus);
    z_emit8(dst, 8, re0, im0, out);
    const __m512i sh1 = _mm512_add_epi64(mu, _mm512_cvtepi32_epi64(_mm256_loadu_si256((const __m256i *)(nu + 8))));
    const __m512d re1 = crt_ifma156_finish_8(rb, sh1, modulus);
    const __m512d im1 = crt_ifma156_finish_8(ib, sh1, modulus);
    z_emit8(dst + 8, 8, re1, im1, out);
}

static __attribute__((noinline)) void z2m_crt_tail8(
    const uint8_t *plus, const uint8_t *minus, int s, const z2m_crt_slice_t *sl,
    int32_t mu_i, const int32_t *nu, const uint64_t M_52[3], const z_output_t *out,
    ozaki_complex64_t *dst, int count) {
    const __m512i zero = _mm512_setzero_si512();
    crt156_t ra = {zero, zero, zero}, ia = ra;
    for (int t = 0; t < s; ++t) {
        const __m512i cp = _mm512_cvtepu8_epi64(_mm_loadl_epi64((const __m128i *)(plus + (size_t)t * 1024u)));
        const __m512i cm = _mm512_cvtepu8_epi64(_mm_loadl_epi64((const __m128i *)(minus + (size_t)t * 1024u)));
        const __m512i vm = _mm512_set1_epi64((long long)sl[t].m);
        crt156_add(&ra, _mm512_add_epi64(cp, cm), crt156_broadcast(sl[t].wr));
        crt156_add(&ia, _mm512_sub_epi64(_mm512_add_epi64(cp, vm), cm), crt156_broadcast(sl[t].wi));
    }
    const crt156_t modulus = crt156_broadcast(M_52);
    const __m512i mu = _mm512_set1_epi64((long long)mu_i);
    const __m512i sh = _mm512_add_epi64(mu, _mm512_cvtepi32_epi64(_mm256_loadu_si256((const __m256i *)nu)));
    const __m512d re = crt_ifma156_finish_8(ra, sh, modulus);
    const __m512d im = crt_ifma156_finish_8(ia, sh, modulus);
    z_emit8(dst, count, re, im, out);
}

static void task_z2m_crt_complex(ozaki_amx_plan_t *plan, int tid, void *raw_ctx) {
    const z_crt_ctx_t *ctx = raw_ctx;
    const z2m_sock_ws_t *ws = ctx->ws;
    const ozaki_z2m_moduli_table_t *ztbl = ctx->ztbl;
    const ozaki_amx_moduli_t *tbl = ctx->tbl;
    const int s = tbl->s, M = ctx->M, N = ctx->N, ldc = ctx->ldc;
    const int n_tiles = ctx->Np / 32;
    const z_output_t out = z_output_options(ctx);

    /* One cache line per slice for the 64-bit broadcasts. */
    z2m_crt_slice_t sl[OZAKI_Z2M_MAX_MODULI];
    for (int t = 0; t < s; ++t) {
        uint32_t m = ztbl->m[t];
        sl[t].m = (uint64_t)m;
        z2m_weight156((uint32_t)tbl->y_inv[t] * (uint32_t)ztbl->inv2[t], m, sl[t].wr);
        z2m_weight156((uint32_t)tbl->y_inv[t] * (uint32_t)ztbl->inv2r[t], m, sl[t].wi);
        sl[t].pad = 0ULL;
    }

    const size_t tile_bytes = (size_t)s * 1024u;
    z_tile_range_t range = z_crt_range(plan, tid, ctx);
    for (size_t ti = range.begin; ti < range.end; ++ti) {
        int mp = (int)(ti / (size_t)n_tiles);
        int np = (int)(ti % (size_t)n_tiles);
        int i0 = mp * 32;
        int j0 = np * 32;
        int r_lim = (M - i0 < 32) ? (M - i0) : 32;
        int c_lim = (N - j0 < 32) ? (N - j0) : 32;

        const uint8_t *rem_p_tile = ws->c_rem_plus  + ti * tile_bytes;
        const uint8_t *rem_m_tile = ws->c_rem_minus + ti * tile_bytes;
        const uint8_t *next_p_tile = (ti + 1u < range.end) ? (rem_p_tile + tile_bytes) : NULL;
        const uint8_t *next_m_tile = (ti + 1u < range.end) ? (rem_m_tile + tile_bytes) : NULL;
        const int32_t *mu_base = ws->rows.re + i0;
        const int32_t *nu_base = ws->cols.re + j0;
        ozaki_complex64_t *C_tile = ctx->C + (size_t)i0 * (size_t)ldc + (size_t)j0;
        ozaki_complex64_t *next_C_tile = NULL;
        int next_c_lim = 32, next_r_lim = 0;
        if (ti + 1u < range.end) {
            size_t nti = ti + 1u;
            int nmp = (int)(nti / (size_t)n_tiles);
            int nnp = (int)(nti % (size_t)n_tiles);
            int ni0 = nmp * 32;
            int nj0 = nnp * 32;
            next_C_tile = ctx->C + (size_t)ni0 * (size_t)ldc + (size_t)nj0;
            next_r_lim = M - ni0 < 32 ? M - ni0 : 32;
            next_c_lim = (N - nj0 < 32) ? (N - nj0) : 32;
        }

        if (!out.beta_is_zero) {
            for (int r = 0; r < r_lim && r < 4; ++r) {
                prefetchw_z_tile_row(C_tile + (size_t)r * ldc, c_lim);
            }
        }
        for (int r = 0; r < r_lim; ++r) {
            if (next_p_tile) {
                z_prefetch_next_rem_row(next_p_tile, r, s);
                z_prefetch_next_rem_row(next_m_tile, r, s);
            }
            if (!out.beta_is_zero) {
                if (r + 4 < r_lim) {
                    prefetchw_z_tile_row(C_tile + (size_t)(r + 4) * (size_t)ldc, c_lim);
                } else if (r + 4 - r_lim < next_r_lim) {
                    /* The next tile can have fewer than four rows. */
                    prefetchw_z_tile_row(next_C_tile + (size_t)(r + 4 - r_lim) * (size_t)ldc, next_c_lim);
                }
            }
            ozaki_complex64_t *C_row = C_tile + (size_t)r * (size_t)ldc;
            const size_t row_off = (size_t)r * 32u;

            int j = 0;
            for (; j + 16 <= c_lim; j += 16) {
                z2m_crt_pair16(rem_p_tile + row_off + (size_t)j,
                               rem_m_tile + row_off + (size_t)j,
                               s, sl, mu_base[r], nu_base + j, tbl->M_52, &out, C_row + j);
            }
            for (; j < c_lim; j += 8) {
                int count = c_lim - j < 8 ? c_lim - j : 8;
                z2m_crt_tail8(rem_p_tile + row_off + (size_t)j,
                              rem_m_tile + row_off + (size_t)j,
                              s, sl, mu_base[r], nu_base + j, tbl->M_52, &out, C_row + j, count);
            }
        }
    }
    if (out.nt) _mm_sfence();
}

/* ============================================================================
 * Private 4M 208-bit CRT + Exact Deferred Add/Sub (single-rounded binary64)
 * ============================================================================ */

typedef struct {
    __m512i d0, d1, d2, d3;
} zcrt208_t;

typedef struct {
    __m512i u0, u1, u2;
    __mmask8 neg;
} zcrt_words_t;

typedef struct {
    uint64_t w[4];
} z_u256_t;

static inline zcrt208_t zcrt208_zero(void) {
    const __m512i z = _mm512_setzero_si512();
    return (zcrt208_t){z, z, z, z};
}

static inline zcrt208_t zcrt208_broadcast(const uint64_t d[4]) {
    return (zcrt208_t){
        _mm512_set1_epi64((long long)d[0]),
        _mm512_set1_epi64((long long)d[1]),
        _mm512_set1_epi64((long long)d[2]),
        _mm512_set1_epi64((long long)d[3])
    };
}

static inline __attribute__((always_inline)) void zcrt208_add(
    zcrt208_t *a, __m512i r, zcrt208_t w) {
    a->d0 = _mm512_madd52lo_epu64(a->d0, r, w.d0);
    a->d1 = _mm512_madd52hi_epu64(a->d1, r, w.d0);
    a->d1 = _mm512_madd52lo_epu64(a->d1, r, w.d1);
    a->d2 = _mm512_madd52hi_epu64(a->d2, r, w.d1);
    a->d2 = _mm512_madd52lo_epu64(a->d2, r, w.d2);
    a->d3 = _mm512_madd52hi_epu64(a->d3, r, w.d2);
    a->d3 = _mm512_madd52lo_epu64(a->d3, r, w.d3);
}

static inline zcrt_words_t zcrt_pack156_words(crt156_t z, __mmask8 neg) {
    const __m512i u0 = _mm512_or_si512(z.lo, _mm512_slli_epi64(z.mid, 52));
    const __m512i u1 = _mm512_or_si512(_mm512_srli_epi64(z.mid, 12), _mm512_slli_epi64(z.hi, 40));
    const __m512i u2 = _mm512_srli_epi64(z.hi, 24);
    return (zcrt_words_t){u0, u1, u2, neg};
}

static inline zcrt_words_t zcrt156_recover_words(crt156_t a, crt156_t mod) {
    __mmask8 k_neg;
    crt156_t raw;
    crt156_t z = crt156_magnitude(a, mod, &k_neg, &raw);
    __m512i away_from_half = _mm512_or_si512(
        _mm512_xor_si512(raw.hi, _mm512_set1_epi64(1LL << 51)),
        _mm512_srli_epi64(raw.lo, 12));
    away_from_half = _mm512_or_si512(away_from_half, raw.mid);
    __mmask8 out_neg = k_neg & _mm512_test_epi64_mask(away_from_half, away_from_half);
    return zcrt_pack156_words(z, out_neg);
}

static inline zcrt_words_t zcrt208_recover_words(zcrt208_t a, zcrt208_t m) {
    const __m512i mask52 = _mm512_set1_epi64((1LL << 52) - 1);
    const __m512i half = _mm512_set1_epi64(1LL << 51);
    a.d1 = _mm512_add_epi64(a.d1, _mm512_srli_epi64(a.d0, 52));
    a.d2 = _mm512_add_epi64(a.d2, _mm512_srli_epi64(a.d1, 52));
    a.d3 = _mm512_add_epi64(a.d3, _mm512_srli_epi64(a.d2, 52));
    a.d0 = _mm512_and_si512(a.d0, mask52);
    a.d1 = _mm512_and_si512(a.d1, mask52);
    a.d2 = _mm512_and_si512(a.d2, mask52);
    a.d3 = _mm512_and_si512(a.d3, mask52);

    __mmask8 neg = _mm512_test_epi64_mask(a.d3, half);
    __m512i away_from_half = _mm512_or_si512(_mm512_xor_si512(a.d3, half),
                                             _mm512_srli_epi64(a.d0, 12));
    away_from_half = _mm512_or_si512(away_from_half, _mm512_or_si512(a.d1, a.d2));
    __mmask8 out_neg = neg & _mm512_test_epi64_mask(away_from_half, away_from_half);

    a.d0 = _mm512_add_epi64(_mm512_mask_xor_epi64(a.d0, neg, a.d0, mask52),
                            _mm512_maskz_set1_epi64(neg, 1));
    a.d1 = _mm512_add_epi64(_mm512_mask_xor_epi64(a.d1, neg, a.d1, mask52),
                            _mm512_srli_epi64(a.d0, 52));
    a.d2 = _mm512_add_epi64(_mm512_mask_xor_epi64(a.d2, neg, a.d2, mask52),
                            _mm512_srli_epi64(a.d1, 52));
    a.d3 = _mm512_add_epi64(_mm512_mask_xor_epi64(a.d3, neg, a.d3, mask52),
                            _mm512_srli_epi64(a.d2, 52));
    a.d0 = _mm512_and_si512(a.d0, mask52);
    a.d1 = _mm512_and_si512(a.d1, mask52);
    a.d2 = _mm512_and_si512(a.d2, mask52);
    a.d3 = _mm512_and_si512(a.d3, mask52);

    __m512i p1 = _mm512_madd52hi_epu64(_mm512_setzero_si512(), a.d0, m.d0);
    p1 = _mm512_madd52lo_epu64(p1, a.d0, m.d1);
    p1 = _mm512_madd52lo_epu64(p1, a.d1, m.d0);

    __m512i p2 = _mm512_srli_epi64(p1, 52);
    p2 = _mm512_madd52hi_epu64(p2, a.d0, m.d1);
    p2 = _mm512_madd52hi_epu64(p2, a.d1, m.d0);
    p2 = _mm512_madd52lo_epu64(p2, a.d0, m.d2);
    p2 = _mm512_madd52lo_epu64(p2, a.d1, m.d1);
    p2 = _mm512_madd52lo_epu64(p2, a.d2, m.d0);

    __m512i p3 = _mm512_add_epi64(_mm512_srli_epi64(p2, 52), half);
    p3 = _mm512_madd52hi_epu64(p3, a.d0, m.d2);
    p3 = _mm512_madd52hi_epu64(p3, a.d1, m.d1);
    p3 = _mm512_madd52hi_epu64(p3, a.d2, m.d0);
    p3 = _mm512_madd52lo_epu64(p3, a.d0, m.d3);
    p3 = _mm512_madd52lo_epu64(p3, a.d1, m.d2);
    p3 = _mm512_madd52lo_epu64(p3, a.d2, m.d1);
    p3 = _mm512_madd52lo_epu64(p3, a.d3, m.d0);

    __m512i p4 = _mm512_srli_epi64(p3, 52);
    p4 = _mm512_madd52hi_epu64(p4, a.d0, m.d3);
    p4 = _mm512_madd52hi_epu64(p4, a.d1, m.d2);
    p4 = _mm512_madd52hi_epu64(p4, a.d2, m.d1);
    p4 = _mm512_madd52hi_epu64(p4, a.d3, m.d0);
    p4 = _mm512_madd52lo_epu64(p4, a.d1, m.d3);
    p4 = _mm512_madd52lo_epu64(p4, a.d2, m.d2);
    p4 = _mm512_madd52lo_epu64(p4, a.d3, m.d1);

    __m512i p5 = _mm512_srli_epi64(p4, 52);
    p5 = _mm512_madd52hi_epu64(p5, a.d1, m.d3);
    p5 = _mm512_madd52hi_epu64(p5, a.d2, m.d2);
    p5 = _mm512_madd52hi_epu64(p5, a.d3, m.d1);
    p5 = _mm512_madd52lo_epu64(p5, a.d2, m.d3);
    p5 = _mm512_madd52lo_epu64(p5, a.d3, m.d2);

    __m512i p6 = _mm512_srli_epi64(p5, 52);
    p6 = _mm512_madd52hi_epu64(p6, a.d2, m.d3);
    p6 = _mm512_madd52hi_epu64(p6, a.d3, m.d2);
    p6 = _mm512_madd52lo_epu64(p6, a.d3, m.d3);

    __m512i p7 = _mm512_madd52hi_epu64(_mm512_srli_epi64(p6, 52), a.d3, m.d3);
    __m512i z0 = _mm512_and_si512(p4, mask52);
    __m512i z1 = _mm512_and_si512(p5, mask52);
    __m512i z2 = _mm512_and_si512(p6, mask52);
    __m512i z3 = p7;
    __m512i u0 = _mm512_or_si512(z0, _mm512_slli_epi64(z1, 52));
    __m512i u1 = _mm512_or_si512(_mm512_srli_epi64(z1, 12), _mm512_slli_epi64(z2, 40));
    __m512i u2 = _mm512_or_si512(_mm512_srli_epi64(z2, 24), _mm512_slli_epi64(z3, 28));
    return (zcrt_words_t){u0, u1, u2, out_neg};
}

static inline int z_u192_bitlen(uint64_t u0, uint64_t u1, uint64_t u2) {
    if (u2) return 128 + (64 - __builtin_clzll(u2));
    if (u1) return 64  + (64 - __builtin_clzll(u1));
    if (u0) return        64 - __builtin_clzll(u0);
    return 0;
}

static inline z_u256_t z_u192_shl(uint64_t u0, uint64_t u1, uint64_t u2, int sh) {
    z_u256_t r = {{0, 0, 0, 0}};
    uint64_t src[3] = {u0, u1, u2};
    int ws = sh >> 6, bs = sh & 63;
    for (int i = 0; i < 3; ++i) {
        if (i + ws < 4) r.w[i + ws] |= src[i] << bs;
        if (bs && i + ws + 1 < 4) r.w[i + ws + 1] |= src[i] >> (64 - bs);
    }
    return r;
}

static inline z_u256_t z_u192_shr_sticky(uint64_t u0, uint64_t u1, uint64_t u2,
                                         int rsh, int *sticky) {
    z_u256_t r = {{0, 0, 0, 0}};
    if (rsh >= 192) {
        *sticky = ((u0 | u1 | u2) != 0ULL);
        return r;
    }
    uint64_t src[3] = {u0, u1, u2};
    int ws = rsh >> 6, bs = rsh & 63;
    uint64_t dropped = 0ULL;
    for (int i = 0; i < ws; ++i) dropped |= src[i];
    if (bs) dropped |= src[ws] & ((1ULL << bs) - 1ULL);
    *sticky = (dropped != 0ULL);
    for (int i = ws; i < 3; ++i) {
        r.w[i - ws] |= src[i] >> bs;
        if (bs && i + 1 < 3) r.w[i - ws] |= src[i + 1] << (64 - bs);
    }
    return r;
}

static inline z_u256_t z_u256_add(z_u256_t a, z_u256_t b) {
    z_u256_t r;
    uint64_t c = 0ULL;
    for (int i = 0; i < 4; ++i) {
        uint64_t t = a.w[i] + b.w[i];
        uint64_t c1 = (t < a.w[i]);
        uint64_t s = t + c;
        uint64_t c2 = (s < t);
        r.w[i] = s;
        c = c1 | c2;
    }
    return r;
}

static inline int z_u256_ge(z_u256_t a, z_u256_t b) {
    for (int i = 3; i >= 0; --i) {
        if (a.w[i] != b.w[i]) return a.w[i] > b.w[i];
    }
    return 1;
}

static inline z_u256_t z_u256_sub(z_u256_t a, z_u256_t b, uint64_t br) {
    z_u256_t r;
    for (int i = 0; i < 4; ++i) {
        uint64_t t = a.w[i] - b.w[i];
        uint64_t b1 = (a.w[i] < b.w[i]);
        uint64_t d = t - br;
        uint64_t b2 = (t < br);
        r.w[i] = d;
        br = b1 | b2;
    }
    return r;
}

static inline double z_u256_round_f64(z_u256_t w, int64_t h, int neg, int sticky) {
    int blen = 0;
    for (int i = 3; i >= 0; --i) {
        if (w.w[i]) {
            blen = i * 64 + (64 - __builtin_clzll(w.w[i]));
            break;
        }
    }
    if (blen == 0) return 0.0;
    int64_t exp = h + (int64_t)blen - 1;
    if (exp >= 1024) return neg ? -INFINITY : INFINITY;
    int64_t exp_from_min = exp + 1022;
    int64_t sub_shift = (exp_from_min < 0) ? -exp_from_min : 0;
    if (sub_shift > 53) return neg ? -0.0 : 0.0;

    int ms = (blen - 1) >> 6;
    int lz = 63 - ((blen - 1) & 63);
    uint64_t high = w.w[ms];
    uint64_t next = (ms > 0) ? w.w[ms - 1] : 0ULL;
    uint64_t head = lz ? ((high << lz) | (next >> (64 - lz))) : high;
    uint64_t low = (sticky != 0) ? 1ULL : 0ULL;
    low |= (next << lz);
    for (int i = 0; i < ms - 1; ++i) low |= w.w[i];

    int shift = 11 + (int)sub_shift;
    uint64_t sig = (shift >= 64) ? 0ULL : (head >> shift);
    uint64_t guard = (head >> (shift - 1)) & 1ULL;
    uint64_t frac = head << (65 - shift);
    if (guard && ((frac | low | (sig & 1ULL)) != 0ULL)) sig += 1ULL;
    uint64_t biased = (exp_from_min > 0) ? (uint64_t)exp_from_min : 0ULL;
    uint64_t bits = (biased << 52) + sig;
    if (neg) bits |= (1ULL << 63);
    double out;
    memcpy(&out, &bits, sizeof(out));
    return out;
}

static inline double z4m_dyadic_add_lane_f64(
    uint64_t a0, uint64_t a1, uint64_t a2, int64_t scale_a, int neg_a,
    uint64_t b0, uint64_t b1, uint64_t b2, int64_t scale_b, int neg_b) {
    int ba = z_u192_bitlen(a0, a1, a2);
    int bb = z_u192_bitlen(b0, b1, b2);
    if (ba == 0 && bb == 0) return 0.0;
    if (ba == 0) return z_u256_round_f64((z_u256_t){{b0, b1, b2, 0}}, -scale_b, neg_b, 0);
    if (bb == 0) return z_u256_round_f64((z_u256_t){{a0, a1, a2, 0}}, -scale_a, neg_a, 0);

    int64_t ea = -scale_a, eb = -scale_b;
    int64_t la = ea + (int64_t)ba, lb = eb + (int64_t)bb;
    uint64_t x0, x1, x2, y0, y1, y2;
    int nx, ny;
    int64_t ex, ey, lx;
    if (la >= lb) {
        x0 = a0; x1 = a1; x2 = a2; ex = ea; lx = la; nx = neg_a;
        y0 = b0; y1 = b1; y2 = b2; ey = eb; ny = neg_b;
    } else {
        x0 = b0; x1 = b1; x2 = b2; ex = eb; lx = lb; nx = neg_b;
        y0 = a0; y1 = a1; y2 = a2; ey = ea; ny = neg_a;
    }

    int64_t h = lx - 254;
    int sh_x = (int)(ex - h); /* 254 - bx in [62, 253] */
    int64_t sh_y = ey - h;
    z_u256_t xv = z_u192_shl(x0, x1, x2, sh_x);
    int same = (nx == ny);
    if (sh_y >= 0) {
        z_u256_t yv = z_u192_shl(y0, y1, y2, (int)sh_y);
        if (same) return z_u256_round_f64(z_u256_add(xv, yv), h, nx, 0);
        if (z_u256_ge(xv, yv)) return z_u256_round_f64(z_u256_sub(xv, yv, 0ULL), h, nx, 0);
        return z_u256_round_f64(z_u256_sub(yv, xv, 0ULL), h, ny, 0);
    }
    int sticky = 0;
    int rsh = (sh_y <= -192) ? 192 : (int)(-sh_y);
    z_u256_t yfl = z_u192_shr_sticky(y0, y1, y2, rsh, &sticky);
    z_u256_t w = same ? z_u256_add(xv, yfl) : z_u256_sub(xv, yfl, (uint64_t)sticky);
    return z_u256_round_f64(w, h, nx, sticky);
}

static inline __m512d zcrt_round_u256_vec8(
    __m512i w0, __m512i w1, __m512i w2, __m512i w3, __m512i scale, __mmask8 neg) {
    const __m512i zero = _mm512_setzero_si512();
    const __m512i one = _mm512_set1_epi64(1);
    const __mmask8 k1 = _mm512_test_epi64_mask(w1, w1);
    const __mmask8 k2 = _mm512_test_epi64_mask(w2, w2);
    const __mmask8 k3 = _mm512_test_epi64_mask(w3, w3);
    __m512i high = _mm512_mask_mov_epi64(w0, k1, w1);
    high = _mm512_mask_mov_epi64(high, k2, w2);
    high = _mm512_mask_mov_epi64(high, k3, w3);
    __m512i next = _mm512_maskz_mov_epi64(k1, w0);
    next = _mm512_mask_mov_epi64(next, k2, w1);
    next = _mm512_mask_mov_epi64(next, k3, w2);
    __m512i lower = _mm512_maskz_mov_epi64(k2, w0);
    lower = _mm512_mask_mov_epi64(lower, k3, _mm512_or_si512(w0, w1));
    __m512i top_bit = _mm512_mask_mov_epi64(_mm512_set1_epi64(63), k1, _mm512_set1_epi64(127));
    top_bit = _mm512_mask_mov_epi64(top_bit, k2, _mm512_set1_epi64(191));
    top_bit = _mm512_mask_mov_epi64(top_bit, k3, _mm512_set1_epi64(255));

    __m512i lz = _mm512_lzcnt_epi64(high);
    __m512i head = _mm512_shldv_epi64(high, next, lz);
    lower = _mm512_or_si512(lower, _mm512_sllv_epi64(next, lz));
    __m512i exp = _mm512_sub_epi64(_mm512_sub_epi64(top_bit, lz), scale);
    __m512i exp_from_min = _mm512_add_epi64(exp, _mm512_set1_epi64(1022));
    __m512i sub_shift = _mm512_max_epi64(zero, _mm512_sub_epi64(zero, exp_from_min));
    __m512i shift = _mm512_add_epi64(_mm512_set1_epi64(11), sub_shift);
    __mmask8 tiny = _mm512_cmp_epi64_mask(sub_shift, _mm512_set1_epi64(53), _MM_CMPINT_GT);
    __m512i significand = _mm512_srlv_epi64(head, shift);
    __m512i guard = _mm512_and_si512(one, _mm512_srlv_epi64(head, _mm512_sub_epi64(shift, one)));
    lower = _mm512_or_si512(lower, _mm512_sllv_epi64(head, _mm512_sub_epi64(_mm512_set1_epi64(65), shift)));
    lower = _mm512_or_si512(lower, _mm512_and_si512(significand, one));
    __mmask8 round = _mm512_test_epi64_mask(guard, guard) & _mm512_test_epi64_mask(lower, lower);
    significand = _mm512_mask_add_epi64(significand, round, significand, one);

    __m512i biased = _mm512_max_epi64(zero, exp_from_min);
    __m512i bits = _mm512_add_epi64(_mm512_slli_epi64(biased, 52), significand);
    bits = _mm512_maskz_mov_epi64((__mmask8)(~tiny & 0xff), bits);
    __mmask8 overflow = _mm512_cmp_epi64_mask(exp, _mm512_set1_epi64(1024), _MM_CMPINT_NLT);
    bits = _mm512_mask_mov_epi64(bits, overflow, _mm512_set1_epi64(0x7ff0000000000000LL));
    __mmask8 nonzero = _mm512_test_epi64_mask(high, high);
    bits = _mm512_maskz_mov_epi64(nonzero, bits);
    bits = _mm512_mask_or_epi64(bits, neg & nonzero, bits, _mm512_set1_epi64(INT64_MIN));
    return _mm512_castsi512_pd(bits);
}

/* Combine (-1)^neg_a * u_a * 2^(-scale_a) +/- (-1)^neg_b * u_b * 2^(-scale_b)
 * with a single integer IEEE-754 RNE rounding to binary64 (independent of
 * MXCSR rounding mode, matching real crt208_round_binary64). */
static inline __m512d z4m_add_words_round_f64(
    zcrt_words_t a, __m512i scale_a, zcrt_words_t b, __m512i scale_b, bool sub) {
    const __mmask8 neg_a = a.neg;
    const __mmask8 neg_b = sub ? (__mmask8)(~b.neg & 0xff) : b.neg;
    const __mmask8 eq_scale = _mm512_cmpeq_epi64_mask(scale_a, scale_b);
    if (__builtin_expect(eq_scale == 0xff, 1)) {
        const __m512i one = _mm512_set1_epi64(1);
        const __mmask8 same = (__mmask8)(~(neg_a ^ neg_b) & 0xff);
        __m512i s0 = _mm512_add_epi64(a.u0, b.u0);
        __mmask8 c0 = _mm512_cmplt_epu64_mask(s0, a.u0);
        __m512i t1 = _mm512_add_epi64(a.u1, b.u1);
        __mmask8 c1a = _mm512_cmplt_epu64_mask(t1, a.u1);
        __m512i s1 = _mm512_mask_add_epi64(t1, c0, t1, one);
        __mmask8 c1 = (__mmask8)(c1a | _mm512_cmplt_epu64_mask(s1, t1));
        __m512i t2 = _mm512_add_epi64(a.u2, b.u2);
        __mmask8 c2a = _mm512_cmplt_epu64_mask(t2, a.u2);
        __m512i s2 = _mm512_mask_add_epi64(t2, c1, t2, one);
        __mmask8 c2 = (__mmask8)(c2a | _mm512_cmplt_epu64_mask(s2, t2));
        __m512i s3 = _mm512_maskz_mov_epi64(c2, one);

        __mmask8 gt2 = _mm512_cmpgt_epu64_mask(a.u2, b.u2);
        __mmask8 eq2 = _mm512_cmpeq_epu64_mask(a.u2, b.u2);
        __mmask8 gt1 = _mm512_cmpgt_epu64_mask(a.u1, b.u1);
        __mmask8 eq1 = _mm512_cmpeq_epu64_mask(a.u1, b.u1);
        __mmask8 ge0 = _mm512_cmpge_epu64_mask(a.u0, b.u0);
        __mmask8 a_ge_b = (__mmask8)(gt2 | (eq2 & (gt1 | (eq1 & ge0))));
        __m512i x0 = _mm512_mask_mov_epi64(b.u0, a_ge_b, a.u0);
        __m512i x1 = _mm512_mask_mov_epi64(b.u1, a_ge_b, a.u1);
        __m512i x2 = _mm512_mask_mov_epi64(b.u2, a_ge_b, a.u2);
        __m512i y0 = _mm512_mask_mov_epi64(a.u0, a_ge_b, b.u0);
        __m512i y1 = _mm512_mask_mov_epi64(a.u1, a_ge_b, b.u1);
        __m512i y2 = _mm512_mask_mov_epi64(a.u2, a_ge_b, b.u2);

        __m512i d0 = _mm512_sub_epi64(x0, y0);
        __mmask8 br0 = _mm512_cmplt_epu64_mask(x0, y0);
        __m512i u1t = _mm512_sub_epi64(x1, y1);
        __mmask8 br1a = _mm512_cmplt_epu64_mask(x1, y1);
        __m512i d1 = _mm512_mask_sub_epi64(u1t, br0, u1t, one);
        __mmask8 br1 = (__mmask8)(br1a | _mm512_cmplt_epu64_mask(u1t, _mm512_maskz_mov_epi64(br0, one)));
        __m512i d2 = _mm512_sub_epi64(_mm512_sub_epi64(x2, y2), _mm512_maskz_mov_epi64(br1, one));

        __m512i w0 = _mm512_mask_blend_epi64(same, d0, s0);
        __m512i w1 = _mm512_mask_blend_epi64(same, d1, s1);
        __m512i w2 = _mm512_mask_blend_epi64(same, d2, s2);
        __m512i w3 = _mm512_maskz_mov_epi64(same, s3);
        __mmask8 d_neg = (__mmask8)((neg_a & a_ge_b) | (neg_b & ~a_ge_b));
        __mmask8 out_neg = (__mmask8)((neg_a & same) | (d_neg & ~same));
        return zcrt_round_u256_vec8(w0, w1, w2, w3, scale_a, out_neg);
    }

    _Alignas(64) uint64_t a0[8], a1[8], a2[8], b0[8], b1[8], b2[8];
    _Alignas(64) int64_t sa[8], sb[8];
    _Alignas(64) double out[8];
    _mm512_store_si512(a0, a.u0); _mm512_store_si512(a1, a.u1); _mm512_store_si512(a2, a.u2);
    _mm512_store_si512(b0, b.u0); _mm512_store_si512(b1, b.u1); _mm512_store_si512(b2, b.u2);
    _mm512_store_si512(sa, scale_a); _mm512_store_si512(sb, scale_b);
    for (int i = 0; i < 8; ++i) {
        out[i] = z4m_dyadic_add_lane_f64(
            a0[i], a1[i], a2[i], sa[i], (neg_a >> i) & 1,
            b0[i], b1[i], b2[i], sb[i], (neg_b >> i) & 1);
    }
    return _mm512_load_pd(out);
}

static inline __attribute__((always_inline)) void z4m_store_combined8(
    double *q, ozaki_complex64_t *dst, int count, __m512d val,
    const z_output_t *out, bool combine, bool nt_q) {
    if (combine) {
        z_emit8(dst, count, _mm512_load_pd(q), val, out);
    } else if (nt_q) {
        _mm512_stream_pd(q, val);
    } else {
        _mm512_store_pd(q, val);
    }
}

static __attribute__((noinline)) void z4m_crt_pair16(
    const uint8_t *plus, const uint8_t *minus, const ozaki_amx_moduli_t *tbl,
    int32_t mu_p_i, int32_t mu_m_i, const int32_t *nu_p, const int32_t *nu_m,
    double *q, ozaki_complex64_t *dst, const z_output_t *out, bool combine, bool nt_q) {
    const int s = tbl->s;
    const __m512i mu_p = _mm512_set1_epi64((long long)mu_p_i);
    const __m512i mu_m = _mm512_set1_epi64((long long)mu_m_i);
    const __m512i sp0 = _mm512_add_epi64(mu_p, _mm512_cvtepi32_epi64(_mm256_loadu_si256((const __m256i *)(nu_p + 0))));
    const __m512i sm0 = _mm512_add_epi64(mu_m, _mm512_cvtepi32_epi64(_mm256_loadu_si256((const __m256i *)(nu_m + 0))));
    const __m512i sp1 = _mm512_add_epi64(mu_p, _mm512_cvtepi32_epi64(_mm256_loadu_si256((const __m256i *)(nu_p + 8))));
    const __m512i sm1 = _mm512_add_epi64(mu_m, _mm512_cvtepi32_epi64(_mm256_loadu_si256((const __m256i *)(nu_m + 8))));
    zcrt_words_t wp0, wm0, wp1, wm1;
    if (s <= 18) {
        const __m512i zero = _mm512_setzero_si512();
        crt156_t apa = {zero, zero, zero}, ama = apa, apb = apa, amb = apa;
        for (int t = 0; t < s; ++t) {
            const uint8_t *p = plus + (size_t)t * 1024u;
            const uint8_t *m = minus + (size_t)t * 1024u;
            const crt156_t w = crt156_broadcast(tbl->w156[t]);
            crt156_add(&apa, _mm512_cvtepu8_epi64(_mm_loadl_epi64((const __m128i *)(p + 0))), w);
            crt156_add(&ama, _mm512_cvtepu8_epi64(_mm_loadl_epi64((const __m128i *)(m + 0))), w);
            crt156_add(&apb, _mm512_cvtepu8_epi64(_mm_loadl_epi64((const __m128i *)(p + 8))), w);
            crt156_add(&amb, _mm512_cvtepu8_epi64(_mm_loadl_epi64((const __m128i *)(m + 8))), w);
        }
        const crt156_t modulus = crt156_broadcast(tbl->M_52);
        wp0 = zcrt156_recover_words(apa, modulus);
        wm0 = zcrt156_recover_words(ama, modulus);
        wp1 = zcrt156_recover_words(apb, modulus);
        wm1 = zcrt156_recover_words(amb, modulus);
    } else {
        zcrt208_t apa = zcrt208_zero(), ama = apa, apb = apa, amb = apa;
        for (int t = 0; t < s; ++t) {
            const uint8_t *p = plus + (size_t)t * 1024u;
            const uint8_t *m = minus + (size_t)t * 1024u;
            const zcrt208_t w = zcrt208_broadcast(tbl->w208[t]);
            zcrt208_add(&apa, _mm512_cvtepu8_epi64(_mm_loadl_epi64((const __m128i *)(p + 0))), w);
            zcrt208_add(&ama, _mm512_cvtepu8_epi64(_mm_loadl_epi64((const __m128i *)(m + 0))), w);
            zcrt208_add(&apb, _mm512_cvtepu8_epi64(_mm_loadl_epi64((const __m128i *)(p + 8))), w);
            zcrt208_add(&amb, _mm512_cvtepu8_epi64(_mm_loadl_epi64((const __m128i *)(m + 8))), w);
        }
        const zcrt208_t modulus = zcrt208_broadcast(tbl->M_52);
        wp0 = zcrt208_recover_words(apa, modulus);
        wm0 = zcrt208_recover_words(ama, modulus);
        wp1 = zcrt208_recover_words(apb, modulus);
        wm1 = zcrt208_recover_words(amb, modulus);
    }
    z4m_store_combined8(q, dst, 8, z4m_add_words_round_f64(wp0, sp0, wm0, sm0, !combine),
                        out, combine, nt_q);
    z4m_store_combined8(q + 8, dst + 8, 8, z4m_add_words_round_f64(wp1, sp1, wm1, sm1, !combine),
                        out, combine, nt_q);
}

static __attribute__((noinline)) void z4m_crt_tail8(
    const uint8_t *plus, const uint8_t *minus, const ozaki_amx_moduli_t *tbl,
    int32_t mu_p_i, int32_t mu_m_i, const int32_t *nu_p, const int32_t *nu_m,
    double *q, ozaki_complex64_t *dst, int count, const z_output_t *out, bool combine, bool nt_q) {
    const int s = tbl->s;
    const __m512i sp = _mm512_add_epi64(_mm512_set1_epi64((long long)mu_p_i),
                                        _mm512_cvtepi32_epi64(_mm256_loadu_si256((const __m256i *)nu_p)));
    const __m512i sm = _mm512_add_epi64(_mm512_set1_epi64((long long)mu_m_i),
                                        _mm512_cvtepi32_epi64(_mm256_loadu_si256((const __m256i *)nu_m)));
    zcrt_words_t wp, wm;
    if (s <= 18) {
        const __m512i zero = _mm512_setzero_si512();
        crt156_t ap = {zero, zero, zero}, am = ap;
        for (int t = 0; t < s; ++t) {
            const crt156_t w = crt156_broadcast(tbl->w156[t]);
            crt156_add(&ap, _mm512_cvtepu8_epi64(_mm_loadl_epi64((const __m128i *)(plus + (size_t)t * 1024u))), w);
            crt156_add(&am, _mm512_cvtepu8_epi64(_mm_loadl_epi64((const __m128i *)(minus + (size_t)t * 1024u))), w);
        }
        const crt156_t modulus = crt156_broadcast(tbl->M_52);
        wp = zcrt156_recover_words(ap, modulus);
        wm = zcrt156_recover_words(am, modulus);
    } else {
        zcrt208_t ap = zcrt208_zero(), am = ap;
        for (int t = 0; t < s; ++t) {
            const zcrt208_t w = zcrt208_broadcast(tbl->w208[t]);
            zcrt208_add(&ap, _mm512_cvtepu8_epi64(_mm_loadl_epi64((const __m128i *)(plus + (size_t)t * 1024u))), w);
            zcrt208_add(&am, _mm512_cvtepu8_epi64(_mm_loadl_epi64((const __m128i *)(minus + (size_t)t * 1024u))), w);
        }
        const zcrt208_t modulus = zcrt208_broadcast(tbl->M_52);
        wp = zcrt208_recover_words(ap, modulus);
        wm = zcrt208_recover_words(am, modulus);
    }
    z4m_store_combined8(q, dst, count, z4m_add_words_round_f64(wp, sp, wm, sm, !combine),
                        out, combine, nt_q);
}

/* Direct 4M uses the same reconstruction twice. The first pass saves
 * Ar*Br - Ai*Bi. The second swaps the B shifts for the two cross-products,
 * adds them and combines both components with alpha and beta. */
static inline __attribute__((always_inline)) void z4m_crt(
    ozaki_amx_plan_t *plan, int tid, const z_crt_ctx_t *ctx, bool combine) {
    const z2m_sock_ws_t *ws = ctx->ws;
    const ozaki_amx_moduli_t *tbl = ctx->tbl;
    const int s = tbl->s, n_tiles = ctx->Np / 32;
    const z_output_t out = z_output_options(ctx);
    const bool nt_q = (size_t)ctx->Mp * ctx->Np * sizeof(double) > (32u << 20);
    const int32_t *nu_p = combine ? ws->cols.im : ws->cols.re;
    const int32_t *nu_m = combine ? ws->cols.re : ws->cols.im;
    const size_t tile_bytes = (size_t)s * 1024u;
    z_tile_range_t range = z_crt_range(plan, tid, ctx);
    for (size_t ti = range.begin; ti < range.end; ++ti) {
        int i0 = (int)(ti / n_tiles) * 32;
        int j0 = (int)(ti % n_tiles) * 32;
        int rows = ctx->M - i0 < 32 ? ctx->M - i0 : 32;
        int cols = ctx->N - j0 < 32 ? ctx->N - j0 : 32;
        const uint8_t *plus = ws->c_rem_plus + ti * tile_bytes;
        const uint8_t *minus = ws->c_rem_minus + ti * tile_bytes;
        const uint8_t *next_plus = (ti + 1u < range.end) ? (plus + tile_bytes) : NULL;
        const uint8_t *next_minus = (ti + 1u < range.end) ? (minus + tile_bytes) : NULL;
        double *q = ws->q_re_tmp + ti * 1024u;

        for (int r = 0; r < rows; ++r) {
            if (next_plus) {
                z_prefetch_next_rem_row(next_plus, r, s);
                z_prefetch_next_rem_row(next_minus, r, s);
            }
            const int32_t mu_p_i = ws->rows.re[i0 + r];
            const int32_t mu_m_i = ws->rows.im[i0 + r];
            ozaki_complex64_t *C_row = ctx->C + (size_t)(i0 + r) * (size_t)ctx->ldc + j0;
            const size_t row_off = (size_t)r * 32u;
            int j = 0;
            for (; j + 16 <= cols; j += 16) {
                z4m_crt_pair16(plus + row_off + (size_t)j, minus + row_off + (size_t)j, tbl,
                               mu_p_i, mu_m_i, nu_p + j0 + j, nu_m + j0 + j,
                               q + row_off + (size_t)j, C_row + j, &out, combine, nt_q);
            }
            for (; j < cols; j += 8) {
                int count = cols - j < 8 ? cols - j : 8;
                z4m_crt_tail8(plus + row_off + (size_t)j, minus + row_off + (size_t)j, tbl,
                              mu_p_i, mu_m_i, nu_p + j0 + j, nu_m + j0 + j,
                              q + row_off + (size_t)j, C_row + j, count, &out, combine, nt_q);
            }
        }
    }
    if (combine ? out.nt : nt_q) _mm_sfence();
}

static void task_z4m_crt_qre(ozaki_amx_plan_t *plan, int tid, void *ctx) {
    z4m_crt(plan, tid, ctx, false);
}

static void task_z4m_crt_qim_combine(ozaki_amx_plan_t *plan, int tid, void *ctx) {
    z4m_crt(plan, tid, ctx, true);
}
