/* ============================================================================
 * Vectorized Scale + Encode + AMX Pack (A and B)
 * ============================================================================ */

static inline const int8_t *kcslab_block_ptr(const int8_t *slice_base, int dim_pad,
                                             int kb_blk, int kc_tiles, int cur_kt, int panel_idx) {
    size_t slab_base = (size_t)dim_pad * (size_t)(kb_blk * kc_tiles) * 64u;
    return slice_base + slab_base + (size_t)panel_idx * (size_t)cur_kt * 2048u;
}

static int compute_row_fast_shift_spread_avx512(int K, const double *row, double log2_budget,
                                                 int32_t *out_mu, double *out_amax, int *out_spread) {
    row_stats_t v;
    if (reduce_row(row, K, out_spread != NULL, false, &v) != 0) return -1;
    *out_amax = v.amax;
    if (out_spread) {
        *out_spread = 0;
        /* DAZ can zero the floating maximum while integer min_bits still
         * records a subnormal. A zero row always has zero spread. */
        if (v.amax != 0.0 && v.min_bits < 0x7FF0000000000000ULL) {
            double amin;
            memcpy(&amin, &v.min_bits, sizeof(amin));
            int emax, emin;
            (void)frexp(v.amax, &emax);
            (void)frexp(amin, &emin);
            *out_spread = emax - emin;
        }
    }
    if (v.amax == 0.0) {
        *out_mu = 0;
    } else {
        double log_norm = direct_norm_safe(v.amax, v.sum_sq)
            ? 0.5 * log2(v.sum_sq) : scaled_row_log_norm(row, K, v.amax);
        *out_mu = (int32_t)floor(0.5 * log2_budget - log_norm);
    }
    return 0;
}

#if OZAKI_ASM_PROFILE == OZAKI_ASM_A
static inline int compute_row_fast_shift_avx512(int K, const double *row, double log2_budget,
                                                int32_t *out_mu, double *out_amax) {
    return compute_row_fast_shift_spread_avx512(K, row, log2_budget, out_mu, out_amax, NULL);
}
#endif

static inline bool shift_fits_i64(double amax, int32_t shift) {
    if (amax == 0.0) return true;
    int exponent;
    (void)frexp(amax, &exponent);
    return (int64_t)exponent + shift <= 63;
}

static inline int scale_contiguous_row(ozaki_amx_plan_t *plan, const double *row, int k,
                                       double budget, int threshold, int32_t *shift, double *amax) {
    int spread = 0;
    if (compute_row_fast_shift_spread_avx512(k, row, budget, shift, amax,
                                             threshold > 0 ? &spread : NULL) != 0) {
        atomic_store_explicit(&plan->err_flag, -1, memory_order_relaxed);
        return -1;
    }
    if (threshold > 0 && spread >= threshold) {
        atomic_set_illcond_err(plan);
        return -1;
    }
    return 0;
}

static inline void pad_shifts(int32_t *shift, uint8_t *fast, int n, int padded) {
    for (int i = n; i < padded; ++i) {
        shift[i] = 0;
        fast[i] = 1;
    }
}

/* Keep the same chunk boundaries in standalone and concurrent packing. */
static inline int scale_chunk_size(int m, int workers) {
    int size = 256;
    while (size > 64 && m / size < workers) size /= 2;
    return size;
}

static inline int pack_column_block(int cols, int workers) {
    return cols / 64 < workers ? 32 : 64;
}

static inline bool next_pack_item(ozaki_amx_plan_t *plan, int limit, int *index) {
    size_t i = atomic_fetch_add_explicit(&plan->next_item, 1u, memory_order_relaxed);
    if (i >= (size_t)limit || atomic_load_explicit(&plan->err_flag, memory_order_relaxed)) return false;
    *index = (int)i;
    return true;
}

static inline __attribute__((always_inline)) __m512i encode_residues64(
    const __m512i p01[4], const __m512i p23[4], const ozaki_amx_moduli_t *tbl, int t) {
    const encode_modulus_t d = encode_modulus(tbl, t);
    __m128i bytes[4];
    for (int i = 0; i < 4; ++i)
        bytes[i] = residue_bytes16(enc_digit_sum16(p01[i], p23[i], d), d);
    return encode_four_byte_groups(bytes[0], bytes[1], bytes[2], bytes[3]);
}

enum { ENCODE_STRIP_S = 16 };

/* encode_fast64 writes the low byte first. Coprimality with 256 then
 * excludes every other even modulus. General strips handle either order
 * and normalize exact half residues for any smaller even modulus. */
static inline bool need_encode_strips(int s, const ozaki_amx_moduli_t *tbl) {
    return s > ENCODE_STRIP_S || tbl->m[0] != 256;
}

static inline int encode_strip_count(int s, int first) {
    return s - first < ENCODE_STRIP_S ? s - first : ENCODE_STRIP_S;
}

typedef struct {
    __m512d lo0, hi0, lo1, hi1;
} encode_wide16_t;

static inline __m512d load_encode_lanes(const double *src, int lanes) {
    if (lanes >= 8) return _mm512_loadu_pd(src);
    return _mm512_maskz_loadu_pd((__mmask8)((1U << lanes) - 1U), src);
}

/* The fast and accu scaling bounds give |scaled| < 2^104. Truncation
 * then splits exactly into two signed integers of magnitude < 2^52. */
static inline encode_wide16_t encode_wide_split16(
    const double *src, int cols, __m512d shift0, __m512d shift1, bool *bounded) {
    const __m512d zero = _mm512_setzero_pd();
    if (cols <= 0) return (encode_wide16_t){zero, zero, zero, zero};
    const __m512d lower = _mm512_set1_pd(0x1p-52);
    const __m512d upper = _mm512_set1_pd(0x1p52);
    enum { TRUNC = _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC };
    __m512d x0 = _mm512_scalef_pd(load_encode_lanes(src, cols), shift0);
    __m512d x1 = cols > 8 ? _mm512_scalef_pd(load_encode_lanes(src + 8, cols - 8), shift1) : zero;
    const __m512d limit = _mm512_set1_pd(0x1p104);
    if ((_mm512_cmp_pd_mask(_mm512_abs_pd(x0), limit, _CMP_LT_OQ) &
         _mm512_cmp_pd_mask(_mm512_abs_pd(x1), limit, _CMP_LT_OQ)) != 0xff) {
        *bounded = false;
        return (encode_wide16_t){zero, zero, zero, zero};
    }
    __m512d hi0 = _mm512_roundscale_pd(_mm512_mul_pd(x0, lower), TRUNC);
    __m512d hi1 = _mm512_roundscale_pd(_mm512_mul_pd(x1, lower), TRUNC);
    __m512d lo0 = _mm512_roundscale_pd(_mm512_fnmadd_pd(hi0, upper, x0), TRUNC);
    __m512d lo1 = _mm512_roundscale_pd(_mm512_fnmadd_pd(hi1, upper, x1), TRUNC);
    return (encode_wide16_t){lo0, hi0, lo1, hi1};
}

/* Encode one strip from the signed digit sum.
 * Before writing the strip, verify the range for caller-supplied shifts. */
static bool encode_int64_strip(
    const double *src, size_t src_stride, int rows, int cols,
    __m512d shift0, __m512d shift1, const ozaki_amx_moduli_t *tbl, int first, int count,
    bool vnni, __m512i perm, int8_t *dst, size_t dst_stride) {
    const __m512d zero = _mm512_setzero_pd();
    const __m512d limit = _mm512_set1_pd(0x1p63);
    __m512i p01[4], p23[4];
    __m128i lo_byte[4];

    for (int q = 0; q < 4; ++q) {
        const int width = vnni ? cols : cols - q * 16;
        const bool active = q < rows && width > 0;
        const double *row = active ? src + (size_t)q * src_stride : NULL;
        __m512d x0 = active ? _mm512_scalef_pd(load_encode_lanes(row, width), shift0) : zero;
        __m512d x1 = active && width > 8 ? _mm512_scalef_pd(load_encode_lanes(row + 8, width - 8), shift1) : zero;
        if ((_mm512_cmp_pd_mask(_mm512_abs_pd(x0), limit, _CMP_LT_OQ) &
             _mm512_cmp_pd_mask(_mm512_abs_pd(x1), limit, _CMP_LT_OQ)) != 0xff) {
            return false;
        }
        lo_byte[q] = encode_digits16(x0, x1, &p01[q], &p23[q]);
    }

    for (int t = 0; t < count; ++t) {
        const int slice = first + t;
        const int modulus = tbl->m[slice];
        __m512i bytes;
        if (modulus == 256) {
            bytes = encode_four_byte_groups(lo_byte[0], lo_byte[1], lo_byte[2], lo_byte[3]);
        } else {
            bytes = encode_residues64(p01, p23, tbl, slice);
            if ((modulus & 1) == 0) {
                /* Keep the negative representative at an exact half. */
                __mmask64 half = _mm512_cmpeq_epi8_mask(bytes, _mm512_set1_epi8((char)(modulus / 2)));
                bytes = _mm512_mask_sub_epi8(bytes, half, bytes, _mm512_set1_epi8((char)modulus));
            }
        }
        if (vnni) bytes = _mm512_permutexvar_epi8(perm, bytes);
        _mm512_store_si512(dst + (size_t)t * dst_stride, bytes);
    }
    return true;
}

/* Represent each exact signed half in radix 8192. Subtract 4096 from
 * the three unsigned digits. The fourth digit is already signed. */
static inline void radix13_pair(__m512d a, __m512d b, __m512i *lo, __m512i *hi) {
    __m512i x = _mm512_cvttpd_epi64(a), y = _mm512_cvttpd_epi64(b);
    const __m512i even = _mm512_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30);
    __m512i p = _mm512_permutex2var_epi32(x, even, y);
    __m512i q = _mm512_permutex2var_epi32(_mm512_srli_epi64(x, 26), even, _mm512_srli_epi64(y, 26));
    __m512i mask = _mm512_set1_epi32(8191);
    p = _mm512_or_si512(_mm512_and_si512(p, mask),
                        _mm512_and_si512(_mm512_slli_epi32(p, 3), _mm512_set1_epi32(0x1fff0000)));
    q = _mm512_or_si512(_mm512_and_si512(q, mask),
                        _mm512_and_si512(_mm512_slli_epi32(q, 3), _mm512_set1_epi32(0xffff0000)));
    *lo = _mm512_sub_epi16(p, _mm512_set1_epi16(4096));
    *hi = _mm512_sub_epi16(q, _mm512_set1_epi32(4096));
}

/* The largest weighted sum is bounded by (6*4096+2*8192)*128+255.
 * It fits both the exact-integer and reciprocal bounds of residue_bytes16. */
static inline __m512i radix13_bytes(const __m512i words[4][4],
        const int32_t *c, const ozaki_amx_moduli_t *tbl, int t) {
    __m128i out[4];
    encode_modulus_t d = encode_modulus(tbl, t);
    for (int q = 0; q < 4; ++q) {
        __m512i v = _mm512_set1_epi32(c[4]);
        for (int p = 0; p < 4; ++p)
            v = _mm512_dpwssd_epi32(v, words[q][p], _mm512_set1_epi32(c[p]));
        out[q] = residue_bytes16(v, d);
    }
    __m512i bytes = encode_four_byte_groups(out[0], out[1], out[2], out[3]);
    int m = tbl->m[t];
    if (!(m & 1) && m != 256) {
        __mmask64 tie = _mm512_cmpeq_epi8_mask(bytes, _mm512_set1_epi8((char)(m / 2)));
        bytes = _mm512_mask_sub_epi8(bytes, tie, bytes, _mm512_set1_epi8((char)m));
    }
    return bytes;
}

/* Caller-supplied prepack shifts can exceed the scaling modes' fit bound.
 * The scalar encoder keeps exact modular arithmetic on those inputs.
 * A wide strip reports errors in the plan and finishes its zero-filled
 * buffer. Small packs fail immediately, before the caller flushes it. */
static int encode_scalar_strip(
    ozaki_amx_plan_t *plan, const double *src, size_t src_stride, int rows, int cols,
    __m512d shift0, __m512d shift1, const ozaki_amx_moduli_t *tbl, int first, int count,
    int8_t *dst, size_t dst_stride, bool vnni, __m512i perm) {
    int8_t bytes[OZAKI_MAX_MODULI][64] __attribute__((aligned(64))) = {{0}};
    int32_t shifts[16];
    _mm256_storeu_si256((__m256i *)shifts, _mm512_cvttpd_epi32(shift0));
    _mm256_storeu_si256((__m256i *)(shifts + 8), _mm512_cvttpd_epi32(shift1));
    for (int q = 0; q < 4 && q < rows; ++q) {
        int width = vnni ? cols : cols - q * 16;
        for (int j = 0; j < 16 && j < width; ++j) {
            int8_t enc[OZAKI_MAX_MODULI];
            if (ozaki_ref_encode_elem_f64(src[(size_t)q * src_stride + j],
                                         shifts[j], count, tbl->m + first, enc) != 0) {
                if (!plan) return -1;
                atomic_store_explicit(&plan->err_flag, -1, memory_order_relaxed);
                continue;
            }
            for (int t = 0; t < count; ++t) bytes[t][q * 16 + j] = enc[t];
        }
    }
    for (int t = 0; t < count; ++t) {
        __m512i x = _mm512_load_si512(bytes[t]);
        _mm512_store_si512(dst + (size_t)t * dst_stride, vnni ? _mm512_permutexvar_epi8(perm, x) : x);
    }
    return 0;
}

/* Up to 16 moduli: scale once and take m=256 outside the reduction loop.
 * A contiguous row uses four adjacent 16-value groups. Staged columns use
 * four zero-padded rows and one VNNI permutation per slice. */
static inline __attribute__((always_inline)) void encode_fast64(
    const double *src, size_t step, int cols, __m512d shift0, __m512d shift1,
    int s, const ozaki_amx_moduli_t *tbl, bool vnni, __m512i perm, int8_t *dst, size_t stride) {
    __m512i p01[4], p23[4];
    __m128i low[4];
    for (int q = 0; q < 4; ++q) {
        int width = vnni ? 16 : cols - q * 16;
        const double *row = width > 0 ? src + (size_t)q * step : NULL;
        __m512d a = width > 0 ? load_encode_lanes(row, width) : _mm512_setzero_pd();
        __m512d b = width > 8 ? load_encode_lanes(row + 8, width - 8) : _mm512_setzero_pd();
        low[q] = encode_digits16(_mm512_scalef_pd(a, shift0), _mm512_scalef_pd(b, shift1),
                                 &p01[q], &p23[q]);
    }
    __m512i x = encode_four_byte_groups(low[0], low[1], low[2], low[3]);
    _mm512_store_si512(dst, vnni ? _mm512_permutexvar_epi8(perm, x) : x);
    for (int t = 1; t < s; ++t) {
        x = encode_residues64(p01, p23, tbl, t);
        _mm512_store_si512(dst + (size_t)t * stride, vnni ? _mm512_permutexvar_epi8(perm, x) : x);
    }
}

static inline __attribute__((always_inline)) int encode_small_row(
    const double *src, int cols, __m512d shift, bool fast, int s, const ozaki_amx_moduli_t *tbl,
    int8_t *dst, size_t stride) {
    const __m512i zero = _mm512_setzero_si512();
    if (!fast)
        return encode_scalar_strip(NULL, src, 16, 4, cols, shift, shift, tbl, 0, s, dst, stride, false, zero);
    if (cols >= 64)
        encode_fast64(src, 16, 64, shift, shift, s, tbl, false, zero, dst, stride);
    else
        encode_fast64(src, 16, cols, shift, shift, s, tbl, false, zero, dst, stride);
    return 0;
}

static inline __attribute__((always_inline)) void encode_strip(
    ozaki_amx_plan_t *plan, const double *src, size_t src_stride, int rows, int cols,
    __m512d shift0, __m512d shift1, bool int64_fit,
    const ozaki_amx_moduli_t *tbl, int first, int count, bool vnni, __m512i perm,
    int8_t *dst, size_t dst_stride) {
    if (rows <= 0 || cols <= 0) {
        for (int t = 0; t < count; ++t) {
            _mm512_store_si512(dst + (size_t)t * dst_stride, _mm512_setzero_si512());
        }
        return;
    }
    if (int64_fit && encode_int64_strip(src, src_stride, rows, cols, shift0, shift1, tbl, first, count,
                                        vnni, perm, dst, dst_stride)) return;
    encode_wide16_t chunks[4];
    bool bounded = true;
    for (int q = 0; q < 4; ++q) {
        int width = q >= rows ? 0 : (vnni ? cols : cols - q * 16);
        chunks[q] = encode_wide_split16(width > 0 ? src + (size_t)q * src_stride : NULL,
                                       width, shift0, shift1, &bounded);
    }
    if (!bounded) {
        encode_scalar_strip(plan, src, src_stride, rows, cols, shift0, shift1, tbl, first, count,
                            dst, dst_stride, vnni, perm);
        return;
    }
    __m512i words[4][4];
    for (int q = 0; q < 4; ++q) {
        radix13_pair(chunks[q].lo0, chunks[q].lo1, &words[q][0], &words[q][1]);
        radix13_pair(chunks[q].hi0, chunks[q].hi1, &words[q][2], &words[q][3]);
    }
    for (int t = 0; t < count; ++t) {
        int i = first + t;
        __m512i bytes = radix13_bytes(words, plan->radix13[tbl->m[i]], tbl, i);
        _mm512_store_si512(dst + (size_t)t * dst_stride, vnni ? _mm512_permutexvar_epi8(perm, bytes) : bytes);
    }
}

void ozaki_amx_encode_wide64(
    ozaki_amx_plan_t *plan, const ozaki_amx_moduli_t *tbl, const double *src, size_t pitch,
    __m512d lo, __m512d hi, const __m512i *perm, int8_t *dst, size_t stride) {
    encode_strip(plan, src, pitch, 4, perm ? 16 : 64, lo, hi, false, tbl, 0, tbl->s,
                 perm != NULL, perm ? *perm : _mm512_setzero_si512(), dst, stride);
}

static inline void transpose_16x16_epi32_store(const int8_t *src1024, int8_t *dst1024, bool use_nt) {
    ozaki_transpose_16x16_epi32_store_dual(src1024, dst1024, NULL, use_nt);
}

static inline void flush_tile_slice_nt(const int8_t *src, int8_t *dst, int n_vecs64, bool use_nt) {
    const __m512i *vs = (const __m512i *)src;
    __m512i *vd = (__m512i *)dst;
    if (use_nt) {
        for (int z = 0; z < n_vecs64; ++z) _mm512_stream_si512(vd + z, _mm512_load_si512(vs + z));
    } else {
        for (int z = 0; z < n_vecs64; ++z) _mm512_store_si512(vd + z, _mm512_load_si512(vs + z));
    }
}

/* Flush slice-major staging buffer to local (+ optional peer) b_pack.
 * When peer_b != NULL, loads each slice once and streams paired local+peer NT stores.
 * When peer_b == NULL, uses half-phased slice loops (<= 8 concurrent NT streams) to stay within SPR WCBs. */
static inline void flush_vnni4_slices_split(const int8_t *tile_buf_base, size_t src_stride,
                                          int8_t *b_pack, int8_t *peer_b,
                                          size_t slice_stride, size_t dst_off,
                                          int s, int n_vecs64, bool use_nt) {
    if (peer_b) {
        for (int t = 0; t < s; ++t) {
            const __m512i *vs = (const __m512i *)(tile_buf_base + (size_t)t * src_stride);
            __m512i *vd = (__m512i *)(b_pack + (size_t)t * slice_stride + dst_off);
            __m512i *vp = (__m512i *)(peer_b + (size_t)t * slice_stride + dst_off);
            if (use_nt) {
                for (int z = 0; z < n_vecs64; ++z) {
                    __m512i v = _mm512_load_si512(vs + z);
                    _mm512_stream_si512(vd + z, v);
                    _mm512_stream_si512(vp + z, v);
                }
            } else {
                for (int z = 0; z < n_vecs64; ++z) {
                    __m512i v = _mm512_load_si512(vs + z);
                    _mm512_store_si512(vd + z, v);
                    _mm512_stream_si512(vp + z, v);
                }
            }
        }
        return;
    }
    const int s_mid = (s + 1) / 2;
    for (int ph = 0; ph < 2; ++ph) {
        int t0 = (ph == 0) ? 0 : s_mid;
        int t1 = (ph == 0) ? s_mid : s;
        for (int t = t0; t < t1; ++t) {
            flush_tile_slice_nt(tile_buf_base + (size_t)t * src_stride,
                                b_pack + (size_t)t * slice_stride + dst_off, n_vecs64, use_nt);
        }
    }
}

typedef struct {
    int M, K, Mp, Kp, K_tiles, kc_tiles, s, lda;
    const double *A;
    int8_t *a_pack;
    int32_t *mu;
    uint8_t *row_fast;
    const ozaki_amx_moduli_t *tbl;
    int check_illcond;
    int use_cached_a;
    int use_given_a;
} pack_a_ctx_t;

static int encode_pack_a_panel(ozaki_amx_plan_t *plan, const pack_a_ctx_t *ctx, int mp,
                               int spread_thresh, bool use_nt, const __m512i v_zero512,
                               int8_t strip_buf[OZAKI_MAX_MODULI][576]) {
    const ozaki_amx_moduli_t *tbl = ctx->tbl;
    const int s = ctx->s;
    const bool use_strips = need_encode_strips(s, tbl);
    const int M = ctx->M;
    const int K = ctx->K;
    const int K_tiles = ctx->K_tiles;
    const int kc_tiles = (ctx->kc_tiles > 0 && ctx->kc_tiles < K_tiles) ? ctx->kc_tiles : K_tiles;
    const size_t slice_stride = (size_t)ctx->Mp * (size_t)ctx->Kp;
    const double half_budget = 0.5 * tbl->log2_budget;

    int32_t strip_mu[8];
    double strip_amax[8];
    bool strip_fast[8];

    int i0 = mp * 32;
    for (int r_blk = 0; r_blk < 32; r_blk += 8) {
        for (int rl = 0; rl < 8; ++rl) {
            int i = i0 + r_blk + rl;
            if (i >= M) {
                ctx->mu[i] = 0;
                strip_mu[rl] = 0;
                strip_amax[rl] = 0.0;
                strip_fast[rl] = true;
            } else if (ctx->use_given_a) {
                strip_mu[rl] = ctx->mu[i];
                strip_amax[rl] = 1.0;
                strip_fast[rl] = ctx->row_fast[i];
            } else {
                const double *row = ctx->A + (size_t)i * (size_t)ctx->lda;
                int32_t mu_i = 0;
                double amax = 0.0;
                if (ctx->use_cached_a) {
                    amax = plan->scan_amax_a[i];
                    mu_i = (amax == 0.0) ? 0 : (int32_t)floor(half_budget - plan->scan_log2_a[i]);
                } else if (scale_contiguous_row(plan, row, K, tbl->log2_budget, spread_thresh,
                                                &mu_i, &amax) != 0) {
                    if (use_nt) _mm_sfence();
                    return -1;
                }
                ctx->mu[i] = mu_i;
                strip_mu[rl] = mu_i;
                strip_amax[rl] = amax;
                strip_fast[rl] = shift_fits_i64(amax, mu_i);
            }
        }

        for (int kb = 0; kb < K_tiles; ++kb) {
            int k0 = kb * 64;
            for (int rl = 0; rl < 8; ++rl) {
                int i = i0 + r_blk + rl;
                size_t row_off = (size_t)rl * 64u;
                if (i >= M || strip_amax[rl] == 0.0) {
                    for (int t = 0; t < s; ++t) {
                        _mm512_store_si512((__m512i *)(strip_buf[t] + row_off), v_zero512);
                    }
                    continue;
                }

                const double *row = ctx->A + (size_t)i * (size_t)ctx->lda;
                __m512d shift = _mm512_set1_pd((double)strip_mu[rl]);
                /* All 25 residues of an A strip fit in 25 x 576 bytes. */
                int8_t *out = &strip_buf[0][row_off];
                if (use_strips) {
                    encode_strip(plan, row + k0, 16, 4, K - k0, shift, shift, strip_fast[rl],
                                 tbl, 0, s, false, v_zero512, out, 576u);
                } else if (encode_small_row(row + k0, K - k0, shift, strip_fast[rl], s, tbl, out, 576u)) {
                    atomic_store_explicit(&plan->err_flag, -1, memory_order_relaxed);
                    if (use_nt) _mm_sfence();
                    return -1;
                }
            }

            size_t dst_off = kcslab_tile_off(ctx->Mp, kb, kc_tiles, K_tiles, mp) + (size_t)r_blk * 64u;
            for (int t = 0; t < s; ++t) {
                flush_tile_slice_nt(strip_buf[t], ctx->a_pack + (size_t)t * slice_stride + dst_off, 8, use_nt);
            }
        }
    }
    return 0;
}

static void task_encode_pack_a(ozaki_amx_plan_t *plan, int tid, void *raw_ctx) {
    pack_a_ctx_t *ctx = (pack_a_ctx_t *)raw_ctx;
    const int M_panels = ctx->Mp / 32;
    const size_t slice_stride = (size_t)ctx->Mp * (size_t)ctx->Kp;
    const bool use_nt = ((size_t)ctx->s * slice_stride > (16u << 20));
    const int spread_thresh = ctx->check_illcond ? ozaki_amx_illcond_spread_threshold() : 0;
    const __m512i v_zero512 = _mm512_setzero_si512();
    /* This worker is packing A only. Reuse the idle 36 KiB staging area. */
    _Static_assert(OZAKI_MAX_MODULI * 576 <= BBLK_BYTES, "A strip too large");
    int8_t (*strip_buf)[576] = (void *)plan_active_worker(plan, tid)->scratch.b_blk_buf;

    int mp;
    while (next_pack_item(plan, M_panels, &mp)) {
        if (encode_pack_a_panel(plan, ctx, mp, spread_thresh, use_nt, v_zero512, strip_buf) != 0) {
            return;
        }
    }
    if (use_nt) _mm_sfence();
}

/* Transposed A and normal B see the same strided column vectors.
 * Keep their chunk boundaries: one extreme column rescales its whole chunk. */
static int scale_columns(ozaki_amx_plan_t *plan, const double *B, int ldb, int K,
                         int j0, int len, int prefetch_step, int spread_thresh,
                         int32_t *shift, uint8_t *fast, double log2_budget,
                         __m512i abs_mask, double *amax_buf, double *sumsq_buf, uint64_t *amin_buf) {
    if (spread_thresh > 0) {
        for (int j = 0; j < len; ++j) amin_buf[j] = 0x7FF0000000000000ULL;
    }

    if (len == 64 && prefetch_step == 16) {
        if (reduce_columns64(B + j0, ldb, K, amax_buf, sumsq_buf, spread_thresh > 0 ? amin_buf : NULL) != 0) {
            atomic_store_explicit(&plan->err_flag, -1, memory_order_relaxed);
            return -1;
        }
    } else {
        __mmask8 nf = 0;
        memset(amax_buf, 0, (size_t)len * sizeof(double));
        memset(sumsq_buf, 0, (size_t)len * sizeof(double));
        for (int k = 0; k < K; ++k) {
            const double *brow = B + (size_t)k * (size_t)ldb + (size_t)j0;
            if (k + 4 < K) {
                const double *pf = brow + 4 * (size_t)ldb;
                for (int pj = 0; pj < len; pj += prefetch_step) {
                    _mm_prefetch((const char *)(pf + pj), _MM_HINT_T0);
                }
            }
            int j = 0;
            for (; j + 8 <= len; j += 8) {
                __m512d x = _mm512_loadu_pd(brow + j);
                nf |= _mm512_fpclass_pd_mask(x, 0x99);
                __m512i ia = _mm512_and_epi64(_mm512_castpd_si512(x), abs_mask);
                __m512d ax = _mm512_castsi512_pd(ia);
                __m512d cur = _mm512_load_pd(amax_buf + j);
                _mm512_store_pd(amax_buf + j, _mm512_max_pd(cur, ax));
                if (spread_thresh > 0) {
                    __mmask8 nz = _mm512_test_epi64_mask(ia, ia);
                    __m512i cm = _mm512_load_si512((const __m512i *)(amin_buf + j));
                    _mm512_store_si512((__m512i *)(amin_buf + j), _mm512_mask_min_epu64(cm, nz, cm, ia));
                }
                __m512d ss = _mm512_load_pd(sumsq_buf + j);
                _mm512_store_pd(sumsq_buf + j, _mm512_fmadd_pd(x, x, ss));
            }
            for (; j < len; ++j) {
                double v = brow[j];
                if (!isfinite(v)) {
                    atomic_store_explicit(&plan->err_flag, -1, memory_order_relaxed);
                    return -1;
                }
                double av = fabs(v);
                if (av > amax_buf[j]) amax_buf[j] = av;
                if (spread_thresh > 0 && av > 0.0) {
                    uint64_t bu = 0;
                    memcpy(&bu, &av, sizeof(bu));
                    if (bu < amin_buf[j]) amin_buf[j] = bu;
                }
                sumsq_buf[j] += v * v;
            }
        }
        if (nf) {
            atomic_store_explicit(&plan->err_flag, -1, memory_order_relaxed);
            return -1;
        }
    }
    if (spread_thresh > 0) {
        for (int j = 0; j < len; ++j) {
            if (amax_buf[j] > 0.0 && amin_buf[j] < 0x7FF0000000000000ULL) {
                double amin = 0.0;
                memcpy(&amin, &amin_buf[j], sizeof(amin));
                int emax = 0, emin = 0;
                (void)frexp(amax_buf[j], &emax);
                (void)frexp(amin, &emin);
                if (emax - emin >= spread_thresh) {
                    atomic_set_illcond_err(plan);
                    return -1;
                }
            }
        }
    }

    bool need_scaled = rescale_columns(B + j0, ldb, K, len, amax_buf, sumsq_buf, sumsq_buf);
    for (int j = 0; j < len; ++j) {
        if (amax_buf[j] == 0.0) {
            shift[j0 + j] = 0;
            fast[j0 + j] = 1;
        } else {
            double log2_norm = need_scaled
                ? (log2(amax_buf[j]) + 0.5 * log2(sumsq_buf[j]))
                : (0.5 * log2(sumsq_buf[j]));
            int32_t nu_j = (int32_t)floor(0.5 * log2_budget - log2_norm);
            shift[j0 + j] = nu_j;
            fast[j0 + j] = shift_fits_i64(amax_buf[j], nu_j);
        }
    }
    return 0;
}

static int scale_a_trans_chunk(ozaki_amx_plan_t *plan, const pack_a_ctx_t *ctx, int c, int CHUNK,
                               int spread_thresh, __m512i abs_mask,
                               double amax_buf[256], double sumsq_buf[256], uint64_t amin_buf[256]) {
    const int i0 = c * CHUNK;
    const int len = ctx->M - i0 < CHUNK ? ctx->M - i0 : CHUNK;
    return scale_columns(plan, ctx->A, ctx->lda, ctx->K, i0, len, 32, spread_thresh,
                         ctx->mu, ctx->row_fast, ctx->tbl->log2_budget, abs_mask,
                         amax_buf, sumsq_buf, amin_buf);
}

/* Scale columns of A (K x M row-major, stride lda) for TransA (op(A) = A^T is M x K) */
static void task_scale_a_trans(ozaki_amx_plan_t *plan, int tid, void *raw_ctx) {
    (void)tid;
    pack_a_ctx_t *ctx = (pack_a_ctx_t *)raw_ctx;
    const int M = ctx->M;
    const __m512i abs_mask = _mm512_set1_epi64(0x7FFFFFFFFFFFFFFFULL);
    const int spread_thresh = ctx->check_illcond ? ozaki_amx_illcond_spread_threshold() : 0;
    const int CHUNK = scale_chunk_size(M, plan_active_nthreads(plan));
    int n_chunks = (M + CHUNK - 1) / CHUNK;

    double amax_buf[256] __attribute__((aligned(64)));
    double sumsq_buf[256] __attribute__((aligned(64)));
    uint64_t amin_buf[256] __attribute__((aligned(64)));

    int c;
    while (next_pack_item(plan, n_chunks, &c)) {
        if (scale_a_trans_chunk(plan, ctx, c, CHUNK, spread_thresh, abs_mask,
                                amax_buf, sumsq_buf, amin_buf) != 0) {
            return;
        }
    }
    if (tid == 0) pad_shifts(ctx->mu, ctx->row_fast, M, ctx->Mp);
}

typedef struct {
    int K, N, Kp, Np, K_tiles, kc_tiles, s, ldb;
    int j_start, j_end_pad;
    int scale_j_start, scale_j_end;
    const double *B;
    int8_t *b_pack;
    int8_t *peer_b_pack;
    int32_t *nu;
    uint8_t *col_fast;
    const ozaki_amx_moduli_t *tbl;
    int check_illcond;
} pack_b_ctx_t;

/* Transposed A and non-transposed B both arrive as K rows of contiguous
 * columns. Their tile layouts differ only at the output. Keep the 64/32
 * row staging sizes and the fast <=16-modulus path specialized at compile time. */
static inline void stage_columns(const double *input, int ld, int start, int K,
                                 int rows, int width, int padded, int height, double *block) {
    for (int r = 0; r < rows; ++r) {
        const double *src = input + (size_t)(start + r) * ld;
        double *dst = block + (size_t)r * 72;
        if (start + r + 2 < K) {
            const double *pf = src + 2 * (size_t)ld;
            for (int j = 0; j < width; j += 16)
                _mm_prefetch((const char *)(pf + j), _MM_HINT_T0);
        }
        int j = 0;
        for (; j + 8 <= width; j += 8)
            _mm512_store_pd(dst + j, _mm512_loadu_pd(src + j));
        for (; j < width; ++j) dst[j] = src[j];
        for (; j < padded; ++j) dst[j] = 0.0;
    }
    if (rows < height)
        memset(block + (size_t)rows * 72, 0, (size_t)(height - rows) * 72 * sizeof(double));
}

static inline __attribute__((always_inline)) int encode_column_block(
        ozaki_amx_plan_t *plan, const pack_a_ctx_t *a, const pack_b_ctx_t *b,
        int index, int col_blk, const uint8_t *panel_fast, bool use_nt,
        __m512i zero, __m512i perm, int8_t *tile, double *block) {
    const int cols = a ? a->M : b->N, padded = a ? a->Mp : b->Np;
    const int begin = (a ? 0 : b->j_start) + index * col_blk;
    const int end = a ? padded : b->j_end_pad;
    if (begin >= cols) return 0;
    const int width = end - begin < col_blk ? end - begin : col_blk;
    const int valid = cols - begin < width ? cols - begin : width;
    const int panels = (width + 15) / 16; /* col_blk is 32 or 64 */
    const int K = a ? a->K : b->K, K_tiles = a ? a->K_tiles : b->K_tiles;
    int kc = a ? a->kc_tiles : b->kc_tiles;
    if (kc <= 0 || kc > K_tiles) kc = K_tiles;
    const int ld = a ? a->lda : b->ldb, s = a ? a->s : b->s;
    const ozaki_amx_moduli_t *tbl = a ? a->tbl : b->tbl;
    const bool use_strips = need_encode_strips(s, tbl);
    const double *input = (a ? a->A : b->B) + begin;
    const int32_t *shift = a ? a->mu : b->nu;
    if (!panel_fast) panel_fast = (a ? a->row_fast : b->col_fast) + begin;
    const size_t slice = (size_t)padded * (a ? a->Kp : b->Kp);
    const size_t stride = a ? 2112 : 1088;
    const int height = a ? 64 : 32;
    int8_t *packed = a ? a->a_pack : b->b_pack;
    int8_t *peer = a ? NULL : b->peer_b_pack;

    bool fast[4];
    __m512d lo[4], hi[4];
    for (int h = 0; h < panels; ++h) {
        int j = h * 16;
        fast[h] = true;
        lo[h] = hi[h] = _mm512_setzero_pd();
        if (j >= valid) continue;
        lo[h] = _mm512_cvtepi32_pd(_mm256_loadu_si256((const __m256i *)(shift + begin + j)));
        hi[h] = _mm512_cvtepi32_pd(_mm256_loadu_si256((const __m256i *)(shift + begin + j + 8)));
        for (int t = j; t < j + 16 && t < valid; ++t) {
            if (!panel_fast[t]) { fast[h] = false; break; }
        }
    }
    for (int kb = 0; kb < K_tiles; ++kb) {
        for (int off = 0; off < 64; off += height) {
            int k = kb * 64 + off;
            int rows = K - k < height ? (K > k ? K - k : 0) : height;
            stage_columns(input, ld, k, K, rows, valid, width, height, block);
            for (int h = 0; h < panels; ++h) {
                int j = begin + h * 16;
                size_t half = (size_t)((j / 16) & 1) * 1024;
                size_t dst = kcslab_tile_off(padded, kb, kc, K_tiles, j / 32) + half + (size_t)off * 16;
                int8_t *buf = tile + (a ? half : 0);
                int nr = j < cols ? rows : 0;
                const double *src = block + h * 16;
                if (!use_strips) {
                    for (int r = 0; r < height; r += 4) {
                        size_t pos = (size_t)r * 16;
                        if (r >= nr) {
                            for (int t = 0; t < s; ++t)
                                _mm512_store_si512(buf + (size_t)t * stride + pos, zero);
                        } else if (fast[h]) {
                            encode_fast64(src + r * 72, 72, 16, lo[h], hi[h], s, tbl, true,
                                          perm, buf + pos, stride);
                        } else if (encode_scalar_strip(NULL, src + r * 72, 72, nr - r,
                                                    cols - j < 16 ? cols - j : 16, lo[h], hi[h],
                                                    tbl, 0, s, buf + pos, stride, true, perm) != 0) {
                            atomic_store_explicit(&plan->err_flag, -1, memory_order_relaxed);
                            if (use_nt || peer) _mm_sfence();
                            return -1;
                        }
                    }
                }
                for (int first = 0; first < s; first += ENCODE_STRIP_S) {
                    int count = encode_strip_count(s, first);
                    if (use_strips) {
                        for (int r = 0; r < height; r += 4)
                            encode_strip(plan, src + r * 72, 72, nr - r, 16, lo[h], hi[h], fast[h],
                                               tbl, first, count, true, perm, buf + r * 16, stride);
                    }
                    size_t base = (size_t)first * slice;
                    if (a) {
                        for (int t = 0; t < count; ++t)
                            transpose_16x16_epi32_store(buf + (size_t)t * stride,
                                packed + base + (size_t)t * slice + dst, use_nt);
                    } else {
                        flush_vnni4_slices_split(buf, stride, packed + base, peer ? peer + base : NULL,
                                                 slice, dst, count, height / 4, use_nt);
                    }
                }
            }
        }
    }
    return 0;
}


static int encode_pack_a_trans_blk(ozaki_amx_plan_t *plan, const pack_a_ctx_t *ctx,
                                   int ib, int col_blk, bool use_nt,
                                   const __m512i v_zero512, const __m512i v_vnni4_perm,
                                   int8_t tile_buf[ENCODE_STRIP_S][2112], double (*a_blk)[72]) {
    return encode_column_block(plan, ctx, NULL, ib, col_blk, NULL, use_nt, v_zero512,
                               v_vnni4_perm, &tile_buf[0][0], &a_blk[0][0]);
}

/* K-strip L2-staged EncPack-A for TransA (A stored K x M row-major -> a_pack layout [Mp/32][kb][32][64]) */
static inline __m512i vnni4_permutation(void) {
    uint8_t vnni4_idx_arr[64] __attribute__((aligned(64)));
    for (int jl = 0; jl < 16; ++jl) {
        for (int q = 0; q < 4; ++q) {
            vnni4_idx_arr[jl * 4 + q] = (uint8_t)(q * 16 + jl);
        }
    }
    return _mm512_load_si512((const __m512i *)vnni4_idx_arr);
}

static void task_encode_pack_a_trans(ozaki_amx_plan_t *plan, int tid, void *raw_ctx) {
    pack_a_ctx_t *ctx = (pack_a_ctx_t *)raw_ctx;
    const int col_blk = pack_column_block(ctx->Mp, plan_active_nthreads(plan));
    const int M_blocks = (ctx->Mp + col_blk - 1) / col_blk;
    const size_t slice_stride = (size_t)ctx->Mp * (size_t)ctx->Kp;
    const bool use_nt = ((size_t)ctx->s * slice_stride > (16u << 20));
    const __m512i v_zero512 = _mm512_setzero_si512();

    const __m512i v_vnni4_perm = vnni4_permutation();

    int8_t tile_buf[ENCODE_STRIP_S][2112] __attribute__((aligned(64)));
    double (*a_blk)[72] = plan_active_worker(plan, tid)->scratch.b_blk_buf;

    int ib;
    while (next_pack_item(plan, M_blocks, &ib)) {
        if (encode_pack_a_trans_blk(plan, ctx, ib, col_blk, use_nt, v_zero512, v_vnni4_perm,
                                    tile_buf, a_blk) != 0) {
            return;
        }
    }
    if (use_nt) _mm_sfence();
}

static int scale_b_cols_chunk(ozaki_amx_plan_t *plan, const pack_b_ctx_t *ctx, int c, int CHUNK,
                              int j_lo, int j_hi, int spread_thresh, __m512i abs_mask,
                              double amax_buf[64], double sumsq_buf[64], uint64_t amin_buf[64]) {
    const int j0 = j_lo + c * CHUNK;
    const int len = j_hi - j0 < CHUNK ? j_hi - j0 : CHUNK;
    return scale_columns(plan, ctx->B, ctx->ldb, ctx->K, j0, len, 16, spread_thresh,
                         ctx->nu, ctx->col_fast, ctx->tbl->log2_budget, abs_mask,
                         amax_buf, sumsq_buf, amin_buf);
}

static int scale_b_trans_chunk(ozaki_amx_plan_t *plan, const pack_b_ctx_t *ctx, int c, int CHUNK,
                               int j_lo, int j_hi, int spread_thresh) {
    const int K = ctx->K;
    const int ldb = ctx->ldb;
    const double *B = ctx->B;
    const double log2_budget = ctx->tbl->log2_budget;

    int j0 = j_lo + c * CHUNK;
    int j_end = (j0 + CHUNK < j_hi) ? (j0 + CHUNK) : j_hi;
    for (int j = j0; j < j_end; ++j) {
        const double *row = B + (size_t)j * (size_t)ldb;
        int32_t nu_j = 0;
        double amax = 0.0;
        if (scale_contiguous_row(plan, row, K, log2_budget, spread_thresh, &nu_j, &amax)) return -1;
        ctx->nu[j] = nu_j;
        ctx->col_fast[j] = shift_fits_i64(amax, nu_j);
    }
    return 0;
}

/* B uses a 64-column reduction or a 16-row reduction for B^T. */
static inline __attribute__((always_inline)) void scale_b_range(
    ozaki_amx_plan_t *plan, int tid, pack_b_ctx_t *ctx, bool transposed) {
    const int n = ctx->N;
    const int lo = ctx->scale_j_start > 0 ? ctx->scale_j_start : 0;
    const int hi = ctx->scale_j_end > 0 && ctx->scale_j_end < n ? ctx->scale_j_end : n;
    if (hi > lo) {
        const int threshold = ctx->check_illcond ? ozaki_amx_illcond_spread_threshold() : 0;
        const int chunk = transposed ? 16 : 64;
        const int chunks = (hi - lo - 1) / chunk + 1;
        const __m512i abs_mask = _mm512_set1_epi64(0x7FFFFFFFFFFFFFFFULL);
        _Alignas(64) double amax[64], sumsq[64];
        _Alignas(64) uint64_t amin[64];
        int c;
        while (next_pack_item(plan, chunks, &c)) {
            int rc = transposed
                ? scale_b_trans_chunk(plan, ctx, c, chunk, lo, hi, threshold)
                : scale_b_cols_chunk(plan, ctx, c, chunk, lo, hi, threshold, abs_mask, amax, sumsq, amin);
            if (rc != 0) return;
        }
    }
    if (tid == 0 && hi == n) pad_shifts(ctx->nu, ctx->col_fast, n, ctx->Np);
}

static void task_scale_b_cols(ozaki_amx_plan_t *plan, int tid, void *raw_ctx) {
    scale_b_range(plan, tid, raw_ctx, false);
}

static void task_scale_b_trans(ozaki_amx_plan_t *plan, int tid, void *raw_ctx) {
    scale_b_range(plan, tid, raw_ctx, true);
}

static int encode_pack_b_blk(ozaki_amx_plan_t *plan, const pack_b_ctx_t *ctx,
                             int jb, int col_blk, const uint8_t *panel_fast, bool use_nt,
                             const __m512i v_zero512, const __m512i v_vnni4_perm,
                             int8_t sub_tile[ENCODE_STRIP_S][1088], double *b_blk_flat) {
    return encode_column_block(plan, NULL, ctx, jb, col_blk, panel_fast, use_nt, v_zero512,
                               v_vnni4_perm, &sub_tile[0][0], b_blk_flat);
}

/* K-strip row-major blocked EncPack-B writing cols [j_start, j_end_pad) into KC-slab VNNI4 layout (+ optional dual NT peer write) */
static void task_encode_pack_b(ozaki_amx_plan_t *plan, int tid, void *raw_ctx) {
    pack_b_ctx_t *ctx = (pack_b_ctx_t *)raw_ctx;
    const int j_span = ctx->j_end_pad - ctx->j_start;
    if (j_span <= 0) return;

    const bool use_nt = ((size_t)ctx->s * (size_t)j_span * (size_t)ctx->Kp > (16u << 20));
    int8_t *peer_b = ctx->peer_b_pack;
    const __m512i v_zero512 = _mm512_setzero_si512();

    const __m512i v_vnni4_perm = vnni4_permutation();

    /* L1d-fit 32x64 (or 32x32 for small N) staging: 17.0 KiB sub_tile + 18.0 KiB b_blk <= 35.0 KiB <= 48 KiB L1d */
    const int col_blk = pack_column_block(j_span, plan_active_nthreads(plan));
    const int N_blocks = (j_span + col_blk - 1) / col_blk;

    int8_t sub_tile[ENCODE_STRIP_S][1088] __attribute__((aligned(64)));
    double *b_blk_flat = &plan_active_worker(plan, tid)->scratch.b_blk_buf[0][0];

    int jb;
    while (next_pack_item(plan, N_blocks, &jb)) {
        if (encode_pack_b_blk(plan, ctx, jb, col_blk, NULL, use_nt, v_zero512, v_vnni4_perm,
                              sub_tile, b_blk_flat) != 0) {
            return;
        }
    }
    if (use_nt || peer_b) _mm_sfence();
}

static int encode_pack_b_trans_panel(ozaki_amx_plan_t *plan, const pack_b_ctx_t *ctx,
                                     int item, int np_start, bool use_nt, const __m512i v_zero512,
                                     int8_t raw16x64[ENCODE_STRIP_S][1088]) {
    const ozaki_amx_moduli_t *tbl = ctx->tbl;
    const int s = ctx->s;
    const bool use_strips = need_encode_strips(s, tbl);
    const int K = ctx->K;
    const int N = ctx->N;
    const int ldb = ctx->ldb;
    const int K_tiles = ctx->K_tiles;
    const int kc_tiles = (ctx->kc_tiles > 0 && ctx->kc_tiles < K_tiles) ? ctx->kc_tiles : K_tiles;
    const size_t slice_stride = (size_t)ctx->Np * (size_t)ctx->Kp;
    int8_t *peer_b = ctx->peer_b_pack;

    int np = np_start + item;
    for (int sn = 0; sn < 2; ++sn) {
        int j0 = np * 32 + sn * 16;
        size_t sub_off = (size_t)sn * 1024u;
        if (j0 >= N) {
            for (int kb = 0; kb < K_tiles; ++kb) {
                size_t dst_off = kcslab_tile_off(ctx->Np, kb, kc_tiles, K_tiles, np) + sub_off;
                for (int t = 0; t < s; ++t) {
                    __m512i *dst = (__m512i *)(ctx->b_pack + (size_t)t * slice_stride + dst_off);
                    if (use_nt) {
                        for (int z = 0; z < 16; ++z) _mm512_stream_si512(dst + z, v_zero512);
                    } else {
                        for (int z = 0; z < 16; ++z) _mm512_store_si512(dst + z, v_zero512);
                    }
                    if (peer_b) {
                        __m512i *pdst = (__m512i *)(peer_b + (size_t)t * slice_stride + dst_off);
                        for (int z = 0; z < 16; ++z) _mm512_stream_si512(pdst + z, v_zero512);
                    }
                }
            }
            continue;
        }

        __m512d v_shift[16];
        uint8_t fast[16];
        for (int jl = 0; jl < 16; ++jl) {
            int j = j0 + jl;
            if (j < N) {
                v_shift[jl] = _mm512_set1_pd((double)ctx->nu[j]);
                fast[jl] = ctx->col_fast[j];
            } else {
                v_shift[jl] = _mm512_setzero_pd();
                fast[jl] = 1;
            }
        }

        for (int kb = 0; kb < K_tiles; ++kb) {
            int k0 = kb * 64;
            if (use_strips) {
                const size_t dst_off = kcslab_tile_off(ctx->Np, kb, kc_tiles, K_tiles, np) + sub_off;
                for (int first = 0; first < s; first += ENCODE_STRIP_S) {
                    int count = encode_strip_count(s, first);
                    for (int jl = 0; jl < 16; ++jl) {
                        int j = j0 + jl;
                        const double *row = j < N ? ctx->B + (size_t)j * (size_t)ldb + k0 : NULL;
                        encode_strip(plan, row, 16, 4, j < N ? K - k0 : 0, v_shift[jl], v_shift[jl],
                                     fast[jl], tbl, first, count, false, v_zero512, &raw16x64[0][jl * 64], 1088u);
                    }
                    for (int t = 0; t < count; ++t) {
                        size_t slice_off = (size_t)(first + t) * slice_stride + dst_off;
                        transpose_16x16_epi32_store(raw16x64[t], ctx->b_pack + slice_off, use_nt);
                    }
                    if (peer_b) {
                        for (int t = 0; t < count; ++t) {
                            size_t slice_off = (size_t)(first + t) * slice_stride + dst_off;
                            transpose_16x16_epi32_store(raw16x64[t], peer_b + slice_off, true);
                        }
                    }
                }
                continue;
            }
            for (int jl = 0; jl < 16; ++jl) {
                int j = j0 + jl;
                size_t row_off = (size_t)jl * 64u;
                if (j >= N || k0 >= K) {
                    for (int t = 0; t < s; ++t) {
                        _mm512_store_si512((__m512i *)(raw16x64[t] + row_off), v_zero512);
                    }
                    continue;
                }
                const double *row = ctx->B + (size_t)j * (size_t)ldb;
                if (encode_small_row(row + k0, K - k0, v_shift[jl], fast[jl], s, tbl,
                                     &raw16x64[0][row_off], 1088u) != 0) {
                    atomic_store_explicit(&plan->err_flag, -1, memory_order_relaxed);
                    if (use_nt || peer_b) _mm_sfence();
                    return -1;
                }
            }

            /* Transpose [16 n-cols][16 k-words] -> [16 k-words][16 n-cols] (VNNI4 B_pack layout):
             * split local-then-peer + half-phased slice loops to avoid 32-stream WCB/dTLB thrash */
            size_t dst_off = kcslab_tile_off(ctx->Np, kb, kc_tiles, K_tiles, np) + sub_off;
            const int s_mid = (s + 1) / 2;
            for (int ph = 0; ph < 2; ++ph) {
                int t0 = (ph == 0) ? 0 : s_mid;
                int t1 = (ph == 0) ? s_mid : s;
                for (int t = t0; t < t1; ++t) {
                    transpose_16x16_epi32_store(raw16x64[t],
                                                ctx->b_pack + (size_t)t * slice_stride + dst_off, use_nt);
                }
            }
            if (peer_b) {
                for (int ph = 0; ph < 2; ++ph) {
                    int t0 = (ph == 0) ? 0 : s_mid;
                    int t1 = (ph == 0) ? s_mid : s;
                    for (int t = t0; t < t1; ++t) {
                        transpose_16x16_epi32_store(raw16x64[t],
                                                    peer_b + (size_t)t * slice_stride + dst_off, true);
                    }
                }
            }
        }
    }
    return 0;
}

/* Vectorized row-streaming EncPack-B for TransB (B stored N x K row-major) cols [j_start, j_end_pad) (+ optional dual peer NT write) */
static void task_encode_pack_b_trans(ozaki_amx_plan_t *plan, int tid, void *raw_ctx) {
    (void)tid;
    pack_b_ctx_t *ctx = (pack_b_ctx_t *)raw_ctx;
    const int np_start = ctx->j_start / 32;
    const int np_end = ctx->j_end_pad / 32;
    const int n_panels_todo = np_end - np_start;
    if (n_panels_todo <= 0) return;

    const bool use_nt = ((size_t)ctx->s * (size_t)(ctx->j_end_pad - ctx->j_start) * (size_t)ctx->Kp > (16u << 20));
    int8_t *peer_b = ctx->peer_b_pack;
    const __m512i v_zero512 = _mm512_setzero_si512();

    int8_t raw16x64[ENCODE_STRIP_S][1088] __attribute__((aligned(64)));

    int item;
    while (next_pack_item(plan, n_panels_todo, &item)) {
        if (encode_pack_b_trans_panel(plan, ctx, item, np_start, use_nt, v_zero512, raw16x64) != 0) {
            return;
        }
    }
    if (use_nt || peer_b) _mm_sfence();
}

static inline uint64_t now_ns_fast(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

typedef struct {
    pack_a_ctx_t actx;
    pack_b_ctx_t bctx;
    ozaki_trans_t trans_a;
    ozaki_trans_t trans_b;
    int k_b_workers;
    int spread_thresh_a;
    int spread_thresh_b;
    int sb_j_lo, sb_j_hi, sb_chunk_sz, sb_chunks;
    int eb_col_blk, eb_chunks, eb_np_start;
    int sa_chunk_sz, sa_chunks;
    int ea_col_blk, ea_chunks;
    bool use_nt_a;
    bool use_nt_b;
    int track_prof;
    _Atomic size_t sb_next;
    _Atomic int sb_rem;
    _Atomic size_t eb_next;
    _Atomic size_t sa_next;
    _Atomic int sa_rem;
    _Atomic size_t ea_next;
    _Atomic uint64_t ns_sa;
    _Atomic uint64_t ns_ea;
    _Atomic uint64_t ns_sb;
    _Atomic uint64_t ns_eb;
} dual_prep_ctx_t;

static void task_dual_prepack_b_and_enc_a(ozaki_amx_plan_t *plan, int tid, void *raw_ctx) {
    dual_prep_ctx_t *ctx = (dual_prep_ctx_t *)raw_ctx;
    const __m512i v_zero512 = _mm512_setzero_si512();
    const __m512i abs_mask = _mm512_set1_epi64(0x7FFFFFFFFFFFFFFFULL);

    const __m512i v_vnni4_perm = vnni4_permutation();

    union {
        int8_t a_strip[OZAKI_MAX_MODULI][576];
        int8_t a_tile[ENCODE_STRIP_S][2112];
        int8_t b_sub[ENCODE_STRIP_S][1088];
        int8_t b_raw[ENCODE_STRIP_S][1088];
    } work_u __attribute__((aligned(64)));
    double amax_buf[256] __attribute__((aligned(64)));
    double sumsq_buf[256] __attribute__((aligned(64)));
    uint64_t amin_buf[256] __attribute__((aligned(64)));
    double *blk_flat = &plan_active_worker(plan, tid)->scratch.b_blk_buf[0][0];
    double (*blk_rows)[72] = plan_active_worker(plan, tid)->scratch.b_blk_buf;

    const bool prefer_b = (tid < ctx->k_b_workers);
    const int tp = ctx->track_prof;
    uint64_t l_sa = 0, l_ea = 0, l_sb = 0, l_eb = 0;
    bool did_nt = false;

    for (;;) {
        if (atomic_load_explicit(&plan->err_flag, memory_order_relaxed)) break;
        bool did_work = false;

        for (int pass = 0; pass < 2 && !did_work; ++pass) {
            bool do_b = prefer_b ? (pass == 0) : (pass == 1);
            if (do_b) {
                if ((int)atomic_load_explicit(&ctx->sb_next, memory_order_relaxed) < ctx->sb_chunks) {
                    size_t item = atomic_fetch_add_explicit(&ctx->sb_next, 1u, memory_order_relaxed);
                    if ((int)item < ctx->sb_chunks) {
                        uint64_t t0 = tp ? now_ns_fast() : 0;
                        int rc = (ctx->trans_b == OZAKI_NO_TRANS)
                            ? scale_b_cols_chunk(plan, &ctx->bctx, (int)item, ctx->sb_chunk_sz,
                                                 ctx->sb_j_lo, ctx->sb_j_hi, ctx->spread_thresh_b,
                                                 abs_mask, amax_buf, sumsq_buf, amin_buf)
                            : scale_b_trans_chunk(plan, &ctx->bctx, (int)item, ctx->sb_chunk_sz,
                                                  ctx->sb_j_lo, ctx->sb_j_hi, ctx->spread_thresh_b);
                        atomic_fetch_sub_explicit(&ctx->sb_rem, 1, memory_order_release);
                        if (tp) l_sb += now_ns_fast() - t0;
                        if (rc != 0) break;
                        did_work = true;
                        break;
                    }
                }
                if (atomic_load_explicit(&ctx->sb_rem, memory_order_acquire) == 0 &&
                    (int)atomic_load_explicit(&ctx->eb_next, memory_order_relaxed) < ctx->eb_chunks) {
                    size_t item = atomic_fetch_add_explicit(&ctx->eb_next, 1u, memory_order_relaxed);
                    if ((int)item < ctx->eb_chunks) {
                        uint64_t t0 = tp ? now_ns_fast() : 0;
                        if (ctx->use_nt_b || ctx->bctx.peer_b_pack) did_nt = true;
                        int rc = (ctx->trans_b == OZAKI_NO_TRANS)
                            ? encode_pack_b_blk(plan, &ctx->bctx, (int)item, ctx->eb_col_blk, NULL, ctx->use_nt_b,
                                                v_zero512, v_vnni4_perm, work_u.b_sub, blk_flat)
                            : encode_pack_b_trans_panel(plan, &ctx->bctx, (int)item, ctx->eb_np_start, ctx->use_nt_b,
                                                        v_zero512, work_u.b_raw);
                        if (tp) l_eb += now_ns_fast() - t0;
                        if (rc != 0) break;
                        did_work = true;
                        break;
                    }
                }
            } else {
                if ((int)atomic_load_explicit(&ctx->sa_next, memory_order_relaxed) < ctx->sa_chunks) {
                    size_t item = atomic_fetch_add_explicit(&ctx->sa_next, 1u, memory_order_relaxed);
                    if ((int)item < ctx->sa_chunks) {
                        uint64_t t0 = tp ? now_ns_fast() : 0;
                        int rc = scale_a_trans_chunk(plan, &ctx->actx, (int)item, ctx->sa_chunk_sz,
                                                     ctx->spread_thresh_a, abs_mask,
                                                     amax_buf, sumsq_buf, amin_buf);
                        atomic_fetch_sub_explicit(&ctx->sa_rem, 1, memory_order_release);
                        if (tp) l_sa += now_ns_fast() - t0;
                        if (rc != 0) break;
                        did_work = true;
                        break;
                    }
                }
                if (atomic_load_explicit(&ctx->sa_rem, memory_order_acquire) == 0 &&
                    (int)atomic_load_explicit(&ctx->ea_next, memory_order_relaxed) < ctx->ea_chunks) {
                    size_t item = atomic_fetch_add_explicit(&ctx->ea_next, 1u, memory_order_relaxed);
                    if ((int)item < ctx->ea_chunks) {
                        uint64_t t0 = tp ? now_ns_fast() : 0;
                        if (ctx->use_nt_a) did_nt = true;
                        int rc = (ctx->trans_a == OZAKI_NO_TRANS)
                            ? encode_pack_a_panel(plan, &ctx->actx, (int)item, ctx->spread_thresh_a,
                                                  ctx->use_nt_a, v_zero512, work_u.a_strip)
                            : encode_pack_a_trans_blk(plan, &ctx->actx, (int)item, ctx->ea_col_blk,
                                                      ctx->use_nt_a, v_zero512, v_vnni4_perm,
                                                      work_u.a_tile, blk_rows);
                        if (tp) l_ea += now_ns_fast() - t0;
                        if (rc != 0) break;
                        did_work = true;
                        break;
                    }
                }
            }
        }

        if (!did_work) {
            if (atomic_load_explicit(&plan->err_flag, memory_order_relaxed)) break;
            bool sb_done = (atomic_load_explicit(&ctx->sb_rem, memory_order_acquire) == 0);
            bool sa_done = (atomic_load_explicit(&ctx->sa_rem, memory_order_acquire) == 0);
            bool eb_done = sb_done &&
                ((int)atomic_load_explicit(&ctx->eb_next, memory_order_relaxed) >= ctx->eb_chunks);
            bool ea_done = sa_done &&
                ((int)atomic_load_explicit(&ctx->ea_next, memory_order_relaxed) >= ctx->ea_chunks);
            if (eb_done && ea_done) break;
            _mm_pause();
        }
    }

    if (did_nt) _mm_sfence();
    if (tp) {
        atomic_fetch_add_explicit(&ctx->ns_sa, l_sa, memory_order_relaxed);
        atomic_fetch_add_explicit(&ctx->ns_ea, l_ea, memory_order_relaxed);
        atomic_fetch_add_explicit(&ctx->ns_sb, l_sb, memory_order_relaxed);
        atomic_fetch_add_explicit(&ctx->ns_eb, l_eb, memory_order_relaxed);
    }
}

static bool valid_pack_table(const ozaki_amx_plan_t *plan, const ozaki_amx_moduli_t *tbl) {
    if (!tbl || tbl->s < 2 || tbl->s > plan->max_s) return false;
    for (int i = 0; i < tbl->s; ++i)
        if (tbl->m[i] < 3 || tbl->m[i] > 256) return false;
    return true;
}

int ozaki_amx_encode_pack_a(ozaki_amx_plan_t *plan, int M, int K, const double *A, int lda,
                            const ozaki_amx_moduli_t *tbl) {
    if (!plan || !plan->a_pack || !A || M <= 0 || K <= 0 || lda < K || !valid_pack_table(plan, tbl)) return -1;
    int Mp = round_up_i(M, 32);
    int Kp = round_up_i(K, 64);
    if (Mp > plan->max_m || Kp > plan->max_k) return -1;
    plan->last_a_slice_stride = (size_t)Mp * (size_t)Kp;
    pack_a_ctx_t ctx = {
        M, K, Mp, Kp, Kp / 64, Kp / 64, tbl->s, lda, A, plan->a_pack, plan->mu, plan->row_fast, tbl, 0, 0, 0
    };
    plan_run_parallel(plan, task_encode_pack_a, &ctx);
    return atomic_load_explicit(&plan->err_flag, memory_order_relaxed);
}

int ozaki_amx_encode_pack_b(ozaki_amx_plan_t *plan, int K, int N, const double *B, int ldb,
                            const ozaki_amx_moduli_t *tbl) {
    if (!plan || !plan->b_pack || !B || K <= 0 || N <= 0 || ldb < N || !valid_pack_table(plan, tbl)) return -1;
    int Kp = round_up_i(K, 64);
    int Np = round_up_i(N, 32);
    if (Kp > plan->max_k || Np > plan->max_n) return -1;
    plan->last_b_slice_stride = (size_t)Np * (size_t)Kp;
    pack_b_ctx_t ctx = {
        K, N, Kp, Np, Kp / 64, Kp / 64, tbl->s, ldb, 0, Np, 0, N,
        B, plan->b_pack, NULL, plan->nu, plan->col_fast, tbl, 0
    };
    plan_run_parallel(plan, task_scale_b_cols, &ctx);
    int err = atomic_load_explicit(&plan->err_flag, memory_order_relaxed);
    if (err != 0) return err;
    plan_run_parallel(plan, task_encode_pack_b, &ctx);
    return atomic_load_explicit(&plan->err_flag, memory_order_relaxed);
}
