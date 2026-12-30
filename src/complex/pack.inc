/* ============================================================================
 * 4. Shared AVX-512 encoding and panel packing
 * ============================================================================ */

enum {
    Z_SLICES = OZAKI_Z2M_MAX_MODULI > OZAKI_Z4M_MAX_MODULI ? OZAKI_Z2M_MAX_MODULI : OZAKI_Z4M_MAX_MODULI,
    Z_STRIP = 8 * 64 + 64,    /* one extra cache line to avoid 4 KiB aliasing */
    Z_PANEL = 16 * 64 + 64
};

typedef struct {
    const ozaki_amx_moduli_t *tbl;
    const ozaki_z2m_moduli_table_t *ztbl;  /* NULL for Direct 4M */
    z_scale_set_t scales;
} z_encoder_t;

/* Plane p/m carries Gaussian +/- for 2M, real/imaginary for 4M. */
typedef struct {
    int8_t *p, *m;
    size_t stride;
} z_planes_t;

static inline z_planes_t z_at(z_planes_t x, size_t offset) {
    return (z_planes_t){x.p + offset, x.m + offset, x.stride};
}

static inline bool z_fast(const z_encoder_t *enc, int j, bool for_4m) {
    return enc->scales.fast_re[j] && (!for_4m || enc->scales.fast_im[j]);
}

typedef struct {
    __m512d r0, r1, i0, i1;
} z_group_t;

static inline __attribute__((always_inline)) z_group_t z_load_direct(const ozaki_complex64_t *p, int len, bool conj) {
    z_group_t v;
    load_z8(p, len, &v.r0, &v.i0);
    if (len > 8) load_z8(p + 8, len - 8, &v.r1, &v.i1);
    else v.r1 = v.i1 = _mm512_setzero_pd();
    if (conj) {
        const __m512d sign = _mm512_set1_pd(-0.0);
        v.i0 = _mm512_xor_pd(v.i0, sign);
        v.i1 = _mm512_xor_pd(v.i1, sign);
    }
    return v;
}

/* Split inputs are padded and conjugated during staging. */
static inline __attribute__((always_inline)) z_group_t z_load_split(const double *re, const double *im) {
    return (z_group_t){_mm512_load_pd(re), _mm512_load_pd(re + 8),
                       _mm512_load_pd(im), _mm512_load_pd(im + 8)};
}

static inline __attribute__((always_inline)) void z_store_line(
    int8_t *dst, const __m128i bytes[4], const __m512i *vnni_perm) {
    __m512i line = encode_four_byte_groups(bytes[0], bytes[1], bytes[2], bytes[3]);
    if (vnni_perm) line = _mm512_permutexvar_epi8(*vnni_perm, line);
    _mm512_store_si512((__m512i *)dst, line);
}

/* Only 2M combines real and imaginary residues into Gaussian planes.
 * Encodes real and imaginary components via ozaki_amx_encode_wide64, then
 * projects pointwise in AVX-512. All kZ2mModuli are pairwise-coprime odd
 * moduli <= 241 (including composites 205 = 5*41 and 221 = 13*17), so
 * |vr +/- r_c * vi| <= 14520 << 2^24 with no exact halves (exact under ENCODE_RN). */
static inline void z2m_combine_wide64(
    ozaki_amx_plan_t *plan, const z_encoder_t *enc, const double *re, const double *im,
    size_t pitch, __m512d lo, __m512d hi, const __m512i *perm, z_planes_t dst) {
    _Alignas(64) int8_t er[Z_SLICES * 64], ei[Z_SLICES * 64];
    const ozaki_amx_moduli_t *tbl = enc->tbl;
    const ozaki_z2m_moduli_table_t *ztbl = enc->ztbl;
    const int s = tbl->s;
    ozaki_amx_encode_wide64(plan, tbl, re, pitch, lo, hi, perm, er, 64);
    ozaki_amx_encode_wide64(plan, tbl, im, pitch, lo, hi, perm, ei, 64);
    for (int t = 0; t < s; ++t) {
        encode_modulus_t d = encode_modulus(tbl, t);
        __m512i vroot = _mm512_set1_epi32(ztbl->r_centered[t]);
        __m128i ep[4], em[4];
        const int8_t *tr = er + (size_t)t * 64u;
        const int8_t *ti = ei + (size_t)t * 64u;
        for (int c = 0; c < 4; ++c) {
            __m512i vr = _mm512_cvtepi8_epi32(_mm_load_si128((const __m128i *)(tr + c * 16)));
            __m512i vi = _mm512_cvtepi8_epi32(_mm_load_si128((const __m128i *)(ti + c * 16)));
            __m512i proj = _mm512_mullo_epi32(vi, vroot);
            ep[c] = residue_bytes16(_mm512_add_epi32(vr, proj), d);
            em[c] = residue_bytes16(_mm512_sub_epi32(vr, proj), d);
        }
        z_store_line(dst.p + (size_t)t * dst.stride, ep, NULL);
        z_store_line(dst.m + (size_t)t * dst.stride, em, NULL);
    }
}

/* 4M stores independent real and imaginary residues. 2M projects the
 * same pair onto the two Gaussian roots before the final centering. */
static inline void z_residues16(__m512i r01, __m512i r23, __m512i i01, __m512i i23,
                                encode_modulus_t d, bool for_4m, __m512i root,
                                __m128i *plus, __m128i *minus) {
    __m512i re = enc_digit_sum16(r01, r23, d);
    __m512i im = enc_digit_sum16(i01, i23, d);
    if (!for_4m) {
        /* Fold only the imaginary sum before multiplying by the root.
         * XOR centers its low word, b16 restores the 2^15 bias. */
        im = _mm512_xor_si512(im, _mm512_set1_epi32(0x8000));
        /* c01 holds (1, c16). The first positive root fits the low word
         * without carrying into the high word, and |root*c16| < 2^14. */
        __m512i proj = _mm512_dpwssd_epi32(_mm512_mullo_epi32(d.b16, root),
                                           im, _mm512_mullo_epi32(d.c01, root));
        im = _mm512_sub_epi32(re, proj);
        re = _mm512_add_epi32(re, proj);
    }
    *plus = residue_bytes16(re, d);
    *minus = residue_bytes16(im, d);
}

/* Keep the four fixed-size word arrays and a local slice count here.
 * ICX can retain the input words across all reductions. The VNNI4 form
 * reads four staged rows, the row form reads four adjacent groups. */
static inline __attribute__((always_inline)) void z_encode_64(
    const ozaki_complex64_t *direct, const double *re, const double *im, int conj,
    __m512d shr0, __m512d shr1, __m512d shi0, __m512d shi1, int s,
    const ozaki_amx_moduli_t *tbl, const ozaki_z2m_moduli_table_t *ztbl, bool for_4m,
    int pitch, const __m512i *vnni_perm, int8_t *buf_p, int8_t *buf_m, size_t stride) {
    __m512i Pr01[4], Pr23[4], Pi01[4], Pi23[4];
    __m128i sr0[4], si0[4];
    for (int c = 0; c < 4; ++c) {
        z_group_t x = direct ? z_load_direct(direct + c * 16, 16, conj)
                             : z_load_split(re + c * pitch, im + c * pitch);
        sr0[c] = encode_digits16(_mm512_scalef_pd(x.r0, shr0), _mm512_scalef_pd(x.r1, shr1),
                                 &Pr01[c], &Pr23[c]);
        si0[c] = encode_digits16(_mm512_scalef_pd(x.i0, shi0), _mm512_scalef_pd(x.i1, shi1),
                                 &Pi01[c], &Pi23[c]);
    }

    if (for_4m) {
        z_store_line(buf_p, sr0, vnni_perm);
        z_store_line(buf_m, si0, vnni_perm);
    }
    for (int t = for_4m ? 1 : 0; t < s; ++t) {
        encode_modulus_t d = encode_modulus(tbl, t);
        __m512i root = for_4m ? _mm512_setzero_si512() : _mm512_set1_epi32(ztbl->r_centered[t]);
        __m128i ep[4], em[4];
        for (int c = 0; c < 4; ++c)
            z_residues16(Pr01[c], Pr23[c], Pi01[c], Pi23[c], d, for_4m, root, &ep[c], &em[c]);
        z_store_line(buf_p + t * stride, ep, vnni_perm);
        z_store_line(buf_m + t * stride, em, vnni_perm);
    }
}

/* Keep the direct microkernel separate from the worker's tail handling
 * and streaming copies. Both contiguous A and transposed B use it. */
static __attribute__((noinline)) void z2m_encode_64_row_direct(
    const ozaki_complex64_t *row, int conj, __m512d sh, int s,
    const ozaki_z2m_moduli_table_t *ztbl, int8_t *p, int8_t *m, size_t stride) {
    z_encode_64(row, NULL, NULL, conj, sh, sh, sh, sh, s, &ztbl->crt_table, ztbl, false,
                16, NULL, p, m, stride);
}

static __attribute__((noinline)) void z4m_encode_64_row_direct(
    const ozaki_complex64_t *row, int conj, __m512d sr, __m512d si, int s,
    const ozaki_amx_moduli_t *tbl, int8_t *p, int8_t *m, size_t stride) {
    z_encode_64(row, NULL, NULL, conj, sr, sr, si, si, s, tbl, NULL, true,
                16, NULL, p, m, stride);
}

/* Only direct row tails need a 16-element masked group. */
static inline void z_encode_tail16(const z_encoder_t *enc, bool for_4m, z_group_t v,
                                   __m512d sr, __m512d si, z_planes_t dst) {
    const ozaki_amx_moduli_t *tbl = enc->tbl;
    const int s = tbl->s;
    __m512i r01, r23, i01, i23;
    __m128i lr = encode_digits16(_mm512_scalef_pd(v.r0, sr), _mm512_scalef_pd(v.r1, sr), &r01, &r23);
    __m128i li = encode_digits16(_mm512_scalef_pd(v.i0, si), _mm512_scalef_pd(v.i1, si), &i01, &i23);
    if (for_4m) {
        _mm_store_si128((__m128i *)dst.p, lr);
        _mm_store_si128((__m128i *)dst.m, li);
    }
    for (int t = for_4m ? 1 : 0; t < s; ++t) {
        __m512i root = for_4m ? _mm512_setzero_si512() : _mm512_set1_epi32(enc->ztbl->r_centered[t]);
        __m128i p, m;
        z_residues16(r01, r23, i01, i23, encode_modulus(tbl, t), for_4m, root, &p, &m);
        _mm_store_si128((__m128i *)(dst.p + t * dst.stride), p);
        _mm_store_si128((__m128i *)(dst.m + t * dst.stride), m);
    }
}

static inline void z_zero_row(z_planes_t dst, int s) {
    for (int t = 0; t < s; ++t) {
        _mm512_store_si512(dst.p + t * dst.stride, _mm512_setzero_si512());
        _mm512_store_si512(dst.m + t * dst.stride, _mm512_setzero_si512());
    }
}

/* Keep the deinterleave buffers out of the narrow encoder. Transposed A
 * already supplies a pair of padded rows. The real encoder owns the wide
 * split, residue reduction and exceptional scalar fallback. */
static __attribute__((noinline)) void z4m_pack_wide_row(
    ozaki_amx_plan_t *plan, const z_encoder_t *enc, int j, bool for_4m,
    const ozaki_complex64_t *direct, const double *re, const double *im,
    bool conj, int len, z_planes_t dst) {
    _Alignas(64) double r[64], i[64];
    if (direct) {
        for (int k = 0; k < 64; k += 16) {
            z_group_t x = {0};
            if (k < len) x = z_load_direct(direct + k, len - k, conj);
            _mm512_store_pd(r + k, x.r0); _mm512_store_pd(r + k + 8, x.r1);
            _mm512_store_pd(i + k, x.i0); _mm512_store_pd(i + k + 8, x.i1);
        }
        re = r;
        im = i;
    }
    __m512d sr = _mm512_set1_pd((double)enc->scales.re[j]);
    if (for_4m) {
        __m512d si = _mm512_set1_pd((double)enc->scales.im[j]);
        ozaki_amx_encode_wide64(plan, enc->tbl, re, 16, sr, sr, NULL, dst.p, dst.stride);
        ozaki_amx_encode_wide64(plan, enc->tbl, im, 16, si, si, NULL, dst.m, dst.stride);
    } else {
        z2m_combine_wide64(plan, enc, re, im, 16, sr, sr, NULL, dst);
    }
}

/* NoTrans A and Trans B are contiguous rows. Trans A supplies a pair of
 * zero-padded, split rows. Specialize the full-row load at the call site. */
static inline __attribute__((always_inline)) int z_pack_row(
    ozaki_amx_plan_t *plan, const z_encoder_t *enc, int j, bool for_4m, const ozaki_complex64_t *direct,
    const double *re, const double *im, bool conj, int len, z_planes_t dst) {
    if (!z_fast(enc, j, for_4m)) {
        z4m_pack_wide_row(plan, enc, j, for_4m, direct, re, im, conj, len, dst);
        return 0;
    }

    __m512d sr = _mm512_set1_pd((double)enc->scales.re[j]);
    __m512d si = for_4m ? _mm512_set1_pd((double)enc->scales.im[j]) : sr;
    int s = enc->tbl->s;
    if (!direct) {
        z_encode_64(NULL, re, im, 0, sr, sr, si, si, s, enc->tbl, enc->ztbl, for_4m,
                    16, NULL, dst.p, dst.m, dst.stride);
    } else if (len >= 64) {
        if (for_4m) z4m_encode_64_row_direct(direct, conj, sr, si, s, enc->tbl, dst.p, dst.m, dst.stride);
        else z2m_encode_64_row_direct(direct, conj, sr, s, enc->ztbl, dst.p, dst.m, dst.stride);
    } else {
        for (int k = 0; k < 64; k += 16) {
            z_planes_t out = z_at(dst, k);
            if (k < len) {
                z_encode_tail16(enc, for_4m, z_load_direct(direct + k, len - k, conj), sr, si, out);
            } else {
                for (int t = 0; t < s; ++t) {
                    _mm_store_si128((__m128i *)(out.p + t * out.stride), _mm_setzero_si128());
                    _mm_store_si128((__m128i *)(out.m + t * out.stride), _mm_setzero_si128());
                }
            }
        }
    }
    return 0;
}

typedef struct {
    int n, K, padded, Kp, K_tiles, kc_tiles, ld, conj;
    int start, end; /* panel boundaries, aligned to 32 */
    const ozaki_complex64_t *mat;
    int8_t *plus, *minus, *peer_plus, *peer_minus;
    z_encoder_t enc;
    z_scale_ctx_t *scan; /* optional row scan before packing a full 2M A */
} z_pack_ctx_t;

static inline bool z_use_nt(const z_pack_ctx_t *ctx) {
    size_t stride = (size_t)ctx->padded * ctx->Kp;
    return ctx->peer_plus || stride * ctx->enc.tbl->s * 2u > (32u << 20);
}

static inline __attribute__((always_inline)) void z_copy_lines(
    int8_t *dst, const int8_t *src, int lines, bool nt) {
    __m512i *d = (__m512i *)dst;
    const __m512i *p = (const __m512i *)src;
    if (nt) {
        for (int i = 0; i < lines; ++i) {
            _mm512_stream_si512(d + i, p ? _mm512_load_si512(p + i) : _mm512_setzero_si512());
        }
    } else {
        for (int i = 0; i < lines; ++i) {
            _mm512_store_si512(d + i, p ? _mm512_load_si512(p + i) : _mm512_setzero_si512());
        }
    }
}

static inline __attribute__((always_inline)) void z_write_slice(
    int8_t *local, int8_t *peer, size_t offset, const int8_t *src, int lines, bool transpose, bool nt) {
    if (transpose) {
        ozaki_transpose_16x16_epi32_store_dual(src, local + offset, peer ? peer + offset : NULL, nt);
    } else {
        z_copy_lines(local + offset, src, lines, nt);
        if (nt && peer) z_copy_lines(peer + offset, src, lines, true);
    }
}

/* For strided B, finish the plus streams (local and peer) before
 * starting the minus streams. A null source denotes an empty subpanel.
 * Other layouts write both planes per slice. */
static inline __attribute__((always_inline)) void z_write_panel_mode(
    const z_pack_ctx_t *ctx, z_planes_t src, size_t offset,
    int lines, bool transpose, bool phased, bool nt) {
    size_t stride = (size_t)ctx->padded * ctx->Kp;
    const int s = ctx->enc.tbl->s;
    for (int t = 0; t < s; ++t) {
        const int8_t *p = src.p ? src.p + t * src.stride : NULL;
        z_write_slice(ctx->plus, ctx->peer_plus, offset + t * stride, p, lines, transpose, nt);
        if (!phased) {
            z_write_slice(ctx->minus, ctx->peer_minus, offset + t * stride,
                          src.m + t * src.stride, lines, transpose, nt);
        }
    }
    if (phased) {
        for (int t = 0; t < s; ++t) {
            const int8_t *m = src.m ? src.m + t * src.stride : NULL;
            z_write_slice(ctx->minus, ctx->peer_minus, offset + t * stride, m, lines, transpose, nt);
        }
    }
}

/* Branch once per panel so that the streaming and cached stores remain
 * separate all the way through code generation. */
static inline __attribute__((always_inline)) void z_write_panel(
    const z_pack_ctx_t *ctx, z_planes_t src, size_t offset,
    int lines, bool transpose, bool phased, bool nt) {
    if (transpose) z_write_panel_mode(ctx, src, offset, lines, true, phased, nt);
    else if (nt) z_write_panel_mode(ctx, src, offset, lines, false, phased, true);
    else z_write_panel_mode(ctx, src, offset, lines, false, phased, false);
}

static inline size_t z_tile_offset(const z_pack_ctx_t *ctx, int kb, int panel) {
    return kcslab_tile_off(ctx->padded, kb, ctx->kc_tiles, ctx->K_tiles, panel);
}

/* The same contiguous K rows feed A strips and transposed B panels.
 * B transposes the packed int32 words into VNNI4 order on writeback. */
static inline __attribute__((always_inline)) void z_pack_contiguous(
    ozaki_amx_plan_t *plan, const z_pack_ctx_t *ctx, bool for_4m, bool is_b, z_planes_t buf) {
    z_pack_ctx_t local = *ctx;
    if (!is_b) local.peer_plus = local.peer_minus = NULL;
    ctx = &local;
    const bool nt = z_use_nt(ctx);
    z_scale_ctx_t *scan = (!is_b && !for_4m) ? ctx->scan : NULL;
    z_scale_checks_t checks = {.check_spread = scan && ozaki_amx_illcond_spread_threshold() > 0};
    const int rows = is_b ? 16 : (scan ? 2 : 8);
    for (;;) {
        size_t item = ozaki_amx_plan_next_item(plan);
        if ((int)item >= (ctx->end - ctx->start) / 32 || ozaki_amx_plan_get_err(plan)) break;
        int panel = ctx->start / 32 + (int)item;
        for (int block = 0; block < 32; block += rows) {
            /* The same worker owns the scales and the packed rows. */
            if (scan) {
                for (int r = 0; r < rows; ++r) {
                    if (z_scale_row(scan, panel * 32 + block + r, false, &checks)) {
                        ozaki_amx_plan_set_err(plan, -1);
                        goto done;
                    }
                }
            }
            for (int kb = 0; kb < ctx->K_tiles; ++kb) {
                int k0 = kb * 64;
                for (int r = 0; r < rows; ++r) {
                    int j = panel * 32 + block + r;
                    z_planes_t dst = z_at(buf, r * 64);
                    if (j >= ctx->n) {
                        z_zero_row(dst, ctx->enc.tbl->s);
                        continue;
                    }
                    const ozaki_complex64_t *row = ctx->mat + (size_t)j * ctx->ld + k0;
                    if (z_pack_row(plan, &ctx->enc, j, for_4m, row, NULL, NULL, ctx->conj, ctx->K - k0, dst)) {
                        ozaki_amx_plan_set_err(plan, -1);
                        goto done;
                    }
                }
                size_t off = z_tile_offset(ctx, kb, panel) + block * 64u;
                z_write_panel(ctx, buf, off, rows, is_b, is_b && !for_4m, nt);
            }
        }
    }
done:
    if (nt) _mm_sfence();
    if (scan) {
        if (checks.gap) atomic_update_max(&scan->max_gap_bits, checks.gap);
        if (checks.spread) atomic_update_max(&scan->max_spread_bits, checks.spread);
    }
}

/* Transposed A gathers one 64 x 32 tile and writes four 8-row strips. */
static inline __attribute__((always_inline)) void z_pack_transposed_a(
    ozaki_amx_plan_t *plan, const z_pack_ctx_t *ctx, bool for_4m) {
    z_pack_ctx_t local = *ctx;
    local.peer_plus = local.peer_minus = NULL;
    ctx = &local;
    const bool nt = z_use_nt(ctx);
    _Alignas(64) double re[32][64], im[32][64];
    _Alignas(64) int8_t plus[Z_SLICES * Z_STRIP], minus[Z_SLICES * Z_STRIP];
    z_planes_t buf = {plus, minus, Z_STRIP};
    for (;;) {
        size_t mp = ozaki_amx_plan_next_item(plan);
        if ((int)mp >= ctx->padded / 32 || ozaki_amx_plan_get_err(plan)) break;
        int i0 = (int)mp * 32;
        int m_lim = ctx->n - i0 < 32 ? ctx->n - i0 : 32;
        for (int kb = 0; kb < ctx->K_tiles; ++kb) {
            int k0 = kb * 64;
            int k_lim = ctx->K - k0 < 64 ? ctx->K - k0 : 64;
            for (int k = 0; k < k_lim; ++k) {
                const ozaki_complex64_t *row = ctx->mat + (size_t)(k0 + k) * ctx->ld + i0;
                for (int r = 0; r < m_lim; ++r) {
                    re[r][k] = row[r].re;
                    im[r][k] = ctx->conj ? -row[r].im : row[r].im;
                }
            }
            if (k_lim < 64) {
                for (int r = 0; r < m_lim; ++r) {
                    memset(re[r] + k_lim, 0, (64 - k_lim) * sizeof(double));
                    memset(im[r] + k_lim, 0, (64 - k_lim) * sizeof(double));
                }
            }
            size_t base = z_tile_offset(ctx, kb, (int)mp);
            for (int block = 0; block < 32; block += 8) {
                for (int i = 0; i < 8; ++i) {
                    int r = block + i;
                    z_planes_t dst = z_at(buf, i * 64);
                    if (r >= m_lim) {
                        z_zero_row(dst, ctx->enc.tbl->s);
                    } else if (z_pack_row(plan, &ctx->enc, i0 + r, for_4m, NULL, re[r], im[r], false, k_lim, dst)) {
                        ozaki_amx_plan_set_err(plan, -1);
                        goto done;
                    }
                }
                z_write_panel(ctx, buf, base + block * 64u, 8, false, false, nt);
            }
        }
    }
done:
    if (nt) _mm_sfence();
}

/* Stage one 32x16 B subpanel for either algorithm. Including the extra
 * cache line per slice, the two inputs and two outputs need 32.25 KiB
 * at 18 moduli. Each VNNI4 output line consumes four input rows. */
enum { Z_B_ROWS = 32, Z_B_COLS = 16, Z_B_PITCH = Z_B_COLS + 8, Z_B_LINES = Z_B_ROWS / 4 };

static inline __attribute__((always_inline)) void z_stage_b(
    const z_pack_ctx_t *ctx, int k0, int j0, double *re, double *im) {
    const int height = Z_B_ROWS, width = Z_B_COLS;
    int n = ctx->n - j0 < width ? ctx->n - j0 : width;
    int len = ctx->K - k0 < height ? ctx->K - k0 : height;
    const int pitch = Z_B_PITCH;
    for (int k = 0; k < len; ++k) {
        const ozaki_complex64_t *row = ctx->mat + (size_t)(k0 + k) * ctx->ld + j0;
        if (k + 4 < len) {
            for (int j = 0; j < n; j += 8) {
                _mm_prefetch((const char *)(row + 4u * (size_t)ctx->ld + j), _MM_HINT_T0);
            }
        }
        if (n == width) {
            for (int j = 0; j < width; j += 8) {
                __m512d r, i;
                load_z8(row + j, 8, &r, &i);
                if (ctx->conj) i = _mm512_xor_pd(i, _mm512_set1_pd(-0.0));
                _mm512_store_pd(re + k * pitch + j, r);
                _mm512_store_pd(im + k * pitch + j, i);
            }
        } else {
            for (int j = 0; j < n; ++j) {
                re[k * pitch + j] = row[j].re;
                im[k * pitch + j] = ctx->conj ? -row[j].im : row[j].im;
            }
            for (int j = n; j < width; ++j) re[k * pitch + j] = im[k * pitch + j] = 0.0;
        }
    }
    for (int k = len; k < height; ++k) {
        memset(re + k * pitch, 0, width * sizeof(double));
        memset(im + k * pitch, 0, width * sizeof(double));
    }
}

static inline __attribute__((always_inline)) int z_pack_vnni4(
    ozaki_amx_plan_t *plan, const z_pack_ctx_t *ctx, bool for_4m, int k0, int j0, const double *re, const double *im,
    bool fast, z_group_t shifts, __m512i perm, z_planes_t dst) {
    (void)k0; (void)j0;
    const int pitch = Z_B_PITCH, lines = Z_B_LINES;
    int s = ctx->enc.tbl->s;
    for (int p = 0; p < lines; ++p) {
        int off = p * 4 * pitch;
        z_planes_t out = z_at(dst, p * 64);
        if (fast) {
            z_encode_64(NULL, re + off, im + off, 0, shifts.r0, shifts.r1, shifts.i0, shifts.i1,
                        s, ctx->enc.tbl, ctx->enc.ztbl, for_4m, pitch, &perm,
                        out.p, out.m, out.stride);
        } else if (for_4m) {
            ozaki_amx_encode_wide64(plan, ctx->enc.tbl, re + off, pitch, shifts.r0, shifts.r1,
                                    &perm, out.p, out.stride);
            ozaki_amx_encode_wide64(plan, ctx->enc.tbl, im + off, pitch, shifts.i0, shifts.i1,
                                    &perm, out.m, out.stride);
        } else {
            z2m_combine_wide64(plan, &ctx->enc, re + off, im + off, pitch,
                               shifts.r0, shifts.r1, &perm, out);
        }
    }
    return 0;
}

static inline __attribute__((always_inline)) void z_pack_strided_b(
    ozaki_amx_plan_t *plan, const z_pack_ctx_t *ctx, bool for_4m) {
    const z_pack_ctx_t local = *ctx;
    ctx = &local;
    const bool nt = z_use_nt(ctx);
    _Alignas(64) double re[Z_B_ROWS * Z_B_PITCH], im[Z_B_ROWS * Z_B_PITCH];
    _Alignas(64) int8_t p[Z_SLICES * Z_STRIP], m[Z_SLICES * Z_STRIP];
    const z_planes_t buf = {p, m, Z_STRIP};
    _Alignas(64) uint8_t lanes[64];
    for (int j = 0; j < 16; ++j) {
        for (int q = 0; q < 4; ++q) lanes[j * 4 + q] = (uint8_t)(q * 16 + j);
    }
    const __m512i perm = _mm512_load_si512(lanes);

    for (;;) {
        size_t item = ozaki_amx_plan_next_item(plan);
        if ((int)item >= (ctx->end - ctx->start) / 32 || ozaki_amx_plan_get_err(plan)) break;
        int np = ctx->start / 32 + (int)item;
        int panel = np * 32;
        bool fast[2] = {true, true};
        _Alignas(64) double sr[32], si[32];
        for (int j = 0; j < 32; ++j) {
            int col = panel + j;
            sr[j] = col < ctx->n ? (double)ctx->enc.scales.re[col] : 0.0;
            if (for_4m) si[j] = col < ctx->n ? (double)ctx->enc.scales.im[col] : 0.0;
            if (col < ctx->n && !z_fast(&ctx->enc, col, for_4m)) fast[j / 16] = false;
        }

        /* Start neighboring B panels in different K slabs to spread
         * concurrent strided reads. The packed layout is unchanged. */
        int slabs = 1 + (ctx->K_tiles - 1) / ctx->kc_tiles;
        int first = (np % slabs) * ctx->kc_tiles;
        for (int it = 0; it < ctx->K_tiles; ++it) {
            int kb = first + it;
            if (kb >= ctx->K_tiles) kb -= ctx->K_tiles;
            size_t base = z_tile_offset(ctx, kb, np);
            for (int kh = 0; kh < 64; kh += Z_B_ROWS) {
                int k0 = kb * 64 + kh;
                for (int sn = 0; sn < 2; ++sn) {
                    int rel = sn * Z_B_COLS, j0 = panel + rel;
                    size_t off = base + sn * 1024u + kh * Z_B_COLS;
                    if (k0 >= ctx->K || j0 >= ctx->n) {
                        z_write_panel(ctx, (z_planes_t){0}, off, Z_B_LINES, false, true, nt);
                        continue;
                    }
                    z_stage_b(ctx, k0, j0, re, im);
                    z_group_t shifts = z_load_split(sr + rel, (for_4m ? si : sr) + rel);
                    if (z_pack_vnni4(plan, ctx, for_4m, k0, j0, re, im,
                                     fast[sn], shifts, perm, buf)) {
                        ozaki_amx_plan_set_err(plan, -1);
                        goto done;
                    }
                    z_write_panel(ctx, buf, off, Z_B_LINES, false, true, nt);
                }
            }
        }
    }
done:
    if (nt) _mm_sfence();
}

/* Specialize layout and arithmetic once per worker, outside the slice loop. */
static void task_z2m_enc_a_notrans(ozaki_amx_plan_t *plan, int tid, void *ctx) {
    (void)tid;
    _Alignas(64) int8_t p[Z_SLICES * Z_STRIP], m[Z_SLICES * Z_STRIP];
    z_pack_contiguous(plan, ctx, false, false, (z_planes_t){p, m, Z_STRIP});
}

static void task_z2m_enc_a_trans(ozaki_amx_plan_t *plan, int tid, void *ctx) {
    (void)tid;
    z_pack_transposed_a(plan, ctx, false);
}

static void task_z2m_enc_b_notrans(ozaki_amx_plan_t *plan, int tid, void *ctx) {
    (void)tid;
    z_pack_strided_b(plan, ctx, false);
}

static void task_z2m_enc_b_trans(ozaki_amx_plan_t *plan, int tid, void *ctx) {
    (void)tid;
    _Alignas(64) int8_t p[Z_SLICES * Z_PANEL], m[Z_SLICES * Z_PANEL];
    z_pack_contiguous(plan, ctx, false, true, (z_planes_t){p, m, Z_PANEL});
}

static void task_z4m_enc_a_notrans(ozaki_amx_plan_t *plan, int tid, void *ctx) {
    (void)tid;
    _Alignas(64) int8_t p[Z_SLICES * Z_STRIP], m[Z_SLICES * Z_STRIP];
    z_pack_contiguous(plan, ctx, true, false, (z_planes_t){p, m, Z_STRIP});
}

static void task_z4m_enc_a_trans(ozaki_amx_plan_t *plan, int tid, void *ctx) {
    (void)tid;
    z_pack_transposed_a(plan, ctx, true);
}

static void task_z4m_enc_b_notrans(ozaki_amx_plan_t *plan, int tid, void *ctx) {
    (void)tid;
    z_pack_strided_b(plan, ctx, true);
}

static void task_z4m_enc_b_trans(ozaki_amx_plan_t *plan, int tid, void *ctx) {
    (void)tid;
    _Alignas(64) int8_t p[Z_SLICES * Z_PANEL], m[Z_SLICES * Z_PANEL];
    z_pack_contiguous(plan, ctx, true, true, (z_planes_t){p, m, Z_PANEL});
}
