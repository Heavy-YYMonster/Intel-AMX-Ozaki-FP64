/* ============================================================================
 * Hand-Tuned 2x2 AMX Microkernel + Fused L1d AVX-512 mod m_t Epilogue
 * ============================================================================ */

static inline void amx_micro_2x2_compute(
    const int8_t *ap, const int8_t *bp,
    int k_tiles, int load_c, int stream_b,
    const int32_t *c_in, int c_in_stride_bytes) {
    if (load_c) {
#if OZAKI_ASM_PROFILE == OZAKI_ASM_A
        const size_t right = 64;
#else
        const size_t right = (c_in_stride_bytes == 64) ? 2048u : 64u;
#endif
        _tile_loadd(0, (const char *)c_in, c_in_stride_bytes);
        _tile_loadd(1, (const char *)c_in + right, c_in_stride_bytes);
        _tile_loadd(2, (const char *)c_in + 16 * (size_t)c_in_stride_bytes, c_in_stride_bytes);
        _tile_loadd(3, (const char *)c_in + 16 * (size_t)c_in_stride_bytes + right, c_in_stride_bytes);
    } else {
        _tile_zero(0);
        _tile_zero(1);
        _tile_zero(2);
        _tile_zero(3);
    }

    if (stream_b & 1) {
        for (int k = 0; k < k_tiles; ++k) {
            const int8_t *ak = ap + (size_t)k * 2048u;
            const int8_t *bk = bp + (size_t)k * 2048u;
            _tile_loadd(4, ak, 64);
            _tile_stream_loadd(6, bk, 64);
            _tile_dpbssd(0, 4, 6);
            _tile_loadd(5, ak + 1024u, 64);
            _tile_dpbssd(2, 5, 6);
            _tile_stream_loadd(7, bk + 1024u, 64);
            _tile_dpbssd(1, 4, 7);
            _tile_dpbssd(3, 5, 7);
        }
    } else {
        for (int k = 0; k < k_tiles; ++k) {
            const int8_t *ak = ap + (size_t)k * 2048u;
            const int8_t *bk = bp + (size_t)k * 2048u;
            _tile_loadd(4, ak, 64);
            _tile_loadd(6, bk, 64);
            _tile_dpbssd(0, 4, 6);
            _tile_loadd(5, ak + 1024u, 64);
            _tile_dpbssd(2, 5, 6);
            _tile_loadd(7, bk + 1024u, 64);
            _tile_dpbssd(1, 4, 7);
            _tile_dpbssd(3, 5, 7);
        }
    }
}

static inline void amx_store_2x2(int32_t *c_out, int c_out_stride_bytes) {
#if OZAKI_ASM_PROFILE == OZAKI_ASM_A
    const size_t right = 64;
#else
    const size_t right = (c_out_stride_bytes == 64) ? 2048u : 64u;
#endif
    _tile_stored(0, (char *)c_out, c_out_stride_bytes);
    _tile_stored(1, (char *)c_out + right, c_out_stride_bytes);
    _tile_stored(2, (char *)c_out + 16 * (size_t)c_out_stride_bytes, c_out_stride_bytes);
    _tile_stored(3, (char *)c_out + 16 * (size_t)c_out_stride_bytes + right, c_out_stride_bytes);
}

static inline __m512i reduce_16_i32_mod_m(__m512i v, int slice_idx, __m512i v_m, __m512i v_magic) {
    if (slice_idx == 0) {
        return _mm512_and_si512(v, _mm512_set1_epi32(255));
    }
    const __m512i v_zero = _mm512_setzero_si512();
    __m512i v_odd = _mm512_srli_epi64(v, 32);
    __m512i pe = _mm512_mul_epi32(v, v_magic);
    __m512i po = _mm512_mul_epi32(v_odd, v_magic);
    __m512i qe = _mm512_srli_epi64(pe, 32);
    __m512i q = _mm512_mask_blend_epi32(0xAAAAu, qe, po);
    __m512i r = _mm512_sub_epi32(v, _mm512_mullo_epi32(q, v_m));
    __mmask16 km_lt = _mm512_cmp_epi32_mask(r, v_zero, _MM_CMPINT_LT);
    r = _mm512_mask_add_epi32(r, km_lt, r, v_m);
    __mmask16 km_ge = _mm512_cmp_epi32_mask(r, v_m, _MM_CMPINT_NLT);
    r = _mm512_mask_sub_epi32(r, km_ge, r, v_m);
    return r;
}

static inline __m128i reduce_16_i32_to_u8(__m512i v, int slice_idx, __m512i v_m, __m512i v_magic) {
    if (slice_idx == 0) {
        return _mm512_cvtepi32_epi8(v);
    }
    return _mm512_cvtepi32_epi8(reduce_16_i32_mod_m(v, slice_idx, v_m, v_magic));
}

/* In-place mod m_t reduction of c_i32_local (for K > 65536 int32 overflow guard) */
static inline void reduce_local_i32_inplace_mod(
    const ozaki_amx_moduli_t *tbl, int slice_idx, int mod_slice_arg,
    int32_t *c_i32_local, int total_tiles) {
    const __m512i v_m = _mm512_set1_epi32((int32_t)tbl->m[slice_idx]);
    const __m512i v_magic = _mm512_set1_epi32(tbl->magic_i32[slice_idx]);
    const size_t n_vecs = (size_t)total_tiles * 64u;
    __m512i *p = (__m512i *)c_i32_local;
    for (size_t i = 0; i < n_vecs; ++i) {
        __m512i v = _mm512_load_si512(p + i);
        _mm512_store_si512(p + i, reduce_16_i32_mod_m(v, mod_slice_arg, v_m, v_magic));
    }
}

static inline void reduce_local_i32_inplace(
    const ozaki_amx_moduli_t *tbl, int slice_idx,
    int32_t *c_i32_local, int total_tiles) {
    reduce_local_i32_inplace_mod(tbl, slice_idx, slice_idx, c_i32_local, total_tiles);
}

static inline int compute_kc_eff(int cfg_kc, int Kp) {
    int kc_eff = (cfg_kc <= 0 || cfg_kc >= Kp) ? Kp : cfg_kc;
    if (kc_eff > 65536) kc_eff = 65536;
    return kc_eff;
}

static inline void reduce_tile_32x32_i32_to_u8_slice(
    const ozaki_amx_moduli_t *tbl, int slice_idx, int mod_slice_arg,
    const int32_t tile32[32][32], uint8_t *dst_u8, int dst_stride) {
    const __m512i v_m = _mm512_set1_epi32((int32_t)tbl->m[slice_idx]);
    const __m512i v_magic = _mm512_set1_epi32(tbl->magic_i32[slice_idx]);

    for (int r = 0; r < 32; ++r) {
        __m512i v0 = _mm512_load_si512((const __m512i *)&tile32[r][0]);
        __m512i v1 = _mm512_load_si512((const __m512i *)&tile32[r][16]);
        __m128i b0 = reduce_16_i32_to_u8(v0, mod_slice_arg, v_m, v_magic);
        __m128i b1 = reduce_16_i32_to_u8(v1, mod_slice_arg, v_m, v_magic);
        _mm_storeu_si128((__m128i *)(dst_u8 + (size_t)r * (size_t)dst_stride), b0);
        _mm_storeu_si128((__m128i *)(dst_u8 + (size_t)r * (size_t)dst_stride + 16), b1);
    }
}

static inline void reduce_tile_32x32_i32_to_u8(
    const ozaki_amx_moduli_t *tbl, int slice_idx,
    const int32_t tile32[32][32], uint8_t *dst_u8, int dst_stride) {
    reduce_tile_32x32_i32_to_u8_slice(tbl, slice_idx, slice_idx, tile32, dst_u8, dst_stride);
}

static inline void reduce_tile_32x32_i32_to_u8_nt_mod(
    const ozaki_amx_moduli_t *tbl, int slice_idx, int mod_slice_arg,
    const int32_t tile32[32][32], uint8_t *dst_u8, int dst_stride, int use_nt) {
    if (!use_nt || dst_stride != 32 || (((uintptr_t)dst_u8) & 63u) != 0u) {
        reduce_tile_32x32_i32_to_u8_slice(tbl, slice_idx, mod_slice_arg, tile32, dst_u8, dst_stride);
        return;
    }
    const __m512i v_m = _mm512_set1_epi32((int32_t)tbl->m[slice_idx]);
    const __m512i v_magic = _mm512_set1_epi32(tbl->magic_i32[slice_idx]);
    for (int r = 0; r < 32; r += 2) {
        __m128i b0 = reduce_16_i32_to_u8(_mm512_load_si512((const __m512i *)&tile32[r][0]), mod_slice_arg, v_m, v_magic);
        __m128i b1 = reduce_16_i32_to_u8(_mm512_load_si512((const __m512i *)&tile32[r][16]), mod_slice_arg, v_m, v_magic);
        __m128i b2 = reduce_16_i32_to_u8(_mm512_load_si512((const __m512i *)&tile32[r + 1][0]), mod_slice_arg, v_m, v_magic);
        __m128i b3 = reduce_16_i32_to_u8(_mm512_load_si512((const __m512i *)&tile32[r + 1][16]), mod_slice_arg, v_m, v_magic);
        __m512i packed = _mm512_castsi128_si512(b0);
        packed = _mm512_inserti32x4(packed, b1, 1);
        packed = _mm512_inserti32x4(packed, b2, 2);
        packed = _mm512_inserti32x4(packed, b3, 3);
        _mm512_stream_si512((__m512i *)(dst_u8 + (size_t)r * 32u), packed);
    }
}

void ozaki_amx_reduce_mod_tile_test(const ozaki_amx_moduli_t *tbl, int slice_idx,
                                    const int32_t *tile32x32, uint8_t *out32x32) {
    reduce_tile_32x32_i32_to_u8(tbl, slice_idx, (const int32_t (*)[32])tile32x32, out32x32, 32);
}
