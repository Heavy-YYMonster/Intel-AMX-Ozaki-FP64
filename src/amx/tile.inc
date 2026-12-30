/* ============================================================================
 * Macro-Tiled Ozaki-II Execution (AMX + Mod Epilogue + L2-Resident IFMA CRT)
 * ============================================================================ */

typedef struct {
    int M, N, K, Mp, Np, Kp, K_tiles, s, ldc;
    int mc, nc, kc, stream_b, crt_pipe_mode, m_l3_rows, use_nt_u8;
    int m_macros, n_macros;
    size_t total_macros;
    double alpha;
    double beta;
    const ozaki_amx_moduli_t *tbl;
    const int8_t *a_pack;
    const int8_t *b_pack;
    uint8_t *c_rem_global;
    const int32_t *mu;
    const int32_t *nu;
    double *C;
    double amx_ms_t0;
    double crt_ms_t0;
    bool accum_rem;
} ozaki_gemm_ctx_t;

/* Halve the longer edge in whole 32-wide tiles. */
static void split_macro(ozaki_amx_config_t *cfg) {
    int *edge = cfg->mc >= cfg->nc ? &cfg->mc : &cfg->nc;
    *edge = (*edge / 64) * 32;
}

static ozaki_amx_config_t clamp_cfg_for_tiles(ozaki_amx_config_t cfg, size_t max_tiles) {
    size_t max_cells = max_tiles * 1024u;
    while ((size_t)cfg.mc * (size_t)cfg.nc > max_cells && (cfg.mc > 32 || cfg.nc > 32))
        split_macro(&cfg);
    return cfg;
}

static ozaki_amx_config_t clamp_cfg_for_plan(const ozaki_amx_plan_t *plan, ozaki_amx_config_t cfg) {
    return clamp_cfg_for_tiles(cfg, (size_t)plan->i32_local_max_tiles);
}

/* Immediate CRT consumes one private macro per worker. The plan
 * guarantees at least one 32x32 tile even when a batch uses s > max_s. */
static ozaki_amx_config_t private_macro(const ozaki_amx_plan_t *plan, ozaki_amx_config_t cfg, int s) {
    int nt = plan_active_nthreads(plan);
    size_t cells = plan->c_rem_global_bytes / (size_t)(nt > 0 ? nt : 1) / (size_t)s;
    size_t cap = (size_t)plan->i32_local_max_tiles * 1024u;
    if (cap > 512u * 512u) cap = 512u * 512u;
    if (cells > cap) cells = cap;
    while ((size_t)cfg.mc * cfg.nc > cells && (cfg.mc > 32 || cfg.nc > 32)) split_macro(&cfg);
    return cfg;
}

static ozaki_amx_config_t adapt_cfg_for_shape(ozaki_amx_config_t cfg, int Mp, int Np, int nthreads) {
    while (nthreads > 1 && (cfg.mc > 32 || cfg.nc > 32)) {
        int mm = 1 + (Mp - 1) / cfg.mc;
        int nn = 1 + (Np - 1) / cfg.nc;
        if ((int64_t)mm * nn >= nthreads) break;
        split_macro(&cfg);
    }
    return cfg;
}

static inline void run_pure_amx_2x2(const int8_t *ap, const int8_t *bp, int32_t *c_inout,
                                    int64_t k_tiles, int64_t c_stride_bytes,
                                    int64_t load_c, int stream_b) {
#if OZAKI_ASM_PROFILE == OZAKI_ASM_A
    if (stream_b & 1) {
        amx_2x2_swpipe3_sb1_asm(ap, bp, c_inout, k_tiles, c_stride_bytes, load_c);
    } else {
        amx_2x2_swpipe3_sb0_asm(ap, bp, c_inout, k_tiles, c_stride_bytes, load_c);
    }
#else
    if (k_tiles <= 0) return;
    amx_micro_2x2_compute(ap, bp, (int)k_tiles, (int)load_c, stream_b, c_inout,
                          (int)c_stride_bytes);
    amx_store_2x2(c_inout, (int)c_stride_bytes);
#endif
}

#if OZAKI_ASM_PROFILE == OZAKI_ASM_A
#define run_amx_pf amx_2x2_swpipe3_pf_asm
#define run_amx_mod amx_2x2_plus_mod_asm
#else
/* For the 64-byte stride, the right 16 columns follow the full left half.
 * The 128-byte stride denotes interleaved halves within each row. */
static void reduce_shadow_tile(const int32_t *src, int stride, uint8_t *dst, int dst_stride,
                               int slice, int m, int magic, int use_nt) {
    const ptrdiff_t right = (stride == 64) ? 512 : 16;
    const __m512i v_m = _mm512_set1_epi32(m);
    const __m512i v_magic = _mm512_set1_epi32(magic);
    const bool stream = use_nt && dst_stride == 32 && ((uintptr_t)dst & 63u) == 0;
    for (int r = 0; r < 32; r += 2) {
        const int32_t *lo0 = src + r * (stride / (int)sizeof(*src));
        const int32_t *lo1 = lo0 + stride / (int)sizeof(*src);
        const __m128i b0 = reduce_16_i32_to_u8(_mm512_load_si512(lo0), slice, v_m, v_magic);
        const __m128i b1 = reduce_16_i32_to_u8(_mm512_load_si512(lo0 + right), slice, v_m, v_magic);
        const __m128i b2 = reduce_16_i32_to_u8(_mm512_load_si512(lo1), slice, v_m, v_magic);
        const __m128i b3 = reduce_16_i32_to_u8(_mm512_load_si512(lo1 + right), slice, v_m, v_magic);
        uint8_t *out = dst + r * dst_stride;
        if (stream) {
            __m512i packed = _mm512_castsi128_si512(b0);
            packed = _mm512_inserti32x4(packed, b1, 1);
            packed = _mm512_inserti32x4(packed, b2, 2);
            packed = _mm512_inserti32x4(packed, b3, 3);
            _mm512_stream_si512((__m512i *)out, packed);
        } else {
            _mm_storeu_si128((__m128i *)out, b0);
            _mm_storeu_si128((__m128i *)(out + 16), b1);
            _mm_storeu_si128((__m128i *)(out + dst_stride), b2);
            _mm_storeu_si128((__m128i *)(out + dst_stride + 16), b3);
        }
    }
    /* The caller fences after a batch of streaming stores. */
}

static inline void run_amx_pf(const amx_pf_args_t *args) {
    if (args->c_next) _mm_prefetch((const char *)args->c_next, _MM_HINT_T0);
    if (args->pf_l2) _mm_prefetch((const char *)args->pf_l2, _MM_HINT_T1);
    run_pure_amx_2x2(args->ap, args->bp, args->c_inout, args->k_tiles,
                     args->c_stride_bytes, args->load_c, (int)args->stream_b);
}

static inline void run_amx_mod(const amx_mod_pipe_args_t *args) {
    if (args->k_tiles <= 0) return;
    if (args->prev_c) {
        reduce_shadow_tile(args->prev_c, 128, args->prev_u8, (int)args->prev_u8_stride,
                           (int)args->slice_idx, args->mod_m, args->mod_magic, (int)args->use_nt_u8);
    }
    if (args->c_next) _mm_prefetch((const char *)args->c_next, _MM_HINT_T0);
    if (args->pf_l2) _mm_prefetch((const char *)args->pf_l2, _MM_HINT_T1);
    run_pure_amx_2x2(args->ap, args->bp, args->c_inout, args->k_tiles,
                     args->c_stride_bytes, args->load_c, (int)args->stream_b);
}
#endif

#if OZAKI_ASM_PROFILE != OZAKI_ASM_C
#define run_amx_row_pf amx_2x2_row_swpipe3_pf_asm
#define run_amx_row_mod amx_2x2_row_mod_asm
#else
static void run_amx_row_pf(const amx_row_pf_args_t *args) {
    if (args->k_tiles <= 0) return;
    for (int64_t j = 0; j < args->n_sub; ++j) {
        run_pure_amx_2x2(args->ap, args->bp + j * args->bp_step,
                         (int32_t *)((char *)args->c_inout + j * args->c_step),
                         args->k_tiles, args->c_stride_bytes, args->load_c, (int)args->stream_b);
    }
}

static void run_amx_row_mod(const amx_row_mod_args_t *args) {
    if (args->k_tiles <= 0 || args->n_sub <= 0) return;
    const int stride = (int)args->c_stride_bytes;
    const int u8_stride = (int)args->u8_row_stride;
    const int slice = (int)args->slice_idx;
    const bool stream = args->use_nt_u8 && u8_stride == 32 &&
                        (!args->prev_c_in || ((uintptr_t)args->prev_u8_in & 63u) == 0) &&
                        (!(args->n_sub > 1 || args->reduce_last) || ((uintptr_t)args->u8_out & 63u) == 0) &&
                        (args->n_sub <= 1 || (args->u8_step & 63) == 0);
    const int32_t *prev_c = args->prev_c_in;
    uint8_t *prev_u8 = args->prev_u8_in;
    for (int64_t j = 0; j < args->n_sub; ++j) {
        /* Drain the carried tile before writing the next tile, including c_step = 0. */
        if (prev_c) {
            reduce_shadow_tile(prev_c, stride, prev_u8, u8_stride, slice,
                               args->mod_m, args->mod_magic, stream);
        }
        int32_t *c = (int32_t *)((char *)args->c_inout + j * args->c_step);
        run_pure_amx_2x2(args->ap, args->bp + j * args->bp_step, c, args->k_tiles,
                         stride, args->load_c, (int)args->stream_b);
        prev_c = c;
        prev_u8 = args->u8_out + j * args->u8_step;
    }
    if (args->reduce_last) {
        reduce_shadow_tile(prev_c, stride, prev_u8, u8_stride, slice,
                           args->mod_m, args->mod_magic, stream);
    }
}
#endif
