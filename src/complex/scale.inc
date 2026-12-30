/* ============================================================================
 * 3. AVX-512 Complex Scaling, Imbalance Detection & Finite Check
 * ============================================================================ */

/* A partial complex vector can end in the first of the two FP64 registers.
 * Avoid forming a pointer into the second register if it has no valid lanes. */
static inline __mmask8 z_pair_mask(int count) {
    return (__mmask8)((1u << (2 * count)) - 1u);
}

static inline __attribute__((always_inline)) void load_z8(const ozaki_complex64_t *p, int count, __m512d *re, __m512d *im) {
    const double *dp = (const double *)p;
    __m512d a, b;
    if (count >= 8) {
        a = _mm512_loadu_pd(dp);
        b = _mm512_loadu_pd(dp + 8);
    } else {
        a = _mm512_maskz_loadu_pd(z_pair_mask(count < 4 ? count : 4), dp);
        b = count > 4 ? _mm512_maskz_loadu_pd(z_pair_mask(count - 4), dp + 8) : _mm512_setzero_pd();
    }
    *re = _mm512_permutex2var_pd(a, _mm512_setr_epi64(0, 2, 4, 6, 8, 10, 12, 14), b);
    *im = _mm512_permutex2var_pd(a, _mm512_setr_epi64(1, 3, 5, 7, 9, 11, 13, 15), b);
}

static inline int compute_gap_bits(double amax_re, double amax_im) {
    if (amax_re <= 0.0 || amax_im <= 0.0) return 0;
    int er = 0, ei = 0;
    (void)frexp(amax_re, &er);
    (void)frexp(amax_im, &ei);
    int d = er - ei;
    return (d < 0) ? -d : d;
}

typedef struct {
    int32_t *re, *im;
    uint8_t *fast_re, *fast_im;
} z_scale_set_t;

typedef struct {
    int n_vecs, len, ld;
    int j_start, j_end;
    double log2_budget;
    const ozaki_complex64_t *mat;
    int pad_end;
    z_scale_set_t scales;
    _Atomic int max_gap_bits, max_spread_bits;
} z_scale_ctx_t;

static inline void atomic_update_max(_Atomic int *dst, int val) {
    int cur = atomic_load_explicit(dst, memory_order_relaxed);
    while (val > cur &&
           !atomic_compare_exchange_weak_explicit(dst, &cur, val,
                                                  memory_order_relaxed, memory_order_relaxed)) {
    }
}

typedef struct {
    double max_re, max_im, ss_re, ss_im;
    uint64_t min_re, min_im;
} z_stats_t;

typedef struct {
    __m512d max_re, max_im, ss_re, ss_im;
    __m512i min_re, min_im;
} z_stats8_t;

enum { Z_COL_CHUNK = 32 };
static const uint64_t z_inf_bits = UINT64_C(0x7FF0000000000000);

static inline z_stats8_t z_empty_stats8(void) {
    const __m512i inf = _mm512_set1_epi64(z_inf_bits);
    return (z_stats8_t){.min_re = inf, .min_im = inf};
}

/* 2M uses ss_re for the joint norm. Preserve its original FMA order:
 * Im then Re for full column blocks, Re then Im for rows and scalar tails.
 * 4M always uses two independent sums. */
static inline __attribute__((always_inline)) __mmask8 z_scan8(
    z_stats8_t *v, const ozaki_complex64_t *p, bool for_4m, bool columns, bool spread) {
    __m512d re, im;
    load_z8(p, 8, &re, &im);
    const __m512i mask = _mm512_set1_epi64(INT64_MAX);
    __m512i ar = _mm512_and_epi64(_mm512_castpd_si512(re), mask);
    __m512i ai = _mm512_and_epi64(_mm512_castpd_si512(im), mask);
    v->max_re = _mm512_max_pd(v->max_re, _mm512_castsi512_pd(ar));
    v->max_im = _mm512_max_pd(v->max_im, _mm512_castsi512_pd(ai));
    if (spread) {
        v->min_re = _mm512_mask_min_epu64(v->min_re, _mm512_test_epi64_mask(ar, ar), v->min_re, ar);
        v->min_im = _mm512_mask_min_epu64(v->min_im, _mm512_test_epi64_mask(ai, ai), v->min_im, ai);
    }
    if (for_4m) {
        v->ss_re = _mm512_fmadd_pd(re, re, v->ss_re);
        v->ss_im = _mm512_fmadd_pd(im, im, v->ss_im);
    } else if (columns) {
        v->ss_re = _mm512_fmadd_pd(re, re, _mm512_fmadd_pd(im, im, v->ss_re));
    } else {
        v->ss_re = _mm512_fmadd_pd(im, im, _mm512_fmadd_pd(re, re, v->ss_re));
    }
    return _mm512_fpclass_pd_mask(re, 0x99) | _mm512_fpclass_pd_mask(im, 0x99);
}

static inline void z_min_nonzero(uint64_t *min_bits, double x) {
    uint64_t bits;
    memcpy(&bits, &x, sizeof(bits));
    if (x > 0.0 && bits < *min_bits) *min_bits = bits;
}

static inline int z_scan_scalar(z_stats_t *v, ozaki_complex64_t z, bool for_4m, bool spread) {
    if (!isfinite(z.re) || !isfinite(z.im)) return -1;
    double ar = fabs(z.re), ai = fabs(z.im);
    if (ar > v->max_re) v->max_re = ar;
    if (ai > v->max_im) v->max_im = ai;
    if (spread) {
        z_min_nonzero(&v->min_re, ar);
        z_min_nonzero(&v->min_im, ai);
    }
    v->ss_re = fma(z.re, z.re, v->ss_re);
    if (for_4m) v->ss_im = fma(z.im, z.im, v->ss_im);
    else v->ss_re = fma(z.im, z.im, v->ss_re);
    return 0;
}

static inline int z_spread(double amax, uint64_t min_bits) {
    if (amax <= 0.0 || min_bits >= z_inf_bits) return 0;
    double amin;
    memcpy(&amin, &min_bits, sizeof(amin));
    int emax, emin;
    (void)frexp(amax, &emax);
    (void)frexp(amin, &emin);
    return emax - emin;
}

typedef struct {
    bool check_spread;
    int gap, spread;
} z_scale_checks_t;

static inline __attribute__((always_inline)) void z_check_stats(z_stats_t *v, bool for_4m, z_scale_checks_t *checks) {
    if (checks->check_spread) {
        int sr = z_spread(v->max_re, v->min_re);
        int si = z_spread(v->max_im, v->min_im);
        if (sr > checks->spread) checks->spread = sr;
        if (si > checks->spread) checks->spread = si;
    }
    if (!for_4m) {
        int gap = compute_gap_bits(v->max_re, v->max_im);
        if (gap > checks->gap) checks->gap = gap;
        if (v->max_im > v->max_re) v->max_re = v->max_im;
    }
}

static inline bool z_needs_rescale(double amax, double ss) {
    return amax > 0.0 && (amax <= 1e-140 || amax >= 1e140 || !isfinite(ss) || ss == 0.0);
}

static inline void z_save_scale(int32_t *shift, uint8_t *fast, int j, double budget,
                                double amax, double ss, bool rescaled) {
    if (amax == 0.0) {
        shift[j] = 0;
        fast[j] = 1;
        return;
    }
    double log_norm = rescaled ? log2(amax) + 0.5 * log2(ss) : 0.5 * log2(ss);
    int32_t sh = (int32_t)floor(0.5 * budget - log_norm);
    int e;
    (void)frexp(amax, &e);
    shift[j] = sh;
    fast[j] = (int64_t)e + sh <= 63;
}

typedef enum { Z_JOINT, Z_REAL, Z_IMAG } z_norm_t;

/* The exceptional joint row path uses separate vector accumulators,
 * combines them before the horizontal reduction and then adds scalar tails. */
static inline double z_rescaled_row(const ozaki_complex64_t *row, int K, double amax, z_norm_t norm) {
    __m512d scale = _mm512_set1_pd(amax);
    __m512d sr = _mm512_setzero_pd(), si = _mm512_setzero_pd();
    int k = 0;
    for (; k + 8 <= K; k += 8) {
        __m512d re, im;
        load_z8(row + k, 8, &re, &im);
        if (norm != Z_IMAG) {
            __m512d q = _mm512_div_pd(re, scale);
            sr = _mm512_fmadd_pd(q, q, sr);
        }
        if (norm != Z_REAL) {
            __m512d q = _mm512_div_pd(im, scale);
            si = _mm512_fmadd_pd(q, q, si);
        }
    }
    __m512d sum = norm == Z_JOINT ? _mm512_add_pd(sr, si) : (norm == Z_REAL ? sr : si);
    double ss = _mm512_reduce_add_pd(sum);
    for (; k < K; ++k) {
        if (norm != Z_IMAG) {
            double q = row[k].re / amax;
            ss = fma(q, q, ss);
        }
        if (norm != Z_REAL) {
            double q = row[k].im / amax;
            ss = fma(q, q, ss);
        }
    }
    return ss;
}

static inline int z_scale_row(
    const z_scale_ctx_t *ctx, int r, bool for_4m, z_scale_checks_t *checks) {
    const ozaki_complex64_t *row = ctx->mat + (size_t)r * ctx->ld;
    const int K = ctx->len;
    z_stats8_t a = z_empty_stats8(), b = z_empty_stats8();
    bool spread = checks->check_spread;
    __mmask8 nf = 0;
    int k = 0;
    for (; k + 16 <= K; k += 16) {
        nf |= z_scan8(&a, row + k, for_4m, false, spread);
        nf |= z_scan8(&b, row + k + 8, for_4m, false, spread);
    }
    if (k + 8 <= K) {
        nf |= z_scan8(&a, row + k, for_4m, false, spread);
        k += 8;
    }
    if (nf) return -1;

    z_stats_t v = {
        .max_re = _mm512_reduce_max_pd(_mm512_max_pd(a.max_re, b.max_re)),
        .max_im = _mm512_reduce_max_pd(_mm512_max_pd(a.max_im, b.max_im)),
        .ss_re = _mm512_reduce_add_pd(_mm512_add_pd(a.ss_re, b.ss_re))
    };
    if (for_4m) v.ss_im = _mm512_reduce_add_pd(_mm512_add_pd(a.ss_im, b.ss_im));
    if (spread) {
        v.min_re = _mm512_reduce_min_epu64(_mm512_min_epu64(a.min_re, b.min_re));
        v.min_im = _mm512_reduce_min_epu64(_mm512_min_epu64(a.min_im, b.min_im));
    }
    for (; k < K; ++k) {
        if (z_scan_scalar(&v, row[k], for_4m, spread)) return -1;
    }
    z_check_stats(&v, for_4m, checks);
    bool scaled = z_needs_rescale(v.max_re, v.ss_re);
    if (scaled) v.ss_re = z_rescaled_row(row, K, v.max_re, for_4m ? Z_REAL : Z_JOINT);
    z_save_scale(ctx->scales.re, ctx->scales.fast_re, r, ctx->log2_budget, v.max_re, v.ss_re, scaled);
    if (for_4m) {
        scaled = z_needs_rescale(v.max_im, v.ss_im);
        if (scaled) v.ss_im = z_rescaled_row(row, K, v.max_im, Z_IMAG);
        z_save_scale(ctx->scales.im, ctx->scales.fast_im, r, ctx->log2_budget, v.max_im, v.ss_im, scaled);
    }
    return 0;
}

static inline __attribute__((always_inline)) int z_scan_columns(
    const z_scale_ctx_t *ctx, int j0, int len, bool for_4m, bool spread, z_stats_t *v) {
    const ozaki_complex64_t *base = ctx->mat + j0;
    const size_t ld = ctx->ld;
    if (len < Z_COL_CHUNK) {
        for (int j = 0; j < len; ++j) v[j] = (z_stats_t){.min_re = z_inf_bits, .min_im = z_inf_bits};
        for (int k = 0; k < ctx->len; ++k) {
            for (int j = 0; j < len; ++j) {
                if (z_scan_scalar(v + j, base[k * ld + j], for_4m, spread)) return -1;
            }
        }
        return 0;
    }

    z_stats8_t groups[4];
    for (int g = 0; g < 4; ++g) groups[g] = z_empty_stats8();
    __mmask8 nf = 0;
    for (int k = 0; k < ctx->len; ++k) {
        const ozaki_complex64_t *row = base + k * ld;
        if (k + 4 < ctx->len) {
            for (int g = 0; g < 4; ++g) _mm_prefetch((const char *)(row + 4 * ld + g * 8), _MM_HINT_T0);
        }
        #pragma GCC unroll 4
        for (int g = 0; g < 4; ++g) nf |= z_scan8(&groups[g], row + g * 8, for_4m, true, spread);
    }
    if (nf) return -1;
    for (int g = 0; g < 4; ++g) {
        for (int i = 0; i < 8; ++i) {
            z_stats8_t *a = &groups[g];
            v[g * 8 + i] = (z_stats_t){a->max_re[i], a->max_im[i], a->ss_re[i], a->ss_im[i],
                                       (uint64_t)a->min_re[i], (uint64_t)a->min_im[i]};
        }
    }
    return 0;
}

/* In 2M one exceptional column forces a second pass over the whole block.
 * In 4M rescale only exceptional columns in each component independently. */
static inline __attribute__((always_inline)) void z_scale_columns(const z_scale_ctx_t *ctx, int j0, int len, z_stats_t *v, z_norm_t norm) {
    bool imag = norm == Z_IMAG;
    bool scaled[Z_COL_CHUNK], any = false;
    for (int j = 0; j < len; ++j) {
        scaled[j] = imag ? z_needs_rescale(v[j].max_im, v[j].ss_im)
                         : z_needs_rescale(v[j].max_re, v[j].ss_re);
        any |= scaled[j];
    }
    if (any) {
        for (int j = 0; j < len; ++j) {
            if (norm == Z_JOINT) scaled[j] = v[j].max_re > 0.0;
            if (scaled[j]) {
                if (imag) v[j].ss_im = 0.0;
                else v[j].ss_re = 0.0;
            }
        }
        for (int k = 0; k < ctx->len; ++k) {
            const ozaki_complex64_t *row = ctx->mat + (size_t)k * ctx->ld + j0;
            for (int j = 0; j < len; ++j) {
                if (!scaled[j]) continue;
                double am = imag ? v[j].max_im : v[j].max_re;
                double q = (imag ? row[j].im : row[j].re) / am;
                double ss = fma(q, q, imag ? v[j].ss_im : v[j].ss_re);
                if (norm == Z_JOINT) {
                    q = row[j].im / am;
                    ss = fma(q, q, ss);
                }
                if (imag) v[j].ss_im = ss;
                else v[j].ss_re = ss;
            }
        }
    }
    for (int j = 0; j < len; ++j) {
        z_save_scale(imag ? ctx->scales.im : ctx->scales.re,
                     imag ? ctx->scales.fast_im : ctx->scales.fast_re, j0 + j, ctx->log2_budget,
                     imag ? v[j].max_im : v[j].max_re, imag ? v[j].ss_im : v[j].ss_re, scaled[j]);
    }
}

/* Match the two encB owners even on a short final strip. A single
 * 32-column panel belongs to socket 0. */
static inline int z_panel_cut(int n) {
    return n <= 32 ? n : ((n - 1) / 32 + 1) / 2 * 32;
}

static inline __attribute__((always_inline)) void z_scale_vectors(
    ozaki_amx_plan_t *plan, int tid, z_scale_ctx_t *ctx, bool columns, bool for_4m,
    int strip, int side) {
    const int chunk = columns ? Z_COL_CHUNK : 8;
    int tail = ctx->j_start, end = ctx->j_end;
    int base = 0, per_strip = 0, full = 0;
    /* strip == 0 folds to a contiguous scan in the non-striped workers.
     * Otherwise each complete strip has at least two 32-column panels. */
    if (strip) {
        int cut = z_panel_cut(strip);
        int n_full = end / strip;
        base = side ? cut : 0;
        per_strip = (side ? strip - cut : cut) / chunk;
        full = n_full * per_strip;
        tail = n_full * strip;
        cut = z_panel_cut(end - tail);
        if (side) tail += cut;
        else end = tail + cut;
    }
    const int count = full + (end - tail + chunk - 1) / chunk;
    z_scale_checks_t checks = {.check_spread = ozaki_amx_illcond_spread_threshold() > 0};
    for (;;) {
        size_t item = ozaki_amx_plan_next_item(plan);
        if (item >= (size_t)count || ozaki_amx_plan_get_err(plan)) break;
        int idx = (int)item;
        int j0 = idx < full ? (idx / per_strip) * strip + base + (idx % per_strip) * chunk
                            : tail + (idx - full) * chunk;
        int len = end - j0 < chunk ? end - j0 : chunk;
        if (columns) {
            z_stats_t stats[Z_COL_CHUNK];
            if (z_scan_columns(ctx, j0, len, for_4m, checks.check_spread, stats)) goto nonfinite;
            for (int j = 0; j < len; ++j) z_check_stats(&stats[j], for_4m, &checks);
            z_scale_columns(ctx, j0, len, stats, for_4m ? Z_REAL : Z_JOINT);
            if (for_4m) z_scale_columns(ctx, j0, len, stats, Z_IMAG);
        } else {
            for (int r = j0; r < j0 + len; ++r) {
                if (z_scale_row(ctx, r, for_4m, &checks)) goto nonfinite;
            }
        }
    }
    if (checks.gap) atomic_update_max(&ctx->max_gap_bits, checks.gap);
    if (checks.spread) atomic_update_max(&ctx->max_spread_bits, checks.spread);
    if (!side && tid == 0 && ctx->j_end == ctx->n_vecs) {
        for (int j = ctx->n_vecs; j < ctx->pad_end; ++j) {
            ctx->scales.re[j] = 0;
            ctx->scales.fast_re[j] = 1;
            if (for_4m) {
                ctx->scales.im[j] = 0;
                ctx->scales.fast_im[j] = 1;
            }
        }
    }
    return;
nonfinite:
    ozaki_amx_plan_set_err(plan, -1);
}

static void task_z2m_scale_rows(ozaki_amx_plan_t *plan, int tid, void *ctx) {
    z_scale_vectors(plan, tid, ctx, false, false, 0, 0);
}

static void task_z2m_scale_cols(ozaki_amx_plan_t *plan, int tid, void *ctx) {
    z_scale_vectors(plan, tid, ctx, true, false, 0, 0);
}

static void task_z4m_scale_rows(ozaki_amx_plan_t *plan, int tid, void *ctx) {
    z_scale_vectors(plan, tid, ctx, false, true, 0, 0);
}

static void task_z4m_scale_cols(ozaki_amx_plan_t *plan, int tid, void *ctx) {
    z_scale_vectors(plan, tid, ctx, true, true, 0, 0);
}
