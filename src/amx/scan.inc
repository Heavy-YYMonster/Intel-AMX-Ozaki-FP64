/* ============================================================================
 * Ill-Conditioned Spread Guard, Fallback Counter & Full Matrix Stats Scanner
 * ============================================================================ */

static _Atomic uint64_t g_ozaki_fallback_count = 0;

int ozaki_amx_illcond_spread_threshold(void) {
    const char *fb_env = getenv("OZAKI_ILLCOND_FALLBACK");
    if (fb_env && *fb_env) {
        char *end = NULL;
        long v = strtol(fb_env, &end, 10);
        if (end != fb_env && v == 0) return 0;
    }
    const char *sp_env = getenv("OZAKI_MAX_ROW_SPREAD");
    if (sp_env && *sp_env) {
        char *end = NULL;
        long v = strtol(sp_env, &end, 10);
        if (end != sp_env) {
            return (v <= 0) ? 0 : (int)v;
        }
    }
    return 36;
}

uint64_t ozaki_amx_fallback_count(void) {
    return atomic_load_explicit(&g_ozaki_fallback_count, memory_order_relaxed);
}

void ozaki_amx_reset_fallback_count(void) {
    atomic_store_explicit(&g_ozaki_fallback_count, 0u, memory_order_relaxed);
}

void ozaki_amx_record_fallback_internal(void) {
    atomic_fetch_add_explicit(&g_ozaki_fallback_count, 1u, memory_order_relaxed);
}

static inline void atomic_set_illcond_err(ozaki_amx_plan_t *plan) {
    int expected = 0;
    (void)atomic_compare_exchange_strong_explicit(
        &plan->err_flag, &expected, OZAKI_AMX_ERR_ILLCOND,
        memory_order_relaxed, memory_order_relaxed);
}

typedef struct {
    int n_vecs;
    int vec_start;
    int vec_end;
    int vec_len;
    int ld;
    int is_col_major;
    const double *mat;
    double *out_amax;
    double *out_log2_norm;
    ozaki_amx_mat_stats_t per_worker[OZAKI_MAX_WORKERS];
    long double per_worker_sumsq[OZAKI_MAX_WORKERS];
} scan_mat_stats_ctx_t;

typedef struct {
    int m_rows, n_total, k_len;
    int a_cm, lda, a_chunks;
    int b_cm, ldb, b_start, b_end, b_chunks;
    const double *A;
    const double *B;
    double *out_a_amax;
    double *out_a_log2;
    double *out_b_amax;
    double *out_b_log2;
    ozaki_amx_mat_stats_t per_worker_a[OZAKI_MAX_WORKERS];
    long double per_worker_ssq_a[OZAKI_MAX_WORKERS];
    ozaki_amx_mat_stats_t per_worker_b[OZAKI_MAX_WORKERS];
    long double per_worker_ssq_b[OZAKI_MAX_WORKERS];
} scan_ab_pair_ctx_t;

static void init_worker_scan_stats(ozaki_amx_mat_stats_t *st, long double *ssq) {
    st->max_vec_spread = 0;
    st->min_vec_scale_e = 100000;
    st->max_vec_scale_e = -100000;
    st->min_elem_e = 100000;
    st->max_elem_e = -100000;
    st->amax = 0.0;
    st->max_vec_crest = 0.0;
    st->global_crest = 0.0;
    st->nz_count = 0;
    st->extreme_exp = 0;
    st->nonfinite = 0;
    *ssq = 0.0L;
}

static inline void accum_vec_scan_stats(ozaki_amx_mat_stats_t *st, long double *tot_ssq,
                                        double amax, uint64_t amin_u64,
                                        long double vec_ssq, size_t vec_nz, int K) {
    if (vec_nz == 0 || amax == 0.0) return;
    st->nz_count += vec_nz;
    *tot_ssq += vec_ssq;
    if (amax > st->amax) st->amax = amax;
    if (amax <= 1e-100 || amax >= 1e100) st->extreme_exp = 1;

    int emax = 0, emin = 0;
    (void)frexp(amax, &emax);
    if (emax > st->max_elem_e) st->max_elem_e = emax;

    if (amin_u64 < 0x7FF0000000000000ULL) {
        double amin = 0.0;
        memcpy(&amin, &amin_u64, sizeof(amin));
        if (amin <= 1e-100) st->extreme_exp = 1;
        (void)frexp(amin, &emin);
        if (emin < st->min_elem_e) st->min_elem_e = emin;
        int sp = emax - emin;
        if (sp > st->max_vec_spread) st->max_vec_spread = sp;
    }

    double rms = (double)sqrtl(vec_ssq / (long double)K);
    if (rms > 0.0) {
        int ev = 0;
        (void)frexp(rms, &ev);
        if (ev < st->min_vec_scale_e) st->min_vec_scale_e = ev;
        if (ev > st->max_vec_scale_e) st->max_vec_scale_e = ev;
        double cr = amax / rms;
        if (cr > st->max_vec_crest) st->max_vec_crest = cr;
    }
}

typedef struct {
    double amax, sum_sq;
    uint64_t min_bits;
    size_t nonzero;
} row_stats_t;

/* Both the adaptive scan and the encoder need the same pair of vector accumulators.
 * Only the scan counts nonzeros. Keep the scalar tail after the vector sum. */
static inline __attribute__((always_inline)) int reduce_row(
        const double *row, int K, bool spread, bool count_nonzero, row_stats_t *result) {
    const __m512i abs_mask = _mm512_set1_epi64(0x7FFFFFFFFFFFFFFFULL);
    const __m512i v_pinf_i = _mm512_set1_epi64(0x7FF0000000000000LL);
    __m512d vmax0 = _mm512_setzero_pd(), vmax1 = _mm512_setzero_pd();
    __m512d vsq0 = _mm512_setzero_pd(), vsq1 = _mm512_setzero_pd();
    __m512i vmin0 = v_pinf_i, vmin1 = v_pinf_i;
    __mmask8 nf_mask = 0;

    size_t count = 0;
    int k = 0;
    for (; k + 16 <= K; k += 16) {
        __m512d x0 = _mm512_loadu_pd(row + k);
        __m512d x1 = _mm512_loadu_pd(row + k + 8);
        nf_mask |= _mm512_fpclass_pd_mask(x0, 0x99);
        nf_mask |= _mm512_fpclass_pd_mask(x1, 0x99);
        __m512i i0 = _mm512_and_epi64(_mm512_castpd_si512(x0), abs_mask);
        __m512i i1 = _mm512_and_epi64(_mm512_castpd_si512(x1), abs_mask);
        vmax0 = _mm512_max_pd(vmax0, _mm512_castsi512_pd(i0));
        vmax1 = _mm512_max_pd(vmax1, _mm512_castsi512_pd(i1));
        if (spread) {
            __mmask8 nz0 = _mm512_test_epi64_mask(i0, i0);
            __mmask8 nz1 = _mm512_test_epi64_mask(i1, i1);
            vmin0 = _mm512_mask_min_epu64(vmin0, nz0, vmin0, i0);
            vmin1 = _mm512_mask_min_epu64(vmin1, nz1, vmin1, i1);
            if (count_nonzero) count += __builtin_popcount(nz0) + __builtin_popcount(nz1);
        }
        vsq0 = _mm512_fmadd_pd(x0, x0, vsq0);
        vsq1 = _mm512_fmadd_pd(x1, x1, vsq1);
    }
    for (; k + 8 <= K; k += 8) {
        __m512d x0 = _mm512_loadu_pd(row + k);
        nf_mask |= _mm512_fpclass_pd_mask(x0, 0x99);
        __m512i i0 = _mm512_and_epi64(_mm512_castpd_si512(x0), abs_mask);
        vmax0 = _mm512_max_pd(vmax0, _mm512_castsi512_pd(i0));
        if (spread) {
            __mmask8 nz0 = _mm512_test_epi64_mask(i0, i0);
            vmin0 = _mm512_mask_min_epu64(vmin0, nz0, vmin0, i0);
            if (count_nonzero) count += __builtin_popcount(nz0);
        }
        vsq0 = _mm512_fmadd_pd(x0, x0, vsq0);
    }
    if (nf_mask) return -1;

    double amax = _mm512_reduce_max_pd(_mm512_max_pd(vmax0, vmax1));
    double raw_sum_sq = _mm512_reduce_add_pd(_mm512_add_pd(vsq0, vsq1));
    uint64_t min_u64 = 0x7FF0000000000000ULL;
    if (spread) {
        min_u64 = _mm512_reduce_min_epu64(_mm512_min_epu64(vmin0, vmin1));
    }
    for (; k < K; ++k) {
        double v = row[k];
        if (!isfinite(v)) return -1;
        double av = fabs(v);
        if (av > amax) amax = av;
        if (spread && av > 0.0) {
            if (count_nonzero) ++count;
            uint64_t bu = 0;
            memcpy(&bu, &av, sizeof(bu));
            if (bu < min_u64) min_u64 = bu;
        }
        raw_sum_sq += v * v;
    }

    *result = (row_stats_t){amax, raw_sum_sq, min_u64, count};
    return 0;
}

static inline bool direct_norm_safe(double amax, double sum_sq) {
    return amax > 1e-140 && amax < 1e140 && isfinite(sum_sq) && sum_sq > 0.0;
}

static inline double scaled_row_log_norm(const double *row, int K, double amax) {
    const __m512d v_amax = _mm512_set1_pd(amax);
    __m512d vacc0 = _mm512_setzero_pd();
    __m512d vacc1 = _mm512_setzero_pd();
    int k = 0;
    for (; k + 16 <= K; k += 16) {
        __m512d r0 = _mm512_div_pd(_mm512_loadu_pd(row + k), v_amax);
        __m512d r1 = _mm512_div_pd(_mm512_loadu_pd(row + k + 8), v_amax);
        vacc0 = _mm512_fmadd_pd(r0, r0, vacc0);
        vacc1 = _mm512_fmadd_pd(r1, r1, vacc1);
    }
    for (; k + 8 <= K; k += 8) {
        __m512d r0 = _mm512_div_pd(_mm512_loadu_pd(row + k), v_amax);
        vacc0 = _mm512_fmadd_pd(r0, r0, vacc0);
    }
    double sum_sq = _mm512_reduce_add_pd(_mm512_add_pd(vacc0, vacc1));
    for (; k < K; ++k) {
        double r = row[k] / amax;
        sum_sq += r * r;
    }
    return log2(amax) + 0.5 * log2(sum_sq);
}

static int scan_rows_range_chunk(ozaki_amx_plan_t *plan, const double *mat, int ld, int K,
                                 int r0, int r1, ozaki_amx_mat_stats_t *st, long double *tot_ssq,
                                 double *out_amax, double *out_log2) {
    for (int r = r0; r < r1; ++r) {
        const double *row = mat + (size_t)r * (size_t)ld;
        row_stats_t v;
        if (reduce_row(row, K, true, true, &v) != 0) {
            st->nonfinite = 1;
            atomic_store_explicit(&plan->err_flag, -1, memory_order_relaxed);
            return -1;
        }
        bool direct = direct_norm_safe(v.amax, v.sum_sq);
        long double ssq = direct ? (long double)v.sum_sq : 0.0L;
        if (v.amax > 0.0 && !direct) {
            for (int k = 0; k < K; ++k) {
                long double q = (long double)row[k] / (long double)v.amax;
                ssq += q * q;
            }
            ssq *= (long double)v.amax * (long double)v.amax;
        }
        if (out_amax && out_log2) {
            out_amax[r] = v.amax;
            if (v.amax == 0.0) out_log2[r] = -INFINITY;
            else out_log2[r] = direct ? 0.5 * log2(v.sum_sq) : scaled_row_log_norm(row, K, v.amax);
        }
        accum_vec_scan_stats(st, tot_ssq, v.amax, v.min_bits, ssq, v.nonzero, K);
    }
    return 0;
}

/* Each 64-column panel has 8 max and 8 sum-of-squares accumulators.
 * The order along K is identical for a scan and a fresh scale pass. */
static inline __attribute__((always_inline)) int reduce_columns64(
        const double *base, int ld, int K, double *maxima, double *sums, uint64_t *minima) {
    const __m512i abs_mask = _mm512_set1_epi64(0x7FFFFFFFFFFFFFFFULL);
    __mmask8 nf = 0;
    /* Explicit accumulators keep the optional minima check after the eight FMAs. */
    __m512d am0 = _mm512_setzero_pd(), am1 = _mm512_setzero_pd();
    __m512d am2 = _mm512_setzero_pd(), am3 = _mm512_setzero_pd();
    __m512d am4 = _mm512_setzero_pd(), am5 = _mm512_setzero_pd();
    __m512d am6 = _mm512_setzero_pd(), am7 = _mm512_setzero_pd();
    __m512d ss0 = _mm512_setzero_pd(), ss1 = _mm512_setzero_pd();
    __m512d ss2 = _mm512_setzero_pd(), ss3 = _mm512_setzero_pd();
    __m512d ss4 = _mm512_setzero_pd(), ss5 = _mm512_setzero_pd();
    __m512d ss6 = _mm512_setzero_pd(), ss7 = _mm512_setzero_pd();

    for (int k = 0; k < K; ++k) {
        const double *brow = base + (size_t)k * ld;
        if (k + 4 < K) {
            const double *pf = brow + 4 * (size_t)ld;
            _mm_prefetch((const char *)(pf + 0),  _MM_HINT_T0);
            _mm_prefetch((const char *)(pf + 16), _MM_HINT_T0);
            _mm_prefetch((const char *)(pf + 32), _MM_HINT_T0);
            _mm_prefetch((const char *)(pf + 48), _MM_HINT_T0);
        }
        __m512d x0 = _mm512_loadu_pd(brow + 0);
        __m512d x1 = _mm512_loadu_pd(brow + 8);
        __m512d x2 = _mm512_loadu_pd(brow + 16);
        __m512d x3 = _mm512_loadu_pd(brow + 24);
        __m512d x4 = _mm512_loadu_pd(brow + 32);
        __m512d x5 = _mm512_loadu_pd(brow + 40);
        __m512d x6 = _mm512_loadu_pd(brow + 48);
        __m512d x7 = _mm512_loadu_pd(brow + 56);

        nf |= _mm512_fpclass_pd_mask(x0, 0x99) | _mm512_fpclass_pd_mask(x1, 0x99)
            | _mm512_fpclass_pd_mask(x2, 0x99) | _mm512_fpclass_pd_mask(x3, 0x99)
            | _mm512_fpclass_pd_mask(x4, 0x99) | _mm512_fpclass_pd_mask(x5, 0x99)
            | _mm512_fpclass_pd_mask(x6, 0x99) | _mm512_fpclass_pd_mask(x7, 0x99);

        __m512i ia0 = _mm512_and_epi64(_mm512_castpd_si512(x0), abs_mask);
        __m512i ia1 = _mm512_and_epi64(_mm512_castpd_si512(x1), abs_mask);
        __m512i ia2 = _mm512_and_epi64(_mm512_castpd_si512(x2), abs_mask);
        __m512i ia3 = _mm512_and_epi64(_mm512_castpd_si512(x3), abs_mask);
        __m512i ia4 = _mm512_and_epi64(_mm512_castpd_si512(x4), abs_mask);
        __m512i ia5 = _mm512_and_epi64(_mm512_castpd_si512(x5), abs_mask);
        __m512i ia6 = _mm512_and_epi64(_mm512_castpd_si512(x6), abs_mask);
        __m512i ia7 = _mm512_and_epi64(_mm512_castpd_si512(x7), abs_mask);

        am0 = _mm512_max_pd(am0, _mm512_castsi512_pd(ia0));
        am1 = _mm512_max_pd(am1, _mm512_castsi512_pd(ia1));
        am2 = _mm512_max_pd(am2, _mm512_castsi512_pd(ia2));
        am3 = _mm512_max_pd(am3, _mm512_castsi512_pd(ia3));
        am4 = _mm512_max_pd(am4, _mm512_castsi512_pd(ia4));
        am5 = _mm512_max_pd(am5, _mm512_castsi512_pd(ia5));
        am6 = _mm512_max_pd(am6, _mm512_castsi512_pd(ia6));
        am7 = _mm512_max_pd(am7, _mm512_castsi512_pd(ia7));

        ss0 = _mm512_fmadd_pd(x0, x0, ss0);
        ss1 = _mm512_fmadd_pd(x1, x1, ss1);
        ss2 = _mm512_fmadd_pd(x2, x2, ss2);
        ss3 = _mm512_fmadd_pd(x3, x3, ss3);
        ss4 = _mm512_fmadd_pd(x4, x4, ss4);
        ss5 = _mm512_fmadd_pd(x5, x5, ss5);
        ss6 = _mm512_fmadd_pd(x6, x6, ss6);
        ss7 = _mm512_fmadd_pd(x7, x7, ss7);

        if (minima) {
            __m512i ias[8] = {ia0, ia1, ia2, ia3, ia4, ia5, ia6, ia7};
            for (int g = 0; g < 8; ++g) {
                __mmask8 nz = _mm512_test_epi64_mask(ias[g], ias[g]);
                __m512i cur = _mm512_load_si512((const __m512i *)(minima + g * 8));
                _mm512_store_si512((__m512i *)(minima + g * 8), _mm512_mask_min_epu64(cur, nz, cur, ias[g]));
            }
        }
    }
    if (nf) {
        return -1;
    }
    _mm512_store_pd(maxima + 0,  am0); _mm512_store_pd(maxima + 8,  am1);
    _mm512_store_pd(maxima + 16, am2); _mm512_store_pd(maxima + 24, am3);
    _mm512_store_pd(maxima + 32, am4); _mm512_store_pd(maxima + 40, am5);
    _mm512_store_pd(maxima + 48, am6); _mm512_store_pd(maxima + 56, am7);
    _mm512_store_pd(sums + 0,  ss0); _mm512_store_pd(sums + 8,  ss1);
    _mm512_store_pd(sums + 16, ss2); _mm512_store_pd(sums + 24, ss3);
    _mm512_store_pd(sums + 32, ss4); _mm512_store_pd(sums + 40, ss5);
    _mm512_store_pd(sums + 48, ss6); _mm512_store_pd(sums + 56, ss7);
    return 0;
}

/* One extreme column triggers a scaled second pass over the entire chunk.
 * Scan preserves its raw sums. The encoder can overwrite them in place. */
static inline bool rescale_columns(const double *base, int ld, int K, int len,
                                   const double *amax_buf, const double *raw, double *sumsq_buf) {
    bool needed = false;
    for (int j = 0; j < len; ++j) {
        double am = amax_buf[j];
        if (am > 0.0 && !direct_norm_safe(am, raw[j])) {
            needed = true;
            break;
        }
    }
    if (!needed) return false;
    memset(sumsq_buf, 0, (size_t)len * sizeof(double));
    for (int k = 0; k < K; ++k) {
        const double *brow = base + (size_t)k * ld;
        int j = 0;
        for (; j + 8 <= len; j += 8) {
            __m512d am = _mm512_load_pd(amax_buf + j);
            __mmask8 nz = _mm512_cmp_pd_mask(am, _mm512_setzero_pd(), _CMP_GT_OQ);
            __m512d x = _mm512_loadu_pd(brow + j);
            __m512d r = _mm512_maskz_div_pd(nz, x, am);
            __m512d ss = _mm512_load_pd(sumsq_buf + j);
            _mm512_store_pd(sumsq_buf + j, _mm512_fmadd_pd(r, r, ss));
        }
        for (; j < len; ++j) {
            if (amax_buf[j] > 0.0) {
                double r = brow[j] / amax_buf[j];
                sumsq_buf[j] += r * r;
            }
        }
    }
    return true;
}

static int scan_cols_range_chunk(ozaki_amx_plan_t *plan, const double *mat, int ld, int K,
                                 int j0, int len, ozaki_amx_mat_stats_t *st, long double *tot_ssq,
                                 double *out_amax, double *out_log2,
                                 double amax_buf[64], double sumsq_buf[64],
                                 uint64_t amin_buf[64], size_t nz_buf[64]) {
    for (int j = 0; j < len; ++j) {
        amin_buf[j] = 0x7FF0000000000000ULL;
        nz_buf[j] = 0;
    }

    if (len == 64) {
        if (reduce_columns64(mat + j0, ld, K, amax_buf, sumsq_buf, amin_buf) != 0) {
            st->nonfinite = 1;
            atomic_store_explicit(&plan->err_flag, -1, memory_order_relaxed);
            return -1;
        }
    } else {
        memset(amax_buf, 0, (size_t)len * sizeof(double));
        memset(sumsq_buf, 0, (size_t)len * sizeof(double));
        for (int k = 0; k < K; ++k) {
            const double *brow = mat + (size_t)k * (size_t)ld + (size_t)j0;
            for (int j = 0; j < len; ++j) {
                double v = brow[j];
                if (!isfinite(v)) {
                    st->nonfinite = 1;
                    atomic_store_explicit(&plan->err_flag, -1, memory_order_relaxed);
                    return -1;
                }
                double av = fabs(v);
                if (av > amax_buf[j]) amax_buf[j] = av;
                if (av > 0.0) {
                    nz_buf[j]++;
                    uint64_t bu = 0;
                    memcpy(&bu, &av, sizeof(bu));
                    if (bu < amin_buf[j]) amin_buf[j] = bu;
                }
                sumsq_buf[j] += v * v;
            }
        }
    }

    double scaled_ssq_buf[64] __attribute__((aligned(64)));
    bool need_scaled_f64 = out_amax && out_log2 &&
        rescale_columns(mat + j0, ld, K, len, amax_buf, sumsq_buf, scaled_ssq_buf);

    for (int j = 0; j < len; ++j) {
        double am = amax_buf[j];
        if (am == 0.0) {
            if (out_amax && out_log2) {
                out_amax[j0 + j] = 0.0;
                out_log2[j0 + j] = -INFINITY;
            }
            continue;
        }
        size_t v_nz = (len == 64) ? (size_t)K : nz_buf[j];
        long double v_ssq = 0.0L;
        if (direct_norm_safe(am, sumsq_buf[j])) {
            v_ssq = (long double)sumsq_buf[j];
            if (out_amax && out_log2) {
                out_amax[j0 + j] = am;
                out_log2[j0 + j] = need_scaled_f64
                    ? (log2(am) + 0.5 * log2(scaled_ssq_buf[j]))
                    : (0.5 * log2(sumsq_buf[j]));
            }
        } else {
            v_nz = 0;
            for (int ks = 0; ks < K; ++ks) {
                double v = mat[(size_t)ks * (size_t)ld + (size_t)(j0 + j)];
                if (v != 0.0) v_nz++;
                long double q = (long double)v / (long double)am;
                v_ssq += q * q;
            }
            v_ssq *= (long double)am * (long double)am;
            if (out_amax && out_log2) {
                out_amax[j0 + j] = am;
                out_log2[j0 + j] = log2(am) + 0.5 * log2(scaled_ssq_buf[j]);
            }
        }
        if (v_nz == 0) v_nz = 1;
        accum_vec_scan_stats(st, tot_ssq, am, amin_buf[j], v_ssq, v_nz, K);
    }
    return 0;
}

static void task_scan_mat_stats_rows(ozaki_amx_plan_t *plan, int tid, void *raw_ctx) {
    scan_mat_stats_ctx_t *ctx = (scan_mat_stats_ctx_t *)raw_ctx;
    ozaki_amx_mat_stats_t *st = &ctx->per_worker[tid];
    long double *tot_ssq = &ctx->per_worker_sumsq[tid];
    init_worker_scan_stats(st, tot_ssq);

    const int vec_start = ctx->vec_start;
    const int vec_end = ctx->vec_end;
    const int span = vec_end - vec_start;
    const int CHUNK = 8;
    const int n_chunks = (span > 0) ? ((span + CHUNK - 1) / CHUNK) : 0;

    for (;;) {
        size_t c = atomic_fetch_add_explicit(&plan->next_item, 1u, memory_order_relaxed);
        if ((int)c >= n_chunks) break;
        if (atomic_load_explicit(&plan->err_flag, memory_order_relaxed)) break;
        int r0 = vec_start + (int)c * CHUNK;
        int r1 = (r0 + CHUNK < vec_end) ? (r0 + CHUNK) : vec_end;
        if (scan_rows_range_chunk(plan, ctx->mat, ctx->ld, ctx->vec_len, r0, r1,
                                  st, tot_ssq, ctx->out_amax, ctx->out_log2_norm) != 0) {
            return;
        }
    }
}

static void task_scan_mat_stats_cols(ozaki_amx_plan_t *plan, int tid, void *raw_ctx) {
    scan_mat_stats_ctx_t *ctx = (scan_mat_stats_ctx_t *)raw_ctx;
    ozaki_amx_mat_stats_t *st = &ctx->per_worker[tid];
    long double *tot_ssq = &ctx->per_worker_sumsq[tid];
    init_worker_scan_stats(st, tot_ssq);

    const int vec_start = ctx->vec_start;
    const int vec_end = ctx->vec_end;
    const int span = vec_end - vec_start;
    const int CHUNK = 64;
    const int n_chunks = (span > 0) ? ((span + CHUNK - 1) / CHUNK) : 0;

    double amax_buf[64] __attribute__((aligned(64)));
    double sumsq_buf[64] __attribute__((aligned(64)));
    uint64_t amin_buf[64] __attribute__((aligned(64)));
    size_t nz_buf[64];

    for (;;) {
        size_t c = atomic_fetch_add_explicit(&plan->next_item, 1u, memory_order_relaxed);
        if ((int)c >= n_chunks) break;
        if (atomic_load_explicit(&plan->err_flag, memory_order_relaxed)) break;
        int j0 = vec_start + (int)c * CHUNK;
        int len = (vec_end - j0 < CHUNK) ? (vec_end - j0) : CHUNK;
        if (scan_cols_range_chunk(plan, ctx->mat, ctx->ld, ctx->vec_len, j0, len,
                                  st, tot_ssq, ctx->out_amax, ctx->out_log2_norm,
                                  amax_buf, sumsq_buf, amin_buf, nz_buf) != 0) {
            return;
        }
    }
}

static void task_scan_ab_pair_stats(ozaki_amx_plan_t *plan, int tid, void *raw_ctx) {
    scan_ab_pair_ctx_t *ctx = (scan_ab_pair_ctx_t *)raw_ctx;
    ozaki_amx_mat_stats_t *sta = &ctx->per_worker_a[tid];
    long double *ssqa = &ctx->per_worker_ssq_a[tid];
    ozaki_amx_mat_stats_t *stb = &ctx->per_worker_b[tid];
    long double *ssqb = &ctx->per_worker_ssq_b[tid];
    init_worker_scan_stats(sta, ssqa);
    init_worker_scan_stats(stb, ssqb);

    const int a_chunk = ctx->a_cm ? 64 : 8;
    const int b_chunk = ctx->b_cm ? 64 : 8;
    const int total_items = ctx->a_chunks + ctx->b_chunks;

    double amax_buf[64] __attribute__((aligned(64)));
    double sumsq_buf[64] __attribute__((aligned(64)));
    uint64_t amin_buf[64] __attribute__((aligned(64)));
    size_t nz_buf[64];

    for (;;) {
        size_t idx = atomic_fetch_add_explicit(&plan->next_item, 1u, memory_order_relaxed);
        if ((int)idx >= total_items) break;
        if (atomic_load_explicit(&plan->err_flag, memory_order_relaxed)) break;

        if ((int)idx < ctx->a_chunks) {
            int c = (int)idx;
            int v0 = c * a_chunk;
            int len = (ctx->m_rows - v0 < a_chunk) ? (ctx->m_rows - v0) : a_chunk;
            int rc = ctx->a_cm
                ? scan_cols_range_chunk(plan, ctx->A, ctx->lda, ctx->k_len, v0, len,
                                        sta, ssqa, ctx->out_a_amax, ctx->out_a_log2,
                                        amax_buf, sumsq_buf, amin_buf, nz_buf)
                : scan_rows_range_chunk(plan, ctx->A, ctx->lda, ctx->k_len, v0, v0 + len,
                                        sta, ssqa, ctx->out_a_amax, ctx->out_a_log2);
            if (rc != 0) return;
        } else {
            int c = (int)idx - ctx->a_chunks;
            int v0 = ctx->b_start + c * b_chunk;
            int len = (ctx->b_end - v0 < b_chunk) ? (ctx->b_end - v0) : b_chunk;
            int rc = ctx->b_cm
                ? scan_cols_range_chunk(plan, ctx->B, ctx->ldb, ctx->k_len, v0, len,
                                        stb, ssqb, ctx->out_b_amax, ctx->out_b_log2,
                                        amax_buf, sumsq_buf, amin_buf, nz_buf)
                : scan_rows_range_chunk(plan, ctx->B, ctx->ldb, ctx->k_len, v0, v0 + len,
                                        stb, ssqb, ctx->out_b_amax, ctx->out_b_log2);
            if (rc != 0) return;
        }
    }
}

static int reduce_worker_scan_stats(int nt, const ozaki_amx_mat_stats_t *per_w,
                                    const long double *per_ssq, int total_vecs, int vec_len,
                                    ozaki_amx_mat_stats_t *out, long double *out_ssq) {
    long double tot_ssq = 0.0L;
    init_worker_scan_stats(out, &tot_ssq);
    for (int t = 0; t < nt && t < OZAKI_MAX_WORKERS; ++t) {
        const ozaki_amx_mat_stats_t *w = &per_w[t];
        if (w->nonfinite) {
            out->nonfinite = 1;
            return -1;
        }
        if (w->nz_count == 0) continue;
        out->nz_count += w->nz_count;
        tot_ssq += per_ssq[t];
        if (w->amax > out->amax) out->amax = w->amax;
        if (w->max_vec_spread > out->max_vec_spread) out->max_vec_spread = w->max_vec_spread;
        if (w->min_vec_scale_e < out->min_vec_scale_e) out->min_vec_scale_e = w->min_vec_scale_e;
        if (w->max_vec_scale_e > out->max_vec_scale_e) out->max_vec_scale_e = w->max_vec_scale_e;
        if (w->min_elem_e < out->min_elem_e) out->min_elem_e = w->min_elem_e;
        if (w->max_elem_e > out->max_elem_e) out->max_elem_e = w->max_elem_e;
        if (w->max_vec_crest > out->max_vec_crest) out->max_vec_crest = w->max_vec_crest;
        if (w->extreme_exp) out->extreme_exp = 1;
    }
    if (out_ssq) *out_ssq = tot_ssq;
    if (out->nz_count == 0 || out->amax == 0.0) {
        out->min_vec_scale_e = 0;
        out->max_vec_scale_e = 0;
        out->min_elem_e = 0;
        out->max_elem_e = 0;
        return 0;
    }
    if (total_vecs > 0 && vec_len > 0) {
        long double tot_elems = (long double)total_vecs * (long double)vec_len;
        double global_rms = (double)sqrtl(tot_ssq / tot_elems);
        out->global_crest = (global_rms > 0.0) ? (out->amax / global_rms) : 0.0;
    }
    return 0;
}

void ozaki_amx_merge_mat_stats(const ozaki_amx_mat_stats_t *s0, long double ssq0, int n_vecs0,
                               const ozaki_amx_mat_stats_t *s1, long double ssq1, int n_vecs1,
                               int vec_len, ozaki_amx_mat_stats_t *out) {
    if (!out) return;
    long double dummy = 0.0L;
    init_worker_scan_stats(out, &dummy);
    ozaki_amx_mat_stats_t arr[2];
    long double ssq_arr[2] = {ssq0, ssq1};
    arr[0] = *s0;
    arr[1] = *s1;
    (void)reduce_worker_scan_stats(2, arr, ssq_arr, n_vecs0 + n_vecs1, vec_len, out, &dummy);
}

int ozaki_amx_scan_mat_stats_f64(ozaki_amx_plan_t *plan,
                                 int n_vecs, int vec_len, int ld, int is_col_major,
                                 const double *mat, ozaki_amx_mat_stats_t *out) {
    if (!out) return -1;
    long double tot_ssq = 0.0L;
    init_worker_scan_stats(out, &tot_ssq);
    if (!plan || !mat || n_vecs < 0 || vec_len < 0) {
        out->nonfinite = 1;
        return -1;
    }
    if (n_vecs == 0 || vec_len == 0) {
        out->min_vec_scale_e = 0;
        out->max_vec_scale_e = 0;
        out->min_elem_e = 0;
        out->max_elem_e = 0;
        return 0;
    }
    if ((!is_col_major && ld < vec_len) || (is_col_major && ld < n_vecs)) {
        out->nonfinite = 1;
        return -1;
    }

    scan_mat_stats_ctx_t sctx;
    sctx.n_vecs = n_vecs;
    sctx.vec_start = 0;
    sctx.vec_end = n_vecs;
    sctx.vec_len = vec_len;
    sctx.ld = ld;
    sctx.is_col_major = is_col_major;
    sctx.mat = mat;
    sctx.out_amax = NULL;
    sctx.out_log2_norm = NULL;
    int nt = plan_active_nthreads(plan);
    for (int t = 0; t < nt && t < OZAKI_MAX_WORKERS; ++t) {
        init_worker_scan_stats(&sctx.per_worker[t], &sctx.per_worker_sumsq[t]);
    }
    plan_run_parallel(plan, is_col_major ? task_scan_mat_stats_cols : task_scan_mat_stats_rows, &sctx);
    int err = atomic_load_explicit(&plan->err_flag, memory_order_relaxed);
    if (err != 0) {
        out->nonfinite = 1;
        return -1;
    }
    return reduce_worker_scan_stats(nt, sctx.per_worker, sctx.per_worker_sumsq,
                                    n_vecs, vec_len, out, &tot_ssq);
}

int ozaki_amx_scan_ab_pair_stats_f64(ozaki_amx_plan_t *plan,
                                     ozaki_trans_t trans_a, int M, int K, const double *A, int lda,
                                     ozaki_trans_t trans_b, int N_total, int b_start, int b_end, const double *B, int ldb,
                                     ozaki_amx_mat_stats_t *out_sa,
                                     ozaki_amx_mat_stats_t *out_sb,
                                     long double *out_ssq_a,
                                     long double *out_ssq_b,
                                     int save_norm_cache) {
    if (!plan || !out_sa || !out_sb || !A || !B || M < 0 || K < 0 || N_total < 0 ||
        b_start < 0 || b_end < b_start || b_end > N_total) {
        return -1;
    }
    int a_cm = (trans_a == OZAKI_TRANS) ? 1 : 0;
    int b_cm = (trans_b == OZAKI_NO_TRANS) ? 1 : 0;
    if ((!a_cm && lda < K) || (a_cm && lda < M) || (!b_cm && ldb < K) || (b_cm && ldb < N_total)) {
        return -1;
    }

    plan->scan_a_valid = 0;
    plan->scan_b_valid = 0;

    const int cache_a = (save_norm_cache && M > 0 && M <= plan->max_m);
    size_t cols = scan_cols(plan->max_n, plan->max_k) + (M ? 0 : plan->max_m);
    const int cache_b = save_norm_cache && N_total > 0 && (size_t)N_total <= cols;
    const int a_chunk = a_cm ? 64 : 8;
    const int b_chunk = b_cm ? 64 : 8;

    scan_ab_pair_ctx_t ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.m_rows = M;
    ctx.n_total = N_total;
    ctx.k_len = K;
    ctx.a_cm = a_cm;
    ctx.lda = lda;
    ctx.a_chunks = (M > 0 && K > 0) ? ((M + a_chunk - 1) / a_chunk) : 0;
    ctx.b_cm = b_cm;
    ctx.ldb = ldb;
    ctx.b_start = b_start;
    ctx.b_end = b_end;
    ctx.b_chunks = (b_end > b_start && K > 0) ? (((b_end - b_start) + b_chunk - 1) / b_chunk) : 0;
    ctx.A = A;
    ctx.B = B;
    ctx.out_a_amax = cache_a ? plan->scan_amax_a : NULL;
    ctx.out_a_log2 = cache_a ? plan->scan_log2_a : NULL;
    ctx.out_b_amax = cache_b ? plan->scan_amax_b : NULL;
    ctx.out_b_log2 = cache_b ? plan->scan_log2_b : NULL;

    int nt = plan_active_nthreads(plan);
    for (int t = 0; t < nt && t < OZAKI_MAX_WORKERS; ++t) {
        init_worker_scan_stats(&ctx.per_worker_a[t], &ctx.per_worker_ssq_a[t]);
        init_worker_scan_stats(&ctx.per_worker_b[t], &ctx.per_worker_ssq_b[t]);
    }
    plan_run_parallel(plan, task_scan_ab_pair_stats, &ctx);
    int err = atomic_load_explicit(&plan->err_flag, memory_order_relaxed);
    if (err != 0) {
        out_sa->nonfinite = 1;
        out_sb->nonfinite = 1;
        return -1;
    }

    long double ssqa = 0.0L, ssqb = 0.0L;
    if (reduce_worker_scan_stats(nt, ctx.per_worker_a, ctx.per_worker_ssq_a, M, K, out_sa, &ssqa) != 0 ||
        reduce_worker_scan_stats(nt, ctx.per_worker_b, ctx.per_worker_ssq_b, b_end - b_start, K, out_sb, &ssqb) != 0) {
        return -1;
    }
    if (out_ssq_a) *out_ssq_a = ssqa;
    if (out_ssq_b) *out_ssq_b = ssqb;

    if (cache_a) {
        plan->scan_a_ptr = A;
        plan->scan_a_rows = M;
        plan->scan_a_k = K;
        plan->scan_a_ld = lda;
        plan->scan_a_trans = trans_a;
        plan->scan_a_valid = 1;
    }
    if (cache_b && b_end > b_start && N_total <= plan->max_n) {
        ozaki_amx_plan_mark_scan_b_valid(plan, trans_b, K, N_total, b_start, b_end, B, ldb, 1);
    }
    return 0;
}

/* The cache holds one log norm and maximum per logical row or column.
 * Skip the logarithm entirely on zero vectors. */
static inline void cached_shifts(int begin, int end, const double *amax, const double *log_norm,
                                 double log2_budget, int32_t *shift, uint8_t *fast) {
    double half_budget = 0.5 * log2_budget;
    for (int i = begin; i < end; ++i) {
        int exponent = 0;
        if (amax[i] != 0.0) (void)frexp(amax[i], &exponent);
        shift[i] = amax[i] == 0.0 ? 0 : (int32_t)floor(half_budget - log_norm[i]);
        fast[i] = (int64_t)exponent + shift[i] <= 63;
    }
}

static int consume_cached_scale_b_range(ozaki_amx_plan_t *plan, ozaki_trans_t trans_b,
                                        int K, int N, int j_start, int j_end,
                                        const double *B, int ldb, int s,
                                        int32_t *nu_out, uint8_t *col_fast_out) {
    if (!plan || !nu_out || !col_fast_out || !B || K <= 0 || N <= 0) return 0;
    if (!plan->scan_b_valid || plan->scan_b_ptr != B || plan->scan_b_n != N ||
        plan->scan_b_k != K || plan->scan_b_ld != ldb || plan->scan_b_trans != trans_b ||
        plan->scan_b_start > j_start || plan->scan_b_end < j_end) {
        return 0;
    }
    const ozaki_amx_moduli_t *tbl = plan_get_table(plan, s);
    if (!tbl) return 0;
    cached_shifts(j_start, j_end, plan->scan_amax_b, plan->scan_log2_b,
                  tbl->log2_budget, nu_out, col_fast_out);
    plan->scan_b_valid = 0;
    return 1;
}

int ozaki_amx_consume_cached_scale_b(ozaki_amx_plan_t *plan, ozaki_trans_t trans_b,
                                     int K, int N, const double *B, int ldb, int s,
                                     int32_t *nu_out, uint8_t *col_fast_out) {
    return consume_cached_scale_b_range(plan, trans_b, K, N, 0, N, B, ldb, s, nu_out, col_fast_out);
}

int ozaki_amx_check_finite_and_spread_f64(ozaki_amx_plan_t *plan,
                                          int n_vecs, int vec_len, int ld, int is_col_major,
                                          const double *mat, int max_row_spread,
                                          int *out_max_vec_spread) {
    ozaki_amx_mat_stats_t st;
    if (ozaki_amx_scan_mat_stats_f64(plan, n_vecs, vec_len, ld, is_col_major, mat, &st) != 0) {
        return -1;
    }
    if (out_max_vec_spread) *out_max_vec_spread = st.max_vec_spread;
    if (max_row_spread > 0 && st.max_vec_spread >= max_row_spread) {
        return OZAKI_AMX_ERR_ILLCOND;
    }
    return 0;
}

int ozaki_amx_select_s_from_stats(int K,
                                  const ozaki_amx_mat_stats_t *sa,
                                  const ozaki_amx_mat_stats_t *sb,
                                  int allow_large_k_s15) {
    if (!sa || !sb) return 16;
    if (sa->nonfinite || sb->nonfinite) return -1;
    if (sa->nz_count == 0 || sb->nz_count == 0) return 14;
    if (sa->extreme_exp || sb->extreme_exp) return 16;

    int scale_spread_a = sa->max_vec_scale_e - sa->min_vec_scale_e;
    int scale_spread_b = sb->max_vec_scale_e - sb->min_vec_scale_e;
    int elem_spread_a  = sa->max_elem_e - sa->min_elem_e;
    int elem_spread_b  = sb->max_elem_e - sb->min_elem_e;
    double max_crest_a = (sa->global_crest > sa->max_vec_crest) ? sa->global_crest : sa->max_vec_crest;
    double max_crest_b = (sb->global_crest > sb->max_vec_crest) ? sb->global_crest : sb->max_vec_crest;

    if (max_crest_a > 5.0 || max_crest_b > 5.0 || scale_spread_a > 12 || scale_spread_b > 12) {
        return 16;
    }
    if (K <= 2048 && elem_spread_a <= 2 && elem_spread_b <= 2 &&
        max_crest_a <= 2.5 && max_crest_b <= 2.5) {
        return 14;
    }
    if (K <= 4096 || (allow_large_k_s15 && K <= 65536)) {
        return 15;
    }
    return 16;
}
