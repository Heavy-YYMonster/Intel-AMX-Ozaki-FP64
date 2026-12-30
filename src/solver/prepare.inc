/* ============================================================================
 * 2. 64-Thread AVX-512 Copy, Scale & FP32 -> BF16 Packing Helpers
 * ============================================================================ */

#if OZAKI_MXP_ENABLE_MKL
static inline MKL_BF16 f32_to_bf16_scalar_rne(float x) {
    uint32_t u = 0;
    memcpy(&u, &x, sizeof(u));
    if ((u & 0x7FFFFFFFU) > 0x7F800000U) {
        return (MKL_BF16)((u >> 16) | 0x0040U);
    }
    uint32_t lsb = (u >> 16) & 1U;
    u += 0x7FFFU + lsb;
    return (MKL_BF16)(u >> 16);
}

static void cvt_f32_vec_to_bf16(const float *src, MKL_BF16 *dst, int n) {
    int i = 0;
#ifdef __AVX512BF16__
    for (; i + 32 <= n; i += 32) {
        __m512 v0 = _mm512_loadu_ps(src + i);
        __m512 v1 = _mm512_loadu_ps(src + i + 16);
        __m512bh bh = _mm512_cvtne2ps_pbh(v1, v0);
        _mm512_storeu_si512((void *)(dst + i), (__m512i)bh);
    }
    for (; i + 16 <= n; i += 16) {
        __m512 v0 = _mm512_loadu_ps(src + i);
        __m256bh bh = _mm512_cvtneps_pbh(v0);
        _mm256_storeu_si256((void *)(dst + i), (__m256i)bh);
    }
#elif defined(__AVX512F__)
    const __m512i v_abs_mask = _mm512_set1_epi32(0x7FFFFFFF);
    const __m512i v_inf      = _mm512_set1_epi32(0x7F800000);
    const __m512i v_bias     = _mm512_set1_epi32(0x00007FFF);
    const __m512i v_one      = _mm512_set1_epi32(1);
    const __m512i v_qnan     = _mm512_set1_epi32(0x0040);
    for (; i + 16 <= n; i += 16) {
        __m512i u = _mm512_loadu_si512((const void *)(src + i));
        __mmask16 is_nan = _mm512_cmpgt_epu32_mask(_mm512_and_si512(u, v_abs_mask), v_inf);
        __m512i lsb = _mm512_and_si512(_mm512_srli_epi32(u, 16), v_one);
        __m512i rounded = _mm512_srli_epi32(_mm512_add_epi32(u, _mm512_add_epi32(v_bias, lsb)), 16);
        __m512i nan_val = _mm512_or_si512(_mm512_srli_epi32(u, 16), v_qnan);
        __m512i res32 = _mm512_mask_blend_epi32(is_nan, rounded, nan_val);
        __m256i res16 = _mm512_cvtepi32_epi16(res32);
        _mm256_storeu_si256((void *)(dst + i), res16);
    }
#endif
    for (; i < n; ++i) {
        dst[i] = f32_to_bf16_scalar_rne(src[i]);
    }
}

#if !OZAKI_MXP_USE_OPENMP
typedef struct {
    int rows, cols, ld_src, ld_dst;
    const float *src;
    MKL_BF16 *dst;
} cvt_bf16_ctx_t;

static void cvt_bf16_plan_fn(int tid, int nt, void *raw) {
    const cvt_bf16_ctx_t *j = raw;
    int chunk = j->cols / nt, rem = j->cols % nt;
    int c0 = tid * chunk + (tid < rem ? tid : rem);
    int c1 = c0 + chunk + (tid < rem ? 1 : 0);
    for (int c = c0; c < c1; ++c) {
        cvt_f32_vec_to_bf16(j->src + (size_t)c * (size_t)j->ld_src,
                            j->dst + (size_t)c * (size_t)j->ld_dst, j->rows);
    }
}
#endif

static void cvt_f32_colmajor_to_bf16_packed(int rows, int cols,
                                            const float *src, int ld_src,
                                            MKL_BF16 *dst, int ld_dst,
                                            int nthreads) {
    if (rows <= 0 || cols <= 0) return;
    int nt = nthreads;
    if ((size_t)rows * (size_t)cols < 131072u || cols < 16) nt = 1;
    if (nt > OZAKI_MAX_TOTAL_CPUS) nt = OZAKI_MAX_TOTAL_CPUS;
    if (nt > cols) nt = cols;

    if (nt <= 1) {
        for (int c = 0; c < cols; ++c) {
            cvt_f32_vec_to_bf16(src + (size_t)c * (size_t)ld_src,
                                dst + (size_t)c * (size_t)ld_dst, rows);
        }
        return;
    }
#if OZAKI_MXP_USE_OPENMP
    #pragma omp parallel for schedule(static) num_threads(nt)
    for (int c = 0; c < cols; ++c) {
        cvt_f32_vec_to_bf16(src + (size_t)c * (size_t)ld_src,
                            dst + (size_t)c * (size_t)ld_dst, rows);
    }
#else
    cvt_bf16_ctx_t ctx = {rows, cols, ld_src, ld_dst, src, dst};
    (void)mxp_run_pthreads(nt, cvt_bf16_plan_fn, &ctx);
#endif
}

#endif

static inline void cvt_f64_vec_to_f32(const double *src, float *dst, int n, double sc) {
    int i = 0;
#ifdef __AVX512F__
    if (sc == 1.0) {
        for (; i + 16 <= n; i += 16) {
            __m512d d0 = _mm512_loadu_pd(src + i);
            __m512d d1 = _mm512_loadu_pd(src + i + 8);
            _mm256_storeu_ps(dst + i,     _mm512_cvtpd_ps(d0));
            _mm256_storeu_ps(dst + i + 8, _mm512_cvtpd_ps(d1));
        }
        for (; i + 8 <= n; i += 8) {
            _mm256_storeu_ps(dst + i, _mm512_cvtpd_ps(_mm512_loadu_pd(src + i)));
        }
    } else {
        __m512d vsc = _mm512_set1_pd(sc);
        for (; i + 16 <= n; i += 16) {
            __m512d d0 = _mm512_mul_pd(_mm512_loadu_pd(src + i), vsc);
            __m512d d1 = _mm512_mul_pd(_mm512_loadu_pd(src + i + 8), vsc);
            _mm256_storeu_ps(dst + i,     _mm512_cvtpd_ps(d0));
            _mm256_storeu_ps(dst + i + 8, _mm512_cvtpd_ps(d1));
        }
        for (; i + 8 <= n; i += 8) {
            _mm256_storeu_ps(dst + i, _mm512_cvtpd_ps(_mm512_mul_pd(_mm512_loadu_pd(src + i), vsc)));
        }
    }
#endif
    if (sc == 1.0) {
        for (; i < n; ++i) dst[i] = (float)src[i];
    } else {
        for (; i < n; ++i) dst[i] = (float)(src[i] * sc);
    }
}

typedef struct {
    int mode; /* 0=f64->f32 gen, 1=f64->f32 lower, 2=f64->f64 gen, 3=f64->f64 lower */
    int N;
    int tid, nt, cpu_id;
    const double *src;
    int ld_src;
    void *dst;
    int ld_dst;
    double scale_factor;
    int scale_exp;
} copy_mat_job_t;

static inline void scale_copy_f64_vec(const double *src, double *dst, int n, int scale_exp) {
#if defined(__clang__)
#pragma clang fp contract(off) reassociate(off)
#endif
    if (scale_exp == 0) {
        if (dst != src) memcpy(dst, src, (size_t)n * sizeof(double));
        return;
    }
    if (scale_exp >= -1022 && scale_exp <= 1023) {
        double sc = ldexp(1.0, scale_exp);
        for (int i = 0; i < n; ++i) dst[i] = src[i] * sc;
        return;
    }
    int i = 0;
#ifdef __AVX512F__
    __m512d vexp = _mm512_set1_pd((double)scale_exp);
    for (; i + 8 <= n; i += 8) {
        _mm512_storeu_pd(dst + i, _mm512_scalef_pd(_mm512_loadu_pd(src + i), vexp));
    }
#endif
    if (scale_exp >= -2044 && scale_exp <= 2046) {
        int s1 = scale_exp / 2;
        int s2 = scale_exp - s1;
        double sc1 = ldexp(1.0, s1);
        double sc2 = ldexp(1.0, s2);
        for (; i < n; ++i) {
            double t = src[i] * sc1;
#if defined(__x86_64__) || defined(__i386__)
            __asm__ volatile("" : "+x"(t));
#elif defined(__aarch64__)
            __asm__ volatile("" : "+w"(t));
#elif defined(__GNUC__)
            __asm__ volatile("" : "+g"(t));
#endif
            dst[i] = t * sc2;
        }
        return;
    }
    for (; i < n; ++i) dst[i] = ldexp(src[i], scale_exp);
}

static void copy_mat_plan_fn(int tid, int nt, void *raw) {
    const copy_mat_job_t *j = raw;
    const int lower = j->mode & 1;
    /* Distribute triangular columns cyclically and full columns in contiguous runs. */
    int start = tid, end = j->N, step = nt;
    if (!lower) {
        int chunk = j->N / nt, rem = j->N % nt;
        start = tid * chunk + (tid < rem ? tid : rem);
        end = start + chunk + (tid < rem);
        step = 1;
    }
    for (int c = start; c < end; c += step) {
        const int first = lower ? c : 0;
        const double *src = j->src + (size_t)c * j->ld_src + first;
        size_t offset = (size_t)c * j->ld_dst + first;
        if (j->mode < 2) {
            cvt_f64_vec_to_f32(src, (float *)j->dst + offset, j->N - first, j->scale_factor);
        } else {
            scale_copy_f64_vec(src, (double *)j->dst + offset, j->N - first, j->scale_exp);
        }
    }
}

static void copy_matrix_parallel_ex(int mode, int N, const double *src, int ld_src,
                                    void *dst, int ld_dst, double scale_factor, int scale_exp,
                                    int nthreads, int no_omp,
                                    ozaki_amx_plan_t *plan0, ozaki_amx_plan_t *plan1) {
    int nt = nthreads;
    if (N < 512) nt = 1;
    if (nt > OZAKI_MAX_TOTAL_CPUS) nt = OZAKI_MAX_TOTAL_CPUS;
    if (nt > N) nt = N;
    if (nt < 1) nt = 1;

    copy_mat_job_t shared = {mode, N, 0, nt, -1, src, ld_src, dst, ld_dst, scale_factor, scale_exp};
#if OZAKI_MXP_USE_OPENMP
    if (!no_omp) {
        #pragma omp parallel num_threads(nt) if(nt > 1)
        { copy_mat_plan_fn(omp_get_thread_num(), omp_get_num_threads(), &shared); }
        return;
    }
#else
    (void)no_omp;
#endif
    if (nt > 1 && plan0 && mxp_run_on_plans(plan0, plan1, nt, copy_mat_plan_fn, &shared) > 0) return;
    (void)mxp_run_pthreads(nt, copy_mat_plan_fn, &shared);
}

#if OZAKI_MXP_ENABLE_MKL
static void copy_matrix_parallel(int mode, int N, const double *src, int ld_src,
                                 void *dst, int ld_dst, double scale_factor, int nthreads) {
    copy_matrix_parallel_ex(mode, N, src, ld_src, dst, ld_dst, scale_factor, 0, nthreads, 0, NULL, NULL);
}
#endif

/* ============================================================================
 * 3. Branchless AVX-512 64-Thread Preflight Scan & True FP64 Netlib HPL Error
 * ============================================================================ */

/* Normalized exponent-separated FP64 value (m == 0.0 with e == 0, non-finite m,
 * or |m| in [0.5, 1.0) via frexp so value == m * 2^e across 64-bit & 80-bit long double). */
typedef struct {
    double m;
    int    e;
} mxp_scaled_f64_t;

static inline mxp_scaled_f64_t mxp_scaled_from_f64(double x) {
    if (!isfinite(x)) return (mxp_scaled_f64_t){ x, 0 };
    if (x == 0.0) return (mxp_scaled_f64_t){ 0.0, 0 };
    int e = 0;
    double m = frexp(x, &e);
    return (mxp_scaled_f64_t){ m, e };
}

static inline mxp_scaled_f64_t mxp_scaled_from_ld(long double x) {
    if (!isfinite(x)) {
        return (mxp_scaled_f64_t){ isinf(x) ? (x < 0.0L ? -INFINITY : INFINITY) : NAN, 0 };
    }
    if (x == 0.0L) return (mxp_scaled_f64_t){ 0.0, 0 };
    int e = 0;
    long double ml = frexpl(x, &e);
    int de = 0;
    double dm = frexp((double)ml, &de);
    return (mxp_scaled_f64_t){ dm, e + de };
}

static inline int mxp_scaled_ilogb(mxp_scaled_f64_t v) {
    return v.e - 1;
}

static inline mxp_scaled_f64_t mxp_scaled_mul(mxp_scaled_f64_t a, mxp_scaled_f64_t b) {
#if defined(__clang__)
#pragma clang fp contract(off) reassociate(off)
#endif
    if (!isfinite(a.m) || !isfinite(b.m)) return (mxp_scaled_f64_t){ INFINITY, 0 };
    if (a.m == 0.0 || b.m == 0.0) return (mxp_scaled_f64_t){ 0.0, 0 };
    int dp = 0;
    double mp = frexp(a.m * b.m, &dp);
    return (mxp_scaled_f64_t){ mp, a.e + b.e + dp };
}

static inline mxp_scaled_f64_t mxp_scaled_add_nonneg(mxp_scaled_f64_t a, mxp_scaled_f64_t b) {
#if defined(__clang__)
#pragma clang fp contract(off) reassociate(off)
#endif
    if (!isfinite(a.m) || !isfinite(b.m)) return (mxp_scaled_f64_t){ INFINITY, 0 };
    if (a.m <= 0.0) return b;
    if (b.m <= 0.0) return a;
    if (a.e < b.e) {
        mxp_scaled_f64_t tmp = a;
        a = b;
        b = tmp;
    }
    int diff = a.e - b.e;
    int sh = (diff > 100) ? 100 : diff;
    int ds = 0;
    double ms = frexp(a.m + ldexp(b.m, -sh), &ds);
    return (mxp_scaled_f64_t){ ms, a.e + ds };
}

static inline mxp_scaled_f64_t mxp_scaled_mag(mxp_scaled_f64_t norm_A, double norm_x, double norm_b) {
    if (!isfinite(norm_A.m) || !isfinite(norm_x) || !isfinite(norm_b)) {
        return (mxp_scaled_f64_t){ INFINITY, 0 };
    }
    mxp_scaled_f64_t prod = mxp_scaled_mul(norm_A, mxp_scaled_from_f64(norm_x));
    return mxp_scaled_add_nonneg(prod, mxp_scaled_from_f64(norm_b));
}

static inline int mxp_scaled_lt_pos_f64(mxp_scaled_f64_t a, double b) {
    if (a.m <= 0.0) return 1;
    int eb = 0;
    double mb = frexp(b, &eb);
    if (a.e != eb) return a.e < eb;
    return a.m < mb;
}

static inline int mxp_try_f64_to_safe_f32(double v, float *out_f) {
    uint64_t u = 0;
    memcpy(&u, &v, sizeof(u));
    uint64_t au = u & UINT64_C(0x7FFFFFFFFFFFFFFF);
    /* Exact NaN-safe ordered IEEE-754 check: v == +-0.0 || (|v| >= FLT_MIN && |v| <= 1e12) */
    if (au == 0u ||
        (au >= UINT64_C(0x3810000000000000) && au <= UINT64_C(0x426D1A94A2000000))) {
#if defined(__x86_64__) || defined(__i386__)
        __asm__ volatile("" : "+x"(v));
#elif defined(__aarch64__)
        __asm__ volatile("" : "+w"(v));
#elif defined(__GNUC__)
        __asm__ volatile("" : "+g"(v));
#endif
        *out_f = (float)v;
        return 1;
    }
    return 0;
}

typedef struct {
    int              has_nonfinite;
    int              f32_aborted;
    mxp_scaled_f64_t norm_A_inf;
    double           max_abs;
    double           min_nz_abs;
    double           min_diag;
    double           max_diag;
    int              range_bits;
    int              scale_exp;   /* power-of-2 equilibration shift for Stage 1 FP32/BF16 */
} mxp_preflight_t;

typedef struct {
    int is_sym_lower;
    int copy_mode; /* 0=scan only, 1=scan+copy f32 (scale=1.0), 2=scan+copy f64 */
    int N;
    int tid, nt, cpu_id;
    const double *A;
    int lda;
    void *dst;
    int ld_dst;
    double *row_sum;
    double max_abs;
    double min_nz;
    double min_diag;
    double max_diag;
    int has_nf;
    int f32_aborted;
} preflight_job_t;

#if defined(__AVX512F__) && defined(__AVX512DQ__)
static inline void preflight_copy8_avx512(__m512d v, __m512d av, float **dst_f32, float **df_col,
                                          double *dd_col, int i, int *f32_aborted,
                                          __m512i v_zero_i, __m512i v_f32_min_u, __m512i v_f32_max_u) {
    if (*df_col) {
        __m512i avi = _mm512_castpd_si512(av);
        __mmask8 zero_m = _mm512_cmpeq_epi64_mask(avi, v_zero_i);
        __mmask8 in_rng = (__mmask8)(_mm512_cmpge_epu64_mask(avi, v_f32_min_u) &
                                     _mm512_cmple_epu64_mask(avi, v_f32_max_u));
        if (((__mmask8)(zero_m | in_rng)) == 0xFFu) {
            __m512d vsafe = v;
#if defined(__x86_64__) || defined(__i386__)
            __asm__ volatile("" : "+v"(vsafe));
#endif
            _mm256_storeu_ps(*df_col + i, _mm512_cvtpd_ps(vsafe));
        } else {
            *f32_aborted = 1;
            *dst_f32 = NULL;
            *df_col = NULL;
        }
    } else if (dd_col) {
        _mm512_storeu_pd(dd_col + i, v);
    }
}
#endif

static inline void preflight_copy1_scalar(double v, float **dst_f32, float **df_col,
                                          double *dd_col, int i, int *f32_aborted) {
    if (*df_col) {
        if (!mxp_try_f64_to_safe_f32(v, &(*df_col)[i])) {
            *f32_aborted = 1;
            *dst_f32 = NULL;
            *df_col = NULL;
        }
    } else if (dd_col) {
        dd_col[i] = v;
    }
}

static void *preflight_worker(void *raw) {
    preflight_job_t *job = (preflight_job_t *)raw;
    const int N = job->N, lda = job->lda, ld_dst = job->ld_dst;
    const int copy_mode = job->copy_mode, tid = job->tid, nt = job->nt;
    double *rs = job->row_sum;
    float  *dst_f32 = (copy_mode == 1) ? (float *)job->dst : NULL;
    double *dst_f64 = (copy_mode == 2) ? (double *)job->dst : NULL;
    double max_abs = 0.0, min_nz = INFINITY, min_diag = INFINITY, max_diag = -INFINITY;
    int has_nf = 0, f32_aborted = 0;
    const double rs_cap = (N > 1) ? (0x1p+1022 / (double)N) : DBL_MAX;

#if defined(__AVX512F__) && defined(__AVX512DQ__)
    const __m512d v_sign_mask = _mm512_set1_pd(-0.0);
    const __m512d v_zero      = _mm512_setzero_pd();
    const __m512d v_rs_cap    = _mm512_set1_pd(rs_cap);
    const __m512i v_zero_i    = _mm512_setzero_si512();
    const __m512i v_f32_min_u = _mm512_set1_epi64((long long)UINT64_C(0x3810000000000000));
    const __m512i v_f32_max_u = _mm512_set1_epi64((long long)UINT64_C(0x426D1A94A2000000));
    __m512d v_max = _mm512_setzero_pd();
    __m512d v_min = _mm512_set1_pd(INFINITY);
    __mmask8 nf_any = 0;
#endif

    if (!job->is_sym_lower) {
        int chunk = N / nt, rem = N % nt;
        int c0 = tid * chunk + (tid < rem ? tid : rem);
        int c1 = c0 + chunk + (tid < rem ? 1 : 0);
        for (int j = c0; j < c1; ++j) {
            const double *col = job->A + (size_t)j * (size_t)lda;
            float  *df_col = dst_f32 ? (dst_f32 + (size_t)j * (size_t)ld_dst) : NULL;
            double *dd_col = dst_f64 ? (dst_f64 + (size_t)j * (size_t)ld_dst) : NULL;
            int i = 0;
#if defined(__AVX512F__) && defined(__AVX512DQ__)
            for (; i + 8 <= N; i += 8) {
                __m512d v = _mm512_loadu_pd(col + i);
                __mmask8 nf = _mm512_fpclass_pd_mask(v, 0x99);
                nf_any |= nf;
                __mmask8 fin = (__mmask8)(~nf);
                __m512d av = _mm512_andnot_pd(v_sign_mask, v);
                preflight_copy8_avx512(v, av, &dst_f32, &df_col, dd_col, i, &f32_aborted,
                                       v_zero_i, v_f32_min_u, v_f32_max_u);
                __m512d av_fin = _mm512_maskz_mov_pd(fin, av);
                _mm512_storeu_pd(rs + i, _mm512_add_pd(_mm512_loadu_pd(rs + i),
                                                       _mm512_min_pd(av_fin, v_rs_cap)));
                v_max = _mm512_mask_max_pd(v_max, fin, v_max, av);
                v_min = _mm512_mask_min_pd(v_min, (__mmask8)(fin & _mm512_cmp_pd_mask(av, v_zero, _CMP_GT_OQ)),
                                           v_min, av);
            }
#endif
            for (; i < N; ++i) {
                double v = col[i];
                preflight_copy1_scalar(v, &dst_f32, &df_col, dd_col, i, &f32_aborted);
                if (!isfinite(v)) { has_nf = 1; continue; }
                double av = fabs(v);
                rs[i] += (av < rs_cap) ? av : rs_cap;
                if (av > max_abs) max_abs = av;
                if (av > 0.0 && av < min_nz) min_nz = av;
            }
        }
    } else {
        /* STRICTLY reads lower triangle (i >= j) ONLY; fused copy skips upper-triangle memset! */
        for (int j = tid; j < N; j += nt) {
            const double *col = job->A + (size_t)j * (size_t)lda;
            float  *df_col = dst_f32 ? (dst_f32 + (size_t)j * (size_t)ld_dst) : NULL;
            double *dd_col = dst_f64 ? (dst_f64 + (size_t)j * (size_t)ld_dst) : NULL;
            double d = col[j];
            preflight_copy1_scalar(d, &dst_f32, &df_col, dd_col, j, &f32_aborted);
            if (!isfinite(d)) {
                has_nf = 1;
            } else {
                if (d < min_diag) min_diag = d;
                if (d > max_diag) max_diag = d;
                double ad = fabs(d);
                rs[j] += (ad < rs_cap) ? ad : rs_cap;
                if (ad > max_abs) max_abs = ad;
                if (ad > 0.0 && ad < min_nz) min_nz = ad;
            }
            double col_acc = 0.0;
            int i = j + 1;
#if defined(__AVX512F__) && defined(__AVX512DQ__)
            __m512d v_col_sum = _mm512_setzero_pd();
            for (; i + 8 <= N; i += 8) {
                __m512d v = _mm512_loadu_pd(col + i);
                __mmask8 nf = _mm512_fpclass_pd_mask(v, 0x99);
                nf_any |= nf;
                __mmask8 fin = (__mmask8)(~nf);
                __m512d av = _mm512_andnot_pd(v_sign_mask, v);
                preflight_copy8_avx512(v, av, &dst_f32, &df_col, dd_col, i, &f32_aborted,
                                       v_zero_i, v_f32_min_u, v_f32_max_u);
                __m512d av_rs = _mm512_min_pd(_mm512_maskz_mov_pd(fin, av), v_rs_cap);
                _mm512_storeu_pd(rs + i, _mm512_add_pd(_mm512_loadu_pd(rs + i), av_rs));
                v_col_sum = _mm512_add_pd(v_col_sum, av_rs);
                v_max = _mm512_mask_max_pd(v_max, fin, v_max, av);
                v_min = _mm512_mask_min_pd(v_min, (__mmask8)(fin & _mm512_cmp_pd_mask(av, v_zero, _CMP_GT_OQ)),
                                           v_min, av);
            }
            col_acc += _mm512_reduce_add_pd(v_col_sum);
#endif
            for (; i < N; ++i) {
                double v = col[i];
                preflight_copy1_scalar(v, &dst_f32, &df_col, dd_col, i, &f32_aborted);
                if (!isfinite(v)) { has_nf = 1; continue; }
                double av = fabs(v);
                double av_rs = (av < rs_cap) ? av : rs_cap;
                rs[i] += av_rs;
                col_acc += av_rs;
                if (av > max_abs) max_abs = av;
                if (av > 0.0 && av < min_nz) min_nz = av;
            }
            rs[j] += col_acc;
        }
    }

#if defined(__AVX512F__) && defined(__AVX512DQ__)
    if (nf_any) has_nf = 1;
    double vmax_s = _mm512_reduce_max_pd(v_max);
    double vmin_s = _mm512_reduce_min_pd(v_min);
    if (vmax_s > max_abs) max_abs = vmax_s;
    if (vmin_s < min_nz)  min_nz  = vmin_s;
#endif

    job->max_abs = max_abs;
    job->min_nz = min_nz;
    job->min_diag = min_diag;
    job->max_diag = max_diag;
    job->has_nf = has_nf;
    job->f32_aborted = f32_aborted;
    return NULL;
}

typedef struct {
    preflight_job_t *jobs;
} preflight_plan_ctx_t;

static void preflight_plan_fn(int tid, int nt, void *raw) {
    preflight_plan_ctx_t *pc = (preflight_plan_ctx_t *)raw;
    pc->jobs[tid].nt = nt;
    (void)preflight_worker(&pc->jobs[tid]);
}

typedef struct {
    int N;
    int used_nt;
    const double *rs_all;
    long double part_max[OZAKI_MAX_TOTAL_CPUS];
} preflight_norm_ctx_t;

static void preflight_norm_fn(int tid, int nt, void *raw) {
    preflight_norm_ctx_t *nc = (preflight_norm_ctx_t *)raw;
    int chunk = nc->N / nt, rem = nc->N % nt;
    int i0 = tid * chunk + (tid < rem ? tid : rem);
    int i1 = i0 + chunk + (tid < rem ? 1 : 0);
    long double m = 0.0L;
    for (int i = i0; i < i1; ++i) {
        long double s = 0.0L;
        for (int t = 0; t < nc->used_nt; ++t) {
            s += (long double)nc->rs_all[(size_t)t * (size_t)nc->N + (size_t)i];
        }
        if (s > m) m = s;
    }
    nc->part_max[tid] = m;
}

static mxp_scaled_f64_t scaled_norm_inf_f64(int is_sym_lower, int N, const double *A, int lda) {
#if defined(__clang__)
#pragma clang fp contract(off) reassociate(off)
#endif
    const int shift = 512;
    const double inv = ldexp(1.0, -shift);
    double *rs = (double *)calloc((size_t)N, sizeof(double));
    if (!rs) return (mxp_scaled_f64_t){ INFINITY, 0 };
    if (!is_sym_lower) {
        for (int j = 0; j < N; ++j) {
            const double *col = A + (size_t)j * (size_t)lda;
            for (int i = 0; i < N; ++i) rs[i] += fabs(col[i]) * inv;
        }
    } else {
        for (int j = 0; j < N; ++j) {
            const double *col = A + (size_t)j * (size_t)lda;
            rs[j] += fabs(col[j]) * inv;
            double col_acc = 0.0;
            for (int i = j + 1; i < N; ++i) {
                double av = fabs(col[i]) * inv;
                rs[i] += av;
                col_acc += av;
            }
            rs[j] += col_acc;
        }
    }
    double m = 0.0;
    for (int i = 0; i < N; ++i) {
        if (rs[i] > m) m = rs[i];
    }
    free(rs);
    if (!isfinite(m) || m <= 0.0) return mxp_scaled_from_f64(m);
    int em = 0;
    double fm = frexp(m, &em);
    return (mxp_scaled_f64_t){ fm, em + shift };
}

static int preflight_scan_impl_ex(int is_sym_lower, int N, const double *A, int lda,
                                  int nthreads, mxp_preflight_t *out,
                                  int copy_mode, void *dst, int ld_dst,
                                  int no_omp, ozaki_amx_plan_t *plan0, ozaki_amx_plan_t *plan1) {
    memset(out, 0, sizeof(*out));
    int nt = nthreads;
    if (N < 512) nt = 1;
    if (nt > OZAKI_MAX_TOTAL_CPUS) nt = OZAKI_MAX_TOTAL_CPUS;
    if (nt > N) nt = N;
    if (nt < 1) nt = 1;

    int use_omp_pf = 0;
#if OZAKI_MXP_USE_OPENMP
    use_omp_pf = (!no_omp);
#else
    (void)no_omp;
#endif

    int use_plan_pf = 0;
    if (!use_omp_pf && nt > 1 && plan0 != NULL) {
        int p_nt = mxp_plan_calc_workers(plan0, plan1, nt, NULL, NULL);
        if (p_nt > 0) {
            nt = p_nt;
            use_plan_pf = 1;
        }
    }

    double *rs_all = (double *)calloc((size_t)nt * (size_t)N, sizeof(double));
    if (!rs_all) return -1;

    preflight_job_t jobs[OZAKI_MAX_TOTAL_CPUS];
    for (int t = 0; t < nt; ++t) {
        jobs[t] = (preflight_job_t){
            is_sym_lower, dst ? copy_mode : 0, N, t, nt, -1, A, lda, dst, ld_dst,
            rs_all + (size_t)t * (size_t)N, 0.0, INFINITY, INFINITY, -INFINITY, 0, 0
        };
    }

    preflight_plan_ctx_t pc = {jobs};
    int used_nt = 1;
    if (nt <= 1) {
        preflight_worker(&jobs[0]);
#if OZAKI_MXP_USE_OPENMP
    } else if (use_omp_pf) {
        int actual_team = 1;
        #pragma omp parallel num_threads(nt)
        {
            int t = omp_get_thread_num(), team = omp_get_num_threads();
            int eff = (team < nt) ? team : nt;
            if (t == 0) actual_team = eff;
            if (t < eff) {
                jobs[t].nt = eff;
                preflight_worker(&jobs[t]);
            }
        }
        used_nt = actual_team;
#endif
    } else if (use_plan_pf) {
        int got = mxp_run_on_plans(plan0, plan1, nt, preflight_plan_fn, &pc);
        if (got > 0) {
            used_nt = got;
        } else {
            use_plan_pf = 0;
            used_nt = mxp_run_pthreads(nt, preflight_plan_fn, &pc);
        }
    } else {
        used_nt = mxp_run_pthreads(nt, preflight_plan_fn, &pc);
    }

    double max_abs = 0.0, min_nz = INFINITY, min_diag = INFINITY, max_diag = -INFINITY;
    int has_nf = 0, f32_aborted = 0;
    for (int t = 0; t < used_nt; ++t) {
        if (jobs[t].has_nf) has_nf = 1;
        if (jobs[t].f32_aborted) f32_aborted = 1;
        if (jobs[t].max_abs > max_abs) max_abs = jobs[t].max_abs;
        if (jobs[t].min_nz < min_nz) min_nz = jobs[t].min_nz;
        if (jobs[t].min_diag < min_diag) min_diag = jobs[t].min_diag;
        if (jobs[t].max_diag > max_diag) max_diag = jobs[t].max_diag;
    }

    preflight_norm_ctx_t nc = {N, used_nt, rs_all, {0}};
    int norm_nt = 1;
#if OZAKI_MXP_USE_OPENMP
    if (use_omp_pf && used_nt > 1 && N >= 2048) {
        #pragma omp parallel num_threads(used_nt)
        {
            int t = omp_get_thread_num(), team = omp_get_num_threads();
            int eff = (team < used_nt) ? team : used_nt;
            if (t == 0) norm_nt = eff;
            if (t < eff) preflight_norm_fn(t, eff, &nc);
        }
    } else
#endif
    if (use_plan_pf && used_nt > 1 && N >= 2048) {
        int got = mxp_run_on_plans(plan0, plan1, used_nt, preflight_norm_fn, &nc);
        if (got > 0) norm_nt = got;
        else preflight_norm_fn(0, 1, &nc);
    } else {
        preflight_norm_fn(0, 1, &nc);
    }
    long double norm_inf = 0.0L;
    for (int t = 0; t < norm_nt; ++t) {
        if (nc.part_max[t] > norm_inf) norm_inf = nc.part_max[t];
    }
    free(rs_all);
    const double rs_cap = (N > 1) ? (0x1p+1022 / (double)N) : DBL_MAX;
    mxp_scaled_f64_t norm_A_scaled;
    if (!has_nf && max_abs > 0.0 && (!isfinite(norm_inf) || (N > 1 && max_abs >= rs_cap))) {
        norm_A_scaled = scaled_norm_inf_f64(is_sym_lower, N, A, lda);
    } else {
        norm_A_scaled = mxp_scaled_from_ld(norm_inf);
    }

    out->has_nonfinite = has_nf;
    out->f32_aborted = f32_aborted;
    out->norm_A_inf = norm_A_scaled;
    out->max_abs = max_abs;
    out->min_nz_abs = isfinite(min_nz) ? min_nz : 0.0;
    out->min_diag = isfinite(min_diag) ? min_diag : 0.0;
    out->max_diag = isfinite(max_diag) ? max_diag : 0.0;
    if (!has_nf && max_abs > 0.0 && out->min_nz_abs > 0.0) {
        out->range_bits = ilogb(max_abs) - ilogb(out->min_nz_abs);
    }
    if (!has_nf && max_abs > 0.0 && (max_abs > 1e12 || max_abs < 1e-12)) {
        int se = -ilogb(max_abs);
        if (se < -1022) se = -1022;
        if (se > 1022) se = 1022;
        out->scale_exp = se;
    }
    return 0;
}

static double vec_inf_norm(int N, const double *v, int *has_nonfinite) {
    __m512d largest = _mm512_setzero_pd();
    __mmask8 bad = 0;
    int i = 0;
    for (; i <= N - 8; i += 8) {
        __m512d ax = _mm512_abs_pd(_mm512_loadu_pd(v + i));
        __mmask8 nf = _mm512_fpclass_pd_mask(ax, 0x99);
        bad |= nf;
        largest = _mm512_mask_max_pd(largest, (__mmask8)~nf, largest, ax);
    }
    double m = _mm512_reduce_max_pd(largest);
    int nf = bad != 0;
    for (; i < N; ++i) {
        double x = v[i];
        if (!isfinite(x)) {
            nf = 1;
        } else {
            double ax = fabs(x);
            if (ax > m) m = ax;
        }
    }
    if (has_nonfinite) *has_nonfinite = nf;
    return m;
}

static double vec_abs_range(int N, const double *v, double *out_min_nz, int *has_nonfinite) {
    double vmax = 0.0, vmin = INFINITY;
    int nf = 0;
    for (int i = 0; i < N; ++i) {
        double x = v[i];
        if (!isfinite(x)) {
            nf = 1;
        } else {
            double ax = fabs(x);
            if (ax > vmax) vmax = ax;
            if (ax > 0.0 && ax < vmin) vmin = ax;
        }
    }
    if (out_min_nz) *out_min_nz = isfinite(vmin) ? vmin : 0.0;
    if (has_nonfinite) *has_nonfinite = nf;
    return vmax;
}

static void mxp_backoff_res_shift(int n, double *r, int *shift) {
    if (!shift || *shift <= 0) return;
    int nf = 0;
    double rmin = 0.0;
    double rmax = vec_abs_range(n, r, &rmin, &nf);
    if (!nf && rmax >= 1.0 && rmin > 0.0) {
        int adj = min_int(*shift, ilogb(rmax) + 1);
        int er_min = ilogb(rmin);
        int max_safe = (er_min < -1022) ? 0 : (er_min + 1022);
        if (adj > max_safe) adj = max_safe;
        if (adj > 0) {
            for (int i = 0; i < n; ++i) r[i] = ldexp(r[i], -adj);
            *shift -= adj;
        }
    }
}

static double hpl_ratio_from_scaled_norms(int N, mxp_scaled_f64_t norm_A, double norm_x,
                                          double norm_b, double norm_r, int r_exp) {
#if defined(__clang__)
#pragma clang fp contract(off) reassociate(off)
#endif
    if (!isfinite(norm_r) || !isfinite(norm_x) || !isfinite(norm_A.m) || !isfinite(norm_b)) return INFINITY;
    mxp_scaled_f64_t mag = mxp_scaled_mag(norm_A, norm_x, norm_b);
    if (!(mag.m > 0.0)) return (norm_r == 0.0) ? 0.0 : INFINITY;
    if (norm_r == 0.0) return 0.0;
    int er = 0;
    double mr = frexp(norm_r, &er);
    double denom_m = mag.m * (double)N;
    double q = mr / denom_m;
    /* eps = 0.5 * DBL_EPSILON = 2^-53 */
    long long q_exp = (long long)er + (long long)r_exp - ((long long)mag.e - 53LL);
    int q_e = (q_exp > 2048) ? 2048 : (q_exp < -2048 ? -2048 : (int)q_exp);
    return ldexp(q, q_e);
}

static double hpl_ratio_from_norms(int N, mxp_scaled_f64_t norm_A, double norm_x, double norm_b, double norm_r) {
    return hpl_ratio_from_scaled_norms(N, norm_A, norm_x, norm_b, norm_r, 0);
}

static double mxp_ddot(int use_native, int N, const double *x, const double *y) {
#if OZAKI_MXP_ENABLE_MKL
    if (!use_native) {
        mxp_record_tier3_mkl();
        return cblas_ddot(N, x, 1, y, 1);
    }
#else
    (void)use_native;
#endif
    __m512d s0 = _mm512_setzero_pd(), s1 = _mm512_setzero_pd();
    __m512d s2 = _mm512_setzero_pd(), s3 = _mm512_setzero_pd();
    int i = 0;
    for (; i + 32 <= N; i += 32) {
        s0 = _mm512_fmadd_pd(_mm512_loadu_pd(x + i),      _mm512_loadu_pd(y + i),      s0);
        s1 = _mm512_fmadd_pd(_mm512_loadu_pd(x + i + 8),  _mm512_loadu_pd(y + i + 8),  s1);
        s2 = _mm512_fmadd_pd(_mm512_loadu_pd(x + i + 16), _mm512_loadu_pd(y + i + 16), s2);
        s3 = _mm512_fmadd_pd(_mm512_loadu_pd(x + i + 24), _mm512_loadu_pd(y + i + 24), s3);
    }
    for (; i + 8 <= N; i += 8) {
        s0 = _mm512_fmadd_pd(_mm512_loadu_pd(x + i), _mm512_loadu_pd(y + i), s0);
    }
    double sum = _mm512_reduce_add_pd(_mm512_add_pd(_mm512_add_pd(s0, s1), _mm512_add_pd(s2, s3)));
    for (; i < N; ++i) sum += x[i] * y[i];
    return sum;
}

static void mxp_daxpy(int use_native, int N, double alpha, const double *x, double *y) {
#if OZAKI_MXP_ENABLE_MKL
    if (!use_native) {
        mxp_record_tier3_mkl();
        cblas_daxpy(N, alpha, x, 1, y, 1);
        return;
    }
#else
    (void)use_native;
#endif
    if (alpha == 0.0 || N <= 0) return;
    __m512d va = _mm512_set1_pd(alpha);
    int i = 0;
    for (; i + 32 <= N; i += 32) {
        _mm512_storeu_pd(y + i,      _mm512_fmadd_pd(va, _mm512_loadu_pd(x + i),      _mm512_loadu_pd(y + i)));
        _mm512_storeu_pd(y + i + 8,  _mm512_fmadd_pd(va, _mm512_loadu_pd(x + i + 8),  _mm512_loadu_pd(y + i + 8)));
        _mm512_storeu_pd(y + i + 16, _mm512_fmadd_pd(va, _mm512_loadu_pd(x + i + 16), _mm512_loadu_pd(y + i + 16)));
        _mm512_storeu_pd(y + i + 24, _mm512_fmadd_pd(va, _mm512_loadu_pd(x + i + 24), _mm512_loadu_pd(y + i + 24)));
    }
    for (; i + 8 <= N; i += 8) {
        _mm512_storeu_pd(y + i, _mm512_fmadd_pd(va, _mm512_loadu_pd(x + i), _mm512_loadu_pd(y + i)));
    }
    for (; i < N; ++i) y[i] += alpha * x[i];
}

static double mxp_dnrm2(int use_native, int N, const double *x) {
#if defined(__clang__)
#pragma clang fp contract(off) reassociate(off)
#endif
#if !OZAKI_MXP_ENABLE_MKL
    (void)use_native;
#endif
    if (N <= 0) return 0.0;
    int nf = 0;
    double max_abs = vec_inf_norm(N, x, &nf);
    if (nf) {
        for (int i = 0; i < N; ++i) {
            if (isnan(x[i])) return NAN;
        }
        return INFINITY;
    }
    if (max_abs == 0.0) return 0.0;

    int in_mid = (max_abs >= 1e-150 && max_abs <= 1e150);
#if OZAKI_MXP_ENABLE_MKL
    if (!use_native && in_mid) {
        mxp_record_tier3_mkl();
        return cblas_dnrm2(N, x, 1);
    }
#endif

    if (in_mid) {
        double safe_ma = in_mid ? max_abs : 1.0;
#if defined(__x86_64__) || defined(__i386__)
        __asm__ volatile("" : "+x"(safe_ma));
#elif defined(__aarch64__)
        __asm__ volatile("" : "+w"(safe_ma));
#elif defined(__GNUC__)
        __asm__ volatile("" : "+g"(safe_ma));
#endif
        double inv = 1.0 / safe_ma;
        __m512d vinv = _mm512_set1_pd(inv);
        __m512d s0 = _mm512_setzero_pd(), s1 = _mm512_setzero_pd();
        __m512d s2 = _mm512_setzero_pd(), s3 = _mm512_setzero_pd();
        int i = 0;
        for (; i + 32 <= N; i += 32) {
            __m512d x0 = _mm512_mul_pd(_mm512_loadu_pd(x + i),      vinv);
            __m512d x1 = _mm512_mul_pd(_mm512_loadu_pd(x + i + 8),  vinv);
            __m512d x2 = _mm512_mul_pd(_mm512_loadu_pd(x + i + 16), vinv);
            __m512d x3 = _mm512_mul_pd(_mm512_loadu_pd(x + i + 24), vinv);
            s0 = _mm512_fmadd_pd(x0, x0, s0);
            s1 = _mm512_fmadd_pd(x1, x1, s1);
            s2 = _mm512_fmadd_pd(x2, x2, s2);
            s3 = _mm512_fmadd_pd(x3, x3, s3);
        }
        for (; i + 8 <= N; i += 8) {
            __m512d x0 = _mm512_mul_pd(_mm512_loadu_pd(x + i), vinv);
            s0 = _mm512_fmadd_pd(x0, x0, s0);
        }
        double sum = _mm512_reduce_add_pd(_mm512_add_pd(_mm512_add_pd(s0, s1), _mm512_add_pd(s2, s3)));
        for (; i < N; ++i) {
            double t = x[i] * inv;
            sum += t * t;
        }
        return max_abs * sqrt(sum);
    }

    /* Full IEEE-754 exponent-range scaling for subnormals or extreme values */
    int e = ilogb(max_abs);
    double sum = 0.0;
    for (int i = 0; i < N; ++i) {
        double t = ldexp(x[i], -e);
        sum += t * t;
    }
    return ldexp(sqrt(sum), e);
}

/* Conversion and packed residual panels are kernel scratch. A bounded
 * solver charges exactly what it uses and releases it before the next BLAS call. */
static int mxp_pack_acquire(mxp_buf_t *buf, size_t bytes, int required) {
    if (!ozaki_solver_bounded_internal()) return mxp_buf_acquire(1, buf, bytes, required);
    int charge = required ? ozaki_solver_charge_internal(bytes) : ozaki_solver_try_charge_internal(bytes);
    if (charge < 0) return -1;
    buf->ptr = aligned_alloc(64, bytes);
    if (!buf->ptr) { ozaki_solver_uncharge_internal(bytes); return -1; }
    buf->usable_bytes = bytes;
    return 0;
}

static void mxp_pack_release(mxp_buf_t *buf) {
    if (!ozaki_solver_bounded_internal()) { mxp_buf_release(1, buf); return; }
    free(buf->ptr);
    ozaki_solver_uncharge_internal(buf->usable_bytes);
}

/* Use the same compensated b - A*x in the checker and in refinement.
 * Rechecking a rounded A*x with the same reduction can hide its own error. */
static const double mxp_default_target = 0.01;

typedef struct {
    int sym, n, nc, lda, ldx, ldb;
    const double *A, *X, *B;
    const int *active;
    double *R;
} mxp_residual_t;

#if defined(__clang__)
#pragma float_control(precise, on, push)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC optimize ("no-fast-math","fp-contract=off")
#endif

/* TwoSum(h,-p) plus the FMA product remainder. Keep the rounded product
 * separate from the subtraction, even when the rest of the TU uses FMA. */
static inline void mxp_sub_product(__m512d *h, __m512d *l, __m512d a, __m512d x) {
#if defined(__clang__)
#pragma clang fp contract(off) reassociate(off)
#endif
    __m512d p = _mm512_mul_pd(a, x);
    __m512d s = *h - p, z = s - *h;
    *l += ((*h - (s - z)) - (p + z)) + _mm512_fnmadd_pd(a, x, p);
    *h = s;
}

static inline __mmask8 mxp_lane_mask(size_t n) {
    return n >= 8 ? 255 : (1u << n) - 1;
}

static inline void mxp_twosum_scalar(double *h, double *l, double a) {
#if defined(__clang__)
#pragma clang fp contract(off) reassociate(off)
#endif
    double s = *h + a;
    double z = s - *h;
    *l += (*h - (s - z)) + (a - z);
    *h = s;
}

static void mxp_residual_rows(int tid, int nt, void *raw) {
#if defined(__clang__)
#pragma clang fp contract(off) reassociate(off)
#endif
    const mxp_residual_t *p = raw;
    enum { ROWS = 128 };
    const size_t n = p->n, blocks = (n + ROWS - 1) / ROWS;
    const size_t jobs = blocks * p->nc;
    for (size_t t = jobs * tid / nt; t < jobs * (tid + 1) / nt; ++t) {
        const size_t i0 = t % blocks * ROWS, c = t / blocks;
        const int m = n - i0 < ROWS ? (int)(n - i0) : ROWS;
        const double *x = p->X + c * p->ldx;
        size_t bc = p->active ? (size_t)p->active[c] : c;
        const double *b = p->B ? p->B + bc * p->ldb + i0 : NULL;
        double *r = p->R + c * n + i0;
        __m512d hi[ROWS/8], lo[ROWS/8] = {0};
        for (int i = 0; i < m; i += 8)
            hi[i/8] = b ? _mm512_maskz_loadu_pd(mxp_lane_mask(m - i), b + i) : _mm512_setzero_pd();
        const size_t end = p->sym ? i0 + m : n;
        for (size_t j = 0; j < end; ++j) {
            const double *a = p->A + j * p->lda + i0;
            const __m512d xv = _mm512_set1_pd(x[j]);
            int first = p->sym && j > i0 ? (int)(j - i0) : 0;
            for (int i = first & ~7; i < m; i += 8) {
                __mmask8 mask = mxp_lane_mask(m - i);
                if (i < first) mask &= 255u << (first - i);
                mxp_sub_product(&hi[i/8], &lo[i/8], _mm512_maskz_loadu_pd(mask, a + i), xv);
            }
        }
        if (!p->sym) {
            for (int i = 0; i < m; i += 8)
                _mm512_mask_storeu_pd(r + i, mxp_lane_mask(m - i), hi[i/8] + lo[i/8]);
            continue;
        }
        /* Only read the reflected entries from column i below the diagonal. */
        for (int i = 0; i < m; ++i) {
            const double *a = p->A + (i0 + i) * p->lda;
            __m512d h = _mm512_setzero_pd(), l = _mm512_setzero_pd();
            for (size_t j = i0 + i + 1; j < n; j += 8) {
                __mmask8 mask = mxp_lane_mask(n - j);
                mxp_sub_product(&h, &l, _mm512_maskz_loadu_pd(mask, a + j),
                                _mm512_maskz_loadu_pd(mask, x + j));
            }
#if LDBL_MAX_EXP > DBL_MAX_EXP
            long double sh = hi[i/8][i%8], sl = lo[i/8][i%8];
            for (int q = 0; q < 8; ++q) {
                long double a = h[q], s = sh + a, z = s - sh;
                sl += (sh - (s - z)) + (a - z) + (long double)l[q];
                sh = s;
            }
            r[i] = (double)(sh + sl);
#else
            double sh = hi[i/8][i%8], sl = lo[i/8][i%8];
            for (int q = 0; q < 8; ++q) mxp_twosum_scalar(&sh, &sl, h[q]);
            r[i] = sh + (sl + _mm512_reduce_add_pd(l));
#endif
        }
    }
}

/* Negative dot products in short FMA groups. Keep the TwoSum errors at
 * group boundaries. The row stripe stays local as it crosses RHS blocks. */
enum { RES_MR = 8, RES_V = 3, RES_MC = 64, RES_KC = 64, RES_NC = 12 };
typedef struct {
    __m512d hi[RES_NC][RES_MC], lo[RES_NC][RES_MC], x[RES_KC][RES_V];
    double ap[RES_MC/RES_MR][RES_KC][RES_MR];
} mxp_res_block_t;
typedef struct {
    mxp_residual_t p;
    int group;
    mxp_res_block_t *block;
} mxp_grouped_t;

static void mxp_residual_panel(int tid, int nt, void *raw) {
    const mxp_grouped_t *b = raw;
    const mxp_residual_t *p = &b->p;
    enum { MR = RES_MR, V = RES_V, MC = RES_MC, KC = RES_KC, NC = RES_NC };
    mxp_res_block_t *restrict ws = b->block + tid;
    __m512d (*hi)[MC] = ws->hi, (*lo)[MC] = ws->lo, (*x)[V] = ws->x;
    double (*ap)[KC][MR] = ws->ap;
    const size_t n = p->n, nc = p->nc, bands = (nc + 8*NC-1)/(8*NC);
    const __m512i ix = _mm512_mullo_epi64(_mm512_setr_epi64(0,1,2,3,4,5,6,7), _mm512_set1_epi64(p->ldx));
    size_t jobs = bands * ((n + MC-1)/MC);
    for (size_t pos = jobs * tid / nt; pos < jobs * (tid+1)/nt; ++pos) {
        size_t i0 = pos / bands * MC, c0 = pos % bands * 8*NC;
        size_t rows = n-i0 < MC ? n-i0 : MC, cols = nc-c0 < 8*NC ? nc-c0 : 8*NC;
        memset(hi, 0, sizeof(ws->hi));
        memset(lo, 0, sizeof(ws->lo));
        for (size_t c = 0; c < cols; ++c) {
            size_t orig = p->active ? (size_t)p->active[c0+c] : c0+c;
            for (size_t i = 0; i < rows; ++i) hi[c/8][i][c%8] = p->B[orig*p->ldb+i0+i];
        }
        for (size_t k0 = 0; k0 < n; k0 += KC) {
            const size_t nk = n-k0 < KC ? n-k0 : KC;
            for (size_t k = 0; k < nk; ++k) {
                size_t col=k0+k;
                for (size_t i = 0; i < MC; ++i) {
                    size_t row=i0+i;
                    ap[i/MR][k][i%MR] = i >= rows ? 0.0 :
                        p->A[p->sym && row < col ? row*p->lda+col : col*p->lda+row];
                }
            }
            for (size_t base = 0; base*8 < cols; base += V) {
                for (size_t k = 0; k < nk; ++k)
                    for (int v = 0; v < V; ++v) {
                        size_t c = (v+base)*8;
                        x[k][v] = c >= cols ? _mm512_setzero_pd() :
                            _mm512_mask_i64gather_pd(_mm512_setzero_pd(), mxp_lane_mask(cols-c),
                                                     ix, p->X+(c0+c)*p->ldx+k0+k, sizeof(double));
                    }
                for (size_t i = 0; i < rows; i += MR) {
                    for (size_t j = 0; j < nk; j += b->group) {
                        size_t last = j+b->group < nk ? j+b->group : nk;
                        __m512d part[MR][V] = {0};
                        for (size_t k = j; k < last; ++k) {
                            #if defined(__clang__)
                            #pragma unroll
                            #endif
                            for (int r = 0; r < MR; ++r)
                                for (int v = 0; v < V; ++v)
                                    part[r][v] = _mm512_fnmadd_pd(_mm512_set1_pd(ap[i/MR][k][r]),
                                                                 x[k][v], part[r][v]);
                        }
                        for (int r = 0; r < MR; ++r)
                            for (int v = 0; v < V; ++v) {
                                __m512d a=hi[base+v][i+r], s=a+part[r][v], z=s-a;
                                lo[base+v][i+r] += (a-(s-z)) + (part[r][v]-z);
                                hi[base+v][i+r] = s;
                            }
                    }
                }
            }
        }
        for (size_t c = 0; c < cols; ++c)
            for (size_t i = 0; i < rows; ++i)
                p->R[(c0+c)*n+i0+i] = hi[c/8][i][c%8] + lo[c/8][i][c%8];
    }
}


typedef struct {
    mxp_residual_t p;
    size_t mid;
    double *lo0, *hi1, *lo1;
} mxp_split64_t;

/* Dual-socket split-j compensated residual: half 0 owns j in [0, mid) (+ b),
 * half 1 owns j in [mid, n). For symmetric lower A, both lower-column and
 * reflected-row loops split at mid (exact 50/50 work, strictly lower reads). */
static void mxp_residual_split64_half(const mxp_split64_t *sp, int half_id, int ltid, int lnt) {
#if defined(__clang__)
#pragma clang fp contract(off) reassociate(off)
#endif
    const mxp_residual_t *p = &sp->p;
    enum { ROWS = 128 };
    const size_t n = p->n, blocks = (n + ROWS - 1) / ROWS;
    const size_t jobs = blocks * (size_t)p->nc;
    const size_t j_lo = half_id ? sp->mid : 0u;
    const size_t j_hi = half_id ? n : sp->mid;
    double *out_hi_base = half_id ? sp->hi1 : p->R;
    double *out_lo_base = half_id ? sp->lo1 : sp->lo0;

    for (size_t t = jobs * (size_t)ltid / (size_t)lnt;
         t < jobs * (size_t)(ltid + 1) / (size_t)lnt; ++t) {
        const size_t i0 = (t % blocks) * ROWS, c = t / blocks;
        const int m = n - i0 < ROWS ? (int)(n - i0) : ROWS;
        const double *x = p->X + c * p->ldx;
        size_t bc = p->active ? (size_t)p->active[c] : c;
        const double *b = (!half_id && p->B) ? p->B + bc * p->ldb + i0 : NULL;
        double *out_hi = out_hi_base + c * n + i0;
        double *out_lo = out_lo_base + c * n + i0;
        __m512d hi[ROWS/8], lo[ROWS/8] = {0};
        for (int i = 0; i < m; i += 8)
            hi[i/8] = b ? _mm512_maskz_loadu_pd(mxp_lane_mask(m - i), b + i) : _mm512_setzero_pd();
        const size_t end = p->sym ? ((i0 + (size_t)m < j_hi) ? (i0 + (size_t)m) : j_hi) : j_hi;
        for (size_t j = j_lo; j < end; ++j) {
            const double *a = p->A + j * p->lda + i0;
            const __m512d xv = _mm512_set1_pd(x[j]);
            int first = p->sym && j > i0 ? (int)(j - i0) : 0;
            for (int i = first & ~7; i < m; i += 8) {
                __mmask8 mask = mxp_lane_mask(m - i);
                if (i < first) mask &= 255u << (first - i);
                mxp_sub_product(&hi[i/8], &lo[i/8], _mm512_maskz_loadu_pd(mask, a + i), xv);
            }
        }
        if (!p->sym) {
            for (int i = 0; i < m; i += 8) {
                __mmask8 mask = mxp_lane_mask(m - i);
                _mm512_mask_storeu_pd(out_hi + i, mask, hi[i/8]);
                _mm512_mask_storeu_pd(out_lo + i, mask, lo[i/8]);
            }
            continue;
        }
        for (int i = 0; i < m; ++i) {
            const size_t row = i0 + (size_t)i;
            const size_t r_start = (row + 1u > j_lo) ? (row + 1u) : j_lo;
            const double *a = p->A + row * p->lda;
            __m512d h = _mm512_setzero_pd(), l = _mm512_setzero_pd();
            for (size_t j = r_start; j < j_hi; j += 8u) {
                __mmask8 mask = mxp_lane_mask(j_hi - j);
                mxp_sub_product(&h, &l, _mm512_maskz_loadu_pd(mask, a + j),
                                _mm512_maskz_loadu_pd(mask, x + j));
            }
            double sh = hi[i/8][i%8], sl = lo[i/8][i%8];
            for (int q = 0; q < 8; ++q) mxp_twosum_scalar(&sh, &sl, h[q]);
            sl += _mm512_reduce_add_pd(l);
            double s = sh + sl, z = s - sh;
            out_hi[i] = s;
            out_lo[i] = (sh - (s - z)) + (sl - z);
        }
    }
}

static void mxp_residual_split64(int tid, int nt, void *raw) {
    const mxp_split64_t *sp = raw;
    if (nt < 2) {
        mxp_residual_split64_half(sp, 0, 0, 1);
        mxp_residual_split64_half(sp, 1, 0, 1);
        return;
    }
    const int half = nt / 2;
    if (tid < half) mxp_residual_split64_half(sp, 0, tid, half);
    else mxp_residual_split64_half(sp, 1, tid - half, nt - half);
}

static void mxp_residual_combine(int tid, int nt, void *raw) {
#if defined(__clang__)
#pragma clang fp contract(off) reassociate(off)
#endif
    const mxp_split64_t *sp = raw;
    const size_t total = (size_t)sp->p.n * (size_t)sp->p.nc;
    const size_t start = total * (size_t)tid / (size_t)nt;
    const size_t end   = total * (size_t)(tid + 1) / (size_t)nt;
    double *hi0 = sp->p.R;
    const double *lo0 = sp->lo0;
    const double *hi1 = sp->hi1;
    const double *lo1 = sp->lo1;
    size_t i = start;
    for (; i + 8u <= end; i += 8u) {
        __m512d a = _mm512_loadu_pd(hi0 + i);
        __m512d b = _mm512_loadu_pd(hi1 + i);
        __m512d s = _mm512_add_pd(a, b);
        __m512d z = _mm512_sub_pd(s, a);
        __m512d e = _mm512_add_pd(_mm512_sub_pd(a, _mm512_sub_pd(s, z)),
                                  _mm512_sub_pd(b, z));
        __m512d lo = _mm512_add_pd(_mm512_loadu_pd(lo0 + i), _mm512_loadu_pd(lo1 + i));
        _mm512_storeu_pd(hi0 + i, _mm512_add_pd(s, _mm512_add_pd(e, lo)));
    }
    for (; i < end; ++i) {
        double a = hi0[i], b = hi1[i];
        double s = a + b, z = s - a;
        double e = (a - (s - z)) + (b - z);
        hi0[i] = s + (e + (lo0[i] + lo1[i]));
    }
}

#ifdef __AVX512F__
static inline void mxp_twosum_avx512(__m512d *h, __m512d *l, __m512d b) {
#if defined(__clang__)
#pragma clang fp contract(off) reassociate(off)
#endif
    __m512d a = *h;
    __m512d s = _mm512_add_pd(a, b);
    __m512d z = _mm512_sub_pd(s, a);
    __m512d e = _mm512_add_pd(_mm512_sub_pd(a, _mm512_sub_pd(s, z)),
                              _mm512_sub_pd(b, z));
    *l = _mm512_add_pd(*l, e);
    *h = s;
}
#endif

typedef struct {
    mxp_residual_t p;
    int group;
    int col;
    int max_nt;
    int used_nt;
    size_t stride;
    double *ws;
} mxp_col_grouped_t;

/* Exact integer equal-area partition for symmetric lower columns:
 * returns n - floor(n * sqrt((nt - t) / nt)) with zero FP instructions so
 * adjacent threads always agree identically regardless of FP rounding mode. */
static inline size_t mxp_sym_col_split(size_t n, int t, int nt) {
    if (t <= 0) return 0u;
    if (t >= nt) return n;
    __uint128_t num = ((__uint128_t)n * (__uint128_t)n *
                       (__uint128_t)(unsigned)(nt - t)) /
                      (__uint128_t)(unsigned)nt;
    size_t lo = 0u, hi = n;
    while (lo < hi) {
        size_t mid = lo + ((hi - lo + 1u) >> 1);
        if ((__uint128_t)mid * (__uint128_t)mid <= num) lo = mid;
        else hi = mid - 1u;
    }
    return n - lo;
}

/* Single-pass column-parallel grouped-FMA + TwoSum residual for nc < 4.
 * Runs identically under OpenMP (Stages 1/2) and persistent AMX plans (Stage 3)
 * with provable error bound margin = (group + 2) / n (each uncompensated sum
 * accumulates <= group terms; symmetric lower strictly reads row >= col only). */
static void mxp_residual_col_grouped(int tid, int nt, void *raw) {
#if defined(__clang__)
#pragma clang fp contract(off) reassociate(off)
#endif
    mxp_col_grouped_t *g = (mxp_col_grouped_t *)raw;
    const mxp_residual_t *p = &g->p;
    const int eff_nt = (nt < g->max_nt) ? nt : g->max_nt;
    if (tid == 0) g->used_nt = eff_nt;
    if (tid >= eff_nt || eff_nt <= 0) return;

    const size_t n = (size_t)p->n;
    const size_t lda = (size_t)p->lda;
    size_t grp = (g->group > 0) ? (size_t)g->group : 1u;
    if (grp > (size_t)RES_KC) grp = (size_t)RES_KC;
    const double *x = p->X + (size_t)g->col * (size_t)p->ldx;
    double *hi = g->ws + (size_t)tid * 2u * g->stride;
    double *lo = hi + g->stride;
    memset(hi, 0, n * sizeof(double));
    memset(lo, 0, n * sizeof(double));

    if (!p->sym) {
        const size_t c0 = n * (size_t)tid / (size_t)eff_nt;
        const size_t c1 = n * (size_t)(tid + 1) / (size_t)eff_nt;
        enum { RBLK = 2048 };
        double part[RBLK] __attribute__((aligned(64)));

        for (size_t cg = c0; cg < c1; cg += grp) {
            const size_t cg_end = (cg + grp < c1) ? (cg + grp) : c1;
            for (size_t i0 = 0; i0 < n; i0 += RBLK) {
                const size_t rows = (n - i0 < RBLK) ? (n - i0) : RBLK;
                memset(part, 0, rows * sizeof(double));
                size_t c = cg;
                for (; c + 4u <= cg_end; c += 4u) {
                    const double *a0 = p->A + (c + 0u) * lda + i0;
                    const double *a1 = p->A + (c + 1u) * lda + i0;
                    const double *a2 = p->A + (c + 2u) * lda + i0;
                    const double *a3 = p->A + (c + 3u) * lda + i0;
                    const double x0 = x[c + 0u], x1 = x[c + 1u];
                    const double x2 = x[c + 2u], x3 = x[c + 3u];
                    size_t i = 0;
#ifdef __AVX512F__
                    const __m512d vx0 = _mm512_set1_pd(x0);
                    const __m512d vx1 = _mm512_set1_pd(x1);
                    const __m512d vx2 = _mm512_set1_pd(x2);
                    const __m512d vx3 = _mm512_set1_pd(x3);
                    for (; i + 8u <= rows; i += 8u) {
                        __m512d vp = _mm512_load_pd(part + i);
                        vp = _mm512_fnmadd_pd(_mm512_loadu_pd(a0 + i), vx0, vp);
                        vp = _mm512_fnmadd_pd(_mm512_loadu_pd(a1 + i), vx1, vp);
                        vp = _mm512_fnmadd_pd(_mm512_loadu_pd(a2 + i), vx2, vp);
                        vp = _mm512_fnmadd_pd(_mm512_loadu_pd(a3 + i), vx3, vp);
                        _mm512_store_pd(part + i, vp);
                    }
#endif
                    for (; i < rows; ++i) {
                        double vp = part[i];
                        vp -= a0[i] * x0;
                        vp -= a1[i] * x1;
                        vp -= a2[i] * x2;
                        vp -= a3[i] * x3;
                        part[i] = vp;
                    }
                }
                for (; c < cg_end; ++c) {
                    const double *a0 = p->A + c * lda + i0;
                    const double x0 = x[c];
                    size_t i = 0;
#ifdef __AVX512F__
                    const __m512d vx0 = _mm512_set1_pd(x0);
                    for (; i + 8u <= rows; i += 8u) {
                        __m512d vp = _mm512_load_pd(part + i);
                        vp = _mm512_fnmadd_pd(_mm512_loadu_pd(a0 + i), vx0, vp);
                        _mm512_store_pd(part + i, vp);
                    }
#endif
                    for (; i < rows; ++i) {
                        part[i] -= a0[i] * x0;
                    }
                }
                size_t i = 0;
#ifdef __AVX512F__
                for (; i + 8u <= rows; i += 8u) {
                    __m512d h = _mm512_loadu_pd(hi + i0 + i);
                    __m512d l = _mm512_loadu_pd(lo + i0 + i);
                    mxp_twosum_avx512(&h, &l, _mm512_load_pd(part + i));
                    _mm512_storeu_pd(hi + i0 + i, h);
                    _mm512_storeu_pd(lo + i0 + i, l);
                }
#endif
                for (; i < rows; ++i) {
                    mxp_twosum_scalar(&hi[i0 + i], &lo[i0 + i], part[i]);
                }
            }
        }
        return;
    }

    /* Symmetric lower (p->sym): deterministic integer equal-area contiguous
     * column partition, strictly reading row >= col ONLY (upper never touched). */
    const size_t c0 = mxp_sym_col_split(n, tid, eff_nt);
    const size_t c1 = mxp_sym_col_split(n, tid + 1, eff_nt);

    for (size_t cg = c0; cg < c1; cg += grp) {
        const size_t cg_end = (cg + grp < c1) ? (cg + grp) : c1;
        const size_t ng = cg_end - cg; /* 1 <= ng <= grp <= RES_KC */

        /* (a) Diagonal lower triangle: c in [cg, cg_end), r in [c, cg_end). */
        double diag_axpy[RES_KC];
        double diag_dot[RES_KC];
        memset(diag_axpy, 0, ng * sizeof(double));
        memset(diag_dot, 0, ng * sizeof(double));
        for (size_t k = 0; k < ng; ++k) {
            const size_t c = cg + k;
            const double *ac = p->A + c * lda;
            const double xc = x[c];
            diag_axpy[k] -= ac[c] * xc;
            double dd = 0.0;
            for (size_t r = c + 1u; r < cg_end; ++r) {
                const double a = ac[r];
                diag_axpy[r - cg] -= a * xc;
                dd -= a * x[r];
            }
            diag_dot[k] = dd;
        }
        for (size_t k = 0; k < ng; ++k) {
            mxp_twosum_scalar(&hi[cg + k], &lo[cg + k], diag_axpy[k]);
            mxp_twosum_scalar(&hi[cg + k], &lo[cg + k], diag_dot[k]);
        }

        if (cg_end >= n) continue;

        /* (b) Strictly below the group: row i0 + i >= cg_end > c.
         * Fused single-pass axpy + reflected dot; each lane sums <= grp terms. */
#ifdef __AVX512F__
        const size_t rblk_sym = 8u * grp; /* <= 512 */
        __m512d dhi[RES_KC], dlo[RES_KC];
        for (size_t k = 0; k < ng; ++k) {
            dhi[k] = _mm512_setzero_pd();
            dlo[k] = _mm512_setzero_pd();
        }
        double part[8 * RES_KC] __attribute__((aligned(64)));
#else
        const size_t rblk_sym = grp; /* <= 64 */
        double dhi_s[RES_KC], dlo_s[RES_KC];
        memset(dhi_s, 0, ng * sizeof(double));
        memset(dlo_s, 0, ng * sizeof(double));
        double part[RES_KC] __attribute__((aligned(64)));
#endif
        for (size_t i0 = cg_end; i0 < n; i0 += rblk_sym) {
            const size_t rows = (n - i0 < rblk_sym) ? (n - i0) : rblk_sym;
            const double *x_blk = x + i0;
            memset(part, 0, rows * sizeof(double));
            size_t c = cg;
            for (; c + 4u <= cg_end; c += 4u) {
                const size_t k = c - cg;
                const double *a0 = p->A + (c + 0u) * lda + i0;
                const double *a1 = p->A + (c + 1u) * lda + i0;
                const double *a2 = p->A + (c + 2u) * lda + i0;
                const double *a3 = p->A + (c + 3u) * lda + i0;
                const double x0 = x[c + 0u], x1 = x[c + 1u];
                const double x2 = x[c + 2u], x3 = x[c + 3u];
                size_t i = 0;
#ifdef __AVX512F__
                const __m512d vx0 = _mm512_set1_pd(x0);
                const __m512d vx1 = _mm512_set1_pd(x1);
                const __m512d vx2 = _mm512_set1_pd(x2);
                const __m512d vx3 = _mm512_set1_pd(x3);
                __m512d vd0 = _mm512_setzero_pd();
                __m512d vd1 = _mm512_setzero_pd();
                __m512d vd2 = _mm512_setzero_pd();
                __m512d vd3 = _mm512_setzero_pd();
                for (; i + 8u <= rows; i += 8u) {
                    __m512d xi = _mm512_loadu_pd(x_blk + i);
                    __m512d pi = _mm512_load_pd(part + i);
                    __m512d m0 = _mm512_loadu_pd(a0 + i);
                    pi  = _mm512_fnmadd_pd(m0, vx0, pi);
                    vd0 = _mm512_fnmadd_pd(m0, xi, vd0);
                    __m512d m1 = _mm512_loadu_pd(a1 + i);
                    pi  = _mm512_fnmadd_pd(m1, vx1, pi);
                    vd1 = _mm512_fnmadd_pd(m1, xi, vd1);
                    __m512d m2 = _mm512_loadu_pd(a2 + i);
                    pi  = _mm512_fnmadd_pd(m2, vx2, pi);
                    vd2 = _mm512_fnmadd_pd(m2, xi, vd2);
                    __m512d m3 = _mm512_loadu_pd(a3 + i);
                    pi  = _mm512_fnmadd_pd(m3, vx3, pi);
                    vd3 = _mm512_fnmadd_pd(m3, xi, vd3);
                    _mm512_store_pd(part + i, pi);
                }
                mxp_twosum_avx512(&dhi[k + 0u], &dlo[k + 0u], vd0);
                mxp_twosum_avx512(&dhi[k + 1u], &dlo[k + 1u], vd1);
                mxp_twosum_avx512(&dhi[k + 2u], &dlo[k + 2u], vd2);
                mxp_twosum_avx512(&dhi[k + 3u], &dlo[k + 3u], vd3);
                if (i < rows) {
                    double dt0 = 0.0, dt1 = 0.0, dt2 = 0.0, dt3 = 0.0;
                    for (; i < rows; ++i) {
                        const double xi = x_blk[i];
                        const double m0 = a0[i], m1 = a1[i], m2 = a2[i], m3 = a3[i];
                        double pi = part[i];
                        pi  -= m0 * x0; dt0 -= m0 * xi;
                        pi  -= m1 * x1; dt1 -= m1 * xi;
                        pi  -= m2 * x2; dt2 -= m2 * xi;
                        pi  -= m3 * x3; dt3 -= m3 * xi;
                        part[i] = pi;
                    }
                    mxp_twosum_scalar(&hi[c + 0u], &lo[c + 0u], dt0);
                    mxp_twosum_scalar(&hi[c + 1u], &lo[c + 1u], dt1);
                    mxp_twosum_scalar(&hi[c + 2u], &lo[c + 2u], dt2);
                    mxp_twosum_scalar(&hi[c + 3u], &lo[c + 3u], dt3);
                }
#else
                double dt0 = 0.0, dt1 = 0.0, dt2 = 0.0, dt3 = 0.0;
                for (; i < rows; ++i) {
                    const double xi = x_blk[i];
                    const double m0 = a0[i], m1 = a1[i], m2 = a2[i], m3 = a3[i];
                    double pi = part[i];
                    pi  -= m0 * x0; dt0 -= m0 * xi;
                    pi  -= m1 * x1; dt1 -= m1 * xi;
                    pi  -= m2 * x2; dt2 -= m2 * xi;
                    pi  -= m3 * x3; dt3 -= m3 * xi;
                    part[i] = pi;
                }
                mxp_twosum_scalar(&dhi_s[k + 0u], &dlo_s[k + 0u], dt0);
                mxp_twosum_scalar(&dhi_s[k + 1u], &dlo_s[k + 1u], dt1);
                mxp_twosum_scalar(&dhi_s[k + 2u], &dlo_s[k + 2u], dt2);
                mxp_twosum_scalar(&dhi_s[k + 3u], &dlo_s[k + 3u], dt3);
#endif
            }
            for (; c < cg_end; ++c) {
                const size_t k = c - cg;
                const double *a0 = p->A + c * lda + i0;
                const double x0 = x[c];
                size_t i = 0;
#ifdef __AVX512F__
                const __m512d vx0 = _mm512_set1_pd(x0);
                __m512d vd0 = _mm512_setzero_pd();
                for (; i + 8u <= rows; i += 8u) {
                    __m512d xi = _mm512_loadu_pd(x_blk + i);
                    __m512d pi = _mm512_load_pd(part + i);
                    __m512d m0 = _mm512_loadu_pd(a0 + i);
                    pi  = _mm512_fnmadd_pd(m0, vx0, pi);
                    vd0 = _mm512_fnmadd_pd(m0, xi, vd0);
                    _mm512_store_pd(part + i, pi);
                }
                mxp_twosum_avx512(&dhi[k], &dlo[k], vd0);
                if (i < rows) {
                    double dt0 = 0.0;
                    for (; i < rows; ++i) {
                        const double m0 = a0[i];
                        part[i] -= m0 * x0;
                        dt0 -= m0 * x_blk[i];
                    }
                    mxp_twosum_scalar(&hi[c], &lo[c], dt0);
                }
#else
                double dt0 = 0.0;
                for (; i < rows; ++i) {
                    const double m0 = a0[i];
                    part[i] -= m0 * x0;
                    dt0 -= m0 * x_blk[i];
                }
                mxp_twosum_scalar(&dhi_s[k], &dlo_s[k], dt0);
#endif
            }
            size_t i = 0;
#ifdef __AVX512F__
            for (; i + 8u <= rows; i += 8u) {
                __m512d h = _mm512_loadu_pd(hi + i0 + i);
                __m512d l = _mm512_loadu_pd(lo + i0 + i);
                mxp_twosum_avx512(&h, &l, _mm512_load_pd(part + i));
                _mm512_storeu_pd(hi + i0 + i, h);
                _mm512_storeu_pd(lo + i0 + i, l);
            }
#endif
            for (; i < rows; ++i) {
                mxp_twosum_scalar(&hi[i0 + i], &lo[i0 + i], part[i]);
            }
        }
        for (size_t k = 0; k < ng; ++k) {
#ifdef __AVX512F__
            double dh_lanes[8] __attribute__((aligned(64)));
            _mm512_store_pd(dh_lanes, dhi[k]);
            for (int q = 0; q < 8; ++q) {
                mxp_twosum_scalar(&hi[cg + k], &lo[cg + k], dh_lanes[q]);
            }
            lo[cg + k] += _mm512_reduce_add_pd(dlo[k]);
#else
            mxp_twosum_scalar(&hi[cg + k], &lo[cg + k], dhi_s[k]);
            lo[cg + k] += dlo_s[k];
#endif
        }
    }
}

static void mxp_residual_col_reduce(int tid, int nt, void *raw) {
#if defined(__clang__)
#pragma clang fp contract(off) reassociate(off)
#endif
    const mxp_col_grouped_t *g = (const mxp_col_grouped_t *)raw;
    const mxp_residual_t *p = &g->p;
    const size_t n = (size_t)p->n;
    const size_t r0 = n * (size_t)tid / (size_t)nt;
    const size_t r1 = n * (size_t)(tid + 1) / (size_t)nt;
    const int used_nt = g->used_nt;
    const size_t stride = g->stride;
    const size_t bc = p->active ? (size_t)p->active[g->col] : (size_t)g->col;
    const double *b = p->B ? p->B + bc * (size_t)p->ldb : NULL;
    double *r = p->R + (size_t)g->col * n;

    enum { RRED = 512 };
    double sh_buf[RRED] __attribute__((aligned(64)));
    double sl_buf[RRED] __attribute__((aligned(64)));
    for (size_t i0 = r0; i0 < r1; i0 += RRED) {
        const size_t m = (r1 - i0 < RRED) ? (r1 - i0) : RRED;
        if (b) memcpy(sh_buf, b + i0, m * sizeof(double));
        else memset(sh_buf, 0, m * sizeof(double));
        memset(sl_buf, 0, m * sizeof(double));
        for (int t = 0; t < used_nt; ++t) {
            const double *ht = g->ws + (size_t)t * 2u * stride + i0;
            const double *lt = ht + stride;
            size_t i = 0;
#ifdef __AVX512F__
            for (; i + 8u <= m; i += 8u) {
                __m512d sh = _mm512_load_pd(sh_buf + i);
                __m512d sl = _mm512_load_pd(sl_buf + i);
                mxp_twosum_avx512(&sh, &sl, _mm512_loadu_pd(ht + i));
                sl = _mm512_add_pd(sl, _mm512_loadu_pd(lt + i));
                _mm512_store_pd(sh_buf + i, sh);
                _mm512_store_pd(sl_buf + i, sl);
            }
#endif
            for (; i < m; ++i) {
                mxp_twosum_scalar(&sh_buf[i], &sl_buf[i], ht[i]);
                sl_buf[i] += lt[i];
            }
        }
        size_t i = 0;
#ifdef __AVX512F__
        for (; i + 8u <= m; i += 8u) {
            _mm512_storeu_pd(r + i0 + i,
                _mm512_add_pd(_mm512_load_pd(sh_buf + i), _mm512_load_pd(sl_buf + i)));
        }
#endif
        for (; i < m; ++i) {
            r[i0 + i] = sh_buf[i] + sl_buf[i];
        }
    }
}

#if defined(__clang__)
#pragma float_control(pop)
#elif defined(__GNUC__)
#pragma GCC pop_options
#endif

static int mxp_residual_team(ozaki_amx_plan_t *p0, ozaki_amx_plan_t *p1, int native) {
    if (native && p0) return mxp_plan_calc_workers(p0, p1, 0, NULL, NULL);
#if OZAKI_MXP_USE_OPENMP
    if (!native) return min_int(mxp_effective_threads(NULL, 1), OZAKI_MAX_TOTAL_CPUS);
#endif
    return 1;
}

static inline int mxp_is_round_nearest(void) {
#if defined(__x86_64__) || defined(__i386__)
    return (fegetround() == FE_TONEAREST) && !(_mm_getcsr() & _MM_ROUND_MASK);
#else
    return fegetround() == FE_TONEAREST;
#endif
}

typedef struct {
    mxp_indexed_fn_t fn;
    void *ctx;
    int caller_rm;
#if defined(__x86_64__) || defined(__i386__)
    unsigned int caller_csr_rm;
#endif
} mxp_res_rm_wrap_t;

static void mxp_res_rm_trampoline(int tid, int nt, void *raw) {
    const mxp_res_rm_wrap_t *w = (const mxp_res_rm_wrap_t *)raw;
    const int saved_rm = fegetround();
#if defined(__x86_64__) || defined(__i386__)
    const unsigned int saved_csr_rm = _mm_getcsr() & _MM_ROUND_MASK;
#endif
    const int need_rm = (saved_rm >= 0 && w->caller_rm >= 0 && saved_rm != w->caller_rm);
    if (need_rm) (void)fesetround(w->caller_rm);
#if defined(__x86_64__) || defined(__i386__)
    if ((_mm_getcsr() & _MM_ROUND_MASK) != w->caller_csr_rm) {
        _mm_setcsr((_mm_getcsr() & ~_MM_ROUND_MASK) | w->caller_csr_rm);
    }
#endif
    w->fn(tid, nt, w->ctx);
    if (need_rm) (void)fesetround(saved_rm);
#if defined(__x86_64__) || defined(__i386__)
    if ((_mm_getcsr() & _MM_ROUND_MASK) != saved_csr_rm) {
        _mm_setcsr((_mm_getcsr() & ~_MM_ROUND_MASK) | saved_csr_rm);
    }
#endif
}

static void mxp_run_residual(ozaki_amx_plan_t *p0, ozaki_amx_plan_t *p1, int native,
                             int nt, mxp_indexed_fn_t fn, void *p) {
    mxp_res_rm_wrap_t wrap = {
        fn, p, fegetround()
#if defined(__x86_64__) || defined(__i386__)
        , _mm_getcsr() & _MM_ROUND_MASK
#endif
    };
    if (native && p0 && mxp_run_on_plans(p0, p1, nt, mxp_res_rm_trampoline, &wrap) > 0) return;
#if OZAKI_MXP_USE_OPENMP
    if (!native) {
        #pragma omp parallel num_threads(nt)
        { mxp_res_rm_trampoline(omp_get_thread_num(), omp_get_num_threads(), &wrap); }
        return;
    }
#endif
    fn(0, 1, p);
}

/* Exact signed fixed-point superaccumulator for slow/extreme-scale fallback paths.
 * Replaces duplicated 80-bit/64-bit floating-point compensation with a single portable
 * integer representation: exact across arbitrary cancellation tiers and single-rounded
 * across all four IEEE-754 rounding modes (normal, subnormal, and overflow boundaries). */
enum { MXP_SACC_WORDS = 96, MXP_SACC_BASE_DEFAULT = -2368 }; /* 6144 bits: [-2368, +3775] */

typedef struct {
    uint64_t w[MXP_SACC_WORDS];
    long long base_exp;
} mxp_superacc_t;

static inline void mxp_sacc_init(mxp_superacc_t *acc, long long base_exp) {
    memset(acc->w, 0, sizeof(acc->w));
    acc->base_exp = base_exp;
}

static inline void mxp_f64_unpack(double x, int *sign, uint64_t *sig, int *exp2) {
    uint64_t u = 0;
    memcpy(&u, &x, sizeof(u));
    *sign = (int)(u >> 63);
    int biased = (int)((u >> 52) & 0x7FFu);
    uint64_t frac = u & ((UINT64_C(1) << 52) - 1u);
    if (biased == 0) {
        *sig = frac;
        *exp2 = -1074;
    } else {
        *sig = (UINT64_C(1) << 52) | frac;
        *exp2 = biased - 1075;
    }
}

static inline int mxp_msb_u128(__uint128_t v) {
    uint64_t hi = (uint64_t)(v >> 64);
    return hi ? (127 - __builtin_clzll(hi)) : (63 - __builtin_clzll((uint64_t)v));
}

static void mxp_sacc_add_u128(mxp_superacc_t *acc, __uint128_t mag, long long p_exp, int neg) {
    if (!mag) return;
    long long bit_pos = p_exp - acc->base_exp;
    if (bit_pos < 0) {
        if (bit_pos <= -128) return;
        mag >>= (unsigned)(-bit_pos);
        if (!mag) return;
        bit_pos = 0;
    }
    if (bit_pos >= (long long)MXP_SACC_WORDS * 64LL) return;

    int wi = (int)(bit_pos >> 6);
    unsigned sh = (unsigned)(bit_pos & 63LL);
    uint64_t lo = (uint64_t)mag;
    uint64_t hi = (uint64_t)(mag >> 64);
    uint64_t chunks[3] = {
        lo << sh,
        (sh ? (lo >> (64u - sh)) : 0u) | (hi << sh),
        sh ? (hi >> (64u - sh)) : 0u
    };

    if (!neg) {
        uint64_t carry = 0;
        for (int k = 0; k < 3 && wi + k < MXP_SACC_WORDS; ++k) {
            __uint128_t s = (__uint128_t)acc->w[wi + k] + chunks[k] + carry;
            acc->w[wi + k] = (uint64_t)s;
            carry = (uint64_t)(s >> 64);
        }
        for (int k = wi + 3; carry && k < MXP_SACC_WORDS; ++k) {
            uint64_t v = acc->w[k] + 1u;
            acc->w[k] = v;
            carry = (v == 0u);
        }
    } else {
        uint64_t borrow = 0;
        for (int k = 0; k < 3 && wi + k < MXP_SACC_WORDS; ++k) {
            uint64_t a = acc->w[wi + k], b = chunks[k];
            acc->w[wi + k] = a - b - borrow;
            borrow = ((__uint128_t)a < (__uint128_t)b + borrow) ? 1u : 0u;
        }
        for (int k = wi + 3; borrow && k < MXP_SACC_WORDS; ++k) {
            uint64_t a = acc->w[k];
            acc->w[k] = a - 1u;
            borrow = (a == 0u);
        }
    }
}

static inline void mxp_sacc_add_f64(mxp_superacc_t *acc, double x, long long shift) {
    if (x == 0.0) return;
    int s = 0, e = 0;
    uint64_t sig = 0;
    mxp_f64_unpack(x, &s, &sig, &e);
    mxp_sacc_add_u128(acc, (__uint128_t)sig, (long long)e + shift, s);
}

static inline void mxp_sacc_add_prod(mxp_superacc_t *acc, double a, double b, long long shift) {
    if (a == 0.0 || b == 0.0) return;
    int sa = 0, sb = 0, ea = 0, eb = 0;
    uint64_t siga = 0, sigb = 0;
    mxp_f64_unpack(a, &sa, &siga, &ea);
    mxp_f64_unpack(b, &sb, &sigb, &eb);
    mxp_sacc_add_u128(acc, (__uint128_t)siga * (__uint128_t)sigb,
                      (long long)ea + (long long)eb + shift, sa ^ sb);
}

static int mxp_sacc_extract_ex(const mxp_superacc_t *acc, int *sign_out,
                               int *L_out, uint64_t *hi64_out, int *tail_nz_out,
                               uint64_t *m0_out, uint64_t *m1_out,
                               int *tail_hi_out, int *tail_all_ones_out) {
    uint64_t m[MXP_SACC_WORDS];
    int neg = (int)(acc->w[MXP_SACC_WORDS - 1] >> 63);
    if (neg) {
        uint64_t carry = 1u;
        for (int k = 0; k < MXP_SACC_WORDS; ++k) {
            uint64_t v = ~acc->w[k] + carry;
            m[k] = v;
            carry = (carry && v == 0u);
        }
    } else {
        memcpy(m, acc->w, sizeof(m));
    }
    int top = MXP_SACC_WORDS - 1;
    while (top >= 0 && m[top] == 0u) --top;
    if (top < 0) return 0;

    int tb = 63 - __builtin_clzll(m[top]);
    int lsh = 63 - tb;
    uint64_t w0 = m[top];
    uint64_t w1 = (top >= 1) ? m[top - 1] : 0u;
    uint64_t hi64 = (w0 << lsh) | (lsh ? (w1 >> (64 - lsh)) : 0u);
    uint64_t tail_hi = (top >= 2) ? (w1 << lsh) : 0u;
    int all_ones = 0;
    if (top >= 2) {
        uint64_t w1_lo_mask = (lsh == 0) ? UINT64_MAX : ((UINT64_C(1) << (64 - lsh)) - 1u);
        all_ones = ((w1 & w1_lo_mask) == w1_lo_mask);
        for (int k = 1; k < top - 1; ++k) {
            tail_hi |= m[k];
            if (m[k] != UINT64_MAX) all_ones = 0;
        }
    }
    uint64_t tail_or = (top >= 2) ? (tail_hi | m[0]) : (w1 << lsh);

    *sign_out = neg;
    *L_out = top * 64 + tb;
    *hi64_out = hi64;
    *tail_nz_out = (tail_or != 0u);
    if (m0_out) *m0_out = m[0];
    if (m1_out) *m1_out = m[1];
    if (tail_hi_out) *tail_hi_out = (tail_hi != 0u);
    if (tail_all_ones_out) *tail_all_ones_out = all_ones;
    return 1;
}

static inline int mxp_sacc_extract(const mxp_superacc_t *acc, int *sign_out,
                                   int *L_out, uint64_t *hi64_out, int *tail_nz_out) {
    return mxp_sacc_extract_ex(acc, sign_out, L_out, hi64_out, tail_nz_out, NULL, NULL, NULL, NULL);
}

static inline double mxp_cancel_zero(void) {
    return (fegetround() == FE_DOWNWARD) ? -0.0 : 0.0;
}

static inline int mxp_sacc_round_inc(int sign, uint64_t lsb, int rb, int sb) {
    if (!rb && !sb) return 0;
    int rmode = fegetround();
    if (rmode == FE_TONEAREST) return rb && (sb || (int)(lsb & 1u));
    if (rmode == FE_UPWARD) return !sign;
    if (rmode == FE_DOWNWARD) return sign;
    return 0;
}

static inline double mxp_bits_to_f64(uint64_t bits) {
    double res = 0.0;
    memcpy(&res, &bits, sizeof(res));
    return res;
}

static inline double mxp_sacc_round_overflow(int sign) {
    int rmode = fegetround();
    int to_inf = (rmode == FE_TONEAREST) ||
                 (rmode == FE_UPWARD && !sign) ||
                 (rmode == FE_DOWNWARD && sign);
    return mxp_bits_to_f64(((uint64_t)(unsigned)sign << 63) |
                           (to_inf ? UINT64_C(0x7FF0000000000000)
                                   : UINT64_C(0x7FEFFFFFFFFFFFFF)));
}

static inline double mxp_sacc_round_underflow(int sign) {
    int inc = mxp_sacc_round_inc(sign, 0u, 0, 1);
    return mxp_bits_to_f64(((uint64_t)(unsigned)sign << 63) | (uint64_t)(unsigned)inc);
}

static double mxp_sacc_round_from_parts(int sign, long long E, uint64_t hi64, int tail_nz) {
    if (E >= 1024) return mxp_sacc_round_overflow(sign);
    if (E < -1075) return mxp_sacc_round_underflow(sign);

    if (E == -1075) {
        int sb = ((hi64 & ((UINT64_C(1) << 63) - 1u)) != 0u) || tail_nz;
        uint64_t sig = (uint64_t)(unsigned)mxp_sacc_round_inc(sign, 0u, 1, sb);
        return mxp_bits_to_f64(((uint64_t)(unsigned)sign << 63) | sig);
    }

    int p = (E >= -1022) ? 53 : (int)(E + 1075);
    uint64_t sig = hi64 >> (64 - p);
    int rb = (int)((hi64 >> (63 - p)) & 1u);
    int sb = ((hi64 & ((UINT64_C(1) << (63 - p)) - 1u)) != 0u) || tail_nz;
    sig += (uint64_t)(unsigned)mxp_sacc_round_inc(sign, sig, rb, sb);

    if (E < -1022) return mxp_bits_to_f64(((uint64_t)(unsigned)sign << 63) | sig);
    if (sig == (UINT64_C(1) << 53)) {
        sig >>= 1;
        E += 1;
        if (E >= 1024) return mxp_sacc_round_overflow(sign);
    }
    return mxp_bits_to_f64(((uint64_t)(unsigned)sign << 63) |
                           ((uint64_t)(E + 1023) << 52) |
                           (sig & ((UINT64_C(1) << 52) - 1u)));
}

static double mxp_sacc_to_f64_ex(const mxp_superacc_t *acc, int out_shift, int cancel_zero) {
    int sign = 0, L = 0, tail_nz = 0;
    uint64_t hi64 = 0;
    if (!mxp_sacc_extract(acc, &sign, &L, &hi64, &tail_nz)) {
        return cancel_zero ? mxp_cancel_zero() : 0.0;
    }
    return mxp_sacc_round_from_parts(sign, (long long)L + acc->base_exp + (long long)out_shift,
                                     hi64, tail_nz);
}

static mxp_scaled_f64_t mxp_sacc_to_scaled(const mxp_superacc_t *acc) {
    int sign = 0, L = 0, tail_nz = 0;
    uint64_t hi64 = 0;
    if (!mxp_sacc_extract(acc, &sign, &L, &hi64, &tail_nz)) return (mxp_scaled_f64_t){ 0.0, 0 };

    uint64_t sig = hi64 >> 11;
    int rb = (int)((hi64 >> 10) & 1u);
    int sb = ((hi64 & 0x3FFu) != 0u) || tail_nz;
    sig += (uint64_t)(unsigned)mxp_sacc_round_inc(sign, sig, rb, sb);
    long long E = (long long)L + acc->base_exp;
    if (sig == (UINT64_C(1) << 53)) {
        sig >>= 1;
        E += 1;
    }
    double m = mxp_bits_to_f64(((uint64_t)(unsigned)sign << 63) |
                               ((uint64_t)1022 << 52) |
                               (sig & ((UINT64_C(1) << 52) - 1u)));
    return (mxp_scaled_f64_t){ m, (int)(E + 1) };
}

/* Single-rounded fl(x + a * b * 2^scale_exp) across all rounding modes and subnormal/overflow boundaries. */
static double mxp_add_scaled_prod(double x, double a, double b, int scale_exp) {
    if (!isfinite(x)) return x;
    if (!isfinite(a) || !isfinite(b)) return x + a * b;
    if (a == 0.0 || b == 0.0) return x;

    int sa = 0, sb = 0, ea = 0, eb = 0;
    uint64_t siga = 0, sigb = 0;
    mxp_f64_unpack(a, &sa, &siga, &ea);
    mxp_f64_unpack(b, &sb, &sigb, &eb);
    __uint128_t prod = (__uint128_t)siga * (__uint128_t)sigb;
    int p_sign = sa ^ sb;
    long long p_exp = (long long)ea + (long long)eb + (long long)scale_exp;
    long long p_msb = p_exp + (long long)mxp_msb_u128(prod);

    if (p_msb >= 1030) return mxp_sacc_round_overflow(p_sign);
    mxp_superacc_t acc;
    mxp_sacc_init(&acc, MXP_SACC_BASE_DEFAULT);
    mxp_sacc_add_f64(&acc, x, 0);
    if (p_msb < -2200) {
        if (x == 0.0) return mxp_sacc_round_underflow(p_sign);
        mxp_sacc_add_u128(&acc, 1u, acc.base_exp, p_sign);
    } else {
        mxp_sacc_add_u128(&acc, prod, p_exp, p_sign);
    }
    return mxp_sacc_to_f64_ex(&acc, 0, 1);
}

static int mxp_sacc_matvec_row(int sym, int row, int n, const double *A, int lda,
                               const double *x, const double *b, int negate_ax,
                               mxp_superacc_t *acc) {
    int had_nz = 0;
    mxp_sacc_init(acc, MXP_SACC_BASE_DEFAULT);
    if (b) {
        if (!isfinite(b[row])) return -1;
        if (b[row] != 0.0) {
            mxp_sacc_add_f64(acc, b[row], 0);
            had_nz = 1;
        }
    }
    for (int j = 0; j < n; ++j) {
        double a = sym ? ((row >= j) ? A[(size_t)j * lda + row] : A[(size_t)row * lda + j])
                       : A[(size_t)j * lda + row];
        double xj = x[j];
        if (!isfinite(a) || !isfinite(xj)) return -1;
        if (a != 0.0 && xj != 0.0) {
            mxp_sacc_add_prod(acc, negate_ax ? -a : a, xj, 0);
            had_nz = 1;
        }
    }
    return had_nz;
}

typedef struct {
    int sym, n, lda, shift, negate_ax;
    const double *A, *x, *b;
    double *r;
    mxp_scaled_f64_t *scaled_out;
} mxp_exact_col_ctx_t;

static void mxp_residual_lossless_rows(int tid, int nt, void *raw) {
    const mxp_exact_col_ctx_t *p = raw;
    const int i0 = (int)((size_t)p->n * (size_t)tid / (size_t)nt);
    const int i1 = (int)((size_t)p->n * (size_t)(tid + 1) / (size_t)nt);
    mxp_superacc_t acc;
    for (int i = i0; i < i1; ++i) {
        int mrc = mxp_sacc_matvec_row(p->sym, i, p->n, p->A, p->lda, p->x, p->b, 1, &acc);
        if (mrc < 0) {
            p->r[i] = NAN;
        } else {
            p->r[i] = mxp_sacc_to_f64_ex(&acc, p->shift, mrc > 0);
        }
    }
}

static void mxp_exact_scaled_rows(int tid, int nt, void *raw) {
    const mxp_exact_col_ctx_t *p = raw;
    const int i0 = (int)((size_t)p->n * (size_t)tid / (size_t)nt);
    const int i1 = (int)((size_t)p->n * (size_t)(tid + 1) / (size_t)nt);
    mxp_superacc_t acc;
    for (int i = i0; i < i1; ++i) {
        int mrc = mxp_sacc_matvec_row(p->sym, i, p->n, p->A, p->lda, p->x, p->b, p->negate_ax, &acc);
        if (mrc < 0) {
            p->scaled_out[i] = (mxp_scaled_f64_t){ NAN, 0 };
        } else {
            mxp_scaled_f64_t sv = mxp_sacc_to_scaled(&acc);
            if (sv.m == 0.0 && mrc > 0) sv.m = mxp_cancel_zero();
            p->scaled_out[i] = sv;
        }
    }
}

/* Compute exact single-rounded out = (b - A*x)*2^out_shift (negate_ax=1) or (A*x)*2^out_shift (negate_ax=0).
 * When shift_out != NULL, stores exponent-normalized output (out_shift = 1 - max_re) and writes *shift_out.
 * When shift_out == NULL, stores unscaled output (out_shift = 0) without double-rounding while still
 * returning the exact normalized (norm_out, norm_shift_out) for HPL backward-error calculation. */
static int mxp_exact_linear_col(ozaki_amx_plan_t *p0, ozaki_amx_plan_t *p1, int native,
                                int sym, int n, const double *A, int lda,
                                const double *x, const double *b, int negate_ax,
                                double *out, int *shift_out,
                                int *norm_shift_out, double *norm_out) {
    mxp_scaled_f64_t *row_res = (mxp_scaled_f64_t *)malloc((size_t)n * sizeof(*row_res));
    if (!row_res) return -1;
    mxp_exact_col_ctx_t ctx = {sym, n, lda, 0, negate_ax, A, x, b, NULL, row_res};
    int nt = (n >= 64) ? mxp_residual_team(p0, p1, native) : 1;
    mxp_run_residual(p0, p1, native, nt, mxp_exact_scaled_rows, &ctx);

    int have_nz = 0, max_re = INT_MIN, min_re = INT_MAX;
    for (int i = 0; i < n; ++i) {
        if (!isfinite(row_res[i].m)) {
            free(row_res);
            return -1;
        }
        if (row_res[i].m != 0.0) {
            if (!have_nz || row_res[i].e > max_re) max_re = row_res[i].e;
            if (!have_nz || row_res[i].e < min_re) min_re = row_res[i].e;
            have_nz = 1;
        }
    }
    if (!have_nz) {
        for (int i = 0; i < n; ++i) out[i] = row_res[i].m;
        if (shift_out) *shift_out = 0;
        if (norm_shift_out) *norm_shift_out = 0;
        if (norm_out) *norm_out = 0.0;
        free(row_res);
        return 0;
    }
    int norm_shift = 1 - max_re;
    int out_shift = 0;
    if (shift_out) {
        /* Center [min_re, max_re] losslessly without overflowing max_re (frexp exp <= 1024)
         * or pushing normal min_re (frexp exp >= -1021) into subnormals. */
        int lo_sh = (min_re < -1021) ? 0 : (-1021 - min_re);
        int hi_sh = 1024 - max_re;
        if (lo_sh <= hi_sh) {
            out_shift = 1 - ((max_re + min_re) / 2);
            if (out_shift < lo_sh) out_shift = lo_sh;
            if (out_shift > hi_sh) out_shift = hi_sh;
        } else {
            out_shift = hi_sh;
        }
    }
    double nr_norm = 0.0;
    mxp_superacc_t acc;
    for (int i = 0; i < n; ++i) {
        if (row_res[i].m == 0.0) {
            out[i] = row_res[i].m;
            continue;
        }
        if (row_res[i].e == max_re) {
            double mv = 2.0 * fabs(row_res[i].m);
            if (mv > nr_norm) nr_norm = mv;
        }
        long long re_sh = (long long)row_res[i].e + (long long)out_shift;
        if (re_sh >= -1019 && re_sh <= 1023) {
            /* Normal range: ldexp adjusts exponent only (bit-exact, no second rounding). */
            out[i] = ldexp(row_res[i].m, (int)re_sh);
        } else {
            /* Subnormal/underflow/overflow boundary: single-round directly from exact superaccumulator. */
            int mrc = mxp_sacc_matvec_row(sym, i, n, A, lda, x, b, negate_ax, &acc);
            if (mrc < 0) {
                free(row_res);
                return -1;
            }
            out[i] = mxp_sacc_to_f64_ex(&acc, out_shift, mrc > 0);
        }
    }
    free(row_res);
    if (shift_out) *shift_out = out_shift;
    if (norm_shift_out) *norm_shift_out = norm_shift;
    if (norm_out) *norm_out = nr_norm;
    return 0;
}

typedef struct {
    __uint128_t mag;
    long long exp;
    int sign;
} mxp_sacc_term_t;

static inline __uint128_t mxp_sacc_mask_term(__uint128_t mag, long long exp, long long hi_bit) {
    if (!mag || exp >= hi_bit) return 0;
    if (hi_bit != LLONG_MAX && exp + 128LL > hi_bit) {
        unsigned keep = (unsigned)(hi_bit - exp);
        mag &= (((__uint128_t)1 << keep) - 1u);
    }
    return mag;
}

/* Exact top-down windowed superaccumulator over arbitrary exponent spreads:
 * resolves multi-tier cancellation across >6000-bit spans and single-rounds with exact sticky sign. */
static double mxp_sacc_sum_terms_f64(const mxp_sacc_term_t *terms, int nt) {
    mxp_superacc_t acc;
    long long hi_bit = LLONG_MAX;
    int have_head = 0, head_sign = 0;
    long long head_E = 0;
    uint64_t head_hi64 = 0;
    mxp_sacc_term_t carry = {0, 0, 0};

    for (;;) {
        int have_nz = 0;
        long long max_msb = 0, min_exp = 0;
        if (carry.mag) {
            min_exp = carry.exp;
            max_msb = carry.exp + (long long)mxp_msb_u128(carry.mag);
            have_nz = 1;
        }
        for (int t = 0; t < nt; ++t) {
            __uint128_t m = mxp_sacc_mask_term(terms[t].mag, terms[t].exp, hi_bit);
            if (!m) continue;
            long long msb = terms[t].exp + (long long)mxp_msb_u128(m);
            if (!have_nz) {
                min_exp = terms[t].exp;
                max_msb = msb;
                have_nz = 1;
            } else {
                if (terms[t].exp < min_exp) min_exp = terms[t].exp;
                if (msb > max_msb) max_msb = msb;
            }
        }
        if (!have_nz) {
            return have_head ? mxp_sacc_round_from_parts(head_sign, head_E, head_hi64, 0)
                             : mxp_cancel_zero();
        }

        int all_fit = (max_msb - min_exp <= 5888LL);
        long long base_exp = all_fit ? min_exp : (max_msb - 5888LL);
        mxp_sacc_init(&acc, base_exp);
        if (carry.mag) mxp_sacc_add_u128(&acc, carry.mag, carry.exp, carry.sign);
        for (int t = 0; t < nt; ++t) {
            __uint128_t m = mxp_sacc_mask_term(terms[t].mag, terms[t].exp, hi_bit);
            if (m) mxp_sacc_add_u128(&acc, m, terms[t].exp, terms[t].sign);
        }

        int sign = 0, L = 0, tail_nz = 0, tail_hi = 0, tail_all_ones = 0;
        uint64_t hi64 = 0, m0 = 0, m1 = 0;
        if (!mxp_sacc_extract_ex(&acc, &sign, &L, &hi64, &tail_nz, &m0, &m1,
                                 &tail_hi, &tail_all_ones)) {
            carry.mag = 0;
            if (all_fit) {
                return have_head ? mxp_sacc_round_from_parts(head_sign, head_E, head_hi64, 0)
                                 : mxp_cancel_zero();
            }
            hi_bit = base_exp;
            continue;
        }

        if (have_head) {
            if (all_fit || L >= 64) {
                if (sign != head_sign) {
                    if (head_hi64 == (UINT64_C(1) << 63)) {
                        head_hi64 = UINT64_MAX;
                        head_E -= 1;
                    } else {
                        head_hi64 -= 1u;
                    }
                }
                return mxp_sacc_round_from_parts(head_sign, head_E, head_hi64, 1);
            }
            carry = (mxp_sacc_term_t){(__uint128_t)m0, base_exp, sign};
            hi_bit = base_exp;
            continue;
        }

        if (all_fit) return mxp_sacc_round_from_parts(sign, (long long)L + base_exp, hi64, tail_nz);
        if (L < 128) {
            carry = (mxp_sacc_term_t){((__uint128_t)m1 << 64) | m0, base_exp, sign};
            hi_bit = base_exp;
            continue;
        }
        /* Early exit is exact only when intermediate bits [64 .. L-64] are neither all-0
         * (borrow could reach hi64) nor all-1 (carry from lower windows could reach hi64). */
        if (tail_hi && !tail_all_ones) {
            return mxp_sacc_round_from_parts(sign, (long long)L + base_exp, hi64, 1);
        }

        have_head = 1;
        head_sign = sign;
        head_E = (long long)L + base_exp;
        head_hi64 = hi64;
        if (tail_all_ones) {
            if (head_hi64 == UINT64_MAX) {
                head_hi64 = (UINT64_C(1) << 63);
                head_E += 1;
            } else {
                head_hi64 += 1u;
            }
            carry = (mxp_sacc_term_t){((__uint128_t)(~m0)) + 1u, base_exp, !sign};
        } else {
            carry = (mxp_sacc_term_t){(__uint128_t)m0, base_exp, sign};
        }
        hi_bit = base_exp;
    }
}

static void mxp_fgmres_update_cand(int N, int k_cnt, const double *x,
                                   const double *y, const double *Z,
                                   const int *z_exp, int r_shift,
                                   double *x_cand) {
    mxp_sacc_term_t stk[32];
    mxp_sacc_term_t *terms = stk;
    if (k_cnt >= 32) {
        terms = (mxp_sacc_term_t *)malloc((size_t)(k_cnt + 1) * sizeof(*terms));
        if (!terms) {
            for (int i = 0; i < N; ++i) x_cand[i] = NAN;
            return;
        }
    }
    for (int i = 0; i < N; ++i) {
        int all_fin = isfinite(x[i]);
        int nt = 0;
        if (all_fin && x[i] != 0.0) {
            int sx = 0, ex = 0;
            uint64_t sigx = 0;
            mxp_f64_unpack(x[i], &sx, &sigx, &ex);
            terms[nt++] = (mxp_sacc_term_t){(__uint128_t)sigx, (long long)ex, sx};
        }
        for (int p = 0; p < k_cnt && all_fin; ++p) {
            double yp = y[p], zpi = Z[(size_t)p * (size_t)N + (size_t)i];
            if (!isfinite(yp) || !isfinite(zpi)) { all_fin = 0; break; }
            if (yp == 0.0 || zpi == 0.0) continue;
            int sy = 0, sz = 0, ey = 0, ez = 0;
            uint64_t sigy = 0, sigz = 0;
            mxp_f64_unpack(yp, &sy, &sigy, &ey);
            mxp_f64_unpack(zpi, &sz, &sigz, &ez);
            terms[nt++] = (mxp_sacc_term_t){
                (__uint128_t)sigy * (__uint128_t)sigz,
                (long long)ey + (long long)ez + (long long)z_exp[p] - (long long)r_shift,
                sy ^ sz
            };
        }
        if (!all_fin) {
            double xi = x[i];
            for (int p = 0; p < k_cnt; ++p) {
                long long sp_ll = (long long)z_exp[p] - (long long)r_shift;
                int sp = (sp_ll > 8000) ? 8000 : (sp_ll < -8000 ? -8000 : (int)sp_ll);
                xi = mxp_add_scaled_prod(xi, y[p], Z[(size_t)p * (size_t)N + (size_t)i], sp);
            }
            x_cand[i] = xi;
            continue;
        }
        x_cand[i] = nt ? mxp_sacc_sum_terms_f64(terms, nt) : 0.0;
    }
    if (terms != stk) free(terms);
}

static double mxp_residual_scaled_col(ozaki_amx_plan_t *p0, ozaki_amx_plan_t *p1, int native,
                                      int sym, int n, const double *A, int lda,
                                      const double *x, const double *b, double *r,
                                      mxp_scaled_f64_t norm_A, double nx, double nb,
                                      int *shift_out) {
    int shift = 0;
    double nr_norm = 0.0;
    if (mxp_exact_linear_col(p0, p1, native, sym, n, A, lda, x, b, 1,
                             r, shift_out, &shift, &nr_norm) != 0) return INFINITY;
    return hpl_ratio_from_scaled_norms(n, norm_A, nx, nb, nr_norm, -shift);
}

static int mxp_col_has_cancel_risk(int sym, int n, const double *A, int lda, const double *x) {
    for (int i = 0; i < n; ++i) {
        int nz_terms = 0;
        for (int j = 0; j < n; ++j) {
            if (x[j] == 0.0) continue;
            double a = sym ? ((i >= j) ? A[(size_t)j * lda + i] : A[(size_t)i * lda + j])
                           : A[(size_t)j * lda + i];
            if (a != 0.0 && ++nz_terms >= 2) return 1;
        }
    }
    return 0;
}

static int mxp_col_has_underflow_risk(int sym, int n, const double *A, int lda,
                                      const double *x, const double *b,
                                      int shift, int vec_min_exp, int prod_min_exp) {
    int min_ex = DBL_MAX_EXP + 1;
    for (int i = 0; i < n; ++i) {
        if (b && b[i] != 0.0) {
            int eb = 0;
            (void)frexp(b[i], &eb);
            if (eb + shift < vec_min_exp) return 1;
        }
        if (x[i] != 0.0) {
            int ex = 0;
            (void)frexp(x[i], &ex);
            if (ex + shift < vec_min_exp) return 1;
            if (ex < min_ex) min_ex = ex;
        }
    }
    if (min_ex > DBL_MAX_EXP) return 0;
    int req_ea = prod_min_exp - (min_ex + shift);
    if (shift == 0 && req_ea < -960) req_ea = -960;
    if (req_ea <= -1074) return 0;
    double a_thresh = (req_ea > DBL_MAX_EXP) ? INFINITY : ldexp(1.0, req_ea);
    for (int j = 0; j < n; ++j) {
        const double *col = A + (size_t)j * (size_t)lda;
        int r0 = sym ? j : 0;
        for (int i = r0; i < n; ++i) {
            double av = fabs(col[i]);
            if (av > 0.0 && av < a_thresh) return 1;
        }
    }
    return 0;
}

static inline int mxp_res_overflow_risk(mxp_scaled_f64_t norm_A, double nx, double nb) {
    if (nb >= 0x1p+1020) return 1;
    if (!(norm_A.m > 0.0) || !(nx > 0.0)) return 0;
    mxp_scaled_f64_t prod = mxp_scaled_mul(norm_A, mxp_scaled_from_f64(nx));
    if (prod.e >= 1020) return 1;
    mxp_scaled_f64_t mag = mxp_scaled_add_nonneg(prod, mxp_scaled_from_f64(nb));
    return mag.e >= 1021;
}

static double mxp_tiny_residual(ozaki_amx_plan_t *p0, ozaki_amx_plan_t *p1,
        int native, int nt, int sym, int n, const double *A, int lda,
        const double *x, const double *b, double *r,
        mxp_scaled_f64_t an, double xn, double bn, int tiny, int *shift_out) {
    if (!isfinite(an.m) || !isfinite(xn) || !isfinite(bn)) return INFINITY;
    mxp_scaled_f64_t mag = mxp_scaled_mag(an, xn, bn);
    if (!(mag.m > 0.0) || !isfinite(mag.m)) return INFINITY;
    int ilogb_mag = mxp_scaled_ilogb(mag);
    int shift;
    if (tiny) {
        int max_x_sh = (xn > 0.0) ? (DBL_MAX_EXP - 2 - ilogb(xn)) : -ilogb_mag;
        shift = min_int(-ilogb_mag, max_x_sh);
    } else {
        shift = 1016 - ilogb_mag;
        if (shift > -4) shift = -4;
    }
    int lossy = (shift != 0) &&
                mxp_col_has_underflow_risk(sym, n, A, lda, x, b, shift, DBL_MIN_EXP, DBL_MIN_EXP + 54);
    if (lossy) {
        mxp_exact_col_ctx_t lr = {sym, n, lda, shift, 1, A, x, b, r, NULL};
        mxp_run_residual(p0, p1, native, nt, mxp_residual_lossless_rows, &lr);
    } else {
        double *sx = malloc((size_t)n * sizeof(*sx));
        if (!sx) return INFINITY;
        for (int i = 0; i < n; ++i) {
            sx[i] = ldexp(x[i], shift);
            r[i] = ldexp(b[i], shift);
        }
        mxp_residual_t one = {sym, n, 1, lda, n, n, A, sx, r, NULL, r};
        mxp_run_residual(p0, p1, native, nt, mxp_residual_rows, &one);
        free(sx);
    }
    int nf;
    double nr = vec_inf_norm(n, r, &nf);
    double err = nf ? INFINITY : hpl_ratio_from_scaled_norms(n, an, xn, bn, nr, -shift);
    if (!nf &&
        ((nr < 0x1p-960 &&
          (tiny || lossy || mxp_col_has_underflow_risk(sym, n, A, lda, x, b, shift, -959, -915))) ||
         (!lossy && err <= (double)n * 0x1p-37 && xn > 0.0 &&
          mxp_col_has_cancel_risk(sym, n, A, lda, x)))) {
        return mxp_residual_scaled_col(p0, p1, native, sym, n, A, lda, x, b, r,
                                       an, xn, bn, shift_out);
    }
    if (shift_out) *shift_out = shift;
    else for (int i = 0; i < n; ++i) r[i] = ldexp(r[i], -shift);
    return err;
}

static double mxp_residual_batch(ozaki_amx_plan_t *p0, ozaki_amx_plan_t *p1, int native,
        int sym, int n, int nc, const double *A, int lda, const double *X, int ldx,
        const double *B, int ldb, const int *active, double *R,
        mxp_scaled_f64_t norm_A, double target, double *errors, int *shifts) {
    if (nc <= 0) return 0.0;
    const int nt = mxp_residual_team(p0, p1, native);
    const double floor_scale = DBL_MIN / (0.5 * DBL_EPSILON * mxp_default_target);
    double nx_stk[256], nb_stk[256];
    uint8_t kind_stk[256];
    double *nx_arr = nx_stk, *nb_arr = nb_stk;
    uint8_t *kind_arr = kind_stk;
    void *heap_meta = NULL;
    if (nc > 256) {
        heap_meta = malloc((size_t)nc * (2u * sizeof(double) + sizeof(uint8_t)));
        if (!heap_meta) return INFINITY;
        nx_arr = (double *)heap_meta;
        nb_arr = nx_arr + nc;
        kind_arr = (uint8_t *)(nb_arr + nc);
    }
    int any_special = 0;
    const int a_fin = isfinite(norm_A.m);
    for (int c = 0; c < nc; ++c) {
        const double *x = X + (size_t)c * ldx;
        const double *b = B + (size_t)(active ? active[c] : c) * ldb;
        int nf_x = 0, nf_b = 0;
        double nx = vec_inf_norm(n, x, &nf_x);
        double nb = vec_inf_norm(n, b, &nf_b);
        nx_arr[c] = nx;
        nb_arr[c] = nb;
        if (!a_fin || nf_x || nf_b) {
            kind_arr[c] = 3; /* non-finite */
            any_special = 1;
        } else if (mxp_res_overflow_risk(norm_A, nx, nb)) {
            kind_arr[c] = 2; /* overflow risk -> pre-scaled */
            any_special = 1;
        } else if (nb < floor_scale && nx > 0.0 && norm_A.m > 0.0 &&
                   mxp_scaled_lt_pos_f64(mxp_scaled_mul(norm_A, mxp_scaled_from_f64(nx)), floor_scale)) {
            kind_arr[c] = 1; /* tiny -> pre-scaled */
            any_special = 1;
        } else {
            kind_arr[c] = 0;
        }
    }

    double margin = 0.0;
    if (!any_special) {
        mxp_residual_t p = {sym, n, nc, lda, ldx, ldb, A, X, B, active, R};
        const double allowance = fmin(target, mxp_default_target) * n * 0.5;
        int g = 1;
        while (g < RES_KC && 2 * g + 2 <= allowance) g *= 2;
        mxp_buf_t buf = {0};
        int done = 0;
        const int is_rn = mxp_is_round_nearest();
        if (nc >= 4 && g >= 8 && is_rn &&
            !mxp_pack_acquire(&buf, sizeof(mxp_res_block_t) * nt, 0)) {
            mxp_grouped_t panel = {p, g, buf.ptr};
            mxp_run_residual(p0, p1, native, nt, mxp_residual_panel, &panel);
            mxp_pack_release(&buf);
            /* g FMA steps, plus two units for summation and normalization. */
            margin = (g + 2.0) / n;
            done = 1;
        } else if (nc < 4 && n >= 4096 && g >= 8 && is_rn) {
            size_t stride = ((size_t)n + 7u) & ~(size_t)7u;
            if ((stride & 8u) == 0u) stride += 8u; /* break L2 set aliasing */
            const size_t per_thr = 2u * stride * sizeof(double);
            const size_t cap_bytes = (size_t)512u << 20;
            const size_t need_bytes = ((size_t)nt <= cap_bytes / per_thr)
                ? ((size_t)nt * per_thr) : (cap_bytes + 1u);
            if (need_bytes <= cap_bytes && !mxp_pack_acquire(&buf, need_bytes, 0)) {
                mxp_col_grouped_t cg = {p, g, 0, nt, 0, stride, (double *)buf.ptr};
                for (int c = 0; c < nc; ++c) {
                    cg.col = c;
                    mxp_run_residual(p0, p1, native, nt, mxp_residual_col_grouped, &cg);
                    mxp_run_residual(p0, p1, native, nt, mxp_residual_col_reduce, &cg);
                }
                mxp_pack_release(&buf);
                g_mxp_col_grp_hits++;
                margin = (g + 2.0) / n;
                done = 1;
            } else {
                g_mxp_col_grp_alloc_fallbacks++;
            }
        }
        if (!done) {
            if (nc < 4 && n >= 4096 && nt >= 2 && (nt % 2 == 0) &&
                ((p0 && p1) || !native)) {
                const size_t elem = (size_t)n * (size_t)nc;
                const size_t split_bytes = (3u * elem * sizeof(double) + 63u) & ~(size_t)63u;
                if (!mxp_pack_acquire(&buf, split_bytes, 0)) {
                    double *tmp = buf.ptr;
                    mxp_split64_t sp = {p, (size_t)n / 2u, tmp, tmp + elem, tmp + 2u * elem};
                    mxp_run_residual(p0, p1, native, nt, mxp_residual_split64, &sp);
                    mxp_run_residual(p0, p1, native, nt, mxp_residual_combine, &sp);
                    mxp_pack_release(&buf);
                } else {
                    mxp_run_residual(p0, p1, native, nt, mxp_residual_rows, &p);
                }
            } else {
                mxp_run_residual(p0, p1, native, nt, mxp_residual_rows, &p);
            }
        }
    }

    double worst = 0.0;
    for (int c = 0; c < nc; ++c) {
        const double *x = X + (size_t)c * ldx;
        const double *b = B + (size_t)(active ? active[c] : c) * ldb;
        double *r = R + (size_t)c * n;
        double nx = nx_arr[c], nb = nb_arr[c], err;
        uint8_t k = kind_arr[c];
        if (shifts) shifts[c] = 0;
        if (k == 3) {
            memset(r, 0, (size_t)n * sizeof(*r));
            err = INFINITY;
        } else if (k == 1 || k == 2) {
            err = mxp_tiny_residual(p0, p1, native, nt, sym, n, A, lda, x, b, r, norm_A, nx, nb,
                                    k == 1, shifts ? shifts + c : NULL);
        } else {
            if (any_special) {
                mxp_residual_t one = {sym, n, 1, lda, ldx, ldb, A, x, b, NULL, r};
                mxp_run_residual(p0, p1, native, nt, mxp_residual_rows, &one);
            }
            int nf_r = 0;
            double nr = vec_inf_norm(n, r, &nf_r);
            err = nf_r ? INFINITY : hpl_ratio_from_norms(n, norm_A, nx, nb, nr);
            if (nf_r) {
                err = mxp_tiny_residual(p0, p1, native, nt, sym, n, A, lda, x, b, r, norm_A, nx, nb,
                                        0, shifts ? shifts + c : NULL);
            } else {
                /* Recheck near target or when fast grouped FMA cancels below 0.25 ULP
                 * (e.g. diagonal 3*fl(1/3) - 1 == 0 despite true 2^-54 residual). */
                if (!any_special && margin &&
                    (fabs(err - target) <= margin ||
                     (nx > 0.0 && (nr == 0.0 || err < 0.25 / (double)n)))) {
                    mxp_residual_t one = {sym, n, 1, lda, ldx, ldb, A, x, b, NULL, r};
                    mxp_run_residual(p0, p1, native, nt, mxp_residual_rows, &one);
                    nr = vec_inf_norm(n, r, &nf_r);
                    err = nf_r ? INFINITY : hpl_ratio_from_norms(n, norm_A, nx, nb, nr);
                }
                if (!nf_r &&
                    ((nr < 0x1p-960 &&
                      mxp_col_has_underflow_risk(sym, n, A, lda, x, b, 0, -959, -915)) ||
                     (err <= (double)n * 0x1p-37 && nx > 0.0 &&
                      mxp_col_has_cancel_risk(sym, n, A, lda, x)))) {
                    err = mxp_residual_scaled_col(p0, p1, native, sym, n, A, lda, x, b, r,
                                                  norm_A, nx, nb, shifts ? shifts + c : NULL);
                }
            }
        }
        if (errors) errors[c] = err;
        if (err > worst) worst = err;
    }
    free(heap_meta);
    return worst;
}

/* Krylov products use the same triangle and accumulation order as the
 * residual. With no right-hand side that operation returns -A*x. */
static void mxp_matvec(ozaki_amx_plan_t *p0, ozaki_amx_plan_t *p1, int native,
                       int sym, int n, const double *A, int lda, const double *x, double *y) {
    const int nt = mxp_residual_team(p0, p1, native);
    mxp_residual_t p = {sym, n, 1, lda, n, n, A, x, NULL, NULL, y};
    mxp_run_residual(p0, p1, native, nt, mxp_residual_rows, &p);
    for (int i = 0; i < n; ++i) y[i] = -y[i];
}

/* Overflow/underflow-safe scaled matvec: produces y and y_exp such that
 * y * 2^y_exp == A * (v * 2^v_exp). Picks a uniform shift s guaranteeing no product
 * overflow or subnormal precision loss across ALL rows, and falls back directly to
 * the exact superaccumulator when no uniform shift is safe or any nonzero row drops < 2^-960. */
static int mxp_matvec_scaled(ozaki_amx_plan_t *p0, ozaki_amx_plan_t *p1, int native,
                             int sym, int n, const double *A, int lda,
                             mxp_scaled_f64_t norm_A, double min_nz_A,
                             const double *v, int v_exp,
                             double *y, int *y_exp_out) {
    int nfv = 0;
    double vmin = 0.0;
    double vmax = vec_abs_range(n, v, &vmin, &nfv);
    if (nfv) return -1;
    if (vmax == 0.0 || (isfinite(norm_A.m) && norm_A.m == 0.0)) {
        memset(y, 0, (size_t)n * sizeof(*y));
        *y_exp_out = 0;
        return 0;
    }

    int ia = (norm_A.m > 0.0 && isfinite(norm_A.m)) ? mxp_scaled_ilogb(norm_A) : 0;
    int evmax = ilogb(vmax), evmin = ilogb(vmin);
    int ea_min = (min_nz_A > 0.0 && isfinite(min_nz_A)) ? ilogb(min_nz_A) : -1074;
    int s_lo = (evmin < -1022) ? 0 : (-1022 - evmin);
    int prod_lo = -950 - ea_min - evmin;
    if (prod_lo > s_lo) s_lo = prod_lo;
    int s_hi = (evmax > 1022) ? 0 : (1022 - evmax);
    int prod_hi = 950 - ia - evmax;
    if (prod_hi < s_hi) s_hi = prod_hi;

    if (s_lo <= s_hi) {
        int s = (s_lo <= 0 && 0 <= s_hi) ? 0 : (s_lo + s_hi) / 2;
        double *sv = (s != 0) ? (double *)malloc((size_t)n * sizeof(*sv)) : NULL;
        if (s == 0 || sv) {
            if (sv) scale_copy_f64_vec(v, sv, n, s);
            mxp_matvec(p0, p1, native, sym, n, A, lda, sv ? sv : v, y);
            free(sv);
            int nfy = 0;
            double ymin = 0.0;
            double ymax = vec_abs_range(n, y, &ymin, &nfy);
            if (!nfy && ymax > 0.0 && ymin >= 0x1p-960) {
                *y_exp_out = v_exp - s;
                return 0;
            }
        }
    }

    int y_shift = 0;
    if (mxp_exact_linear_col(p0, p1, native, sym, n, A, lda, v, NULL, 0,
                             y, &y_shift, NULL, NULL) != 0) {
        return -1;
    }
    *y_exp_out = v_exp - y_shift;
    return 0;
}

static double compute_col_hpl_err_ex(int is_sym_lower, int N, mxp_scaled_f64_t norm_A,
                                     const double *A, int lda,
                                     const double *x, const double *b,
                                     double *r_out,
                                     ozaki_amx_plan_t *native_p0, int use_native,
                                     int *shift_out) {
    return mxp_residual_batch(native_p0, NULL, use_native, is_sym_lower, N, 1, A, lda,
                              x, N, b, N, NULL, r_out, norm_A, 0.0, NULL, shift_out);
}

static double compute_all_rhs_hpl_err_ex(int is_sym_lower, int N, int nrhs, mxp_scaled_f64_t norm_A, double target,
                                         const double *A, int lda,
                                         const double *X, int ldx,
                                         const double *B, int ldb,
                                         ozaki_amx_plan_t *native_p0,
                                         ozaki_amx_plan_t *native_p1,
                                         int use_native) {
    int slab = (nrhs > 256) ? 256 : nrhs;
    double *R = (double *)malloc((size_t)N * (size_t)slab * sizeof(double));
    if (!R) return INFINITY;

    int shifts_discard[256];
    double worst = 0.0;
    for (int c0 = 0, nc; c0 < nrhs; c0 += nc) {
        nc = min_int(slab, nrhs - c0);
        const double *X_sl = X + (size_t)c0 * (size_t)ldx;
        const double *B_sl = B + (size_t)c0 * (size_t)ldb;
        double err = mxp_residual_batch(native_p0, native_p1, use_native, is_sym_lower,
                                        N, nc, A, lda, X_sl, ldx, B_sl, ldb, NULL, R,
                                        norm_A, target, NULL, shifts_discard);
        if (err > worst) worst = err;
    }
    free(R);
    return worst;
}

static double mxp_hpl_error(int is_sym_lower, int N, int nrhs,
                            const double *A, int lda,
                            const double *X, int ldx,
                            const double *B, int ldb) {
    if (!A || !X || !B || N <= 0 || nrhs <= 0 || lda < N || ldx < N || ldb < N) return INFINITY;
    if (!mxp_matrix_fits(N, N, lda) ||
        !mxp_matrix_fits(N, nrhs, ldx) || !mxp_matrix_fits(N, nrhs, ldb)) return INFINITY;
    int nt = mxp_effective_threads(NULL, OZAKI_MXP_ENABLE_MKL);
    mxp_preflight_t pf;
    if (preflight_scan_impl_ex(is_sym_lower, N, A, lda, nt, &pf,
                               0, NULL, 0, 0, NULL, NULL) != 0 || pf.has_nonfinite) return INFINITY;
    return compute_all_rhs_hpl_err_ex(is_sym_lower, N, nrhs, pf.norm_A_inf, 0., A, lda, X, ldx, B, ldb,
                                      NULL, NULL, !OZAKI_MXP_ENABLE_MKL);
}

double ozaki_mxp_hpl_error_general(int N, int nrhs,
                                   const double *A, int lda,
                                   const double *X, int ldx,
                                   const double *B, int ldb) {
    return mxp_hpl_error(0, N, nrhs, A, lda, X, ldx, B, ldb);
}

double ozaki_mxp_hpl_error_sym_lower(int N, int nrhs,
                                     const double *A, int lda,
                                     const double *X, int ldx,
                                     const double *B, int ldb) {
    return mxp_hpl_error(1, N, nrhs, A, lda, X, ldx, B, ldb);
}
