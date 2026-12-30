/* =========================================================================
 * Level-2 BLAS: DGEMV & DSYMV (Strictly Lower/Upper Safe)
 * ========================================================================= */

typedef struct {
    int           cm_trans; /* logical ColMajor: 0=NoTrans (m_eff x n_eff), 1=Trans */
    size_t        M, N;     /* logical dimensions after layout conversion */
    double        alpha;
    const double *A;
    size_t        lda;
    const double *x;
    ptrdiff_t     incx;
    double        beta;
    double       *y;
    ptrdiff_t     incy;
} dgemv_mt_ctx_t;

static void scale_vec(size_t len, double beta, double *y, ptrdiff_t incy) {
    if (beta == 1.0) return;
    if (incy == 1) {
        if (beta == 0.0) {
            memset(y, 0, len * sizeof(double));
        } else {
            __m512d vb = _mm512_set1_pd(beta);
            size_t i = 0;
            for (; i + 8 <= len; i += 8) {
                _mm512_storeu_pd(y + i, _mm512_mul_pd(_mm512_loadu_pd(y + i), vb));
            }
            for (; i < len; ++i) y[i] *= beta;
        }
    } else {
        if (beta == 0.0) {
            for (size_t i = 0; i < len; ++i) y[(ptrdiff_t)i * incy] = 0.0;
        } else {
            for (size_t i = 0; i < len; ++i) y[(ptrdiff_t)i * incy] *= beta;
        }
    }
}

static void dgemv_mt_worker(ozaki_amx_plan_t *plan, int tid, void *raw) {
    dgemv_mt_ctx_t *ctx = (dgemv_mt_ctx_t *)raw;
    int nt = plan ? plan_active_nt(plan) : 1;
    int ltid = tid;

    if (ctx->cm_trans == 0) {
        /* ColMajor NoTrans: y(M) += alpha * A(M x N) * x(N), partition rows i0..i1 */
        size_t i0, i1;
        split_range(ctx->M, nt, ltid, &i0, &i1);
        size_t mr = i1 - i0;
        if (mr == 0) return;
        double *ys = ctx->y + (ptrdiff_t)i0 * ctx->incy;
        scale_vec(mr, ctx->beta, ys, ctx->incy);
        if (ctx->alpha == 0.0 || ctx->N == 0) return;

        if (ctx->incy == 1) {
            /* Invert to L1d row blocks (2048 rows = 16 KiB of y) x sequential col pairs (eliminates 2^17 L1/TLB thrash) */
            for (size_t ib = i0; ib < i1; ib += 2048u) {
                size_t ib_end = min_sz(ib + 2048u, i1);
                size_t j = 0;
                for (; j + 2u <= ctx->N; j += 2u) {
                    __m512d vx0 = _mm512_set1_pd(ctx->x[(ptrdiff_t)(j + 0u) * ctx->incx] * ctx->alpha);
                    __m512d vx1 = _mm512_set1_pd(ctx->x[(ptrdiff_t)(j + 1u) * ctx->incx] * ctx->alpha);
                    const double *c0 = ctx->A + (j + 0u) * ctx->lda;
                    const double *c1 = ctx->A + (j + 1u) * ctx->lda;
                    size_t i = ib;
                    for (; i + 32u <= ib_end; i += 32u) {
                        __m512d y0 = _mm512_loadu_pd(ctx->y + i +  0u);
                        __m512d y1 = _mm512_loadu_pd(ctx->y + i +  8u);
                        __m512d y2 = _mm512_loadu_pd(ctx->y + i + 16u);
                        __m512d y3 = _mm512_loadu_pd(ctx->y + i + 24u);
                        y0 = _mm512_fmadd_pd(_mm512_loadu_pd(c0 + i +  0u), vx0, y0);
                        y1 = _mm512_fmadd_pd(_mm512_loadu_pd(c0 + i +  8u), vx0, y1);
                        y2 = _mm512_fmadd_pd(_mm512_loadu_pd(c0 + i + 16u), vx0, y2);
                        y3 = _mm512_fmadd_pd(_mm512_loadu_pd(c0 + i + 24u), vx0, y3);
                        y0 = _mm512_fmadd_pd(_mm512_loadu_pd(c1 + i +  0u), vx1, y0);
                        y1 = _mm512_fmadd_pd(_mm512_loadu_pd(c1 + i +  8u), vx1, y1);
                        y2 = _mm512_fmadd_pd(_mm512_loadu_pd(c1 + i + 16u), vx1, y2);
                        y3 = _mm512_fmadd_pd(_mm512_loadu_pd(c1 + i + 24u), vx1, y3);
                        _mm512_storeu_pd(ctx->y + i +  0u, y0);
                        _mm512_storeu_pd(ctx->y + i +  8u, y1);
                        _mm512_storeu_pd(ctx->y + i + 16u, y2);
                        _mm512_storeu_pd(ctx->y + i + 24u, y3);
                    }
                    for (; i + 8u <= ib_end; i += 8u) {
                        __m512d y0 = _mm512_loadu_pd(ctx->y + i);
                        y0 = _mm512_fmadd_pd(_mm512_loadu_pd(c0 + i), vx0, y0);
                        y0 = _mm512_fmadd_pd(_mm512_loadu_pd(c1 + i), vx1, y0);
                        _mm512_storeu_pd(ctx->y + i, y0);
                    }
                    for (; i < ib_end; ++i) {
                        ctx->y[i] += c0[i] * (ctx->x[(ptrdiff_t)(j + 0u) * ctx->incx] * ctx->alpha)
                                   + c1[i] * (ctx->x[(ptrdiff_t)(j + 1u) * ctx->incx] * ctx->alpha);
                    }
                }
                if (j < ctx->N) {
                    double ax = ctx->x[(ptrdiff_t)j * ctx->incx] * ctx->alpha;
                    __m512d vx = _mm512_set1_pd(ax);
                    const double *cj = ctx->A + j * ctx->lda;
                    size_t i = ib;
                    for (; i + 8u <= ib_end; i += 8u) {
                        _mm512_storeu_pd(ctx->y + i,
                            _mm512_fmadd_pd(_mm512_loadu_pd(cj + i), vx, _mm512_loadu_pd(ctx->y + i)));
                    }
                    for (; i < ib_end; ++i) ctx->y[i] += cj[i] * ax;
                }
            }
        } else {
            for (size_t i = i0; i < i1; ++i) {
                double sum = 0.0;
                for (size_t j = 0; j < ctx->N; ++j) {
                    sum += ctx->A[j * ctx->lda + i] * ctx->x[(ptrdiff_t)j * ctx->incx];
                }
                ctx->y[(ptrdiff_t)i * ctx->incy] += ctx->alpha * sum;
            }
        }
    } else {
        /* ColMajor Trans: y(N) += alpha * A(M x N)^T * x(M), partition columns j0..j1 */
        size_t j0, j1;
        split_range(ctx->N, nt, ltid, &j0, &j1);
        for (size_t j = j0; j < j1; ++j) {
            const double *col = ctx->A + j * ctx->lda;
            double dot = 0.0;
            if (ctx->alpha != 0.0 && ctx->M > 0) {
                if (ctx->incx == 1) {
                    __m512d vd0 = _mm512_setzero_pd(), vd1 = _mm512_setzero_pd();
                    size_t i = 0;
                    for (; i + 16 <= ctx->M; i += 16) {
                        vd0 = _mm512_fmadd_pd(_mm512_loadu_pd(col + i),
                                              _mm512_loadu_pd(ctx->x + i), vd0);
                        vd1 = _mm512_fmadd_pd(_mm512_loadu_pd(col + i + 8),
                                              _mm512_loadu_pd(ctx->x + i + 8), vd1);
                    }
                    __m512d vd = _mm512_add_pd(vd0, vd1);
                    if (i + 8 <= ctx->M) {
                        vd = _mm512_fmadd_pd(_mm512_loadu_pd(col + i),
                                             _mm512_loadu_pd(ctx->x + i), vd);
                        i += 8;
                    }
                    dot = _mm512_reduce_add_pd(vd);
                    for (; i < ctx->M; ++i) dot += col[i] * ctx->x[i];
                } else {
                    for (size_t i = 0; i < ctx->M; ++i) {
                        dot += col[i] * ctx->x[(ptrdiff_t)i * ctx->incx];
                    }
                }
            }
            double *yp = &ctx->y[(ptrdiff_t)j * ctx->incy];
            if (ctx->beta == 0.0) *yp = ctx->alpha * dot;
            else *yp = ctx->alpha * dot + ctx->beta * (*yp);
        }
    }
}

static inline const double *blas_vec_start_c(const double *v, size_t len, ptrdiff_t inc) {
    return (inc > 0 || len == 0) ? v : (v + (1 - (ptrdiff_t)len) * inc);
}

static inline double *blas_vec_start_m(double *v, size_t len, ptrdiff_t inc) {
    return (inc > 0 || len == 0) ? v : (v + (1 - (ptrdiff_t)len) * inc);
}

int ozaki_avx512_dgemv_plan(ozaki_amx_plan_t *plan,
                            int layout, int trans,
                            size_t M, size_t N,
                            double alpha,
                            const double *A, size_t lda,
                            const double *x, ptrdiff_t incx,
                            double beta,
                            double *y, ptrdiff_t incy) {
    if (layout != OZAKI_ROW_MAJOR && layout != OZAKI_COL_MAJOR) return -1;
    int t = norm_trans_real(trans);
    if (t < 0 || incx == 0 || incy == 0) return -1;
    if (M == 0 || N == 0) {
        size_t leny = (t == 0) ? M : N;
        if (leny > 0 && y) scale_vec(leny, beta, blas_vec_start_m(y, leny, incy), incy);
        return 0;
    }
    if (!A || !x || !y) return -1;

    int cm_trans;
    size_t cm_M, cm_N;
    if (layout == OZAKI_COL_MAJOR) {
        cm_trans = t; cm_M = M; cm_N = N;
    } else {
        /* RowMajor(M x N) op(A) == ColMajor(N x M) op'(A) */
        cm_trans = !t; cm_M = N; cm_N = M;
    }
    if (lda < cm_M) return -1;

    size_t lenx = (cm_trans == 0) ? cm_N : cm_M;
    size_t leny = (cm_trans == 0) ? cm_M : cm_N;
    const double *xs = blas_vec_start_c(x, lenx, incx);
    double *ys = blas_vec_start_m(y, leny, incy);

    dgemv_mt_ctx_t ctx = {cm_trans, cm_M, cm_N, alpha, A, lda, xs, incx, beta, ys, incy};
    int nt = plan ? plan_active_nt(plan) : 1;
    if (!plan || nt <= 1 || (double)M * (double)N < 6.5e4) {
        dgemv_mt_worker(NULL, 0, &ctx);
    } else {
        ozaki_amx_plan_run(plan, dgemv_mt_worker, &ctx);
    }
    return 0;
}

typedef struct {
    int             uplo;
    size_t          N;
    double          alpha;
    const double   *A;
    size_t          lda;
    const double   *x_buf;
    double          beta;
    double         *y;
    ptrdiff_t       incy;
    double         *y_priv;
    size_t          stride_n;
    fp64_spin_bar_t bar;
} dsymv_mt_ctx_t;

static void dsymv_mt_worker(ozaki_amx_plan_t *plan, int tid, void *raw) {
    dsymv_mt_ctx_t *ctx = (dsymv_mt_ctx_t *)raw;
    int nt = plan ? plan_active_nt(plan) : 1;
    int ltid = tid;
    uint64_t sense = 0;

    const size_t N = ctx->N;
    double *yp = ctx->y_priv + (size_t)ltid * ctx->stride_n;
    memset(yp, 0, N * sizeof(double));

    /* Load-balanced triangular split of columns j0 .. j1 */
    size_t j0, j1;
    if (ctx->uplo == OZAKI_LOWER) {
        /* weight of [0..j) = N^2 - (N-j)^2 => (N-j) = N * sqrt(1 - t/nt) */
        j0 = (ltid == 0) ? 0u : (N - (size_t)llround((double)N * sqrt(1.0 - (double)ltid / (double)nt)));
        j1 = (ltid + 1 == nt) ? N : (N - (size_t)llround((double)N * sqrt(1.0 - (double)(ltid + 1) / (double)nt)));
    } else {
        j0 = (ltid == 0) ? 0u : (size_t)llround((double)N * sqrt((double)ltid / (double)nt));
        j1 = (ltid + 1 == nt) ? N : (size_t)llround((double)N * sqrt((double)(ltid + 1) / (double)nt));
    }
    if (j1 > N) j1 = N;
    if (j0 > j1) j0 = j1;

    const double *xb = ctx->x_buf;
    for (size_t j = j0; j < j1; ++j) {
        const double *col = ctx->A + j * ctx->lda;
        double xj = xb[j];
        __m512d vxj = _mm512_set1_pd(xj);
        __m512d vdot = _mm512_setzero_pd();

        if (ctx->uplo == OZAKI_LOWER) {
            double diag = col[j];
            size_t i = j + 1u;
            for (; i + 8 <= N; i += 8) {
                __m512d av = _mm512_loadu_pd(col + i);
                vdot = _mm512_fmadd_pd(av, _mm512_loadu_pd(xb + i), vdot);
                _mm512_storeu_pd(yp + i, _mm512_fmadd_pd(av, vxj, _mm512_loadu_pd(yp + i)));
            }
            double dot = _mm512_reduce_add_pd(vdot);
            for (; i < N; ++i) {
                double a = col[i];
                dot += a * xb[i];
                yp[i] += a * xj;
            }
            yp[j] += diag * xj + dot;
        } else {
            size_t i = 0;
            for (; i + 8 <= j; i += 8) {
                __m512d av = _mm512_loadu_pd(col + i);
                vdot = _mm512_fmadd_pd(av, _mm512_loadu_pd(xb + i), vdot);
                _mm512_storeu_pd(yp + i, _mm512_fmadd_pd(av, vxj, _mm512_loadu_pd(yp + i)));
            }
            double dot = _mm512_reduce_add_pd(vdot);
            for (; i < j; ++i) {
                double a = col[i];
                dot += a * xb[i];
                yp[i] += a * xj;
            }
            yp[j] += col[j] * xj + dot;
        }
    }

    fp64_spin_bar_wait(&ctx->bar, &sense);

    size_t r0, r1;
    split_range(N, nt, ltid, &r0, &r1);
    for (size_t i = r0; i < r1; ++i) {
        double sum = 0.0;
        for (int t = 0; t < nt; ++t) {
            sum += ctx->y_priv[(size_t)t * ctx->stride_n + i];
        }
        double *dst = &ctx->y[(ptrdiff_t)i * ctx->incy];
        if (ctx->beta == 0.0) *dst = ctx->alpha * sum;
        else *dst = ctx->alpha * sum + ctx->beta * (*dst);
    }
}

int ozaki_avx512_dsymv_plan(ozaki_amx_plan_t *plan,
                            int uplo, size_t N,
                            double alpha,
                            const double *A, size_t lda,
                            const double *x, ptrdiff_t incx,
                            double beta,
                            double *y, ptrdiff_t incy) {
    int u = norm_uplo(uplo);
    if (u < 0 || incx == 0 || incy == 0) return -1;
    if (N == 0) return 0;
    if (!A || !x || !y || lda < N) return -1;

    const double *xs = blas_vec_start_c(x, N, incx);
    double *ys = blas_vec_start_m(y, N, incy);
    if (alpha == 0.0) {
        scale_vec(N, beta, ys, incy);
        return 0;
    }

    int nt = plan ? plan_active_nt(plan) : 1;
    if (!plan || nt <= 1 || N < 128u) nt = 1;

    size_t stride_n = (N + 7u) & ~(size_t)7u;
    size_t need_bytes = ((size_t)nt * stride_n + ((incx == 1) ? 0u : stride_n)) * sizeof(double);
    void *ws = NULL;
    int ws_slot = -1;
    if (acquire_ws_buf(plan, need_bytes, &ws, &ws_slot) != 0) return -1;

    double *x_buf = (double *)xs;
    double *y_priv = (double *)ws;
    if (incx != 1) {
        x_buf = (double *)ws + (size_t)nt * stride_n;
        for (size_t i = 0; i < N; ++i) x_buf[i] = xs[(ptrdiff_t)i * incx];
    }

    dsymv_mt_ctx_t ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.uplo = u; ctx.N = N; ctx.alpha = alpha; ctx.A = A; ctx.lda = lda;
    ctx.x_buf = x_buf; ctx.beta = beta; ctx.y = ys; ctx.incy = incy;
    ctx.y_priv = y_priv; ctx.stride_n = stride_n;
    fp64_spin_bar_init(&ctx.bar, nt);

    if (nt <= 1) dsymv_mt_worker(NULL, 0, &ctx);
    else ozaki_amx_plan_run(plan, dsymv_mt_worker, &ctx);

    release_ws_buf(ws, ws_slot);
    return 0;
}
