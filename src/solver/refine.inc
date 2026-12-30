/* ============================================================================
 * 4. Raw Fortran Triangular Preconditioner Apply & True-FP64 Krylov IR
 * ============================================================================ */

typedef struct {
    int is_sym;       /* 0 = LU, 1 = Cholesky */
    int is_f32;       /* 1 = FP32 factors (Af), 0 = FP64 factors (Ad) */
    int N;
    int ld_ad;        /* Leading dimension of Af / Ad (padded when >= N) */
    int scale_exp;    /* Power-of-2 matrix equilibration exponent (Ad = A * 2^scale_exp) */
    int solve_nt;     /* Fallback MKL triangular solve threads (N < 2048 or disabled) */
    int full_nt;      /* Full thread count for blocked 64-core strsv/dtrsv gemv strips */
    int trsv_blk;     /* Tile size B for blocked strsv/dtrsv (default 512, 0 = raw MKL) */
    float  *Af;
    double *Ad;
    int *ipiv;
    float *tmp_f32;
    int use_native;
    ozaki_amx_plan_t *native_plan0;
    ozaki_amx_plan_t *native_plan1;
    ozaki_blas_ctx_t *oz_ctx;
} mxp_precond_t;

/* Apply ColMajor X_dst(m x n) -= op(A_off)(m x k) * X_src(k x n) via RowMajor ozaki_numa_dgemm_ex,
 * with workspace-error propagation, plan refresh, and AVX-512 fallback. */
static int mxp_rec_amx_trsm_update(ozaki_blas_ctx_t *ctx,
                                   ozaki_amx_plan_t **p0_io, ozaki_amx_plan_t **p1_io,
                                   int trans_a, int m, int n, int k,
                                   const double *A_off, int ldA,
                                   const double *X_src, double *X_dst, int ldX, int s) {
    int orc = ozaki_numa_dgemm_ex(ctx, OZAKI_NO_TRANS, trans_a,
                                  n, m, k, -1.0,
                                  X_src, ldX, A_off, ldA, 1.0, X_dst, ldX, s, NULL, NULL);
    if (orc == OZAKI_ERR_WORKSPACE) {
        if (p0_io) *p0_io = NULL;
        if (p1_io) *p1_io = NULL;
        return OZAKI_ERR_WORKSPACE;
    }
    int grc = ozaki_numa_get_plans_internal(ctx, 1, p0_io, p1_io);
    if (grc != 0 || !p0_io || !*p0_io) {
        if (p0_io) *p0_io = NULL;
        if (p1_io) *p1_io = NULL;
        return (grc == OZAKI_ERR_WORKSPACE) ? OZAKI_ERR_WORKSPACE : -1;
    }
    if (orc != 0 &&
        ozaki_avx512_dgemm_dual(*p0_io, *p1_io, OZAKI_COL_MAJOR,
                                trans_a, OZAKI_NO_TRANS,
                                (size_t)m, (size_t)n, (size_t)k, -1.0,
                                A_off, (size_t)ldA, X_src, (size_t)ldX,
                                1.0, X_dst, (size_t)ldX) != 0)
        return -1;
    return 0;
}

static int mxp_rec_amx_trsm_left(ozaki_blas_ctx_t *ctx,
                                 ozaki_amx_plan_t **p0_io, ozaki_amx_plan_t **p1_io,
                                 int mode, int M, int nrhs,
                                 const double *A, int ldA,
                                 double *X, int ldX, int s, int base_m) {
    if (M <= 0 || nrhs <= 0) return 0;
    if (!ctx || M <= base_m) {
        ozaki_amx_plan_t *p0 = p0_io ? *p0_io : NULL;
        ozaki_amx_plan_t *p1 = p1_io ? *p1_io : NULL;
        if (mode == 0)
            return ozaki_avx512_dtrsm_left_lower_unit_dual(p0, p1, (size_t)M, (size_t)nrhs, 1.0,
                                                           A, (size_t)ldA, X, (size_t)ldX);
        if (mode == 1)
            return ozaki_avx512_dtrsm_left_lower_nonunit_dual(p0, p1, (size_t)M, (size_t)nrhs, 1.0,
                                                              A, (size_t)ldA, X, (size_t)ldX);
        if (mode == 2)
            return ozaki_avx512_dtrsm_left_upper_nonunit_dual(p0, p1, (size_t)M, (size_t)nrhs, 1.0,
                                                              A, (size_t)ldA, X, (size_t)ldX);
        return ozaki_avx512_dtrsm_left_lower_trans_dual(p0, p1, (size_t)M, (size_t)nrhs, 1.0,
                                                        A, (size_t)ldA, X, (size_t)ldX);
    }

    int m1 = ((M / 2) + 31) & ~63;
    if (m1 < 128 || m1 >= M - 128) m1 = M / 2;
    int m2 = M - m1;
    const double *A11 = A;
    const double *A22 = A + (size_t)m1 * (size_t)ldA + (size_t)m1;
    double *X1 = X;
    double *X2 = X + (size_t)m1;

    if (mode == 0 || mode == 1) {
        int rrc = mxp_rec_amx_trsm_left(ctx, p0_io, p1_io, mode, m1, nrhs, A11, ldA, X1, ldX, s, base_m);
        if (rrc != 0) return rrc;
        rrc = mxp_rec_amx_trsm_update(ctx, p0_io, p1_io, OZAKI_NO_TRANS, m2, nrhs, m1,
                                      A + (size_t)m1, ldA, X1, X2, ldX, s);
        if (rrc != 0) return rrc;
        return mxp_rec_amx_trsm_left(ctx, p0_io, p1_io, mode, m2, nrhs, A22, ldA, X2, ldX, s, base_m);
    }

    int rrc = mxp_rec_amx_trsm_left(ctx, p0_io, p1_io, mode, m2, nrhs, A22, ldA, X2, ldX, s, base_m);
    if (rrc != 0) return rrc;
    const int is_lt = (mode == 3);
    const double *A_off = is_lt ? (A + (size_t)m1) : (A + (size_t)m1 * (size_t)ldA);
    rrc = mxp_rec_amx_trsm_update(ctx, p0_io, p1_io, is_lt ? OZAKI_TRANS : OZAKI_NO_TRANS,
                                  m1, nrhs, m2, A_off, ldA, X2, X1, ldX, s);
    if (rrc != 0) return rrc;
    return mxp_rec_amx_trsm_left(ctx, p0_io, p1_io, mode, m1, nrhs, A11, ldA, X1, ldX, s, base_m);
}

static int mxp_solve_factors_native_ex(ozaki_blas_ctx_t *oz_ctx,
                                       ozaki_amx_plan_t **plan0_io, ozaki_amx_plan_t **plan1_io,
                                       int is_sym_lower, int N, int nrhs,
                                       const double *Aw, int ld_aw, const int *ipiv,
                                       double *X, int ld_x, int trsv_blk) {
    ozaki_amx_plan_t *plan0 = plan0_io ? *plan0_io : NULL;
    ozaki_amx_plan_t *plan1 = plan1_io ? *plan1_io : NULL;
    if (!plan0 || N <= 0 || nrhs <= 0 || !Aw || ld_aw < N || !X || ld_x < N) return -1;
    size_t blk = (trsv_blk > 0) ? (size_t)trsv_blk : 512u;

    if (!is_sym_lower) {
        if (!ipiv) return -1;
        int rc = (plan1 && nrhs >= 256)
            ? ozaki_avx512_dlaswp_dual(plan0, plan1, (size_t)nrhs, X, (size_t)ld_x, 1, (size_t)N, ipiv, 1)
            : ozaki_avx512_dlaswp_plan(plan0, (size_t)nrhs, X, (size_t)ld_x, 1, (size_t)N, ipiv, 1);
        if (rc != 0) return -1;
    }

    if (nrhs >= 4) {
        /* A null update context selects the same AVX-512 leaf directly. */
        ozaki_blas_ctx_t *updates = nrhs >= 512 && N >= 4096 ? oz_ctx : NULL;
        ozaki_amx_plan_t **p1 = plan1_io ? plan1_io : &plan1;
        int fwd = is_sym_lower ? 1 : 0, bwd = is_sym_lower ? 3 : 2;
        int rc = mxp_rec_amx_trsm_left(updates, plan0_io, p1, fwd, N, nrhs, Aw, ld_aw, X, ld_x, 16, 1024);
        if (rc) return rc;
        return mxp_rec_amx_trsm_left(updates, plan0_io, p1, bwd, N, nrhs, Aw, ld_aw, X, ld_x, 16, 1024);
    }

    /* Small nrhs (1..3): per-column blocked DTRSV. */
    for (int c = 0; c < nrhs; ++c) {
        double *xc = X + (size_t)c * (size_t)ld_x;
        if (ozaki_avx512_dtrsv_blocked_plan(plan0, OZAKI_LOWER, OZAKI_NO_TRANS,
                                            is_sym_lower ? OZAKI_NON_UNIT : OZAKI_UNIT,
                                            (size_t)N, Aw, (size_t)ld_aw, xc, 1, blk) != 0) return -1;
        if (ozaki_avx512_dtrsv_blocked_plan(plan0,
                                            is_sym_lower ? OZAKI_LOWER : OZAKI_UPPER,
                                            is_sym_lower ? OZAKI_TRANS : OZAKI_NO_TRANS,
                                            OZAKI_NON_UNIT, (size_t)N, Aw, (size_t)ld_aw, xc, 1, blk) != 0)
            return -1;
    }
    return 0;
}

#if OZAKI_MXP_ENABLE_MKL
/* 1-thread contiguous stride-1 diagonal block triangular solve (B x B fits in L1/L2, ~15 us).
 * Strict lower-triangle-only when is_lower == 1 (never reads strict upper triangle!). */
static int mxp_diag_trsv_f32(int is_lower, int is_trans, int is_unit,
                             int n, const float *A, int lda, float *x) {
    if (is_lower && !is_trans) {
        for (int c = 0; c < n; ++c) {
            const float *col = A + (size_t)c * (size_t)lda;
            float xc = x[c];
            if (!is_unit) {
                float d = col[c];
                if (!isfinite(d) || d == 0.0f) return -1;
                xc /= d;
                x[c] = xc;
            }
            if (xc != 0.0f) {
                for (int i = c + 1; i < n; ++i) x[i] -= col[i] * xc;
            }
        }
        return 0;
    }
    if (!is_lower && !is_trans) {
        for (int c = n - 1; c >= 0; --c) {
            const float *col = A + (size_t)c * (size_t)lda;
            float d = col[c];
            if (!isfinite(d) || d == 0.0f) return -1;
            float xc = x[c] / d;
            x[c] = xc;
            if (xc != 0.0f) {
                for (int i = 0; i < c; ++i) x[i] -= col[i] * xc;
            }
        }
        return 0;
    }
    /* is_lower && is_trans: L^T * x = b (reads strictly i >= c in lower triangle) */
    for (int c = n - 1; c >= 0; --c) {
        const float *col = A + (size_t)c * (size_t)lda;
        float d = col[c];
        if (!isfinite(d) || d == 0.0f) return -1;
        float sum = x[c];
        for (int i = c + 1; i < n; ++i) sum -= col[i] * x[i];
        x[c] = sum / d;
    }
    return 0;
}

static int mxp_diag_trsv_f64(int is_lower, int is_trans, int is_unit,
                             int n, const double *A, int lda, double *x) {
    if (is_lower && !is_trans) {
        for (int c = 0; c < n; ++c) {
            const double *col = A + (size_t)c * (size_t)lda;
            double xc = x[c];
            if (!is_unit) {
                double d = col[c];
                if (!isfinite(d) || d == 0.0) return -1;
                xc /= d;
                x[c] = xc;
            }
            if (xc != 0.0) {
                for (int i = c + 1; i < n; ++i) x[i] -= col[i] * xc;
            }
        }
        return 0;
    }
    if (!is_lower && !is_trans) {
        for (int c = n - 1; c >= 0; --c) {
            const double *col = A + (size_t)c * (size_t)lda;
            double d = col[c];
            if (!isfinite(d) || d == 0.0) return -1;
            double xc = x[c] / d;
            x[c] = xc;
            if (xc != 0.0) {
                for (int i = 0; i < c; ++i) x[i] -= col[i] * xc;
            }
        }
        return 0;
    }
    /* is_lower && is_trans: L^T * x = b (reads strictly i >= c in lower triangle) */
    for (int c = n - 1; c >= 0; --c) {
        const double *col = A + (size_t)c * (size_t)lda;
        double d = col[c];
        if (!isfinite(d) || d == 0.0) return -1;
        double sum = x[c];
        for (int i = c + 1; i < n; ++i) sum -= col[i] * x[i];
        x[c] = sum / d;
    }
    return 0;
}

/* Blocked 64-core parallel triangular solves (tile B = 512):
 * 1T B x B diagonal trsv + full-thread gemv on trailing strips (~3-4x faster than MKL getrs/potrs at 16K/24K!). */
static int mxp_trsv_threads(int full_nt) {
    int nt = mxp_env_pos_int("OZAKI_MXP_TRSV_NT");
    return (nt > 0 && nt <= full_nt) ? nt : full_nt;
}

static int mxp_blocked_strsv(int is_sym, int N, const float *A, int lda,
                             const MKL_INT *ipiv, float *x, int full_nt, int blk) {
    if (!is_sym) {
        /* Apply LU pivots in the same order as LAPACK slaswp. */
        for (int i = 0; i < N; ++i) {
            int p = (int)ipiv[i] - 1;
            if (p >= 0 && p < N && p != i) {
                float tmp = x[i];
                x[i] = x[p];
                x[p] = tmp;
            }
        }
    }

    int trsv_nt = mxp_trsv_threads(full_nt);
    int small_nt = (trsv_nt > 16) ? 16 : trsv_nt;
    int prev_nt = mkl_set_num_threads_local(trsv_nt);
    int info = -1;

    /* Forward lower solve. Only LU has a unit diagonal. */
    for (int j = 0; j < N; j += blk) {
        int jb = (j + blk <= N) ? blk : (N - j);
        int rem = N - (j + jb);
        const float *col = A + (size_t)j * (size_t)lda;
        if (mxp_diag_trsv_f32(1, 0, !is_sym, jb, col + j, lda, x + j) != 0) goto done;
        if (rem > 0) {
            if (rem < 1024 && small_nt < trsv_nt) (void)mkl_set_num_threads_local(small_nt);
            cblas_sgemv(CblasColMajor, CblasNoTrans, rem, jb, -1.0f,
                        col + j + jb, lda, x + j, 1, 1.0f, x + j + jb, 1);
            if (rem < 1024 && small_nt < trsv_nt) (void)mkl_set_num_threads_local(trsv_nt);
        }
    }

    /* L^T updates the current block before its solve. U updates the preceding blocks after. */
    for (int j_end = N; j_end > 0; j_end -= blk) {
        int j = (j_end > blk) ? (j_end - blk) : 0;
        int jb = j_end - j;
        int rem = N - j_end;
        const float *col = A + (size_t)j * (size_t)lda;
        if (is_sym && rem > 0) {
            if (rem < 1024 && small_nt < trsv_nt) (void)mkl_set_num_threads_local(small_nt);
            cblas_sgemv(CblasColMajor, CblasTrans, rem, jb, -1.0f,
                        col + j_end, lda, x + j_end, 1, 1.0f, x + j, 1);
            if (rem < 1024 && small_nt < trsv_nt) (void)mkl_set_num_threads_local(trsv_nt);
        }
        if (mxp_diag_trsv_f32(is_sym, is_sym, 0, jb, col + j, lda, x + j) != 0) goto done;
        if (!is_sym && j > 0) {
            if (j < 1024 && small_nt < trsv_nt) (void)mkl_set_num_threads_local(small_nt);
            cblas_sgemv(CblasColMajor, CblasNoTrans, j, jb, -1.0f,
                        col, lda, x + j, 1, 1.0f, x, 1);
            if (j < 1024 && small_nt < trsv_nt) (void)mkl_set_num_threads_local(trsv_nt);
        }
    }
    info = 0;

done:
    (void)mkl_set_num_threads_local(prev_nt);
    return info;
}

static int mxp_blocked_dtrsv(int is_sym, int N, const double *A, int lda,
                             const MKL_INT *ipiv, double *x, int full_nt, int blk) {
    if (!is_sym) {
        /* Apply LU pivots in the same order as LAPACK dlaswp. */
        for (int i = 0; i < N; ++i) {
            int p = (int)ipiv[i] - 1;
            if (p >= 0 && p < N && p != i) {
                double tmp = x[i];
                x[i] = x[p];
                x[p] = tmp;
            }
        }
    }

    int trsv_nt = mxp_trsv_threads(full_nt);
    int small_nt = (trsv_nt > 16) ? 16 : trsv_nt;
    int prev_nt = mkl_set_num_threads_local(trsv_nt);
    int info = -1;

    /* Forward lower solve. Only LU has a unit diagonal. */
    for (int j = 0; j < N; j += blk) {
        int jb = (j + blk <= N) ? blk : (N - j);
        int rem = N - (j + jb);
        const double *col = A + (size_t)j * (size_t)lda;
        if (mxp_diag_trsv_f64(1, 0, !is_sym, jb, col + j, lda, x + j) != 0) goto done;
        if (rem > 0) {
            if (rem < 1024 && small_nt < trsv_nt) (void)mkl_set_num_threads_local(small_nt);
            cblas_dgemv(CblasColMajor, CblasNoTrans, rem, jb, -1.0,
                        col + j + jb, lda, x + j, 1, 1.0, x + j + jb, 1);
            if (rem < 1024 && small_nt < trsv_nt) (void)mkl_set_num_threads_local(trsv_nt);
        }
    }

    /* L^T updates the current block before its solve. U updates the preceding blocks after. */
    for (int j_end = N; j_end > 0; j_end -= blk) {
        int j = (j_end > blk) ? (j_end - blk) : 0;
        int jb = j_end - j;
        int rem = N - j_end;
        const double *col = A + (size_t)j * (size_t)lda;
        if (is_sym && rem > 0) {
            if (rem < 1024 && small_nt < trsv_nt) (void)mkl_set_num_threads_local(small_nt);
            cblas_dgemv(CblasColMajor, CblasTrans, rem, jb, -1.0,
                        col + j_end, lda, x + j_end, 1, 1.0, x + j, 1);
            if (rem < 1024 && small_nt < trsv_nt) (void)mkl_set_num_threads_local(trsv_nt);
        }
        if (mxp_diag_trsv_f64(is_sym, is_sym, 0, jb, col + j, lda, x + j) != 0) goto done;
        if (!is_sym && j > 0) {
            if (j < 1024 && small_nt < trsv_nt) (void)mkl_set_num_threads_local(small_nt);
            cblas_dgemv(CblasColMajor, CblasNoTrans, j, jb, -1.0,
                        col, lda, x + j, 1, 1.0, x, 1);
            if (j < 1024 && small_nt < trsv_nt) (void)mkl_set_num_threads_local(trsv_nt);
        }
    }
    info = 0;

done:
    (void)mkl_set_num_threads_local(prev_nt);
    return info;
}

static int mxp_solve_factors_mkl_ex(int is_sym, int N, int nrhs,
                                    const double *factors, int ldf, const int *ipiv,
                                    double *X, int ld_x,
                                    int full_nt, int solve_nt, int trsv_blk) {
    mxp_record_tier3_mkl();
    if (N >= 2048 && nrhs == 1 && trsv_blk > 0) {
        return mxp_blocked_dtrsv(is_sym, N, factors, ldf, (const MKL_INT *)ipiv, X, full_nt, trsv_blk);
    }

    int use_nt = (nrhs >= 8) ? full_nt : solve_nt;
    int prev_nt = 0;
    int info = 0;
    if (use_nt > 0) prev_nt = mkl_set_num_threads_local(use_nt);
    if (is_sym) {
        const char lower = 'L';
        dpotrs_(&lower, &N, &nrhs, factors, &ldf, X, &ld_x, &info);
    } else {
        const char no_trans = 'N';
        dgetrs_(&no_trans, &N, &nrhs, factors, &ldf, (MKL_INT *)ipiv, X, &ld_x, &info);
    }
    if (use_nt > 0) (void)mkl_set_num_threads_local(prev_nt);
    return info;
}

#endif

static int mxp_solve_f64_factors_raw(mxp_precond_t *P, int nrhs, double *X) {
    int ldf = (P->ld_ad > 0) ? P->ld_ad : P->N;
    if (P->use_native) {
        return mxp_solve_factors_native_ex(P->oz_ctx, &P->native_plan0, &P->native_plan1, P->is_sym,
                                           P->N, nrhs, P->Ad, ldf, P->ipiv, X, P->N, P->trsv_blk);
    }
#if OZAKI_MXP_ENABLE_MKL
    return mxp_solve_factors_mkl_ex(P->is_sym, P->N, nrhs, P->Ad, ldf, P->ipiv, X, P->N,
                                    P->full_nt, P->solve_nt, P->trsv_blk);
#else
    return -1;
#endif
}

static int mxp_solve_f64_factors_scaled_ex(mxp_precond_t *P, int nrhs,
                                           const double *X_orig, double *X, int *out_exps) {
    const int N = P->N;
    if (nrhs <= 0 || N <= 0) return 0;
    if (P->scale_exp == 0 && !out_exps) {
        return mxp_solve_f64_factors_raw(P, nrhs, X);
    }
    int ev_stk[256], evmax_stk[256], center_stk[256];
    uint8_t zero_stk[256];
    int *ev_arr = ev_stk, *evmax_arr = evmax_stk, *center_arr = center_stk;
    uint8_t *zero_arr = zero_stk;
    void *heap_meta = NULL;
    if (nrhs > 256) {
        heap_meta = malloc((size_t)nrhs * (3u * sizeof(int) + sizeof(uint8_t)));
        if (!heap_meta) return -1;
        ev_arr = (int *)heap_meta;
        evmax_arr = ev_arr + nrhs;
        center_arr = evmax_arr + nrhs;
        zero_arr = (uint8_t *)(center_arr + nrhs);
    }
    for (int c = 0; c < nrhs; ++c) {
        double *xc = X + (size_t)c * (size_t)N;
        int nf = 0;
        double vmin = 0.0;
        double vmax = vec_abs_range(N, xc, &vmin, &nf);
        zero_arr[c] = (!nf && vmax == 0.0) ? 1u : 0u;
        int ev = 0;
        evmax_arr[c] = (!nf && vmax > 0.0) ? ilogb(vmax) : 0;
        center_arr[c] = 0;
        if (!nf && vmax > 0.0 && vmin > 0.0) {
            int evmax = evmax_arr[c], evmin = ilogb(vmin);
            int b_lo = (evmax > 1019) ? 0 : (evmax - 1019);
            int b_hi = (evmin < -1022) ? 0 : (evmin + 1022);
            int c_ev = (evmax + evmin) / 2;
            if (c_ev < b_lo) c_ev = b_lo;
            if (c_ev > b_hi) c_ev = b_hi;
            center_arr[c] = c_ev;
            if (!out_exps) {
                /* Direct solve with globally equilibrated O(1) A': ideal ev = -scale_exp
                 * aligns b_hat with x directly (sol_exp = 0). Keep b_hat_max <= 2^600
                 * (safe_lo = evmax - 600, giving >420 bits of headroom above 2^600 even for
                 * 256-bit-spread A'); preserve b_min (ev <= b_hi) whenever [safe_lo, b_hi] is non-empty. */
                int safe_lo = evmax - 600;
                ev = -P->scale_exp;
                if (ev < safe_lo) ev = safe_lo;
                if (safe_lo <= b_hi && ev > b_hi) ev = b_hi;
            } else if (vmax < 0x1p-500 || (P->scale_exp != 0 && vmax > 0x1p+500)) {
                /* Krylov/refinement vector: proactively center when globally tiny (shifting up
                 * never underflows) or when A' is globally equilibrated to O(1). For unscaled A
                 * with large vmax, start at ev=0 to avoid underflowing mixed-scale components
                 * (e.g., 2^128*I with b=(2^1022, 2^-894)) and rely on overflow retry if needed. */
                ev = c_ev;
            }
            if (ev != 0) scale_copy_f64_vec(xc, xc, N, -ev);
        }
        ev_arr[c] = ev;
    }

    fexcept_t saved_ovf;
    if (out_exps) {
        fegetexceptflag(&saved_ovf, FE_OVERFLOW | FE_INVALID);
        feclearexcept(FE_OVERFLOW | FE_INVALID);
    }
    int rc = mxp_solve_f64_factors_raw(P, nrhs, X);
    if (rc != 0) {
        if (out_exps) fesetexceptflag(&saved_ovf, FE_OVERFLOW | FE_INVALID);
        free(heap_meta);
        return rc;
    }
    if (out_exps) {
        int had_ovf = fetestexcept(FE_OVERFLOW | FE_INVALID);
        int any_unfixed = 0;
        for (int c = 0; c < nrhs; ++c) {
            if (zero_arr[c]) continue;
            double *xc = X + (size_t)c * (size_t)N;
            /* Any non-finite or DBL_MAX saturation (including worker-thread overflow invisible
             * to caller MXCSR) or batch-level FE_OVERFLOW/FE_INVALID flags this column for retry. */
            int col_bad = (had_ovf != 0);
            for (int i = 0; i < N && !col_bad; ++i) {
                if (!isfinite(xc[i]) || fabs(xc[i]) >= DBL_MAX) col_bad = 1;
            }
            if (!col_bad) continue;
            if (!X_orig) {
                any_unfixed = 1;
                continue;
            }
            const double *orig_c = X_orig + (size_t)c * (size_t)N;
            int fixed = 0;
            /* When nrhs > 1 had batch FE_OVERFLOW/FE_INVALID, first re-check the column at its
             * original ev; then try lossless center_arr[c] (if > ev_arr[c]), then {+512, +950}. */
            const int tries[4] = { ev_arr[c], center_arr[c], evmax_arr[c] + 512, evmax_arr[c] + 950 };
            const int start_ti = (had_ovf && nrhs > 1) ? 0 : 1;
            for (int ti = start_ti; ti < 4 && !fixed; ++ti) {
                if (ti == 1 && tries[1] <= ev_arr[c]) continue;
                int ev_try = tries[ti];
                scale_copy_f64_vec(orig_c, xc, N, -ev_try);
                feclearexcept(FE_OVERFLOW | FE_INVALID);
                if (mxp_solve_f64_factors_raw(P, 1, xc) != 0) break;
                int ovf_c = fetestexcept(FE_OVERFLOW | FE_INVALID);
                int bad_c = ovf_c;
                for (int i = 0; i < N && !bad_c; ++i) {
                    if (!isfinite(xc[i]) || fabs(xc[i]) >= DBL_MAX) bad_c = 1;
                }
                if (!bad_c) {
                    ev_arr[c] = ev_try;
                    fixed = 1;
                }
            }
            if (!fixed) any_unfixed = 1;
        }
        fesetexceptflag(&saved_ovf, FE_OVERFLOW | FE_INVALID);
        if (any_unfixed) {
            free(heap_meta);
            return -1;
        }
    }

    for (int c = 0; c < nrhs; ++c) {
        double *xc = X + (size_t)c * (size_t)N;
        int sol_exp = zero_arr[c] ? 0 : (ev_arr[c] + P->scale_exp);
        if (out_exps) {
            out_exps[c] = sol_exp;
        } else if (sol_exp != 0) {
            for (int i = 0; i < N; ++i) xc[i] = ldexp(xc[i], sol_exp);
        }
    }
    free(heap_meta);
    return 0;
}

static int mxp_solve_f64_factors(mxp_precond_t *P, int nrhs, double *X) {
    return mxp_solve_f64_factors_scaled_ex(P, nrhs, NULL, X, NULL);
}

#if OZAKI_MXP_ENABLE_MKL
static inline void scale_f64_vec_to_f32(const double *src, float *dst, int N, int ev) {
    if (ev >= -1022 && ev <= 1022) {
        cvt_f64_vec_to_f32(src, dst, N, ldexp(1.0, -ev));
    } else {
        for (int i = 0; i < N; ++i) dst[i] = (float)ldexp(src[i], -ev);
    }
}

static int mxp_unscale_f32_col(int N, const float *vf, int tot_exp, double *z_out, int *out_exp) {
#if defined(__clang__)
#pragma clang fp contract(off) reassociate(off)
#endif
    if (out_exp) {
        for (int i = 0; i < N; ++i) {
            double val = (double)vf[i];
            if (!isfinite(val)) return -1;
            z_out[i] = val;
        }
        *out_exp = tot_exp;
        return 0;
    }
    if (tot_exp >= -1022 && tot_exp <= 1023) {
        double scale_back = ldexp(1.0, tot_exp);
        for (int i = 0; i < N; ++i) {
            double val = (double)vf[i] * scale_back;
            if (!isfinite(val)) return -1;
            z_out[i] = val;
        }
    } else {
        for (int i = 0; i < N; ++i) {
            double val = ldexp((double)vf[i], tot_exp);
            if (!isfinite(val)) return -1;
            z_out[i] = val;
        }
    }
    return 0;
}
#endif

static int precond_apply_scaled(mxp_precond_t *P, const double *v_in, double *z_out, int *out_exp) {
    const int N = P->N;
    if (out_exp) *out_exp = 0;
    int nf = 0;
    double vmax = vec_inf_norm(N, v_in, &nf);
    if (nf) return -1;
    if (vmax == 0.0) {
        memset(z_out, 0, (size_t)N * sizeof(double));
        return 0;
    }

#if OZAKI_MXP_ENABLE_MKL
    if (P->is_f32) {
        const int use_blocked = (N >= 2048 && P->trsv_blk > 0);
        int n_mkl = N, ld_af = (P->ld_ad > 0) ? P->ld_ad : N, one = 1, info = 0;
        char tr_n = 'N', uplo_l = 'L';
        int ev = ilogb(vmax);
        float *vf = P->tmp_f32;
        scale_f64_vec_to_f32(v_in, vf, N, ev);

        if (use_blocked) {
            int brc = mxp_blocked_strsv(P->is_sym, N, P->Af, ld_af, P->ipiv, vf,
                                       P->full_nt, P->trsv_blk);
            if (brc != 0) return -1;
        } else {
            /* Raw Fortran sgetrs_/spotrs_ bypasses LAPACKE's single-threaded O(N^2) nancheck! */
            int prev_nt = 0;
            if (P->solve_nt > 0) prev_nt = mkl_set_num_threads_local(P->solve_nt);
            if (P->is_sym) {
                spotrs_(&uplo_l, &n_mkl, &one, P->Af, &ld_af, vf, &n_mkl, &info);
            } else {
                sgetrs_(&tr_n, &n_mkl, &one, P->Af, &ld_af, P->ipiv, vf, &n_mkl, &info);
            }
            if (P->solve_nt > 0) (void)mkl_set_num_threads_local(prev_nt);
            if (info != 0) return -1;
        }

        return mxp_unscale_f32_col(N, vf, ev + P->scale_exp, z_out, out_exp);
    }
#endif

    memcpy(z_out, v_in, (size_t)N * sizeof(double));
    if (mxp_solve_f64_factors_scaled_ex(P, 1, v_in, z_out, out_exp) != 0) return -1;
    for (int i = 0; i < N; ++i) {
        if (!isfinite(z_out[i])) return -1;
    }
    return 0;
}

/* Simultaneous multi-RHS preconditioner apply: Z_out(N x ncols) = M^{-1} * V_in(N x ncols).
 * Uses BLAS-3 TRSM (sgetrs/spotrs with per-column power-of-2 equilibration in Stage 1,
 * dual-socket AVX-512/AMX DTRSM in native Stage 3, or MKL dgetrs/dpotrs in Stage 2). */
static int precond_apply_batch_scaled(mxp_precond_t *P, int ncols,
                                      const double *V_in, double *Z_out, int *out_exps) {
    const int N = P->N;
    if (ncols <= 0) return 0;
    if (ncols < 4) {
        for (int c = 0; c < ncols; ++c) {
            if (precond_apply_scaled(P, V_in + (size_t)c * (size_t)N,
                                     Z_out + (size_t)c * (size_t)N,
                                     out_exps ? out_exps + c : NULL) != 0)
                return -1;
        }
        return 0;
    }

#if OZAKI_MXP_ENABLE_MKL
    if (P->is_f32) {
        float *Vf = (float *)malloc((size_t)N * (size_t)ncols * sizeof(float));
        int *col_ev = (int *)malloc((size_t)ncols * sizeof(int));
        uint8_t *col_zero = (uint8_t *)calloc((size_t)ncols, 1u);
        if (!Vf || !col_ev || !col_zero) {
            free(Vf); free(col_ev); free(col_zero);
            return -1;
        }
        int any_nz = 0;
        for (int c = 0; c < ncols; ++c) {
            const double *vc = V_in + (size_t)c * (size_t)N;
            float *vfc = Vf + (size_t)c * (size_t)N;
            int nf = 0;
            double vmax = vec_inf_norm(N, vc, &nf);
            if (nf) {
                free(Vf); free(col_ev); free(col_zero);
                return -1;
            }
            if (vmax == 0.0) {
                col_zero[c] = 1;
                col_ev[c] = 0;
                memset(vfc, 0, (size_t)N * sizeof(float));
            } else {
                any_nz = 1;
                int ev = ilogb(vmax);
                col_ev[c] = ev;
                scale_f64_vec_to_f32(vc, vfc, N, ev);
            }
        }
        if (!any_nz) {
            memset(Z_out, 0, (size_t)N * (size_t)ncols * sizeof(double));
            if (out_exps) memset(out_exps, 0, (size_t)ncols * sizeof(int));
            free(Vf); free(col_ev); free(col_zero);
            return 0;
        }

        int n_mkl = N, nr_mkl = ncols, ld_af = (P->ld_ad > 0) ? P->ld_ad : N, info = 0;
        char tr_n = 'N', uplo_l = 'L';
        int use_nt = (ncols >= 8) ? P->full_nt : P->solve_nt;
        int prev_nt = (use_nt > 0) ? mkl_set_num_threads_local(use_nt) : 0;
        if (P->is_sym) {
            spotrs_(&uplo_l, &n_mkl, &nr_mkl, P->Af, &ld_af, Vf, &n_mkl, &info);
        } else {
            sgetrs_(&tr_n, &n_mkl, &nr_mkl, P->Af, &ld_af, P->ipiv, Vf, &n_mkl, &info);
        }
        if (use_nt > 0) (void)mkl_set_num_threads_local(prev_nt);
        if (info != 0) {
            free(Vf); free(col_ev); free(col_zero);
            return -1;
        }

        int rc = 0;
        for (int c = 0; c < ncols && rc == 0; ++c) {
            double *zc = Z_out + (size_t)c * (size_t)N;
            if (col_zero[c]) {
                memset(zc, 0, (size_t)N * sizeof(double));
                if (out_exps) out_exps[c] = 0;
                continue;
            }
            rc = mxp_unscale_f32_col(N, Vf + (size_t)c * (size_t)N, col_ev[c] + P->scale_exp,
                                     zc, out_exps ? out_exps + c : NULL);
        }
        free(Vf); free(col_ev); free(col_zero);
        return rc;
    }
#endif

    for (int c = 0; c < ncols; ++c) {
        int nf = 0;
        (void)vec_inf_norm(N, V_in + (size_t)c * (size_t)N, &nf);
        if (nf) return -1;
    }
    memcpy(Z_out, V_in, (size_t)N * (size_t)ncols * sizeof(double));
    if (mxp_solve_f64_factors_scaled_ex(P, ncols, V_in, Z_out, out_exps) != 0) return -1;
    for (size_t i = 0; i < (size_t)N * (size_t)ncols; ++i) {
        if (!isfinite(Z_out[i])) return -1;
    }
    return 0;
}

/* All three stages use the same unscaled matrix and contiguous copy of the RHS. */
typedef struct {
    const double *A, *B;
    int lda, nrhs;
    mxp_scaled_f64_t norm_A;
    double min_nz_A;
    double target;
} mxp_ir_problem_t;

typedef struct {
    double *V, *Z, *H, *cs, *sn, *g, *y;
    int m_max;
} mxp_fgmres_workspace_t;

/* Guarded reciprocal: clamp invalid/subnormal/huge denominators to 1.0 across
 * an opaque volatile asm barrier so -O3 never speculatively divides by subnormals. */
static inline double guarded_recip_f64(double d) {
    uint64_t u = 0;
    memcpy(&u, &d, sizeof(u));
    uint64_t au = u & UINT64_C(0x7FFFFFFFFFFFFFFF);
    int ok = (au >= UINT64_C(0x0010000000000000) && au <= UINT64_C(0x7FD0000000000000));
    double safe_d = ok ? d : 1.0;
#if defined(__x86_64__) || defined(__i386__)
    __asm__ volatile("" : "+x"(safe_d));
#elif defined(__aarch64__)
    __asm__ volatile("" : "+w"(safe_d));
#elif defined(__GNUC__)
    __asm__ volatile("" : "+g"(safe_d));
#endif
    return ok ? (1.0 / safe_d) : 0.0;
}

#if defined(__clang__)
#pragma float_control(precise, on, push)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC optimize ("no-fast-math","fp-contract=off")
#endif

static double mxp_fgmres_column(const mxp_ir_problem_t *problem, mxp_precond_t *P,
                                const mxp_fgmres_workspace_t *work, int use_nat,
                                int max_iters, double early_stop_err, const double *b, double *x,
                                double *r, double *w, double *x_cand, double *r_cand,
                                int have_z, int r_shift, int *iterations, double cur_hpl) {
#if defined(__clang__)
#pragma clang fp contract(off) reassociate(off)
#endif
    const int N = P->N, lda = problem->lda, m_max = work->m_max, ldH = m_max + 1;
    const double *A = problem->A;
    const mxp_scaled_f64_t norm_A = problem->norm_A;
    const double target_hpl_err = problem->target;
    double *V = work->V, *Z = work->Z, *H = work->H;
    double *cs = work->cs, *sn = work->sn, *g = work->g, *y = work->y;
    int nf_b = 0;
    double norm_b = vec_inf_norm(N, b, &nf_b);
    int z_exp[25];

    while (*iterations < max_iters && cur_hpl > early_stop_err) {
        int nfr_in = 0;
        double rmax_in = vec_inf_norm(N, r, &nfr_in);
        if (nfr_in) {
            cur_hpl = INFINITY;
            break;
        }
        if (rmax_in == 0.0) break;
        if (rmax_in < 0x1p-500 || rmax_in > 0x1p+500) {
            int r_adj = -ilogb(rmax_in);
            scale_copy_f64_vec(r, r, N, r_adj);
            r_shift += r_adj;
        }

        double beta0 = mxp_dnrm2(use_nat, N, r);
        if (!isfinite(beta0)) {
            cur_hpl = INFINITY;
            break;
        }
        /* A nonzero scaled residual may have rounded to zero on storage. */
        if (beta0 == 0.0) break;

        int m_sub = max_iters - *iterations;
        if (m_sub > m_max) m_sub = m_max;
        if (m_sub > 24) m_sub = 24;

        memset(H, 0, (size_t)ldH * (size_t)m_sub * sizeof(double));
        memset(g, 0, (size_t)(m_sub + 1) * sizeof(double));
        memset(z_exp, 0, sizeof(z_exp));
        g[0] = beta0;

        double inv_b0 = guarded_recip_f64(beta0);
        if (inv_b0 > 0.0) {
            for (int i = 0; i < N; ++i) V[i] = r[i] * inv_b0;
        } else {
            for (int i = 0; i < N; ++i) V[i] = r[i] / beta0;
        }

        int nf_x = 0;
        double norm_x_est = vec_inf_norm(N, x, &nf_x);
        double tol_2norm = 1e-300;
        if (!nf_x && !nf_b && isfinite(norm_A.m)) {
            mxp_scaled_f64_t mag = mxp_scaled_mag(norm_A, norm_x_est, norm_b);
            if (mag.m > 0.0 && isfinite(mag.m)) {
                int ec = 0;
                double mc = frexp(0.25 * target_hpl_err * mag.m * (double)N, &ec);
                /* eps = 0.5 * DBL_EPSILON = 2^-53 */
                long long te = (long long)mag.e + (long long)ec - 53LL + (long long)r_shift;
                if (te > DBL_MAX_EXP) {
                    tol_2norm = DBL_MAX;
                } else if (te >= -996) {
                    double tv = ldexp(mc, (int)te);
                    tol_2norm = (tv > DBL_MAX) ? DBL_MAX : (tv < 1e-300 ? 1e-300 : tv);
                }
            }
        }

        const int ib0 = ilogb(beta0);
        const int target_we = (ib0 < -256) ? -256 : ((ib0 > 256) ? 256 : ib0);

        for (int j = 0; j < m_sub; ++j) {
            double *vj = V + (size_t)j * (size_t)N;
            double *zj = Z + (size_t)j * (size_t)N;
            double *hj = H + (size_t)j * ldH;

            int reused_z = 0;
            int ez_unused = 0;
            if (j == 0 && have_z) {
                have_z = 0;
                int nfw = 0;
                (void)vec_inf_norm(N, w, &nfw);
                if (!nfw && beta0 > 0.0 && isfinite(beta0)) {
                    reused_z = 1;
                    memcpy(zj, w, (size_t)N * sizeof(double));
                }
            }
            if (!reused_z && precond_apply_scaled(P, vj, zj, &ez_unused) != 0) return cur_hpl;

            int w_exp = 0;
            if (mxp_matvec_scaled(P->native_plan0, P->native_plan1, use_nat, 0, N, A, lda,
                                  norm_A, problem->min_nz_A, zj, 0, w, &w_exp) != 0) return cur_hpl;
            int nfw_mv = 0;
            double wmax_mv = vec_inf_norm(N, w, &nfw_mv);
            if (nfw_mv) return cur_hpl;
            double w_scaled_max = 0.0;
            if (wmax_mv > 0.0) {
                int iw = ilogb(wmax_mv);
                int diff_we = (iw >= target_we) ? (iw - target_we) : (target_we - iw);
                int w_shift = 0;
                if (!(w_exp == 0 && ib0 >= -250 && ib0 <= 250 &&
                      iw >= -250 && iw <= 250 && diff_we <= 300)) {
                    w_shift = target_we - iw;
                    if (w_shift != 0) scale_copy_f64_vec(w, w, N, w_shift);
                }
                z_exp[j] = w_shift - w_exp;
                w_scaled_max = (w_shift == 0) ? wmax_mv : ldexp(wmax_mv, w_shift);
            } else {
                z_exp[j] = 0;
            }

            for (int pass = 0; pass < 2; ++pass) {
                for (int i = 0; i <= j; ++i) {
                    const double *vi = V + (size_t)i * (size_t)N;
                    double hij = mxp_ddot(use_nat, N, vi, w);
                    hj[i] += hij;
                    mxp_daxpy(use_nat, N, -hij, vi, w);
                }
            }

            double h_next = mxp_dnrm2(use_nat, N, w);
            if (!isfinite(h_next)) return cur_hpl;
            hj[j + 1] = h_next;

            if (j + 1 < m_sub && h_next > 0.0) {
                double *vnext = V + (size_t)(j + 1) * (size_t)N;
                double inv_hn = guarded_recip_f64(h_next);
                if (inv_hn > 0.0) {
                    for (int i = 0; i < N; ++i) vnext[i] = w[i] * inv_hn;
                } else {
                    for (int i = 0; i < N; ++i) vnext[i] = w[i] / h_next;
                }
            }

            for (int i = 0; i < j; ++i) {
                double h0 = hj[i];
                double h1 = hj[i + 1];
                hj[i]     =  cs[i] * h0 + sn[i] * h1;
                hj[i + 1] = -sn[i] * h0 + cs[i] * h1;
            }

            double a_g = hj[j];
            double b_g = hj[j + 1];
            if (b_g == 0.0) {
                cs[j] = 1.0;
                sn[j] = 0.0;
            } else {
                double rad = hypot(a_g, b_g);
                cs[j] = a_g / rad;
                sn[j] = b_g / rad;
                hj[j]     = rad;
                hj[j + 1] = 0.0;
            }

            double gj0 = g[j];
            double gj1 = g[j + 1];
            g[j]     =  cs[j] * gj0 + sn[j] * gj1;
            g[j + 1] = -sn[j] * gj0 + cs[j] * gj1;
            ++*iterations;

            const double h_tol = 1e-14 * w_scaled_max;
            int want_check = (fabs(g[j + 1]) <= tol_2norm) ||
                             (h_next <= h_tol) ||
                             (j == m_sub - 1);
            if (want_check) {
                for (int i = j; i >= 0; --i) {
                    double sum = g[i];
                    for (int p = i + 1; p <= j; ++p) {
                        sum -= H[(size_t)p * (size_t)ldH + (size_t)i] * y[p];
                    }
                    double diag = H[(size_t)i * (size_t)ldH + (size_t)i];
                    if (diag == 0.0 || !isfinite(diag)) return cur_hpl;
                    y[i] = sum / diag;
                }

                int fast_daxpy = (r_shift == 0 && !nf_x && norm_x_est < 0x1p+1000);
                for (int p = 0; p <= j && fast_daxpy; ++p) {
                    if (z_exp[p] != r_shift || !isfinite(y[p]) || fabs(y[p]) >= 0x1p+200) {
                        fast_daxpy = 0;
                    }
                }
                if (fast_daxpy) {
                    memcpy(x_cand, x, (size_t)N * sizeof(double));
                    for (int p = 0; p <= j; ++p) {
                        mxp_daxpy(use_nat, N, y[p], Z + (size_t)p * (size_t)N, x_cand);
                    }
                } else {
                    mxp_fgmres_update_cand(N, j + 1, x, y, Z, z_exp, r_shift, x_cand);
                }

                int cand_shift = 0;
                double cand_hpl = compute_col_hpl_err_ex(0, N, norm_A, A, lda, x_cand, b, r_cand,
                                                        P->native_plan0, use_nat, &cand_shift);
                if (cand_hpl < cur_hpl) {
                    memcpy(x, x_cand, (size_t)N * sizeof(double));
                    memcpy(r, r_cand, (size_t)N * sizeof(double));
                    r_shift = cand_shift;
                    cur_hpl = cand_hpl;
                    break;
                }
                if (h_next <= h_tol) break;
            }
        }
    }
    return cur_hpl;
}

static inline int mxp_pcg_norm_shift(double r_max, double r_min) {
    if (!(r_max > 0.0)) return 0;
    int er_max = ilogb(r_max);
    int er_min = (r_min > 0.0) ? ilogb(r_min) : er_max;
    if (er_max >= -13 && er_max <= 13 && er_min >= -950) return 0;
    int sh_lo = (er_max > 1022) ? 0 : (er_max - 1022);
    int sh_hi = (er_min < -1022) ? 0 : (er_min + 1022);
    int sh = (er_max + er_min) / 2;
    if (sh < sh_lo) sh = sh_lo;
    if (sh > sh_hi) sh = sh_hi;
    return sh;
}

static mxp_scaled_f64_t mxp_scaled_ddot(int use_nat, int N, const double *u, const double *v) {
    int nfu = 0, nfv = 0;
    double umax = vec_inf_norm(N, u, &nfu);
    double vmax = vec_inf_norm(N, v, &nfv);
    if (nfu || nfv) return (mxp_scaled_f64_t){ NAN, 0 };
    if (umax == 0.0 || vmax == 0.0) return (mxp_scaled_f64_t){ 0.0, 0 };
    if (umax >= 1e-120 && umax <= 1e120 && vmax >= 1e-120 && vmax <= 1e120) {
        double d = mxp_ddot(use_nat, N, u, v);
        double err_bound = (double)N * (double)N * 0x1p-50 * (umax * vmax);
        if (isfinite(d) && fabs(d) >= 0x1p-960 && fabs(d) > err_bound) {
            return mxp_scaled_from_f64(d);
        }
    }
    mxp_superacc_t acc;
    mxp_sacc_init(&acc, MXP_SACC_BASE_DEFAULT);
    for (int i = 0; i < N; ++i) {
        if (u[i] != 0.0 && v[i] != 0.0) mxp_sacc_add_prod(&acc, u[i], v[i], 0);
    }
    return mxp_sacc_to_scaled(&acc);
}

static int mxp_pcg_column(const mxp_ir_problem_t *problem, mxp_precond_t *P,
                          int use_nat, int max_iters, double early_stop_err,
                          const double *b, double *x, double *r, double *z, double *p, double *q,
                          mxp_scaled_f64_t rz, int r_exp, int p_exp, int *iterations, double *cur_hpl) {
#if defined(__clang__)
#pragma clang fp contract(off) reassociate(off)
#endif
    const int N = P->N, lda = problem->lda;
    const double *A = problem->A;
    const mxp_scaled_f64_t norm_A = problem->norm_A;
    int nf_b = 0;
    double norm_b = vec_inf_norm(N, b, &nf_b);

    for (int it = *iterations + 1; it <= max_iters; ++it) {
        int nfp0 = 0;
        double p_max0 = vec_inf_norm(N, p, &nfp0);
        if (nfp0 || !(p_max0 > 0.0)) return 1;
        int ip = ilogb(p_max0);
        int q_exp = 0;
        if (mxp_matvec_scaled(P->native_plan0, P->native_plan1, use_nat, 1, N, A, lda,
                              norm_A, problem->min_nz_A, p, p_exp, q, &q_exp) != 0) return 1;

        mxp_scaled_f64_t pq = mxp_scaled_ddot(use_nat, N, p, q);
        if (!isfinite(pq.m) || pq.m <= 0.0) return 1;
        pq.e += p_exp + q_exp;

        int da = 0;
        double alpha_m = frexp(rz.m / pq.m, &da);
        if (!isfinite(alpha_m) || alpha_m == 0.0) return 1;
        long long alpha_e_ll = (long long)rz.e - (long long)pq.e + (long long)da;

        int nfx0 = 0;
        double nx0 = vec_inf_norm(N, x, &nfx0);
        if (nfx0) return 1;
        long long ax_e_ll = alpha_e_ll + (long long)p_exp;
        if (r_exp == 0 && p_exp == 0 && ax_e_ll >= -900 && ax_e_ll <= 900 &&
            ax_e_ll + (long long)ip <= 1015 && ax_e_ll + (long long)ip >= -960 &&
            nx0 < 0x1p+1015) {
            double alpha_x = ldexp(alpha_m, (int)ax_e_ll);
            if (!isfinite(alpha_x)) return 1;
            mxp_daxpy(use_nat, N, alpha_x, p, x);
        } else {
            int ax_e = (ax_e_ll > 4000) ? 4000 : (ax_e_ll < -4000 ? -4000 : (int)ax_e_ll);
            for (int i = 0; i < N; ++i) {
                x[i] = mxp_add_scaled_prod(x[i], alpha_m, p[i], ax_e);
            }
        }

        int nfq = 0, nfr0 = 0;
        double q_max = vec_inf_norm(N, q, &nfq);
        double nr0 = vec_inf_norm(N, r, &nfr0);
        if (nfq || nfr0) return 1;
        if (q_max > 0.0) {
            int iq = ilogb(q_max);
            long long ar_e_ll = alpha_e_ll + (long long)q_exp - (long long)r_exp;
            if (ar_e_ll >= -900 && ar_e_ll <= 900 &&
                ar_e_ll + (long long)iq <= 1015 && ar_e_ll + (long long)iq >= -960 &&
                nr0 < 0x1p+1015) {
                double alpha_r = ldexp(alpha_m, (int)ar_e_ll);
                if (!isfinite(alpha_r)) return 1;
                mxp_daxpy(use_nat, N, -alpha_r, q, r);
            } else {
                int ar_e = (ar_e_ll > 4000) ? 4000 : (ar_e_ll < -4000 ? -4000 : (int)ar_e_ll);
                for (int i = 0; i < N; ++i) {
                    r[i] = mxp_add_scaled_prod(r[i], -alpha_m, q[i], ar_e);
                }
            }
        }
        *iterations = it;

        int nf_x = 0, nf_r = 0;
        double nx = vec_inf_norm(N, x, &nf_x);
        double nr_min = 0.0;
        double nr_raw = vec_abs_range(N, r, &nr_min, &nf_r);
        double est_hpl = (nf_x || nf_r)
            ? INFINITY
            : hpl_ratio_from_scaled_norms(N, norm_A, nx, norm_b, nr_raw, r_exp);

        int do_true_res = (est_hpl <= 4.0 * early_stop_err) || ((it % 8) == 0) || (it == max_iters);
        if (do_true_res) {
            int true_shift = 0;
            *cur_hpl = compute_col_hpl_err_ex(1, N, norm_A, A, lda, x, b, r,
                                              P->native_plan0, use_nat, &true_shift);
            if (*cur_hpl <= early_stop_err) break;
            if (it < max_iters) {
                int nf_tr = 0;
                double tr_min = 0.0;
                double tr_max = vec_abs_range(N, r, &tr_min, &nf_tr);
                if (nf_tr) return 1;
                if (tr_max == 0.0) break;
                int norm_sh = mxp_pcg_norm_shift(tr_max, tr_min);
                if (norm_sh != 0) {
                    for (int i = 0; i < N; ++i) r[i] = ldexp(r[i], -norm_sh);
                }
                r_exp = -true_shift + norm_sh;
            }
        } else if (it < max_iters) {
            if (nf_r) return 1;
            int shift = mxp_pcg_norm_shift(nr_raw, nr_min);
            if (shift != 0) {
                for (int i = 0; i < N; ++i) r[i] = ldexp(r[i], -shift);
                r_exp += shift;
            }
        }

        if (it == max_iters) break;

        int ze = 0;
        if (precond_apply_scaled(P, r, z, &ze) != 0) return 1;
        mxp_scaled_f64_t rz_new = mxp_scaled_ddot(use_nat, N, r, z);
        if (!isfinite(rz_new.m) || rz_new.m <= 0.0) return 1;
        rz_new.e += 2 * r_exp + ze;
        int new_p_exp = r_exp + ze;

        if (do_true_res && ((it % 8) == 0)) {
            memcpy(p, z, (size_t)N * sizeof(double));
        } else {
            int db = 0;
            double beta_m = frexp(rz_new.m / rz.m, &db);
            long long beta_e_ll = (long long)(rz_new.e - rz.e) + (long long)db +
                                  (long long)p_exp - (long long)new_p_exp;
            int nfz = 0, nfp = 0;
            double z_max = vec_inf_norm(N, z, &nfz);
            double p_max = vec_inf_norm(N, p, &nfp);
            double lim = 0x1.ffffffffffff0p+1023 - z_max;
            int p_ok = 0;
            long long tot_be = 0;
            if (!nfz && !nfp && isfinite(beta_m) && lim > 0.0) {
                if (p_max == 0.0 || beta_m == 0.0) {
                    p_ok = 1;
                } else {
                    mxp_scaled_f64_t prod_bp = mxp_scaled_mul(
                        (mxp_scaled_f64_t){ fabs(beta_m), 0 }, mxp_scaled_from_f64(p_max));
                    tot_be = (long long)prod_bp.e + beta_e_ll;
                    int elim = 0;
                    double mlim = frexp(lim, &elim);
                    p_ok = (tot_be < (long long)elim) ||
                           (tot_be == (long long)elim && prod_bp.m <= mlim);
                }
            }
            if (!p_ok || p_max == 0.0 || beta_m == 0.0) {
                memcpy(p, z, (size_t)N * sizeof(double));
            } else if (beta_e_ll >= -900 && beta_e_ll <= 900 && tot_be >= -960) {
                double beta = ldexp(beta_m, (int)beta_e_ll);
                for (int i = 0; i < N; ++i) p[i] = z[i] + beta * p[i];
            } else {
                int be = (beta_e_ll < -4000) ? -4000 : (int)beta_e_ll;
                for (int i = 0; i < N; ++i) p[i] = mxp_add_scaled_prod(z[i], beta_m, p[i], be);
            }
        }
        p_exp = new_p_exp;
        rz = rz_new;
    }
    return 0;
}

static int mxp_fgmres_work_init(mxp_fgmres_workspace_t *work, int N, int max_iters) {
    const size_t bytes = (size_t)N * sizeof(double);
    const int m = max_iters < 24 ? max_iters : 24;
    work->m_max = m;
    work->V  = malloc(bytes * (size_t)(m + 1));
    work->Z  = malloc(bytes * (size_t)m);
    work->H  = calloc((size_t)(m + 1) * (size_t)m, sizeof(double));
    work->cs = calloc((size_t)m, sizeof(double));
    work->sn = calloc((size_t)m, sizeof(double));
    work->g  = calloc((size_t)(m + 1), sizeof(double));
    work->y  = calloc((size_t)m, sizeof(double));
    return (work->V && work->Z && work->H && work->cs && work->sn && work->g && work->y) ? 0 : -1;
}

static void mxp_fgmres_work_free(mxp_fgmres_workspace_t *work) {
    free(work->V); free(work->Z); free(work->H);
    free(work->cs); free(work->sn); free(work->g); free(work->y);
    memset(work, 0, sizeof(*work));
}

/* Unified single- & multi-RHS Krylov-IR solver.
 * For nrhs < 4, processes 1 column per slab (preserving exact scalar classic-IR
 * + Z reuse into FGMRES/PCG). For nrhs >= 4, runs BLAS-3 batched initial solve,
 * batched residual, and up to 2 batched classic-IR sweeps with active-set
 * deflation, falling back to per-column FGMRES/PCG ONLY for unconverged columns. */
static int solve_krylov_ir(const mxp_ir_problem_t *problem, mxp_precond_t *P,
                           double *X, int max_iters, int *out_iters, double *out_hpl) {
#if defined(__clang__)
#pragma clang fp contract(off) reassociate(off)
#endif
    const int N = P->N, sym = P->is_sym;
    const size_t col_bytes = (size_t)N * sizeof(double);
    if (max_iters < 1) max_iters = 1;
    if (max_iters > 64) max_iters = 64;

    const double early_stop_err = 0.5 * problem->target;
    const int use_nat = !P->is_f32 && P->use_native && P->native_plan0 != NULL;
    const int batched = (problem->nrhs >= 4);

    int slab_cap = 1;
    if (batched) {
        size_t per_col_ws = 4u * col_bytes;
        slab_cap = (per_col_ws > 0) ? (int)((64ULL << 20) / per_col_ws) : 256;
        if (slab_cap < 16) slab_cap = 16;
        if (slab_cap > 256) slab_cap = 256;
        if (slab_cap > problem->nrhs) slab_cap = problem->nrhs;
    }

    double *R      = malloc(col_bytes * (size_t)slab_cap);
    double *Z_act  = malloc(col_bytes * (size_t)slab_cap);
    double *X_cand = malloc(col_bytes * (size_t)slab_cap);
    double *R_cand = malloc(col_bytes * (size_t)slab_cap);
    double *col_hpl = malloc((size_t)slab_cap * sizeof(double));
    double *trial_hpl = malloc((size_t)slab_cap * sizeof(double));
    int    *col_shift = malloc((size_t)slab_cap * sizeof(int));
    int    *trial_shift = malloc((size_t)slab_cap * sizeof(int));
    int    *z_exps  = malloc((size_t)slab_cap * sizeof(int));
    int    *col_it  = malloc((size_t)slab_cap * sizeof(int));
    int    *active  = malloc((size_t)slab_cap * sizeof(int));
    uint8_t *stalled = malloc((size_t)slab_cap);
    mxp_fgmres_workspace_t work = {0};

    int status = -1;
    int max_it_used = 0;
    double worst_hpl = 0.0;
    if (!R || !Z_act || !X_cand || !R_cand || !col_hpl || !trial_hpl ||
        !col_shift || !trial_shift || !z_exps || !col_it || !active || !stalled) {
        worst_hpl = INFINITY;
        goto cleanup;
    }

    int cfg_ir = mxp_env_int("OZAKI_MXP_CLASSIC_IR", -1);
    int classic_max = (cfg_ir == 0) ? 0
                    : (cfg_ir > 1)  ? (cfg_ir > 4 ? 4 : cfg_ir)
                    : ((batched || P->is_f32) ? 2 : 1);
    if (batched && cfg_ir == 1) classic_max = 1;

    status = 0;
    for (int c0 = 0, nc; c0 < problem->nrhs; c0 += nc) {
        nc = min_int(slab_cap, problem->nrhs - c0);
        const double *B_sl = problem->B + (size_t)c0 * (size_t)N;
        double *X_sl = X + (size_t)c0 * (size_t)N;

        if (precond_apply_batch_scaled(P, nc, B_sl, X_sl, z_exps) != 0) goto failed_setup;
        for (int a = 0; a < nc; ++a) {
            double *x_col = X_sl + (size_t)a * (size_t)N;
            int ze = z_exps[a];
            if (ze == 0) continue;
            int nfx = 0;
            double xmax = vec_inf_norm(N, x_col, &nfx);
            if (nfx || (xmax > 0.0 && (long long)ilogb(xmax) + (long long)ze >= DBL_MAX_EXP)) {
                memset(x_col, 0, col_bytes);
            } else if (xmax > 0.0) {
                scale_copy_f64_vec(x_col, x_col, N, ze);
            }
        }
        mxp_residual_batch(P->native_plan0, P->native_plan1, use_nat, sym,
                           N, nc, problem->A, problem->lda, X_sl, N, B_sl, N, NULL, R,
                           problem->norm_A, problem->target, col_hpl, col_shift);
        memset(col_it, 0, (size_t)nc * sizeof(*col_it));
        memset(stalled, 0, (size_t)nc * sizeof(*stalled));
        memset(z_exps, 0, (size_t)nc * sizeof(*z_exps));

        for (int sweep = 0; sweep < classic_max; ++sweep) {
            int n_act = 0;
            for (int a = 0; a < nc; ++a) {
                if (!stalled[a] && col_hpl[a] > early_stop_err && col_it[a] < max_iters) {
                    mxp_backoff_res_shift(N, R + (size_t)a * (size_t)N, &col_shift[a]);
                    active[n_act++] = a;
                }
            }
            if (n_act == 0) break;

            const double *R_in = R;
            if (n_act < nc) {
                for (int k = 0; k < n_act; ++k) {
                    memcpy(R_cand + (size_t)k * (size_t)N,
                           R + (size_t)active[k] * (size_t)N, col_bytes);
                }
                R_in = R_cand;
            }
            if (precond_apply_batch_scaled(P, n_act, R_in, Z_act, z_exps) != 0) goto failed_setup;

            for (int k = 0; k < n_act; ++k) {
                int a = active[k];
                const double *zc = Z_act + (size_t)k * (size_t)N;
                const double *xc = X_sl + (size_t)a * (size_t)N;
                double *xnew = X_cand + (size_t)k * (size_t)N;
                if (sym) {
                    mxp_scaled_f64_t rz0 = mxp_scaled_ddot(use_nat, N, R + (size_t)a * (size_t)N, zc);
                    if (!isfinite(rz0.m) || rz0.m <= 0.0) {
                        if (col_hpl[a] > problem->target) goto failed_setup;
                        stalled[a] = 1;
                        memcpy(xnew, xc, col_bytes);
                        continue;
                    }
                }
                int tot_exp = z_exps[k] - col_shift[a];
                int nfz = 0, nfxc = 0;
                double zmax = vec_inf_norm(N, zc, &nfz);
                double xmax_c = vec_inf_norm(N, xc, &nfxc);
                long long max_ze = (xmax_c >= 0x1p+1020) ? (long long)DBL_MAX_EXP : (long long)(DBL_MAX_EXP - 1);
                if (nfz || nfxc || (zmax > 0.0 && (long long)ilogb(zmax) + (long long)tot_exp > max_ze)) {
                    stalled[a] = 1;
                    memcpy(xnew, xc, col_bytes);
                    continue;
                }
                if (tot_exp == 0) {
                    for (int i = 0; i < N; ++i) xnew[i] = xc[i] + zc[i];
                } else {
                    for (int i = 0; i < N; ++i) xnew[i] = mxp_add_scaled_prod(xc[i], zc[i], 1.0, tot_exp);
                }
            }

            mxp_residual_batch(P->native_plan0, P->native_plan1, use_nat, sym,
                               N, n_act, problem->A, problem->lda, X_cand, N, B_sl, N,
                               active, R_cand, problem->norm_A, problem->target, trial_hpl, trial_shift);
            for (int k = 0; k < n_act; ++k) {
                int a = active[k];
                if (stalled[a]) continue;
                const double *xnew = X_cand + (size_t)k * (size_t)N;
                double *rnew = R_cand + (size_t)k * (size_t)N;
                double cand_hpl = trial_hpl[k];
                ++col_it[a];
                int accept = isfinite(cand_hpl) && cand_hpl < col_hpl[a] &&
                             (!P->is_f32 || cand_hpl <= early_stop_err ||
                              cand_hpl < 0.25 * col_hpl[a] || col_it[a] >= max_iters);
                if (accept) {
                    memcpy(X_sl + (size_t)a * (size_t)N, xnew, col_bytes);
                    memcpy(R + (size_t)a * (size_t)N, rnew, col_bytes);
                    col_hpl[a] = cand_hpl;
                    col_shift[a] = trial_shift[k];
                } else {
                    stalled[a] = 1;
                }
            }
        }

        double *z_vec = Z_act;
        double *p_vec = X_cand;
        double *q_vec = R_cand;
        for (int a = 0; a < nc; ++a) {
            const double *b_col = B_sl + (size_t)a * (size_t)N;
            double *x_col = X_sl + (size_t)a * (size_t)N;
            double *r_col = R + (size_t)a * (size_t)N;
            if (col_hpl[a] > early_stop_err &&
                !(col_hpl[a] <= problem->target && (stalled[a] || !P->is_f32)) &&
                col_it[a] < max_iters) {
                int have_z = (nc == 1 && stalled[a]);
                int w_in_exp = have_z ? z_exps[0] : 0;
                if (sym) {
                    int nf_r = 0;
                    double r_min = 0.0;
                    double r_max = vec_abs_range(N, r_col, &r_min, &nf_r);
                    if (nf_r) goto failed_setup;
                    if (r_max > 0.0) {
                        int r_exp = -col_shift[a];
                        int norm_sh = mxp_pcg_norm_shift(r_max, r_min);
                        if (norm_sh != 0) {
                            for (int i = 0; i < N; ++i) r_col[i] = ldexp(r_col[i], -norm_sh);
                            r_exp += norm_sh;
                            have_z = 0;
                        }
                        int ze = have_z ? w_in_exp : 0;
                        if (!have_z && precond_apply_scaled(P, r_col, z_vec, &ze) != 0) goto failed_setup;
                        memcpy(p_vec, z_vec, col_bytes);
                        mxp_scaled_f64_t rz = mxp_scaled_ddot(use_nat, N, r_col, z_vec);
                        if (!isfinite(rz.m) || rz.m <= 0.0) goto failed_setup;
                        rz.e += 2 * r_exp + ze;
                        status = mxp_pcg_column(problem, P, use_nat, max_iters, early_stop_err,
                                                b_col, x_col, r_col, z_vec, p_vec, q_vec,
                                                rz, r_exp, r_exp + ze, &col_it[a], &col_hpl[a]);
                        if (status != 0) col_hpl[a] = INFINITY;
                    }
                } else {
                    if (!work.V && mxp_fgmres_work_init(&work, N, max_iters) != 0) {
                        status = -1;
                        worst_hpl = INFINITY;
                        goto cleanup;
                    }
                    col_hpl[a] = mxp_fgmres_column(problem, P, &work, use_nat, max_iters, early_stop_err,
                                                   b_col, x_col, r_col, z_vec, p_vec, q_vec,
                                                   have_z, col_shift[a], &col_it[a], col_hpl[a]);
                }
            }
            if (col_it[a] > max_it_used) max_it_used = col_it[a];
            if (col_hpl[a] > worst_hpl) worst_hpl = col_hpl[a];
            if (status != 0) goto cleanup;
            if (col_hpl[a] > problem->target || !isfinite(col_hpl[a])) {
                status = -1;
                goto cleanup;
            }
        }
    }
    goto cleanup;

failed_setup:
    status = sym ? 1 : -1;
    worst_hpl = INFINITY;
cleanup:
    *out_iters = max_it_used;
    *out_hpl = worst_hpl;
    free(R); free(Z_act); free(X_cand); free(R_cand);
    free(col_hpl); free(trial_hpl); free(col_shift); free(trial_shift); free(z_exps);
    free(col_it); free(active); free(stalled);
    mxp_fgmres_work_free(&work);
    return status;
}

#if defined(__clang__)
#pragma float_control(pop)
#elif defined(__GNUC__)
#pragma GCC pop_options
#endif
