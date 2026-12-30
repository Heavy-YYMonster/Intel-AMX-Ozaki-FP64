/* =========================================================================
 * Blocked Parallel Triangular Solve (DTRSV): Single Wakeup + Spin Barrier
 * ========================================================================= */

static void dtrsv_diag_leaf_64(int uplo, int trans, int diag, size_t kb,
                               const double *A, size_t lda, double *x) {
    int is_unit = (diag == OZAKI_UNIT);
    int forward = ((uplo == OZAKI_LOWER && trans == 0) ||
                   (uplo == OZAKI_UPPER && trans == 1));
    if (forward) {
        if (uplo == OZAKI_LOWER) {
            for (size_t j = 0; j < kb; ++j) {
                const double *col = A + j * lda;
                if (!is_unit) x[j] /= col[j];
                double xj = x[j];
                __m512d vx = _mm512_set1_pd(xj);
                size_t i = j + 1u;
                for (; i + 8 <= kb; i += 8) {
                    _mm512_storeu_pd(x + i,
                        _mm512_fnmadd_pd(_mm512_loadu_pd(col + i), vx, _mm512_loadu_pd(x + i)));
                }
                for (; i < kb; ++i) x[i] -= col[i] * xj;
            }
        } else {
            for (size_t j = 0; j < kb; ++j) {
                const double *col = A + j * lda;
                __m512d vd = _mm512_setzero_pd();
                size_t i = 0;
                for (; i + 8 <= j; i += 8) {
                    vd = _mm512_fmadd_pd(_mm512_loadu_pd(col + i), _mm512_loadu_pd(x + i), vd);
                }
                double sum = _mm512_reduce_add_pd(vd);
                for (; i < j; ++i) sum += col[i] * x[i];
                x[j] -= sum;
                if (!is_unit) x[j] /= col[j];
            }
        }
    } else {
        if (uplo == OZAKI_LOWER) {
            for (size_t jj = kb; jj > 0; --jj) {
                size_t j = jj - 1u;
                const double *col = A + j * lda;
                __m512d vd = _mm512_setzero_pd();
                size_t i = j + 1u;
                for (; i + 8 <= kb; i += 8) {
                    vd = _mm512_fmadd_pd(_mm512_loadu_pd(col + i), _mm512_loadu_pd(x + i), vd);
                }
                double sum = _mm512_reduce_add_pd(vd);
                for (; i < kb; ++i) sum += col[i] * x[i];
                x[j] -= sum;
                if (!is_unit) x[j] /= col[j];
            }
        } else {
            for (size_t jj = kb; jj > 0; --jj) {
                size_t j = jj - 1u;
                const double *col = A + j * lda;
                if (!is_unit) x[j] /= col[j];
                double xj = x[j];
                __m512d vx = _mm512_set1_pd(xj);
                size_t i = 0;
                for (; i + 8 <= j; i += 8) {
                    _mm512_storeu_pd(x + i,
                        _mm512_fnmadd_pd(_mm512_loadu_pd(col + i), vx, _mm512_loadu_pd(x + i)));
                }
                for (; i < j; ++i) x[i] -= col[i] * xj;
            }
        }
    }
}

static void dtrsv_diag_block_solve(int uplo, int trans, int diag, size_t kb,
                                   const double *A, size_t lda, double *x) {
    if (kb <= 64u) {
        dtrsv_diag_leaf_64(uplo, trans, diag, kb, A, lda, x);
        return;
    }
    const size_t SB = 64u;
    int forward = ((uplo == OZAKI_LOWER && trans == 0) ||
                   (uplo == OZAKI_UPPER && trans == 1));
    if (forward) {
        for (size_t k0 = 0; k0 < kb; k0 += SB) {
            size_t sk = min_sz(SB, kb - k0);
            dtrsv_diag_leaf_64(uplo, trans, diag, sk, A + k0 * lda + k0, lda, x + k0);
            if (k0 + sk < kb) {
                size_t rem = kb - (k0 + sk);
                if (uplo == OZAKI_LOWER) {
                    dgemv_mt_ctx_t mv = {0, rem, sk, -1.0, A + k0 * lda + (k0 + sk), lda,
                                         x + k0, 1, 1.0, x + k0 + sk, 1};
                    dgemv_mt_worker(NULL, 0, &mv);
                } else {
                    dgemv_mt_ctx_t mv = {1, sk, rem, -1.0, A + (k0 + sk) * lda + k0, lda,
                                         x + k0, 1, 1.0, x + k0 + sk, 1};
                    dgemv_mt_worker(NULL, 0, &mv);
                }
            }
        }
    } else {
        size_t nsb = (kb + SB - 1u) / SB;
        for (size_t b = nsb; b > 0; --b) {
            size_t k0 = (b - 1u) * SB;
            size_t sk = min_sz(SB, kb - k0);
            dtrsv_diag_leaf_64(uplo, trans, diag, sk, A + k0 * lda + k0, lda, x + k0);
            if (k0 > 0) {
                if (uplo == OZAKI_LOWER) {
                    dgemv_mt_ctx_t mv = {1, sk, k0, -1.0, A + k0, lda,
                                         x + k0, 1, 1.0, x, 1};
                    dgemv_mt_worker(NULL, 0, &mv);
                } else {
                    dgemv_mt_ctx_t mv = {0, k0, sk, -1.0, A + k0 * lda, lda,
                                         x + k0, 1, 1.0, x, 1};
                    dgemv_mt_worker(NULL, 0, &mv);
                }
            }
        }
    }
}

typedef struct {
    int             uplo, trans, diag;
    size_t          N, blk_size;
    const double   *A;
    size_t          lda;
    double         *xb;
    fp64_spin_bar_t bar;
} dtrsv_mt_ctx_t;

static void dtrsv_mt_worker(ozaki_amx_plan_t *plan, int tid, void *raw) {
    dtrsv_mt_ctx_t *ctx = (dtrsv_mt_ctx_t *)raw;
    int nt = plan ? plan_active_nt(plan) : 1;
    int ltid = tid;
    uint64_t sense = 0;

    const size_t N = ctx->N, nb = ctx->blk_size, lda = ctx->lda;
    const double *A = ctx->A;
    double *xb = ctx->xb;
    int forward = ((ctx->uplo == OZAKI_LOWER && ctx->trans == 0) ||
                   (ctx->uplo == OZAKI_UPPER && ctx->trans == 1));

    if (forward) {
        for (size_t k = 0; k < N; k += nb) {
            size_t kb = min_sz(nb, N - k);
            if (ltid == 0) {
                dtrsv_diag_block_solve(ctx->uplo, ctx->trans, ctx->diag, kb,
                                       A + k * lda + k, lda, xb + k);
            }
            fp64_spin_bar_wait(&ctx->bar, &sense);

            if (k + kb < N) {
                size_t rem = N - (k + kb);
                size_t r0, r1;
                split_range(rem, nt, ltid, &r0, &r1);
                if (ctx->uplo == OZAKI_LOWER) {
                    /* NoTrans Lower: xb[k+kb+r0 : k+kb+r1] -= A[k+kb+r0 : k+kb+r1, k : k+kb] * xb[k:k+kb] */
                    size_t i_base = k + kb;
                    size_t mr = r1 - r0;
                    if (mr > 0) {
                        dgemv_mt_ctx_t mv = {0, mr, kb, -1.0, A + k * lda + (i_base + r0), lda,
                                             xb + k, 1, 1.0, xb + (i_base + r0), 1};
                        dgemv_mt_worker(NULL, 0, &mv);
                    }
                } else {
                    /* Trans Upper: xb[k+kb+r0 : k+kb+r1] -= A[k:k+kb, k+kb+r0 : k+kb+r1]^T * xb[k:k+kb] */
                    size_t c_base = k + kb;
                    size_t nr = r1 - r0;
                    if (nr > 0) {
                        dgemv_mt_ctx_t mv = {1, kb, nr, -1.0, A + (c_base + r0) * lda + k, lda,
                                             xb + k, 1, 1.0, xb + (c_base + r0), 1};
                        dgemv_mt_worker(NULL, 0, &mv);
                    }
                }
                fp64_spin_bar_wait(&ctx->bar, &sense);
            }
        }
    } else {
        size_t nblks = (N + nb - 1u) / nb;
        for (size_t b = nblks; b > 0; --b) {
            size_t k = (b - 1u) * nb;
            size_t kb = min_sz(nb, N - k);
            if (ltid == 0) {
                dtrsv_diag_block_solve(ctx->uplo, ctx->trans, ctx->diag, kb,
                                       A + k * lda + k, lda, xb + k);
            }
            fp64_spin_bar_wait(&ctx->bar, &sense);

            if (k > 0) {
                size_t r0, r1;
                split_range(k, nt, ltid, &r0, &r1);
                if (ctx->uplo == OZAKI_LOWER) {
                    /* Trans Lower: xb[r0:r1] -= A[k:k+kb, r0:r1]^T * xb[k:k+kb] */
                    size_t nr = r1 - r0;
                    if (nr > 0) {
                        dgemv_mt_ctx_t mv = {1, kb, nr, -1.0, A + r0 * lda + k, lda,
                                             xb + k, 1, 1.0, xb + r0, 1};
                        dgemv_mt_worker(NULL, 0, &mv);
                    }
                } else {
                    /* NoTrans Upper: xb[r0:r1] -= A[r0:r1, k:k+kb] * xb[k:k+kb] */
                    size_t mr = r1 - r0;
                    if (mr > 0) {
                        dgemv_mt_ctx_t mv = {0, mr, kb, -1.0, A + k * lda + r0, lda,
                                             xb + k, 1, 1.0, xb + r0, 1};
                        dgemv_mt_worker(NULL, 0, &mv);
                    }
                }
                fp64_spin_bar_wait(&ctx->bar, &sense);
            }
        }
    }
}

int ozaki_avx512_dtrsv_blocked_plan(ozaki_amx_plan_t *plan,
                                    int uplo, int trans, int diag,
                                    size_t N,
                                    const double *A, size_t lda,
                                    double *x, ptrdiff_t incx,
                                    size_t blk_size) {
    int u = norm_uplo(uplo);
    int t = norm_trans_real(trans);
    int d = norm_diag(diag);
    if (u < 0 || t < 0 || d < 0 || incx == 0) return -1;
    if (N == 0) return 0;
    if (!A || !x || lda < N) return -1;

    size_t nb = (blk_size > 0) ? blk_size : 512u;
    int nt = plan ? plan_active_nt(plan) : 1;
    if (!plan || nt <= 1 || N <= 256u) nt = 1;

    double *xs = blas_vec_start_m(x, N, incx);
    double *xb = xs;
    double *tmp_x = NULL;
    if (incx != 1) {
        if (posix_memalign((void **)&tmp_x, 64, N * sizeof(double)) != 0) return -1;
        for (size_t i = 0; i < N; ++i) tmp_x[i] = xs[(ptrdiff_t)i * incx];
        xb = tmp_x;
    }

    dtrsv_mt_ctx_t ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.uplo = u; ctx.trans = t; ctx.diag = d;
    ctx.N = N; ctx.blk_size = nb; ctx.A = A; ctx.lda = lda; ctx.xb = xb;
    fp64_spin_bar_init(&ctx.bar, nt);

    if (nt <= 1) dtrsv_mt_worker(NULL, 0, &ctx);
    else ozaki_amx_plan_run(plan, dtrsv_mt_worker, &ctx);

    if (tmp_x) {
        for (size_t i = 0; i < N; ++i) xs[(ptrdiff_t)i * incx] = tmp_x[i];
        free(tmp_x);
    }
    return 0;
}
