/* =========================================================================
 * ColMajor TRSM (Left Lower Unit/NonUnit/Trans, Left Upper NonUnit,
 *                and Right Lower Trans — Strictly Triangle/NaN-Upper Safe)
 * ========================================================================= */

typedef enum {
    TRSM_LEFT_LOWER_UNIT    = 0,
    TRSM_LEFT_LOWER_NONUNIT = 1,
    TRSM_LEFT_UPPER_NONUNIT = 2,
    TRSM_LEFT_LOWER_TRANS   = 3
} trsm_left_mode_t;

/* Guarded reciprocal multiply: fall back to exact IEEE division when |d| < 1
 * and |x| > |d| * 2^1023 (or NaN). Empty volatile asm ties vx/v inside the
 * branch so -O3 never speculatively hoists vmulpd/vmulsd and sets FE_OVERFLOW. */
static inline __m512d trsm_recip_or_div_pd(__m512d vx, __m512d vinv, __m512d vd, __m512d vlim) {
    __mmask8 ov = _mm512_cmp_pd_mask(_mm512_abs_pd(vx), vlim, _CMP_NLE_UQ);
    if (__builtin_expect(ov == 0, 1)) {
#if defined(__GNUC__)
        __asm__ volatile("" : "+v"(vx));
#endif
        return _mm512_mul_pd(vx, vinv);
    }
    return _mm512_div_pd(vx, vd);
}

static inline double trsm_recip_or_div_sd(double v, double inv_d, double d, double max_num) {
    if (__builtin_expect(fabs(v) <= max_num, 1)) {
#if defined(__GNUC__)
        __asm__ volatile("" : "+x"(v));
#endif
        return v * inv_d;
    }
    return v / d;
}

static inline double guarded_recip_f64(double d, int ok) {
    double sd = ok ? d : 1.0;
#if defined(__GNUC__)
    __asm__ volatile("" : "+x"(sd));
#endif
    return ok ? (1.0 / sd) : 0.0;
}

static inline double guarded_mul_p1023_f64(double ad, int ok_lt1) {
    double sad = ok_lt1 ? ad : 0.5;
#if defined(__GNUC__)
    __asm__ volatile("" : "+x"(sad));
#endif
    return ok_lt1 ? (sad * 0x1p+1023) : DBL_MAX;
}

static void trsm_colstrip_rank1(size_t n_cur, size_t k, size_t r0, size_t r1,
                                const double *col, double *B_blk, size_t ldb) {
    if (r0 >= r1) return;
    size_t j = 0;
    for (; j + 4 <= n_cur; j += 4) {
        double *b0 = B_blk + (j + 0) * ldb, *b1 = B_blk + (j + 1) * ldb;
        double *b2 = B_blk + (j + 2) * ldb, *b3 = B_blk + (j + 3) * ldb;
        __m512d x0 = _mm512_set1_pd(b0[k]), x1 = _mm512_set1_pd(b1[k]);
        __m512d x2 = _mm512_set1_pd(b2[k]), x3 = _mm512_set1_pd(b3[k]);
        size_t r = r0;
        for (; r + 8 <= r1; r += 8) {
            __m512d av = _mm512_loadu_pd(col + r);
            _mm512_storeu_pd(b0 + r, _mm512_fnmadd_pd(av, x0, _mm512_loadu_pd(b0 + r)));
            _mm512_storeu_pd(b1 + r, _mm512_fnmadd_pd(av, x1, _mm512_loadu_pd(b1 + r)));
            _mm512_storeu_pd(b2 + r, _mm512_fnmadd_pd(av, x2, _mm512_loadu_pd(b2 + r)));
            _mm512_storeu_pd(b3 + r, _mm512_fnmadd_pd(av, x3, _mm512_loadu_pd(b3 + r)));
        }
        for (; r < r1; ++r) {
            double a = col[r];
            b0[r] -= a * b0[k]; b1[r] -= a * b1[k];
            b2[r] -= a * b2[k]; b3[r] -= a * b3[k];
        }
    }
    for (; j < n_cur; ++j) {
        double *bj = B_blk + j * ldb;
        double xk = bj[k];
        __m512d vx = _mm512_set1_pd(xk);
        size_t r = r0;
        for (; r + 8 <= r1; r += 8) {
            _mm512_storeu_pd(bj + r, _mm512_fnmadd_pd(_mm512_loadu_pd(col + r), vx, _mm512_loadu_pd(bj + r)));
        }
        for (; r < r1; ++r) bj[r] -= col[r] * xk;
    }
}

static inline void left_blk_bounds(int backward, size_t M, size_t MB, size_t n_blks,
                                   size_t b, size_t *out_i0, size_t *out_mb) {
    size_t idx = backward ? (n_blks - 1u - b) : b;
    size_t i0 = idx * MB;
    *out_i0 = i0;
    *out_mb = min_sz(MB, M - i0);
}

static void trsm_left_colstrip_ex(trsm_left_mode_t mode, size_t M, size_t n_cur, double alpha,
                                  const double *A, size_t lda,
                                  double *B, size_t ldb) {
    if (alpha == 0.0) {
        for (size_t j = 0; j < n_cur; ++j) memset(B + j * ldb, 0, M * sizeof(double));
        return;
    }
    if (alpha != 1.0) {
        for (size_t j = 0; j < n_cur; ++j) scale_f64_line(B + j * ldb, M, alpha);
    }

    const size_t MB = 64u;
    const int backward = (mode == TRSM_LEFT_UPPER_NONUNIT || mode == TRSM_LEFT_LOWER_TRANS);
    const int is_unit = (mode == TRSM_LEFT_LOWER_UNIT);
    const size_t n_blks = (M + MB - 1u) / MB;

    for (size_t b = 0; b < n_blks; ++b) {
        size_t i0, mb;
        left_blk_bounds(backward, M, MB, n_blks, b, &i0, &mb);
        if (mode == TRSM_LEFT_LOWER_TRANS) {
            for (size_t kk = mb; kk > 0; --kk) {
                size_t k = kk - 1u;
                const double *Lcol = A + (i0 + k) * lda + i0;
                double d = Lcol[k], ad = fabs(d);
                int use_inv = (ad >= DBL_MIN && ad <= 0x1p+1022);
                double inv_d = guarded_recip_f64(d, use_inv);
                double max_num = guarded_mul_p1023_f64(ad, use_inv && ad < 1.0);
                for (size_t j = 0; j < n_cur; ++j) {
                    double *bj = B + j * ldb + i0;
                    __m512d vsum = _mm512_setzero_pd();
                    size_t r = k + 1u;
                    for (; r + 8u <= mb; r += 8u) {
                        vsum = _mm512_fmadd_pd(_mm512_loadu_pd(Lcol + r), _mm512_loadu_pd(bj + r), vsum);
                    }
                    double sum = bj[k] - _mm512_reduce_add_pd(vsum);
                    for (; r < mb; ++r) sum -= Lcol[r] * bj[r];
                    bj[k] = !use_inv ? (sum / d)
                          : (ad >= 1.0) ? (sum * inv_d)
                          : trsm_recip_or_div_sd(sum, inv_d, d, max_num);
                }
            }
        } else {
            for (size_t step = 0; step < mb; ++step) {
                size_t k = backward ? (mb - 1u - step) : step;
                const double *Acol = A + (i0 + k) * lda + i0;
                if (!is_unit) {
                    double d = Acol[k], ad = fabs(d);
                    if (ad >= DBL_MIN && ad <= 0x1p+1022) {
                        double inv_d = 1.0 / d;
                        if (ad >= 1.0) {
                            for (size_t j = 0; j < n_cur; ++j) B[j * ldb + i0 + k] *= inv_d;
                        } else {
                            double max_num = ad * 0x1p+1023;
                            for (size_t j = 0; j < n_cur; ++j) {
                                B[j * ldb + i0 + k] = trsm_recip_or_div_sd(
                                    B[j * ldb + i0 + k], inv_d, d, max_num);
                            }
                        }
                    } else {
                        for (size_t j = 0; j < n_cur; ++j) B[j * ldb + i0 + k] /= d;
                    }
                }
                trsm_colstrip_rank1(n_cur, k, backward ? 0u : (k + 1u), backward ? k : mb,
                                    Acol, B + i0, ldb);
            }
        }

        size_t t_start = backward ? 0u : (i0 + mb);
        size_t m_rem = backward ? i0 : (M - (i0 + mb));
        if (m_rem > 0) {
            int row_contig = (mode == TRSM_LEFT_LOWER_TRANS);
            product_t update = {
                .M = m_rem, .N = n_cur, .K = mb, .col_major = 1, .a_row_contig = row_contig,
                .A = row_contig ? (A + i0) : (A + i0 * lda + t_start), .lda = lda,
                .B = B + i0, .ldb = ldb, .C = B + t_start, .ldc = ldb,
                .alpha_re = -1.0, .beta_re = 1.0
            };
            serial_product(&update, PRODUCT_D);
        }
    }
}

static void unpack_strip_n24_colmajor(size_t mb, size_t nr,
                                     const double * restrict bp,
                                     double *B, size_t ldb) {
    size_t k = 0;
    if (nr == 24u) {
        for (; k + 8u <= mb; k += 8u) {
            const double *s = bp + k * 24u;
            for (size_t g = 0; g < 3u; ++g) {
                __m512d r0 = _mm512_load_pd(s + 0u * 24u + g * 8u);
                __m512d r1 = _mm512_load_pd(s + 1u * 24u + g * 8u);
                __m512d r2 = _mm512_load_pd(s + 2u * 24u + g * 8u);
                __m512d r3 = _mm512_load_pd(s + 3u * 24u + g * 8u);
                __m512d r4 = _mm512_load_pd(s + 4u * 24u + g * 8u);
                __m512d r5 = _mm512_load_pd(s + 5u * 24u + g * 8u);
                __m512d r6 = _mm512_load_pd(s + 6u * 24u + g * 8u);
                __m512d r7 = _mm512_load_pd(s + 7u * 24u + g * 8u);
                avx512_transpose_8x8(&r0, &r1, &r2, &r3, &r4, &r5, &r6, &r7);
                double *dg = B + g * 8u * ldb + k;
                _mm512_storeu_pd(dg + 0u * ldb, r0);
                _mm512_storeu_pd(dg + 1u * ldb, r1);
                _mm512_storeu_pd(dg + 2u * ldb, r2);
                _mm512_storeu_pd(dg + 3u * ldb, r3);
                _mm512_storeu_pd(dg + 4u * ldb, r4);
                _mm512_storeu_pd(dg + 5u * ldb, r5);
                _mm512_storeu_pd(dg + 6u * ldb, r6);
                _mm512_storeu_pd(dg + 7u * ldb, r7);
            }
        }
    }
    for (; k < mb; ++k) {
        const double *s = bp + k * 24u;
        for (size_t j = 0; j < nr; ++j) B[j * ldb + k] = s[j];
    }
}

static void trsm_packed_b_update_rows(size_t gr0, size_t gr1, size_t k0, size_t kb,
                                      const double *A, size_t lda,
                                      double * restrict bp) {
    size_t gr = gr0;
    for (; gr + 4u <= gr1; gr += 4u) {
        double *row0 = bp + (gr + 0u) * 24u, *row1 = bp + (gr + 1u) * 24u;
        double *row2 = bp + (gr + 2u) * 24u, *row3 = bp + (gr + 3u) * 24u;
        __m512d c00 = _mm512_load_pd(row0 + 0u), c01 = _mm512_load_pd(row0 + 8u), c02 = _mm512_load_pd(row0 + 16u);
        __m512d c10 = _mm512_load_pd(row1 + 0u), c11 = _mm512_load_pd(row1 + 8u), c12 = _mm512_load_pd(row1 + 16u);
        __m512d c20 = _mm512_load_pd(row2 + 0u), c21 = _mm512_load_pd(row2 + 8u), c22 = _mm512_load_pd(row2 + 16u);
        __m512d c30 = _mm512_load_pd(row3 + 0u), c31 = _mm512_load_pd(row3 + 8u), c32 = _mm512_load_pd(row3 + 16u);
        for (size_t k = 0; k < kb; ++k) {
            const double *Ak = A + (k0 + k) * lda + gr;
            const double *pk = bp + (k0 + k) * 24u;
            __m512d p0 = _mm512_load_pd(pk + 0u), p1 = _mm512_load_pd(pk + 8u), p2 = _mm512_load_pd(pk + 16u);
            __m512d a0 = _mm512_set1_pd(Ak[0]), a1 = _mm512_set1_pd(Ak[1]);
            __m512d a2 = _mm512_set1_pd(Ak[2]), a3 = _mm512_set1_pd(Ak[3]);
            c00 = _mm512_fnmadd_pd(a0, p0, c00); c01 = _mm512_fnmadd_pd(a0, p1, c01); c02 = _mm512_fnmadd_pd(a0, p2, c02);
            c10 = _mm512_fnmadd_pd(a1, p0, c10); c11 = _mm512_fnmadd_pd(a1, p1, c11); c12 = _mm512_fnmadd_pd(a1, p2, c12);
            c20 = _mm512_fnmadd_pd(a2, p0, c20); c21 = _mm512_fnmadd_pd(a2, p1, c21); c22 = _mm512_fnmadd_pd(a2, p2, c22);
            c30 = _mm512_fnmadd_pd(a3, p0, c30); c31 = _mm512_fnmadd_pd(a3, p1, c31); c32 = _mm512_fnmadd_pd(a3, p2, c32);
        }
        _mm512_store_pd(row0 + 0u, c00); _mm512_store_pd(row0 + 8u, c01); _mm512_store_pd(row0 + 16u, c02);
        _mm512_store_pd(row1 + 0u, c10); _mm512_store_pd(row1 + 8u, c11); _mm512_store_pd(row1 + 16u, c12);
        _mm512_store_pd(row2 + 0u, c20); _mm512_store_pd(row2 + 8u, c21); _mm512_store_pd(row2 + 16u, c22);
        _mm512_store_pd(row3 + 0u, c30); _mm512_store_pd(row3 + 8u, c31); _mm512_store_pd(row3 + 16u, c32);
    }
    for (; gr < gr1; ++gr) {
        double *rp = bp + gr * 24u;
        __m512d c0 = _mm512_load_pd(rp + 0u), c1 = _mm512_load_pd(rp + 8u), c2 = _mm512_load_pd(rp + 16u);
        for (size_t k = 0; k < kb; ++k) {
            __m512d va = _mm512_set1_pd(A[(k0 + k) * lda + gr]);
            const double *pk = bp + (k0 + k) * 24u;
            c0 = _mm512_fnmadd_pd(va, _mm512_load_pd(pk + 0u), c0);
            c1 = _mm512_fnmadd_pd(va, _mm512_load_pd(pk + 8u), c1);
            c2 = _mm512_fnmadd_pd(va, _mm512_load_pd(pk + 16u), c2);
        }
        _mm512_store_pd(rp + 0u, c0);
        _mm512_store_pd(rp + 8u, c1);
        _mm512_store_pd(rp + 16u, c2);
    }
}

/*
 * Solve T(mb x mb) * X = B(mb x nr) inside L1-contiguous bp[mb][24] for lower
 * (unit/non-unit) or upper (non-unit, also used for pre-transposed L^T), leaving
 * packed X in bp for immediate 8x24 GEMM and unpacking to B once.
 */
static void trsm_packed_b_8blocked(size_t mb, size_t nr,
                                   const double *A, size_t lda,
                                   const double * restrict inv_diag,
                                   int upper, int is_unit,
                                   double *B, size_t ldb,
                                   double * restrict bp) {
    pack_strip_n24(mb, nr, B, ldb, 0, bp);

    size_t n8 = (mb + 7u) / 8u;
    for (size_t blk = 0; blk < n8; ++blk) {
        size_t k0 = (upper ? (n8 - 1u - blk) : blk) * 8u;
        size_t kb = min_sz(8u, mb - k0);
        for (size_t step = 0; step < kb; ++step) {
            size_t k = upper ? (kb - 1u - step) : step;
            size_t gk = k0 + k;
            double *xk_p = bp + gk * 24u;
            __m512d x0 = _mm512_load_pd(xk_p + 0u);
            __m512d x1 = _mm512_load_pd(xk_p + 8u);
            __m512d x2 = _mm512_load_pd(xk_p + 16u);
            const double *Acol = A + gk * lda;
            if (!is_unit) {
                double d = Acol[gk], ad = fabs(d);
                if (ad >= DBL_MIN && ad <= 0x1p+1022) {
                    __m512d vinv = _mm512_set1_pd(inv_diag ? inv_diag[gk] : (1.0 / d));
                    if (ad >= 1.0) {
                        x0 = _mm512_mul_pd(x0, vinv);
                        x1 = _mm512_mul_pd(x1, vinv);
                        x2 = _mm512_mul_pd(x2, vinv);
                    } else {
                        __m512d vd = _mm512_set1_pd(d);
                        __m512d vlim = _mm512_set1_pd(ad * 0x1p+1023);
                        x0 = trsm_recip_or_div_pd(x0, vinv, vd, vlim);
                        x1 = trsm_recip_or_div_pd(x1, vinv, vd, vlim);
                        x2 = trsm_recip_or_div_pd(x2, vinv, vd, vlim);
                    }
                } else {
                    __m512d vd = _mm512_set1_pd(d);
                    x0 = _mm512_div_pd(x0, vd);
                    x1 = _mm512_div_pd(x1, vd);
                    x2 = _mm512_div_pd(x2, vd);
                }
                _mm512_store_pd(xk_p +  0u, x0);
                _mm512_store_pd(xk_p +  8u, x1);
                _mm512_store_pd(xk_p + 16u, x2);
            }
            size_t r0 = upper ? 0u : (k + 1u);
            size_t r1 = upper ? k : kb;
            for (size_t r = r0; r < r1; ++r) {
                size_t gr = k0 + r;
                __m512d va = _mm512_set1_pd(Acol[gr]);
                double *rp = bp + gr * 24u;
                _mm512_store_pd(rp +  0u, _mm512_fnmadd_pd(va, x0, _mm512_load_pd(rp +  0u)));
                _mm512_store_pd(rp +  8u, _mm512_fnmadd_pd(va, x1, _mm512_load_pd(rp +  8u)));
                _mm512_store_pd(rp + 16u, _mm512_fnmadd_pd(va, x2, _mm512_load_pd(rp + 16u)));
            }
        }
        size_t gr0 = upper ? 0u : (k0 + kb);
        size_t gr1 = upper ? k0 : mb;
        if (gr0 < gr1) trsm_packed_b_update_rows(gr0, gr1, k0, kb, A, lda, bp);
    }

    unpack_strip_n24_colmajor(mb, nr, bp, B, ldb);
}

/* Used by native/panels.inc for unit-lower panel TRSM. */
static inline void trsm_l_packed_b_8blocked(size_t mb, size_t nr,
                                            const double *A, size_t lda,
                                            double *B, size_t ldb,
                                            double * restrict bp) {
    trsm_packed_b_8blocked(mb, nr, A, lda, NULL, 0, 1, B, ldb, bp);
}

static void pack_diag_left_slice(trsm_left_mode_t mode,
                                 size_t s0, size_t s1, size_t mb,
                                 const double *A, size_t lda,
                                 double *dst, size_t ld_d,
                                 double *inv_d) {
    if (mode == TRSM_LEFT_LOWER_NONUNIT) {
        /* Strictly lower triangle r >= c (NaN-upper safe). */
        for (size_t c = s0; c < s1; ++c) {
            const double *src_col = A + c * lda;
            double d = src_col[c], ad = fabs(d);
            inv_d[c] = guarded_recip_f64(d, ad >= DBL_MIN && ad <= 0x1p+1022);
            memcpy(dst + c * ld_d + c, src_col + c, (mb - c) * sizeof(double));
        }
    } else if (mode == TRSM_LEFT_UPPER_NONUNIT) {
        for (size_t c = s0; c < s1; ++c) {
            const double *src_col = A + c * lda;
            double d = src_col[c], ad = fabs(d);
            inv_d[c] = guarded_recip_f64(d, ad >= DBL_MIN && ad <= 0x1p+1022);
            memcpy(dst + c * ld_d, src_col, (c + 1u) * sizeof(double));
        }
    } else if (mode == TRSM_LEFT_LOWER_TRANS) {
        /* Transpose strictly lower triangle of A into upper triangle of dst (row r >= col c). */
        for (size_t r = s0; r < s1; ++r) {
            double *dst_col = dst + r * ld_d;
            for (size_t c = 0; c <= r; ++c) dst_col[c] = A[c * lda + r];
            double d = dst_col[r], ad = fabs(d);
            inv_d[r] = guarded_recip_f64(d, ad >= DBL_MIN && ad <= 0x1p+1022);
        }
    }
}

typedef struct {
    size_t M, N;
    double alpha;
    const double *A; size_t lda;
    double *B; size_t ldb;
    size_t strip;
    trsm_left_mode_t left_mode;
    _Atomic size_t next_strip;
} trsm_ctx_t;

static void trsm_l_worker(ozaki_amx_plan_t *plan, int tid, void *raw) {
    (void)plan; (void)tid;
    trsm_ctx_t *ctx = (trsm_ctx_t *)raw;
    double tmp_bp[128 * 24] __attribute__((aligned(64)));
    for (;;) {
        size_t j0 = atomic_fetch_add_explicit(&ctx->next_strip, ctx->strip, memory_order_relaxed);
        if (j0 >= ctx->N) break;
        size_t nc = min_sz(ctx->strip, ctx->N - j0);
        if (ctx->M <= 128u && nc <= 24u && ctx->alpha == 1.0 &&
            ctx->left_mode != TRSM_LEFT_LOWER_TRANS) {
            trsm_packed_b_8blocked(ctx->M, nc, ctx->A, ctx->lda, NULL,
                                   ctx->left_mode == TRSM_LEFT_UPPER_NONUNIT,
                                   ctx->left_mode == TRSM_LEFT_LOWER_UNIT,
                                   ctx->B + j0 * ctx->ldb, ctx->ldb, tmp_bp);
        } else {
            trsm_left_colstrip_ex(ctx->left_mode, ctx->M, nc, ctx->alpha,
                                  ctx->A, ctx->lda,
                                  ctx->B + j0 * ctx->ldb, ctx->ldb);
        }
    }
}

typedef struct {
    size_t           M, N;
    size_t           slab;
    size_t           mc_a;
    const double    *A;
    size_t           lda;
    double          *B;
    size_t           ldb;
    double          *a_ws;
    double          *b_ws;
    double          *diag_ws;
    double          *b_pad;
    size_t           ld_pad;
    size_t           a_half;
    size_t           b_half;
    size_t           d_half;
    size_t           ld_d;
    trsm_left_mode_t left_mode;
    double           inv_diag[2][128];
    fp64_spin_bar_t  bar;
    _Alignas(64) _Atomic size_t next_blk;
} trsm_fused_ctx_t;

static void trsm_l_fused_worker(ozaki_amx_plan_t *plan, int tid, void *raw) {
    trsm_fused_ctx_t *ctx = (trsm_fused_ctx_t *)raw;
    int nt = plan ? plan_active_nt(plan) : 1;
    int ltid = tid;
    uint64_t sense = 0;

    const size_t M = ctx->M, N_tot = ctx->N, lda = ctx->lda, ldb = ctx->ldb;
    const double *A = ctx->A;
    double *B_base = ctx->B;
    const trsm_left_mode_t mode = ctx->left_mode;
    const int is_unit = (mode == TRSM_LEFT_LOWER_UNIT);
    const int backward = (mode == TRSM_LEFT_UPPER_NONUNIT || mode == TRSM_LEFT_LOWER_TRANS);
    const int row_contig = (mode == TRSM_LEFT_LOWER_TRANS);
    const size_t ld_d = ctx->ld_d;
    const size_t MB = 128u;
    const size_t n_blks = (M + MB - 1u) / MB;

    double tmp_tile[8 * 24] __attribute__((aligned(64)));
    double tmp_bp[128 * 24] __attribute__((aligned(64)));
    double stack_ap[128 * 8] __attribute__((aligned(64)));

    int buf_idx = 0, d_idx = 0;
    for (size_t jc = 0; jc < N_tot; jc += ctx->slab) {
        size_t N = min_sz(ctx->slab, N_tot - jc);
        double *B_orig = B_base + jc * ldb;
        double *B = ctx->b_pad ? ctx->b_pad : B_orig;
        size_t wldb = ctx->b_pad ? ctx->ld_pad : ldb;
        size_t n_panels = (N + 23u) / 24u;

        if (ctx->b_pad) {
            size_t c0, c1;
            split_range(N, nt, ltid, &c0, &c1);
            for (size_t j = c0; j < c1; ++j) {
                memcpy(B + j * wldb, B_orig + j * ldb, M * sizeof(double));
            }
        }
        if (!is_unit) {
            size_t i0_0, mb_0, ds0, ds1;
            left_blk_bounds(backward, M, MB, n_blks, 0u, &i0_0, &mb_0);
            split_range(mb_0, nt, ltid, &ds0, &ds1);
            pack_diag_left_slice(mode, ds0, ds1, mb_0, A + i0_0 * lda + i0_0, lda,
                                 ctx->diag_ws + (size_t)d_idx * ctx->d_half, ld_d,
                                 ctx->inv_diag[d_idx]);
            fp64_spin_bar_wait(&ctx->bar, &sense);
        } else if (ctx->b_pad) {
            fp64_spin_bar_wait(&ctx->bar, &sense);
        }

        for (size_t b = 0; b < n_blks; ++b) {
            size_t i0, mb;
            left_blk_bounds(backward, M, MB, n_blks, b, &i0, &mb);
            size_t t_start = backward ? 0u : (i0 + mb);
            size_t m_rem = backward ? i0 : (M - (i0 + mb));

            double *cur_b = ctx->b_ws + (size_t)buf_idx * ctx->b_half;
            const double *cur_diag = is_unit ? (A + i0 * lda + i0)
                                             : (ctx->diag_ws + (size_t)d_idx * ctx->d_half);
            const size_t cur_ld_d = is_unit ? lda : ld_d;
            const double *cur_inv = is_unit ? NULL : ctx->inv_diag[d_idx];
            if (m_rem > 0) {
                buf_idx ^= 1;
                if (!is_unit) d_idx ^= 1;
            }

            size_t jp0, jp1;
            split_range(n_panels, nt, ltid, &jp0, &jp1);
            for (size_t jp = jp0; jp < jp1; ++jp) {
                size_t j = jp * 24u, nr = min_sz(24u, N - j);
                double *bp = (m_rem > 0) ? (cur_b + jp * mb * 24u) : tmp_bp;
                trsm_packed_b_8blocked(mb, nr, cur_diag, cur_ld_d, cur_inv,
                                       backward, is_unit, B + j * wldb + i0, wldb, bp);
            }

            if (m_rem > 0) {
                if (!is_unit) {
                    size_t i0_n, mb_n, ds0, ds1;
                    left_blk_bounds(backward, M, MB, n_blks, b + 1u, &i0_n, &mb_n);
                    split_range(mb_n, nt, ltid, &ds0, &ds1);
                    pack_diag_left_slice(mode, ds0, ds1, mb_n, A + i0_n * lda + i0_n, lda,
                                         ctx->diag_ws + (size_t)d_idx * ctx->d_half, ld_d,
                                         ctx->inv_diag[d_idx]);
                }

                if (!ctx->a_ws) {
                    /* Path A (N <= 192): L1-streaming stack_ap, zero a_ws DRAM traffic. */
                    fp64_spin_bar_wait(&ctx->bar, &sense);
                    size_t m_panels = (m_rem + 7u) / 8u, ip0, ip1;
                    split_range(m_panels, nt, ltid, &ip0, &ip1);
                    for (size_t ip = ip0; ip < ip1; ++ip) {
                        size_t i = t_start + ip * 8u;
                        size_t mr = min_sz(8u, t_start + m_rem - i);
                        const double *a_src = row_contig ? (A + i * lda + i0) : (A + i0 * lda + i);
                        pack_strip_m8(mr, mb, a_src, lda, row_contig, stack_ap);
                        packed_f64_region_t strip = {
                            stack_ap, cur_b, B + i, mr, N, mb, wldb, 1, -1.0, 1.0
                        };
                        for (size_t jp = 0; jp < n_panels; ++jp) {
                            update_packed_f64_tile(&strip, 0u, jp, tmp_tile, 0, 0, 0);
                        }
                    }
                    fp64_spin_bar_wait(&ctx->bar, &sense);
                } else {
                    /* Path B (N > 192): MC_A-bounded shared a_ws + 2D grid GEMM. */
                    for (size_t mc_off = 0; mc_off < m_rem; mc_off += ctx->mc_a) {
                        size_t mc = min_sz(ctx->mc_a, m_rem - mc_off);
                        size_t m_panels = (mc + 7u) / 8u, ip0, ip1;
                        split_range(m_panels, nt, ltid, &ip0, &ip1);
                        for (size_t ip = ip0; ip < ip1; ++ip) {
                            size_t i = t_start + mc_off + ip * 8u;
                            size_t mr = min_sz(8u, t_start + mc_off + mc - i);
                            const double *a_src = row_contig ? (A + i * lda + i0) : (A + i0 * lda + i);
                            pack_strip_m8(mr, mb, a_src, lda, row_contig, ctx->a_ws + ip * mb * 8u);
                        }
                        packed_f64_region_t region = {
                            ctx->a_ws, cur_b, B + t_start + mc_off, mc, N, mb, wldb, 1, -1.0, 1.0
                        };
                        update_trailing_matrix(&region, GRID_TRSM, nt, ltid, &ctx->next_blk,
                                               &ctx->bar, &sense, tmp_tile);
                    }
                }
            }
        }
        if (ctx->b_pad) {
            fp64_spin_bar_wait(&ctx->bar, &sense);
            size_t c0, c1;
            split_range(N, nt, ltid, &c0, &c1);
            for (size_t j = c0; j < c1; ++j) {
                memcpy(B_orig + j * ldb, B + j * wldb, M * sizeof(double));
            }
        }
        if (jc + ctx->slab < N_tot) {
            fp64_spin_bar_wait(&ctx->bar, &sense);
            buf_idx = 0;
            d_idx = 0;
        }
    }
}

/*
 * Solve X * L^T = alpha * B (ColMajor, X is mr x N, L is N x N lower triangle).
 * Strictly reads only L[i, j] with i >= j.
 */
static void trsm_right_lower_trans_rowstrip(size_t m_cur, size_t N, double alpha,
                                            const double *A, size_t lda,
                                            double *B, size_t ldb) {
    if (alpha == 0.0) {
        for (size_t j = 0; j < N; ++j) memset(B + j * ldb, 0, m_cur * sizeof(double));
        return;
    }
    if (alpha != 1.0) {
        for (size_t j = 0; j < N; ++j) scale_f64_line(B + j * ldb, m_cur, alpha);
    }

    const size_t NB = 48;
    for (size_t j0 = 0; j0 < N; j0 += NB) {
        size_t nb = min_sz(NB, N - j0);
        for (size_t c = 0; c < nb; ++c) {
            double diag = A[(j0 + c) * lda + (j0 + c)], ad = fabs(diag);
            double *xc = B + (j0 + c) * ldb;
            size_t i = 0;
            if (ad >= DBL_MIN && ad <= 0x1p+1022) {
                double inv_d = 1.0 / diag;
                __m512d vinv = _mm512_set1_pd(inv_d);
                if (ad >= 1.0) {
                    for (; i + 8 <= m_cur; i += 8) {
                        _mm512_storeu_pd(xc + i, _mm512_mul_pd(_mm512_loadu_pd(xc + i), vinv));
                    }
                    for (; i < m_cur; ++i) xc[i] *= inv_d;
                } else {
                    double max_num = ad * 0x1p+1023;
                    __m512d vlim = _mm512_set1_pd(max_num);
                    __m512d vd = _mm512_set1_pd(diag);
                    for (; i + 8 <= m_cur; i += 8) {
                        __m512d vx = _mm512_loadu_pd(xc + i);
                        _mm512_storeu_pd(xc + i, trsm_recip_or_div_pd(vx, vinv, vd, vlim));
                    }
                    for (; i < m_cur; ++i) {
                        xc[i] = trsm_recip_or_div_sd(xc[i], inv_d, diag, max_num);
                    }
                }
            } else {
                __m512d vd = _mm512_set1_pd(diag);
                for (; i + 8 <= m_cur; i += 8) {
                    _mm512_storeu_pd(xc + i, _mm512_div_pd(_mm512_loadu_pd(xc + i), vd));
                }
                for (; i < m_cur; ++i) xc[i] /= diag;
            }

            const double *Lcol = A + (j0 + c) * lda;
            for (size_t k = c + 1u; k < nb; ++k) {
                /* Strictly reads lower triangle: row j0+k > col j0+c */
                double lkc = Lcol[j0 + k];
                if (lkc == 0.0) continue;
                __m512d vlkc = _mm512_set1_pd(lkc);
                double *xk = B + (j0 + k) * ldb;
                size_t r = 0;
                for (; r + 8 <= m_cur; r += 8) {
                    _mm512_storeu_pd(xk + r,
                        _mm512_fnmadd_pd(_mm512_loadu_pd(xc + r), vlkc, _mm512_loadu_pd(xk + r)));
                }
                for (; r < m_cur; ++r) xk[r] -= xc[r] * lkc;
            }
        }

        if (j0 + nb < N) {
            /* Update B[:, j0+nb:N] -= B[:, j0:j0+nb] * A[j0+nb:N, j0:j0+nb]^T (strict lower!) */
            product_t update = {
                .M = m_cur, .N = N - (j0 + nb), .K = nb, .col_major = 1, .b_col_contig = 1,
                .A = B + j0 * ldb, .lda = ldb, .B = A + j0 * lda + (j0 + nb), .ldb = lda,
                .C = B + (j0 + nb) * ldb, .ldc = ldb, .alpha_re = -1.0, .beta_re = 1.0
            };
            serial_product(&update, PRODUCT_D);
        }
    }
}

/*
 * Solve X(mr x nb) * L(nb x nb)^T = B(mr x nb) (mr <= 8) inside L1-contiguous ap[nb][8],
 * leaving packed A strip in ap for immediate 8x24 GEMM and storing X back to B once.
 */
static void trsm_r_packed_a_8blocked(size_t mr, size_t nb,
                                     const double *A, size_t lda,
                                     const double * restrict inv_diag,
                                     double *B, size_t ldb,
                                     double * restrict ap) {
    pack_strip_m8(mr, nb, B, ldb, 0, ap);

    for (size_t c0 = 0; c0 < nb; c0 += 8u) {
        size_t cb = min_sz(8u, nb - c0);
        for (size_t c = 0; c < cb; ++c) {
            size_t gc = c0 + c;
            const double *Lcol = A + gc * lda;
            double diag = Lcol[gc], ad = fabs(diag);
            __m512d vx = _mm512_load_pd(ap + gc * 8u);
            __m512d xc;
            if (ad >= DBL_MIN && ad <= 0x1p+1022) {
                __m512d vinv = _mm512_set1_pd(inv_diag ? inv_diag[gc] : (1.0 / diag));
                xc = (ad >= 1.0)
                    ? _mm512_mul_pd(vx, vinv)
                    : trsm_recip_or_div_pd(vx, vinv, _mm512_set1_pd(diag), _mm512_set1_pd(ad * 0x1p+1023));
            } else {
                xc = _mm512_div_pd(vx, _mm512_set1_pd(diag));
            }
            _mm512_store_pd(ap + gc * 8u, xc);
            for (size_t k = c + 1u; k < cb; ++k) {
                size_t gk = c0 + k;
                double *pk = ap + gk * 8u;
                _mm512_store_pd(pk, _mm512_fnmadd_pd(xc, _mm512_set1_pd(Lcol[gk]), _mm512_load_pd(pk)));
            }
        }

        if (c0 + cb < nb) {
            __m512d x0 = _mm512_load_pd(ap + (c0 + 0u) * 8u);
            __m512d x1 = _mm512_load_pd(ap + (c0 + 1u) * 8u);
            __m512d x2 = _mm512_load_pd(ap + (c0 + 2u) * 8u);
            __m512d x3 = _mm512_load_pd(ap + (c0 + 3u) * 8u);
            __m512d x4 = _mm512_load_pd(ap + (c0 + 4u) * 8u);
            __m512d x5 = _mm512_load_pd(ap + (c0 + 5u) * 8u);
            __m512d x6 = _mm512_load_pd(ap + (c0 + 6u) * 8u);
            __m512d x7 = _mm512_load_pd(ap + (c0 + 7u) * 8u);
            const double *L0 = A + (c0 + 0u) * lda, *L1 = A + (c0 + 1u) * lda;
            const double *L2 = A + (c0 + 2u) * lda, *L3 = A + (c0 + 3u) * lda;
            const double *L4 = A + (c0 + 4u) * lda, *L5 = A + (c0 + 5u) * lda;
            const double *L6 = A + (c0 + 6u) * lda, *L7 = A + (c0 + 7u) * lda;

            size_t gk = c0 + cb;
            for (; gk + 4u <= nb; gk += 4u) {
                __m512d g0 = _mm512_load_pd(ap + (gk + 0u) * 8u);
                __m512d g1 = _mm512_load_pd(ap + (gk + 1u) * 8u);
                __m512d g2 = _mm512_load_pd(ap + (gk + 2u) * 8u);
                __m512d g3 = _mm512_load_pd(ap + (gk + 3u) * 8u);
                g0 = _mm512_fnmadd_pd(x0, _mm512_set1_pd(L0[gk + 0u]), g0);
                g1 = _mm512_fnmadd_pd(x0, _mm512_set1_pd(L0[gk + 1u]), g1);
                g2 = _mm512_fnmadd_pd(x0, _mm512_set1_pd(L0[gk + 2u]), g2);
                g3 = _mm512_fnmadd_pd(x0, _mm512_set1_pd(L0[gk + 3u]), g3);
                g0 = _mm512_fnmadd_pd(x1, _mm512_set1_pd(L1[gk + 0u]), g0);
                g1 = _mm512_fnmadd_pd(x1, _mm512_set1_pd(L1[gk + 1u]), g1);
                g2 = _mm512_fnmadd_pd(x1, _mm512_set1_pd(L1[gk + 2u]), g2);
                g3 = _mm512_fnmadd_pd(x1, _mm512_set1_pd(L1[gk + 3u]), g3);
                g0 = _mm512_fnmadd_pd(x2, _mm512_set1_pd(L2[gk + 0u]), g0);
                g1 = _mm512_fnmadd_pd(x2, _mm512_set1_pd(L2[gk + 1u]), g1);
                g2 = _mm512_fnmadd_pd(x2, _mm512_set1_pd(L2[gk + 2u]), g2);
                g3 = _mm512_fnmadd_pd(x2, _mm512_set1_pd(L2[gk + 3u]), g3);
                g0 = _mm512_fnmadd_pd(x3, _mm512_set1_pd(L3[gk + 0u]), g0);
                g1 = _mm512_fnmadd_pd(x3, _mm512_set1_pd(L3[gk + 1u]), g1);
                g2 = _mm512_fnmadd_pd(x3, _mm512_set1_pd(L3[gk + 2u]), g2);
                g3 = _mm512_fnmadd_pd(x3, _mm512_set1_pd(L3[gk + 3u]), g3);
                g0 = _mm512_fnmadd_pd(x4, _mm512_set1_pd(L4[gk + 0u]), g0);
                g1 = _mm512_fnmadd_pd(x4, _mm512_set1_pd(L4[gk + 1u]), g1);
                g2 = _mm512_fnmadd_pd(x4, _mm512_set1_pd(L4[gk + 2u]), g2);
                g3 = _mm512_fnmadd_pd(x4, _mm512_set1_pd(L4[gk + 3u]), g3);
                g0 = _mm512_fnmadd_pd(x5, _mm512_set1_pd(L5[gk + 0u]), g0);
                g1 = _mm512_fnmadd_pd(x5, _mm512_set1_pd(L5[gk + 1u]), g1);
                g2 = _mm512_fnmadd_pd(x5, _mm512_set1_pd(L5[gk + 2u]), g2);
                g3 = _mm512_fnmadd_pd(x5, _mm512_set1_pd(L5[gk + 3u]), g3);
                g0 = _mm512_fnmadd_pd(x6, _mm512_set1_pd(L6[gk + 0u]), g0);
                g1 = _mm512_fnmadd_pd(x6, _mm512_set1_pd(L6[gk + 1u]), g1);
                g2 = _mm512_fnmadd_pd(x6, _mm512_set1_pd(L6[gk + 2u]), g2);
                g3 = _mm512_fnmadd_pd(x6, _mm512_set1_pd(L6[gk + 3u]), g3);
                g0 = _mm512_fnmadd_pd(x7, _mm512_set1_pd(L7[gk + 0u]), g0);
                g1 = _mm512_fnmadd_pd(x7, _mm512_set1_pd(L7[gk + 1u]), g1);
                g2 = _mm512_fnmadd_pd(x7, _mm512_set1_pd(L7[gk + 2u]), g2);
                g3 = _mm512_fnmadd_pd(x7, _mm512_set1_pd(L7[gk + 3u]), g3);
                _mm512_store_pd(ap + (gk + 0u) * 8u, g0);
                _mm512_store_pd(ap + (gk + 1u) * 8u, g1);
                _mm512_store_pd(ap + (gk + 2u) * 8u, g2);
                _mm512_store_pd(ap + (gk + 3u) * 8u, g3);
            }
            for (; gk < nb; ++gk) {
                __m512d g = _mm512_load_pd(ap + gk * 8u);
                g = _mm512_fnmadd_pd(x0, _mm512_set1_pd(L0[gk]), g);
                g = _mm512_fnmadd_pd(x1, _mm512_set1_pd(L1[gk]), g);
                g = _mm512_fnmadd_pd(x2, _mm512_set1_pd(L2[gk]), g);
                g = _mm512_fnmadd_pd(x3, _mm512_set1_pd(L3[gk]), g);
                g = _mm512_fnmadd_pd(x4, _mm512_set1_pd(L4[gk]), g);
                g = _mm512_fnmadd_pd(x5, _mm512_set1_pd(L5[gk]), g);
                g = _mm512_fnmadd_pd(x6, _mm512_set1_pd(L6[gk]), g);
                g = _mm512_fnmadd_pd(x7, _mm512_set1_pd(L7[gk]), g);
                _mm512_store_pd(ap + gk * 8u, g);
            }
        }
    }

    if (mr == 8u) {
        for (size_t c = 0; c < nb; ++c) {
            _mm512_storeu_pd(B + c * ldb, _mm512_load_pd(ap + c * 8u));
        }
    } else {
        __mmask8 mk = (__mmask8)((1u << mr) - 1u);
        for (size_t c = 0; c < nb; ++c) {
            _mm512_mask_storeu_pd(B + c * ldb, mk, _mm512_load_pd(ap + c * 8u));
        }
    }
}

static void trsm_r_worker(ozaki_amx_plan_t *plan, int tid, void *raw) {
    (void)plan; (void)tid;
    trsm_ctx_t *ctx = (trsm_ctx_t *)raw;
    double tmp_ap[128 * 8] __attribute__((aligned(64)));
    for (;;) {
        size_t i0 = atomic_fetch_add_explicit(&ctx->next_strip, ctx->strip, memory_order_relaxed);
        if (i0 >= ctx->M) break;
        size_t mc = min_sz(ctx->strip, ctx->M - i0);
        if (ctx->alpha == 1.0 && ctx->N <= 128u) {
            for (size_t r = 0; r < mc; r += 8u) {
                size_t mr = min_sz(8u, mc - r);
                trsm_r_packed_a_8blocked(mr, ctx->N, ctx->A, ctx->lda, NULL,
                                         ctx->B + i0 + r, ctx->ldb, tmp_ap);
            }
        } else {
            trsm_right_lower_trans_rowstrip(mc, ctx->N, ctx->alpha,
                                            ctx->A, ctx->lda,
                                            ctx->B + i0, ctx->ldb);
        }
    }
}

static void trsm_r_fused_worker(ozaki_amx_plan_t *plan, int tid, void *raw) {
    trsm_fused_ctx_t *ctx = (trsm_fused_ctx_t *)raw;
    int nt = plan ? plan_active_nt(plan) : 1;
    int ltid = tid;
    uint64_t sense = 0;

    const size_t M_tot = ctx->M, N = ctx->N, lda = ctx->lda, ldb = ctx->ldb;
    const double *A = ctx->A;
    double *B_base = ctx->B;
    const size_t ld_d = ctx->ld_d;
    double tmp_tile[8 * 24] __attribute__((aligned(64)));
    double tmp_ap[128 * 8] __attribute__((aligned(64)));

    const size_t NB = 128u;
    int buf_idx = 0, d_idx = 0;
    for (size_t ic = 0; ic < M_tot; ic += ctx->slab) {
        size_t M = min_sz(ctx->slab, M_tot - ic);
        double *B_orig = B_base + ic;
        double *B = ctx->b_pad ? ctx->b_pad : B_orig;
        size_t wldb = ctx->b_pad ? ctx->ld_pad : ldb;
        size_t m_panels = (M + 7u) / 8u;

        if (ctx->b_pad) {
            size_t c0, c1;
            split_range(N, nt, ltid, &c0, &c1);
            for (size_t j = c0; j < c1; ++j) {
                memcpy(B + j * wldb, B_orig + j * ldb, M * sizeof(double));
            }
        }
        {
            size_t nb0 = min_sz(NB, N), dc0, dc1;
            split_range(nb0, nt, ltid, &dc0, &dc1);
            pack_diag_left_slice(TRSM_LEFT_LOWER_NONUNIT, dc0, dc1, nb0, A, lda,
                                 ctx->diag_ws + (size_t)d_idx * ctx->d_half, ld_d,
                                 ctx->inv_diag[d_idx]);
            fp64_spin_bar_wait(&ctx->bar, &sense);
        }

        for (size_t j0 = 0; j0 < N; j0 += NB) {
            size_t nb = min_sz(NB, N - j0);
            size_t next_j = j0 + nb;
            double *cur_a = ctx->a_ws + (size_t)buf_idx * ctx->a_half;
            double *cur_b = ctx->b_ws + (size_t)buf_idx * ctx->b_half;
            const double *cur_diag = ctx->diag_ws + (size_t)d_idx * ctx->d_half;
            const double *cur_inv = ctx->inv_diag[d_idx];
            if (next_j < N) {
                buf_idx ^= 1;
                d_idx ^= 1;
            }

            size_t ip0, ip1;
            split_range(m_panels, nt, ltid, &ip0, &ip1);
            for (size_t ip = ip0; ip < ip1; ++ip) {
                size_t i = ip * 8u, mr = min_sz(8u, M - i);
                double *ap = (next_j < N) ? (cur_a + ip * nb * 8u) : tmp_ap;
                trsm_r_packed_a_8blocked(mr, nb, cur_diag, ld_d, cur_inv,
                                         B + j0 * wldb + i, wldb, ap);
            }

            if (next_j < N) {
                size_t n_rem = N - next_j, n_panels = (n_rem + 23u) / 24u, jp0, jp1;
                split_range(n_panels, nt, ltid, &jp0, &jp1);
                for (size_t jp = jp0; jp < jp1; ++jp) {
                    size_t j = next_j + jp * 24u, nr = min_sz(24u, N - j);
                    pack_strip_n24(nb, nr, A + j0 * lda + j, lda, 1, cur_b + jp * nb * 24u);
                }

                size_t nb_nxt = min_sz(NB, N - next_j), dc0, dc1;
                split_range(nb_nxt, nt, ltid, &dc0, &dc1);
                pack_diag_left_slice(TRSM_LEFT_LOWER_NONUNIT, dc0, dc1, nb_nxt,
                                     A + next_j * lda + next_j, lda,
                                     ctx->diag_ws + (size_t)d_idx * ctx->d_half, ld_d,
                                     ctx->inv_diag[d_idx]);

                packed_f64_region_t region = {
                    cur_a, cur_b, B + next_j * wldb, M, n_rem, nb, wldb, 1, -1.0, 1.0
                };
                update_trailing_matrix(&region, GRID_TRSM, nt, ltid, &ctx->next_blk,
                                       &ctx->bar, &sense, tmp_tile);
            }
        }
        if (ctx->b_pad) {
            fp64_spin_bar_wait(&ctx->bar, &sense);
            size_t c0, c1;
            split_range(N, nt, ltid, &c0, &c1);
            for (size_t j = c0; j < c1; ++j) {
                memcpy(B_orig + j * ldb, B + j * wldb, M * sizeof(double));
            }
        }
        if (ic + ctx->slab < M_tot) {
            fp64_spin_bar_wait(&ctx->bar, &sense);
        }
    }
}

static size_t trsm_fused_ws_bytes(ozaki_amx_plan_t *plan, int right, trsm_left_mode_t left_mode,
                                  size_t M, size_t N, double alpha,
                                  size_t *slab_out, size_t *mc_a_out,
                                  size_t *a_planes_out, size_t *ap_out,
                                  size_t *bp_out, size_t *ld_d_out, size_t *dp_out) {
    if (!M || !N || alpha == 0.0) return 0u;
    size_t order = right ? N : M, count = right ? M : N;
    int nt = plan ? plan_active_nt(plan) : 1;
    if (nt <= 1 || (double)M * (double)order * (double)N < 2.0e5) return 0u;
    int fused = right ? (order > 64u && count >= 32u)
                      : (order > 64u && (count >= 64u || order > 128u));
    if (!fused) return 0u;

    const int is_unit = (!right && left_mode == TRSM_LEFT_LOWER_UNIT);
    const int stream_a = (!right && N <= 192u);
    const size_t mc_a = 4096u;
    size_t slab = right ? 4096u : (stream_a ? N : ((M > 4096u) ? 4104u : 8208u));
    size_t ap = right ? (padded_dim(min_sz(M, slab), 8u) * 128u)
                      : (stream_a ? 0u : (padded_dim(min_sz(M, mc_a), 8u) * 128u));
    size_t a_planes = right ? 2u : (stream_a ? 0u : 1u);
    size_t bp = padded_dim(right ? N : min_sz(N, slab), 24u) * 128u;
    size_t ld_d = is_unit ? 0u : 136u;
    size_t dp = ld_d * 128u;
    if (slab_out) *slab_out = slab;
    if (mc_a_out) *mc_a_out = mc_a;
    if (a_planes_out) *a_planes_out = a_planes;
    if (ap_out) *ap_out = ap;
    if (bp_out) *bp_out = bp;
    if (ld_d_out) *ld_d_out = ld_d;
    if (dp_out) *dp_out = dp;
    return (a_planes * ap + 2u * (bp + dp)) * sizeof(double);
}

static int trsm_plan_ex_ws(ozaki_amx_plan_t *plan, int right, trsm_left_mode_t left_mode,
                           size_t M, size_t N, double alpha,
                           const double *A, size_t lda, double *B, size_t ldb,
                           void *pre_ws) {
    if (!M || !N) return 0;
    size_t order = right ? N : M, count = right ? M : N;
    if (!A || !B || lda < order || ldb < M) return -1;
    int nt = plan ? plan_active_nt(plan) : 1;
    if (nt <= 1 || (double)M * (double)order * (double)N < 2.0e5) {
        if (right) trsm_right_lower_trans_rowstrip(M, N, alpha, A, lda, B, ldb);
        else trsm_left_colstrip_ex(left_mode, M, N, alpha, A, lda, B, ldb);
        return 0;
    }

    int fused = right ? (order > 64u && count >= 32u)
                      : (order > 64u && (count >= 64u || order > 128u));
    if (alpha == 0.0 || (fused && alpha != 1.0)) {
        int rc = ozaki_avx512_dgemm_plan(plan, OZAKI_COL_MAJOR, 0, 0, M, N, 0,
                                         0.0, NULL, M, NULL, 1, alpha, B, ldb);
        if (alpha == 0.0 || rc) return rc;
    }
    if (!fused) {
        size_t strip = right ? 32u : 24u;
        if ((count + strip - 1u) / strip < (size_t)nt * 2u)
            strip = padded_dim(max_sz(8u, count / ((size_t)nt * 2u)), 8u);
        trsm_ctx_t ctx = {M, N, alpha, A, lda, B, ldb, strip, left_mode, 0};
        ozaki_amx_plan_run(plan, right ? trsm_r_worker : trsm_l_worker, &ctx);
        return 0;
    }

    /* Acquire mandatory TRSM workspace first so optional L2-alias padding
     * can never starve the solver budget and force an unnecessary error. */
    const int is_unit = (!right && left_mode == TRSM_LEFT_LOWER_UNIT);
    size_t slab = 0u, mc_a = 0u, a_planes = 0u, ap = 0u, bp = 0u, ld_d = 0u, dp = 0u;
    size_t bytes = trsm_fused_ws_bytes(plan, right, left_mode, M, N, alpha,
                                       &slab, &mc_a, &a_planes, &ap, &bp, &ld_d, &dp);
    void *ws = pre_ws;
    int slot = -1;
    if (!ws && acquire_ws_buf(plan, bytes, &ws, &slot) != 0) return -1;
    /* Avoid L2 16-way set-conflict aliasing on pow2/1024-aligned leading dims
     * (e.g. in-place LU/CHOL with lda=16384/32768) by buffering each slab with
     * a padded stride; gracefully falls back in-place under tight solver budgets.
     * Padding may only shrink slab, so ws above remains large enough. */
    void *pad_ws = NULL;
    int pad_slot = -1;
    size_t ld_pad = 0u;
    if ((ldb & 1023u) == 0u && ldb >= 4096u && count >= 128u && order >= 128u) {
        const size_t max_pad_bytes = 96ULL << 20;
        if (right) {
            size_t ps = min_sz(slab, M);
            size_t lp = padded_dim(ps, 8u);
            if ((lp & 63u) == 0u) lp += 24u;
            if (N > 0u && lp > max_pad_bytes / sizeof(double) / N) {
                ps = (max_pad_bytes / sizeof(double) / N) & ~(size_t)7u;
                if (ps > 24u) ps -= 24u;
                if (ps >= 256u) {
                    lp = padded_dim(ps, 8u);
                    if ((lp & 63u) == 0u) lp += 24u;
                } else {
                    ps = 0u;
                }
            }
            if (ps >= 256u && lp * N * sizeof(double) <= max_pad_bytes &&
                try_acquire_pad_buf(plan, lp * N * sizeof(double), &pad_ws, &pad_slot) == 0) {
                slab = ps;
                ld_pad = lp;
            }
        } else {
            size_t lp = padded_dim(M, 8u);
            if ((lp & 63u) == 0u) lp += 24u;
            size_t ps = min_sz(slab, N);
            if (lp > 0u && ps > max_pad_bytes / sizeof(double) / lp) {
                ps = (max_pad_bytes / sizeof(double) / lp / 24u) * 24u;
            }
            if (ps >= 24u && lp * ps * sizeof(double) <= max_pad_bytes &&
                try_acquire_pad_buf(plan, lp * ps * sizeof(double), &pad_ws, &pad_slot) == 0) {
                slab = ps;
                ld_pad = lp;
            }
        }
    }
    double *a_ws = a_planes ? (double *)ws : NULL;
    double *b_ws = (double *)ws + a_planes * ap;
    double *diag_ws = is_unit ? NULL : (b_ws + 2u * bp);
    trsm_fused_ctx_t ctx = {
        .M = M, .N = N, .slab = slab, .mc_a = mc_a, .A = A, .lda = lda, .B = B, .ldb = ldb,
        .a_ws = a_ws, .b_ws = b_ws, .diag_ws = diag_ws,
        .b_pad = (double *)pad_ws, .ld_pad = ld_pad,
        .a_half = ap, .b_half = bp, .d_half = dp, .ld_d = ld_d, .left_mode = left_mode
    };
    fp64_spin_bar_init(&ctx.bar, nt);
    ozaki_amx_plan_run(plan, right ? trsm_r_fused_worker : trsm_l_fused_worker, &ctx);
    release_ws_buf(pad_ws, pad_slot);
    if (!pre_ws) release_ws_buf(ws, slot);
    return 0;
}

static int trsm_plan_ex(ozaki_amx_plan_t *plan, int right, trsm_left_mode_t left_mode,
                        size_t M, size_t N, double alpha,
                        const double *A, size_t lda, double *B, size_t ldb) {
    return trsm_plan_ex_ws(plan, right, left_mode, M, N, alpha, A, lda, B, ldb, NULL);
}

typedef struct {
    ozaki_amx_plan_t *plan;
    size_t M, N;
    double alpha;
    const double *A; size_t lda;
    double *B; size_t ldb;
    int right;
    trsm_left_mode_t left_mode;
    void *pre_ws;
    int rc;
} trsm_dual_arg_t;

static void trsm_dual_tramp(void *raw) {
    trsm_dual_arg_t *a = raw;
    a->rc = trsm_plan_ex_ws(a->plan, a->right, a->left_mode,
                            a->M, a->N, a->alpha, a->A, a->lda, a->B, a->ldb, a->pre_ws);
}

static int trsm_dual_ex(ozaki_amx_plan_t *p0, ozaki_amx_plan_t *p1,
                        int right, trsm_left_mode_t left_mode,
                        size_t M, size_t N, double alpha, const double *A, size_t lda,
                        double *B, size_t ldb) {
    if (!M || !N) return 0;
    size_t count = right ? M : N;
    size_t order = right ? N : M;
    if (!A || !B || lda < order || ldb < M) return -1;
    size_t min_count = right ? 96u : 8u;
    double min_flops = right ? 2.0e8 : 1.0e8;
    if (!p0 || !p1 || p0 == p1 || count < min_count ||
        (double)M * (double)order * (double)N < min_flops) {
        return trsm_plan_ex(p0 ? p0 : p1, right, left_mode, M, N, alpha, A, lda, B, ldb);
    }

    size_t gran = right ? 8u : ((N >= 96u) ? 24u : ((N >= 32u) ? 8u : 1u));
    size_t cut = split_by_threads(count, gran, p0, p1);
    size_t m0 = right ? cut : M, n0 = right ? N : cut;
    size_t m1 = right ? (M - cut) : M, n1 = right ? N : (N - cut);
    /* Pre-acquire mandatory workspace on both sockets before dispatching so
     * neither socket's optional L2-alias padding can starve the other. */
    size_t b0 = trsm_fused_ws_bytes(p0, right, left_mode, m0, n0, alpha,
                                    NULL, NULL, NULL, NULL, NULL, NULL, NULL);
    size_t b1 = trsm_fused_ws_bytes(p1, right, left_mode, m1, n1, alpha,
                                    NULL, NULL, NULL, NULL, NULL, NULL, NULL);
    void *ws0 = NULL, *ws1 = NULL;
    int slot0 = -1, slot1 = -1;
    if (b0 && acquire_ws_buf(p0, b0, &ws0, &slot0) != 0) return -1;
    if (b1 && acquire_ws_buf(p1, b1, &ws1, &slot1) != 0) {
        release_ws_buf(ws0, slot0);
        return -1;
    }
    trsm_dual_arg_t a0 = {p0, m0, n0, alpha, A, lda, B, ldb,
                          right, left_mode, ws0, 0};
    trsm_dual_arg_t a1 = {p1, m1, n1, alpha, A, lda,
                          B + (right ? cut : cut * ldb), ldb,
                          right, left_mode, ws1, 0};
    dispatch_dual_pair(trsm_dual_tramp, &a0, &a1);
    release_ws_buf(ws1, slot1);
    release_ws_buf(ws0, slot0);
    return a0.rc ? a0.rc : a1.rc;
}

int ozaki_avx512_dtrsm_left_lower_unit_plan(ozaki_amx_plan_t *plan,
                                            size_t M, size_t N, double alpha,
                                            const double *A, size_t lda, double *B, size_t ldb) {
    return trsm_plan_ex(plan, 0, TRSM_LEFT_LOWER_UNIT, M, N, alpha, A, lda, B, ldb);
}

int ozaki_avx512_dtrsm_left_lower_nonunit_plan(ozaki_amx_plan_t *plan,
                                               size_t M, size_t N, double alpha,
                                               const double *A, size_t lda, double *B, size_t ldb) {
    return trsm_plan_ex(plan, 0, TRSM_LEFT_LOWER_NONUNIT, M, N, alpha, A, lda, B, ldb);
}

int ozaki_avx512_dtrsm_left_upper_nonunit_plan(ozaki_amx_plan_t *plan,
                                               size_t M, size_t N, double alpha,
                                               const double *A, size_t lda, double *B, size_t ldb) {
    return trsm_plan_ex(plan, 0, TRSM_LEFT_UPPER_NONUNIT, M, N, alpha, A, lda, B, ldb);
}

int ozaki_avx512_dtrsm_left_lower_trans_plan(ozaki_amx_plan_t *plan,
                                             size_t M, size_t N, double alpha,
                                             const double *A, size_t lda, double *B, size_t ldb) {
    return trsm_plan_ex(plan, 0, TRSM_LEFT_LOWER_TRANS, M, N, alpha, A, lda, B, ldb);
}

int ozaki_avx512_dtrsm_right_lower_trans_plan(ozaki_amx_plan_t *plan,
                                              size_t M, size_t N, double alpha,
                                              const double *A, size_t lda, double *B, size_t ldb) {
    return trsm_plan_ex(plan, 1, TRSM_LEFT_LOWER_UNIT, M, N, alpha, A, lda, B, ldb);
}

int ozaki_avx512_dtrsm_left_lower_unit_dual(ozaki_amx_plan_t *plan0, ozaki_amx_plan_t *plan1,
                                            size_t M, size_t N, double alpha,
                                            const double *A, size_t lda, double *B, size_t ldb) {
    return trsm_dual_ex(plan0, plan1, 0, TRSM_LEFT_LOWER_UNIT, M, N, alpha, A, lda, B, ldb);
}

int ozaki_avx512_dtrsm_left_lower_nonunit_dual(ozaki_amx_plan_t *plan0, ozaki_amx_plan_t *plan1,
                                               size_t M, size_t N, double alpha,
                                               const double *A, size_t lda, double *B, size_t ldb) {
    return trsm_dual_ex(plan0, plan1, 0, TRSM_LEFT_LOWER_NONUNIT, M, N, alpha, A, lda, B, ldb);
}

int ozaki_avx512_dtrsm_left_upper_nonunit_dual(ozaki_amx_plan_t *plan0, ozaki_amx_plan_t *plan1,
                                               size_t M, size_t N, double alpha,
                                               const double *A, size_t lda, double *B, size_t ldb) {
    return trsm_dual_ex(plan0, plan1, 0, TRSM_LEFT_UPPER_NONUNIT, M, N, alpha, A, lda, B, ldb);
}

int ozaki_avx512_dtrsm_left_lower_trans_dual(ozaki_amx_plan_t *plan0, ozaki_amx_plan_t *plan1,
                                             size_t M, size_t N, double alpha,
                                             const double *A, size_t lda, double *B, size_t ldb) {
    return trsm_dual_ex(plan0, plan1, 0, TRSM_LEFT_LOWER_TRANS, M, N, alpha, A, lda, B, ldb);
}

int ozaki_avx512_dtrsm_right_lower_trans_dual(ozaki_amx_plan_t *plan0, ozaki_amx_plan_t *plan1,
                                              size_t M, size_t N, double alpha,
                                              const double *A, size_t lda, double *B, size_t ldb) {
    return trsm_dual_ex(plan0, plan1, 1, TRSM_LEFT_LOWER_UNIT, M, N, alpha, A, lda, B, ldb);
}
