/* =========================================================================
 * LAPACK Panel Factorization: DLASWP, GETF2 (Parallel Spin-Barrier), POTF2/POTRF
 * ========================================================================= */

typedef struct {
    size_t     N;
    double    *A;
    size_t     lda;
    size_t     k1, k2;
    const int *ipiv;
    int        incx;
} dlaswp_mt_ctx_t;

static inline void dlaswp_pref2(const double *p0, const double *p1, size_t r) {
    __builtin_prefetch(p0 + r, 0, 1);
    __builtin_prefetch(p1 + r, 0, 1);
}

static inline void dlaswp_swap2(double *p0, double *p1, size_t r1, size_t r2) {
    double t0 = p0[r1], t1 = p1[r1];
    p0[r1] = p0[r2]; p1[r1] = p1[r2];
    p0[r2] = t0;     p1[r2] = t1;
}

static void dlaswp_col_chunk(size_t col0, size_t col1, double *A, size_t lda,
                             size_t k1, size_t k2, const int *ipiv, int incx) {
    if (k2 < k1 || col1 <= col0) return;
    ptrdiff_t ix0 = (incx > 0)
        ? (ptrdiff_t)(k1 - 1u)
        : ((ptrdiff_t)(k1 - 1u) + ((ptrdiff_t)k1 - (ptrdiff_t)k2) * (ptrdiff_t)incx);
    size_t c = col0;
    /* 2-col strips avoid 2^17 L1/L2 set-conflict evictions while keeping pointers in registers */
    for (; c + 2u <= col1; c += 2u) {
        double *p0 = A + c * lda;
        double *p1 = p0 + lda;
        ptrdiff_t ix = ix0;
        if (incx > 0) {
            for (size_t i = k1; i <= k2; ++i, ix += incx) {
                if (i + 24u <= k2) {
                    int ipv_ah = ipiv[ix + 24 * incx];
                    if (ipv_ah > 0 && (size_t)ipv_ah != i + 24u) {
                        dlaswp_pref2(p0, p1, (size_t)(ipv_ah - 1));
                    }
                }
                int ipv = ipiv[ix];
                if (ipv > 0 && (size_t)ipv != i) {
                    dlaswp_swap2(p0, p1, i - 1u, (size_t)(ipv - 1));
                }
            }
        } else {
            for (size_t i = k2; ; --i, ix += incx) {
                if (i >= k1 + 24u) {
                    int ipv_ah = ipiv[ix + 24 * incx];
                    if (ipv_ah > 0 && (size_t)ipv_ah != i - 24u) {
                        dlaswp_pref2(p0, p1, (size_t)(ipv_ah - 1));
                    }
                }
                int ipv = ipiv[ix];
                if (ipv > 0 && (size_t)ipv != i) {
                    dlaswp_swap2(p0, p1, i - 1u, (size_t)(ipv - 1));
                }
                if (i == k1) break;
            }
        }
    }
    for (; c < col1; ++c) {
        double *col = A + c * lda;
        ptrdiff_t ix = ix0;
        if (incx > 0) {
            for (size_t i = k1; i <= k2; ++i, ix += incx) {
                int ipv = ipiv[ix];
                if (ipv > 0 && (size_t)ipv != i) {
                    size_t r1 = i - 1u, r2 = (size_t)(ipv - 1);
                    double t = col[r1]; col[r1] = col[r2]; col[r2] = t;
                }
            }
        } else {
            for (size_t i = k2; ; --i, ix += incx) {
                int ipv = ipiv[ix];
                if (ipv > 0 && (size_t)ipv != i) {
                    size_t r1 = i - 1u, r2 = (size_t)(ipv - 1);
                    double t = col[r1]; col[r1] = col[r2]; col[r2] = t;
                }
                if (i == k1) break;
            }
        }
    }
}

static void dlaswp_mt_worker(ozaki_amx_plan_t *plan, int tid, void *raw) {
    dlaswp_mt_ctx_t *ctx = (dlaswp_mt_ctx_t *)raw;
    int nt = plan ? plan_active_nt(plan) : 1;
    int ltid = tid;
    size_t n_strips = (ctx->N + 1u) / 2u;
    size_t c0, c1;
    if (n_strips >= (size_t)nt) {
        size_t s0, s1;
        split_range(n_strips, nt, ltid, &s0, &s1);
        c0 = min_sz(s0 * 2u, ctx->N);
        c1 = min_sz(s1 * 2u, ctx->N);
    } else {
        split_range(ctx->N, nt, ltid, &c0, &c1);
    }
    dlaswp_col_chunk(c0, c1, ctx->A, ctx->lda, ctx->k1, ctx->k2, ctx->ipiv, ctx->incx);
}

int ozaki_avx512_dlaswp_plan(ozaki_amx_plan_t *plan,
                             size_t N,
                             double *A, size_t lda,
                             size_t k1, size_t k2,
                             const int *ipiv, int incx) {
    if (incx == 0 || k1 == 0) return -1;
    if (N == 0 || k2 < k1) return 0;
    if (!A || !ipiv || lda < k2) return -1;

    int nt = plan ? plan_active_nt(plan) : 1;
    dlaswp_mt_ctx_t ctx = {N, A, lda, k1, k2, ipiv, incx};
    if (!plan || nt <= 1 || N * (k2 - k1 + 1u) < 4096u) {
        dlaswp_col_chunk(0, N, A, lda, k1, k2, ipiv, incx);
    } else {
        ozaki_amx_plan_run(plan, dlaswp_mt_worker, &ctx);
    }
    return 0;
}

typedef struct {
    ozaki_amx_plan_t *plan;
    size_t N;
    double *A; size_t lda;
    size_t k1, k2;
    const int *ipiv;
    int incx;
    int rc;
} dlaswp_dual_arg_t;

static void dlaswp_dual_tramp(void *p) {
    dlaswp_dual_arg_t *a = (dlaswp_dual_arg_t *)p;
    a->rc = ozaki_avx512_dlaswp_plan(a->plan, a->N, a->A, a->lda, a->k1, a->k2, a->ipiv, a->incx);
}

int ozaki_avx512_dlaswp_dual(ozaki_amx_plan_t *plan0,
                             ozaki_amx_plan_t *plan1,
                             size_t N,
                             double *A, size_t lda,
                             size_t k1, size_t k2,
                             const int *ipiv, int incx) {
    if (incx == 0 || k1 == 0) return -1;
    if (N == 0 || k2 < k1) return 0;
    if (!A || !ipiv || lda < k2) return -1;
    if (!plan1 || !plan0 || N < 256u || N * (k2 - k1 + 1u) < 8192u) {
        return ozaki_avx512_dlaswp_plan(plan0 ? plan0 : plan1, N, A, lda, k1, k2, ipiv, incx);
    }
    int nt0 = plan_active_nt(plan0), nt1 = plan_active_nt(plan1);
    /* Bias toward plan0 (0.78) to match Socket-0 local DRAM vs remote UPI bandwidth */
    double w0 = 0.78 * (double)nt0, w1 = 0.22 * (double)nt1;
    size_t n0 = aligned_split(N, (size_t)(((double)N * w0) / (w0 + w1)), 8u);

    dlaswp_dual_arg_t a0 = {plan0, n0, A, lda, k1, k2, ipiv, incx, 0};
    dlaswp_dual_arg_t a1 = {plan1, N - n0, A + n0 * lda, lda, k1, k2, ipiv, incx, 0};
    dispatch_dual_pair(dlaswp_dual_tramp, &a0, &a1);
    return (a0.rc != 0) ? a0.rc : a1.rc;
}

/* --- Parallel Panel GETF2 / GETRF (Single Wakeup, Padded P, 1-Barrier/Col) --- */

typedef struct __attribute__((aligned(64))) {
    double max_abs;
    size_t idx;
    double row[32];
} piv_cand_t;

typedef struct {
    size_t           M, N;
    double          *A;
    size_t           lda;
    int             *ipiv;
    int              info;
    int              nt_eff;
    size_t           ldp;
    size_t           jb_cfg;
    double          *P;
    double          *a_ws;
    double          *b_ws;
    piv_cand_t      *cand[2];
    fp64_spin_bar_t  bar;
    _Alignas(64) _Atomic size_t next_j;
    _Alignas(64) double row_j_buf[2][32];
} getf2_mt_ctx_t;

static void idamax_slice(const double *col, size_t r0, size_t r1, piv_cand_t *out) {
    if (r0 >= r1) {
        out->max_abs = -1.0;
        out->idx = r0;
        return;
    }
    double best_v = fabs(col[r0]);
    size_t best_i = r0;
    if (isnan(best_v)) best_v = -1.0;

    __m512d abs_mask = _mm512_castsi512_pd(_mm512_set1_epi64(0x7FFFFFFFFFFFFFFFULL));
    __m512d vmax = _mm512_set1_pd(-1.0);
    size_t i = r0;
    if (r1 - r0 >= 16u) {
        for (; i + 8 <= r1; i += 8) {
            __m512d av = _mm512_and_pd(_mm512_loadu_pd(col + i), abs_mask);
            vmax = _mm512_mask_mov_pd(vmax, _mm512_cmp_pd_mask(av, vmax, _CMP_GT_OQ), av);
        }
        double chunk_max = _mm512_reduce_max_pd(vmax);
        if (chunk_max > best_v || isnan(chunk_max)) {
            for (size_t k = r0; k < i; ++k) {
                double av = fabs(col[k]);
                if (av > best_v) { best_v = av; best_i = k; }
            }
        }
    }
    for (; i < r1; ++i) {
        double av = fabs(col[i]);
        if (av > best_v) { best_v = av; best_i = i; }
    }
    out->max_abs = best_v;
    out->idx = best_i;
}

static int getf2_serial_inplace(size_t M, size_t N, double *A, size_t lda, int *ipiv) {
    size_t mn = min_sz(M, N);
    int info = 0;
    for (size_t j = 0; j < mn; ++j) {
        piv_cand_t pc;
        idamax_slice(A + j * lda, j, M, &pc);
        size_t jp = (pc.max_abs >= 0.0) ? pc.idx : j;
        ipiv[j] = (int)(jp + 1u);
        if (jp != j) {
            for (size_t k = 0; k < N; ++k) {
                double *col = A + k * lda;
                double t = col[j]; col[j] = col[jp]; col[jp] = t;
            }
        }
        double pv = A[j * lda + j];
        if ((pv == 0.0 || !isfinite(pv)) && info == 0) info = (int)(j + 1u);
        if (pv != 0.0 && isfinite(pv)) {
            double *col_j = A + j * lda;
            if (fabs(pv) >= DBL_MIN && fabs(pv) <= 0x1p+1022) {
                double inv_p = 1.0 / pv;
                for (size_t i = j + 1u; i < M; ++i) col_j[i] *= inv_p;
            } else {
                for (size_t i = j + 1u; i < M; ++i) col_j[i] /= pv;
            }
            for (size_t c = j + 1u; c < N; ++c) {
                double *cc = A + c * lda;
                double uc = cc[j];
                for (size_t i = j + 1u; i < M; ++i) cc[i] -= col_j[i] * uc;
            }
        } else {
            double *col_j = A + j * lda;
            for (size_t c = j + 1u; c < N; ++c) {
                double *cc = A + c * lda;
                double uc = cc[j];
                for (size_t i = j + 1u; i < M; ++i) cc[i] -= col_j[i] * uc;
            }
        }
    }
    return info;
}

static inline void ger_update_1col_fused_idamax(size_t row_s, size_t row_e,
                                                const double * restrict col_j,
                                                double * restrict c0, double u0,
                                                double *best_v_out, size_t *best_i_out) {
    double best_v = -1.0;
    size_t best_i = row_s;
    __m512d abs_mask = _mm512_castsi512_pd(_mm512_set1_epi64(0x7FFFFFFFFFFFFFFFULL));
    __m512d vu0 = _mm512_set1_pd(u0);
    __m512d vbest = _mm512_set1_pd(best_v);
    size_t i = row_s;
    for (; i + 8u <= row_e; i += 8u) {
        __m512d lv = _mm512_loadu_pd(col_j + i);
        __m512d nv = _mm512_fnmadd_pd(lv, vu0, _mm512_loadu_pd(c0 + i));
        _mm512_storeu_pd(c0 + i, nv);
        __m512d av = _mm512_and_pd(nv, abs_mask);
        __mmask8 gt = _mm512_cmp_pd_mask(av, vbest, _CMP_GT_OQ);
        if (__builtin_expect(gt != 0, 0)) {
            double tmp8[8] __attribute__((aligned(64)));
            _mm512_store_pd(tmp8, av);
            for (size_t q = 0; q < 8u; ++q) {
                if (tmp8[q] > best_v) {
                    best_v = tmp8[q];
                    best_i = i + q;
                }
            }
            vbest = _mm512_set1_pd(best_v);
        }
    }
    for (; i < row_e; ++i) {
        double v = c0[i] - col_j[i] * u0;
        c0[i] = v;
        double av = fabs(v);
        if (av > best_v) { best_v = av; best_i = i; }
    }
    *best_v_out = best_v;
    *best_i_out = best_i;
}

static void ger_update_cols_range(size_t row_s, size_t row_e,
                                  const double * restrict col_j,
                                  double * const *cols, const double *uvals,
                                  size_t ncols) {
    size_t c = 0;
    for (; c + 8u <= ncols; c += 8u) {
        double *c0 = cols[c + 0u], *c1 = cols[c + 1u], *c2 = cols[c + 2u], *c3 = cols[c + 3u];
        double *c4 = cols[c + 4u], *c5 = cols[c + 5u], *c6 = cols[c + 6u], *c7 = cols[c + 7u];
        __m512d u0 = _mm512_set1_pd(uvals[c + 0u]), u1 = _mm512_set1_pd(uvals[c + 1u]);
        __m512d u2 = _mm512_set1_pd(uvals[c + 2u]), u3 = _mm512_set1_pd(uvals[c + 3u]);
        __m512d u4 = _mm512_set1_pd(uvals[c + 4u]), u5 = _mm512_set1_pd(uvals[c + 5u]);
        __m512d u6 = _mm512_set1_pd(uvals[c + 6u]), u7 = _mm512_set1_pd(uvals[c + 7u]);
        size_t i = row_s;
        for (; i + 8u <= row_e; i += 8u) {
            __m512d lv = _mm512_loadu_pd(col_j + i);
            _mm512_storeu_pd(c0 + i, _mm512_fnmadd_pd(lv, u0, _mm512_loadu_pd(c0 + i)));
            _mm512_storeu_pd(c1 + i, _mm512_fnmadd_pd(lv, u1, _mm512_loadu_pd(c1 + i)));
            _mm512_storeu_pd(c2 + i, _mm512_fnmadd_pd(lv, u2, _mm512_loadu_pd(c2 + i)));
            _mm512_storeu_pd(c3 + i, _mm512_fnmadd_pd(lv, u3, _mm512_loadu_pd(c3 + i)));
            _mm512_storeu_pd(c4 + i, _mm512_fnmadd_pd(lv, u4, _mm512_loadu_pd(c4 + i)));
            _mm512_storeu_pd(c5 + i, _mm512_fnmadd_pd(lv, u5, _mm512_loadu_pd(c5 + i)));
            _mm512_storeu_pd(c6 + i, _mm512_fnmadd_pd(lv, u6, _mm512_loadu_pd(c6 + i)));
            _mm512_storeu_pd(c7 + i, _mm512_fnmadd_pd(lv, u7, _mm512_loadu_pd(c7 + i)));
        }
        for (; i < row_e; ++i) {
            double l = col_j[i];
            c0[i] -= l * uvals[c + 0u]; c1[i] -= l * uvals[c + 1u];
            c2[i] -= l * uvals[c + 2u]; c3[i] -= l * uvals[c + 3u];
            c4[i] -= l * uvals[c + 4u]; c5[i] -= l * uvals[c + 5u];
            c6[i] -= l * uvals[c + 6u]; c7[i] -= l * uvals[c + 7u];
        }
    }
    for (; c + 4u <= ncols; c += 4u) {
        double *c0 = cols[c + 0u], *c1 = cols[c + 1u], *c2 = cols[c + 2u], *c3 = cols[c + 3u];
        __m512d u0 = _mm512_set1_pd(uvals[c + 0u]), u1 = _mm512_set1_pd(uvals[c + 1u]);
        __m512d u2 = _mm512_set1_pd(uvals[c + 2u]), u3 = _mm512_set1_pd(uvals[c + 3u]);
        size_t i = row_s;
        for (; i + 8u <= row_e; i += 8u) {
            __m512d lv = _mm512_loadu_pd(col_j + i);
            _mm512_storeu_pd(c0 + i, _mm512_fnmadd_pd(lv, u0, _mm512_loadu_pd(c0 + i)));
            _mm512_storeu_pd(c1 + i, _mm512_fnmadd_pd(lv, u1, _mm512_loadu_pd(c1 + i)));
            _mm512_storeu_pd(c2 + i, _mm512_fnmadd_pd(lv, u2, _mm512_loadu_pd(c2 + i)));
            _mm512_storeu_pd(c3 + i, _mm512_fnmadd_pd(lv, u3, _mm512_loadu_pd(c3 + i)));
        }
        for (; i < row_e; ++i) {
            double l = col_j[i];
            c0[i] -= l * uvals[c + 0u]; c1[i] -= l * uvals[c + 1u];
            c2[i] -= l * uvals[c + 2u]; c3[i] -= l * uvals[c + 3u];
        }
    }
    for (; c < ncols; ++c) {
        double *cc = cols[c];
        __m512d uc = _mm512_set1_pd(uvals[c]);
        size_t i = row_s;
        for (; i + 8u <= row_e; i += 8u) {
            _mm512_storeu_pd(cc + i, _mm512_fnmadd_pd(_mm512_loadu_pd(col_j + i), uc, _mm512_loadu_pd(cc + i)));
        }
        for (; i < row_e; ++i) cc[i] -= col_j[i] * uvals[c];
    }
}

static void getf2_mt_worker(ozaki_amx_plan_t *plan, int tid, void *raw) {
    (void)plan;
    getf2_mt_ctx_t *ctx = (getf2_mt_ctx_t *)raw;
    int nt = ctx->nt_eff;
    int ltid = tid;
    uint64_t sense = 0;

    const size_t M = ctx->M, N = ctx->N, lda = ctx->lda, ldp = ctx->ldp;
    double *A = ctx->A;
    double *P = ctx->P;
    int *ipiv = ctx->ipiv;
    const size_t mn = min_sz(M, N);
    const size_t JB = ctx->jb_cfg;
    double tmp_tile[8 * 24] __attribute__((aligned(64)));
    double tmp_bp[32 * 24] __attribute__((aligned(64)));

    /* Copy A(M x N) -> padded L1/L2-conflict-free P(ldp x N) once in parallel */
    {
        size_t c0, c1;
        split_range(N, nt, ltid, &c0, &c1);
        for (size_t c = c0; c < c1; ++c) {
            memcpy(P + c * ldp, A + c * lda, M * sizeof(double));
        }
        fp64_spin_bar_wait(&ctx->bar, &sense);
    }

    for (size_t j0 = 0; j0 < mn; j0 += JB) {
        size_t jb = min_sz(JB, mn - j0);

        /* Initial idamax + row snapshot into cand[0][ltid] and row_j_buf[0] */
        {
            size_t r0, r1;
            split_range(M - j0, nt, ltid, &r0, &r1);
            size_t rs = j0 + r0, re = j0 + r1;
            idamax_slice(P + j0 * ldp, rs, re, &ctx->cand[0][ltid]);
            if (rs < re) {
                size_t pi = ctx->cand[0][ltid].idx;
                for (size_t k = 0; k < jb; ++k) ctx->cand[0][ltid].row[k] = P[(j0 + k) * ldp + pi];
            }
            if (rs <= j0 && j0 < re) {
                for (size_t k = 0; k < jb; ++k) ctx->row_j_buf[0][k] = P[(j0 + k) * ldp + j0];
            }
            fp64_spin_bar_wait(&ctx->bar, &sense);
        }

        for (size_t jj = 0; jj < jb; ++jj) {
            size_t j = j0 + jj;
            int cur = (int)(jj & 1u);
            int nxt = cur ^ 1;

            double best_v = -1.0;
            size_t jp = j;
            int best_t = 0;
            for (int t = 0; t < nt; ++t) {
                double cv = ctx->cand[cur][t].max_abs;
                size_t ci = ctx->cand[cur][t].idx;
                if (cv >= 0.0 && (cv > best_v || (cv == best_v && ci < jp))) {
                    best_v = cv;
                    jp = ci;
                    best_t = t;
                }
            }

            double u_piv[32];
            for (size_t k = 0; k < jb; ++k) u_piv[k] = ctx->cand[cur][best_t].row[k];

            double pv = u_piv[jj];
            if (ltid == 0) {
                ipiv[j] = (int)(jp + 1u);
                if ((pv == 0.0 || !isfinite(pv)) && ctx->info == 0) {
                    ctx->info = (int)(j + 1u);
                }
                if (jp != j) {
                    for (size_t k = 0; k < jb; ++k) P[(j0 + k) * ldp + j] = u_piv[k];
                }
            }

            int do_scale = (pv != 0.0 && isfinite(pv));
            int use_inv = do_scale && (fabs(pv) >= DBL_MIN && fabs(pv) <= 0x1p+1022);
            double inv_piv = guarded_recip_f64(pv, use_inv);

            size_t rows_rem = M - (j + 1u);
            size_t r0, r1;
            split_range(rows_rem, nt, ltid, &r0, &r1);
            size_t row_s = j + 1u + r0;
            size_t row_e = j + 1u + r1;

            if (row_s < row_e) {
                if (jp != j && row_s <= jp && jp < row_e) {
                    for (size_t k = 0; k < jb; ++k) {
                        P[(j0 + k) * ldp + jp] = ctx->row_j_buf[cur][k];
                    }
                }

                double *col_j = P + j * ldp;
                if (do_scale) {
                    size_t i = row_s;
                    if (use_inv) {
                        __m512d vinv = _mm512_set1_pd(inv_piv);
                        for (; i + 8u <= row_e; i += 8u) {
                            _mm512_storeu_pd(col_j + i, _mm512_mul_pd(_mm512_loadu_pd(col_j + i), vinv));
                        }
                        for (; i < row_e; ++i) col_j[i] *= inv_piv;
                    } else {
                        __m512d vpv = _mm512_set1_pd(pv);
                        for (; i + 8u <= row_e; i += 8u) {
                            _mm512_storeu_pd(col_j + i, _mm512_div_pd(_mm512_loadu_pd(col_j + i), vpv));
                        }
                        for (; i < row_e; ++i) col_j[i] /= pv;
                    }
                }

                size_t rem_c = jb - (jj + 1u);
                if (rem_c > 0u) {
                    double *cols[32];
                    for (size_t q = 0; q < rem_c; ++q) cols[q] = P + (j + 1u + q) * ldp;

                    double nxt_best_v = -1.0;
                    size_t nxt_best_i = row_s;
                    ger_update_1col_fused_idamax(row_s, row_e, col_j,
                                                 cols[0], u_piv[jj + 1u],
                                                 &nxt_best_v, &nxt_best_i);
                    if (rem_c > 1u) {
                        ger_update_cols_range(row_s, row_e, col_j,
                                              cols + 1, &u_piv[jj + 2u], rem_c - 1u);
                    }

                    ctx->cand[nxt][ltid].max_abs = nxt_best_v;
                    ctx->cand[nxt][ltid].idx = nxt_best_i;
                    for (size_t k = 0; k < jb; ++k) {
                        ctx->cand[nxt][ltid].row[k] = P[(j0 + k) * ldp + nxt_best_i];
                    }
                    if (row_s <= j + 1u && j + 1u < row_e) {
                        for (size_t k = 0; k < jb; ++k) {
                            ctx->row_j_buf[nxt][k] = P[(j0 + k) * ldp + (j + 1u)];
                        }
                    }
                }
            } else if (jj + 1u < jb) {
                ctx->cand[nxt][ltid].max_abs = -1.0;
                ctx->cand[nxt][ltid].idx = row_s;
            }

            /* 1 barrier per column (or end-of-block sync before dlaswp/trsm) */
            fp64_spin_bar_wait(&ctx->bar, &sense);
        }

        /* Apply panel swaps [j0+1..j0+jb] to left [0..j0) and right [j0+jb..N) in parallel */
        if (j0 > 0u) {
            size_t c0, c1;
            split_range(j0, nt, ltid, &c0, &c1);
            dlaswp_col_chunk(c0, c1, P, ldp, j0 + 1u, j0 + jb, ipiv, 1);
        }
        if (j0 + jb < N) {
            size_t rn = N - (j0 + jb);
            size_t n_panels = (rn + 23u) / 24u;
            int need_gemm = (j0 + jb < M);

            size_t jp0, jp1;
            split_range(n_panels, nt, ltid, &jp0, &jp1);
            for (size_t jp = jp0; jp < jp1; ++jp) {
                size_t c_s = j0 + jb + jp * 24u;
                size_t nr = min_sz(24u, N - c_s);
                dlaswp_col_chunk(c_s, c_s + nr, P, ldp, j0 + 1u, j0 + jb, ipiv, 1);
                double *bp = need_gemm ? (ctx->b_ws + jp * jb * 24u) : tmp_bp;
                trsm_l_packed_b_8blocked(jb, nr,
                                         P + j0 * ldp + j0, ldp,
                                         P + c_s * ldp + j0, ldp,
                                         bp);
            }

            if (need_gemm) {
                size_t rm = M - (j0 + jb);
                size_t m_panels = (rm + 7u) / 8u;
                size_t ip0, ip1;
                split_range(m_panels, nt, ltid, &ip0, &ip1);
                for (size_t ip = ip0; ip < ip1; ++ip) {
                    size_t i = j0 + jb + ip * 8u;
                    size_t mr = min_sz(8u, M - i);
                    pack_strip_m8(mr, jb, P + j0 * ldp + i, ldp, 0,
                                  ctx->a_ws + ip * jb * 8u);
                }

                size_t trailing = j0 + jb;
                packed_f64_region_t region = {
                    ctx->a_ws, ctx->b_ws, P + trailing * ldp + trailing,
                    rm, N - trailing, jb, ldp, 1, -1.0, 1.0
                };
                update_trailing_matrix(&region, GRID_LU, nt, ltid, &ctx->next_j,
                                       &ctx->bar, &sense, tmp_tile);
            }
        }
    }

    /* Final sync (protects left dlaswp / terminal TRSM) before copying P -> A */
    fp64_spin_bar_wait(&ctx->bar, &sense);
    {
        size_t c0, c1;
        split_range(N, nt, ltid, &c0, &c1);
        for (size_t c = c0; c < c1; ++c) {
            memcpy(A + c * lda, P + c * ldp, M * sizeof(double));
        }
    }
}

int ozaki_avx512_panel_getf2_plan(ozaki_amx_plan_t *plan,
                                  size_t M, size_t N,
                                  double *A, size_t lda,
                                  int *ipiv) {
    if (M == 0 || N == 0) return 0;
    if (!A || !ipiv || lda < M || M > INT32_MAX || N > INT32_MAX ||
        lda > PTRDIFF_MAX / sizeof(double) / N) return -1;

    int plan_nt = plan ? plan_active_nt(plan) : 1;
    if (!plan || plan_nt <= 1 || (M * N) < 4096u) {
        return getf2_serial_inplace(M, N, A, lda, ipiv);
    }

    int nt_eff = plan_nt;
    if (M <= 2048u && nt_eff > 8) nt_eff = 8;
    else if (M <= 8192u && nt_eff > 16) nt_eff = 16;
    if (nt_eff > 256) nt_eff = 256;

    size_t jb_cfg = 24u;
    size_t ldp = (M + 7u) & ~(size_t)7u;
    if ((ldp & 63u) == 0u) ldp += 24u;
    size_t m_pad8 = ((M + 7u) / 8u) * 8u;
    size_t n_pad24 = ((N + 23u) / 24u) * 24u;
    if (((__uint128_t)ldp * N + (__uint128_t)jb_cfg * (m_pad8 + n_pad24)) *
        sizeof(double) + 2u * nt_eff * sizeof(piv_cand_t) + 256u > PTRDIFF_MAX) return -1;
    size_t p_bytes = ((ldp * N * sizeof(double)) + 63u) & ~(size_t)63u;
    size_t a_bytes = ((m_pad8 * jb_cfg * sizeof(double)) + 63u) & ~(size_t)63u;
    size_t b_bytes = ((jb_cfg * n_pad24 * sizeof(double)) + 63u) & ~(size_t)63u;
    size_t c_bytes = ((2u * (size_t)nt_eff * sizeof(piv_cand_t)) + 63u) & ~(size_t)63u;

    void *ws = NULL;
    int ws_slot = -1;
    if (acquire_ws_buf(plan, p_bytes + a_bytes + b_bytes + c_bytes, &ws, &ws_slot) != 0) {
        return -1;
    }

    int st = ozaki_amx_plan_active_start_tid(plan);
    getf2_mt_ctx_t ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.M = M; ctx.N = N; ctx.A = A; ctx.lda = lda; ctx.ipiv = ipiv;
    ctx.info = 0; ctx.nt_eff = nt_eff;
    ctx.ldp = ldp; ctx.jb_cfg = jb_cfg;
    ctx.P = (double *)ws;
    ctx.a_ws = (double *)((uint8_t *)ws + p_bytes);
    ctx.b_ws = (double *)((uint8_t *)ws + p_bytes + a_bytes);
    uint8_t *cp = (uint8_t *)ws + p_bytes + a_bytes + b_bytes;
    ctx.cand[0] = (piv_cand_t *)cp;
    ctx.cand[1] = (piv_cand_t *)cp + (size_t)nt_eff;
    fp64_spin_bar_init(&ctx.bar, nt_eff);

    if (nt_eff == plan_nt) ozaki_amx_plan_run(plan, getf2_mt_worker, &ctx);
    else ozaki_amx_plan_run_subset(plan, st, nt_eff, getf2_mt_worker, &ctx);

    release_ws_buf(ws, ws_slot);
    return ctx.info;
}

/* --- Single-Thread & Multi-Thread Cholesky (Strictly Lower Triangle Only) --- */

static int potf2_unblocked_lower(size_t N, double *A, size_t lda) {
    for (size_t k = 0; k < N; ++k) {
        double d = A[k * lda + k];
        if (!(d > 0.0) || !isfinite(d)) return (int)(k + 1u);
        double r = sqrt(d);
        A[k * lda + k] = r;
        double inv = 1.0 / r;
        double *col_k = A + k * lda;
        __m512d vinv = _mm512_set1_pd(inv);
        size_t i = k + 1u;
        if (r >= 1.0) {
            for (; i + 8 <= N; i += 8) {
                _mm512_storeu_pd(col_k + i, _mm512_mul_pd(_mm512_loadu_pd(col_k + i), vinv));
            }
            for (; i < N; ++i) col_k[i] *= inv;
        } else {
            double max_num = r * 0x1p+1023;
            __m512d vlim = _mm512_set1_pd(max_num);
            __m512d vr_d = _mm512_set1_pd(r);
            for (; i + 8 <= N; i += 8) {
                __m512d vx = _mm512_loadu_pd(col_k + i);
                _mm512_storeu_pd(col_k + i, trsm_recip_or_div_pd(vx, vinv, vr_d, vlim));
            }
            for (; i < N; ++i) {
                col_k[i] = trsm_recip_or_div_sd(col_k[i], inv, r, max_num);
            }
        }

        for (size_t j = k + 1u; j < N; ++j) {
            /* Strictly update i >= j */
            double *col_j = A + j * lda;
            double ljk = col_k[j];
            __m512d vljk = _mm512_set1_pd(ljk);
            size_t ii = j;
            for (; ii + 8 <= N; ii += 8) {
                _mm512_storeu_pd(col_j + ii,
                    _mm512_fnmadd_pd(_mm512_loadu_pd(col_k + ii), vljk, _mm512_loadu_pd(col_j + ii)));
            }
            for (; ii < N; ++ii) col_j[ii] -= col_k[ii] * ljk;
        }
    }
    return 0;
}

int ozaki_avx512_panel_potf2(size_t N, double *A, size_t lda) {
    if (N == 0) return 0;
    if (!A || lda < N) return -1;

    const size_t JB = 48u;
    for (size_t j0 = 0; j0 < N; j0 += JB) {
        size_t jb = min_sz(JB, N - j0);
        int rc = potf2_unblocked_lower(jb, A + j0 * lda + j0, lda);
        if (rc != 0) return (int)(j0 + (size_t)rc);

        if (j0 + jb < N) {
            size_t rem = N - (j0 + jb);
            trsm_right_lower_trans_rowstrip(rem, jb, 1.0,
                                            A + j0 * lda + j0, lda,
                                            A + j0 * lda + (j0 + jb), lda);
            ozaki_avx512_dsyrk_lower_plan(NULL, 0, rem, jb, -1.0,
                                           A + j0 * lda + (j0 + jb), lda,
                                           1.0, A + (j0 + jb) * lda + (j0 + jb), lda);
        }
    }
    return 0;
}

typedef struct {
    size_t          N;
    double         *A;
    size_t          lda;
    int             info;
    int             nt_eff;
    double         *a_ws;
    double         *b_ws;
    double         *diag_ws;
    double          inv_diag[72];
    fp64_spin_bar_t bar;
    _Alignas(64) _Atomic size_t next_blk;
} potrf_mt_ctx_t;

static int potf2_l1_to_ws(size_t n, double *A, size_t lda, double *loc, size_t ld,
                          double * restrict inv_diag) {
    if (n == 0) return 0;
    double tmp_ap[16 * 8] __attribute__((aligned(64)));
    for (size_t j = 0; j < n; ++j) {
        memcpy(loc + j * ld + j, A + j * lda + j, (n - j) * sizeof(double));
    }

    const size_t KB = 16u;
    for (size_t j0 = 0; j0 < n; j0 += KB) {
        size_t kb = min_sz(KB, n - j0);
        int rc = potf2_unblocked_lower(kb, loc + j0 * ld + j0, ld);
        if (rc != 0) return (int)(j0 + (size_t)rc);

        if (j0 + kb < n) {
            size_t base = j0 + kb;
            size_t rem = n - base;
            for (size_t r = 0; r < rem; r += 8u) {
                size_t mr = min_sz(8u, rem - r);
                trsm_r_packed_a_8blocked(mr, kb, loc + j0 * ld + j0, ld, NULL,
                                         loc + j0 * ld + base + r, ld, tmp_ap);
            }
            for (size_t j = 0; j < rem; ++j) {
                double *col_dst = loc + (base + j) * ld + base;
                size_t i = j;
                for (; i + 8u <= rem; i += 8u) {
                    __m512d v = _mm512_loadu_pd(col_dst + i);
                    for (size_t k = 0; k < kb; ++k) {
                        const double *lk = loc + (j0 + k) * ld + base;
                        v = _mm512_fnmadd_pd(_mm512_loadu_pd(lk + i), _mm512_set1_pd(lk[j]), v);
                    }
                    _mm512_storeu_pd(col_dst + i, v);
                }
                for (; i < rem; ++i) {
                    double acc = col_dst[i];
                    for (size_t k = 0; k < kb; ++k) {
                        const double *lk = loc + (j0 + k) * ld + base;
                        acc -= lk[i] * lk[j];
                    }
                    col_dst[i] = acc;
                }
            }
        }
    }

    for (size_t j = 0; j < n; ++j) {
        if (inv_diag) inv_diag[j] = 1.0 / loc[j * ld + j];
        memcpy(A + j * lda + j, loc + j * ld + j, (n - j) * sizeof(double));
    }
    return 0;
}

static void potrf_mt_worker(ozaki_amx_plan_t *plan, int tid, void *raw) {
    (void)plan;
    potrf_mt_ctx_t *ctx = (potrf_mt_ctx_t *)raw;
    int nt = ctx->nt_eff;
    int ltid = tid;
    uint64_t sense = 0;

    const size_t N = ctx->N, lda = ctx->lda;
    double *A = ctx->A;
    const size_t JB = 72u; /* 3 * 24: exact superblock lookahead alignment */
    const size_t jb24 = 3u;
    const size_t ld_d = 80u;
    double tmp_tile[8 * 24] __attribute__((aligned(64)));

    size_t jb0 = min_sz(JB, N);
    if (ltid == 0) {
        ctx->info = potf2_l1_to_ws(jb0, A, lda, ctx->diag_ws, ld_d, ctx->inv_diag);
    }
    fp64_spin_bar_wait(&ctx->bar, &sense);
    if (ctx->info != 0) return;

    for (size_t j0 = 0; j0 + JB < N; j0 += JB) {
        size_t jb = JB;
        size_t base = j0 + jb;
        size_t rem = N - base;
        size_t next_jb = min_sz(JB, rem);
        size_t n_panels = (rem + 23u) / 24u;
        size_t m_panels = (rem + 7u) / 8u;

        /* Fine-grained 8-row TRSM reading L1/L2-clean diag_ws + precomputed inv_diag */
        size_t ip0, ip1;
        split_range(m_panels, nt, ltid, &ip0, &ip1);
        for (size_t ip = ip0; ip < ip1; ++ip) {
            size_t r_off = ip * 8u;
            size_t mr = min_sz(8u, rem - r_off);
            double *ap = ctx->a_ws + ip * jb * 8u;
            trsm_r_packed_a_8blocked(mr, jb,
                                     ctx->diag_ws, ld_d, ctx->inv_diag,
                                     A + j0 * lda + base + r_off, lda,
                                     ap);
            size_t bj = ip / 3u;
            size_t sub = ip % 3u;
            double *bp_blk = ctx->b_ws + bj * jb * 24u;
            double *bp_col = bp_blk + sub * 8u;
            for (size_t k = 0; k < jb; ++k) {
                _mm512_store_pd(bp_col + k * 24u, _mm512_load_pd(ap + k * 8u));
            }
            if (ip + 1u == m_panels && sub < 2u) {
                __m512d vz = _mm512_setzero_pd();
                for (size_t s_pad = sub + 1u; s_pad < 3u; ++s_pad) {
                    double *pad_col = bp_blk + s_pad * 8u;
                    for (size_t k = 0; k < jb; ++k) {
                        _mm512_store_pd(pad_col + k * 24u, vz);
                    }
                }
            }
        }
        if (ltid == 0) {
            atomic_store_explicit(&ctx->next_blk, 0u, memory_order_relaxed);
        }
        fp64_spin_bar_wait(&ctx->bar, &sense);

        packed_f64_region_t region = {
            ctx->a_ws, ctx->b_ws, A + base * lda + base, rem, rem, jb, lda, 1, -1.0, 1.0
        };
        /* Lookahead: thread 0 updates and factors the next diagonal block. */
        if (ltid == 0) {
            size_t la_bn = (next_jb + 23u) / 24u;
            size_t ip_end = (next_jb + 7u) / 8u;
            for (size_t bj = 0; bj < la_bn; ++bj) {
                panel_range_t p = {bj * 3u, ip_end, bj, bj + 1u};
                update_lower_region(&region, p, 0, 0, tmp_tile);
            }
            int rc = potf2_l1_to_ws(next_jb, A + base * lda + base, lda, ctx->diag_ws, ld_d, ctx->inv_diag);
            if (rc != 0) ctx->info = (int)(base + (size_t)rc);
        }

        if (rem > JB) {
            /* Folded-triangle work stealing: 0 wasted upper-triangle blocks, 4 blocks per steal */
            size_t b_n = n_panels;
            size_t n_tri = (b_n * (b_n + 1u)) / 2u;
            size_t W = (b_n & 1u) ? b_n : (b_n + 1u);
            for (;;) {
                size_t base_idx = atomic_fetch_add_explicit(&ctx->next_blk, 4u, memory_order_relaxed);
                if (base_idx >= n_tri) break;
                size_t end_idx = min_sz(base_idx + 4u, n_tri);
                for (size_t idx = base_idx; idx < end_idx; ++idx) {
                    size_t r = idx / W;
                    size_t c = idx % W;
                    size_t bi, bj;
                    if (b_n & 1u) {
                        if (r == 0u) {
                            bi = b_n - 1u;
                            bj = c;
                        } else if (c < r) {
                            bi = r - 1u;
                            bj = c;
                        } else {
                            bi = (b_n - 1u) - r;
                            bj = c - r;
                        }
                    } else {
                        if (c <= r) {
                            bi = r;
                            bj = c;
                        } else {
                            bi = (b_n - 1u) - r;
                            bj = c - r - 1u;
                        }
                    }
                    if (bi < jb24) continue;

                    size_t ip = bi * 3u;
                    panel_range_t p = {ip, min_sz(ip + 3u, m_panels), bj, bj + 1u};
                    update_lower_region(&region, p, 0, 0, tmp_tile);
                }
            }
        }
        fp64_spin_bar_wait(&ctx->bar, &sense);
        if (ctx->info != 0) return;
    }
}

int ozaki_avx512_panel_potrf_plan(ozaki_amx_plan_t *plan,
                                  size_t N, double *A, size_t lda) {
    if (N == 0) return 0;
    if (!A || lda < N || N > INT32_MAX || lda > PTRDIFF_MAX / sizeof(double) / N)
        return -1;

    int nt = plan ? plan_active_nt(plan) : 1;
    if (!plan || nt <= 1 || N <= 96u) {
        return ozaki_avx512_panel_potf2(N, A, lda);
    }

    int nt_eff = nt;
    if (N <= 256u && nt_eff > 4) nt_eff = 4;
    else if (N <= 1280u && nt_eff > 16) nt_eff = 16;

    size_t n_pad8 = ((N + 7u) / 8u) * 8u;
    size_t n_pad24 = ((N + 23u) / 24u) * 24u;
    size_t a_bytes = ((n_pad8 * 72u * sizeof(double)) + 63u) & ~(size_t)63u;
    size_t b_bytes = ((n_pad24 * 72u * sizeof(double)) + 63u) & ~(size_t)63u;
    size_t d_bytes = ((72u * 80u * sizeof(double)) + 63u) & ~(size_t)63u;

    void *ws = NULL;
    int ws_slot = -1;
    if (acquire_ws_buf(plan, a_bytes + b_bytes + d_bytes, &ws, &ws_slot) != 0) {
        return -1;
    }

    int st = ozaki_amx_plan_active_start_tid(plan);
    potrf_mt_ctx_t ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.N = N; ctx.A = A; ctx.lda = lda; ctx.info = 0;
    ctx.nt_eff = nt_eff;
    ctx.a_ws = (double *)ws;
    ctx.b_ws = (double *)((uint8_t *)ws + a_bytes);
    ctx.diag_ws = (double *)((uint8_t *)ws + a_bytes + b_bytes);
    fp64_spin_bar_init(&ctx.bar, nt_eff);

    if (nt_eff == nt) ozaki_amx_plan_run(plan, potrf_mt_worker, &ctx);
    else ozaki_amx_plan_run_subset(plan, st, nt_eff, potrf_mt_worker, &ctx);

    release_ws_buf(ws, ws_slot);
    return ctx.info;
}
