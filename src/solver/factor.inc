/* ============================================================================
 * 7. Stage 2 & Stage 3: Ozaki-II FP64 Blocked Factorization (LU & Cholesky)
 *    with 2-Level Recursive Ozaki-AMX DTRSM
 * ============================================================================ */

static int ozaki_stage_select_nb(int is_sym_lower, int N, int nthreads, int s,
                                 int user_nb, const char *env_name) {
    if (user_nb > 0) return (user_nb < N) ? user_nb : N;
    if (env_name) {
        int env_nb = mxp_env_pos_int(env_name);
        if (env_nb > 0) return (env_nb < N) ? env_nb : N;
    }
    if (is_sym_lower) {
        if (N >= 49152 && nthreads > 32) return 4096;
        if (N >= 16384) return (nthreads > 32) ? 2048 : 1536;
        if (N >= 4096)  return 1024;
        if (N >= 3072)  return 512;
        return 256;
    }
    /* LU Stage 2 & Stage 3 */
    if (N >= 49152 && nthreads > 32 && s >= 14) return 4096;
    if (N >= 20480) return 2048;
    if (N >= 16384) return (s >= 14) ? 1024 : 1536;
    if (N >= 8192)  return 1024;
    if (N >= 3072)  return 512;
    return 256;
}

static int mxp_dlaswp_cols(ozaki_blas_ctx_t *ctx,
                            ozaki_amx_plan_t *panel_plan,
                            int use_native, int allow_dual,
                            int ncols, double *A, int lda,
                            int k1, int k2, const int *ipiv) {
    if (ncols <= 0 || k2 < k1) return 0;
    if (use_native) {
        ozaki_amx_plan_t *p0 = panel_plan, *p1 = NULL;
        if (!p0 && ctx) {
            int grc = ozaki_numa_get_plans_internal(ctx, allow_dual, &p0, &p1);
            if (grc != 0) return grc;
        }
        if (!p0) return -1;
        if (allow_dual && p1) {
            return ozaki_avx512_dlaswp_dual(p0, p1, (size_t)ncols, A, (size_t)lda,
                                           (size_t)k1, (size_t)k2, ipiv, 1);
        }
        return ozaki_avx512_dlaswp_plan(p0, (size_t)ncols, A, (size_t)lda,
                                       (size_t)k1, (size_t)k2, ipiv, 1);
    }
#if OZAKI_MXP_ENABLE_MKL
    mxp_record_tier3_mkl();
    const int inc = 1;
    dlaswp_(&ncols, A, &lda, &k1, &k2, (int *)ipiv, &inc);
    return 0;
#else
    return -1;
#endif
}

static int mxp_update_f64(ozaki_amx_plan_t *plan0, ozaki_amx_plan_t *plan1,
                          int use_native, int trans_b,
                          size_t M, size_t N, size_t K, const double *A, size_t lda,
                          const double *B, size_t ldb, double *C, size_t ldc) {
    if (use_native) {
        if (!plan0) return -1;
        return ozaki_avx512_dgemm_dual(plan0, plan1, OZAKI_COL_MAJOR, OZAKI_NO_TRANS, trans_b,
                                      M, N, K, -1.0, A, lda, B, ldb, 1.0, C, ldc);
    }
#if OZAKI_MXP_ENABLE_MKL
    mxp_record_tier3_mkl();
    cblas_dgemm(CblasColMajor, CblasNoTrans, trans_b == OZAKI_TRANS ? CblasTrans : CblasNoTrans,
                (int)M, (int)N, (int)K, -1.0, A, (int)lda, B, (int)ldb, 1.0, C, (int)ldc);
    return 0;
#else
    return -1;
#endif
}

static int ozaki_native_panel_dgetrf_core(ozaki_blas_ctx_t *ctx,
                                              ozaki_amx_plan_t *panel_plan,
                                              ozaki_amx_plan_t *plan1,
                                              int m_panel, int jb,
                                              double *Ap, int lda,
                                              int *ipiv_panel,
                                              int pnt, int sub_nb,
                                              int s, int allow_mid_amx) {
    if (jb <= 0 || m_panel <= 0) return 0;
    if (!panel_plan) {
        return ozaki_avx512_panel_getf2_plan(NULL, (size_t)m_panel, (size_t)jb, Ap, (size_t)lda, ipiv_panel);
    }

    if (allow_mid_amx && ctx != NULL && plan1 != NULL &&
        jb >= 1536 && m_panel >= 4096 && s >= 14) {
        int j1 = ((jb / 2) + 31) & ~63;
        if (j1 >= 512 && j1 <= jb - 512) {
            int j2 = jb - j1;
            int info1 = ozaki_native_panel_dgetrf_core(
                NULL, panel_plan, plan1, m_panel, j1, Ap, lda, ipiv_panel, pnt, sub_nb, s, 0);
            if (info1 != 0) return info1;

            if (ozaki_avx512_dlaswp_plan(panel_plan, (size_t)j2, Ap + (size_t)j1 * (size_t)lda,
                                       (size_t)lda, 1, (size_t)j1, ipiv_panel, 1) != 0 ||
                ozaki_avx512_dtrsm_left_lower_unit_dual(
                    panel_plan, plan1, (size_t)j1, (size_t)j2, 1.0,
                    Ap, (size_t)lda, Ap + (size_t)j1 * (size_t)lda, (size_t)lda) != 0) return -1;

            int m_tail = m_panel - j1;
            if (m_tail > 0) {
                /* ColMajor A22(m_tail x j2) -= L21(m_tail x j1) * U12(j1 x j2) */
                int orc = ozaki_numa_dgemm_ex(
                    ctx, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
                    j2, m_tail, j1, -1.0,
                    Ap + (size_t)j1 * (size_t)lda, lda,
                    Ap + (size_t)j1, lda,
                    1.0, Ap + (size_t)j1 * (size_t)lda + (size_t)j1, lda, s, NULL, NULL);
                if (orc == OZAKI_ERR_WORKSPACE) return OZAKI_ERR_WORKSPACE;
                int grc = ozaki_numa_get_plans_internal(ctx, 1, &panel_plan, &plan1);
                if (grc != 0 || !panel_plan) return (grc == OZAKI_ERR_WORKSPACE) ? OZAKI_ERR_WORKSPACE : -1;
                if (orc != 0 && mxp_update_f64(
                        panel_plan, plan1, 1, OZAKI_NO_TRANS, (size_t)m_tail, (size_t)j2, (size_t)j1,
                        Ap + (size_t)j1, (size_t)lda, Ap + (size_t)j1 * (size_t)lda, (size_t)lda,
                        Ap + (size_t)j1 * (size_t)lda + (size_t)j1, (size_t)lda) != 0) return -1;
            }

            int info2 = ozaki_native_panel_dgetrf_core(
                NULL, panel_plan, plan1, m_tail, j2,
                Ap + (size_t)j1 * (size_t)lda + (size_t)j1, lda,
                ipiv_panel + j1, pnt, sub_nb, s, 0);
            if (info2 != 0) return info2 < 0 ? info2 : (int)j1 + info2;
            for (int p = 0; p < j2; ++p) {
                ipiv_panel[j1 + p] = (int)(j1 + (int)ipiv_panel[j1 + p]);
            }

            return ozaki_avx512_dlaswp_plan(panel_plan, (size_t)j1, Ap, (size_t)lda,
                                            (size_t)(j1 + 1), (size_t)jb, ipiv_panel, 1);
        }
    }

    int max_pnt = ozaki_amx_plan_nthreads(panel_plan);
    int eff_pnt = (pnt > 0 && pnt < max_pnt) ? pnt : max_pnt;
    const int env_gp = mxp_env_pos_int("OZAKI_MXP_GETF2_MAX_GP");
    int max_gp = (env_gp > 0) ? env_gp : ((m_panel >= 16384) ? 32 : 16);
    int getf2_pnt = (eff_pnt > max_gp) ? max_gp : eff_pnt;

    if (jb <= sub_nb) {
        if (getf2_pnt < max_pnt) ozaki_amx_plan_set_active_window(panel_plan, 0, getf2_pnt);
        int rc = (int)ozaki_avx512_panel_getf2_plan(
            panel_plan, (size_t)m_panel, (size_t)jb, Ap, (size_t)lda, (int *)ipiv_panel);
        if (getf2_pnt < max_pnt) ozaki_amx_plan_set_active_window(panel_plan, 0, 0);
        return rc;
    }

    int pinfo = 0;
    for (int j0 = 0; j0 < jb; j0 += sub_nb) {
        int sb = (j0 + sub_nb <= jb) ? sub_nb : (jb - j0);
        int ms = m_panel - j0;

        if (getf2_pnt < max_pnt) ozaki_amx_plan_set_active_window(panel_plan, 0, getf2_pnt);
        int sinfo = (int)ozaki_avx512_panel_getf2_plan(
            panel_plan, (size_t)ms, (size_t)sb,
            Ap + (size_t)j0 * (size_t)lda + (size_t)j0, (size_t)lda,
            (int *)(ipiv_panel + j0));
        if (eff_pnt < max_pnt) ozaki_amx_plan_set_active_window(panel_plan, 0, eff_pnt);
        else if (getf2_pnt < max_pnt) ozaki_amx_plan_set_active_window(panel_plan, 0, 0);
        if (sinfo != 0) {
            pinfo = sinfo < 0 ? sinfo : j0 + sinfo;
            break;
        }
        for (int p = 0; p < sb; ++p) ipiv_panel[j0 + p] += j0;

        if (j0 > 0 && ozaki_avx512_dlaswp_plan(
                panel_plan, (size_t)j0, Ap, (size_t)lda,
                (size_t)(j0 + 1), (size_t)(j0 + sb), ipiv_panel, 1) != 0) {
            pinfo = -1;
            break;
        }

        if (j0 + sb < jb) {
            int rem_p = jb - (j0 + sb);
            int m_tail = m_panel - (j0 + sb);
            double *col = Ap + (size_t)(j0 + sb) * (size_t)lda;
            double *u = col + j0;
            if (ozaki_avx512_dlaswp_plan(
                    panel_plan, (size_t)rem_p, col, (size_t)lda,
                    (size_t)(j0 + 1), (size_t)(j0 + sb), ipiv_panel, 1) != 0 ||
                ozaki_avx512_dtrsm_left_lower_unit_plan(
                    panel_plan, (size_t)sb, (size_t)rem_p, 1.0,
                    Ap + (size_t)j0 * (size_t)lda + (size_t)j0, (size_t)lda, u, (size_t)lda) != 0) {
                pinfo = -1;
                break;
            }

            if (m_tail > 0) {
                int small_gemm = (rem_p <= 128) || ((double)m_tail * (double)rem_p * (double)sb < 5.0e7);
                ozaki_amx_plan_t *gemm_plan1 = small_gemm ? NULL : plan1;
                if (gemm_plan1 && eff_pnt < max_pnt) ozaki_amx_plan_set_active_window(panel_plan, 0, 0);
                if (mxp_update_f64(panel_plan, gemm_plan1, 1, OZAKI_NO_TRANS,
                                   (size_t)m_tail, (size_t)rem_p, (size_t)sb,
                                   Ap + (size_t)j0 * (size_t)lda + (size_t)(j0 + sb), (size_t)lda,
                                   u, (size_t)lda, u + sb, (size_t)lda) != 0) {
                    pinfo = -1;
                    break;
                }
            }
        }
    }

    if (eff_pnt < max_pnt || getf2_pnt < max_pnt) ozaki_amx_plan_set_active_window(panel_plan, 0, 0);
    return pinfo;
}

static int ozaki_native_panel_dpotrf(ozaki_blas_ctx_t *ctx,
                                     ozaki_amx_plan_t *plan0,
                                     ozaki_amx_plan_t *plan1,
                                     int jb, double *A, int ld,
                                     int s, int allow_rec) {
    if (jb <= 0) return 0;
    if (!plan0) return -1;
    if (!allow_rec || jb < 1536 || !ctx) {
        return ozaki_avx512_panel_potrf_plan(plan0, (size_t)jb, A, (size_t)ld);
    }

    int j1 = ((jb / 2) + 31) & ~63;
    if (j1 < 256 || j1 > jb - 256) j1 = jb / 2;
    int j2 = jb - j1;

    int rc1 = ozaki_avx512_panel_potrf_plan(plan0, (size_t)j1, A, (size_t)ld);
    if (rc1 != 0) return rc1;

    double *A21 = A + (size_t)j1;
    double *A22 = A + (size_t)j1 * (size_t)ld + (size_t)j1;
    if (ozaki_avx512_dtrsm_right_lower_trans_dual(
            plan0, plan1, (size_t)j2, (size_t)j1, 1.0, A, (size_t)ld, A21, (size_t)ld) != 0) {
        return -1;
    }

    int sy_rc = ozaki_numa_dsyrk_lower(
        ctx, j2, j1, -1.0, A21, ld, 1.0, A22, ld, s, NULL);
    if (sy_rc == OZAKI_ERR_WORKSPACE) return OZAKI_ERR_WORKSPACE;
    int grc = ozaki_numa_get_plans_internal(ctx, 1, &plan0, &plan1);
    if (grc != 0 || !plan0) return (grc == OZAKI_ERR_WORKSPACE) ? OZAKI_ERR_WORKSPACE : -1;
    if (sy_rc != 0) {
        if (ozaki_avx512_dsyrk_lower_dual(
                plan0, plan1, OZAKI_NO_TRANS,
                (size_t)j2, (size_t)j1, -1.0, A21, (size_t)ld, 1.0, A22, (size_t)ld) != 0) {
            return -1;
        }
    }

    int rc2 = ozaki_avx512_panel_potrf_plan(plan0, (size_t)j2, A22, (size_t)ld);
    if (rc2 > 0) return j1 + rc2;
    return rc2;
}

static int mxp_factor_lu_panel(ozaki_blas_ctx_t *ctx,
                               ozaki_amx_plan_t *panel_plan, ozaki_amx_plan_t *plan1,
                               int native_panel, int m, int jb, double *A, int lda,
                               int *ipiv, int pnt, int sub_nb, int s, int allow_mid_amx,
                               ozaki_mxp_stage_trace_t *trace) {
    if (native_panel) {
        trace->native_panels++;
        return ozaki_native_panel_dgetrf_core(ctx, panel_plan, plan1, m, jb, A, lda,
                                              ipiv, pnt, sub_nb, s, allow_mid_amx);
    }
#if OZAKI_MXP_ENABLE_MKL
    trace->lapack_panels++;
    mxp_record_tier3_mkl();
    return panel_dgetrf_2level(m, jb, A, lda, ipiv, pnt);
#else
    return -1;
#endif
}

/* A one-column panel must terminate both AVX recursions. */
static int mxp_avx_leaf(const char *name, int fallback) {
    int leaf = mxp_env_int(name, fallback);
    return leaf < 1 ? 1 : leaf;
}

static int rec_trsm_left_lower_unit_avx(ozaki_amx_plan_t *plan0,
                                        ozaki_amx_plan_t *plan1,
                                        int jb, int rem,
                                        const double *L, int ldL,
                                        double *U, int ldU, int leaf_jb) {
    if (jb <= leaf_jb) {
        return ozaki_avx512_dtrsm_left_lower_unit_dual(
            plan0, plan1, (size_t)jb, (size_t)rem, 1.0, L, (size_t)ldL, U, (size_t)ldU);
    }
    int j1 = (jb > leaf_jb && jb < 2 * leaf_jb) ? leaf_jb : (((jb / 2) + 31) & ~63);
    if (j1 < 128 || j1 >= jb - 64) j1 = jb / 2;
    int j2 = jb - j1;
    if (rec_trsm_left_lower_unit_avx(plan0, plan1, j1, rem, L, ldL, U, ldU, leaf_jb) != 0) return -1;
    if (ozaki_avx512_dgemm_dual(
            plan0, plan1, OZAKI_COL_MAJOR, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
            (size_t)j2, (size_t)rem, (size_t)j1, -1.0,
            L + (size_t)j1, (size_t)ldL, U, (size_t)ldU, 1.0, U + (size_t)j1, (size_t)ldU) != 0) {
        return -1;
    }
    return rec_trsm_left_lower_unit_avx(plan0, plan1, j2, rem,
                                        L + (size_t)j1 * (size_t)ldL + (size_t)j1, ldL,
                                        U + (size_t)j1, ldU, leaf_jb);
}

static int rec_trsm_right_lower_trans_avx(ozaki_amx_plan_t *plan0,
                                          ozaki_amx_plan_t *plan1,
                                          int rem, int jb,
                                          const double *L, int ldL,
                                          double *B, int ldB, int leaf_jb) {
    if (jb <= leaf_jb) {
        return ozaki_avx512_dtrsm_right_lower_trans_dual(
            plan0, plan1, (size_t)rem, (size_t)jb, 1.0, L, (size_t)ldL, B, (size_t)ldB);
    }
    int j1 = ((jb / 2) + 31) & ~63;
    if (j1 < 128 || j1 >= jb - 64) j1 = jb / 2;
    int j2 = jb - j1;
    if (rec_trsm_right_lower_trans_avx(plan0, plan1, rem, j1, L, ldL, B, ldB, leaf_jb) != 0) return -1;
    if (ozaki_avx512_dgemm_dual(
            plan0, plan1, OZAKI_COL_MAJOR, OZAKI_NO_TRANS, OZAKI_TRANS,
            (size_t)rem, (size_t)j2, (size_t)j1, -1.0,
            B, (size_t)ldB, L + (size_t)j1, (size_t)ldL,
            1.0, B + (size_t)j1 * (size_t)ldB, (size_t)ldB) != 0) {
        return -1;
    }
    return rec_trsm_right_lower_trans_avx(plan0, plan1, rem, j2,
                                          L + (size_t)j1 * (size_t)ldL + (size_t)j1, ldL,
                                          B + (size_t)j1 * (size_t)ldB, ldB, leaf_jb);
}

/* 2-Level Recursive Ozaki-AMX Left Unit-Lower DTRSM for LU (ColMajor):
 * Solves L * U = U in-place, L is jb x jb unit-lower, U is jb x rem.
 * Offloads up to 75% of DTRSM flops onto Xeon AMX INT8 across all s (including s=16)! */
static int ozaki_dtrsm_left_lower_unit(ozaki_blas_ctx_t *ctx,
                                        ozaki_amx_plan_t *plan0,
                                        ozaki_amx_plan_t *plan1,
                                        int use_native,
                                        int jb, int rem,
                                        const double *L, int ldL,
                                        double *U, int ldU,
                                        int s, int base_jb, int min_rem, int base_nt) {
    if (!ctx || base_jb <= 0 || jb <= base_jb || jb < 768 || rem < min_rem) {
        if (use_native) {
            if (!plan0) return -1;
            const int avx_leaf = mxp_avx_leaf("OZAKI_MXP_LU_AVX_LEAF", 2048);
            return rec_trsm_left_lower_unit_avx(plan0, plan1, jb, rem, L, ldL, U, ldU, avx_leaf);
        }
#if OZAKI_MXP_ENABLE_MKL
        mxp_record_tier3_mkl();
        int prev_nt = 0;
        if (base_nt > 0) prev_nt = mkl_set_num_threads_local(base_nt);
        cblas_dtrsm(CblasColMajor, CblasLeft, CblasLower, CblasNoTrans, CblasUnit,
                    jb, rem, 1.0, L, ldL, U, ldU);
        if (base_nt > 0) (void)mkl_set_num_threads_local(prev_nt);
        return 0;
#else
        (void)base_nt;
        return -1;
#endif
    }

    int j1 = (jb > base_jb && jb < 2 * base_jb && base_jb >= 768) ? base_jb : (((jb / 2) + 31) & ~63);
    if (j1 < 128 || j1 >= jb - 128) j1 = jb / 2;
    int j2 = jb - j1;

    const double *L11 = L;
    const double *L21 = L + (size_t)j1;
    const double *L22 = L + (size_t)j1 * (size_t)ldL + (size_t)j1;
    double *U1 = U;
    double *U2 = U + (size_t)j1;

    int rc1 = ozaki_dtrsm_left_lower_unit(ctx, plan0, plan1, use_native,
                                          j1, rem, L11, ldL, U1, ldU, s, base_jb, min_rem, base_nt);
    if (rc1 != 0) return rc1;

    /* ColMajor U2(j2 x rem) -= L21(j2 x j1) * U1(j1 x rem)
     * <=> RowMajor U2^T(rem x j2) -= U1^T(rem x j1) * L21^T(j1 x j2) */
    int orc = ozaki_numa_dgemm_ex(
        ctx, OZAKI_NO_TRANS, OZAKI_NO_TRANS,
        rem, j2, j1, -1.0,
        U1, ldU, L21, ldL,
        1.0, U2, ldU, s, NULL, NULL);
    if (orc == OZAKI_ERR_WORKSPACE) return OZAKI_ERR_WORKSPACE;
    if (ctx) {
        int grc = ozaki_numa_get_plans_internal(ctx, 1, &plan0, &plan1);
        if (grc == OZAKI_ERR_WORKSPACE) return OZAKI_ERR_WORKSPACE;
        if (use_native && (grc != 0 || !plan0)) return -1;
    }
    if (orc != 0 &&
        mxp_update_f64(plan0, plan1, use_native, OZAKI_NO_TRANS,
                       (size_t)j2, (size_t)rem, (size_t)j1,
                       L21, (size_t)ldL, U1, (size_t)ldU, U2, (size_t)ldU) != 0) return -1;

    return ozaki_dtrsm_left_lower_unit(ctx, plan0, plan1, use_native,
                                       j2, rem, L22, ldL, U2, ldU, s, base_jb, min_rem, base_nt);
}

typedef struct {
    int j1, j2;
    const double *L11, *L21, *L22;
    double *B1, *B2;
} mxp_trsm_rlt_split_t;

static inline mxp_trsm_rlt_split_t mxp_trsm_rlt_split(int jb, const double *L, int ldL,
                                                      double *B, int ldB) {
    int j1 = ((jb / 2) + 31) & ~63;
    if (j1 < 128 || j1 >= jb - 128) j1 = jb / 2;
    mxp_trsm_rlt_split_t sp = {
        .j1 = j1, .j2 = jb - j1,
        .L11 = L, .L21 = L + (size_t)j1, .L22 = L + (size_t)j1 * (size_t)ldL + (size_t)j1,
        .B1 = B, .B2 = B + (size_t)j1 * (size_t)ldB
    };
    return sp;
}

/* Single-socket recursive Right Lower-Trans DTRSM on an independent row slice [0..rn):
 * Zero cross-socket UPI communication on B! Strictly lower-triangle-only accesses. */
static int trsm_right_lower_trans_single_sock(ozaki_blas_ctx_t *ctx,
                                               int sock_idx,
                                               ozaki_amx_plan_t **my_plan_io,
                                               int rn, int jb,
                                               const double *L, int ldL,
                                               double *B, int ldB,
                                               int s, int base_jb) {
    if (jb <= base_jb || jb < 512) {
        if (!my_plan_io || !*my_plan_io) return -1;
        return ozaki_avx512_dtrsm_right_lower_trans_plan(
            *my_plan_io, (size_t)rn, (size_t)jb, 1.0, L, (size_t)ldL, B, (size_t)ldB);
    }

    mxp_trsm_rlt_split_t sp = mxp_trsm_rlt_split(jb, L, ldL, B, ldB);
    int rc1 = trsm_right_lower_trans_single_sock(ctx, sock_idx, my_plan_io, rn, sp.j1,
                                                 sp.L11, ldL, sp.B1, ldB, s, base_jb);
    if (rc1 != 0) return rc1;

    /* ColMajor B2(rn x j2) -= B1(rn x j1) * L21(j2 x j1)^T
     * <=> RowMajor B2^T(j2 x rn) -= L21(j2 x j1) * B1^T(j1 x rn) */
    int orc = ozaki_numa_dgemm_single_plan_ex(
        ctx, sock_idx, OZAKI_TRANS, OZAKI_NO_TRANS,
        sp.j2, rn, sp.j1, -1.0,
        sp.L21, ldL, sp.B1, ldB,
        1.0, sp.B2, ldB, s, NULL, NULL);
    if (orc == OZAKI_ERR_WORKSPACE) {
        if (my_plan_io) *my_plan_io = NULL;
        return OZAKI_ERR_WORKSPACE;
    }
    /* Refresh only this socket's plan handle in case single_plan_ex recreated it. */
    if (ctx && my_plan_io) {
        ozaki_amx_plan_t *refreshed = NULL;
        int grc = (sock_idx == 0)
            ? ozaki_numa_get_plans_internal(ctx, 0, &refreshed, NULL)
            : ozaki_numa_get_plans_internal(ctx, 1, NULL, &refreshed);
        if (grc != 0 || !refreshed) {
            *my_plan_io = NULL;
            return (grc == OZAKI_ERR_WORKSPACE) ? OZAKI_ERR_WORKSPACE : -1;
        }
        *my_plan_io = refreshed;
    }
    if (orc != 0 &&
        (!my_plan_io || !*my_plan_io || ozaki_avx512_dgemm_plan(
            *my_plan_io, OZAKI_COL_MAJOR, OZAKI_NO_TRANS, OZAKI_TRANS,
            (size_t)rn, (size_t)sp.j2, (size_t)sp.j1, -1.0,
            sp.B1, (size_t)ldB, sp.L21, (size_t)ldL, 1.0, sp.B2, (size_t)ldB) != 0)) return -1;

    return trsm_right_lower_trans_single_sock(ctx, sock_idx, my_plan_io, rn, sp.j2,
                                              sp.L22, ldL, sp.B2, ldB, s, base_jb);
}

typedef struct {
    ozaki_blas_ctx_t *ctx;
    int sock_idx;
    ozaki_amx_plan_t *my_plan;
    int rn, jb;
    const double *L;
    int ldL;
    double *B;
    int ldB;
    int s, base_jb;
    int rc;
} mxp_chol_trsm_sock_args_t;

static void *mxp_chol_trsm_s1_worker(void *raw) {
    mxp_chol_trsm_sock_args_t *a = (mxp_chol_trsm_sock_args_t *)raw;
    ozaki_solver_bind_internal(a->ctx);
    a->rc = trsm_right_lower_trans_single_sock(a->ctx, a->sock_idx, &a->my_plan,
                                              a->rn, a->jb, a->L, a->ldL,
                                              a->B, a->ldB, a->s, a->base_jb);
    ozaki_solver_bind_internal(NULL);
    return NULL;
}

/* 2-Level Recursive Ozaki-AMX Right Lower-Trans DTRSM for Cholesky (ColMajor):
 * Solves B * L^T = B in-place, L is jb x jb non-unit lower, B is rem x jb.
 * Dual-socket Tier 3 uses Zero-UPI rem/2 row split across S0 || S1 single plans.
 * Strict lower-triangle-only accesses (L11, L21, L22, B1, B2 never read strict upper triangle!). */
static int ozaki_dtrsm_right_lower_trans(ozaki_blas_ctx_t *ctx,
                                          ozaki_amx_plan_t *plan0,
                                          ozaki_amx_plan_t *plan1,
                                          int use_native,
                                          int rem, int jb,
                                          const double *L, int ldL,
                                          double *B, int ldB,
                                          int s, int base_jb, int min_rem,
                                          int base_nt, int chol_split_min_rem) {
    if (!ctx || base_jb <= 0 || jb <= base_jb || jb < 768 || rem < min_rem) {
        if (use_native) {
            if (!plan0) return -1;
            const int avx_leaf = mxp_avx_leaf("OZAKI_MXP_CHOL_AVX_LEAF", 4096);
            return rec_trsm_right_lower_trans_avx(plan0, plan1, rem, jb, L, ldL, B, ldB, avx_leaf);
        }
#if OZAKI_MXP_ENABLE_MKL
        mxp_record_tier3_mkl();
        int prev_nt = 0;
        if (base_nt > 0) prev_nt = mkl_set_num_threads_local(base_nt);
        cblas_dtrsm(CblasColMajor, CblasRight, CblasLower, CblasTrans, CblasNonUnit,
                    rem, jb, 1.0, L, ldL, B, ldB);
        if (base_nt > 0) (void)mkl_set_num_threads_local(prev_nt);
        return 0;
#else
        (void)base_nt;
        return -1;
#endif
    }

    /* Zero-UPI rem/2 Row-Split Dual-Socket Ozaki DTRSM (S0 owns [0, rem0) || S1 owns [rem0, rem)).
     * Skipped under a workspace budget so budgeted calls stay on the budget-enforcing dgemm_ex path. */
    int eff_split_min = (chol_split_min_rem < 512) ? 512 : chol_split_min_rem;
    if (use_native && plan0 != NULL && plan1 != NULL && !ozaki_solver_bounded_internal() &&
        s >= 14 && jb >= 1536 && rem >= eff_split_min) {
        int nt0 = ozaki_blas_ctx_threads_sock0(ctx);
        int nt1 = ozaki_blas_ctx_threads_sock1(ctx);
        if (nt0 > 0 && nt1 > 0) {
            int rem0 = (int)(((double)rem * (double)nt0) / (double)(nt0 + nt1));
            rem0 = ((rem0 + 16) & ~31);
            if (rem0 < 256) rem0 = 256;
            if (rem0 > rem - 256) rem0 = rem - 256;
            int rem1 = rem - rem0;
            int rn_max = (rem0 > rem1) ? rem0 : rem1;
            int j_max = ((jb + 1) / 2) + 64;
            int prep_rc = ozaki_numa_prepare_plan_for_gemm(ctx, -1, j_max, rn_max, j_max, s);
            if (prep_rc == OZAKI_ERR_WORKSPACE) return OZAKI_ERR_WORKSPACE;
            int grc = ozaki_numa_get_plans_internal(ctx, 1, &plan0, &plan1);
            if (grc == OZAKI_ERR_WORKSPACE) return OZAKI_ERR_WORKSPACE;
            if (prep_rc == 0 && grc == 0 && plan0 && plan1) {
                mxp_chol_trsm_sock_args_t a1 = {
                    ctx, 1, plan1, rem1, jb, L, ldL, B + (size_t)rem0, ldB, s, base_jb, -1
                };
                pthread_t s1_th;
                if (pthread_create(&s1_th, NULL, mxp_chol_trsm_s1_worker, &a1) == 0) {
                    int rc0 = trsm_right_lower_trans_single_sock(
                        ctx, 0, &plan0, rem0, jb, L, ldL, B, ldB, s, base_jb);
                    (void)pthread_join(s1_th, NULL);
                    if (rc0 == OZAKI_ERR_WORKSPACE || a1.rc == OZAKI_ERR_WORKSPACE)
                        return OZAKI_ERR_WORKSPACE;
                    return rc0 != 0 ? rc0 : a1.rc;
                }
            }
            if (!plan0) return -1;
        }
    }

    mxp_trsm_rlt_split_t sp = mxp_trsm_rlt_split(jb, L, ldL, B, ldB);
    int rc1 = ozaki_dtrsm_right_lower_trans(ctx, plan0, plan1, use_native,
                                            rem, sp.j1, sp.L11, ldL, sp.B1, ldB,
                                            s, base_jb, min_rem, base_nt, chol_split_min_rem);
    if (rc1 != 0) return rc1;

    /* ColMajor B2(rem x j2) -= B1(rem x j1) * L21(j2 x j1)^T
     * <=> RowMajor B2^T(j2 x rem) -= L21(j2 x j1) * B1^T(j1 x rem) */
    int orc = ozaki_numa_dgemm_ex(
        ctx, OZAKI_TRANS, OZAKI_NO_TRANS,
        sp.j2, rem, sp.j1, -1.0,
        sp.L21, ldL, sp.B1, ldB,
        1.0, sp.B2, ldB, s, NULL, NULL);
    if (orc == OZAKI_ERR_WORKSPACE) return OZAKI_ERR_WORKSPACE;
    if (ctx) {
        int grc = ozaki_numa_get_plans_internal(ctx, 1, &plan0, &plan1);
        if (grc == OZAKI_ERR_WORKSPACE) return OZAKI_ERR_WORKSPACE;
        if (use_native && (grc != 0 || !plan0)) return -1;
    }
    if (orc != 0 &&
        mxp_update_f64(plan0, plan1, use_native, OZAKI_TRANS,
                       (size_t)rem, (size_t)sp.j2, (size_t)sp.j1,
                       sp.B1, (size_t)ldB, sp.L21, (size_t)ldL, sp.B2, (size_t)ldB) != 0) return -1;

    return ozaki_dtrsm_right_lower_trans(ctx, plan0, plan1, use_native,
                                         rem, sp.j2, sp.L22, ldL, sp.B2, ldB,
                                         s, base_jb, min_rem, base_nt, chol_split_min_rem);
}

/* A22(:, first:first+cols) -= L21 * U12(:, first:first+cols).
 * The row-major Ozaki calls see the transpose, with L21 as their B operand. */
typedef struct {
    ozaki_blas_ctx_t *ctx;
    ozaki_amx_plan_t *plan0, *plan1;
    const double *L21, *U12;
    double *A22;
    int ld, rem, jb, s, use_native;
} mxp_lu_update_t;

static int mxp_lu_amx_update_ex(mxp_lu_update_t *u, int first, int cols, int prepacked,
                                ozaki_workspace_t *ws_io) {
    const size_t offset = (size_t)first * u->ld;
    const int ld = u->ld;
    int rc = prepacked
        ? ozaki_numa_dgemm_prepacked_b(u->ctx, OZAKI_NO_TRANS, cols, u->rem, u->jb,
                                        -1.0, u->U12 + offset, ld, 1.0, u->A22 + offset, ld,
                                        u->s, NULL, NULL)
        : (ws_io
            ? ozaki_numa_dgemm_workspace(u->ctx, OZAKI_NO_TRANS, OZAKI_NO_TRANS, cols, u->rem, u->jb,
                                         -1.0, u->U12 + offset, ld, u->L21, ld, 1.0, u->A22 + offset, ld,
                                         u->s, ws_io, NULL)
            : ozaki_numa_dgemm_ex(u->ctx, OZAKI_NO_TRANS, OZAKI_NO_TRANS, cols, u->rem, u->jb,
                                  -1.0, u->U12 + offset, ld, u->L21, ld, 1.0, u->A22 + offset, ld,
                                  u->s, NULL, NULL));
    if (rc == OZAKI_ERR_WORKSPACE) {
        u->plan0 = NULL;
        u->plan1 = NULL;
        return OZAKI_ERR_WORKSPACE;
    }
    int grc = ozaki_numa_get_plans_internal(u->ctx, 1, &u->plan0, &u->plan1);
    if (grc == OZAKI_ERR_WORKSPACE) return OZAKI_ERR_WORKSPACE;
    if (rc != 0 && u->use_native && (grc != 0 || !u->plan0)) return -1;
    return rc;
}

static int mxp_lu_amx_update(mxp_lu_update_t *u, int first, int cols, int prepacked) {
    return mxp_lu_amx_update_ex(u, first, cols, prepacked, NULL);
}

/* Pin a single outer tile cap from the first bounded trailing update so shrinking
 * rem values reuse step-0 plans instead of rebuilding across iterations. */
typedef struct {
    int want_pin;
    int pinned;
    int prev_m, prev_n;
    int mode;
    size_t max_bytes;
} mxp_bounded_cap_t;

static mxp_bounded_cap_t mxp_bounded_cap_begin(ozaki_blas_ctx_t *ctx) {
    mxp_bounded_cap_t cap = {0};
    if (!ctx || !ozaki_solver_bounded_internal()) return cap;
    ozaki_blas_ctx_tile_caps_internal(ctx, &cap.prev_m, &cap.prev_n);
    if (cap.prev_m == 0 && cap.prev_n == 0 &&
        ozaki_blas_ctx_get_workspace_budget(ctx, &cap.mode, &cap.max_bytes) == 0 &&
        (cap.mode != OZAKI_WS_PERFORMANCE || cap.max_bytes > 0u)) {
        cap.want_pin = 1;
    }
    return cap;
}

static void mxp_bounded_cap_pin(ozaki_blas_ctx_t *ctx, mxp_bounded_cap_t *cap,
                                int m_tile, int n_tile, int m_full, int n_full, int n_only) {
    if (!ctx || !cap || !cap->want_pin || cap->pinned) return;
    cap->want_pin = 0;
    int cm = (!n_only && m_tile >= 64 && m_tile < m_full) ? ((m_tile + 63) & ~63) : 0;
    int cn = (n_tile >= 64 && n_tile < n_full) ? ((n_tile + 31) & ~31) : 0;
    if (cm >= 64 || cn >= 64) {
        ozaki_blas_ctx_set_tile_cap(ctx, cm, cn);
        cap->pinned = 1;
    }
}

static void mxp_bounded_cap_end(ozaki_blas_ctx_t *ctx, mxp_bounded_cap_t *cap) {
    if (ctx && cap && cap->pinned) {
        ozaki_blas_ctx_set_tile_cap(ctx, cap->prev_m, cap->prev_n);
        cap->pinned = 0;
    }
}

static int mxp_lu_fallback(const mxp_lu_update_t *u, int first, int cols, int cause) {
    /* Prepacked B returns a spread rejection to the solver. Count only
     * the replacement multiply, not a planned FP64 tail or a byte denial. */
    if (cause == OZAKI_AMX_ERR_ILLCOND) ozaki_amx_record_fallback_internal();
    const size_t offset = (size_t)first * u->ld;
    return mxp_update_f64(u->plan0, u->plan1, u->use_native, OZAKI_NO_TRANS,
                          u->rem, cols, u->jb, u->L21, u->ld, u->U12 + offset, u->ld,
                          u->A22 + offset, u->ld);
}

typedef struct {
    const mxp_lu_update_t *update;
    int first, cols, prepacked;
    int s0_start, s0_nt, s1_nt;
    int rc;
    double start_ms, wall_ms;
} mxp_la_gemm_args_t;

static void *mxp_la_gemm_thread(void *arg) {
    mxp_la_gemm_args_t *a = arg;
    const mxp_lu_update_t *u = a->update;
    const int ld = u->ld;
    const size_t offset = (size_t)a->first * ld;
    ozaki_solver_bind_internal(u->ctx);
    a->start_ms = now_ms();
    a->rc = a->prepacked
        ? ozaki_numa_dgemm_prepacked_b_subset_ex(
            u->ctx, OZAKI_NO_TRANS, a->cols, u->rem, u->jb,
            -1.0, u->U12 + offset, ld, 1.0, u->A22 + offset, ld,
            u->s, a->s0_start, a->s0_nt, 0, a->s1_nt, NULL, NULL)
        : ozaki_numa_dgemm_subset_ex(
            u->ctx, OZAKI_NO_TRANS, OZAKI_NO_TRANS, a->cols, u->rem, u->jb,
            -1.0, u->U12 + offset, ld, u->L21, ld, 1.0, u->A22 + offset, ld,
            u->s, a->s0_start, a->s0_nt, 0, a->s1_nt, NULL, NULL);
    a->wall_ms = now_ms() - a->start_ms;
    ozaki_solver_bind_internal(NULL);
    return NULL;
}

static int ozaki_factor_lu_f64(ozaki_blas_ctx_t *ctx, int N, double *Aw, int ldw,
                               int *ipiv, int nb, int s, int nthreads,
                               int use_native, int native_panel, int record_profile,
                               ozaki_mxp_info_t *info_out, ozaki_mxp_stage_trace_t *trace) {
    if (ldw < N) ldw = N;
    int *ipiv_panel = (int *)malloc((size_t)nb * sizeof(int));
    int *ipiv_next  = (int *)malloc((size_t)nb * sizeof(int));
    if (!ipiv_panel || !ipiv_next) {
        free(ipiv_panel);
        free(ipiv_next);
        return -1;
    }

    const int min_ozaki_rem = mxp_env_int("OZAKI_MXP_LU_MIN_REM", 1536);
    const char *lu_base_env = getenv("OZAKI_MXP_LU_TRSM_BASE");
    const int def_trsm_base = (nb >= 4096 || N < 20480) ? 1024 : 0;
    const int trsm_base = (lu_base_env && *lu_base_env)
        ? mxp_env_int("OZAKI_MXP_LU_TRSM_BASE", def_trsm_base)
        : mxp_env_int("OZAKI_MXP_TRSM_BASE", def_trsm_base);
    const int trsm_max_s = mxp_env_int("OZAKI_MXP_TRSM_MAX_S", 16);
    const int trsm_min_rem = mxp_env_int("OZAKI_MXP_TRSM_MIN_REM", 8192);
    int trsm_base_nt = mxp_env_pos_int("OZAKI_MXP_TRSM_BASE_NT");
    if (trsm_base_nt > nthreads) trsm_base_nt = nthreads;

    const int mid_amx_opt = mxp_env_int("OZAKI_MXP_LU_MID_AMX", 0);
    const int env_subnb   = mxp_env_int("OZAKI_MXP_PANEL_SUBNB", 0);
    const int prepack_opt = mxp_env_int("OZAKI_MXP_LU_PREPACK", 1);

    const int nt0 = ctx ? ozaki_blas_ctx_threads_sock0(ctx) : 0;
    const int nt1 = ctx ? ozaki_blas_ctx_threads_sock1(ctx) : 0;
    int la_env = mxp_env_int("OZAKI_MXP_LOOKAHEAD", -1);
    /* Stage 2 requires explicit opt-in. Stage 3 keeps the native auto policy
     * (dual sockets >=16c/sock use Design 1 overlap; single socket >=24c splits S0). */
    int la_auto = (use_native && N >= 8192 &&
                   ((nt1 >= 16 && nt0 >= 16) || (nt1 == 0 && nt0 >= 24)));
    int la_enable = (native_panel && ctx != NULL && nt0 >= 16 &&
                     !ozaki_solver_bounded_internal() &&
                     ((la_env > 0) || (la_env < 0 && la_auto)) &&
                     N >= mxp_env_int("OZAKI_MXP_LA_MIN_N", 4096));
    int def_design = (use_native && nt1 >= 16) ? 1 : 2;
    int la_design = (nt1 > 0) ? mxp_env_int("OZAKI_MXP_LA_DESIGN", def_design) : 2;
    int la_pnt = 0;
    int la_s0_start = 0, la_s0_nt = 0;
    const int la_s1_nt = nt1 > 0 ? nt1 : 0;
    if (la_enable) {
        /* Socket 1 always participates in full. Design 1 reserves socket 0 for the panel. */
        const int share_s0 = nt1 <= 0 || (la_design == 2 && nt0 >= 24);
        if (nt1 > 0) {
            la_pnt = mxp_env_int("OZAKI_MXP_LA_PNT", share_s0 ? (nt0 / 2) : nt0);
            if (share_s0 && la_pnt >= nt0) la_pnt = nt0 / 2;
            if (la_pnt > nt0) la_pnt = nt0;
        } else {
            int def_pnt = (nt0 >= 24) ? ((N >= 16384) ? (nt0 / 2) : ((nt0 * 3) / 8)) : (nt0 / 2);
            la_pnt = mxp_env_int("OZAKI_MXP_LA_PNT_1S", def_pnt);
            if (la_pnt >= nt0) la_enable = 0;
        }
        if (la_pnt < 1) la_pnt = 1;
        if (share_s0 && la_enable) {
            la_s0_start = la_pnt;
            la_s0_nt = nt0 - la_pnt;
        }
    }
    ozaki_amx_plan_t *la_panel_plan = NULL;
    int la_panel_cpus[OZAKI_MAX_CPUS_PER_SOCK];
    if (la_enable) {
        ozaki_amx_plan_t *p0 = NULL, *p1 = NULL;
        int gemm0[OZAKI_MAX_CPUS_PER_SOCK], gemm1[OZAKI_MAX_CPUS_PER_SOCK];
        int grc_la = ozaki_numa_get_plans_internal(ctx, 1, &p0, &p1);
        if (grc_la == OZAKI_ERR_WORKSPACE) {
            free(ipiv_next);
            free(ipiv_panel);
            return OZAKI_ERR_WORKSPACE;
        }
        int valid = (grc_la == 0 &&
                     mxp_plan_cpus(p0, 0, la_pnt, la_panel_cpus) == 0 &&
                     mxp_plan_cpus(p0, la_s0_start, la_s0_nt, gemm0) == 0 &&
                     mxp_plan_cpus(p1, 0, la_s1_nt, gemm1) == 0);
        for (int i = 0; valid && i < la_pnt; ++i) {
            for (int j = 0; j < i; ++j) {
                if (la_panel_cpus[i] == la_panel_cpus[j]) valid = 0;
            }
            for (int j = 0; j < la_s0_nt; ++j) {
                if (la_panel_cpus[i] == gemm0[j]) valid = 0;
            }
            for (int j = 0; j < la_s1_nt; ++j) {
                if (la_panel_cpus[i] == gemm1[j]) valid = 0;
            }
        }
        if (valid) la_panel_plan = mxp_la_panel_plan_acquire(la_pnt, la_panel_cpus);
        if (!la_panel_plan) la_enable = 0;
    }

    const int la_min_rem2 = mxp_env_int("OZAKI_MXP_LA_MIN_REM2", 2048);
    const int la_c1_scale = mxp_env_int("OZAKI_MXP_LA_C1_SCALE", (use_native && la_design == 1) ? ((N >= 20480) ? 56 : 64) : 48);
    const int la_panel_oz_min_jb = mxp_env_int("OZAKI_MXP_LA_PANEL_OZ_JB", 1024);

    int ret_info = 0;
    int saved_bt = 0;
    int have_prefactored = 0;
    int pref_left_swapped = 0;
    int pref_pinfo = 0;
    mxp_bounded_cap_t bcap = mxp_bounded_cap_begin(ctx);

    for (int k = 0; k < N; k += nb) {
        int jb = (k + nb <= N) ? nb : (N - k);
        int m_panel = N - k;
        int rem = N - (k + jb);
        const int def_subnb = (N < 65536) ? 512 : 256;
        int sub_nb_k = (env_subnb > 0) ? env_subnb : ((jb <= def_subnb) ? jb : def_subnb);

        ozaki_amx_plan_t *plan0 = NULL, *plan1 = NULL;
        if ((use_native || native_panel) && ctx) {
            int grc = ozaki_numa_get_plans_internal(ctx, 1, &plan0, &plan1);
            if (grc != 0 || !plan0) {
                ret_info = (grc == OZAKI_ERR_WORKSPACE) ? OZAKI_ERR_WORKSPACE : -1;
                break;
            }
        }

        int pinfo = 0;
        int left_done = 0;
        if (have_prefactored) {
            trace->prefactored_panels++;
            pinfo = pref_pinfo;
            left_done = pref_left_swapped;
            memcpy(ipiv_panel, ipiv_next, (size_t)jb * sizeof(int));
            have_prefactored = 0;
            pref_left_swapped = 0;
        } else {
            double t0 = now_ms();
            int pnt = native_panel && nt0 > 0 ? nt0 : nthreads;
            pinfo = mxp_factor_lu_panel(ctx, plan0, plan1, native_panel, m_panel, jb,
                                       Aw + (size_t)k * (size_t)ldw + (size_t)k, ldw,
                                       ipiv_panel, pnt, sub_nb_k, s, use_native && mid_amx_opt, trace);
            if (use_native && pinfo == 0) {
                int grc = ozaki_numa_get_plans_internal(ctx, 1, &plan0, &plan1);
                if (grc != 0 || !plan0) pinfo = (grc == OZAKI_ERR_WORKSPACE) ? OZAKI_ERR_WORKSPACE : -1;
            }
            if (record_profile) info_out->panel_ms += now_ms() - t0;
        }
        if (pinfo < 0) {
            ret_info = (int)pinfo;
            break;
        }
        if (pinfo > 0) {
            ret_info = k + (int)pinfo;
            break;
        }

        for (int p = 0; p < jb; ++p) {
            ipiv[k + p] = (int)(k + (int)ipiv_panel[p]);
        }

        double t0 = now_ms();
        int k1 = k + 1, k2 = k + jb;
        int sw_rc = mxp_dlaswp_cols(ctx, NULL, use_native, 1, k - left_done,
                                    Aw + (size_t)left_done * (size_t)ldw, ldw, k1, k2, ipiv);
        if (sw_rc == 0) {
            sw_rc = mxp_dlaswp_cols(ctx, NULL, use_native, 1, rem,
                                    Aw + (size_t)(k + jb) * (size_t)ldw, ldw, k1, k2, ipiv);
        }
        if (sw_rc != 0) {
            ret_info = sw_rc;
            break;
        }
        if (record_profile) info_out->swap_ms += now_ms() - t0;

        if (rem <= 0) break;

        int will_use_oz = (ctx != NULL && rem >= min_ozaki_rem && jb >= 256);
        int trsm_use_oz = (ctx != NULL && trsm_base > 0 && s <= trsm_max_s &&
                           jb > trsm_base && jb >= 768 && rem >= trsm_min_rem);
        if (!use_native && (will_use_oz || trsm_use_oz)) {
            saved_bt = mxp_kmp_enter_zero_blocktime();
        }

        t0 = now_ms();
        int trsm_rc = ozaki_dtrsm_left_lower_unit(
            trsm_use_oz ? ctx : NULL, plan0, plan1, use_native,
            jb, rem,
            Aw + (size_t)k * (size_t)ldw + (size_t)k, ldw,
            Aw + (size_t)(k + jb) * (size_t)ldw + (size_t)k, ldw,
            s, trsm_base, trsm_min_rem, trsm_base_nt);
        if (trsm_rc != 0) { ret_info = trsm_rc; break; }
        if (ctx) {
            int grc = ozaki_numa_get_plans_internal(ctx, 1, &plan0, &plan1);
            if (grc == OZAKI_ERR_WORKSPACE || (use_native && (grc != 0 || !plan0))) {
                ret_info = (grc == OZAKI_ERR_WORKSPACE) ? OZAKI_ERR_WORKSPACE : -1;
                break;
            }
        }
        if (record_profile) info_out->trsm_ms += now_ms() - t0;

        int k_next = k + jb;
        int jb_next = (k_next + nb <= N) ? nb : (N - k_next);
        int rem2 = rem - jb_next;
        int can_lookahead = (la_enable && will_use_oz &&
                             jb_next >= 256 && rem2 > 0 && rem2 >= la_min_rem2);

        mxp_lu_update_t update = {
            .ctx = ctx, .plan0 = plan0, .plan1 = plan1,
            .L21 = Aw + (size_t)k * ldw + k_next,
            .U12 = Aw + (size_t)k_next * ldw + k,
            .A22 = Aw + (size_t)k_next * ldw + k_next,
            .ld = ldw, .rem = rem, .jb = jb, .s = s, .use_native = use_native
        };
        if (can_lookahead) {
            int pp_ok = 0;
            if (use_native && prepack_opt && s >= 14) {
                double tp0 = now_ms();
                int pp_rc = ozaki_numa_prepack_b_ex(ctx, OZAKI_NO_TRANS, jb, rem,
                                                    update.L21, ldw, s, rem, NULL);
                if (pp_rc == OZAKI_ERR_WORKSPACE) { ret_info = OZAKI_ERR_WORKSPACE; break; }
                pp_ok = (pp_rc == 0);
                int grc = ozaki_numa_get_plans_internal(ctx, 1, &update.plan0, &update.plan1);
                if (grc != 0 || !update.plan0) {
                    ret_info = (grc == OZAKI_ERR_WORKSPACE) ? OZAKI_ERR_WORKSPACE : -1;
                    break;
                }
                if (record_profile) info_out->trailing_ms += now_ms() - tp0;
            }

            /* 1. Synchronously update ONLY the next panel A22_p (rem x jb_next) */
            double tp_upd0 = now_ms();
            int try_amx = pp_ok || (jb_next >= la_panel_oz_min_jb && rem >= 4096);
            int p_rc = try_amx ? mxp_lu_amx_update(&update, 0, jb_next, pp_ok) : -1;
            if (p_rc == OZAKI_ERR_WORKSPACE) { ret_info = OZAKI_ERR_WORKSPACE; break; }
            if (p_rc != 0 && mxp_lu_fallback(&update, 0, jb_next, p_rc) != 0) { ret_info = -1; break; }
            if (record_profile) info_out->trailing_ms += now_ms() - tp_upd0;

            /* 2. Choose 2-chunk split (c1, c2) of rem2 trailing columns when rem >= 8192 */
            int c1 = rem2;
            int c2 = 0;
            if (rem >= 8192 && rem2 > 4096) {
                double oz_nt = (double)(la_s0_nt + la_s1_nt);
                double c1_f = (double)jb_next * ((double)la_c1_scale / (double)(s > 0 ? s : 16)) * (oz_nt / 48.0);
                int c1_cap = (int)((int64_t)rem2 * 55 / 100) & ~255;
                /* Clamp environment-derived widths before narrowing to int. */
                int c1_try = (int)fmax(2048.0, fmin(c1_f + 128.0, c1_cap)) & ~255;
                if (c1_try <= rem2 - 2048) {
                    c1 = c1_try;
                    c2 = rem2 - c1;
                }
            }

            mxp_kmp_restore_blocktime(&saved_bt);

            mxp_la_gemm_args_t la_args = {
                .update = &update, .first = jb_next, .cols = c1, .prepacked = pp_ok,
                .s0_start = la_s0_start, .s0_nt = la_s0_nt, .s1_nt = la_s1_nt, .rc = -1
            };

            double t_ov0 = now_ms();
            pthread_t la_th;
            int th_rc = pthread_create(&la_th, NULL, mxp_la_gemm_thread, &la_args);
            if (th_rc == 0) {
                /* Main thread runs next panel on dedicated S0 cores concurrently with Chunk 1 */
                trace->lookahead_launches++;
                const double panel_start = now_ms();
                const int def_sub_next = (N < 65536) ? 512 : 256;
                int sub_next = (env_subnb > 0) ? env_subnb : ((jb_next <= def_sub_next) ? jb_next : def_sub_next);
                pref_pinfo = mxp_factor_lu_panel(
                    NULL, la_panel_plan, NULL, native_panel, rem, jb_next,
                    update.A22, ldw, ipiv_next, la_pnt, sub_next, s, 0, trace);
                pref_left_swapped = 0;

                if (!use_native && c2 > 0) {
                    saved_bt = mxp_kmp_enter_zero_blocktime();
                }
                if (pref_pinfo == 0) {
                    for (int p = 0; p < jb_next; ++p) {
                        ipiv[k_next + p] = (int)(k_next + (int)ipiv_next[p]);
                    }
                }
                if (pref_pinfo == 0 && k > 0) {
                    pref_pinfo = mxp_dlaswp_cols(NULL, la_panel_plan, 1, 0, k, Aw, ldw,
                                                k_next + 1, k_next + jb_next, ipiv);
                    if (pref_pinfo == 0) pref_left_swapped = k;
                } else if (!use_native && c2 > 0 && saved_bt) {
#if OZAKI_MXP_USE_OPENMP
                    #pragma omp parallel num_threads(la_pnt)
                    { (void)0; }
#endif
                }

                const double panel_end = now_ms();
                (void)pthread_join(la_th, NULL);
                trace->overlap_ms += fmax(0.0,
                    fmin(panel_end, la_args.start_ms + la_args.wall_ms) - fmax(panel_start, la_args.start_ms));
                double t_ov = now_ms() - t_ov0;
                if (la_args.rc == OZAKI_ERR_WORKSPACE) { ret_info = OZAKI_ERR_WORKSPACE; break; }
                if (use_native) {
                    int grc = ozaki_numa_get_plans_internal(ctx, 1, &update.plan0, &update.plan1);
                    if (grc != 0 || !update.plan0) {
                        ret_info = (grc == OZAKI_ERR_WORKSPACE) ? OZAKI_ERR_WORKSPACE : -1;
                        break;
                    }
                }
                if (la_args.rc != 0) {
                    double tfb0 = now_ms();
                    if (mxp_lu_fallback(&update, jb_next, c1, la_args.rc) != 0) { ret_info = -1; break; }
                    if (record_profile) info_out->trailing_ms += now_ms() - tfb0;
                }
                if (record_profile) {
                    double t_c1 = la_args.wall_ms;
                    if (t_c1 > t_ov) t_c1 = t_ov;
                    info_out->trailing_ms += t_c1;
                    info_out->panel_ms    += (t_ov - t_c1);
                }

                have_prefactored = 1;

                /* 4. Run Chunk 2 (c2 cols) on ALL cores (reusing prepacked L21 when valid!) */
                if (c2 > 0 && pref_pinfo == 0) {
                    double tc2_0 = now_ms();
                    const int first = jb_next + c1;
                    int c2_rc = mxp_lu_amx_update(&update, first, c2, pp_ok);
                    if (c2_rc == OZAKI_ERR_WORKSPACE) { ret_info = OZAKI_ERR_WORKSPACE; break; }
                    if (c2_rc != 0 && mxp_lu_fallback(&update, first, c2, c2_rc) != 0) { ret_info = -1; break; }
                    if (record_profile) info_out->trailing_ms += now_ms() - tc2_0;
                }

                mxp_kmp_restore_blocktime(&saved_bt);
                continue;
            }
        }

        /* A failed worker launch leaves only the columns after the next panel to update.
         * Like the regular synchronous path, recompute without using the packed operand. */
        t0 = now_ms();
        const int first = can_lookahead ? jb_next : 0;
        const int cols = rem - first;
        int u_rc = -1;
        if (will_use_oz) {
            if (bcap.want_pin && !can_lookahead) {
                ozaki_workspace_t ws = { .mode = bcap.mode, .max_bytes = bcap.max_bytes };
                u_rc = mxp_lu_amx_update_ex(&update, first, cols, 0, &ws);
                if (u_rc == 0) mxp_bounded_cap_pin(ctx, &bcap, ws.m_tile, ws.n_tile, cols, rem, 0);
            } else {
                u_rc = mxp_lu_amx_update(&update, first, cols, 0);
            }
        }
        mxp_kmp_restore_blocktime(&saved_bt);
        if (u_rc == OZAKI_ERR_WORKSPACE) { ret_info = OZAKI_ERR_WORKSPACE; break; }
        int used_oz = will_use_oz && u_rc == 0;
        if (!used_oz && mxp_lu_fallback(&update, first, cols, u_rc) != 0) { ret_info = -1; break; }
        if (record_profile) info_out->trailing_ms += now_ms() - t0;
    }
    mxp_kmp_restore_blocktime(&saved_bt);
    mxp_bounded_cap_end(ctx, &bcap);

    if (la_panel_plan) mxp_la_panel_plan_release(la_panel_plan, la_pnt, la_panel_cpus);
    free(ipiv_next);
    free(ipiv_panel);
    return ret_info;
}

static int ozaki_factor_chol_f64(ozaki_blas_ctx_t *ctx, int N, double *Aw, int ldw,
                                 int nb, int s, int nthreads, int use_native,
                                 int record_profile, ozaki_mxp_info_t *info_out,
                                 ozaki_mxp_stage_trace_t *trace) {
    if (ldw < N) ldw = N;
    /* Preserve N=2048 s=6 Suite 5 escalation (1536); at 4K use 2048 (S2) / 3072 (S3); >=8K use 3072 */
    const int def_min_strip = (N >= 8192 || (N >= 4096 && s >= 14)) ? 3072
                            : ((N >= 4096) ? 2048 : 1536);
    const int min_ozaki_strip = mxp_env_int("OZAKI_MXP_CHOL_MIN_REM", def_min_strip);
    const char *chol_base_env = getenv("OZAKI_MXP_CHOL_TRSM_BASE");
    const int chol_base_set = (chol_base_env && *chol_base_env);
    const int chol_base_val = chol_base_set ? mxp_env_int("OZAKI_MXP_CHOL_TRSM_BASE", 0) : -1;
    const int trsm_min_rem = mxp_env_int("OZAKI_MXP_CHOL_TRSM_MIN_REM", 8192);
    int chol_split_min_rem = mxp_env_int("OZAKI_MXP_CHOL_SPLIT_REM", 8192);
    if (chol_split_min_rem < 512) chol_split_min_rem = 512;
    const int chol_rec_panel = mxp_env_int("OZAKI_MXP_CHOL_REC_PANEL", (nb >= 3072) ? 1 : 0);
    int trsm_base_nt = mxp_env_pos_int("OZAKI_MXP_TRSM_BASE_NT");
    if (trsm_base_nt > nthreads) trsm_base_nt = nthreads;

    int ret_info = 0;
    mxp_bounded_cap_t bcap = mxp_bounded_cap_begin(ctx);

    for (int k = 0; k < N; k += nb) {
        int jb = (k + nb <= N) ? nb : (N - k);
        int rem = N - (k + jb);
        ozaki_amx_plan_t *plan0 = NULL, *plan1 = NULL;
        if (use_native && ctx) {
            int grc = ozaki_numa_get_plans_internal(ctx, 1, &plan0, &plan1);
            if (grc != 0 || !plan0) {
                ret_info = (grc == OZAKI_ERR_WORKSPACE) ? OZAKI_ERR_WORKSPACE : -1;
                break;
            }
        }

        double t0 = now_ms();
        int pinfo = -1;
        if (use_native) {
            trace->native_panels++;
            pinfo = ozaki_native_panel_dpotrf(ctx, plan0, plan1, jb,
                                              Aw + (size_t)k * (size_t)ldw + (size_t)k, ldw,
                                              s, chol_rec_panel);
            if (pinfo == 0 && ctx) {
                int grc = ozaki_numa_get_plans_internal(ctx, 1, &plan0, &plan1);
                if (grc != 0 || !plan0) pinfo = (grc == OZAKI_ERR_WORKSPACE) ? OZAKI_ERR_WORKSPACE : -1;
            }
#if OZAKI_MXP_ENABLE_MKL
        } else {
            trace->lapack_panels++;
            mxp_record_tier3_mkl();
            const char uplo_l = 'L';
            int jp = jb, m_pinfo = 0;
            int cap_panel = (jb <= 1024 && nthreads > 24);
            int prev_nt = 0;
            if (cap_panel) {
                int pcap = (jb <= 512) ? 16 : 24;
                prev_nt = mkl_set_num_threads_local(pcap);
            }
            dpotrf_(&uplo_l, &jp, Aw + (size_t)k * (size_t)ldw + (size_t)k, &ldw, &m_pinfo);
            if (cap_panel) (void)mkl_set_num_threads_local(prev_nt);
            pinfo = (int)m_pinfo;
#endif
        }
        if (record_profile) info_out->panel_ms += now_ms() - t0;
        if (pinfo < 0) {
            ret_info = pinfo;
            break;
        }
        if (pinfo > 0) {
            ret_info = k + pinfo;
            break;
        }

        if (rem <= 0) break;

        int eff_trsm_base = chol_base_set ? chol_base_val : ((jb >= 4096) ? 1024 : 0);
        int will_use_oz = (ctx != NULL && rem >= min_ozaki_strip && jb >= 256);
        int trsm_use_oz = (ctx != NULL && eff_trsm_base > 0 &&
                           jb > eff_trsm_base && jb >= 768 && rem >= trsm_min_rem);
        int saved_bt = 0;
        if (!use_native && (will_use_oz || trsm_use_oz)) {
            saved_bt = mxp_kmp_enter_zero_blocktime();
        }

        t0 = now_ms();
        int trsm_rc = ozaki_dtrsm_right_lower_trans(
            trsm_use_oz ? ctx : NULL, plan0, plan1, use_native,
            rem, jb,
            Aw + (size_t)k * (size_t)ldw + (size_t)k, ldw,
            Aw + (size_t)k * (size_t)ldw + (size_t)(k + jb), ldw,
            s, eff_trsm_base, trsm_min_rem, trsm_base_nt, chol_split_min_rem);
        if (trsm_rc != 0) {
            mxp_kmp_restore_blocktime(&saved_bt);
            ret_info = trsm_rc;
            break;
        }
        if (ctx) {
            int grc = ozaki_numa_get_plans_internal(ctx, 1, &plan0, &plan1);
            if (grc == OZAKI_ERR_WORKSPACE || (use_native && (grc != 0 || !plan0))) {
                mxp_kmp_restore_blocktime(&saved_bt);
                ret_info = (grc == OZAKI_ERR_WORKSPACE) ? OZAKI_ERR_WORKSPACE : -1;
                break;
            }
        }
        if (record_profile) info_out->trsm_ms += now_ms() - t0;

        t0 = now_ms();
        int used_oz = 0;
        if (will_use_oz) {
            int orc;
            if (bcap.want_pin) {
                ozaki_workspace_t ws = { .mode = bcap.mode, .max_bytes = bcap.max_bytes };
                orc = ozaki_numa_dsyrk_lower_workspace(
                    ctx, rem, jb, -1.0,
                    Aw + (size_t)k * (size_t)ldw + (size_t)(k + jb), ldw,
                    1.0,
                    Aw + (size_t)(k + jb) * (size_t)ldw + (size_t)(k + jb), ldw,
                    s, &ws, NULL);
                if (orc == 0) mxp_bounded_cap_pin(ctx, &bcap, ws.m_tile, ws.n_tile, rem, rem, 1);
            } else {
                orc = ozaki_numa_dsyrk_lower(
                    ctx, rem, jb, -1.0,
                    Aw + (size_t)k * (size_t)ldw + (size_t)(k + jb), ldw,
                    1.0,
                    Aw + (size_t)(k + jb) * (size_t)ldw + (size_t)(k + jb), ldw,
                    s, NULL);
            }
            if (orc == OZAKI_ERR_WORKSPACE) {
                mxp_kmp_restore_blocktime(&saved_bt);
                ret_info = OZAKI_ERR_WORKSPACE;
                break;
            }
            if (ctx) {
                int grc = ozaki_numa_get_plans_internal(ctx, 1, &plan0, &plan1);
                if (grc == OZAKI_ERR_WORKSPACE || (use_native && orc != 0 && (grc != 0 || !plan0))) {
                    mxp_kmp_restore_blocktime(&saved_bt);
                    ret_info = (grc == OZAKI_ERR_WORKSPACE) ? OZAKI_ERR_WORKSPACE : -1;
                    break;
                }
            }
            if (orc == 0) used_oz = 1;
        }
        mxp_kmp_restore_blocktime(&saved_bt);

        if (!used_oz) {
            if (use_native) {
                if (!plan0 || ozaki_avx512_dsyrk_lower_dual(
                    plan0, plan1, OZAKI_NO_TRANS,
                    (size_t)rem, (size_t)jb, -1.0,
                    Aw + (size_t)k * (size_t)ldw + (size_t)(k + jb), (size_t)ldw,
                    1.0, Aw + (size_t)(k + jb) * (size_t)ldw + (size_t)(k + jb), (size_t)ldw) != 0) {
                    ret_info = -1;
                    break;
                }
#if OZAKI_MXP_ENABLE_MKL
            } else {
                mxp_record_tier3_mkl();
                cblas_dsyrk(CblasColMajor, CblasLower, CblasNoTrans,
                            rem, jb, -1.0,
                            Aw + (size_t)k * (size_t)ldw + (size_t)(k + jb), ldw,
                            1.0, Aw + (size_t)(k + jb) * (size_t)ldw + (size_t)(k + jb), ldw);
#endif
            }
        }
        if (record_profile) info_out->trailing_ms += now_ms() - t0;
    }

    mxp_bounded_cap_end(ctx, &bcap);
    return ret_info;
}
