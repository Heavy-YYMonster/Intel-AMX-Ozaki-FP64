/* ============================================================================
 * 6. Dual-Socket Zero-Duplicate B Collaboration & Prepacked Execution
 * ============================================================================ */

typedef struct {
    ozaki_amx_plan_t *plan;
    int is_a;
    ozaki_trans_t trans;
    int K, N, j_start, j_end;
    const double *mat;
    int ld, s;
    int32_t *shift_out;
    uint8_t *fast_out;
    int rc;
} s1_scale_args_t;

static void s1_scale_thunk(void *raw) {
    s1_scale_args_t *a = (s1_scale_args_t *)raw;
    a->rc = ozaki_amx_scale_range_internal(a->plan, a->is_a, a->trans, a->K, a->N,
                                           a->j_start, a->j_end, a->mat, a->ld, a->s,
                                           a->shift_out, a->fast_out);
}

typedef struct {
    ozaki_amx_plan_t *plan;
    ozaki_trans_t trans_b;
    int K, N, j_start, j_end;
    const double *B;
    int ldb, s;
    const ozaki_amx_config_t *cfg;
    const int32_t *nu_in;
    const uint8_t *cf_in;
    int8_t *peer_b_pack;
    int full_mode;
    int rc;
} s1_prepack_args_t;

static void s1_prepack_thunk(void *raw) {
    s1_prepack_args_t *a = (s1_prepack_args_t *)raw;
    if (a->full_mode) {
        a->rc = ozaki_amx_prepack_b_ex(a->plan, a->trans_b, a->K, a->N,
                                       a->B, a->ldb, a->s, a->cfg, a->nu_in, a->cf_in);
    } else {
        a->rc = ozaki_amx_prepack_b_cols_dual_ex(a->plan, a->trans_b, a->K, a->N,
                                                 a->j_start, a->j_end,
                                                 a->B, a->ldb, a->s, a->cfg,
                                                 a->nu_in, a->cf_in, a->peer_b_pack);
    }
}

typedef struct {
    copy_pool_t *pool;
    bpack_copy_job_t job;
} s1_copy_args_t;

static void s1_copy_thunk(void *raw) {
    s1_copy_args_t *a = (s1_copy_args_t *)raw;
    copy_pool_run(a->pool, &a->job);
}

typedef struct {
    _Atomic int arrived;
    _Atomic int err_or;
} dual_enca_sync_t;

static int dual_enca_handshake(void *ctx_raw, int local_err) {
    dual_enca_sync_t *sync = (dual_enca_sync_t *)ctx_raw;
    if (local_err == -1) {
        atomic_fetch_or_explicit(&sync->err_or, 1, memory_order_acq_rel);
    } else if (local_err != 0) {
        atomic_fetch_or_explicit(&sync->err_or, 2, memory_order_acq_rel);
    }
    int prev = atomic_fetch_add_explicit(&sync->arrived, 1, memory_order_acq_rel);
    if (prev == 0) {
        while (atomic_load_explicit(&sync->arrived, memory_order_acquire) < 2) {
            _mm_pause();
        }
    }
    int bits = atomic_load_explicit(&sync->err_or, memory_order_acquire);
    return (bits & 1) ? -1 : ((bits & 2) ? OZAKI_AMX_ERR_ILLCOND : 0);
}

typedef struct {
    ozaki_amx_plan_t *plan;
    ozaki_trans_t trans_a;
    int M, N, K;
    double alpha;
    const double *A;
    int lda;
    double beta;
    double *C;
    int ldc;
    int s;
    ozaki_amx_config_t cfg;
    int crt_pipe_mode;
    int ml3;
    int flags;
    int slab_flags;
    ozaki_amx_post_enca_fn_t post_enca_fn;
    void *post_enca_ctx;
    ozaki_amx_profile_t prof;
    int rc;
} gemm_prepacked_args_t;

static void gemm_prepacked_thunk(void *raw) {
    gemm_prepacked_args_t *a = (gemm_prepacked_args_t *)raw;
    if (a->slab_flags) {
        a->rc = ozaki_amx_dgemm_slab_internal(
            a->plan, a->trans_a, a->M, a->N, a->K, a->alpha, a->A, a->lda,
            a->beta, a->C, a->ldc, a->s, &a->cfg, a->ml3, a->flags, a->slab_flags, &a->prof);
        return;
    }
    a->rc = a->A
        ? ozaki_amx_dgemm_prepacked_b_sync_ex(
            a->plan, a->trans_a, a->M, a->N, a->K, a->alpha, a->A, a->lda,
            a->beta, a->C, a->ldc, a->s, &a->cfg, a->crt_pipe_mode, a->ml3,
            a->flags, a->post_enca_fn, a->post_enca_ctx, &a->prof)
        : ozaki_amx_dgemm_prepacked_ab_ex(
            a->plan, a->M, a->N, a->K, a->alpha, a->beta, a->C, a->ldc, a->s,
            &a->cfg, a->crt_pipe_mode, a->ml3, a->flags, &a->prof);
}

static void maybe_print_verbose_cfg(ozaki_blas_ctx_t *ctx, int M, int N, int K, int s_eff,
                                    const ozaki_amx_config_t *cfg, int ml3, int flags, int crt_pipe) {
    int has = 0;
    int verb = ozaki_parse_env_int("OZAKI_VERBOSE", 0, &has);
    if (!has || !verb) return;
    int db_code = (ctx->dual_b_mode == OZAKI_DUAL_B_DUP) ? 0 : (1 + ctx->dual_b_split_variant);
    if (ctx->verbose_printed &&
        ctx->last_v_m == M && ctx->last_v_n == N && ctx->last_v_k == K && ctx->last_v_s == s_eff &&
        ctx->last_v_mc == cfg->mc && ctx->last_v_nc == cfg->nc && ctx->last_v_kc == cfg->kc &&
        ctx->last_v_ml3 == ml3 && ctx->last_v_flags == flags &&
        ctx->last_v_crt == crt_pipe && ctx->last_v_db == db_code) {
        return;
    }
    ctx->verbose_printed = 1;
    ctx->last_v_m = M; ctx->last_v_n = N; ctx->last_v_k = K; ctx->last_v_s = s_eff;
    ctx->last_v_mc = cfg->mc; ctx->last_v_nc = cfg->nc; ctx->last_v_kc = cfg->kc;
    ctx->last_v_ml3 = ml3; ctx->last_v_flags = flags;
    ctx->last_v_crt = crt_pipe; ctx->last_v_db = db_code;

    int l3_kb = (flags & 1024) ? 1 : 0;
    int kb_bar = (flags >> 11) & 3;
    int t_bar = (flags & 256) ? 0 : 1;
    int sb_ord = (flags & 16384) ? 1 : 0;
    int pf2 = (flags >> 15) & 3;
    int sb_m = (l3_kb && ml3 > 0) ? ((int)((unsigned)ml3 & 0xFFFFu) * 32) : 0;
    int sb_n = (l3_kb && ml3 > 0) ? ((int)(((unsigned)ml3 >> 16) & 0x7FFFu) * 32) : 0;
    int encb_sp = (ctx->num_sockets == 2 && ctx->dual_b_mode == OZAKI_DUAL_B_SPLIT &&
                   ctx->dual_b_split_variant == 2)
        ? resolve_env_encb_split(ctx->nt0) : 0;
    printf("# OZAKI_CFG M=%d N=%d K=%d s=%d sockets=%d nt=%d+%d cfg=%dx%dx%d sb=%d "
           "ml3=%d flags=%d pm_cap=%d mr=%d t_bar=%d l3_kb=%d kb_bar=%d sb_ord=%d pf2=%d sb_l3=%dx%d "
           "dual_b=%s scaleb_dual=%d encb_split=%d copy_thr=%d crt_pipe=%d\n",
           M, N, K, s_eff, ctx->num_sockets, ctx->nt0, ctx->nt1,
           cfg->mc, cfg->nc, cfg->kc, cfg->stream_b, ml3, flags,
           (flags >> 4) & 0xF, (flags & 512) ? 1 : 0, t_bar, l3_kb, kb_bar, sb_ord, pf2, sb_m, sb_n,
           dual_b_desc_str(ctx->dual_b_mode, ctx->dual_b_split_variant),
           resolve_env_scaleb_dual(), encb_sp,
           (ctx->num_sockets == 2) ? ctx->copy0.nthreads : 0,
           crt_pipe);
    fflush(stdout);
}

static void pad_b_stats(int32_t *nu, uint8_t *cf, int n, int np) {
    if (np > n) {
        memset(nu + n, 0, (size_t)(np - n) * sizeof(*nu));
        memset(cf + n, 1, (size_t)(np - n) * sizeof(*cf));
    }
}

/* Both split scale and concurrent A/B encode produce disjoint metadata. */
static void exchange_b_stats(int32_t *nu0, uint8_t *cf0, int32_t *nu1, uint8_t *cf1,
                             int split, int n, int np) {
    size_t hi = (size_t)(n - split), lo = (size_t)split;
    memcpy(nu0 + split, nu1 + split, hi * sizeof(*nu0));
    memcpy(cf0 + split, cf1 + split, hi * sizeof(*cf0));
    memcpy(nu1, nu0, lo * sizeof(*nu1));
    memcpy(cf1, cf0, lo * sizeof(*cf1));
    pad_b_stats(nu0, cf0, n, np);
    pad_b_stats(nu1, cf1, n, np);
}

static void copy_b_panels(ozaki_blas_ctx_t *ctx, int8_t *bp0, int8_t *bp1, int Np, int Kp,
                          int np_half, int s_eff, const ozaki_amx_config_t *cfg_b) {
    int K_tiles = Kp / 64;
    int kc_eff = (cfg_b->kc <= 0 || cfg_b->kc >= Kp) ? Kp : cfg_b->kc;
    if (kc_eff > 65536) kc_eff = 65536;
    int kc_tiles = kc_eff / 64;
    int num_kb_blocks = (K_tiles + kc_tiles - 1) / kc_tiles;
    int use_nt = 1; /* Always use NT stores across sockets to prevent LLC pollution before AMX+Mod */
    int total_slabs = s_eff * num_kb_blocks;
    int max_cp = (ctx->copy0.nthreads > ctx->copy1.nthreads)
        ? ctx->copy0.nthreads : ctx->copy1.nthreads;
    int sub_chunks = 1;
    if (total_slabs < max_cp) sub_chunks = 8;
    else if (total_slabs < max_cp * 2) sub_chunks = 4;
    else if (total_slabs < max_cp * 4) sub_chunks = 2;
    /* Push assigns each transfer to the source socket, pull to its peer. */
    int push = ctx->dual_b_split_variant == 1;
    bpack_copy_job_t lo = {bp1, bp0, s_eff, Np, Kp, kc_tiles, K_tiles, num_kb_blocks,
                           0, np_half, sub_chunks, use_nt};
    bpack_copy_job_t hi = {bp0, bp1, s_eff, Np, Kp, kc_tiles, K_tiles, num_kb_blocks,
                           np_half, Np / 32, sub_chunks, use_nt};
    s1_copy_args_t c1 = {&ctx->copy1, push ? hi : lo};
    s1_coord_launch(&ctx->s1_coord, s1_copy_thunk, &c1);
    copy_pool_run(&ctx->copy0, push ? &lo : &hi);
    s1_coord_wait(&ctx->s1_coord);
}

/*
 * Prepack B (K x N) into plan0 (and plan1 when use_dual != 0) using:
 *   1. Split-N 64c ScaleB across S0 [0, j_half) & S1 [j_half, N) (OZAKI_SCALEB_DUAL=1, default)
 *      + tiny (<= 80 KiB) nu[]/col_fast[] exchange (exact k=0..K-1 order -> 0 bit diffs),
 *      or S0-only ScaleB when OZAKI_SCALEB_DUAL=0
 *   2. EncB according to OZAKI_DUAL_B_MODE:
 *      - dup         : both sockets encode full B locally in parallel
 *      - split       : split-N EncB + pure NT bidirectional pull exchange
 *      - split_push  : split-N EncB + pure NT bidirectional push exchange (local read -> remote WC write)
 *      - split_fused : split-N EncB streaming L1d-hot tile_buf via NT stores to BOTH local & peer b_pack
 */
static int scale_b_plan_locked(ozaki_blas_ctx_t *ctx,
                               ozaki_amx_plan_t *single_plan,
                               ozaki_trans_t trans_b,
                               int K, int N,
                               const double *B, int ldb,
                               int s_eff, int use_dual,
                               double *out_scale_b_ms) {
    int Np = round_up_i(N, 32);
    if (!use_dual) {
        ozaki_amx_plan_t *p = single_plan ? single_plan : ctx->plan0;
        int32_t *nu = ozaki_amx_plan_nu_mut(p);
        uint8_t *cf = ozaki_amx_plan_col_fast_mut(p);
        if (!nu || !cf) return -1;
        double t_sb0 = now_ms();
        int rc = ozaki_amx_scale_range_internal(p, 0, trans_b, K, N, 0, N, B, ldb, s_eff, nu, cf);
        if (rc != 0) return rc;
        pad_b_stats(nu, cf, N, Np);
        if (out_scale_b_ms) *out_scale_b_ms = now_ms() - t_sb0;
        return 0;
    }

    int32_t *nu0 = ozaki_amx_plan_nu_mut(ctx->plan0);
    uint8_t *cf0 = ozaki_amx_plan_col_fast_mut(ctx->plan0);
    int32_t *nu1 = ozaki_amx_plan_nu_mut(ctx->plan1);
    uint8_t *cf1 = ozaki_amx_plan_col_fast_mut(ctx->plan1);
    if (!nu0 || !cf0 || !nu1 || !cf1) return -1;

    int nt0_eff = ozaki_amx_plan_active_nthreads(ctx->plan0);
    int nt1_eff = ozaki_amx_plan_active_nthreads(ctx->plan1);
    double t_sb0 = now_ms();
    int j_scale_half = b_scale_split(N, nt0_eff, nt1_eff);
    if (resolve_env_scaleb_dual() && j_scale_half > 0 && j_scale_half < N) {
        s1_scale_args_t sb1 = {
            ctx->plan1, 0, trans_b, K, N, j_scale_half, N, B, ldb, s_eff, nu1, cf1, 0
        };
        s1_coord_launch(&ctx->s1_coord, s1_scale_thunk, &sb1);
        int rc0 = ozaki_amx_scale_range_internal(ctx->plan0, 0, trans_b, K, N, 0, j_scale_half,
                                                 B, ldb, s_eff, nu0, cf0);
        s1_coord_wait(&ctx->s1_coord);
        if (rc0 != 0 || sb1.rc != 0) return combine_err_codes(rc0, sb1.rc);

        exchange_b_stats(nu0, cf0, nu1, cf1, j_scale_half, N, Np);
    } else {
        int rc = ozaki_amx_scale_range_internal(ctx->plan0, 0, trans_b, K, N, 0, N, B, ldb, s_eff, nu0, cf0);
        if (rc != 0) return rc;
        pad_b_stats(nu0, cf0, N, Np);
        memcpy(nu1, nu0, (size_t)Np * sizeof(int32_t));
        memcpy(cf1, cf0, (size_t)Np * sizeof(uint8_t));
    }
    if (out_scale_b_ms) *out_scale_b_ms = now_ms() - t_sb0;
    return 0;
}

static int encode_b_plan_locked(ozaki_blas_ctx_t *ctx,
                                ozaki_amx_plan_t *single_plan,
                                ozaki_trans_t trans_b,
                                int K, int N,
                                const double *B, int ldb,
                                int s_eff,
                                const ozaki_amx_config_t *cfg_b,
                                int use_dual,
                                double *out_enc_b_ms) {
    int Np = round_up_i(N, 32);
    int Kp = round_up_i(K, 64);
    int N_panels = Np / 32;

    if (!use_dual) {
        ozaki_amx_plan_t *p = single_plan ? single_plan : ctx->plan0;
        int32_t *nu = ozaki_amx_plan_nu_mut(p);
        uint8_t *cf = ozaki_amx_plan_col_fast_mut(p);
        if (!nu || !cf) return -1;
        double t_eb0 = now_ms();
        int rc = ozaki_amx_prepack_b_ex(p, trans_b, K, N, B, ldb, s_eff, cfg_b, nu, cf);
        if (out_enc_b_ms) *out_enc_b_ms = now_ms() - t_eb0;
        return rc;
    }

    int32_t *nu0 = ozaki_amx_plan_nu_mut(ctx->plan0);
    uint8_t *cf0 = ozaki_amx_plan_col_fast_mut(ctx->plan0);
    int32_t *nu1 = ozaki_amx_plan_nu_mut(ctx->plan1);
    uint8_t *cf1 = ozaki_amx_plan_col_fast_mut(ctx->plan1);
    int8_t *bp0 = ozaki_amx_plan_b_pack_mut(ctx->plan0);
    int8_t *bp1 = ozaki_amx_plan_b_pack_mut(ctx->plan1);
    if (!nu0 || !cf0 || !nu1 || !cf1 || !bp0 || !bp1) return -1;

    int nt0_eff = ozaki_amx_plan_active_nthreads(ctx->plan0);
    int nt1_eff = ozaki_amx_plan_active_nthreads(ctx->plan1);
    int is_subset = (ozaki_amx_plan_active_start_tid(ctx->plan0) > 0 || nt0_eff < ctx->nt0 ||
                     ozaki_amx_plan_active_start_tid(ctx->plan1) > 0 || nt1_eff < ctx->nt1);

    double t_eb0 = now_ms();
    int duplicate = ctx->dual_b_mode == OZAKI_DUAL_B_DUP;
    if (bp0 == bp1 && (duplicate || N_panels < 2 || ctx->dual_b_split_variant != 2)) return -1;
    if (!duplicate && N_panels < 2) {
        int rc = ozaki_amx_prepack_b_ex(ctx->plan0, trans_b, K, N, B, ldb, s_eff, cfg_b, nu0, cf0);
        if (rc) return rc;
        memcpy(bp1, bp0, (size_t)s_eff * Np * Kp);
    } else {
        /* Subsets cannot wake copy-pool workers outside the active windows. */
        int fused = !duplicate && (ctx->dual_b_split_variant == 2 || is_subset);
        int np_half = fused ? b_panel_split(N_panels, nt0_eff, nt1_eff) : N_panels / 2;
        int split = np_half * 32;
        s1_prepack_args_t a1 = {
            ctx->plan1, trans_b, K, N, duplicate ? 0 : split, Np, B, ldb, s_eff, cfg_b,
            nu1, cf1, fused && bp0 != bp1 ? bp0 : NULL, duplicate, 0
        };
        s1_coord_launch(&ctx->s1_coord, s1_prepack_thunk, &a1);
        int rc = duplicate
            ? ozaki_amx_prepack_b_ex(ctx->plan0, trans_b, K, N, B, ldb, s_eff, cfg_b, nu0, cf0)
            : ozaki_amx_prepack_b_cols_dual_ex(ctx->plan0, trans_b, K, N, 0, split, B, ldb,
                                               s_eff, cfg_b, nu0, cf0, fused && bp0 != bp1 ? bp1 : NULL);
        s1_coord_wait(&ctx->s1_coord);
        if (rc || a1.rc) return combine_err_codes(rc, a1.rc);
        if (!duplicate && !fused) copy_b_panels(ctx, bp0, bp1, Np, Kp, np_half, s_eff, cfg_b);
    }
    if (out_enc_b_ms) *out_enc_b_ms = now_ms() - t_eb0;
    return 0;
}

static int prepack_b_plan_locked(ozaki_blas_ctx_t *ctx,
                                 ozaki_amx_plan_t *single_plan,
                                 ozaki_trans_t trans_b,
                                 int K, int N,
                                 const double *B, int ldb,
                                 int s_eff,
                                 const ozaki_amx_config_t *cfg_b,
                                 int use_dual,
                                 double *out_scale_b_ms,
                                 double *out_enc_b_ms) {
    int rc = scale_b_plan_locked(ctx, single_plan, trans_b, K, N, B, ldb, s_eff,
                                 use_dual, out_scale_b_ms);
    if (rc) return rc;
    return encode_b_plan_locked(ctx, single_plan, trans_b, K, N, B, ldb, s_eff,
                                cfg_b, use_dual, out_enc_b_ms);
}

/* A stationary B can have less than a full 64-row tile per socket.
 * Clamp before choosing single-socket execution, including the last
 * 33..63 rows when plan0 only has room for 32. */
static int packed_row_split(const ozaki_blas_ctx_t *ctx, int m, int nt0, int nt1) {
    if (!nt1) return m;
    int a = compute_m_split(m, nt0, nt1);
    if (a > ctx->plan0_max_m) a = ctx->plan0_max_m;
    if (m - a > ctx->plan1_max_m) a = m - ctx->plan1_max_m;
    return a > 0 && a <= ctx->plan0_max_m ? a : -1;
}

static int scale_a_plan_locked(ozaki_blas_ctx_t *ctx,
                               ozaki_amx_plan_t *single_plan,
                               ozaki_trans_t trans_a,
                               int M, int K,
                               const double *A, int lda,
                               int s_eff, int use_dual,
                               double *out_scale_a_ms) {
    int nt0_eff = ozaki_amx_plan_active_nthreads(single_plan);
    int nt1_eff = use_dual ? ozaki_amx_plan_active_nthreads(ctx->plan1) : 0;
    int M0 = packed_row_split(ctx, M, nt0_eff, nt1_eff);
    if (M0 < 0) return -1;
    double t0 = now_ms();
    if (M0 >= M) {
        int rc = ozaki_amx_scale_range_internal(single_plan, 1, trans_a, K, M, 0, M,
                                                A, lda, s_eff, NULL, NULL);
        if (out_scale_a_ms) *out_scale_a_ms = now_ms() - t0;
        return rc;
    }
    int M1 = M - M0;
    s1_scale_args_t sa1 = {
        ctx->plan1, 1, trans_a, K, M1, 0, M1, a_rows(A, lda, trans_a, M0), lda, s_eff,
        NULL, NULL, 0
    };
    s1_coord_launch(&ctx->s1_coord, s1_scale_thunk, &sa1);
    int rc0 = ozaki_amx_scale_range_internal(ctx->plan0, 1, trans_a, K, M0, 0, M0,
                                             A, lda, s_eff, NULL, NULL);
    s1_coord_wait(&ctx->s1_coord);
    if (out_scale_a_ms) *out_scale_a_ms = now_ms() - t0;
    return (rc0 || sa1.rc) ? combine_err_codes(rc0, sa1.rc) : 0;
}

typedef struct {
    ozaki_amx_config_t cfg;
    int ml3, flags;
} gemm_tuning_t;

static gemm_tuning_t tune_gemm(ozaki_blas_ctx_t *ctx, int nt, int sockets,
                               int M, int N, int K, const ozaki_amx_config_t *override) {
    gemm_tuning_t t = { .ml3 = -1, .flags = 11 };
    ozaki_blas_select_tuning(nt, sockets, M, N, K, &t.cfg, &t.ml3, &t.flags);
    if (override) t.cfg = ozaki_normalize_cfg(override);
    apply_env_tuning_overrides(&t.cfg, &t.ml3, &t.flags, ctx->extra_flags, !override);
    return t;
}

static gemm_tuning_t select_tile_tuning(ozaki_blas_ctx_t *ctx, int nt, int sockets,
                                        int M, int N, int K,
                                        const ozaki_amx_config_t *cfg_override,
                                        int b_kc, const gemm_tuning_t *grid, int auto_bytes,
                                        size_t scratch_i32_tiles) {
    gemm_tuning_t t;
    if (grid) {
        t = *grid;
        t.cfg.kc = b_kc;
    } else if (auto_bytes && b_kc == 1024 &&
               ozaki_blas_select_byte_grid_internal(nt, M, N, K, ctx->extra_flags,
                                                    &t.cfg, &t.ml3, &t.flags)) {
        /* refine ml3 below using the executing plan's scratch capacity */
    } else {
        t = tune_gemm(ctx, nt, sockets, M, N, K, cfg_override);
        t.cfg.kc = b_kc;
    }
    if ((t.flags & OZAKI_BYTE_PARTIALS) && t.cfg.kc <= 1024 && t.ml3 > 0) {
        t.ml3 = ozaki_byte_l2_refine_ml3_l2(
            (M - 1) / 32 + 1, (N - 1) / 32 + 1, nt, t.flags, t.cfg.kc,
            scratch_i32_tiles, t.ml3, ozaki_amx_l2_kib(), NULL);
    }
    return t;
}

static int run_prepacked_tile_plan_locked(ozaki_blas_ctx_t *ctx,
                                          ozaki_amx_plan_t *single_plan,
                                          ozaki_trans_t trans_a,
                                          int M, int N, int K,
                                          double alpha, const double *A, int lda,
                                          double beta, double *C, int ldc,
                                          int s_eff,
                                          const ozaki_amx_config_t *cfg_override,
                                          int b_kc, int row1, const gemm_tuning_t *grid,
                                          int auto_bytes, int use_dual, int independent,
                                          int crt_pipe, int slab_flags,
                                          ozaki_amx_profile_t *out_prof) {
    int nt0_eff = ozaki_amx_plan_active_nthreads(single_plan);
    int nt1_eff = use_dual ? ozaki_amx_plan_active_nthreads(ctx->plan1) : 0;
    int M0 = packed_row_split(ctx, M, nt0_eff, nt1_eff);
    if (M0 < 0) return -1;
    if (M0 >= M) {
        gemm_tuning_t t = select_tile_tuning(ctx, nt0_eff, 1, M, N, K, cfg_override, b_kc, grid, auto_bytes,
                                             ozaki_amx_plan_scratch_tiles(single_plan));
        /* Independent socket calls do not hold ctx->lock or update the shared verbose cache. */
        if (!independent) maybe_print_verbose_cfg(ctx, M, N, K, s_eff, &t.cfg, t.ml3, t.flags, crt_pipe);
        if (slab_flags) return ozaki_amx_dgemm_slab_internal(single_plan, trans_a, M, N, K,
                                                             alpha, A, lda, beta, C, ldc, s_eff,
                                                             &t.cfg, t.ml3, t.flags, slab_flags, out_prof);
        if (!A) return ozaki_amx_dgemm_prepacked_ab_ex(single_plan, M, N, K, alpha, beta, C, ldc,
                                                     s_eff, &t.cfg, crt_pipe, t.ml3, t.flags, out_prof);
        return ozaki_amx_dgemm_prepacked_b_ex(single_plan, trans_a, M, N, K,
                                              alpha, A, lda, beta, C, ldc, s_eff,
                                              &t.cfg, crt_pipe, t.ml3, t.flags, out_prof);
    }
    int M1 = M - M0;

    gemm_tuning_t t0 = select_tile_tuning(ctx, nt0_eff, 2, M0, N, K, cfg_override, b_kc, grid, auto_bytes,
                                          ozaki_amx_plan_scratch_tiles(ctx->plan0));
    gemm_tuning_t t1 = select_tile_tuning(ctx, nt1_eff, 2, M1, N, K, cfg_override, b_kc, grid, auto_bytes,
                                          ozaki_amx_plan_scratch_tiles(ctx->plan1));
    maybe_print_verbose_cfg(ctx, M, N, K, s_eff, &t0.cfg, t0.ml3, t0.flags, crt_pipe);

    if (!row1) row1 = M0;
    dual_enca_sync_t enca_sync = {0};
    gemm_prepacked_args_t a1 = {
        .plan = ctx->plan1, .trans_a = trans_a, .M = M1, .N = N, .K = K,
        .alpha = alpha, .A = A ? a_rows(A, lda, trans_a, row1) : NULL, .lda = lda,
        .beta = beta, .C = C ? C + (size_t)row1 * ldc : NULL, .ldc = ldc, .s = s_eff,
        .cfg = t1.cfg, .crt_pipe_mode = crt_pipe, .ml3 = t1.ml3, .flags = t1.flags,
        .slab_flags = slab_flags,
        .post_enca_fn = slab_flags ? NULL : dual_enca_handshake, .post_enca_ctx = &enca_sync
    };
    gemm_prepacked_args_t a0 = a1;
    a0.plan = ctx->plan0;
    a0.M = M0;
    a0.A = A;
    a0.C = C;
    a0.cfg = t0.cfg;
    a0.ml3 = t0.ml3;
    a0.flags = t0.flags;

    double tw0 = now_ms();
    s1_coord_launch(&ctx->s1_coord, gemm_prepacked_thunk, &a1);
    gemm_prepacked_thunk(&a0);
    s1_coord_wait(&ctx->s1_coord);
    if (a0.rc || a1.rc) return combine_err_codes(a0.rc, a1.rc);

    if (out_prof) {
        memset(out_prof, 0, sizeof(*out_prof));
        out_prof->encode_pack_a_ms = fmax(a0.prof.encode_pack_a_ms, a1.prof.encode_pack_a_ms);
        out_prof->amx_gemm_mod_ms = fmax(a0.prof.amx_gemm_mod_ms, a1.prof.amx_gemm_mod_ms);
        out_prof->ifma_crt_ms = fmax(a0.prof.ifma_crt_ms, a1.prof.ifma_crt_ms);
        out_prof->total_ms = now_ms() - tw0;
    }
    return 0;
}

typedef struct {
    ozaki_amx_plan_t *plan;
    ozaki_trans_t trans_a;
    int M;
    const double *A;
    int lda;
    ozaki_trans_t trans_b;
    int K, N, j_start, j_end;
    const double *B;
    int ldb, s;
    const ozaki_amx_config_t *cfg;
    int k_b_workers, check_illcond;
    int8_t *peer_b_pack;
    ozaki_amx_profile_t prof;
    int rc;
} s1_prep_ab_args_t;

static void s1_prep_ab_thunk(void *raw) {
    s1_prep_ab_args_t *a = (s1_prep_ab_args_t *)raw;
    a->rc = ozaki_amx_prepack_b_and_enca_cols_dual_ex(
        a->plan, a->trans_a, a->M, a->A, a->lda,
        a->trans_b, a->K, a->N, a->j_start, a->j_end, a->B, a->ldb,
        a->s, a->cfg, a->k_b_workers, a->check_illcond, a->peer_b_pack, &a->prof);
}

/* Return 1 if the first tile must be prepared sequentially. No writes to C. */
static int try_pack_ab_locked(ozaki_blas_ctx_t *ctx, ozaki_trans_t trans_a, ozaki_trans_t trans_b,
                              int M, int N, int K, int row1, const double *A, int lda,
                              const double *B, int ldb, int s_eff, const ozaki_amx_config_t *cfg_b,
                              int check_illcond, ozaki_amx_profile_t *out_prof) {
    int nt0_eff = ozaki_amx_plan_active_nthreads(ctx->plan0);
    int nt1_eff = ozaki_amx_plan_active_nthreads(ctx->plan1);
    int M0 = compute_m_split(M, nt0_eff, nt1_eff);
    int M1 = M - M0;
    if (M0 <= 0 || M1 <= 0 || M0 > ctx->plan0_max_m || M1 > ctx->plan1_max_m) {
        return 1; /* fallback to sequential path cleanly */
    }

    int Np = ((N + 31) / 32) * 32;
    int N_panels = Np / 32;
    if (N_panels < 2) return 1;

    int kb0 = resolve_env_encb_split(nt0_eff);
    int kb1 = resolve_env_encb_split(nt1_eff);
    if (kb0 <= 0 || kb1 <= 0) return 1;

    int j_half = b_panel_split(N_panels, nt0_eff, nt1_eff) * 32;

    int8_t *bp0 = ozaki_amx_plan_b_pack_mut(ctx->plan0);
    int8_t *bp1 = ozaki_amx_plan_b_pack_mut(ctx->plan1);
    int32_t *nu0 = ozaki_amx_plan_nu_mut(ctx->plan0);
    uint8_t *cf0 = ozaki_amx_plan_col_fast_mut(ctx->plan0);
    int32_t *nu1 = ozaki_amx_plan_nu_mut(ctx->plan1);
    uint8_t *cf1 = ozaki_amx_plan_col_fast_mut(ctx->plan1);
    if (!bp0 || !bp1 || !nu0 || !cf0 || !nu1 || !cf1) return -1;

    s1_prep_ab_args_t prep1 = {
        .plan = ctx->plan1, .trans_a = trans_a, .M = M1, .A = a_rows(A, lda, trans_a, row1 ? row1 : M0), .lda = lda,
        .trans_b = trans_b, .K = K, .N = N, .j_start = j_half, .j_end = Np, .B = B, .ldb = ldb,
        .s = s_eff, .cfg = cfg_b, .k_b_workers = kb1, .check_illcond = check_illcond, .peer_b_pack = bp0 != bp1 ? bp0 : NULL
    };
    ozaki_amx_profile_t prep0_prof = {0};
    double tp0 = now_ms();
    s1_coord_launch(&ctx->s1_coord, s1_prep_ab_thunk, &prep1);
    int rc0 = ozaki_amx_prepack_b_and_enca_cols_dual_ex(
        ctx->plan0, trans_a, M0, A, lda, trans_b, K, N, 0, j_half, B, ldb,
        s_eff, cfg_b, kb0, check_illcond, bp0 != bp1 ? bp1 : NULL, out_prof ? &prep0_prof : NULL);
    s1_coord_wait(&ctx->s1_coord);
    double tp1 = now_ms();

    int err = combine_err_codes(rc0, prep1.rc);
    if (err != 0) return err;

    exchange_b_stats(nu0, cf0, nu1, cf1, j_half, N, Np);

    if (out_prof) {
        memset(out_prof, 0, sizeof(*out_prof));
        double prep_wall = tp1 - tp0;
        double sa_m = fmax(prep0_prof.scale_a_ms, prep1.prof.scale_a_ms);
        double ea_m = fmax(prep0_prof.encode_pack_a_ms, prep1.prof.encode_pack_a_ms);
        double sb_m = fmax(prep0_prof.scale_b_ms, prep1.prof.scale_b_ms);
        double eb_m = fmax(prep0_prof.encode_pack_b_ms, prep1.prof.encode_pack_b_ms);
        double sum_m = sa_m + ea_m + sb_m + eb_m;
        if (sum_m > 0.0) {
            double sc = prep_wall / sum_m;
            out_prof->scale_a_ms = sa_m * sc;
            out_prof->encode_pack_a_ms = ea_m * sc;
            out_prof->scale_b_ms = sb_m * sc;
            out_prof->encode_pack_b_ms = eb_m * sc;
        }
    }
    return 0;
}
