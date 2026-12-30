/* ============================================================================
 * Independent Per-Core Private Accelerator Batched DGEMM
 * Each core executes complete matrices entirely inside its private L1/L2!
 * ============================================================================ */

typedef struct {
    int batch, M, N, K, Mp, Np, Kp, K_tiles, s;
    int mc, nc, kc, stream_b;
    const ozaki_amx_moduli_t *tbl;
    const double *A_batch;
    const double *B_batch;
    double *C_batch;
} ozaki_batched_ctx_t;

/* Batched DGEMM has always normalized every column before summing its
 * squares, including short tails. Preserve this FMA order independently
 * of the ordinary scale scan, which only normalizes extreme columns. */
static int batch_scale_panel(ozaki_amx_plan_t *plan, const pack_b_ctx_t *b,
                             int j0, uint8_t fast[32]) {
    for (int j = j0; j < j0 + 32; j += 8) {
        const int count = b->N - j;
        if (count <= 0) {
            memset(b->nu + j, 0, 8 * sizeof(*b->nu));
            continue;
        }
        const __mmask8 mask = count >= 8 ? 0xff : (__mmask8)((1u << count) - 1u);
        __m512d max = _mm512_setzero_pd();
        __mmask8 nf = 0;
        for (int k = 0; k < b->K; ++k) {
            __m512d x = _mm512_maskz_loadu_pd(mask, b->B + (size_t)k * b->ldb + j);
            nf |= _mm512_fpclass_pd_mask(x, 0x99);
            max = _mm512_max_pd(max, _mm512_abs_pd(x));
        }
        if (nf) {
            atomic_store_explicit(&plan->err_flag, -1, memory_order_relaxed);
            return -1;
        }
        __mmask8 nz = _mm512_cmp_pd_mask(max, _mm512_setzero_pd(), _CMP_GT_OQ);
        __m512d ss = _mm512_setzero_pd();
        for (int k = 0; k < b->K; ++k) {
            __m512d x = _mm512_maskz_loadu_pd(mask, b->B + (size_t)k * b->ldb + j);
            __m512d r = _mm512_maskz_div_pd(nz, x, max);
            ss = _mm512_fmadd_pd(r, r, ss);
        }
        double am[8], sum[8];
        _mm512_storeu_pd(am, max);
        _mm512_storeu_pd(sum, ss);
        for (int i = 0; i < 8; ++i) {
            int shift = 0, exponent = 0;
            if (am[i] != 0.0) {
                double norm = log2(am[i]) + 0.5 * log2(sum[i]);
                shift = (int)floor(0.5 * b->tbl->log2_budget - norm);
                (void)frexp(am[i], &exponent);
            }
            b->nu[j + i] = shift;
            fast[j - j0 + i] = (int64_t)exponent + shift <= 63;
        }
    }
    return 0;
}

static void task_batched_per_core(ozaki_amx_plan_t *plan, int tid, void *raw_ctx) {
    const ozaki_batched_ctx_t *ctx = raw_ctx;
    const int M = ctx->M, N = ctx->N, K = ctx->K, s = ctx->s;
    const int Mp = ctx->Mp, Np = ctx->Np, Kp = ctx->Kp;
    const int kt = ctx->K_tiles, kc = compute_kc_eff(ctx->kc, Kp) / 64;
    const int mm = 1 + (Mp - 1) / ctx->mc, nn = 1 + (Np - 1) / ctx->nc;
    int8_t *a = plan->a_pack + (size_t)tid * s * Mp * Kp;
    int8_t *b = plan->b_pack + (size_t)tid * s * Np * Kp;
    int32_t *mu = plan->mu + (size_t)tid * Mp, *nu = plan->nu + (size_t)tid * Np;
    double *scratch = &plan_active_worker(plan, tid)->scratch.b_blk_buf[0][0];
    _Alignas(64) union {
        int8_t a[OZAKI_MAX_MODULI][576];
        int8_t b[ENCODE_STRIP_S][1088];
    } work;

    pack_a_ctx_t pa = {M, K, Mp, Kp, kt, kc, s, K, NULL, a, mu, NULL, ctx->tbl, 0, 0, 0};
    pack_b_ctx_t pb = {K, N, Kp, Np, kt, kc, s, N, 0, Np, 0, N,
                       NULL, b, NULL, nu, NULL, ctx->tbl, 0};
    ozaki_gemm_ctx_t gemm = {
        .M = M, .N = N, .K = K, .Mp = Mp, .Np = Np, .Kp = Kp, .K_tiles = kt,
        .s = s, .ldc = N, .mc = ctx->mc, .nc = ctx->nc, .kc = ctx->kc,
        .stream_b = ctx->stream_b, .m_macros = mm, .n_macros = nn, .total_macros = (size_t)mm * nn,
        .alpha = 1.0, .tbl = ctx->tbl, .a_pack = a, .b_pack = b, .mu = mu, .nu = nu
    };
    for (;;) {
        size_t item = atomic_fetch_add_explicit(&plan->next_item, 1u, memory_order_relaxed);
        if (item >= (size_t)ctx->batch || atomic_load_explicit(&plan->err_flag, memory_order_relaxed)) break;
        pa.A = ctx->A_batch + item * M * K;
        pb.B = ctx->B_batch + item * K * N;
        gemm.C = ctx->C_batch + item * M * N;
        for (int mp = 0; mp < Mp / 32; ++mp) {
            if (encode_pack_a_panel(plan, &pa, mp, 0, false, _mm512_setzero_si512(), work.a)) return;
        }
        for (int np = 0; np < Np / 32; ++np) {
            uint8_t fast[32];
            if (batch_scale_panel(plan, &pb, np * 32, fast) ||
                encode_pack_b_blk(plan, &pb, np, 32, fast, false, _mm512_setzero_si512(),
                                  vnni4_permutation(), work.b, scratch)) return;
        }
        run_macro_jobs(plan, tid, &gemm, true);
    }
}

int ozaki_amx_dgemm_batched(ozaki_amx_plan_t *plan, int batch, int M, int N, int K,
                            const double *A_batch, const double *B_batch, double *C_batch,
                            int s, const ozaki_amx_config_t *cfg_in, ozaki_amx_profile_t *prof) {
    if (!plan || !A_batch || !B_batch || !C_batch || batch <= 0 || M <= 0 || N <= 0 || K <= 0) {
        return -1;
    }
    const ozaki_amx_moduli_t *tbl = plan_get_table(plan, s);
    if (!tbl) return -1;

    int Mp = round_up_i(M, 32);
    int Np = round_up_i(N, 32);
    int Kp = round_up_i(K, 64);
    size_t per_worker_a = (size_t)s * (size_t)Mp * (size_t)Kp;
    size_t per_worker_b = (size_t)s * (size_t)Np * (size_t)Kp;
    size_t per_worker_mu = (size_t)Mp * sizeof(int32_t);
    size_t per_worker_nu = (size_t)Np * sizeof(int32_t);
    const size_t active_nt = (size_t)plan_active_nthreads(plan);
    if (active_nt * per_worker_a > plan->a_pack_bytes ||
        active_nt * per_worker_b > plan->b_pack_bytes ||
        active_nt * per_worker_mu > plan->mu_bytes ||
        active_nt * per_worker_nu > plan->nu_bytes) {
        return -1;
    }

    ozaki_amx_config_t cfg = private_macro(plan, ozaki_normalize_cfg(cfg_in), s);
    ozaki_batched_ctx_t ctx = {
        batch, M, N, K, Mp, Np, Kp, Kp / 64, s,
        cfg.mc, cfg.nc, cfg.kc, cfg.stream_b,
        tbl, A_batch, B_batch, C_batch
    };
    double t0 = now_ms();
    plan_run_parallel(plan, task_batched_per_core, &ctx);
    double t1 = now_ms();
    if (prof) {
        memset(prof, 0, sizeof(*prof));
        prof->total_ms = t1 - t0;
    }
    return atomic_load_explicit(&plan->err_flag, memory_order_relaxed);
}
