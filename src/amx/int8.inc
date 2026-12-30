/* ============================================================================
 * Raw INT8 AMX GEMM & Pack Helpers (Phase 0 Roofline & Epilogue Verification)
 * ============================================================================ */

void ozaki_amx_pack_i8_a(int M, int K, const int8_t *A, int lda, int8_t *A_pack) {
    int Mp = round_up_i(M, 32);
    int Kp = round_up_i(K, 64);
    int M_panels = Mp / 32;
    int K_tiles = Kp / 64;
    for (int mp = 0; mp < M_panels; ++mp) {
        for (int kb = 0; kb < K_tiles; ++kb) {
            int8_t *dst = A_pack + ((size_t)mp * (size_t)K_tiles + (size_t)kb) * 2048u;
            for (int r = 0; r < 32; ++r) {
                int i = mp * 32 + r;
                int8_t *row_dst = dst + (size_t)r * 64u;
                if (i >= M) {
                    memset(row_dst, 0, 64u);
                    continue;
                }
                for (int kl = 0; kl < 64; ++kl) {
                    int k = kb * 64 + kl;
                    row_dst[kl] = (k < K) ? A[(size_t)i * (size_t)lda + (size_t)k] : 0;
                }
            }
        }
    }
}

void ozaki_amx_pack_i8_b_vnni4(int K, int N, const int8_t *B, int ldb, int8_t *B_pack) {
    int Kp = round_up_i(K, 64);
    int Np = round_up_i(N, 32);
    int K_tiles = Kp / 64;
    int N_panels = Np / 32;
    for (int np = 0; np < N_panels; ++np) {
        for (int kb = 0; kb < K_tiles; ++kb) {
            int8_t *dst = B_pack + ((size_t)np * (size_t)K_tiles + (size_t)kb) * 2048u;
            for (int sn = 0; sn < 2; ++sn) {
                int8_t *sub_dst = dst + (size_t)sn * 1024u;
                for (int p = 0; p < 16; ++p) {
                    for (int jl = 0; jl < 16; ++jl) {
                        int j = np * 32 + sn * 16 + jl;
                        for (int q = 0; q < 4; ++q) {
                            int k = kb * 64 + p * 4 + q;
                            sub_dst[(size_t)p * 64u + (size_t)jl * 4u + (size_t)q] =
                                (k < K && j < N) ? B[(size_t)k * (size_t)ldb + (size_t)j] : 0;
                        }
                    }
                }
            }
        }
    }
}

typedef struct {
    int M, N, K, Mp, Np, Kp, K_tiles, ldc;
    int mc, nc, kc, stream_b;
    int m_macros, n_macros;
    size_t total_macros;
    const int8_t *A_pack;
    const int8_t *B_pack;
    int32_t *C_i32;
} raw_i8_ctx_t;

static void task_raw_i8_macro(ozaki_amx_plan_t *plan, int tid, void *raw_ctx) {
    raw_i8_ctx_t *ctx = (raw_i8_ctx_t *)raw_ctx;
    const int mc = ctx->mc;
    const int nc = ctx->nc;
    const int kp = ctx->Kp;
    const int kc = (ctx->kc <= 0 || ctx->kc >= kp) ? kp : ctx->kc;
    const int k_tiles_total = ctx->K_tiles;
    const int kc_tiles = kc / 64;
    const int stream_b = ctx->stream_b;

    ozaki_worker_scratch_t *scr = &plan_active_worker(plan, tid)->scratch;
    int32_t *c_i32_local = scr->c_i32_local;

    ozaki_tilecfg_t cfg;
    init_tilecfg_16x64(&cfg);
    _tile_loadconfig(&cfg);

    for (;;) {
        size_t job = atomic_fetch_add_explicit(&plan->next_item, 1u, memory_order_relaxed);
        if (job >= ctx->total_macros) break;

        int mm = (int)(job / ctx->n_macros);
        int nn = (int)(job % ctx->n_macros);
        int i0 = mm * mc;
        int j0 = nn * nc;
        int mp0 = i0 / 32;
        int np0 = j0 / 32;
        int m_eff = (ctx->M - i0 < mc) ? (ctx->M - i0) : mc;
        int n_eff = (ctx->N - j0 < nc) ? (ctx->N - j0) : nc;
        int m_sub_cnt = round_up_i(m_eff, 32) / 32;
        int n_sub_cnt = round_up_i(n_eff, 32) / 32;
        bool full_aligned = (m_eff == mc && n_eff == nc && ctx->ldc == ctx->N);

        for (int kb0 = 0; kb0 < k_tiles_total; kb0 += kc_tiles) {
            int k_rem = k_tiles_total - kb0;
            int cur_kt = (k_rem < kc_tiles) ? k_rem : kc_tiles;
            int is_first = (kb0 == 0);
            int is_last = (kb0 + cur_kt == k_tiles_total);

            for (int ms = 0; ms < m_sub_cnt; ++ms) {
                int i_sub = ms * 32;
                const int8_t *ap = ctx->A_pack + ((size_t)(mp0 + ms) * (size_t)k_tiles_total + (size_t)kb0) * 2048u;

                for (int ns = 0; ns < n_sub_cnt; ++ns) {
                    int j_sub = ns * 32;
                    const int8_t *bp = ctx->B_pack + ((size_t)(np0 + ns) * (size_t)k_tiles_total + (size_t)kb0) * 2048u;
                    int32_t *c_panel = c_i32_local + ((size_t)ms * (size_t)n_sub_cnt + (size_t)ns) * 1024u;

                    amx_micro_2x2_compute(ap, bp, cur_kt, !is_first, stream_b,
                                          c_panel, 32 * (int)sizeof(int32_t));
                    if (!is_last) {
                        amx_store_2x2(c_panel, 32 * (int)sizeof(int32_t));
                    } else if (full_aligned || (i_sub + 32 <= m_eff && j_sub + 32 <= n_eff)) {
                        int32_t *c_out = ctx->C_i32 + (size_t)(i0 + i_sub) * (size_t)ctx->ldc + (size_t)(j0 + j_sub);
                        amx_store_2x2(c_out, ctx->ldc * (int)sizeof(int32_t));
                    } else {
                        amx_store_2x2(&scr->tile32[0][0], 32 * (int)sizeof(int32_t));
                        int r_lim = (m_eff - i_sub < 32) ? (m_eff - i_sub) : 32;
                        int c_lim = (n_eff - j_sub < 32) ? (n_eff - j_sub) : 32;
                        for (int r = 0; r < r_lim; ++r) {
                            memcpy(ctx->C_i32 + (size_t)(i0 + i_sub + r) * (size_t)ctx->ldc + (size_t)(j0 + j_sub),
                                   &scr->tile32[r][0], (size_t)c_lim * sizeof(int32_t));
                        }
                    }
                }
            }
        }
    }
    _tile_release();
}

int ozaki_amx_raw_i8_gemm(ozaki_amx_plan_t *plan, int M, int N, int K,
                          const int8_t *A_pack, const int8_t *B_pack, int32_t *C_i32, int ldc,
                          const ozaki_amx_config_t *cfg_in) {
    if (!plan || !A_pack || !B_pack || !C_i32 || M <= 0 || N <= 0 || K <= 0 || ldc < N) return -1;
    int Mp = round_up_i(M, 32);
    int Np = round_up_i(N, 32);
    int Kp = round_up_i(K, 64);
    ozaki_amx_config_t cfg = clamp_cfg_for_plan(
        plan, adapt_cfg_for_shape(ozaki_normalize_cfg(cfg_in), Mp, Np, plan_active_nthreads(plan)));
    int m_macros = (Mp + cfg.mc - 1) / cfg.mc;
    int n_macros = (Np + cfg.nc - 1) / cfg.nc;
    raw_i8_ctx_t ctx = {
        M, N, K, Mp, Np, Kp, Kp / 64, ldc,
        cfg.mc, cfg.nc, cfg.kc, cfg.stream_b,
        m_macros, n_macros, (size_t)m_macros * n_macros,
        A_pack, B_pack, C_i32
    };
    plan_run_parallel(plan, task_raw_i8_macro, &ctx);
    return 0;
}

#if OZAKI_ASM_PROFILE == OZAKI_ASM_A
/* The historical ablation also uses the real-moduli reduction convention. */
static inline void reduce_tile_32x32_i32_to_u8_nt(
    const ozaki_amx_moduli_t *tbl, int slice_idx,
    const int32_t tile32[32][32], uint8_t *dst_u8, int dst_stride, int use_nt) {
    reduce_tile_32x32_i32_to_u8_nt_mod(tbl, slice_idx, slice_idx, tile32, dst_u8, dst_stride, use_nt);
}

static inline ozaki_amx_config_t normalize_cfg(const ozaki_amx_config_t *cfg) {
    return ozaki_normalize_cfg(cfg);
}

#include "ozaki_amx_ablation.inc"
#else
int ozaki_amx_dgemm_ablation(ozaki_amx_plan_t *plan, ozaki_ablation_level_t level,
                             int M, int N, int K,
                             const double *A, int lda, const double *B, int ldb,
                             double *C, int ldc, int s,
                             const ozaki_amx_config_t *cfg_in,
                             int m_l3_rows, int use_nt_u8,
                             int32_t *c_i32_scratch, size_t c_i32_scratch_elems,
                             ozaki_ablation_profile_t *prof) {
    (void)plan;
    (void)level;
    (void)M;
    (void)N;
    (void)K;
    (void)A;
    (void)lda;
    (void)B;
    (void)ldb;
    (void)C;
    (void)ldc;
    (void)s;
    (void)cfg_in;
    (void)m_l3_rows;
    (void)use_nt_u8;
    (void)c_i32_scratch;
    (void)c_i32_scratch_elems;
    (void)prof;
    return -1;
}

#endif
