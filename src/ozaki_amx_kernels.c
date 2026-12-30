#define _GNU_SOURCE

#include "ozaki_amx.h"
#include "amx_hetero_kernels.h"
#include "ozaki_asm_profile.h"
#include "ozaki_avx512_fp64.h"
#include "ozaki_pack_internal.h"
#include "ozaki_l2_geom.h"
#include "ozaki_crt_internal.h"

#include <immintrin.h>
#include <math.h>
#include <pthread.h>
#include <sched.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>

#ifndef ARCH_REQ_XCOMP_PERM
#define ARCH_REQ_XCOMP_PERM 0x1023
#endif
#ifndef XFEATURE_XTILEDATA
#define XFEATURE_XTILEDATA 18
#endif
#ifndef SYS_mbind
#define SYS_mbind 237
#endif
#ifndef SYS_getcpu
#define SYS_getcpu 309
#endif

#include "amx/plan.inc"
#include "amx/scan.inc"
#include "amx/pack.inc"
#include "amx/microkernel.inc"
#include "amx/crt_wide.inc"
#include "amx/tile.inc"
#include "amx/crt.inc"
#include "amx/schedule.inc"
typedef struct {
    int M, N, ldc;
    double beta;
    double *C;
} scale_c_ctx_t;

static void task_scale_c_only(ozaki_amx_plan_t *plan, int tid, void *raw_ctx) {
    (void)tid;
    scale_c_ctx_t *ctx = (scale_c_ctx_t *)raw_ctx;
    const int M = ctx->M;
    const int N = ctx->N;
    const int ldc = ctx->ldc;
    const double beta = ctx->beta;
    if (beta == 1.0) return;

    const int CHUNK = 32;
    const int n_chunks = (M + CHUNK - 1) / CHUNK;
    const __m512d v_beta = _mm512_set1_pd(beta);

    for (;;) {
        size_t c = atomic_fetch_add_explicit(&plan->next_item, 1u, memory_order_relaxed);
        if ((int)c >= n_chunks) break;
        int i0 = (int)c * CHUNK;
        int i_end = (i0 + CHUNK < M) ? (i0 + CHUNK) : M;
        if (beta == 0.0) {
            for (int i = i0; i < i_end; ++i) {
                memset(ctx->C + (size_t)i * (size_t)ldc, 0, (size_t)N * sizeof(double));
            }
        } else {
            for (int i = i0; i < i_end; ++i) {
                double *row = ctx->C + (size_t)i * (size_t)ldc;
                int j = 0;
                for (; j + 8 <= N; j += 8) {
                    _mm512_storeu_pd(row + j, _mm512_mul_pd(_mm512_loadu_pd(row + j), v_beta));
                }
                if (j < N) {
                    __mmask8 km = (__mmask8)((1U << (unsigned)(N - j)) - 1U);
                    __m512d x = _mm512_maskz_loadu_pd(km, row + j);
                    _mm512_mask_storeu_pd(row + j, km, _mm512_mul_pd(x, v_beta));
                }
            }
        }
    }
}

/*
 * Conservative adaptive moduli count selector (s in {14, 15, 16}):
 * - s = 14 (log2(M/2) ~ 109.1 bits): only when K <= 2048 and row/col shift
 *   spread is tight (max(spread_a, spread_b) <= 2, spread_a + spread_b <= 4),
 *   guaranteeing relative Frobenius error < 3e-15 << 1e-14.
 * - s = 15 (log2(M/2) ~ 116.7 bits): when K <= 8192 and shift spread is
 *   moderate (max <= 6, sum <= 10), guaranteeing < 1e-15 << 1e-14.
 * - s = 16 (log2(M/2) ~ 124.2 bits): default for K > 8192, high dynamic range,
 *   or missing scale vectors.
 */
int ozaki_amx_select_adaptive_s(int M, int N, int K, const int32_t *mu, const int32_t *nu) {
    if (M <= 0 || N <= 0 || K <= 0 || K > 8192 || !mu || !nu) {
        return 16;
    }
    int32_t mu_min = mu[0], mu_max = mu[0];
    for (int i = 1; i < M; ++i) {
        if (mu[i] < mu_min) mu_min = mu[i];
        if (mu[i] > mu_max) mu_max = mu[i];
    }
    int32_t nu_min = nu[0], nu_max = nu[0];
    for (int j = 1; j < N; ++j) {
        if (nu[j] < nu_min) nu_min = nu[j];
        if (nu[j] > nu_max) nu_max = nu[j];
    }
    int64_t spread_a = (int64_t)mu_max - (int64_t)mu_min;
    int64_t spread_b = (int64_t)nu_max - (int64_t)nu_min;
    int64_t max_spread = (spread_a > spread_b) ? spread_a : spread_b;
    int64_t sum_spread = spread_a + spread_b;

    if (K <= 2048 && max_spread <= 2 && sum_spread <= 4) {
        return 14;
    }
    if (K <= 8192 && max_spread <= 6 && sum_spread <= 10) {
        return 15;
    }
    return 16;
}

static int check_and_consume_scan_a_cache(ozaki_amx_plan_t *plan, ozaki_trans_t trans_a,
                                        int M, int K, int lda, const double *A) {
    if (!plan || !A || M <= 0 || K <= 0) return 0;
    int hit = (plan->scan_a_valid && plan->scan_a_ptr == A && plan->scan_a_rows == M &&
               plan->scan_a_k == K && plan->scan_a_ld == lda && plan->scan_a_trans == trans_a) ? 1 : 0;
    plan->scan_a_valid = 0;
    return hit;
}

static int probe_adaptive_s_from_ab(ozaki_amx_plan_t *plan,
                                    ozaki_trans_t trans_a, ozaki_trans_t trans_b,
                                    int M, int N, int K,
                                    const double *A, int lda, const double *B, int ldb) {
    ozaki_amx_mat_stats_t sa, sb;
    if (ozaki_amx_scan_ab_pair_stats_f64(plan, trans_a, M, K, A, lda,
                                         trans_b, N, 0, N, B, ldb,
                                         &sa, &sb, NULL, NULL, 1) != 0) {
        return -1;
    }
    int thresh = ozaki_amx_illcond_spread_threshold();
    if (thresh > 0 && (sa.max_vec_spread >= thresh || sb.max_vec_spread >= thresh)) {
        return OZAKI_AMX_ERR_ILLCOND;
    }
    return ozaki_amx_select_s_from_stats(K, &sa, &sb, 1);
}

static int run_pack_task(ozaki_amx_plan_t *plan, ozaki_task_fn_t task, void *ctx) {
    plan_run_parallel(plan, task, ctx);
    return atomic_load_explicit(&plan->err_flag, memory_order_relaxed);
}

static int scale_b_for_pack(ozaki_amx_plan_t *plan, ozaki_trans_t trans, pack_b_ctx_t *b) {
    if (consume_cached_scale_b_range(plan, trans, b->K, b->N, b->scale_j_start, b->scale_j_end,
                                     b->B, b->ldb, b->s, b->nu, b->col_fast)) {
        if (b->scale_j_end >= b->N) pad_shifts(b->nu, b->col_fast, b->N, b->Np);
        return 0;
    }
    plan->scan_b_valid = 0;
    return run_pack_task(plan, trans == OZAKI_NO_TRANS ? task_scale_b_cols : task_scale_b_trans, b);
}

/* Caller-owned shifts can alias a plan's buffers. Unspecified eligibility
 * always selects the conservative encoder for the active rows/columns. */
static void import_shifts(int n, int padded, int32_t *shift, uint8_t *fast,
                          const int32_t *input, const uint8_t *eligible) {
    memmove(shift, input, (size_t)n * sizeof(*shift));
    if (eligible) memmove(fast, eligible, (size_t)n);
    else memset(fast, 0, (size_t)n);
    pad_shifts(shift, fast, n, padded);
}

int ozaki_amx_scale_b_cols_ex(ozaki_amx_plan_t *plan, ozaki_trans_t trans_b,
                              int K, int N, int j_start, int j_end,
                              const double *B, int ldb, int s,
                              int32_t *nu_out, uint8_t *col_fast_out) {
    if (!plan || !B || K <= 0 || N <= 0) return -1;
    if (trans_b != OZAKI_NO_TRANS && trans_b != OZAKI_TRANS) return -1;
    if (trans_b == OZAKI_NO_TRANS && ldb < N) return -1;
    if (trans_b == OZAKI_TRANS && ldb < K) return -1;
    if (j_start < 0 || j_end < j_start || j_end > N) return -1;
    if (s == 0) s = 16;
    const ozaki_amx_moduli_t *tbl = plan_get_table(plan, s);
    if (!tbl) return -1;

    int Kp = round_up_i(K, 64);
    int Np = round_up_i(N, 32);
    if (Kp > plan->max_k || Np > plan->max_n || s > plan->max_s) return -1;
    if (j_start == j_end) return 0;

    pack_b_ctx_t bctx = {
        K, N, Kp, Np, Kp / 64, Kp / 64, s, ldb, 0, Np, j_start, j_end,
        B, plan->b_pack, NULL, plan->nu, plan->col_fast, tbl, 1
    };
    int err = scale_b_for_pack(plan, trans_b, &bctx);
    if (err) return err;

    size_t len = (size_t)(j_end - j_start);
    if (nu_out && nu_out != plan->nu) {
        memcpy(nu_out + j_start, plan->nu + j_start, len * sizeof(int32_t));
    }
    if (col_fast_out && col_fast_out != plan->col_fast) {
        memcpy(col_fast_out + j_start, plan->col_fast + j_start, len * sizeof(uint8_t));
    }
    return 0;
}

int ozaki_amx_scale_b_ex(ozaki_amx_plan_t *plan, ozaki_trans_t trans_b,
                         int K, int N, const double *B, int ldb, int s,
                         int32_t *nu_out, uint8_t *col_fast_out) {
    return ozaki_amx_scale_b_cols_ex(plan, trans_b, K, N, 0, N, B, ldb, s, nu_out, col_fast_out);
}

int ozaki_amx_prepack_a_scaled_ex(ozaki_amx_plan_t *plan, ozaki_trans_t trans_a,
                                  int M, int K, const double *A, int lda, int s,
                                  const ozaki_amx_config_t *cfg_in, const int32_t *mu_in,
                                  const uint8_t *row_fast_in) {
    if (!plan || !plan->a_pack || !A || !mu_in || M <= 0 || K <= 0) return -1;
    if (trans_a != OZAKI_NO_TRANS && trans_a != OZAKI_TRANS) return -1;
    if (lda < (trans_a == OZAKI_NO_TRANS ? K : M)) return -1;
    if (s == 0) s = 16;
    int Mp = round_up_i(M, 32);
    int Kp = round_up_i(K, 64);
    if (Mp > plan->max_m || Kp > plan->max_k || s > plan->max_s) return -1;
    const ozaki_amx_moduli_t *tbl = plan_get_table(plan, s);
    if (!tbl) return -1;

    import_shifts(M, Mp, plan->mu, plan->row_fast, mu_in, row_fast_in);

    /* B prepacking and prepacked AB use the same normalized kc and Kp.
     * Shape adaptation changes mc/nc only. */
    ozaki_amx_config_t cfg = ozaki_normalize_cfg(cfg_in);
    int kc_tiles = compute_kc_eff(cfg.kc, Kp) / 64;
    pack_a_ctx_t actx = {
        M, K, Mp, Kp, Kp / 64, kc_tiles, s, lda,
        A, plan->a_pack, plan->mu, plan->row_fast, tbl, 0, 0, 1
    };
    plan->last_a_slice_stride = (size_t)Mp * (size_t)Kp;
    return run_pack_task(plan, trans_a == OZAKI_NO_TRANS ? task_encode_pack_a : task_encode_pack_a_trans, &actx);
}

static int prepare_b_pack(ozaki_amx_plan_t *plan, ozaki_trans_t trans, int K, int N,
                          int j_start, int j_end, const double *B, int ldb, int s,
                          const ozaki_amx_config_t *cfg, int8_t *peer, int check, pack_b_ctx_t *ctx) {
    if (!plan || !plan->b_pack || !B || K <= 0 || N <= 0) return -1;
    if (trans != OZAKI_NO_TRANS && trans != OZAKI_TRANS) return -1;
    if (ldb < (trans == OZAKI_NO_TRANS ? N : K)) return -1;
    const ozaki_amx_moduli_t *tbl = plan_get_table(plan, s);
    if (!tbl || s > plan->max_s || K > plan->max_k || N > plan->max_n) return -1;
    int Kp = round_up_i(K, 64), Np = round_up_i(N, 32);
    if (Kp > plan->max_k || Np > plan->max_n) return -1;
    if (j_start < 0 || j_end < j_start || j_end > Np || j_start % 32 || (j_end % 32 && j_end != N))
        return -1;
    int kc_tiles = compute_kc_eff(ozaki_normalize_cfg(cfg).kc, Kp) / 64;
    *ctx = (pack_b_ctx_t){
        K, N, Kp, Np, Kp / 64, kc_tiles, s, ldb, j_start, round_up_i(j_end, 32), 0, N,
        B, plan->b_pack, peer, plan->nu, plan->col_fast, tbl, check
    };
    return 0;
}

int ozaki_amx_prepack_b_cols_dual_ex(ozaki_amx_plan_t *plan, ozaki_trans_t trans_b,
                                     int K, int N, int j_start, int j_end,
                                     const double *B, int ldb, int s,
                                     const ozaki_amx_config_t *cfg_in,
                                     const int32_t *nu_in, const uint8_t *col_fast_in,
                                     int8_t *peer_b_pack) {
    if (s == 0) s = 16;
    pack_b_ctx_t bctx;
    if (prepare_b_pack(plan, trans_b, K, N, j_start, j_end, B, ldb, s, cfg_in,
                       peer_b_pack, 1, &bctx)) return -1;
    if (nu_in) {
        import_shifts(N, bctx.Np, plan->nu, plan->col_fast, nu_in, col_fast_in);
    } else {
        int err = scale_b_for_pack(plan, trans_b, &bctx);
        if (err) return err;
    }
    plan->last_b_slice_stride = (size_t)bctx.Np * bctx.Kp;
    plan->last_prepacked_s = s;
    if (j_start == j_end) return 0;

    return run_pack_task(plan, trans_b == OZAKI_NO_TRANS ? task_encode_pack_b : task_encode_pack_b_trans, &bctx);
}

int ozaki_amx_prepack_b_cols_ex(ozaki_amx_plan_t *plan, ozaki_trans_t trans_b,
                                int K, int N, int j_start, int j_end,
                                const double *B, int ldb, int s,
                                const ozaki_amx_config_t *cfg_in,
                                const int32_t *nu_in, const uint8_t *col_fast_in) {
    return ozaki_amx_prepack_b_cols_dual_ex(plan, trans_b, K, N, j_start, j_end,
                                            B, ldb, s, cfg_in, nu_in, col_fast_in, NULL);
}

int ozaki_amx_prepack_b_ex(ozaki_amx_plan_t *plan, ozaki_trans_t trans_b,
                           int K, int N, const double *B, int ldb, int s,
                           const ozaki_amx_config_t *cfg_in,
                           const int32_t *nu_in, const uint8_t *col_fast_in) {
    return ozaki_amx_prepack_b_cols_ex(plan, trans_b, K, N, 0, N, B, ldb, s, cfg_in, nu_in, col_fast_in);
}

int ozaki_amx_prepack_b_and_enca_cols_dual_ex(ozaki_amx_plan_t *plan,
                                              ozaki_trans_t trans_a, int M, const double *A, int lda,
                                              ozaki_trans_t trans_b, int K, int N,
                                              int j_start, int j_end, const double *B, int ldb,
                                              int s, const ozaki_amx_config_t *cfg_in,
                                              int k_b_workers, int check_illcond,
                                              int8_t *peer_b_pack,
                                              ozaki_amx_profile_t *prof) {
    if (!plan || !plan->a_pack || !A || M <= 0 || M > plan->max_m) return -1;
    if (trans_a != OZAKI_NO_TRANS && trans_a != OZAKI_TRANS) return -1;
    if (lda < (trans_a == OZAKI_NO_TRANS ? K : M)) return -1;
    if (s == 0) s = 16;
    dual_prep_ctx_t pctx = {0};
    if (prepare_b_pack(plan, trans_b, K, N, j_start, j_end, B, ldb, s, cfg_in,
                       peer_b_pack, check_illcond, &pctx.bctx)) return -1;
    const int Mp = round_up_i(M, 32), Np = pctx.bctx.Np, Kp = pctx.bctx.Kp;
    if (Mp > plan->max_m) return -1;
    const ozaki_amx_moduli_t *tbl = pctx.bctx.tbl;

    int nt = plan_active_nthreads(plan);
    int kb_w = k_b_workers < 1 ? 1 : k_b_workers;
    if (kb_w >= nt) kb_w = nt - 1;
    const int workers_a = nt - kb_w, workers_b = kb_w > 0 ? kb_w : 1;
    int use_cached_a = check_and_consume_scan_a_cache(plan, trans_a, M, K, lda, A);
    const int sb_j_hi = j_end < N ? j_end : N;
    const int sb_chunk = trans_b == OZAKI_NO_TRANS ? 64 : 16;
    int sb_chunks = 0;
    if (sb_j_hi > j_start && !consume_cached_scale_b_range(
            plan, trans_b, K, N, j_start, sb_j_hi, B, ldb, s, plan->nu, plan->col_fast)) {
        plan->scan_b_valid = 0;
        sb_chunks = (sb_j_hi - j_start - 1) / sb_chunk + 1;
    }
    pad_shifts(plan->nu, plan->col_fast, N, Np);

    int sa_chunk_sz = scale_chunk_size(M, workers_a);
    int sa_chunks = 0;
    if (trans_a == OZAKI_TRANS) {
        if (use_cached_a) {
            cached_shifts(0, M, plan->scan_amax_a, plan->scan_log2_a,
                          tbl->log2_budget, plan->mu, plan->row_fast);
        } else {
            sa_chunks = (M + sa_chunk_sz - 1) / sa_chunk_sz;
        }
    }
    pad_shifts(plan->mu, plan->row_fast, M, Mp);

    const int j_span = pctx.bctx.j_end_pad - j_start;
    const int ea_col_blk = pack_column_block(Mp, workers_a);
    const int eb_col_blk = pack_column_block(j_span, workers_b);
    int ea_chunks = trans_a == OZAKI_NO_TRANS ? Mp / 32 : (Mp + ea_col_blk - 1) / ea_col_blk;
    int eb_chunks = trans_b == OZAKI_TRANS ? j_span / 32 : (j_span + eb_col_blk - 1) / eb_col_blk;

    plan->last_a_slice_stride = (size_t)Mp * (size_t)Kp;
    plan->last_b_slice_stride = (size_t)Np * (size_t)Kp;
    plan->last_prepacked_s = s;

    pctx.actx = (pack_a_ctx_t){
        M, K, Mp, Kp, Kp / 64, pctx.bctx.kc_tiles, s, lda, A, plan->a_pack,
        plan->mu, plan->row_fast, tbl, check_illcond, use_cached_a, 0
    };
    pctx.bctx.scale_j_start = j_start;
    pctx.bctx.scale_j_end = sb_j_hi;
    pctx.trans_a = trans_a;
    pctx.trans_b = trans_b;
    pctx.k_b_workers = kb_w;
    pctx.spread_thresh_a = check_illcond ? ozaki_amx_illcond_spread_threshold() : 0;
    pctx.spread_thresh_b = check_illcond ? ozaki_amx_illcond_spread_threshold() : 0;
    pctx.sb_j_lo = j_start;
    pctx.sb_j_hi = sb_j_hi;
    pctx.sb_chunk_sz = sb_chunk;
    pctx.sb_chunks = sb_chunks;
    pctx.eb_col_blk = eb_col_blk;
    pctx.eb_chunks = eb_chunks;
    pctx.eb_np_start = j_start / 32;
    pctx.sa_chunk_sz = sa_chunk_sz;
    pctx.sa_chunks = sa_chunks;
    pctx.ea_col_blk = ea_col_blk;
    pctx.ea_chunks = ea_chunks;
    pctx.use_nt_a = ((size_t)s * (size_t)Mp * (size_t)Kp > (16u << 20));
    pctx.use_nt_b = ((size_t)s * (size_t)j_span * (size_t)Kp > (16u << 20));
    pctx.track_prof = (prof != NULL) ? 1 : 0;
    atomic_init(&pctx.sb_next, 0);
    atomic_init(&pctx.sb_rem, sb_chunks);
    atomic_init(&pctx.eb_next, 0);
    atomic_init(&pctx.sa_next, 0);
    atomic_init(&pctx.sa_rem, sa_chunks);
    atomic_init(&pctx.ea_next, 0);
    atomic_init(&pctx.ns_sa, 0);
    atomic_init(&pctx.ns_ea, 0);
    atomic_init(&pctx.ns_sb, 0);
    atomic_init(&pctx.ns_eb, 0);

    double t0 = prof ? now_ms() : 0.0;
    plan_run_parallel(plan, task_dual_prepack_b_and_enc_a, &pctx);
    double t1 = prof ? now_ms() : 0.0;
    int err = atomic_load_explicit(&plan->err_flag, memory_order_relaxed);
    if (err != 0) return err;

    if (prof) {
        double wall = t1 - t0;
        uint64_t sa = atomic_load_explicit(&pctx.ns_sa, memory_order_relaxed);
        uint64_t ea = atomic_load_explicit(&pctx.ns_ea, memory_order_relaxed);
        uint64_t sb = atomic_load_explicit(&pctx.ns_sb, memory_order_relaxed);
        uint64_t eb = atomic_load_explicit(&pctx.ns_eb, memory_order_relaxed);
        uint64_t tot = sa + ea + sb + eb;
        memset(prof, 0, sizeof(*prof));
        if (tot > 0) {
            double inv = wall / (double)tot;
            prof->scale_a_ms = (double)sa * inv;
            prof->encode_pack_a_ms = (double)ea * inv;
            prof->scale_b_ms = (double)sb * inv;
            prof->encode_pack_b_ms = (double)eb * inv;
        }
        prof->total_ms = wall;
    }
    return 0;
}

enum {
    OZAKI_SLAB_MOD_ONLY = 1,
    OZAKI_SLAB_ACCUM    = 2,
    OZAKI_SLAB_GIVEN_A  = 4
};

static int dgemm_core_ex(ozaki_amx_plan_t *plan, ozaki_trans_t trans_a, ozaki_trans_t trans_b,
                         int prepacked_flags, int check_illcond, int M, int N, int K,
                         double alpha, const double *A, int lda, const double *B, int ldb,
                         double beta, double *C, int ldc, int s,
                         const ozaki_amx_config_t *cfg_in,
                         int crt_pipe_mode, int m_l3_rows, int use_nt_u8, int slab_flags,
                         ozaki_amx_post_enca_fn_t post_enca_fn, void *post_enca_ctx,
                         ozaki_amx_profile_t *prof) {
    const int prepacked_b = (prepacked_flags & 1) != 0;
    const int prepacked_a = (prepacked_flags & 2) != 0;
    const bool mod_only = (slab_flags & OZAKI_SLAB_MOD_ONLY) != 0;
    const bool accum_rem = (slab_flags & OZAKI_SLAB_ACCUM) != 0;
    const int use_given_a = (slab_flags & OZAKI_SLAB_GIVEN_A) != 0;
    const ozaki_amx_moduli_t *tbl = plan_get_table(plan, s);
    if (!tbl) {
        if (post_enca_fn) (void)post_enca_fn(post_enca_ctx, -1);
        return -1;
    }

    int Mp = round_up_i(M, 32);
    int Np = round_up_i(N, 32);
    int Kp = round_up_i(K, 64);
    if (!plan->a_pack || !plan->b_pack ||
        Mp > plan->max_m || Np > plan->max_n || Kp > plan->max_k || s > plan->max_s) {
        if (post_enca_fn) (void)post_enca_fn(post_enca_ctx, -1);
        return -1;
    }
    plan->last_a_slice_stride = (size_t)Mp * (size_t)Kp;
    plan->last_b_slice_stride = (size_t)Np * (size_t)Kp;

    ozaki_amx_config_t cfg = clamp_cfg_for_plan(
        plan, adapt_cfg_for_shape(ozaki_normalize_cfg(cfg_in), Mp, Np, plan_active_nthreads(plan)));
    int K_tiles = Kp / 64;
    int kc_eff = compute_kc_eff(cfg.kc, Kp);
    int kc_tiles = kc_eff / 64;
    double t_start = now_ms();

    double t_as0 = now_ms();
    double t_as1 = t_as0;
    int err = 0;
    if (!prepacked_a) {
        int use_cached_a = use_given_a ? 0 : check_and_consume_scan_a_cache(plan, trans_a, M, K, lda, A);
        pack_a_ctx_t actx = {
            M, K, Mp, Kp, K_tiles, kc_tiles, s, lda, A, plan->a_pack, plan->mu, plan->row_fast, tbl, check_illcond, use_cached_a, use_given_a
        };
        if (trans_a == OZAKI_NO_TRANS) {
            err = run_pack_task(plan, task_encode_pack_a, &actx);
        } else {
            if (!use_given_a) {
                if (use_cached_a) {
                    cached_shifts(0, M, plan->scan_amax_a, plan->scan_log2_a,
                                  tbl->log2_budget, plan->mu, plan->row_fast);
                    pad_shifts(plan->mu, plan->row_fast, M, Mp);
                } else {
                    err = run_pack_task(plan, task_scale_a_trans, &actx);
                }
                t_as1 = now_ms();
            }
            if (err == 0) {
                err = run_pack_task(plan, task_encode_pack_a_trans, &actx);
            }
        }
    }
    if (post_enca_fn) {
        int sync_err = post_enca_fn(post_enca_ctx, err);
        if (err != 0 || sync_err != 0) {
            if (err == -1 || sync_err == -1) return -1;
            return (err != 0) ? err : sync_err;
        }
    } else if (err != 0) {
        return err;
    }
    double t_a1 = now_ms();

    double t_bs0 = t_a1, t_bs1 = t_a1, t_bp0 = t_a1, t_bp1 = t_a1;
    if (!prepacked_b) {
        t_bs0 = now_ms();
        pack_b_ctx_t bctx = {
            K, N, Kp, Np, K_tiles, kc_tiles, s, ldb, 0, Np, 0, N,
            B, plan->b_pack, NULL, plan->nu, plan->col_fast, tbl, check_illcond
        };
        err = scale_b_for_pack(plan, trans_b, &bctx);
        if (err != 0) return err;
        t_bs1 = now_ms();

        t_bp0 = now_ms();
        err = run_pack_task(plan, (trans_b == OZAKI_NO_TRANS) ? task_encode_pack_b : task_encode_pack_b_trans, &bctx);
        if (err != 0) return err;
        t_bp1 = now_ms();
    }

    size_t pack_total_bytes = (size_t)s * ((size_t)Mp + Np) * Kp;
    bool use_slice_outer = (slab_flags != 0) || (pack_total_bytes > (16u << 20));
    if (!use_slice_outer) cfg = private_macro(plan, cfg, s);
    int m_macros = (Mp + cfg.mc - 1) / cfg.mc;
    int n_macros = (Np + cfg.nc - 1) / cfg.nc;

    ozaki_gemm_ctx_t gctx = {
        M, N, K, Mp, Np, Kp, K_tiles, s, ldc,
        cfg.mc, cfg.nc, kc_eff, cfg.stream_b, crt_pipe_mode, m_l3_rows, use_nt_u8,
        m_macros, n_macros, (size_t)m_macros * n_macros,
        alpha, beta,
        tbl, plan->a_pack, plan->b_pack, plan->c_rem_global, plan->mu, plan->nu, C,
        0.0, 0.0, accum_rem
    };

    const int num_kb_blocks = (K_tiles + kc_tiles - 1) / kc_tiles;
    const bool use_l3_kblocked = ((use_nt_u8 & 1024) != 0) &&
                                 use_slice_outer &&
                                 (num_kb_blocks >= 2);

    double t_g0 = now_ms();
    if (!use_slice_outer) {
        plan_run_parallel(plan, task_ozaki_gemm_macro, &gctx);
    } else if (use_l3_kblocked) {
        plan_run_parallel(plan, mod_only ? task_ozaki_mod_only_l3_kblocked
                                         : task_ozaki_coproc_l3_kblocked, &gctx);
    } else if (mod_only) {
        plan_run_parallel(plan, task_ozaki_mod_only_all_slices, &gctx);
    } else if (accum_rem) {
        double t_m0 = now_ms();
        plan_run_parallel(plan, task_ozaki_mod_only_all_slices, &gctx);
        double t_m1 = now_ms();
        plan_run_parallel(plan, task_ozaki_crt_uniform, &gctx);
        gctx.amx_ms_t0 = t_m1 - t_m0;
    } else {
        plan_run_parallel(plan, task_ozaki_coproc_all_slices, &gctx);
    }
    double t_g1 = now_ms();
    double gemm_wall = t_g1 - t_g0;
    double t0_sum = gctx.amx_ms_t0 + gctx.crt_ms_t0;
    double amx_share = (t0_sum > 0.0) ? (gctx.amx_ms_t0 / t0_sum) : 1.0;
    double amx_ms = gemm_wall * amx_share;
    double crt_ms = gemm_wall * (1.0 - amx_share);

    if (prof) {
        prof->scale_a_ms = (!prepacked_a && trans_a == OZAKI_TRANS) ? (t_as1 - t_as0) : 0.0;
        prof->encode_pack_a_ms = prepacked_a ? 0.0 : (t_a1 - t_as1);
        prof->scale_b_ms = t_bs1 - t_bs0;
        prof->encode_pack_b_ms = t_bp1 - t_bp0;
        prof->amx_gemm_mod_ms = amx_ms;
        prof->ifma_crt_ms = crt_ms;
        prof->total_ms = t_g1 - t_start;
    }
    return 0;
}

/* Keep callback ordering identical for zero-sized, scale-only and invalid
 * calls. A positive result means that the product still needs evaluating. */
static int prepare_product(ozaki_amx_plan_t *plan, ozaki_trans_t ta, ozaki_trans_t tb,
                           int M, int N, int K, double alpha, double beta, double *C, int ldc,
                           ozaki_amx_post_enca_fn_t sync, void *arg, ozaki_amx_profile_t *prof) {
    if (!plan || M < 0 || N < 0 || K < 0 || !isfinite(alpha) || !isfinite(beta) ||
        (ta != OZAKI_NO_TRANS && ta != OZAKI_TRANS) ||
        (tb != OZAKI_NO_TRANS && tb != OZAKI_TRANS) || (M && N && (!C || ldc < N))) {
        if (sync) (void)sync(arg, -1);
        return -1;
    }
    if (M && N && K && alpha != 0.0) return 1;
    if (sync && sync(arg, 0) != 0) return -1;
    if (prof) memset(prof, 0, sizeof(*prof));
    if (M && N) {
        double t0 = now_ms();
        if (beta != 1.0) {
            scale_c_ctx_t sctx = {M, N, ldc, beta, C};
            plan_run_parallel(plan, task_scale_c_only, &sctx);
        }
        if (prof) prof->total_ms = now_ms() - t0;
    }
    return 0;
}

int ozaki_amx_dgemm_prepacked_ab_ex(ozaki_amx_plan_t *plan,
                                    int M, int N, int K, double alpha,
                                    double beta, double *C, int ldc, int s,
                                    const ozaki_amx_config_t *cfg_in,
                                    int crt_pipe_mode, int m_l3_rows, int use_nt_u8,
                                    ozaki_amx_profile_t *prof) {
    int action = prepare_product(plan, OZAKI_NO_TRANS, OZAKI_NO_TRANS, M, N, K, alpha, beta, C, ldc,
                                 NULL, NULL, prof);
    if (action <= 0) return action;
    if (s == 0) {
        s = (plan->last_prepacked_s >= 2 && plan->last_prepacked_s <= plan->max_s)
            ? plan->last_prepacked_s : 16;
    }
    return dgemm_core_ex(plan, OZAKI_NO_TRANS, OZAKI_NO_TRANS, 3, 0, M, N, K, alpha, NULL, 0, NULL, 0,
                         beta, C, ldc, s, cfg_in, crt_pipe_mode, m_l3_rows, use_nt_u8, 0,
                         NULL, NULL, prof);
}

int ozaki_amx_dgemm_ex(ozaki_amx_plan_t *plan, ozaki_trans_t trans_a, ozaki_trans_t trans_b,
                       int M, int N, int K, double alpha,
                       const double *A, int lda, const double *B, int ldb,
                       double beta, double *C, int ldc, int s,
                       const ozaki_amx_config_t *cfg_in,
                       int crt_pipe_mode, int m_l3_rows, int use_nt_u8,
                       ozaki_amx_profile_t *prof) {
    int action = prepare_product(plan, trans_a, trans_b, M, N, K, alpha, beta, C, ldc,
                                 NULL, NULL, prof);
    if (action <= 0) return action;
    if (!A || !B) return -1;
    if (trans_a == OZAKI_NO_TRANS && lda < K) return -1;
    if (trans_a == OZAKI_TRANS && lda < M) return -1;
    if (trans_b == OZAKI_NO_TRANS && ldb < N) return -1;
    if (trans_b == OZAKI_TRANS && ldb < K) return -1;

    if (s == 0) {
        s = probe_adaptive_s_from_ab(plan, trans_a, trans_b, M, N, K, A, lda, B, ldb);
        if (s == -1) return -1;
    }

    int rc = (s == OZAKI_AMX_ERR_ILLCOND)
           ? OZAKI_AMX_ERR_ILLCOND
           : dgemm_core_ex(plan, trans_a, trans_b, 0, 1, M, N, K, alpha, A, lda, B, ldb,
                           beta, C, ldc, s, cfg_in, crt_pipe_mode, m_l3_rows, use_nt_u8, 0,
                           NULL, NULL, prof);
    /* A rejected adaptive scan can leave both input norms unconsumed.
     * A later call may reuse the same addresses with different values. */
    if (rc != 0) ozaki_amx_plan_invalidate_scan_cache(plan);
    if (rc == OZAKI_AMX_ERR_ILLCOND) {
        double t0 = now_ms();
        ozaki_amx_record_fallback_internal();
        int ta_cb = (trans_a == OZAKI_TRANS) ? OZAKI_CBLAS_TRANS : OZAKI_CBLAS_NO_TRANS;
        int tb_cb = (trans_b == OZAKI_TRANS) ? OZAKI_CBLAS_TRANS : OZAKI_CBLAS_NO_TRANS;
        rc = ozaki_avx512_dgemm_plan(plan, OZAKI_ROW_MAJOR, ta_cb, tb_cb,
                                     (size_t)M, (size_t)N, (size_t)K,
                                     alpha, A, (size_t)lda, B, (size_t)ldb,
                                     beta, C, (size_t)ldc);
        if (rc == 0 && prof) {
            memset(prof, 0, sizeof(*prof));
            prof->total_ms = now_ms() - t0;
        }
    }
    return rc;
}

int ozaki_amx_dgemm_prepacked_b_sync_ex(ozaki_amx_plan_t *plan, ozaki_trans_t trans_a,
                                        int M, int N, int K, double alpha,
                                        const double *A, int lda,
                                        double beta, double *C, int ldc, int s,
                                        const ozaki_amx_config_t *cfg_in,
                                        int crt_pipe_mode, int m_l3_rows, int use_nt_u8,
                                        ozaki_amx_post_enca_fn_t post_enca_fn, void *post_enca_ctx,
                                        ozaki_amx_profile_t *prof) {
    int action = prepare_product(plan, trans_a, OZAKI_NO_TRANS, M, N, K, alpha, beta, C, ldc,
                                 post_enca_fn, post_enca_ctx, prof);
    if (action <= 0) return action;
    if (!A || (trans_a == OZAKI_NO_TRANS && lda < K) || (trans_a == OZAKI_TRANS && lda < M)) {
        if (post_enca_fn) (void)post_enca_fn(post_enca_ctx, -1);
        return -1;
    }

    if (s == 0) {
        s = (plan->last_prepacked_s >= 2 && plan->last_prepacked_s <= plan->max_s)
            ? plan->last_prepacked_s : 16;
    }

    return dgemm_core_ex(plan, trans_a, OZAKI_NO_TRANS, 1, 1, M, N, K, alpha, A, lda, NULL, 0,
                         beta, C, ldc, s, cfg_in, crt_pipe_mode, m_l3_rows, use_nt_u8, 0,
                         post_enca_fn, post_enca_ctx, prof);
}

int ozaki_amx_dgemm_prepacked_b_ex(ozaki_amx_plan_t *plan, ozaki_trans_t trans_a,
                                   int M, int N, int K, double alpha,
                                   const double *A, int lda,
                                   double beta, double *C, int ldc, int s,
                                   const ozaki_amx_config_t *cfg_in,
                                   int crt_pipe_mode, int m_l3_rows, int use_nt_u8,
                                   ozaki_amx_profile_t *prof) {
    return ozaki_amx_dgemm_prepacked_b_sync_ex(plan, trans_a, M, N, K, alpha, A, lda,
                                               beta, C, ldc, s, cfg_in, crt_pipe_mode,
                                               m_l3_rows, use_nt_u8, NULL, NULL, prof);
}

int ozaki_amx_dgemm_coproc_tuned(ozaki_amx_plan_t *plan, int M, int N, int K,
                                 const double *A, int lda, const double *B, int ldb,
                                 double *C, int ldc, int s,
                                 const ozaki_amx_config_t *cfg_in,
                                 int crt_pipe_mode, int m_l3_rows, int use_nt_u8,
                                 ozaki_amx_profile_t *prof) {
    if (!plan || !A || !B || !C || M <= 0 || N <= 0 || K <= 0 || lda < K || ldb < N || ldc < N) {
        return -1;
    }
    return dgemm_core_ex(plan, OZAKI_NO_TRANS, OZAKI_NO_TRANS, 0, 0, M, N, K, 1.0, A, lda, B, ldb,
                         0.0, C, ldc, s, cfg_in, crt_pipe_mode, m_l3_rows, use_nt_u8, 0,
                         NULL, NULL, prof);
}

__attribute__((visibility("hidden")))
int ozaki_amx_scale_range_internal(ozaki_amx_plan_t *plan, int is_a, ozaki_trans_t trans,
                                   int K, int N, int j_start, int j_end,
                                   const double *mat, int ld, int s,
                                   int32_t *shift_out, uint8_t *fast_out) {
    if (!plan || !mat || K <= 0 || N <= 0) return -1;
    if (trans != OZAKI_NO_TRANS && trans != OZAKI_TRANS) return -1;
    int col_major = is_a ? (trans == OZAKI_TRANS) : (trans == OZAKI_NO_TRANS);
    if (ld < (col_major ? N : K)) return -1;
    if (j_start < 0 || j_end < j_start || j_end > N) return -1;
    if (s == 0) s = 16;
    const ozaki_amx_moduli_t *tbl = plan_get_table(plan, s);
    if (!tbl || s > plan->max_s) return -1;

    int Np = round_up_i(N, 32);
    if (Np > (is_a ? plan->max_m : plan->max_n)) return -1;
    if (j_start == j_end) return 0;

    int32_t *dst_shift = is_a ? plan->mu : plan->nu;
    uint8_t *dst_fast = is_a ? plan->row_fast : plan->col_fast;
    int err;
    if (is_a && trans == OZAKI_TRANS) {
        if (j_start != 0 || j_end != N) return -1;
        pack_a_ctx_t actx = {
            N, K, Np, 0, 0, 0, s, ld, mat, NULL, dst_shift, dst_fast, tbl, 1, 0, 0
        };
        err = run_pack_task(plan, task_scale_a_trans, &actx);
    } else {
        pack_b_ctx_t bctx = {
            K, N, 0, Np, 0, 0, s, ld, 0, Np, j_start, j_end,
            mat, NULL, NULL, dst_shift, dst_fast, tbl, 1
        };
        err = is_a ? run_pack_task(plan, task_scale_b_trans, &bctx)
                   : scale_b_for_pack(plan, trans, &bctx);
    }
    if (err) return err;

    size_t len = (size_t)(j_end - j_start);
    if (shift_out && shift_out != dst_shift) {
        memcpy(shift_out + j_start, dst_shift + j_start, len * sizeof(int32_t));
    }
    if (fast_out && fast_out != dst_fast) {
        memcpy(fast_out + j_start, dst_fast + j_start, len * sizeof(uint8_t));
    }
    return 0;
}

__attribute__((visibility("hidden")))
int ozaki_amx_dgemm_slab_internal(ozaki_amx_plan_t *plan, ozaki_trans_t trans_a,
                                  int M, int N, int K, double alpha,
                                  const double *A, int lda,
                                  double beta, double *C, int ldc, int s,
                                  const ozaki_amx_config_t *cfg_in,
                                  int m_l3_rows, int use_nt_u8, int slab_flags,
                                  ozaki_amx_profile_t *prof) {
    if (!plan || M <= 0 || N <= 0 || K <= 0 ||
        (trans_a != OZAKI_NO_TRANS && trans_a != OZAKI_TRANS)) return -1;
    if (A && lda < (trans_a == OZAKI_NO_TRANS ? K : M)) return -1;
    if (!(slab_flags & OZAKI_SLAB_MOD_ONLY) &&
        (!C || ldc < N || !isfinite(alpha) || !isfinite(beta))) return -1;
    if (s == 0) {
        s = (plan->last_prepacked_s >= 2 && plan->last_prepacked_s <= plan->max_s)
            ? plan->last_prepacked_s : 16;
    }
    return dgemm_core_ex(plan, trans_a, OZAKI_NO_TRANS, A ? 1 : 3, 0, M, N, K,
                         alpha, A, lda, NULL, 0, beta, C, ldc, s,
                         cfg_in, 0, m_l3_rows, use_nt_u8, slab_flags, NULL, NULL, prof);
}

int ozaki_amx_dgemm_coproc(ozaki_amx_plan_t *plan, int M, int N, int K,
                           const double *A, int lda, const double *B, int ldb,
                           double *C, int ldc, int s,
                           const ozaki_amx_config_t *cfg_in, int crt_pipe_mode,
                           ozaki_amx_profile_t *prof) {
    return ozaki_amx_dgemm_coproc_tuned(plan, M, N, K, A, lda, B, ldb, C, ldc, s,
                                        cfg_in, crt_pipe_mode, -1, 1, prof);
}

int ozaki_amx_dgemm(ozaki_amx_plan_t *plan, int M, int N, int K,
                    const double *A, int lda, const double *B, int ldb,
                    double *C, int ldc, int s,
                    const ozaki_amx_config_t *cfg_in, ozaki_amx_profile_t *prof) {
    if (cfg_in != NULL) {
        return ozaki_amx_dgemm_coproc_tuned(plan, M, N, K, A, lda, B, ldb, C, ldc, s,
                                            cfg_in, 0, -1, 11, prof);
    }
    int Mp = round_up_i(M, 32);
    int Np = round_up_i(N, 32);
    int Kp = round_up_i(K, 64);
    int nthreads = plan ? plan_active_nthreads(plan) : 1;
    int mode = 0;
    ozaki_amx_config_t auto_cfg = auto_select_cfg(Mp, Np, Kp, nthreads, &mode);
    return ozaki_amx_dgemm_coproc_tuned(plan, M, N, K, A, lda, B, ldb, C, ldc, s,
                                        &auto_cfg, mode, -1, 11, prof);
}

#include "amx/batch.inc"
#include "amx/int8.inc"
/* ============================================================================
 * Modular-Only AMX+Barrett Engine for Custom Moduli (Used by ZGEMM 2M 4k+1)
 * Writes uniform row-major tile-indexed residues: c_rem[(mp_abs * n_tiles_total + np_abs) * s * 1024 + t * 1024].
 * ============================================================================ */

static int init_mod_gemm_ctx(ozaki_amx_plan_t *plan, const ozaki_amx_moduli_t *tbl,
                             int M, int N, int K,
                             const int8_t *a_pack, const int8_t *b_pack,
                             uint8_t *c_rem_tile_out, size_t c_rem_bytes,
                             const ozaki_amx_config_t *cfg_in, int m_l3_rows, int flags,
                             ozaki_gemm_ctx_t *out_ctx, bool *out_l3_kb) {
    if (!plan || !tbl || !a_pack || !b_pack || !c_rem_tile_out) return -1;
    if (M <= 0 || N <= 0 || K <= 0) return -1;
    const int s = tbl->s;
    if (s < 2 || s > OZAKI_MAX_MODULI) return -1;

    int Mp = round_up_i(M, 32);
    int Np = round_up_i(N, 32);
    int Kp = round_up_i(K, 64);
    size_t req_crem = (size_t)s * (size_t)Mp * (size_t)Np;
    if (c_rem_bytes < req_crem) return -1;

    ozaki_amx_config_t cfg = clamp_cfg_for_plan(
        plan, adapt_cfg_for_shape(ozaki_normalize_cfg(cfg_in), Mp, Np, plan_active_nthreads(plan)));
    int K_tiles = Kp / 64;
    int kc_eff = compute_kc_eff(cfg.kc, Kp);
    int kc_tiles = kc_eff / 64;
    int num_kb_blocks = (K_tiles + kc_tiles - 1) / kc_tiles;
    int m_macros = (Mp + cfg.mc - 1) / cfg.mc;
    int n_macros = (Np + cfg.nc - 1) / cfg.nc;

    *out_ctx = (ozaki_gemm_ctx_t){
        .M = M, .N = N, .K = K, .Mp = Mp, .Np = Np, .Kp = Kp, .K_tiles = K_tiles, .s = s,
        .mc = cfg.mc, .nc = cfg.nc, .kc = kc_eff, .stream_b = cfg.stream_b,
        .m_l3_rows = m_l3_rows, .use_nt_u8 = flags,
        .m_macros = m_macros, .n_macros = n_macros,
        .tbl = tbl, .a_pack = a_pack, .b_pack = b_pack, .c_rem_global = c_rem_tile_out
    };
    *out_l3_kb = ((flags & 1024) != 0) && (num_kb_blocks >= 2);
    return 0;
}

int ozaki_amx_mod_gemm_only(ozaki_amx_plan_t *plan,
                            const ozaki_amx_moduli_t *tbl,
                            int M, int N, int K,
                            const int8_t *a_pack, const int8_t *b_pack,
                            uint8_t *c_rem_tile_out, size_t c_rem_bytes,
                            const ozaki_amx_config_t *cfg_in,
                            int m_l3_rows, int flags,
                            double *out_amx_ms) {
    ozaki_gemm_ctx_t mctx;
    bool use_l3_kb = false;
    if (init_mod_gemm_ctx(plan, tbl, M, N, K, a_pack, b_pack, c_rem_tile_out, c_rem_bytes,
                          cfg_in, m_l3_rows, flags, &mctx, &use_l3_kb) != 0) return -1;

    double t0 = now_ms();
    plan_run_parallel(plan, use_l3_kb ? task_ozaki_mod_only_l3_kblocked
                                      : task_ozaki_mod_only_all_slices, &mctx);
    double t1 = now_ms();
    if (out_amx_ms) *out_amx_ms = t1 - t0;
    return 0;
}

__attribute__((visibility("hidden")))
int ozaki_amx_mod_gemm_dual_internal(ozaki_amx_plan_t *plan,
                                     const ozaki_amx_moduli_t *tbl,
                                     int M, int N, int K,
                                     const int8_t *a0, const int8_t *b0, uint8_t *rem0,
                                     const int8_t *a1, const int8_t *b1, uint8_t *rem1,
                                     size_t c_rem_bytes,
                                     const ozaki_amx_config_t *cfg_in,
                                     int m_l3_rows, int flags, int accum_rem,
                                     ozaki_amx_worker_fn_t post_fn, void *post_ctx,
                                     double *out_amx_ms, double *out_crt_ms) {
    if (!a1 || !b1 || !rem1 || rem0 == rem1) return -1;
    ozaki_mod_dual_ctx_t dctx = {.post_fn = post_fn, .post_ctx = post_ctx};
    bool use_l3_kb = false;
    if (init_mod_gemm_ctx(plan, tbl, M, N, K, a0, b0, rem0, c_rem_bytes,
                          cfg_in, m_l3_rows, flags, &dctx.pass[0], &use_l3_kb) != 0) return -1;
    dctx.pass[0].accum_rem = (accum_rem != 0);
    dctx.pass[1] = dctx.pass[0];
    dctx.pass[1].a_pack = a1;
    dctx.pass[1].b_pack = b1;
    dctx.pass[1].c_rem_global = rem1;

    double t0 = now_ms();
    plan_run_parallel(plan, use_l3_kb ? task_ozaki_mod_dual_l3_kblocked
                                      : task_ozaki_mod_dual_all_slices, &dctx);
    double wall = now_ms() - t0;
    double tot = dctx.amx_ms_t0 + dctx.crt_ms_t0;
    double amx_share = (tot > 0.0) ? (dctx.amx_ms_t0 / tot) : 1.0;
    if (out_amx_ms) *out_amx_ms = wall * amx_share;
    if (out_crt_ms) *out_crt_ms = wall * (1.0 - amx_share);
    return 0;
}

#include "amx/syrk.inc"
