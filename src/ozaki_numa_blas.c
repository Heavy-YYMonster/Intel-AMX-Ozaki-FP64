#define _GNU_SOURCE

#include "ozaki_blas_internal.h"
#include "ozaki_asm_profile.h"
#include "ozaki_avx512_fp64.h"
#include "ozaki_pack_internal.h"
#include "ozaki_l2_geom.h"
#include "ozaki_x86_baseline.h"

#include <ctype.h>
#include <immintrin.h>
#include <math.h>
#include <pthread.h>
#include <sched.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#define OZAKI_MAX_COPY_WORKERS 64

#include "runtime/topology.inc"
#include "runtime/context.inc"
/* ============================================================================
 * 5. Helper Routines: alpha == 0 C Scaling, Adaptive s Selection, M Split
 * ============================================================================ */

/* Negative means invalid, zero means C is complete, positive requires a product.
 * Keep zero-size and scale-only calls independent of input storage and plans. */
static int prepare_output(int M, int N, int K, double alpha, double beta, double *C,
                          int ldc, int upper, ozaki_amx_profile_t *prof) {
    if (M < 0 || N < 0 || K < 0) return -1;
    if (M > INT32_MAX - 65536 || N > INT32_MAX - 65536 || K > INT32_MAX - 65536 ||
        (M && N && ldc > 0 && (size_t)ldc > PTRDIFF_MAX / sizeof(double) / (size_t)M))
        return OZAKI_ERR_WORKSPACE;
    if (M == 0 || N == 0) {
        if (prof) memset(prof, 0, sizeof(*prof));
        return 0;
    }
    if (!C || ldc < N || !isfinite(alpha) || !isfinite(beta)) return -1;
    if (K && alpha != 0.0) return 1;

    double t0 = now_ms();
    const __m512d vb = _mm512_set1_pd(beta);
    for (int i = 0; beta != 1.0 && i < M; ++i) {
        double *row = C + (size_t)i * ldc;
        int j = upper ? i : 0;
        if (beta == 0.0) {
            memset(row + j, 0, (size_t)(N - j) * sizeof(double));
        } else {
            for (; j <= N - 8; j += 8)
                _mm512_storeu_pd(row + j, _mm512_mul_pd(_mm512_loadu_pd(row + j), vb));
            for (; j < N; ++j) row[j] *= beta;
        }
    }
    if (prof) {
        memset(prof, 0, sizeof(*prof));
        prof->total_ms = now_ms() - t0;
    }
    return 0;
}

/* Called only for a non-empty product. Check row-major input extents
 * after applying the requested transpose, before any address arithmetic. */
static bool valid_real_input(const double *a, int ld, int rows, int cols, ozaki_trans_t trans) {
    return a && (unsigned)trans <= OZAKI_TRANS && ld >= (trans ? rows : cols) &&
           (size_t)ld <= PTRDIFF_MAX / sizeof(double) / (size_t)(trans ? cols : rows);
}

static const double *a_rows(const double *A, int lda, ozaki_trans_t trans, int row) {
    return A + (size_t)row * (trans == OZAKI_NO_TRANS ? lda : 1);
}

static const double *a_sub(const double *A, int lda, ozaki_trans_t trans, int row, int k_off) {
    return trans == OZAKI_NO_TRANS
        ? A + (size_t)row * lda + (size_t)k_off
        : A + (size_t)k_off * lda + (size_t)row;
}

static const double *b_sub(const double *B, int ldb, ozaki_trans_t trans, int k_off, int col) {
    return trans == OZAKI_NO_TRANS
        ? B + (size_t)k_off * ldb + (size_t)col
        : B + (size_t)col * ldb + (size_t)k_off;
}

static int b_scale_split(int n, int nt0, int nt1) {
    if (nt0 == nt1 || nt0 + nt1 <= 0) return (n / 2 / 64) * 64;
    double f0 = (double)nt0 / (double)(nt0 + nt1);
    int split = (((int)((double)n * f0 + 0.5) + 32) / 64) * 64;
    return split < 0 ? 0 : (split > n ? n : split);
}

/* Both sockets must receive a nonempty strip of 32-column panels. */
static int b_panel_split(int panels, int nt0, int nt1) {
    if (nt0 == nt1 || nt0 + nt1 <= 0) return panels / 2;
    double f0 = (double)nt0 / (double)(nt0 + nt1);
    int split = (int)((double)panels * f0 + 0.5);
    return split < 1 ? 1 : (split >= panels ? panels - 1 : split);
}

static int compute_m_split(int M, int nt0, int nt1) {
    if (nt1 <= 0 || M < 64) return M;
    double frac = (double)nt0 / (double)(nt0 + nt1);
    int m_align = (M >= 1024) ? 512 : 32;
    int m0 = (int)((double)M * frac + 0.5);
    m0 = ((m0 + m_align / 2) / m_align) * m_align;
    if (m0 < 32) m0 = 32;
    if (m0 >= M) return M;
    return m0;
}

static inline int combine_err_codes(int a, int b) {
    if (a == -1 || b == -1) return -1;
    return (a != 0) ? a : b;
}

typedef struct {
    ozaki_amx_plan_t *plan;
    int n_vecs;
    int vec_len;
    int ld;
    int is_col_major;
    const double *mat;
    ozaki_amx_mat_stats_t stats;
    int rc;
} s1_scan_mat_args_t;

static void s1_scan_mat_thunk(void *raw) {
    s1_scan_mat_args_t *a = (s1_scan_mat_args_t *)raw;
    a->rc = ozaki_amx_scan_mat_stats_f64(a->plan, a->n_vecs, a->vec_len, a->ld,
                                         a->is_col_major, a->mat, &a->stats);
}

static int check_a_locked(ozaki_blas_ctx_t *ctx, ozaki_amx_plan_t *single_plan,
                          int dual, int nt0, int nt1, int M, int K,
                          const double *A, int lda, ozaki_trans_t trans) {
    int cm = trans == OZAKI_TRANS;
    int thresh = ozaki_amx_illcond_spread_threshold();
    if (!dual || !ctx->plan0 || !ctx->plan1 || M < 64)
        return ozaki_amx_check_finite_and_spread_f64(single_plan, M, K, lda, cm, A, thresh, NULL);
    int r0 = compute_m_split(M, nt0, nt1);
    s1_scan_mat_args_t a1 = {
        .plan = ctx->plan1, .n_vecs = M - r0, .vec_len = K, .ld = lda,
        .is_col_major = cm, .mat = a_rows(A, lda, trans, r0)
    };
    ozaki_amx_mat_stats_t stats;
    s1_coord_launch(&ctx->s1_coord, s1_scan_mat_thunk, &a1);
    int rc = ozaki_amx_scan_mat_stats_f64(ctx->plan0, r0, K, lda, cm, A, &stats);
    s1_coord_wait(&ctx->s1_coord);
    if (rc || a1.rc) return -1;
    if (thresh > 0 && (stats.max_vec_spread >= thresh || a1.stats.max_vec_spread >= thresh))
        return OZAKI_AMX_ERR_ILLCOND;
    return 0;
}

typedef struct {
    ozaki_amx_plan_t *plan;
    ozaki_trans_t trans_a;
    int M, K, lda;
    const double *A;
    ozaki_trans_t trans_b;
    int N_total, b_start, b_end, ldb;
    const double *B;
    ozaki_amx_mat_stats_t sa, sb;
    long double ssq_a, ssq_b;
    int save_cache;
    int rc;
} s1_scan_ab_pair_args_t;

static void s1_scan_ab_pair_thunk(void *raw) {
    s1_scan_ab_pair_args_t *a = (s1_scan_ab_pair_args_t *)raw;
    a->rc = ozaki_amx_scan_ab_pair_stats_f64(a->plan, a->trans_a, a->M, a->K, a->A, a->lda,
                                             a->trans_b, a->N_total, a->b_start, a->b_end, a->B, a->ldb,
                                             &a->sa, &a->sb, &a->ssq_a, &a->ssq_b, a->save_cache);
}

static bool can_cache_b(const ozaki_blas_ctx_t *ctx, int m, int n) {
    return (size_t)n <= scan_cols(ctx->plan0_max_n, ctx->plan0_max_k) + (m ? 0 : ctx->plan0_max_m) &&
           (size_t)n <= scan_cols(ctx->plan1_max_n, ctx->plan1_max_k) + (m ? 0 : ctx->plan1_max_m);
}

static int scan_ab_stats_locked(ozaki_blas_ctx_t *ctx, int use_dual,
                                ozaki_amx_plan_t *single_plan,
                                ozaki_trans_t trans_a, ozaki_trans_t trans_b,
                                int M, int N, int K,
                                const double *A, int lda,
                                const double *B, int ldb,
                                int save_cache, int row1,
                                ozaki_amx_mat_stats_t *out_sa,
                                ozaki_amx_mat_stats_t *out_sb) {
    ozaki_amx_mat_stats_t sa_loc, sb_loc;
    memset(&sa_loc, 0, sizeof(sa_loc));
    memset(&sb_loc, 0, sizeof(sb_loc));
    int rc0 = 0, rc1 = 0;

    if (use_dual && ctx->plan0 && ctx->plan1 && (M == 0 || M >= 64) && N >= 64) {
        int nt0_eff = ozaki_amx_plan_active_nthreads(ctx->plan0);
        int nt1_eff = ozaki_amx_plan_active_nthreads(ctx->plan1);
        int M0 = compute_m_split(M, nt0_eff, nt1_eff);
        if (M0 <= 0) M0 = M / 2;
        if (M && M0 >= M) M0 = M - 1;
        int M1 = M - M0;
        const double *A0 = A;
        int j_split = b_scale_split(N, nt0_eff, nt1_eff);
        s1_scan_ab_pair_args_t p1 = {
            .plan = ctx->plan1, .trans_a = trans_a, .M = M1, .K = K, .lda = lda,
            .A = a_rows(A, lda, trans_a, row1 ? row1 : M0), .trans_b = trans_b,
            .N_total = N, .b_start = j_split, .b_end = N, .ldb = ldb, .B = B,
            .save_cache = save_cache
        };

        ozaki_amx_mat_stats_t sa0, sb0;
        long double ssq_a0 = 0.0L, ssq_b0 = 0.0L;
        s1_coord_launch(&ctx->s1_coord, s1_scan_ab_pair_thunk, &p1);
        rc0 = ozaki_amx_scan_ab_pair_stats_f64(ctx->plan0, trans_a, M0, K, A0, lda,
                                               trans_b, N, 0, j_split, B, ldb,
                                               &sa0, &sb0, &ssq_a0, &ssq_b0, save_cache);
        s1_coord_wait(&ctx->s1_coord);
        rc1 = p1.rc;

        int err = combine_err_codes(rc0, rc1);
        if (err != 0) return -1;

        ozaki_amx_merge_mat_stats(&sa0, ssq_a0, M0, &p1.sa, p1.ssq_a, M1, K, &sa_loc);
        ozaki_amx_merge_mat_stats(&sb0, ssq_b0, j_split, &p1.sb, p1.ssq_b, N - j_split, K, &sb_loc);

        if (save_cache && can_cache_b(ctx, M, N)) {
            double *am0 = ozaki_amx_plan_scan_amax_b_mut(ctx->plan0);
            double *l20 = ozaki_amx_plan_scan_log2_b_mut(ctx->plan0);
            double *am1 = ozaki_amx_plan_scan_amax_b_mut(ctx->plan1);
            double *l21 = ozaki_amx_plan_scan_log2_b_mut(ctx->plan1);
            if (am0 && l20 && am1 && l21) {
                if (j_split < N) {
                    memcpy(am0 + j_split, am1 + j_split, (size_t)(N - j_split) * sizeof(double));
                    memcpy(l20 + j_split, l21 + j_split, (size_t)(N - j_split) * sizeof(double));
                }
                if (j_split > 0) {
                    memcpy(am1, am0, (size_t)j_split * sizeof(double));
                    memcpy(l21, l20, (size_t)j_split * sizeof(double));
                }
                ozaki_amx_plan_mark_scan_b_valid(ctx->plan0, trans_b, K, N, 0, N, B, ldb, M != 0);
                ozaki_amx_plan_mark_scan_b_valid(ctx->plan1, trans_b, K, N, 0, N, B, ldb, M != 0);
            }
        }
    } else {
        ozaki_amx_plan_t *p = single_plan ? single_plan : ctx->plan0;
        rc0 = ozaki_amx_scan_ab_pair_stats_f64(p, trans_a, M, K, A, lda,
                                               trans_b, N, 0, N, B, ldb,
                                               &sa_loc, &sb_loc, NULL, NULL, save_cache);
        if (rc0 != 0) return -1;
    }

    if (out_sa) *out_sa = sa_loc;
    if (out_sb) *out_sb = sb_loc;

    int thresh = ozaki_amx_illcond_spread_threshold();
    if (thresh > 0 && (sa_loc.max_vec_spread >= thresh || sb_loc.max_vec_spread >= thresh)) {
        return OZAKI_AMX_ERR_ILLCOND;
    }
    return 0;
}

static int dispatch_avx512_dgemm_locked(ozaki_blas_ctx_t *ctx, int use_dual,
                                         ozaki_amx_plan_t *single_plan,
                                         ozaki_trans_t trans_a, ozaki_trans_t trans_b,
                                         int M, int N, int K,
                                         double alpha, const double *A, int lda,
                                         const double *B, int ldb,
                                         double beta, double *C, int ldc,
                                         double t_all0, ozaki_amx_profile_t *prof) {
    ozaki_amx_record_fallback_internal();
    int ta = (trans_a == OZAKI_TRANS) ? OZAKI_CBLAS_TRANS : OZAKI_CBLAS_NO_TRANS;
    int tb = (trans_b == OZAKI_TRANS) ? OZAKI_CBLAS_TRANS : OZAKI_CBLAS_NO_TRANS;
    int rc;
    if (use_dual && ctx->plan0 && ctx->plan1) {
        rc = ozaki_avx512_dgemm_dual(ctx->plan0, ctx->plan1, OZAKI_ROW_MAJOR,
                                     ta, tb, (size_t)M, (size_t)N, (size_t)K,
                                     alpha, A, (size_t)lda, B, (size_t)ldb,
                                     beta, C, (size_t)ldc);
    } else {
        ozaki_amx_plan_t *p = single_plan ? single_plan : ctx->plan0;
        rc = ozaki_avx512_dgemm_plan(p, OZAKI_ROW_MAJOR,
                                     ta, tb, (size_t)M, (size_t)N, (size_t)K,
                                     alpha, A, (size_t)lda, B, (size_t)ldb,
                                     beta, C, (size_t)ldc);
    }
    if (rc == 0 && prof) {
        memset(prof, 0, sizeof(*prof));
        prof->total_ms = now_ms() - t_all0;
    }
    return rc;
}

static int dispatch_avx512_dsyrk_locked(ozaki_blas_ctx_t *ctx, int use_dual,
                                         int eff_nt0, int eff_nt1,
                                         int N, int K,
                                         double alpha, const double *A, int lda,
                                         double beta, double *C, int ldc,
                                         double t_all0, ozaki_amx_profile_t *prof) {
    ozaki_amx_record_fallback_internal();
    if (ctx->plan0) ozaki_amx_plan_set_active_window(ctx->plan0, 0, eff_nt0);
    if (use_dual && ctx->plan1 && eff_nt1 > 0) {
        ozaki_amx_plan_set_active_window(ctx->plan1, 0, eff_nt1);
    }
    int rc;
    if (use_dual && ctx->plan0 && ctx->plan1 && eff_nt1 > 0) {
        rc = ozaki_avx512_dsyrk_lower_dual(ctx->plan0, ctx->plan1, OZAKI_CBLAS_NO_TRANS,
                                           (size_t)N, (size_t)K, alpha,
                                           A, (size_t)lda, beta, C, (size_t)ldc);
    } else {
        rc = ozaki_avx512_dsyrk_lower_plan(ctx->plan0, OZAKI_CBLAS_NO_TRANS,
                                           (size_t)N, (size_t)K, alpha,
                                           A, (size_t)lda, beta, C, (size_t)ldc);
    }
    if (ctx->plan0) ozaki_amx_plan_set_active_window(ctx->plan0, 0, 0);
    if (ctx->plan1) ozaki_amx_plan_set_active_window(ctx->plan1, 0, 0);
    if (rc == 0 && prof) {
        memset(prof, 0, sizeof(*prof));
        prof->total_ms = now_ms() - t_all0;
    }
    return rc;
}

static void compute_outer_tile_dims_nt(const ozaki_blas_ctx_t *ctx, int nt0_eff, int nt1_eff,
                                       int K, int s_est,
                                       int *out_m_tile, int *out_n_tile) {
    const bool dual = nt0_eff > 0 && nt1_eff > 0;
    int m_tile = ctx->user_max_m_tile ? ctx->user_max_m_tile : dual ? 16384 : 8192;
    int n_tile = ctx->user_max_n_tile ? ctx->user_max_n_tile : K > 16384 ? 8192 : 16384;

    /* Preserve the existing two automatic footprints. Shallow trailing
     * updates also budget the full M x N residue grid on each socket. */
    if (!ctx->user_max_m_tile && !ctx->user_max_n_tile) {
        const bool shallow = K <= 3072;
        if (shallow) m_tile = n_tile = 24576;
        const size_t kp = (size_t)round_up_i(K < 64 ? 64 : K, 64);
        const size_t sb = (size_t)(s_est > 0 ? s_est : 16);
        const int max_nt = nt0_eff > nt1_eff ? nt0_eff : nt1_eff;
        const int total = nt0_eff + nt1_eff;
        for (;;) {
            size_t rows = dual ? ((size_t)m_tile * max_nt + total - 1) / total : (size_t)m_tile;
            size_t estimate = sb * ((rows + n_tile) * kp + (shallow ? rows * n_tile : 0));
            if (estimate <= (10ULL << 30)) break;
            int *side = n_tile >= m_tile ? &n_tile : &m_tile;
            if (*side <= 128) break;
            *side = *side / 64 * 32;
        }
    }
    *out_m_tile = m_tile;
    *out_n_tile = n_tile;
}

static void compute_outer_tile_dims(const ozaki_blas_ctx_t *ctx, int K, int s_est,
                                    int *out_m_tile, int *out_n_tile) {
    compute_outer_tile_dims_nt(ctx, ctx->nt0, (ctx->num_sockets == 2) ? ctx->nt1 : 0,
                               K, s_est, out_m_tile, out_n_tile);
}

#include "runtime/prepack.inc"
#include "runtime/workspace.inc"
/* ============================================================================
 * 7. Public NUMA DGEMM & Stationary Prepack-B Entry Points
 * ============================================================================ */

typedef struct {
    int start0, nt0, start1, nt1;
    int restore;
    cpu_set_t saved;
} gemm_window_t;

static void select_window(int nt, int start, int count, int *begin, int *active) {
    if (nt <= 0 || count <= 0) {
        *begin = *active = 0;
        return;
    }
    *begin = start < 0 ? 0 : (start >= nt ? nt - 1 : start);
    *active = count > nt - *begin ? nt - *begin : count;
}

static int begin_gemm_window(ozaki_blas_ctx_t *ctx, gemm_window_t *w, int prepacked,
                             int subset, int start0, int count0, int start1, int count1) {
    int nt1 = ctx->num_sockets == 2 && (!prepacked || ctx->prepacked_dual) ? ctx->nt1 : 0;
    w->nt0 = ctx->nt0;
    w->nt1 = nt1;
    if (!subset || (count0 <= 0 && count1 <= 0)) return 0;
    if (prepacked && count1 > 0 && nt1 <= 0) return -1;
    select_window(ctx->nt0, start0, count0, &w->start0, &w->nt0);
    select_window(nt1, start1, count1, &w->start1, &w->nt1);
    if (w->nt0 <= 0 && w->nt1 <= 0) return -1;
    if (w->nt0 != ctx->nt0 || w->nt1 != nt1) {
        w->restore = pthread_getaffinity_np(pthread_self(), sizeof(w->saved), &w->saved) == 0;
        (void)ozaki_amx_pin_cpu(w->nt0 ? ctx->cpus0[w->start0] : ctx->cpus1[w->start1]);
    }
    return 0;
}

static void end_gemm_window(ozaki_blas_ctx_t *ctx, const gemm_window_t *w) {
    if (ctx->plan0) {
        ozaki_amx_plan_invalidate_scan_cache(ctx->plan0);
        ozaki_amx_plan_set_active_window(ctx->plan0, 0, 0);
    }
    if (ctx->plan1) {
        ozaki_amx_plan_invalidate_scan_cache(ctx->plan1);
        ozaki_amx_plan_set_active_window(ctx->plan1, 0, 0);
    }
    if (w->restore) (void)pthread_setaffinity_np(pthread_self(), sizeof(w->saved), &w->saved);
    pthread_mutex_unlock(&ctx->lock);
}

/* One prepack per N-slab, then stream M through the same packed B.
 * The independent single-plan API tunes B for each slab (including the tail).
 * Stationary B bypasses packing and keeps the original kc. */
typedef struct {
    ozaki_amx_plan_t *plan;
    int dual, m_tile, n_tile, s;
    const ozaki_amx_config_t *override;
    const ozaki_amx_config_t *b_cfg;
    const gemm_tuning_t *grid;
    int independent, crt_pipe, first_packed, cached_b, row1, reuse, auto_bytes;
} gemm_tiles_t;

/* Publish only the next B panel to the consume-once scale cache. The
 * previous panel is dead and each unread panel starts at offset >= n. */
static void cache_panel(ozaki_amx_plan_t *plan, int offset, ozaki_trans_t trans,
                        int k, int n, const double *b, int ldb) {
    if (offset) {
        double *amax = ozaki_amx_plan_scan_amax_b_mut(plan);
        double *norm = ozaki_amx_plan_scan_log2_b_mut(plan);
        memcpy(amax, amax + offset, (size_t)n * sizeof(*amax));
        memcpy(norm, norm + offset, (size_t)n * sizeof(*norm));
    }
    ozaki_amx_plan_mark_scan_b_valid(plan, trans, k, n, 0, n, b, ldb, 1);
}

static int run_gemm_tiles(ozaki_blas_ctx_t *ctx, const gemm_tiles_t *tiles,
                          ozaki_trans_t trans_a, ozaki_trans_t trans_b, int M, int N, int K,
                          double alpha, const double *A, int lda, const double *B, int ldb,
                          double beta, double *C, int ldc, ozaki_amx_profile_t *acc) {
    int mt = tiles->m_tile, nt = tiles->n_tile;
    for (int j = 0, nb; j < N; j += nb) {
        nb = N - j < nt ? N - j : nt;
        int kc;
        if (tiles->first_packed && j == 0) {
            kc = tiles->b_cfg->kc;
        } else if (B) {
            const double *bj = B + (size_t)j * (trans_b == OZAKI_NO_TRANS ? 1 : ldb);
            if (tiles->cached_b) {
                int offset = tiles->first_packed ? j - nt : j;
                cache_panel(tiles->plan, offset, trans_b, K, nb, bj, ldb);
                if (tiles->dual) cache_panel(ctx->plan1, offset, trans_b, K, nb, bj, ldb);
            }
            ozaki_amx_config_t cfg = tiles->b_cfg
                ? *tiles->b_cfg
                : resolve_b_pack_cfg(ozaki_amx_plan_active_nthreads(tiles->plan), 1,
                                     M < mt ? M : mt, nb, K, tiles->override);
            double sb = 0, eb = 0;
            int rc = prepack_b_plan_locked(ctx, tiles->plan, trans_b, K, nb, bj, ldb, tiles->s,
                                           &cfg, tiles->dual, &sb, &eb);
            if (rc) return rc;
            acc->scale_b_ms += sb;
            acc->encode_pack_b_ms += eb;
            kc = cfg.kc;
        } else {
            kc = ctx->prepacked_kc;
        }
        /* Fixed row ranges keep each socket on its own A/C half. Reverse
         * the next panel walk so the last packed A is its first tile. */
        int reverse = tiles->reuse && M > mt && ((j / nt) & 1);
        for (int p = 0, mb; p < M; p += mb) {
            int i = reverse ? M - mt - p : p;
            mb = M - i < mt ? M - i : mt;
            int row = tiles->row1 ? i / 2 : i;
            bool packed = !p && (tiles->first_packed || (tiles->reuse && j));
            int crt = tiles->independent ? tiles->crt_pipe : resolve_env_crt_pipe(alpha, beta);
            ozaki_amx_profile_t sub = {0};
            int rc = run_prepacked_tile_plan_locked(ctx, tiles->plan, trans_a, mb, nb, K,
                alpha, packed ? NULL : a_rows(A, lda, trans_a, row), lda, beta,
                C + (size_t)row * ldc + j, ldc, tiles->s, tiles->override, kc, tiles->row1, tiles->grid,
                tiles->auto_bytes, tiles->dual, tiles->independent, crt, 0, &sub);
            if (rc) return rc;
            acc->encode_pack_a_ms += sub.encode_pack_a_ms;
            acc->amx_gemm_mod_ms += sub.amx_gemm_mod_ms;
            acc->ifma_crt_ms += sub.ifma_crt_ms;
        }
    }
    return 0;
}

static int run_gemm_tiles_kslab(ozaki_blas_ctx_t *ctx, const gemm_tiles_t *tiles, int nk,
                                ozaki_trans_t trans_a, ozaki_trans_t trans_b, int M, int N, int K,
                                double alpha, const double *A, int lda, const double *B, int ldb,
                                double beta, double *C, int ldc, ozaki_amx_profile_t *acc) {
    const int mt = tiles->m_tile, nt = tiles->n_tile;
    const int tm = (M + mt - 1) / mt;
    int packed_a_slab = -1, packed_a_kc = 0;
    if (tm == 1) {
        double sa = 0.0;
        int rc = scale_a_plan_locked(ctx, tiles->plan, trans_a, M, K, A, lda, tiles->s,
                                     tiles->dual, &sa);
        if (rc) return rc;
        acc->scale_a_ms += sa;
    }
    for (int j = 0, nb; j < N; j += nb) {
        nb = N - j < nt ? N - j : nt;
        double sb = 0.0;
        int rc = scale_b_plan_locked(ctx, tiles->plan, trans_b, K, nb,
                                     b_sub(B, ldb, trans_b, 0, j), ldb, tiles->s,
                                     tiles->dual, &sb);
        if (rc) return rc;
        acc->scale_b_ms += sb;
        int packed_b_slab = -1, packed_b_kc = 0;
        for (int i = 0, mb; i < M; i += mb) {
            mb = M - i < mt ? M - i : mt;
            if (tm > 1) {
                double sa = 0.0;
                rc = scale_a_plan_locked(ctx, tiles->plan, trans_a, mb, K,
                                         a_sub(A, lda, trans_a, i, 0), lda, tiles->s,
                                         tiles->dual, &sa);
                if (rc) return rc;
                acc->scale_a_ms += sa;
            }
            int rev_k = (tm > 1) ? ((i / mt) & 1) : ((j / nt) & 1);
            for (int step = 0; step < nk; ++step) {
                int idx = rev_k ? (nk - 1 - step) : step;
                int k_off = 0, ks = 0;
                ozaki_k_slab_span(K, nk, idx, &k_off, &ks);
                ozaki_amx_config_t cfg = tiles->b_cfg
                    ? *tiles->b_cfg
                    : resolve_b_pack_cfg(ozaki_amx_plan_active_nthreads(tiles->plan), 1,
                                         mb, nb, ks, tiles->override);
                int kc = cfg.kc;
                if (idx != packed_b_slab || kc != packed_b_kc) {
                    double eb = 0.0;
                    rc = encode_b_plan_locked(ctx, tiles->plan, trans_b, ks, nb,
                                              b_sub(B, ldb, trans_b, k_off, j), ldb,
                                              tiles->s, &cfg, tiles->dual, &eb);
                    if (rc) return rc;
                    acc->encode_pack_b_ms += eb;
                    packed_b_slab = idx;
                    packed_b_kc = kc;
                }
                bool reuse_a = (tm == 1 && idx == packed_a_slab && kc == packed_a_kc);
                int slab_flags = OZAKI_SLAB_GIVEN_A |
                                 (step + 1 < nk ? OZAKI_SLAB_MOD_ONLY : 0) |
                                 (step > 0 ? OZAKI_SLAB_ACCUM : 0);
                ozaki_amx_profile_t sub = {0};
                rc = run_prepacked_tile_plan_locked(
                    ctx, tiles->plan, trans_a, mb, nb, ks,
                    alpha, reuse_a ? NULL : a_sub(A, lda, trans_a, i, k_off), lda,
                    beta, C + (size_t)i * ldc + j, ldc, tiles->s, tiles->override,
                    kc, 0, tiles->grid, tiles->auto_bytes, tiles->dual,
                    tiles->independent, 0, slab_flags, &sub);
                if (rc) return rc;
                if (tm == 1) {
                    packed_a_slab = idx;
                    packed_a_kc = kc;
                }
                acc->encode_pack_a_ms += sub.encode_pack_a_ms;
                acc->amx_gemm_mod_ms += sub.amx_gemm_mod_ms;
                acc->ifma_crt_ms += sub.ifma_crt_ms;
            }
        }
    }
    return 0;
}

/* Each worker keeps up to 1 MiB of byte partials across KC=1024
 * slabs. One 32-column strip of B costs 32 KiB per slab. */
__attribute__((visibility("hidden")))
int ozaki_blas_select_byte_grid_internal(int nt, int m_sock, int n, int k,
                                         int extra_flags,
                                         ozaki_amx_config_t *out_cfg,
                                         int *out_ml3, int *out_flags) {
    if (nt <= 0 || m_sock <= 0 || n <= 0 || k < 2048 || extra_flags >= 0)
        return 0;
    static const char *const overrides[] = {
        "OZAKI_FLAGS", "OZAKI_EXTRA_FLAGS", "OZAKI_KC", "OZAKI_MC", "OZAKI_NC",
        "OZAKI_STREAM_B", "OZAKI_ML3", "OZAKI_ML3_SB", "OZAKI_NL3_SB",
        "OZAKI_PM_CAP", "OZAKI_MACRO_ROW", "OZAKI_L3_KB", "OZAKI_T_BAR",
        "OZAKI_KB_BAR", "OZAKI_NO_KB_ZIGZAG", "OZAKI_SB_ORDER", "OZAKI_L3_PF2"
    };
    for (size_t i = 0; i < sizeof(overrides) / sizeof(*overrides); ++i) {
        int present = 0;
        (void)ozaki_parse_env_int(overrides[i], 0, &present);
        if (present) return 0;
    }

    int rows = (m_sock - 1) / 32 + 1;
    int cols = (n - 1) / 32 + 1;
    size_t a_bytes = (size_t)rows * 32u * (size_t)k;
    size_t ab_bytes = (size_t)(rows + cols) * 32u * (size_t)k;
    /* Dynamic L3 thresholds from startup sysfs read (exact 56/40/16 MiB for a 60 MiB L3). */
    const size_t l3_bytes = g_ozaki_l3_bytes;
    const size_t l3_cap   = (l3_bytes * 14u) / 15u;
    int best_pm = 0, best_height = 0, best_width = 0;

    /* Monotone A+B working-set floor (640 KiB/worker, capped at 20 MiB):
     * below this threshold R stays L2/L3 resident; fixes the K=4095->4096 cliff. */
    if (ab_bytes <= (size_t)(nt < 32 ? nt : 32) * (5u << 17)) {
        return 0;
    }

    /* Preserve full-group wide-panel A sharing when power-of-two pm keeps width >= 12
     * (e.g., 16K^3/32K^3 at 64c), while letting lower-width traps (16K^3 48c w=11)
     * fall through to the Frontier D divisor search below. */
    if (k >= 4096 && ab_bytes > (size_t)nt * (5u << 20) && 2 * cols > 3 * rows && rows < 2 * cols) {
        int pm = 1;
        while (pm < 8 && nt % (2 * pm) == 0 && rows >= 64 * pm &&
               cols <= 16 * (nt / (2 * pm)))
            pm *= 2;
        int pn = nt / pm;
        if (cols >= 8 * pn && rows >= 32 * pm) {
            int nn = 1 + (cols - 1) / (16 * pn);
            int width = 1 + (cols - 1) / (nn * pn);
            if (width >= 12) {
                int nm = 1 + (rows - 1) / ((1024 / width) * pm);
                best_pm = pm;
                best_width = width;
                best_height = 1 + (rows - 1) / (nm * pm);
            }
        }
    }

    /* Frontier D Pareto-filtered divisor search over all pm | nt in [1, min(nt, 15)].
     * Drops any candidate dominated by a strictly wider candidate with no increase
     * in either M-band count (nm) or N-band count (nn), then scores with the existing
     * L3-aware traffic metric and tie-breakers. */
    typedef struct {
        int pm, pn, height, width, nm, nn;
        size_t vol;
    } bg_cand_t;
    bg_cand_t cands[16];
    int ncands = 0;
    int max_pm = (nt < 15) ? nt : 15;
    if (!best_pm) for (int pm = 1; pm <= max_pm; ++pm) {
        if (nt % pm != 0) continue;
        int pn = nt / pm;
        if (cols < 8 * pn || rows < pm) continue;
        int nn = 1 + (cols - 1) / (16 * pn);
        int width = 1 + (cols - 1) / (nn * pn);
        int max_h = 1024 / width;
        if (max_h < 1) continue;
        int nm = 1 + (rows - 1) / (max_h * pm);
        int height = 1 + (rows - 1) / (nm * pm);
        if (height * width > 1024) continue;
        size_t b_sb = (size_t)width * (size_t)pn * 32u * (size_t)k;
        bool l3_a = (nm == 1) && (a_bytes + b_sb <= l3_cap);
        size_t vol = (size_t)(l3_a ? 1 : nn) * (size_t)rows +
                     (size_t)nm * (size_t)cols;
        cands[ncands++] = (bg_cand_t){pm, pn, height, width, nm, nn, vol};
    }
    if (!best_pm) {
        size_t best_vol = 0;
        int best_s1 = 0, best_t1 = 0, best_t2 = 0;
        for (int ci = 0; ci < ncands; ++ci) {
            const bg_cand_t *c = &cands[ci];
            bool dominated = false;
            for (int di = 0; di < ncands; ++di) {
                const bg_cand_t *d = &cands[di];
                if (d->width > c->width && d->nm <= c->nm && d->nn <= c->nn) {
                    dominated = true;
                    break;
                }
            }
            if (dominated) continue;
            int s1 = (c->nm == 1 && c->nn == 1) ? 0 : 1;
            int t1 = c->nn;
            int t2 = -c->width;
            if (!best_pm || c->vol < best_vol ||
                (c->vol == best_vol && (s1 < best_s1 ||
                 (s1 == best_s1 && (t1 < best_t1 ||
                  (t1 == best_t1 && (t2 < best_t2 ||
                   (t2 == best_t2 && c->pm < best_pm)))))))) {
                best_vol = c->vol;
                best_s1 = s1;
                best_t1 = t1;
                best_t2 = t2;
                best_pm = c->pm;
                best_height = c->height;
                best_width = c->width;
            }
        }
    }
    if (!best_pm) return 0;

    int pn = nt / best_pm;
    int raw_ml3 = (best_height * best_pm) | ((best_width * pn) << 16);
    int raw_flags = OZAKI_L3_GRID_FLAGS(best_pm);
    ozaki_amx_config_t cfg = ozaki_amx_default_config();
    cfg.kc = 1024;
    int ml3 = raw_ml3, flags = raw_flags;
    apply_env_tuning_overrides(&cfg, &ml3, &flags, extra_flags, 1);
    if (cfg.kc != 1024 || !cfg.stream_b || ml3 != raw_ml3 || flags != raw_flags)
        return 0;
    if (out_cfg) *out_cfg = cfg;
    if (out_ml3) *out_ml3 = ml3;
    if (out_flags) *out_flags = flags | OZAKI_BYTE_PARTIALS;
    return 1;
}

static bool byte_grid(const ozaki_blas_ctx_t *ctx, int nt0, int nt1,
                      int m, int n, int k, size_t scratch_i32_tiles, gemm_tuning_t *grid) {
    int nt = nt0 > 0 ? nt0 : nt1;
    int m_sock = m;
    if (nt0 > 0 && nt1 > 0) {
        int m0 = compute_m_split(m, nt0, nt1);
        m_sock = m0 > m - m0 ? m0 : m - m0;
    }
    if (!ozaki_blas_select_byte_grid_internal(
            nt, m_sock, n, k, ctx->extra_flags,
            &grid->cfg, &grid->ml3, &grid->flags))
        return false;
    grid->ml3 = ozaki_byte_l2_refine_ml3_l2(
        (m_sock - 1) / 32 + 1, (n - 1) / 32 + 1, nt, grid->flags, grid->cfg.kc,
        scratch_i32_tiles, grid->ml3, ozaki_amx_l2_kib(), NULL);
    return true;
}


static int proportional_cap(int rows, int total, int active) {
    int64_t n = (int64_t)rows * total / active;
    return n > INT32_MAX ? INT32_MAX : (int)n;
}

static int dgemm_numa_internal(ozaki_blas_ctx_t *ctx,
                               ozaki_trans_t trans_a, ozaki_trans_t trans_b,
                               int M, int N, int K,
                               double alpha, const double *A, int lda,
                               const double *B, int ldb,
                               double beta, double *C, int ldc,
                               int s,
                               ozaki_workspace_t *ws, int use_subset,
                               int s0_start_tid, int s0_active_nt,
                               int s1_start_tid, int s1_active_nt,
                               const ozaki_amx_config_t *cfg_override,
                               ozaki_amx_profile_t *prof) {
    if (!ctx) return -1;
    int ready = prepare_output(M, N, K, alpha, beta, C, ldc, 0, prof);
    if (ready <= 0) return ready;
    if (!valid_real_input(A, lda, M, K, trans_a) ||
        !valid_real_input(B, ldb, K, N, trans_b)) return -1;
    if (s != 0 && (s < 2 || s > OZAKI_MAX_MODULI)) return -1;

    if (ctx_recover_after_fork(ctx) != 0) return -1;
    ctx_lock(ctx);
    double t_all0 = now_ms();
    int ret = -1;
    bool explicit_ws = (ws != NULL);
    ozaki_workspace_t ctx_ws = {0};
    if (!ws) {
        if (ctx_budget_limit(ctx, &ctx_ws) > 0) ws = &ctx_ws;
    }
    size_t limit = workspace_limit(ws, ctx->num_sockets == 2);
    last_required = 0;
    if (limit) trim_aux();
    if (!ozaki_blas_ctx_controls_match_internal(ctx)) {
        if (ws) ws->retained_bytes = total_retained_bytes_locked(ctx);
        pthread_mutex_unlock(&ctx->lock);
        return -1;
    }
    gemm_window_t w = {0};
    bool shared = false, compact = false;
    int nk = 1, k_max = K;
    if (begin_gemm_window(ctx, &w, 0, use_subset, s0_start_tid, s0_active_nt,
                          s1_start_tid, s1_active_nt)) goto done;
    if (!use_subset)
        ozaki_select_concurrency(OZAKI_OP_DGEMM, M, N, K, s > 0 ? s : 16,
                                 ctx->nt0, w.nt1, &w.nt0, &w.nt1);
    int m_tile = 0, n_tile = 0;
    compute_outer_tile_dims_nt(ctx, w.nt0, w.nt1, K, (s > 0) ? s : 16, &m_tile, &n_tile);

    /* The user can set a 32-column-aligned cap. It may split a 64-column
     * norm reduction that the budget planner would otherwise keep intact. */
    int original_n_tile = n_tile;
    int dual_req = (w.nt0 > 0 && w.nt1 > 0);
    int s1_only  = (w.nt0 == 0 && w.nt1 > 0);
    int s_eff = s ? s : 16;
    int s_plan = (limit || s_eff > ctx->default_max_s) ? s_eff : ctx->default_max_s;
    /* When an uncapped narrow-N call (e.g. recursive LU TRSM N=2048) runs on a
     * context holding a large wide-N plan (N > 4*req), tile M to live plan height. */
    bool clamped_live_m = false;
    if (!limit && !use_subset && !s1_only && N <= n_tile && M > 0 && ctx->plan0 &&
        !ctx->shared_b[0] && !ctx->compact_scratch[0] &&
        (int64_t)ctx->plan0_max_n > 4LL * (int64_t)N &&
        ctx->plan0_max_n >= N && ctx->plan0_max_k >= K && ctx->plan0_max_s >= s_plan &&
        (!dual_req || (ctx->plan1 && !ctx->shared_b[1] && !ctx->compact_scratch[1] &&
                       ctx->plan1_max_n >= N && ctx->plan1_max_k >= K && ctx->plan1_max_s >= s_plan))) {
        int c0 = dual_req ? proportional_cap(ctx->plan0_max_m, w.nt0 + w.nt1, w.nt0) & ~31 : ctx->plan0_max_m;
        int c1 = dual_req ? proportional_cap(ctx->plan1_max_m, w.nt0 + w.nt1, w.nt1) & ~31 : c0;
        int live_m = c0 < c1 ? c0 : c1;
        if (live_m >= (dual_req ? 4096 : 2048) && M > live_m) {
            if (m_tile > live_m) m_tile = live_m;
            clamped_live_m = true;
        }
    }
    bool can_bytes = OZAKI_ASM_PROFILE == OZAKI_ASM_B && !cfg_override &&
                     (!w.nt0 || !w.nt1 || w.nt0 == w.nt1) &&
                     !resolve_env_crt_pipe(alpha, beta);
    if (!limit && !clamped_live_m && can_bytes && !use_subset && !s1_only &&
        !ctx->user_max_m_tile && !ctx->user_max_n_tile &&
        K >= 4096 && (m_tile < M || n_tile < N)) {
        int pm = M < 16384 ? M : 16384;
        int pn = N < 16384 ? N : 16384;
        int pnk = 1, pkmax = K;
        bool pshared = false, pcmp = false;
        size_t soft_lim = (dual_req ? 24ULL : 12ULL) << 30;
        ozaki_workspace_t pws = {.mode = OZAKI_WS_PERFORMANCE, .max_bytes = 0};
        if (select_workspace(ctx, &pws, M, N, K, s_plan, w.nt0, w.nt1, soft_lim,
                             false, true, true, &pm, &pn, &pnk, &pkmax, &pshared, &pcmp) == 0 &&
            (pnk > 1 || (pm >= m_tile && pn >= n_tile && (pm > m_tile || pn > n_tile)))) {
            m_tile = pm; n_tile = pn; nk = pnk; k_max = pkmax;
            shared = false; compact = false;
        }
    }
    if (limit && select_workspace(ctx, ws, M, N, K, s_plan, w.nt0, w.nt1, limit,
                               dual_req && w.nt0 == w.nt1, can_bytes, false,
                               &m_tile, &n_tile, &nk, &k_max, &shared, &compact)) {
        ret = OZAKI_ERR_WORKSPACE;
        goto done;
    }
    if (ws) {
        ws->m_tile = M < m_tile ? M : m_tile;
        ws->n_tile = N < n_tile ? N : n_tile;
    }
    bool recuts_b = original_n_tile < N && original_n_tile % 64 && original_n_tile != n_tile;
    int is_tiled = (M > m_tile || N > n_tile || nk > 1);
    ctx->prepacked_valid = 0;

    /* Freeze KC before the first pack, including any short outer panels. */
    int max_m_blk = M < m_tile ? M : m_tile;
    int max_n_blk = N < n_tile ? N : n_tile;
    bool columns = limit && M <= m_tile &&
                   w.nt0 == w.nt1 && n_tile % 128 == 0 && N % n_tile == 0;
    gemm_tuning_t grid = {0};

    /* Fast path: Single-socket & single outer tile -> direct ozaki_amx_dgemm_ex */
    if (!limit && !dual_req && !is_tiled) {
        int s_req = (s > 0) ? s : s_plan;
        if (ensure_single_plan(ctx, s1_only, M, N, K, s_req, NULL)) goto done;
        ozaki_amx_plan_t *p = s1_only ? ctx->plan1 : ctx->plan0;
        int p_nt = s1_only ? w.nt1 : w.nt0;
        ozaki_amx_plan_set_active_window(p, s1_only ? w.start1 : w.start0, p_nt);
        bool bytes = can_bytes &&
                     byte_grid(ctx, w.nt0, w.nt1, max_m_blk, max_n_blk, K,
                               ozaki_amx_plan_scratch_tiles(p), &grid);
        gemm_tuning_t t = bytes ? grid : tune_gemm(ctx, p_nt, 1, M, N, K, cfg_override);
        int crt_pipe = resolve_env_crt_pipe(alpha, beta);
        maybe_print_verbose_cfg(ctx, M, N, K, s_req, &t.cfg, t.ml3, t.flags, crt_pipe);
        ret = ozaki_amx_dgemm_ex(p, trans_a, trans_b, M, N, K,
                                 alpha, A, lda, B, ldb, beta, C, ldc,
                                 s, &t.cfg, crt_pipe, t.ml3, t.flags, prof);
        if (ret == OZAKI_AMX_ERR_ILLCOND) {
            ret = dispatch_avx512_dgemm_locked(ctx, 0, p, trans_a, trans_b, M, N, K,
                                               alpha, A, lda, B, ldb, beta, C, ldc, t_all0, prof);
        }
        goto done;
    }

    /* Dual-socket and/or outer M_tile x N_tile tiled path */

    int use_dual_any = dual_req && (max_m_blk >= 64);

    int req_m0 = max_m_blk;
    int req_m1 = max_m_blk;
    if (use_dual_any) tile_rows(M, m_tile, w.nt0, w.nt1, &req_m0, &req_m1);

    int plan_rc = (!s1_only && use_dual_any)
        ? ensure_dual_plans_ex(ctx, shared, compact, req_m0, max_n_blk, req_m1, max_n_blk, k_max, s_plan, NULL)
        : (s1_only
            ? ensure_plan_ex(ctx, 1, shared, compact, req_m1, max_n_blk, k_max, s_plan, NULL)
            : ensure_plan_ex(ctx, 0, shared, compact, req_m0, max_n_blk, k_max, s_plan, NULL));
    if (plan_rc || (shared && ozaki_amx_plan_borrow_b(ctx->plan1, ctx->plan0))) {
        if (limit) {
            release_real_plans(ctx);
            ret = OZAKI_ERR_WORKSPACE;
        }
        goto done;
    }
    if (!s1_only) ozaki_amx_plan_set_active_window(ctx->plan0, w.start0, w.nt0);
    if (use_dual_any || s1_only) ozaki_amx_plan_set_active_window(ctx->plan1, w.start1, w.nt1);

    if (limit && total_retained_bytes_locked(ctx) > limit) {
        if (ws) {
            size_t live = total_retained_bytes_locked(ctx);
            if (live > ws->required_bytes) ws->required_bytes = live;
        }
        release_workspace(ctx);
        ret = OZAKI_ERR_WORKSPACE;
        goto done;
    }
    ozaki_amx_plan_t *single_plan = s1_only ? ctx->plan1 : ctx->plan0;
    if (limit && s) {
        ozaki_amx_plan_invalidate_scan_cache(single_plan);
        if (use_dual_any) ozaki_amx_plan_invalidate_scan_cache(ctx->plan1);
    }
    ozaki_amx_mat_stats_t sa, sb;
    if (!s) {
        int rc = scan_ab_stats_locked(ctx, use_dual_any, single_plan,
            trans_a, trans_b, M, N, K, A, lda, B, ldb, nk == 1, 0, &sa, &sb);
        if (rc == OZAKI_AMX_ERR_ILLCOND) goto fallback;
        if (rc) goto done;
        s_eff = ozaki_amx_select_s_from_stats(K, &sa, &sb, 1);
    }

    size_t scratch_tiles = ozaki_amx_plan_scratch_tiles(single_plan);
    if (use_dual_any) {
        size_t s1_tiles = ozaki_amx_plan_scratch_tiles(ctx->plan1);
        if (s1_tiles < scratch_tiles) scratch_tiles = s1_tiles;
    }
    bool bytes = can_bytes && (!limit || !recuts_b) &&
                 byte_grid(ctx, w.nt0, w.nt1, max_m_blk, max_n_blk, k_max, scratch_tiles, &grid);

    int b_pack_nt = use_dual_any ? ((w.nt0 >= w.nt1) ? w.nt0 : w.nt1)
                                 : (s1_only ? w.nt1 : w.nt0);
    int b_pack_m  = use_dual_any ? ((req_m0 >= req_m1) ? req_m0 : req_m1)
                                 : (s1_only ? req_m1 : req_m0);
    ozaki_amx_config_t cfg_b = bytes ? grid.cfg : resolve_b_pack_cfg(
        b_pack_nt, use_dual_any ? 2 : 1, b_pack_m, max_n_blk, k_max, cfg_override);

    ozaki_amx_profile_t acc = {0};
    int is_subset_now = use_dual_any && (
        ozaki_amx_plan_active_start_tid(ctx->plan0) > 0 || w.nt0 < ctx->nt0 ||
        ozaki_amx_plan_active_start_tid(ctx->plan1) > 0 || w.nt1 < ctx->nt1);
    gemm_tiles_t tiles = {
        .plan = single_plan, .dual = use_dual_any, .m_tile = m_tile, .n_tile = n_tile,
        .s = s_eff, .override = cfg_override, .b_cfg = &cfg_b,
        .row1 = (nk == 1 && shared) ? M / 2 : 0, .grid = bytes ? &grid : NULL
    };
    /* Keep 512 x 512 int32 cells per worker on full, deep 4096-column slabs.
     * Select the same KC for packing and computation, before the first pack. */
    int pm = w.nt0 / 8;
    if (nk == 1 && !bytes && limit && is_tiled && w.nt0 == w.nt1 && (w.nt0 == 16 || w.nt0 == 32) &&
        K >= 16384 && max_n_blk == 4096 && N % max_n_blk == 0 &&
        M % m_tile == 0 && m_tile % (1024 * pm) == 0) {
        grid = (gemm_tuning_t){.cfg = cfg_b, .ml3 = (pm * 16) | (128 << 16),
                               .flags = OZAKI_L3_GRID_FLAGS(pm)};
        grid.cfg.kc = 640;
        apply_env_tuning_overrides(&grid.cfg, &grid.ml3, &grid.flags, ctx->extra_flags, 1);
        cfg_b = grid.cfg;
        tiles.grid = &grid;
    }
    /* A spans one M tile, or equal M tiles walk in snake order to reuse A
     * across column strips. Keep the split aligned to the 64-column norm. */
    if (nk == 1 && !tiles.row1 && limit && is_tiled && use_dual_any && w.nt0 == w.nt1 &&
        M > m_tile && N > n_tile &&
        !(M % m_tile) && !(m_tile % 1024) && !(n_tile % 128) && !(N % n_tile))
        tiles.row1 = M / 2;
    tiles.reuse = nk == 1 && (tiles.row1 || (limit && !dual_req && !(M % m_tile)));
    int prep = 1;
    if (nk == 1 && (!is_tiled || ((columns || tiles.row1) && !recuts_b && !(limit && s && trans_a))) &&
        use_dual_any && max_n_blk >= 64 &&
        ctx->dual_b_mode == OZAKI_DUAL_B_SPLIT &&
        (ctx->dual_b_split_variant == 2 || is_subset_now)) {
        prep = try_pack_ab_locked(ctx, trans_a, trans_b, max_m_blk, max_n_blk, K,
                                  tiles.row1, A, lda, B, ldb, s_eff, &cfg_b, s != 0, &acc);
        if (prep == OZAKI_AMX_ERR_ILLCOND && !is_tiled) goto fallback;
        if (prep == -1) goto done;
        tiles.first_packed = prep == 0;
    }

    /* Do not touch C until the remaining B columns have passed. Recheck
     * both inputs after a spread failure, since nonfinite errors win. */
    if (s && is_tiled) {
        int j = tiles.first_packed ? n_tile : 0;
        int rem = j ? M - max_m_blk : M;
        int row1 = j && rem ? tiles.row1 : 0;
        const double *bj = B + (size_t)j * (trans_b == OZAKI_NO_TRANS ? 1 : ldb);
        tiles.cached_b = nk == 1 && (j ? can_cache_b(ctx, rem, N - j) :
            limit && !dual_req && !s1_only && !(N % 64) && !(n_tile % 64) &&
            (size_t)N <= scan_cols(ctx->plan0_max_n, ctx->plan0_max_k));
        /* A B-only scan computes the cached norms used by the later panels. */
        bool scale_b = prof && tiles.cached_b && !rem;
        double start = scale_b ? now_ms() : 0;
        int rc = scan_ab_stats_locked(ctx, use_dual_any, single_plan,
            trans_a, trans_b, rem, N - j, K, a_rows(A, lda, trans_a, row1 ? max_m_blk / 2 : 0),
            lda, bj, ldb, tiles.cached_b, row1, &sa, &sb);
        if (scale_b) acc.scale_b_ms += now_ms() - start;
        if (rc == -1) goto done;
        if (rc == OZAKI_AMX_ERR_ILLCOND || prep == OZAKI_AMX_ERR_ILLCOND) goto fallback;
    }
    /* An extreme column changes the norm formula for its entire group.
     * Never silently alter those groups across budget-induced cuts. */
    if (limit && is_tiled && ((trans_a && sa.extreme_exp) ||
        (!trans_b && sb.extreme_exp && (recuts_b || (n_tile < N && n_tile % 64) ||
         (use_dual_any && s && (w.nt0 != w.nt1 || N % 128)))))) goto fallback;
    ret = nk > 1
        ? run_gemm_tiles_kslab(ctx, &tiles, nk, trans_a, trans_b, M, N, K, alpha, A, lda, B, ldb,
                               beta, C, ldc, &acc)
        : run_gemm_tiles(ctx, &tiles, trans_a, trans_b, M, N, K, alpha, A, lda, B, ldb,
                         beta, C, ldc, &acc);
    if (ret == OZAKI_AMX_ERR_ILLCOND && !is_tiled) goto fallback;
    if (ret) goto done;
    acc.total_ms = now_ms() - t_all0;
    if (prof) *prof = acc;
    ret = 0;
    goto done;

fallback:
    if (limit) {
        ws->required_bytes = 0; /* Data-dependent fallback has no AMX plan bound. */
        ret = OZAKI_ERR_WORKSPACE;
    } else {
        ret = dispatch_avx512_dgemm_locked(ctx, use_dual_any, single_plan, trans_a, trans_b,
                                           M, N, K, alpha, A, lda, B, ldb, beta, C, ldc, t_all0, prof);
    }
done:
    if (shared && ctx->plan1) (void)ozaki_amx_plan_borrow_b(ctx->plan1, NULL);
    if (ws && ret == OZAKI_ERR_WORKSPACE) last_required = ws->required_bytes;
    if (explicit_ws) ws->retained_bytes = total_retained_bytes_locked(ctx);
    end_gemm_window(ctx, &w);
    return ret;
}

int ozaki_numa_dgemm_ex(ozaki_blas_ctx_t *ctx,
                        ozaki_trans_t trans_a, ozaki_trans_t trans_b,
                        int M, int N, int K,
                        double alpha, const double *A, int lda,
                        const double *B, int ldb,
                        double beta, double *C, int ldc,
                        int s, const ozaki_amx_config_t *cfg_override,
                        ozaki_amx_profile_t *prof) {
    return dgemm_numa_internal(ctx, trans_a, trans_b, M, N, K,
                               alpha, A, lda, B, ldb, beta, C, ldc,
                               s, NULL, 0, 0, 0, 0, 0, cfg_override, prof);
}

int ozaki_numa_dgemm_workspace(ozaki_blas_ctx_t *ctx,
                        ozaki_trans_t trans_a, ozaki_trans_t trans_b,
                        int M, int N, int K,
                        double alpha, const double *A, int lda,
                        const double *B, int ldb,
                        double beta, double *C, int ldc,
                        int s, ozaki_workspace_t *ws,
                        ozaki_amx_profile_t *prof) {
    if (!ctx || !ws || (unsigned)ws->mode > OZAKI_WS_MINIMUM ||
        (unsigned)trans_a > OZAKI_TRANS || (unsigned)trans_b > OZAKI_TRANS) return -1;
    ws->m_tile = ws->n_tile = 0;
    ws->required_bytes = ws->retained_bytes = 0;
    if (!M || !N || !K || !alpha) {
        if (ctx_recover_after_fork(ctx)) return -1;
        ctx_lock(ctx);
        size_t limit = workspace_limit(ws, ctx->num_sockets == 2);
        if (limit) trim_aux();
        if (limit && total_retained_bytes_locked(ctx) > limit) release_workspace(ctx);
        ws->retained_bytes = total_retained_bytes_locked(ctx);
        int rc = prepare_output(M, N, K, alpha, beta, C, ldc, 0, prof);
        pthread_mutex_unlock(&ctx->lock);
        return rc;
    }
    if (M > INT32_MAX-65536 || N > INT32_MAX-65536 || K > INT32_MAX-65536)
        return OZAKI_ERR_WORKSPACE;
    return dgemm_numa_internal(ctx, trans_a, trans_b, M, N, K,
                               alpha, A, lda, B, ldb, beta, C, ldc,
                               s, ws, 0, 0, 0, 0, 0, NULL, prof);
}

int ozaki_numa_dgemm_subset_ex(ozaki_blas_ctx_t *ctx,
                               ozaki_trans_t trans_a, ozaki_trans_t trans_b,
                               int M, int N, int K,
                               double alpha, const double *A, int lda,
                               const double *B, int ldb,
                               double beta, double *C, int ldc,
                               int s,
                               int s0_start_tid, int s0_active_nt,
                               int s1_start_tid, int s1_active_nt,
                               const ozaki_amx_config_t *cfg_override,
                               ozaki_amx_profile_t *prof) {
    return dgemm_numa_internal(ctx, trans_a, trans_b, M, N, K,
                               alpha, A, lda, B, ldb, beta, C, ldc,
                               s, NULL, 1, s0_start_tid, s0_active_nt, s1_start_tid, s1_active_nt,
                               cfg_override, prof);
}

int ozaki_numa_prepack_b_ex(ozaki_blas_ctx_t *ctx,
                            ozaki_trans_t trans_b,
                            int K, int N,
                            const double *B, int ldb,
                            int s, int max_m_hint,
                            const ozaki_amx_config_t *cfg_override) {
    last_required = 0;
    if (!ctx || !B || K <= 0 || N <= 0 || (unsigned)trans_b > OZAKI_TRANS) return -1;
    if (K > INT32_MAX - 65536 || N > INT32_MAX - 65536) return OZAKI_ERR_WORKSPACE;
    if (!valid_real_input(B, ldb, K, N, trans_b)) return -1;
    if (s != 0 && (s < 2 || s > OZAKI_MAX_MODULI)) return -1;

    int s_eff = (s == 0) ? 16 : s;

    if (ctx_recover_after_fork(ctx) != 0) return -1;
    ctx_lock(ctx);
    if (!ozaki_blas_ctx_controls_match_internal(ctx)) {
        pthread_mutex_unlock(&ctx->lock);
        return -1;
    }
    ctx->prepacked_valid = 0;

    int dual = (ctx->num_sockets == 2);
    size_t limit = ctx_budget_limit(ctx, NULL);
    int s_plan = (limit || s_eff > ctx->default_max_s) ? s_eff : ctx->default_max_s;
    bool use_compact = false;

    int m_tile_def = 0, n_tile_def = 0;
    compute_outer_tile_dims(ctx, K, s_eff, &m_tile_def, &n_tile_def);
    int m_per_plan_def = dual ? ((m_tile_def + 1) / 2) : m_tile_def;
    int m_hint;
    if (max_m_hint > 0) {
        /* Accommodate asymmetric dual subsets (e.g. 16+32 where one socket owns up to 2/3 M) */
        m_hint = dual ? (int)(((int64_t)max_m_hint * 2 + 2) / 3) : max_m_hint;
        if (m_hint < 256 && max_m_hint >= 256) m_hint = 256;
        if (m_hint > (int64_t)m_per_plan_def * 2) m_hint = m_per_plan_def * 2;
        if (m_hint > INT32_MAX - 31) m_hint = INT32_MAX - 31;
    } else {
        m_hint = (N < m_per_plan_def) ? N : m_per_plan_def;
        if (m_hint < 256) m_hint = 256;
        if (m_hint > m_per_plan_def) m_hint = m_per_plan_def;
    }
    if (limit > 0) {
        trim_aux();
        size_t aux = aux_retained_bytes();
        size_t plan_lim = (aux < limit) ? (limit - aux) : 0u;
        int fit_m = 0;
        for (int cmp = 0; cmp < 2 && !fit_m; ++cmp) {
            for (int mt = m_hint; mt; mt = smaller_tile(mt)) {
                size_t bytes = plan_pair_bytes(ctx->nt0, mt, ctx->nt1, dual ? mt : 0,
                                               N, K, s_plan, false, cmp);
                if (bytes != SIZE_MAX && bytes <= plan_lim) {
                    fit_m = mt;
                    use_compact = (cmp != 0);
                    break;
                }
            }
        }
        if (!fit_m) {
            int mm = m_hint < 64 ? m_hint : 64;
            last_required = sat_add_sz(
                plan_pair_bytes(ctx->nt0, mm, ctx->nt1, dual ? mm : 0, N, K, s_plan, false, true), aux);
            if (total_retained_bytes_locked(ctx) > limit) release_workspace(ctx);
            pthread_mutex_unlock(&ctx->lock);
            return OZAKI_ERR_WORKSPACE;
        }
        m_hint = fit_m;
        release_if_budget_conflict(ctx, limit, m_hint, N, dual ? m_hint : 0, N,
                                   K, s_plan, false, use_compact);
    } else {
        /* Bound per-socket prepacked plan workspace to the 11 GiB DSYRK cap against
         * retained (N, K) high-water marks so multi-step solvers never regrow mid-run. */
        int n_cap = N, k_cap = K;
        if (ctx->plan0_max_n > n_cap) n_cap = ctx->plan0_max_n;
        if (dual && ctx->plan1_max_n > n_cap) n_cap = ctx->plan1_max_n;
        if (ctx->plan0_max_k > k_cap) k_cap = ctx->plan0_max_k;
        if (dual && ctx->plan1_max_k > k_cap) k_cap = ctx->plan1_max_k;
        size_t np_b = (size_t)round_up_i(n_cap, 32);
        size_t kp_b = (size_t)round_up_i(k_cap < 64 ? 64 : k_cap, 64);
        __uint128_t fixed = (__uint128_t)s_plan * (np_b * kp_b + 1024u * (np_b + 512u));
        size_t per_row = (size_t)s_plan * (kp_b + np_b + 512u);
        const size_t max_pp_ws = 11ULL << 30;
        size_t raw = (max_pp_ws > fixed && per_row > 0u) ? ((max_pp_ws - fixed) / per_row) : 0u;
        size_t cap = raw >= 8192u ? (raw & ~(size_t)4095u) : (raw & ~(size_t)2047u);
        if (cap < 2048u) cap = 2048u;
        if ((size_t)m_hint > cap) m_hint = (int)cap;
    }

    int req_m0 = (!limit && ctx->plan0_max_m > m_hint &&
                  ctx->plan0_max_n >= N && ctx->plan0_max_k >= K && ctx->plan0_max_s >= s_plan)
                 ? ctx->plan0_max_m : m_hint;
    int req_m1 = (!limit && ctx->plan1_max_m > m_hint &&
                  ctx->plan1_max_n >= N && ctx->plan1_max_k >= K && ctx->plan1_max_s >= s_plan)
                 ? ctx->plan1_max_m : m_hint;
    int plan_rc = dual
        ? ensure_dual_plans_ex(ctx, false, use_compact, req_m0, N, req_m1, N, K, s_plan, NULL)
        : ensure_plan_ex(ctx, 0, false, use_compact, req_m0, N, K, s_plan, NULL);
    if (plan_rc != 0 || (limit && total_retained_bytes_locked(ctx) > limit)) {
        if (limit) release_workspace(ctx);
        pthread_mutex_unlock(&ctx->lock);
        return limit ? OZAKI_ERR_WORKSPACE : -1;
    }

    ozaki_amx_config_t cfg_b = resolve_b_pack_cfg(
        ctx->nt0, dual ? 2 : 1, req_m0, N, K, cfg_override);
    if (OZAKI_ASM_PROFILE == OZAKI_ASM_B && !cfg_override && !resolve_env_crt_pipe(1.0, 0.0)) {
        gemm_tuning_t bg = {0};
        if (ozaki_blas_select_byte_grid_internal(ctx->nt0, m_hint, N, K, ctx->extra_flags,
                                                 &bg.cfg, &bg.ml3, &bg.flags))
            cfg_b = bg.cfg;
    }
    int rc = prepack_b_plan_locked(ctx, ctx->plan0, trans_b, K, N, B, ldb, s_eff, &cfg_b, dual, NULL, NULL);
    if (rc == 0) {
        ctx->prepacked_valid = 1;
        ctx->prepacked_dual = dual;
        ctx->prepacked_K = K;
        ctx->prepacked_N = N;
        ctx->prepacked_s = s_eff;
        ctx->prepacked_kc = cfg_b.kc;
    }

    pthread_mutex_unlock(&ctx->lock);
    return rc;
}

int ozaki_numa_prepack_b(ozaki_blas_ctx_t *ctx,
                         ozaki_trans_t trans_b,
                         int K, int N,
                         const double *B, int ldb,
                         int s, const ozaki_amx_config_t *cfg_override) {
    return ozaki_numa_prepack_b_ex(ctx, trans_b, K, N, B, ldb, s, 0, cfg_override);
}

static int dgemm_prepacked_b_internal(ozaki_blas_ctx_t *ctx,
                                      ozaki_trans_t trans_a,
                                      int M, int N, int K,
                                      double alpha, const double *A, int lda,
                                      double beta, double *C, int ldc,
                                      int s,
                                      int use_subset,
                                      int s0_start_tid, int s0_active_nt,
                                      int s1_start_tid, int s1_active_nt,
                                      const ozaki_amx_config_t *cfg_override,
                                      ozaki_amx_profile_t *prof) {
    if (!ctx) return -1;
    int ready = prepare_output(M, N, K, alpha, beta, C, ldc, 0, prof);
    if (ready <= 0) return ready;
    if (!valid_real_input(A, lda, M, K, trans_a)) return -1;

    if (ctx_recover_after_fork(ctx) != 0) return -1;
    ctx_lock(ctx);
    last_required = 0;
    int s_eff = (s == 0) ? ctx->prepacked_s : s;
    if (!ozaki_blas_ctx_controls_match_internal(ctx)) {
        pthread_mutex_unlock(&ctx->lock);
        return -1;
    }
    size_t limit = ctx_budget_limit(ctx, NULL);
    if (limit) {
        trim_aux();
        size_t aux = aux_retained_bytes();
        size_t min_pack = sat_add_sz(
            plan_pair_bytes(ctx->nt0, 64, ctx->nt1, ctx->nt1 ? 64 : 0, N, K, s_eff, false, true), aux);
        if ((!ctx->prepacked_valid && s_eff && min_pack > limit) ||
            total_retained_bytes_locked(ctx) > limit) {
            last_required = min_pack;
            pthread_mutex_unlock(&ctx->lock);
            return OZAKI_ERR_WORKSPACE;
        }
    }
    if (!ctx->prepacked_valid ||
        ctx->prepacked_K != K || ctx->prepacked_N != N || ctx->prepacked_s != s_eff) {
        pthread_mutex_unlock(&ctx->lock);
        return -1;
    }

    int ret = -1;
    double t_all0 = now_ms();
    gemm_window_t w = {0};
    if (begin_gemm_window(ctx, &w, 1, use_subset, s0_start_tid, s0_active_nt,
                          s1_start_tid, s1_active_nt)) goto done;
    int use_dual = (w.nt0 > 0 && w.nt1 > 0);
    int s1_only  = (w.nt0 == 0 && w.nt1 > 0);

    if (w.nt0 > 0 && ctx->plan0) {
        ozaki_amx_plan_set_active_window(ctx->plan0, w.start0, w.nt0);
    }
    if (w.nt1 > 0 && ctx->plan1) {
        ozaki_amx_plan_set_active_window(ctx->plan1, w.start1, w.nt1);
    }

    ozaki_amx_plan_t *single_plan = s1_only ? ctx->plan1 : ctx->plan0;
    if (!single_plan) goto done;

    /* Stream M in chunks bounded proportionally by existing plan capacities so B_pack is NEVER destroyed */
    int max_m_chunk;
    if (!use_dual) {
        max_m_chunk = s1_only ? ctx->plan1_max_m : ctx->plan0_max_m;
    } else {
        int tot_nt = w.nt0 + w.nt1;
        int cap0 = proportional_cap(ctx->plan0_max_m, tot_nt, w.nt0);
        int cap1 = proportional_cap(ctx->plan1_max_m, tot_nt, w.nt1);
        cap0 = (cap0 / 32) * 32;
        cap1 = (cap1 / 32) * 32;
        if (cap0 < ctx->plan0_max_m) cap0 = ctx->plan0_max_m;
        if (cap1 < ctx->plan1_max_m) cap1 = ctx->plan1_max_m;
        int sum_cap = ctx->plan0_max_m > INT32_MAX - ctx->plan1_max_m
                    ? INT32_MAX : ctx->plan0_max_m + ctx->plan1_max_m;
        max_m_chunk = (cap0 < cap1) ? cap0 : cap1;
        if (sum_cap < max_m_chunk) max_m_chunk = sum_cap;
    }
    if (ctx->user_max_m_tile > 0 && ctx->user_max_m_tile < max_m_chunk) {
        max_m_chunk = ctx->user_max_m_tile;
    }
    if (max_m_chunk < 32) max_m_chunk = 32;

    /* Atomicity guarantee: when streaming multiple M-chunks, verify full A finite + spread first. */
    if (M > max_m_chunk) {
        ret = check_a_locked(ctx, single_plan, use_dual, w.nt0, w.nt1, M, K, A, lda, trans_a);
        if (ret) goto done;
    }

    ozaki_amx_profile_t acc = {0};
    gemm_tiles_t tiles = {
        .plan = single_plan, .dual = use_dual, .m_tile = max_m_chunk, .n_tile = N,
        .s = s_eff, .override = cfg_override,
        .auto_bytes = (OZAKI_ASM_PROFILE == OZAKI_ASM_B && !cfg_override &&
                       ctx->prepacked_kc == 1024 && !resolve_env_crt_pipe(alpha, beta))
    };
    ret = run_gemm_tiles(ctx, &tiles, trans_a, OZAKI_NO_TRANS, M, N, K, alpha, A, lda,
                         NULL, 0, beta, C, ldc, &acc);
    if (ret) goto done;
    acc.total_ms = now_ms() - t_all0;
    if (prof) *prof = acc;
    ret = 0;

done:
    end_gemm_window(ctx, &w);
    return ret;
}

int ozaki_numa_dgemm_prepacked_b(ozaki_blas_ctx_t *ctx,
                                 ozaki_trans_t trans_a,
                                 int M, int N, int K,
                                 double alpha, const double *A, int lda,
                                 double beta, double *C, int ldc,
                                 int s, const ozaki_amx_config_t *cfg_override,
                                 ozaki_amx_profile_t *prof) {
    return dgemm_prepacked_b_internal(ctx, trans_a, M, N, K, alpha, A, lda, beta, C, ldc,
                                      s, 0, 0, 0, 0, 0, cfg_override, prof);
}

int ozaki_numa_dgemm_prepacked_b_subset_ex(ozaki_blas_ctx_t *ctx,
                                         ozaki_trans_t trans_a,
                                         int M, int N, int K,
                                         double alpha, const double *A, int lda,
                                         double beta, double *C, int ldc,
                                         int s,
                                         int s0_start_tid, int s0_active_nt,
                                         int s1_start_tid, int s1_active_nt,
                                         const ozaki_amx_config_t *cfg_override,
                                         ozaki_amx_profile_t *prof) {
    return dgemm_prepacked_b_internal(ctx, trans_a, M, N, K, alpha, A, lda, beta, C, ldc,
                                      s, 1, s0_start_tid, s0_active_nt, s1_start_tid, s1_active_nt,
                                      cfg_override, prof);
}

/* ============================================================================
 * 7b. Native Ozaki-II Lower-Triangle DSYRK (ColMajor Lower == RowMajor Upper)
 * ============================================================================ */

static int compute_tri_split(int N, int nt0, int nt1) {
    if (nt1 <= 0 || N < 256) return N;
    double f0 = (double)nt0 / (double)(nt0 + nt1);
    /* With 4096-wide L3 column strips equalizing B LLC hit rate, S1 executes ~2.3x more
     * b2a transpose work (N - j_split) + diagonal edge tails, so f0 = 0.51 equalizes S0/S1. */
    if (nt0 == nt1 && N >= 8192) f0 = 0.51;
    {
        int has_f0 = 0;
        int f0_pct = ozaki_parse_env_int("OZAKI_DSYRK_F0_PCT", 0, &has_f0);
        if (has_f0 && f0_pct >= 1 && f0_pct <= 99) {
            f0 = (double)f0_pct * 0.01;
        }
    }
    /* Exact f0:(1-f0) FLOP split: 1 - (1 - j/N)^2 = f0 => j = N * (1 - sqrt(1 - f0)) */
    double frac = 1.0 - sqrt(1.0 - f0);
    int j = (int)((double)N * frac + 0.5);
    j = ((j + 16) / 32) * 32;
    if (j < 32) j = 32;
    if (j > N - 32) j = ((N - 32) / 32) * 32;
    if (j < 32) return N;
    return j;
}

typedef struct {
    ozaki_amx_plan_t *plan;
    int N_full, K, row_off, M_loc, col_off, N_loc;
    double alpha, beta;
    double *C_sub;
    int ldc, s;
    ozaki_amx_config_t cfg;
    int flags;
    int slab_flags;
    ozaki_amx_profile_t prof;
    int rc;
} s1_dsyrk_args_t;

static void s1_dsyrk_thunk(void *raw) {
    s1_dsyrk_args_t *a = (s1_dsyrk_args_t *)raw;
    a->rc = ozaki_amx_dsyrk_upper_rm_slab_internal(a->plan, a->N_full, a->K,
                                                   a->row_off, a->M_loc, a->col_off, a->N_loc,
                                                   a->alpha, a->beta, a->C_sub, a->ldc, a->s,
                                                   &a->cfg, a->flags, a->slab_flags, &a->prof);
}

static void dsyrk_select_cfg(const ozaki_blas_ctx_t *ctx, int N, int K,
                             ozaki_amx_config_t *out_cfg, int *out_flags) {
    /* Empirical DSYRK winner: mc=nc=512 (kc=704 for K>=2048 on int32),
     * upgraded on Profile B byte-partials to mc=1024, nc=512, kc=1024. */
    int block_mn = (N >= 8192) ? 512 : ((N >= 4096) ? 256 : 128);
    ozaki_amx_config_t cfg;
    cfg.mc = block_mn;
    cfg.nc = block_mn;
    cfg.kc = (K >= 2048) ? ((block_mn >= 512) ? 704 : 1024)
           : (K >= 1536) ? 768
           : (K >= 768)  ? 512
           : (K >= 384)  ? 256 : 128;
    cfg.stream_b = 1;
    int flags = 11 | 256 | 512; /* NT_U8 | AMX_PF | NO_NN_BAR | NO_T_BAR | MR_ASM */
    if (ctx->extra_flags >= 0) flags |= ctx->extra_flags;
    int has = 0, v = 0, env_override = (ctx->extra_flags >= 0);
    v = ozaki_parse_env_int("OZAKI_DSYRK_MC", 0, &has);
    env_override |= has;
    if (has && v >= 32) cfg.mc = ((v / 32) * 32);
    v = ozaki_parse_env_int("OZAKI_DSYRK_NC", 0, &has);
    env_override |= has;
    if (has && v >= 32) cfg.nc = ((v / 32) * 32);
    v = ozaki_parse_env_int("OZAKI_DSYRK_KC", 0, &has);
    env_override |= has;
    if (has && v >= 64) cfg.kc = ((v / 64) * 64);
    v = ozaki_parse_env_int("OZAKI_DSYRK_STRIP", 1, &has);
    if (has) {
        if (v == 0) flags |= (1 << 17);
        else flags &= ~(1 << 17);
    }
    v = ozaki_parse_env_int("OZAKI_DSYRK_KB_ZIGZAG", 1, &has);
    if (has) {
        if (v == 0) flags |= 8192;
        else flags &= ~8192;
    }
    v = ozaki_parse_env_int("OZAKI_DSYRK_PF2", 0, &has);
    if (has && v >= 0 && v <= 3) {
        flags = (flags & ~(3 << 15)) | ((v & 3) << 15);
    }
    if (OZAKI_ASM_PROFILE == OZAKI_ASM_B && !env_override &&
        N >= 2048 && K >= 2048 && K <= 65536) {
        if (N >= 8192) {
            cfg.mc = 1024;
            cfg.nc = 512;
        } else if (N >= 4096) {
            cfg.mc = 512;
            cfg.nc = 256;
        } else {
            cfg.mc = 256;
            cfg.nc = 256;
        }
        cfg.kc = 1024;
        flags |= OZAKI_BYTE_PARTIALS;
    }
    *out_cfg = cfg;
    *out_flags = flags;
}

static int run_dsyrk_untiled_locked(ozaki_blas_ctx_t *ctx,
                                    int N, int K,
                                    double alpha, const double *A, int lda,
                                    double beta, double *C, int ldc,
                                    int s_eff, int s_plan_in, bool compact,
                                    size_t limit, ozaki_workspace_t *ws,
                                    int use_dual,
                                    int eff_nt0, int eff_nt1,
                                    int prepacked_b,
                                    const ozaki_amx_config_t *pre_cfg,
                                    int pre_flags, int slab_flags,
                                    ozaki_amx_profile_t *out_prof) {
    /* 1-cut FLOP-balanced triangle split (with f0 = 0.485 bias for symmetric N >= 8192):
     *   S0 = [0, j_split) x [0, N)
     *   S1 = [j_split, N) x [j_split, N) (compact L3 working set on S1!) */
    int j_split = (use_dual && eff_nt1 > 0 && N >= 256) ? compute_tri_split(N, eff_nt0, eff_nt1) : N;
    int do_dual = (use_dual && eff_nt1 > 0 && j_split < N);
    int M0_cap = do_dual ? j_split : N;
    int M1_cap = do_dual ? (N - j_split) : 0;

    if (!prepacked_b) {
        int s_plan = (s_plan_in > 0) ? s_plan_in
                   : ((s_eff > ctx->default_max_s) ? s_eff : ctx->default_max_s);
        int plan_rc = do_dual
            ? ensure_dual_plans_ex(ctx, false, compact, M0_cap, N, M1_cap, N, K, s_plan, NULL)
            : ensure_plan_ex(ctx, 0, false, compact, M0_cap, N, K, s_plan, NULL);
        if (plan_rc != 0 || (limit && total_retained_bytes_locked(ctx) > limit)) {
            if (limit) {
                if (ws) {
                    size_t live = total_retained_bytes_locked(ctx);
                    if (live > ws->required_bytes) ws->required_bytes = live;
                }
                release_workspace(ctx);
                return OZAKI_ERR_WORKSPACE;
            }
            return -1;
        }
    }
    ozaki_amx_plan_set_active_window(ctx->plan0, 0, eff_nt0);
    if (do_dual) {
        ozaki_amx_plan_set_active_window(ctx->plan1, 0, eff_nt1);
    }

    ozaki_amx_config_t cfg;
    int flags = 0;
    if (pre_cfg) {
        cfg = *pre_cfg;
        flags = pre_flags;
    } else {
        dsyrk_select_cfg(ctx, N, K, &cfg, &flags);
    }

    /* 1. Single-pass ScaleA (split-N, atomic finite check) + split_fused EncB of A_rm (K x N) */
    double sb_ms = 0.0, eb_ms = 0.0;
    if (!prepacked_b) {
        int rc = prepack_b_plan_locked(ctx, ctx->plan0, OZAKI_NO_TRANS, K, N, A, lda,
                                       s_eff, &cfg, do_dual, &sb_ms, &eb_ms);
        if (rc != 0) {
            ozaki_amx_plan_set_active_window(ctx->plan0, 0, 0);
            if (ctx->plan1) ozaki_amx_plan_set_active_window(ctx->plan1, 0, 0);
            return rc;
        }
    }

    /* 2. Triangle-skipping b_pack->a_pack transpose + AMX+Mod + uniform-chunk masked IFMA CRT */
    ozaki_amx_profile_t p0;
    memset(&p0, 0, sizeof(p0));

    if (!do_dual) {
        int rc = ozaki_amx_dsyrk_upper_rm_slab_internal(ctx->plan0, N, K, 0, N, 0, N,
                                                        alpha, beta, C, ldc, s_eff,
                                                        &cfg, flags, slab_flags, &p0);
        ozaki_amx_plan_set_active_window(ctx->plan0, 0, 0);
        if (ctx->plan1) ozaki_amx_plan_set_active_window(ctx->plan1, 0, 0);
        if (rc != 0) return -1;
        if (out_prof) {
            *out_prof = p0;
            out_prof->scale_b_ms = sb_ms;
            out_prof->encode_pack_b_ms = eb_ms;
            out_prof->total_ms = sb_ms + eb_ms + p0.total_ms;
        }
        return 0;
    }

    s1_dsyrk_args_t a1;
    memset(&a1, 0, sizeof(a1));
    a1.plan = ctx->plan1;
    a1.N_full = N; a1.K = K;
    a1.row_off = j_split; a1.M_loc = N - j_split;
    a1.col_off = j_split; a1.N_loc = N - j_split;
    a1.alpha = alpha; a1.beta = beta;
    a1.C_sub = C + (size_t)j_split * (size_t)ldc + (size_t)j_split;
    a1.ldc = ldc; a1.s = s_eff;
    a1.cfg = cfg; a1.flags = flags; a1.slab_flags = slab_flags;

    double tw0 = now_ms();
    s1_coord_launch(&ctx->s1_coord, s1_dsyrk_thunk, &a1);
    int rc0 = ozaki_amx_dsyrk_upper_rm_slab_internal(ctx->plan0, N, K, 0, j_split, 0, N,
                                                     alpha, beta, C, ldc, s_eff,
                                                     &cfg, flags, slab_flags, &p0);
    s1_coord_wait(&ctx->s1_coord);
    double tw1 = now_ms();

    ozaki_amx_plan_set_active_window(ctx->plan0, 0, 0);
    if (ctx->plan1) ozaki_amx_plan_set_active_window(ctx->plan1, 0, 0);

    if (rc0 != 0 || a1.rc != 0) return -1;

    if (out_prof) {
        memset(out_prof, 0, sizeof(*out_prof));
        out_prof->scale_b_ms = sb_ms;
        out_prof->encode_pack_b_ms = eb_ms;
        out_prof->encode_pack_a_ms = fmax(p0.encode_pack_a_ms, a1.prof.encode_pack_a_ms);
        out_prof->amx_gemm_mod_ms = fmax(p0.amx_gemm_mod_ms, a1.prof.amx_gemm_mod_ms);
        out_prof->ifma_crt_ms = fmax(p0.ifma_crt_ms, a1.prof.ifma_crt_ms);
        out_prof->total_ms = sb_ms + eb_ms + (tw1 - tw0);
    }
    return 0;
}

/* Tight per-socket row capacities required by outer-tiled DSYRK(blk):
 * exact max across full diagonal, tail diagonal, and off-diagonal blocks. */
static void dsyrk_tiled_plan_dims(const ozaki_blas_ctx_t *ctx, int dual_ctx,
                                  int N, int K, int s_eff, int blk,
                                  int *out_m0, int *out_m1) {
    int m0 = 0, m1 = 0;
    int blocks[2] = { N < blk ? N : blk, (N > blk && (N % blk) != 0) ? (N % blk) : 0 };
    for (int bi = 0; bi < 2; ++bi) {
        int nb = blocks[bi];
        if (nb <= 0) continue;
        int dnt0 = ctx->nt0, dnt1 = dual_ctx ? ctx->nt1 : 0;
        ozaki_select_concurrency(OZAKI_OP_DSYRK, nb, nb, K, s_eff,
                                 ctx->nt0, dual_ctx ? ctx->nt1 : 0, &dnt0, &dnt1);
        if (dnt1 > 0 && nb >= 256) {
            int j_sp = compute_tri_split(nb, dnt0, dnt1);
            int dm0 = j_sp, dm1 = nb - j_sp;
            if (dm0 > m0) m0 = dm0;
            if (dm1 > m1) m1 = dm1;
        } else if (nb > m0) {
            m0 = nb;
        }
    }
    if (N > blk) {
        if (dual_ctx && blk >= 64) {
            int om0 = 0, om1 = 0;
            tile_rows(blk, blk, ctx->nt0, ctx->nt1, &om0, &om1);
            if (om0 > m0) m0 = om0;
            if (om1 > m1) m1 = om1;
        } else if (blk > m0) {
            m0 = blk;
        }
    }
    if (m0 < 32) m0 = 32;
    if (dual_ctx && m1 > 0 && m1 < 32) m1 = 32;
    *out_m0 = m0;
    *out_m1 = dual_ctx ? m1 : 0;
}

static int dsyrk_lower_internal(ozaki_blas_ctx_t *ctx,
                                int N, int K,
                                double alpha, const double *A, int lda,
                                double beta, double *C, int ldc,
                                int s, ozaki_workspace_t *ws,
                                ozaki_amx_profile_t *prof) {
    if (!ctx) return -1;
    int ready = prepare_output(N, N, K, alpha, beta, C, ldc, 1, prof);
    if (ready <= 0) return ready;
    if (!valid_real_input(A, lda, K, N, OZAKI_NO_TRANS)) return -1;
    if (s != 0 && (s < 2 || s > OZAKI_MAX_MODULI)) return -1;
    int s_eff = (s == 0) ? 16 : s;

    if (ctx_recover_after_fork(ctx) != 0) return -1;
    ctx_lock(ctx);
    double t_all0 = now_ms();
    ctx->prepacked_valid = 0;

    int ret = -1;
    bool explicit_ws = (ws != NULL);
    ozaki_workspace_t ctx_ws = {0};
    if (!ws && ctx_budget_limit(ctx, &ctx_ws) > 0) ws = &ctx_ws;
    size_t limit = workspace_limit(ws, ctx->num_sockets == 2);
    last_required = 0;
    if (limit) trim_aux();
    if (!ozaki_blas_ctx_controls_match_internal(ctx)) goto dsyrk_done;

    int dual_ctx = (ctx->num_sockets == 2);
    int eff_nt0 = ctx->nt0, eff_nt1 = dual_ctx ? ctx->nt1 : 0;
    ozaki_select_concurrency(OZAKI_OP_DSYRK, N, N, K, s_eff,
                             ctx->nt0, dual_ctx ? ctx->nt1 : 0, &eff_nt0, &eff_nt1);
    int use_dual = (eff_nt1 > 0) && (N >= 256);
    int s_plan = (limit || s_eff > ctx->default_max_s) ? s_eff : ctx->default_max_s;
    int force_cap = 0;
    if (ctx->user_max_m_tile > 0 && ctx->user_max_m_tile < N) force_cap = ctx->user_max_m_tile;
    if (ctx->user_max_n_tile > 0 && ctx->user_max_n_tile < N &&
        (force_cap == 0 || ctx->user_max_n_tile < force_cap)) force_cap = ctx->user_max_n_tile;

    int blk = 0, req_m0 = 0, req_m1 = 0, nk = 1, k_max = K;
    bool use_compact = false, run_untiled = false;
    size_t req_bytes = 0u;
    size_t aux = limit ? aux_retained_bytes() : 0u;
    const int kt_all = (K + 63) / 64;
    const int min_byte_nk = (OZAKI_ASM_PROFILE == OZAKI_ASM_B && K > 65536)
        ? (kt_all < (K + 65535) / 65536 ? kt_all : (K + 65535) / 65536) : 1;

    if (limit > 0) {
        size_t plan_lim = (aux < limit) ? (limit - aux) : 0u;
        size_t minimum = SIZE_MAX;
        int j_sp_u = use_dual ? compute_tri_split(N, eff_nt0, eff_nt1) : N;
        int do_dual_u = use_dual && (j_sp_u < N);
        int m0_u = do_dual_u ? j_sp_u : N, m1_u = do_dual_u ? (N - j_sp_u) : 0;
        int byte_slabs = (K >= 4096) ? (K / 2048) : 1;
        if (byte_slabs > 32) byte_slabs = 32;
        if (min_byte_nk > byte_slabs) byte_slabs = min_byte_nk;

        if (force_cap == 0) {
            /* Try untiled min_byte_nk first, then untiled K-slabbing (keeps N intact & byte_partials). */
            for (int cnk = min_byte_nk; cnk <= byte_slabs; ++cnk) {
                int ck_max = K, ck_min = K;
                k_slab_bounds(K, cnk, &ck_max, &ck_min);
                if (cnk > 1 && ck_max > 65536) continue;
                bool allow_cmp = (cnk == min_byte_nk || N <= 64 ||
                                  (OZAKI_ASM_PROFILE == OZAKI_ASM_B && N >= 2048 && ck_min >= 2048));
                bool comp_u = false;
                size_t ru = fit_plans(ctx->nt0, m0_u, ctx->nt1, m1_u, N, ck_max, s_plan,
                                      plan_lim, allow_cmp, false, &comp_u, &minimum);
                if (ru != SIZE_MAX) {
                    run_untiled = true;
                    nk = cnk; k_max = ck_max;
                    req_m0 = m0_u; req_m1 = m1_u; use_compact = comp_u; req_bytes = sat_add_sz(ru, aux);
                    break;
                }
            }
        }
        if (!run_untiled) {
            int start_blk = (force_cap > 0) ? force_cap : (N < 16384 ? N : 16384);
            int cands[64], ncands = 0;
            for (int b = start_blk; b >= 32 && ncands < 32; b = smaller_tile(b)) {
                if (b < N && (b % 32) == 0) cands[ncands++] = b;
            }
            if (!force_cap) {
                for (int t = 2; t <= 32 && ncands < 64; ++t) {
                    int b = round_up_i((N + t - 1) / t, 64);
                    if (b >= 64 && b < N && b <= start_blk) cands[ncands++] = b;
                }
            }
            if (ncands == 0 && force_cap == 0 && K >= 64) {
                int start_nk = byte_slabs + 1;
                if (start_nk < 2) start_nk = 2;
                for (int cnk = start_nk; cnk <= kt_all; ) {
                    int ck_max = K, ck_min = K;
                    k_slab_bounds(K, cnk, &ck_max, &ck_min);
                    bool comp_u = false;
                    size_t ru = fit_plans(ctx->nt0, m0_u, ctx->nt1, m1_u, N, ck_max, s_plan,
                                          plan_lim, true, false, &comp_u, &minimum);
                    if (ru != SIZE_MAX) {
                        run_untiled = true;
                        nk = cnk; k_max = ck_max;
                        req_m0 = m0_u; req_m1 = m1_u; use_compact = comp_u; req_bytes = sat_add_sz(ru, aux);
                        break;
                    }
                    int ct_max = (kt_all + cnk - 1) / cnk;
                    if (cnk < 64 || ct_max <= 1) ++cnk;
                    else cnk = (kt_all + ct_max - 2) / (ct_max - 1);
                }
            }
            for (int fb = 0; !run_untiled && ncands > 0 && fb <= 1 && !blk; ++fb) {
                if (fb && K < 4096) break;
                int last_nk = fb ? kt_all : byte_slabs;
                int start_nk = fb ? (min_byte_nk > 2 ? min_byte_nk : 2) : min_byte_nk;
                size_t best_blocks = SIZE_MAX;
                for (int cnk = start_nk; cnk <= last_nk; ) {
                    int ck_max = K, ck_min = K;
                    k_slab_bounds(K, cnk, &ck_max, &ck_min);
                    if (!fb && cnk > 1 && ck_max > 65536) { ++cnk; continue; }
                    for (int ci = 0; ci < ncands; ++ci) {
                        int b = cands[ci], cm0 = 0, cm1 = 0;
                        dsyrk_tiled_plan_dims(ctx, dual_ctx, N, ck_max, s_eff, b, &cm0, &cm1);
                        bool comp = false;
                        size_t rb = fit_plans(ctx->nt0, cm0, ctx->nt1, cm1, b, ck_max, s_plan,
                                              plan_lim, true, false, &comp, &minimum);
                        if (rb == SIZE_MAX) continue;
                        size_t nblk = (1u + (size_t)(N - 1) / b) * (size_t)cnk;
                        if (nblk < best_blocks ||
                            (nblk == best_blocks && (comp != use_compact ? !comp :
                             (cnk != nk ? cnk < nk : b > blk)))) {
                            best_blocks = nblk; blk = b; nk = cnk; k_max = ck_max;
                            req_m0 = cm0; req_m1 = cm1; use_compact = comp; req_bytes = sat_add_sz(rb, aux);
                        }
                    }
                    if (blk) break;
                    if (!fb || cnk < 16) ++cnk;
                    else cnk = (cnk < last_nk && 2 * cnk > last_nk) ? last_nk : 2 * cnk;
                }
            }
            if (!run_untiled && !blk) {
                ws->required_bytes = minimum == SIZE_MAX ? 0 : sat_add_sz(minimum, aux);
                if (total_retained_bytes_locked(ctx) > limit) release_workspace(ctx);
                ret = OZAKI_ERR_WORKSPACE;
                goto dsyrk_done;
            }
        }
    } else {
        /* Estimate per-socket workspace for untiled native DSYRK (budget <= 11 GiB/socket).
         * For deep K > 65536, K-slab so every slab keeps Profile B byte-partials (<= 65536). */
        const size_t max_untiled_ws = 11ULL << 30;
        size_t np_est = (size_t)round_up_i(N, 32);
        size_t max_m_sock = np_est;
        if (use_dual) {
            int j_sp = compute_tri_split(N, eff_nt0, eff_nt1);
            max_m_sock = (size_t)round_up_i((N - j_sp > j_sp) ? (N - j_sp) : j_sp, 32);
        }
        int cnk = min_byte_nk;
        int ck_max = K, ck_min = K;
        k_slab_bounds(K, cnk, &ck_max, &ck_min);
        size_t kp_est = (size_t)round_up_i(ck_max < 64 ? 64 : ck_max, 64);
        __uint128_t est_ws = (__uint128_t)s_plan *
            (((__uint128_t)max_m_sock + np_est) * kp_est + (max_m_sock + 1024u) * (np_est + 512u));
        if (force_cap == 0 && est_ws <= max_untiled_ws) {
            run_untiled = true;
            nk = cnk;
            k_max = ck_max;
        } else if (force_cap == 0 && N <= 28672 && K >= 4096) {
            /* Prefer untiled K-slabbing over outer tiling when N fits residues cleanly,
             * while keeping every slab in byte-partial range (>= 2048) and <= 32 slabs. */
            __uint128_t rem_ws = (__uint128_t)s_plan * (max_m_sock + 1024u) * (np_est + 512u);
            int max_try_nk = (K / 2048 < 32) ? (K / 2048) : 32;
            if (max_try_nk > kt_all) max_try_nk = kt_all;
            if (rem_ws < max_untiled_ws) {
                for (int try_nk = cnk + 1; try_nk <= max_try_nk; ++try_nk) {
                    int tk_max = K, tk_min = K;
                    k_slab_bounds(K, try_nk, &tk_max, &tk_min);
                    if (tk_min < 2048) break;
                    size_t tkp = (size_t)round_up_i(tk_max < 64 ? 64 : tk_max, 64);
                    __uint128_t tws = rem_ws + (__uint128_t)s_plan * (max_m_sock + np_est) * tkp;
                    if (tws <= max_untiled_ws) {
                        run_untiled = true;
                        nk = try_nk;
                        k_max = tk_max;
                        break;
                    }
                }
            }
        }
        if (!run_untiled) {
            nk = min_byte_nk;
            k_slab_bounds(K, nk, &k_max, &ck_min);
            kp_est = (size_t)round_up_i(k_max < 64 ? 64 : k_max, 64);
            blk = (force_cap > 0) ? force_cap : 16384;
            if (blk < 64) blk = 64;
            blk = (blk / 32) * 32;
            while (blk > 256) {
                size_t bp = (size_t)blk;
                size_t mb = (size_t)(dual_ctx ? ((bp * 3u) / 4u) : bp);
                if ((__uint128_t)s_plan * ((mb + bp) * kp_est + (mb + 1024u) * (bp + 512u)) <= max_untiled_ws) break;
                blk = ((blk / 2) / 32) * 32;
                if (blk < 128) blk = 128;
            }
            dsyrk_tiled_plan_dims(ctx, dual_ctx, N, k_max, s_eff, blk, &req_m0, &req_m1);
        }
    }

    if (run_untiled) {
        release_if_budget_conflict(ctx, limit, req_m0, N, req_m1, N, k_max, s_plan, false, use_compact);
        if (ws) { ws->m_tile = N; ws->n_tile = N; ws->required_bytes = req_bytes; }
        if (nk == 1) {
            ret = run_dsyrk_untiled_locked(ctx, N, K, alpha, A, lda, beta, C, ldc,
                                           s_eff, s_plan, use_compact, limit, ws,
                                           use_dual, eff_nt0, eff_nt1, 0, NULL, 0, 0, prof);
            if (ret == OZAKI_AMX_ERR_ILLCOND) goto dsyrk_fallback;
            goto dsyrk_done;
        }
        int j_sp = (use_dual && eff_nt1 > 0 && N >= 256) ? compute_tri_split(N, eff_nt0, eff_nt1) : N;
        int do_dual_u = (use_dual && eff_nt1 > 0 && j_sp < N);
        int m0_u = do_dual_u ? j_sp : N, m1_u = do_dual_u ? (N - j_sp) : 0;
        int plan_rc = do_dual_u
            ? ensure_dual_plans_ex(ctx, false, use_compact, m0_u, N, m1_u, N, k_max, s_plan, NULL)
            : ensure_plan_ex(ctx, 0, false, use_compact, m0_u, N, k_max, s_plan, NULL);
        if (plan_rc != 0 || (limit && total_retained_bytes_locked(ctx) > limit)) {
            if (limit) {
                if (ws) {
                    size_t live = total_retained_bytes_locked(ctx);
                    if (live > ws->required_bytes) ws->required_bytes = live;
                }
                release_workspace(ctx);
            }
            ret = limit ? OZAKI_ERR_WORKSPACE : -1;
            goto dsyrk_done;
        }
        ozaki_amx_plan_set_active_window(ctx->plan0, 0, eff_nt0);
        if (do_dual_u) ozaki_amx_plan_set_active_window(ctx->plan1, 0, eff_nt1);
        ozaki_amx_profile_t acc = {0};
        double sb_ms = 0.0;
        int rc = scale_b_plan_locked(ctx, ctx->plan0, OZAKI_NO_TRANS, K, N, A, lda,
                                     s_eff, do_dual_u, &sb_ms);
        if (rc == OZAKI_AMX_ERR_ILLCOND) {
            ozaki_amx_plan_set_active_window(ctx->plan0, 0, 0);
            if (ctx->plan1) ozaki_amx_plan_set_active_window(ctx->plan1, 0, 0);
            goto dsyrk_fallback;
        }
        if (rc != 0) {
            ozaki_amx_plan_set_active_window(ctx->plan0, 0, 0);
            if (ctx->plan1) ozaki_amx_plan_set_active_window(ctx->plan1, 0, 0);
            ret = rc;
            goto dsyrk_done;
        }
        acc.scale_b_ms = sb_ms;
        for (int step = 0; step < nk; ++step) {
            int k_off = 0, ks = 0;
            ozaki_k_slab_span(K, nk, step, &k_off, &ks);
            ozaki_amx_config_t scfg;
            int sflags = 0;
            dsyrk_select_cfg(ctx, N, ks, &scfg, &sflags);
            ozaki_amx_plan_set_active_window(ctx->plan0, 0, eff_nt0);
            if (do_dual_u) ozaki_amx_plan_set_active_window(ctx->plan1, 0, eff_nt1);
            double eb_ms = 0.0;
            rc = encode_b_plan_locked(ctx, ctx->plan0, OZAKI_NO_TRANS, ks, N,
                                      A + (size_t)k_off * (size_t)lda, lda,
                                      s_eff, &scfg, do_dual_u, &eb_ms);
            if (rc != 0) { ret = rc; goto dsyrk_done; }
            acc.encode_pack_b_ms += eb_ms;
            int sf = (step + 1 < nk ? OZAKI_SLAB_MOD_ONLY : 0) | (step > 0 ? OZAKI_SLAB_ACCUM : 0);
            ozaki_amx_profile_t dp = {0};
            rc = run_dsyrk_untiled_locked(ctx, N, ks, alpha, A + (size_t)k_off * (size_t)lda, lda,
                                          beta, C, ldc, s_eff, s_plan, use_compact, 0, NULL,
                                          use_dual, eff_nt0, eff_nt1, 1, &scfg, sflags, sf, &dp);
            if (rc != 0) { ret = rc; goto dsyrk_done; }
            acc.encode_pack_a_ms += dp.encode_pack_a_ms;
            acc.amx_gemm_mod_ms += dp.amx_gemm_mod_ms;
            acc.ifma_crt_ms += dp.ifma_crt_ms;
        }
        acc.total_ms = now_ms() - t_all0;
        if (prof) *prof = acc;
        ret = 0;
        goto dsyrk_done;
    }

    /* Outer-tiled triangle path (extreme N > 28K, explicit tile_cap, or workspace budget):
     * 1) Verify full A is finite BEFORE writing any tile of C (100% atomic!).
     * 2) Compute ONLY diagonal blocks (native DSYRK) and upper off-diagonal blocks (DGEMM TN). */
    int req_n = (N < blk) ? N : blk;
    release_if_budget_conflict(ctx, limit, req_m0, req_n, req_m1, req_n, k_max, s_plan, false, use_compact);
    if (ws) { ws->m_tile = blk; ws->n_tile = blk; ws->required_bytes = req_bytes; }

    int plan_rc = (dual_ctx && req_m1 > 0)
        ? ensure_dual_plans_ex(ctx, false, use_compact, req_m0, req_n, req_m1, req_n, k_max, s_plan, NULL)
        : ensure_plan_ex(ctx, 0, false, use_compact, req_m0, req_n, k_max, s_plan, NULL);
    if (plan_rc != 0 || (limit && total_retained_bytes_locked(ctx) > limit)) {
        if (limit) {
            if (ws) {
                size_t live = total_retained_bytes_locked(ctx);
                if (live > ws->required_bytes) ws->required_bytes = live;
            }
            release_workspace(ctx);
        }
        ret = limit ? OZAKI_ERR_WORKSPACE : -1;
        goto dsyrk_done;
    }
    {
        int chk = check_a_locked(ctx, ctx->plan0, dual_ctx && ctx->plan1 != NULL, eff_nt0, eff_nt1,
                                 N, K, A, lda, OZAKI_TRANS);
        if (chk == OZAKI_AMX_ERR_ILLCOND) goto dsyrk_fallback;
        if (chk != 0) goto dsyrk_done;
    }

    ozaki_amx_plan_invalidate_scan_cache(ctx->plan0);
    if (ctx->plan1) ozaki_amx_plan_invalidate_scan_cache(ctx->plan1);

    ozaki_amx_profile_t acc = {0};
    /* j0-outer triangle walk: encode & pack each A_j (K x nb) into b_pack ONCE,
     * reusing it for diagonal DSYRK(j0, j0) and all strictly-upper C(0..j0-1, j0). */
    const int crt_pipe = resolve_env_crt_pipe(alpha, beta);
    const int dual_blk = dual_ctx && (blk >= 64) && (ctx->plan1 != NULL);
    const int auto_bytes = (OZAKI_ASM_PROFILE == OZAKI_ASM_B) && !crt_pipe &&
                           (!dual_blk || ctx->nt0 == ctx->nt1);

    for (int j0 = 0; j0 < N; j0 += blk) {
        int nb = (N - j0 < blk) ? (N - j0) : blk;
        const double *A_j = A + (size_t)j0;
        double *C_jj = C + (size_t)j0 * (size_t)ldc + (size_t)j0;

        int diag_nt0 = ctx->nt0, diag_nt1 = dual_ctx ? ctx->nt1 : 0;
        ozaki_select_concurrency(OZAKI_OP_DSYRK, nb, nb, k_max, s_eff,
                                 ctx->nt0, dual_ctx ? ctx->nt1 : 0, &diag_nt0, &diag_nt1);
        int diag_dual = (diag_nt1 > 0) && (nb >= 256) && (ctx->plan1 != NULL);
        int pack_dual = dual_ctx && (ctx->plan1 != NULL) && (j0 > 0 || diag_dual);

        if (nk == 1) {
            ozaki_amx_config_t dsyrk_cfg;
            int dsyrk_flags = 0;
            dsyrk_select_cfg(ctx, nb, K, &dsyrk_cfg, &dsyrk_flags);

            ozaki_amx_plan_set_active_window(ctx->plan0, 0, pack_dual ? ctx->nt0 : diag_nt0);
            if (pack_dual) ozaki_amx_plan_set_active_window(ctx->plan1, 0, ctx->nt1);
            double sb_ms = 0.0, eb_ms = 0.0;
            int rc = prepack_b_plan_locked(ctx, ctx->plan0, OZAKI_NO_TRANS, K, nb, A_j, lda,
                                           s_eff, &dsyrk_cfg, pack_dual, &sb_ms, &eb_ms);
            if (rc != 0) {
                ozaki_amx_plan_set_active_window(ctx->plan0, 0, 0);
                if (ctx->plan1) ozaki_amx_plan_set_active_window(ctx->plan1, 0, 0);
                ret = rc;
                goto dsyrk_done;
            }
            acc.scale_b_ms += sb_ms;
            acc.encode_pack_b_ms += eb_ms;

            ozaki_amx_profile_t dp = {0};
            rc = run_dsyrk_untiled_locked(ctx, nb, K, alpha, A_j, lda, beta, C_jj, ldc,
                                          s_eff, s_plan, use_compact, 0, NULL,
                                          diag_dual, diag_nt0, diag_nt1,
                                          1, &dsyrk_cfg, dsyrk_flags, 0, &dp);
            if (rc != 0) { ret = rc; goto dsyrk_done; }
            acc.encode_pack_a_ms += dp.encode_pack_a_ms;
            acc.amx_gemm_mod_ms += dp.amx_gemm_mod_ms;
            acc.ifma_crt_ms += dp.ifma_crt_ms;

            for (int i0 = j0 - blk; i0 >= 0; i0 -= blk) {
                const double *A_i = A + (size_t)i0;
                double *C_ij = C + (size_t)i0 * (size_t)ldc + (size_t)j0;
                ozaki_amx_profile_t op = {0};
                ozaki_amx_plan_set_active_window(ctx->plan0, 0, ctx->nt0);
                if (dual_blk) ozaki_amx_plan_set_active_window(ctx->plan1, 0, ctx->nt1);
                rc = run_prepacked_tile_plan_locked(ctx, ctx->plan0, OZAKI_TRANS, blk, nb, K,
                                                    alpha, A_i, lda, beta, C_ij, ldc, s_eff,
                                                    NULL, dsyrk_cfg.kc, 0, NULL, auto_bytes,
                                                    dual_blk, 0, crt_pipe, 0, &op);
                ozaki_amx_plan_set_active_window(ctx->plan0, 0, 0);
                if (dual_blk) ozaki_amx_plan_set_active_window(ctx->plan1, 0, 0);
                if (rc != 0) { ret = rc; goto dsyrk_done; }
                acc.scale_a_ms += op.scale_a_ms;
                acc.encode_pack_a_ms += op.encode_pack_a_ms;
                acc.amx_gemm_mod_ms += op.amx_gemm_mod_ms;
                acc.ifma_crt_ms += op.ifma_crt_ms;
            }
        } else {
            double sb_ms = 0.0;
            ozaki_amx_plan_set_active_window(ctx->plan0, 0, pack_dual ? ctx->nt0 : diag_nt0);
            if (pack_dual) ozaki_amx_plan_set_active_window(ctx->plan1, 0, ctx->nt1);
            int rc = scale_b_plan_locked(ctx, ctx->plan0, OZAKI_NO_TRANS, K, nb, A_j, lda,
                                         s_eff, pack_dual, &sb_ms);
            if (rc != 0) {
                ozaki_amx_plan_set_active_window(ctx->plan0, 0, 0);
                if (ctx->plan1) ozaki_amx_plan_set_active_window(ctx->plan1, 0, 0);
                ret = rc;
                goto dsyrk_done;
            }
            acc.scale_b_ms += sb_ms;
            int packed_b_idx = -1, packed_b_kc = -1;
            for (int step = 0; step < nk; ++step) {
                int k_off = 0, ks = 0;
                ozaki_k_slab_span(K, nk, step, &k_off, &ks);
                ozaki_amx_config_t dsyrk_cfg;
                int dsyrk_flags = 0;
                dsyrk_select_cfg(ctx, nb, ks, &dsyrk_cfg, &dsyrk_flags);
                ozaki_amx_plan_set_active_window(ctx->plan0, 0, pack_dual ? ctx->nt0 : diag_nt0);
                if (pack_dual) ozaki_amx_plan_set_active_window(ctx->plan1, 0, ctx->nt1);
                double eb_ms = 0.0;
                rc = encode_b_plan_locked(ctx, ctx->plan0, OZAKI_NO_TRANS, ks, nb,
                                          A_j + (size_t)k_off * (size_t)lda, lda,
                                          s_eff, &dsyrk_cfg, pack_dual, &eb_ms);
                if (rc != 0) { ret = rc; goto dsyrk_done; }
                acc.encode_pack_b_ms += eb_ms;
                packed_b_idx = step;
                packed_b_kc = dsyrk_cfg.kc;
                int sf = (step + 1 < nk ? OZAKI_SLAB_MOD_ONLY : 0) | (step > 0 ? OZAKI_SLAB_ACCUM : 0);
                ozaki_amx_profile_t dp = {0};
                rc = run_dsyrk_untiled_locked(ctx, nb, ks, alpha, A_j + (size_t)k_off * (size_t)lda, lda,
                                              beta, C_jj, ldc, s_eff, s_plan, use_compact, 0, NULL,
                                              diag_dual, diag_nt0, diag_nt1,
                                              1, &dsyrk_cfg, dsyrk_flags, sf, &dp);
                if (rc != 0) { ret = rc; goto dsyrk_done; }
                acc.encode_pack_a_ms += dp.encode_pack_a_ms;
                acc.amx_gemm_mod_ms += dp.amx_gemm_mod_ms;
                acc.ifma_crt_ms += dp.ifma_crt_ms;
            }

            int row_step = 0;
            for (int i0 = j0 - blk; i0 >= 0; i0 -= blk, ++row_step) {
                const double *A_i = A + (size_t)i0;
                double *C_ij = C + (size_t)i0 * (size_t)ldc + (size_t)j0;
                ozaki_amx_plan_set_active_window(ctx->plan0, 0, ctx->nt0);
                if (dual_blk) ozaki_amx_plan_set_active_window(ctx->plan1, 0, ctx->nt1);
                double sa_ms = 0.0;
                rc = scale_a_plan_locked(ctx, ctx->plan0, OZAKI_TRANS, blk, K,
                                         A_i, lda, s_eff, dual_blk, &sa_ms);
                if (rc != 0) {
                    ozaki_amx_plan_set_active_window(ctx->plan0, 0, 0);
                    if (dual_blk) ozaki_amx_plan_set_active_window(ctx->plan1, 0, 0);
                    ret = rc;
                    goto dsyrk_done;
                }
                acc.scale_a_ms += sa_ms;
                bool rev_k = ((row_step & 1) == 0);
                for (int step = 0; step < nk; ++step) {
                    int idx = rev_k ? (nk - 1 - step) : step;
                    int k_off = 0, ks = 0;
                    ozaki_k_slab_span(K, nk, idx, &k_off, &ks);
                    ozaki_amx_config_t dsyrk_cfg;
                    int dsyrk_flags = 0;
                    dsyrk_select_cfg(ctx, nb, ks, &dsyrk_cfg, &dsyrk_flags);
                    ozaki_amx_plan_set_active_window(ctx->plan0, 0, ctx->nt0);
                    if (dual_blk) ozaki_amx_plan_set_active_window(ctx->plan1, 0, ctx->nt1);
                    if (idx != packed_b_idx || dsyrk_cfg.kc != packed_b_kc) {
                        double eb_ms = 0.0;
                        rc = encode_b_plan_locked(ctx, ctx->plan0, OZAKI_NO_TRANS, ks, nb,
                                                  A_j + (size_t)k_off * (size_t)lda, lda,
                                                  s_eff, &dsyrk_cfg, pack_dual, &eb_ms);
                        if (rc != 0) { ret = rc; goto dsyrk_done; }
                        acc.encode_pack_b_ms += eb_ms;
                        packed_b_idx = idx;
                        packed_b_kc = dsyrk_cfg.kc;
                    }
                    int sf = OZAKI_SLAB_GIVEN_A |
                             (step + 1 < nk ? OZAKI_SLAB_MOD_ONLY : 0) |
                             (step > 0 ? OZAKI_SLAB_ACCUM : 0);
                    ozaki_amx_profile_t op = {0};
                    rc = run_prepacked_tile_plan_locked(ctx, ctx->plan0, OZAKI_TRANS, blk, nb, ks,
                                                        alpha, A_i + (size_t)k_off * (size_t)lda, lda,
                                                        beta, C_ij, ldc, s_eff,
                                                        NULL, dsyrk_cfg.kc, 0, NULL, auto_bytes,
                                                        dual_blk, 0, crt_pipe, sf, &op);
                    if (rc != 0) {
                        ozaki_amx_plan_set_active_window(ctx->plan0, 0, 0);
                        if (dual_blk) ozaki_amx_plan_set_active_window(ctx->plan1, 0, 0);
                        ret = rc;
                        goto dsyrk_done;
                    }
                    acc.encode_pack_a_ms += op.encode_pack_a_ms;
                    acc.amx_gemm_mod_ms += op.amx_gemm_mod_ms;
                    acc.ifma_crt_ms += op.ifma_crt_ms;
                }
                ozaki_amx_plan_set_active_window(ctx->plan0, 0, 0);
                if (dual_blk) ozaki_amx_plan_set_active_window(ctx->plan1, 0, 0);
            }
        }
    }

    acc.total_ms = now_ms() - t_all0;
    if (prof) *prof = acc;
    ret = 0;

    goto dsyrk_done;
dsyrk_fallback:
    if (limit) {
        ws->required_bytes = 0;
        ret = OZAKI_ERR_WORKSPACE;
    } else {
        ret = dispatch_avx512_dsyrk_locked(ctx, use_dual, eff_nt0, eff_nt1,
                                           N, K, alpha, A, lda, beta, C, ldc, t_all0, prof);
    }
dsyrk_done:
    if (ctx->plan0) ozaki_amx_plan_set_active_window(ctx->plan0, 0, 0);
    if (ctx->plan1) ozaki_amx_plan_set_active_window(ctx->plan1, 0, 0);
    if (ws && ret == OZAKI_ERR_WORKSPACE) last_required = ws->required_bytes;
    if (explicit_ws) ws->retained_bytes = total_retained_bytes_locked(ctx);
    pthread_mutex_unlock(&ctx->lock);
    return ret;
}

int ozaki_numa_dsyrk_lower(ozaki_blas_ctx_t *ctx,
                           int N, int K,
                           double alpha, const double *A, int lda,
                           double beta, double *C, int ldc,
                           int s, ozaki_amx_profile_t *prof) {
    return dsyrk_lower_internal(ctx, N, K, alpha, A, lda, beta, C, ldc, s, NULL, prof);
}

int ozaki_numa_dsyrk_lower_workspace(ozaki_blas_ctx_t *ctx,
                                     int N, int K,
                                     double alpha, const double *A, int lda,
                                     double beta, double *C, int ldc,
                                     int s, ozaki_workspace_t *ws,
                                     ozaki_amx_profile_t *prof) {
    if (!ctx || !ws || (unsigned)ws->mode > OZAKI_WS_MINIMUM) return -1;
    ws->m_tile = ws->n_tile = 0;
    ws->required_bytes = ws->retained_bytes = 0;
    if (N < 0 || K < 0) return -1;
    if (!N || !K || !alpha) {
        if (N > 0 && (!C || ldc < N || !isfinite(alpha) || !isfinite(beta))) return -1;
        if (ctx_recover_after_fork(ctx)) return -1;
        ctx_lock(ctx);
        size_t limit = workspace_limit(ws, ctx->num_sockets == 2);
        if (limit) trim_aux();
        if (limit && total_retained_bytes_locked(ctx) > limit) release_workspace(ctx);
        ws->retained_bytes = total_retained_bytes_locked(ctx);
        int rc = prepare_output(N, N, K, alpha, beta, C, ldc, 1, prof);
        pthread_mutex_unlock(&ctx->lock);
        return rc;
    }
    if (N > INT32_MAX - 65536 || K > INT32_MAX - 65536) return OZAKI_ERR_WORKSPACE;
    return dsyrk_lower_internal(ctx, N, K, alpha, A, lda, beta, C, ldc, s, ws, prof);
}

/* ============================================================================
 * 8. Internal Accessors for Complex ZGEMM (ozaki_zgemm.c)
 * ============================================================================ */

int ozaki_blas_ctx_lock_internal(ozaki_blas_ctx_t *ctx) {
    if (ctx_recover_after_fork(ctx)) return -1;
    ctx_lock(ctx);
    return 0;
}

void ozaki_blas_ctx_unlock_internal(ozaki_blas_ctx_t *ctx) {
    pthread_mutex_unlock(&ctx->lock);
}

void ozaki_blas_ctx_z2m_set_bytes_fn_internal(ozaki_blas_ctx_t *ctx,
                                              size_t (*fn)(const void *)) {
    if (ctx) ctx->z2m_bytes_fn = fn;
}

__attribute__((visibility("hidden")))
void ozaki_blas_ctx_z2m_set_alloc_bytes_fn_internal(ozaki_blas_ctx_t *ctx,
                                                    size_t (*fn)(const void *)) {
    if (ctx) ctx->z2m_alloc_bytes_fn = fn;
}

__attribute__((visibility("hidden")))
size_t ozaki_blas_ctx_effective_limit_locked_internal(const ozaki_blas_ctx_t *ctx,
                                                      const ozaki_workspace_t *ws) {
    if (!ctx) return 0u;
    ozaki_workspace_t tmp = {0};
    if (!ws) {
        (void)ctx_budget_limit(ctx, &tmp);
        ws = &tmp;
    }
    size_t limit = workspace_limit_ex(ws, ctx->num_sockets == 2, true);
    if (limit) trim_aux();
    return limit;
}

__attribute__((visibility("hidden")))
void ozaki_blas_ctx_release_workspace_locked_internal(ozaki_blas_ctx_t *ctx) {
    if (ctx) release_workspace(ctx);
}

__attribute__((visibility("hidden")))
size_t ozaki_blas_ctx_total_retained_locked_internal(const ozaki_blas_ctx_t *ctx) {
    return ctx ? total_retained_bytes_locked(ctx) : 0u;
}

__attribute__((visibility("hidden")))
size_t ozaki_blas_aux_retained_bytes_internal(void) {
    return aux_retained_bytes();
}

/* Workers used without a real pack need only a one-tile plan. */
static int ensure_worker_pools(ozaki_blas_ctx_t *ctx, bool need0, bool need1, bool compact) {
    /* A worker-only replacement also discards any B packed in that plan. */
    if (need0 || need1) ctx->prepacked_valid = 0;
    if (need0 && need1)
        return ensure_dual_plans_ex(ctx, false, compact, 64, 64, 64, 64, 64, 2, NULL);
    if (need0 || need1)
        return ensure_plan_ex(ctx, need1, false, compact, 64, 64, 64, 2, NULL);
    return 0;
}

static size_t worker_reservation(const ozaki_blas_ctx_t *ctx, bool need0, bool need1, bool compact) {
    return plan_pair_bytes(ctx->nt0, need0 ? 64 : 0, ctx->nt1, need1 ? 64 : 0, 64, 64, 2, false, compact);
}

__attribute__((visibility("hidden")))
int ozaki_blas_ctx_ensure_zgemm_workers_locked_internal(ozaki_blas_ctx_t *ctx,
                                                        int want_dual,
                                                        size_t limit,
                                                        int want_compact,
                                                        ozaki_amx_plan_t **out_plan0,
                                                        ozaki_amx_plan_t **out_plan1) {
    if (!ctx) return -1;
    if (!limit) {
        return ozaki_blas_ctx_ensure_workers_internal(ctx, want_dual, out_plan0, out_plan1);
    }
    bool use_dual = want_dual && ctx->num_sockets == 2;
    bool need0 = !ctx->plan0, need1 = use_dual && !ctx->plan1;
    bool compact = want_compact > 0;
    /* A small real call often has only one socket's plan. Add missing
     * workers without discarding a compatible plan on the other socket.
     * A second, explicit layout request makes room for the selected slabs. */
    bool compatible = !want_dual || (!ctx->shared_b[0] && !ctx->shared_b[1] &&
        (need0 || !use_dual || need1 || ctx->compact_scratch[0] == ctx->compact_scratch[1]));
    if (want_compact < 0 && compatible && (ctx->plan0 || (use_dual && ctx->plan1)))
        compact = ctx->compact_scratch[need0 ? 1 : 0];
    size_t live = total_retained_bytes_locked(ctx);
    size_t add = worker_reservation(ctx, need0, need1, compact);
    if (want_compact >= 0 || !compatible || live > limit || add > limit - live) {
        compact = want_compact > 0;
        need0 = true;
        need1 = use_dual;
        size_t aux = aux_retained_bytes();
        if (aux > limit) { release_workspace(ctx); return OZAKI_ERR_WORKSPACE; }
        size_t avail = limit - aux;
        size_t need = worker_reservation(ctx, true, use_dual, compact);
        if (!compact && need > avail) {
            compact = true;
            need = worker_reservation(ctx, true, use_dual, true);
        }
        if (need > avail) { release_workspace(ctx); return OZAKI_ERR_WORKSPACE; }
        release_real_plans(ctx);
        if (z2m_alloc_bytes_locked(ctx) > avail - need) release_z2m_state(ctx);
    }
    int rc = ensure_worker_pools(ctx, need0, need1, compact);
    if (rc || total_retained_bytes_locked(ctx) > limit) {
        release_workspace(ctx);
        return rc ? -1 : OZAKI_ERR_WORKSPACE;
    }
    if (out_plan0) *out_plan0 = ctx->plan0;
    if (out_plan1) *out_plan1 = use_dual ? ctx->plan1 : NULL;
    return 0;
}

int ozaki_blas_ctx_ensure_workers_internal(ozaki_blas_ctx_t *ctx, int want_dual,
                                           ozaki_amx_plan_t **out_plan0,
                                           ozaki_amx_plan_t **out_plan1) {
    if (!ctx) return -1;
    int use_dual = (want_dual && ctx->num_sockets == 2);
    /* When only one socket's output pointer is requested, touch only that socket
     * so concurrent single-socket callers never race on the peer socket's plan. */
    bool check0 = (out_plan0 != NULL || out_plan1 == NULL);
    bool check1 = use_dual && (out_plan1 != NULL || out_plan0 == NULL);
    bool need0 = check0 && (!ctx->plan0 || ctx->shared_b[0] || ctx->compact_scratch[0]);
    bool need1 = check1 && (!ctx->plan1 || ctx->shared_b[1] || ctx->compact_scratch[1]);
    if (ensure_worker_pools(ctx, need0, need1, false)) return -1;
    if (out_plan0) *out_plan0 = ctx->plan0;
    if (out_plan1) *out_plan1 = use_dual ? ctx->plan1 : NULL;
    return 0;
}

void ozaki_blas_ctx_s1_launch_internal(ozaki_blas_ctx_t *ctx, void (*fn)(void *), void *arg) {
    s1_coord_launch(&ctx->s1_coord, fn, arg);
}

void ozaki_blas_ctx_s1_wait_internal(ozaki_blas_ctx_t *ctx) {
    s1_coord_wait(&ctx->s1_coord);
}

void **ozaki_blas_ctx_z2m_slot_internal(ozaki_blas_ctx_t *ctx,
                                        void (***out_destroy_slot)(void *)) {
    if (out_destroy_slot) *out_destroy_slot = &ctx->z2m_destroy_fn;
    return &ctx->z2m_state;
}

void ozaki_blas_ctx_dual_b_cfg_internal(const ozaki_blas_ctx_t *ctx,
                                        ozaki_dual_b_mode_t *out_mode,
                                        int *out_split_variant,
                                        int *out_extra_flags) {
    if (out_mode) *out_mode = ctx->dual_b_mode;
    if (out_split_variant) *out_split_variant = ctx->dual_b_split_variant;
    if (out_extra_flags) *out_extra_flags = ctx->extra_flags;
}

void ozaki_blas_ctx_tile_caps_internal(const ozaki_blas_ctx_t *ctx,
                                       int *out_max_m_tile,
                                       int *out_max_n_tile) {
    if (out_max_m_tile) *out_max_m_tile = ctx->user_max_m_tile;
    if (out_max_n_tile) *out_max_n_tile = ctx->user_max_n_tile;
}

/* ============================================================================
 * 9. Single-Socket & Lock-Free Dual-Plan Public Helpers (Step 4 LU / Cholesky)
 * ============================================================================ */

static void reset_single_plan(ozaki_blas_ctx_t *ctx, int sock_idx) {
    ozaki_amx_plan_t **pp = sock_idx ? &ctx->plan1 : &ctx->plan0;
    if (*pp) { ozaki_amx_plan_destroy(*pp); *pp = NULL; }
    *(sock_idx ? &ctx->plan1_max_m : &ctx->plan0_max_m) = 0;
    *(sock_idx ? &ctx->plan1_max_n : &ctx->plan0_max_n) = 0;
    *(sock_idx ? &ctx->plan1_max_k : &ctx->plan0_max_k) = 0;
    *(sock_idx ? &ctx->plan1_max_s : &ctx->plan0_max_s) = 0;
    ctx->shared_b[sock_idx] = ctx->compact_scratch[sock_idx] = false;
    ctx->prepacked_valid = 0;
}

int ozaki_numa_get_plans_internal(ozaki_blas_ctx_t *ctx, int want_dual,
                                  ozaki_amx_plan_t **out_plan0,
                                  ozaki_amx_plan_t **out_plan1) {
    if (out_plan0) *out_plan0 = NULL;
    if (out_plan1) *out_plan1 = NULL;
    if (ctx_recover_after_fork(ctx) != 0) return -1;
    ctx_lock(ctx);
    if (!ozaki_blas_ctx_controls_match_internal(ctx)) {
        pthread_mutex_unlock(&ctx->lock);
        return -1;
    }
    int use_dual = (want_dual && ctx->num_sockets == 2);
    bool check0 = (out_plan0 != NULL || out_plan1 == NULL);
    bool check1 = use_dual && (out_plan1 != NULL || out_plan0 == NULL);
    size_t limit = ctx_budget_limit(ctx, NULL);
    if (limit) trim_aux();
    if (limit > 0 && total_retained_bytes_locked(ctx) > limit) {
        release_workspace(ctx);
    }
    /* Native AVX-512 solver kernels only use worker pools (never b_pack or c_i32_local),
     * so preserve live compact/shared-B plans instead of churning them per panel. */
    bool need0 = check0 && !ctx->plan0, need1 = check1 && !ctx->plan1;
    int rc = 0;
    if (need0 || need1) {
        bool compact = false;
        if (limit > 0) {
            size_t aux = aux_retained_bytes();
            if (aux >= limit) {
                last_required = sat_add_sz(worker_reservation(ctx, check0, check1, true), aux);
                pthread_mutex_unlock(&ctx->lock);
                return OZAKI_ERR_WORKSPACE;
            }
            size_t avail = limit - aux;
            size_t live = plan_bytes_locked(ctx);
            size_t add = worker_reservation(ctx, need0, need1, false);
            if (live > avail || add > avail - live) {
                if (!check1 && ctx->plan1) reset_single_plan(ctx, 1);
                if (!check0 && ctx->plan0) reset_single_plan(ctx, 0);
                live = plan_bytes_locked(ctx);
                if (live > avail || add > avail - live) {
                    compact = true;
                    add = worker_reservation(ctx, need0, need1, true);
                }
            }
            if (live > avail || add > avail - live) {
                release_real_plans(ctx);
                live = 0;
                need0 = check0;
                need1 = check1;
                add = worker_reservation(ctx, need0, need1, true);
                if (add > avail) {
                    last_required = sat_add_sz(add, aux);
                    pthread_mutex_unlock(&ctx->lock);
                    return OZAKI_ERR_WORKSPACE;
                }
            }
            if (z2m_alloc_bytes_locked(ctx) > avail - live - add) release_z2m_state(ctx);
        }
        rc = ensure_worker_pools(ctx, need0, need1, compact);
        if (rc == 0 && limit > 0 && total_retained_bytes_locked(ctx) > limit) {
            release_workspace(ctx);
            rc = OZAKI_ERR_WORKSPACE;
        }
    }
    if (rc == 0) {
        if (out_plan0) *out_plan0 = ctx->plan0;
        if (out_plan1) *out_plan1 = use_dual ? ctx->plan1 : NULL;
    }
    pthread_mutex_unlock(&ctx->lock);
    return rc;
}

static int shrink_single_plan_to_budget(int nt, int *io_m, int *io_n, int k, int s,
                                        size_t sock_limit, bool *out_compact) {
    for (int cmp = 0; cmp < 2; ++cmp) {
        int m = *io_m, n = *io_n;
        for (;;) {
            size_t req = ozaki_amx_plan_reservation_ex(nt, m, n, k, s, 0, cmp);
            if (req != SIZE_MAX && req <= sock_limit) {
                *io_m = m;
                *io_n = n;
                if (out_compact) *out_compact = (cmp != 0);
                return 0;
            }
            int nm = smaller_tile(m), nn = smaller_tile(n);
            if (n >= m && nn > 0) n = nn;
            else if (nm > 0) m = nm;
            else if (nn > 0) n = nn;
            else break;
        }
    }
    return OZAKI_ERR_WORKSPACE;
}

int ozaki_numa_prepare_plan_for_gemm(ozaki_blas_ctx_t *ctx,
                                     int sock_idx,
                                     int req_m, int req_n, int req_k, int s) {
    if (!ctx || req_m < 0 || req_n < 0 || req_k < 0) return -1;
    if (sock_idx > 1) return -1;
    if (req_m > INT32_MAX - 65536 || req_n > INT32_MAX - 65536 ||
        req_k > INT32_MAX - 65536) return OZAKI_ERR_WORKSPACE;
    if (sock_idx == 1 && (ctx->num_sockets < 2 || ctx->nt1 <= 0)) return -1;
    if (s != 0 && (s < 2 || s > OZAKI_MAX_MODULI)) return -1;

    int s_eff = (s == 0) ? 16 : s;
    int m_arg = (req_m < 32) ? 32 : req_m;
    int n_arg = (req_n < 32) ? 32 : req_n;
    int k_arg = (req_k < 64) ? 64 : req_k;

    if (ctx_recover_after_fork(ctx) != 0) return -1;
    ctx_lock(ctx);
    if (!ozaki_blas_ctx_controls_match_internal(ctx)) {
        pthread_mutex_unlock(&ctx->lock);
        return -1;
    }
    int rc = 0;
    int any_recreated = 0;

    size_t limit = ctx_budget_limit(ctx, NULL);
    int s_plan = (limit || s_eff > ctx->default_max_s) ? s_eff : ctx->default_max_s;
    int sockets = ctx->num_sockets == 2 && ctx->nt1 > 0 ? 2 : 1;
    int rm[2] = {0, 0}, rn[2] = {0, 0};
    bool rcmp[2] = {false, false};
    if (limit) trim_aux();
    size_t aux = limit ? aux_retained_bytes() : 0u;
    size_t plan_lim = (limit > aux) ? (limit - aux) : 0u;
    for (int i = 0; i < sockets; ++i) {
        if (sock_idx >= 0 && sock_idx != i) continue;
        int nt_i = i ? ctx->nt1 : ctx->nt0;
        int m_tile, n_tile;
        compute_outer_tile_dims_nt(ctx, nt_i, 0, k_arg, s_eff, &m_tile, &n_tile);
        rm[i] = m_arg < m_tile ? m_arg : m_tile;
        rn[i] = n_arg < n_tile ? n_arg : n_tile;
        size_t sock_lim = 0u;
        if (limit > 0) {
            if (sock_idx < 0 && sockets == 2) {
                sock_lim = plan_lim / 2u;
            } else if (sockets == 2) {
                ozaki_amx_plan_t *peer = i ? ctx->plan0 : ctx->plan1;
                size_t pb = ozaki_amx_plan_allocated_bytes(peer);
                sock_lim = (plan_lim > pb) ? (plan_lim - pb) : 0u;
            } else {
                sock_lim = plan_lim;
            }
            if (sock_lim == 0u ||
                shrink_single_plan_to_budget(nt_i, &rm[i], &rn[i], k_arg, s_plan, sock_lim, &rcmp[i]) != 0) {
                if (sock_idx >= 0 && sockets == 2 && sock_lim < plan_lim) {
                    reset_single_plan(ctx, 1 - i);
                    rm[i] = m_arg < m_tile ? m_arg : m_tile;
                    rn[i] = n_arg < n_tile ? n_arg : n_tile;
                    if (shrink_single_plan_to_budget(nt_i, &rm[i], &rn[i], k_arg, s_plan, plan_lim, &rcmp[i]) == 0)
                        continue;
                }
                if (total_retained_bytes_locked(ctx) > limit) release_workspace(ctx);
                pthread_mutex_unlock(&ctx->lock);
                return OZAKI_ERR_WORKSPACE;
            }
        }
    }
    if (limit > 0) {
        int r0 = (sock_idx < 0 || sock_idx == 0) ? rm[0] : 0;
        int r1 = (sockets == 2 && (sock_idx < 0 || sock_idx == 1)) ? rm[1] : 0;
        bool cmp_any = (r0 && rcmp[0]) || (r1 && rcmp[1]);
        release_if_budget_conflict(ctx, limit, r0, rn[0], r1, rn[1], k_arg, s_plan, false, cmp_any);
    }
    if (sock_idx < 0 && sockets == 2) {
        bool cmp_both = rcmp[0] || rcmp[1];
        rc = ensure_dual_plans_ex(ctx, false, cmp_both, rm[0], rn[0], rm[1], rn[1], k_arg, s_plan, &any_recreated);
    } else {
        int i = (sock_idx >= 0) ? sock_idx : 0;
        rc = ensure_plan_ex(ctx, i, false, rcmp[i], rm[i], rn[i], k_arg, s_plan, &any_recreated);
    }
    if (rc == 0 && limit > 0 && total_retained_bytes_locked(ctx) > limit) {
        release_workspace(ctx);
        rc = OZAKI_ERR_WORKSPACE;
    }

    if (rc || any_recreated) ctx->prepacked_valid = 0;
    pthread_mutex_unlock(&ctx->lock);
    return rc;
}

int ozaki_numa_dgemm_single_plan_ex(ozaki_blas_ctx_t *ctx,
                                    int sock_idx,
                                    ozaki_trans_t trans_a, ozaki_trans_t trans_b,
                                    int M, int N, int K,
                                    double alpha, const double *A, int lda,
                                    const double *B, int ldb,
                                    double beta, double *C, int ldc,
                                    int s, const ozaki_amx_config_t *cfg_override,
                                    ozaki_amx_profile_t *prof) {
    if (!ctx || M < 0 || N < 0 || K < 0) return -1;
    if (sock_idx < 0 || sock_idx > 1) return -1;
    if (sock_idx == 1 && (ctx->num_sockets < 2 || ctx->nt1 <= 0)) return -1;
    int ready = prepare_output(M, N, K, alpha, beta, C, ldc, 0, prof);
    if (ready <= 0) return ready;
    if (!valid_real_input(A, lda, M, K, trans_a) ||
        !valid_real_input(B, ldb, K, N, trans_b)) return -1;
    if (s != 0 && (s < 2 || s > OZAKI_MAX_MODULI)) return -1;

    if (ctx_recover_after_fork(ctx) != 0) return -1;

    double t_all0 = now_ms();
    int ret = -1;
    bool held_lock = true;
    ctx_lock_for(ctx, sock_idx);
    if (!ozaki_blas_ctx_controls_match_internal(ctx)) {
        pthread_mutex_unlock(&ctx->lock);
        return -1;
    }
    /* With a limit this is the ordinary subset operation. Use the same
     * planner, error reporting and fallback policy, including K slabs.
     * Reacquire the context for both sockets before any eviction. */
    if (ctx_budget_limit(ctx, NULL)) {
        pthread_mutex_unlock(&ctx->lock);
        return ozaki_numa_dgemm_subset_ex(ctx, trans_a, trans_b, M, N, K,
            alpha, A, lda, B, ldb, beta, C, ldc, s,
            0, sock_idx ? 0 : ctx->nt0, 0, sock_idx ? ctx->nt1 : 0, cfg_override, prof);
    }
    last_required = 0;
    ctx->sock_busy[sock_idx] = 1;
    ctx->prepacked_valid = 0;

    int nt = sock_idx ? ctx->nt1 : ctx->nt0;
    int s_eff = s ? s : 16;
    int s_plan = s_eff > ctx->default_max_s ? s_eff : ctx->default_max_s;

    int m_tile = 0, n_tile = 0;
    compute_outer_tile_dims_nt(ctx, nt, 0, K, s_eff, &m_tile, &n_tile);
    int req_m = (M < m_tile) ? M : m_tile;
    int req_n = (N < n_tile) ? N : n_tile;
    /* Reuse larger-K plans across the smaller recursive TRSM updates. */
    if (plan_needs_recreate(ctx, sock_idx, false, false, min_int(req_m, 2048),
                            min_int(req_n, 4096), K, s_plan) &&
        ensure_single_plan(ctx, sock_idx, req_m, req_n, K, s_plan, NULL))
        goto unlock;

    ozaki_amx_plan_t *plan = sock_idx ? ctx->plan1 : ctx->plan0;
    int max_m = sock_idx ? ctx->plan1_max_m : ctx->plan0_max_m;
    int max_n = sock_idx ? ctx->plan1_max_n : ctx->plan0_max_n;
    int eff_m_tile = max_m < m_tile ? max_m : m_tile;
    int eff_n_tile = max_n < n_tile ? max_n : n_tile;
    if (eff_m_tile < 32) eff_m_tile = 32;
    if (eff_n_tile < 32) eff_n_tile = 32;

    /* The pin protects this plan while the other socket computes. */
    pthread_mutex_unlock(&ctx->lock);
    held_lock = false;

    int nt_eff = ozaki_amx_plan_active_nthreads(plan);
    int crt_pipe = resolve_env_crt_pipe(alpha, beta);
    int already_verified = 0;

    if (s == 0) {
        ozaki_amx_mat_stats_t sa, sb;
        int a_cm = (trans_a == OZAKI_TRANS) ? 1 : 0;
        int b_cm = (trans_b == OZAKI_NO_TRANS) ? 1 : 0;
        if (ozaki_amx_scan_mat_stats_f64(plan, M, K, lda, a_cm, A, &sa) != 0 ||
            ozaki_amx_scan_mat_stats_f64(plan, N, K, ldb, b_cm, B, &sb) != 0) {
            ret = -1;
            goto unlock;
        }
        int thresh = ozaki_amx_illcond_spread_threshold();
        if (thresh > 0 && (sa.max_vec_spread >= thresh || sb.max_vec_spread >= thresh)) {
            ret = dispatch_avx512_dgemm_locked(ctx, 0, plan, trans_a, trans_b, M, N, K,
                                               alpha, A, lda, B, ldb, beta, C, ldc, t_all0, prof);
            goto unlock;
        }
        s_eff = ozaki_amx_select_s_from_stats(K, &sa, &sb, 1);
        already_verified = 1;
    }

    const int single_bytes = (OZAKI_ASM_PROFILE == OZAKI_ASM_B) &&
                             !cfg_override && !crt_pipe;

    if (M <= eff_m_tile && N <= eff_n_tile) {
        gemm_tuning_t t;
        if (!single_bytes || !ozaki_blas_select_byte_grid_internal(
                nt_eff, M, N, K, ctx->extra_flags, &t.cfg, &t.ml3, &t.flags)) {
            t = tune_gemm(ctx, nt_eff, 1, M, N, K, cfg_override);
        } else {
            t.ml3 = ozaki_byte_l2_refine_ml3_l2(
                (M - 1) / 32 + 1, (N - 1) / 32 + 1, nt_eff, t.flags, t.cfg.kc,
                ozaki_amx_plan_scratch_tiles(plan), t.ml3, ozaki_amx_l2_kib(), NULL);
        }
        ret = ozaki_amx_dgemm_ex(plan, trans_a, trans_b, M, N, K,
                                 alpha, A, lda, B, ldb, beta, C, ldc,
                                 s_eff, &t.cfg, crt_pipe, t.ml3, t.flags, prof);
        if (ret == OZAKI_AMX_ERR_ILLCOND) {
            ret = dispatch_avx512_dgemm_locked(ctx, 0, plan, trans_a, trans_b, M, N, K,
                                               alpha, A, lda, B, ldb, beta, C, ldc, t_all0, prof);
        }
        goto unlock;
    }

    /* Outer-tiled fallback with atomic finiteness + spread pre-check and single B-slab prepack */
    if (!already_verified) {
        int a_cm = (trans_a == OZAKI_TRANS) ? 1 : 0;
        int b_cm = (trans_b == OZAKI_NO_TRANS) ? 1 : 0;
        int thresh = ozaki_amx_illcond_spread_threshold();
        int rca = ozaki_amx_check_finite_and_spread_f64(plan, M, K, lda, a_cm, A, thresh, NULL);
        int rcb = (rca == 0) ? ozaki_amx_check_finite_and_spread_f64(plan, N, K, ldb, b_cm, B, thresh, NULL) : 0;
        int chk = combine_err_codes(rca, rcb);
        if (chk == OZAKI_AMX_ERR_ILLCOND) {
            ret = dispatch_avx512_dgemm_locked(ctx, 0, plan, trans_a, trans_b, M, N, K,
                                               alpha, A, lda, B, ldb, beta, C, ldc, t_all0, prof);
            goto unlock;
        }
        if (chk != 0) {
            ret = -1;
            goto unlock;
        }
    }

    int max_m_blk = M < eff_m_tile ? M : eff_m_tile;
    int max_n_blk = N < eff_n_tile ? N : eff_n_tile;
    gemm_tuning_t grid = {0};
    int use_bytes = single_bytes && ozaki_blas_select_byte_grid_internal(
        nt_eff, max_m_blk, max_n_blk, K, ctx->extra_flags,
        &grid.cfg, &grid.ml3, &grid.flags) != 0;
    ozaki_amx_config_t cfg_b = use_bytes
        ? grid.cfg
        : resolve_b_pack_cfg(nt_eff, 1, max_m_blk, max_n_blk, K, cfg_override);

    ozaki_amx_profile_t acc = {0};
    gemm_tiles_t tiles = {
        .plan = plan, .m_tile = eff_m_tile, .n_tile = eff_n_tile, .s = s_eff,
        .override = cfg_override, .b_cfg = &cfg_b,
        .independent = 1, .crt_pipe = crt_pipe,
        .reuse = (M <= eff_m_tile) ? 1 : 0,
        .auto_bytes = use_bytes ? 1 : 0
    };
    ret = run_gemm_tiles(ctx, &tiles, trans_a, trans_b, M, N, K, alpha, A, lda, B, ldb,
                         beta, C, ldc, &acc);
    if (ret) goto unlock;
    acc.total_ms = now_ms() - t_all0;
    if (prof) *prof = acc;
    ret = 0;

unlock:
    if (!held_lock) pthread_mutex_lock(&ctx->lock);
    ctx->sock_busy[sock_idx] = 0;
    pthread_cond_broadcast(&ctx->idle);
    pthread_mutex_unlock(&ctx->lock);
    return ret;
}
