#ifndef OZAKI_ZGEMM_H
#define OZAKI_ZGEMM_H

#include "ozaki_blas.h"

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    double re;
    double im;
} ozaki_complex64_t;

#ifndef OZAKI_ROW_MAJOR
#define OZAKI_ROW_MAJOR 101
#endif
#ifndef OZAKI_COL_MAJOR
#define OZAKI_COL_MAJOR 102
#endif
#ifndef OZAKI_CBLAS_NO_TRANS
#define OZAKI_CBLAS_NO_TRANS 111
#endif
#ifndef OZAKI_CBLAS_TRANS
#define OZAKI_CBLAS_TRANS 112
#endif
#ifndef OZAKI_CONJ_TRANS
#define OZAKI_CONJ_TRANS 113
#endif

#define OZAKI_Z2M_MAX_MODULI 18
#define OZAKI_Z4M_MAX_MODULI 25 /* Precision limit for the 208-bit 4M CRT path. */

typedef enum {
    OZAKI_ZGEMM_ALGO_AUTO = 0, /* 2M Gaussian-CRT with automatic Re/Im imbalance fallback to 4M */
    OZAKI_ZGEMM_ALGO_2M   = 1, /* Force 2M Gaussian-CRT (2 real modular INT8 AMX GEMMs) */
    OZAKI_ZGEMM_ALGO_4M   = 2  /* Force exact 4M split Re/Im real Ozaki-II GEMMs */
} ozaki_zgemm_algo_t;

typedef struct {
    int s;
    uint16_t m[OZAKI_Z2M_MAX_MODULI];
    uint16_t r[OZAKI_Z2M_MAX_MODULI];          /* r[t]^2 === -1 (mod m[t]) */
    int16_t  r_centered[OZAKI_Z2M_MAX_MODULI]; /* centered r[t] in [-(m-1)/2, +(m-1)/2] */
    uint16_t inv2[OZAKI_Z2M_MAX_MODULI];       /* 2 * inv2[t] === 1 (mod m[t]) */
    uint16_t inv2r[OZAKI_Z2M_MAX_MODULI];      /* 2 * r[t] * inv2r[t] === 1 (mod m[t]) */
    ozaki_amx_moduli_t crt_table;              /* initialized via ozaki_amx_init_custom_moduli */
} ozaki_z2m_moduli_table_t;

typedef struct {
    int s;                    /* Select 2..18 (2M) or 2..25 (4M/AUTO), or 0 for default 17 (2M) / 16 (4M). */
    int algo;                 /* ozaki_zgemm_algo_t: AUTO=0, 2M=1, 4M=2 */
    int imbalance_delta_bits; /* default 12; <0 => default 12; 0 disables Re/Im imbalance fallback */
    int dual_b_mode;          /* -1 => ctx default (split_fused); 0 => SPLIT; 1 => DUP */
} ozaki_zgemm_options_t;

typedef struct {
    double total_ms;
    double enc_a_ms;
    double scale_b_ms;
    double enc_b_ms;
    double amx_ms;
    double crt_ms;
    double amx_tops;
    int actual_s;
    int actual_algo;         /* OZAKI_ZGEMM_ALGO_2M (1) or OZAKI_ZGEMM_ALGO_4M (2) */
    int fell_back_imbalance; /* 1 if AUTO fell back from 2M to 4M due to Re/Im scale imbalance */
} ozaki_zgemm_info_t;

#if defined(__cplusplus)
static_assert(sizeof(ozaki_complex64_t) == 16, "ozaki_complex64_t must be 16 bytes");
#elif defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
_Static_assert(sizeof(ozaki_complex64_t) == 16, "ozaki_complex64_t must be 16 bytes");
#endif

/* Initialize Gaussian-CRT 2M (4k+1) moduli table for s in [2, OZAKI_Z2M_MAX_MODULI] */
int ozaki_z2m_moduli_init(int s, ozaki_z2m_moduli_table_t *out);

/* Initialize ozaki_zgemm_options_t to safe high-performance defaults */
void ozaki_zgemm_options_init(ozaki_zgemm_options_t *opts);

/* Shape-based routing heuristic for LD_PRELOAD ZGEMM interception (returns 1 for Ozaki AMX, 0 for fallback) */
int ozaki_blas_should_use_amx_zgemm(int M, int N, int K, int nthreads);

/*
 * Complex FP64 ZGEMM via 2M Gaussian-CRT (4k+1 moduli) + Auto Re/Im Imbalance Fallback to 4M:
 *   C := alpha * op(A) * op(B) + beta * C
 *
 * - Supports both OZAKI_ROW_MAJOR (101) and OZAKI_COL_MAJOR (102)
 * - Supports all 9 combinations of NoTrans (111 or 0), Trans (112 or 1), ConjTrans (113)
 * - Supports arbitrary complex alpha / beta, arbitrary odd (M, N, K), and K > 65536
 * - Uses existing pinned Socket 0 (+ Socket 1) pools inside ctx with split_fused EncB and
 *   locked L3-resident 2048x4096 KC=768 AMX superblocking on 32c/64c large matrices.
 * - Returns 0 on success, -1 on invalid arguments / non-finite input / OOM.
 */
int ozaki_blas_zgemm(ozaki_blas_ctx_t *ctx,
                     int order, int trans_a, int trans_b,
                     int M, int N, int K,
                     ozaki_complex64_t alpha,
                     const ozaki_complex64_t *A, int lda,
                     const ozaki_complex64_t *B, int ldb,
                     ozaki_complex64_t beta,
                     ozaki_complex64_t *C, int ldc,
                     const ozaki_zgemm_options_t *opts,
                     ozaki_zgemm_info_t *info);

/* Row-major NN, explicit 2M, s=2..18 (0 selects 17).
 * Pass B to compute C and save the packed B and its column scales in ctx.
 * Later calls with B=NULL ignore ldb and use that snapshot. A, C, alpha
 * and beta may change. The original B may be modified or freed. Reuse
 * reports zero scale_b_ms and enc_b_ms in the optional timing record.
 * Keep M/N/K, effective s and configuration fixed. Use a dedicated context
 * or serialize the sequence. Pass B again after trimming, a different
 * ZGEMM or any failure. Quick returns (M, N or K zero, or alpha=0)
 * neither request nor create a snapshot.
 * Requires one full tile in an uncapped context. Returns OZAKI_ERR_WORKSPACE
 * for unsupported layouts or budgets, -1 for missing/incompatible snapshots,
 * invalid data or a spread requiring raw-input fallback, 0 on success. */
int ozaki_blas_zgemm_2m_fixed_b(ozaki_blas_ctx_t *ctx, int M, int N, int K,
                                ozaki_complex64_t alpha, const ozaki_complex64_t *A, int lda,
                                const ozaki_complex64_t *B, int ldb,
                                ozaki_complex64_t beta, ozaki_complex64_t *C, int ldc,
                                int s, ozaki_zgemm_info_t *info);

/* Bounded complex FP64 ZGEMM honoring ozaki_workspace_t (Performance / Balanced /
 * Compact / explicit max_bytes). Auto-trims idle cached real plans before failing,
 * and returns OZAKI_ERR_WORKSPACE (-3) without modifying C if impossible. */
int ozaki_blas_zgemm_workspace(ozaki_blas_ctx_t *ctx,
                               int order, int trans_a, int trans_b,
                               int M, int N, int K,
                               ozaki_complex64_t alpha,
                               const ozaki_complex64_t *A, int lda,
                               const ozaki_complex64_t *B, int ldb,
                               ozaki_complex64_t beta,
                               ozaki_complex64_t *C, int ldc,
                               const ozaki_zgemm_options_t *opts,
                               ozaki_workspace_t *ws,
                               ozaki_zgemm_info_t *info);

#ifdef __cplusplus
}
#endif

#endif /* OZAKI_ZGEMM_H */
