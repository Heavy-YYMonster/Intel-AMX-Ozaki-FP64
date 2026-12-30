#ifndef OZAKI_AMX_H
#define OZAKI_AMX_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define OZAKI_MAX_MODULI 25
#define OZAKI_MAX_LIMBS  16

typedef struct {
    int s;
    uint16_t m[OZAKI_MAX_MODULI];
    uint16_t y_inv[OZAKI_MAX_MODULI];

    /* Legacy values for s <= 16 and M < 2^128. Both fields are zero otherwise. */
    __uint128_t M_u128;
    __uint128_t M_half_u128;
    double log2_M;
    double log2_budget;

    /* Base-2^52 limbs of M, least significant first, for AVX-512 IFMA CRT */
    uint64_t M_52[4];

    /* round(2^156 * y_inv[t] / m[t]) mod 2^156, least significant limb first */
    uint64_t w156[OZAKI_MAX_MODULI][3];

    /* round(2^104 * y_inv[t] / m[t]) mod 2^104, least significant limb first */
    uint64_t w104[OZAKI_MAX_MODULI][2];

    /* round(2^208 * y_inv[t] / m[t]) mod 2^208, least significant limb first */
    uint64_t w208[OZAKI_MAX_MODULI][4];

    /* Multi-limb base-2^16 representations for scalar Ref-B oracle */
    uint16_t M_limbs[OZAKI_MAX_LIMBS];
    int M_nlimbs;
    uint16_t M_half_limbs[OZAKI_MAX_LIMBS];
    int M_half_nlimbs;
    uint16_t Mi_yi_limbs[OZAKI_MAX_MODULI][OZAKI_MAX_LIMBS];
    int Mi_yi_nlimbs[OZAKI_MAX_MODULI];

    /* AVX-512 fused encode helpers for q = q_hi * 2^32 + q_lo */
    double c32_pd[OZAKI_MAX_MODULI];
    double m_pd[OZAKI_MAX_MODULI];
    double inv_m_pd[OZAKI_MAX_MODULI];

    /* AVX-512 16-wide XOR+vpmaddwd+FP32 bit-exact encode helpers */
    int32_t enc_c01_i32[OZAKI_MAX_MODULI]; /* packed int16 {1, c16_centered} */
    int32_t enc_c23_i32[OZAKI_MAX_MODULI]; /* packed int16 {c32_centered, c48_centered} */
    int32_t enc_bias_i32[OZAKI_MAX_MODULI];/* centered (32768*(1 + 2^16 + 2^32) mod m) */
    int32_t enc_b16_i32[OZAKI_MAX_MODULI]; /* centered (32768 mod m) */
    float m_ps[OZAKI_MAX_MODULI];
    float inv_m_ps[OZAKI_MAX_MODULI];

    /* AVX-512 fused int32 -> uint8 signed mod m_t helpers */
    int32_t magic_i32[OZAKI_MAX_MODULI];
    uint64_t barrett_recip[OZAKI_MAX_MODULI];
} ozaki_amx_moduli_t;

typedef struct {
    int mc;        /* macro-tile rows, multiple of 32 (default 128) */
    int nc;        /* macro-tile cols, multiple of 32 (default 128) */
    int kc;        /* macro-tile K, multiple of 64 (default 512; <=0 means direct-K) */
    int stream_b;  /* 1 = tileloaddt1 for B, 0 = tileloadd for B */
} ozaki_amx_config_t;

typedef struct {
    double scale_a_ms;
    double encode_pack_a_ms;
    double scale_b_ms;
    double encode_pack_b_ms;
    double amx_gemm_mod_ms;
    double ifma_crt_ms;
    double total_ms;
} ozaki_amx_profile_t;

typedef struct ozaki_amx_plan ozaki_amx_plan_t;

typedef enum {
    OZAKI_NO_TRANS = 0,
    OZAKI_TRANS = 1
} ozaki_trans_t;

/* Moduli initialization & scalar Ref-B oracle (src/ozaki_moduli.c) */
int ozaki_amx_init_moduli(int s, ozaki_amx_moduli_t *out);
int ozaki_amx_init_custom_moduli(int s, const uint16_t *moduli, ozaki_amx_moduli_t *out);
int32_t ozaki_ref_fast_shift(int K, const double *x, size_t stride, double log2_budget);
int ozaki_ref_encode_elem_f64(double x, int shift_pow2, int s, const uint16_t *moduli, int8_t *out_centered);
uint8_t ozaki_ref_barrett_mod_i32(int32_t x, uint16_t m, uint64_t recip);
/* Scalar multi-limb CRT for all supported s. The name is historical. */
double ozaki_ref_crt_exact_u128(const ozaki_amx_moduli_t *tbl, const uint8_t *res, int shift_scale);
int ozaki_ref_dgemm(int M, int N, int K, const double *A, const double *B, double *C, int s);

/* AMX OS permission & runtime pinning (src/ozaki_amx_kernels.c) */
int ozaki_amx_request_perm(void);
int ozaki_amx_pin_cpu(int cpu_id);
ozaki_amx_config_t ozaki_amx_default_config(void);

/* Reusable workspace + persistent pinned thread pool */
ozaki_amx_plan_t *ozaki_amx_plan_create(int nthreads, int max_batch, int max_m, int max_n, int max_k, int max_s);
ozaki_amx_plan_t *ozaki_amx_plan_create_pinned(int nthreads, const int *cpu_ids,
                                               int max_batch, int max_m, int max_n, int max_k, int max_s);
void ozaki_amx_plan_destroy(ozaki_amx_plan_t *plan);
size_t ozaki_amx_plan_workspace_bytes(const ozaki_amx_plan_t *plan);

/* Expose internal pack/epilogue/CRT blocks for bit-exact unit testing and Phase 0 */
int ozaki_amx_encode_pack_a(ozaki_amx_plan_t *plan, int M, int K, const double *A, int lda,
                            const ozaki_amx_moduli_t *tbl);
int ozaki_amx_encode_pack_b(ozaki_amx_plan_t *plan, int K, int N, const double *B, int ldb,
                            const ozaki_amx_moduli_t *tbl);
int ozaki_amx_dgemm(ozaki_amx_plan_t *plan, int M, int N, int K,
                    const double *A, int lda, const double *B, int ldb,
                    double *C, int ldc, int s,
                    const ozaki_amx_config_t *cfg, ozaki_amx_profile_t *prof);
int ozaki_amx_dgemm_coproc(ozaki_amx_plan_t *plan, int M, int N, int K,
                           const double *A, int lda, const double *B, int ldb,
                           double *C, int ldc, int s,
                           const ozaki_amx_config_t *cfg, int crt_pipe_mode,
                           ozaki_amx_profile_t *prof);
int ozaki_amx_dgemm_coproc_tuned(ozaki_amx_plan_t *plan, int M, int N, int K,
                                 const double *A, int lda, const double *B, int ldb,
                                 double *C, int ldc, int s,
                                 const ozaki_amx_config_t *cfg,
                                 int crt_pipe_mode, int m_l3_rows, int use_nt_u8,
                                 ozaki_amx_profile_t *prof);
int ozaki_amx_dgemm_ex(ozaki_amx_plan_t *plan, ozaki_trans_t trans_a, ozaki_trans_t trans_b,
                       int M, int N, int K, double alpha,
                       const double *A, int lda, const double *B, int ldb,
                       double beta, double *C, int ldc, int s,
                       const ozaki_amx_config_t *cfg,
                       int crt_pipe_mode, int m_l3_rows, int use_nt_u8,
                       ozaki_amx_profile_t *prof);
int ozaki_amx_scale_b_ex(ozaki_amx_plan_t *plan, ozaki_trans_t trans_b,
                         int K, int N, const double *B, int ldb, int s,
                         int32_t *nu_out, uint8_t *col_fast_out);
int ozaki_amx_scale_b_cols_ex(ozaki_amx_plan_t *plan, ozaki_trans_t trans_b,
                              int K, int N, int j_start, int j_end,
                              const double *B, int ldb, int s,
                              int32_t *nu_out, uint8_t *col_fast_out);
int ozaki_amx_prepack_b_ex(ozaki_amx_plan_t *plan, ozaki_trans_t trans_b,
                           int K, int N, const double *B, int ldb, int s,
                           const ozaki_amx_config_t *cfg,
                           const int32_t *nu_in, const uint8_t *col_fast_in);
/* Pack A with caller-computed row shifts and signed-int64 eligibility flags. */
int ozaki_amx_prepack_a_scaled_ex(ozaki_amx_plan_t *plan, ozaki_trans_t trans_a,
                                  int M, int K, const double *A, int lda, int s,
                                  const ozaki_amx_config_t *cfg, const int32_t *mu_in,
                                  const uint8_t *row_fast_in);
int ozaki_amx_prepack_b_cols_ex(ozaki_amx_plan_t *plan, ozaki_trans_t trans_b,
                                int K, int N, int j_start, int j_end,
                                const double *B, int ldb, int s,
                                const ozaki_amx_config_t *cfg,
                                const int32_t *nu_in, const uint8_t *col_fast_in);
int ozaki_amx_prepack_b_cols_dual_ex(ozaki_amx_plan_t *plan, ozaki_trans_t trans_b,
                                     int K, int N, int j_start, int j_end,
                                     const double *B, int ldb, int s,
                                     const ozaki_amx_config_t *cfg,
                                     const int32_t *nu_in, const uint8_t *col_fast_in,
                                     int8_t *peer_b_pack);
int ozaki_amx_prepack_b_and_enca_cols_dual_ex(ozaki_amx_plan_t *plan,
                                              ozaki_trans_t trans_a, int M, const double *A, int lda,
                                              ozaki_trans_t trans_b, int K, int N,
                                              int j_start, int j_end, const double *B, int ldb,
                                              int s, const ozaki_amx_config_t *cfg,
                                              int k_b_workers, int check_illcond,
                                              int8_t *peer_b_pack,
                                              ozaki_amx_profile_t *prof);
int ozaki_amx_dgemm_prepacked_b_ex(ozaki_amx_plan_t *plan, ozaki_trans_t trans_a,
                                   int M, int N, int K, double alpha,
                                   const double *A, int lda,
                                   double beta, double *C, int ldc, int s,
                                   const ozaki_amx_config_t *cfg,
                                   int crt_pipe_mode, int m_l3_rows, int use_nt_u8,
                                   ozaki_amx_profile_t *prof);
int ozaki_amx_dgemm_prepacked_ab_ex(ozaki_amx_plan_t *plan,
                                    int M, int N, int K, double alpha,
                                    double beta, double *C, int ldc, int s,
                                    const ozaki_amx_config_t *cfg,
                                    int crt_pipe_mode, int m_l3_rows, int use_nt_u8,
                                    ozaki_amx_profile_t *prof);
int ozaki_amx_select_adaptive_s(int M, int N, int K, const int32_t *mu, const int32_t *nu);
int ozaki_amx_dgemm_batched(ozaki_amx_plan_t *plan, int batch, int M, int N, int K,
                            const double *A_batch, const double *B_batch, double *C_batch,
                            int s, const ozaki_amx_config_t *cfg, ozaki_amx_profile_t *prof);

/* Raw INT8 AMX GEMM (packed A_tile, packed VNNI4 B_tile -> row-major int32 C) for Phase 0 */
void ozaki_amx_pack_i8_a(int M, int K, const int8_t *A, int lda, int8_t *A_pack);
void ozaki_amx_pack_i8_b_vnni4(int K, int N, const int8_t *B, int ldb, int8_t *B_pack);
int ozaki_amx_raw_i8_gemm(ozaki_amx_plan_t *plan, int M, int N, int K,
                          const int8_t *A_pack, const int8_t *B_pack, int32_t *C_i32, int ldc,
                          const ozaki_amx_config_t *cfg);

/* Direct unit-test hooks for IFMA CRT & packed buffers */
void ozaki_amx_crt_ifma_row(const ozaki_amx_moduli_t *tbl, int cols,
                            const uint8_t *const *rem_ptrs, int32_t mu_i, const int32_t *nu,
                            double *C_row);
void ozaki_amx_reduce_mod_tile_test(const ozaki_amx_moduli_t *tbl, int slice_idx,
                                    const int32_t *tile32x32, uint8_t *out32x32);
const int8_t *ozaki_amx_plan_a_pack(const ozaki_amx_plan_t *plan, int slice_idx);
const int8_t *ozaki_amx_plan_b_pack(const ozaki_amx_plan_t *plan, int slice_idx);
const int32_t *ozaki_amx_plan_mu(const ozaki_amx_plan_t *plan);
const int32_t *ozaki_amx_plan_nu(const ozaki_amx_plan_t *plan);
int8_t *ozaki_amx_plan_b_pack_mut(ozaki_amx_plan_t *plan);
int32_t *ozaki_amx_plan_nu_mut(ozaki_amx_plan_t *plan);
uint8_t *ozaki_amx_plan_col_fast_mut(ozaki_amx_plan_t *plan);

/* Internal/extension hooks for custom-moduli modular AMX GEMM & worker-pool reuse (used by ZGEMM 2M) */
typedef void (*ozaki_amx_worker_fn_t)(ozaki_amx_plan_t *plan, int tid, void *ctx);
void ozaki_amx_plan_run(ozaki_amx_plan_t *plan, ozaki_amx_worker_fn_t fn, void *ctx);
void ozaki_amx_plan_run_subset(ozaki_amx_plan_t *plan, int start_tid, int active_nt,
                               ozaki_amx_worker_fn_t fn, void *ctx);
void ozaki_amx_plan_set_active_window(ozaki_amx_plan_t *plan, int start_tid, int active_nt);
int ozaki_amx_plan_active_nthreads(const ozaki_amx_plan_t *plan);
int ozaki_amx_plan_active_start_tid(const ozaki_amx_plan_t *plan);
int ozaki_amx_plan_nthreads(const ozaki_amx_plan_t *plan);
int ozaki_amx_plan_max_m(const ozaki_amx_plan_t *plan);
int ozaki_amx_plan_max_n(const ozaki_amx_plan_t *plan);
int ozaki_amx_plan_max_k(const ozaki_amx_plan_t *plan);
int ozaki_amx_plan_max_s(const ozaki_amx_plan_t *plan);
int ozaki_amx_plan_home_node(const ozaki_amx_plan_t *plan);
size_t ozaki_amx_plan_next_item(ozaki_amx_plan_t *plan);
void ozaki_amx_plan_set_err(ozaki_amx_plan_t *plan, int err);
int ozaki_amx_plan_get_err(const ozaki_amx_plan_t *plan);
void *ozaki_amx_alloc_huge_node(size_t bytes, int home_node);
int ozaki_amx_mod_gemm_only(ozaki_amx_plan_t *plan,
                            const ozaki_amx_moduli_t *tbl,
                            int M, int N, int K,
                            const int8_t *a_pack, const int8_t *b_pack,
                            uint8_t *c_rem_tile_out, size_t c_rem_bytes,
                            const ozaki_amx_config_t *cfg,
                            int m_l3_rows, int flags,
                            double *out_amx_ms);

/* Ill-conditioned row/column spread error code (distinct from -1 nonfinite/invalid):
 * triggers atomic fallback to AVX-512 FP64 BEFORE any modification to C. */
#define OZAKI_AMX_ERR_ILLCOND (-2)

typedef struct {
    int max_vec_spread;    /* max intra-vector binary exponent spread (max_e - min_nz_e) */
    int min_vec_scale_e;   /* min log2(rms_vec) exponent floor across non-zero vectors */
    int max_vec_scale_e;   /* max log2(rms_vec) exponent floor across non-zero vectors */
    int min_elem_e;        /* min binary exponent across all non-zero elements */
    int max_elem_e;        /* max binary exponent across all non-zero elements */
    double amax;           /* global max |x| */
    double max_vec_crest;  /* max per-vector (amax_v / rms_v) */
    double global_crest;   /* global amax / global rms */
    size_t nz_count;       /* count of non-zero finite elements */
    int extreme_exp;       /* 1 if any |x| <= 1e-100 or >= 1e100 */
    int nonfinite;         /* 1 if any NaN or Inf */
} ozaki_amx_mat_stats_t;

int ozaki_amx_illcond_spread_threshold(void);
uint64_t ozaki_amx_fallback_count(void);
void ozaki_amx_reset_fallback_count(void);
void ozaki_amx_record_fallback_internal(void);

int ozaki_amx_scan_mat_stats_f64(ozaki_amx_plan_t *plan,
                                 int n_vecs, int vec_len, int ld, int is_col_major,
                                 const double *mat, ozaki_amx_mat_stats_t *out);
int ozaki_amx_scan_ab_pair_stats_f64(ozaki_amx_plan_t *plan,
                                     ozaki_trans_t trans_a, int M, int K, const double *A, int lda,
                                     ozaki_trans_t trans_b, int N_total, int b_start, int b_end, const double *B, int ldb,
                                     ozaki_amx_mat_stats_t *out_sa,
                                     ozaki_amx_mat_stats_t *out_sb,
                                     long double *out_ssq_a,
                                     long double *out_ssq_b,
                                     int save_norm_cache);
void ozaki_amx_merge_mat_stats(const ozaki_amx_mat_stats_t *s0, long double ssq0, int n_vecs0,
                               const ozaki_amx_mat_stats_t *s1, long double ssq1, int n_vecs1,
                               int vec_len, ozaki_amx_mat_stats_t *out);
double *ozaki_amx_plan_scan_amax_b_mut(ozaki_amx_plan_t *plan);
double *ozaki_amx_plan_scan_log2_b_mut(ozaki_amx_plan_t *plan);
void ozaki_amx_plan_mark_scan_b_valid(ozaki_amx_plan_t *plan, ozaki_trans_t trans_b,
                                      int K, int N, int b_start, int b_end, const double *B, int ldb, int valid);
void ozaki_amx_plan_invalidate_scan_cache(ozaki_amx_plan_t *plan);
int ozaki_amx_consume_cached_scale_b(ozaki_amx_plan_t *plan, ozaki_trans_t trans_b,
                                     int K, int N, const double *B, int ldb, int s,
                                     int32_t *nu_out, uint8_t *col_fast_out);
int ozaki_amx_check_finite_and_spread_f64(ozaki_amx_plan_t *plan,
                                          int n_vecs, int vec_len, int ld, int is_col_major,
                                          const double *mat, int max_row_spread,
                                          int *out_max_vec_spread);
int ozaki_amx_select_s_from_stats(int K,
                                  const ozaki_amx_mat_stats_t *sa,
                                  const ozaki_amx_mat_stats_t *sb,
                                  int allow_large_k_s15);

/* Zero-overhead dual-socket post-EncA atomicity sync hook & parallel finite matrix check */
typedef int (*ozaki_amx_post_enca_fn_t)(void *sync_ctx, int local_err);
int ozaki_amx_dgemm_prepacked_b_sync_ex(ozaki_amx_plan_t *plan, ozaki_trans_t trans_a,
                                        int M, int N, int K, double alpha,
                                        const double *A, int lda,
                                        double beta, double *C, int ldc, int s,
                                        const ozaki_amx_config_t *cfg,
                                        int crt_pipe_mode, int m_l3_rows, int use_nt_u8,
                                        ozaki_amx_post_enca_fn_t post_enca_fn, void *post_enca_ctx,
                                        ozaki_amx_profile_t *prof);
int ozaki_amx_check_finite_f64(ozaki_amx_plan_t *plan, int rows, int cols,
                               const double *mat, int ld);

/* Native triangle-skipping RowMajor upper-triangle DSYRK using prepacked B = A_rm (K x N_full):
 * Updates ONLY C_sub[r * ldc + c] where (col_off + c) >= (row_off + r), NEVER reading/writing
 * strict lower triangle of RowMajor C (corresponding to strict upper triangle of ColMajor C). */
int ozaki_amx_dsyrk_upper_rm_ex(ozaki_amx_plan_t *plan,
                                int N_full, int K,
                                int row_off, int M_loc,
                                int col_off, int N_loc,
                                double alpha, double beta,
                                double *C_sub, int ldc, int s,
                                const ozaki_amx_config_t *cfg,
                                int use_nt_u8,
                                ozaki_amx_profile_t *prof);
int ozaki_amx_dsyrk_upper_rm_2band_ex(ozaki_amx_plan_t *plan,
                                      int N_full, int K,
                                      int row_off0, int M_loc0, int col_off0, int N_loc0, double *C_sub0,
                                      int row_off1, int M_loc1, int col_off1, int N_loc1, double *C_sub1,
                                      int ldc, double alpha, double beta, int s,
                                      const ozaki_amx_config_t *cfg,
                                      int use_nt_u8,
                                      ozaki_amx_profile_t *prof);

/* Controlled end-to-end ablation ladder (non-invasive; zero impact on production paths) */
typedef enum {
    OZAKI_ABL_L0_BASELINE_C     = 0, /* Scalar C EncPack + macro-outer C AMX (loadd) + sep reduce + scalar 156b CRT */
    OZAKI_ABL_L1_AVX512_ENCPACK = 1, /* + AVX-512 EncPack A/B + macro-outer C AMX (loadd) + sep reduce + scalar CRT */
    OZAKI_ABL_L2_SLICE_OUTER_T1 = 2, /* + L3 slice-outer + tileloaddt1 C AMX + sep reduce + scalar CRT */
    OZAKI_ABL_L3_ASM_SWPIPE3_MR = 3, /* + .S 3-tile SW-pipelined AMX (+PF/MR) + sep reduce + scalar CRT */
    OZAKI_ABL_L4_SERIAL_C_MOD   = 4, /* + L2-fused serial C Barrett mod (no DRAM int32 round-trip) + scalar CRT */
    OZAKI_ABL_L4_FUSED_AMX_MOD  = 5, /* + .S fused AMX || Barrett co-execution + scalar CRT */
    OZAKI_ABL_L5_IFMA156_CRT    = 6  /* + 156-bit AVX-512 IFMA CRT (exact production single-socket kernel) */
} ozaki_ablation_level_t;

typedef struct {
    double enc_a_ms;
    double scale_b_ms;
    double enc_b_ms;
    double amx_ms;
    double reduce_ms;
    double crt_ms;
    double total_ms;
} ozaki_ablation_profile_t;

/* Historical measurements require profile A. Profiles B and C return -1. */
int ozaki_amx_dgemm_ablation(ozaki_amx_plan_t *plan, ozaki_ablation_level_t level,
                             int M, int N, int K,
                             const double *A, int lda, const double *B, int ldb,
                             double *C, int ldc, int s,
                             const ozaki_amx_config_t *cfg,
                             int m_l3_rows, int use_nt_u8,
                             int32_t *c_i32_scratch, size_t c_i32_scratch_elems,
                             ozaki_ablation_profile_t *prof);

#ifdef HAVE_DNNL
#if HAVE_DNNL
double ozaki_dnnl_bench_s8s8s32(int M, int N, int K, int nthreads, int warmup, int iters, int *out_ok);
#endif
#endif

#ifdef __cplusplus
}
#endif

#endif
