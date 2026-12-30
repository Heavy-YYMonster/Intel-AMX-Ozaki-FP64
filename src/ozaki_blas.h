#ifndef OZAKI_BLAS_H
#define OZAKI_BLAS_H

#include "ozaki_amx.h"

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* NUMA execution policy for ozaki_blas_ctx_t */
typedef enum {
    OZAKI_NUMA_AUTO   = 0, /* Auto-enable dual-socket when 2 sockets & >= 24 threads (or nthreads > sock0) */
    OZAKI_NUMA_SINGLE = 1, /* Force single-socket execution (Socket 0 / first active NUMA node) */
    OZAKI_NUMA_DUAL   = 2  /* Force dual-socket execution whenever 2 sockets have CPUs */
} ozaki_numa_mode_t;

/* Dual-socket B collaboration strategy */
typedef enum {
    OZAKI_DUAL_B_SPLIT = 0, /* ScaleB once on S0 + split-N EncB + parallel bidirectional NT exchange */
    OZAKI_DUAL_B_DUP   = 1  /* Default: ScaleB once on S0 + both sockets encode full B locally in parallel */
} ozaki_dual_b_mode_t;

/* Discovered CPU/NUMA topology filtered by process sched_getaffinity mask */
typedef struct {
    int total_cpus;        /* Total usable CPUs in affinity mask (clamped to <= 64) */
    int num_sockets;       /* 1 or 2 active sockets */
    int n_sock0;           /* Usable CPUs on Socket 0 (up to 32) */
    int n_sock1;           /* Usable CPUs on Socket 1 (up to 32) */
    int cpus_sock0[32];    /* CPU IDs on Socket 0 */
    int cpus_sock1[32];    /* CPU IDs on Socket 1 */
} ozaki_numa_topo_t;

/* Opaque reusable single- or dual-socket BLAS execution context */
typedef struct ozaki_blas_ctx ozaki_blas_ctx_t;

/*
 * Detect usable CPUs and Socket 0 / Socket 1 lists via sched_getaffinity +
 * /sys/devices/system/node/node0/cpulist & node1/cpulist (fallback: 0..31 / 32..63).
 * Returns 0 on success, -1 on error.
 */
int ozaki_numa_detect_topology(ozaki_numa_topo_t *out_topo);

/*
 * Create a reusable NUMA-aware BLAS context holding pinned Socket 0 (+ optional Socket 1) plans.
 *   nthreads <= 0 : auto from OZAKI_THREADS / MKL_NUM_THREADS / OMP_NUM_THREADS / affinity count
 *   numa_mode     : OZAKI_NUMA_AUTO / OZAKI_NUMA_SINGLE / OZAKI_NUMA_DUAL
 *   max_m/n/k     : initial workspace hint (0 = lazy allocate on first GEMM / prepack call)
 *   max_s         : initial modulus reservation (<= 0 defaults to 16), grows on demand
 */
ozaki_blas_ctx_t *ozaki_blas_ctx_create(int nthreads, ozaki_numa_mode_t numa_mode,
                                        int max_m, int max_n, int max_k, int max_s);

/* Create a context with explicit Socket 0 and optional Socket 1 (nt1 == 0 for single-socket) CPU lists */
ozaki_blas_ctx_t *ozaki_blas_ctx_create_explicit(int nt0, const int *cpus0,
                                                 int nt1, const int *cpus1,
                                                 int max_m, int max_n, int max_k, int max_s);

void ozaki_blas_ctx_destroy(ozaki_blas_ctx_t *ctx);

/*
 * Release all cached per-socket AMX plans, prepacked-B state, and ZGEMM workspaces
 * inside ctx to free memory immediately while keeping the context reusable (lazy re-alloc).
 */
void ozaki_blas_ctx_trim(ozaki_blas_ctx_t *ctx);

/*
 * Configure outer M_tile x N_tile workspace capping (0 = automatic cap so N=32768+ stays bounded).
 * Values > 0 are rounded up to a multiple of 32 (minimum 64).
 * Calling this invalidates prepacked B. A new or tighter positive cap releases
 * oversized real plans. As with trim, finish using borrowed plans first.
 * Tile dimensions govern scheduling and do not bound all allocated bytes.
 */
void ozaki_blas_ctx_set_tile_cap(ozaki_blas_ctx_t *ctx, int max_m_tile, int max_n_tile);

/* Select dual-socket B collaboration strategy (OZAKI_DUAL_B_SPLIT or OZAKI_DUAL_B_DUP) */
void ozaki_blas_ctx_set_dual_b_mode(ozaki_blas_ctx_t *ctx, ozaki_dual_b_mode_t mode);

/*
 * Set extra bit-flags OR'd into use_nt_u8 kernel flags (e.g. 512 for macro-row ASM).
 * Pass -1 to restore automatic env-controlled behavior (OZAKI_EXTRA_FLAGS / OZAKI_MACRO_ROW).
 */
void ozaki_blas_ctx_set_extra_flags(ozaki_blas_ctx_t *ctx, int extra_flags);

/* Context introspection */
int ozaki_blas_ctx_num_threads(const ozaki_blas_ctx_t *ctx);
int ozaki_blas_ctx_num_sockets(const ozaki_blas_ctx_t *ctx);
int ozaki_blas_ctx_threads_sock0(const ozaki_blas_ctx_t *ctx);
int ozaki_blas_ctx_threads_sock1(const ozaki_blas_ctx_t *ctx);
size_t ozaki_blas_ctx_workspace_bytes(const ozaki_blas_ctx_t *ctx);

/* Adaptive concurrency & socket selector (respects OZAKI_ADAPTIVE_CONCURRENCY=0) */
typedef enum {
    OZAKI_OP_DGEMM    = 0,
    OZAKI_OP_DSYRK    = 1,
    OZAKI_OP_ZGEMM_2M = 2,
    OZAKI_OP_ZGEMM_4M = 3
} ozaki_op_kind_t;

void ozaki_select_concurrency(ozaki_op_kind_t op,
                              int M, int N, int K, int s,
                              int max_nt0, int max_nt1,
                              int *out_nt0, int *out_nt1);

/*
 * Shape-based routing heuristic: returns 1 if Ozaki-AMX should execute this GEMM,
 * or 0 if Intel MKL / fallback BLAS should be used (small/skinny shapes).
 * Respects env OZAKI_MIN_DIM (default 1536; default volume threshold 2048^3).
 */
int ozaki_blas_should_use_amx(int M, int N, int K, int nthreads);

/*
 * Select optimal single-plan (cfg, m_l3_rows, flags) for a plan with `plan_threads` threads
 * running a tile of shape (M_plan, N_plan, K) inside a `num_sockets`-socket context.
 */
void ozaki_blas_select_tuning(int plan_threads, int num_sockets, int M_plan, int N_plan, int K,
                              ozaki_amx_config_t *out_cfg,
                              int *out_ml3, int *out_flags);

/*
 * Full NUMA-aware Row-Major FP64 DGEMM:
 *   C := alpha * op(A) * op(B) + beta * C
 *
 * - Supports all 4 transpose combinations (NN, NT, TN, TT) and arbitrary alpha / beta
 * - Dual-socket Zero-Duplicate B collaboration (ScaleB once on S0 + split-N EncB + parallel NT exchange)
 * - Outer M_tile x N_tile workspace capping with prepacked-B reuse across M-tiles (0 bit diffs vs untiled)
 * - Adaptive s == 0 (or explicit s in 2..16)
 * - Optional cfg_override (NULL = automatic per-(nthreads, N) tuning)
 */
int ozaki_numa_dgemm_ex(ozaki_blas_ctx_t *ctx,
                        ozaki_trans_t trans_a, ozaki_trans_t trans_b,
                        int M, int N, int K,
                        double alpha, const double *A, int lda,
                        const double *B, int ldb,
                        double beta, double *C, int ldc,
                        int s, const ozaki_amx_config_t *cfg_override,
                        ozaki_amx_profile_t *prof);

/* Per-call and context-level workspace policy for DGEMM, DSYRK, and ZGEMM
 * (solvers inherit context budgets for their internal AMX/GEMM/TRSM plans;
 * solver-owned matrix/vector buffers remain outside max_bytes).
 * Priority: max_bytes > 0 always overrides the tier default (up or down).
 * max_bytes == 0 selects the mode default (2S / 1S):
 *   OZAKI_WS_PERFORMANCE (0): uncapped
 *   OZAKI_WS_BALANCED    (1): real 8/4 GiB, complex 18/9 GiB
 *   OZAKI_WS_COMPACT     (2): real 5/2.5 GiB, complex 10/5 GiB
 *   OZAKI_WS_MINIMUM     (3): real 3/1.5 GiB, complex 6/3 GiB
 * A positive bound covers actual plan allocation requests (including alignment),
 * excluding ABC, context metadata, stacks and allocator bookkeeping.
 * An impossible budget or a required external fallback returns
 * OZAKI_ERR_WORKSPACE before any write to C, populating required_bytes with
 * the minimum required plan bytes whenever calculable. Keep rounding and
 * denormal controls fixed across a worker pool's lifetime; AMX calls
 * reject mismatched controls before executing.
 * required_bytes is the selected fresh plan bound (or minimum on -3 failure).
 * retained_bytes includes local plans, complex state and process-wide
 * AVX-512 / BF16 caches. Do not sum shared caches across contexts.
 * Solver matrix copies, right-hand sides, pivots, residual/Krylov vectors
 * and the independent MXP factor cache are outside this workspace cap. */
enum {
    OZAKI_WS_PERFORMANCE,
    OZAKI_WS_BALANCED,
    OZAKI_WS_COMPACT,
    OZAKI_WS_MINIMUM
};
#define OZAKI_ERR_WORKSPACE (-3)
typedef struct {
    int mode;
    size_t max_bytes;
    int m_tile, n_tile;
    size_t required_bytes, retained_bytes;
} ozaki_workspace_t;

typedef struct {
    size_t plan_bytes;
    size_t worker_scratch_bytes;
    size_t zgemm_bytes;
    size_t total_retained_bytes;
} ozaki_blas_memory_stats_t;

size_t ozaki_blas_ctx_plan_bytes(ozaki_blas_ctx_t *ctx);
int ozaki_blas_ctx_memory_stats(ozaki_blas_ctx_t *ctx, ozaki_blas_memory_stats_t *out_stats);
/* The original four-field struct is unchanged. The optional outputs give
 * the shared portion already included in total_retained_bytes. */
int ozaki_blas_ctx_memory_stats_ex(ozaki_blas_ctx_t *ctx, ozaki_blas_memory_stats_t *out_stats,
                                   size_t *avx512, size_t *bf16);
/* Calling thread's most recent failed operation or solver stage, 0 if unknown. */
size_t ozaki_workspace_last_required_bytes(void);
int ozaki_blas_ctx_set_workspace_budget(ozaki_blas_ctx_t *ctx, int mode, size_t max_bytes);
int ozaki_blas_ctx_get_workspace_budget(ozaki_blas_ctx_t *ctx, int *out_mode, size_t *out_max_bytes);
int ozaki_numa_dgemm_workspace(ozaki_blas_ctx_t *ctx,
                        ozaki_trans_t trans_a, ozaki_trans_t trans_b,
                        int M, int N, int K,
                        double alpha, const double *A, int lda,
                        const double *B, int ldb,
                        double beta, double *C, int ldc,
                        int s, ozaki_workspace_t *ws,
                        ozaki_amx_profile_t *prof);

/*
 * Disjoint Active-Worker Subset NUMA DGEMM (for zero-oversubscription lookahead pipelines):
 *   Executes C := alpha * op(A) * op(B) + beta * C using ONLY worker windows
 *     Socket 0: [s0_start_tid, s0_start_tid + s0_active_nt)  (skipped if s0_active_nt <= 0)
 *     Socket 1: [s1_start_tid, s1_start_tid + s1_active_nt)  (skipped if s1_active_nt <= 0)
 *   - Uses (s0_active_nt, s1_active_nt) for proportional M-split, ScaleB, EncB, and tuning.
 *   - Sleeping workers outside the active windows are never woken (zero overlap with caller cores).
 *   - Always resets plan active windows back to full pool before returning.
 */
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
                               ozaki_amx_profile_t *prof);

/*
 * Prepack stationary matrix B across Socket 0 (+ Socket 1 when dual-socket) using
 * Zero-Duplicate Dual-Socket B collaboration (ScaleB once on S0 + split-N EncB + parallel NT exchange).
 * If s == 0, defaults conservatively to 16.
 * Returns 0 on success, -1 on invalid args / non-finite B / OOM.
 */
int ozaki_numa_prepack_b(ozaki_blas_ctx_t *ctx,
                         ozaki_trans_t trans_b,
                         int K, int N,
                         const double *B, int ldb,
                         int s, const ozaki_amx_config_t *cfg_override);

/*
 * Execute Row-Major C := alpha * op(A) * op(B_prepacked) + beta * C reusing B prepacked in ctx.
 * Supports arbitrary M (automatically streams M_tile slabs reusing prepacked B without reallocation).
 * K, N, and effective s must match the preceding ozaki_numa_prepack_b() call.
 */
int ozaki_numa_dgemm_prepacked_b(ozaki_blas_ctx_t *ctx,
                                 ozaki_trans_t trans_a,
                                 int M, int N, int K,
                                 double alpha, const double *A, int lda,
                                 double beta, double *C, int ldc,
                                 int s, const ozaki_amx_config_t *cfg_override,
                                 ozaki_amx_profile_t *prof);

/*
 * Native Ozaki-II Lower-Triangle Symmetric Rank-K Update (ColMajor semantics):
 *   C_lower (N x N, ld=ldc) := alpha * A * A^T + beta * C_lower
 * where A is N x K ColMajor (ld=lda >= N; equivalently K x N RowMajor).
 *
 * - Encodes A ONCE (64c split-N ScaleA + split_fused EncB + fast in-register VNNI4->A transpose).
 * - Exact 50/50 dual-socket FLOP split at j_split ~= 0.2929*N with triangle-skipping AMX+Mod & CRT.
 * - NEVER reads or writes the strict upper triangle of ColMajor C (i < j, NaN-sentinel safe).
 * - Atomic C preservation on non-finite A / alpha / beta (returns -1 with 0 bits changed in C).
 */
int ozaki_numa_dsyrk_lower(ozaki_blas_ctx_t *ctx,
                           int N, int K,
                           double alpha, const double *A, int lda,
                           double beta, double *C, int ldc,
                           int s, ozaki_amx_profile_t *prof);

int ozaki_numa_dsyrk_lower_workspace(ozaki_blas_ctx_t *ctx,
                                     int N, int K,
                                     double alpha, const double *A, int lda,
                                     double beta, double *C, int ldc,
                                     int s, ozaki_workspace_t *ws,
                                     ozaki_amx_profile_t *prof);

/*
 * Extended prepacked-B helpers (LU Lookahead & stationary reuse across arbitrary thread subsets):
 *   - ozaki_numa_prepack_b_ex: prepacks B with optional max_m_hint capacity bound (<= 0 = default).
 *   - ozaki_numa_dgemm_prepacked_b_subset_ex: consumes prepacked B using arbitrary per-socket thread subsets.
 */
int ozaki_numa_prepack_b_ex(ozaki_blas_ctx_t *ctx,
                            ozaki_trans_t trans_b,
                            int K, int N,
                            const double *B, int ldb,
                            int s, int max_m_hint,
                            const ozaki_amx_config_t *cfg_override);

int ozaki_numa_dgemm_prepacked_b_subset_ex(ozaki_blas_ctx_t *ctx,
                                         ozaki_trans_t trans_a,
                                         int M, int N, int K,
                                         double alpha, const double *A, int lda,
                                         double beta, double *C, int ldc,
                                         int s,
                                         int s0_start_tid, int s0_active_nt,
                                         int s1_start_tid, int s1_active_nt,
                                         const ozaki_amx_config_t *cfg_override,
                                         ozaki_amx_profile_t *prof);

/*
 * Single-socket and dual-plan helpers (for parallel recursive DTRSM / zero-UPI Cholesky):
 *   - ozaki_numa_get_plans_internal: ensures workers exist and returns persistent plan0 / plan1.
 *   - ozaki_numa_prepare_plan_for_gemm: pre-grows plan(s) capacity (sock_idx < 0 prepares both sockets).
 *   - ozaki_numa_dgemm_single_plan_ex: pins one socket's plan. Uncapped calls on
 *     distinct sockets may compute concurrently. Finish using raw borrowed
 *     plans before resizing or trimming the context.
 */
int ozaki_numa_get_plans_internal(ozaki_blas_ctx_t *ctx, int want_dual,
                                  ozaki_amx_plan_t **out_plan0,
                                  ozaki_amx_plan_t **out_plan1);

int ozaki_numa_prepare_plan_for_gemm(ozaki_blas_ctx_t *ctx,
                                     int sock_idx,
                                     int req_m, int req_n, int req_k, int s);

int ozaki_numa_dgemm_single_plan_ex(ozaki_blas_ctx_t *ctx,
                                    int sock_idx,
                                    ozaki_trans_t trans_a, ozaki_trans_t trans_b,
                                    int M, int N, int K,
                                    double alpha, const double *A, int lda,
                                    const double *B, int ldb,
                                    double beta, double *C, int ldc,
                                    int s, const ozaki_amx_config_t *cfg_override,
                                    ozaki_amx_profile_t *prof);

#ifdef __cplusplus
}
#endif

#endif /* OZAKI_BLAS_H */
