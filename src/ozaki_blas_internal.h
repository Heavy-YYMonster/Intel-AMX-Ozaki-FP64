#ifndef OZAKI_BLAS_INTERNAL_H
#define OZAKI_BLAS_INTERNAL_H

#include "ozaki_blas.h"

#define OZAKI_MAX_CPUS_PER_SOCK 256
#define OZAKI_MAX_TOTAL_CPUS    512

typedef struct {
    int total_cpus;
    int num_sockets;
    int num_numa_nodes;
    int n_sock0;
    int n_sock1;
    int cpus_sock0[OZAKI_MAX_CPUS_PER_SOCK];
    int cpus_sock1[OZAKI_MAX_CPUS_PER_SOCK];
    size_t l2_bytes; /* per-core L2 bytes (startup sysfs read, fallback 2 MiB) */
    size_t l3_bytes; /* per-socket LLC bytes (startup sysfs read, fallback 60 MiB) */
} ozaki_numa_topo_ex_t;

int ozaki_numa_detect_topology_ex_internal(ozaki_numa_topo_ex_t *out_topo);

/* Callers keep their own affinity snapshot and environment precedence.
 * On two sockets AUTO uses both if socket 0 is too small or a balanced
 * split at >=24 threads can use the second socket's cache and power budget. */
static inline ozaki_blas_ctx_t *ozaki_ctx_from_cpu_lists(
        int num_sockets, int total_cpus,
        int cap0, const int *cpus0, int cap1, const int *cpus1,
        int nt, ozaki_numa_mode_t mode,
        int max_m, int max_n, int max_k, int max_s) {
    if (nt <= 0) nt = total_cpus;
    if (nt > total_cpus) nt = total_cpus;
    if (nt > OZAKI_MAX_TOTAL_CPUS) nt = OZAKI_MAX_TOTAL_CPUS;

    const int dual = num_sockets >= 2 && nt > 1 && mode != OZAKI_NUMA_SINGLE &&
        (mode == OZAKI_NUMA_DUAL || nt > cap0 ||
         (nt >= 24 && cap0 >= nt / 2 && cap1 >= nt / 2));
    int nt0 = dual ? (nt + 1) / 2 : nt;
    if (dual && nt - nt0 > cap1) nt0 = nt - cap1;
    if (nt0 > cap0) nt0 = cap0;
    int nt1 = dual ? nt - nt0 : 0;
    return ozaki_blas_ctx_create_explicit(nt0, cpus0, nt1, nt1 ? cpus1 : NULL,
                                          max_m, max_n, max_k, max_s);
}

static inline ozaki_blas_ctx_t *ozaki_ctx_from_topology(
        const ozaki_numa_topo_t *topo, int nt, ozaki_numa_mode_t mode,
        int max_m, int max_n, int max_k, int max_s) {
    return ozaki_ctx_from_cpu_lists(topo->num_sockets, topo->total_cpus,
                                    topo->n_sock0, topo->cpus_sock0,
                                    topo->n_sock1, topo->cpus_sock1,
                                    nt, mode, max_m, max_n, max_k, max_s);
}

static inline ozaki_blas_ctx_t *ozaki_ctx_from_topology_ex(
        const ozaki_numa_topo_ex_t *topo, int nt, ozaki_numa_mode_t mode,
        int max_m, int max_n, int max_k, int max_s) {
    return ozaki_ctx_from_cpu_lists(topo->num_sockets, topo->total_cpus,
                                    topo->n_sock0, topo->cpus_sock0,
                                    topo->n_sock1, topo->cpus_sock1,
                                    nt, mode, max_m, max_n, max_k, max_s);
}

static inline int smaller_tile(int x) {
    if (x <= 64) return 0;
    return (1 + (x - 1) / 128) * 64;
}

/* Batch-one allocation bound for a full socket pool. SIZE_MAX denotes invalid dimensions or overflow. */
size_t ozaki_amx_plan_reservation(int nt, int m, int n, int k, int s);
size_t ozaki_amx_plan_allocated_bytes(const ozaki_amx_plan_t *plan);
__attribute__((visibility("hidden")))
size_t ozaki_amx_plan_scratch_tiles(const ozaki_amx_plan_t *plan);
__attribute__((visibility("hidden")))
void *ozaki_amx_idle_scratch(ozaki_amx_plan_t *plan, size_t bytes);
__attribute__((visibility("hidden")))
size_t ozaki_amx_plan_worker_scratch_bytes(const ozaki_amx_plan_t *plan);
size_t ozaki_amx_plan_view_reservation(int nt, int m, int n, int k, int s);
__attribute__((visibility("hidden")))
size_t ozaki_amx_plan_reservation_ex(int nt, int m, int n, int k, int s, int view, int compact);
ozaki_amx_plan_t *ozaki_amx_plan_create_shared(int nt, const int *cpus, int m,
                                               int n, int k, int s, int socket);
__attribute__((visibility("hidden")))
ozaki_amx_plan_t *ozaki_amx_plan_create_ex(int nt, const int *cpus, int m,
                                           int n, int k, int s, int socket, int compact);
int ozaki_amx_plan_borrow_b(ozaki_amx_plan_t *view, ozaki_amx_plan_t *owner);

/* Shared global scratch trim & accounting helpers (internal / exported for MXP & Python). */
void ozaki_avx512_trim_workspace(void);
size_t ozaki_avx512_workspace_bytes(void);
void ozaki_blas_set_extra_trim_hook(void (*trim)(void), size_t (*bytes)(void));
/* A solver holds borrowed worker plans across many nested BLAS calls. */
int ozaki_solver_enter_internal(ozaki_blas_ctx_t *ctx);
int ozaki_solver_leave_internal(ozaki_blas_ctx_t *ctx, int rc);
ozaki_blas_ctx_t *ozaki_solver_current_internal(void);
void ozaki_solver_bind_internal(ozaki_blas_ctx_t *ctx);
int ozaki_solver_bounded_internal(void);
int ozaki_solver_denied_internal(void);
int ozaki_solver_charge_internal(size_t bytes);
int ozaki_solver_try_charge_internal(size_t bytes);
void ozaki_solver_uncharge_internal(size_t bytes);
void ozaki_workspace_note_required_internal(size_t bytes);
int ozaki_blas_ctx_controls_match_internal(const ozaki_blas_ctx_t *ctx);
unsigned long ozaki_online_numa_mask(void);

/* NUMA worker and workspace hooks shared with the complex GEMM driver. */
int ozaki_blas_ctx_lock_internal(ozaki_blas_ctx_t *ctx);
void ozaki_blas_ctx_unlock_internal(ozaki_blas_ctx_t *ctx);
int ozaki_blas_ctx_ensure_workers_internal(ozaki_blas_ctx_t *ctx, int want_dual,
                                           ozaki_amx_plan_t **out_plan0,
                                           ozaki_amx_plan_t **out_plan1);
void ozaki_blas_ctx_s1_launch_internal(ozaki_blas_ctx_t *ctx, void (*fn)(void *), void *arg);
void ozaki_blas_ctx_s1_wait_internal(ozaki_blas_ctx_t *ctx);
void **ozaki_blas_ctx_z2m_slot_internal(ozaki_blas_ctx_t *ctx,
                                        void (***out_destroy_slot)(void *));
void ozaki_blas_ctx_dual_b_cfg_internal(const ozaki_blas_ctx_t *ctx,
                                        ozaki_dual_b_mode_t *out_mode,
                                        int *out_split_variant,
                                        int *out_extra_flags);
void ozaki_blas_ctx_tile_caps_internal(const ozaki_blas_ctx_t *ctx,
                                       int *out_max_m_tile,
                                       int *out_max_n_tile);
void ozaki_blas_ctx_z2m_set_bytes_fn_internal(ozaki_blas_ctx_t *ctx,
                                              size_t (*fn)(const void *));
__attribute__((visibility("hidden")))
void ozaki_blas_ctx_z2m_set_alloc_bytes_fn_internal(ozaki_blas_ctx_t *ctx,
                                                    size_t (*fn)(const void *));
__attribute__((visibility("hidden")))
size_t ozaki_blas_ctx_effective_limit_locked_internal(const ozaki_blas_ctx_t *ctx,
                                                      const ozaki_workspace_t *ws);
__attribute__((visibility("hidden")))
void ozaki_blas_ctx_release_workspace_locked_internal(ozaki_blas_ctx_t *ctx);
__attribute__((visibility("hidden")))
int ozaki_blas_ctx_ensure_zgemm_workers_locked_internal(ozaki_blas_ctx_t *ctx,
                                                        int want_dual,
                                                        size_t limit,
                                                        int want_compact,
                                                        ozaki_amx_plan_t **out_plan0,
                                                        ozaki_amx_plan_t **out_plan1);
__attribute__((visibility("hidden")))
size_t ozaki_blas_ctx_total_retained_locked_internal(const ozaki_blas_ctx_t *ctx);
__attribute__((visibility("hidden")))
size_t ozaki_blas_aux_retained_bytes_internal(void);
__attribute__((visibility("hidden")))
int ozaki_blas_select_byte_grid_internal(int nt, int m_sock, int n, int k,
                                         int extra_flags,
                                         ozaki_amx_config_t *out_cfg,
                                         int *out_ml3, int *out_flags);
__attribute__((visibility("hidden")))
int ozaki_amx_mod_gemm_dual_internal(ozaki_amx_plan_t *plan,
                                     const ozaki_amx_moduli_t *tbl,
                                     int M, int N, int K,
                                     const int8_t *a0, const int8_t *b0, uint8_t *rem0,
                                     const int8_t *a1, const int8_t *b1, uint8_t *rem1,
                                     size_t c_rem_bytes,
                                     const ozaki_amx_config_t *cfg,
                                     int m_l3_rows, int flags, int accum_rem,
                                     ozaki_amx_worker_fn_t post_fn, void *post_ctx,
                                     double *out_amx_ms, double *out_crt_ms);

enum {
    OZAKI_SLAB_MOD_ONLY = 1,
    OZAKI_SLAB_ACCUM    = 2,
    OZAKI_SLAB_GIVEN_A  = 4
};

/* Partition K into nk balanced 64-aligned K-slabs (front-loaded remainder:
 * slab 0 is the longest and slab nk-1 is the shortest, carrying any K%64 tail). */
static inline void ozaki_k_slab_span(int K, int nk, int idx, int *out_off, int *out_len) {
    if (K <= 0) {
        *out_off = 0;
        *out_len = 0;
        return;
    }
    if (nk <= 1) {
        *out_off = (idx <= 0) ? 0 : K;
        *out_len = (idx == 0) ? K : 0;
        return;
    }
    int64_t kt = ((int64_t)K + 63) / 64;
    if (nk > (int)kt) nk = (int)kt;
    if (idx < 0) idx = 0;
    if (idx >= nk) {
        *out_off = K;
        *out_len = 0;
        return;
    }
    int64_t q = kt / nk, r = kt % nk;
    int64_t b0 = (int64_t)idx * q + (idx < r ? idx : r);
    int64_t b1 = (int64_t)(idx + 1) * q + (idx + 1 < r ? idx + 1 : r);
    int64_t off = b0 * 64;
    int64_t end = b1 * 64;
    if (end > K) end = K;
    *out_off = (int)off;
    *out_len = (int)(end - off);
}

__attribute__((visibility("hidden")))
int ozaki_amx_scale_range_internal(ozaki_amx_plan_t *plan, int is_a, ozaki_trans_t trans,
                                   int K, int N, int j_start, int j_end,
                                   const double *mat, int ld, int s,
                                   int32_t *shift_out, uint8_t *fast_out);
__attribute__((visibility("hidden")))
int ozaki_amx_dgemm_slab_internal(ozaki_amx_plan_t *plan, ozaki_trans_t trans_a,
                                  int M, int N, int K, double alpha,
                                  const double *A, int lda,
                                  double beta, double *C, int ldc, int s,
                                  const ozaki_amx_config_t *cfg,
                                  int m_l3_rows, int use_nt_u8, int slab_flags,
                                  ozaki_amx_profile_t *prof);
__attribute__((visibility("hidden")))
int ozaki_amx_dsyrk_upper_rm_slab_internal(ozaki_amx_plan_t *plan,
                                           int N_full, int K,
                                           int row_off, int M_loc,
                                           int col_off, int N_loc,
                                           double alpha, double beta,
                                           double *C_sub, int ldc, int s,
                                           const ozaki_amx_config_t *cfg_in,
                                           int use_nt_u8, int slab_flags,
                                           ozaki_amx_profile_t *prof);

#endif
