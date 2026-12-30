#ifndef OZAKI_SCALING_H
#define OZAKI_SCALING_H

#include "ozaki_amx.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Accurate-mode row and column shifts from an auxiliary native INT8 GEMM.
   All four output arrays are required and have M or N entries, respectively. */
int ozaki_amx_accu_scales(ozaki_amx_plan_t *plan, ozaki_trans_t trans_a, ozaki_trans_t trans_b,
                          int M, int N, int K, const double *A, int lda, const double *B, int ldb,
                          const ozaki_amx_moduli_t *tbl, const ozaki_amx_config_t *cfg,
                          int32_t *mu, uint8_t *row_fast, int32_t *nu, uint8_t *col_fast);

/* Accurate-mode real DGEMM with an explicit modulus count s.
   scale_a_ms reports the joint auxiliary scaling phase. scale_b_ms is zero. */
int ozaki_amx_dgemm_accu_ex(ozaki_amx_plan_t *plan, ozaki_trans_t trans_a, ozaki_trans_t trans_b,
                            int M, int N, int K, double alpha,
                            const double *A, int lda, const double *B, int ldb,
                            double beta, double *C, int ldc, int s,
                            const ozaki_amx_config_t *cfg,
                            int crt_pipe_mode, int m_l3_rows, int use_nt_u8,
                            ozaki_amx_profile_t *prof);

#ifdef __cplusplus
}
#endif

#endif
