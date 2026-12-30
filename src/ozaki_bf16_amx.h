#ifndef OZAKI_BF16_AMX_H
#define OZAKI_BF16_AMX_H

#include <stdint.h>

/* Internal column-major C -= A * op(B), with BF16 bit patterns (or FP32 fused
 * round-to-nearest-even -> BF16) in A and B.
 * trans_b: 0 = B, 1 = B^T, 2 = B^T lower-triangular only (requires M == N;
 * strictly upper elements of C are never modified).
 * Returns 0 on success or -1 before changing C on error.
 * C must not overlap A or B.
 * Each 1536-wide K block accumulates in FP32 before updating C.
 */
__attribute__((visibility("hidden")))
int ozaki_bf16_update(int trans_b, int M, int N, int K,
                      const uint16_t *A, int lda, const uint16_t *B, int ldb,
                      float *C, int ldc, int nthreads);

__attribute__((visibility("hidden")))
int ozaki_bf16_update_f32(int trans_b, int M, int N, int K,
                          const float *A, int lda, const float *B, int ldb,
                          float *C, int ldc, int nthreads);

/* Same as ozaki_bf16_update_f32, executed on a persistent pinned pthread team
 * bound to cpu_ids[0..nthreads-1] (zero OpenMP nesting). Falls back to
 * ozaki_bf16_update_f32 when cpu_ids == NULL. */
__attribute__((visibility("hidden")))
int ozaki_bf16_update_f32_pinned(int trans_b, int M, int N, int K,
                                 const float *A, int lda, const float *B, int ldb,
                                 float *C, int ldc, int nthreads, const int *cpu_ids);

#endif
