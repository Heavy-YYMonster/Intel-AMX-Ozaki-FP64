#define _POSIX_C_SOURCE 200809L

#include "ozaki_scaling.h"

#include <limits.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include "ozaki_util.h"

enum { ACCU_K_CHUNK = 65536, ACCU_OUTPUT_BLOCK = 2048 };

typedef struct {
    const double *input;
    size_t outer_stride;
    size_t depth_stride;
    int outer;
    int padded_outer;
    int32_t *shift;
    uint8_t *fast;
    int8_t *packed;
} accu_operand_t;

typedef struct {
    accu_operand_t a, b;
    int K;
} accu_prepare_t;

static int round_up(int x, int alignment) {
    return (x + alignment - 1) & -alignment;
}

static uint64_t abs_bits(double x) {
    uint64_t bits;
    memcpy(&bits, &x, sizeof(bits));
    return bits & UINT64_C(0x7fffffffffffffff);
}

static inline uint64_t operand_bits(const accu_operand_t *op, int i, int k) {
    return abs_bits(op->input[(size_t)i * op->outer_stride + (size_t)k * op->depth_stride]);
}

static int binary_exponent(uint64_t bits) {
    const int exponent = (int)(bits >> 52);
    return exponent ? exponent - 1023 : -1074 + 63 - __builtin_clzll(bits);
}

/* Exact ceil(2^shift * abs(x)). A nonzero entry always contributes at least 1,
   including when floating-point scaling would underflow. The maximum is 64. */
static inline int8_t quantize_ceil(uint64_t bits, int scale) {
    if (bits == 0) return 0;
    const int exponent = (int)(bits >> 52);
    const uint64_t mantissa = bits & UINT64_C(0x000fffffffffffff);
    const uint64_t significand = mantissa | (exponent ? UINT64_C(1) << 52 : 0);
    const int right = 52 - (exponent ? exponent - 1023 : -1022) - scale;
    if (right <= 0) return (int8_t)(significand << -right);
    if (right >= 53) return 1;
    const uint64_t low_mask = (UINT64_C(1) << right) - 1;
    return (int8_t)((significand >> right) + ((significand & low_mask) != 0));
}

static void task_scan_aux(ozaki_amx_plan_t *plan, int tid, void *opaque) {
    (void)tid;
    accu_prepare_t *ctx = opaque;
    const size_t a_panels = (size_t)ctx->a.padded_outer / 32;
    const size_t panels = a_panels + (size_t)ctx->b.padded_outer / 32;
    for (size_t p; (p = ozaki_amx_plan_next_item(plan)) < panels;) {
        const accu_operand_t *op = p < a_panels ? &ctx->a : &ctx->b;
        const int first = (int)(p < a_panels ? p : p - a_panels) * 32;
        const int count = min_int(op->outer - first, 32);
        uint64_t maxima[32] = {0};
        unsigned subnormal[32] = {0};
        if (op->depth_stride == 1) {
            for (int i = 0; i < count; ++i) {
                uint64_t max_bits = 0;
                for (int k = 0; k < ctx->K; ++k) {
                    uint64_t bits = operand_bits(op, first + i, k);
                    if (bits > max_bits) max_bits = bits;
                    subnormal[i] |= (bits != 0 && (bits >> 52) == 0);
                }
                maxima[i] = max_bits;
            }
        } else {
            for (int k = 0; k < ctx->K; ++k) {
                for (int i = 0; i < count; ++i) {
                    uint64_t bits = operand_bits(op, first + i, k);
                    if (bits > maxima[i]) maxima[i] = bits;
                    subnormal[i] |= (bits != 0 && (bits >> 52) == 0);
                }
            }
        }
        for (int i = 0; i < count; ++i) {
            if ((maxima[i] >> 52) == 0x7ffU) {
                ozaki_amx_plan_set_err(plan, -1);
                return;
            }
            op->shift[first + i] = maxima[i] ? 5 - binary_exponent(maxima[i]) : 0;
            op->fast[first + i] = !subnormal[i];
        }
    }
}

/* Same 32x64 A and VNNI4 B panels as the core raw INT8 AMX entry point.
   Pack all depth chunks once. An output block can then reuse panels in place. */
static void task_pack_aux(ozaki_amx_plan_t *plan, int tid, void *opaque) {
    (void)tid;
    const accu_prepare_t *ctx = opaque;
    const size_t a_panels = (size_t)ctx->a.padded_outer / 32;
    const size_t panels = a_panels + (size_t)ctx->b.padded_outer / 32;
    const size_t chunks = ((size_t)ctx->K + ACCU_K_CHUNK - 1) / ACCU_K_CHUNK;
    for (size_t job; (job = ozaki_amx_plan_next_item(plan)) < chunks * panels;) {
        const int chunk = (int)(job / panels);
        const size_t p = job % panels;
        const int for_a = p < a_panels;
        const accu_operand_t *op = for_a ? &ctx->a : &ctx->b;
        const int first = (int)(for_a ? p : p - a_panels) * 32;
        const int count = min_int(op->outer - first, 32);
        const int k0 = chunk * ACCU_K_CHUNK;
        const int depth = min_int(ctx->K - k0, ACCU_K_CHUNK);
        const int padded_depth = round_up(depth, 64);
        int8_t *panel = op->packed + (size_t)op->padded_outer * (size_t)k0 +
                        (size_t)first * (size_t)padded_depth;
        for (int kb = 0; kb < padded_depth; kb += 64) {
            int8_t *tile = panel + (size_t)kb * 32;
            const int k_valid = min_int(depth - kb, 64);
            memset(tile, 0, 2048);
            if (for_a) {
                for (int i = 0; i < count; ++i) {
                    const int shift = op->shift[first + i];
                    for (int k = 0; k < k_valid; ++k) {
                        tile[i * 64 + k] = quantize_ceil(operand_bits(op, first + i, k0 + kb + k), shift);
                    }
                }
            } else {
                for (int k = 0; k < k_valid; ++k) {
                    for (int i = 0; i < count; ++i) {
                        const int offset = (i / 16) * 1024 + (k / 4) * 64 + (i % 16) * 4 + k % 4;
                        tile[offset] = quantize_ceil(operand_bits(op, first + i, k0 + kb + k),
                                                     op->shift[first + i]);
                    }
                }
            }
        }
    }
}

typedef struct {
    int rows, cols;
    int first_chunk;
    int32_t *partial;
    uint64_t *sum;
    uint64_t *row_max;
    uint64_t *col_max;
} accu_product_t;

static void task_add_aux(ozaki_amx_plan_t *plan, int tid, void *opaque) {
    (void)tid;
    accu_product_t *ctx = opaque;
    const size_t cols = (size_t)ctx->cols;
    for (size_t i; (i = ozaki_amx_plan_next_item(plan)) < (size_t)ctx->rows;) {
        const int32_t *in = ctx->partial + i * cols;
        uint64_t *out = ctx->sum + i * cols;
        if (ctx->first_chunk) {
            for (size_t j = 0; j < cols; ++j) out[j] = (uint32_t)in[j];
        } else {
            for (size_t j = 0; j < cols; ++j) out[j] += (uint32_t)in[j];
        }
    }
}

static inline uint64_t aux_dot(const accu_product_t *ctx, size_t offset) {
    return ctx->sum ? ctx->sum[offset] : (uint32_t)ctx->partial[offset];
}

static void task_reduce_aux(ozaki_amx_plan_t *plan, int tid, void *opaque) {
    (void)tid;
    accu_product_t *ctx = opaque;
    const size_t row_jobs = ((size_t)ctx->rows + 15) / 16;
    const size_t col_jobs = ((size_t)ctx->cols + 15) / 16;
    for (size_t job; (job = ozaki_amx_plan_next_item(plan)) < row_jobs + col_jobs;) {
        if (job < row_jobs) {
            const int first = (int)job * 16;
            const int end = min_int(first + 16, ctx->rows);
            for (int i = first; i < end; ++i) {
                uint64_t best = ctx->row_max[i];
                const size_t row = (size_t)i * (size_t)ctx->cols;
                for (int j = 0; j < ctx->cols; ++j) {
                    const uint64_t value = aux_dot(ctx, row + (size_t)j);
                    if (value > best) best = value;
                }
                ctx->row_max[i] = best;
            }
        } else {
            const int first = (int)(job - row_jobs) * 16;
            const int count = min_int(16, ctx->cols - first);
            uint64_t best[16];
            for (int j = 0; j < count; ++j) best[j] = ctx->col_max[first + j];
            for (int i = 0; i < ctx->rows; ++i) {
                const size_t row = (size_t)i * (size_t)ctx->cols + (size_t)first;
                for (int j = 0; j < count; ++j) {
                    const uint64_t value = aux_dot(ctx, row + (size_t)j);
                    if (value > best[j]) best[j] = value;
                }
            }
            for (int j = 0; j < count; ++j) ctx->col_max[first + j] = best[j];
        }
    }
}

typedef struct {
    int bits;
    uint64_t top;
} accu_limit_t;

static accu_limit_t exact_limit(const ozaki_amx_moduli_t *tbl) {
    /* The integer product bound is floor((M-1)/2). */
    uint16_t limbs[OZAKI_MAX_LIMBS];
    int n = tbl->M_half_nlimbs;
    memcpy(limbs, tbl->M_half_limbs, (size_t)n * sizeof(uint16_t));
    if ((tbl->M_limbs[0] & 1U) == 0) {
        int i = 0;
        while (i < n && limbs[i] == 0) limbs[i++] = UINT16_MAX;
        if (i < n) --limbs[i];
    }
    while (n > 0 && limbs[n - 1] == 0) --n;
    if (n == 0) return (accu_limit_t){0, 0};
    const int bits = (n - 1) * 16 + 32 - __builtin_clz((uint32_t)limbs[n - 1]);
    const int count = min_int(bits, 64);
    uint64_t top = 0;
    for (int b = bits - 1; b >= bits - count; --b) {
        top = (top << 1) | ((limbs[b / 16] >> (b % 16)) & 1U);
    }
    return (accu_limit_t){bits, top << (64 - count)};
}

/* Largest d such that dot * 2^(2d) <= limit. Aligned top words suffice:
   dot has at most 64 bits, so it has zero trailing bits in an equal comparison. */
static int scale_adjustment(accu_limit_t limit, uint64_t dot) {
    if (dot == 0) return 0;
    const int dot_bits = 64 - __builtin_clzll(dot);
    const int diff = limit.bits - dot_bits;
    int d = diff >= 0 ? diff / 2 : -((1 - diff) / 2);
    if (dot_bits + 2 * d == limit.bits &&
        (dot << (64 - dot_bits)) > limit.top) {
        --d;
    }
    return d;
}

static int aux_product_maxima(ozaki_amx_plan_t *plan, const accu_prepare_t *ctx,
                              const ozaki_amx_config_t *cfg,
                              uint64_t *row_max, uint64_t *col_max) {
    ozaki_amx_config_t aux_cfg = cfg ? *cfg : ozaki_amx_default_config();
    /* Keep raw GEMM's packed-panel origins aligned after shape adaptation. */
    aux_cfg.mc = 128;
    aux_cfg.nc = 128;
    const size_t output_size = (size_t)min_int(ctx->a.outer, ACCU_OUTPUT_BLOCK) *
                              (size_t)min_int(ctx->b.outer, ACCU_OUTPUT_BLOCK);
    int32_t *partial = malloc(output_size * sizeof(*partial));
    uint64_t *sum = ctx->K > ACCU_K_CHUNK ? malloc(output_size * sizeof(*sum)) : NULL;
    int rc = -1;
    if (!partial || (ctx->K > ACCU_K_CHUNK && !sum)) goto cleanup;

    for (int i = 0; i < ctx->a.outer;) {
        const int rows = min_int(ctx->a.outer - i, ACCU_OUTPUT_BLOCK);
        for (int j = 0; j < ctx->b.outer;) {
            const int cols = min_int(ctx->b.outer - j, ACCU_OUTPUT_BLOCK);
            accu_product_t product = {rows, cols, 0, partial, sum, row_max + i, col_max + j};
            for (int k = 0; k < ctx->K;) {
                const int depth = min_int(ctx->K - k, ACCU_K_CHUNK);
                const int padded_depth = round_up(depth, 64);
                const int8_t *a = ctx->a.packed + (size_t)k * (size_t)ctx->a.padded_outer +
                                  (size_t)i * (size_t)padded_depth;
                const int8_t *b = ctx->b.packed + (size_t)k * (size_t)ctx->b.padded_outer +
                                  (size_t)j * (size_t)padded_depth;
                /* <= 64^2 * 65536 = 2^28 per raw INT32 dot. Add the full
                   dot across chunks before taking a maximum along either axis. */
                if (ozaki_amx_raw_i8_gemm(plan, rows, cols, depth, a, b, partial, cols, &aux_cfg) != 0) {
                    goto cleanup;
                }
                if (sum) {
                    product.first_chunk = (k == 0);
                    ozaki_amx_plan_run(plan, task_add_aux, &product);
                }
                k += depth;
            }
            ozaki_amx_plan_run(plan, task_reduce_aux, &product);
            j += cols;
        }
        i += rows;
    }
    rc = 0;

cleanup:
    free(sum);
    free(partial);
    return rc;
}

static int valid_geometry(ozaki_amx_plan_t *plan, ozaki_trans_t trans_a, ozaki_trans_t trans_b,
                           int M, int N, int K, const double *A, int lda, const double *B, int ldb) {
    if (!plan || !A || !B || M <= 0 || N <= 0 || K <= 0 ||
        M > INT_MAX - 31 || N > INT_MAX - 31 || K > INT_MAX - 63) return 0;
    if ((trans_a != OZAKI_NO_TRANS && trans_a != OZAKI_TRANS) ||
        (trans_b != OZAKI_NO_TRANS && trans_b != OZAKI_TRANS)) return 0;
    const int rows_a = trans_a == OZAKI_NO_TRANS ? M : K;
    const int cols_a = trans_a == OZAKI_NO_TRANS ? K : M;
    const int rows_b = trans_b == OZAKI_NO_TRANS ? K : N;
    const int cols_b = trans_b == OZAKI_NO_TRANS ? N : K;
    if (lda < cols_a || ldb < cols_b ||
        (size_t)(rows_a - 1) * (size_t)lda + (size_t)cols_a > SIZE_MAX / sizeof(*A) ||
        (size_t)(rows_b - 1) * (size_t)ldb + (size_t)cols_b > SIZE_MAX / sizeof(*B)) return 0;
    return round_up(M, 32) <= ozaki_amx_plan_max_m(plan) &&
           round_up(N, 32) <= ozaki_amx_plan_max_n(plan) &&
           round_up(K, 64) <= ozaki_amx_plan_max_k(plan);
}

int ozaki_amx_accu_scales(ozaki_amx_plan_t *plan, ozaki_trans_t trans_a, ozaki_trans_t trans_b,
                          int M, int N, int K, const double *A, int lda, const double *B, int ldb,
                          const ozaki_amx_moduli_t *tbl, const ozaki_amx_config_t *cfg,
                          int32_t *mu, uint8_t *row_fast, int32_t *nu, uint8_t *col_fast) {
    if (!mu || !nu || !row_fast || !col_fast || !tbl || tbl->M_half_nlimbs <= 0 ||
        tbl->M_half_nlimbs > OZAKI_MAX_LIMBS ||
        !valid_geometry(plan, trans_a, trans_b, M, N, K, A, lda, B, ldb)) return -1;
    const accu_limit_t limit = exact_limit(tbl);
    if (!limit.bits) return -1;

    const int mp = round_up(M, 32);
    const int np = round_up(N, 32);
    const int kp = round_up(K, 64);
    accu_prepare_t prepare = {
        .a = {A, trans_a == OZAKI_NO_TRANS ? (size_t)lda : 1, trans_a == OZAKI_NO_TRANS ? 1 : (size_t)lda,
              M, mp, mu, row_fast, NULL},
        .b = {B, trans_b == OZAKI_NO_TRANS ? 1 : (size_t)ldb, trans_b == OZAKI_NO_TRANS ? (size_t)ldb : 1,
              N, np, nu, col_fast, NULL},
        .K = K,
    };
    ozaki_amx_plan_run(plan, task_scan_aux, &prepare);
    if (ozaki_amx_plan_get_err(plan) != 0) return -1;

    prepare.a.packed = aligned_alloc(64, (size_t)mp * (size_t)kp);
    prepare.b.packed = aligned_alloc(64, (size_t)np * (size_t)kp);
    uint64_t *maxima = calloc((size_t)M + (size_t)N, sizeof(*maxima));
    int rc = -1;
    if (!prepare.a.packed || !prepare.b.packed || !maxima) goto cleanup;
    ozaki_amx_plan_run(plan, task_pack_aux, &prepare);
    if (aux_product_maxima(plan, &prepare, cfg, maxima, maxima + M) != 0) goto cleanup;

    /* Cbar[i,j] <= sqrt(row_max[i]*col_max[j]). The two adjustments therefore
       bound every abs-dot by limit, before taking the signed CRT remainder. */
    for (int i = 0; i < M; ++i) {
        const int adjust = scale_adjustment(limit, maxima[i]);
        mu[i] += adjust;
        row_fast[i] = row_fast[i] && (5 + adjust <= 62);
    }
    for (int j = 0; j < N; ++j) {
        const int adjust = scale_adjustment(limit, maxima[(size_t)M + (size_t)j]);
        nu[j] += adjust;
        col_fast[j] = col_fast[j] && (5 + adjust <= 62);
    }
    rc = 0;

cleanup:
    free(maxima);
    free(prepare.b.packed);
    free(prepare.a.packed);
    return rc;
}

int ozaki_amx_dgemm_accu_ex(ozaki_amx_plan_t *plan, ozaki_trans_t trans_a, ozaki_trans_t trans_b,
                            int M, int N, int K, double alpha,
                            const double *A, int lda, const double *B, int ldb,
                            double beta, double *C, int ldc, int s,
                            const ozaki_amx_config_t *cfg,
                            int crt_pipe_mode, int m_l3_rows, int use_nt_u8,
                            ozaki_amx_profile_t *prof) {
    if (!plan || M < 0 || N < 0 || K < 0 || !isfinite(alpha) || !isfinite(beta) ||
        s < 2 || s > ozaki_amx_plan_max_s(plan) || s > OZAKI_MAX_MODULI) return -1;
    if (M == 0 || N == 0 || K == 0 || alpha == 0.0) {
        return ozaki_amx_dgemm_ex(plan, trans_a, trans_b, M, N, K, alpha, A, lda, B, ldb,
                                  beta, C, ldc, s, cfg, crt_pipe_mode, m_l3_rows, use_nt_u8, prof);
    }
    if (!C || ldc < N ||
        (size_t)(M - 1) * (size_t)ldc + (size_t)N > SIZE_MAX / sizeof(*C) ||
        !valid_geometry(plan, trans_a, trans_b, M, N, K, A, lda, B, ldb)) return -1;

    const double start = now_ms();
    ozaki_amx_moduli_t table;
    if (ozaki_amx_init_moduli(s, &table) != 0) return -1;
    const size_t num_shifts = (size_t)M + (size_t)N;
    int32_t *shift = malloc(num_shifts * sizeof(*shift));
    uint8_t *fast = malloc(num_shifts * sizeof(*fast));
    int rc = -1;
    if (!shift || !fast) goto cleanup;

    rc = ozaki_amx_accu_scales(plan, trans_a, trans_b, M, N, K, A, lda, B, ldb, &table, cfg,
                               shift, fast, shift + M, fast + M);
    if (rc != 0) goto cleanup;
    const double scale_done = now_ms();
    rc = ozaki_amx_prepack_a_scaled_ex(plan, trans_a, M, K, A, lda, s, cfg, shift, fast);
    if (rc != 0) goto cleanup;
    const double pack_a_done = now_ms();
    rc = ozaki_amx_prepack_b_ex(plan, trans_b, K, N, B, ldb, s, cfg, shift + M, fast + M);
    if (rc != 0) goto cleanup;
    const double pack_b_done = now_ms();
    rc = ozaki_amx_dgemm_prepacked_ab_ex(plan, M, N, K, alpha, beta, C, ldc, s, cfg,
                                        crt_pipe_mode, m_l3_rows, use_nt_u8, prof);
    if (rc == 0 && prof) {
        prof->scale_a_ms = scale_done - start;
        prof->scale_b_ms = 0.0;
        prof->encode_pack_a_ms = pack_a_done - scale_done;
        prof->encode_pack_b_ms = pack_b_done - pack_a_done;
        prof->total_ms = now_ms() - start;
    }

cleanup:
    free(fast);
    free(shift);
    return rc;
}
