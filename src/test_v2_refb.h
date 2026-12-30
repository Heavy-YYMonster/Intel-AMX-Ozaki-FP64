#ifndef TEST_V2_REFB_H
#define TEST_V2_REFB_H

#include "ozaki_amx.h"

#include <stdint.h>
#include <stdlib.h>

/* Ref-B for a row-major product at independently specified input shifts. */
static inline int test_refb_scaled(int m, int n, int k, const double *a, const double *b,
                                   const int32_t *mu, const int32_t *nu,
                                   const ozaki_amx_moduli_t *tbl, double *c) {
    const int s = tbl->s;
    int8_t *aq = malloc((size_t)m * k * s);
    int8_t *bq = malloc((size_t)n * k * s);
    int rc = -1;
    if (!aq || !bq) goto cleanup;
    for (int i = 0; i < m; ++i) {
        for (int p = 0; p < k; ++p) {
            const size_t idx = (size_t)i * k + p;
            if (ozaki_ref_encode_elem_f64(a[idx], mu[i], s, tbl->m, aq + idx * s) != 0) goto cleanup;
        }
    }
    for (int j = 0; j < n; ++j) {
        for (int p = 0; p < k; ++p) {
            if (ozaki_ref_encode_elem_f64(b[(size_t)p * n + j], nu[j], s, tbl->m,
                                          bq + ((size_t)j * k + p) * s) != 0) goto cleanup;
        }
    }
    for (int i = 0; i < m; ++i) {
        for (int j = 0; j < n; ++j) {
            int64_t dot[OZAKI_MAX_MODULI] = {0};
            for (int p = 0; p < k; ++p) {
                const int8_t *a_mod = aq + ((size_t)i * k + p) * s;
                const int8_t *b_mod = bq + ((size_t)j * k + p) * s;
                for (int t = 0; t < s; ++t) dot[t] += (int64_t)a_mod[t] * b_mod[t];
            }
            uint8_t res[OZAKI_MAX_MODULI];
            for (int t = 0; t < s; ++t) {
                int r = (int)(dot[t] % tbl->m[t]);
                res[t] = (uint8_t)(r < 0 ? r + tbl->m[t] : r);
            }
            c[(size_t)i * n + j] = ozaki_ref_crt_exact_u128(tbl, res, -(mu[i] + nu[j]));
        }
    }
    rc = 0;

cleanup:
    free(aq);
    free(bq);
    return rc;
}

#endif
