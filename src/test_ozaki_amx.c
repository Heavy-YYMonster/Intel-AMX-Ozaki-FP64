#include "ozaki_amx.h"
#include "ozaki_asm_profile.h"

#include <fenv.h>
#include <limits.h>
#include <math.h>
#include <mkl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

static uint64_t rng_state = 0x9e3779b97f4a7c15ULL;
static uint64_t splitmix64(void) {
    uint64_t z = (rng_state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static double rand_uniform_f64(void) {
    return ((double)(splitmix64() >> 11) * (1.0 / 9007199254740992.0)) * 2.0 - 1.0;
}

static double rand_randn_f64(void) {
    double u1 = ((double)(splitmix64() >> 11) + 1.0) / 9007199254740993.0;
    double u2 = ((double)(splitmix64() >> 11)) / 9007199254740992.0;
    return sqrt(-2.0 * log(u1)) * cos(6.28318530717958647692 * u2);
}

static uint64_t f64_bits(double x) {
    uint64_t u = 0;
    memcpy(&u, &x, sizeof(u));
    return u;
}

static int test_inverse_rounding(void) {
    const int saved_round = fegetround();
    if (saved_round < 0 || fesetround(FE_TONEAREST) != 0) return 1;
    double ref_pd[257];
    float ref_ps[257];
    for (int m = 3; m <= 256; ++m) {
        volatile double divisor_pd = (double)m;
        volatile float divisor_ps = (float)m;
        ref_pd[m] = 1.0 / divisor_pd;
        ref_ps[m] = 1.0f / divisor_ps;
    }
    const int round_modes[] = {FE_TONEAREST, FE_UPWARD, FE_DOWNWARD, FE_TOWARDZERO};
    int rc = 1;
    for (size_t mode = 0; mode < sizeof(round_modes) / sizeof(round_modes[0]); ++mode) {
        if (fesetround(round_modes[mode]) != 0) goto restore;
        for (int m = 3; m <= 256; ++m) {
            /* The consecutive partner is coprime and within the valid modulus range. */
            const uint16_t moduli[2] = {(uint16_t)m, (uint16_t)(m == 3 ? 4 : m - 1)};
            ozaki_amx_moduli_t tbl;
            if (ozaki_amx_init_custom_moduli(2, moduli, &tbl) != 0 || fegetround() != round_modes[mode]) {
                fprintf(stderr, "FAIL moduli initialization or rounding-mode preservation m=%d mode=%d\n",
                        m, round_modes[mode]);
                goto restore;
            }
            for (int t = 0; t < 2; ++t) {
                const int divisor = moduli[t];
                if (f64_bits(tbl.inv_m_pd[t]) != f64_bits(ref_pd[divisor]) ||
                    memcmp(&tbl.inv_m_ps[t], &ref_ps[divisor], sizeof(float)) != 0) {
                    fprintf(stderr, "FAIL inverse reciprocal m=%d mode=%d pd=%a ref_pd=%a ps=%a ref_ps=%a\n",
                            divisor, round_modes[mode], tbl.inv_m_pd[t], ref_pd[divisor],
                            (double)tbl.inv_m_ps[t], (double)ref_ps[divisor]);
                    goto restore;
                }
            }
        }
    }
    printf("WS1_MODULI_INVERSE m=3..256 modes=4 tables=1016 binary32_diffs=0 binary64_diffs=0\n");
    rc = 0;

restore:
    if (fesetround(saved_round) != 0) return 1;
    return rc;
}

static uint64_t ulp_diff_f64(double a, double b) {
    if (isnan(a) || isnan(b)) return UINT64_MAX;
    if (a == b) return 0ULL;
    uint64_t ua = f64_bits(a), ub = f64_bits(b);
    int64_t ia = (ua & (1ULL << 63)) ? (int64_t)(~(ua & ~(1ULL << 63)) + 1ULL) * -1 : (int64_t)ua;
    /* Ordered map: flip sign-magnitude to two's complement offset */
    uint64_t oa = (ua & (1ULL << 63)) ? (0x8000000000000000ULL - (ua & 0x7FFFFFFFFFFFFFFFULL))
                                      : (0x8000000000000000ULL + ua);
    uint64_t ob = (ub & (1ULL << 63)) ? (0x8000000000000000ULL - (ub & 0x7FFFFFFFFFFFFFFFULL))
                                      : (0x8000000000000000ULL + ub);
    (void)ia;
    return (oa > ob) ? (oa - ob) : (ob - oa);
}

static void fill_matrix(int rows, int cols, double *M, int kind, uint64_t seed) {
    rng_state = seed;
    for (int i = 0; i < rows * cols; ++i) {
        if (kind == 0) {
            M[i] = rand_uniform_f64();
        } else if (kind == 1) {
            M[i] = (rand_uniform_f64() * 0.5) * exp(1.0 * rand_randn_f64());
        } else if (kind == 2) {
            M[i] = (rand_uniform_f64() * 0.5) * exp(3.0 * rand_randn_f64());
        } else if (kind == 3) {
            /* Zeros, negatives, extreme scales and subnormals */
            int r = (int)(splitmix64() % 7u);
            if (r == 0) M[i] = 0.0;
            else if (r == 1) M[i] = -0.0;
            else if (r == 2) M[i] = rand_uniform_f64() * 1e150;
            else if (r == 3) M[i] = rand_uniform_f64() * 1e-150;
            else if (r == 4) M[i] = rand_uniform_f64() * 1e-310;
            else M[i] = rand_uniform_f64();
        } else {
            M[i] = rand_uniform_f64();
        }
    }
}

static int check_packed_layout(ozaki_amx_plan_t *plan, int M, int N, int K,
                               const double *A, const double *B,
                               const ozaki_amx_moduli_t *tbl, int sparse) {
    const int s = tbl->s;
    const int32_t *mu = ozaki_amx_plan_mu(plan);
    const int32_t *nu = ozaki_amx_plan_nu(plan);
    int Mp = ((M + 31) / 32) * 32;
    int Np = ((N + 31) / 32) * 32;
    int Kp = ((K + 63) / 64) * 64;
    int K_tiles = Kp / 64;

    /* Verify every element of A_pack (sample the large streaming case) */
    int i_step = (sparse) ? 31 : 1;
    for (int i = 0; i < Mp; i += i_step) {
        int mp = i / 32, r_panel = i % 32;
        for (int k = 0; k < Kp; k += (sparse ? 17 : 1)) {
            int kb = k / 64, kl = k % 64;
            int8_t ref[OZAKI_MAX_MODULI];
            if (i < M && k < K) {
                ozaki_ref_encode_elem_f64(A[(size_t)i * (size_t)K + (size_t)k], mu[i], s, tbl->m, ref);
            } else {
                memset(ref, 0, (size_t)s);
            }
            for (int t = 0; t < s; ++t) {
                const int8_t *ap = ozaki_amx_plan_a_pack(plan, t);
                int8_t got = ap[((size_t)mp * (size_t)K_tiles + (size_t)kb) * 2048u + (size_t)r_panel * 64u + (size_t)kl];
                if (got != ref[t]) {
                    fprintf(stderr, "FAIL A_pack mismatch s=%d shape=%dx%dx%d (i=%d,k=%d,t=%d): got=%d ref=%d\n",
                            s, M, N, K, i, k, t, (int)got, (int)ref[t]);
                    return 1;
                }
            }
        }
    }

    /* Verify every element of B_pack VNNI4 */
    int j_step = (sparse) ? 29 : 1;
    for (int j = 0; j < Np; j += j_step) {
        int np = j / 32, sn = (j % 32) / 16, jl = j % 16;
        for (int k = 0; k < Kp; k += (sparse ? 19 : 1)) {
            int kb = k / 64, p = (k % 64) / 4, q = k % 4;
            int8_t ref[OZAKI_MAX_MODULI];
            if (k < K && j < N) {
                ozaki_ref_encode_elem_f64(B[(size_t)k * (size_t)N + (size_t)j], nu[j], s, tbl->m, ref);
            } else {
                memset(ref, 0, (size_t)s);
            }
            for (int t = 0; t < s; ++t) {
                const int8_t *bp = ozaki_amx_plan_b_pack(plan, t);
                int8_t got = bp[((size_t)np * (size_t)K_tiles + (size_t)kb) * 2048u +
                                (size_t)sn * 1024u + (size_t)p * 64u + (size_t)jl * 4u + (size_t)q];
                if (got != ref[t]) {
                    fprintf(stderr, "FAIL B_pack mismatch s=%d shape=%dx%dx%d (k=%d,j=%d,t=%d): got=%d ref=%d\n",
                            s, M, N, K, k, j, t, (int)got, (int)ref[t]);
                    return 1;
                }
            }
        }
    }
    return 0;
}

static int check_fit_vector(int K, double *x, size_t stride, double budget, int even_modulus, int32_t *nu) {
    const int probes[] = {0, 1, 2, K / 2 - 1, K / 2, K - 1};
    if (even_modulus) {
        for (size_t i = 0; i < sizeof(probes) / sizeof(probes[0]); ++i) x[(size_t)probes[i] * stride] = 0.0;
    }
    const int32_t shift = ozaki_ref_fast_shift(K, x, stride, budget);
    if (even_modulus) {
        /* Large exactly representable integers on either side of +/-m/2 in residue space. */
        const int64_t multiple = ((INT64_C(1) << 50) / even_modulus) * even_modulus;
        for (size_t i = 0; i < sizeof(probes) / sizeof(probes[0]); ++i) {
            const int64_t magnitude = multiple + even_modulus / 2 + (int)(i % 3) - 1;
            x[(size_t)probes[i] * stride] = ldexp(i < 3 ? (double)magnitude : -(double)magnitude, -shift);
        }
    }
    double amax = 0.0;
    for (int k = 0; k < K; ++k) amax = fmax(amax, fabs(x[(size_t)k * stride]));
    int exp = 0;
    (void)frexp(amax, &exp);
    *nu = ozaki_ref_fast_shift(K, x, stride, budget);
    return *nu == shift && exp + shift <= 63 ? 0 : 1;
}

static int check_custom_mod_gemm(ozaki_amx_plan_t *plan, int M, int N, int K,
                                 const double *A, const double *B, const ozaki_amx_moduli_t *tbl,
                                 const int32_t *mu, const int32_t *nu, int even_slice,
                                 const ozaki_amx_config_t *cfg) {
    const int s = tbl->s;
    const int Mp = (M + 31) / 32 * 32;
    const int Np = (N + 31) / 32 * 32;
    const size_t bytes = (size_t)s * Mp * Np;
    enum { GUARD = 64 };
    uint8_t storage[bytes + 2 * GUARD] __attribute__((aligned(64)));
    uint8_t *got = storage + GUARD;
    int8_t a_ref[M][K][s], b_ref[N][K][s];
    for (int i = 0; i < M; ++i) {
        for (int k = 0; k < K; ++k) ozaki_ref_encode_elem_f64(A[i * K + k], mu[i], s, tbl->m, a_ref[i][k]);
    }
    for (int j = 0; j < N; ++j) {
        for (int k = 0; k < K; ++k) ozaki_ref_encode_elem_f64(B[k * N + j], nu[j], s, tbl->m, b_ref[j][k]);
    }
    memset(storage, 0xa5, sizeof(storage));
    /* Public encode_pack uses one K slab. Split the output across 32x32 tiles. */
    if (ozaki_amx_mod_gemm_only(plan, tbl, M, N, K, ozaki_amx_plan_a_pack(plan, 0),
                                ozaki_amx_plan_b_pack(plan, 0), got, bytes, cfg, 0, 0, NULL) != 0) return 1;
    for (size_t q = 0; q < GUARD; ++q) {
        if (storage[q] != 0xa5 || got[bytes + q] != 0xa5) {
            fprintf(stderr, "FAIL custom modular GEMM modified the output guard\n");
            return 1;
        }
    }
    for (int i = 0; i < Mp; ++i) {
        for (int j = 0; j < Np; ++j) {
            const size_t tile = (size_t)(i / 32) * (Np / 32) + j / 32;
            for (int t = 0; t < s; ++t) {
                const int m = tbl->m[t];
                int64_t dot = 0;
                if (i < M && j < N) {
                    for (int k = 0; k < K; ++k) dot += (int64_t)a_ref[i][k][t] * b_ref[j][k][t];
                }
                const uint8_t ref = (uint8_t)((dot % m + m) % m);
                const uint8_t value = got[(tile * s + t) * 1024 + (i % 32) * 32 + j % 32];
                if (value != ref) {
                    fprintf(stderr, "FAIL custom modular GEMM slice=%d m=%d (%d,%d) got=%u ref=%u\n",
                            t, m, i, j, (unsigned)value, (unsigned)ref);
                    return 1;
                }
            }
        }
    }
    printf("WS3_CUSTOM_MOD_GEMM s=%d shape=%dx%dx%d even_modulus=%u even_slice=%d bytes=%zu residue_diffs=0\n",
           s, M, N, K, (unsigned)tbl->m[even_slice], even_slice, bytes);
    return 0;
}

static int test_high_s_fit_pack(ozaki_amx_plan_t *plan) {
    enum { M = 35, N = 37, K = 129 };
    static const uint16_t small_primes[25] = {
        3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43,
        47, 53, 59, 61, 67, 71, 73, 79, 83, 89, 97, 101
    };
    static const char *const names[] = {
        "standard", "odd_primes", "mod254_slice16", "mod256_slice16", "mod254_last", "mod256_last"
    };
    static const int even_moduli[] = {256, 0, 254, 256, 254, 256};
    static const int even_positions[] = {0, -1, 16, 16, 24, 24};
    double A[M * K], B[K * N];
    int32_t mu[M], nu[N];
    for (size_t group = 0; group < sizeof(names) / sizeof(names[0]); ++group) {
        const int s = group == 0 ? 17 : 25;
        ozaki_amx_moduli_t tbl;
        uint16_t moduli[25];
        memcpy(moduli, small_primes, sizeof(moduli));
        const int even = even_moduli[group];
        if (group >= 2) moduli[even_positions[group]] = (uint16_t)even;
        const int rc = group == 0 ? ozaki_amx_init_moduli(s, &tbl) : ozaki_amx_init_custom_moduli(s, moduli, &tbl);
        if (rc != 0) return 1;

        for (int i = 0; i < M; ++i) {
            for (int k = 0; k < K; ++k) {
                const unsigned seed = (unsigned)(i * 17 + k * 31);
                const double value = 0.5 + (double)(seed % 128) * 0x1p-8;
                A[i * K + k] = seed & 1u ? -value : value;
            }
            if (check_fit_vector(K, A + (size_t)i * K, 1, tbl.log2_budget, even, &mu[i])) return 1;
        }
        for (int j = 0; j < N; ++j) {
            for (int k = 0; k < K; ++k) {
                const unsigned seed = (unsigned)(j * 41 + k * 23);
                const double value = 0.5 + (double)(seed % 128) * 0x1p-8;
                B[k * N + j] = seed & 1u ? -value : value;
            }
            if (check_fit_vector(K, B + j, N, tbl.log2_budget, even, &nu[j])) return 1;
        }
        if (ozaki_amx_encode_pack_a(plan, M, K, A, K, &tbl) != 0 ||
            ozaki_amx_encode_pack_b(plan, K, N, B, N, &tbl) != 0 ||
            memcmp(mu, ozaki_amx_plan_mu(plan), sizeof(mu)) != 0 ||
            memcmp(nu, ozaki_amx_plan_nu(plan), sizeof(nu)) != 0 ||
            check_packed_layout(plan, M, N, K, A, B, &tbl, 0) != 0) {
            fprintf(stderr, "FAIL int64 encoder pack table=%s s=%d\n", names[group], s);
            return 1;
        }
        printf("WS1_PACK_FIT table=%s s=%d shape=%dx%dx%d first_modulus=%u even_modulus=%d "
               "even_slice=%d fit_vectors=%d byte_diffs=0\n",
               names[group], s, M, N, K, (unsigned)tbl.m[0], even, even_positions[group], M + N);
        const ozaki_amx_config_t cfg = {32, 32, 0, 1};
        if (group >= 2 && check_custom_mod_gemm(plan, M, N, K, A, B, &tbl, mu, nu,
                                                even_positions[group], &cfg)) return 1;
    }
    return 0;
}

static int test_ablation_profile(ozaki_amx_plan_t *plan) {
    const double a = 2.0, b = -4.0, initial = 19.0;
    double c = initial;
    const int rc = ozaki_amx_dgemm_ablation(plan, OZAKI_ABL_L5_IFMA156_CRT, 1, 1, 1,
                                            &a, 1, &b, 1, &c, 1, 16, NULL, 0, 0, NULL, 0, NULL);
    const int legacy = OZAKI_ASM_PROFILE == OZAKI_ASM_A;
    const int ok = legacy ? rc == 0 && c == a * b : rc == -1 && c == initial;
    printf("WS3_ABLATION_ENTRY profile=%d rc=%d c=%a result=%s\n",
           OZAKI_ASM_PROFILE, rc, c, ok ? "pass" : "fail");
    return ok ? 0 : 1;
}

static int test_encode_pack(void) {
    printf("[1/4] Testing AVX-512 scale + encode + AMX pack bit-exactness...\n");
    const int shapes[5][3] = {
        {17, 23, 31},
        {32, 32, 64},
        {65, 97, 129},
        {256, 256, 512},
        {512, 512, 4096} /* triggers NT stream_si512 path (>16 MiB for s=14,16) */
    };
    const int ss[] = {14, 16, 17, 18, 19, 22, 25};
    const int kinds[3] = {0, 2, 3};

    ozaki_amx_plan_t *plan = ozaki_amx_plan_create(4, 1, 512, 512, 4096, OZAKI_MAX_MODULI);
    if (!plan) {
        fprintf(stderr, "FAIL: plan_create failed\n");
        return 1;
    }

    for (size_t si = 0; si < sizeof(ss) / sizeof(ss[0]); ++si) {
        int s = ss[si];
        ozaki_amx_moduli_t tbl;
        if (ozaki_amx_init_moduli(s, &tbl) != 0) return 1;

        for (int sh = 0; sh < 5; ++sh) {
            int M = shapes[sh][0], N = shapes[sh][1], K = shapes[sh][2];
            int dist_limit = (sh == 4) ? 1 : 3;
            for (int kd = 0; kd < dist_limit; ++kd) {
                double *A = (double *)malloc((size_t)M * (size_t)K * sizeof(double));
                double *B = (double *)malloc((size_t)K * (size_t)N * sizeof(double));
                fill_matrix(M, K, A, kinds[kd], 1001ULL + (uint64_t)(sh * 17 + kd * 31 + s));
                fill_matrix(K, N, B, kinds[kd], 2002ULL + (uint64_t)(sh * 19 + kd * 37 + s));

                if (ozaki_amx_encode_pack_a(plan, M, K, A, K, &tbl) != 0 ||
                    ozaki_amx_encode_pack_b(plan, K, N, B, N, &tbl) != 0) {
                    fprintf(stderr, "FAIL: encode_pack returned error at %dx%dx%d s=%d kind=%d\n",
                            M, N, K, s, kinds[kd]);
                    return 1;
                }

                if (check_packed_layout(plan, M, N, K, A, B, &tbl, sh == 4) != 0) {
                    free(A); free(B);
                    return 1;
                }
                free(A);
                free(B);
            }
        }
    }
    int custom_status = test_high_s_fit_pack(plan) || test_ablation_profile(plan);
    ozaki_amx_plan_destroy(plan);
    if (custom_status != 0) return custom_status;
    printf("      PASS: Encode+Pack 0 bit diffs across all shapes/distributions/NT paths!\n");
    return 0;
}

static int test_amx_mod_epilogue(void) {
    printf("[2/4] Testing AMX INT8 GEMM + fused AVX-512 Barrett mod m_t epilogue...\n");
    ozaki_amx_moduli_t tbl;
    if (ozaki_amx_init_moduli(16, &tbl) != 0) return 1;

    /* 2a. Direct unit test of reduce_tile_32x32_i32_to_u8 across edge values */
    int32_t tile[32 * 32] __attribute__((aligned(64)));
    uint8_t out[32 * 32] __attribute__((aligned(64)));
    const int32_t edge_vals[14] = {
        0, 1, -1, 127, -128, 255, 256, -255, -256,
        1000000000, -1000000000, 2147467264, INT32_MAX, INT32_MIN + 1
    };
    rng_state = 0x12345678ULL;
    for (int i = 0; i < 32 * 32; ++i) {
        tile[i] = (i < 14) ? edge_vals[i] : (int32_t)(int64_t)(splitmix64() % 2000000000ULL - 1000000000LL);
    }
    tile[100] = INT32_MIN;

    for (int t = 0; t < 16; ++t) {
        ozaki_amx_reduce_mod_tile_test(&tbl, t, tile, out);
        for (int i = 0; i < 32 * 32; ++i) {
            uint8_t ref = ozaki_ref_barrett_mod_i32(tile[i], tbl.m[t], tbl.barrett_recip[t]);
            if (out[i] != ref) {
                fprintf(stderr, "FAIL mod epilogue t=%d m=%u idx=%d val=%d: got=%u ref=%u\n",
                        t, tbl.m[t], i, tile[i], out[i], ref);
                return 1;
            }
        }
    }

    /* 2b. Full raw AMX INT8 GEMM vs int64 across unaligned shape & kc modes */
    ozaki_amx_plan_t *plan = ozaki_amx_plan_create(4, 1, 256, 256, 1024, 16);
    const int M = 65, N = 97, K = 1024;
    int Mp = ((M + 31) / 32) * 32;
    int Np = ((N + 31) / 32) * 32;
    int Kp = ((K + 63) / 64) * 64;
    int8_t *A = (int8_t *)malloc((size_t)M * (size_t)K);
    int8_t *B = (int8_t *)malloc((size_t)K * (size_t)N);
    int8_t *Ap = (int8_t *)aligned_alloc(64, (size_t)Mp * (size_t)Kp);
    int8_t *Bp = (int8_t *)aligned_alloc(64, (size_t)Np * (size_t)Kp);
    int32_t *C = (int32_t *)malloc((size_t)M * (size_t)N * sizeof(int32_t));
    rng_state = 0xabcdefULL;
    for (int i = 0; i < M * K; ++i) A[i] = (int8_t)((int)(splitmix64() % 255u) - 127);
    for (int i = 0; i < K * N; ++i) B[i] = (int8_t)((int)(splitmix64() % 255u) - 127);
    ozaki_amx_pack_i8_a(M, K, A, K, Ap);
    ozaki_amx_pack_i8_b_vnni4(K, N, B, N, Bp);

    const ozaki_amx_config_t cfgs[3] = {{128, 128, 512, 1}, {128, 128, 512, 0}, {128, 128, 0, 1}};
    for (int ci = 0; ci < 3; ++ci) {
        memset(C, 0, (size_t)M * (size_t)N * sizeof(int32_t));
        if (ozaki_amx_raw_i8_gemm(plan, M, N, K, Ap, Bp, C, N, &cfgs[ci]) != 0) return 1;
        for (int i = 0; i < M; ++i) {
            for (int j = 0; j < N; ++j) {
                int64_t ref = 0;
                for (int k = 0; k < K; ++k) ref += (int64_t)A[i * K + k] * (int64_t)B[k * N + j];
                if ((int64_t)C[i * N + j] != ref) {
                    fprintf(stderr, "FAIL raw_i8_gemm cfg=%d (%d,%d): got=%d ref=%lld\n",
                            ci, i, j, C[i * N + j], (long long)ref);
                    return 1;
                }
            }
        }
    }
    free(A); free(B); free(Ap); free(Bp); free(C);
    ozaki_amx_plan_destroy(plan);
    printf("      PASS: AMX raw INT8 & fused AVX-512 Barrett mod m_t 0 bit diffs!\n");
    return 0;
}

static int pow2_mod(int exponent, int modulus) {
    int result = 1;
    for (int bit = 0; bit < exponent; ++bit) result = (2 * result) % modulus;
    return result;
}

static int half_product_mod(const ozaki_amx_moduli_t *tbl, int modulus) {
    int residue = 0;
    for (int limb = tbl->M_half_nlimbs - 1; limb >= 0; --limb) {
        residue = (int)((((uint32_t)residue << 16) | tbl->M_half_limbs[limb]) % (uint32_t)modulus);
    }
    return residue;
}

/* The row API promises no padding. End each buffer at an inaccessible
 * page so a full-width input load cannot hide behind a masked store. */
static int test_crt_exact_extent(void) {
    const long page = sysconf(_SC_PAGESIZE);
    if (page < 33 * (long)sizeof(double)) return 1;
    uint8_t *mem = mmap(NULL, 6 * page, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (mem == MAP_FAILED) return 1;
    int rc = 1;
    for (int i = 0; i < 6; i += 2) {
        if (mprotect(mem + i * page, page, PROT_READ | PROT_WRITE)) goto done;
    }
    for (int s = 2; s <= OZAKI_MAX_MODULI; ++s) {
        ozaki_amx_moduli_t tbl;
        if (ozaki_amx_init_moduli(s, &tbl)) goto done;
        for (int cols = 1; cols <= 33; ++cols) {
            uint8_t *row = mem + page - cols;
            int32_t *nu = (int32_t *)(mem + 3 * page) - cols;
            double *out = (double *)(mem + 5 * page) - cols;
            const uint8_t *residues[OZAKI_MAX_MODULI];
            for (int t = 0; t < s; ++t) residues[t] = row;
            for (int j = 0; j < cols; ++j) {
                row[j] = j + 1;
                nu[j] = -2;
                out[j] = -1;
            }
            ozaki_amx_crt_ifma_row(&tbl, cols, residues, 2, nu, out);
            for (int j = 0; j < cols; ++j) {
                if (out[j] != j + 1) {
                    fprintf(stderr, "CRT exact extent s=%d cols=%d j=%d got=%a\n", s, cols, j, out[j]);
                    goto done;
                }
            }
        }
    }
    rc = 0;
    printf("CRT exact extent s=2..%d cols=1..33 PASS\n", OZAKI_MAX_MODULI);
done:
    return munmap(mem, 6 * page) ? 1 : rc;
}

static int test_ifma_crt(void) {
    enum { TEST_COLS = 2081 };
    printf("[3/4] Testing AVX-512 IFMA CRT (s=2..%d) vs exact Ref-B...\n", OZAKI_MAX_MODULI);
    for (int s = 2; s <= OZAKI_MAX_MODULI; ++s) {
        ozaki_amx_moduli_t tbl;
        if (ozaki_amx_init_moduli(s, &tbl) != 0) return 1;

        /* Legacy probes fit below 2^126. The full-width boundaries are generated separately. */
        __int128 max_safe = s <= 16 ? (__int128)tbl.M_half_u128 - 1 : ((__int128)1 << 126);
        __int128 crafted[40];
        int nc = 0;
        crafted[nc++] = 0;
        const __int128 cands[] = {
            1, 2, 7,
            ((__int128)1 << 53) - 1, ((__int128)1 << 53), ((__int128)1 << 53) + 1,
            ((__int128)1 << 64) - 1, ((__int128)1 << 64),
            ((__int128)1 << 72) + ((__int128)1 << 19),
            ((__int128)1 << 72) + ((__int128)1 << 19) + 1,
            ((__int128)1 << 100),
            ((__int128)1 << 108) + ((__int128)1 << 55),
            ((__int128)1 << 108) + ((__int128)1 << 55) + 1,
            ((__int128)1 << 124) + ((__int128)1 << 71),
            ((__int128)1 << 124) + ((__int128)1 << 71) + 1
        };
        for (size_t ci = 0; ci < sizeof(cands) / sizeof(cands[0]); ++ci) {
            if (cands[ci] <= max_safe) {
                crafted[nc++] = cands[ci];
                crafted[nc++] = -cands[ci];
            }
        }
        const int full_width_probes = 17;
        const int half_top = tbl.M_half_nlimbs - 1;
        const int high_bit = 16 * half_top + 30 - __builtin_clz((unsigned)tbl.M_half_limbs[half_top]);
        const int round_bit = (high_bit >= 53) ? high_bit - 53 : 0;
        const int total = TEST_COLS;
        int total_pad = ((total + 7) / 8) * 8;
        uint8_t *rem_buf = (uint8_t *)calloc((size_t)s * (size_t)total_pad, 1);
        int32_t *nu = (int32_t *)calloc((size_t)total_pad, sizeof(int32_t));
        double *got = (double *)calloc((size_t)total_pad, sizeof(double));
        if (!rem_buf || !nu || !got) {
            free(rem_buf); free(nu); free(got);
            return 1;
        }
        const uint8_t *rem_ptrs[OZAKI_MAX_MODULI];
        for (int t = 0; t < s; ++t) rem_ptrs[t] = rem_buf + (size_t)t * (size_t)total_pad;

        rng_state = 0xfeedfaceULL + (uint64_t)s;
        for (int idx = 0; idx < total; ++idx) {
            if (idx < nc) {
                __int128 z = crafted[idx];
                nu[idx] = (idx & 1) ? 45 : -60;
                for (int t = 0; t < s; ++t) {
                    __int128 m = (__int128)tbl.m[t];
                    __int128 r = z % m;
                    if (r < 0) r += m;
                    rem_buf[(size_t)t * (size_t)total_pad + (size_t)idx] = (uint8_t)r;
                }
            } else if (idx < nc + full_width_probes) {
                const int probe = idx - nc;
                nu[idx] = 45;
                if (probe >= 9 && probe <= 12) nu[idx] = 1075;
                if (probe >= 13 && probe <= 14) nu[idx] = -1024;
                if (probe >= 15) nu[idx] = high_bit + 1023;
                for (int t = 0; t < s; ++t) {
                    const int m = tbl.m[t];
                    const int half = half_product_mod(&tbl, m);
                    const int round = pow2_mod(round_bit, m);
                    const int high = pow2_mod(high_bit, m);
                    const int even = high + round, odd = high + 3 * round;
                    const int probes[] = {
                        half - 1, 1 - half, half,
                        even - 1, even, even + 1, odd - 1, odd, odd + 1,
                        1, -1, 3, -3, 1, -1, high + 2 * round, high + 2 * round + 1
                    };
                    int r = probes[probe] % m;
                    if (r < 0) r += m;
                    rem_buf[(size_t)t * (size_t)total_pad + (size_t)idx] = (uint8_t)r;
                }
            } else {
                nu[idx] = (int32_t)((int)(splitmix64() % 200u) - 100);
                for (int t = 0; t < s; ++t) {
                    rem_buf[(size_t)t * (size_t)total_pad + (size_t)idx] = (uint8_t)(splitmix64() % tbl.m[t]);
                }
            }
        }

        double ref[TEST_COLS];
        for (int idx = 0; idx < total; ++idx) {
            uint8_t res[OZAKI_MAX_MODULI];
            for (int t = 0; t < s; ++t) res[t] = rem_ptrs[t][idx];
            ref[idx] = ozaki_ref_crt_exact_u128(&tbl, res, -nu[idx]);
        }
        const int widths[] = {1, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, total};
        int outputs = 0;
        for (size_t wi = 0; wi < sizeof(widths) / sizeof(widths[0]); ++wi) {
            const int cols = widths[wi];
            const double sentinel = -998.125;
            for (int idx = 0; idx < total_pad; ++idx) got[idx] = sentinel;
            ozaki_amx_crt_ifma_row(&tbl, cols, rem_ptrs, 0, nu, got);
            for (int idx = 0; idx < total_pad; ++idx) {
                double expect = idx < cols ? ref[idx] : sentinel;
                if (f64_bits(got[idx]) != f64_bits(expect)) {
                    fprintf(stderr, "FAIL IFMA CRT s=%d cols=%d idx=%d shift=%d got=%a ref=%a\n",
                            s, cols, idx, -nu[idx], got[idx], expect);
                    free(rem_buf); free(nu); free(got);
                    return 1;
                }
            }
            outputs += cols;
        }
        printf("WS1_CRT s=%d outputs=%d bit_diffs=0\n", s, outputs);
        free(rem_buf); free(nu); free(got);
    }
    printf("      PASS: AVX-512 IFMA CRT 0 bit diffs vs exact Ref-B!\n");
    return 0;
}

static int test_macro_tile_alignment(void) {
    enum { K = 64, S = 16, LAST_CASE = 4 };
    const struct {
        int m, n;
        ozaki_amx_config_t cfg;
    } cases[] = {
        {65, 32, {96, 32, K, 1}},
        {32, 65, {32, 96, K, 1}},
        {129, 32, {160, 32, K, 1}},
        {32, 129, {32, 160, K, 1}},
        {273, 3, {544, 512, K, 1}},
    };
    const uint16_t moduli[] = {251, 256};
    ozaki_amx_moduli_t tbl;
    if (ozaki_amx_init_custom_moduli(2, moduli, &tbl) != 0) return 1;
    ozaki_amx_plan_t *plan = ozaki_amx_plan_create(2, 2, 273, 129, K, S);
    if (!plan) return 1;

    int rc = 1;
    for (size_t t = 0; t < sizeof(cases) / sizeof(cases[0]); ++t) {
        const int M = cases[t].m, N = cases[t].n;
        const ozaki_amx_config_t *cfg = &cases[t].cfg;
        const int limit_scratch = t == LAST_CASE;
        if (limit_scratch) {
            /* One worker bypasses shape adaptation so both scratch-cap paths are tested. */
            ozaki_amx_plan_set_active_window(plan, 0, 1);
        }

        double A[M * K], B[K * N], C[M * N], ref[M * N];
        fill_matrix(M, K, A, 0, 1843ULL);
        fill_matrix(K, N, B, 0, 7193ULL);
        for (int i = 0; i < M * N; ++i) C[i] = NAN;
        if (ozaki_ref_dgemm(M, N, K, A, B, ref, S) != 0 ||
            ozaki_amx_dgemm_ex(plan, OZAKI_NO_TRANS, OZAKI_NO_TRANS, M, N, K, 1.0,
                               A, K, B, N, 0.0, C, N, S, cfg, 0, 0, 0, NULL) != 0 ||
            memcmp(C, ref, sizeof(C)) != 0) {
            fprintf(stderr, "FAIL DGEMM macro tile alignment M=%d N=%d mc=%d nc=%d\n",
                    M, N, cfg->mc, cfg->nc);
            goto cleanup;
        }
        if (limit_scratch) {
            for (int i = 0; i < M * N; ++i) C[i] = NAN;
            if (ozaki_amx_dgemm_batched(plan, 1, M, N, K, A, B, C, S, cfg, NULL) != 0 ||
                memcmp(C, ref, sizeof(C)) != 0) {
                fprintf(stderr, "FAIL batched DGEMM macro tile alignment M=%d N=%d mc=%d nc=%d\n",
                        M, N, cfg->mc, cfg->nc);
                goto cleanup;
            }
        } else if (ozaki_amx_encode_pack_a(plan, M, K, A, K, &tbl) != 0 ||
                   ozaki_amx_encode_pack_b(plan, K, N, B, N, &tbl) != 0 ||
                   check_custom_mod_gemm(plan, M, N, K, A, B, &tbl, ozaki_amx_plan_mu(plan),
                                         ozaki_amx_plan_nu(plan), 1, cfg) != 0) {
            goto cleanup;
        }
    }
    printf("PASS: odd macro dimensions preserve aligned DGEMM and modular tile coverage\n");
    rc = 0;

cleanup:
    ozaki_amx_plan_destroy(plan);
    return rc;
}

static int test_e2e_ozaki(void) {
    printf("[4/4] Testing end-to-end 1T/2T/4T (s=6,8,10,14,16), batched==single, Ref-B & 80-bit long double...\n");
    const int shapes[3][3] = {{64, 64, 64}, {65, 97, 129}, {128, 128, 193}};
    const int ss[5] = {6, 8, 10, 14, 16};

    ozaki_amx_plan_t *p1 = ozaki_amx_plan_create(1, 4, 256, 256, 512, 16);
    ozaki_amx_plan_t *p2 = ozaki_amx_plan_create(2, 4, 256, 256, 512, 16);
    ozaki_amx_plan_t *p4 = ozaki_amx_plan_create(4, 4, 256, 256, 512, OZAKI_MAX_MODULI);
    if (!p1 || !p2 || !p4) return 1;

    for (int si = 0; si < 5; ++si) {
        int s = ss[si];
        for (int sh = 0; sh < 3; ++sh) {
            int M = shapes[sh][0], N = shapes[sh][1], K = shapes[sh][2];
            double *A = (double *)malloc((size_t)M * (size_t)K * sizeof(double));
            double *B = (double *)malloc((size_t)K * (size_t)N * sizeof(double));
            double *C_ref = (double *)malloc((size_t)M * (size_t)N * sizeof(double));
            double *C1 = (double *)malloc((size_t)M * (size_t)N * sizeof(double));
            double *C2 = (double *)malloc((size_t)M * (size_t)N * sizeof(double));
            double *C4 = (double *)malloc((size_t)M * (size_t)N * sizeof(double));
            double *C_dir = (double *)malloc((size_t)M * (size_t)N * sizeof(double));

            fill_matrix(M, K, A, 0, 5001ULL + (uint64_t)(sh * 13 + s));
            fill_matrix(K, N, B, 0, 6001ULL + (uint64_t)(sh * 17 + s));

            if (ozaki_ref_dgemm(M, N, K, A, B, C_ref, s) != 0) return 1;
            ozaki_amx_config_t c512 = {128, 128, 512, 1};
            ozaki_amx_config_t c64 = {64, 64, 64, 0};
            ozaki_amx_config_t cdir = {128, 128, 0, 1};
            if (ozaki_amx_dgemm(p1, M, N, K, A, K, B, N, C1, N, s, &c512, NULL) != 0) return 1;
            if (ozaki_amx_dgemm(p2, M, N, K, A, K, B, N, C2, N, s, &c512, NULL) != 0) return 1;
            if (ozaki_amx_dgemm(p4, M, N, K, A, K, B, N, C4, N, s, &c64, NULL) != 0) return 1;
            if (ozaki_amx_dgemm(p4, M, N, K, A, K, B, N, C_dir, N, s, &cdir, NULL) != 0) return 1;

            for (int i = 0; i < M * N; ++i) {
                uint64_t b1 = f64_bits(C1[i]), b2 = f64_bits(C2[i]), b4 = f64_bits(C4[i]);
                uint64_t bd = f64_bits(C_dir[i]), br = f64_bits(C_ref[i]);
                if (b1 != b2 || b1 != b4 || b1 != bd || b1 != br) {
                    fprintf(stderr, "FAIL e2e mismatch s=%d shape=%dx%dx%d idx=%d (C1=%a C2=%a C4=%a Cdir=%a Cref=%a)\n",
                            s, M, N, K, i, C1[i], C2[i], C4[i], C_dir[i], C_ref[i]);
                    return 1;
                }
            }
            free(A); free(B); free(C_ref); free(C1); free(C2); free(C4); free(C_dir);
        }
    }

    /* The narrow case exercises a partial tile. At N=64 each 32-column
     * L3 block has a global residue pitch of two tiles. */
    for (int N = 16; N <= 64; N *= 4) {
        const int M = 1024, K = 1024, s = 16;
        ozaki_amx_plan_t *ps1 = ozaki_amx_plan_create(1, 1, M, 64, K, 16);
        ozaki_amx_plan_t *ps4 = ozaki_amx_plan_create(4, 1, M, 64, K, 16);
        double *A = (double *)malloc((size_t)M * (size_t)K * sizeof(double));
        double *B = (double *)malloc((size_t)K * (size_t)N * sizeof(double));
        double *C_ref = (double *)malloc((size_t)M * (size_t)N * sizeof(double));
        double *C1 = (double *)malloc((size_t)M * (size_t)N * sizeof(double));
        double *C4 = (double *)malloc((size_t)M * (size_t)N * sizeof(double));
        if (!ps1 || !ps4 || !A || !B || !C_ref || !C1 || !C4) return 1;
        fill_matrix(M, K, A, 0, 12345ULL);
        fill_matrix(K, N, B, 0, 67890ULL);
        if (ozaki_ref_dgemm(M, N, K, A, B, C_ref, s) != 0) return 1;
        ozaki_amx_config_t cfg = {256, 256, 512, 1};
        if (ozaki_amx_dgemm(ps1, M, N, K, A, K, B, N, C1, N, s, &cfg, NULL) != 0) return 1;
        if (ozaki_amx_dgemm(ps4, M, N, K, A, K, B, N, C4, N, s, &cfg, NULL) != 0) return 1;
        for (int i = 0; i < M * N; ++i) {
            if (f64_bits(C1[i]) != f64_bits(C4[i]) || f64_bits(C1[i]) != f64_bits(C_ref[i])) {
                fprintf(stderr, "FAIL slice-outer mismatch idx=%d (C1=%a C4=%a Cref=%a)\n",
                        i, C1[i], C4[i], C_ref[i]);
                return 1;
            }
        }
#if OZAKI_ASM_PROFILE == OZAKI_ASM_A
        /* Multiple full blocks plus a short final K slab. Check both the
         * compact macro and global tile-grid variants of the old pipeline. */
        const ozaki_amx_config_t piped = {128, 32, 192, 1};
        for (int l3 = 0; l3 <= 1; ++l3) {
            for (int mode = 1; mode <= 3; ++mode) {
                memset(C1, 0, (size_t)M * N * sizeof(*C1));
                if (ozaki_amx_dgemm_coproc_tuned(ps1, M, N, K, A, K, B, N, C1, N,
                         s, &piped, mode, l3 ? (1 << 16) + 4 : -1, l3 * 1024, NULL) ||
                    memcmp(C1, C_ref, (size_t)M * N * sizeof(*C1))) {
                    fprintf(stderr, "FAIL legacy CRT l3=%d mode=%d\n", l3, mode);
                    return 1;
                }
            }
        }
        puts("PASS legacy CRT pipe modes 1..3 for both residue layouts");
#endif
        free(A); free(B); free(C_ref); free(C1); free(C4);
        ozaki_amx_plan_destroy(ps1);
        ozaki_amx_plan_destroy(ps4);
    }

    /* Batched == single check (4 matrices of 128x128x128) */
    {
        const int batch = 4, N = 128;
        double *Ab = (double *)malloc((size_t)batch * N * N * sizeof(double));
        double *Bb = (double *)malloc((size_t)batch * N * N * sizeof(double));
        double *Cb = (double *)malloc((size_t)batch * N * N * sizeof(double));
        double *Cs = (double *)malloc((size_t)N * N * sizeof(double));
        fill_matrix(batch * N, N, Ab, 0, 7777ULL);
        fill_matrix(batch * N, N, Bb, 0, 8888ULL);
        ozaki_amx_config_t cfg = ozaki_amx_default_config();
        if (ozaki_amx_dgemm_batched(p4, batch, N, N, N, Ab, Bb, Cb, 16, &cfg, NULL) != 0) return 1;
        for (int b = 0; b < batch; ++b) {
            if (ozaki_amx_dgemm(p4, N, N, N, Ab + (size_t)b * N * N, N, Bb + (size_t)b * N * N, N, Cs, N, 16, &cfg, NULL) != 0) return 1;
            for (int i = 0; i < N * N; ++i) {
                if (f64_bits(Cb[(size_t)b * N * N + i]) != f64_bits(Cs[i])) {
                    fprintf(stderr, "FAIL batched != single at batch=%d idx=%d\n", b, i);
                    return 1;
                }
            }
        }
        free(Ab); free(Bb); free(Cb); free(Cs);
    }

    /* High-s batched packing uses several K panels and tails on all three axes. */
    {
        enum { BATCH = 2, M = 35, N = 49, K = 129 };
        const int high_ss[] = {17, 18, 25};
        const ozaki_amx_config_t cfg = {64, 64, 64, 1};
        double Ab[BATCH * M * K], Bb[BATCH * K * N], Cb[BATCH * M * N], ref[M * N];
        fill_matrix(BATCH * M, K, Ab, 0, 7777ULL);
        fill_matrix(BATCH * K, N, Bb, 0, 8888ULL);
        for (size_t si = 0; si < sizeof(high_ss) / sizeof(high_ss[0]); ++si) {
            const int s = high_ss[si];
            if (ozaki_amx_dgemm_batched(p4, BATCH, M, N, K, Ab, Bb, Cb, s, &cfg, NULL) != 0) return 1;
            /* A deep batch can hold the input packs even when s exceeds the
             * plan's max_s. Each worker still needs a full private CRT tile. */
            ozaki_amx_plan_t *tight = ozaki_amx_plan_create(4, 64, M, N, K, 2);
            if (!tight) return 1;
            double other[BATCH * M * N];
            int rc = ozaki_amx_dgemm_batched(tight, BATCH, M, N, K, Ab, Bb, other, s, &cfg, NULL);
            ozaki_amx_plan_destroy(tight);
            if (rc || memcmp(other, Cb, sizeof(other))) return 1;
            for (int b = 0; b < BATCH; ++b) {
                if (ozaki_ref_dgemm(M, N, K, Ab + (size_t)b * M * K, Bb + (size_t)b * K * N, ref, s)) return 1;
                for (int i = 0; i < M * N; ++i) {
                    double got = Cb[(size_t)b * M * N + i];
                    if (f64_bits(got) != f64_bits(ref[i])) {
                        fprintf(stderr, "FAIL high-s batched s=%d batch=%d idx=%d got=%a ref=%a\n", s, b, i, got, ref[i]);
                        return 1;
                    }
                }
            }
            printf("WS1_BATCH s=%d batch=%d shape=%dx%dx%d outputs=%d bit_diffs=0\n", s, BATCH, M, N, K, BATCH * M * N);
        }
    }

    /* Accuracy vs 80-bit x87 long double & MKL on 256x256x512 across distributions */
    {
        const int M = 256, N = 256, K = 512;
        double *A = (double *)malloc((size_t)M * (size_t)K * sizeof(double));
        double *B = (double *)malloc((size_t)K * (size_t)N * sizeof(double));
        double *C_oz14 = (double *)malloc((size_t)M * (size_t)N * sizeof(double));
        double *C_oz16 = (double *)malloc((size_t)M * (size_t)N * sizeof(double));
        double *C_mkl = (double *)malloc((size_t)M * (size_t)N * sizeof(double));
        ozaki_amx_config_t cfg = ozaki_amx_default_config();
        mkl_set_dynamic(0);
        mkl_set_num_threads(4);

        const int dists[3] = {0, 1, 2};
        const char *dnames[3] = {"uniform", "phi=1.0", "phi=3.0"};
        for (int di = 0; di < 3; ++di) {
            fill_matrix(M, K, A, dists[di], 9001ULL + (uint64_t)di);
            fill_matrix(K, N, B, dists[di], 9501ULL + (uint64_t)di);
            if (ozaki_amx_dgemm(p4, M, N, K, A, K, B, N, C_oz14, N, 14, &cfg, NULL) != 0) return 1;
            if (ozaki_amx_dgemm(p4, M, N, K, A, K, B, N, C_oz16, N, 16, &cfg, NULL) != 0) return 1;
            cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, M, N, K, 1.0, A, K, B, N, 0.0, C_mkl, N);

            double num14 = 0, num16 = 0, num_mkl = 0, denom = 0;
            uint64_t max_ulp16 = 0, max_ulp16_wc = 0, max_ulp_mkl = 0;
            double max_rel16 = 0.0;
            for (int i = 0; i < M; ++i) {
                for (int j = 0; j < N; ++j) {
                    long double acc = 0.0L, abs_acc = 0.0L;
                    for (int k = 0; k < K; ++k) {
                        long double a = (long double)A[i * K + k];
                        long double b = (long double)B[k * N + j];
                        acc += a * b;
                        abs_acc += fabsl(a * b);
                    }
                    double ref = (double)acc;
                    double ab = (double)abs_acc;
                    double d14 = C_oz14[i * N + j] - ref;
                    double d16 = C_oz16[i * N + j] - ref;
                    double dm  = C_mkl[i * N + j] - ref;
                    num14 += d14 * d14;
                    num16 += d16 * d16;
                    num_mkl += dm * dm;
                    denom += ab * ab;
                    double rel16 = (ab > 0.0) ? (fabs(d16) / ab) : 0.0;
                    if (rel16 > max_rel16) max_rel16 = rel16;
                    uint64_t u16 = ulp_diff_f64(C_oz16[i * N + j], ref);
                    uint64_t umkl = ulp_diff_f64(C_mkl[i * N + j], ref);
                    if (u16 > max_ulp16) max_ulp16 = u16;
                    if (umkl > max_ulp_mkl) max_ulp_mkl = umkl;
                    if (ref != 0.0 && (ab / fabs(ref)) <= 32.0 && u16 > max_ulp16_wc) {
                        max_ulp16_wc = u16;
                    }
                }
            }
            double e14 = sqrt(num14 / denom), e16 = sqrt(num16 / denom), emkl = sqrt(num_mkl / denom);
            printf("      256x256x512 %-8s: E_norm s14=%.2e, s16=%.2e (max_rel=%.2e, wc_ulp=%llu, raw_ulp=%llu), MKL=%.2e (raw_ulp=%llu)\n",
                   dnames[di], e14, e16, max_rel16,
                   (unsigned long long)max_ulp16_wc, (unsigned long long)max_ulp16,
                   emkl, (unsigned long long)max_ulp_mkl);
            if (di == 0 && (e16 >= 1e-17 || e16 >= emkl || max_rel16 >= 1e-16 || max_ulp16_wc > 1ULL)) {
                fprintf(stderr, "FAIL: uniform s=16 accuracy gate failed (E_norm=%.2e, MKL=%.2e, max_rel=%.2e, wc_ulp=%llu)\n",
                        e16, emkl, max_rel16, (unsigned long long)max_ulp16_wc);
                return 1;
            }
        }

        /* Non-finite input guard test */
        A[0] = NAN;
        C_oz16[0] = 42.0;
        if (ozaki_amx_dgemm(p4, M, N, K, A, K, B, N, C_oz16, N, 16, &cfg, NULL) != -1 || C_oz16[0] != 42.0) {
            fprintf(stderr, "FAIL: non-finite guard did not preserve C or return -1\n");
            return 1;
        }
        free(A); free(B); free(C_oz14); free(C_oz16); free(C_mkl);
    }

    ozaki_amx_plan_destroy(p1);
    ozaki_amx_plan_destroy(p2);
    ozaki_amx_plan_destroy(p4);
    printf("      PASS: End-to-end 1T==2T==4T, batched==single, Ref-B 0 bit diffs & non-finite guard PASS!\n");
    return 0;
}

int main(void) {
    if (ozaki_amx_request_perm() != 0) {
        fprintf(stderr, "ERROR: AMX permission failed\n");
        return 1;
    }
    if (test_inverse_rounding() != 0) return 1;
    if (test_encode_pack() != 0) return 1;
    if (test_amx_mod_epilogue() != 0) return 1;
    if (test_crt_exact_extent() != 0) return 1;
    if (test_ifma_crt() != 0) return 1;
    if (test_macro_tile_alignment() != 0) return 1;
    if (test_e2e_ozaki() != 0) return 1;
    printf("\nALL TESTS PASSED (0 bit diffs / 0 ULP CRT).\n");
    return 0;
}
