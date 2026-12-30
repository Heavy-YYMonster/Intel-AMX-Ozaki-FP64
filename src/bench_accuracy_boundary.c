#define _GNU_SOURCE
#pragma STDC FP_CONTRACT OFF

/*
 * Phase 2B: Reviewer-Grade Ozaki-II s=16 Accuracy Boundary Audit
 *
 * Evaluates exact accuracy of:
 *   - Intel oneMKL DGEMM (CblasRowMajor)
 *   - Production AMX Ozaki-II: s=14 (ref), s=15, s=16 (PRIMARY), s=0 (adaptive)
 *   - Extended-moduli exact Ozaki-II: s=18 (log2(M/2)=139.20b) & s=20 (154.02b)
 *     (cross-checked at s=16 against production AMX for 0 bit diffs!)
 * against exact quad-precision (__float128, 113-bit significand ~34 decimal digits)
 * ground truth, plus optional JSON sample export for Python fractions.Fraction Ref-A.
 *
 * Matrix distributions (matching src/test_ozaki_amx.c reference tests):
 *   - uniform: x ~ U(-1, 1) using deterministic splitmix64 PRNG
 *   - phi > 0: x = (U(-1, 1) * 0.5) * exp(phi * N(0, 1)),
 *              where N(0, 1) = sqrt(-2 * ln(u1)) * cos(2*pi * u2) (Box-Muller)
 */

#include "ozaki_amx.h"

#include <ctype.h>
#include <math.h>
#include <mkl.h>
#include <pthread.h>
#include <sched.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

/* ============================================================================
 * 1. Deterministic PRNG & Distributions (Exact Match to test_ozaki_amx.c)
 * ============================================================================ */

static inline uint64_t splitmix64_next(uint64_t *state) {
    uint64_t z = (*state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static inline double rand_uniform_f64(uint64_t *state) {
    return ((double)(splitmix64_next(state) >> 11) * (1.0 / 9007199254740992.0)) * 2.0 - 1.0;
}

static inline double rand_randn_f64(uint64_t *state) {
    double u1 = ((double)(splitmix64_next(state) >> 11) + 1.0) / 9007199254740993.0;
    double u2 = ((double)(splitmix64_next(state) >> 11)) / 9007199254740992.0;
    return sqrt(-2.0 * log(u1)) * cos(6.28318530717958647692 * u2);
}

static void fill_matrix_dist(int rows, int cols, double *M, double phi, uint64_t seed) {
    uint64_t state = seed;
    size_t tot = (size_t)rows * (size_t)cols;
    if (phi <= 0.0) {
        for (size_t i = 0; i < tot; ++i) {
            M[i] = rand_uniform_f64(&state);
        }
    } else {
        for (size_t i = 0; i < tot; ++i) {
            double u = rand_uniform_f64(&state);
            double g = rand_randn_f64(&state);
            M[i] = (u * 0.5) * exp(phi * g);
        }
    }
}

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static inline uint64_t f64_bits(double x) {
    uint64_t u = 0;
    memcpy(&u, &x, sizeof(u));
    return u;
}

static uint64_t ulp_diff_f64(double a, double b) {
    if (isnan(a) || isnan(b)) return UINT64_MAX;
    if (a == b) return 0ULL;
    uint64_t ua = f64_bits(a), ub = f64_bits(b);
    uint64_t oa = (ua & (1ULL << 63))
        ? (0x8000000000000000ULL - (ua & 0x7FFFFFFFFFFFFFFFULL))
        : (0x8000000000000000ULL + ua);
    uint64_t ob = (ub & (1ULL << 63))
        ? (0x8000000000000000ULL - (ub & 0x7FFFFFFFFFFFFFFFULL))
        : (0x8000000000000000ULL + ub);
    return (oa > ob) ? (oa - ob) : (ob - oa);
}

static size_t count_bit_diffs(const double *a, const double *b, size_t n) {
    size_t d = 0;
    for (size_t i = 0; i < n; ++i) {
        if (f64_bits(a[i]) != f64_bits(b[i])) d++;
    }
    return d;
}

static double *alloc64_f64(size_t n) {
    size_t bytes = n * sizeof(double);
    if (bytes == 0) bytes = 64;
    size_t r = ((bytes + 63u) / 64u) * 64u;
    double *p = (double *)aligned_alloc(64u, r);
    if (p) memset(p, 0, r);
    return p;
}

/* ============================================================================
 * 2. Parallel __float128 Exact Ground Truth (Zero -lquadmath Dependency)
 * ============================================================================ */

#if defined(__SIZEOF_FLOAT128__) || defined(__FLOAT128__)
typedef __float128 oz_quad_t;
#define OZ_QUAD_DESC "__float128 (IEEE-754 binary128, 113-bit significand ~34 dec digits)"
#else
typedef long double oz_quad_t;
#define OZ_QUAD_DESC "long double (80-bit extended fallback)"
#endif

static inline oz_quad_t qabs128(oz_quad_t x) {
    return (x < (oz_quad_t)0.0) ? -x : x;
}

typedef struct {
    int M, N, K;
    int r0, r1;
    const double *A;
    const double *B;
    oz_quad_t *C_exact;
    double *C_ref_f64;
    double *C_ab_f64;
} f128_job_t;

static void *f128_worker(void *raw) {
    f128_job_t *j = (f128_job_t *)raw;
    const int N = j->N;
    const int K = j->K;
    for (int i = j->r0; i < j->r1; ++i) {
        const double *arow = j->A + (size_t)i * (size_t)K;
        for (int col = 0; col < N; ++col) {
            oz_quad_t acc = (oz_quad_t)0.0;
            oz_quad_t abs_acc = (oz_quad_t)0.0;
            for (int k = 0; k < K; ++k) {
                oz_quad_t p = (oz_quad_t)arow[k] * (oz_quad_t)j->B[(size_t)k * (size_t)N + (size_t)col];
                acc += p;
                abs_acc += qabs128(p);
            }
            size_t idx = (size_t)i * (size_t)N + (size_t)col;
            j->C_exact[idx] = acc;
            j->C_ref_f64[idx] = (double)acc;
            j->C_ab_f64[idx] = (double)abs_acc;
        }
    }
    return NULL;
}

static void compute_f128_reference_mt(int nthreads, int M, int N, int K,
                                      const double *A, const double *B,
                                      oz_quad_t *C_exact, double *C_ref_f64, double *C_ab_f64) {
    if (nthreads < 1) nthreads = 1;
    if (nthreads > M) nthreads = M;
    if (nthreads > 64) nthreads = 64;

    pthread_t th[64];
    f128_job_t jobs[64];
    int base = M / nthreads;
    int rem = M % nthreads;
    int cur = 0;
    for (int t = 0; t < nthreads; ++t) {
        int take = base + (t < rem ? 1 : 0);
        jobs[t].M = M; jobs[t].N = N; jobs[t].K = K;
        jobs[t].r0 = cur; jobs[t].r1 = cur + take;
        jobs[t].A = A; jobs[t].B = B;
        jobs[t].C_exact = C_exact;
        jobs[t].C_ref_f64 = C_ref_f64;
        jobs[t].C_ab_f64 = C_ab_f64;
        cur += take;
        if (t > 0) pthread_create(&th[t], NULL, f128_worker, &jobs[t]);
    }
    f128_worker(&jobs[0]);
    for (int t = 1; t < nthreads; ++t) pthread_join(th[t], NULL);
}

/* ============================================================================
 * 3. Self-Contained Exact Multi-Limb Ozaki-II Evaluator (s up to 20)
 *    Uses exact same kStandardModuli[0..15] + {181, 179, 173, 167} (pairwise
 *    coprime primes < 256), exact ozaki_ref_fast_shift & ozaki_ref_encode_elem_f64,
 *    and exact base-2^16 multi-limb CRT with IEEE-754 round-to-nearest-even.
 * ============================================================================ */

#define EXT_MAX_MODULI 20
#define EXT_MAX_LIMBS  20

static const uint16_t kExtModuli[EXT_MAX_MODULI] = {
    256, 255, 253, 251, 247, 239, 233, 229,
    227, 223, 217, 211, 199, 197, 193, 191,
    181, 179, 173, 167
};

typedef struct {
    int s;
    uint16_t m[EXT_MAX_MODULI];
    uint16_t y_inv[EXT_MAX_MODULI];
    uint16_t M_limbs[EXT_MAX_LIMBS];
    int M_nlimbs;
    uint16_t M_half_limbs[EXT_MAX_LIMBS];
    int M_half_nlimbs;
    uint16_t Mi_yi_limbs[EXT_MAX_MODULI][EXT_MAX_LIMBS];
    int Mi_yi_nlimbs[EXT_MAX_MODULI];
    double log2_M;
    double log2_budget;
} ext_moduli_t;

static uint32_t ext_modinv_u32(uint32_t a, uint32_t m) {
    int64_t t = 0, newt = 1;
    int64_t r = (int64_t)m, newr = (int64_t)(a % m);
    while (newr != 0) {
        int64_t q = r / newr;
        int64_t tmp_t = t - q * newt;
        t = newt;
        newt = tmp_t;
        int64_t tmp_r = r - q * newr;
        r = newr;
        newr = tmp_r;
    }
    if (r != 1) return 0U;
    if (t < 0) t += (int64_t)m;
    return (uint32_t)t;
}

static int ext_trim(const uint16_t *a, int n) {
    while (n > 0 && a[n - 1] == 0U) n--;
    return n;
}

static int ext_cmp(const uint16_t *a, int na, const uint16_t *b, int nb) {
    na = ext_trim(a, na);
    nb = ext_trim(b, nb);
    if (na != nb) return (na < nb) ? -1 : 1;
    for (int i = na - 1; i >= 0; --i) {
        if (a[i] != b[i]) return (a[i] < b[i]) ? -1 : 1;
    }
    return 0;
}

static void ext_add(const uint16_t *a, int na, const uint16_t *b, int nb, uint16_t *out, int *nout) {
    int maxn = (na > nb) ? na : nb;
    uint32_t carry = 0U;
    uint16_t tmp[EXT_MAX_LIMBS];
    int k = 0;
    for (; k < maxn && k < EXT_MAX_LIMBS; ++k) {
        uint32_t av = (k < na) ? (uint32_t)a[k] : 0U;
        uint32_t bv = (k < nb) ? (uint32_t)b[k] : 0U;
        uint32_t sum = av + bv + carry;
        tmp[k] = (uint16_t)(sum & 0xFFFFU);
        carry = sum >> 16;
    }
    if (carry != 0U && k < EXT_MAX_LIMBS) tmp[k++] = (uint16_t)carry;
    int used = ext_trim(tmp, k);
    for (int i = 0; i < used; ++i) out[i] = tmp[i];
    *nout = used;
}

static void ext_sub(const uint16_t *a, int na, const uint16_t *b, int nb, uint16_t *out, int *nout) {
    uint32_t borrow = 0U;
    uint16_t tmp[EXT_MAX_LIMBS];
    int limit = (na < EXT_MAX_LIMBS) ? na : EXT_MAX_LIMBS;
    for (int k = 0; k < limit; ++k) {
        uint32_t av = (uint32_t)a[k];
        uint32_t bv = (k < nb) ? (uint32_t)b[k] : 0U;
        uint32_t sub = bv + borrow;
        if (av >= sub) {
            tmp[k] = (uint16_t)(av - sub);
            borrow = 0U;
        } else {
            tmp[k] = (uint16_t)((av + 0x10000U) - sub);
            borrow = 1U;
        }
    }
    int used = ext_trim(tmp, limit);
    for (int i = 0; i < used; ++i) out[i] = tmp[i];
    *nout = used;
}

static void ext_mul_u16(const uint16_t *a, int na, uint16_t k, uint16_t *out, int *nout) {
    if (na == 0 || k == 0U) { *nout = 0; return; }
    uint16_t tmp[EXT_MAX_LIMBS];
    uint32_t carry = 0U;
    int i = 0;
    for (; i < na && i < EXT_MAX_LIMBS; ++i) {
        uint32_t prod = (uint32_t)a[i] * (uint32_t)k + carry;
        tmp[i] = (uint16_t)(prod & 0xFFFFU);
        carry = prod >> 16;
    }
    if (carry != 0U && i < EXT_MAX_LIMBS) tmp[i++] = (uint16_t)carry;
    int used = ext_trim(tmp, i);
    for (int j = 0; j < used; ++j) out[j] = tmp[j];
    *nout = used;
}

static void ext_divmod_u16(const uint16_t *a, int na, uint16_t d, uint16_t *q, int *nq, uint16_t *rem_out) {
    uint16_t tmp[EXT_MAX_LIMBS];
    uint32_t rem = 0U;
    for (int i = na - 1; i >= 0; --i) {
        uint32_t cur = (rem << 16) | (uint32_t)a[i];
        tmp[i] = (uint16_t)(cur / d);
        rem = cur % d;
    }
    int used = ext_trim(tmp, na);
    if (q && nq) {
        for (int i = 0; i < used; ++i) q[i] = tmp[i];
        *nq = used;
    }
    if (rem_out) *rem_out = (uint16_t)rem;
}

static double ext_limbs_to_approx_f64(const uint16_t *limbs, int n) {
    if (n <= 0) return 0.0;
    int start = (n > 5) ? (n - 5) : 0;
    double v = 0.0;
    for (int i = n - 1; i >= start; --i) v = v * 65536.0 + (double)limbs[i];
    return ldexp(v, start * 16);
}

static int ext_init_moduli(int s, ext_moduli_t *out) {
    if (!out || s < 2 || s > EXT_MAX_MODULI) return -1;
    memset(out, 0, sizeof(*out));
    out->s = s;
    out->M_limbs[0] = 1U;
    out->M_nlimbs = 1;
    out->log2_M = 0.0;
    for (int i = 0; i < s; ++i) {
        uint16_t mi = kExtModuli[i];
        out->m[i] = mi;
        ext_mul_u16(out->M_limbs, out->M_nlimbs, mi, out->M_limbs, &out->M_nlimbs);
        out->log2_M += log2((double)mi);
    }
    uint16_t half_rem = 0;
    ext_divmod_u16(out->M_limbs, out->M_nlimbs, 2U, out->M_half_limbs, &out->M_half_nlimbs, &half_rem);
    double m_half_approx = ext_limbs_to_approx_f64(out->M_half_limbs, out->M_half_nlimbs);
    out->log2_budget = (m_half_approx >= 1.0) ? log2(m_half_approx * (1.0 - 1e-9)) : -INFINITY;

    for (int i = 0; i < s; ++i) {
        uint16_t Mi_limbs[EXT_MAX_LIMBS];
        int Mi_nlimbs = 0;
        uint16_t check_rem = 0, Mi_mod_mi = 0;
        ext_divmod_u16(out->M_limbs, out->M_nlimbs, out->m[i], Mi_limbs, &Mi_nlimbs, &check_rem);
        if (check_rem != 0U) return -2;
        ext_divmod_u16(Mi_limbs, Mi_nlimbs, out->m[i], NULL, NULL, &Mi_mod_mi);
        uint32_t yi = ext_modinv_u32(Mi_mod_mi, out->m[i]);
        if (yi == 0U) return -3;
        out->y_inv[i] = (uint16_t)yi;
        ext_mul_u16(Mi_limbs, Mi_nlimbs, (uint16_t)yi, out->Mi_yi_limbs[i], &out->Mi_yi_nlimbs[i]);
    }
    return 0;
}

static double ext_pack_f64_bits(int sign, int exp_unbiased, uint64_t sig53) {
    uint64_t sbit = ((uint64_t)(sign & 1)) << 63;
    uint64_t bits = 0ULL;
    if (exp_unbiased >= 1024) {
        bits = sbit | (0x7FFULL << 52);
    } else if (sig53 == 0ULL) {
        bits = sbit;
    } else if (exp_unbiased == -1022 && (sig53 >> 52) == 0ULL) {
        bits = sbit | (sig53 & ((1ULL << 52) - 1ULL));
    } else {
        uint64_t bexp = (uint64_t)(exp_unbiased + 1023);
        bits = sbit | (bexp << 52) | (sig53 & ((1ULL << 52) - 1ULL));
    }
    double out = 0.0;
    memcpy(&out, &bits, sizeof(out));
    return out;
}

static inline uint32_t ext_get_bit(const uint16_t *limbs, int nlimbs, int bit_idx) {
    if (bit_idx < 0) return 0U;
    int li = bit_idx >> 4;
    if (li >= nlimbs) return 0U;
    return ((uint32_t)limbs[li] >> (bit_idx & 15)) & 1U;
}

static uint32_t ext_any_low_bit(const uint16_t *limbs, int nlimbs, int hi_bit) {
    if (hi_bit < 0) return 0U;
    int full_limbs = (hi_bit + 1) >> 4;
    int rem_bits = (hi_bit + 1) & 15;
    int limit = (full_limbs < nlimbs) ? full_limbs : nlimbs;
    for (int i = 0; i < limit; ++i) {
        if (limbs[i] != 0U) return 1U;
    }
    if (rem_bits > 0 && full_limbs < nlimbs) {
        uint16_t mask = (uint16_t)((1U << rem_bits) - 1U);
        if ((limbs[full_limbs] & mask) != 0U) return 1U;
    }
    return 0U;
}

static uint64_t ext_extract_bits(const uint16_t *limbs, int nlimbs, int lo_bit, int hi_bit) {
    uint64_t out = 0ULL;
    for (int b = hi_bit; b >= lo_bit; --b) {
        out = (out << 1) | (uint64_t)ext_get_bit(limbs, nlimbs, b);
    }
    return out;
}

static double ext_limbs_to_f64_rne(int sign, const uint16_t *limbs, int nlimbs, int64_t exp2_scale) {
    if (!limbs || nlimbs <= 0) return ext_pack_f64_bits(0, 0, 0ULL);
    int top = nlimbs - 1;
    while (top >= 0 && limbs[top] == 0U) top--;
    if (top < 0) return ext_pack_f64_bits(0, 0, 0ULL);

    int sbit = sign & 1;
    int top_bit = 31 - __builtin_clz((uint32_t)limbs[top]);
    int64_t msb_bit64 = (int64_t)top * 16 + (int64_t)top_bit;
    int msb_bit = (int)msb_bit64;
    int64_t E = msb_bit64 + exp2_scale;

    if (E >= 1024) return ext_pack_f64_bits(sbit, 1024, 0ULL);

    if (E >= -1022) {
        int rshift = msb_bit - 52;
        uint64_t sig53 = 0ULL;
        if (rshift <= 0) {
            sig53 = ext_extract_bits(limbs, top + 1, 0, msb_bit) << (-rshift);
        } else {
            sig53 = ext_extract_bits(limbs, top + 1, rshift, msb_bit);
            uint32_t guard = ext_get_bit(limbs, top + 1, rshift - 1);
            uint32_t sticky = ext_any_low_bit(limbs, top + 1, rshift - 2);
            if (guard && (sticky || (sig53 & 1ULL))) {
                sig53++;
                if (sig53 == (1ULL << 53)) {
                    sig53 >>= 1;
                    E++;
                }
            }
        }
        return ext_pack_f64_bits(sbit, (int)E, sig53);
    }

    int64_t rshift64 = (int64_t)(-1074) - exp2_scale;
    if (rshift64 > msb_bit64 + 1) return ext_pack_f64_bits(sbit, 0, 0ULL);
    if (rshift64 == msb_bit64 + 1) {
        uint32_t sticky = ext_any_low_bit(limbs, top + 1, msb_bit - 1);
        return sticky ? ext_pack_f64_bits(sbit, -1022, 1ULL) : ext_pack_f64_bits(sbit, 0, 0ULL);
    }
    int rshift = (int)rshift64;
    uint64_t sig = 0ULL;
    if (rshift <= 0) {
        sig = ext_extract_bits(limbs, top + 1, 0, msb_bit) << (-rshift);
    } else {
        sig = ext_extract_bits(limbs, top + 1, rshift, msb_bit);
        uint32_t guard = ext_get_bit(limbs, top + 1, rshift - 1);
        uint32_t sticky = ext_any_low_bit(limbs, top + 1, rshift - 2);
        if (guard && (sticky || (sig & 1ULL))) sig++;
    }
    return ext_pack_f64_bits(sbit, -1022, sig);
}

static double ext_crt_exact(const ext_moduli_t *tbl, const uint8_t *res, int shift_scale) {
    uint16_t Y[EXT_MAX_LIMBS];
    int nY = 0;
    memset(Y, 0, sizeof(Y));

    for (int t = 0; t < tbl->s; ++t) {
        if (res[t] == 0U) continue;
        uint16_t term[EXT_MAX_LIMBS];
        int nterm = 0;
        ext_mul_u16(tbl->Mi_yi_limbs[t], tbl->Mi_yi_nlimbs[t], (uint16_t)res[t], term, &nterm);
        ext_add(Y, nY, term, nterm, Y, &nY);
    }

    uint16_t multM[20][EXT_MAX_LIMBS];
    int nMult[20];
    memcpy(multM[0], tbl->M_limbs, (size_t)tbl->M_nlimbs * sizeof(uint16_t));
    nMult[0] = tbl->M_nlimbs;
    int top_b = 0;
    while (top_b < 19 && ext_cmp(multM[top_b], nMult[top_b], Y, nY) < 0) {
        ext_add(multM[top_b], nMult[top_b], multM[top_b], nMult[top_b],
                multM[top_b + 1], &nMult[top_b + 1]);
        top_b++;
    }
    for (int b = top_b; b >= 0; --b) {
        if (ext_cmp(Y, nY, multM[b], nMult[b]) >= 0) {
            ext_sub(Y, nY, multM[b], nMult[b], Y, &nY);
        }
    }

    int sign = 0;
    uint16_t mag[EXT_MAX_LIMBS];
    int nmag = 0;
    if (ext_cmp(Y, nY, tbl->M_half_limbs, tbl->M_half_nlimbs) > 0) {
        sign = 1;
        ext_sub(tbl->M_limbs, tbl->M_nlimbs, Y, nY, mag, &nmag);
    } else {
        sign = 0;
        nmag = nY;
        for (int i = 0; i < nY; ++i) mag[i] = Y[i];
    }
    return ext_limbs_to_f64_rne(sign, mag, nmag, (int64_t)shift_scale);
}

typedef struct {
    int phase; /* 0=encode A, 1=encode B, 2=gemm+crt */
    int M, N, K;
    int idx0, idx1;
    const ext_moduli_t *tbl;
    const double *A;
    const double *B;
    int32_t *mu;
    int32_t *nu;
    int8_t *A_mod;
    int8_t *B_mod;
    double *C;
} ext_job_t;

static void *ext_worker(void *raw) {
    ext_job_t *job = (ext_job_t *)raw;
    const ext_moduli_t *tbl = job->tbl;
    const int s = tbl->s;
    const int M = job->M, N = job->N, K = job->K;

    if (job->phase == 0) {
        for (int i = job->idx0; i < job->idx1; ++i) {
            int32_t mui = ozaki_ref_fast_shift(K, job->A + (size_t)i * (size_t)K, 1u, tbl->log2_budget);
            job->mu[i] = mui;
            for (int k = 0; k < K; ++k) {
                int8_t enc[EXT_MAX_MODULI];
                ozaki_ref_encode_elem_f64(job->A[(size_t)i * (size_t)K + (size_t)k], mui, s, tbl->m, enc);
                for (int t = 0; t < s; ++t) {
                    job->A_mod[((size_t)t * (size_t)M + (size_t)i) * (size_t)K + (size_t)k] = enc[t];
                }
            }
        }
    } else if (job->phase == 1) {
        for (int j = job->idx0; j < job->idx1; ++j) {
            int32_t nuj = ozaki_ref_fast_shift(K, job->B + (size_t)j, (size_t)N, tbl->log2_budget);
            job->nu[j] = nuj;
            for (int k = 0; k < K; ++k) {
                int8_t enc[EXT_MAX_MODULI];
                ozaki_ref_encode_elem_f64(job->B[(size_t)k * (size_t)N + (size_t)j], nuj, s, tbl->m, enc);
                for (int t = 0; t < s; ++t) {
                    job->B_mod[((size_t)t * (size_t)N + (size_t)j) * (size_t)K + (size_t)k] = enc[t];
                }
            }
        }
    } else {
        for (int i = job->idx0; i < job->idx1; ++i) {
            for (int j = 0; j < N; ++j) {
                uint8_t res[EXT_MAX_MODULI];
                for (int t = 0; t < s; ++t) {
                    const int8_t *ap = job->A_mod + ((size_t)t * (size_t)M + (size_t)i) * (size_t)K;
                    const int8_t *bp = job->B_mod + ((size_t)t * (size_t)N + (size_t)j) * (size_t)K;
                    int64_t acc = 0;
                    for (int k0 = 0; k0 < K; k0 += 65536) {
                        int k1 = (k0 + 65536 < K) ? (k0 + 65536) : K;
                        int32_t sub = 0;
                        for (int k = k0; k < k1; ++k) {
                            sub += (int32_t)ap[k] * (int32_t)bp[k];
                        }
                        acc += (int64_t)sub;
                    }
                    int64_t m = (int64_t)tbl->m[t];
                    int64_t r = acc % m;
                    if (r < 0) r += m;
                    res[t] = (uint8_t)r;
                }
                job->C[(size_t)i * (size_t)N + (size_t)j] =
                    ext_crt_exact(tbl, res, -(job->mu[i] + job->nu[j]));
            }
        }
    }
    return NULL;
}

static void run_ext_phase(int nthreads, int total, ext_job_t *base_job) {
    if (nthreads < 1) nthreads = 1;
    if (nthreads > total) nthreads = total;
    if (nthreads > 64) nthreads = 64;
    pthread_t th[64];
    ext_job_t jobs[64];
    int chunk = total / nthreads;
    int rem = total % nthreads;
    int cur = 0;
    for (int t = 0; t < nthreads; ++t) {
        int take = chunk + (t < rem ? 1 : 0);
        jobs[t] = *base_job;
        jobs[t].idx0 = cur;
        jobs[t].idx1 = cur + take;
        cur += take;
        if (t > 0) pthread_create(&th[t], NULL, ext_worker, &jobs[t]);
    }
    ext_worker(&jobs[0]);
    for (int t = 1; t < nthreads; ++t) pthread_join(th[t], NULL);
}

static int ozaki_ext_dgemm_mt(int nthreads, int M, int N, int K,
                              const double *A, const double *B, double *C, int s) {
    ext_moduli_t tbl;
    if (ext_init_moduli(s, &tbl) != 0) return -1;

    int32_t *mu = (int32_t *)malloc((size_t)M * sizeof(int32_t));
    int32_t *nu = (int32_t *)malloc((size_t)N * sizeof(int32_t));
    int8_t *A_mod = (int8_t *)malloc((size_t)s * (size_t)M * (size_t)K);
    int8_t *B_mod = (int8_t *)malloc((size_t)s * (size_t)N * (size_t)K);
    if (!mu || !nu || !A_mod || !B_mod) {
        free(mu); free(nu); free(A_mod); free(B_mod);
        return -2;
    }

    ext_job_t j = {0, M, N, K, 0, 0, &tbl, A, B, mu, nu, A_mod, B_mod, C};
    j.phase = 0; run_ext_phase(nthreads, M, &j);
    j.phase = 1; run_ext_phase(nthreads, N, &j);
    j.phase = 2; run_ext_phase(nthreads, M, &j);

    free(mu); free(nu); free(A_mod); free(B_mod);
    return 0;
}

/* ============================================================================
 * 4. Error Statistics Evaluator
 * ============================================================================ */

typedef struct {
    double frob_rel_err; /* ||C - C_f128||_F / ||C_f128||_F */
    double e_norm_ab;    /* ||C - C_f128||_F / |||A||B|||_F */
    double max_rel_ab;   /* max |C_ij - C_f128_ij| / (|A||B|)_ij */
    uint64_t max_ulp;    /* max ULP vs (double)C_f128 across all M*N entries */
    uint64_t max_ulp_wc; /* max ULP over well-conditioned entries (kappa <= 32) */
    double mean_ulp;     /* mean ULP vs (double)C_f128 across all M*N entries */
    int n_wc;
    int n_nonfinite;
} acc_metrics_t;

static acc_metrics_t eval_metrics(size_t n, const double *C,
                                  const oz_quad_t *C_exact,
                                  const double *C_ref_f64,
                                  const double *C_ab_f64) {
    acc_metrics_t m;
    memset(&m, 0, sizeof(m));

    oz_quad_t esq = (oz_quad_t)0.0;
    oz_quad_t rsq = (oz_quad_t)0.0;
    oz_quad_t absq = (oz_quad_t)0.0;
    double ulp_sum = 0.0;

    for (size_t idx = 0; idx < n; ++idx) {
        double got = C[idx];
        double ref = C_ref_f64[idx];
        double ab  = C_ab_f64[idx];
        oz_quad_t ex = C_exact[idx];

        if (!isfinite(got)) {
            m.n_nonfinite++;
            m.max_ulp = UINT64_MAX;
            continue;
        }
        oz_quad_t d = (oz_quad_t)got - ex;
        esq += d * d;
        rsq += ex * ex;
        oz_quad_t abq = (oz_quad_t)ab;
        absq += abq * abq;

        double rel_ab = (ab > 0.0) ? (double)(qabs128(d) / abq) : (double)qabs128(d);
        if (rel_ab > m.max_rel_ab) m.max_rel_ab = rel_ab;

        uint64_t u = ulp_diff_f64(got, ref);
        if (u > m.max_ulp) m.max_ulp = u;
        ulp_sum += (double)u;
        if (ref != 0.0 && (ab / fabs(ref)) <= 32.0) {
            m.n_wc++;
            if (u > m.max_ulp_wc) m.max_ulp_wc = u;
        }
    }

    m.frob_rel_err = (rsq > (oz_quad_t)0.0)  ? sqrt((double)(esq / rsq))  : sqrt((double)esq);
    m.e_norm_ab    = (absq > (oz_quad_t)0.0) ? sqrt((double)(esq / absq)) : sqrt((double)esq);
    m.mean_ulp     = (n > 0) ? (ulp_sum / (double)n) : 0.0;
    return m;
}

/* ============================================================================
 * 5. JSON Sample Dumper for Python scripts/verify_fraction.py
 * ============================================================================ */

static void dump_sample_group(FILE *fp, int *first_group,
                              const char *dist_name, double phi,
                              int M, int N, int K,
                              uint64_t seed_a, uint64_t seed_b,
                              const double *A, const double *B,
                              const double *C_mkl, const double *C_s14,
                              const double *C_s15, const double *C_s16,
                              const double *C_s18, const double *C_s20,
                              const double *C_ref_f64) {
    if (!fp) return;
    if (!*first_group) fprintf(fp, ",\n");
    *first_group = 0;

    /* 8x8 deterministic grid of 64 sampled entries */
    int rows[8], cols[8];
    int step_r = (M >= 8) ? (M / 8) : 1;
    int step_c = (N >= 8) ? (N / 8) : 1;
    for (int g = 0; g < 8; ++g) {
        int r = g * step_r + 3;
        if (r >= M) r = M - 1;
        rows[g] = r;
        int c = g * step_c + 5;
        if (c >= N) c = N - 1;
        cols[g] = c;
    }

    fprintf(fp, "    {\n");
    fprintf(fp, "      \"dist\": \"%s\", \"phi\": %.2f,\n", dist_name, phi);
    fprintf(fp, "      \"M\": %d, \"N\": %d, \"K\": %d,\n", M, N, K);
    fprintf(fp, "      \"seed_a\": %llu, \"seed_b\": %llu,\n",
            (unsigned long long)seed_a, (unsigned long long)seed_b);

    /* For phi > 0, dump exact IEEE-754 hex inputs for sampled rows/cols so Python
     * fractions.Fraction uses bit-identical inputs with zero C-vs-Python libm drift. */
    if (phi > 0.0) {
        fprintf(fp, "      \"a_rows_hex\": {\n");
        for (int gi = 0; gi < 8; ++gi) {
            int r = rows[gi];
            fprintf(fp, "        \"%d\": [", r);
            for (int k = 0; k < K; ++k) {
                fprintf(fp, "%s\"%a\"", (k > 0) ? "," : "", A[(size_t)r * (size_t)K + (size_t)k]);
            }
            fprintf(fp, "]%s\n", (gi + 1 < 8) ? "," : "");
        }
        fprintf(fp, "      },\n");
        fprintf(fp, "      \"b_cols_hex\": {\n");
        for (int gj = 0; gj < 8; ++gj) {
            int c = cols[gj];
            fprintf(fp, "        \"%d\": [", c);
            for (int k = 0; k < K; ++k) {
                fprintf(fp, "%s\"%a\"", (k > 0) ? "," : "", B[(size_t)k * (size_t)N + (size_t)c]);
            }
            fprintf(fp, "]%s\n", (gj + 1 < 8) ? "," : "");
        }
        fprintf(fp, "      },\n");
    }

    fprintf(fp, "      \"samples\": [\n");
    int first_s = 1;
    for (int gi = 0; gi < 8; ++gi) {
        int r = rows[gi];
        for (int gj = 0; gj < 8; ++gj) {
            int c = cols[gj];
            size_t idx = (size_t)r * (size_t)N + (size_t)c;
            if (!first_s) fprintf(fp, ",\n");
            first_s = 0;
            fprintf(fp,
                    "        {\"i\": %d, \"j\": %d, "
                    "\"mkl_hex\": \"%a\", \"s14_hex\": \"%a\", \"s15_hex\": \"%a\", "
                    "\"s16_hex\": \"%a\", \"s18_hex\": \"%a\", \"s20_hex\": \"%a\", "
                    "\"f128_hex\": \"%a\"}",
                    r, c,
                    C_mkl[idx], C_s14[idx], C_s15[idx],
                    C_s16[idx], C_s18[idx], C_s20[idx],
                    C_ref_f64[idx]);
        }
    }
    fprintf(fp, "\n      ]\n    }");
}

static int parse_int_list(const char *s, int *out, int max_n) {
    int n = 0;
    const char *p = s;
    while (*p && n < max_n) {
        while (*p && (isspace((unsigned char)*p) || *p == ',')) ++p;
        if (!*p) break;
        char *end = NULL;
        long v = strtol(p, &end, 10);
        if (end == p) break;
        out[n++] = (int)v;
        p = end;
    }
    return n;
}

static int detect_affinity_cpus(int *cpus_out, int max_n) {
    cpu_set_t mask;
    CPU_ZERO(&mask);
    if (sched_getaffinity(0, sizeof(mask), &mask) != 0) {
        int lim = (max_n < 32) ? max_n : 32;
        for (int i = 0; i < lim; ++i) cpus_out[i] = i;
        return lim;
    }
    int n = 0;
    int scan = (CPU_SETSIZE < 256) ? CPU_SETSIZE : 256;
    for (int c = 0; c < scan && n < max_n; ++c) {
        if (CPU_ISSET(c, &mask)) cpus_out[n++] = c;
    }
    if (n == 0) {
        cpus_out[0] = 0;
        n = 1;
    }
    return n;
}

/* ============================================================================
 * 6. Main Accuracy Boundary Audit Driver
 * ============================================================================ */

int main(int argc, char **argv) {
    int M = 128;
    int N = 128;
    int K_list[16] = {256, 1024, 4096, 8192, 16384};
    int nK = 5;
    int req_threads = 16;
    const char *dump_samples_path = NULL;
    int sample_k = 1024;

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--m") == 0 && i + 1 < argc) {
            M = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--n") == 0 && i + 1 < argc) {
            N = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--k-list") == 0 && i + 1 < argc) {
            nK = parse_int_list(argv[++i], K_list, 16);
            if (nK <= 0) {
                fprintf(stderr, "ERROR: invalid --k-list\n");
                return 2;
            }
        } else if (strcmp(argv[i], "--threads") == 0 && i + 1 < argc) {
            req_threads = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--dump-samples") == 0 && i + 1 < argc) {
            dump_samples_path = argv[++i];
        } else if (strcmp(argv[i], "--sample-k") == 0 && i + 1 < argc) {
            sample_k = atoi(argv[++i]);
        } else {
            fprintf(stderr,
                    "Usage: %s [--m 128] [--n 128] [--k-list 256,1024,4096,8192,16384] "
                    "[--threads 16] [--dump-samples FILE] [--sample-k 1024]\n",
                    argv[0]);
            return 2;
        }
    }

    if (ozaki_amx_request_perm() != 0) {
        fprintf(stderr, "ERROR: AMX permission request failed\n");
        return 1;
    }

    /* Snapshot available CPUs BEFORE MKL/libiomp5 initializes */
    int avail_cpus[64];
    int n_avail = detect_affinity_cpus(avail_cpus, 64);
    int nt = req_threads;
    if (nt < 1) nt = 1;
    if (nt > n_avail) nt = n_avail;
    if (nt > 32) nt = 32; /* single-socket plan for M=N=128 */

    int max_K = 0;
    for (int i = 0; i < nK; ++i) {
        if (K_list[i] > max_K) max_K = K_list[i];
    }
    if (max_K < 256) max_K = 256;

    /* Create pinned Ozaki AMX plan BEFORE MKL touches thread affinity */
    ozaki_amx_plan_t *plan = ozaki_amx_plan_create_pinned(nt, avail_cpus, 1, M, N, max_K, 16);
    if (!plan) {
        fprintf(stderr, "ERROR: ozaki_amx_plan_create_pinned failed (nt=%d, %dx%dx%d)\n", nt, M, N, max_K);
        return 1;
    }

    mkl_set_dynamic(0);
    mkl_set_num_threads(nt);

    /* Print banner + exact distribution & moduli formulas */
    ext_moduli_t t14, t15, t16, t18, t20;
    ext_init_moduli(14, &t14);
    ext_init_moduli(15, &t15);
    ext_init_moduli(16, &t16);
    ext_init_moduli(18, &t18);
    ext_init_moduli(20, &t20);

    printf("# Phase 2B: Ozaki-II s=16 Accuracy Boundary Audit vs Exact Ground Truth\n");
    printf("# Reference Precision: %s\n", OZ_QUAD_DESC);
    printf("# Geometry: M=%d, N=%d, threads=%d (single-socket pinned plan)\n", M, N, nt);
    printf("# Distributions (exact match to src/test_ozaki_amx.c reference tests):\n");
    printf("#   uniform : x ~ U(-1, 1) via splitmix64 PRNG\n");
    printf("#   phi>0   : x = (U(-1, 1) * 0.5) * exp(phi * N(0, 1)), N(0,1)=sqrt(-2*ln(u1))*cos(2*pi*u2)\n");
    printf("# Moduli budgets log2(M/2): s=14 (%.2fb), s=15 (%.2fb), s=16 (%.2fb, PRIMARY), "
           "s=18 (%.2fb, +181,179), s=20 (%.2fb, +181,179,173,167)\n",
           t14.log2_M - 1.0, t15.log2_M - 1.0, t16.log2_M - 1.0, t18.log2_M - 1.0, t20.log2_M - 1.0);
    printf("# Metrics:\n");
    printf("#   frob_rel_err = ||C - C_f128||_F / ||C_f128||_F (exact forward relative error; FP64 rounding floor ~3.2e-17)\n");
    printf("#   e_norm_ab    = ||C - C_f128||_F / |||A||B|||_F (normwise backward-scaled error)\n");
    printf("#   max_rel_ab   = max_{i,j} |C_ij - C_f128_ij| / (|A||B|)_ij (componentwise relative error)\n");
    printf("#   max_ulp / mean_ulp / wc_ulp = ULP distance vs correctly-rounded (double)C_f128 (wc: kappa<=32)\n");
    printf("#   vs_mkl_ratio = frob_rel_err / mkl_frob_rel_err (< 1.0 => strictly more accurate than oneMKL)\n\n");
    fflush(stdout);

    double *A        = alloc64_f64((size_t)M * (size_t)max_K);
    double *B        = alloc64_f64((size_t)max_K * (size_t)N);
    double *C_mkl    = alloc64_f64((size_t)M * (size_t)N);
    double *C_s14    = alloc64_f64((size_t)M * (size_t)N);
    double *C_s15    = alloc64_f64((size_t)M * (size_t)N);
    double *C_s16    = alloc64_f64((size_t)M * (size_t)N);
    double *C_auto   = alloc64_f64((size_t)M * (size_t)N);
    double *C_s18    = alloc64_f64((size_t)M * (size_t)N);
    double *C_s20    = alloc64_f64((size_t)M * (size_t)N);
    double *C_s16ext = alloc64_f64((size_t)M * (size_t)N);
    double *C_ref64  = alloc64_f64((size_t)M * (size_t)N);
    double *C_ab64   = alloc64_f64((size_t)M * (size_t)N);
    oz_quad_t *C_f128 = (oz_quad_t *)aligned_alloc(64u, (((size_t)M * (size_t)N * sizeof(oz_quad_t) + 63u) / 64u) * 64u);

    if (!A || !B || !C_mkl || !C_s14 || !C_s15 || !C_s16 || !C_auto ||
        !C_s18 || !C_s20 || !C_s16ext || !C_ref64 || !C_ab64 || !C_f128) {
        fprintf(stderr, "ERROR: buffer allocation failed\n");
        return 1;
    }

    /* Self-check gate: verify extended multi-limb evaluator at s=16 matches production AMX s=16 with 0 bit diffs */
    {
        const int K_chk = 256;
        fill_matrix_dist(M, K_chk, A, 0.0, 0xCAFE0001ULL);
        fill_matrix_dist(K_chk, N, B, 0.0, 0xCAFE0002ULL);
        if (ozaki_amx_dgemm_ex(plan, OZAKI_NO_TRANS, OZAKI_NO_TRANS, M, N, K_chk,
                               1.0, A, K_chk, B, N, 0.0, C_s16, N, 16, NULL, 0, -1, 11, NULL) != 0) {
            fprintf(stderr, "ERROR: self-check AMX s=16 failed\n");
            return 1;
        }
        if (ozaki_ext_dgemm_mt(nt, M, N, K_chk, A, B, C_s16ext, 16) != 0) {
            fprintf(stderr, "ERROR: self-check ext s=16 failed\n");
            return 1;
        }
        size_t bdiffs = count_bit_diffs(C_s16, C_s16ext, (size_t)M * (size_t)N);
        printf("## 0. Multi-Limb Extended Evaluator Cross-Check (M=%d, N=%d, K=%d, uniform, s=16)\n", M, N, K_chk);
        printf("SELFCHECK ext_s16_vs_amx_s16 bit_diffs=%zu status=%s\n\n", bdiffs, (bdiffs == 0) ? "PASS" : "FAIL");
        fflush(stdout);
        if (bdiffs != 0) {
            fprintf(stderr, "FAIL: ext s=16 != AMX s=16 (%zu bit diffs)\n", bdiffs);
            return 1;
        }
    }

    FILE *dump_fp = NULL;
    int dump_first_group = 1;
    if (dump_samples_path) {
        dump_fp = fopen(dump_samples_path, "w");
        if (!dump_fp) {
            fprintf(stderr, "ERROR: cannot open %s for writing\n", dump_samples_path);
            return 1;
        }
        fprintf(dump_fp, "{\n  \"groups\": [\n");
    }

    const struct {
        const char *name;
        double phi;
        int dump_samples;
    } dists[] = {
        {"uniform", 0.0, 1},
        {"phi=0.5", 0.5, 0},
        {"phi=1.0", 1.0, 1},
        {"phi=2.0", 2.0, 1},
        {"phi=3.0", 3.0, 1},
        {"phi=4.0", 4.0, 0},
        {"phi=5.0", 5.0, 0},
    };
    const int n_dists = (int)(sizeof(dists) / sizeof(dists[0]));

    typedef struct {
        const char *dist;
        int K;
        int auto_s;
        double mkl_frob, s14_frob, s15_frob, s16_frob, s18_frob, s20_frob;
        uint64_t s16_wc_ulp, mkl_wc_ulp;
        double s16_mean_ulp, mkl_mean_ulp;
    } summary_rec_t;
    summary_rec_t summary[128];
    int n_summary = 0;

    printf("## 1. Full Accuracy Boundary Sweep (Machine-Parseable ACC_ROW)\n\n");
    double t_start = now_sec();
    int failed = 0;

    for (int di = 0; di < n_dists; ++di) {
        const char *dname = dists[di].name;
        double phi = dists[di].phi;

        for (int ki = 0; ki < nK; ++ki) {
            int K = K_list[ki];
            size_t mn = (size_t)M * (size_t)N;
            uint64_t seed_a = 0x2026000100000000ULL + ((uint64_t)di << 20) + (uint64_t)K * 131ULL;
            uint64_t seed_b = 0x2026000200000000ULL + ((uint64_t)di << 20) + (uint64_t)K * 257ULL;

            fill_matrix_dist(M, K, A, phi, seed_a);
            fill_matrix_dist(K, N, B, phi, seed_b);

            /* 1. Exact quad-precision reference */
            compute_f128_reference_mt(nt, M, N, K, A, B, C_f128, C_ref64, C_ab64);

            /* 2. oneMKL DGEMM */
            memset(C_mkl, 0, mn * sizeof(double));
            cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, M, N, K,
                        1.0, A, K, B, N, 0.0, C_mkl, N);

            /* 3. Production AMX Ozaki-II: s=14, 15, 16, and s=0 (adaptive) */
            if (ozaki_amx_dgemm_ex(plan, OZAKI_NO_TRANS, OZAKI_NO_TRANS, M, N, K,
                                   1.0, A, K, B, N, 0.0, C_s14, N, 14, NULL, 0, -1, 11, NULL) != 0 ||
                ozaki_amx_dgemm_ex(plan, OZAKI_NO_TRANS, OZAKI_NO_TRANS, M, N, K,
                                   1.0, A, K, B, N, 0.0, C_s15, N, 15, NULL, 0, -1, 11, NULL) != 0 ||
                ozaki_amx_dgemm_ex(plan, OZAKI_NO_TRANS, OZAKI_NO_TRANS, M, N, K,
                                   1.0, A, K, B, N, 0.0, C_s16, N, 16, NULL, 0, -1, 11, NULL) != 0 ||
                ozaki_amx_dgemm_ex(plan, OZAKI_NO_TRANS, OZAKI_NO_TRANS, M, N, K,
                                   1.0, A, K, B, N, 0.0, C_auto, N, 0, NULL, 0, -1, 11, NULL) != 0) {
                fprintf(stderr, "ERROR: ozaki_amx_dgemm_ex failed at %s K=%d\n", dname, K);
                failed = 1;
                break;
            }

            /* Identify exact s selected by adaptive s=0 via bitwise match against s=14,15,16 */
            int auto_s = -1;
            if (count_bit_diffs(C_auto, C_s14, mn) == 0) auto_s = 14;
            else if (count_bit_diffs(C_auto, C_s15, mn) == 0) auto_s = 15;
            else if (count_bit_diffs(C_auto, C_s16, mn) == 0) auto_s = 16;

            /* 4. Extended multi-limb Ozaki-II: s=18 and s=20 */
            if (ozaki_ext_dgemm_mt(nt, M, N, K, A, B, C_s18, 18) != 0 ||
                ozaki_ext_dgemm_mt(nt, M, N, K, A, B, C_s20, 20) != 0) {
                fprintf(stderr, "ERROR: ozaki_ext_dgemm_mt failed at %s K=%d\n", dname, K);
                failed = 1;
                break;
            }

            acc_metrics_t mmkl  = eval_metrics(mn, C_mkl,  C_f128, C_ref64, C_ab64);
            acc_metrics_t ms14  = eval_metrics(mn, C_s14,  C_f128, C_ref64, C_ab64);
            acc_metrics_t ms15  = eval_metrics(mn, C_s15,  C_f128, C_ref64, C_ab64);
            acc_metrics_t ms16  = eval_metrics(mn, C_s16,  C_f128, C_ref64, C_ab64);
            acc_metrics_t mauto = eval_metrics(mn, C_auto, C_f128, C_ref64, C_ab64);
            acc_metrics_t ms18  = eval_metrics(mn, C_s18,  C_f128, C_ref64, C_ab64);
            acc_metrics_t ms20  = eval_metrics(mn, C_s20,  C_f128, C_ref64, C_ab64);

            double mkl_f = (mmkl.frob_rel_err > 0.0) ? mmkl.frob_rel_err : 1e-30;

            if (n_summary < 128) {
                summary[n_summary].dist = dname;
                summary[n_summary].K = K;
                summary[n_summary].auto_s = auto_s;
                summary[n_summary].mkl_frob = mmkl.frob_rel_err;
                summary[n_summary].s14_frob = ms14.frob_rel_err;
                summary[n_summary].s15_frob = ms15.frob_rel_err;
                summary[n_summary].s16_frob = ms16.frob_rel_err;
                summary[n_summary].s18_frob = ms18.frob_rel_err;
                summary[n_summary].s20_frob = ms20.frob_rel_err;
                summary[n_summary].s16_wc_ulp = ms16.max_ulp_wc;
                summary[n_summary].mkl_wc_ulp = mmkl.max_ulp_wc;
                summary[n_summary].s16_mean_ulp = ms16.mean_ulp;
                summary[n_summary].mkl_mean_ulp = mmkl.mean_ulp;
                n_summary++;
            }

            char auto_lbl[24];
            snprintf(auto_lbl, sizeof(auto_lbl), "auto_s%d", auto_s);

            const struct {
                const char *method;
                acc_metrics_t m;
            } rows_out[7] = {
                {"mkl",     mmkl},
                {"oz_s14",  ms14},
                {"oz_s15",  ms15},
                {"oz_s16",  ms16},
                {auto_lbl,  mauto},
                {"ext_s18", ms18},
                {"ext_s20", ms20},
            };

            for (int r = 0; r < 7; ++r) {
                double ratio = rows_out[r].m.frob_rel_err / mkl_f;
                printf("ACC_ROW dist=%-7s phi=%.1f M=%d N=%d K=%-5d method=%-8s "
                       "frob_rel_err=%.3e e_norm_ab=%.3e max_rel_ab=%.3e "
                       "max_ulp=%llu wc_ulp=%llu mean_ulp=%.3f vs_mkl_ratio=%.4f\n",
                       dname, phi, M, N, K, rows_out[r].method,
                       rows_out[r].m.frob_rel_err, rows_out[r].m.e_norm_ab, rows_out[r].m.max_rel_ab,
                       (unsigned long long)rows_out[r].m.max_ulp,
                       (unsigned long long)rows_out[r].m.max_ulp_wc,
                       rows_out[r].m.mean_ulp, ratio);
            }
            fflush(stdout);

            /* Hard numerical sanity gate on uniform & phi <= 1.0:
             * s=16 MUST strictly beat MKL, achieve wc_ulp <= 1, and stay within FP64 rounding floor (< 5e-16). */
            if (phi <= 1.0) {
                if (ms16.frob_rel_err >= mmkl.frob_rel_err || ms16.max_ulp_wc > 1ULL || ms16.max_rel_ab >= 5e-16) {
                    fprintf(stderr, "FAIL: s=16 accuracy gate failed on %s K=%d "
                                    "(s16_frob=%.3e mkl_frob=%.3e wc_ulp=%llu max_rel_ab=%.3e)\n",
                            dname, K, ms16.frob_rel_err, mmkl.frob_rel_err,
                            (unsigned long long)ms16.max_ulp_wc, ms16.max_rel_ab);
                    failed = 1;
                }
            }

            /* Dump samples for Python fractions.Fraction Ref-A verification */
            if (dump_fp && dists[di].dump_samples && K == sample_k) {
                dump_sample_group(dump_fp, &dump_first_group, dname, phi, M, N, K,
                                  seed_a, seed_b, A, B,
                                  C_mkl, C_s14, C_s15, C_s16, C_s18, C_s20, C_ref64);
            }
            /* Also dump uniform at K=4096 when present for large-K Fraction check */
            if (dump_fp && phi == 0.0 && K == 4096 && sample_k != 4096) {
                dump_sample_group(dump_fp, &dump_first_group, dname, phi, M, N, K,
                                  seed_a, seed_b, A, B,
                                  C_mkl, C_s14, C_s15, C_s16, C_s18, C_s20, C_ref64);
            }
        }
        if (failed) break;
    }

    printf("\n## 2. Compact Boundary Summary Table (Frob Rel Err vs Exact Ground Truth)\n\n");
    printf("| Dist | K | MKL Frob | s=14 Frob | s=15 Frob | **s=16 Frob** | s=16/MKL | auto->s | s=18 Frob | s=20 Frob | s16/MKL wc_ulp | s16/MKL mean_ulp |\n");
    printf("|:-----|--:|---------:|----------:|----------:|--------------:|---------:|--------:|----------:|----------:|---------------:|-----------------:|\n");
    for (int i = 0; i < n_summary; ++i) {
        const summary_rec_t *r = &summary[i];
        double ratio = (r->mkl_frob > 0.0) ? (r->s16_frob / r->mkl_frob) : 0.0;
        printf("| %-7s | %5d | %.2e | %.2e | %.2e | **%.2e** | %.3fx | s=%d | %.2e | %.2e | %llu / %llu | %.2f / %.2f |\n",
               r->dist, r->K, r->mkl_frob, r->s14_frob, r->s15_frob, r->s16_frob,
               ratio, r->auto_s, r->s18_frob, r->s20_frob,
               (unsigned long long)r->s16_wc_ulp, (unsigned long long)r->mkl_wc_ulp,
               r->s16_mean_ulp, r->mkl_mean_ulp);
    }

    if (dump_fp) {
        fprintf(dump_fp, "\n  ]\n}\n");
        fclose(dump_fp);
        printf("\n# Dumped Fraction Ref-A samples to: %s\n", dump_samples_path);
    }

    double elapsed = now_sec() - t_start;
    printf("\n# Accuracy Boundary Audit %s (elapsed=%.2fs)\n", failed ? "FAILED" : "COMPLETE", elapsed);
    fflush(stdout);

    free(A); free(B); free(C_mkl); free(C_s14); free(C_s15); free(C_s16);
    free(C_auto); free(C_s18); free(C_s20); free(C_s16ext);
    free(C_ref64); free(C_ab64); free(C_f128);
    ozaki_amx_plan_destroy(plan);
    return failed ? 1 : 0;
}
