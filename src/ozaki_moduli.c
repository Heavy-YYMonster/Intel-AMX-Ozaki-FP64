/* GCC uses the strict target's -ffp-contract=off and ignores the C pragma. */
#if !defined(__GNUC__) || defined(__clang__)
#pragma STDC FP_CONTRACT OFF
#endif

#include "ozaki_amx.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static const uint16_t kStandardModuli[OZAKI_MAX_MODULI] = {
    256, 255, 253, 251, 247, 239, 233, 229,
    227, 223, 217, 211, 199, 197, 193, 191,
    181, 179, 173, 167, 163, 157, 151, 149, 139
};

static uint32_t modinv_u32(uint32_t a, uint32_t m) {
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
    return (uint16_t)t;
}

static int trim_limbs(const uint16_t *a, int n) {
    while (n > 0 && a[n - 1] == 0U) n--;
    return n;
}

static int limbs_cmp(const uint16_t *a, int na, const uint16_t *b, int nb) {
    na = trim_limbs(a, na);
    nb = trim_limbs(b, nb);
    if (na != nb) return (na < nb) ? -1 : 1;
    for (int i = na - 1; i >= 0; --i) {
        if (a[i] != b[i]) return (a[i] < b[i]) ? -1 : 1;
    }
    return 0;
}

static void limbs_add(const uint16_t *a, int na, const uint16_t *b, int nb, uint16_t *out, int *nout) {
    int maxn = (na > nb) ? na : nb;
    uint32_t carry = 0U;
    uint16_t tmp[OZAKI_MAX_LIMBS];
    int k = 0;
    for (; k < maxn && k < OZAKI_MAX_LIMBS; ++k) {
        uint32_t av = (k < na) ? (uint32_t)a[k] : 0U;
        uint32_t bv = (k < nb) ? (uint32_t)b[k] : 0U;
        uint32_t sum = av + bv + carry;
        tmp[k] = (uint16_t)(sum & 0xFFFFU);
        carry = sum >> 16;
    }
    if (carry != 0U && k < OZAKI_MAX_LIMBS) {
        tmp[k++] = (uint16_t)carry;
    }
    int used = trim_limbs(tmp, k);
    for (int i = 0; i < used; ++i) out[i] = tmp[i];
    *nout = used;
}

static void limbs_sub(const uint16_t *a, int na, const uint16_t *b, int nb, uint16_t *out, int *nout) {
    uint32_t borrow = 0U;
    uint16_t tmp[OZAKI_MAX_LIMBS];
    int limit = (na < OZAKI_MAX_LIMBS) ? na : OZAKI_MAX_LIMBS;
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
    int used = trim_limbs(tmp, limit);
    for (int i = 0; i < used; ++i) out[i] = tmp[i];
    *nout = used;
}

static void limbs_mul_u16(const uint16_t *a, int na, uint16_t k, uint16_t *out, int *nout) {
    if (na == 0 || k == 0U) {
        *nout = 0;
        return;
    }
    uint16_t tmp[OZAKI_MAX_LIMBS];
    uint32_t carry = 0U;
    int i = 0;
    for (; i < na && i < OZAKI_MAX_LIMBS; ++i) {
        uint32_t prod = (uint32_t)a[i] * (uint32_t)k + carry;
        tmp[i] = (uint16_t)(prod & 0xFFFFU);
        carry = prod >> 16;
    }
    if (carry != 0U && i < OZAKI_MAX_LIMBS) {
        tmp[i++] = (uint16_t)carry;
    }
    int used = trim_limbs(tmp, i);
    for (int j = 0; j < used; ++j) out[j] = tmp[j];
    *nout = used;
}

static void limbs_divmod_u16(const uint16_t *a, int na, uint16_t d, uint16_t *q, int *nq, uint16_t *rem_out) {
    uint16_t tmp[OZAKI_MAX_LIMBS];
    uint32_t rem = 0U;
    for (int i = na - 1; i >= 0; --i) {
        uint32_t cur = (rem << 16) | (uint32_t)a[i];
        tmp[i] = (uint16_t)(cur / d);
        rem = cur % d;
    }
    int used = trim_limbs(tmp, na);
    if (q && nq) {
        for (int i = 0; i < used; ++i) q[i] = tmp[i];
        *nq = used;
    }
    if (rem_out) *rem_out = (uint16_t)rem;
}

static double limbs_to_approx_f64(const uint16_t *limbs, int n) {
    if (n <= 0) return 0.0;
    int start = (n > 5) ? (n - 5) : 0;
    double v = 0.0;
    for (int i = n - 1; i >= start; --i) {
        v = v * 65536.0 + (double)limbs[i];
    }
    return ldexp(v, start * 16);
}

static int32_t center_mod_u64(uint64_t x, uint32_t m) {
    int32_t r = (int32_t)(x % (uint64_t)m);
    if (r > (int32_t)(m / 2U)) r -= (int32_t)m;
    return r;
}

static uint64_t reciprocal_significand_rne(uint32_t m, int shift) {
    const uint64_t numerator = UINT64_C(1) << shift;
    uint64_t quotient = numerator / m;
    const uint64_t twice_remainder = 2 * (numerator % m);
    if (twice_remainder > m || (twice_remainder == m && (quotient & 1U))) {
        ++quotient;
    }
    return quotient;
}

static void init_reciprocals(uint32_t m, double *inv_pd, float *inv_ps) {
    /* 1/m has exponent -ceil(log2(m)). Round both significands directly
       so the encoder receives nearest-even reciprocals under any FENV mode. */
    const int b = 32 - __builtin_clz(m - 1U);
    const uint64_t sig_pd = reciprocal_significand_rne(m, 52 + b);
    const uint32_t sig_ps = (uint32_t)reciprocal_significand_rne(m, 23 + b);
    const uint64_t bits_pd = ((uint64_t)(1023 - b) << 52) | (sig_pd - (UINT64_C(1) << 52));
    const uint32_t bits_ps = ((uint32_t)(127 - b) << 23) | (sig_ps - (UINT32_C(1) << 23));
    memcpy(inv_pd, &bits_pd, sizeof(bits_pd));
    memcpy(inv_ps, &bits_ps, sizeof(bits_ps));
}

static void compute_weights_base52(uint32_t y, uint32_t m, uint64_t *out, int nlimbs) {
    const uint64_t MASK52 = (1ULL << 52) - 1ULL;
    uint64_t rem = (uint64_t)(y % m);
    /* Long division, one base-2^52 digit at a time. The divisor is at most 256. */
    for (int i = nlimbs - 1; i >= 0; --i) {
        uint64_t num = rem << 52;
        out[i] = num / (uint64_t)m;
        rem = num % (uint64_t)m;
    }
    if (rem * 2ULL >= (uint64_t)m) {
        uint64_t carry = 1ULL;
        for (int i = 0; i < nlimbs; ++i) {
            uint64_t v = out[i] + carry;
            out[i] = v & MASK52;
            carry = v >> 52;
        }
    }
}

static uint64_t limbs_extract_52(const uint16_t *limbs, int nlimbs, int bit_off) {
    uint64_t acc = 0ULL;
    for (int k = 0; k < 52; ++k) {
        int b = bit_off + k;
        int li = b >> 4;
        int bi = b & 15;
        if (li < nlimbs && ((limbs[li] >> bi) & 1U)) {
            acc |= (1ULL << k);
        }
    }
    return acc;
}

int ozaki_amx_init_custom_moduli(int s, const uint16_t *moduli, ozaki_amx_moduli_t *out) {
    if (!out || !moduli || s < 2 || s > OZAKI_MAX_MODULI) return -1;
    memset(out, 0, sizeof(*out));
    out->s = s;
    out->M_limbs[0] = 1;
    out->M_nlimbs = 1;
    out->log2_M = 0.0;

    for (int i = 0; i < s; ++i) {
        uint16_t mi = moduli[i];
        if (mi < 3U || mi > 256U) return -1;
        out->m[i] = mi;
        limbs_mul_u16(out->M_limbs, out->M_nlimbs, mi, out->M_limbs, &out->M_nlimbs);
        out->log2_M += log2((double)mi);

        out->m_pd[i] = (double)mi;
        init_reciprocals(mi, &out->inv_m_pd[i], &out->inv_m_ps[i]);
        out->c32_pd[i] = (double)((1ULL << 32) % (uint64_t)mi);
        out->magic_i32[i] = (int32_t)(((1LL << 32) + (int64_t)(mi / 2U)) / (int64_t)mi);
        out->barrett_recip[i] = ((1ULL << 32) + (uint64_t)mi - 1ULL) / (uint64_t)mi;

        int32_t c16 = center_mod_u64(1ULL << 16, mi);
        int32_t c32 = center_mod_u64(1ULL << 32, mi);
        int32_t c48 = center_mod_u64(1ULL << 48, mi);
        out->enc_c01_i32[i] = (int32_t)(((uint32_t)(uint16_t)(int16_t)c16 << 16) | 1U);
        out->enc_c23_i32[i] = (int32_t)(((uint32_t)(uint16_t)(int16_t)c48 << 16) |
                                        (uint32_t)(uint16_t)(int16_t)c32);
        out->enc_bias_i32[i] = center_mod_u64(32768ULL * (1ULL + (1ULL << 16) + (1ULL << 32)), mi);
        out->enc_b16_i32[i] = center_mod_u64(32768ULL, mi);
        out->m_ps[i] = (float)mi;
    }

    for (int i = 0; i < 4; ++i) {
        out->M_52[i] = limbs_extract_52(out->M_limbs, out->M_nlimbs, 52 * i);
    }

    limbs_divmod_u16(out->M_limbs, out->M_nlimbs, 2U, out->M_half_limbs, &out->M_half_nlimbs, NULL);
    if (s <= 16 && out->M_nlimbs <= 8) {
        for (int i = out->M_nlimbs - 1; i >= 0; --i) {
            out->M_u128 = (out->M_u128 << 16) | out->M_limbs[i];
        }
        out->M_half_u128 = out->M_u128 >> 1;
    }

    double m_half_approx = limbs_to_approx_f64(out->M_half_limbs, out->M_half_nlimbs);
    out->log2_budget = (m_half_approx >= 1.0) ? log2(m_half_approx * (1.0 - 1e-9)) : -INFINITY;

    for (int i = 0; i < s; ++i) {
        uint16_t Mi_limbs[OZAKI_MAX_LIMBS];
        int Mi_nlimbs = 0;
        uint16_t check_rem = 0;
        limbs_divmod_u16(out->M_limbs, out->M_nlimbs, out->m[i], Mi_limbs, &Mi_nlimbs, &check_rem);
        if (check_rem != 0U) return -2;

        uint16_t Mi_mod_mi = 0;
        limbs_divmod_u16(Mi_limbs, Mi_nlimbs, out->m[i], NULL, NULL, &Mi_mod_mi);

        uint16_t yi = modinv_u32(Mi_mod_mi, out->m[i]);
        if (yi == 0U) return -3;
        out->y_inv[i] = yi;

        limbs_mul_u16(Mi_limbs, Mi_nlimbs, yi, out->Mi_yi_limbs[i], &out->Mi_yi_nlimbs[i]);
        compute_weights_base52(yi, out->m[i], out->w104[i], 2);
        compute_weights_base52(yi, out->m[i], out->w156[i], 3);
        compute_weights_base52(yi, out->m[i], out->w208[i], 4);
    }
    return 0;
}

int ozaki_amx_init_moduli(int s, ozaki_amx_moduli_t *out) {
    return ozaki_amx_init_custom_moduli(s, kStandardModuli, out);
}

int32_t ozaki_ref_fast_shift(int K, const double *x, size_t stride, double log2_budget) {
    double amax = 0.0;
    for (int k = 0; k < K; ++k) {
        double v = fabs(x[(size_t)k * stride]);
        if (v > amax) amax = v;
    }
    if (amax == 0.0) return 0;

    double sum_sq = 0.0;
    for (int k = 0; k < K; ++k) {
        double r = x[(size_t)k * stride] / amax;
        sum_sq += r * r;
    }
    double log2_norm = log2(amax) + 0.5 * log2(sum_sq);
    return (int32_t)floor(0.5 * log2_budget - log2_norm);
}

static uint32_t mod_u32pair_53bit(uint32_t hi21, uint32_t lo32, uint16_t m) {
    uint32_t pow2_32_mod = (uint32_t)((1ULL << 32) % (uint64_t)m);
    uint32_t r_hi = hi21 % m;
    uint32_t r_lo = lo32 % m;
    return (r_hi * pow2_32_mod + r_lo) % m;
}

static uint32_t pow2_mod_u32(uint64_t exp, uint16_t m) {
    uint32_t res = 1U % m;
    uint32_t base = 2U % m;
    while (exp != 0ULL) {
        if (exp & 1ULL) res = (res * base) % m;
        base = (base * base) % m;
        exp >>= 1;
    }
    return res;
}

static int8_t center_mod_u8(uint8_t r, uint16_t m) {
    uint32_t half_ceil = ((uint32_t)m + 1U) >> 1;
    if ((uint32_t)r >= half_ceil) {
        return (int8_t)((int32_t)r - (int32_t)m);
    }
    return (int8_t)r;
}

int ozaki_ref_encode_elem_f64(double x, int shift_pow2, int s, const uint16_t *moduli, int8_t *out_centered) {
    uint64_t bits = 0ULL;
    memcpy(&bits, &x, sizeof(bits));
    int sign = (int)((bits >> 63) & 1ULL);
    uint32_t bexp = (uint32_t)((bits >> 52) & 0x7FFULL);
    uint64_t frac52 = bits & ((1ULL << 52) - 1ULL);

    if (bexp == 0x7FFU) return -1;

    if (bexp == 0U && frac52 == 0ULL) {
        for (int t = 0; t < s; ++t) out_centered[t] = 0;
        return 0;
    }

    int exp_unbiased = 0;
    uint64_t sig53 = 0ULL;
    if (bexp == 0U) {
        exp_unbiased = -1022;
        sig53 = frac52;
    } else {
        exp_unbiased = (int)bexp - 1023;
        sig53 = (1ULL << 52) | frac52;
    }

    int64_t total_shift = (int64_t)exp_unbiased - 52 + (int64_t)shift_pow2;
    if (total_shift <= -53) {
        for (int t = 0; t < s; ++t) out_centered[t] = 0;
        return 0;
    }

    if (total_shift < 0) {
        int rsh = (int)(-total_shift);
        uint32_t lo = (uint32_t)(sig53 & 0xFFFFFFFFULL);
        uint32_t hi = (uint32_t)(sig53 >> 32);
        uint32_t q_lo = 0U, q_hi = 0U;
        if (rsh >= 32) {
            q_lo = hi >> (rsh - 32);
            q_hi = 0U;
        } else {
            q_lo = (lo >> rsh) | (hi << (32 - rsh));
            q_hi = hi >> rsh;
        }
        if (q_hi == 0U && q_lo == 0U) {
            for (int t = 0; t < s; ++t) out_centered[t] = 0;
            return 0;
        }
        for (int t = 0; t < s; ++t) {
            uint16_t m = moduli[t];
            uint32_t e = mod_u32pair_53bit(q_hi, q_lo, m);
            if (sign && e != 0U) e = (uint32_t)m - e;
            out_centered[t] = center_mod_u8((uint8_t)e, m);
        }
    } else {
        uint32_t lo = (uint32_t)(sig53 & 0xFFFFFFFFULL);
        uint32_t hi = (uint32_t)(sig53 >> 32);
        for (int t = 0; t < s; ++t) {
            uint16_t m = moduli[t];
            uint32_t r53 = mod_u32pair_53bit(hi, lo, m);
            uint32_t p2 = pow2_mod_u32((uint64_t)total_shift, m);
            uint32_t e = (r53 * p2) % m;
            if (sign && e != 0U) e = (uint32_t)m - e;
            out_centered[t] = center_mod_u8((uint8_t)e, m);
        }
    }
    return 0;
}

uint8_t ozaki_ref_barrett_mod_i32(int32_t x, uint16_t m, uint64_t recip) {
    uint32_t u = (x < 0) ? (uint32_t)(-(int64_t)x) : (uint32_t)x;
    uint32_t r;
    if (m == 256U) {
        r = u & 255U;
    } else {
        uint32_t q = (uint32_t)(((uint64_t)u * recip) >> 32);
        int64_t rem = (int64_t)u - (int64_t)q * (int64_t)m;
        if (rem < 0) rem += (int64_t)m;
        if (rem >= (int64_t)m) rem -= (int64_t)m;
        r = (uint32_t)rem;
    }
    if (x < 0 && r != 0U) r = (uint32_t)m - r;
    return (uint8_t)r;
}

static double pack_f64_bits(int sign, int exp_unbiased, uint64_t sig53) {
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

static uint32_t get_limb_bit(const uint16_t *limbs, int nlimbs, int bit_idx) {
    if (bit_idx < 0) return 0U;
    int li = bit_idx >> 4;
    if (li >= nlimbs) return 0U;
    return ((uint32_t)limbs[li] >> (bit_idx & 15)) & 1U;
}

static uint32_t any_low_bit(const uint16_t *limbs, int nlimbs, int hi_bit) {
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

static uint64_t extract_bits_range(const uint16_t *limbs, int nlimbs, int lo_bit, int hi_bit) {
    uint64_t out = 0ULL;
    for (int b = hi_bit; b >= lo_bit; --b) {
        out = (out << 1) | (uint64_t)get_limb_bit(limbs, nlimbs, b);
    }
    return out;
}

static double limbs_to_f64_rne(int sign, const uint16_t *limbs, int nlimbs, int64_t exp2_scale) {
    if (!limbs || nlimbs <= 0) return pack_f64_bits(0, 0, 0ULL);
    int top = nlimbs - 1;
    while (top >= 0 && limbs[top] == 0U) top--;
    if (top < 0) return pack_f64_bits(0, 0, 0ULL);

    int sbit = sign & 1;
    int top_bit = 31 - __builtin_clz((uint32_t)limbs[top]);
    int64_t msb_bit64 = (int64_t)top * 16 + (int64_t)top_bit;
    int msb_bit = (int)msb_bit64;
    int64_t E = msb_bit64 + exp2_scale;

    if (E >= 1024) return pack_f64_bits(sbit, 1024, 0ULL);

    if (E >= -1022) {
        int rshift = msb_bit - 52;
        uint64_t sig53 = 0ULL;
        if (rshift <= 0) {
            sig53 = extract_bits_range(limbs, top + 1, 0, msb_bit) << (-rshift);
        } else {
            sig53 = extract_bits_range(limbs, top + 1, rshift, msb_bit);
            uint32_t guard = get_limb_bit(limbs, top + 1, rshift - 1);
            uint32_t sticky = any_low_bit(limbs, top + 1, rshift - 2);
            if (guard && (sticky || (sig53 & 1ULL))) {
                sig53++;
                if (sig53 == (1ULL << 53)) {
                    sig53 >>= 1;
                    E++;
                }
            }
        }
        return pack_f64_bits(sbit, (int)E, sig53);
    }

    int64_t rshift64 = (int64_t)(-1074) - exp2_scale;
    if (rshift64 > msb_bit64 + 1) return pack_f64_bits(sbit, 0, 0ULL);
    if (rshift64 == msb_bit64 + 1) {
        uint32_t sticky = any_low_bit(limbs, top + 1, msb_bit - 1);
        return sticky ? pack_f64_bits(sbit, -1022, 1ULL) : pack_f64_bits(sbit, 0, 0ULL);
    }
    int rshift = (int)rshift64;
    uint64_t sig = 0ULL;
    if (rshift <= 0) {
        sig = extract_bits_range(limbs, top + 1, 0, msb_bit) << (-rshift);
    } else {
        sig = extract_bits_range(limbs, top + 1, rshift, msb_bit);
        uint32_t guard = get_limb_bit(limbs, top + 1, rshift - 1);
        uint32_t sticky = any_low_bit(limbs, top + 1, rshift - 2);
        if (guard && (sticky || (sig & 1ULL))) sig++;
    }
    return pack_f64_bits(sbit, -1022, sig);
}

double ozaki_ref_crt_exact_u128(const ozaki_amx_moduli_t *tbl, const uint8_t *res, int shift_scale) {
    uint16_t Y[OZAKI_MAX_LIMBS];
    int nY = 0;
    memset(Y, 0, sizeof(Y));

    for (int t = 0; t < tbl->s; ++t) {
        if (res[t] == 0U) continue;
        uint16_t term[OZAKI_MAX_LIMBS];
        int nterm = 0;
        limbs_mul_u16(tbl->Mi_yi_limbs[t], tbl->Mi_yi_nlimbs[t], (uint16_t)res[t], term, &nterm);
        limbs_add(Y, nY, term, nterm, Y, &nY);
    }

    /* Each Mi*y_inv is below M, so Y < 25*255*M < 2^13*M.
       Both Y and the first doubled multiple at or above Y fit in 213 bits. */
    uint16_t multM[16][OZAKI_MAX_LIMBS];
    int nMult[16];
    memcpy(multM[0], tbl->M_limbs, (size_t)tbl->M_nlimbs * sizeof(uint16_t));
    nMult[0] = tbl->M_nlimbs;
    int top_b = 0;
    while (top_b < 15 && limbs_cmp(multM[top_b], nMult[top_b], Y, nY) < 0) {
        limbs_add(multM[top_b], nMult[top_b], multM[top_b], nMult[top_b],
                  multM[top_b + 1], &nMult[top_b + 1]);
        top_b++;
    }
    for (int b = top_b; b >= 0; --b) {
        if (limbs_cmp(Y, nY, multM[b], nMult[b]) >= 0) {
            limbs_sub(Y, nY, multM[b], nMult[b], Y, &nY);
        }
    }

    int sign = 0;
    uint16_t mag[OZAKI_MAX_LIMBS];
    int nmag = 0;
    if (limbs_cmp(Y, nY, tbl->M_half_limbs, tbl->M_half_nlimbs) > 0) {
        sign = 1;
        limbs_sub(tbl->M_limbs, tbl->M_nlimbs, Y, nY, mag, &nmag);
    } else {
        sign = 0;
        nmag = nY;
        for (int i = 0; i < nY; ++i) mag[i] = Y[i];
    }

    return limbs_to_f64_rne(sign, mag, nmag, (int64_t)shift_scale);
}

int ozaki_ref_dgemm(int M, int N, int K, const double *A, const double *B, double *C, int s) {
    if (!A || !B || !C || M <= 0 || N <= 0 || K <= 0) return -1;
    ozaki_amx_moduli_t tbl;
    if (ozaki_amx_init_moduli(s, &tbl) != 0) return -1;

    for (size_t i = 0; i < (size_t)M * (size_t)K; ++i) {
        if (!isfinite(A[i])) return -1;
    }
    for (size_t i = 0; i < (size_t)K * (size_t)N; ++i) {
        if (!isfinite(B[i])) return -1;
    }

    int32_t *mu = (int32_t *)malloc((size_t)M * sizeof(int32_t));
    int32_t *nu = (int32_t *)malloc((size_t)N * sizeof(int32_t));
    int8_t *A_mod = (int8_t *)malloc((size_t)s * (size_t)M * (size_t)K);
    int8_t *B_mod = (int8_t *)malloc((size_t)s * (size_t)N * (size_t)K);
    if (!mu || !nu || !A_mod || !B_mod) {
        free(mu); free(nu); free(A_mod); free(B_mod);
        return -2;
    }

    for (int i = 0; i < M; ++i) {
        mu[i] = ozaki_ref_fast_shift(K, A + (size_t)i * (size_t)K, 1u, tbl.log2_budget);
        for (int k = 0; k < K; ++k) {
            int8_t enc[OZAKI_MAX_MODULI];
            if (ozaki_ref_encode_elem_f64(A[(size_t)i * (size_t)K + (size_t)k], mu[i], s, tbl.m, enc) != 0) {
                free(mu); free(nu); free(A_mod); free(B_mod);
                return -1;
            }
            for (int t = 0; t < s; ++t) {
                A_mod[((size_t)t * (size_t)M + (size_t)i) * (size_t)K + (size_t)k] = enc[t];
            }
        }
    }

    for (int j = 0; j < N; ++j) {
        nu[j] = ozaki_ref_fast_shift(K, B + (size_t)j, (size_t)N, tbl.log2_budget);
        for (int k = 0; k < K; ++k) {
            int8_t enc[OZAKI_MAX_MODULI];
            if (ozaki_ref_encode_elem_f64(B[(size_t)k * (size_t)N + (size_t)j], nu[j], s, tbl.m, enc) != 0) {
                free(mu); free(nu); free(A_mod); free(B_mod);
                return -1;
            }
            for (int t = 0; t < s; ++t) {
                B_mod[((size_t)t * (size_t)N + (size_t)j) * (size_t)K + (size_t)k] = enc[t];
            }
        }
    }

    for (int i = 0; i < M; ++i) {
        for (int j = 0; j < N; ++j) {
            uint8_t res[OZAKI_MAX_MODULI];
            for (int t = 0; t < s; ++t) {
                const int8_t *ap = A_mod + ((size_t)t * (size_t)M + (size_t)i) * (size_t)K;
                const int8_t *bp = B_mod + ((size_t)t * (size_t)N + (size_t)j) * (size_t)K;
                int64_t acc = 0;
                for (int k = 0; k < K; ++k) {
                    acc += (int64_t)ap[k] * (int64_t)bp[k];
                }
                int64_t m = (int64_t)tbl.m[t];
                int64_t r = acc % m;
                if (r < 0) r += m;
                res[t] = (uint8_t)r;
            }
            C[(size_t)i * (size_t)N + (size_t)j] = ozaki_ref_crt_exact_u128(&tbl, res, -(mu[i] + nu[j]));
        }
    }

    free(mu);
    free(nu);
    free(A_mod);
    free(B_mod);
    return 0;
}
