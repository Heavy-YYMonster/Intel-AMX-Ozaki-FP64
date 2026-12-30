#define _GNU_SOURCE

#include "ozaki_zgemm.h"
#include "ozaki_asm_profile.h"
#include "ozaki_blas_internal.h"
#include "ozaki_avx512_fp64.h"
#include "ozaki_pack_internal.h"
#include "ozaki_l2_geom.h"
#include "ozaki_crt_internal.h"

#include <immintrin.h>
#include <math.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ============================================================================
 * 1. Utilities & Gaussian-CRT (4k+1) Moduli Table Initialization
 * ============================================================================ */

static const uint16_t kZ2mModuli[OZAKI_Z2M_MAX_MODULI] = {
    241, 233, 229, 221, 205, 197, 193, 181, 173,
    157, 149, 137, 113, 109, 101, 97,  89,  73
};

static inline int compute_kc_eff(int kc_cfg, int Kp) {
    int kc = (kc_cfg <= 0 || kc_cfg >= Kp) ? Kp : kc_cfg;
    kc = (kc / 64) * 64;
    if (kc < 64) kc = 64;
    if (kc > Kp) kc = Kp;
    return kc;
}

static int compute_m_split(int M, int nt0, int nt1) {
    if (nt1 <= 0) return M;
    int tot = nt0 + nt1;
    int m0 = (int)(((int64_t)M * (int64_t)nt0 + (int64_t)(tot / 2)) / (int64_t)tot);
    m0 = ((m0 + 16) / 32) * 32;
    if (m0 < 32) m0 = 32;
    if (m0 > M - 32) m0 = M - 32;
    if (m0 < 1) m0 = M / 2;
    return m0;
}

static int normalize_trans_code(int t, int *out_is_trans, int *out_is_conj) {
    if (t == OZAKI_CBLAS_NO_TRANS || t == OZAKI_NO_TRANS) {
        *out_is_trans = 0;
        *out_is_conj = 0;
        return 0;
    }
    if (t == OZAKI_CBLAS_TRANS || t == OZAKI_TRANS) {
        *out_is_trans = 1;
        *out_is_conj = 0;
        return 0;
    }
    if (t == OZAKI_CONJ_TRANS) {
        *out_is_trans = 1;
        *out_is_conj = 1;
        return 0;
    }
    return -1;
}

int ozaki_z2m_moduli_init(int s, ozaki_z2m_moduli_table_t *out) {
    if (!out || s < 2 || s > OZAKI_Z2M_MAX_MODULI) return -1;
    memset(out, 0, sizeof(*out));
    out->s = s;

    for (int t = 0; t < s; ++t) {
        uint32_t m = (uint32_t)kZ2mModuli[t];
        out->m[t] = (uint16_t)m;

        uint32_t r_found = 0U;
        for (uint32_t r = 1U; r < m; ++r) {
            if (((r * r) % m) == (m - 1U)) {
                r_found = r;
                break;
            }
        }
        if (r_found == 0U) return -2;

        uint32_t inv2 = (m + 1U) >> 1;
        /* Since r^2 === -1 (mod m), (-r) * r === 1 => r^{-1} === m - r (mod m) */
        uint32_t inv2r = (inv2 * (m - r_found)) % m;
        if (((2U * inv2) % m) != 1U || ((2U * r_found * inv2r) % m) != 1U) {
            return -3;
        }

        out->r[t] = (uint16_t)r_found;
        out->r_centered[t] = (r_found > (m >> 1))
            ? (int16_t)((int32_t)r_found - (int32_t)m)
            : (int16_t)r_found;
        out->inv2[t] = (uint16_t)inv2;
        out->inv2r[t] = (uint16_t)inv2r;
    }

    if (ozaki_amx_init_custom_moduli(s, out->m, &out->crt_table) != 0) {
        return -4;
    }
    return 0;
}

void ozaki_zgemm_options_init(ozaki_zgemm_options_t *opts) {
    if (!opts) return;
    opts->s = 0;
    opts->algo = OZAKI_ZGEMM_ALGO_AUTO;
    opts->imbalance_delta_bits = 12;
    opts->dual_b_mode = -1;
}

int ozaki_blas_should_use_amx_zgemm(int M, int N, int K, int nthreads) {
    if (M < 128 || N < 128 || K < 128) return 0;
    double mnk = (double)M * (double)N * (double)K;
    double min_mnk = (nthreads <= 0 || nthreads >= 16)
        ? (512.0 * 512.0 * 512.0)
        : (256.0 * 256.0 * 256.0);
    return (mnk >= min_mnk) ? 1 : 0;
}

/* ============================================================================
 * 2. Cached NUMA-Bound 2M / Direct 4M Workspace Management
 * ============================================================================ */

#include "complex/scale.inc"

/* All bulk storage belongs to three independent allocations: two local
 * slabs and, only for split encoding, an optional shared B. A tile borrows
 * its scales from the full input scan, including across AUTO retries. */
typedef struct {
    int8_t *a_plus, *a_minus, *b_plus, *b_minus;
    uint8_t *c_rem_plus, *c_rem_minus;
    size_t c_rem_bytes;
    double *q_re_tmp;
    z_scale_set_t rows, cols;
    int packed_a_kc; /* zero until the current scan has packed all of A */
} z2m_sock_ws_t;

/* A single complete 2M tile has the same B offsets whenever the
 * dimensions, modulus count and socket split match. The encoder also
 * keys the layout by KC. No caller address is retained. */
typedef struct {
    int m, n, k, s, m0, kc, spread_limit;
} z_fixed_b_t;

typedef struct {
    uint8_t *slab[3];
    size_t bytes[3], logical[3], fixed, scale_bytes;
    z_fixed_b_t fixed_b;
    ozaki_z2m_moduli_table_t tables[OZAKI_Z2M_MAX_MODULI + 1];
    int tables_ready[OZAKI_Z2M_MAX_MODULI + 1];
    ozaki_amx_moduli_t real_tables[OZAKI_Z4M_MAX_MODULI + 1];
    int real_tables_ready[OZAKI_Z4M_MAX_MODULI + 1];
    int32_t scales[];
} ozaki_z2m_state_t;

static size_t z_l3_bytes(void) {
    static _Atomic size_t cached = 0u;
    size_t v = atomic_load_explicit(&cached, memory_order_relaxed);
    if (!v) {
        ozaki_numa_topo_ex_t topo;
        v = (ozaki_numa_detect_topology_ex_internal(&topo) == 0 && topo.l3_bytes >= (4ULL << 20))
            ? topo.l3_bytes : (60ULL << 20);
        atomic_store_explicit(&cached, v, memory_order_relaxed);
    }
    return v;
}

static size_t z2m_state_bytes(const void *raw) {
    const ozaki_z2m_state_t *st = raw;
    return st ? st->scale_bytes + st->logical[0] + st->logical[1] + st->logical[2] : 0u;
}

static size_t z2m_state_alloc_bytes(const void *raw) {
    const ozaki_z2m_state_t *st = raw;
    return st ? st->fixed + st->bytes[0] + st->bytes[1] + st->bytes[2] : 0u;
}

static void z_drop_slabs(ozaki_z2m_state_t *st) {
    for (int i = 0; i < 3; ++i) {
        free(st->slab[i]);
        st->slab[i] = NULL;
        st->bytes[i] = st->logical[i] = 0;
    }
}

static void z2m_state_destroy(void *raw) {
    ozaki_z2m_state_t *st = raw;
    if (!st) return;
    z_drop_slabs(st);
    free(st);
}

/* Round each request before allocation, including small, non-page-sized arrays. */
static size_t z_charge(__uint128_t n) {
    size_t align = n >= HUGE_BYTES ? HUGE_BYTES : 64;
    if (n > SIZE_MAX - align) return SIZE_MAX;
    return ((size_t)n + align - 1) & ~(align - 1);
}

static ozaki_z2m_state_t *z_state(ozaki_blas_ctx_t *ctx, size_t fixed, size_t max_fixed) {
    void (**destroy)(void *) = NULL;
    void **slot = ozaki_blas_ctx_z2m_slot_internal(ctx, &destroy);
    ozaki_z2m_state_t *st = *slot;
    if (st && (st->fixed < fixed || (max_fixed > 0 && st->fixed > max_fixed))) {
        z2m_state_destroy(st);
        *slot = st = NULL;
    }
    if (!st) {
        st = ozaki_amx_alloc_huge_node(fixed, -1);
        if (!st) return NULL;
        st->fixed = fixed;
        *slot = st;
        if (destroy) *destroy = z2m_state_destroy;
        ozaki_blas_ctx_z2m_set_bytes_fn_internal(ctx, z2m_state_bytes);
        ozaki_blas_ctx_z2m_set_alloc_bytes_fn_internal(ctx, z2m_state_alloc_bytes);
    }
    return st;
}

static const ozaki_z2m_moduli_table_t *z2m_state_get_table(ozaki_z2m_state_t *st, int s) {
    if (!st || s < 2 || s > OZAKI_Z2M_MAX_MODULI) return NULL;
    if (!st->tables_ready[s]) {
        if (ozaki_z2m_moduli_init(s, &st->tables[s]) != 0) return NULL;
        st->tables_ready[s] = 1;
    }
    return &st->tables[s];
}

static const ozaki_amx_moduli_t *z2m_state_get_real_table(ozaki_z2m_state_t *st, int s) {
    if (!st || s < 2 || s > OZAKI_Z4M_MAX_MODULI) return NULL;
    if (!st->real_tables_ready[s]) {
        if (ozaki_amx_init_moduli(s, &st->real_tables[s]) != 0) return NULL;
        st->real_tables_ready[s] = 1;
    }
    return &st->real_tables[s];
}

typedef struct {
    int m, n, nk, k_max;
    bool compact;
    size_t a[2], b, rem[2];
    size_t bytes[3], logical[3]; /* local slabs 0 and 1, optional shared B in 2 */
} z_tiles_t;

static int z_build_tile_cands(int dim, int start_d, bool has_user_cap, int out[32]) {
    int n = 0;
    for (int d = start_d; d && n < 32; d = smaller_tile(d)) out[n++] = d;
    if (!has_user_cap) {
        for (int t = 2; t <= 8 && n < 32; ++t) {
            int b = round_up_i((dim + t - 1) / t, 128);
            if (b < 64 || b > start_d || b >= dim) continue;
            bool dup = false;
            for (int q = 0; q < n; ++q) {
                if (out[q] == b) { dup = true; break; }
            }
            if (!dup) out[n++] = b;
        }
    }
    return n;
}

/* A short final block can use one socket, or shift a 32-row band
 * between sockets. Size each slab for the larger of those two splits. */
static size_t z_layout(z_tiles_t *t, int m, int k_slab, int s, int nt0, int nt1,
                       bool for_4m, bool shared, int *out_m_sock, int out_rows[2]) {
    int rows[2] = {0};
    int blocks[] = {t->m, m % t->m};
    for (int i = 0; i < 2; ++i) {
        int mb = blocks[i];
        int a = nt1 && mb >= 64 ? compute_m_split(mb, nt0, nt1) : mb;
        if (a > rows[0]) rows[0] = a;
        if (mb - a > rows[1]) rows[1] = mb - a;
    }
    if (out_m_sock) *out_m_sock = rows[1] > rows[0] ? rows[1] : rows[0];
    if (out_rows) { out_rows[0] = rows[0]; out_rows[1] = rows[1]; }
    __uint128_t np = round_up_i(t->n, 32), kp = round_up_i(k_slab, 64);
    __uint128_t b = np * kp * s;
    if (b > SIZE_MAX / 2) return SIZE_MAX;
    t->b = (size_t)b;
    t->bytes[2] = shared ? z_charge(2 * b) : 0;
    t->logical[2] = shared ? 2 * t->b : 0;
    __uint128_t total = t->bytes[2];
    for (int i = 0; i < 2 && rows[i]; ++i) {
        __uint128_t mp = round_up_i(rows[i], 32);
        __uint128_t a = mp * kp * s, rem = mp * np * s;
        __uint128_t bytes = 2 * (a + rem + (shared ? 0 : b)) + (for_4m ? 8 * mp * np : 0);
        if (bytes > (24ULL << 30)) return SIZE_MAX;
        t->a[i] = (size_t)a;
        t->rem[i] = (size_t)rem;
        t->bytes[i] = z_charge(bytes);
        total += t->bytes[i];
        t->logical[i] = (size_t)bytes;
    }
    if (total >= SIZE_MAX) return SIZE_MAX;
    return (size_t)total;
}

static size_t z_select_tiles(z_tiles_t *out, int m, int n, int k, int s, int nt0, int nt1,
                             int mt, int nt, bool has_user_cap, bool for_4m, bool split,
                             bool can_bytes, int extra_flags, size_t limit, size_t st_fixed,
                             size_t workers_std, size_t workers_cmp) {
    /* Fast path: single full-K local tile fits std workers.
     * 24 GiB-shrunk uncapped Performance enters K-slab search; Profile B byte_grid
     * handles K > 65536 natively via kc=1024 blocks. */
    bool perf_kslab = !limit && !has_user_cap && can_bytes && (mt < m || nt < n);
    if ((!limit && !perf_kslab) ||
        (limit && mt == m && nt == n && workers_std <= limit && st_fixed <= limit - workers_std)) {
        z_tiles_t t = {.m = mt, .n = nt, .nk = 1, .k_max = k, .compact = false};
        size_t sz = z_layout(&t, m, k, s, nt0, nt1, for_4m, false, NULL, NULL);
        if (sz != SIZE_MAX && (!limit || sz <= limit - workers_std - st_fixed)) {
            *out = t;
            return sz;
        }
    }

    const int kt = (k + 63) / 64;
    const int min_nk = 1;
    const size_t l3_cap = (z_l3_bytes() * 14u) / 15u;
    const int start_m = (!has_user_cap && (limit > 0 || perf_kslab)) ? min_int(m, 16384) : mt;
    const int start_n = (!has_user_cap && (limit > 0 || perf_kslab)) ? min_int(n, 16384) : nt;
    int m_cands[32], n_cands[32];
    int n_mc = z_build_tile_cands(m, start_m, has_user_cap, m_cands);
    int n_nc = z_build_tile_cands(n, start_n, has_user_cap, n_cands);
    size_t required = SIZE_MAX, best_panels = SIZE_MAX;
    __uint128_t best_cost = ~(__uint128_t)0;
    int best_tier = -1, best_nk = 0;
    bool best_shared = true, best_compact = true;

    for (int mi = 0; mi < n_mc; ++mi) {
        int i = m_cands[mi];
        size_t tm = (size_t)(1 + (m - 1) / i);
        size_t nsock = (nt1 > 0 && i >= 64) ? 2u : 1u;
        for (int ni = 0; ni < n_nc; ++ni) {
            int j = n_cands[ni];
            size_t tn = (size_t)(1 + (n - 1) / j);
            size_t panels = tm * tn;
            for (int sh = 0; sh < 2; ++sh) {
                bool shared = (sh != 0);
                if (shared && (perf_kslab || !split || nt0 != nt1 || (i % 64) || (j % 64) || (m % i) || (n % j)))
                    continue;
                int cmp_lim = (limit > 0 && workers_cmp < workers_std) ? 2 : 1;
                for (int cmp = 0; cmp < cmp_lim; ++cmp) {
                    bool compact = (cmp != 0);
                    size_t w_bytes = compact ? workers_cmp : workers_std;
                    size_t avail = SIZE_MAX;
                    if (limit > 0) {
                        if (w_bytes > limit || st_fixed > limit - w_bytes) continue;
                        avail = limit - w_bytes - st_fixed;
                    }
                    z_tiles_t t = {.m = i, .n = j, .nk = 1, .k_max = k, .compact = compact};
                    int m_sock = 0, rows_sock[2] = {0, 0}, k_min = k;
                    size_t size = z_layout(&t, m, k, s, nt0, nt1, for_4m, shared, &m_sock, rows_sock);
                    if (min_nk > 1 || size == SIZE_MAX || size > avail) {
                        if (kt <= 1) continue;
                        int off_hi = 0, len_hi = 0;
                        ozaki_k_slab_span(k, kt, 0, &off_hi, &len_hi);
                        size_t sz_hi = z_layout(&t, m, len_hi, s, nt0, nt1, for_4m, shared, &m_sock, rows_sock);
                        if (sz_hi == SIZE_MAX || sz_hi > avail) continue;
                        int lo = min_nk > 2 ? min_nk : 2, hi = kt;
                        while (lo < hi) {
                            int mid = lo + (hi - lo) / 2;
                            int off_m = 0, len_m = 0;
                            ozaki_k_slab_span(k, mid, 0, &off_m, &len_m);
                            z_tiles_t probe = {.m = i, .n = j};
                            size_t sz_m = z_layout(&probe, m, len_m, s, nt0, nt1, for_4m, shared, NULL, NULL);
                            if (sz_m != SIZE_MAX && sz_m <= avail) hi = mid;
                            else lo = mid + 1;
                        }
                        int off0 = 0, len0 = 0, off_last = 0;
                        ozaki_k_slab_span(k, lo, 0, &off0, &len0);
                        ozaki_k_slab_span(k, lo, lo - 1, &off_last, &k_min);
                        t = (z_tiles_t){.m = i, .n = j, .nk = lo, .k_max = len0, .compact = compact};
                        size = z_layout(&t, m, len0, s, nt0, nt1, for_4m, shared, &m_sock, rows_sock);
                        if (size == SIZE_MAX || size > avail) continue;
                    }
                    if (shared && t.b < HUGE_BYTES / 2) continue;

                    int bok = 0;
                    int s_rows[2] = {0, 0}, s_nt[2] = {0, 0}, s_ml3[2] = {0, 0}, s_fl[2] = {0, 0};
                    int n_active = 1;
                    if (!nt1 || nt0 == nt1 || rows_sock[1] <= 0) {
                        s_rows[0] = (!nt1 || rows_sock[1] <= 0) ? rows_sock[0] : m_sock;
                        s_nt[0] = nt0;
                    } else {
                        n_active = 2;
                        s_rows[0] = rows_sock[0]; s_nt[0] = nt0;
                        s_rows[1] = rows_sock[1]; s_nt[1] = nt1;
                    }
                    if (can_bytes) {
                        bok = 1;
                        for (int sock = 0; sock < n_active; ++sock) {
                            if (!ozaki_blas_select_byte_grid_internal(
                                    s_nt[sock], s_rows[sock], j, t.k_max, extra_flags,
                                    NULL, &s_ml3[sock], &s_fl[sock]) ||
                                (k_min != t.k_max && !ozaki_blas_select_byte_grid_internal(
                                    s_nt[sock], s_rows[sock], j, k_min, extra_flags,
                                    NULL, NULL, NULL))) {
                                bok = 0;
                                break;
                            }
                        }
                    }
                    size_t nm = 1u, nn = 1u;
                    int w_col = 0, pm = 0;
                    bool l3_a = false;
                    if (bok) {
                        int n_t = (j - 1) / 32 + 1;
                        for (int sock = 0; sock < n_active; ++sock) {
                            int m_t = (s_rows[sock] - 1) / 32 + 1;
                            int ml3_s = ozaki_byte_l2_refine_ml3_l2(
                                m_t, n_t, s_nt[sock], s_fl[sock], 1024, compact ? 256u : 512u,
                                s_ml3[sock], ozaki_amx_l2_kib(), NULL);
                            int sb_r = ml3_s & 0xFFFF, sb_c = (ml3_s >> 16) & 0x7FFF;
                            int pm_s = (s_fl[sock] >> 4) & 0xF;
                            int pn_s = pm_s > 0 ? s_nt[sock] / pm_s : s_nt[sock];
                            size_t nm_s = (sb_r > 0) ? (size_t)(1 + (m_t - 1) / sb_r) : 1u;
                            size_t nn_s = (sb_c > 0) ? (size_t)(1 + (n_t - 1) / sb_c) : 1u;
                            int w_s = 0;
                            if (sb_c > 0 && pn_s > 0) {
                                int eff_c = sb_c < n_t ? sb_c : n_t;
                                w_s = 1 + (eff_c - 1) / pn_s;
                            }
                            bool l3_a_s = false;
                            if (nm_s == 1u) {
                                if (nn_s <= 1u) {
                                    l3_a_s = true;
                                } else {
                                    size_t a_b = (size_t)m_t * 32u * (size_t)t.k_max;
                                    size_t b_sb = (size_t)(sb_c < n_t ? sb_c : n_t) * 32u * (size_t)t.k_max;
                                    if (a_b + b_sb <= l3_cap) l3_a_s = true;
                                }
                            }
                            if (sock == 0) {
                                nm = nm_s; nn = nn_s; w_col = w_s; pm = pm_s; l3_a = l3_a_s;
                            } else {
                                if (nm_s > nm) nm = nm_s;
                                if (nn_s > nn) nn = nn_s;
                                if (w_s < w_col) w_col = w_s;
                                if (pm_s > pm) pm = pm_s;
                                l3_a = l3_a && l3_a_s;
                            }
                        }
                    }

                    /* Physical DRAM + encode + modular K-slab residue traffic model. */
                    __uint128_t enc_a_num, enc_b_num, enc_den = 1u;
                    bool exact_m = !(m % i), exact_n = !(n % j);
                    if (t.nk == 1) {
                        bool reuse_a = nt1 > 0 && nt0 == nt1 && !(i % 64) && exact_m && exact_n;
                        enc_a_num = reuse_a ? (__uint128_t)(panels - (tn - 1u)) * (size_t)i
                                            : (__uint128_t)tn * (size_t)m;
                        enc_b_num = (size_t)n;
                    } else {
                        size_t nk = (size_t)t.nk;
                        size_t pass_slabs = for_4m ? (2u * nk - 1u) : nk;
                        if (tm == 1u) {
                            enc_b_num = (__uint128_t)n * pass_slabs;
                            enc_a_num = exact_n
                                ? (__uint128_t)(tn * pass_slabs - (tn - 1u)) * (size_t)m
                                : (__uint128_t)tn * pass_slabs * (size_t)m;
                        } else {
                            enc_a_num = (__uint128_t)tn * pass_slabs * (size_t)m;
                            enc_b_num = exact_m
                                ? (__uint128_t)(tm * pass_slabs - (tm - 1u)) * (size_t)n
                                : (__uint128_t)tm * pass_slabs * (size_t)n;
                        }
                        enc_den = nk;
                    }
                    /* Scaled by 2 for exact 3.5x shared-B UPI cost (7 vs 4) and L3-hit A reuse. */
                    __uint128_t pass_mult = for_4m ? 2u : 1u;
                    __uint128_t a_passes = 2u * (__uint128_t)tn * (l3_a ? (nn + 1u) : (2u * nn));
                    __uint128_t b_amx = pass_mult * (shared ? 7u : 4u) *
                                        (__uint128_t)nsock * tm * nm * (size_t)n * (size_t)k;
                    __uint128_t amx_cost = pass_mult * a_passes * (size_t)m * (size_t)k + b_amx;
                    __uint128_t enc_cost = (8u * (enc_a_num + enc_b_num) * (size_t)k) / enc_den;
                    __uint128_t crem_cost = 4u * (__uint128_t)(t.nk - 1) * pass_mult *
                                            (size_t)m * (size_t)n;
                    __uint128_t cost = amx_cost + enc_cost + crem_cost;
                    if (bok && w_col > 0 && w_col < 12)
                        cost += (amx_cost * (size_t)(12 - w_col)) / 16u;
                    if (bok && pm > 2)
                        cost += (b_amx * (size_t)(pm - 2)) / 4u;

                    int tier = bok ? ((!shared && w_col >= 12) ? 3 : 2) : 0;
                    __uint128_t passes = (__uint128_t)panels * (size_t)t.nk;
                    __uint128_t best_passes = (__uint128_t)best_panels * (size_t)best_nk;
                    bool better = (required == SIZE_MAX) ? true :
                        tier != best_tier ? tier > best_tier :
                        cost != best_cost ? cost < best_cost :
                        shared != best_shared ? !shared :
                        compact != best_compact ? !compact :
                        passes != best_passes ? passes < best_passes :
                        t.nk != best_nk ? t.nk < best_nk :
                        panels != best_panels ? panels < best_panels : j > out->n;
                    if (better) {
                        required = size;
                        best_tier = tier;
                        best_shared = shared;
                        best_cost = cost;
                        best_compact = compact;
                        best_panels = panels;
                        best_nk = t.nk;
                        *out = t;
                    }
                    if (!compact && t.nk == 1 && bok) break;
                }
            }
        }
    }
    return required;
}

static size_t z_min_required_bytes(int m, int n, int k, int s, int nt0, int nt1,
                                   bool for_4m, size_t fixed, size_t workers_cmp) {
    if (fixed == SIZE_MAX || workers_cmp == SIZE_MAX || fixed > SIZE_MAX - workers_cmp)
        return 0u;
    int im = m < 64 ? m : 64, jn = n < 64 ? n : 64, km = k < 64 ? k : 64;
    int eff0 = nt0, eff1 = nt1;
    ozaki_select_concurrency(for_4m ? OZAKI_OP_ZGEMM_4M : OZAKI_OP_ZGEMM_2M,
                             m, n, k, s, nt0, nt1, &eff0, &eff1);
    z_tiles_t t = {.m = im, .n = jn, .nk = (k + 63) / 64, .k_max = km, .compact = true};
    size_t sz = z_layout(&t, m, km, s, eff0, eff1, for_4m, false, NULL, NULL);
    if (sz == SIZE_MAX || sz > SIZE_MAX - workers_cmp - fixed) return 0u;
    return workers_cmp + fixed + sz;
}

static int run_z_task_pair(ozaki_blas_ctx_t *ctx,
                           ozaki_amx_plan_t *plan0, ozaki_amx_plan_t *plan1,
                           ozaki_amx_worker_fn_t fn, void *raw0, void *raw1, bool check_err);

static int z_materialize(ozaki_blas_ctx_t *ctx, ozaki_amx_plan_t *plan0, ozaki_amx_plan_t *plan1,
                         ozaki_z2m_state_t *st, const z_tiles_t *t, size_t available,
                         int node0, int node1, z2m_sock_ws_t ws[2]) {
    const int nodes[] = {node0, node1, INTERLEAVE_NODES};
    size_t keep = 0;
    for (int i = 0; i < 3; ++i)
        keep += st->bytes[i] > t->bytes[i] ? st->bytes[i] : t->bytes[i];
    /* Drop incompatible slabs before growing any other slab. */
    for (int i = 0; i < 3; ++i) {
        if (!t->bytes[i] || st->bytes[i] < t->bytes[i] || (keep > available && st->bytes[i] > t->bytes[i])) {
            free(st->slab[i]);
            st->slab[i] = NULL;
            st->bytes[i] = st->logical[i] = 0;
        }
    }
    uint8_t *fresh_ptr[3] = {NULL, NULL, NULL};
    size_t fresh_sz[3] = {0, 0, 0};
    bool s2_interleaved = false;
    for (int i = 0; i < 3; ++i) {
        if (!st->slab[i] && t->bytes[i]) {
            fresh_ptr[i] = ozaki_amx_alloc_huge_node_raw(t->bytes[i], nodes[i], &fresh_sz[i]);
            if (fresh_ptr[i] && i == 2) s2_interleaved = true;
            if (!fresh_ptr[i] && i == 2)
                fresh_ptr[i] = ozaki_amx_alloc_huge_node_raw(t->bytes[i], node0, &fresh_sz[i]);
            if (!fresh_ptr[i]) {
                for (int j = 0; j < i; ++j) free(fresh_ptr[j]);
                return -1;
            }
        }
    }
    if (fresh_sz[0] || fresh_sz[1]) {
        ozaki_zero_range_t r0 = {fresh_ptr[0], fresh_sz[0]};
        ozaki_zero_range_t r1 = {fresh_ptr[1], fresh_sz[1]};
        if (fresh_sz[0] && fresh_sz[1] && plan1) {
            (void)run_z_task_pair(ctx, plan0, plan1, ozaki_amx_zero_range_task, &r0, &r1, false);
        } else if (fresh_sz[0]) {
            ozaki_amx_plan_run(plan0, ozaki_amx_zero_range_task, &r0);
        } else {
            ozaki_amx_plan_run(plan1 ? plan1 : plan0, ozaki_amx_zero_range_task, &r1);
        }
    }
    if (fresh_sz[2]) {
        size_t half = ((fresh_sz[2] / 2u) / (size_t)HUGE_BYTES) * (size_t)HUGE_BYTES;
        if (s2_interleaved && plan1 && half > 0u && half < fresh_sz[2]) {
            ozaki_zero_range_t r0 = {fresh_ptr[2], half};
            ozaki_zero_range_t r1 = {fresh_ptr[2] + half, fresh_sz[2] - half};
            (void)run_z_task_pair(ctx, plan0, plan1, ozaki_amx_zero_range_task, &r0, &r1, false);
        } else {
            ozaki_zero_range_t r0 = {fresh_ptr[2], fresh_sz[2]};
            ozaki_amx_plan_run(plan0, ozaki_amx_zero_range_task, &r0);
        }
    }
    for (int i = 0; i < 3; ++i) {
        if (fresh_ptr[i]) {
            st->slab[i] = fresh_ptr[i];
            st->bytes[i] = t->bytes[i];
        }
        if (t->logical[i] > st->logical[i]) st->logical[i] = t->logical[i];
    }
    for (int i = 0; i < 2 && t->a[i]; ++i) {
        z2m_sock_ws_t *w = &ws[i];
        uint8_t *p = st->slab[i];
        w->a_plus = (int8_t *)p;
        w->a_minus = w->a_plus + t->a[i];
        p += 2 * t->a[i];
        w->b_plus = (int8_t *)(t->bytes[2] ? st->slab[2] : p);
        w->b_minus = w->b_plus + t->b;
        if (!t->bytes[2]) p += 2 * t->b;
        w->c_rem_bytes = t->rem[i];
        w->c_rem_plus = p;
        w->c_rem_minus = p + t->rem[i];
        w->q_re_tmp = (double *)(p + 2 * t->rem[i]);
    }
    return 0;
}

static void compute_z2m_outer_tile_dims(const ozaki_blas_ctx_t *ctx, int use_dual,
                                        int M, int N, int K, int s, int for_4m,
                                        int *out_m_tile, int *out_n_tile,
                                        bool *out_has_user_cap) {
    int cap_m = 0, cap_n = 0;
    ozaki_blas_ctx_tile_caps_internal(ctx, &cap_m, &cap_n);

    int has_env = 0;
    int env_tile = ozaki_parse_env_int("OZAKI_Z2M_MAX_TILE", 0, &has_env);
    if (has_env && env_tile > 0) {
        int cap = normalize_tile_cap(env_tile);
        cap_m = cap;
        cap_n = cap;
    }
    bool has_user_cap = (cap_m > 0 || cap_n > 0);
    if (out_has_user_cap) *out_has_user_cap = has_user_cap;

    int m_tile = (cap_m > 0) ? cap_m : ((M > 16384) ? 16384 : M);
    int n_tile = (cap_n > 0) ? cap_n : ((N > 16384) ? 16384 : N);
    if (m_tile < 64 && M >= 64) m_tile = 64;
    if (n_tile < 64 && N >= 64) n_tile = 64;
    if (m_tile > M) m_tile = M;
    if (n_tile > N) n_tile = N;

    /* Enforce <= 24 GiB per-socket workspace budget cleanly for huge K / N */
    const size_t max_sock_budget = 24ULL << 30;
    int kp = round_up_i(K < 64 ? 64 : K, 64);
    for (;;) {
        int ms = use_dual ? ((m_tile + 1) / 2) : m_tile;
        int mp = round_up_i(ms < 32 ? 32 : ms, 32);
        int np = round_up_i(n_tile < 32 ? 32 : n_tile, 32);
        __uint128_t bytes = 2 * (__uint128_t)s * ((size_t)(mp + (size_t)np) * kp + (size_t)mp * np);
        if (for_4m) bytes += (__uint128_t)8 * mp * np;
        if (bytes <= max_sock_budget) break;
        /* Single-socket without explicit caps: halve M first (unless N > 2*M)
         * to keep outer N-strips wide and avoid re-encoding A across N-tiles. */
        bool halve_n = (!use_dual && !has_user_cap)
            ? (n_tile > 128 && (m_tile <= 128 || (int64_t)n_tile > (int64_t)m_tile * 2))
            : (n_tile >= m_tile && n_tile > 128);
        if (halve_n) {
            n_tile = ((n_tile / 2) / 32) * 32;
            if (n_tile < 64) n_tile = 64;
        } else if (m_tile > 128) {
            m_tile = ((m_tile / 2) / 32) * 32;
            if (m_tile < 64) m_tile = 64;
        } else {
            break;
        }
    }

    *out_m_tile = m_tile;
    *out_n_tile = n_tile;
}

#include "complex/pack.inc"
#include "complex/crt.inc"
/* ============================================================================
 * 6. Parallel complex scaling of C
 * ============================================================================ */

typedef struct {
    int M, N, ldc;
    ozaki_complex64_t beta;
    ozaki_complex64_t *C;
} z_scale_c_ctx_t;

static void task_z_scale_c(ozaki_amx_plan_t *plan, int tid, void *raw_ctx) {
    (void)tid;
    z_scale_c_ctx_t *ctx = (z_scale_c_ctx_t *)raw_ctx;
    const int M = ctx->M, N = ctx->N, ldc = ctx->ldc;
    const bool beta_zero = (ctx->beta.re == 0.0 && ctx->beta.im == 0.0);
    const bool beta_one  = (ctx->beta.re == 1.0 && ctx->beta.im == 0.0);
    if (beta_one) return;

    const int CHUNK = 16;
    const int n_chunks = (M + CHUNK - 1) / CHUNK;
    const __m512i idx_lo = _mm512_setr_epi64(0, 8, 1, 9, 2, 10, 3, 11);
    const __m512i idx_hi = _mm512_setr_epi64(4, 12, 5, 13, 6, 14, 7, 15);
    const __m512d v_br = _mm512_set1_pd(ctx->beta.re);
    const __m512d v_bi = _mm512_set1_pd(ctx->beta.im);

    size_t serial = 0;
    for (;;) {
        size_t c = plan ? ozaki_amx_plan_next_item(plan) : serial++;
        if ((int)c >= n_chunks) break;
        int i0 = (int)c * CHUNK;
        int i1 = (i0 + CHUNK < M) ? (i0 + CHUNK) : M;
        if (beta_zero) {
            for (int i = i0; i < i1; ++i) {
                memset(ctx->C + (size_t)i * (size_t)ldc, 0, (size_t)N * sizeof(ozaki_complex64_t));
            }
        } else {
            for (int i = i0; i < i1; ++i) {
                ozaki_complex64_t *row = ctx->C + (size_t)i * (size_t)ldc;
                int j = 0;
                for (; j + 8 <= N; j += 8) {
                    __m512d cr, ci;
                    load_z8(row + j, 8, &cr, &ci);
                    __m512d or_d = _mm512_fmsub_pd(v_br, cr, _mm512_mul_pd(v_bi, ci));
                    __m512d oi_d = _mm512_fmadd_pd(v_br, ci, _mm512_mul_pd(v_bi, cr));
                    double *dp = (double *)(row + j);
                    _mm512_storeu_pd(dp,     _mm512_permutex2var_pd(or_d, idx_lo, oi_d));
                    _mm512_storeu_pd(dp + 8, _mm512_permutex2var_pd(or_d, idx_hi, oi_d));
                }
                for (; j < N; ++j) {
                    double cr = row[j].re, ci = row[j].im;
                    row[j].re = ctx->beta.re * cr - ctx->beta.im * ci;
                    row[j].im = ctx->beta.re * ci + ctx->beta.im * cr;
                }
            }
        }
    }
}

/* ============================================================================
 * 7. Dual-Socket Coordinator Thunks & Tuning Helpers
 * ============================================================================ */

typedef struct {
    ozaki_amx_plan_t *plan;
    ozaki_amx_worker_fn_t fn;
    void *ctx;
} s1_run_task_args_t;

static void s1_run_task_thunk(void *raw) {
    s1_run_task_args_t *a = (s1_run_task_args_t *)raw;
    ozaki_amx_plan_run(a->plan, a->fn, a->ctx);
}

static int run_z_task_pair(ozaki_blas_ctx_t *ctx,
                           ozaki_amx_plan_t *plan0, ozaki_amx_plan_t *plan1,
                           ozaki_amx_worker_fn_t fn, void *raw0, void *raw1, bool check_err) {
    s1_run_task_args_t task1 = {plan1, fn, raw1};
    if (plan1) ozaki_blas_ctx_s1_launch_internal(ctx, s1_run_task_thunk, &task1);
    ozaki_amx_plan_run(plan0, fn, raw0);
    if (plan1) ozaki_blas_ctx_s1_wait_internal(ctx);
    return (check_err && (ozaki_amx_plan_get_err(plan0) != 0 ||
                          (plan1 && ozaki_amx_plan_get_err(plan1) != 0))) ? -1 : 0;
}

typedef struct {
    ozaki_amx_plan_t *plan;
    const ozaki_amx_moduli_t *tbl;
    int M, N, K;
    const int8_t *a0, *b0;
    uint8_t *rem0;
    const int8_t *a1, *b1;
    uint8_t *rem1;
    size_t c_rem_bytes;
    ozaki_amx_config_t cfg;
    int ml3;
    int flags;
    int accum_rem;
    ozaki_amx_worker_fn_t post_fn;
    void *post_ctx;
    double amx_ms;
    double crt_ms;
    int rc;
} s1_mod_dual_args_t;

static void s1_mod_dual_thunk(void *raw) {
    s1_mod_dual_args_t *a = (s1_mod_dual_args_t *)raw;
    a->rc = ozaki_amx_mod_gemm_dual_internal(
        a->plan, a->tbl, a->M, a->N, a->K,
        a->a0, a->b0, a->rem0, a->a1, a->b1, a->rem1,
        a->c_rem_bytes, &a->cfg, a->ml3, a->flags, a->accum_rem,
        a->post_fn, a->post_ctx, &a->amx_ms, &a->crt_ms);
}

/* ============================================================================
 * 8. Dual-socket 2M / Direct 4M execution
 * ============================================================================ */

/* Striped single-dispatch B scan matching tiled encB's per-strip socket split.
 * Keeps z_scale_ctx_t untouched and preserves exact 32-column AVX-512 FMA chunks. */
typedef struct {
    z_scale_ctx_t base;
    int strip_n;
    int side;
    bool columns;
    bool for_4m;
} z_scale_striped_ctx_t;

static void task_z_scale_striped(ozaki_amx_plan_t *plan, int tid, void *raw) {
    z_scale_striped_ctx_t *sc = raw;
    z_scale_vectors(plan, tid, &sc->base, sc->columns, sc->for_4m, sc->strip_n, sc->side);
}

static int run_z_scale_ab_locked(
    ozaki_blas_ctx_t *ctx, ozaki_amx_plan_t *plan0, ozaki_amx_plan_t *plan1,
    bool for_4m, int is_trans_a, int is_trans_b, int M, int N, int K,
    const ozaki_complex64_t *A, int lda, const ozaki_complex64_t *B, int ldb,
    double log2_budget, z_scale_set_t mu0, z_scale_set_t mu1, int mp0, int mp1,
    z_scale_set_t nu, int np, int b_strip_n, bool split_b, int *gap_a, int *gap_b,
    double *out_scale_a_ms, double *out_scale_b_ms, z_pack_ctx_t *early) {
    ozaki_amx_worker_fn_t rows = for_4m ? task_z4m_scale_rows : task_z2m_scale_rows;
    ozaki_amx_worker_fn_t cols = for_4m ? task_z4m_scale_cols : task_z2m_scale_cols;

    double ta0 = now_ms();
    ozaki_amx_plan_t *plan_a1 = M >= 64 ? plan1 : NULL;
    int m0 = plan_a1 ? compute_m_split(M, ozaki_amx_plan_active_nthreads(plan0),
                                        ozaki_amx_plan_active_nthreads(plan1)) : M;
    int m1 = M - m0;
    const ozaki_complex64_t *A1 = plan_a1
        ? A + (is_trans_a ? (size_t)m0 : (size_t)m0 * (size_t)lda) : NULL;
    z_scale_ctx_t ca0 = {m0, K, lda, 0, m0, log2_budget, A, mp0, mu0, 0, 0};
    z_scale_ctx_t ca1 = {m1, K, lda, 0, m1, log2_budget, A1, mp1, mu1, 0, 0};
    int err;
    if (early) {
        early[0].scan = &ca0;
        if (plan_a1) early[1].scan = &ca1;
        err = run_z_task_pair(ctx, plan0, plan_a1, task_z2m_enc_a_notrans, early, early + 1, true);
    } else {
        err = run_z_task_pair(ctx, plan0, plan_a1, is_trans_a ? cols : rows, &ca0, &ca1, true);
    }
    int ga0 = for_4m ? 0 : atomic_load_explicit(&ca0.max_gap_bits, memory_order_relaxed);
    int ga1 = for_4m || !plan_a1 ? 0 : atomic_load_explicit(&ca1.max_gap_bits, memory_order_relaxed);
    int sa0 = atomic_load_explicit(&ca0.max_spread_bits, memory_order_relaxed);
    int sa1 = plan_a1 ? atomic_load_explicit(&ca1.max_spread_bits, memory_order_relaxed) : 0;
    if (out_scale_a_ms) *out_scale_a_ms = now_ms() - ta0;
    if (err != 0) return err;

    int thresh = ozaki_amx_illcond_spread_threshold();
    if (!B) {
        /* Fixed 2M has no AUTO retry. Only A needs a fresh spread check. */
        return thresh > 0 && (sa0 >= thresh || sa1 >= thresh) ? OZAKI_AMX_ERR_ILLCOND : 0;
    }

    double tb0 = now_ms();
    ozaki_amx_plan_t *plan_b1 = N >= 64 ? plan1 : NULL;
    int gb0 = 0, gb1 = 0, sb0 = 0, sb1 = 0;
    if (plan_b1 && split_b && b_strip_n >= 64 && (b_strip_n % 32) == 0 && b_strip_n < N) {
        z_scale_striped_ctx_t sc0 = {
            {N, K, ldb, 0, N, log2_budget, B, np, nu, 0, 0}, b_strip_n, 0, !is_trans_b, for_4m
        };
        z_scale_striped_ctx_t sc1 = {
            {N, K, ldb, 0, N, log2_budget, B, np, nu, 0, 0}, b_strip_n, 1, !is_trans_b, for_4m
        };
        err = run_z_task_pair(ctx, plan0, plan_b1, task_z_scale_striped, &sc0, &sc1, true);
        gb0 = for_4m ? 0 : atomic_load_explicit(&sc0.base.max_gap_bits, memory_order_relaxed);
        gb1 = for_4m ? 0 : atomic_load_explicit(&sc1.base.max_gap_bits, memory_order_relaxed);
        sb0 = atomic_load_explicit(&sc0.base.max_spread_bits, memory_order_relaxed);
        sb1 = atomic_load_explicit(&sc1.base.max_spread_bits, memory_order_relaxed);
    } else {
        int j_half = plan_b1 ? z_panel_cut(N) : N;
        z_scale_ctx_t cb0 = {N, K, ldb, 0, j_half, log2_budget, B, np, nu, 0, 0};
        z_scale_ctx_t cb1 = {N, K, ldb, j_half, N, log2_budget, B, np, nu, 0, 0};
        err = run_z_task_pair(ctx, plan0, plan_b1, is_trans_b ? rows : cols, &cb0, &cb1, true);
        gb0 = for_4m ? 0 : atomic_load_explicit(&cb0.max_gap_bits, memory_order_relaxed);
        gb1 = for_4m || !plan_b1 ? 0 : atomic_load_explicit(&cb1.max_gap_bits, memory_order_relaxed);
        sb0 = atomic_load_explicit(&cb0.max_spread_bits, memory_order_relaxed);
        sb1 = plan_b1 ? atomic_load_explicit(&cb1.max_spread_bits, memory_order_relaxed) : 0;
    }
    if (out_scale_b_ms) *out_scale_b_ms = now_ms() - tb0;
    if (err != 0) return err;

    if (thresh > 0 && (sa0 >= thresh || sa1 >= thresh || sb0 >= thresh || sb1 >= thresh)) {
        return OZAKI_AMX_ERR_ILLCOND;
    }
    if (gap_a) *gap_a = ga0 > ga1 ? ga0 : ga1;
    if (gap_b) *gap_b = gb0 > gb1 ? gb0 : gb1;
    return 0;
}

static inline bool z_sb_order_blocks_bytes(void) {
    int has_zsbo = 0;
    int zsbo = ozaki_parse_env_int("OZAKI_Z_SB_ORDER", 0, &has_zsbo);
    return has_zsbo && zsbo == 0;
}

static inline int apply_z_sb_order_flags(int flags, int extra_flags, int N) {
    if (extra_flags > 0) flags |= extra_flags;
    if (N >= 10240) flags |= 16384;
    int has_zsbo = 0;
    int zsbo = ozaki_parse_env_int("OZAKI_Z_SB_ORDER", 0, &has_zsbo);
    if (has_zsbo) {
        if (zsbo != 0) flags |= 16384;
        else flags &= ~16384;
    }
    return flags;
}

typedef struct {
    double enc_a_ms, scale_b_ms, enc_b_ms, amx_ms, crt_ms;
} zgemm_timing_t;

static int run_z_mod_dual_pair(ozaki_blas_ctx_t *ctx,
                               s1_mod_dual_args_t *g0, s1_mod_dual_args_t *g1,
                               zgemm_timing_t *time) {
    double t0 = now_ms();
    g1->rc = 0;
    g0->amx_ms = g0->crt_ms = 0.0;
    g1->amx_ms = g1->crt_ms = 0.0;
    if (g1->plan) ozaki_blas_ctx_s1_launch_internal(ctx, s1_mod_dual_thunk, g1);
    int rc0 = ozaki_amx_mod_gemm_dual_internal(
        g0->plan, g0->tbl, g0->M, g0->N, g0->K,
        g0->a0, g0->b0, g0->rem0, g0->a1, g0->b1, g0->rem1,
        g0->c_rem_bytes, &g0->cfg, g0->ml3, g0->flags, g0->accum_rem,
        g0->post_fn, g0->post_ctx, &g0->amx_ms, &g0->crt_ms);
    if (g1->plan) ozaki_blas_ctx_s1_wait_internal(ctx);
    if (rc0 != 0 || g1->rc != 0) return -1;
    double wall = now_ms() - t0;
    double amx_sum = g0->amx_ms + (g1->plan ? g1->amx_ms : 0.0);
    double crt_sum = g0->crt_ms + (g1->plan ? g1->crt_ms : 0.0);
    double tot = amx_sum + crt_sum;
    double share = (tot > 0.0) ? (amx_sum / tot) : 1.0;
    time->amx_ms += wall * share;
    time->crt_ms += wall * (1.0 - share);
    return 0;
}

/* phase_mode: 0 = full single-K (2M or 4M both pairs),
 * 1 = K-slab Pass1+2 (2M or 4M Q_re), 2 = K-slab 4M Pass3+4 (Q_im). */
static int run_z_tile_pack_and_compute_locked(
    ozaki_blas_ctx_t *ctx, z2m_sock_ws_t ws[2],
    ozaki_amx_plan_t *plan0, ozaki_amx_plan_t *plan1,
    const ozaki_amx_moduli_t *rtbl, const ozaki_z2m_moduli_table_t *ztbl,
    int use_dual, int dual_b_mode_eff, int extra_flags,
    int is_trans_a, int conj_a, int is_trans_b, int conj_b,
    int M, int N, int K,
    ozaki_complex64_t alpha, const ozaki_complex64_t *A, int lda,
    const ozaki_complex64_t *B, int ldb,
    ozaki_complex64_t beta, ozaki_complex64_t *C, int ldc,
    int skip_enc_b, int *io_packed_b_kc, int *io_packed_b_dual,
    int row1, int m0_override, int accum_rem, int phase_mode, bool do_crt,
    zgemm_timing_t *time) {
    const int Kp = round_up_i(K, 64);
    const int Np = round_up_i(N, 32);
    const int K_tiles = Kp / 64;
    const int nt0 = ozaki_amx_plan_active_nthreads(plan0);
    const int nt1 = (use_dual && plan1) ? ozaki_amx_plan_active_nthreads(plan1) : 0;
    const int do_dual = (use_dual && plan1 && M >= 64);

    int M0 = do_dual ? ((m0_override > 0) ? m0_override : compute_m_split(M, nt0, nt1)) : M;
    int M1 = do_dual ? (M - M0) : 0;
    int Mp0 = round_up_i(M0, 32);
    int Mp1 = do_dual ? round_up_i(M1, 32) : 0;

    ozaki_amx_config_t cfg0 = {0}, cfg1 = {0};
    int ml3_0 = -1, flags0 = 11;
    int ml3_1 = -1, flags1 = 11;
    bool full_win = nt0 == ozaki_amx_plan_nthreads(plan0) &&
                    !ozaki_amx_plan_active_start_tid(plan0) &&
                    (!do_dual || (nt1 == ozaki_amx_plan_nthreads(plan1) &&
                                  !ozaki_amx_plan_active_start_tid(plan1)));
    bool use_bytes = false;
    if (OZAKI_ASM_PROFILE == OZAKI_ASM_B && !z_sb_order_blocks_bytes() && full_win) {
        if (!do_dual || nt0 == nt1) {
            int m_sock = (do_dual && M1 > M0) ? M1 : M0;
            if (ozaki_blas_select_byte_grid_internal(nt0, m_sock, N, K, extra_flags,
                                                     &cfg0, &ml3_0, &flags0)) {
                int base_ml3 = ml3_0;
                ml3_0 = ozaki_byte_l2_refine_ml3_l2(
                    Mp0 / 32, Np / 32, nt0, flags0, cfg0.kc,
                    ozaki_amx_plan_scratch_tiles(plan0), base_ml3, ozaki_amx_l2_kib(), NULL);
                if (do_dual) {
                    cfg1 = cfg0;
                    flags1 = flags0;
                    ml3_1 = ozaki_byte_l2_refine_ml3_l2(
                        Mp1 / 32, Np / 32, nt1, flags1, cfg1.kc,
                        ozaki_amx_plan_scratch_tiles(plan1), base_ml3, ozaki_amx_l2_kib(), NULL);
                }
                use_bytes = true;
            }
        } else if (ozaki_blas_select_byte_grid_internal(nt0, M0, N, K, extra_flags,
                                                        &cfg0, &ml3_0, &flags0) &&
                   ozaki_blas_select_byte_grid_internal(nt1, M1, N, K, extra_flags,
                                                        &cfg1, &ml3_1, &flags1) &&
                   cfg0.kc == cfg1.kc) {
            ml3_0 = ozaki_byte_l2_refine_ml3_l2(
                Mp0 / 32, Np / 32, nt0, flags0, cfg0.kc,
                ozaki_amx_plan_scratch_tiles(plan0), ml3_0, ozaki_amx_l2_kib(), NULL);
            ml3_1 = ozaki_byte_l2_refine_ml3_l2(
                Mp1 / 32, Np / 32, nt1, flags1, cfg1.kc,
                ozaki_amx_plan_scratch_tiles(plan1), ml3_1, ozaki_amx_l2_kib(), NULL);
            use_bytes = true;
        }
    }
    if (!use_bytes) {
        ozaki_blas_select_tuning(nt0, do_dual ? 2 : 1, M0, N, K, &cfg0, &ml3_0, &flags0);
        flags0 = apply_z_sb_order_flags(flags0, extra_flags, N);
        if (do_dual) {
            ozaki_blas_select_tuning(nt1, 2, M1, N, K, &cfg1, &ml3_1, &flags1);
            flags1 = apply_z_sb_order_flags(flags1, extra_flags, N);
        }
    }
    int kc_eff = compute_kc_eff(cfg0.kc, Kp);
    int kc_tiles = kc_eff / 64;
    cfg0.kc = kc_eff;
    cfg1.kc = kc_eff;

    if (!row1) row1 = M0;
    z2m_sock_ws_t *ws0 = &ws[0];
    z2m_sock_ws_t *ws1 = &ws[1];

    ozaki_amx_plan_t *active_plan1 = do_dual ? plan1 : NULL;
    bool really_skip_b = skip_enc_b &&
                         (!io_packed_b_kc || *io_packed_b_kc == kc_eff) &&
                         (!io_packed_b_dual || *io_packed_b_dual == do_dual);
    if (!really_skip_b) {
        if (!B) return -1; /* KC changed and the original B is unavailable. */
        double teb0 = now_ms();
        ozaki_amx_worker_fn_t fn_eb = ztbl
            ? (is_trans_b ? task_z2m_enc_b_trans : task_z2m_enc_b_notrans)
            : (is_trans_b ? task_z4m_enc_b_trans : task_z4m_enc_b_notrans);
        int n_panels = Np / 32;
        bool split_b = do_dual && dual_b_mode_eff != OZAKI_DUAL_B_DUP && n_panels >= 2;
        bool copy_b = split_b && ws0->b_plus != ws1->b_plus;
        int j_half = z_panel_cut(Np);
        z_pack_ctx_t eb0 = {
            N, K, Np, Kp, K_tiles, kc_tiles, ldb, conj_b,
            0, split_b ? j_half : Np, B,
            ws0->b_plus, ws0->b_minus, copy_b ? ws1->b_plus : NULL, copy_b ? ws1->b_minus : NULL,
            {rtbl, ztbl, ws0->cols}, NULL
        };
        z_pack_ctx_t eb1 = {
            N, K, Np, Kp, K_tiles, kc_tiles, ldb, conj_b,
            split_b ? j_half : 0, Np, B,
            ws1->b_plus, ws1->b_minus, copy_b ? ws0->b_plus : NULL, copy_b ? ws0->b_minus : NULL,
            {rtbl, ztbl, ws1->cols}, NULL
        };
        if (run_z_task_pair(ctx, plan0, active_plan1, fn_eb, &eb0, &eb1, true) != 0) return -1;
        if (io_packed_b_kc) *io_packed_b_kc = kc_eff;
        if (io_packed_b_dual) *io_packed_b_dual = do_dual;
        time->enc_b_ms += now_ms() - teb0;
    }

    /* Both sockets share KC. A different layout requires a fresh pack. */
    if (A && ws0->packed_a_kc != kc_eff) {
        double tea0 = now_ms();
        ozaki_amx_worker_fn_t fn_ea = ztbl
            ? (is_trans_a ? task_z2m_enc_a_trans : task_z2m_enc_a_notrans)
            : (is_trans_a ? task_z4m_enc_a_trans : task_z4m_enc_a_notrans);
        const ozaki_complex64_t *A1 = do_dual
            ? A + (is_trans_a ? (size_t)row1 : (size_t)row1 * (size_t)lda) : NULL;
        z_pack_ctx_t ea0 = {
            M0, K, Mp0, Kp, K_tiles, kc_tiles, lda, conj_a, 0, Mp0,
            A, ws0->a_plus, ws0->a_minus,
            NULL, NULL, {rtbl, ztbl, ws0->rows}, NULL
        };
        z_pack_ctx_t ea1 = {
            M1, K, Mp1, Kp, K_tiles, kc_tiles, lda, conj_a, 0, Mp1,
            A1, ws1->a_plus, ws1->a_minus,
            NULL, NULL, {rtbl, ztbl, ws1->rows}, NULL
        };
        if (run_z_task_pair(ctx, plan0, active_plan1, fn_ea, &ea0, &ea1, true) != 0) return -1;
        time->enc_a_ms += now_ms() - tea0;
    }

    /* Fused single per-socket dispatch: Pass1 (C+) -> Pass2 (C-) -> optional CRT. */
    z_crt_ctx_t crt0 = {M0, N, Mp0, Np, ldc, alpha, beta, rtbl, ztbl, ws0, C};
    z_crt_ctx_t crt1;
    if (do_dual) {
        crt1 = crt0;
        crt1.M = M1;
        crt1.Mp = Mp1;
        crt1.ws = ws1;
        crt1.C = C + (size_t)row1 * ldc;
    }
    ozaki_amx_worker_fn_t first = !do_crt ? NULL
        : (phase_mode == 2 ? task_z4m_crt_qim_combine
                           : (ztbl ? task_z2m_crt_complex : task_z4m_crt_qre));
    const bool qim = (phase_mode == 2);
    s1_mod_dual_args_t g0 = {
        plan0, rtbl, M0, N, K,
        ws0->a_plus, qim ? ws0->b_minus : ws0->b_plus, ws0->c_rem_plus,
        ws0->a_minus, qim ? ws0->b_plus : ws0->b_minus, ws0->c_rem_minus,
        ws0->c_rem_bytes, cfg0, ml3_0, flags0, accum_rem, first, &crt0, 0.0, 0.0, 0
    };
    s1_mod_dual_args_t g1 = {
        active_plan1, rtbl, M1, N, K,
        ws1->a_plus, qim ? ws1->b_minus : ws1->b_plus, ws1->c_rem_plus,
        ws1->a_minus, qim ? ws1->b_plus : ws1->b_minus, ws1->c_rem_minus,
        ws1->c_rem_bytes, cfg1, ml3_1, flags1, accum_rem, first, &crt1, 0.0, 0.0, 0
    };
    if (run_z_mod_dual_pair(ctx, &g0, &g1, time) != 0) return -1;
    if (ztbl || phase_mode != 0) return 0;

    /* 4M single-K second fused pair: Pass3 (A_re*B_im) -> Pass4 (A_im*B_re) -> CRT combine. */
    g0.a0 = ws0->a_plus;  g0.b0 = ws0->b_minus;
    g0.a1 = ws0->a_minus; g0.b1 = ws0->b_plus;
    g0.post_fn = task_z4m_crt_qim_combine;
    g1.a0 = ws1->a_plus;  g1.b0 = ws1->b_minus;
    g1.a1 = ws1->a_minus; g1.b1 = ws1->b_plus;
    g1.post_fn = task_z4m_crt_qim_combine;
    return run_z_mod_dual_pair(ctx, &g0, &g1, time);
}

static inline z_scale_set_t z_offset_scales(z_scale_set_t src, int offset) {
    return (z_scale_set_t){src.re + offset, src.im ? src.im + offset : NULL,
                           src.fast_re + offset, src.fast_im ? src.fast_im + offset : NULL};
}

static void report_zgemm_time(ozaki_zgemm_info_t *info, const zgemm_timing_t *time, double t_all0,
                              int M, int N, int K, int s, bool for_4m, int fell_back_imbalance) {
    if (!info) return;
    memset(info, 0, sizeof(*info));
    info->total_ms = now_ms() - t_all0;
    info->enc_a_ms = time->enc_a_ms;
    info->scale_b_ms = time->scale_b_ms;
    info->enc_b_ms = time->enc_b_ms;
    info->amx_ms = time->amx_ms;
    info->crt_ms = time->crt_ms;
    info->amx_tops = time->amx_ms > 0.0
        ? ((for_4m ? 8.0 : 4.0) * (double)s * (double)M * (double)N * (double)K / (time->amx_ms * 1e9))
        : 0.0;
    info->actual_s = s;
    info->actual_algo = for_4m ? OZAKI_ZGEMM_ALGO_4M : OZAKI_ZGEMM_ALGO_2M;
    info->fell_back_imbalance = fell_back_imbalance;
}

static int run_z_tiles(
    ozaki_blas_ctx_t *ctx, z2m_sock_ws_t ws[2],
    ozaki_amx_plan_t *plan0, ozaki_amx_plan_t *plan1,
    const ozaki_amx_moduli_t *rtbl, const ozaki_z2m_moduli_table_t *ztbl,
    int dual_b_mode_eff, int extra_flags, int is_trans_a, int conj_a, int is_trans_b, int conj_b,
    int M, int N, int K, ozaki_complex64_t alpha, const ozaki_complex64_t *A, int lda,
    const ozaki_complex64_t *B, int ldb, ozaki_complex64_t beta, ozaki_complex64_t *C, int ldc,
    int m_tile, int n_tile, int nk, z_scale_set_t mu, z_scale_set_t nu,
    int *fixed_kc, zgemm_timing_t *time) {
    int nt0 = ozaki_amx_plan_active_nthreads(plan0);
    int nt1 = plan1 ? ozaki_amx_plan_active_nthreads(plan1) : 0;
    /* Full-K same-size tiles use the same kc, so the last A panel of one
     * column strip can be reused at the beginning of the next. On K-slab
     * M-tiled runs, keep the same M/2 socket split so S0 only touches [0, M/2)
     * and S1 only touches [M/2, M) across scA, encA, and CRT(C). */
    int m_tail = M % m_tile;
    bool fixed = (nk == 1) && (M > m_tile || N > n_tile) && plan1 && nt0 == nt1 &&
                 !(m_tile % 64) && !(M % m_tile) && !(N % n_tile);
    bool split_m = fixed || (M > m_tile && plan1 && nt0 == nt1 &&
                             !(m_tile % 64) && (m_tail == 0 || m_tail >= 64));
    int j_idx = 0;
    for (int j = 0, nb; j < N; j += nb, ++j_idx) {
        nb = N - j < n_tile ? N - j : n_tile;
        const ozaki_complex64_t *bj = B ? B + (is_trans_b ? (size_t)j * ldb : (size_t)j) : NULL;
        ws[0].cols = ws[1].cols = z_offset_scales(nu, j);
        bool reverse = fixed && (j_idx & 1);
        int pos_idx = 0;
        int packed_b_kc = -1, packed_b_dual = -1, packed_b_kidx = -1;
        for (int pos = 0, mb; pos < M; pos += mb, ++pos_idx) {
            int i = split_m ? (reverse ? M - m_tile - pos : pos) / 2 : pos;
            mb = M - pos < m_tile ? M - pos : m_tile;
            bool dual = plan1 && mb >= 64;
            int row1 = split_m ? compute_m_split(M, nt0, nt1)
                               : (dual ? compute_m_split(mb, nt0, nt1) : 0);
            /* Keep the tail tile's split exact against the precomputed row1:
             * compute_m_split(95, nt, nt) clamps 64 to 63, while row1 - i is 64. */
            int m0_override = split_m ? ((mb == m_tile) ? (m_tile / 2) : (row1 - i)) : 0;
            const ozaki_complex64_t *ai = A + (is_trans_a ? (size_t)i : (size_t)i * lda);
            ws[0].rows = z_offset_scales(mu, i);
            if (dual) ws[1].rows = z_offset_scales(mu, i + row1);
            if (nk == 1) {
                if (fixed && !pos && j) ai = NULL;
                int rc = run_z_tile_pack_and_compute_locked(
                    ctx, ws, plan0, plan1, rtbl, ztbl, dual, dual_b_mode_eff, extra_flags,
                    is_trans_a, conj_a, is_trans_b, conj_b,
                    mb, nb, K, alpha, ai, lda, bj, ldb, beta, C + (size_t)i * ldc + j, ldc,
                    pos > 0 || !B, fixed_kc ? fixed_kc : &packed_b_kc, fixed_kc ? NULL : &packed_b_dual,
                    split_m ? row1 : 0, m0_override, 0, 0, true, time);
                if (rc) return rc;
                continue;
            }
            /* Modular K-slab accumulation: zig-zag K slabs across adjacent M-tiles
             * (or N-strips when M <= m_tile) so boundary slabs reuse packed B (or A).
             * For 4M, Phase 1 walks K slabs in reverse so slab nk-1 reuses both A & B
             * and leaves slab 0 ready for the next tile's Phase 0. */
            int n_phases = ztbl ? 1 : 2;
            for (int ph = 0; ph < n_phases; ++ph) {
                bool k_rev = ztbl
                    ? ((M > m_tile ? pos_idx : j_idx) & 1) != 0
                    : (ph == 1);
                for (int step = 0; step < nk; ++step) {
                    int k_idx = k_rev ? (nk - 1 - step) : step;
                    int k_off = 0, kb = 0;
                    ozaki_k_slab_span(K, nk, k_idx, &k_off, &kb);
                    const ozaki_complex64_t *a_s = ai + (is_trans_a ? (size_t)k_off * lda : (size_t)k_off);
                    const ozaki_complex64_t *b_s = bj + (is_trans_b ? (size_t)k_off : (size_t)k_off * ldb);
                    bool skip_a = false, skip_b = false;
                    if (ph == 1 && step == 0) {
                        skip_a = skip_b = true;
                    } else if (ph == 0 && step == 0) {
                        if (M > m_tile) skip_b = (pos_idx > 0 && k_idx == packed_b_kidx);
                        else if (N > n_tile) skip_a = (j_idx > 0 && nb == n_tile);
                    }
                    int rc = run_z_tile_pack_and_compute_locked(
                        ctx, ws, plan0, plan1, rtbl, ztbl, dual, dual_b_mode_eff, extra_flags,
                        is_trans_a, conj_a, is_trans_b, conj_b,
                        mb, nb, kb, alpha, skip_a ? NULL : a_s, lda, b_s, ldb,
                        beta, C + (size_t)i * ldc + j, ldc,
                        skip_b ? 1 : 0, &packed_b_kc, &packed_b_dual,
                        split_m ? row1 : 0, m0_override, step > 0 ? 1 : 0, ph + 1, step == nk - 1, time);
                    if (rc) return rc;
                    packed_b_kidx = k_idx;
                }
            }
        }
    }
    return 0;
}

/* ============================================================================
 * Public Entry Point: ozaki_blas_zgemm
 * ============================================================================ */

static inline void zgemm_reset_and_unlock(ozaki_blas_ctx_t *ctx,
                                          ozaki_amx_plan_t *plan0,
                                          ozaki_amx_plan_t *plan1) {
    if (plan0) ozaki_amx_plan_set_active_window(plan0, 0, 0);
    if (plan1) ozaki_amx_plan_set_active_window(plan1, 0, 0);
    ozaki_blas_ctx_unlock_internal(ctx);
}

static inline int resolve_zgemm_dual_b_mode(const ozaki_zgemm_options_t *opts,
                                            ozaki_dual_b_mode_t ctx_db_mode) {
    if (opts->dual_b_mode == 1) return OZAKI_DUAL_B_DUP;
    if (opts->dual_b_mode == 0) return OZAKI_DUAL_B_SPLIT;
    const char *zenv = getenv("OZAKI_ZGEMM_DUAL_B");
    if (zenv && *zenv) {
        if (strcmp(zenv, "dup") == 0 || strcmp(zenv, "DUP") == 0 || strcmp(zenv, "1") == 0) {
            return OZAKI_DUAL_B_DUP;
        }
        return OZAKI_DUAL_B_SPLIT;
    }
    return (int)ctx_db_mode;
}

static inline ozaki_amx_plan_t *zgemm_apply_concurrency(ozaki_op_kind_t op,
                                                        int M, int N, int K, int s,
                                                        ozaki_amx_plan_t *plan0,
                                                        ozaki_amx_plan_t *plan1) {
    int full_nt0 = ozaki_amx_plan_nthreads(plan0);
    int full_nt1 = plan1 ? ozaki_amx_plan_nthreads(plan1) : 0;
    int eff_nt0 = full_nt0, eff_nt1 = full_nt1;
    ozaki_select_concurrency(op, M, N, K, s, full_nt0, full_nt1, &eff_nt0, &eff_nt1);
    ozaki_amx_plan_set_active_window(plan0, 0, eff_nt0);
    if (plan1 && eff_nt1 > 0) {
        ozaki_amx_plan_set_active_window(plan1, 0, eff_nt1);
        return plan1;
    }
    if (plan1) ozaki_amx_plan_set_active_window(plan1, 0, 0);
    return NULL;
}

static inline size_t z_sat_add(size_t a, size_t b) {
    return b > SIZE_MAX - a ? SIZE_MAX : a + b;
}

static inline size_t z_worker_bytes(int pool0, int pool1, int compact) {
    size_t b0 = ozaki_amx_plan_reservation_ex(pool0, 64, 64, 64, 2, 0, compact);
    size_t b1 = pool1 ? ozaki_amx_plan_reservation_ex(pool1, 64, 64, 64, 2, 0, compact) : 0u;
    if (b0 == SIZE_MAX || b1 == SIZE_MAX || b0 > SIZE_MAX - b1) return SIZE_MAX;
    return b0 + b1;
}
static inline int z_to_cblas_trans(int is_trans, int conj) {
    if (!is_trans) return OZAKI_CBLAS_NO_TRANS;
    return conj ? OZAKI_CONJ_TRANS : OZAKI_CBLAS_TRANS;
}

static int dispatch_avx512_zgemm_locked(ozaki_amx_plan_t *plan0, ozaki_amx_plan_t *plan1_eff,
                                         int is_trans_a, int conj_a,
                                         int is_trans_b, int conj_b,
                                         int M, int N, int K,
                                         ozaki_complex64_t alpha,
                                         const ozaki_complex64_t *A, int lda,
                                         const ozaki_complex64_t *B, int ldb,
                                         ozaki_complex64_t beta,
                                         ozaki_complex64_t *C, int ldc,
                                         double t_all0, ozaki_zgemm_info_t *info) {
    ozaki_amx_record_fallback_internal();
    int ta = z_to_cblas_trans(is_trans_a, conj_a);
    int tb = z_to_cblas_trans(is_trans_b, conj_b);
    int rc;
    if (plan1_eff) {
        rc = ozaki_avx512_zgemm_dual(plan0, plan1_eff, OZAKI_ROW_MAJOR,
                                     ta, tb, (size_t)M, (size_t)N, (size_t)K,
                                     alpha.re, alpha.im, A, (size_t)lda, B, (size_t)ldb,
                                     beta.re, beta.im, C, (size_t)ldc);
    } else {
        rc = ozaki_avx512_zgemm_plan(plan0, OZAKI_ROW_MAJOR,
                                     ta, tb, (size_t)M, (size_t)N, (size_t)K,
                                     alpha.re, alpha.im, A, (size_t)lda, B, (size_t)ldb,
                                     beta.re, beta.im, C, (size_t)ldc);
    }
    if (rc == 0 && info) {
        memset(info, 0, sizeof(*info));
        info->total_ms = now_ms() - t_all0;
    }
    return rc;
}

static int zgemm_internal(ozaki_blas_ctx_t *ctx,
                          int order, int trans_a, int trans_b,
                          int M, int N, int K,
                          ozaki_complex64_t alpha,
                          const ozaki_complex64_t *A, int lda,
                          const ozaki_complex64_t *B, int ldb,
                          ozaki_complex64_t beta,
                          ozaki_complex64_t *C, int ldc,
                          const ozaki_zgemm_options_t *opts_in,
                          ozaki_workspace_t *ws,
                          ozaki_zgemm_info_t *info, bool fixed_b) {
    ozaki_workspace_note_required_internal(0);
    if (!ctx || M < 0 || N < 0 || K < 0) return -1;
    if (order != OZAKI_ROW_MAJOR && order != OZAKI_COL_MAJOR) return -1;

    int is_trans_a = 0, conj_a = 0;
    int is_trans_b = 0, conj_b = 0;
    if (normalize_trans_code(trans_a, &is_trans_a, &conj_a) != 0) return -1;
    if (normalize_trans_code(trans_b, &is_trans_b, &conj_b) != 0) return -1;

    if (!isfinite(alpha.re) || !isfinite(alpha.im) ||
        !isfinite(beta.re) || !isfinite(beta.im)) {
        return -1;
    }

    /* Validate leading dimensions in caller's layout */
    if (order == OZAKI_ROW_MAJOR) {
        int min_lda = is_trans_a ? M : K;
        int min_ldb = is_trans_b ? K : N;
        if (M > 0 && N > 0 && (!C || ldc < N)) return -1;
        if (M > 0 && N > 0 && K > 0 && (alpha.re != 0.0 || alpha.im != 0.0)) {
            if (!A || (!B && !fixed_b) || lda < min_lda || ldb < min_ldb) return -1;
        }
    } else {
        int min_lda = is_trans_a ? K : M;
        int min_ldb = is_trans_b ? N : K;
        if (M > 0 && N > 0 && (!C || ldc < M)) return -1;
        if (M > 0 && N > 0 && K > 0 && (alpha.re != 0.0 || alpha.im != 0.0)) {
            if (!A || !B || lda < min_lda || ldb < min_ldb) return -1;
        }
    }

    /* Resolve options */
    ozaki_zgemm_options_t opts;
    if (opts_in) {
        opts = *opts_in;
    } else {
        ozaki_zgemm_options_init(&opts);
        const char *env_algo = getenv("OZAKI_Z_ALGO");
        if (env_algo && *env_algo) {
            if (strcmp(env_algo, "2m") == 0 || strcmp(env_algo, "2M") == 0) {
                opts.algo = OZAKI_ZGEMM_ALGO_2M;
            } else if (strcmp(env_algo, "4m") == 0 || strcmp(env_algo, "4M") == 0) {
                opts.algo = OZAKI_ZGEMM_ALGO_4M;
            }
        }
        int has_s = 0;
        int env_s = ozaki_parse_env_int("OZAKI_Z_S", 0, &has_s);
        if (has_s && env_s > 0) opts.s = env_s;
        int has_db = 0;
        int env_db = ozaki_parse_env_int("OZAKI_Z_DELTA_BITS", 12, &has_db);
        if (has_db && env_db >= 0) opts.imbalance_delta_bits = env_db;
    }

    if (opts.algo != OZAKI_ZGEMM_ALGO_AUTO &&
        opts.algo != OZAKI_ZGEMM_ALGO_2M &&
        opts.algo != OZAKI_ZGEMM_ALGO_4M) {
        return -1;
    }

    int delta_bits = (opts.imbalance_delta_bits < 0) ? 12 : opts.imbalance_delta_bits;
    int s_2m = (opts.s == 0) ? 17 : opts.s;
    int s_4m = (opts.s == 0) ? 16 : opts.s;

    bool force_4m = (opts.algo == OZAKI_ZGEMM_ALGO_4M) ||
                    (opts.algo == OZAKI_ZGEMM_ALGO_AUTO && s_4m > OZAKI_Z2M_MAX_MODULI);
    if (opts.algo == OZAKI_ZGEMM_ALGO_2M) {
        if (s_2m < 2 || s_2m > OZAKI_Z2M_MAX_MODULI) return -1;
    } else if (s_4m < 2 || s_4m > OZAKI_Z4M_MAX_MODULI) {
        return -1;
    }

    bool explicit_ws = (ws != NULL);
    ozaki_workspace_t inherited = {0};
    if (M > INT32_MAX - 65536 || N > INT32_MAX - 65536 || K > INT32_MAX - 65536) {
        return explicit_ws ? OZAKI_ERR_WORKSPACE : -1;
    }
    const int col = order == OZAKI_COL_MAJOR;
    if (M && N && ((size_t)ldc > PTRDIFF_MAX / sizeof(*C) / (size_t)(col ? N : M) ||
        (K && (alpha.re != 0 || alpha.im != 0) &&
         ((size_t)lda > PTRDIFF_MAX / sizeof(*A) / (size_t)((is_trans_a != col) ? K : M) ||
          (size_t)ldb > PTRDIFF_MAX / sizeof(*B) / (size_t)((is_trans_b != col) ? N : K))))) return -1;
    if (M == 0 || N == 0 || K == 0 || (alpha.re == 0.0 && alpha.im == 0.0)) {
        double t0 = now_ms();
        if (ozaki_blas_ctx_lock_internal(ctx)) return -1;
        size_t lim = ozaki_blas_ctx_effective_limit_locked_internal(ctx, ws);
        if (lim && ozaki_blas_ctx_total_retained_locked_internal(ctx) > lim)
            ozaki_blas_ctx_release_workspace_locked_internal(ctx);
        if (M > 0 && N > 0 && !(beta.re == 1.0 && beta.im == 0.0)) {
            int rM = (order == OZAKI_COL_MAJOR) ? N : M, rN = (order == OZAKI_COL_MAJOR) ? M : N;
            ozaki_amx_plan_t *p0 = NULL, *p1 = NULL;
            z_scale_c_ctx_t sc = {rM, rN, ldc, beta, C};
            if (ozaki_blas_ctx_controls_match_internal(ctx) &&
                !ozaki_blas_ctx_ensure_zgemm_workers_locked_internal(ctx, 0, lim, -1, &p0, &p1) && p0)
                ozaki_amx_plan_run(p0, task_z_scale_c, &sc);
            else
                task_z_scale_c(NULL, 0, &sc);
        }
        if (explicit_ws) ws->retained_bytes = ozaki_blas_ctx_total_retained_locked_internal(ctx);
        ozaki_blas_ctx_unlock_internal(ctx);
        if (info) {
            memset(info, 0, sizeof(*info));
            info->total_ms = (M > 0 && N > 0) ? (now_ms() - t0) : 0.0;
            info->actual_algo = force_4m ? OZAKI_ZGEMM_ALGO_4M : OZAKI_ZGEMM_ALGO_2M;
            info->actual_s = force_4m ? s_4m : s_2m;
        }
        return 0;
    }

    /* Exact ColMajor -> RowMajor duality for ALL 9 (N, T, C) x (N, T, C):
     *   ColMajor(M, N, K, ta, tb, A, lda, B, ldb, C, ldc)
     * == RowMajor(N, M, K, tb, ta, B, ldb, A, lda, C, ldc) */
    if (order == OZAKI_COL_MAJOR) {
        int tmp_i;
        const ozaki_complex64_t *tmp_p;
        tmp_i = M; M = N; N = tmp_i;
        tmp_p = A; A = B; B = tmp_p;
        tmp_i = lda; lda = ldb; ldb = tmp_i;
        tmp_i = is_trans_a; is_trans_a = is_trans_b; is_trans_b = tmp_i;
        tmp_i = conj_a; conj_a = conj_b; conj_b = tmp_i;
    }

    const int mp = round_up_i(M, 32), np = round_up_i(N, 32);
    const size_t count = (size_t)mp + np;
    /* One fixed buffer covers the full row and column scales of both
     * components. AUTO can switch algorithms without reallocating it. */
    const size_t fixed = z_charge(sizeof(ozaki_z2m_state_t) + 2 * count * (sizeof(int32_t) + 1));
    double t_all0 = now_ms();
    if (ozaki_blas_ctx_lock_internal(ctx)) return -1;
    size_t limit = ozaki_blas_ctx_effective_limit_locked_internal(ctx, ws);
    size_t aux = limit ? ozaki_blas_aux_retained_bytes_internal() : 0u;
    size_t z_lim = (limit > aux) ? (limit - aux) : 0u;
    if (!ozaki_blas_ctx_controls_match_internal(ctx)) {
        if (ws) ws->retained_bytes = ozaki_blas_ctx_total_retained_locked_internal(ctx);
        ozaki_blas_ctx_unlock_internal(ctx);
        return -1;
    }
    if (fixed_b && limit) {
        ozaki_blas_ctx_unlock_internal(ctx);
        return OZAKI_ERR_WORKSPACE;
    }
    /* Reject an absent or incompatible snapshot before allocating
     * workers or scale storage for the requested dimensions. */
    z_fixed_b_t saved = {0};
    if (!B) {
        const ozaki_z2m_state_t *prior = *ozaki_blas_ctx_z2m_slot_internal(ctx, NULL);
        if (prior) saved = prior->fixed_b;
        if (saved.m != M || saved.n != N || saved.k != K || saved.s != s_2m ||
            saved.spread_limit != ozaki_amx_illcond_spread_threshold()) {
            ozaki_blas_ctx_unlock_internal(ctx);
            return -1;
        }
    }
    if (!ws && limit) ws = &inherited;
    ozaki_amx_plan_t *plan0 = NULL, *plan1 = NULL;
    int wrc = ozaki_blas_ctx_ensure_zgemm_workers_locked_internal(ctx, 1, limit, -1, &plan0, &plan1);
    if (wrc != 0 || !plan0) {
        if (ws) {
            if (wrc == OZAKI_ERR_WORKSPACE) {
                int nt0_cfg = ozaki_blas_ctx_threads_sock0(ctx);
                int nt1_cfg = (ozaki_blas_ctx_num_sockets(ctx) == 2) ? ozaki_blas_ctx_threads_sock1(ctx) : 0;
                bool f4_init = force_4m;
                aux = ozaki_blas_aux_retained_bytes_internal();
                size_t min_req = z_min_required_bytes(
                    M, N, K, f4_init ? s_4m : s_2m, nt0_cfg, nt1_cfg, f4_init,
                    fixed, z_worker_bytes(nt0_cfg, nt1_cfg, 1));
                ws->required_bytes = min_req ? z_sat_add(min_req, aux) : 0u;
            }
            ws->retained_bytes = ozaki_blas_ctx_total_retained_locked_internal(ctx);
        }
        ozaki_blas_ctx_unlock_internal(ctx);
        if (ws) ozaki_workspace_note_required_internal(ws->required_bytes);
        return wrc == OZAKI_ERR_WORKSPACE ? OZAKI_ERR_WORKSPACE : -1;
    }
    int pool0 = ozaki_amx_plan_nthreads(plan0);
    int pool1 = plan1 ? ozaki_amx_plan_nthreads(plan1) : 0;
    size_t workers_std = z_worker_bytes(pool0, pool1, 0);
    size_t workers_cmp = z_worker_bytes(pool0, pool1, 1);
    size_t workers = ozaki_amx_plan_allocated_bytes(plan0) + ozaki_amx_plan_allocated_bytes(plan1);
    if (limit > 0 && (fixed == SIZE_MAX || workers > z_lim || fixed > z_lim - workers)) {
        if (fixed != SIZE_MAX && workers_cmp <= z_lim && fixed <= z_lim - workers_cmp) {
            wrc = ozaki_blas_ctx_ensure_zgemm_workers_locked_internal(ctx, 1, limit, 1, &plan0, &plan1);
            workers = (wrc == 0 && plan0)
                ? (ozaki_amx_plan_allocated_bytes(plan0) + ozaki_amx_plan_allocated_bytes(plan1))
                : SIZE_MAX;
        }
        if (fixed == SIZE_MAX || workers > z_lim || fixed > z_lim - workers) {
            bool f4_init = force_4m;
            if (ws) {
                aux = ozaki_blas_aux_retained_bytes_internal();
                size_t min_req = z_min_required_bytes(
                    M, N, K, f4_init ? s_4m : s_2m, pool0, pool1, f4_init, fixed, workers_cmp);
                ws->required_bytes = min_req ? z_sat_add(min_req, aux) : 0u;
            }
            ozaki_blas_ctx_release_workspace_locked_internal(ctx);
            if (explicit_ws) ws->retained_bytes = ozaki_blas_ctx_total_retained_locked_internal(ctx);
            ozaki_blas_ctx_unlock_internal(ctx);
            if (ws) ozaki_workspace_note_required_internal(ws->required_bytes);
            return OZAKI_ERR_WORKSPACE;
        }
    }
    size_t max_fixed = (limit > 0 && workers <= z_lim) ? (z_lim - workers) : 0u;
    ozaki_z2m_state_t *st = z_state(ctx, fixed, max_fixed);
    if (!st || (!B && !st->fixed_b.m)) {
        if (explicit_ws) ws->retained_bytes = ozaki_blas_ctx_total_retained_locked_internal(ctx);
        ozaki_blas_ctx_unlock_internal(ctx);
        return -1;
    }
    /* Invalidate before writing scales or panels. Only a successful
     * fixed-B product publishes a new snapshot. */
    st->fixed_b.m = 0;
    size_t scale_bytes = 2 * count * (sizeof(int32_t) + 1);
    if (scale_bytes > st->scale_bytes) st->scale_bytes = scale_bytes;
    ozaki_dual_b_mode_t mode;
    int extra_flags;
    ozaki_blas_ctx_dual_b_cfg_internal(ctx, &mode, NULL, &extra_flags);
    int dual_b = resolve_zgemm_dual_b_mode(&opts, mode);
    size_t available = (limit > 0) ? (z_lim - workers - st->fixed) : (SIZE_MAX - workers - st->fixed);
    if (limit > 0 && st->bytes[0] + st->bytes[1] + st->bytes[2] > available) z_drop_slabs(st);
    bool zsbo_blocks = z_sb_order_blocks_bytes();
    int rc = -1;
    bool four = force_4m, retry = false;
    for (;;) {
        int s = four ? s_4m : s_2m;
        ozaki_amx_plan_t *p1 = zgemm_apply_concurrency(four ? OZAKI_OP_ZGEMM_4M : OZAKI_OP_ZGEMM_2M,
                                                       M, N, K, s, plan0, plan1);
        int nt0 = ozaki_amx_plan_active_nthreads(plan0);
        int nt1 = p1 ? ozaki_amx_plan_active_nthreads(p1) : 0;
        const ozaki_z2m_moduli_table_t *ztbl = four ? NULL : z2m_state_get_table(st, s);
        const ozaki_amx_moduli_t *rtbl = four ? z2m_state_get_real_table(st, s) : ztbl ? &ztbl->crt_table : NULL;
        if (!rtbl) break;
        int mt, nt;
        bool has_user_cap = false;
        compute_z2m_outer_tile_dims(ctx, p1 != NULL, M, N, K, s, four, &mt, &nt, &has_user_cap);

        bool full_win = (nt0 == pool0) && (!p1 || nt1 == pool1);
        bool can_bytes = (OZAKI_ASM_PROFILE == OZAKI_ASM_B) && !zsbo_blocks && full_win;
        z_tiles_t tiles = {0};
        z2m_sock_ws_t views[2] = {0};
        size_t panels = z_select_tiles(&tiles, M, N, K, s, nt0, nt1, mt, nt, has_user_cap, four,
                                       dual_b != OZAKI_DUAL_B_DUP, can_bytes, extra_flags,
                                       z_lim, st->fixed, workers_std, workers_cmp);
        /* Only shrink an oversized fixed buffer if the smaller fixed actually unlocks a fit. */
        if (panels == SIZE_MAX && limit > 0 && st->fixed > fixed) {
            size_t panels_shrunk = z_select_tiles(&tiles, M, N, K, s, nt0, nt1, mt, nt, has_user_cap, four,
                                                  dual_b != OZAKI_DUAL_B_DUP, can_bytes, extra_flags,
                                                  z_lim, fixed, workers_std, workers_cmp);
            if (panels_shrunk != SIZE_MAX) {
                st = z_state(ctx, fixed, fixed);
                if (!st) break;
                if (scale_bytes > st->scale_bytes) st->scale_bytes = scale_bytes;
                available = (workers <= z_lim && st->fixed <= z_lim - workers)
                    ? (z_lim - workers - st->fixed) : 0u;
                ztbl = four ? NULL : z2m_state_get_table(st, s);
                rtbl = four ? z2m_state_get_real_table(st, s) : ztbl ? &ztbl->crt_table : NULL;
                if (!rtbl) break;
                panels = panels_shrunk;
            }
        }

        zgemm_timing_t time = {0};
        int m0 = p1 && M >= 64 ? compute_m_split(M, nt0, nt1) : M;
        if (fixed_b) {
            if (panels == SIZE_MAX || tiles.m != M || tiles.n != N || tiles.nk != 1 || tiles.bytes[2]) {
                rc = OZAKI_ERR_WORKSPACE;
                break;
            }
            if (!B && saved.m0 != m0) break;
            if (B) saved = (z_fixed_b_t){M, N, K, s, m0, 0, ozaki_amx_illcond_spread_threshold()};
        }
        int32_t *re = st->scales;
        uint8_t *fast = (uint8_t *)(re + 2 * count);
        z_scale_set_t mu = {re, re + count, fast, fast + count};
        z_scale_set_t nu = z_offset_scales(mu, mp);
        int gap_a = 0, gap_b = 0;
        /* The Gaussian path needs 0.1 extra bits of headroom for rounding tails. */
        ozaki_amx_plan_t *scan1 = M < 64 && M <= mt && N <= nt ? NULL : p1;
        int b_strip_n = (panels != SIZE_MAX) ? tiles.n : nt;
        /* Fuse the scan with the pack only for complete A panels in a
         * single tile. Two rows must fit in half of a private L2. Unbounded
         * z_materialize keeps these slabs, and AUTO retries get fresh views. */
        z_pack_ctx_t ea[2];
        ozaki_amx_config_t cfg;
        if (ztbl && !is_trans_a && !limit && can_bytes && panels != SIZE_MAX &&
            tiles.m == M && tiles.n == N && tiles.nk == 1 && !(M % 32) &&
            M / 64 >= nt0 + nt1 && (!p1 || nt0 == nt1) &&
            2u * (size_t)K * sizeof(*A) <= ozaki_amx_l2_kib() * 512u &&
            st->bytes[0] >= tiles.bytes[0] && st->bytes[1] >= tiles.bytes[1] &&
            ozaki_blas_select_byte_grid_internal(nt0, m0, N, K, extra_flags, &cfg, NULL, NULL)) {
            int kp = round_up_i(K, 64);
            views[0].packed_a_kc = compute_kc_eff(cfg.kc, kp);
            for (int i = 0; i < (p1 ? 2 : 1); ++i) {
                int rows = i ? M - m0 : m0, off = i ? m0 : 0;
                int8_t *a = (int8_t *)st->slab[i];
                ea[i] = (z_pack_ctx_t){rows, K, rows, kp, kp / 64, views[0].packed_a_kc / 64,
                    lda, conj_a, 0, rows, A + (size_t)off * lda, a, a + tiles.a[i], NULL, NULL,
                    {rtbl, ztbl, z_offset_scales(mu, off)}, NULL};
            }
        }
        rc = run_z_scale_ab_locked(ctx, plan0, scan1, four, is_trans_a, is_trans_b,
            M, N, K, A, lda, B, ldb, rtbl->log2_budget - (four ? 0.0 : 0.1),
            mu, z_offset_scales(mu, m0), m0 == M ? mp : m0, mp - m0,
            nu, np, b_strip_n, dual_b != OZAKI_DUAL_B_DUP, &gap_a, &gap_b,
            &time.enc_a_ms, &time.scale_b_ms, views[0].packed_a_kc ? ea : NULL);
        if (fixed_b && rc) {
            /* A raw-B fallback would not be reproducible from the packed copy. */
            rc = -1;
            break;
        }
        if (rc == OZAKI_AMX_ERR_ILLCOND) {
            rc = (limit > 0) ? OZAKI_ERR_WORKSPACE
                : dispatch_avx512_zgemm_locked(plan0, p1, is_trans_a, conj_a, is_trans_b, conj_b,
                                               M, N, K, alpha, A, lda, B, ldb, beta, C, ldc, t_all0, info);
            break;
        }
        if (rc) break;
        if (!four && opts.algo == OZAKI_ZGEMM_ALGO_AUTO && delta_bits > 0 && gap_a + gap_b > delta_bits) {
            four = retry = true;
            rc = -1;
            continue;
        }
        if (panels != SIZE_MAX && limit > 0) {
            bool live_compact = (ozaki_amx_plan_scratch_tiles(plan0) <= 256u);
            if (live_compact != tiles.compact || panels > available) {
                aux = ozaki_blas_aux_retained_bytes_internal();
                z_lim = (limit > aux) ? (limit - aux) : 0u;
                size_t w_target = tiles.compact ? workers_cmp : workers_std;
                if (w_target > z_lim || st->fixed > z_lim - w_target) {
                    panels = SIZE_MAX;
                } else {
                    if (st->bytes[0] + st->bytes[1] + st->bytes[2] > z_lim - w_target - st->fixed)
                        z_drop_slabs(st);
                    if (ozaki_blas_ctx_ensure_zgemm_workers_locked_internal(
                            ctx, 1, limit, tiles.compact ? 1 : 0, &plan0, &plan1) != 0 || !plan0 ||
                        *ozaki_blas_ctx_z2m_slot_internal(ctx, NULL) != st) {
                        panels = SIZE_MAX;
                    } else {
                        aux = ozaki_blas_aux_retained_bytes_internal();
                        z_lim = (limit > aux) ? (limit - aux) : 0u;
                        p1 = zgemm_apply_concurrency(four ? OZAKI_OP_ZGEMM_4M : OZAKI_OP_ZGEMM_2M,
                                                     M, N, K, s, plan0, plan1);
                        workers = ozaki_amx_plan_allocated_bytes(plan0) + ozaki_amx_plan_allocated_bytes(plan1);
                        available = (workers <= z_lim && st->fixed <= z_lim - workers)
                            ? (z_lim - workers - st->fixed) : 0u;
                        if (panels > available) panels = SIZE_MAX;
                    }
                }
            }
        }
        if (panels == SIZE_MAX ||
            z_materialize(ctx, plan0, p1, st, &tiles, available, ozaki_amx_plan_home_node(plan0),
                          p1 ? ozaki_amx_plan_home_node(p1) : -1, views) ||
            (limit > 0 && ozaki_blas_ctx_total_retained_locked_internal(ctx) > limit)) {
            if (limit > 0) {
                if (ws) {
                    aux = ozaki_blas_aux_retained_bytes_internal();
                    size_t min_req = z_min_required_bytes(
                        M, N, K, s, pool0, pool1, four, fixed, workers_cmp);
                    ws->required_bytes = min_req ? z_sat_add(min_req, aux) : 0u;
                }
                ozaki_blas_ctx_release_workspace_locked_internal(ctx);
                plan0 = plan1 = NULL;
                rc = OZAKI_ERR_WORKSPACE;
            } else {
                rc = -1;
            }
            break;
        }
        if (explicit_ws) {
            ws->m_tile = (order == OZAKI_COL_MAJOR) ? tiles.n : tiles.m;
            ws->n_tile = (order == OZAKI_COL_MAJOR) ? tiles.m : tiles.n;
            ws->required_bytes = limit
                ? z_sat_add(aux, (tiles.compact ? workers_cmp : workers_std) + fixed + panels) : 0u;
        }
        rc = run_z_tiles(ctx, views, plan0, p1, rtbl, ztbl, dual_b, extra_flags,
            is_trans_a, conj_a, is_trans_b, conj_b, M, N, K, alpha, A, lda, B, ldb, beta, C, ldc,
            tiles.m, tiles.n, tiles.nk, mu, nu, fixed_b ? &saved.kc : NULL, &time);
        if (!rc && fixed_b) st->fixed_b = saved;
        if (!rc) report_zgemm_time(info, &time, t_all0, M, N, K, s, four, retry);
        break;
    }
    if (explicit_ws) ws->retained_bytes = ozaki_blas_ctx_total_retained_locked_internal(ctx);
    if (ws && rc == OZAKI_ERR_WORKSPACE) ozaki_workspace_note_required_internal(ws->required_bytes);
    zgemm_reset_and_unlock(ctx, plan0, plan1);
    return rc;
}

int ozaki_blas_zgemm(ozaki_blas_ctx_t *ctx,
                     int order, int trans_a, int trans_b,
                     int M, int N, int K,
                     ozaki_complex64_t alpha,
                     const ozaki_complex64_t *A, int lda,
                     const ozaki_complex64_t *B, int ldb,
                     ozaki_complex64_t beta,
                     ozaki_complex64_t *C, int ldc,
                     const ozaki_zgemm_options_t *opts_in,
                     ozaki_zgemm_info_t *info) {
    return zgemm_internal(ctx, order, trans_a, trans_b, M, N, K,
                          alpha, A, lda, B, ldb, beta, C, ldc, opts_in, NULL, info, false);
}

int ozaki_blas_zgemm_2m_fixed_b(ozaki_blas_ctx_t *ctx, int M, int N, int K,
                                ozaki_complex64_t alpha, const ozaki_complex64_t *A, int lda,
                                const ozaki_complex64_t *B, int ldb,
                                ozaki_complex64_t beta, ozaki_complex64_t *C, int ldc,
                                int s, ozaki_zgemm_info_t *info) {
    ozaki_zgemm_options_t opts;
    ozaki_zgemm_options_init(&opts);
    opts.s = s;
    opts.algo = OZAKI_ZGEMM_ALGO_2M;
    return zgemm_internal(ctx, OZAKI_ROW_MAJOR, OZAKI_CBLAS_NO_TRANS, OZAKI_CBLAS_NO_TRANS,
                          M, N, K, alpha, A, lda, B, B ? ldb : N, beta, C, ldc, &opts, NULL, info, true);
}

/* Accept OZAKI_WS_MINIMUM (3) alongside 6b while remaining standalone-buildable on an earlier revision. */
enum { Z_WS_MAX_MODE = 3 };
_Static_assert(OZAKI_WS_COMPACT == 2, "workspace mode enum order changed");

int ozaki_blas_zgemm_workspace(ozaki_blas_ctx_t *ctx,
                               int order, int trans_a, int trans_b,
                               int M, int N, int K,
                               ozaki_complex64_t alpha,
                               const ozaki_complex64_t *A, int lda,
                               const ozaki_complex64_t *B, int ldb,
                               ozaki_complex64_t beta,
                               ozaki_complex64_t *C, int ldc,
                               const ozaki_zgemm_options_t *opts_in,
                               ozaki_workspace_t *ws,
                               ozaki_zgemm_info_t *info) {
    if (!ctx || !ws || (unsigned)ws->mode > (unsigned)Z_WS_MAX_MODE) return -1;
    ws->m_tile = ws->n_tile = 0;
    ws->required_bytes = ws->retained_bytes = 0;
    return zgemm_internal(ctx, order, trans_a, trans_b, M, N, K,
                          alpha, A, lda, B, ldb, beta, C, ldc, opts_in, ws, info, false);
}
