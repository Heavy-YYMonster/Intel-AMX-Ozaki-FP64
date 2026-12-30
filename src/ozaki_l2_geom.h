#ifndef OZAKI_L2_GEOM_H
#define OZAKI_L2_GEOM_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

/* Pure L2-bounded byte-partial superblock geometry helper shared verbatim by
 * the grid/workspace selectors (ozaki_numa_blas.c, runtime/workspace.inc,
 * runtime/prepack.inc, ozaki_zgemm.c) and the L3 executor (amx/schedule.inc).
 *
 * Model: 2 MiB private L2 per core, 160 KiB reserve outside the active B panel
 * and the worker's 1 KiB byte-partial tiles, bounded by the worker's actual
 * scratch capacity (4 byte tiles per 4 KiB i32 scratch slot). */
enum {
    OZAKI_BYTE_BASE_TILES = 1024u,
    OZAKI_L2_BUDGET_KIB   = 2048u,
    OZAKI_L2_RESERVE_KIB  = 160u
};

typedef struct {
    int    m_sb_tiles; /* superblock M height in 32-row tiles */
    size_t tile_limit; /* per-worker byte-tile limit (<= 4 * scratch_i32_tiles) */
    bool   expanded;   /* true iff L2 model raised height and strictly reduced M bands */
} ozaki_byte_l2_geom_t;

static inline ozaki_byte_l2_geom_t ozaki_byte_l2_refine_l2(
    int m_tiles, int n_tiles, int nthreads, int pm, int kc,
    size_t scratch_i32_tiles, int cur_m_sb, int cur_n_sb, size_t l2_budget_kib) {
    /* Effective scratch capacity in 1 KiB byte tiles (overflow-safe). */
    const size_t scratch_byte_cap = (scratch_i32_tiles <= SIZE_MAX / 4u)
        ? (scratch_i32_tiles * 4u) : SIZE_MAX;
    const size_t base_limit = scratch_byte_cap < OZAKI_BYTE_BASE_TILES
        ? scratch_byte_cap : OZAKI_BYTE_BASE_TILES;
    if (l2_budget_kib == 0u) l2_budget_kib = OZAKI_L2_BUDGET_KIB;
    if (l2_budget_kib < 512u) l2_budget_kib = 512u;
    if (l2_budget_kib > 16384u) l2_budget_kib = 16384u;

    ozaki_byte_l2_geom_t out = {
        .m_sb_tiles = cur_m_sb,
        .tile_limit = base_limit,
        .expanded   = false
    };

    /* Keep pm != 1, zero/invalid dimensions, and out-of-range KC unchanged. */
    if (pm != 1 || m_tiles <= 0 || n_tiles <= 0 || nthreads <= 0 ||
        cur_m_sb <= 0 || cur_n_sb <= 0 || kc < 64 || kc > 1024 ||
        base_limit == 0u) {
        return out;
    }

    /* Actual per-core column width (in 32-col tiles) after clamping to n_tiles. */
    const int eff_n_sb = cur_n_sb < n_tiles ? cur_n_sb : n_tiles;
    const size_t width = 1u + (size_t)(eff_n_sb - 1) / (size_t)nthreads;
    const size_t base_lim = base_limit / width;
    if (base_lim == 0u) {
        return out;
    }

    const size_t mt = (size_t)m_tiles;
    const size_t base_bands = 1u + (mt - 1u) / base_lim;
    const size_t base_height = 1u + (mt - 1u) / base_bands;

    /* Candidate room: min(effective_scratch_cap, L2_budget - B_panel - reserve).
     * Each 32-col B strip of depth kc INT8 elements occupies 32 * kc bytes. */
    bool can_expand = false;
    size_t room = base_limit;
    if (scratch_byte_cap > OZAKI_BYTE_BASE_TILES &&
        width <= ((SIZE_MAX - 1023u) / 32u) / (size_t)kc) {
        const size_t b_panel_bytes = width * 32u * (size_t)kc;
        const size_t b_panel_kib = (b_panel_bytes + 1023u) / 1024u;
        const size_t usable_l2 = l2_budget_kib > OZAKI_L2_RESERVE_KIB
            ? (l2_budget_kib - OZAKI_L2_RESERVE_KIB) : 0u;
        if (b_panel_kib < usable_l2) {
            const size_t l2_room = usable_l2 - b_panel_kib;
            room = scratch_byte_cap < l2_room ? scratch_byte_cap : l2_room;
            can_expand = (room > OZAKI_BYTE_BASE_TILES);
        }
    }

    if (can_expand) {
        const size_t cand_lim = room / width;
        if (cand_lim > base_lim) {
            const size_t cand_bands = 1u + (mt - 1u) / cand_lim;
            if (cand_bands < base_bands) {
                const size_t cand_height = 1u + (mt - 1u) / cand_bands;
                if (cand_height <= 0xFFFFu &&
                    cand_height <= cand_lim &&
                    cand_height * width <= room &&
                    cand_height * width <= scratch_byte_cap) {
                    out.m_sb_tiles = (int)cand_height;
                    out.tile_limit = room;
                    out.expanded   = true;
                    return out;
                }
            }
        }
    }

    /* Not expanding: if cur_m_sb exceeds base_lim (e.g., an L2-expanded full
     * tile grid reused on a shorter tail or compact plan), rebalance cleanly
     * to baseline height so l3kb_compute_geometry does not halve it. */
    if ((size_t)cur_m_sb > base_lim && base_height <= 0xFFFFu) {
        out.m_sb_tiles = (int)base_height;
    }
    return out;
}

static inline ozaki_byte_l2_geom_t ozaki_byte_l2_refine(
    int m_tiles, int n_tiles, int nthreads, int pm, int kc,
    size_t scratch_i32_tiles, int cur_m_sb, int cur_n_sb) {
    return ozaki_byte_l2_refine_l2(
        m_tiles, n_tiles, nthreads, pm, kc, scratch_i32_tiles,
        cur_m_sb, cur_n_sb, OZAKI_L2_BUDGET_KIB);
}

static inline int ozaki_byte_l2_refine_ml3_l2(
    int m_tiles, int n_tiles, int nthreads, int flags, int kc,
    size_t scratch_i32_tiles, int ml3, size_t l2_budget_kib, size_t *out_tile_limit) {
    const int pm = (flags >> 4) & 0xF;
    const int cur_m_sb = (ml3 > 0 && (ml3 & 0xFFFF) > 0) ? (ml3 & 0xFFFF) : 128;
    const int cur_n_sb = (ml3 > 0 && ((ml3 >> 16) & 0x7FFF) > 0) ? ((ml3 >> 16) & 0x7FFF) : 128;
    ozaki_byte_l2_geom_t g = ozaki_byte_l2_refine_l2(
        m_tiles, n_tiles, nthreads, pm, kc, scratch_i32_tiles,
        cur_m_sb, cur_n_sb, l2_budget_kib);
    if (out_tile_limit) *out_tile_limit = g.tile_limit;
    if (ml3 > 0 && g.m_sb_tiles != cur_m_sb) {
        return (ml3 & ~0xFFFF) | g.m_sb_tiles;
    }
    return ml3;
}

static inline int ozaki_byte_l2_refine_ml3(
    int m_tiles, int n_tiles, int nthreads, int flags, int kc,
    size_t scratch_i32_tiles, int ml3, size_t *out_tile_limit) {
    return ozaki_byte_l2_refine_ml3_l2(
        m_tiles, n_tiles, nthreads, flags, kc, scratch_i32_tiles,
        ml3, OZAKI_L2_BUDGET_KIB, out_tile_limit);
}

#endif
