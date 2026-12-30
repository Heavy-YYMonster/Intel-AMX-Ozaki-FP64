static void run_macro_jobs(ozaki_amx_plan_t *plan, int tid, ozaki_gemm_ctx_t *ctx,
                           bool private_batch) {
    const bool profile = !private_batch && tid == 0;
    const ozaki_amx_moduli_t *tbl = ctx->tbl;
    const int s = ctx->s;
    const int mc = ctx->mc;
    const int nc = ctx->nc;
    const int kp = ctx->Kp;
    const int kc = compute_kc_eff(ctx->kc, kp);
    const int k_tiles_total = ctx->K_tiles;
    const int kc_tiles = kc / 64;
    const int num_kb_blocks = (k_tiles_total + kc_tiles - 1) / kc_tiles;
    const int stream_b = ctx->stream_b;

    const size_t a_slice_stride = (size_t)ctx->Mp * (size_t)ctx->Kp;
    const size_t b_slice_stride = (size_t)ctx->Np * (size_t)ctx->Kp;

    ozaki_worker_scratch_t *scr = &plan_active_worker(plan, tid)->scratch;
    int32_t *c_i32_local = scr->c_i32_local;
    uint8_t *c_rem_local = plan->c_rem_global + (size_t)tid * mc * nc * s;
    int32_t c_ping[2][1024] __attribute__((aligned(64)));


    ozaki_tilecfg_t cfg;
    init_tilecfg_16x64(&cfg);
    _tile_loadconfig(&cfg);

    double local_amx_ms = 0.0;
    double local_crt_ms = 0.0;

    size_t next = 0;
    for (;;) {
        size_t job = private_batch ? next++
            : atomic_fetch_add_explicit(&plan->next_item, 1u, memory_order_relaxed);
        if (job >= ctx->total_macros) break;

        int mm = (int)(job / ctx->n_macros);
        int nn = (int)(job % ctx->n_macros);
        int i0 = mm * mc;
        int j0 = nn * nc;
        int mp0 = i0 / 32;
        int np0 = j0 / 32;
        int m_eff = (ctx->M - i0 < mc) ? (ctx->M - i0) : mc;
        int n_eff = (ctx->N - j0 < nc) ? (ctx->N - j0) : nc;
        int m_sub_cnt = round_up_i(m_eff, 32) / 32;
        int n_sub_cnt = round_up_i(n_eff, 32) / 32;
        int total_tiles = m_sub_cnt * n_sub_cnt;

        double t0 = (profile) ? now_ms() : 0.0;

        for (int t = 0; t < s; ++t) {
            const int8_t *a_base = ctx->a_pack + (size_t)t * a_slice_stride;
            const int8_t *b_base = ctx->b_pack + (size_t)t * b_slice_stride;
            int seg_kt = 0;

            for (int kb_blk = 0; kb_blk < num_kb_blocks - 1; ++kb_blk) {
                int cur_kt = kc_tiles;
                int rem_kt = k_tiles_total - kb_blk * kc_tiles;
                if (rem_kt < cur_kt) cur_kt = rem_kt;
                int is_first = (kb_blk == 0);
                if (k_tiles_total > 1024 && seg_kt + cur_kt > 1024) {
                    reduce_local_i32_inplace(tbl, t, c_i32_local, total_tiles);
                    seg_kt = 0;
                }

                for (int ms = 0; ms < m_sub_cnt; ++ms) {
                    const int8_t *ap = kcslab_block_ptr(a_base, ctx->Mp, kb_blk, kc_tiles, cur_kt, mp0 + ms);
                    for (int ns = 0; ns < n_sub_cnt; ++ns) {
                        const int8_t *bp = kcslab_block_ptr(b_base, ctx->Np, kb_blk, kc_tiles, cur_kt, np0 + ns);
                        int32_t *c_panel = c_i32_local + ((size_t)ms * (size_t)n_sub_cnt + (size_t)ns) * 1024u;
                        run_pure_amx_2x2(ap, bp, c_panel, cur_kt, 128, !is_first, stream_b);
                    }
                }
                seg_kt += cur_kt;
            }

            int last_kb_blk = num_kb_blocks - 1;
            int last_kt = k_tiles_total - last_kb_blk * kc_tiles;
            int load_c = (num_kb_blocks > 1) ? 1 : 0;
            if (k_tiles_total > 1024 && seg_kt + last_kt > 1024) {
                reduce_local_i32_inplace(tbl, t, c_i32_local, total_tiles);
                seg_kt = 0;
            }

            for (int tile_idx = 0; tile_idx < total_tiles; ++tile_idx) {
                int ms = tile_idx / n_sub_cnt;
                int ns = tile_idx % n_sub_cnt;
                const int8_t *ap = kcslab_block_ptr(a_base, ctx->Mp, last_kb_blk, kc_tiles, last_kt, mp0 + ms);
                const int8_t *bp = kcslab_block_ptr(b_base, ctx->Np, last_kb_blk, kc_tiles, last_kt, np0 + ns);
                int32_t *cur_c = load_c ? (c_i32_local + (size_t)tile_idx * 1024u) : c_ping[tile_idx & 1];
                const int32_t *prev_c = (tile_idx == 0) ? NULL
                    : (load_c ? (c_i32_local + (size_t)(tile_idx - 1) * 1024u) : c_ping[(tile_idx - 1) & 1]);
                uint8_t *prev_u8 = (tile_idx == 0) ? NULL
                    : (c_rem_local + (size_t)(tile_idx - 1) * (size_t)s * 1024u + (size_t)t * 1024u);

                amx_mod_pipe_args_t margs = {
                    ap, bp, cur_c, last_kt, 128, load_c, stream_b,
                    prev_c, prev_u8, 32, (int32_t)tbl->m[t], tbl->magic_i32[t], t, 0,
                    NULL, NULL
                };
                run_amx_mod(&margs);
            }

            if (total_tiles > 0) {
                int last_idx = total_tiles - 1;
                const int32_t *last_c = load_c ? (c_i32_local + (size_t)last_idx * 1024u) : c_ping[last_idx & 1];
                uint8_t *last_u8 = c_rem_local + (size_t)last_idx * (size_t)s * 1024u + (size_t)t * 1024u;
                reduce_tile_32x32_i32_to_u8(tbl, t, (const int32_t (*)[32])last_c, last_u8, 32);
            }
        }

        double t1 = (profile) ? now_ms() : 0.0;

        emit_crt_macro_tiled1024(
            tbl, s, m_eff, n_eff, m_sub_cnt, n_sub_cnt, c_rem_local,
            ctx->mu + i0, ctx->nu + j0,
            ctx->C + (size_t)i0 * (size_t)ctx->ldc + (size_t)j0, ctx->ldc, 0,
            ctx->alpha, ctx->beta);

        if (profile) {
            double t2 = now_ms();
            local_amx_ms += (t1 - t0);
            local_crt_ms += (t2 - t1);
        }
    }

    _tile_release();
    if (profile) {
        ctx->amx_ms_t0 = local_amx_ms;
        ctx->crt_ms_t0 = local_crt_ms;
    }
}

static void task_ozaki_gemm_macro(ozaki_amx_plan_t *plan, int tid, void *raw_ctx) {
    run_macro_jobs(plan, tid, raw_ctx, false);
}

#if OZAKI_ASM_PROFILE == OZAKI_ASM_A
#include "ozaki_crt_pipeline.h"
#endif

typedef struct {
    int m_sb_tiles, n_sb_tiles;
    int num_m_sb, num_n_sb;
    int P_m, P_n;
    int pm, pn;
} l3kb_geometry_t;

/* Each scheduler assigns a rectangular group of 32x32 tiles to a worker.
 * Keep the barriers, K order and ownership in the scheduler. Both then
 * traverse the same rectangle, with optional L3 lookahead. */
typedef struct {
    const int8_t *a, *b;
    int mp, mt, np, nt;   /* panel offsets and counts */
    int kb, kt;           /* K block index and actual depth in tiles */
    int first_ms;         /* first local panel row in this K block */
} amx_block_t;

typedef struct {
    const ozaki_gemm_ctx_t *ctx;
    const l3kb_geometry_t *grid;  /* NULL for a compact macro */
    int32_t *c;
    int32_t (*ping)[1024];
    int kc, row_stride, t, mod_slice;
    bool nt;
#if OZAKI_ASM_PROFILE == OZAKI_ASM_A
    pending_crt_t *pending;
    int crt_mode;
    bool nt_c;
#endif
#ifdef OZAKI_ROW_TIMING_PROBE
    bool probe_tid0;
#endif
} amx_pass_t;

#ifdef OZAKI_ROW_TIMING_PROBE
enum { OZAKI_ROW_PROBE_MAX = 512 };
typedef struct {
    const void *target_plan;
    int enabled;
    int force_l2_kib;
    int observed_bytes;
    int observed_m_sb;
    int observed_n_sb;
    int observed_cols;
    int observed_m_bands;
    int observed_k_blocks;
    int observed_s;
    uint64_t mid_tsc_sum[OZAKI_ROW_PROBE_MAX];
    uint64_t mid_count[OZAKI_ROW_PROBE_MAX];
    uint64_t mid_tsc_min[OZAKI_ROW_PROBE_MAX];
    uint64_t mid_tsc_max[OZAKI_ROW_PROBE_MAX];
    uint64_t fin_tsc_sum[OZAKI_ROW_PROBE_MAX];
    uint64_t fin_count[OZAKI_ROW_PROBE_MAX];
    uint64_t fin_tsc_min[OZAKI_ROW_PROBE_MAX];
    uint64_t fin_tsc_max[OZAKI_ROW_PROBE_MAX];
} ozaki_row_probe_t;

extern ozaki_row_probe_t g_ozaki_row_probe;

static inline void ozaki_row_probe_record(int row_idx, int is_final, uint64_t dt) {
    if (row_idx < 0 || row_idx >= OZAKI_ROW_PROBE_MAX) return;
    if (is_final) {
        g_ozaki_row_probe.fin_tsc_sum[row_idx] += dt;
        if (g_ozaki_row_probe.fin_count[row_idx] == 0u || dt < g_ozaki_row_probe.fin_tsc_min[row_idx])
            g_ozaki_row_probe.fin_tsc_min[row_idx] = dt;
        if (dt > g_ozaki_row_probe.fin_tsc_max[row_idx])
            g_ozaki_row_probe.fin_tsc_max[row_idx] = dt;
        g_ozaki_row_probe.fin_count[row_idx]++;
    } else {
        g_ozaki_row_probe.mid_tsc_sum[row_idx] += dt;
        if (g_ozaki_row_probe.mid_count[row_idx] == 0u || dt < g_ozaki_row_probe.mid_tsc_min[row_idx])
            g_ozaki_row_probe.mid_tsc_min[row_idx] = dt;
        if (dt > g_ozaki_row_probe.mid_tsc_max[row_idx])
            g_ozaki_row_probe.mid_tsc_max[row_idx] = dt;
        g_ozaki_row_probe.mid_count[row_idx]++;
    }
}
#endif

static inline int row_pf_stride(int cols) {
    return cols <= 8 ? 256 : cols <= 16 ? 128 : 64;
}

static inline const int8_t *block_a(const amx_pass_t *p, const amx_block_t *b, int ms) {
    return kcslab_block_ptr(b->a, p->ctx->Mp, b->kb, p->kc, b->kt, b->mp + ms);
}

static inline const int8_t *block_b(const amx_pass_t *p, const amx_block_t *b, int ns) {
    return kcslab_block_ptr(b->b, p->ctx->Np, b->kb, p->kc, b->kt, b->np + ns);
}

static inline void prefetch_l3_block(const l3kb_geometry_t *g, const amx_block_t *next,
                                     int mp, int np, int kc, int mode, int step, int steps) {
    if (!next || !mode) return;
    int stride = 512 >> mode;
    int chunks = next->kt * 2048 / stride;
    int nb = next->nt > g->pm ? (next->nt - g->pm + g->P_m - 1) / g->P_m : 0;
    int na = next->mt > g->pn ? (next->mt - g->pn + g->P_n - 1) / g->P_n : 0;
    int64_t total = (int64_t)(na + nb) * chunks;
    int end = (int)((step + 1) * total / steps);
    for (int i = (int)(step * total / steps); i < end; ++i) {
        int j = i / chunks;
        const int8_t *base = j < nb
            ? kcslab_block_ptr(next->b, np, next->kb, kc, next->kt, next->np + g->pm + j * g->P_m)
            : kcslab_block_ptr(next->a, mp, next->kb, kc, next->kt, next->mp + g->pn + (j - nb) * g->P_n);
        _mm_prefetch((const char *)(base + (i % chunks) * stride), _MM_HINT_T2);
    }
}

static inline void prefetch_next(const amx_pass_t *p, const amx_block_t *next, int i, int rows) {
    prefetch_l3_block(p->grid, next, p->ctx->Mp, p->ctx->Np, p->kc,
                      (p->ctx->use_nt_u8 >> 15) & 3, i, rows);
}

static inline __attribute__((always_inline)) void accumulate_block(
    const amx_pass_t *p, const amx_block_t *b, const amx_block_t *next,
    int rev_ms, int load) {
    const int stream = p->ctx->stream_b, cols = b->nt, rows = b->mt;
    const int flags = p->ctx->use_nt_u8;
#if OZAKI_ASM_PROFILE == OZAKI_ASM_A
    const bool pipe = pending_has_work(p->pending, p->crt_mode, b->kt);
#else
    const bool pipe = false;
#endif
    for (int i = 0; i < rows; ++i) {
        prefetch_next(p, next, i, rows);
        int ms = rev_ms ? rows - 1 - i : i;
        int ns0 = (i & 1) ? cols - 1 : 0;
        int dir = (i & 1) ? -1 : 1;
        int next_ms = ms + (rev_ms ? -1 : 1);
        const int8_t *ap = block_a(p, b, ms);
        int32_t *c_row = p->c + (size_t)ms * cols * 1024u;
        const int8_t *next_a = i + 1 < rows ? block_a(p, b, next_ms) : NULL;
        int32_t *next_c = i + 1 < rows
            ? p->c + ((size_t)next_ms * cols + (cols - 1 - ns0)) * 1024u : NULL;
        if ((flags & 512) && !pipe) {
            int stride = row_pf_stride(cols);
            int depth = b->kt;
            if (i + 1 == rows && next) {
                next_c = p->c + (size_t)next->first_ms * cols * 1024u;
                next_a = block_a(p, next, next->first_ms);
                depth = next->kt;
            }
            amx_row_pf_args_t args = {
                ap, block_b(p, b, ns0), c_row + (size_t)ns0 * 1024u,
                b->kt, p->row_stride, load, stream, cols,
                dir * 2048LL * b->kt, dir * 4096LL, next_c, next_a,
                next_a ? stride : 0, next_a ? depth * 2048LL / stride : 0
            };
#ifdef OZAKI_ROW_TIMING_PROBE
            uint64_t pt0 = p->probe_tid0 ? __rdtsc() : 0u;
#endif
            run_amx_row_pf(&args);
#ifdef OZAKI_ROW_TIMING_PROBE
            if (p->probe_tid0) ozaki_row_probe_record(i, 0, __rdtsc() - pt0);
#endif
            continue;
        }
        for (int j = 0; j < cols; ++j) {
            int ns = ns0 + dir * j;
            const int8_t *bp = block_b(p, b, ns);
            int32_t *c = c_row + (size_t)ns * 1024u;
#if OZAKI_ASM_PROFILE == OZAKI_ASM_A
            if (pipe && pending_issue(p->pending, p->ctx, p->crt_mode,
                                      ap, bp, c, b->kt, load, p->nt_c)) continue;
#endif
            if (flags & 2) {
                size_t chunk = ((size_t)b->kt * 2048u / cols) & ~(size_t)63;
                bool pf = next_a && (!p->grid || chunk >= 64u);
                amx_pf_args_t args = {
                    ap, bp, c, b->kt, 128, load, stream & 1,
                    j + 1 < cols ? c + dir * 1024 : next_c,
                    pf ? next_a + (size_t)j * chunk : NULL,
                    pf ? (chunk >= (size_t)b->kt * 128u ? 128 : 64) : 0
                };
                run_amx_pf(&args);
            } else {
                run_pure_amx_2x2(ap, bp, c, b->kt, 128, load, stream & 1);
            }
        }
    }
}

/* Fused final K block. Carry the preceding tile's i32 and residue pointers
 * together. A row call drains its own tail on the final row. */
static inline __attribute__((always_inline)) void finish_block(
    const amx_pass_t *p, const amx_block_t *b, const amx_block_t *next,
    uint8_t *rem, int rem_cols, bool load, bool mod_only) {
    const int cols = b->nt, rows = b->mt, t = p->t;
    const int flags = p->ctx->use_nt_u8, stream = p->ctx->stream_b;
    const ozaki_amx_moduli_t *tbl = p->ctx->tbl;
    const size_t pitch = (size_t)p->ctx->s * 1024u;
    const int32_t *carry_c = NULL;
    uint8_t *carry_rem = NULL;
    if ((flags & 512) && (!mod_only || load)) {
        for (int ms = 0; ms < rows; ++ms) {
            prefetch_next(p, next, ms, rows);
            int dir = (ms & 1) ? -1 : 1;
            int first = (ms & 1) ? cols - 1 : 0, last = cols - 1 - first;
            int32_t *c_row = load ? p->c + (size_t)ms * cols * 1024u : p->ping[ms & 1];
            uint8_t *u8_row = rem + (size_t)ms * rem_cols * pitch;
            const bool final = ms + 1 == rows;
            const int32_t *next_c = NULL;
            const int8_t *pf = NULL;
            int stride = row_pf_stride(cols), depth = b->kt;
            if (!final) {
                if (load) next_c = c_row + ((size_t)cols + last) * 1024u;
                pf = block_a(p, b, ms + 1);
            } else if (next) {
                pf = block_a(p, next, next->first_ms);
                stride = row_pf_stride(next->nt);
                depth = next->kt;
            }
            amx_row_mod_args_t args = {
                block_a(p, b, ms), block_b(p, b, first),
                load ? c_row + (size_t)first * 1024u : c_row,
                b->kt, p->row_stride, load, stream, cols, dir * 2048LL * b->kt,
                load ? dir * 4096LL : 0, carry_c, carry_rem,
                u8_row + first * pitch, dir * (int64_t)pitch, 32,
                (int32_t)tbl->m[t], tbl->magic_i32[t], p->mod_slice, p->nt, final,
                next_c, pf, pf ? stride : 0, pf ? depth * 2048LL / stride : 0
            };
#ifdef OZAKI_ROW_TIMING_PROBE
            uint64_t pt0 = p->probe_tid0 ? __rdtsc() : 0u;
#endif
            run_amx_row_mod(&args);
#ifdef OZAKI_ROW_TIMING_PROBE
            if (p->probe_tid0) ozaki_row_probe_record(ms, 1, __rdtsc() - pt0);
#endif
            carry_c = load ? c_row + (size_t)last * 1024u : c_row;
            carry_rem = u8_row + last * pitch;
        }
        return;
    }

    /* L3 requires at least two K blocks. A single compact block can
     * alternate between two tiles because there are no earlier sums. */
    for (int ms = 0; ms < rows; ++ms) {
        if (!mod_only) prefetch_next(p, next, ms, rows);
        const int8_t *ap = block_a(p, b, ms);
        size_t chunk = ((size_t)b->kt * 2048u / cols) & ~(size_t)63;
        const int8_t *pf = (flags & 2) && ms + 1 < rows && chunk >= (size_t)b->kt * 128u
            ? block_a(p, b, ms + 1) : NULL;
        for (int ns = 0; ns < cols; ++ns) {
            size_t idx = (size_t)ms * cols + ns;
            int32_t *c = load ? p->c + idx * 1024u : p->ping[idx & 1];
            const int32_t *next_c = (flags & 2) && load && idx + 1 < (size_t)rows * cols
                ? c + 1024 : NULL;
            amx_mod_pipe_args_t args = {
                ap, block_b(p, b, ns), c, b->kt, 128, load, stream & 1,
                carry_c, carry_rem, 32, (int32_t)tbl->m[t], tbl->magic_i32[t], p->mod_slice,
                p->nt && carry_rem && !((uintptr_t)carry_rem & 63u), next_c,
                pf ? pf + (size_t)ns * chunk : NULL
            };
            run_amx_mod(&args);
            carry_c = c;
            carry_rem = rem + ((size_t)ms * rem_cols + ns) * pitch;
        }
    }
    if (carry_c)
        reduce_tile_32x32_i32_to_u8_nt_mod(tbl, t, p->mod_slice, (const int32_t (*)[32])carry_c,
                                           carry_rem, 32, p->nt && !((uintptr_t)carry_rem & 63u));
}

/* Concatenate compact macros without padding the last row or column
 * to mc/nc. Previous row bands cover i0*Np cells, preceding columns
 * in this band cover j0 times its padded height. */
static inline uint8_t *macro_residues(const ozaki_gemm_ctx_t *ctx, int i0, int j0, int m_tiles) {
    return ctx->c_rem_global + ((size_t)i0 * ctx->Np + (size_t)j0 * m_tiles * 32u) * ctx->s;
}

/* Preload prior uint8 residues [0, m_t-1] into row-major int32 scratch for
 * modular K-slab accumulation on non-byte-partial or single-kc tail slabs. */
static inline void load_rem_block_to_i32(const uint8_t *rem, int rem_cols, int s,
                                         int rows, int cols, int32_t *c_i32) {
    const size_t pitch = (size_t)s * 1024u;
    for (int ms = 0; ms < rows; ++ms) {
        const uint8_t *rrow = rem + (size_t)ms * (size_t)rem_cols * pitch;
        int32_t *crow = c_i32 + (size_t)ms * (size_t)cols * 1024u;
        for (int ns = 0; ns < cols; ++ns) {
            const uint8_t *src = rrow + (size_t)ns * pitch;
            int32_t *dst = crow + (size_t)ns * 1024u;
            for (int k = 0; k < 1024; k += 16) {
                _mm512_store_si512(dst + k, _mm512_cvtepu8_epi32(
                    _mm_loadu_si128((const __m128i *)(src + k))));
            }
        }
    }
}

static inline __attribute__((always_inline)) void run_ozaki_all_slices(
    ozaki_amx_plan_t *plan, int tid, ozaki_gemm_ctx_t *ctx, bool mod_only,
    bool manage_tiles, int *bar_sense_io) {
    const int nthreads = plan_active_nthreads(plan);
    const ozaki_amx_moduli_t *tbl = ctx->tbl;
    const int s = ctx->s;
    const int mc = ctx->mc;
    int nc = ctx->nc;
    const int kp = ctx->Kp;
    const int kc = compute_kc_eff(ctx->kc, kp);
    const int k_tiles_total = ctx->K_tiles;
    const int kc_tiles = kc / 64;
    const int num_kb_blocks = (k_tiles_total + kc_tiles - 1) / kc_tiles;
    const int crt_pipe_mode = (!mod_only && OZAKI_ASM_PROFILE == OZAKI_ASM_A &&
                              s <= CRT_PACK128_MAX_S && ctx->alpha == 1.0 && ctx->beta == 0.0)
        ? ctx->crt_pipe_mode : 0;

    const size_t a_slice_stride = (size_t)ctx->Mp * (size_t)ctx->Kp;
    const size_t b_slice_stride = (size_t)ctx->Np * (size_t)ctx->Kp;
    const int n_tiles_total = ctx->Np / 32;
    const bool use_nt_c = !mod_only && (ctx->beta == 0.0) &&
                          ((size_t)ctx->M * (size_t)ctx->ldc * sizeof(double) > (16u << 20));
    const bool use_nt_u8_flag = ((ctx->use_nt_u8 & 1) != 0);
    const int  nn_bar_mode    = (ctx->use_nt_u8 & 8) ? 0 : ((ctx->use_nt_u8 & 4) ? 4 : 1);
    const int  pm_cap         = (ctx->use_nt_u8 >> 4) & 0xF;
    const bool no_t_bar       = ((ctx->use_nt_u8 & 256) != 0);
    const bool use_row_asm    = ((ctx->use_nt_u8 & 512) != 0);
    const bool nt_u8_global = use_nt_u8_flag &&
                              ((size_t)ctx->s * (size_t)ctx->Mp * (size_t)ctx->Np > (32u << 20));

    ozaki_worker_scratch_t *scr = &plan_active_worker(plan, tid)->scratch;
    int32_t *c_i32_local = scr->c_i32_local;
    int32_t c_ping[2][1024] __attribute__((aligned(64)));


    if (manage_tiles) {
        ozaki_tilecfg_t cfg;
        init_tilecfg_16x64(&cfg);
        _tile_loadconfig(&cfg);
    }

    int bar_sense = bar_sense_io ? *bar_sense_io : plan_active_worker(plan, tid)->bar_sense;
    /* The largest allowed divisor gives the fewest column groups.
     * If even that grid is too wide, divide N into narrower, tile-aligned
     * macros. Never increase a scratch dimension or change the K order. */
    int P_m = nthreads < ctx->m_macros ? nthreads : ctx->m_macros;
    if (pm_cap > 0 && P_m > pm_cap) P_m = pm_cap;
    if (P_m < 1) P_m = 1;
    while (P_m > 1 && (nthreads % P_m)) --P_m;
    const int P_n = (nthreads > 0) ? (nthreads / P_m) : 1;
    int n_macros = ctx->n_macros;
    if (n_macros < P_n && ctx->Np > 0) {
        nc = round_up_i(1 + (ctx->Np - 1) / P_n, 32);
        n_macros = 1 + (ctx->Np - 1) / nc;
    }
    const int pm = tid % P_m;
    const int pn = tid / P_m;
    const bool lockstep_nn = (P_m > 1 || nthreads == 1);
    const int eff_nn_bar_mode = (P_n == 1) ? nn_bar_mode : 0;

    int nn_base = n_macros / P_n;
    int nn_rem = n_macros % P_n;
    int nn_start = pn * nn_base + (pn < nn_rem ? pn : nn_rem);
    int nn_end = nn_start + nn_base + (pn < nn_rem ? 1 : 0);

    int m_l3_macros = ctx->m_macros;
    if (lockstep_nn) {
        if (ctx->m_l3_rows != 0) {
            if (ctx->m_l3_rows < 0) {
                size_t target_rows = (32u << 20) / (size_t)ctx->Kp;
                m_l3_macros = (int)(target_rows / (size_t)mc);
            } else {
                m_l3_macros = ctx->m_l3_rows / mc;
            }
            int min_m = (P_m > 1) ? P_m : 1;
            if (m_l3_macros < min_m) m_l3_macros = min_m;
            if (P_m > 1) {
                m_l3_macros = (m_l3_macros / P_m) * P_m;
                if (m_l3_macros < P_m) m_l3_macros = P_m;
            }
            if (m_l3_macros > ctx->m_macros) m_l3_macros = ctx->m_macros;
        }
    }
    const int num_m_bands = lockstep_nn ? ((ctx->m_macros + m_l3_macros - 1) / m_l3_macros) : 1;

    double t_loop0 = (!mod_only && tid == 0) ? now_ms() : 0.0;
    double local_crt_drain_ms = 0.0;

    for (int t = 0; t < s; ++t) {
        if (t > 0 && nthreads > 1 && !no_t_bar) {
            ozaki_spin_bar_wait(&plan->sbar, &bar_sense);
        }
        /* Custom moduli can place the modulo-256 slice at any index. */
        const int mod_slice_arg = mod_only ? (tbl->m[t] == 256U ? 0 : 1) : t;
        const int8_t *a_base = ctx->a_pack + (size_t)t * a_slice_stride;
        const int8_t *b_base = ctx->b_pack + (size_t)t * b_slice_stride;
        const bool do_crt_pipe = (t == s - 1 && crt_pipe_mode > 0);
        const bool slice_nt_u8 = nt_u8_global && (t < s - 1 || crt_pipe_mode == 0);
        const int64_t row_c_stride = (!mod_only && use_row_asm && !do_crt_pipe) ? 64LL : 128LL;

#if OZAKI_ASM_PROFILE == OZAKI_ASM_A
        pending_crt_t pending = {0};
#endif
        const amx_pass_t pass = {
            ctx, NULL, c_i32_local, c_ping, kc_tiles, row_c_stride, t, mod_slice_arg, slice_nt_u8,
#if OZAKI_ASM_PROFILE == OZAKI_ASM_A
            &pending, crt_pipe_mode, use_nt_c,
#endif
#ifdef OZAKI_ROW_TIMING_PROBE
            false,
#endif
        };

        for (int mb = 0; mb < num_m_bands; ++mb) {
            if (lockstep_nn && mb > 0 && nthreads > 1) {
                ozaki_spin_bar_wait(&plan->sbar, &bar_sense);
            }
            int m_band_start = mb * m_l3_macros;
            int m_band_len = ctx->m_macros - m_band_start;
            if (m_band_len > m_l3_macros) m_band_len = m_l3_macros;

            int mm_start = m_band_start, mm_end = m_band_start + m_band_len;
            if (lockstep_nn) {
                int mm_base = m_band_len / P_m;
                int mm_rem = m_band_len % P_m;
                mm_start = m_band_start + pm * mm_base + (pm < mm_rem ? pm : mm_rem);
                mm_end = mm_start + mm_base + (pm < mm_rem ? 1 : 0);
            }
            const int rev_nn = lockstep_nn ? (mb & 1) : 0;

            for (int nn_i = nn_start; nn_i < nn_end; ++nn_i) {
                if (lockstep_nn && nn_i > nn_start && nthreads > 1 &&
                    eff_nn_bar_mode > 0 && ((nn_i - nn_start) % eff_nn_bar_mode) == 0) {
                    ozaki_spin_bar_wait(&plan->sbar, &bar_sense);
                }
                int nn = rev_nn ? (nn_end - 1 - (nn_i - nn_start)) : nn_i;

                for (int mm = mm_start; mm < mm_end; ++mm) {
                    int i0 = mm * mc;
                    int j0 = nn * nc;
                    int mp0 = i0 / 32;
                    int np0 = j0 / 32;
                    int m_eff = (ctx->M - i0 < mc) ? (ctx->M - i0) : mc;
                    int n_eff = (ctx->N - j0 < nc) ? (ctx->N - j0) : nc;
                    int m_sub_cnt = round_up_i(m_eff, 32) / 32;
                    int n_sub_cnt = round_up_i(n_eff, 32) / 32;
                    int total_tiles = m_sub_cnt * n_sub_cnt;
                    /* Modular output follows the global tile grid; real CRT reads compact macros. */
                    const int rem_row_tiles = mod_only ? n_tiles_total : n_sub_cnt;
                    uint8_t *macro_rem_base = macro_residues(ctx, i0, j0, mod_only ? 1 : m_sub_cnt);
                    uint8_t *slice_rem_base = macro_rem_base + (size_t)t * 1024u;
                    const bool accum_rem = mod_only && ctx->accum_rem;
                    if (accum_rem) {
                        load_rem_block_to_i32(slice_rem_base, rem_row_tiles, s,
                                              m_sub_cnt, n_sub_cnt, c_i32_local);
                    }

                    /* Accumulate all but the final K block. */
                    int seg_kt = 0;
                    for (int kb_blk = 0; kb_blk < num_kb_blocks - 1; ++kb_blk) {
                        int cur_kt = kc_tiles;
                        int rem_kt = k_tiles_total - kb_blk * kc_tiles;
                        if (rem_kt < cur_kt) cur_kt = rem_kt;
                        int is_first = (kb_blk == 0);
                        if (k_tiles_total > 1024 && seg_kt + cur_kt > 1024) {
                            reduce_local_i32_inplace_mod(tbl, t, mod_slice_arg, c_i32_local, total_tiles);
                            seg_kt = 0;
                        }
                        const amx_block_t block = {
                            a_base, b_base, mp0, m_sub_cnt, np0, n_sub_cnt, kb_blk, cur_kt, 0
                        };
                        accumulate_block(&pass, &block, NULL, (num_kb_blocks - 1 - kb_blk) & 1, !is_first || accum_rem);
                        seg_kt += cur_kt;
                    }

#if OZAKI_ASM_PROFILE == OZAKI_ASM_A
                    local_crt_drain_ms += pending_drain(&pending, ctx, tid, use_nt_c);
#endif

                    /* Last kb_blk pass: fused AMX || Barrett Mod writing 1024 B/slice tile-contiguous uint8 */
                    int last_kb_blk = num_kb_blocks - 1;
                    int last_kt = k_tiles_total - last_kb_blk * kc_tiles;
                    int load_c = (num_kb_blocks > 1 || accum_rem) ? 1 : 0;
                    if (k_tiles_total > 1024 && seg_kt + last_kt > 1024) {
                        reduce_local_i32_inplace_mod(tbl, t, mod_slice_arg, c_i32_local, total_tiles);
                        seg_kt = 0;
                    }

                    const amx_block_t last = {
                        a_base, b_base, mp0, m_sub_cnt, np0, n_sub_cnt, last_kb_blk, last_kt, 0
                    };
                    finish_block(&pass, &last, NULL, slice_rem_base, rem_row_tiles, load_c, mod_only);

                    if (do_crt_pipe) {
                        if (m_eff == mc && n_eff == nc && num_kb_blocks >= 2) {
#if OZAKI_ASM_PROFILE == OZAKI_ASM_A
                            pending = (pending_crt_t){macro_rem_base, i0, j0, n_sub_cnt, 0, total_tiles, 0, 0};
#endif
                        } else {
                            double td0 = (tid == 0) ? now_ms() : 0.0;
                            emit_crt_macro_tiled1024(
                                tbl, s, m_eff, n_eff, m_sub_cnt, n_sub_cnt, macro_rem_base,
                                ctx->mu + i0, ctx->nu + j0,
                                ctx->C + (size_t)i0 * (size_t)ctx->ldc + (size_t)j0, ctx->ldc, use_nt_c ? 1 : 0,
                                ctx->alpha, ctx->beta);
                            if (tid == 0) local_crt_drain_ms += (now_ms() - td0);
                        }
                    }
                }
            }
        }

        if (slice_nt_u8) _mm_sfence();

        if (!mod_only && t == s - 1) {
            if (crt_pipe_mode > 0) {
#if OZAKI_ASM_PROFILE == OZAKI_ASM_A
                local_crt_drain_ms += pending_drain(&pending, ctx, tid, use_nt_c);
#endif
            } else {
                if (nthreads > 1) {
                    ozaki_spin_bar_wait(&plan->sbar, &bar_sense);
                }
                double td0 = (tid == 0) ? now_ms() : 0.0;
                for (int mb = 0; mb < num_m_bands; ++mb) {
                    int m_band_start = mb * m_l3_macros;
                    int m_band_len = ctx->m_macros - m_band_start;
                    if (m_band_len > m_l3_macros) m_band_len = m_l3_macros;
                    int mm_start = m_band_start, mm_end = m_band_start + m_band_len;
                    if (lockstep_nn) {
                        int mm_base = m_band_len / P_m;
                        int mm_rem = m_band_len % P_m;
                        mm_start = m_band_start + pm * mm_base + (pm < mm_rem ? pm : mm_rem);
                        mm_end = mm_start + mm_base + (pm < mm_rem ? 1 : 0);
                    }
                    for (int nn = nn_start; nn < nn_end; ++nn) {
                        for (int mm = mm_start; mm < mm_end; ++mm) {
                            int i0 = mm * mc;
                            int j0 = nn * nc;
                            int m_eff = (ctx->M - i0 < mc) ? (ctx->M - i0) : mc;
                            int n_eff = (ctx->N - j0 < nc) ? (ctx->N - j0) : nc;
                            int m_sub_cnt = round_up_i(m_eff, 32) / 32;
                            int n_sub_cnt = round_up_i(n_eff, 32) / 32;
                            const uint8_t *macro_rem_base = macro_residues(ctx, i0, j0, m_sub_cnt);
                            emit_crt_macro_tiled1024(
                                tbl, s, m_eff, n_eff, m_sub_cnt, n_sub_cnt, macro_rem_base,
                                ctx->mu + i0, ctx->nu + j0,
                                ctx->C + (size_t)i0 * (size_t)ctx->ldc + (size_t)j0, ctx->ldc, use_nt_c ? 1 : 0,
                                ctx->alpha, ctx->beta);
                        }
                    }
                }
                if (tid == 0) local_crt_drain_ms += (now_ms() - td0);
            }
        }
    }

    if (use_nt_c) _mm_sfence();
    if (bar_sense_io) *bar_sense_io = bar_sense;
    if (manage_tiles) _tile_release();
    if (!mod_only && tid == 0) {
        double t_loop1 = now_ms();
        double elapsed_t0 = t_loop1 - t_loop0;
        ctx->crt_ms_t0 = local_crt_drain_ms;
        ctx->amx_ms_t0 = (elapsed_t0 > local_crt_drain_ms) ? (elapsed_t0 - local_crt_drain_ms) : 0.0;
    }
}

static void task_ozaki_coproc_all_slices(ozaki_amx_plan_t *plan, int tid, void *raw_ctx) {
    run_ozaki_all_slices(plan, tid, raw_ctx, false, true, NULL);
}

static void task_ozaki_mod_only_all_slices(ozaki_amx_plan_t *plan, int tid, void *raw_ctx) {
    run_ozaki_all_slices(plan, tid, raw_ctx, true, true, NULL);
}

/*
 * 3-Level L3-Resident Superblock K-Blocked Co-Processor Loop (flag bit 1024):
 *   Outer:  slice t = 0..s-1
 *   L3 SB:  (m_sb, n_sb) superblock of M_L3_sb x N_L3_sb (packed in m_l3_rows:
 *           lo16 = M_L3_sb/32, hi16 = N_L3_sb/32; default 4096x4096) with zigzag n_sb
 *   Grid:   P_m x P_n = nthreads across the superblock (2 MiB per worker for i32 or byte partials)
 *   K-loop: kb_blk across K_tiles/kc_tiles (zigzagged across superblocks unless flag bit 8192 is set),
 *           with optional barrier cadence in bits 11..12 (0=none, 1=every kb_blk, 2=superblock-only, 3=every 2 kb_blk)
 *   Output: direct row-major tile-indexed c_rem_global[(mp_abs * n_tiles_total + np_abs) * s * 1024 + t * 1024],
 *           followed by contiguous sequential IFMA CRT across all nthreads (exact 0 bit diffs vs v1.0).
 */
static inline l3kb_geometry_t l3kb_compute_geometry(
    int m_tiles_total, int n_tiles_total, int m_l3_rows,
    int nthreads, int pm_cap, int tid, size_t tile_limit) {
    int m_sb_tiles = 128; /* 4096 rows default */
    int n_sb_tiles = 128; /* 4096 cols default */
    if (m_l3_rows > 0) {
        int lo = (int)((unsigned)m_l3_rows & 0xFFFFu);
        int hi = (int)(((unsigned)m_l3_rows >> 16) & 0x7FFFu);
        if (lo > 0) m_sb_tiles = lo;
        if (hi > 0) n_sb_tiles = hi;
    }
    if (m_sb_tiles > m_tiles_total) m_sb_tiles = m_tiles_total;
    if (n_sb_tiles > n_tiles_total) n_sb_tiles = n_tiles_total;
    if (m_sb_tiles < 1) m_sb_tiles = 1;
    if (n_sb_tiles < 1) n_sb_tiles = 1;

    int P_m = 1, P_n = nthreads;
    if (nthreads <= 1) {
        P_m = 1;
        P_n = 1;
    } else if (pm_cap > 0) {
        int d_max = (pm_cap < nthreads) ? pm_cap : nthreads;
        for (int d = d_max; d >= 1; --d) {
            if ((nthreads % d) == 0) {
                P_m = d;
                P_n = nthreads / d;
                break;
            }
        }
    } else {
        int64_t best_cost = -1;
        int best_full = -1;
        for (int d = 1; d <= nthreads; ++d) {
            if ((nthreads % d) != 0) continue;
            int pn_c = nthreads / d;
            int full_ok = (d <= m_sb_tiles && pn_c <= n_sb_tiles) ? 1 : 0;
            int64_t cost = (int64_t)m_sb_tiles * (int64_t)pn_c + (int64_t)n_sb_tiles * (int64_t)d;
            if (full_ok > best_full ||
                (full_ok == best_full && (best_cost < 0 || cost <= best_cost))) {
                best_full = full_ok;
                best_cost = cost;
                P_m = d;
                P_n = pn_c;
            }
        }
    }

    /* 512 i32 tiles or 1024 byte tiles fit in the same 2 MiB slot. */
    for (;;) {
        int max_m_c = (m_sb_tiles + P_m - 1) / P_m;
        int max_n_c = (n_sb_tiles + P_n - 1) / P_n;
        if ((size_t)max_m_c * (size_t)max_n_c <= tile_limit) break;
        if (max_m_c >= max_n_c && m_sb_tiles > 1) {
            m_sb_tiles = (m_sb_tiles + 1) / 2;
        } else if (n_sb_tiles > 1) {
            n_sb_tiles = (n_sb_tiles + 1) / 2;
        } else {
            break;
        }
    }

    return (l3kb_geometry_t){
        .m_sb_tiles = m_sb_tiles,
        .n_sb_tiles = n_sb_tiles,
        .num_m_sb = (m_tiles_total + m_sb_tiles - 1) / m_sb_tiles,
        .num_n_sb = (n_tiles_total + n_sb_tiles - 1) / n_sb_tiles,
        .P_m = P_m,
        .P_n = P_n,
        .pm = tid % P_m,
        .pn = tid / P_m,
    };
}

/* Divide one superblock dimension with the first workers owning any
 * remainder. A short edge may leave some workers with no tiles. */
static inline void split_panels(int sb, int size, int total, int id, int workers,
                                int *start, int *count) {
    int base = sb * size;
    int len = total - base < size ? total - base : size;
    int per = len / workers, rem = len % workers;
    *start = base + id * per + (id < rem ? id : rem);
    *count = per + (id < rem);
}

static inline void set_k_block(amx_block_t *b, const amx_pass_t *p, int kb) {
    b->kb = kb;
    int left = p->ctx->K_tiles - kb * p->kc;
    b->kt = left < p->kc ? left : p->kc;
}

/* Use exactly the same worker geometry for execution and lookahead. */
static inline amx_block_t worker_superblock(const amx_pass_t *p, int t, int outer, int inner,
                                           int inner_count, int seq, int blocks) {
    const l3kb_geometry_t *g = p->grid;
    const ozaki_gemm_ctx_t *ctx = p->ctx;
    bool n_outer = (ctx->use_nt_u8 & 16384) != 0;
    int i = outer & 1 ? inner_count - 1 - inner : inner;
    amx_block_t b;
    split_panels(n_outer ? i : outer, g->m_sb_tiles, ctx->Mp / 32, g->pm, g->P_m, &b.mp, &b.mt);
    split_panels(n_outer ? outer : i, g->n_sb_tiles, ctx->Np / 32, g->pn, g->P_n, &b.np, &b.nt);
    b.a = ctx->a_pack + (size_t)t * ctx->Mp * ctx->Kp;
    b.b = ctx->b_pack + (size_t)t * ctx->Np * ctx->Kp;
    /* When 16 or more workers share A, start alternate column groups
     * at opposite ends of the same panel range. K order is unchanged. */
    bool stagger = g->P_n >= 16 && (g->pn & 1);
    b.first_ms = b.mt && (((blocks - 1) & 1) ^ stagger) ? b.mt - 1 : 0;
    bool reverse = !(ctx->use_nt_u8 & 8192) && (seq & 1);
    set_k_block(&b, p, reverse ? blocks - 1 : 0);
    return b;
}

#if OZAKI_ASM_PROFILE == OZAKI_ASM_B
/* One K pass. Local bytes are addressed in logical worker coordinates,
 * independent of the traversal order. Global residues may be merged on entry
 * (global_in != NULL, K-slab > 0) and written on the final K pass (global_out). */
static inline void residue_block(const amx_pass_t *p, const amx_block_t *b,
                                 const amx_block_t *next, bool merge,
                                 const uint8_t *global_in, uint8_t *global_out) {
    const int cols = b->nt, rows = b->mt;
    const int in_pitch = global_in ? p->ctx->s * 1024 : 1024;
    const int out_pitch = global_out ? p->ctx->s * 1024 : 1024;
    const int delta = b->first_ms ? -1 : 1;
    const ozaki_amx_moduli_t *tbl = p->ctx->tbl;
    amx_row_kc_args_t a = { .row = {
        .k_tiles = b->kt, .c_stride_bytes = 64,
        .stream_b = p->ctx->stream_b, .n_sub = cols, .u8_row_stride = 32,
        .mod_m = tbl->m[p->t], .mod_magic = tbl->magic_i32[p->t],
        .use_nt_u8 = global_out && p->nt
    }};
    /* The byte loop drains every row of the previous dot before its
     * first tile store, so a single 4 KiB tile also covers row carry. */
    a.row.c_inout = a.ping_alt = p->ping[0];
    for (int i = 0; i < rows; ++i) {
        prefetch_next(p, next, i, rows);
        int ms = b->first_ms + i * delta;
        int dir = (i & 1) ? -1 : 1;
        int first = (i & 1) ? cols - 1 : 0, last = cols - 1 - first;
        uint8_t *local = (uint8_t *)p->c + (size_t)ms * cols * 1024u;
        const uint8_t *src = global_in ? global_in + (size_t)ms * (p->ctx->Np / 32) * in_pitch : local;
        uint8_t *out = global_out ? global_out + (size_t)ms * (p->ctx->Np / 32) * out_pitch : local;
        const amx_block_t *pf = i + 1 < rows ? b : next;
        int stride = pf ? row_pf_stride(pf->nt) : 0;
        a.row.pf_l2 = pf ? block_a(p, pf, pf == b ? ms + delta : pf->first_ms) : NULL;
        a.row.pf_l2_stride = stride;
        a.row.pf_l2_steps = pf ? pf->kt * 2048LL / stride : 0;
        a.row.ap = block_a(p, b, ms);
        a.row.bp = block_b(p, b, first);
        a.row.bp_step = dir * b->kt * 2048LL;
        a.old = merge ? src + (size_t)first * (size_t)in_pitch : NULL;
        a.old_step = dir * in_pitch;
        a.row.u8_out = out + (size_t)first * (size_t)out_pitch;
        a.row.u8_step = dir * out_pitch;
        a.row.reduce_last = i + 1 == rows;
#ifdef OZAKI_ROW_TIMING_PROBE
        uint64_t pt0 = p->probe_tid0 ? __rdtsc() : 0u;
#endif
        amx_2x2_row_kc_asm(&a);
#ifdef OZAKI_ROW_TIMING_PROBE
        if (p->probe_tid0) ozaki_row_probe_record(i, global_out != NULL, __rdtsc() - pt0);
#endif
        a.row.prev_c_in = a.row.c_inout;
        a.row.prev_u8_in = out + (size_t)last * (size_t)out_pitch;
        a.prev_old = merge ? src + (size_t)last * (size_t)in_pitch : NULL;
    }
}
#endif

static inline void emit_crt_uniform_range(const ozaki_gemm_ctx_t *ctx, int tid,
                                          int nthreads, bool use_nt_c) {
    const int n_tiles_total = ctx->Np / 32;
    const size_t total_out_tiles = (size_t)(ctx->Mp / 32) * (size_t)n_tiles_total;
    size_t t_base = total_out_tiles / (size_t)nthreads;
    size_t t_rem  = total_out_tiles % (size_t)nthreads;
    size_t t_start = (size_t)tid * t_base + ((size_t)tid < t_rem ? (size_t)tid : t_rem);
    size_t t_end   = t_start + t_base + ((size_t)tid < t_rem ? 1u : 0u);
    for (size_t ti = t_start; ti < t_end; ++ti) {
        int mp_abs = (int)(ti / (size_t)n_tiles_total);
        int np_abs = (int)(ti % (size_t)n_tiles_total);
        int i0 = mp_abs * 32;
        int j0 = np_abs * 32;
        int r_lim = (ctx->M - i0 < 32) ? (ctx->M - i0) : 32;
        int c_lim = (ctx->N - j0 < 32) ? (ctx->N - j0) : 32;
        const uint8_t *tile_rem = ctx->c_rem_global + ti * (size_t)ctx->s * 1024u;
        const uint8_t *next_rem = (ti + 1u < t_end) ? (tile_rem + (size_t)ctx->s * 1024u) : NULL;
        double *c_tile_ptr = ctx->C + (size_t)i0 * (size_t)ctx->ldc + (size_t)j0;
        const double *next_c_ptr = (ti + 1u < t_end && np_abs + 1 < n_tiles_total &&
                                    r_lim == 32 && j0 + 64 <= ctx->N)
            ? (c_tile_ptr + 32) : NULL;
        emit_crt_tile_1024_chunks(
            ctx->tbl, ctx->s, r_lim, c_lim, 0, tile_rem, next_rem,
            ctx->mu + i0, ctx->nu + j0,
            c_tile_ptr, next_c_ptr, ctx->ldc, use_nt_c ? 1 : 0, ctx->alpha, ctx->beta);
    }
}

/* Returns true if both independent modular products were scheduled here. */
static inline __attribute__((always_inline)) bool run_ozaki_l3_kblocked(
    ozaki_amx_plan_t *plan, int tid, ozaki_gemm_ctx_t *ctx, bool mod_only,
    bool manage_tiles, int *bar_sense_io, ozaki_gemm_ctx_t *second) {
    const int nthreads = plan_active_nthreads(plan);
    const ozaki_amx_moduli_t *tbl = ctx->tbl;
    const int s = ctx->s;
    const int kp = ctx->Kp;
    const int kc = compute_kc_eff(ctx->kc, kp);
    const int k_tiles_total = ctx->K_tiles;
    const int kc_tiles = kc / 64;
    const int num_kb_blocks = (k_tiles_total + kc_tiles - 1) / kc_tiles;

    const int m_tiles_total = ctx->Mp / 32;
    const int n_tiles_total = ctx->Np / 32;
    const bool use_nt_c = !mod_only && (ctx->beta == 0.0) &&
                          ((size_t)ctx->M * (size_t)ctx->ldc * sizeof(double) > (16u << 20));
    const bool use_nt_u8_flag = ((ctx->use_nt_u8 & 1) != 0);
    const int  pm_cap         = (ctx->use_nt_u8 >> 4) & 0xF;
    const bool no_t_bar       = ((ctx->use_nt_u8 & 256) != 0);
    const bool use_row_asm    = ((ctx->use_nt_u8 & 512) != 0);
    const int  kb_bar_mode    = (ctx->use_nt_u8 >> 11) & 3;
    const bool sb_n_outer     = ((ctx->use_nt_u8 & 16384) != 0);
    /* The C CRT can still drain each completed superblock in mode 1. */
    const int eff_l3_crt_pipe = mod_only ? 0
        : (ctx->crt_pipe_mode == 1 ||
                                 (s > CRT_PACK128_MAX_S && ctx->crt_pipe_mode >= 2))
        ? 1
        : ((ctx->crt_pipe_mode >= 2 && ctx->alpha == 1.0 && ctx->beta == 0.0)
           ? (OZAKI_ASM_PROFILE == OZAKI_ASM_A ? ctx->crt_pipe_mode : 1) : 0);
    const bool nt_u8_global   = use_nt_u8_flag &&
                                ((size_t)ctx->s * (size_t)ctx->Mp * (size_t)ctx->Np > (32u << 20));

#if OZAKI_ASM_PROFILE == OZAKI_ASM_B
    /* Byte residues apply to ordinary DGEMM and modular-only GEMM (ZGEMM).
     * The short reciprocal reduces a fresh dot of at most 1024 terms.
     * Merge old bytes after narrowing. Check capability bits so optional flags
     * (pf2, no_kb_zigzag, kb_bar, sb_order) do not silently drop to INT32. */
    const bool bytes = !ctx->crt_pipe_mode && ctx->stream_b &&
                       pm_cap && nthreads % pm_cap == 0 &&
                       ((ctx->use_nt_u8 & (OZAKI_BYTE_PARTIALS | 512 | 1024)) ==
                        (OZAKI_BYTE_PARTIALS | 512 | 1024)) &&
                       kc <= 1024 && num_kb_blocks > 1;
#else
    const bool bytes = false;
#endif
    size_t tile_limit = (size_t)plan->i32_local_max_tiles;
    int ml = ctx->m_l3_rows;
    if (bytes) {
#ifdef OZAKI_ROW_TIMING_PROBE
        size_t l2_kib_eff = (g_ozaki_row_probe.force_l2_kib > 0)
            ? (size_t)g_ozaki_row_probe.force_l2_kib : ozaki_amx_l2_kib();
#else
        size_t l2_kib_eff = ozaki_amx_l2_kib();
#endif
        ml = ozaki_byte_l2_refine_ml3_l2(
            m_tiles_total, n_tiles_total, nthreads, ctx->use_nt_u8, kc,
            (size_t)plan->i32_local_max_tiles, ml, l2_kib_eff, &tile_limit);
    }
    l3kb_geometry_t geom = l3kb_compute_geometry(
        m_tiles_total, n_tiles_total, ml, nthreads, pm_cap, tid, tile_limit);
#ifdef OZAKI_ROW_TIMING_PROBE
    const bool probe_tid0 = (tid == 0 && g_ozaki_row_probe.enabled &&
                             g_ozaki_row_probe.target_plan == (const void *)plan);
    if (probe_tid0) {
        int probe_np0 = 0, probe_nt0 = 0;
        split_panels(0, geom.n_sb_tiles, n_tiles_total, geom.pn, geom.P_n, &probe_np0, &probe_nt0);
        g_ozaki_row_probe.observed_bytes = bytes ? 1 : 0;
        g_ozaki_row_probe.observed_m_sb = geom.m_sb_tiles;
        g_ozaki_row_probe.observed_n_sb = geom.n_sb_tiles;
        g_ozaki_row_probe.observed_cols = probe_nt0;
        g_ozaki_row_probe.observed_m_bands = geom.num_m_sb;
        g_ozaki_row_probe.observed_k_blocks = num_kb_blocks;
        g_ozaki_row_probe.observed_s = s;
    }
#endif
    const int outer_cnt = sb_n_outer ? geom.num_n_sb : geom.num_m_sb;
    const int inner_cnt = sb_n_outer ? geom.num_m_sb : geom.num_n_sb;

    ozaki_worker_scratch_t *scr = &plan_active_worker(plan, tid)->scratch;
    int32_t *c_i32_local = scr->c_i32_local;
    int32_t c_ping[2][1024] __attribute__((aligned(64)));


    if (manage_tiles) {
        ozaki_tilecfg_t cfg;
        init_tilecfg_16x64(&cfg);
        _tile_loadconfig(&cfg);
    }

    int bar_sense = bar_sense_io ? *bar_sense_io : plan_active_worker(plan, tid)->bar_sense;
    double t_loop0 = (!mod_only && tid == 0) ? now_ms() : 0.0;
    double local_crt_drain_ms = 0.0;

    /* In a single N superblock each ticket owns all K blocks of one
     * (plane, modulus, M band, column stripe). Adjacent tickets share A.
     * Scratch stays with the worker. The final barrier still precedes CRT. */
    const bool paired = second && bytes && no_t_bar && !kb_bar_mode && sb_n_outer &&
                        geom.P_m == 1 && geom.num_n_sb == 1 && nthreads > 1;
    ozaki_gemm_ctx_t *first = ctx;
    for (int slice = 0; slice < s; ) {
        int t, begin = 0, end = inner_cnt;
        if (paired) {
            size_t work = atomic_fetch_add_explicit(&plan->next_item, 1, memory_order_relaxed);
            size_t band = work / nthreads;
            size_t plane_slice = band / inner_cnt;
            if (plane_slice >= 2u * s) break;
            ctx = plane_slice < (size_t)s ? first : second;
            t = (int)plane_slice % s;
            geom.pn = (int)(work % nthreads);
            begin = (int)(band % inner_cnt);
            end = begin + 1;
        } else {
            t = slice++;
        }
        if (t > 0 && nthreads > 1 && !no_t_bar) {
            ozaki_spin_bar_wait(&plan->sbar, &bar_sense);
        }
        /* Custom moduli can place the modulo-256 slice at any index. */
        const int mod_slice_arg = mod_only ? (tbl->m[t] == 256U ? 0 : 1) : t;
        const bool do_crt_pipe_t = (t == s - 1 && eff_l3_crt_pipe >= 2);
        const bool slice_nt_u8 = (eff_l3_crt_pipe == 1 && t == s - 1) ? false : nt_u8_global;
        const int64_t row_c_stride = (bytes || (!mod_only && !ctx->accum_rem && use_row_asm && !do_crt_pipe_t)) ? 64LL : 128LL;
#if OZAKI_ASM_PROFILE == OZAKI_ASM_A
        pending_crt_t pending = {0};
#endif
        const amx_pass_t pass = {
            ctx, &geom, c_i32_local, c_ping, kc_tiles, row_c_stride, t, mod_slice_arg, slice_nt_u8,
#if OZAKI_ASM_PROFILE == OZAKI_ASM_A
            &pending, eff_l3_crt_pipe, use_nt_c,
#endif
#ifdef OZAKI_ROW_TIMING_PROBE
            probe_tid0,
#endif
        };

        int sb_seq = begin;
        for (int o_i = 0; o_i < outer_cnt; ++o_i) {
            for (int i_i = begin; i_i < end; ++i_i, ++sb_seq) {
                if (sb_seq > 0 && kb_bar_mode > 0 && nthreads > 1) {
                    ozaki_spin_bar_wait(&plan->sbar, &bar_sense);
                }
                amx_block_t block = worker_superblock(&pass, t, o_i, i_i, inner_cnt, sb_seq, num_kb_blocks);
                int my_total_tiles = block.mt * block.nt;
                int step = block.kb == 0 ? 1 : -1;
                int seg_kt = 0;
                const bool accum_rem = ctx->accum_rem;
                uint8_t *rem_in = accum_rem
                    ? ctx->c_rem_global + (((size_t)block.mp * n_tiles_total + block.np) * s + t) * 1024u
                    : NULL;
                if (accum_rem && !bytes && my_total_tiles > 0) {
                    load_rem_block_to_i32(rem_in, n_tiles_total, s, block.mt, block.nt, c_i32_local);
                }

                for (int kb_i = 0; kb_i < num_kb_blocks - 1; ++kb_i) {
                    if (kb_i > 0 && nthreads > 1 &&
                        (kb_bar_mode == 1 || (kb_bar_mode == 3 && (kb_i & 1) == 0))) {
                        ozaki_spin_bar_wait(&plan->sbar, &bar_sense);
                    }
                    if (my_total_tiles == 0) continue;

                    if (!bytes && k_tiles_total > 1024 && seg_kt + block.kt > 1024) {
                        reduce_local_i32_inplace_mod(tbl, t, mod_slice_arg, c_i32_local, my_total_tiles);
                        seg_kt = 0;
                    }
                    amx_block_t next = block;
                    set_k_block(&next, &pass, block.kb + step);
                    /* Reverse on each pass. The fused final block starts at row zero. */
                    next.first_ms = (block.first_ms || kb_i + 2 == num_kb_blocks) ? 0 : block.mt - 1;
#if OZAKI_ASM_PROFILE == OZAKI_ASM_B
                    if (bytes) residue_block(&pass, &block, &next, kb_i != 0 || accum_rem,
                                             (kb_i == 0 && accum_rem) ? rem_in : NULL, NULL);
                    else
#endif
                        accumulate_block(&pass, &block, &next, block.first_ms != 0, kb_i != 0 || accum_rem);
                    seg_kt += block.kt;
                    block = next;
                }

#if OZAKI_ASM_PROFILE == OZAKI_ASM_A
                local_crt_drain_ms += pending_drain(&pending, ctx, tid, use_nt_c);
#endif

                /* Final kb_blk pass: fused AMX || Barrett Mod writing tile-contiguous uint8 residues */
                if (nthreads > 1 &&
                    (kb_bar_mode == 1 || (kb_bar_mode == 3 && ((num_kb_blocks - 1) & 1) == 0))) {
                    ozaki_spin_bar_wait(&plan->sbar, &bar_sense);
                }
                if (my_total_tiles == 0) continue;

                if (!bytes && k_tiles_total > 1024 && seg_kt + block.kt > 1024)
                    reduce_local_i32_inplace_mod(tbl, t, mod_slice_arg, c_i32_local, my_total_tiles);

                int ni = i_i + 1, no = o_i, nt = t, seq = sb_seq + 1;
                if (ni == inner_cnt) { ni = 0; ++no; }
                if (no == outer_cnt) { no = seq = 0; ++nt; }
                amx_block_t next;
                const amx_block_t *lookahead = NULL;
                if (nt < s) {
                    next = worker_superblock(&pass, nt, no, ni, inner_cnt, seq, num_kb_blocks);
                    if (next.mt && next.nt) lookahead = &next;
                }
                size_t tile = (size_t)block.mp * n_tiles_total + block.np;
                uint8_t *rem = ctx->c_rem_global + (tile * s + t) * 1024u;
                /* Entry into this scheduler requires at least two K blocks. */
#if OZAKI_ASM_PROFILE == OZAKI_ASM_B
                if (bytes) residue_block(&pass, &block, lookahead, true, NULL, rem);
                else
#endif
                    finish_block(&pass, &block, lookahead, rem, n_tiles_total, true, mod_only);

                if (t == s - 1 && eff_l3_crt_pipe > 0) {
                    bool all_full32 = ((block.mp + block.mt) * 32 <= ctx->M) &&
                                      ((block.np + block.nt) * 32 <= ctx->N);
                    if (eff_l3_crt_pipe >= 2 && all_full32) {
#if OZAKI_ASM_PROFILE == OZAKI_ASM_A
                        pending = (pending_crt_t){ctx->c_rem_global + tile * s * 1024u,
                            block.mp * 32, block.np * 32, block.nt, n_tiles_total,
                            my_total_tiles, 0, 0};
#endif
                    } else {
                        double td0 = (tid == 0) ? now_ms() : 0.0;
                        for (int ms = 0; ms < block.mt; ++ms) {
                            int mp_abs = block.mp + ms;
                            int i0 = mp_abs * 32;
                            int r_lim = (ctx->M - i0 < 32) ? (ctx->M - i0) : 32;
                            for (int ns = 0; ns < block.nt; ++ns) {
                                int np_abs = block.np + ns;
                                int j0 = np_abs * 32;
                                int c_lim = (ctx->N - j0 < 32) ? (ctx->N - j0) : 32;
                                const uint8_t *tile_rem = ctx->c_rem_global +
                                    ((size_t)mp_abs * (size_t)n_tiles_total + (size_t)np_abs) * (size_t)s * 1024u;
                                const uint8_t *next_rem = (ns + 1 < block.nt)
                                    ? (tile_rem + (size_t)s * 1024u) : NULL;
                                double *c_tile_ptr = ctx->C + (size_t)i0 * (size_t)ctx->ldc + (size_t)j0;
                                const double *next_c_ptr = (ns + 1 < block.nt && r_lim == 32 && j0 + 64 <= ctx->N)
                                    ? (c_tile_ptr + 32) : NULL;
                                emit_crt_tile_1024_chunks(
                                    tbl, s, r_lim, c_lim, 0, tile_rem, next_rem,
                                    ctx->mu + i0, ctx->nu + j0,
                                    c_tile_ptr, next_c_ptr, ctx->ldc, use_nt_c ? 1 : 0, ctx->alpha, ctx->beta);
                            }
                        }
                        if (tid == 0) local_crt_drain_ms += (now_ms() - td0);
                    }
                }
            }
        }
        if (slice_nt_u8) _mm_sfence();

#if OZAKI_ASM_PROFILE == OZAKI_ASM_A
        local_crt_drain_ms += pending_drain(&pending, ctx, tid, use_nt_c);
#endif
    }

    if (!mod_only && eff_l3_crt_pipe == 0) {
        if (nthreads > 1) {
            ozaki_spin_bar_wait(&plan->sbar, &bar_sense);
        }

        /* Sequential contiguous IFMA CRT pass over row-major tile-indexed c_rem_global */
        double td0 = (tid == 0) ? now_ms() : 0.0;
        emit_crt_uniform_range(ctx, tid, nthreads, use_nt_c);
        if (tid == 0) local_crt_drain_ms = now_ms() - td0;
    }

    if (use_nt_c) _mm_sfence();
    if (bar_sense_io) *bar_sense_io = bar_sense;
    if (manage_tiles) _tile_release();
    if (!mod_only && tid == 0) {
        double t_loop1 = now_ms();
        double elapsed_t0 = t_loop1 - t_loop0;
        ctx->crt_ms_t0 = local_crt_drain_ms;
        ctx->amx_ms_t0 = (elapsed_t0 > local_crt_drain_ms) ? (elapsed_t0 - local_crt_drain_ms) : 0.0;
    }
    return paired;
}

static void task_ozaki_crt_uniform(ozaki_amx_plan_t *plan, int tid, void *raw_ctx) {
    ozaki_gemm_ctx_t *ctx = (ozaki_gemm_ctx_t *)raw_ctx;
    const bool use_nt_c = (ctx->beta == 0.0) &&
                          ((size_t)ctx->M * (size_t)ctx->ldc * sizeof(double) > (16u << 20));
    double td0 = (tid == 0) ? now_ms() : 0.0;
    emit_crt_uniform_range(ctx, tid, plan_active_nthreads(plan), use_nt_c);
    if (use_nt_c) _mm_sfence();
    if (tid == 0) ctx->crt_ms_t0 = now_ms() - td0;
}

static void task_ozaki_coproc_l3_kblocked(ozaki_amx_plan_t *plan, int tid, void *raw_ctx) {
    run_ozaki_l3_kblocked(plan, tid, raw_ctx, false, true, NULL, NULL);
}

static void task_ozaki_mod_only_l3_kblocked(ozaki_amx_plan_t *plan, int tid, void *raw_ctx) {
    run_ozaki_l3_kblocked(plan, tid, raw_ctx, true, true, NULL, NULL);
}

typedef struct {
    ozaki_gemm_ctx_t pass[2];
    ozaki_amx_worker_fn_t post_fn;
    void *post_ctx;
    double amx_ms_t0;
    double crt_ms_t0;
} ozaki_mod_dual_ctx_t;

/* The two products can share a byte-tile queue. Other schedules keep
 * their inter-pass barrier. All workers rendezvous before complex CRT. */
static inline __attribute__((always_inline)) void run_ozaki_mod_dual(
    ozaki_amx_plan_t *plan, int tid, ozaki_mod_dual_ctx_t *d, bool l3_kblocked) {
    const int nthreads = plan_active_nthreads(plan);
    ozaki_tilecfg_t cfg;
    init_tilecfg_16x64(&cfg);
    _tile_loadconfig(&cfg);

    int bar_sense = plan_active_worker(plan, tid)->bar_sense;
    double t0 = (tid == 0) ? now_ms() : 0.0;
    for (int p = 0; p < 2; ++p) {
        if (p > 0 && nthreads > 1) ozaki_spin_bar_wait(&plan->sbar, &bar_sense);
        if (l3_kblocked) {
            if (run_ozaki_l3_kblocked(plan, tid, &d->pass[p], true, false, &bar_sense,
                                      p == 0 ? &d->pass[1] : NULL)) break;
        } else {
            run_ozaki_all_slices(plan, tid, &d->pass[p], true, false, &bar_sense);
        }
    }
    _tile_release();
    if (nthreads > 1) ozaki_spin_bar_wait(&plan->sbar, &bar_sense);
    plan_active_worker(plan, tid)->bar_sense = bar_sense;

    double t1 = (tid == 0) ? now_ms() : 0.0;
    if (d->post_fn) {
        d->post_fn(plan, tid, d->post_ctx);
    }
    if (tid == 0) {
        double t2 = now_ms();
        d->amx_ms_t0 = t1 - t0;
        d->crt_ms_t0 = t2 - t1;
    }
}

static void task_ozaki_mod_dual_all_slices(ozaki_amx_plan_t *plan, int tid, void *raw_ctx) {
    run_ozaki_mod_dual(plan, tid, (ozaki_mod_dual_ctx_t *)raw_ctx, false);
}

static void task_ozaki_mod_dual_l3_kblocked(ozaki_amx_plan_t *plan, int tid, void *raw_ctx) {
    run_ozaki_mod_dual(plan, tid, (ozaki_mod_dual_ctx_t *)raw_ctx, true);
}
