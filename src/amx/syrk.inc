/* ============================================================================
 * Native Triangle-Skipping RowMajor Upper-Triangle DSYRK (ColMajor Lower)
 * Supports 1-band or 2-band symmetric dual-socket splits in ONE parallel launch!
 * Zero redundant FP64 encoding: transposes prepacked VNNI4 b_pack -> a_pack
 * via in-register 16x16 epi32 transpose, skips all strictly lower tiles in
 * AMX+Mod, and masks diagonal 32x32 tiles in uniform-chunk IFMA CRT!
 * ============================================================================ */

typedef struct {
    int row_off;           /* global row offset (multiple of 32) */
    int M_loc;             /* rows in this band */
    int col_off;           /* global col offset (multiple of 32) */
    int N_loc;             /* cols in this band */
    int Mp_loc;            /* round_up(M_loc, 32) */
    int Np_loc;            /* round_up(N_loc, 32) */
    int a_mp_base;         /* starting 32-row panel index in plan->a_pack */
    size_t crem_tile_base; /* starting 32x32 tile index in plan->c_rem_global */
    double *C_sub;         /* C + row_off * ldc + col_off */
} dsyrk_band_t;

typedef struct {
    int Mp_total, Np_full, Kp, K_tiles, kc_tiles, s;
    int n_bands;
    dsyrk_band_t bands[2];
    const int8_t *b_pack;
    int8_t *a_pack;
} bpack_to_apack_ctx_t;

static void task_bpack_to_apack_bands(ozaki_amx_plan_t *plan, int tid, void *raw_ctx) {
    (void)tid;
    bpack_to_apack_ctx_t *ctx = (bpack_to_apack_ctx_t *)raw_ctx;
    const int s = ctx->s;
    const int m_panels_total = ctx->Mp_total / 32;
    const int b0_panels = ctx->bands[0].Mp_loc / 32;
    const int K_tiles = ctx->K_tiles;
    const int kc_tiles = ctx->kc_tiles;
    const size_t a_slice_stride = (size_t)ctx->Mp_total * (size_t)ctx->Kp;
    const size_t b_slice_stride = (size_t)ctx->Np_full * (size_t)ctx->Kp;
    const size_t total_items = (size_t)s * (size_t)m_panels_total;
    const bool use_nt = (a_slice_stride * (size_t)s > (32u << 20));

    for (;;) {
        size_t item = atomic_fetch_add_explicit(&plan->next_item, 1u, memory_order_relaxed);
        if (item >= total_items) break;
        int t = (int)(item / (size_t)m_panels_total);
        int mp_a = (int)(item % (size_t)m_panels_total);
        int np_src;
        if (mp_a < b0_panels) {
            np_src = (ctx->bands[0].row_off / 32) + mp_a;
        } else {
            np_src = (ctx->bands[1].row_off / 32) + (mp_a - b0_panels);
        }

        const int8_t *b_sl = ctx->b_pack + (size_t)t * b_slice_stride;
        int8_t *a_sl = ctx->a_pack + (size_t)t * a_slice_stride;

        for (int kb = 0; kb < K_tiles; ++kb) {
            size_t b_off = kcslab_tile_off(ctx->Np_full,  kb, kc_tiles, K_tiles, np_src);
            size_t a_off = kcslab_tile_off(ctx->Mp_total, kb, kc_tiles, K_tiles, mp_a);
            transpose_16x16_epi32_store(b_sl + b_off + 0u,    a_sl + a_off + 0u,    use_nt);
            transpose_16x16_epi32_store(b_sl + b_off + 1024u, a_sl + a_off + 1024u, use_nt);
        }
    }
    if (use_nt) _mm_sfence();
}

typedef struct {
    int32_t mm;
    int32_t nn;
    uint8_t band;
} dsyrk_macro_job_t;

typedef struct {
    int32_t mp;
    int32_t np_start;
    int32_t np_end;
    uint8_t band;
} dsyrk_crt_job_t;

typedef struct {
    int N_full, K, Mp_total, Np_full, Kp, K_tiles, s, ldc;
    int mc, nc, kc, stream_b, flags, slab_flags;
    int n_bands;
    dsyrk_band_t bands[2];
    size_t total_crem_tiles;
    int n_jobs;
    const dsyrk_macro_job_t *jobs;
    int n_crt_jobs;
    const dsyrk_crt_job_t *crt_jobs;
    const ozaki_amx_moduli_t *tbl;
    const int8_t *a_pack;
    const int8_t *b_pack;
    uint8_t *c_rem_global;
    const int32_t *mu_all;
    const int32_t *nu_full;
    double alpha, beta;
    _Atomic size_t slice_next[OZAKI_MAX_MODULI];
} ozaki_dsyrk_ctx_t;

static void task_ozaki_dsyrk_tri_amx(ozaki_amx_plan_t *plan, int tid, void *raw_ctx) {
    ozaki_dsyrk_ctx_t *ctx = (ozaki_dsyrk_ctx_t *)raw_ctx;
    const ozaki_amx_moduli_t *tbl = ctx->tbl;
    const int s = ctx->s;
    const int mc = ctx->mc;
    const int nc = ctx->nc;
    const int kc = compute_kc_eff(ctx->kc, ctx->Kp);
    const int k_tiles_total = ctx->K_tiles;
    const int kc_tiles = kc / 64;
    const int num_kb_blocks = (k_tiles_total + kc_tiles - 1) / kc_tiles;
    const int stream_b = ctx->stream_b;
    const size_t a_slice_stride = (size_t)ctx->Mp_total * (size_t)ctx->Kp;
    const size_t b_slice_stride = (size_t)ctx->Np_full * (size_t)ctx->Kp;

    const bool use_nt_u8_flag = ((ctx->flags & 1) != 0);
    const bool use_amx_pf     = ((ctx->flags & 2) != 0);
    const bool no_t_bar       = ((ctx->flags & 256) != 0);
    const bool use_row_asm    = ((ctx->flags & 512) != 0);
    const bool no_kb_zigzag   = ((ctx->flags & 8192) != 0);
    const int  pf2_mode       = (ctx->flags >> 15) & 3;
    const bool mod_only = ((ctx->slab_flags & OZAKI_SLAB_MOD_ONLY) != 0);
    const bool accum_rem = ((ctx->slab_flags & OZAKI_SLAB_ACCUM) != 0);
    (void)mod_only;
    const bool nt_u8_global   = use_nt_u8_flag &&
                                (ctx->total_crem_tiles > (32u << 20) / ((size_t)s * 1024u));
#if OZAKI_ASM_PROFILE == OZAKI_ASM_B
    const bool bytes = ((ctx->flags & OZAKI_BYTE_PARTIALS) != 0) &&
                       use_row_asm && (stream_b & 1) &&
                       kc <= 1024 && k_tiles_total <= 1024 && num_kb_blocks > 1 &&
                       mc <= 1024 &&
                       (size_t)(mc / 32) * (size_t)(nc / 32) <= (size_t)plan->i32_local_max_tiles * 4u;
#endif

    int32_t *c_i32_local = plan_active_worker(plan, tid)->scratch.c_i32_local;
    int32_t c_ping[2][1024] __attribute__((aligned(64)));

    ozaki_tilecfg_t tcfg;
    init_tilecfg_16x64(&tcfg);
    _tile_loadconfig(&tcfg);

    int bar_sense = plan_active_worker(plan, tid)->bar_sense;
    const int nthreads = plan_active_nthreads(plan);
    const int n_jobs = ctx->n_jobs;

    for (int t = 0; t < s; ++t) {
        if (t > 0 && nthreads > 1 && !no_t_bar) {
            ozaki_spin_bar_wait(&plan->sbar, &bar_sense);
        }
        const int mod_slice_arg = (tbl->m[t] == 256U) ? 0 : 1;
        const int8_t *a_base = ctx->a_pack + (size_t)t * a_slice_stride;
        const int8_t *b_base = ctx->b_pack + (size_t)t * b_slice_stride;
        int job_seq = 0;

        for (;;) {
            size_t ji = atomic_fetch_add_explicit(&ctx->slice_next[t], 1u, memory_order_relaxed);
            if (ji >= (size_t)n_jobs) break;

            const dsyrk_band_t *bd = &ctx->bands[ctx->jobs[ji].band];
            int mm = (int)ctx->jobs[ji].mm;
            int nn = (int)ctx->jobs[ji].nn;
            int i0 = mm * mc;
            int j0 = nn * nc;
            int mp0 = i0 / 32;
            int np0 = j0 / 32;
            int a_mp0 = bd->a_mp_base + mp0;
            int col_panel_off = bd->col_off / 32;
            int n_tiles_loc = bd->Np_loc / 32;
            int m_eff = (bd->M_loc - i0 < mc) ? (bd->M_loc - i0) : mc;
            int n_eff = (bd->N_loc - j0 < nc) ? (bd->N_loc - j0) : nc;
            int m_sub_cnt = round_up_i(m_eff, 32) / 32;
            int n_sub_cnt = round_up_i(n_eff, 32) / 32;
            int total_tiles = m_sub_cnt * n_sub_cnt;

            /* Per-row first active column tile ns_first[ms] skipping strictly lower 32x32 tiles */
            int ns_first[64];
            int act_base[64];
            int n_act = 0;
            int last_active_ms = -1;
            int max_ms = m_sub_cnt < 64 ? m_sub_cnt : 64;
            for (int ms = 0; ms < max_ms; ++ms) {
                int g_row_start = bd->row_off + i0 + ms * 32;
                int diff = g_row_start - (bd->col_off + j0);
                int nsf = (diff > 0) ? (diff / 32) : 0;
                if (nsf > n_sub_cnt) nsf = n_sub_cnt;
                ns_first[ms] = nsf;
                if (nsf < n_sub_cnt) {
                    act_base[n_act++] = ms;
                    last_active_ms = ms;
                }
            }
            if (n_act <= 0 || last_active_ms < 0) continue;

            const int rev_kb = (no_kb_zigzag || num_kb_blocks < 2) ? 0 : (job_seq & 1);
            job_seq++;
            int b_pf_start = col_panel_off + np0 + ns_first[act_base[0]];
            int b_pf_cols = n_sub_cnt - ns_first[act_base[0]];

#if OZAKI_ASM_PROFILE == OZAKI_ASM_B
            if (bytes) {
                for (int kb_i = 0; kb_i < num_kb_blocks; ++kb_i) {
                    int kb_blk = rev_kb ? (num_kb_blocks - 1 - kb_i) : kb_i;
                    int cur_kt = k_tiles_total - kb_blk * kc_tiles;
                    if (cur_kt > kc_tiles) cur_kt = kc_tiles;
                    bool merge = (kb_i > 0) || accum_rem, is_last = kb_i + 1 == num_kb_blocks;
                    bool old_is_global = (kb_i == 0 && accum_rem);
                    int rev_ms = is_last ? 0 : ((num_kb_blocks - 1 - kb_i) & 1);
                    int next_kb = rev_kb ? (num_kb_blocks - 2 - kb_i) : (kb_i + 1);
                    int next_kt = is_last ? 0 : k_tiles_total - next_kb * kc_tiles;
                    if (next_kt > kc_tiles) next_kt = kc_tiles;
                    int64_t pitch = is_last ? (int64_t)s * 1024LL : 1024LL;
                    int64_t old_pitch = old_is_global ? (int64_t)s * 1024LL : 1024LL;
                    amx_row_kc_args_t a = { .row = {
                        .k_tiles = cur_kt, .c_stride_bytes = 64, .stream_b = 1,
                        .u8_row_stride = 32, .mod_m = (int32_t)tbl->m[t],
                        .mod_magic = tbl->magic_i32[t], .use_nt_u8 = is_last && nt_u8_global
                    }};
                    for (int ai = 0, ping = 0; ai < n_act; ++ai) {
                        if (!is_last && pf2_mode > 0) {
                            const l3kb_geometry_t single = {.P_m = 1, .P_n = 1};
                            const amx_block_t next = {
                                a_base, b_base, a_mp0 + act_base[0], n_act,
                                b_pf_start, b_pf_cols, next_kb, next_kt, 0
                            };
                            prefetch_l3_block(&single, &next, ctx->Mp_total, ctx->Np_full,
                                              kc_tiles, pf2_mode, ai, n_act);
                        }
                        int ms = rev_ms ? act_base[n_act - 1 - ai] : act_base[ai];
                        int nsf = ns_first[ms], ncols = n_sub_cnt - nsf;
                        int dir = (ai & 1) ? -1 : 1;
                        int first = (ai & 1) ? (n_sub_cnt - 1) : nsf, last = (ai & 1) ? nsf : (n_sub_cnt - 1);
                        uint8_t *loc = (uint8_t *)c_i32_local + (size_t)ms * (size_t)n_sub_cnt * 1024u;
                        uint8_t *global_rem = ctx->c_rem_global +
                            (bd->crem_tile_base + (size_t)(mp0 + ms) * (size_t)n_tiles_loc + (size_t)np0) *
                            (size_t)s * 1024u + (size_t)t * 1024u;
                        uint8_t *out = is_last ? global_rem : loc;
                        uint8_t *old_base = old_is_global ? global_rem : loc;
                        int64_t pf_stride = row_pf_stride(ncols);
                        int pf_ms = ai + 1 < n_act ? (rev_ms ? act_base[n_act - 2 - ai] : act_base[ai + 1])
                            : (((kb_i + 2 == num_kb_blocks) ? 0 : ((num_kb_blocks - 2 - kb_i) & 1))
                               ? act_base[n_act - 1] : act_base[0]);
                        int pf_kb = ai + 1 < n_act ? kb_blk : next_kb;
                        int pf_kt = ai + 1 < n_act ? cur_kt : next_kt;
                        a.row.pf_l2 = (ai + 1 < n_act || !is_last)
                            ? kcslab_block_ptr(a_base, ctx->Mp_total, pf_kb, kc_tiles, pf_kt, a_mp0 + pf_ms) : NULL;
                        a.row.pf_l2_stride = a.row.pf_l2 ? pf_stride : 0LL;
                        a.row.pf_l2_steps = a.row.pf_l2 ? ((int64_t)pf_kt * 2048LL) / pf_stride : 0LL;
                        a.row.ap = kcslab_block_ptr(a_base, ctx->Mp_total, kb_blk, kc_tiles, cur_kt, a_mp0 + ms);
                        a.row.bp = kcslab_block_ptr(b_base, ctx->Np_full, kb_blk, kc_tiles, cur_kt, col_panel_off + np0 + first);
                        a.row.n_sub = ncols;
                        a.row.bp_step = (int64_t)dir * (int64_t)cur_kt * 2048LL;
                        a.row.c_inout = c_ping[ping];
                        a.ping_alt = c_ping[ping ^ 1];
                        a.old = merge ? (old_base + (size_t)first * (size_t)old_pitch) : NULL;
                        a.old_step = dir * old_pitch;
                        a.row.u8_out = out + (size_t)first * (size_t)pitch;
                        a.row.u8_step = dir * pitch;
                        a.row.reduce_last = (ai + 1 == n_act);
                        amx_2x2_row_kc_asm(&a);
                        ping ^= (ncols & 1);
                        a.row.prev_c_in = c_ping[ping ^ 1];
                        a.row.prev_u8_in = out + (size_t)last * (size_t)pitch;
                        a.prev_old = merge ? (old_base + (size_t)last * (size_t)old_pitch) : NULL;
                    }
                }
                if (nt_u8_global) _mm_sfence();
                continue;
            }
#endif

            if (accum_rem) {
                for (int ai = 0; ai < n_act; ++ai) {
                    int ms = act_base[ai];
                    for (int ns = ns_first[ms]; ns < n_sub_cnt; ++ns) {
                        size_t ti = bd->crem_tile_base + (size_t)(mp0 + ms) * (size_t)n_tiles_loc + (size_t)(np0 + ns);
                        const uint8_t *src = ctx->c_rem_global + ti * (size_t)s * 1024u + (size_t)t * 1024u;
                        int32_t *dst = c_i32_local + ((size_t)ms * (size_t)n_sub_cnt + (size_t)ns) * 1024u;
                        for (int q = 0; q < 1024; q += 16) {
                            _mm512_store_si512(dst + q, _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i *)(src + q))));
                        }
                    }
                }
            }
            int seg_kt = 0;
            for (int kb_i = 0; kb_i < num_kb_blocks - 1; ++kb_i) {
                int kb_blk = rev_kb ? (num_kb_blocks - 1 - kb_i) : kb_i;
                int cur_kt = kc_tiles;
                int rem_kt = k_tiles_total - kb_blk * kc_tiles;
                if (rem_kt < cur_kt) cur_kt = rem_kt;
                int is_first = (kb_i == 0 && !accum_rem);
                if (k_tiles_total > 1024 && seg_kt + cur_kt > 1024) {
                    reduce_local_i32_inplace_mod(tbl, t, mod_slice_arg, c_i32_local, total_tiles);
                    seg_kt = 0;
                }
                const int rev_ms = ((num_kb_blocks - 1 - kb_i) & 1);
                const int next_kb_blk = rev_kb ? (num_kb_blocks - 1 - (kb_i + 1)) : (kb_i + 1);
                int next_kt = kc_tiles;
                {
                    int rem_nkt = k_tiles_total - next_kb_blk * kc_tiles;
                    if (rem_nkt < next_kt) next_kt = rem_nkt;
                }
                if (use_row_asm) {
                    for (int ai = 0; ai < n_act; ++ai) {
                        if (pf2_mode > 0) {
                            const l3kb_geometry_t single = {.P_m = 1, .P_n = 1};
                            const amx_block_t next = {
                                a_base, b_base, a_mp0 + act_base[0], n_act, b_pf_start, b_pf_cols,
                                next_kb_blk, next_kt, 0
                            };
                            prefetch_l3_block(&single, &next, ctx->Mp_total, ctx->Np_full,
                                              kc_tiles, pf2_mode, ai, n_act);
                        }
                        int ms = rev_ms ? act_base[n_act - 1 - ai] : act_base[ai];
                        int nsf = ns_first[ms];
                        int ncols = n_sub_cnt - nsf;
                        const int64_t pf_stride = row_pf_stride(ncols);
                        const int64_t pf_steps = ((int64_t)cur_kt * 2048LL) / pf_stride;
                        const int8_t *ap = kcslab_block_ptr(a_base, ctx->Mp_total, kb_blk, kc_tiles, cur_kt, a_mp0 + ms);
                        const int rev_ns = (ai & 1);
                        int ns0 = rev_ns ? (n_sub_cnt - 1) : nsf;
                        const int8_t *bp0 = kcslab_block_ptr(b_base, ctx->Np_full, kb_blk, kc_tiles, cur_kt, col_panel_off + np0 + ns0);
                        int32_t *c0 = c_i32_local + ((size_t)ms * (size_t)n_sub_cnt + (size_t)ns0) * 1024u;
                        int64_t bp_step = (int64_t)(rev_ns ? -1 : 1) * (int64_t)cur_kt * 2048LL;
                        int64_t c_step = (int64_t)(rev_ns ? -1 : 1) * 4096LL;
                        const void *c_next_after = NULL;
                        const void *pf_l2 = NULL;
                        int64_t row_pf_steps = pf_steps;
                        if (ai + 1 < n_act) {
                            int next_ms = rev_ms ? act_base[n_act - 1 - (ai + 1)] : act_base[ai + 1];
                            int next_rev_ns = ((ai + 1) & 1);
                            int next_ns0 = next_rev_ns ? (n_sub_cnt - 1) : ns_first[next_ms];
                            c_next_after = c_i32_local + ((size_t)next_ms * (size_t)n_sub_cnt + (size_t)next_ns0) * 1024u;
                            pf_l2 = kcslab_block_ptr(a_base, ctx->Mp_total, kb_blk, kc_tiles, cur_kt, a_mp0 + next_ms);
                        } else {
                            c_next_after = c_i32_local + ((size_t)ms * (size_t)n_sub_cnt + (size_t)nsf) * 1024u;
                            pf_l2 = kcslab_block_ptr(a_base, ctx->Mp_total, next_kb_blk, kc_tiles, next_kt, a_mp0 + ms);
                            row_pf_steps = ((int64_t)next_kt * 2048LL) / pf_stride;
                        }
                        amx_row_pf_args_t rargs = {
                            ap, bp0, c0, cur_kt, 128, !is_first, stream_b & 1,
                            ncols, bp_step, c_step, c_next_after,
                            pf_l2, pf_l2 ? pf_stride : 0LL, pf_l2 ? row_pf_steps : 0LL
                        };
                        run_amx_row_pf(&rargs);
                    }
                } else {
                    for (int ai = 0; ai < n_act; ++ai) {
                        int ms = rev_ms ? act_base[n_act - 1 - ai] : act_base[ai];
                        int nsf = ns_first[ms];
                        int ncols = n_sub_cnt - nsf;
                        const int8_t *ap = kcslab_block_ptr(a_base, ctx->Mp_total, kb_blk, kc_tiles, cur_kt, a_mp0 + ms);
                        const int rev_ns = (ai & 1);
                        for (int ci = 0; ci < ncols; ++ci) {
                            int ns = rev_ns ? (n_sub_cnt - 1 - ci) : (nsf + ci);
                            const int8_t *bp = kcslab_block_ptr(b_base, ctx->Np_full, kb_blk, kc_tiles, cur_kt, col_panel_off + np0 + ns);
                            int32_t *c_panel = c_i32_local + ((size_t)ms * (size_t)n_sub_cnt + (size_t)ns) * 1024u;
                            if (use_amx_pf) {
                                const int32_t *c_next = NULL;
                                if (ci + 1 < ncols) {
                                    int next_ns = rev_ns ? (n_sub_cnt - 1 - (ci + 1)) : (nsf + ci + 1);
                                    c_next = c_i32_local + ((size_t)ms * (size_t)n_sub_cnt + (size_t)next_ns) * 1024u;
                                }
                                amx_pf_args_t pfa = {
                                    ap, bp, c_panel, cur_kt, 128, !is_first, stream_b & 1,
                                    c_next, NULL, 0
                                };
                                run_amx_pf(&pfa);
                            } else {
                                run_pure_amx_2x2(ap, bp, c_panel, cur_kt, 128, !is_first, stream_b & 1);
                            }
                        }
                    }
                }
                seg_kt += cur_kt;
            }

            int last_kb_blk = rev_kb ? 0 : (num_kb_blocks - 1);
            int last_kt = kc_tiles;
            {
                int rem_last_kt = k_tiles_total - last_kb_blk * kc_tiles;
                if (rem_last_kt < last_kt) last_kt = rem_last_kt;
            }
            int load_c = (num_kb_blocks > 1 || accum_rem) ? 1 : 0;
            if (k_tiles_total > 1024 && seg_kt + last_kt > 1024) {
                reduce_local_i32_inplace_mod(tbl, t, mod_slice_arg, c_i32_local, total_tiles);
                seg_kt = 0;
            }

            if (use_row_asm) {
                const int32_t *carry_c = NULL;
                uint8_t *carry_u8 = NULL;
                for (int ai = 0; ai < n_act; ++ai) {
                    int ms = act_base[ai];
                    int nsf = ns_first[ms];
                    int ncols = n_sub_cnt - nsf;
                    const int64_t pf_stride = row_pf_stride(ncols);
                    const int64_t pf_steps = ((int64_t)last_kt * 2048LL) / pf_stride;
                    const int rev_ns = (ai & 1);
                    int ns0 = rev_ns ? (n_sub_cnt - 1) : nsf;
                    int ns_last = rev_ns ? nsf : (n_sub_cnt - 1);
                    int mp_abs = mp0 + ms;
                    const int8_t *ap = kcslab_block_ptr(a_base, ctx->Mp_total, last_kb_blk, kc_tiles, last_kt, a_mp0 + ms);
                    const int8_t *bp0 = kcslab_block_ptr(b_base, ctx->Np_full, last_kb_blk, kc_tiles, last_kt, col_panel_off + np0 + ns0);
                    int64_t bp_step = (int64_t)(rev_ns ? -1 : 1) * (int64_t)last_kt * 2048LL;
                    int32_t *c0 = load_c
                        ? (c_i32_local + ((size_t)ms * (size_t)n_sub_cnt + (size_t)ns0) * 1024u)
                        : c_ping[ai & 1];
                    int64_t c_step = load_c ? ((int64_t)(rev_ns ? -1 : 1) * 4096LL) : 0LL;
                    size_t ti0 = bd->crem_tile_base + (size_t)mp_abs * (size_t)n_tiles_loc + (size_t)(np0 + ns0);
                    uint8_t *u8_0 = ctx->c_rem_global + ti0 * (size_t)s * 1024u + (size_t)t * 1024u;
                    int64_t u8_step = (int64_t)(rev_ns ? -1 : 1) * (int64_t)s * 1024LL;
                    int64_t is_last_row = (ai + 1 == n_act) ? 1 : 0;
                    const void *c_next_after = NULL;
                    const void *pf_l2 = NULL;
                    if (ai + 1 < n_act) {
                        int next_ms = act_base[ai + 1];
                        if (load_c) {
                            int next_rev_ns = ((ai + 1) & 1);
                            int next_ns0 = next_rev_ns ? (n_sub_cnt - 1) : ns_first[next_ms];
                            c_next_after = c_i32_local + ((size_t)next_ms * (size_t)n_sub_cnt + (size_t)next_ns0) * 1024u;
                        }
                        pf_l2 = kcslab_block_ptr(a_base, ctx->Mp_total, last_kb_blk, kc_tiles, last_kt, a_mp0 + next_ms);
                    }
                    amx_row_mod_args_t rmargs = {
                        ap, bp0, c0, last_kt, 128, load_c, stream_b & 1,
                        ncols, bp_step, c_step,
                        carry_c, carry_u8, u8_0, u8_step, 32,
                        (int32_t)tbl->m[t], tbl->magic_i32[t], mod_slice_arg,
                        nt_u8_global ? 1 : 0, is_last_row,
                        c_next_after, pf_l2, pf_l2 ? pf_stride : 0LL, pf_l2 ? pf_steps : 0LL
                    };
                    run_amx_row_mod(&rmargs);
                    carry_c = load_c
                        ? (c_i32_local + ((size_t)ms * (size_t)n_sub_cnt + (size_t)ns_last) * 1024u)
                        : c_ping[ai & 1];
                    size_t ti_last = bd->crem_tile_base + (size_t)mp_abs * (size_t)n_tiles_loc + (size_t)(np0 + ns_last);
                    carry_u8 = ctx->c_rem_global + ti_last * (size_t)s * 1024u + (size_t)t * 1024u;
                }
            } else {
                const int32_t *prev_c = NULL;
                uint8_t *prev_u8 = NULL;
                int ping_idx = 0;
                for (int ms = 0; ms <= last_active_ms; ++ms) {
                    int nsf = ns_first[ms];
                    int mp_abs = mp0 + ms;
                    const int8_t *ap = kcslab_block_ptr(a_base, ctx->Mp_total, last_kb_blk, kc_tiles, last_kt, a_mp0 + ms);
                    for (int ns = nsf; ns < n_sub_cnt; ++ns) {
                        int np_abs = np0 + ns;
                        const int8_t *bp = kcslab_block_ptr(b_base, ctx->Np_full, last_kb_blk, kc_tiles, last_kt, col_panel_off + np_abs);
                        int tile_idx = ms * n_sub_cnt + ns;
                        int32_t *cur_c = load_c ? (c_i32_local + (size_t)tile_idx * 1024u) : c_ping[ping_idx & 1];
                        size_t ti = bd->crem_tile_base + (size_t)mp_abs * (size_t)n_tiles_loc + (size_t)np_abs;
                        uint8_t *cur_u8 = ctx->c_rem_global + ti * (size_t)s * 1024u + (size_t)t * 1024u;
                        int64_t tile_nt_u8 = (nt_u8_global && prev_u8 != NULL && (((uintptr_t)prev_u8 & 63u) == 0u)) ? 1 : 0;
                        amx_mod_pipe_args_t margs = {
                            ap, bp, cur_c, last_kt, 128, load_c, stream_b & 1,
                            prev_c, prev_u8, 32, (int32_t)tbl->m[t], tbl->magic_i32[t], mod_slice_arg, tile_nt_u8,
                            NULL, NULL
                        };
                        run_amx_mod(&margs);
                        prev_c = cur_c;
                        prev_u8 = cur_u8;
                        ping_idx++;
                    }
                }
                if (prev_c && prev_u8) {
                    int tail_nt = (nt_u8_global && (((uintptr_t)prev_u8 & 63u) == 0u)) ? 1 : 0;
                    reduce_tile_32x32_i32_to_u8_nt_mod(tbl, t, mod_slice_arg, (const int32_t (*)[32])prev_c, prev_u8, 32, tail_nt);
                }
            }
        }
        if (nt_u8_global) _mm_sfence();
    }

    _tile_release();
}

/* Triangle-masked diagonal 32x32 tile CRT: ONLY reads/writes elements with (g_col0 + c) >= (g_row0 + r) */
static inline void emit_crt_tile_tri_upper_diag(
    const ozaki_amx_moduli_t *tbl, int s, int r_lim, int c_lim,
    int g_row0, int g_col0,
    const uint8_t *tile_rem_base, const uint8_t *next_tile_rem,
    const int32_t *mu_row, const int32_t *nu_col,
    double *C_tile, const double *next_C_tile, int ldc, double alpha, double beta) {
    const bool use_2limb = (s <= 10 && tbl->M_52[2] == 0ULL);
    const bool unit_ab = (alpha == 1.0 && beta == 0.0);
    const bool read_c = (beta != 0.0);
    const __m512d v_alpha = _mm512_set1_pd(alpha);
    const __m512d v_beta = _mm512_set1_pd(beta);

    for (int r = 0; r < r_lim; ++r) {
        if (next_tile_rem && r < 32) {
            int sl0 = (r & 1) * 8;
            size_t line_off = (size_t)(r >> 1) * 64u;
            for (int q = 0; q < 8 && sl0 + q < s; ++q) {
                _mm_prefetch((const char *)(next_tile_rem + (size_t)(sl0 + q) * 1024u + line_off), _MM_HINT_T1);
            }
        }
        int c_start = (g_row0 + r) - g_col0;
        if (c_start < 0) c_start = 0;
        if (read_c) {
            if (r + 4 < r_lim) {
                int c_st4 = (g_row0 + r + 4) - g_col0;
                if (c_st4 < 0) c_st4 = 0;
                if (c_st4 < c_lim) {
                    const double *rp4 = C_tile + (size_t)(r + 4) * (size_t)ldc;
                    for (int pc = (c_st4 & ~7); pc < c_lim; pc += 8) {
                        __builtin_prefetch((const char *)(rp4 + pc), 1, 3);
                    }
                }
            } else if (next_C_tile != NULL && r_lim == 32) {
                prefetchw_c_tile_row(next_C_tile + (size_t)(r + 4 - r_lim) * (size_t)ldc, 32);
            }
        }
        if (c_start >= c_lim) continue;

        const __m512i v_mui = _mm512_set1_epi64((long long)mu_row[r]);
        double *c_out_row = C_tile + (size_t)r * (size_t)ldc;
        const size_t row_off = (size_t)r * 32u;

        for (int c = (c_start & ~7); c < c_lim; c += 8) {
            unsigned lo_shift = (unsigned)((c < c_start) ? (c_start - c) : 0);
            unsigned hi_cnt = (unsigned)((c + 8 <= c_lim) ? 8 : (c_lim - c));
            unsigned mask_u = ((hi_cnt == 8) ? 0xFFU : ((1U << hi_cnt) - 1U)) & (~0U << lo_shift);
            if (mask_u == 0U) continue;
            __mmask8 km = (__mmask8)mask_u;

            __m256i v_nu32 = _mm256_loadu_si256((const __m256i *)(nu_col + c));
            __m512i v_scale = _mm512_add_epi64(v_mui, _mm512_cvtepi32_epi64(v_nu32));
            __m512d res;
            if (s >= CRT208_MIN_S) {
                res = crt208_tile_vec8(tbl, tile_rem_base + row_off + (size_t)c, v_scale);
            } else if (use_2limb) {
                res = crt104_vec8(tbl, crt_tile_input(tile_rem_base, row_off + (size_t)c), 0xff, v_scale);
            } else {
                res = crt156_vec8(tbl, crt_tile_input(tile_rem_base, row_off + (size_t)c), 0xff, v_scale);
            }
            if (!unit_ab) {
                if (read_c) {
                    __m512d c_old = _mm512_maskz_loadu_pd(km, c_out_row + c);
                    res = _mm512_fmadd_pd(v_alpha, res, _mm512_mul_pd(v_beta, c_old));
                } else {
                    res = _mm512_mul_pd(v_alpha, res);
                }
            }
            _mm512_mask_storeu_pd(c_out_row + c, km, res);
        }
    }
}

static void task_ozaki_dsyrk_tri_crt(ozaki_amx_plan_t *plan, int tid, void *raw_ctx) {
    (void)tid;
    ozaki_dsyrk_ctx_t *ctx = (ozaki_dsyrk_ctx_t *)raw_ctx;
    const ozaki_amx_moduli_t *tbl = ctx->tbl;
    const int s = ctx->s;
    const int n_crt_jobs = ctx->n_crt_jobs;
    const bool use_nt_c = (ctx->beta == 0.0) &&
                          (ctx->total_crem_tiles > (32u << 20) / (1024u * sizeof(double)));


    /* Dynamic work-stealing over uniform <=16-tile chunks across all bands */
    for (;;) {
        size_t cj = atomic_fetch_add_explicit(&plan->next_item, 1u, memory_order_relaxed);
        if (cj >= (size_t)n_crt_jobs) break;
        const dsyrk_crt_job_t *job = &ctx->crt_jobs[cj];
        const dsyrk_band_t *bd = &ctx->bands[job->band];
        int mp = (int)job->mp;
        int i0 = mp * 32;
        int r_lim = (bd->M_loc - i0 < 32) ? (bd->M_loc - i0) : 32;
        int g_row0 = bd->row_off + i0;
        int n_tiles_loc = bd->Np_loc / 32;
        const int32_t *mu_row = ctx->mu_all + (size_t)bd->a_mp_base * 32u + (size_t)i0;
        const int32_t *nu_band = ctx->nu_full + (size_t)bd->col_off;

        for (int np = (int)job->np_start; np < (int)job->np_end; ++np) {
            int j0 = np * 32;
            int c_lim = (bd->N_loc - j0 < 32) ? (bd->N_loc - j0) : 32;
            int g_col0 = bd->col_off + j0;
            size_t ti = bd->crem_tile_base + (size_t)mp * (size_t)n_tiles_loc + (size_t)np;
            const uint8_t *tile_rem = ctx->c_rem_global + ti * (size_t)s * 1024u;
            double *C_tile = bd->C_sub + (size_t)i0 * (size_t)ctx->ldc + (size_t)j0;
            const uint8_t *next_rem = (np + 1 < (int)job->np_end) ? (tile_rem + (size_t)s * 1024u) : NULL;
            const double *next_c = (next_rem != NULL && r_lim == 32 &&
                                    (g_col0 + 32) >= (g_row0 + r_lim - 1) &&
                                    bd->N_loc - j0 >= 64)
                ? (C_tile + 32) : NULL;

            if (g_col0 >= g_row0 + r_lim - 1) {
                emit_crt_tile_1024_chunks(
                    tbl, s, r_lim, c_lim, 0, tile_rem, next_rem,
                    mu_row, nu_band + j0,
                    C_tile, next_c, ctx->ldc, use_nt_c ? 1 : 0, ctx->alpha, ctx->beta);
            } else {
                emit_crt_tile_tri_upper_diag(
                    tbl, s, r_lim, c_lim, g_row0, g_col0, tile_rem, next_rem,
                    mu_row, nu_band + j0,
                    C_tile, next_c, ctx->ldc, ctx->alpha, ctx->beta);
            }
        }
    }
    if (use_nt_c) _mm_sfence();
}

typedef struct {
    int n_bands;
    int ldc;
    double beta;
    dsyrk_band_t bands[2];
} dsyrk_scale_c_ctx_t;

static void task_dsyrk_scale_c_only(ozaki_amx_plan_t *plan, int tid, void *raw_ctx) {
    (void)tid;
    const dsyrk_scale_c_ctx_t *ctx = (const dsyrk_scale_c_ctx_t *)raw_ctx;
    const double beta = ctx->beta;
    if (beta == 1.0) return;
    const int ldc = ctx->ldc;
    const __m512d v_beta = _mm512_set1_pd(beta);
    const int CHUNK = 32;
    int band_chunks[2] = {0, 0};
    int total_chunks = 0;
    for (int b = 0; b < ctx->n_bands; ++b) {
        band_chunks[b] = (ctx->bands[b].M_loc + CHUNK - 1) / CHUNK;
        total_chunks += band_chunks[b];
    }
    for (;;) {
        size_t c = atomic_fetch_add_explicit(&plan->next_item, 1u, memory_order_relaxed);
        if (c >= (size_t)total_chunks) break;
        int b = ((int)c < band_chunks[0]) ? 0 : 1;
        int local_c = (b == 0) ? (int)c : ((int)c - band_chunks[0]);
        const dsyrk_band_t *bd = &ctx->bands[b];
        int r0 = local_c * CHUNK;
        int r1 = (r0 + CHUNK < bd->M_loc) ? (r0 + CHUNK) : bd->M_loc;
        for (int r = r0; r < r1; ++r) {
            int g_row = bd->row_off + r;
            int c_start = (g_row > bd->col_off) ? (g_row - bd->col_off) : 0;
            if (c_start >= bd->N_loc) continue;
            double *row = bd->C_sub + (size_t)r * (size_t)ldc + (size_t)c_start;
            int cnt = bd->N_loc - c_start;
            if (beta == 0.0) {
                memset(row, 0, (size_t)cnt * sizeof(double));
            } else {
                int j = 0;
                for (; j + 8 <= cnt; j += 8) {
                    _mm512_storeu_pd(row + j, _mm512_mul_pd(_mm512_loadu_pd(row + j), v_beta));
                }
                if (j < cnt) {
                    __mmask8 km = (__mmask8)((1U << (unsigned)(cnt - j)) - 1U);
                    __m512d x = _mm512_maskz_loadu_pd(km, row + j);
                    _mm512_mask_storeu_pd(row + j, km, _mm512_mul_pd(x, v_beta));
                }
            }
        }
    }
}

static int dsyrk_upper_rm_bands_ex(ozaki_amx_plan_t *plan,
                                   int N_full, int K,
                                   int n_bands, const dsyrk_band_t *bands_in,
                                   int ldc, double alpha, double beta, int s,
                                   const ozaki_amx_config_t *cfg_in,
                                   int use_nt_u8, int slab_flags,
                                   ozaki_amx_profile_t *prof) {
    if (!plan || !bands_in || n_bands < 1 || n_bands > 2 || N_full <= 0 || K <= 0) return -1;
    if (N_full > INT32_MAX - 31 || K > INT32_MAX - 63) return -1;
    if (!isfinite(alpha) || !isfinite(beta)) return -1;

    const ozaki_amx_moduli_t *tbl = plan_get_table(plan, s);
    if (!tbl) return -1;

    int Np_full = round_up_i(N_full, 32);
    int Kp      = round_up_i(K, 64);
    if (!plan->a_pack || !plan->b_pack ||
        Np_full > plan->max_n || Kp > plan->max_k || s > plan->max_s) return -1;

    dsyrk_band_t bands[2];
    memset(bands, 0, sizeof(bands));
    int Mp_total = 0;
    size_t total_crem_tiles = 0u;
    const size_t tile_rem_bytes = (size_t)s * 1024u;
    for (int b = 0; b < n_bands; ++b) {
        bands[b] = bands_in[b];
        if (!bands[b].C_sub || bands[b].M_loc <= 0 || bands[b].N_loc <= 0) return -1;
        if ((bands[b].row_off % 32) != 0 || (bands[b].col_off % 32) != 0) return -1;
        if (bands[b].row_off < 0 || bands[b].col_off < 0 ||
            bands[b].row_off > N_full || bands[b].col_off > N_full ||
            bands[b].M_loc > N_full - bands[b].row_off ||
            bands[b].N_loc > N_full - bands[b].col_off) return -1;
        if (ldc < bands[b].N_loc ||
            (size_t)ldc > PTRDIFF_MAX / sizeof(double) / (size_t)bands[b].M_loc) return -1;
        bands[b].Mp_loc = round_up_i(bands[b].M_loc, 32);
        bands[b].Np_loc = round_up_i(bands[b].N_loc, 32);
        if (bands[b].Mp_loc > INT32_MAX - Mp_total) return -1;
        size_t band_tiles = (size_t)(bands[b].Mp_loc / 32) * (size_t)(bands[b].Np_loc / 32);
        if (band_tiles > SIZE_MAX - total_crem_tiles) return -1;
        bands[b].a_mp_base = Mp_total / 32;
        bands[b].crem_tile_base = total_crem_tiles;
        Mp_total += bands[b].Mp_loc;
        total_crem_tiles += band_tiles;
    }
    if (Mp_total > plan->max_m) return -1;
    if (total_crem_tiles > SIZE_MAX / tile_rem_bytes ||
        total_crem_tiles * tile_rem_bytes > plan->c_rem_global_bytes) return -1;

    if (alpha == 0.0 && !(slab_flags & OZAKI_SLAB_MOD_ONLY)) {
        double t0 = now_ms();
        if (beta != 1.0) {
            dsyrk_scale_c_ctx_t sctx;
            memset(&sctx, 0, sizeof(sctx));
            sctx.n_bands = n_bands;
            sctx.ldc = ldc;
            sctx.beta = beta;
            sctx.bands[0] = bands[0];
            if (n_bands > 1) sctx.bands[1] = bands[1];
            plan_run_parallel(plan, task_dsyrk_scale_c_only, &sctx);
        }
        if (prof) {
            memset(prof, 0, sizeof(*prof));
            prof->total_ms = now_ms() - t0;
        }
        return 0;
    }

    ozaki_amx_config_t cfg = ozaki_normalize_cfg(cfg_in);
    int K_tiles = Kp / 64;
    int kc_eff = compute_kc_eff(cfg.kc, Kp);
    int kc_tiles = kc_eff / 64;
#if OZAKI_ASM_PROFILE == OZAKI_ASM_B
    int num_kb_blocks = (K_tiles + kc_tiles - 1) / kc_tiles;
    bool syrk_bytes = ((use_nt_u8 & OZAKI_BYTE_PARTIALS) != 0) &&
                      ((use_nt_u8 & 512) != 0) && (cfg.stream_b & 1) &&
                      kc_eff <= 1024 && K_tiles <= 1024 && num_kb_blocks > 1 &&
                      cfg.mc <= 1024;
#else
    bool syrk_bytes = false;
#endif
    cfg = clamp_cfg_for_tiles(cfg, (size_t)plan->i32_local_max_tiles * (syrk_bytes ? 4u : 1u));
    if (cfg.mc > 2048) cfg.mc = 2048;

    double t0 = now_ms();

    /* 1. Copy mu_all for all bands & transpose b_pack -> a_pack in ONE parallel launch */
    for (int b = 0; b < n_bands; ++b) {
        int32_t *mu_dst = plan->mu + (size_t)bands[b].a_mp_base * 32u;
        memcpy(mu_dst, plan->nu + bands[b].row_off, (size_t)bands[b].M_loc * sizeof(int32_t));
        for (int i = bands[b].M_loc; i < bands[b].Mp_loc; ++i) mu_dst[i] = 0;
    }

    plan->last_a_slice_stride = (size_t)Mp_total * (size_t)Kp;
    plan->last_b_slice_stride = (size_t)Np_full * (size_t)Kp;

    bpack_to_apack_ctx_t b2a;
    memset(&b2a, 0, sizeof(b2a));
    b2a.Mp_total = Mp_total; b2a.Np_full = Np_full; b2a.Kp = Kp;
    b2a.K_tiles = K_tiles; b2a.kc_tiles = kc_tiles; b2a.s = s;
    b2a.n_bands = n_bands;
    b2a.bands[0] = bands[0]; b2a.bands[1] = bands[1];
    b2a.b_pack = plan->b_pack; b2a.a_pack = plan->a_pack;
    plan_run_parallel(plan, task_bpack_to_apack_bands, &b2a);
    double t1 = now_ms();

    /* 2. Build active upper-triangular macro-block job list + uniform CRT chunk list */
    size_t max_jobs = 0u, max_crt_jobs = 0u;
    const int crt_chunk_tiles = (N_full >= 4096) ? 16 : 8;
    for (int b = 0; b < n_bands; ++b) {
        int m_macros = 1 + (bands[b].Mp_loc - 1) / cfg.mc;
        int n_macros = 1 + (bands[b].Np_loc - 1) / cfg.nc;
        size_t band_jobs = (size_t)m_macros * (size_t)n_macros;
        if (band_jobs > SIZE_MAX - max_jobs) return -1;
        max_jobs += band_jobs;
        int m_tiles = bands[b].Mp_loc / 32;
        int n_tiles = bands[b].Np_loc / 32;
        size_t band_crt_jobs = (size_t)m_tiles * (size_t)(1 + (n_tiles - 1) / crt_chunk_tiles);
        if (band_crt_jobs > SIZE_MAX - max_crt_jobs) return -1;
        max_crt_jobs += band_crt_jobs;
    }
    if (max_jobs > (size_t)INT32_MAX || max_crt_jobs > (size_t)INT32_MAX ||
        max_jobs > SIZE_MAX / sizeof(dsyrk_macro_job_t) ||
        max_crt_jobs > SIZE_MAX / sizeof(dsyrk_crt_job_t)) {
        return -1;
    }
    dsyrk_macro_job_t *jobs = (dsyrk_macro_job_t *)malloc((max_jobs > 0 ? max_jobs : 1u) * sizeof(dsyrk_macro_job_t));
    dsyrk_crt_job_t *crt_jobs = (dsyrk_crt_job_t *)malloc((max_crt_jobs > 0 ? max_crt_jobs : 1u) * sizeof(dsyrk_crt_job_t));
    if (!jobs || !crt_jobs) {
        free(jobs);
        free(crt_jobs);
        return -1;
    }

    int n_jobs = 0;
    const bool use_l3_strip = ((use_nt_u8 & (1 << 17)) == 0);
    if (use_l3_strip) {
        int strip_macros = (4096 + cfg.nc - 1) / cfg.nc;
        if (strip_macros < 1) strip_macros = 1;
        for (int b = 0; b < n_bands; ++b) {
            int m_macros = 1 + (bands[b].Mp_loc - 1) / cfg.mc;
            int n_macros = 1 + (bands[b].Np_loc - 1) / cfg.nc;
            int n_strips = 1 + (n_macros - 1) / strip_macros;
            /* Emit full-row off-diagonal column strips first, diagonal strip last for lowest tail skew */
            for (int si = 0; si < n_strips; ++si) {
                int st = (n_strips - 1 - si);
                int nb0 = st * strip_macros;
                int nb1 = (nb0 + strip_macros < n_macros) ? (nb0 + strip_macros) : n_macros;
                int rev_m = (si & 1);
                for (int mi = 0; mi < m_macros; ++mi) {
                    int mm = rev_m ? (m_macros - 1 - mi) : mi;
                    int row_start = bands[b].row_off + mm * cfg.mc;
                    int rev_n = (mi & 1);
                    int strip_w = nb1 - nb0;
                    for (int ni = 0; ni < strip_w; ++ni) {
                        int nn = rev_n ? (nb1 - 1 - ni) : (nb0 + ni);
                        int n_eff = (bands[b].N_loc - nn * cfg.nc < cfg.nc) ? (bands[b].N_loc - nn * cfg.nc) : cfg.nc;
                        int col_end = bands[b].col_off + nn * cfg.nc + n_eff;
                        if (col_end > row_start) {
                            jobs[n_jobs].mm = mm;
                            jobs[n_jobs].nn = nn;
                            jobs[n_jobs].band = (uint8_t)b;
                            n_jobs++;
                        }
                    }
                }
            }
        }
    } else {
        const int band_rows = (cfg.mc >= 256) ? 4 : 8;
        for (int b = 0; b < n_bands; ++b) {
            int m_macros = 1 + (bands[b].Mp_loc - 1) / cfg.mc;
            int n_macros = 1 + (bands[b].Np_loc - 1) / cfg.nc;
            for (int mb = 0; mb < m_macros; mb += band_rows) {
                int mb_end = (mb + band_rows < m_macros) ? (mb + band_rows) : m_macros;
                int rev_n = ((mb / band_rows) & 1);
                for (int ni = 0; ni < n_macros; ++ni) {
                    int nn = rev_n ? (n_macros - 1 - ni) : ni;
                    int n_eff = (bands[b].N_loc - nn * cfg.nc < cfg.nc) ? (bands[b].N_loc - nn * cfg.nc) : cfg.nc;
                    int col_end = bands[b].col_off + nn * cfg.nc + n_eff;
                    for (int mm = mb; mm < mb_end; ++mm) {
                        int row_start = bands[b].row_off + mm * cfg.mc;
                        if (col_end > row_start) {
                            jobs[n_jobs].mm = mm;
                            jobs[n_jobs].nn = nn;
                            jobs[n_jobs].band = (uint8_t)b;
                            n_jobs++;
                        }
                    }
                }
            }
        }
    }

    int n_crt_jobs = 0;
    for (int b = 0; b < n_bands; ++b) {
        int m_tiles = bands[b].Mp_loc / 32;
        int n_tiles = bands[b].Np_loc / 32;
        for (int mp = 0; mp < m_tiles; ++mp) {
            int diff = (bands[b].row_off + mp * 32) - bands[b].col_off;
            int np_first = (diff > 0) ? (diff / 32) : 0;
            for (int np = np_first; np < n_tiles; np += crt_chunk_tiles) {
                int np_end = (np + crt_chunk_tiles < n_tiles) ? (np + crt_chunk_tiles) : n_tiles;
                crt_jobs[n_crt_jobs].mp = mp;
                crt_jobs[n_crt_jobs].np_start = np;
                crt_jobs[n_crt_jobs].np_end = np_end;
                crt_jobs[n_crt_jobs].band = (uint8_t)b;
                n_crt_jobs++;
            }
        }
    }

    ozaki_dsyrk_ctx_t dctx;
    memset(&dctx, 0, sizeof(dctx));
    dctx.N_full = N_full; dctx.K = K; dctx.Mp_total = Mp_total; dctx.Np_full = Np_full;
    dctx.Kp = Kp; dctx.K_tiles = K_tiles; dctx.s = s; dctx.ldc = ldc;
    dctx.mc = cfg.mc; dctx.nc = cfg.nc; dctx.kc = kc_eff;
    dctx.stream_b = cfg.stream_b; dctx.flags = use_nt_u8; dctx.slab_flags = slab_flags;
    dctx.n_bands = n_bands;
    dctx.bands[0] = bands[0]; dctx.bands[1] = bands[1];
    dctx.total_crem_tiles = total_crem_tiles;
    dctx.n_jobs = n_jobs; dctx.jobs = jobs;
    dctx.n_crt_jobs = n_crt_jobs; dctx.crt_jobs = crt_jobs;
    dctx.tbl = tbl; dctx.a_pack = plan->a_pack; dctx.b_pack = plan->b_pack;
    dctx.c_rem_global = plan->c_rem_global;
    dctx.mu_all = plan->mu; dctx.nu_full = plan->nu;
    dctx.alpha = alpha; dctx.beta = beta;
    for (int t = 0; t < s; ++t) atomic_init(&dctx.slice_next[t], 0u);

    /* 3. Triangle-skipping AMX + Barrett Mod */
    double t2 = now_ms();
    if (n_jobs > 0) {
        plan_run_parallel(plan, task_ozaki_dsyrk_tri_amx, &dctx);
    }
    double t3 = now_ms();

    /* 4. Triangle-masked uniform-chunk AVX-512 IFMA CRT (2-limb s<=10, 3-limb s>=11) */
    if (!(slab_flags & OZAKI_SLAB_MOD_ONLY) && n_crt_jobs > 0) {
        plan_run_parallel(plan, task_ozaki_dsyrk_tri_crt, &dctx);
    }
    double t4 = now_ms();

    free(jobs);
    free(crt_jobs);

    if (prof) {
        memset(prof, 0, sizeof(*prof));
        prof->encode_pack_a_ms = t1 - t0;
        prof->amx_gemm_mod_ms = t3 - t2;
        prof->ifma_crt_ms = t4 - t3;
        prof->total_ms = t4 - t0;
    }
    return 0;
}

__attribute__((visibility("hidden")))
int ozaki_amx_dsyrk_upper_rm_slab_internal(ozaki_amx_plan_t *plan,
                                           int N_full, int K,
                                           int row_off, int M_loc,
                                           int col_off, int N_loc,
                                           double alpha, double beta,
                                           double *C_sub, int ldc, int s,
                                           const ozaki_amx_config_t *cfg_in,
                                           int use_nt_u8, int slab_flags,
                                           ozaki_amx_profile_t *prof) {
    dsyrk_band_t bd;
    memset(&bd, 0, sizeof(bd));
    bd.row_off = row_off; bd.M_loc = M_loc;
    bd.col_off = col_off; bd.N_loc = N_loc;
    bd.C_sub = C_sub;
    return dsyrk_upper_rm_bands_ex(plan, N_full, K, 1, &bd, ldc, alpha, beta, s,
                                   cfg_in, use_nt_u8, slab_flags, prof);
}

int ozaki_amx_dsyrk_upper_rm_ex(ozaki_amx_plan_t *plan,
                                int N_full, int K,
                                int row_off, int M_loc,
                                int col_off, int N_loc,
                                double alpha, double beta,
                                double *C_sub, int ldc, int s,
                                const ozaki_amx_config_t *cfg_in,
                                int use_nt_u8,
                                ozaki_amx_profile_t *prof) {
    return ozaki_amx_dsyrk_upper_rm_slab_internal(plan, N_full, K, row_off, M_loc, col_off, N_loc,
                                                  alpha, beta, C_sub, ldc, s, cfg_in, use_nt_u8, 0, prof);
}

int ozaki_amx_dsyrk_upper_rm_2band_ex(ozaki_amx_plan_t *plan,
                                      int N_full, int K,
                                      int row_off0, int M_loc0, int col_off0, int N_loc0, double *C_sub0,
                                      int row_off1, int M_loc1, int col_off1, int N_loc1, double *C_sub1,
                                      int ldc, double alpha, double beta, int s,
                                      const ozaki_amx_config_t *cfg_in,
                                      int use_nt_u8,
                                      ozaki_amx_profile_t *prof) {
    dsyrk_band_t bds[2];
    memset(bds, 0, sizeof(bds));
    bds[0].row_off = row_off0; bds[0].M_loc = M_loc0;
    bds[0].col_off = col_off0; bds[0].N_loc = N_loc0; bds[0].C_sub = C_sub0;
    bds[1].row_off = row_off1; bds[1].M_loc = M_loc1;
    bds[1].col_off = col_off1; bds[1].N_loc = N_loc1; bds[1].C_sub = C_sub1;
    return dsyrk_upper_rm_bands_ex(plan, N_full, K, 2, bds, ldc, alpha, beta, s, cfg_in, use_nt_u8, 0, prof);
}
