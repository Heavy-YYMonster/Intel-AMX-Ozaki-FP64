/* Both the maximum tile and the last tile must fit each socket. The
 * rounded split can give the smaller tile more rows on one side. */
static void tile_rows(int m, int cap, int nt0, int nt1, int *r0, int *r1) {
    int full = m < cap ? m : cap, tail = m % cap;
    int first = compute_m_split(full, nt0, nt1);
    int last = compute_m_split(tail, nt0, nt1);
    *r0 = first > last ? first : last;
    *r1 = full - first > tail - last ? full - first : tail - last;
    if (*r1 < 32) *r1 = 32;
}

static size_t plan_bytes_locked(const ozaki_blas_ctx_t *ctx) {
    return ozaki_amx_plan_allocated_bytes(ctx->plan0) + ozaki_amx_plan_allocated_bytes(ctx->plan1);
}

static size_t z2m_alloc_bytes_locked(const ozaki_blas_ctx_t *ctx) {
    if (!ctx || !ctx->z2m_state) return 0u;
    if (ctx->z2m_alloc_bytes_fn) return ctx->z2m_alloc_bytes_fn(ctx->z2m_state);
    if (ctx->z2m_bytes_fn) return ctx->z2m_bytes_fn(ctx->z2m_state);
    return 0u;
}

static size_t sat_add_sz(size_t a, size_t b) {
    return b > SIZE_MAX - a ? SIZE_MAX : a + b;
}

static size_t aux_retained_bytes(void) {
    return sat_add_sz(ozaki_avx512_workspace_bytes(), bf16_bytes());
}

static size_t total_retained_bytes_locked(const ozaki_blas_ctx_t *ctx) {
    return sat_add_sz(sat_add_sz(plan_bytes_locked(ctx), z2m_alloc_bytes_locked(ctx)),
                      aux_retained_bytes());
}

size_t ozaki_blas_ctx_plan_bytes(ozaki_blas_ctx_t *ctx) {
    if (!ctx || ctx_recover_after_fork(ctx)) return 0;
    ctx_lock(ctx);
    size_t bytes = plan_bytes_locked(ctx);
    pthread_mutex_unlock(&ctx->lock);
    return bytes;
}

int ozaki_blas_ctx_memory_stats(ozaki_blas_ctx_t *ctx, ozaki_blas_memory_stats_t *out_stats) {
    return ozaki_blas_ctx_memory_stats_ex(ctx, out_stats, NULL, NULL);
}

int ozaki_blas_ctx_memory_stats_ex(ozaki_blas_ctx_t *ctx, ozaki_blas_memory_stats_t *out_stats,
                                   size_t *avx512, size_t *bf16) {
    if (!ctx || !out_stats) return -1;
    memset(out_stats, 0, sizeof(*out_stats));
    if (ctx_recover_after_fork(ctx) != 0) return -1;
    ctx_lock(ctx);
    size_t alloc = plan_bytes_locked(ctx);
    size_t scratch = ozaki_amx_plan_worker_scratch_bytes(ctx->plan0) +
                     ozaki_amx_plan_worker_scratch_bytes(ctx->plan1);
    size_t zgemm = z2m_alloc_bytes_locked(ctx);
    out_stats->plan_bytes = (alloc >= scratch) ? (alloc - scratch) : 0u;
    out_stats->worker_scratch_bytes = scratch;
    out_stats->zgemm_bytes = zgemm;
    const size_t avx = ozaki_avx512_workspace_bytes(), bf = bf16_bytes();
    if (avx512) *avx512 = avx;
    if (bf16) *bf16 = bf;
    out_stats->total_retained_bytes = alloc + zgemm + avx + bf;
    pthread_mutex_unlock(&ctx->lock);
    return 0;
}

/* Rule 1 (#160): explicit max_bytes > 0 always wins (overrides preset ceiling
 * up or down). max_bytes == 0 selects the mode default (2S / 1S):
 *   Performance: uncapped | Balanced: 8/4G real, 18/9G complex
 *   Compact: 5/2.5G real, 10/5G complex | Minimum: 3/1.5G real, 6/3G complex */
static size_t workspace_limit_ex(const ozaki_workspace_t *ws, int dual, bool is_complex) {
    if (!ws) return 0u;
    if (ws->max_bytes > 0u) return ws->max_bytes;
    if (ws->mode == OZAKI_WS_PERFORMANCE) return 0u;
    size_t gib = is_complex
        ? (ws->mode == OZAKI_WS_BALANCED ? 18u : ws->mode == OZAKI_WS_COMPACT ? 10u : 6u)
        : (ws->mode == OZAKI_WS_BALANCED ? 8u  : ws->mode == OZAKI_WS_COMPACT ? 5u  : 3u);
    return gib << (dual ? 30 : 29);
}

static size_t workspace_limit(const ozaki_workspace_t *ws, int dual) {
    return workspace_limit_ex(ws, dual, false);
}

static size_t ctx_budget_limit(const ozaki_blas_ctx_t *ctx, ozaki_workspace_t *out_ws) {
    int mode = atomic_load_explicit(&ctx->ws_budget_mode, memory_order_relaxed);
    size_t max_bytes = atomic_load_explicit(&ctx->ws_budget_max_bytes, memory_order_relaxed);
    ozaki_workspace_t tmp = { .mode = mode, .max_bytes = max_bytes };
    if (out_ws) *out_ws = tmp;
    return workspace_limit(&tmp, ctx->num_sockets == 2);
}

int ozaki_blas_ctx_set_workspace_budget(ozaki_blas_ctx_t *ctx, int mode, size_t max_bytes) {
    if (!ctx || (unsigned)mode > OZAKI_WS_MINIMUM) return -1;
    if (ctx_recover_after_fork(ctx) != 0) return -1;
    ctx_lock(ctx);
    atomic_store_explicit(&ctx->ws_budget_mode, mode, memory_order_relaxed);
    atomic_store_explicit(&ctx->ws_budget_max_bytes, max_bytes, memory_order_relaxed);
    ozaki_workspace_t tmp = { .mode = mode, .max_bytes = max_bytes };
    int dual = (ctx->num_sockets == 2);
    size_t limit = workspace_limit_ex(&tmp, dual, ctx->z2m_state != NULL);
    size_t real_lim = workspace_limit_ex(&tmp, dual, false);
    if (limit) trim_aux();
    if (limit && total_retained_bytes_locked(ctx) > limit) {
        release_workspace(ctx);
    } else if (real_lim && sat_add_sz(plan_bytes_locked(ctx), aux_retained_bytes()) > real_lim) {
        release_real_plans(ctx);
    }
    pthread_mutex_unlock(&ctx->lock);
    return 0;
}

int ozaki_blas_ctx_get_workspace_budget(ozaki_blas_ctx_t *ctx,
                                        int *out_mode, size_t *out_max_bytes) {
    if (!ctx) return -1;
    if (ctx_recover_after_fork(ctx) != 0) return -1;
    ctx_lock(ctx);
    if (out_mode) *out_mode = atomic_load_explicit(&ctx->ws_budget_mode, memory_order_relaxed);
    if (out_max_bytes) *out_max_bytes = atomic_load_explicit(&ctx->ws_budget_max_bytes, memory_order_relaxed);
    pthread_mutex_unlock(&ctx->lock);
    return 0;
}

/* Public solver calls own their borrowed worker pointers through the
 * entire operation. Helper threads join this scope before calling BLAS.
 * With an explicit budget no lookahead can resize plans concurrently. */
ozaki_blas_ctx_t *ozaki_solver_current_internal(void) { return solver_ctx; }
void ozaki_solver_bind_internal(ozaki_blas_ctx_t *ctx) { solver_ctx = ctx; }

int ozaki_solver_enter_internal(ozaki_blas_ctx_t *ctx) {
    last_required = 0;
    if (!ctx) return 0;
    if (ctx_recover_after_fork(ctx)) return -1;
    ctx_lock(ctx);
    if (!ozaki_blas_ctx_controls_match_internal(ctx)) {
        pthread_mutex_unlock(&ctx->lock);
        return -1;
    }
    ctx->solver_active = true;
    ctx->solver_limit = ctx_budget_limit(ctx, NULL);
    ctx->solver_denied = ctx->solver_aux = 0;
    solver_ctx = ctx;
    if (ctx->solver_limit) {
        trim_aux();
        if (total_retained_bytes_locked(ctx) > ctx->solver_limit) release_workspace(ctx);
    }
    pthread_mutex_unlock(&ctx->lock);
    return 0;
}

int ozaki_solver_bounded_internal(void) {
    return solver_ctx && solver_ctx->solver_limit;
}

int ozaki_solver_denied_internal(void) {
    return solver_ctx && solver_ctx->solver_denied;
}

/* Charge exact, temporary auxiliary buffers instead of retaining the
 * unconditional 12 MiB per-slot minimum in a bounded solver. */
static int solver_charge(size_t bytes, bool required) {
    ozaki_blas_ctx_t *c = solver_ctx;
    if (!c || !c->solver_limit) return 0;
    const size_t plans = total_retained_bytes_locked(c);
    size_t used = atomic_load(&c->solver_aux);
    do {
        if (plans > c->solver_limit || used > c->solver_limit - plans ||
            bytes > c->solver_limit - plans - used) {
            if (!required) return -1;
            __uint128_t need = (__uint128_t)plans + used + bytes;
            atomic_store(&c->solver_denied, need > SIZE_MAX ? SIZE_MAX : (size_t)need);
            return -1;
        }
    } while (!atomic_compare_exchange_weak(&c->solver_aux, &used, used + bytes));
    return 1;
}

int ozaki_solver_charge_internal(size_t bytes) { return solver_charge(bytes, true); }
int ozaki_solver_try_charge_internal(size_t bytes) { return solver_charge(bytes, false); }

void ozaki_solver_uncharge_internal(size_t bytes) {
    if (solver_ctx && solver_ctx->solver_limit) atomic_fetch_sub(&solver_ctx->solver_aux, bytes);
}

int ozaki_solver_leave_internal(ozaki_blas_ctx_t *ctx, int rc) {
    if (!ctx) return rc;
    pthread_mutex_lock(&ctx->lock);
    if (ctx->solver_denied) {
        last_required = ctx->solver_denied;
        rc = OZAKI_ERR_WORKSPACE;
    }
    solver_ctx = NULL;
    ctx->solver_active = false;
    ctx->solver_limit = 0;
    pthread_cond_broadcast(&ctx->idle);
    pthread_mutex_unlock(&ctx->lock);
    return rc;
}

static bool workspace_reuses_plans(const ozaki_blas_ctx_t *ctx, size_t limit,
                                   int rows0, int n0, int rows1, int n1,
                                   int k, int s, bool shared, bool compact) {
    if ((rows0 && ctx->shared_b[0] != shared) || (rows1 && ctx->shared_b[1] != shared) ||
        (!compact && ((rows0 && ctx->compact_scratch[0]) || (rows1 && ctx->compact_scratch[1]))) ||
        total_retained_bytes_locked(ctx) > limit)
        return false;
    if (rows0 && (!ctx->plan0 ||
                  ctx->plan0_max_m < rows0 || ctx->plan0_max_n < n0 ||
                  ctx->plan0_max_k < k || ctx->plan0_max_s < s))
        return false;
    if (rows1 && (!ctx->plan1 ||
                  ctx->plan1_max_m < rows1 || ctx->plan1_max_n < n1 ||
                  ctx->plan1_max_k < k || ctx->plan1_max_s < s))
        return false;
    return true;
}

static void release_if_budget_conflict(ozaki_blas_ctx_t *ctx, size_t limit,
                                       int rows0, int n0, int rows1, int n1,
                                       int k, int s, bool shared, bool compact) {
    if (!limit) return;
    if (workspace_reuses_plans(ctx, limit, rows0, n0, rows1, n1, k, s, shared, compact))
        return;
    /* Do not grow an incompatible high-water layout. A cached complex
     * slab can stay if the fresh real request still fits beside it. */
    release_real_plans(ctx);
    if (ctx->z2m_state) {
        size_t aux = aux_retained_bytes();
        size_t p = rows0 ? ozaki_amx_plan_reservation_ex(ctx->nt0, rows0, n0, k, s, 0, compact) : 0;
        size_t q = rows1 ? ozaki_amx_plan_reservation_ex(ctx->nt1, rows1, n1, k, s, shared, compact) : 0;
        if (aux > limit || p > limit - aux || q > limit - aux - p ||
            z2m_alloc_bytes_locked(ctx) > limit - aux - p - q)
            release_z2m_state(ctx);
    }
}

static void k_slab_bounds(int k, int nk, int *out_max, int *out_min) {
    int off = 0, len_first = 0, len_last = 0;
    ozaki_k_slab_span(k, nk, 0, &off, &len_first);
    ozaki_k_slab_span(k, nk, nk - 1, &off, &len_last);
    *out_max = len_first;
    *out_min = len_last;
}

static __uint128_t workspace_unified_cost(int m, int n, int k, int i, int j, int nk,
                                          size_t nm, size_t nn, bool dual, bool reuse_a1,
                                          bool shared, int w, int pm) {
    size_t tm = (size_t)(1 + (m - 1) / i), tn = (size_t)(1 + (n - 1) / j);
    size_t panels = tm * tn;
    __uint128_t a_amx = 3u * (__uint128_t)tn * nn * (size_t)m * (size_t)k;
    __uint128_t b_amx = 3u * (__uint128_t)(dual ? 2u : 1u) * tm * nm * (size_t)n * (size_t)k;
    __uint128_t amx = a_amx + b_amx;
    if (shared) amx += amx / 4u;
    if (w > 0 && w < 12) amx += amx / 4u;
    /* Match ozaki_zgemm.c: unsynchronized M-groups beyond pm=2 contend for L3 B-sharing. */
    if (pm > 2) amx += (b_amx * (size_t)(pm - 2)) / 4u;
    if (nk == 1) {
        size_t ea_rows = tm == 1 ? (size_t)m : (reuse_a1 ? (panels - (tn - 1u)) * (size_t)i : tn * (size_t)m);
        __uint128_t enc_a = (__uint128_t)ea_rows * (size_t)k;
        __uint128_t enc_b = (__uint128_t)n * (size_t)k;
        return amx + 4u * (enc_a + enc_b);
    }
    __uint128_t enc_a = tm == 1
        ? ((__uint128_t)m * (size_t)k * ((size_t)tn * (size_t)nk - (size_t)(tn - 1u))) / (size_t)nk
        : (__uint128_t)tn * (size_t)m * (size_t)k;
    __uint128_t enc_b = tm == 1
        ? (__uint128_t)n * (size_t)k
        : ((__uint128_t)n * (size_t)k * ((size_t)tm * (size_t)nk - (size_t)(tm - 1u))) / (size_t)nk;
    __uint128_t scale_ab = ((tm == 1 ? (size_t)m : tn * (size_t)m) + (size_t)n) * (__uint128_t)k;
    __uint128_t crem = 2u * (__uint128_t)(nk - 1) * (size_t)m * (size_t)n;
    return amx + 4u * enc_a + ((dual && !shared) ? 6u : 4u) * enc_b + 2u * scale_ab + 3u * crem;
}

/* One aligned ledger for all real operations. Count idle workers too.
 * Track the minimum over layouts actually reachable by this call. */
static size_t plan_pair_bytes(int nt0, int m0, int nt1, int m1, int n, int k, int s,
                              bool view, bool compact) {
    size_t p = m0 ? ozaki_amx_plan_reservation_ex(nt0, m0, n, k, s, 0, compact) : 0;
    size_t q = m1 ? ozaki_amx_plan_reservation_ex(nt1, m1, n, k, s, view, compact) : 0;
    return q > SIZE_MAX - p ? SIZE_MAX : p + q;
}

static size_t fit_plans(int nt0, int m0, int nt1, int m1, int n, int k, int s,
                        size_t limit, bool allow_compact, bool view,
                        bool *compact, size_t *minimum) {
    for (int c = 0; c <= (int)allow_compact; ++c) {
        size_t bytes = plan_pair_bytes(nt0, m0, nt1, m1, n, k, s, view, c);
        if (bytes < *minimum) *minimum = bytes;
        if (bytes != SIZE_MAX && bytes <= limit) {
            *compact = c;
            return bytes;
        }
    }
    return SIZE_MAX;
}

typedef struct {
    int best_tier; /* 3=local_byte_w12+, 2=byte_grid, 1=fast_int32, 0=plain_int32, -1=none */
    __uint128_t best_ucost;
    size_t best_panels;
    int rows0, rows1;
    int mt, nt, nk, k_max;
    bool shared, compact;
    size_t req_bytes;
} ws_choice_t;

static void workspace_consider(const ozaki_blas_ctx_t *ctx, ws_choice_t *ch,
                               int m, int n, int k, int s, int active_nt,
                               bool s1_only, bool dual, int a, int b,
                               int i, int j, int nk, int k_max,
                               size_t limit, bool keep_a,
                               int bok, int ml3, int fl, bool fast_i32,
                               bool view, bool use_compact, size_t req_bytes) {
    int r0_chk = s1_only ? 0 : a;
    int r1_chk = s1_only ? b : (dual ? b : 0);
    int m_sock = s1_only ? b : (dual && b > a ? b : a);
    size_t nm = 1u, nn = 1u;
    int w = 0, pm = 0;
    if (bok) {
        size_t eff_scratch = use_compact ? 256u : 512u;
        if (use_compact && workspace_reuses_plans(ctx, limit, r0_chk, j, r1_chk, j, k_max, s, view, true)) {
            size_t s0 = r0_chk ? ozaki_amx_plan_scratch_tiles(ctx->plan0) : 0u;
            size_t s1 = r1_chk ? ozaki_amx_plan_scratch_tiles(ctx->plan1) : s0;
            eff_scratch = !r0_chk ? s1 : (s0 < s1 ? s0 : s1);
        }
        ml3 = ozaki_byte_l2_refine_ml3_l2(
            (m_sock - 1) / 32 + 1, (j - 1) / 32 + 1, active_nt, fl, 1024,
            eff_scratch, ml3, ozaki_amx_l2_kib(), NULL);
        pm = (fl >> 4) & 15;
        int sb_r = ml3 & 0xFFFF, sb_c = (ml3 >> 16) & 0x7FFF;
        if (sb_r > 0) nm = (size_t)(1 + ((m_sock - 1) / 32) / sb_r);
        if (sb_c > 0) nn = (size_t)(1 + ((j - 1) / 32) / sb_c);
        if (pm > 0 && active_nt >= pm) w = sb_c / (active_nt / pm);
    }
    size_t tm = (size_t)(1 + (m - 1) / i), tn = (size_t)(1 + (n - 1) / j);
    size_t panels = tm * tn;
    bool reuse = (nk == 1) && !(m % i) && (!dual || (keep_a && !(i % 1024) && !(j % 128) && !(n % j)));
    __uint128_t ucost = workspace_unified_cost(m, n, k, i, j, nk, nm, nn, dual, reuse, view, w, bok ? pm : 0);
    if (fast_i32) ucost += ucost / 7u;
    /* Prefer local-B byte_grid with good width (w >= 12) over cross-socket
     * shared_b (+14%..+30% AMX / +41%..+74% OCR over UPI); keep shared_b as
     * fallback when local-B cannot achieve w >= 12 or fit. */
    int tier = bok ? ((!view && w >= 12) ? 3 : 2) : (fast_i32 ? 1 : 0);
    __uint128_t passes = (__uint128_t)panels * (size_t)nk;
    __uint128_t best_passes = (__uint128_t)ch->best_panels * (size_t)ch->nk;
    bool better = (ch->best_tier < 0) ? true :
        (tier != ch->best_tier) ? (tier > ch->best_tier) :
        (ucost != ch->best_ucost) ? (ucost < ch->best_ucost) :
        (view != ch->shared) ? !view :
        (use_compact != ch->compact) ? !use_compact :
        (passes != best_passes) ? (passes < best_passes) :
        (nk != ch->nk) ? (nk < ch->nk) :
        (panels != ch->best_panels) ? (panels < ch->best_panels) : (j > ch->nt);
    if (better) {
        ch->best_tier = tier;
        ch->best_ucost = ucost;
        ch->best_panels = panels;
        ch->rows0 = r0_chk;
        ch->rows1 = r1_chk;
        ch->mt = i;
        ch->nt = j;
        ch->nk = nk;
        ch->k_max = k_max;
        ch->shared = view;
        ch->compact = use_compact;
        ch->req_bytes = req_bytes;
    }
}

static int build_tile_cands(int dim, int start_d, bool has_user_cap, int out[32]) {
    int n = 0;
    for (int d = start_d; d && n < 32; d = smaller_tile(d)) out[n++] = d;
    if (!has_user_cap) {
        for (int t = 2; t <= 8 && n < 32; ++t) {
            int b = round_up_i((dim + t - 1) / t, 128);
            if (b < 64 || b > start_d || b >= dim || (dim % b != 0)) continue;
            bool dup = false;
            for (int q = 0; q < n; ++q) {
                if (out[q] == b) { dup = true; break; }
            }
            if (!dup) out[n++] = b;
        }
    }
    return n;
}

/* A cap is a bound on aligned allocations for the entire pool, including
 * idle workers. Compare full-K and K-slab byte-grid candidates under one
 * physical traffic model; release incompatible history before growing.
 * When perf_kslab is true, limit is a soft Performance cap: never allow
 * compact/shared B, require byte_grid (tier >= 2), and never release state. */
static int select_workspace(ozaki_blas_ctx_t *ctx, ozaki_workspace_t *ws,
                            int m, int n, int k, int s, int nt0, int nt1,
                            size_t limit, int keep_a, bool can_bytes, bool perf_kslab,
                            int *mt, int *nt, int *nk_out, int *k_max_out,
                            bool *shared, bool *compact) {
    bool s1_only = (nt0 == 0 && nt1 > 0);
    int max_m = *mt < m ? *mt : m, max_n = *nt < n ? *nt : n;
    bool split_ok = !s1_only && nt1 && nt0 == nt1 &&
                    ctx->dual_b_mode == OZAKI_DUAL_B_SPLIT &&
                    ctx->dual_b_split_variant == 2 && resolve_env_encb_split(nt0);
    keep_a = keep_a && split_ok;
    /* Keep Balanced 8G/4G local-B (protects D32K/D16K Bal); allow shared B on
     * Compact/Minimum and tight explicit caps (<= 6 GiB). */
    bool share_mode = !perf_kslab &&
                      ((ws->mode >= OZAKI_WS_COMPACT) ||
                       (ws->max_bytes > 0u && limit <= (6ULL << 30)));
    bool can_share_k1 = keep_a && share_mode;
    bool can_share_ks = split_ok && share_mode;
    int active_nt = s1_only ? nt1 : nt0;
    size_t aux = perf_kslab ? 0u : aux_retained_bytes();
    size_t plan_lim = (aux < limit) ? (limit - aux) : 0u;

    size_t minimum = SIZE_MAX;
    ws_choice_t ch = {
        .best_tier = -1, .best_ucost = ~(__uint128_t)0, .best_panels = SIZE_MAX,
        .nk = 1, .k_max = k
    };

    /* The same reservation and scoring rules cover full K, byte slabs,
     * and a last-resort search down to one 64-element depth tile. */
    int byte_slabs = can_bytes && k >= 4096 ? k / 2048 : 1;
    if (byte_slabs > 32) byte_slabs = 32;
    if (perf_kslab && k > 65536) {
        int min_slabs = (k + 65535) / 65536;
        if (min_slabs > byte_slabs) byte_slabs = min_slabs;
    }
    int max_fb = perf_kslab ? 0 : 1;
    for (int fallback = 0; fallback <= max_fb; ++fallback) {
        if (fallback && (ch.best_tier >= 0 || k < 4096)) break;
        int last = fallback ? (k + 63) / 64 : byte_slabs;
        for (int nk = 1 + fallback; nk <= last; ) {
            int k_max, k_min;
            k_slab_bounds(k, nk, &k_max, &k_min);
            int start_m = max_m, start_n = max_n;
            if (!fallback && nk > 1 && !ctx->user_max_m_tile && !ctx->user_max_n_tile) {
                int slab_m = 0, slab_n = 0;
                compute_outer_tile_dims_nt(ctx, nt0, (nt1 && !s1_only) ? nt1 : 0,
                                           k_max, s, &slab_m, &slab_n);
                if (slab_m > m) slab_m = m;
                if (slab_n > n) slab_n = n;
                if (slab_m > start_m) start_m = slab_m;
                if (slab_n > start_n) start_n = slab_n;
            }
            int m_cands[32], n_cands[32];
            int n_mc = build_tile_cands(m, start_m, ctx->user_max_m_tile != 0, m_cands);
            int n_nc = build_tile_cands(n, start_n, ctx->user_max_n_tile != 0, n_cands);
            for (int mi = 0; mi < n_mc; ++mi) {
                int i = m_cands[mi];
                int a = 0, b = i;
                if (!s1_only) tile_rows(m, i, nt0, nt1, &a, &b);
                bool dual = !s1_only && nt1 && i >= 64;
                int m_sock = s1_only || (dual && b > a) ? b : a;
                for (int ni = 0; ni < n_nc; ++ni) {
                    int j = n_cands[ni];
                    int ml3 = 0, fl = 0;
                    bool bok = !fallback && can_bytes && ozaki_blas_select_byte_grid_internal(
                        active_nt, m_sock, j, k_max, ctx->extra_flags, NULL, &ml3, &fl);
                    if (perf_kslab && !bok) continue;
                    if (!fallback && nk > 1 && (!bok || (k_min != k_max &&
                        !ozaki_blas_select_byte_grid_internal(active_nt, m_sock, j, k_min,
                                                              ctx->extra_flags, NULL, NULL, NULL))))
                        continue;
                    bool fast_i32 = nk == 1 && !bok && dual && nt0 == nt1 &&
                        (nt0 == 16 || nt0 == 32) && k >= 16384 && j == 4096 &&
                        !(n % j) && !(m % i) && !(i % (1024 * (nt0 / 8)));
                    bool view_ok = !fallback && dual &&
                        (__uint128_t)j * k_max * s >= (2u << 20) &&
                        (nk == 1 ? (can_share_k1 && j < n && !(n % j) && !(j % 128) &&
                                    !(m % i) && !(i % 1024))
                                 : (can_share_ks && !(j % 64) && (!(n % j) || n % j > 32)));
                    bool view = false, cmp = false;
                    size_t req = fit_plans(ctx->nt0, s1_only ? 0 : a, ctx->nt1,
                        dual || s1_only ? b : 0, j, k_max, s, plan_lim,
                        !perf_kslab && (bok || fallback),
                        false, &cmp, &minimum);
                    if (req == SIZE_MAX && view_ok) {
                        view = true;
                        req = fit_plans(ctx->nt0, a, ctx->nt1, b, j, k_max, s,
                                        plan_lim, bok, true, &cmp, &minimum);
                    }
                    if (req == SIZE_MAX) continue;
                    workspace_consider(ctx, &ch, m, n, k, s, active_nt, s1_only, dual, a, b,
                                       i, j, nk, k_max, limit, nk == 1 && keep_a, bok,
                                       ml3, fl, fast_i32, view, cmp, req);
                }
            }
            if (fallback && ch.best_tier >= 0) break;
            if (!fallback || nk < 16) ++nk;
            else nk = nk < last && 2 * nk > last ? last : 2 * nk;
        }
    }

    if (ch.best_tier < 0 || (perf_kslab && ch.best_tier < 2)) {
        if (!perf_kslab) {
            ws->required_bytes = minimum == SIZE_MAX ? 0 : sat_add_sz(minimum, aux);
            if (total_retained_bytes_locked(ctx) > limit)
                release_workspace(ctx);
        }
        return OZAKI_ERR_WORKSPACE;
    }
    *mt = ch.mt;
    *nt = ch.nt;
    *nk_out = ch.nk;
    *k_max_out = ch.k_max;
    *shared = ch.shared;
    *compact = ch.compact;
    if (!perf_kslab) {
        ws->required_bytes = sat_add_sz(ch.req_bytes, aux);
        release_if_budget_conflict(ctx, limit, ch.rows0, *nt, ch.rows1, *nt,
                                   *k_max_out, s, *shared, *compact);
    }
    return 0;
}
