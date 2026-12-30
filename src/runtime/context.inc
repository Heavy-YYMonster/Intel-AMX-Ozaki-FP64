/* ============================================================================
 * 3. Lightweight Persistent Copy Pool & Socket-1 Coordinator (Zero Per-Call Spawn)
 * ============================================================================ */

typedef struct {
    int8_t *dst_base;
    const int8_t *src_base;
    int s;
    int Np;
    int Kp;
    int kc_tiles;
    int K_tiles;
    int num_kb_blocks;
    int np_start;
    int np_end;
    int sub_chunks;
    int use_nt;
} bpack_copy_job_t;

typedef struct copy_pool copy_pool_t;

typedef struct {
    pthread_t thread;
    copy_pool_t *pool;
    int tid;
    int cpu_id;
} copy_worker_t;

struct copy_pool {
    int nthreads;
    copy_worker_t workers[OZAKI_MAX_COPY_WORKERS];
    pthread_mutex_t mu;
    pthread_cond_t cv_start;
    pthread_cond_t cv_done;
    int stop;
    uint64_t gen;
    int active_done;
    const bpack_copy_job_t *job;
    _Atomic size_t next_item;
};

static void copy_bytes_avx512(int8_t *dst, const int8_t *src, size_t nbytes, int use_nt) {
    size_t nvec = nbytes >> 6;
    const __m512i *vs = (const __m512i *)src;
    __m512i *vd = (__m512i *)dst;
    size_t i = 0;

    if (use_nt && (((uintptr_t)dst & 63u) == 0u)) {
        for (; i + 4 <= nvec; i += 4) {
            if (i + 20 < nvec) {
                _mm_prefetch((const char *)(vs + i + 16), _MM_HINT_NTA);
                _mm_prefetch((const char *)(vs + i + 18), _MM_HINT_NTA);
            }
            __m512i v0 = _mm512_loadu_si512(vs + i);
            __m512i v1 = _mm512_loadu_si512(vs + i + 1);
            __m512i v2 = _mm512_loadu_si512(vs + i + 2);
            __m512i v3 = _mm512_loadu_si512(vs + i + 3);
            _mm512_stream_si512(vd + i, v0);
            _mm512_stream_si512(vd + i + 1, v1);
            _mm512_stream_si512(vd + i + 2, v2);
            _mm512_stream_si512(vd + i + 3, v3);
        }
        for (; i < nvec; ++i) {
            _mm512_stream_si512(vd + i, _mm512_loadu_si512(vs + i));
        }
    } else {
        for (; i + 4 <= nvec; i += 4) {
            __m512i v0 = _mm512_loadu_si512(vs + i);
            __m512i v1 = _mm512_loadu_si512(vs + i + 1);
            __m512i v2 = _mm512_loadu_si512(vs + i + 2);
            __m512i v3 = _mm512_loadu_si512(vs + i + 3);
            _mm512_storeu_si512(vd + i, v0);
            _mm512_storeu_si512(vd + i + 1, v1);
            _mm512_storeu_si512(vd + i + 2, v2);
            _mm512_storeu_si512(vd + i + 3, v3);
        }
        for (; i < nvec; ++i) {
            _mm512_storeu_si512(vd + i, _mm512_loadu_si512(vs + i));
        }
    }

    size_t done = nvec << 6;
    if (done < nbytes) {
        memcpy(dst + done, src + done, nbytes - done);
    }
}

static void exec_bpack_copy_worker(copy_pool_t *pool, const bpack_copy_job_t *job) {
    const size_t total_chunks = (size_t)job->s * (size_t)job->num_kb_blocks * (size_t)job->sub_chunks;
    const size_t slice_stride = (size_t)job->Np * (size_t)job->Kp;
    const size_t panel_cnt = (size_t)(job->np_end - job->np_start);

    for (;;) {
        size_t idx = atomic_fetch_add_explicit(&pool->next_item, 1u, memory_order_relaxed);
        if (idx >= total_chunks) break;

        size_t sc = idx % (size_t)job->sub_chunks;
        size_t slab_idx = idx / (size_t)job->sub_chunks;
        int kb_blk = (int)(slab_idx % (size_t)job->num_kb_blocks);
        int t = (int)(slab_idx / (size_t)job->num_kb_blocks);

        int k_rem = job->K_tiles - kb_blk * job->kc_tiles;
        int cur_kt = (k_rem < job->kc_tiles) ? k_rem : job->kc_tiles;

        /* Matches kcslab_tile_off(Np, kb, kc_tiles, K_tiles, np) in ozaki_amx_kernels.c */
        size_t slab_base = (size_t)job->Np * (size_t)(kb_blk * job->kc_tiles) * 64u;
        size_t range_off = (size_t)t * slice_stride + slab_base +
                           (size_t)job->np_start * (size_t)cur_kt * 2048u;
        size_t range_len = panel_cnt * (size_t)cur_kt * 2048u;

        size_t total_lines = range_len >> 6;
        size_t l_start = (total_lines * sc) / (size_t)job->sub_chunks;
        size_t l_end   = (total_lines * (sc + 1u)) / (size_t)job->sub_chunks;
        size_t sub_off = range_off + (l_start << 6);
        size_t sub_len = (l_end - l_start) << 6;

        if (sub_len > 0u) {
            copy_bytes_avx512(job->dst_base + sub_off, job->src_base + sub_off, sub_len, job->use_nt);
        }
    }
    if (job->use_nt) {
        _mm_sfence();
    }
}

static void *copy_worker_main(void *raw) {
    copy_worker_t *w = (copy_worker_t *)raw;
    copy_pool_t *p = w->pool;
    (void)ozaki_amx_pin_cpu(w->cpu_id);

    uint64_t seen = 0;
    for (;;) {
        pthread_mutex_lock(&p->mu);
        while (!p->stop && p->gen == seen) {
            pthread_cond_wait(&p->cv_start, &p->mu);
        }
        if (p->stop) {
            pthread_mutex_unlock(&p->mu);
            break;
        }
        seen = p->gen;
        const bpack_copy_job_t *job = p->job;
        pthread_mutex_unlock(&p->mu);

        if (job) {
            exec_bpack_copy_worker(p, job);
        }

        pthread_mutex_lock(&p->mu);
        p->active_done++;
        if (p->active_done == p->nthreads - 1) {
            pthread_cond_signal(&p->cv_done);
        }
        pthread_mutex_unlock(&p->mu);
    }
    return NULL;
}

static int copy_pool_init(copy_pool_t *p, int nt, const int *cpus) {
    memset(p, 0, sizeof(*p));
    if (nt < 1) nt = 1;
    if (nt > OZAKI_MAX_COPY_WORKERS) nt = OZAKI_MAX_COPY_WORKERS;
    p->nthreads = nt;
    pthread_mutex_init(&p->mu, NULL);
    pthread_cond_init(&p->cv_start, NULL);
    pthread_cond_init(&p->cv_done, NULL);

    for (int t = 0; t < nt; ++t) {
        p->workers[t].pool = p;
        p->workers[t].tid = t;
        p->workers[t].cpu_id = cpus[t];
    }
    for (int t = 1; t < nt; ++t) {
        if (pthread_create(&p->workers[t].thread, NULL, copy_worker_main, &p->workers[t]) != 0) {
            p->nthreads = t;
            return -1;
        }
    }
    return 0;
}

static void copy_pool_destroy(copy_pool_t *p) {
    if (!p || p->nthreads <= 0) return;
    if (p->nthreads > 1) {
        pthread_mutex_lock(&p->mu);
        p->stop = 1;
        pthread_cond_broadcast(&p->cv_start);
        pthread_mutex_unlock(&p->mu);
        for (int t = 1; t < p->nthreads; ++t) {
            if (p->workers[t].thread) {
                pthread_join(p->workers[t].thread, NULL);
            }
        }
    }
    pthread_cond_destroy(&p->cv_done);
    pthread_cond_destroy(&p->cv_start);
    pthread_mutex_destroy(&p->mu);
    p->nthreads = 0;
}

static void copy_pool_run(copy_pool_t *p, const bpack_copy_job_t *job) {
    cpu_set_t prev;
    int had_aff = (pthread_getaffinity_np(pthread_self(), sizeof(prev), &prev) == 0);
    (void)ozaki_amx_pin_cpu(p->workers[0].cpu_id);

    atomic_store_explicit(&p->next_item, 0u, memory_order_relaxed);
    if (p->nthreads <= 1) {
        exec_bpack_copy_worker(p, job);
        if (had_aff) (void)pthread_setaffinity_np(pthread_self(), sizeof(prev), &prev);
        return;
    }

    pthread_mutex_lock(&p->mu);
    p->job = job;
    p->active_done = 0;
    p->gen++;
    pthread_cond_broadcast(&p->cv_start);
    pthread_mutex_unlock(&p->mu);

    exec_bpack_copy_worker(p, job);

    pthread_mutex_lock(&p->mu);
    while (p->active_done < p->nthreads - 1) {
        pthread_cond_wait(&p->cv_done, &p->mu);
    }
    pthread_mutex_unlock(&p->mu);

    if (had_aff) (void)pthread_setaffinity_np(pthread_self(), sizeof(prev), &prev);
}

/* Pool threads inherit their creator's SIMD control settings. Ignore
 * accrued exception flags, which vary after ordinary computation. */
static unsigned fp_controls(void) {
    return _mm_getcsr() & (_MM_ROUND_MASK | _MM_FLUSH_ZERO_MASK | _MM_DENORMALS_ZERO_MASK);
}

/* Persistent Socket-1 coordinator thread */
typedef void (*s1_fn_t)(void *arg);

typedef struct {
    pthread_t thread;
    int cpu_id;
    int alive;
    pthread_mutex_t mu;
    pthread_cond_t cv_start;
    pthread_cond_t cv_done;
    int stop;
    uint64_t gen;
    int done;
    unsigned controls;
    s1_fn_t fn;
    void *arg;
} s1_coord_t;

static void *s1_coord_main(void *raw) {
    s1_coord_t *c = (s1_coord_t *)raw;
    (void)ozaki_amx_pin_cpu(c->cpu_id);
    (void)ozaki_amx_request_perm();

    uint64_t seen = 0;
    for (;;) {
        pthread_mutex_lock(&c->mu);
        while (!c->stop && c->gen == seen) {
            pthread_cond_wait(&c->cv_start, &c->mu);
        }
        if (c->stop) {
            pthread_mutex_unlock(&c->mu);
            break;
        }
        seen = c->gen;
        s1_fn_t fn = c->fn;
        void *arg = c->arg;
        pthread_mutex_unlock(&c->mu);

        if (fn) fn(arg);

        pthread_mutex_lock(&c->mu);
        c->done = 1;
        pthread_cond_signal(&c->cv_done);
        pthread_mutex_unlock(&c->mu);
    }
    return NULL;
}

static int s1_coord_init(s1_coord_t *c, int cpu_id) {
    memset(c, 0, sizeof(*c));
    c->cpu_id = cpu_id;
    c->controls = fp_controls();
    pthread_mutex_init(&c->mu, NULL);
    pthread_cond_init(&c->cv_start, NULL);
    pthread_cond_init(&c->cv_done, NULL);
    if (pthread_create(&c->thread, NULL, s1_coord_main, c) != 0) {
        pthread_cond_destroy(&c->cv_done);
        pthread_cond_destroy(&c->cv_start);
        pthread_mutex_destroy(&c->mu);
        return -1;
    }
    c->alive = 1;
    return 0;
}

static void s1_coord_destroy(s1_coord_t *c) {
    if (!c || !c->alive) return;
    pthread_mutex_lock(&c->mu);
    c->stop = 1;
    pthread_cond_signal(&c->cv_start);
    pthread_mutex_unlock(&c->mu);
    pthread_join(c->thread, NULL);
    pthread_cond_destroy(&c->cv_done);
    pthread_cond_destroy(&c->cv_start);
    pthread_mutex_destroy(&c->mu);
    c->alive = 0;
}

static void s1_coord_launch(s1_coord_t *c, s1_fn_t fn, void *arg) {
    pthread_mutex_lock(&c->mu);
    c->fn = fn;
    c->arg = arg;
    c->done = 0;
    c->gen++;
    pthread_cond_signal(&c->cv_start);
    pthread_mutex_unlock(&c->mu);
}

static void s1_coord_wait(s1_coord_t *c) {
    pthread_mutex_lock(&c->mu);
    while (!c->done) {
        pthread_cond_wait(&c->cv_done, &c->mu);
    }
    pthread_mutex_unlock(&c->mu);
}

/* ============================================================================
 * 4. ozaki_blas_ctx_t Definition & Lifecycle
 * ============================================================================ */

struct ozaki_blas_ctx {
    pthread_mutex_t lock;
    pthread_cond_t idle;
    int sock_busy[2];
    bool solver_active;
    size_t solver_limit;
    _Atomic size_t solver_aux, solver_denied;
    _Atomic pid_t owner_pid;

    int num_sockets;
    int nt0;
    int nt1;
    int cpus0[OZAKI_MAX_CPUS_PER_SOCK];
    int cpus1[OZAKI_MAX_CPUS_PER_SOCK];

    ozaki_amx_plan_t *plan0;
    ozaki_amx_plan_t *plan1;
    int plan0_max_m, plan0_max_n, plan0_max_k, plan0_max_s;
    int plan1_max_m, plan1_max_n, plan1_max_k, plan1_max_s;
    int default_max_s;

    int user_max_m_tile; /* 0 = auto */
    int user_max_n_tile; /* 0 = auto */
    ozaki_dual_b_mode_t dual_b_mode;
    int dual_b_split_variant; /* 0 = pull, 1 = push, 2 = fused dual-write */
    int extra_flags;     /* -1 = auto from env */
    int verbose_printed; /* dedup key for OZAKI_VERBOSE=1 */
    int last_v_m, last_v_n, last_v_k, last_v_s;
    int last_v_mc, last_v_nc, last_v_kc, last_v_ml3, last_v_flags, last_v_crt, last_v_db;

    /* Persistent dual-socket helpers (initialized only when num_sockets == 2) */
    s1_coord_t s1_coord;
    copy_pool_t copy0;
    copy_pool_t copy1;

    /* Layout and worker controls outlive any prepacked B handle. */
    uint16_t plan_controls[2];
    bool shared_b[2];
    bool compact_scratch[2];
    bool prepacked_valid;
    bool prepacked_dual;
    int prepacked_K;
    int prepacked_N;
    int prepacked_s;
    int prepacked_kc;

    /* Persistent context-level workspace budget (0/0 = unconstrained Performance) */
    _Atomic int ws_budget_mode;
    _Atomic size_t ws_budget_max_bytes;

    /* Lazily-allocated complex ZGEMM 2M/4M NUMA workspace (owned by ozaki_zgemm.c) */
    void *z2m_state;
    void (*z2m_destroy_fn)(void *);
    size_t (*z2m_bytes_fn)(const void *);
    size_t (*z2m_alloc_bytes_fn)(const void *);
};

static int ensure_plan_ex(ozaki_blas_ctx_t *ctx, int socket, bool shared, bool compact,
                          int req_m, int req_n, int req_k, int req_s,
                          int *out_recreated) {
    ozaki_amx_plan_t **pplan = socket ? &ctx->plan1 : &ctx->plan0;
    int *p_max_m = socket ? &ctx->plan1_max_m : &ctx->plan0_max_m;
    int *p_max_n = socket ? &ctx->plan1_max_n : &ctx->plan0_max_n;
    int *p_max_k = socket ? &ctx->plan1_max_k : &ctx->plan0_max_k;
    int *p_max_s = socket ? &ctx->plan1_max_s : &ctx->plan0_max_s;
    int nt = socket ? ctx->nt1 : ctx->nt0;
    const int *cpus = socket ? ctx->cpus1 : ctx->cpus0;
    int mp = round_up_i(req_m < 32 ? 32 : req_m, 32);
    int np = round_up_i(req_n < 32 ? 32 : req_n, 32);
    int kp = round_up_i(req_k < 64 ? 64 : req_k, 64);
    int sp = (req_s < 2) ? 16 : req_s;
    if (sp > OZAKI_MAX_MODULI) sp = OZAKI_MAX_MODULI;

    /* Disjoint single-plan callers can replace their own socket's layout
     * independently. No persistent pointer connects the two plans. */
    bool compatible = (ctx->shared_b[socket] == shared) &&
                      (compact || !ctx->compact_scratch[socket]) &&
                      (ctx->plan_controls[socket] == fp_controls());
    if (*pplan != NULL && compatible &&
        mp <= *p_max_m && np <= *p_max_n && kp <= *p_max_k && sp <= *p_max_s) {
        if (out_recreated) *out_recreated = 0;
        return 0;
    }

    int new_m = (*p_max_m > mp) ? *p_max_m : mp;
    int new_n = (*p_max_n > np) ? *p_max_n : np;
    int new_k = (*p_max_k > kp) ? *p_max_k : kp;
    int new_s = (*p_max_s > sp) ? *p_max_s : sp;

    /* Guard against combining huge-K / tall-M / wide-N / high-s from distinct
     * paths into an oversized union when already recreating a plan. */
    const __uint128_t max_pack_budget = (__uint128_t)12ULL << 30;
    __uint128_t req_pack = (__uint128_t)sp * (((__uint128_t)mp + (__uint128_t)np) * (__uint128_t)kp +
                                              (__uint128_t)mp * (__uint128_t)np);
    __uint128_t est_pack = (__uint128_t)new_s * (((__uint128_t)new_m + (__uint128_t)new_n) * (__uint128_t)new_k +
                                                 (__uint128_t)new_m * (__uint128_t)new_n);
    bool cross_inflate = (*pplan != NULL) &&
        ((mp < *p_max_m && np > *p_max_n) ||
         (np < *p_max_n && mp > *p_max_m) ||
         (kp > *p_max_k && (mp < *p_max_m || np < *p_max_n)) ||
         (new_s > sp && (mp > *p_max_m || np > *p_max_n || kp > *p_max_k))) &&
        est_pack > ((__uint128_t)2ULL << 30) &&
        est_pack > req_pack + (req_pack >> 2);
    if (est_pack > max_pack_budget || cross_inflate || !compatible) {
        new_s = sp;
        new_m = mp;
        new_n = np;
        new_k = kp;
    }

    if (*pplan) {
        ozaki_amx_plan_destroy(*pplan);
        *pplan = NULL;
        *p_max_m = *p_max_n = *p_max_k = *p_max_s = 0;
    }

    ctx->shared_b[socket] = false;
    ctx->compact_scratch[socket] = false;
    ozaki_amx_plan_t *np_plan = ozaki_amx_plan_create_ex(
        nt, cpus, new_m, new_n, new_k, new_s, shared ? socket : -1, compact ? 1 : 0);
    if (!np_plan) return -1;

    *pplan = np_plan;
    ctx->plan_controls[socket] = fp_controls();
    ctx->shared_b[socket] = shared;
    ctx->compact_scratch[socket] = compact;
    *p_max_m = new_m;
    *p_max_n = new_n;
    *p_max_k = new_k;
    *p_max_s = new_s;
    if (out_recreated) *out_recreated = 1;
    return 0;
}

static int ensure_single_plan(ozaki_blas_ctx_t *ctx, int socket, int m, int n, int k, int s,
                              int *recreated) {
    return ensure_plan_ex(ctx, socket, false, false, m, n, k, s, recreated);
}

static bool plan_needs_recreate(const ozaki_blas_ctx_t *ctx, int socket, bool shared, bool compact,
                                int req_m, int req_n, int req_k, int req_s) {
    ozaki_amx_plan_t *plan = socket ? ctx->plan1 : ctx->plan0;
    int max_m = socket ? ctx->plan1_max_m : ctx->plan0_max_m;
    int max_n = socket ? ctx->plan1_max_n : ctx->plan0_max_n;
    int max_k = socket ? ctx->plan1_max_k : ctx->plan0_max_k;
    int max_s = socket ? ctx->plan1_max_s : ctx->plan0_max_s;
    int mp = round_up_i(req_m < 32 ? 32 : req_m, 32);
    int np = round_up_i(req_n < 32 ? 32 : req_n, 32);
    int kp = round_up_i(req_k < 64 ? 64 : req_k, 64);
    int sp = (req_s < 2) ? 16 : req_s;
    if (sp > OZAKI_MAX_MODULI) sp = OZAKI_MAX_MODULI;
    return !plan || ctx->shared_b[socket] != shared ||
           (!compact && ctx->compact_scratch[socket]) ||
           ctx->plan_controls[socket] != fp_controls() ||
           mp > max_m || np > max_n || kp > max_k || sp > max_s;
}

typedef struct {
    ozaki_blas_ctx_t *ctx;
    bool shared;
    bool compact;
    int req_m, req_n, req_k, req_s;
    int recreated;
    int rc;
} s1_ensure_plan_args_t;

static void s1_ensure_plan_thunk(void *raw) {
    s1_ensure_plan_args_t *a = (s1_ensure_plan_args_t *)raw;
    a->rc = ensure_plan_ex(a->ctx, 1, a->shared, a->compact, a->req_m, a->req_n, a->req_k, a->req_s, &a->recreated);
}

static int ensure_dual_plans_ex(ozaki_blas_ctx_t *ctx, bool shared, bool compact,
                                int req_m0, int req_n0, int req_m1, int req_n1,
                                int req_k, int req_s, int *out_recreated) {
    bool need0 = plan_needs_recreate(ctx, 0, shared, compact, req_m0, req_n0, req_k, req_s);
    bool need1 = plan_needs_recreate(ctx, 1, shared, compact, req_m1, req_n1, req_k, req_s);
    int r0 = 0, r1 = 0;
    if (need0 && need1 && !shared && ctx->s1_coord.alive && fp_controls() == ctx->s1_coord.controls) {
        s1_ensure_plan_args_t a1 = {ctx, shared, compact, req_m1, req_n1, req_k, req_s, 0, 0};
        s1_coord_launch(&ctx->s1_coord, s1_ensure_plan_thunk, &a1);
        int rc0 = ensure_plan_ex(ctx, 0, shared, compact, req_m0, req_n0, req_k, req_s, &r0);
        s1_coord_wait(&ctx->s1_coord);
        r1 = a1.recreated;
        if (out_recreated) *out_recreated = (r0 || r1);
        return (rc0 != 0 || a1.rc != 0) ? -1 : 0;
    }
    int rc = 0;
    if (need0) rc = ensure_plan_ex(ctx, 0, shared, compact, req_m0, req_n0, req_k, req_s, &r0);
    if (!rc && need1) rc = ensure_plan_ex(ctx, 1, shared, compact, req_m1, req_n1, req_k, req_s, &r1);
    if (out_recreated) *out_recreated = (r0 || r1);
    return rc;
}

static int ensure_dual_plans(ozaki_blas_ctx_t *ctx, bool shared,
                             int req_m0, int req_n0, int req_m1, int req_n1,
                             int req_k, int req_s, int *out_recreated) {
    return ensure_dual_plans_ex(ctx, shared, false, req_m0, req_n0, req_m1, req_n1,
                                req_k, req_s, out_recreated);
}

static ozaki_dual_b_mode_t default_dual_b_mode_from_env(int *out_split_variant) {
    if (out_split_variant) *out_split_variant = 2;
    const char *v = getenv("OZAKI_DUAL_B_MODE");
    if (v && *v) {
        if (strcmp(v, "dup") == 0 || strcmp(v, "DUP") == 0 || strcmp(v, "1") == 0) {
            if (out_split_variant) *out_split_variant = 0;
            return OZAKI_DUAL_B_DUP;
        }
        if (strcmp(v, "split_fused") == 0 || strcmp(v, "SPLIT_FUSED") == 0 || strcmp(v, "fused") == 0) {
            if (out_split_variant) *out_split_variant = 2;
            return OZAKI_DUAL_B_SPLIT;
        }
        if (strcmp(v, "split_push") == 0 || strcmp(v, "SPLIT_PUSH") == 0 || strcmp(v, "push") == 0) {
            if (out_split_variant) *out_split_variant = 1;
            return OZAKI_DUAL_B_SPLIT;
        }
        if (strcmp(v, "split") == 0 || strcmp(v, "SPLIT") == 0 || strcmp(v, "0") == 0) {
            if (out_split_variant) *out_split_variant = 0;
            return OZAKI_DUAL_B_SPLIT;
        }
    }
    int has_dup = 0;
    if (ozaki_parse_env_int("OZAKI_DUAL_B_DUP", 0, &has_dup) != 0 && has_dup) {
        if (out_split_variant) *out_split_variant = 0;
        return OZAKI_DUAL_B_DUP;
    }
    int has_sp = 0;
    if (ozaki_parse_env_int("OZAKI_DUAL_B_SPLIT", 0, &has_sp) != 0 && has_sp) {
        if (out_split_variant) *out_split_variant = 0;
        return OZAKI_DUAL_B_SPLIT;
    }
    /* Default: Fused Dual-Write Split-N EncB (split_fused) */
    if (out_split_variant) *out_split_variant = 2;
    return OZAKI_DUAL_B_SPLIT;
}

ozaki_blas_ctx_t *ozaki_blas_ctx_create_explicit(int nt0, const int *cpus0,
                                                 int nt1, const int *cpus1,
                                                 int max_m, int max_n, int max_k, int max_s) {
    if (nt0 < 1 || !cpus0 || max_m > INT32_MAX - 65536 ||
        max_n > INT32_MAX - 65536 || max_k > INT32_MAX - 65536) return NULL;
    if (nt0 > OZAKI_MAX_CPUS_PER_SOCK) nt0 = OZAKI_MAX_CPUS_PER_SOCK;
    if (nt1 < 0) nt1 = 0;
    if (nt1 > OZAKI_MAX_CPUS_PER_SOCK) nt1 = OZAKI_MAX_CPUS_PER_SOCK;
    if (nt1 > 0 && !cpus1) return NULL;
    if (max_s <= 0) max_s = 16;
    if (max_s > OZAKI_MAX_MODULI) max_s = OZAKI_MAX_MODULI;

    if (ozaki_amx_request_perm() != 0) return NULL;

    ozaki_blas_ctx_t *ctx = (ozaki_blas_ctx_t *)calloc(1, sizeof(ozaki_blas_ctx_t));
    if (!ctx) return NULL;

    pthread_mutex_init(&ctx->lock, NULL);
    pthread_cond_init(&ctx->idle, NULL);
    ctx->owner_pid = getpid();
    ctx->num_sockets = (nt1 > 0) ? 2 : 1;
    ctx->nt0 = nt0;
    ctx->nt1 = nt1;
    memcpy(ctx->cpus0, cpus0, (size_t)nt0 * sizeof(int));
    if (nt1 > 0) {
        memcpy(ctx->cpus1, cpus1, (size_t)nt1 * sizeof(int));
    }
    ctx->default_max_s = max_s;
    ctx->dual_b_mode = default_dual_b_mode_from_env(&ctx->dual_b_split_variant);
    ctx->extra_flags = -1;
    ozaki_amx_set_l2_bytes(g_ozaki_l2_bytes);

    int has_mt = 0;
    int env_tile = ozaki_parse_env_int("OZAKI_MAX_TILE", 0, &has_mt);
    if (has_mt && env_tile > 0) {
        int cap = normalize_tile_cap(env_tile);
        ctx->user_max_m_tile = cap;
        ctx->user_max_n_tile = cap;
    }

    if (ctx->num_sockets == 2) {
        int ncopy0 = resolve_env_copy_threads(nt0);
        int ncopy1 = resolve_env_copy_threads(nt1);
        if (s1_coord_init(&ctx->s1_coord, ctx->cpus1[0]) != 0 ||
            copy_pool_init(&ctx->copy0, ncopy0, ctx->cpus0) != 0 ||
            copy_pool_init(&ctx->copy1, ncopy1, ctx->cpus1) != 0) {
            ozaki_blas_ctx_destroy(ctx);
            return NULL;
        }
    }

    if (max_m > 0 && max_n > 0 && max_k > 0) {
        int m0_hint = (ctx->num_sockets == 2) ? ((max_m + 1) / 2) : max_m;
        int m1_hint = (ctx->num_sockets == 2) ? (max_m - m0_hint) : 0;
        if (m0_hint < 32) m0_hint = 32;
        if (ctx->num_sockets == 2 && m1_hint < 32) m1_hint = 32;
        int rc_init = (ctx->num_sockets == 2)
            ? ensure_dual_plans(ctx, false, m0_hint, max_n, m1_hint, max_n, max_k, max_s, NULL)
            : ensure_single_plan(ctx, 0, m0_hint, max_n, max_k, max_s, NULL);
        if (rc_init != 0) {
            ozaki_blas_ctx_destroy(ctx);
            return NULL;
        }
    }

    return ctx;
}

ozaki_blas_ctx_t *ozaki_blas_ctx_create(int nthreads, ozaki_numa_mode_t numa_mode,
                                        int max_m, int max_n, int max_k, int max_s) {
    ozaki_numa_topo_ex_t topo;
    if (ozaki_numa_detect_topology_ex_internal(&topo) != 0) return NULL;

    int req_nt = nthreads;
    if (req_nt <= 0) {
        int p = 0;
        req_nt = ozaki_parse_env_int("OZAKI_THREADS", 0, &p);
        if (!p || req_nt <= 0) req_nt = ozaki_parse_env_int("MKL_NUM_THREADS", 0, &p);
        if (!p || req_nt <= 0) req_nt = ozaki_parse_env_int("OMP_NUM_THREADS", 0, &p);
        if (!p || req_nt <= 0) req_nt = topo.total_cpus;
    }
    return ozaki_ctx_from_topology_ex(&topo, req_nt, numa_mode, max_m, max_n, max_k, max_s);
}

static void release_real_plans(ozaki_blas_ctx_t *ctx) {
    ozaki_amx_plan_destroy(ctx->plan0);
    ozaki_amx_plan_destroy(ctx->plan1);
    ctx->plan0 = ctx->plan1 = NULL;
    ctx->shared_b[0] = ctx->shared_b[1] = false;
    ctx->compact_scratch[0] = ctx->compact_scratch[1] = false;
    ctx->plan0_max_m = ctx->plan0_max_n = ctx->plan0_max_k = ctx->plan0_max_s = 0;
    ctx->plan1_max_m = ctx->plan1_max_n = ctx->plan1_max_k = ctx->plan1_max_s = 0;
    ctx->prepacked_valid = ctx->prepacked_dual = 0;
    ctx->prepacked_K = ctx->prepacked_N = ctx->prepacked_s = ctx->prepacked_kc = 0;
}

static void release_z2m_state(ozaki_blas_ctx_t *ctx) {
    if (ctx->z2m_state && ctx->z2m_destroy_fn) {
        ctx->z2m_destroy_fn(ctx->z2m_state);
        ctx->z2m_state = NULL;
        ctx->z2m_destroy_fn = NULL;
        ctx->z2m_bytes_fn = NULL;
        ctx->z2m_alloc_bytes_fn = NULL;
    }
}

static void release_workspace(ozaki_blas_ctx_t *ctx) {
    release_real_plans(ctx);
    release_z2m_state(ctx);
}

/* The optional hybrid DSO unregisters before unload. Keep the callback
 * pinned while it runs, including when trim races with dlclose. */
static pthread_mutex_t g_aux_mu = PTHREAD_MUTEX_INITIALIZER;
static void (*g_extra_trim_hook)(void);
static size_t (*g_extra_bytes_hook)(void);
static _Thread_local ozaki_blas_ctx_t *solver_ctx;
static _Thread_local size_t last_required;

static void aux_after_fork(void) {
    g_aux_mu = (pthread_mutex_t)PTHREAD_MUTEX_INITIALIZER;
    solver_ctx = NULL;
    last_required = 0;
}

__attribute__((constructor)) static void aux_init(void) {
    (void)pthread_atfork(NULL, NULL, aux_after_fork);
}

void ozaki_blas_set_extra_trim_hook(void (*trim)(void), size_t (*bytes)(void)) {
    pthread_mutex_lock(&g_aux_mu);
    g_extra_trim_hook = trim;
    g_extra_bytes_hook = bytes;
    pthread_mutex_unlock(&g_aux_mu);
}

static size_t bf16_bytes(void) {
    pthread_mutex_lock(&g_aux_mu);
    size_t bytes = g_extra_bytes_hook ? g_extra_bytes_hook() : 0;
    pthread_mutex_unlock(&g_aux_mu);
    return bytes;
}

static void trim_aux(void) {
    ozaki_avx512_trim_workspace();
    pthread_mutex_lock(&g_aux_mu);
    if (g_extra_trim_hook) g_extra_trim_hook();
    pthread_mutex_unlock(&g_aux_mu);
}

size_t ozaki_workspace_last_required_bytes(void) { return last_required; }
void ozaki_workspace_note_required_internal(size_t n) { last_required = n; }

int ozaki_blas_ctx_controls_match_internal(const ozaki_blas_ctx_t *ctx) {
    const unsigned fp = fp_controls();
    /* Z tables originate on plan 0 and may outlive both real plans.
     * Prepacked B must keep its rounding mode even on a single thread. */
    return (!ctx->s1_coord.alive || ctx->s1_coord.controls == fp) &&
           ((!ctx->plan0 && !ctx->z2m_state) || ctx->plan_controls[0] == fp) &&
           (!ctx->plan1 || ctx->plan_controls[1] == fp);
}

/* Each independent GEMM pins its socket while the mutex is dropped.
 * All operations that may resize either pool wait for both pins. */
static void ctx_lock_for(ozaki_blas_ctx_t *ctx, int socket) {
    pthread_mutex_lock(&ctx->lock);
    while ((ctx->solver_active && solver_ctx != ctx) ||
           (socket != 1 && ctx->sock_busy[0]) || (socket != 0 && ctx->sock_busy[1]))
        pthread_cond_wait(&ctx->idle, &ctx->lock);
}
static void ctx_lock(ozaki_blas_ctx_t *ctx) { ctx_lock_for(ctx, -1); }

/* An interrupted replacement can leave a half-freed pointer in the child.
 * Discard busy snapshots, including when the first child action is destroy. */
static void ctx_discard_inherited(ozaki_blas_ctx_t *ctx) {
    if (pthread_mutex_trylock(&ctx->lock) == 0) {
        release_workspace(ctx);
        pthread_mutex_unlock(&ctx->lock);
    } else {
        ctx->plan0 = ctx->plan1 = NULL;
        ctx->z2m_state = NULL;
        release_real_plans(ctx);
    }
}

/* Recreate worker pools in the child without joining parent threads. */
static int ctx_recover_after_fork(ozaki_blas_ctx_t *ctx) {
    if (!ctx) return -1;
    pid_t cur_pid = getpid();
    /* A negative PID claims initialization. A fork during recovery
     * inherits a different PID, so no child ever waits on a dead owner. */
    for (;;) {
        pid_t owner = atomic_load_explicit(&ctx->owner_pid, memory_order_acquire);
        if (owner == cur_pid) return 0;
        if (owner == -cur_pid) { sched_yield(); continue; }
        if (atomic_compare_exchange_weak(&ctx->owner_pid, &owner, -cur_pid)) break;
    }
    ctx_discard_inherited(ctx);
    ctx->lock = (pthread_mutex_t)PTHREAD_MUTEX_INITIALIZER;
    ctx->idle = (pthread_cond_t)PTHREAD_COND_INITIALIZER;
    ctx->sock_busy[0] = ctx->sock_busy[1] = 0;
    ctx->solver_active = false;
    ctx->solver_limit = ctx->solver_aux = ctx->solver_denied = 0;
    memset(&ctx->s1_coord, 0, sizeof(ctx->s1_coord));
    memset(&ctx->copy0, 0, sizeof(ctx->copy0));
    memset(&ctx->copy1, 0, sizeof(ctx->copy1));

    if (ctx->num_sockets == 2) {
        int ncopy0 = resolve_env_copy_threads(ctx->nt0);
        int ncopy1 = resolve_env_copy_threads(ctx->nt1);
        if (s1_coord_init(&ctx->s1_coord, ctx->cpus1[0]) != 0 ||
            copy_pool_init(&ctx->copy0, ncopy0, ctx->cpus0) != 0 ||
            copy_pool_init(&ctx->copy1, ncopy1, ctx->cpus1) != 0) {
            copy_pool_destroy(&ctx->copy1);
            copy_pool_destroy(&ctx->copy0);
            s1_coord_destroy(&ctx->s1_coord);
            memset(&ctx->s1_coord, 0, sizeof(ctx->s1_coord));
            memset(&ctx->copy0, 0, sizeof(ctx->copy0));
            memset(&ctx->copy1, 0, sizeof(ctx->copy1));
            ctx->owner_pid = 0;
            return -1;
        }
    }
    ctx->owner_pid = cur_pid;
    return 0;
}

void ozaki_blas_ctx_destroy(ozaki_blas_ctx_t *ctx) {
    if (!ctx) return;
    int same_pid = (ctx->owner_pid == getpid());
    if (same_pid) {
        s1_coord_destroy(&ctx->s1_coord);
        copy_pool_destroy(&ctx->copy0);
        copy_pool_destroy(&ctx->copy1);
        release_workspace(ctx);
        pthread_cond_destroy(&ctx->idle);
        pthread_mutex_destroy(&ctx->lock);
    } else {
        ctx_discard_inherited(ctx);
    }
    free(ctx);
}

void ozaki_blas_ctx_trim(ozaki_blas_ctx_t *ctx) {
    if (!ctx) return;
    if (ctx_recover_after_fork(ctx) != 0) return;
    ctx_lock(ctx);
    release_workspace(ctx);
    pthread_mutex_unlock(&ctx->lock);
    trim_aux();
}

void ozaki_blas_ctx_set_tile_cap(ozaki_blas_ctx_t *ctx, int max_m_tile, int max_n_tile) {
    if (!ctx) return;
    if (ctx_recover_after_fork(ctx) != 0) return;
    ctx_lock(ctx);
    int m = normalize_tile_cap(max_m_tile);
    int n = normalize_tile_cap(max_n_tile);
    /* M is partitioned, N replicated. Only a tighter explicit cap
     * releases high-water plans. Repeated settings reuse the pool. */
    bool shrink_m = m && (!ctx->user_max_m_tile || m < ctx->user_max_m_tile);
    bool shrink_n = n && (!ctx->user_max_n_tile || n < ctx->user_max_n_tile);
    if ((ctx->z2m_state && (shrink_m || shrink_n)) ||
        (shrink_m && (int64_t)ctx->plan0_max_m + ctx->plan1_max_m > m) ||
        (shrink_n && (ctx->plan0_max_n > n || ctx->plan1_max_n > n)))
        release_workspace(ctx);
    ctx->user_max_m_tile = m;
    ctx->user_max_n_tile = n;
    ctx->prepacked_valid = 0;
    pthread_mutex_unlock(&ctx->lock);
}

void ozaki_blas_ctx_set_dual_b_mode(ozaki_blas_ctx_t *ctx, ozaki_dual_b_mode_t mode) {
    if (!ctx) return;
    if (ctx_recover_after_fork(ctx) != 0) return;
    ctx_lock(ctx);
    ctx->dual_b_mode = mode;
    ctx->dual_b_split_variant = (mode == OZAKI_DUAL_B_SPLIT) ? 2 : 0;
    pthread_mutex_unlock(&ctx->lock);
}

void ozaki_blas_ctx_set_extra_flags(ozaki_blas_ctx_t *ctx, int extra_flags) {
    if (!ctx) return;
    if (ctx_recover_after_fork(ctx) != 0) return;
    ctx_lock(ctx);
    ctx->extra_flags = extra_flags;
    pthread_mutex_unlock(&ctx->lock);
}

int ozaki_blas_ctx_num_threads(const ozaki_blas_ctx_t *ctx) {
    return ctx ? (ctx->nt0 + ctx->nt1) : 0;
}

int ozaki_blas_ctx_num_sockets(const ozaki_blas_ctx_t *ctx) {
    return ctx ? ctx->num_sockets : 0;
}

int ozaki_blas_ctx_threads_sock0(const ozaki_blas_ctx_t *ctx) {
    return ctx ? ctx->nt0 : 0;
}

int ozaki_blas_ctx_threads_sock1(const ozaki_blas_ctx_t *ctx) {
    return ctx ? ctx->nt1 : 0;
}

size_t ozaki_blas_ctx_workspace_bytes(const ozaki_blas_ctx_t *ctx) {
    if (!ctx || ctx->owner_pid != getpid()) return 0u;
    ozaki_blas_ctx_t *mctx = (ozaki_blas_ctx_t *)ctx;
    ctx_lock(mctx);
    size_t b = 0u;
    if (ctx->plan0) b += ozaki_amx_plan_workspace_bytes(ctx->plan0);
    if (ctx->plan1) b += ozaki_amx_plan_workspace_bytes(ctx->plan1);
    if (ctx->z2m_state && ctx->z2m_bytes_fn) {
        b += ctx->z2m_bytes_fn(ctx->z2m_state);
    }
    pthread_mutex_unlock(&mctx->lock);
    return b;
}
