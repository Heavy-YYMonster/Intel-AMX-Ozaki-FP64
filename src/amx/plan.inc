#define OZAKI_MAX_WORKERS 256

_Static_assert(offsetof(amx_pf_args_t, c_next) == 56, "pf c_next offset");
_Static_assert(offsetof(amx_pf_args_t, pf_l2) == 64, "pf l2 offset");
_Static_assert(offsetof(amx_pf_args_t, pf_l2_stride) == 72, "pf l2 stride offset");
_Static_assert(offsetof(amx_mod_pipe_args_t, ap) == 0, "mod ap offset");
_Static_assert(offsetof(amx_mod_pipe_args_t, slice_idx) == 88, "mod slice_idx offset");
_Static_assert(offsetof(amx_mod_pipe_args_t, use_nt_u8) == 96, "mod use_nt_u8 offset");
_Static_assert(offsetof(amx_mod_pipe_args_t, c_next) == 104, "mod c_next offset");
_Static_assert(offsetof(amx_mod_pipe_args_t, pf_l2) == 112, "mod pf_l2 offset");
_Static_assert(offsetof(amx_crt_pipe_args_t, ap) == 0, "crt ap offset");
_Static_assert(offsetof(amx_crt_pipe_args_t, crt_rem_base) == 56, "crt rem offset");
_Static_assert(offsetof(amx_crt_pipe_args_t, crt_use_nt_store) == 144, "crt nt offset");
_Static_assert(offsetof(amx_row_pf_args_t, n_sub) == 56, "row pf n_sub offset");
_Static_assert(offsetof(amx_row_pf_args_t, pf_l2_steps) == 104, "row pf steps offset");
_Static_assert(sizeof(amx_row_pf_args_t) == 112, "row pf size");
_Static_assert(offsetof(amx_row_mod_args_t, prev_c_in) == 80, "row mod prev_c_in offset");
_Static_assert(offsetof(amx_row_mod_args_t, reduce_last) == 144, "row mod reduce_last offset");
_Static_assert(offsetof(amx_row_mod_args_t, pf_l2_steps) == 176, "row mod steps offset");
_Static_assert(sizeof(amx_row_mod_args_t) == 184, "row mod size");
_Static_assert(offsetof(amx_row_pf_ab_args_t, pf_b_l2) == 112, "row pf_ab pf_b_l2 offset");
_Static_assert(offsetof(amx_row_pf_ab_args_t, pf_b_stride) == 120, "row pf_ab pf_b_stride offset");
_Static_assert(offsetof(amx_row_pf_ab_args_t, pf_b_steps) == 128, "row pf_ab pf_b_steps offset");
_Static_assert(offsetof(amx_row_pf_ab_args_t, pf_b_ahead_k) == 136, "row pf_ab pf_b_ahead_k offset");
_Static_assert(sizeof(amx_row_pf_ab_args_t) == 144, "row pf_ab size");
_Static_assert(offsetof(ifma_crt_tile1024_args_t, tile_rem_base) == 0, "ifma_crt tile_rem_base offset");
_Static_assert(offsetof(ifma_crt_tile1024_args_t, s) == 64, "ifma_crt s offset");
_Static_assert(offsetof(ifma_crt_tile1024_args_t, use_nt) == 96, "ifma_crt use_nt offset");
_Static_assert(offsetof(ifma_crt_tile1024_args_t, beta) == 112, "ifma_crt beta offset");
_Static_assert(sizeof(ifma_crt_tile1024_args_t) == 120, "ifma_crt size");

typedef struct {
    _Atomic int count;
    _Atomic int sense;
    int nthreads;
} ozaki_spin_bar_t;

static inline void ozaki_spin_bar_init(ozaki_spin_bar_t *b, int nthreads) {
    atomic_init(&b->count, nthreads);
    atomic_init(&b->sense, 0);
    b->nthreads = nthreads;
}

static inline void ozaki_spin_bar_wait(ozaki_spin_bar_t *b, int *local_sense) {
    if (b->nthreads <= 1) return;
    int my_sense = !(*local_sense);
    *local_sense = my_sense;
    if (atomic_fetch_sub_explicit(&b->count, 1, memory_order_acq_rel) == 1) {
        atomic_store_explicit(&b->count, b->nthreads, memory_order_relaxed);
        atomic_store_explicit(&b->sense, my_sense, memory_order_release);
    } else {
        while (atomic_load_explicit(&b->sense, memory_order_acquire) != my_sense) {
            _mm_pause();
        }
    }
}

typedef struct __attribute__((aligned(64))) {
    uint8_t palette_id;
    uint8_t start_row;
    uint8_t reserved_0[14];
    uint16_t colsb[16];
    uint8_t rows[16];
} ozaki_tilecfg_t;

typedef struct __attribute__((aligned(64))) {
    int32_t *c_i32_local;       /* max 1024 x 512 int32 = 2 MiB (L2 colored + L1d offset) */
    double (*b_blk_buf)[72];    /* [64][72] L1/L2 de-aliased staging for K-strip EncPack (36 KiB, 576B/row) */
    int32_t tile32[32][32] __attribute__((aligned(64))); /* 4 KiB L1d staging */
} ozaki_worker_scratch_t;

typedef void (*ozaki_task_fn_t)(struct ozaki_amx_plan *plan, int tid, void *ctx);

typedef struct {
    pthread_t thread;
    struct ozaki_amx_plan *plan;
    int tid;
    int cpu_id;
    int bar_sense;
    pthread_cond_t cv_start;
    int cv_init;
    uint64_t wake_gen;
    int logical_tid;
    ozaki_worker_scratch_t scratch;
} ozaki_worker_t;

struct ozaki_amx_plan {
    int nthreads;
    int active_start_tid;
    int active_nthreads;
    int home_node;
    pid_t owner_pid;
    int max_batch;
    int max_m;
    int max_n;
    int max_k;
    int max_s;

    size_t a_pack_bytes;
    size_t b_pack_bytes;
    size_t last_a_slice_stride;
    size_t last_b_slice_stride;
    size_t mu_bytes;
    size_t nu_bytes;
    size_t row_fast_bytes;
    size_t col_fast_bytes;
    size_t workspace_bytes;
    int last_prepacked_s;

    int8_t *a_pack;      /* [max_batch][max_s][kc-slab or flat] */
    int8_t *b_pack;      /* [max_batch][max_s][kc-slab or flat] */
    uint8_t *c_rem_global;
    size_t c_rem_global_bytes;
    int32_t *mu;         /* [max_batch][Mp] */
    int32_t *nu;         /* [max_batch][Np] */
    uint8_t *row_fast;   /* [max_m] */
    uint8_t *col_fast;   /* [max_n] */

    /* Consume-once normalized row/col caches from single-pass s=0 ScanAB */
    double *scan_amax_a; /* [max_m] */
    double *scan_log2_a; /* [max_m] */
    double *scan_amax_b; /* [scan_cols(max_n, max_k)] */
    double *scan_log2_b; /* [scan_cols(max_n, max_k)] */
    const double *scan_a_ptr;
    int scan_a_rows, scan_a_k, scan_a_ld;
    ozaki_trans_t scan_a_trans;
    int scan_a_valid;
    const double *scan_b_ptr;
    int scan_b_n, scan_b_k, scan_b_ld, scan_b_start, scan_b_end;
    ozaki_trans_t scan_b_trans;
    int scan_b_valid;

    ozaki_amx_moduli_t tables[OZAKI_MAX_MODULI + 1];
    int32_t radix13[257][5];
    int tables_ready[OZAKI_MAX_MODULI + 1];

    /* Persistent worker pool (dynamically sized to nthreads; per-worker cv_start) */
    ozaki_worker_t *workers;
    int workers_cap;
    ozaki_spin_bar_t sbar;
    pthread_mutex_t mutex;
    pthread_cond_t cv_done;
    int sync_init;
    int stop;
    int active_done;
    int active_expected;
    ozaki_task_fn_t current_fn;
    void *current_ctx;
    _Atomic size_t next_item;
    _Atomic int err_flag;
    uint32_t i32_local_max_tiles;
    uint8_t *i32_slab;
    size_t allocated_bytes;
    size_t worker_scratch_bytes;
};

static inline int plan_active_nthreads(const ozaki_amx_plan_t *plan) {
    int nt = plan->active_nthreads;
    return (nt > 0 && nt <= plan->nthreads) ? nt : plan->nthreads;
}

static inline int plan_active_start_tid(const ozaki_amx_plan_t *plan) {
    int st = plan->active_start_tid;
    return (st >= 0 && st < plan->nthreads) ? st : 0;
}

static inline ozaki_worker_t *plan_active_worker(ozaki_amx_plan_t *plan, int logical_tid) {
    return &plan->workers[plan->active_start_tid + logical_tid];
}

static size_t round_up_sz(size_t x, size_t align) {
    return ((x + align - 1u) / align) * align;
}

int ozaki_amx_request_perm(void) {
    static _Atomic int perm_ok = 0;
    if (atomic_load_explicit(&perm_ok, memory_order_acquire)) {
        return 0;
    }
    long rc = syscall(SYS_arch_prctl, ARCH_REQ_XCOMP_PERM, XFEATURE_XTILEDATA);
    if (rc == 0) {
        atomic_store_explicit(&perm_ok, 1, memory_order_release);
        return 0;
    }
    return -1;
}

int ozaki_amx_pin_cpu(int cpu_id) {
    if (cpu_id < 0) return -1;
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(cpu_id, &set);
    return pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
}

ozaki_amx_config_t ozaki_amx_default_config(void) {
    ozaki_amx_config_t cfg;
    cfg.mc = 512;
    cfg.nc = 512;
    cfg.kc = 1024;
    cfg.stream_b = 1;
    return cfg;
}

static ozaki_amx_config_t auto_select_cfg(int Mp, int Np, int Kp, int nthreads, int *out_crt_mode) {
    (void)Kp;
    ozaki_amx_config_t cfg;
    cfg.mc = 512;
    cfg.nc = 512;
    cfg.kc = 1024;
    cfg.stream_b = 1;
    if (Mp < 3072) {
        while (nthreads > 1 && (Mp / cfg.mc) < nthreads && cfg.mc > 128) {
            cfg.mc /= 2;
        }
        if (Np <= 2048 && cfg.nc > 256) {
            cfg.nc = 256;
        }
    }
    if (out_crt_mode) *out_crt_mode = 0;
    return cfg;
}

static void init_tilecfg_16x64(ozaki_tilecfg_t *cfg) {
    memset(cfg, 0, sizeof(*cfg));
    cfg->palette_id = 1;
    for (int t = 0; t < 8; ++t) {
        cfg->rows[t] = 16;
        cfg->colsb[t] = 64;
    }
}

static const ozaki_amx_moduli_t *plan_get_table(ozaki_amx_plan_t *plan, int s) {
    if (s < 2 || s > OZAKI_MAX_MODULI) return NULL;
    if (!plan->tables_ready[s]) {
        if (ozaki_amx_init_moduli(s, &plan->tables[s]) != 0) return NULL;
        plan->tables_ready[s] = 1;
    }
    return &plan->tables[s];
}

static void *worker_thread_main(void *arg) {
    ozaki_worker_t *w = (ozaki_worker_t *)arg;
    ozaki_amx_plan_t *plan = w->plan;
    (void)ozaki_amx_pin_cpu(w->cpu_id);
    (void)ozaki_amx_request_perm();

    uint64_t seen_gen = 0;
    for (;;) {
        pthread_mutex_lock(&plan->mutex);
        while (!plan->stop && w->wake_gen == seen_gen) {
            pthread_cond_wait(&w->cv_start, &plan->mutex);
        }
        if (plan->stop) {
            pthread_mutex_unlock(&plan->mutex);
            break;
        }
        seen_gen = w->wake_gen;
        int my_tid = w->logical_tid;
        ozaki_task_fn_t fn = plan->current_fn;
        void *ctx = plan->current_ctx;
        pthread_mutex_unlock(&plan->mutex);

        w->bar_sense = 0;
        if (fn) {
            fn(plan, my_tid, ctx);
        }

        pthread_mutex_lock(&plan->mutex);
        plan->active_done++;
        if (plan->active_done == plan->active_expected) {
            pthread_cond_signal(&plan->cv_done);
        }
        pthread_mutex_unlock(&plan->mutex);
    }
    return NULL;
}

static void plan_run_parallel(ozaki_amx_plan_t *plan, ozaki_task_fn_t fn, void *ctx) {
    const int start_tid = plan_active_start_tid(plan);
    const int active_nt = plan_active_nthreads(plan);

    cpu_set_t prev_set;
    int had_aff = (pthread_getaffinity_np(pthread_self(), sizeof(prev_set), &prev_set) == 0);
    (void)ozaki_amx_pin_cpu(plan->workers[start_tid].cpu_id);

    atomic_store_explicit(&plan->next_item, 0, memory_order_relaxed);
    atomic_store_explicit(&plan->err_flag, 0, memory_order_relaxed);
    ozaki_spin_bar_init(&plan->sbar, active_nt);
    plan->workers[start_tid].bar_sense = 0;
    if (active_nt <= 1) {
        fn(plan, 0, ctx);
        if (had_aff) (void)pthread_setaffinity_np(pthread_self(), sizeof(prev_set), &prev_set);
        return;
    }

    const int wake_end = start_tid + active_nt;
    pthread_mutex_lock(&plan->mutex);
    plan->current_fn = fn;
    plan->current_ctx = ctx;
    plan->active_done = 0;
    plan->active_expected = active_nt - 1;
    for (int t = start_tid + 1; t < wake_end; ++t) {
        plan->workers[t].logical_tid = t - start_tid;
        plan->workers[t].wake_gen++;
        pthread_cond_signal(&plan->workers[t].cv_start);
    }
    pthread_mutex_unlock(&plan->mutex);

    fn(plan, 0, ctx);

    pthread_mutex_lock(&plan->mutex);
    while (plan->active_done < plan->active_expected) {
        pthread_cond_wait(&plan->cv_done, &plan->mutex);
    }
    pthread_mutex_unlock(&plan->mutex);

    if (had_aff) (void)pthread_setaffinity_np(pthread_self(), sizeof(prev_set), &prev_set);
}

static void *alloc_aligned64(size_t bytes) {
    if (bytes == 0) bytes = 64;
    size_t sz = round_up_sz(bytes, 64u);
    void *p = aligned_alloc(64u, sz);
    if (p) memset(p, 0, sz);
    return p;
}

enum {
    I32_STRIDE = 1024u * 512u * sizeof(int32_t) + 4096u,
    I32_COMPACT_STRIDE = 1024u * 256u * sizeof(int32_t) + 4096u,
    BBLK_BYTES = 64u * 72u * sizeof(double)
};

static _Atomic size_t g_amx_l2_kib = OZAKI_L2_BUDGET_KIB;

__attribute__((visibility("hidden")))
void ozaki_amx_set_l2_bytes(size_t l2_bytes) {
    size_t kib = l2_bytes >> 10;
    if (kib < 512u || kib > 16384u) kib = OZAKI_L2_BUDGET_KIB;
    atomic_store_explicit(&g_amx_l2_kib, kib, memory_order_relaxed);
}

__attribute__((visibility("hidden")))
size_t ozaki_amx_l2_kib(void) {
    return atomic_load_explicit(&g_amx_l2_kib, memory_order_relaxed);
}

/* NUMA IDs need not be dense. Restrict interleaving to online nodes
 * permitted by the caller's cpuset. No usable IDs means first touch. */
#ifdef __linux__
static unsigned long numa_list_mask(const char *p) {
    unsigned long mask = 0;
    while (*p) {
        while (*p == ' ' || *p == ',' || *p == '\t') ++p;
        if (!*p || *p == '\n') break;
        char *end;
        long a = strtol(p, &end, 10);
        if (end == p || a < 0) return 0;
        long b = a;
        if (*end == '-') {
            p = end + 1;
            b = strtol(p, &end, 10);
            if (end == p || b < a) return 0;
        }
        for (long n = a; n <= b && n < 64; ++n) mask |= 1UL << n;
        p = end;
    }
    return mask;
}
#endif

unsigned long ozaki_online_numa_mask(void) {
    unsigned long mask = 0;
#ifdef __linux__
    char line[512];
    FILE *fp = fopen("/sys/devices/system/node/online", "r");
    if (fp) {
        if (fgets(line, sizeof(line), fp)) mask = numa_list_mask(line);
        fclose(fp);
    }
    fp = fopen("/proc/thread-self/status", "r");
    if (fp) {
        while (fgets(line, sizeof(line), fp))
            if (!strncmp(line, "Mems_allowed_list:", 18)) {
                mask &= numa_list_mask(line + 18);
                break;
            }
        fclose(fp);
    }
#endif
    return mask;
}

static size_t huge_padding(size_t bytes) {
    return bytes < HUGE_BYTES ? 0 : round_up_sz(bytes, HUGE_BYTES) - bytes;
}

static void *alloc_aligned_huge_node_ex(size_t bytes, int home_node, size_t *allocated,
                                        bool zero, size_t *out_raw_sz) {
    if (out_raw_sz) *out_raw_sz = 0;
    if (bytes >= HUGE_BYTES) {
        if (bytes > SIZE_MAX - HUGE_BYTES) return NULL;
        size_t sz = bytes + huge_padding(bytes);
        void *p = aligned_alloc(HUGE_BYTES, sz);
        if (p) {
            if (allocated) *allocated += sz - bytes;
#ifdef MADV_HUGEPAGE
            (void)madvise(p, sz, MADV_HUGEPAGE);
#endif
#ifdef __linux__
            /* Pin workspace strictly to home NUMA node so AutoNUMA cannot migrate pages across UPI */
            if (home_node == INTERLEAVE_NODES) {
                unsigned long nmask = ozaki_online_numa_mask();
                if (nmask & (nmask - 1UL)) {
                    (void)syscall(SYS_mbind, p, sz, 3 /* MPOL_INTERLEAVE */, &nmask, 65UL, 0);
                } else if (nmask) {
                    (void)syscall(SYS_mbind, p, sz, 2 /* MPOL_BIND */, &nmask, 65UL, 2 /* MPOL_MF_MOVE */);
                }
            } else if (home_node >= 0 && home_node < 64) {
                unsigned long nmask = 1UL << (unsigned)home_node;
                (void)syscall(SYS_mbind, p, sz, 2 /*MPOL_BIND*/, &nmask, 65UL, 2 /*MPOL_MF_MOVE*/);
            }
#else
            (void)home_node;
#endif
            if (zero) memset(p, 0, sz);
            else if (out_raw_sz) *out_raw_sz = sz;
            return p;
        }
    }
    return alloc_aligned64(bytes);
}

static void *alloc_aligned_huge_node(size_t bytes, int home_node, size_t *allocated) {
    return alloc_aligned_huge_node_ex(bytes, home_node, allocated, true, NULL);
}

static void zero_chunk_nt(uint8_t *p, size_t len) {
    if (((uintptr_t)p & 63u) == 0u) {
        const __m512i z = _mm512_setzero_si512();
        __m512i *v = (__m512i *)p;
        size_t nvec = len >> 6;
        size_t i = 0;
        for (; i + 4 <= nvec; i += 4) {
            _mm512_stream_si512(v + i + 0, z);
            _mm512_stream_si512(v + i + 1, z);
            _mm512_stream_si512(v + i + 2, z);
            _mm512_stream_si512(v + i + 3, z);
        }
        for (; i < nvec; ++i) _mm512_stream_si512(v + i, z);
        size_t done = nvec << 6;
        if (done < len) memset(p + done, 0, len - done);
    } else {
        memset(p, 0, len);
    }
}

typedef struct {
    ozaki_zero_range_t ranges[4];
    int count;
    size_t total_chunks;
} zero_regions_ctx_t;

static void task_zero_huge_regions(ozaki_amx_plan_t *plan, int tid, void *raw_ctx) {
    (void)tid;
    const zero_regions_ctx_t *ctx = (const zero_regions_ctx_t *)raw_ctx;
    const size_t chunk = (size_t)HUGE_BYTES;
    for (;;) {
        size_t idx = atomic_fetch_add_explicit(&plan->next_item, 1u, memory_order_relaxed);
        if (idx >= ctx->total_chunks) break;
        size_t rem = idx;
        for (int r = 0; r < ctx->count; ++r) {
            size_t n = (ctx->ranges[r].bytes - 1u) / chunk + 1u;
            if (rem < n) {
                size_t off = rem * chunk;
                size_t len = ctx->ranges[r].bytes - off;
                if (len > chunk) len = chunk;
                zero_chunk_nt(ctx->ranges[r].ptr + off, len);
                break;
            }
            rem -= n;
        }
    }
    _mm_sfence();
}

void ozaki_amx_zero_range_task(ozaki_amx_plan_t *plan, int tid, void *raw_ctx) {
    (void)tid;
    const ozaki_zero_range_t *rng = (const ozaki_zero_range_t *)raw_ctx;
    if (!rng || !rng->ptr || !rng->bytes) return;
    const size_t chunk = (size_t)HUGE_BYTES;
    const size_t n = (rng->bytes - 1u) / chunk + 1u;
    for (;;) {
        size_t idx = atomic_fetch_add_explicit(&plan->next_item, 1u, memory_order_relaxed);
        if (idx >= n) break;
        size_t off = idx * chunk;
        size_t len = rng->bytes - off;
        if (len > chunk) len = chunk;
        zero_chunk_nt(rng->ptr + off, len);
    }
    _mm_sfence();
}

/* The dry run and allocator share a layout. Charge the full plan object
 * once (including embedded tiles), with 2 MiB rounding as an upper bound. */
static size_t plan_layout(ozaki_amx_plan_t *plan, int nt, int batch, int m, int n, int k, int s,
                          bool view, bool compact) {
    if (nt < 1 || nt > OZAKI_MAX_WORKERS || m < 0 || n < 0 || k < 0 ||
        s < 2 || s > OZAKI_MAX_MODULI) return SIZE_MAX;
    size_t mp = round_up_sz(m ? m : 32, 32);
    size_t np = round_up_sz(n ? n : 32, 32);
    size_t kp = round_up_sz(k ? k : 64, 64);
    if (mp > INT32_MAX || np > INT32_MAX || kp > INT32_MAX) return SIZE_MAX;

    __uint128_t slices = (__uint128_t)batch * s;
    __uint128_t a = slices * mp * kp, b = view ? 0 : slices * np * kp;
    /* Slice schedules need the whole grid. Immediate CRT and batches
     * split it between workers, with at least one full precision tile each. */
    __uint128_t rem = (__uint128_t)s * mp * np;
    size_t floor_bytes = (size_t)nt * OZAKI_MAX_MODULI * 1024;
    if (rem < floor_bytes) rem = floor_bytes;
    __uint128_t scales = (__uint128_t)(mp + np) * batch * sizeof(int32_t)
                       + 2u * sizeof(double) * (mp + scan_cols(np, kp));
    size_t i32_stride = compact ? I32_COMPACT_STRIDE : I32_STRIDE;
    __uint128_t data = a + b + rem + scales + (size_t)nt * (i32_stride + BBLK_BYTES);
    __uint128_t alloc = data + round_up_sz(sizeof(*plan), 64) +
                        round_up_sz((size_t)nt * sizeof(ozaki_worker_t), 64) +
                        round_up_sz(mp, 64) + round_up_sz(np, 64);
    if (alloc > SIZE_MAX - 4u * HUGE_BYTES) return SIZE_MAX;

    if (plan) {
        plan->max_m = (int)mp;
        plan->max_n = (int)np;
        plan->max_k = (int)kp;
        plan->a_pack_bytes = (size_t)a;
        plan->b_pack_bytes = (size_t)b;
        plan->c_rem_global_bytes = (size_t)rem;
        plan->last_a_slice_stride = mp * kp;
        plan->last_b_slice_stride = np * kp;
        plan->mu_bytes = batch * mp * sizeof(int32_t);
        plan->nu_bytes = batch * np * sizeof(int32_t);
        plan->row_fast_bytes = mp;
        plan->col_fast_bytes = np;
        plan->i32_local_max_tiles = compact ? 256u : 512u;
        plan->workspace_bytes = (size_t)data + mp + np + nt * sizeof(plan->workers[0].scratch.tile32);
        plan->allocated_bytes = (size_t)alloc;
    }
    return (size_t)alloc + huge_padding(a) + huge_padding(b) + huge_padding(rem) +
           huge_padding((size_t)nt * i32_stride);
}

size_t ozaki_amx_plan_reservation(int nt, int m, int n, int k, int s) {
    return plan_layout(NULL, nt, 1, m, n, k, s, false, false);
}

size_t ozaki_amx_plan_view_reservation(int nt, int m, int n, int k, int s) {
    return plan_layout(NULL, nt, 1, m, n, k, s, true, false);
}

__attribute__((visibility("hidden")))
size_t ozaki_amx_plan_reservation_ex(int nt, int m, int n, int k, int s, int view, int compact) {
    return plan_layout(NULL, nt, 1, m, n, k, s, view != 0, compact != 0);
}

size_t ozaki_amx_plan_allocated_bytes(const ozaki_amx_plan_t *plan) {
    return plan ? plan->allocated_bytes : 0u;
}

__attribute__((visibility("hidden")))
size_t ozaki_amx_plan_scratch_tiles(const ozaki_amx_plan_t *plan) {
    return plan ? (size_t)plan->i32_local_max_tiles : 0u;
}

__attribute__((visibility("hidden")))
size_t ozaki_amx_plan_worker_scratch_bytes(const ozaki_amx_plan_t *plan) {
    return plan ? plan->worker_scratch_bytes : 0u;
}

/* Only between completed calls in a bounded solver. The solver lease
 * excludes lookahead and concurrent AMX work. B and scale data remain
 * intact. A and the modular output are repacked by the next update. */
__attribute__((visibility("hidden")))
void *ozaki_amx_idle_scratch(ozaki_amx_plan_t *plan, size_t bytes) {
    if (!plan) return NULL;
    size_t stride = plan->i32_local_max_tiles == 256 ? I32_COMPACT_STRIDE : I32_STRIDE;
    if (bytes <= stride * (size_t)plan->nthreads) return plan->i32_slab;
    if (bytes <= plan->a_pack_bytes) return plan->a_pack;
    if (bytes <= plan->c_rem_global_bytes) return plan->c_rem_global;
    return NULL;
}

static ozaki_amx_plan_t *plan_create(int nthreads, const int *cpu_ids, int max_batch,
                                     int max_m, int max_n, int max_k, int max_s,
                                     int shared_socket, bool compact) {
    if (nthreads < 1) nthreads = 1;
    if (nthreads > OZAKI_MAX_WORKERS) nthreads = OZAKI_MAX_WORKERS;
    if (max_batch < 1) max_batch = 1;
    if (max_m < 32) max_m = 32;
    if (max_n < 32) max_n = 32;
    if (max_k < 64) max_k = 64;
    if (max_s < 2) max_s = 16;
    if (max_s > OZAKI_MAX_MODULI) max_s = OZAKI_MAX_MODULI;

    if (ozaki_amx_request_perm() != 0) return NULL;

    cpu_set_t prev_set;
    int had_aff = (pthread_getaffinity_np(pthread_self(), sizeof(prev_set), &prev_set) == 0);
    (void)ozaki_amx_pin_cpu(cpu_ids ? cpu_ids[0] : 0);

    int home_node = -1;
#ifdef __linux__
    {
        unsigned cur_cpu = 0, cur_node = 0;
        if (syscall(SYS_getcpu, &cur_cpu, &cur_node, NULL) == 0 && cur_node < 64u) {
            home_node = (int)cur_node;
        }
    }
#endif

    ozaki_amx_plan_t *plan = (ozaki_amx_plan_t *)alloc_aligned64(sizeof(ozaki_amx_plan_t));
    if (!plan || plan_layout(plan, nthreads, max_batch, max_m, max_n, max_k, max_s,
                             shared_socket == 1, compact) == SIZE_MAX) {
        free(plan);
        if (had_aff) (void)pthread_setaffinity_np(pthread_self(), sizeof(prev_set), &prev_set);
        return NULL;
    }

    /* Paired coefficients for the two signed 52-bit halves. */
    for (int m = 3; m <= 256; ++m) {
        int16_t d[8];
        int bias = 0, r = 1;
        for (int i = 0; i < 8; ++i) {
            d[i] = r > m / 2 ? r - m : r;
            if ((i & 3) != 3) bias += 4096 * d[i];
            r = (r << 13) % m;
        }
        memcpy(plan->radix13[m], d, sizeof d);
        plan->radix13[m][4] = bias % m;
    }
    plan->nthreads = nthreads;
    plan->active_start_tid = 0;
    plan->active_nthreads = nthreads;
    plan->home_node = home_node;
    plan->owner_pid = getpid();
    plan->max_batch = max_batch;
    plan->max_s = max_s;
    size_t mp = plan->max_m, np = plan->max_n;
    size_t *allocated = &plan->allocated_bytes;

    plan->workers = (ozaki_worker_t *)alloc_aligned64((size_t)nthreads * sizeof(ozaki_worker_t));
    plan->workers_cap = plan->workers ? nthreads : 0;
    if (!plan->workers) {
        ozaki_amx_plan_destroy(plan);
        if (had_aff) (void)pthread_setaffinity_np(pthread_self(), sizeof(prev_set), &prev_set);
        return NULL;
    }

    size_t raw_sz[4] = {0, 0, 0, 0};
    plan->a_pack = (int8_t *)alloc_aligned_huge_node_ex(plan->a_pack_bytes, home_node, allocated, false, &raw_sz[0]);
    if (plan->b_pack_bytes) {
        int node = shared_socket == 0 ? INTERLEAVE_NODES : home_node;
        plan->b_pack = alloc_aligned_huge_node_ex(plan->b_pack_bytes, node, allocated, false, &raw_sz[1]);
    }
    plan->c_rem_global = (uint8_t *)alloc_aligned_huge_node_ex(plan->c_rem_global_bytes, home_node, allocated, false, &raw_sz[2]);
    plan->mu = (int32_t *)alloc_aligned64(plan->mu_bytes);
    plan->nu = (int32_t *)alloc_aligned64(plan->nu_bytes);
    plan->row_fast = (uint8_t *)alloc_aligned64(plan->row_fast_bytes);
    plan->col_fast = (uint8_t *)alloc_aligned64(plan->col_fast_bytes);
    /* A B-only scan after A has been packed can borrow the trailing
     * row metadata. Ordinary scans use the two disjoint ranges. */
    size_t cols = scan_cols(np, plan->max_k);
    plan->scan_amax_b = alloc_aligned64((cols + mp) * sizeof(double));
    plan->scan_log2_b = alloc_aligned64((cols + mp) * sizeof(double));
    if (plan->scan_amax_b) plan->scan_amax_a = plan->scan_amax_b + cols;
    if (plan->scan_log2_b) plan->scan_log2_a = plan->scan_log2_b + cols;
    plan->scan_a_valid = 0;
    plan->scan_b_valid = 0;
    size_t i32_stride = compact ? I32_COMPACT_STRIDE : I32_STRIDE;
    plan->i32_slab = alloc_aligned_huge_node_ex((size_t)nthreads * i32_stride, home_node, allocated, false, &raw_sz[3]);
    plan->worker_scratch_bytes = (raw_sz[3] ? raw_sz[3] : (size_t)nthreads * i32_stride) +
                                 (size_t)nthreads * BBLK_BYTES;
    if (!plan->i32_slab || !plan->a_pack || (plan->b_pack_bytes && !plan->b_pack) || !plan->c_rem_global ||
        !plan->mu || !plan->nu || !plan->row_fast || !plan->col_fast ||
        !plan->scan_amax_a || !plan->scan_log2_a || !plan->scan_amax_b || !plan->scan_log2_b) {
        ozaki_amx_plan_destroy(plan);
        if (had_aff) (void)pthread_setaffinity_np(pthread_self(), sizeof(prev_set), &prev_set);
        return NULL;
    }

    for (int t = 0; t < nthreads; ++t) {
        plan->workers[t].plan = plan;
        plan->workers[t].tid = t;
        plan->workers[t].cpu_id = cpu_ids ? cpu_ids[t] : t;
        plan->workers[t].bar_sense = 0;
        plan->workers[t].wake_gen = 0;
        plan->workers[t].logical_tid = t;
        pthread_cond_init(&plan->workers[t].cv_start, NULL);
        plan->workers[t].cv_init = 1;
        ozaki_worker_scratch_t *scratch = &plan->workers[t].scratch;
        scratch->c_i32_local = (int32_t *)(plan->i32_slab + (size_t)t * i32_stride + 1024u);
        scratch->b_blk_buf = alloc_aligned64(BBLK_BYTES);
        if (!scratch->b_blk_buf) {
            ozaki_amx_plan_destroy(plan);
            if (had_aff) (void)pthread_setaffinity_np(pthread_self(), sizeof(prev_set), &prev_set);
            return NULL;
        }
    }

    /* Pre-warm standard operating points */
    (void)plan_get_table(plan, 14);
    (void)plan_get_table(plan, 16);

    pthread_mutex_init(&plan->mutex, NULL);
    pthread_cond_init(&plan->cv_done, NULL);
    plan->sync_init = 1;

    for (int t = 1; t < nthreads; ++t) {
        if (pthread_create(&plan->workers[t].thread, NULL, worker_thread_main, &plan->workers[t]) != 0) {
            plan->nthreads = t;
            plan->active_nthreads = t;
            ozaki_amx_plan_destroy(plan);
            if (had_aff) (void)pthread_setaffinity_np(pthread_self(), sizeof(prev_set), &prev_set);
            return NULL;
        }
    }
    /* First-touch and zero all huge workspace regions in parallel across local workers. */
    zero_regions_ctx_t zctx = {0};
    uint8_t *raw_ptrs[4] = {
        (uint8_t *)plan->a_pack, (uint8_t *)plan->b_pack,
        plan->c_rem_global, plan->i32_slab
    };
    for (int r = 0; r < 4; ++r) {
        if (raw_sz[r] > 0) {
            zctx.ranges[zctx.count++] = (ozaki_zero_range_t){raw_ptrs[r], raw_sz[r]};
            zctx.total_chunks += (raw_sz[r] - 1u) / (size_t)HUGE_BYTES + 1u;
        }
    }
    if (zctx.count > 0) {
        plan_run_parallel(plan, task_zero_huge_regions, &zctx);
    }
    if (had_aff) (void)pthread_setaffinity_np(pthread_self(), sizeof(prev_set), &prev_set);
    return plan;
}

ozaki_amx_plan_t *ozaki_amx_plan_create_pinned(int nthreads, const int *cpu_ids,
                                               int max_batch, int max_m, int max_n, int max_k, int max_s) {
    return plan_create(nthreads, cpu_ids, max_batch, max_m, max_n, max_k, max_s, -1, false);
}

ozaki_amx_plan_t *ozaki_amx_plan_create_shared(int nt, const int *cpus, int m,
                                               int n, int k, int s, int socket) {
    return plan_create(nt, cpus, 1, m, n, k, s, socket, false);
}

__attribute__((visibility("hidden")))
ozaki_amx_plan_t *ozaki_amx_plan_create_ex(int nt, const int *cpus, int m,
                                           int n, int k, int s, int socket, int compact) {
    return plan_create(nt, cpus, 1, m, n, k, s, socket, compact != 0);
}

/* Socket 1 owns no B allocation. The address is valid only within
 * the locked multiply and must be detached before either plan is reused. */
int ozaki_amx_plan_borrow_b(ozaki_amx_plan_t *view, ozaki_amx_plan_t *owner) {
    if (!view || view->b_pack_bytes) return -1;
    if (owner && (!owner->b_pack || view->max_n > owner->max_n ||
                  view->max_k > owner->max_k || view->max_s > owner->max_s)) return -1;
    view->b_pack = owner ? owner->b_pack : NULL;
    return 0;
}

ozaki_amx_plan_t *ozaki_amx_plan_create(int nthreads, int max_batch, int max_m, int max_n, int max_k, int max_s) {
    return ozaki_amx_plan_create_pinned(nthreads, NULL, max_batch, max_m, max_n, max_k, max_s);
}

void ozaki_amx_plan_destroy(ozaki_amx_plan_t *plan) {
    if (!plan) return;
    if (plan->owner_pid == getpid()) {
        if (plan->sync_init) {
            if (plan->nthreads > 1) {
                pthread_mutex_lock(&plan->mutex);
                plan->stop = 1;
                for (int t = 1; t < plan->nthreads; ++t) {
                    if (plan->workers[t].cv_init) {
                        pthread_cond_signal(&plan->workers[t].cv_start);
                    }
                }
                pthread_mutex_unlock(&plan->mutex);
                for (int t = 1; t < plan->nthreads; ++t) {
                    if (plan->workers[t].thread) {
                        pthread_join(plan->workers[t].thread, NULL);
                    }
                }
            }
            pthread_cond_destroy(&plan->cv_done);
            pthread_mutex_destroy(&plan->mutex);
        }
        for (int t = 0; plan->workers && t < plan->workers_cap; ++t) {
            if (plan->workers[t].cv_init) {
                pthread_cond_destroy(&plan->workers[t].cv_start);
                plan->workers[t].cv_init = 0;
            }
        }
    }

    free(plan->i32_slab);
    for (int t = 0; plan->workers && t < plan->workers_cap; ++t)
        free(plan->workers[t].scratch.b_blk_buf);
    free(plan->workers);
    free(plan->a_pack);
    if (plan->b_pack_bytes) free(plan->b_pack);
    free(plan->c_rem_global);
    free(plan->mu);
    free(plan->nu);
    free(plan->row_fast);
    free(plan->col_fast);
    free(plan->scan_amax_b);
    free(plan->scan_log2_b);
    free(plan);
}

size_t ozaki_amx_plan_workspace_bytes(const ozaki_amx_plan_t *plan) {
    return plan ? plan->workspace_bytes : 0u;
}

const int8_t *ozaki_amx_plan_a_pack(const ozaki_amx_plan_t *plan, int slice_idx) {
    if (!plan || !plan->a_pack || slice_idx < 0 || slice_idx >= plan->max_s) return NULL;
    return plan->a_pack + (size_t)slice_idx * plan->last_a_slice_stride;
}

const int8_t *ozaki_amx_plan_b_pack(const ozaki_amx_plan_t *plan, int slice_idx) {
    if (!plan || !plan->b_pack || slice_idx < 0 || slice_idx >= plan->max_s) return NULL;
    return plan->b_pack + (size_t)slice_idx * plan->last_b_slice_stride;
}

const int32_t *ozaki_amx_plan_mu(const ozaki_amx_plan_t *plan) {
    return plan ? plan->mu : NULL;
}

const int32_t *ozaki_amx_plan_nu(const ozaki_amx_plan_t *plan) {
    return plan ? plan->nu : NULL;
}

int8_t *ozaki_amx_plan_b_pack_mut(ozaki_amx_plan_t *plan) {
    return plan ? plan->b_pack : NULL;
}

int32_t *ozaki_amx_plan_nu_mut(ozaki_amx_plan_t *plan) {
    return plan ? plan->nu : NULL;
}

uint8_t *ozaki_amx_plan_col_fast_mut(ozaki_amx_plan_t *plan) {
    return plan ? plan->col_fast : NULL;
}

double *ozaki_amx_plan_scan_amax_b_mut(ozaki_amx_plan_t *plan) {
    return plan ? plan->scan_amax_b : NULL;
}

double *ozaki_amx_plan_scan_log2_b_mut(ozaki_amx_plan_t *plan) {
    return plan ? plan->scan_log2_b : NULL;
}

void ozaki_amx_plan_mark_scan_b_valid(ozaki_amx_plan_t *plan, ozaki_trans_t trans_b,
                                      int K, int N, int b_start, int b_end, const double *B, int ldb, int valid) {
    if (!plan) return;
    if (!valid || !B || K <= 0 || N <= 0 || b_start < 0 || b_end < b_start || b_end > plan->max_n) {
        plan->scan_b_valid = 0;
        return;
    }
    plan->scan_b_ptr = B;
    plan->scan_b_n = N;
    plan->scan_b_k = K;
    plan->scan_b_ld = ldb;
    plan->scan_b_start = b_start;
    plan->scan_b_end = b_end;
    plan->scan_b_trans = trans_b;
    plan->scan_b_valid = 1;
}

void ozaki_amx_plan_invalidate_scan_cache(ozaki_amx_plan_t *plan) {
    if (!plan) return;
    plan->scan_a_valid = 0;
    plan->scan_b_valid = 0;
}

void ozaki_amx_plan_run(ozaki_amx_plan_t *plan, ozaki_amx_worker_fn_t fn, void *ctx) {
    if (!plan || !fn) return;
    plan_run_parallel(plan, (ozaki_task_fn_t)fn, ctx);
}

void ozaki_amx_plan_set_active_window(ozaki_amx_plan_t *plan, int start_tid, int active_nt) {
    if (!plan) return;
    if (start_tid <= 0 && active_nt <= 0) {
        plan->active_start_tid = 0;
        plan->active_nthreads = plan->nthreads;
        return;
    }
    if (start_tid < 0) start_tid = 0;
    if (start_tid >= plan->nthreads) start_tid = plan->nthreads - 1;
    int max_avail = plan->nthreads - start_tid;
    if (active_nt <= 0 || active_nt > max_avail) active_nt = max_avail;
    plan->active_start_tid = start_tid;
    plan->active_nthreads = active_nt;
}

int ozaki_amx_plan_active_nthreads(const ozaki_amx_plan_t *plan) {
    return plan ? plan_active_nthreads(plan) : 0;
}

int ozaki_amx_plan_active_start_tid(const ozaki_amx_plan_t *plan) {
    return plan ? plan_active_start_tid(plan) : 0;
}

void ozaki_amx_plan_run_subset(ozaki_amx_plan_t *plan, int start_tid, int active_nt,
                               ozaki_amx_worker_fn_t fn, void *ctx) {
    if (!plan || !fn) return;
    int prev_start = plan->active_start_tid;
    int prev_nt = plan->active_nthreads;
    ozaki_amx_plan_set_active_window(plan, start_tid, active_nt);
    plan_run_parallel(plan, (ozaki_task_fn_t)fn, ctx);
    plan->active_start_tid = prev_start;
    plan->active_nthreads = prev_nt;
}

int ozaki_amx_plan_nthreads(const ozaki_amx_plan_t *plan) {
    return plan ? plan->nthreads : 0;
}

int ozaki_amx_plan_max_m(const ozaki_amx_plan_t *plan) {
    return plan ? plan->max_m : 0;
}

int ozaki_amx_plan_max_n(const ozaki_amx_plan_t *plan) {
    return plan ? plan->max_n : 0;
}

int ozaki_amx_plan_max_k(const ozaki_amx_plan_t *plan) {
    return plan ? plan->max_k : 0;
}

int ozaki_amx_plan_max_s(const ozaki_amx_plan_t *plan) {
    return plan ? plan->max_s : 0;
}

int ozaki_amx_plan_home_node(const ozaki_amx_plan_t *plan) {
    return plan ? plan->home_node : -1;
}

size_t ozaki_amx_plan_next_item(ozaki_amx_plan_t *plan) {
    return atomic_fetch_add_explicit(&plan->next_item, 1u, memory_order_relaxed);
}

void ozaki_amx_plan_set_err(ozaki_amx_plan_t *plan, int err) {
    atomic_store_explicit(&plan->err_flag, err, memory_order_relaxed);
}

int ozaki_amx_plan_get_err(const ozaki_amx_plan_t *plan) {
    return atomic_load_explicit(&plan->err_flag, memory_order_relaxed);
}

void *ozaki_amx_alloc_huge_node(size_t bytes, int home_node) {
    return alloc_aligned_huge_node(bytes, home_node, NULL);
}

void *ozaki_amx_alloc_huge_node_raw(size_t bytes, int home_node, size_t *out_raw_sz) {
    return alloc_aligned_huge_node_ex(bytes, home_node, NULL, false, out_raw_sz);
}

typedef struct {
    int rows, cols, ld;
    const double *mat;
} check_finite_ctx_t;

static void task_check_finite_f64(ozaki_amx_plan_t *plan, int tid, void *raw_ctx) {
    (void)tid;
    check_finite_ctx_t *ctx = (check_finite_ctx_t *)raw_ctx;
    const int rows = ctx->rows;
    const int cols = ctx->cols;
    const int ld = ctx->ld;
    const double *mat = ctx->mat;
    const int CHUNK = 16;
    const int n_chunks = (rows + CHUNK - 1) / CHUNK;

    for (;;) {
        if (atomic_load_explicit(&plan->err_flag, memory_order_relaxed) != 0) return;
        size_t c = atomic_fetch_add_explicit(&plan->next_item, 1u, memory_order_relaxed);
        if ((int)c >= n_chunks) break;
        int r0 = (int)c * CHUNK;
        int r_end = (r0 + CHUNK < rows) ? (r0 + CHUNK) : rows;
        __mmask8 nf = 0;
        for (int r = r0; r < r_end; ++r) {
            const double *row = mat + (size_t)r * (size_t)ld;
            int j = 0;
            for (; j + 32 <= cols; j += 32) {
                nf |= _mm512_fpclass_pd_mask(_mm512_loadu_pd(row + j + 0),  0x99)
                    | _mm512_fpclass_pd_mask(_mm512_loadu_pd(row + j + 8),  0x99)
                    | _mm512_fpclass_pd_mask(_mm512_loadu_pd(row + j + 16), 0x99)
                    | _mm512_fpclass_pd_mask(_mm512_loadu_pd(row + j + 24), 0x99);
            }
            for (; j + 8 <= cols; j += 8) {
                nf |= _mm512_fpclass_pd_mask(_mm512_loadu_pd(row + j), 0x99);
            }
            if (nf) {
                atomic_store_explicit(&plan->err_flag, -1, memory_order_relaxed);
                return;
            }
            for (; j < cols; ++j) {
                if (!isfinite(row[j])) {
                    atomic_store_explicit(&plan->err_flag, -1, memory_order_relaxed);
                    return;
                }
            }
        }
    }
}

int ozaki_amx_check_finite_f64(ozaki_amx_plan_t *plan, int rows, int cols,
                               const double *mat, int ld) {
    if (!plan || !mat || rows < 0 || cols < 0 || ld < cols) return -1;
    if (rows == 0 || cols == 0) return 0;
    check_finite_ctx_t fctx = {rows, cols, ld, mat};
    plan_run_parallel(plan, task_check_finite_f64, &fctx);
    return atomic_load_explicit(&plan->err_flag, memory_order_relaxed);
}
