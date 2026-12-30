/* Optional MKL panels. Keep the measured block sizes and thread caps while
 * sharing pivot bookkeeping, cleanup and the skinny-update policy. */
#if OZAKI_MXP_ENABLE_MKL
static int mxp_capped_threads(const char *env, int fallback, int full_nt) {
    int nt = mxp_env_int(env, fallback);
    if (nt <= 0 || nt > full_nt) nt = full_nt;
    return nt > 0 ? nt : 1;
}

/* Typed wrappers below supply one matrix. Inlining fixes the precision at
 * each call site. The default native Stage 2 and Stage 3 never enter here. */
static inline __attribute__((always_inline)) MKL_INT mkl_panel_getrf(
    int m, int jb, float *sf, double *df, int lda, MKL_INT *piv, int nt) {
    int block = df ? 128 : 256;
    int cap = df && m <= 8192 ? 12 : 16;
    int panel_nt = nt > cap ? cap : nt > 0 ? nt : 1;
    int saved = mkl_set_num_threads_local(panel_nt);
    MKL_INT info = 0, ld = lda, inc = 1;
    for (int j = 0; j < jb; j += block) {
        MKL_INT rows = m - j, width = jb - j < block ? jb - j : block;
        size_t diag = (size_t)j * lda + j;
        if (j) (void)mkl_set_num_threads_local(panel_nt);
        if (df) dgetrf_(&rows, &width, df + diag, &ld, piv + j, &info);
        else    sgetrf_(&rows, &width, sf + diag, &ld, piv + j, &info);
        if (info > 0) info += j;
        if (info || jb <= block) break;

        MKL_INT begin = j + 1, end = j + width, left = j, right = jb - end;
        for (int i = j; i < end; ++i) piv[i] += j;
        int local = nt > 32 && left <= 1024 && right <= 1024;
        int swap_nt = mxp_capped_threads("OZAKI_MXP_PANEL_SWAP_NT", local ? 32 : nt, nt);
        if (swap_nt != panel_nt) (void)mkl_set_num_threads_local(swap_nt);
        if (left) {
            if (df) dlaswp_(&left, df, &ld, &begin, &end, piv, &inc);
            else    slaswp_(&left, sf, &ld, &begin, &end, piv, &inc);
        }
        if (!right) continue;
        size_t col = (size_t)end * lda, upper = col + j;
        if (df) {
            dlaswp_(&right, df + col, &ld, &begin, &end, piv, &inc);
            cblas_dtrsm(CblasColMajor, CblasLeft, CblasLower, CblasNoTrans, CblasUnit,
                        width, right, 1.0, df + diag, lda, df + upper, lda);
        } else {
            slaswp_(&right, sf + col, &ld, &begin, &end, piv, &inc);
            cblas_strsm(CblasColMajor, CblasLeft, CblasLower, CblasNoTrans, CblasUnit,
                        width, right, 1.0f, sf + diag, lda, sf + upper, lda);
        }
        int tail = rows - width;
        if (tail <= 0) continue;
        int skinny = nt > 32 && right <= 1024 && tail <= 8192;
        int gemm_nt = skinny ? mxp_capped_threads("OZAKI_MXP_PANEL_SUB_NT", 32, nt)
                             : mxp_capped_threads("OZAKI_MXP_PANEL_WIDE_NT", nt, nt);
        if (gemm_nt != swap_nt) (void)mkl_set_num_threads_local(gemm_nt);
        size_t lower = diag + width, trailing = upper + width;
        if (df)
            cblas_dgemm(CblasColMajor, CblasNoTrans, CblasNoTrans, tail, right, width,
                        -1.0, df + lower, lda, df + upper, lda, 1.0, df + trailing, lda);
        else
            cblas_sgemm(CblasColMajor, CblasNoTrans, CblasNoTrans, tail, right, width,
                        -1.0f, sf + lower, lda, sf + upper, lda, 1.0f, sf + trailing, lda);
    }
    (void)mkl_set_num_threads_local(saved);
    return info;
}

static MKL_INT panel_sgetrf_2level(int m, int jb, float *a, int lda, MKL_INT *piv, int nt) {
    return mkl_panel_getrf(m, jb, a, NULL, lda, piv, nt);
}

static MKL_INT panel_dgetrf_2level(int m, int jb, double *a, int lda, MKL_INT *piv, int nt) {
    return mkl_panel_getrf(m, jb, NULL, a, lda, piv, nt);
}

/* ============================================================================
 * 6. Stage 1: Native Xeon AMX-BF16 / FP32 Blocked Factorization
 * ============================================================================ */

static int stage1_native_bf16(void) {
    const char *impl = getenv("OZAKI_MXP_BF16_IMPL");
    if (impl && strcmp(impl, "mkl") == 0) return 0;
    if (impl && strcmp(impl, "native") == 0) return 1;
    /* Default to native AMX-BF16 whenever hardware & kernel tile perm are ready. */
    unsigned eax, ebx, ecx, edx;
    const unsigned amx = (1u << 22) | (1u << 24); /* AMX_BF16 | AMX_TILE */
    return __get_cpuid_count(7, 0, &eax, &ebx, &ecx, &edx) && (edx & amx) == amx &&
           ozaki_amx_request_perm() == 0;
}

static int stage1_select_nb(int is_sym_lower, int N, int user_nb) {
    if (user_nb > 0) return (user_nb < N) ? user_nb : N;
    int env_nb = mxp_env_pos_int("OZAKI_MXP_NB");
    if (env_nb > 0) return (env_nb < N) ? env_nb : N;
    if (N <= 1024) return 256;
    if (N < 6144)  return 512;
    if (is_sym_lower && N >= 16384) return 1536;
    return 1024;
}

typedef struct {
    int rem, jb, ld, threads, native_bf16, use_bf16;
    const float *L, *U;
    const MKL_BF16 *L_bf16, *U_bf16;
    float *C;
} stage1_lu_update_t;

static int stage1_lu_update(const stage1_lu_update_t *u, int first, int ncols, int team_nt) {
    if (ncols <= 0) return 0;
    float *C = u->C + (size_t)first * (size_t)u->ld;
    if (u->use_bf16 && u->native_bf16) {
        return ozaki_bf16_update_f32(0, u->rem, ncols, u->jb,
                                     u->L, u->ld, u->U + (size_t)first * (size_t)u->ld,
                                     u->ld, C, u->ld, team_nt > 0 ? team_nt : u->threads);
    }
    int previous = 0;
    if (team_nt > 0) previous = mkl_set_num_threads_local(team_nt);
    if (u->L_bf16) {
        cblas_gemm_bf16bf16f32(CblasColMajor, CblasNoTrans, CblasNoTrans,
                               u->rem, ncols, u->jb, -1.0f, u->L_bf16, u->rem,
                               u->U_bf16 + (size_t)first * (size_t)u->jb, u->jb,
                               1.0f, C, u->ld);
    } else {
        cblas_sgemm(CblasColMajor, CblasNoTrans, CblasNoTrans, u->rem, ncols, u->jb,
                    -1.0f, u->L, u->ld, u->U + (size_t)first * (size_t)u->ld, u->ld,
                    1.0f, C, u->ld);
    }
    if (team_nt > 0) (void)mkl_set_num_threads_local(previous);
    return 0;
}

enum { MXP_STAGE1_MAX_CPUS = 256 };

typedef struct {
    int panel_nt;
    int update_nt;
    int update_cpus[MXP_STAGE1_MAX_CPUS];
} stage1_lu_layout_t;

/* Build a 2-group CPU partition: panel_nt = min(16, total_nt/4) MKL panel cores
 * disjoint from update_nt = total_nt - panel_nt pinned BF16 worker cores.
 * Works under compact/spread/scatter affinity on 1S or 2S with any total_nt >= 16. */
static int stage1_lu_setup_la(int nthreads, int req_panel_nt, stage1_lu_layout_t *layout) {
    memset(layout, 0, sizeof(*layout));
#ifdef __linux__
    ozaki_numa_topo_ex_t topo;
    mxp_get_init_topo(&topo);
    cpu_set_t allowed;
    const int have_allowed = (sched_getaffinity(0, sizeof(allowed), &allowed) == 0);
    const int allowed_cnt = have_allowed ? CPU_COUNT(&allowed) : 0;
    /* Intel libiomp5 narrows thread 0's affinity to 1 CPU (fine) or 2 SMT siblings
     * (core) after the first OpenMP region; fall back to the ctor-captured topology
     * when narrowed below topo.total_cpus (mirroring src/runtime/topology.inc). */
    const int filter_allowed = have_allowed &&
        !(allowed_cnt <= 2 && topo.total_cpus > allowed_cnt);

    int avail[MXP_STAGE1_MAX_CPUS];
    int n_avail = 0;
    cpu_set_t seen;
    CPU_ZERO(&seen);

    for (int i = 0; i < topo.n_sock0 && n_avail < MXP_STAGE1_MAX_CPUS; ++i) {
        int c = topo.cpus_sock0[i];
        if (c >= 0 && c < CPU_SETSIZE && (!filter_allowed || CPU_ISSET(c, &allowed)) &&
            !CPU_ISSET(c, &seen)) {
            avail[n_avail++] = c;
            CPU_SET(c, &seen);
        }
    }
    for (int i = 0; i < topo.n_sock1 && n_avail < MXP_STAGE1_MAX_CPUS; ++i) {
        int c = topo.cpus_sock1[i];
        if (c >= 0 && c < CPU_SETSIZE && (!filter_allowed || CPU_ISSET(c, &allowed)) &&
            !CPU_ISSET(c, &seen)) {
            avail[n_avail++] = c;
            CPU_SET(c, &seen);
        }
    }
    if (filter_allowed) {
        for (int c = 0; c < CPU_SETSIZE && n_avail < MXP_STAGE1_MAX_CPUS; ++c) {
            if (CPU_ISSET(c, &allowed) && !CPU_ISSET(c, &seen)) {
                avail[n_avail++] = c;
                CPU_SET(c, &seen);
            }
        }
    }

    int total_nt = (nthreads > 0 && nthreads < n_avail) ? nthreads : n_avail;
    if (total_nt < 16) return 0;

    int pnt = (req_panel_nt > 0) ? req_panel_nt : (total_nt / 4);
    if (req_panel_nt <= 0 && pnt > 16) pnt = 16;
    if (pnt < 1) pnt = 1;
    if (pnt > total_nt / 2) pnt = total_nt / 2;

    cpu_set_t panel_set;
    CPU_ZERO(&panel_set);
#if OZAKI_MXP_USE_OPENMP
    if (!omp_in_parallel()) {
        int probed[MXP_STAGE1_MAX_CPUS];
        for (int i = 0; i < pnt; ++i) probed[i] = -1;
        #pragma omp parallel num_threads(pnt)
        {
            int tid = omp_get_thread_num();
            if (tid >= 0 && tid < pnt) probed[tid] = sched_getcpu();
        }
        for (int i = 0; i < pnt; ++i) {
            if (probed[i] >= 0 && probed[i] < CPU_SETSIZE) CPU_SET(probed[i], &panel_set);
        }
    }
#endif
    if (CPU_COUNT(&panel_set) == 0) {
        for (int i = 0; i < pnt; ++i) CPU_SET(avail[i], &panel_set);
    }

    int max_update = total_nt - pnt;
    int u_nt = 0;
    for (int i = 0; i < n_avail && u_nt < max_update; ++i) {
        if (!CPU_ISSET(avail[i], &panel_set)) layout->update_cpus[u_nt++] = avail[i];
    }
    if (u_nt < pnt || u_nt < 4) return 0;

    layout->panel_nt = pnt;
    layout->update_nt = u_nt;
    return 1;
#else
    (void)nthreads; (void)req_panel_nt;
    return 0;
#endif
}

typedef struct {
    const stage1_lu_update_t *u;
    const stage1_lu_layout_t *layout;
    int first, ncols;
    int rc;
    double start_ms, end_ms;
} stage1_bf16_bg_t;

static void *stage1_bf16_bg_worker(void *raw) {
    stage1_bf16_bg_t *a = (stage1_bf16_bg_t *)raw;
    const stage1_lu_update_t *u = a->u;
    const size_t off = (size_t)a->first * (size_t)u->ld;
    a->start_ms = now_ms();
    a->rc = ozaki_bf16_update_f32_pinned(
        0, u->rem, a->ncols, u->jb,
        u->L, u->ld, u->U + off, u->ld, u->C + off, u->ld,
        a->layout->update_nt, a->layout->update_cpus);
    a->end_ms = now_ms();
    return NULL;
}

/* 2-group pthread lookahead: main thread runs panel_sgetrf_2level on panel_nt
 * MKL threads while a background pthread dispatches ONE shared-L21-pack
 * ozaki_bf16_update_f32_pinned across update_nt disjoint pinned workers. */
static int stage1_lu_overlap(const stage1_lu_update_t *update, int next_jb,
                             const stage1_lu_layout_t *layout, int *next_pivots, int *panel_info,
                             ozaki_mxp_info_t *info, ozaki_mxp_stage_trace_t *trace) {
    const int trailing = update->rem - next_jb;
    if (!update->use_bf16 || !update->native_bf16 || layout->update_nt <= 0 || trailing <= 0)
        return 0;

    stage1_bf16_bg_t bg = {
        .u = update, .layout = layout, .first = next_jb, .ncols = trailing, .rc = -1
    };
    pthread_t bg_th;
    if (pthread_create(&bg_th, NULL, stage1_bf16_bg_worker, &bg) != 0) return 0;

    double pan_s = now_ms();
    *panel_info = panel_sgetrf_2level(update->rem, next_jb, update->C, update->ld,
                                      next_pivots, layout->panel_nt);
    double pan_e = now_ms();
    (void)pthread_join(bg_th, NULL);

    trace->lookahead_launches++;
    trace->lapack_panels++;
    info->panel_ms += pan_e - pan_s;
    info->trailing_ms += bg.end_ms - bg.start_ms;
    trace->overlap_ms += fmax(0.0, fmin(pan_e, bg.end_ms) - fmax(pan_s, bg.start_ms));
    return bg.rc != 0 ? -1 : 1;
}

static int stage1_factor_lu(int N, float *Af, int ld, int *ipiv,
                            int nb, int use_bf16, double max_abs_scaled,
                            int nthreads, ozaki_mxp_info_t *info_out, ozaki_mxp_stage_trace_t *trace) {
    mxp_buf_t buf_bf16;
    memset(&buf_bf16, 0, sizeof(buf_bf16));
    MKL_BF16 *L_bf16 = NULL;
    MKL_BF16 *U_bf16 = NULL;
    int *ipiv_panel = (int *)malloc((size_t)nb * sizeof(int));
    if (!ipiv_panel) return -1;

    const int native_bf16 = stage1_native_bf16();
    const int need_bf16_buf = (use_bf16 && !native_bf16);
    if (need_bf16_buf) {
        size_t one_bytes = (((size_t)N * (size_t)nb * sizeof(MKL_BF16) + 63u) / 64u) * 64u;
        if (mxp_pack_acquire(&buf_bf16, 2u * one_bytes, 1) != 0) {
            free(ipiv_panel);
            return -1;
        }
        L_bf16 = (MKL_BF16 *)buf_bf16.ptr;
        U_bf16 = (MKL_BF16 *)((char *)buf_bf16.ptr + one_bytes);
    }
    /* Off unless requested. The trailing updates need the reserved cores more
     * than the panels do: on 64 cores, lookahead slowed LU from 24K to 64K. */
    const int la_want = mxp_env_int("OZAKI_MXP_STAGE1_LOOKAHEAD", 0) > 0;
    const int req_panel_nt = mxp_env_int("OZAKI_MXP_STAGE1_LA_PNT", 0);
    const int min_la_cols = mxp_env_int("OZAKI_MXP_STAGE1_LA_MIN_COLS", 512);
    stage1_lu_layout_t layout;
    int la_ready = (!ozaki_solver_bounded_internal() && la_want && use_bf16 && native_bf16 && N > 2 * nb)
        ? stage1_lu_setup_la(nthreads, req_panel_nt, &layout) : 0;
    int *next_pivots = la_ready ? malloc((size_t)nb * sizeof(*next_pivots)) : NULL;
    if (!next_pivots) la_ready = 0;
    if (la_want && !la_ready) {
        fprintf(stderr, "[ozaki-mxp] Stage 1 lookahead unavailable for N=%d threads=%d panel_threads=%d\n",
                N, nthreads, req_panel_nt);
    }
    int saved_bt = 0;
    if (la_ready) {
        saved_bt = mxp_kmp_enter_zero_blocktime();
#if OZAKI_MXP_USE_OPENMP
        if (saved_bt) {
            #pragma omp parallel num_threads(nthreads)
            { (void)0; }
        }
#endif
    }
    int have_prefactored = 0;
    int pref_panel_info = 0;

    double growth_limit = (max_abs_scaled > 0.0) ? (max_abs_scaled * 1e6) : 1e12;
    double pivot_floor  = (max_abs_scaled > 0.0) ? (max_abs_scaled * 1e-12) : 0.0;
    int inc1 = 1;
    int rc = 0;

    for (int k = 0; k < N; k += nb) {
        int jb = (k + nb <= N) ? nb : (N - k);
        int m_panel = N - k;
        int rem = N - (k + jb);

        /* 1. 2-Level blocked FP32 panel factorization */
        double t0 = now_ms();
        int pinfo;
        if (have_prefactored) {
            int *old_pivots = ipiv_panel;
            ipiv_panel = next_pivots;
            next_pivots = old_pivots;
            pinfo = pref_panel_info;
            have_prefactored = 0;
            trace->prefactored_panels++;
        } else {
            pinfo = panel_sgetrf_2level(m_panel, jb, Af + (size_t)k * (size_t)ld + (size_t)k,
                                        ld, ipiv_panel, nthreads);
            trace->lapack_panels++;
            info_out->panel_ms += now_ms() - t0;
        }
        if (pinfo != 0) {
            rc = 1;
            break;
        }

        /* Pivot/growth/finiteness guard */
        for (int p = 0; p < jb; ++p) {
            float u_pp = Af[(size_t)(k + p) * (size_t)ld + (size_t)(k + p)];
            double au = fabs((double)u_pp);
            if (!isfinite((double)u_pp) || au <= pivot_floor || au > growth_limit) {
                rc = 1;
                break;
            }
            ipiv[k + p] = (int)(k + (int)ipiv_panel[p]);
        }
        if (rc != 0) break;

        /* 2. Apply row swaps via raw Fortran slaswp_ */
        t0 = now_ms();
        int k1 = (int)(k + 1), k2 = (int)(k + jb);
        if (k > 0) {
            int nc = k;
            slaswp_(&nc, Af, &ld, &k1, &k2, ipiv, &inc1);
        }
        if (rem > 0) {
            int nc = rem;
            slaswp_(&nc, Af + (size_t)(k + jb) * (size_t)ld, &ld, &k1, &k2, ipiv, &inc1);
        }
        info_out->swap_ms += now_ms() - t0;

        if (rem <= 0) break;

        /* 3. Compute U12 via unit-lower FP32 TRSM (1-level BF16 recursion for jb > 1024) */
        t0 = now_ms();
        if (use_bf16 && native_bf16 && jb > 1024 && rem >= 4096) {
            int j1 = (jb / 2) & ~31;
            int j2 = jb - j1;
            float *L11 = Af + (size_t)k * (size_t)ld + (size_t)k;
            float *L21 = L11 + j1;
            float *L22 = Af + (size_t)(k + j1) * (size_t)ld + (size_t)(k + j1);
            float *U1  = Af + (size_t)(k + jb) * (size_t)ld + (size_t)k;
            float *U2  = U1 + j1;
            cblas_strsm(CblasColMajor, CblasLeft, CblasLower, CblasNoTrans, CblasUnit,
                        j1, rem, 1.0f, L11, ld, U1, ld);
            if (ozaki_bf16_update_f32(0, j2, rem, j1, L21, ld, U1, ld, U2, ld, nthreads) != 0) {
                rc = 1;
                break;
            }
            cblas_strsm(CblasColMajor, CblasLeft, CblasLower, CblasNoTrans, CblasUnit,
                        j2, rem, 1.0f, L22, ld, U2, ld);
        } else {
            cblas_strsm(CblasColMajor, CblasLeft, CblasLower, CblasNoTrans, CblasUnit,
                        jb, rem, 1.0f,
                        Af + (size_t)k * (size_t)ld + (size_t)k, ld,
                        Af + (size_t)(k + jb) * (size_t)ld + (size_t)k, ld);
        }
        info_out->trsm_ms += now_ms() - t0;

        /* A next panel may be prefactored only after its own columns are updated. */
        stage1_lu_update_t update = {
            .rem = rem, .jb = jb, .ld = ld, .threads = nthreads, .native_bf16 = native_bf16,
            .L = Af + (size_t)k * (size_t)ld + (size_t)(k + jb),
            .U = Af + (size_t)(k + jb) * (size_t)ld + (size_t)k,
            .C = Af + (size_t)(k + jb) * (size_t)ld + (size_t)(k + jb),
        };
        if (use_bf16 && rem >= 256) {
            update.use_bf16 = 1;
            if (!native_bf16) {
                double tc0 = now_ms();
                cvt_f32_colmajor_to_bf16_packed(rem, jb, update.L, ld, L_bf16, rem, nthreads);
                cvt_f32_colmajor_to_bf16_packed(jb, rem, update.U, ld, U_bf16, jb, nthreads);
                info_out->cvt_bf16_ms += now_ms() - tc0;
                update.L_bf16 = L_bf16;
                update.U_bf16 = U_bf16;
            }
        }

        const int next_jb = rem < nb ? rem : nb;
        int first_remaining = 0;
        if (la_ready && rem - next_jb >= min_la_cols) {
            double tg0 = now_ms();
            if (stage1_lu_update(&update, 0, next_jb, 0) != 0) {
                rc = 1;
                break;
            }
            info_out->trailing_ms += now_ms() - tg0;
            first_remaining = next_jb;
            int overlap_rc = stage1_lu_overlap(&update, next_jb, &layout,
                                               next_pivots, &pref_panel_info, info_out, trace);
            if (overlap_rc < 0) {
                rc = 1;
                break;
            }
            if (overlap_rc > 0) {
                have_prefactored = 1;
                continue;
            }
            la_ready = 0;
        }

        double tg0 = now_ms();
        if (stage1_lu_update(&update, first_remaining, rem - first_remaining, 0) != 0) {
            rc = 1;
            break;
        }
        info_out->trailing_ms += now_ms() - tg0;
    }

    mxp_kmp_restore_blocktime(&saved_bt);
    free(ipiv_panel);
    free(next_pivots);
    if (need_bf16_buf) mxp_pack_release(&buf_bf16);
    return rc;
}

static int stage1_factor_chol(int N, float *Af, int ld, int nb, int use_bf16,
                              int nthreads, ozaki_mxp_info_t *info_out, ozaki_mxp_stage_trace_t *trace) {
    mxp_buf_t buf_bf16;
    memset(&buf_bf16, 0, sizeof(buf_bf16));
    MKL_BF16 *L_bf16 = NULL;

    const int native_bf16 = stage1_native_bf16();
    const int need_bf16_buf = (use_bf16 && !native_bf16);
    if (need_bf16_buf) {
        size_t one_bytes = (((size_t)N * (size_t)nb * sizeof(MKL_BF16) + 63u) / 64u) * 64u;
        if (mxp_pack_acquire(&buf_bf16, one_bytes, 1) != 0) return -1;
        L_bf16 = (MKL_BF16 *)buf_bf16.ptr;
    }

    const int pnt = (nthreads > 24) ? 24 : (nthreads > 0 ? nthreads : 1);
    char uplo_l = 'L';
    int rc = 0;

    for (int k = 0; k < N; k += nb) {
        int jb = (k + nb <= N) ? nb : (N - k);
        int rem = N - (k + jb);

        /* 1. Raw Fortran FP32 lower panel Cholesky capped at 24T (1.08 ms vs 1.51 ms at 64T) */
        double t0 = now_ms();
        int jp = jb, pinfo = 0;
        int prev_nt = mkl_set_num_threads_local(pnt);
        trace->lapack_panels++;
        spotrf_(&uplo_l, &jp, Af + (size_t)k * (size_t)ld + (size_t)k, &ld, &pinfo);
        (void)mkl_set_num_threads_local(prev_nt);
        info_out->panel_ms += now_ms() - t0;
        if (pinfo != 0) {
            rc = 1;
            break;
        }
        for (int p = 0; p < jb; ++p) {
            float l_pp = Af[(size_t)(k + p) * (size_t)ld + (size_t)(k + p)];
            if (!isfinite((double)l_pp) || l_pp <= 0.0f) {
                rc = 1;
                break;
            }
        }
        if (rc != 0) break;

        if (rem <= 0) break;

        /* 2. Compute L21 via FP32 TRSM (1-level BF16 recursion for jb > 1024) */
        t0 = now_ms();
        if (use_bf16 && native_bf16 && jb > 1024 && rem >= 4096) {
            int j1 = (jb / 2) & ~31;
            int j2 = jb - j1;
            float *L11  = Af + (size_t)k * (size_t)ld + (size_t)k;
            float *L21d = L11 + j1;
            float *L22  = Af + (size_t)(k + j1) * (size_t)ld + (size_t)(k + j1);
            float *X1   = Af + (size_t)k * (size_t)ld + (size_t)(k + jb);
            float *X2   = Af + (size_t)(k + j1) * (size_t)ld + (size_t)(k + jb);
            cblas_strsm(CblasColMajor, CblasRight, CblasLower, CblasTrans, CblasNonUnit,
                        rem, j1, 1.0f, L11, ld, X1, ld);
            if (ozaki_bf16_update_f32(1, rem, j2, j1, X1, ld, L21d, ld, X2, ld, nthreads) != 0) {
                rc = 1;
                break;
            }
            cblas_strsm(CblasColMajor, CblasRight, CblasLower, CblasTrans, CblasNonUnit,
                        rem, j2, 1.0f, L22, ld, X2, ld);
        } else {
            cblas_strsm(CblasColMajor, CblasRight, CblasLower, CblasTrans, CblasNonUnit,
                        rem, jb, 1.0f,
                        Af + (size_t)k * (size_t)ld + (size_t)k, ld,
                        Af + (size_t)k * (size_t)ld + (size_t)(k + jb), ld);
        }
        info_out->trsm_ms += now_ms() - t0;

        /* 3. Lower-triangular BF16 trailing update A22_lower -= L21 * L21^T */
        if (use_bf16 && rem >= 256) {
            if (native_bf16) {
                double tg0 = now_ms();
                const float *L21 = Af + (size_t)k * (size_t)ld + (size_t)(k + jb);
                if (ozaki_bf16_update_f32(2, rem, rem, jb, L21, ld, L21, ld,
                                          Af + (size_t)(k + jb) * (size_t)ld + (size_t)(k + jb),
                                          ld, nthreads) != 0) {
                    rc = 1;
                }
                info_out->trailing_ms += now_ms() - tg0;
            } else {
                double tc0 = now_ms();
                cvt_f32_colmajor_to_bf16_packed(rem, jb,
                                                Af + (size_t)k * (size_t)ld + (size_t)(k + jb), ld,
                                                L_bf16, rem, nthreads);
                info_out->cvt_bf16_ms += now_ms() - tc0;

                double tg0 = now_ms();
                int tb = (rem >= 8192) ? 2048 : ((rem >= 4096) ? 1024 : ((rem >= 1024) ? 512 : 256));
                for (int jj = 0; jj < rem; jj += tb) {
                    int n_blk = (jj + tb <= rem) ? tb : (rem - jj);
                    int m_strip = rem - jj;
                    if (m_strip >= 256 && n_blk >= 128) {
                        cblas_gemm_bf16bf16f32(
                            CblasColMajor, CblasNoTrans, CblasTrans,
                            m_strip, n_blk, jb, -1.0f, L_bf16 + jj, rem, L_bf16 + jj, rem, 1.0f,
                            Af + (size_t)(k + jb + jj) * (size_t)ld + (size_t)(k + jb + jj), ld);
                    } else {
                        cblas_ssyrk(
                            CblasColMajor, CblasLower, CblasNoTrans,
                            n_blk, jb, -1.0f,
                            Af + (size_t)k * (size_t)ld + (size_t)(k + jb + jj), ld,
                            1.0f,
                            Af + (size_t)(k + jb + jj) * (size_t)ld + (size_t)(k + jb + jj), ld);
                        if (m_strip > n_blk) {
                            cblas_sgemm(
                                CblasColMajor, CblasNoTrans, CblasTrans,
                                m_strip - n_blk, n_blk, jb, -1.0f,
                                Af + (size_t)k * (size_t)ld + (size_t)(k + jb + jj + n_blk), ld,
                                Af + (size_t)k * (size_t)ld + (size_t)(k + jb + jj), ld,
                                1.0f,
                                Af + (size_t)(k + jb + jj) * (size_t)ld + (size_t)(k + jb + jj + n_blk), ld);
                        }
                    }
                }
                info_out->trailing_ms += now_ms() - tg0;
            }
            if (rc != 0) break;
        } else {
            double tg0 = now_ms();
            cblas_ssyrk(CblasColMajor, CblasLower, CblasNoTrans,
                        rem, jb, -1.0f,
                        Af + (size_t)k * (size_t)ld + (size_t)(k + jb), ld,
                        1.0f, Af + (size_t)(k + jb) * (size_t)ld + (size_t)(k + jb), ld);
            info_out->trailing_ms += now_ms() - tg0;
        }
    }

    if (need_bf16_buf) mxp_pack_release(&buf_bf16);
    return rc;
}

#endif
