#define _GNU_SOURCE

#include "bench_standalone.h"
#include "ozaki_blas.h"

static const char *numa_mode_str(ozaki_numa_mode_t m) {
    if (m == OZAKI_NUMA_SINGLE) return "single";
    if (m == OZAKI_NUMA_DUAL)   return "dual";
    return "auto";
}

/* ============================================================================
 * Phase 40 E4: Verified EMR Core PMU TMA / Stall / LLC-Miss Counters (inherit=1)
 * Source: intel/perfmon/EMR/events/emeraldrapids_core.json (Family 6, Model 207)
 *   Fixed 0: PERF_COUNT_HW_INSTRUCTIONS
 *   Fixed 1: PERF_COUNT_HW_CPU_CYCLES
 *   Fixed 3: TOPDOWN.SLOTS                (EC=0x00, UM=0x04 -> 0x0400)
 *   GP 0   : TOPDOWN.BACKEND_BOUND_SLOTS  (EC=0xa4, UM=0x02 -> 0x02a4)
 *   GP 1   : TOPDOWN.MEMORY_BOUND_SLOTS   (EC=0xa4, UM=0x10 -> 0x10a4)
 *   GP 2   : CYCLE_ACTIVITY.STALLS_TOTAL  (EC=0xa3, UM=0x04, CM=4  -> 0x040004a3)
 *   GP 3   : CYCLE_ACTIVITY.STALLS_MEM_ANY(EC=0xa3, UM=0x14, CM=20 -> 0x140014a3)
 *   GP 4   : CYCLE_ACTIVITY.STALLS_L1D_MISS(EC=0xa3, UM=0x0c, CM=12 -> 0x0c000ca3)
 *   GP 5   : CYCLE_ACTIVITY.STALLS_L2_MISS(EC=0xa3, UM=0x05, CM=5  -> 0x050005a3)
 *   GP 6   : CYCLE_ACTIVITY.STALLS_L3_MISS(EC=0xa3, UM=0x06, CM=6  -> 0x060006a3)
 *   GP 7   : LONGEST_LAT_CACHE.MISS       (EC=0x2e, UM=0x41 -> 0x412e)
 *   GP 8   : EXE.AMX_BUSY                 (EC=0xb7, UM=0x02 -> 0x02b7)
 * ============================================================================ */
enum {
    TMA_CYC = 0,
    TMA_INS,
    TMA_SLOTS,
    TMA_BE_BOUND,
    TMA_MEM_BOUND,
    TMA_STALLS_TOT,
    TMA_STALLS_MEM,
    TMA_STALLS_L1D,
    TMA_STALLS_L2,
    TMA_STALLS_L3,
    TMA_LLC_MISS,
    TMA_AMX_BUSY,
    TMA_EV_COUNT
};

typedef struct {
    int enabled;
    int fds[TMA_EV_COUNT];
    audit_perf_read_t s0[TMA_EV_COUNT];
    audit_perf_read_t s1[TMA_EV_COUNT];
} tma_pmu_t;

static int tma_open_ev(uint32_t type, uint64_t config) {
#ifdef __linux__
    struct perf_event_attr pe;
    memset(&pe, 0, sizeof(pe));
    pe.type = type;
    pe.size = sizeof(pe);
    pe.config = config;
    pe.disabled = 0;
    pe.exclude_kernel = 1;
    pe.exclude_hv = 1;
    pe.inherit = 1;
    pe.read_format = PERF_FORMAT_TOTAL_TIME_ENABLED | PERF_FORMAT_TOTAL_TIME_RUNNING;
    long fd = syscall(__NR_perf_event_open, &pe, 0, -1, -1, 0);
    return (fd >= 0) ? (int)fd : -1;
#else
    (void)type; (void)config;
    return -1;
#endif
}

static void tma_init(tma_pmu_t *t, int enable) {
    memset(t, 0, sizeof(*t));
    for (int i = 0; i < TMA_EV_COUNT; ++i) t->fds[i] = -1;
    t->enabled = enable ? 1 : 0;
    if (!t->enabled) return;
    t->fds[TMA_CYC]         = tma_open_ev(PERF_TYPE_HARDWARE, PERF_COUNT_HW_CPU_CYCLES);
    t->fds[TMA_INS]         = tma_open_ev(PERF_TYPE_HARDWARE, PERF_COUNT_HW_INSTRUCTIONS);
    t->fds[TMA_SLOTS]       = tma_open_ev(PERF_TYPE_RAW, 0x0400ULL);
    t->fds[TMA_BE_BOUND]    = tma_open_ev(PERF_TYPE_RAW, 0x02a4ULL);
    t->fds[TMA_MEM_BOUND]   = tma_open_ev(PERF_TYPE_RAW, 0x10a4ULL);
    t->fds[TMA_STALLS_TOT]  = tma_open_ev(PERF_TYPE_RAW, (4ULL  << 24) | 0x04a3ULL);
    t->fds[TMA_STALLS_MEM]  = tma_open_ev(PERF_TYPE_RAW, (20ULL << 24) | 0x14a3ULL);
    t->fds[TMA_STALLS_L1D]  = tma_open_ev(PERF_TYPE_RAW, (12ULL << 24) | 0x0ca3ULL);
    t->fds[TMA_STALLS_L2]   = tma_open_ev(PERF_TYPE_RAW, (5ULL  << 24) | 0x05a3ULL);
    t->fds[TMA_STALLS_L3]   = tma_open_ev(PERF_TYPE_RAW, (6ULL  << 24) | 0x06a3ULL);
    t->fds[TMA_LLC_MISS]    = tma_open_ev(PERF_TYPE_RAW, 0x412eULL);
    t->fds[TMA_AMX_BUSY]    = tma_open_ev(PERF_TYPE_RAW, 0x02b7ULL);
}

static void tma_destroy(tma_pmu_t *t) {
    for (int i = 0; i < TMA_EV_COUNT; ++i) {
        if (t->fds[i] >= 0) { close(t->fds[i]); t->fds[i] = -1; }
    }
}

static void tma_start(tma_pmu_t *t) {
    if (!t->enabled) return;
    for (int i = 0; i < TMA_EV_COUNT; ++i) (void)audit_read_perf_fd(t->fds[i], &t->s0[i]);
}

static void tma_stop(tma_pmu_t *t) {
    if (!t->enabled) return;
    for (int i = 0; i < TMA_EV_COUNT; ++i) (void)audit_read_perf_fd(t->fds[i], &t->s1[i]);
}

static double tma_delta(const tma_pmu_t *t, int idx, double *out_mux) {
    uint64_t dv = (t->s1[idx].value >= t->s0[idx].value) ? (t->s1[idx].value - t->s0[idx].value) : 0;
    uint64_t de = (t->s1[idx].time_enabled >= t->s0[idx].time_enabled) ? (t->s1[idx].time_enabled - t->s0[idx].time_enabled) : 0;
    uint64_t dr = (t->s1[idx].time_running >= t->s0[idx].time_running) ? (t->s1[idx].time_running - t->s0[idx].time_running) : 0;
    if (out_mux) *out_mux = (de > 0) ? ((double)dr / (double)de) : 0.0;
    if (dr > 0 && de > 0) return (double)dv * ((double)de / (double)dr);
    return (double)dv;
}

static inline int run_gemm(ozaki_blas_ctx_t *ctx, const standalone_matrices_t *m,
                           int n, int s, int prepack, ozaki_amx_profile_t *prof) {
    if (prepack)
        return ozaki_numa_dgemm_prepacked_b(ctx, OZAKI_NO_TRANS, n, n, n,
                                             1.0, m->a.data, n, 0.0, m->c.data, n, s, NULL, prof);
    return ozaki_numa_dgemm_ex(ctx, OZAKI_NO_TRANS, OZAKI_NO_TRANS, n, n, n,
                               1.0, m->a.data, n, m->b.data, n, 0.0, m->c.data, n, s, NULL, prof);
}

int main(int argc, char **argv) {
    if (ozaki_amx_request_perm() != 0) {
        fprintf(stderr, "ERROR: AMX permission request failed\n");
        return 1;
    }

    audit_cpu_topo_t topo;
    audit_detect_cpu_topo(&topo);

    standalone_options_t o = standalone_defaults(topo.total_cpus, -1.0);
    ozaki_numa_mode_t numa_mode = OZAKI_NUMA_AUTO;
    ozaki_dual_b_mode_t dual_b_mode = OZAKI_DUAL_B_DUP;
    int dual_b_override = 0;
    int extra_flags = -1;
    int prepack = 0;
    int s_list[STANDALONE_MAX_CASES] = {16};
    int ns = 1;
    int exact_bits = 0;
    int enable_tma = 0;

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--numa") == 0 && i + 1 < argc) {
            const char *v = argv[++i];
            if (strcmp(v, "single") == 0) numa_mode = OZAKI_NUMA_SINGLE;
            else if (strcmp(v, "dual") == 0) numa_mode = OZAKI_NUMA_DUAL;
            else if (strcmp(v, "auto") == 0) numa_mode = OZAKI_NUMA_AUTO;
            else {
                fprintf(stderr, "ERROR: invalid --numa (use auto|single|dual)\n");
                return 2;
            }
        } else if (strcmp(argv[i], "--s") == 0 && i + 1 < argc) {
            ns = client_list(argv[++i], s_list, STANDALONE_MAX_CASES, 0, OZAKI_MAX_MODULI);
            if (!ns) return 2;
            for (int j = 0; j < ns; ++j)
                if (s_list[j] == 1) return 2;  /* 0 is adaptive, explicit s starts at 2 */
        } else if (strcmp(argv[i], "--dual-b") == 0 && i + 1 < argc) {
            const char *v = argv[++i];
            dual_b_override = 1;
            if (strcmp(v, "split") == 0) dual_b_mode = OZAKI_DUAL_B_SPLIT;
            else if (strcmp(v, "dup") == 0) dual_b_mode = OZAKI_DUAL_B_DUP;
            else {
                fprintf(stderr, "ERROR: invalid --dual-b (use dup|split)\n");
                return 2;
            }
        } else if (strcmp(argv[i], "--prepack") == 0 && i + 1 < argc) {
            prepack = atoi(argv[++i]) ? 1 : 0;
        } else if (strcmp(argv[i], "--extra-flags") == 0 && i + 1 < argc) {
            extra_flags = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--exact-bits") == 0) {
            exact_bits = 1;
        } else if (strcmp(argv[i], "--tma") == 0 && i + 1 < argc) {
            enable_tma = atoi(argv[++i]) ? 1 : 0;
        } else if (i + 1 < argc && standalone_option(&o, argv[i], argv[i + 1])) {
            ++i;
        } else {
            fprintf(stderr, "Usage: %s [--mem node0|split|interleave] [--threads T] "
                            "[--numa auto|single|dual] [--sizes N1,N2,...] [--s 0|S1,S2,...] "
                            "[--dual-b dup|split] [--prepack 0|1] [--extra-flags F] [--tma 0|1] "
                            "[--warmup W] [--iters I] [--steady-sec S] [--pre-steady-sec P] "
                            "[--tag NAME] [--save-ref FILE] [--check-ref FILE] [--exact-bits] [--tol E]\n", argv[0]);
            return 2;
        }
    }

    const double pre_steady_sec = standalone_settle(&o);

    /* Keep process mempolicy default so socket-local Ozaki plans stay NUMA-local,
     * while A, B, C are explicitly mbind()'d per --mem node0|split|interleave. */
    (void)audit_set_process_mempolicy(AUDIT_MEM_NODE0, &topo);

    /* Open perf_event_open (inherit=1) BEFORE creating Ozaki persistent worker pools */
    audit_telemetry_t tel;
    audit_telemetry_init(&tel, &topo);
    tma_pmu_t tma;
    tma_init(&tma, enable_tma);

    printf("# AUDIT_META engine=ozaki_amx numa_mode=%s dual_b=%s prepack=%d extra_flags=%d\n",
           numa_mode_str(numa_mode),
           dual_b_override ? (dual_b_mode == OZAKI_DUAL_B_SPLIT ? "split" : "dup") : "default(dup)",
           prepack, extra_flags);
    printf("# AUDIT_TOPO req_threads=%d aff_cpus=%d nodes=%d s0_cpus=%d s1_cpus=%d "
           "mem=%s tsc_ghz=%.4f perf_hw=%d rapl=%d\n",
           o.threads, topo.total_cpus, topo.num_nodes, topo.n_sock0, topo.n_sock1,
           audit_mem_policy_str(o.mem), tel.tsc_ghz, tel.perf_ok, tel.rapl_readable);
    fflush(stdout);

    int exit_rc = 0;

    for (int si = 0; si < o.nsizes; ++si) {
        int N = o.sizes[si];
        size_t elems = (size_t)N * (size_t)N;
        double ops = 2.0 * (double)N * (double)N * (double)N;

        double tp0 = audit_now_ms();
        ozaki_blas_ctx_t *ctx = ozaki_blas_ctx_create(o.threads, numa_mode, N, N, N, 16);
        double plan_ms = audit_now_ms() - tp0;
        if (!ctx) {
            fprintf(stderr, "ERROR: ozaki_blas_ctx_create failed for N=%d threads=%d\n", N, o.threads);
            exit_rc = 1;
            break;
        }
        if (dual_b_override) ozaki_blas_ctx_set_dual_b_mode(ctx, dual_b_mode);
        if (extra_flags >= 0) ozaki_blas_ctx_set_extra_flags(ctx, extra_flags);

        int actual_nt = ozaki_blas_ctx_num_threads(ctx);
        int nt0 = ozaki_blas_ctx_threads_sock0(ctx);
        int nt1 = ozaki_blas_ctx_threads_sock1(ctx);

        standalone_matrices_t mat;
        if (standalone_init(&mat, N, o.mem, &topo)) {
            ozaki_blas_ctx_destroy(ctx);
            exit_rc = 1;
            break;
        }

        for (int s_idx = 0; s_idx < ns; ++s_idx) {
            int s = s_list[s_idx];
            double prepack_ms = 0.0;

            if (prepack) {
                if (ozaki_numa_prepack_b(ctx, OZAKI_NO_TRANS, N, N, mat.b.data, N, s, NULL) != 0) {
                    fprintf(stderr, "ERROR: ozaki_numa_prepack_b warmup failed N=%d s=%d\n", N, s);
                    exit_rc = 1;
                    break;
                }
                double pp0 = audit_now_ms();
                if (ozaki_numa_prepack_b(ctx, OZAKI_NO_TRANS, N, N, mat.b.data, N, s, NULL) != 0) {
                    fprintf(stderr, "ERROR: ozaki_numa_prepack_b timed failed N=%d s=%d\n", N, s);
                    exit_rc = 1;
                    break;
                }
                prepack_ms = audit_now_ms() - pp0;
            }

            /* Warmup iterations */
            for (int w = 0; w < o.warmup; ++w) {
                int rc = run_gemm(ctx, &mat, N, s, prepack, NULL);
                if (rc != 0) {
                    fprintf(stderr, "ERROR: Ozaki warmup failed N=%d s=%d rc=%d\n", N, s, rc);
                    exit_rc = 1;
                    break;
                }
            }
            if (exit_rc != 0) break;

            /* Optional pre-steady settle window */
            if (pre_steady_sec > 0.0) {
                double ts0 = audit_now_sec();
                while (audit_now_sec() - ts0 < pre_steady_sec) {
                    int rc = run_gemm(ctx, &mat, N, s, prepack, NULL);
                    if (rc != 0) {
                        exit_rc = 1;
                        break;
                    }
                }
                if (exit_rc != 0) break;
            }

            int cap = (o.steady_sec > 0.0) ? 4096 : o.iters;
            double *times_ms = (double *)malloc((size_t)cap * sizeof(double));
            ozaki_amx_profile_t *profs = (ozaki_amx_profile_t *)calloc((size_t)cap, sizeof(ozaki_amx_profile_t));
            if (!times_ms || !profs) {
                free(times_ms);
                free(profs);
                exit_rc = 1;
                break;
            }
            int n_done = 0;

            audit_telemetry_start(&tel, (o.steady_sec > 0.0) ? 1 : 0);
            tma_start(&tma);
            double win0 = audit_now_sec();
            do {
                if (n_done == cap) {
                    if (cap > INT_MAX / 2) { exit_rc = 1; break; }
                    cap *= 2;
                    double *t = realloc(times_ms, (size_t)cap * sizeof(*t));
                    if (!t) { exit_rc = 1; break; }
                    times_ms = t;
                    ozaki_amx_profile_t *p = realloc(profs, (size_t)cap * sizeof(*p));
                    if (!p) { exit_rc = 1; break; }
                    profs = p;
                }
                memset(&profs[n_done], 0, sizeof(profs[n_done]));
                double t0 = audit_now_ms();
                int rc = run_gemm(ctx, &mat, N, s, prepack, &profs[n_done]);
                double dt = audit_now_ms() - t0;
                if (rc) { exit_rc = 1; break; }
                times_ms[n_done++] = dt;
            } while (o.steady_sec > 0.0 ? audit_now_sec() - win0 < o.steady_sec : n_done < o.iters);
            double win_wall_s = audit_now_sec() - win0;
            tma_stop(&tma);
            audit_telemetry_stop(&tel);

            if (exit_rc != 0 || n_done <= 0) {
                free(times_ms);
                free(profs);
                break;
            }

            audit_stats_t st = audit_compute_stats(times_ms, n_done);
            if (st.n != n_done) {
                free(times_ms);
                free(profs);
                exit_rc = 1;
                break;
            }
            /* Pick representative profile closest to median call duration */
            int med_idx = 0;
            double best_diff = fabs(times_ms[0] - st.median_ms);
            for (int r = 1; r < n_done; ++r) {
                double d = fabs(times_ms[r] - st.median_ms);
                if (d < best_diff) {
                    best_diff = d;
                    med_idx = r;
                }
            }
            ozaki_amx_profile_t mp = profs[med_idx];
            double gf_med  = (st.median_ms > 0.0) ? (ops / (st.median_ms * 1e6)) : 0.0;
            double gf_mean = (st.mean_ms > 0.0)   ? (ops / (st.mean_ms * 1e6))   : 0.0;
            double gf_max  = (st.min_ms > 0.0)    ? (ops / (st.min_ms * 1e6))    : 0.0;
            int s_for_tops = (s > 0) ? s : 16;
            if (s == 0 && !prepack) {
                ozaki_amx_plan_t *p0 = NULL;
                if (ozaki_numa_get_plans_internal(ctx, 0, &p0, NULL) == 0 && p0 != NULL) {
                    ozaki_amx_mat_stats_t sa, sb;
                    if (ozaki_amx_scan_ab_pair_stats_f64(
                            p0, OZAKI_NO_TRANS, N, N, mat.a.data, N,
                            OZAKI_NO_TRANS, N, 0, N, mat.b.data, N,
                            &sa, &sb, NULL, NULL, 0) == 0) {
                        int sel = ozaki_amx_select_s_from_stats(N, &sa, &sb, 1);
                        if (sel > 0) s_for_tops = sel;
                    }
                }
            }
            double amx_tops = (mp.amx_gemm_mod_ms > 0.0)
                ? (((double)s_for_tops * ops) / (mp.amx_gemm_mod_ms * 1e9))
                : 0.0;
            /* A larger s can grow the plan during prepack or GEMM. */
            double ws_mib = (double)ozaki_blas_ctx_workspace_bytes(ctx) / (1024.0 * 1024.0);
            double c_fnorm = audit_frob_norm(mat.c.data, elems);

            char ref_buf[128];
            double tol = o.ref_tol > 0.0 ? o.ref_tol : (s == 14 ? 1e-13 : 1e-14);
            if (standalone_reference(&o, si == o.nsizes - 1, s_idx == ns - 1, exact_bits, tol,
                                     mat.c.data, elems, ref_buf)) exit_rc = 1;

            char rapl_buf[32];
            if (tel.rapl_valid) {
                snprintf(rapl_buf, sizeof(rapl_buf), "%.1f", tel.rapl_total_w);
            } else {
                snprintf(rapl_buf, sizeof(rapl_buf), "NA(root_only)");
            }

            printf("AUDIT_ROW engine=%s tag=%s threads=%d topo=%d+%d order=row mem=%s N=%d s=%d "
                   "calls=%d wall_s=%.3f min_ms=%.3f med_ms=%.3f mean_ms=%.3f p90_ms=%.3f max_ms=%.3f iqr_ms=%.3f "
                   "gf_med=%.1f gf_mean=%.1f gf_peak=%.1f "
                   "enc_a_ms=%.2f scale_b_ms=%.2f enc_b_ms=%.2f amx_ms=%.2f crt_ms=%.2f amx_tops=%.2f "
                   "plan_ms=%.2f prepack_ms=%.2f ws_mib=%.1f "
                   "f_hw_ghz=%.3f aperf_ghz=%.3f temp_s0=%.1f temp_s1=%.1f rapl_w=%s "
                   "c_norm=%.6e %s\n",
                   prepack ? "ozaki_prepack" : "ozaki_amx", o.tag, actual_nt, nt0, nt1,
                   audit_mem_policy_str(o.mem), N, s,
                   n_done, win_wall_s, st.min_ms, st.median_ms, st.mean_ms, st.p90_ms, st.max_ms, st.iqr_ms,
                   gf_med, gf_mean, gf_max,
                   mp.encode_pack_a_ms, mp.scale_b_ms, mp.encode_pack_b_ms,
                   mp.amx_gemm_mod_ms, mp.ifma_crt_ms, amx_tops,
                   plan_ms, prepack_ms, ws_mib,
                   tel.f_hw_ghz, tel.aperf_mean_ghz, tel.temp_s0_c, tel.temp_s1_c, rapl_buf,
                   c_fnorm, ref_buf);
            fflush(stdout);

            if (tma.enabled) {
                double vals[TMA_EV_COUNT];
                double min_mux = 1.0;
                for (int ei = 0; ei < TMA_EV_COUNT; ++ei) {
                    double mx = 1.0;
                    vals[ei] = tma_delta(&tma, ei, &mx);
                    if (tma.fds[ei] >= 0 && mx < min_mux) min_mux = mx;
                }
                double cyc = vals[TMA_CYC];
                double slots = (vals[TMA_SLOTS] > 0.0) ? vals[TMA_SLOTS] : (6.0 * cyc);
                double ipc = (cyc > 0.0) ? (vals[TMA_INS] / cyc) : 0.0;
                double be_pct = (slots > 0.0) ? (vals[TMA_BE_BOUND] / slots * 100.0) : 0.0;
                double mb_pct = (slots > 0.0) ? (vals[TMA_MEM_BOUND] / slots * 100.0) : 0.0;
                double st_tot = (cyc > 0.0) ? (vals[TMA_STALLS_TOT] / cyc * 100.0) : 0.0;
                double st_mem = (cyc > 0.0) ? (vals[TMA_STALLS_MEM] / cyc * 100.0) : 0.0;
                double st_l1d = (cyc > 0.0) ? (vals[TMA_STALLS_L1D] / cyc * 100.0) : 0.0;
                double st_l2  = (cyc > 0.0) ? (vals[TMA_STALLS_L2] / cyc * 100.0) : 0.0;
                double st_l3  = (cyc > 0.0) ? (vals[TMA_STALLS_L3] / cyc * 100.0) : 0.0;
                double amx_b  = (cyc > 0.0) ? (vals[TMA_AMX_BUSY] / cyc * 100.0) : 0.0;
                double llc_per_call = vals[TMA_LLC_MISS] / (double)n_done;
                double dram_gb_call = (llc_per_call * 64.0) * 1e-9;
                double dram_gbs     = (vals[TMA_LLC_MISS] * 64.0) / (win_wall_s * 1e9);
                printf("TMA_ROW tag=%s threads=%d N=%d s=%d calls=%d ipc=%.3f "
                       "be_bound_pct=%.2f mem_bound_pct=%.2f stalls_total_pct=%.2f "
                       "stalls_mem_pct=%.2f stalls_l1d_pct=%.2f stalls_l2_pct=%.2f stalls_l3_pct=%.2f amx_busy_pct=%.2f "
                       "llc_miss_per_call=%.3e dram_proxy_gb_call=%.2f dram_proxy_gbs=%.1f min_mux=%.2f\n",
                       o.tag, actual_nt, N, s, n_done, ipc,
                       be_pct, mb_pct, st_tot, st_mem, st_l1d, st_l2, st_l3, amx_b,
                       llc_per_call, dram_gb_call, dram_gbs, min_mux);
                fflush(stdout);
            }

            free(times_ms);
            free(profs);
        }

        standalone_free(&mat);
        ozaki_blas_ctx_destroy(ctx);
        if (exit_rc != 0) break;
    }

    tma_destroy(&tma);
    audit_telemetry_destroy(&tel);
    return exit_rc;
}
