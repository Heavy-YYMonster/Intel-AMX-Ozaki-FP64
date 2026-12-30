/* Sustained real DGEMM with identical shapes, inputs and CPU sets. */
#include "bench_audit_common.h"
#include "ozaki_avx512_fp64.h"
#include "ozaki_blas.h"
#ifdef BENCH_V2_HAVE_ACCU
#include "ozaki_scaling.h"
#include "test_v2_refb.h"
#endif

typedef struct {
    int n, s, accu, pinned;
    const double *a, *b;
    double *c;
    ozaki_blas_ctx_t *ctx;
    ozaki_amx_plan_t *plan0, *plan1;
    ozaki_amx_config_t cfg;
    int ml3, flags;
} gemm_case_t;

static int run_gemm(const gemm_case_t *g, ozaki_amx_profile_t *profile) {
    const int n = g->n;
    if (g->s == 0) {
        return ozaki_avx512_dgemm_dual(g->plan0, g->plan1, OZAKI_ROW_MAJOR, 0, 0,
                                       (size_t)n, (size_t)n, (size_t)n, 1.0,
                                       g->a, (size_t)n, g->b, (size_t)n, 0.0, g->c, (size_t)n);
    }
#ifdef BENCH_V2_HAVE_ACCU
    if (g->accu) {
        return ozaki_amx_dgemm_accu_ex(g->plan0, OZAKI_NO_TRANS, OZAKI_NO_TRANS, n, n, n, 1.0,
                                       g->a, n, g->b, n, 0.0, g->c, n, g->s,
                                       &g->cfg, 0, g->ml3, g->flags, profile);
    }
    if (g->pinned) {
        return ozaki_amx_dgemm_ex(g->plan0, OZAKI_NO_TRANS, OZAKI_NO_TRANS, n, n, n, 1.0,
                                  g->a, n, g->b, n, 0.0, g->c, n, g->s,
                                  &g->cfg, 0, g->ml3, g->flags, profile);
    }
#endif
    return ozaki_numa_dgemm_ex(g->ctx, OZAKI_NO_TRANS, OZAKI_NO_TRANS, n, n, n, 1.0,
                               g->a, n, g->b, n, 0.0, g->c, n, g->s, NULL, profile);
}

static int check_samples(const gemm_case_t *g) {
    enum { SAMPLES = 4 };
    const int n = g->n;
    const int index[] = {0, n / 3, n / 2, n - 1};
    double *a = malloc((size_t)SAMPLES * n * sizeof(*a));
    double *b = malloc((size_t)n * SAMPLES * sizeof(*b));
    double ref[SAMPLES * SAMPLES];
    if (!a || !b) {
        free(a);
        free(b);
        return -1;
    }
    for (int i = 0; i < SAMPLES; ++i) {
        memcpy(a + (size_t)i * n, g->a + (size_t)index[i] * n, (size_t)n * sizeof(*a));
        for (int k = 0; k < n; ++k) b[(size_t)k * SAMPLES + i] = g->b[(size_t)k * n + index[i]];
    }
    int rc = 0;
#ifdef BENCH_V2_HAVE_ACCU
    if (g->accu) {
        ozaki_amx_moduli_t tbl;
        int32_t mu[SAMPLES], nu[SAMPLES];
        const int32_t *global_mu = ozaki_amx_plan_mu(g->plan0);
        const int32_t *global_nu = ozaki_amx_plan_nu(g->plan0);
        for (int i = 0; i < SAMPLES; ++i) {
            mu[i] = global_mu[index[i]];
            nu[i] = global_nu[index[i]];
        }
        rc = ozaki_amx_init_moduli(g->s, &tbl);
        if (rc == 0) rc = test_refb_scaled(SAMPLES, SAMPLES, n, a, b, mu, nu, &tbl, ref);
    } else
#endif
    if (g->s) rc = ozaki_ref_dgemm(SAMPLES, SAMPLES, n, a, b, ref, g->s);
    int bit_diffs = 0;
    double max_scaled_error = 0.0;
    if (rc == 0) {
        for (int i = 0; i < SAMPLES; ++i) {
            for (int j = 0; j < SAMPLES; ++j) {
                const double got = g->c[(size_t)index[i] * n + index[j]];
                long double dot = 0.0L, sum_abs = 0.0L;
                for (int k = 0; k < n; ++k) {
                    long double term = (long double)a[(size_t)i * n + k] * b[(size_t)k * SAMPLES + j];
                    dot += term;
                    sum_abs += fabsl(term);
                }
                const double error = (double)(fabsl(got - dot) / sum_abs);
                if (!isfinite(error)) rc = -1;
                if (error > max_scaled_error) max_scaled_error = error;
                if (g->s) bit_diffs += memcmp(&got, &ref[i * SAMPLES + j], sizeof(got)) != 0;
            }
        }
    }
    if (rc == 0) {
        if (g->s) printf(" refb_samples=%d bit_diffs=%d", SAMPLES * SAMPLES, bit_diffs);
        if (g->accu) printf(" refb_shifts=full_matrix_production");
        printf(" dot_samples=%d max_abs_error_over_sum_abs_products=%.6e", SAMPLES * SAMPLES, max_scaled_error);
    }
    free(a);
    free(b);
    return rc == 0 && bit_diffs == 0 ? 0 : -1;
}

static int measure(const gemm_case_t *g, audit_telemetry_t *telemetry,
                   int threads, int repeat, double pre_seconds, double seconds, int min_calls) {
    enum { MAX_CALLS = 4096 };
    double times[MAX_CALLS];
    ozaki_amx_profile_t profiles[MAX_CALLS];
    const double init_start = audit_now_sec();
    ozaki_amx_reset_fallback_count();
    if (run_gemm(g, NULL) != 0 || run_gemm(g, NULL) != 0) return -1;
    const double init_seconds = audit_now_sec() - init_start;
    const double pre_start = audit_now_sec();
    while (audit_now_sec() - pre_start < pre_seconds) {
        if (run_gemm(g, NULL) != 0) return -1;
    }
    const double pre_elapsed = audit_now_sec() - pre_start;
    int calls = 0, rc;
    audit_telemetry_start(telemetry, 1);
    const double start = audit_now_sec();
    do {
        memset(&profiles[calls], 0, sizeof(profiles[calls]));
        const double call_start = audit_now_sec();
        rc = run_gemm(g, &profiles[calls]);
        times[calls++] = (audit_now_sec() - call_start) * 1e3;
    } while (rc == 0 && calls < MAX_CALLS && (calls < min_calls || audit_now_sec() - start < seconds));
    const double elapsed = audit_now_sec() - start;
    audit_telemetry_stop(telemetry);
    if (rc != 0 || elapsed < seconds || calls < min_calls) return -1;

    const audit_stats_t stats = audit_compute_stats(times, calls);
    if (stats.n != calls || !(stats.median_ms > 0.0)) return -1;
    int representative = 0;
    for (int i = 1; i < calls; ++i) {
        if (fabs(times[i] - stats.median_ms) < fabs(times[representative] - stats.median_ms)) representative = i;
    }
    const ozaki_amx_profile_t *p = &profiles[representative];
    const double ops = 2.0 * g->n * g->n * g->n;
    const uint64_t fallbacks = ozaki_amx_fallback_count();
    const size_t workspace = g->pinned ? ozaki_amx_plan_workspace_bytes(g->plan0)
                                     : ozaki_blas_ctx_workspace_bytes(g->ctx);
    printf("WS1_PERF engine=%s scaling=%s threads=%d n=%d s=%d repeat=%d calls=%d "
           "init_two_calls_s=%.3f pre_s=%.3f sample_s=%.3f min_calls=%d med_ms=%.6f p10_ms=%.6f p90_ms=%.6f "
           "iqr_ms=%.6f tf_s=%.6f aux_ms=%.4f enc_a_ms=%.4f scale_b_ms=%.4f enc_b_ms=%.4f "
           "amx_ms=%.4f crt_ms=%.4f f_hw_ghz=%.3f "
           "temp_s0_c=%.1f temp_s1_c=%.1f fallback_count=%llu ws_mib=%.1f",
           g->s ? "ozaki" : "native_avx512", g->accu ? "accu" : (g->s ? "fast" : "none"),
           threads, g->n, g->s, repeat, calls, init_seconds, pre_elapsed, elapsed, min_calls,
           stats.median_ms, stats.p10_ms, stats.p90_ms, stats.iqr_ms, ops / (stats.median_ms * 1e9),
           g->accu ? p->scale_a_ms : 0.0, p->encode_pack_a_ms, p->scale_b_ms, p->encode_pack_b_ms,
           p->amx_gemm_mod_ms, p->ifma_crt_ms, telemetry->f_hw_ghz,
           telemetry->temp_s0_c, telemetry->temp_s1_c, (unsigned long long)fallbacks,
           (double)workspace / 1048576.0);
    if (telemetry->rapl_valid) printf(" rapl_w=%.1f", telemetry->rapl_total_w);
    rc = check_samples(g);
    putchar('\n');
    fflush(stdout);
    return rc == 0 && fallbacks == 0 && (g->s == 0 || p->amx_gemm_mod_ms > 0.0) ? 0 : -1;
}

static int prepare_case(gemm_case_t *g, int threads, const audit_cpu_topo_t *topo) {
#ifdef BENCH_V2_HAVE_ACCU
    if (g->pinned) {
        int cpus[64];
        memcpy(cpus, topo->cpus_sock0, (size_t)topo->n_sock0 * sizeof(*cpus));
        memcpy(cpus + topo->n_sock0, topo->cpus_sock1, (size_t)topo->n_sock1 * sizeof(*cpus));
        g->plan0 = ozaki_amx_plan_create_pinned(threads, cpus, 1, g->n, g->n, g->n, g->s);
        if (!g->plan0) return -1;
        ozaki_blas_select_tuning(threads, 1, g->n, g->n, g->n, &g->cfg, &g->ml3, &g->flags);
        return 0;
    }
#else
    (void)topo;
#endif
    const ozaki_numa_mode_t numa = threads == 64 ? OZAKI_NUMA_DUAL : OZAKI_NUMA_SINGLE;
    g->ctx = ozaki_blas_ctx_create(threads, numa, 0, 0, 0, g->s ? g->s : 2);
    if (!g->ctx) return -1;
    return g->s ? 0 : ozaki_numa_get_plans_internal(g->ctx, threads == 64, &g->plan0, &g->plan1);
}

int main(int argc, char **argv) {
    if (argc < 8 || argc > 10) {
        fprintf(stderr, "Usage: %s N threads first_s last_s repeats pre_seconds sample_seconds [fast|accu|fast_pinned] [min_calls]\n"
                        "       first_s=0 includes native AVX-512, then Ozaki s=8..last_s.\n", argv[0]);
        return 2;
    }
    const int n = atoi(argv[1]), threads = atoi(argv[2]);
    const int first = atoi(argv[3]), last = atoi(argv[4]), repeats = atoi(argv[5]);
    const double pre_seconds = atof(argv[6]), seconds = atof(argv[7]);
    const int min_calls = argc == 10 ? atoi(argv[9]) : 1;
    const int accu = argc >= 9 && strcmp(argv[8], "accu") == 0;
    const int pinned = accu || (argc >= 9 && strcmp(argv[8], "fast_pinned") == 0);
    if (argc >= 9 && !pinned && strcmp(argv[8], "fast") != 0) return 2;
#ifndef BENCH_V2_HAVE_ACCU
    if (pinned) return 2;
#endif
    if (pinned && first < 8) return 2;
    if (n < 4 || n > 16384 || (threads != 1 && threads != 64) ||
        (first != 0 && first < 8) || (last != 0 && last < 8) ||
        last < first || last > OZAKI_MAX_MODULI || repeats < 1 || min_calls < 1 || min_calls > 4096 ||
        !isfinite(pre_seconds) || pre_seconds < 0.0 || !isfinite(seconds) || seconds <= 0.0) return 2;
    if (setenv("OZAKI_ADAPTIVE_CONCURRENCY", "0", 1) != 0) return 1;

    audit_cpu_topo_t topo;
    audit_detect_cpu_topo(&topo);
    if (topo.total_cpus != threads ||
        (threads == 64 && (topo.n_sock0 != 32 || topo.n_sock1 != 32)) ||
        (threads == 1 && topo.n_sock0 != 1)) {
        fprintf(stderr, "Unexpected CPU affinity requested=%d observed=%d+%d\n",
                threads, topo.n_sock0, topo.n_sock1);
        return 1;
    }
    audit_telemetry_t telemetry;
    audit_telemetry_init(&telemetry, &topo);
    const audit_mem_policy_t mem = threads == 64 ? AUDIT_MEM_SPLIT : AUDIT_MEM_NODE0;
    const size_t elems = (size_t)n * n;
    audit_matrix_buf_t a = {0}, b = {0}, c = {0};
    int rc = 1;
    if (audit_alloc_matrix(&a, elems, mem, &topo) != 0 || audit_alloc_matrix(&b, elems, mem, &topo) != 0 ||
        audit_alloc_matrix(&c, elems, mem, &topo) != 0) goto cleanup;
    audit_fill_rand_f64(a.data, elems, 0x123456789abcdef0ULL);
    audit_fill_rand_f64(b.data, elems, 0x0fedcba987654321ULL);
    printf("WS1_PERF_META n=%d topo=%d+%d mem=%s perf_hw=%d pool=%s "
           "order=row trans=NN alpha=1 beta=0 inputs=uniform persistent_abc=1 prepack_b=0\n",
           n, topo.n_sock0, topo.n_sock1, audit_mem_policy_str(mem), telemetry.perf_ok,
           pinned ? "single_plan_pinned" : "numa_production");
    fflush(stdout);

    for (int repeat = 1; repeat <= repeats; ++repeat) {
        for (int index = first; index <= last; ++index) {
            const int s = repeat % 2 == 1 ? index : last - (index - first);
            if (s > 0 && s < 8) continue;
            gemm_case_t g = {.n = n, .s = s, .accu = accu, .pinned = pinned, .a = a.data, .b = b.data, .c = c.data};
            const int setup = prepare_case(&g, threads, &topo);
            int status = setup == 0 ? measure(&g, &telemetry, threads, repeat, pre_seconds, seconds, min_calls) : -1;
            if (g.pinned) ozaki_amx_plan_destroy(g.plan0);
            if (g.ctx) ozaki_blas_ctx_destroy(g.ctx);
            if (status != 0) {
                fprintf(stderr, "WS1_PERF_FAIL n=%d s=%d threads=%d repeat=%d\n", n, s, threads, repeat);
                goto cleanup;
            }
        }
    }
    rc = 0;

cleanup:
    audit_free_matrix(&c);
    audit_free_matrix(&b);
    audit_free_matrix(&a);
    audit_telemetry_destroy(&telemetry);
    return rc;
}
