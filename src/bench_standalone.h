#ifndef BENCH_STANDALONE_H
#define BENCH_STANDALONE_H

#include "bench_client.h"

/* Keep both clients on identical input, timing and reference conventions.
 * Thread pools, NUMA policy and the measured calls remain engine-specific. */
enum { STANDALONE_MAX_CASES = 32 };

typedef struct {
    audit_mem_policy_t mem;
    int threads, warmup, iters, nsizes, sizes[STANDALONE_MAX_CASES];
    double steady_sec, pre_steady_sec, ref_tol;
    const char *tag, *save_ref, *check_ref;
} standalone_options_t;

static inline standalone_options_t standalone_defaults(int threads, double tol) {
    return (standalone_options_t){
        .mem = AUDIT_MEM_NODE0, .threads = threads, .warmup = 2, .iters = 5,
        .nsizes = 1, .sizes = {4096}, .pre_steady_sec = -1.0,
        .ref_tol = tol, .tag = "default"
    };
}

static inline int standalone_option(standalone_options_t *o, const char *key, const char *v) {
    if (!strcmp(key, "--mem")) return audit_parse_mem_policy(v, &o->mem) == 0;
    if (!strcmp(key, "--sizes")) {
        o->nsizes = client_list(v, o->sizes, STANDALONE_MAX_CASES, 1, INT_MAX);
        /* Include rounding and alignment space reserved by audit_alloc_matrix. */
        for (int i = 0; i < o->nsizes; ++i) {
            size_t n = o->sizes[i];
            if (n > (SIZE_MAX - (4u << 20)) / sizeof(double) / n) return 0;
        }
        return o->nsizes > 0;
    }
    if (!strcmp(key, "--tag")) o->tag = v;
    else if (!strcmp(key, "--save-ref")) o->save_ref = v;
    else if (!strcmp(key, "--check-ref")) o->check_ref = v;
    else if (!strcmp(key, "--threads") || !strcmp(key, "--warmup") || !strcmp(key, "--iters")) {
        int n;
        if (!client_int(v, &n)) return 0;
        if (!strcmp(key, "--threads")) o->threads = n < 1 ? 1 : (int)n;
        else if (!strcmp(key, "--warmup")) o->warmup = n < 0 ? 0 : (int)n;
        else o->iters = n < 1 ? 1 : (int)n;
    } else {
        char *end;
        double d = strtod(v, &end);
        if (end == v || *end || !isfinite(d)) return 0;
        if (!strcmp(key, "--steady-sec")) o->steady_sec = d;
        else if (!strcmp(key, "--pre-steady-sec")) o->pre_steady_sec = d;
        else if (!strcmp(key, "--tol")) o->ref_tol = d;
        else return 0;
    }
    return 1;
}

static inline double standalone_settle(const standalone_options_t *o) {
    if (o->pre_steady_sec >= 0.0) return o->pre_steady_sec;
    return o->steady_sec > 0.0 ? 2.0 : 0.0;
}

typedef struct { audit_matrix_buf_t a, b, c; } standalone_matrices_t;

static inline void standalone_free(standalone_matrices_t *m) {
    audit_free_matrix(&m->a);
    audit_free_matrix(&m->b);
    audit_free_matrix(&m->c);
}

static inline int standalone_init(standalone_matrices_t *m, int n, audit_mem_policy_t mem,
                                  const audit_cpu_topo_t *topo) {
    size_t elems = (size_t)n * n;
    *m = (standalone_matrices_t){0};
    if (audit_alloc_matrix(&m->a, elems, mem, topo) ||
        audit_alloc_matrix(&m->b, elems, mem, topo) ||
        audit_alloc_matrix(&m->c, elems, mem, topo)) {
        fprintf(stderr, "ERROR: matrix allocation failed for N=%d\n", n);
        standalone_free(m);
        return -1;
    }
    audit_fill_rand_f64(m->a.data, elems, 0x123456789ABCDEF0ULL);
    audit_fill_rand_f64(m->b.data, elems, 0xFEDCBA9876543210ULL);
    memset(m->c.data, 0, elems * sizeof(double));
    return 0;
}

static inline int standalone_reference(const standalone_options_t *o, int last_size,
                                       int last_s, int exact, double tol,
                                       const double *c, size_t elems, char buf[128]) {
    strcpy(buf, "ref=none");
    if (!last_size) return 0;
    if (o->save_ref && last_s) {
        FILE *fp = fopen(o->save_ref, "wb");
        int ok = fp && client_write_ref(fp, c, elems);
        if ((fp && fclose(fp)) || !ok) {
            fprintf(stderr, "ERROR: failed to save ref %s\n", o->save_ref);
            return -1;
        }
        strcpy(buf, "ref=SAVED");
    } else if (o->check_ref) {
        size_t bits;
        double diff;
        if (audit_check_ref(o->check_ref, c, elems, &diff, &bits)) {
            fprintf(stderr, "ERROR: failed to check ref %s\n", o->check_ref);
            return -1;
        }
        int ok = exact ? bits == 0 : diff < tol;
        snprintf(buf, 128, "frob_diff=%.3e bit_diffs=%zu ref=%s", diff, bits, ok ? "PASS" : "FAIL");
        if (!ok) return -1;
    }
    return 0;
}

#endif
