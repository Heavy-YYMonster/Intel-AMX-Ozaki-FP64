/* One client per MKL interface. Keep the input seeds, case order, binary
 * blocks and timed BLAS calls stable across the two executable builds. */
#include "bench_client.h"
#include <mkl.h>

extern void dgemm_(const char *transa, const char *transb,
                   const MKL_INT *m, const MKL_INT *n, const MKL_INT *k,
                   const double *alpha, const double *a, const MKL_INT *lda,
                   const double *b, const MKL_INT *ldb,
                   const double *beta, double *c, const MKL_INT *ldc);
extern void zgemm_(const char *transa, const char *transb,
                   const MKL_INT *m, const MKL_INT *n, const MKL_INT *k,
                   const void *alpha, const void *a, const MKL_INT *lda,
                   const void *b, const MKL_INT *ldb,
                   const void *beta, void *c, const MKL_INT *ldc);

typedef struct { double re, im; } z64_t;
typedef enum { ROW, COL, FORTRAN, NAN_REAL, NAN_COMPLEX } api_t;
typedef struct {
    const char *name;
    api_t api;
    int ta, tb; /* 0=N, 1=T, 2=C */
    int m, n, k;
    z64_t alpha, beta;
    double tol;
} gemm_case_t;

#ifdef BENCH_PRELOAD_ZGEMM_STANDALONE
enum { is_z = 1 };
static const char *const names[] = {"cblas_zrow", "cblas_zcol", "zfortran"};
static const gemm_case_t cases[] = {
    {"small_fallback_256_zRow_NN",   ROW, 0, 0,  256,  256,  256, { 1.0,  0.0}, { 0.0,  0.0}, 1e-14},
    {"2048_zRow_NN",                 ROW, 0, 0, 2048, 2048, 2048, { 1.0,  0.0}, { 0.0,  0.0}, 1e-14},
    {"odd_2083x2069x2117_zRow_CT",   ROW, 2, 1, 2083, 2069, 2117, {-1.25, 0.75}, { 0.5, -1.5}, 1e-14},
    {"2048_zCol_NC",                 COL, 0, 2, 2048, 2048, 2048, { 0.75,-1.25}, {-0.5,  0.5}, 1e-14},
    {"2048_zFortran_CN",             FORTRAN, 2, 0, 2048, 2048, 2048, {-1.5,  0.25}, { 1.0, -0.5}, 1e-14},
    {"2048_dRow_NaN_S1_beta-2.5",    NAN_REAL, 0, 0, 2048, 2048, 2048, { 1.7,  0.0}, {-2.5,  0.0}, 0.0},
    {"2048_zRow_NaN_S1_beta-2.5",    NAN_COMPLEX, 0, 0, 2048, 2048, 2048, { 1.7, -0.3}, {-2.5,  1.25}, 0.0},
};
#else
enum { is_z = 0 };
static const char *const names[] = {"cblas_row", "cblas_col", "fortran"};
static const gemm_case_t cases[] = {
    {"small_fallback_256_Row_NN", ROW, 0, 0, 256, 256, 256, {1.0, 0.0}, {0.0, 0.0}, 1e-14},
    {"odd_2083x2069x2117_Row_NN", ROW, 0, 0, 2083, 2069, 2117, {1.0, 0.0}, {0.0, 0.0}, 1e-14},
    {"odd_2083x2069x2117_Row_TN", ROW, 1, 0, 2083, 2069, 2117, {-1.75, 0.0}, {0.5, 0.0}, 1e-14},
    {"odd_2083x2069x2117_Row_NT", ROW, 0, 1, 2083, 2069, 2117, {2.25, 0.0}, {-0.25, 0.0}, 1e-14},
    {"odd_2083x2069x2117_Row_TT", ROW, 1, 1, 2083, 2069, 2117, {0.5, 0.0}, {1.0, 0.0}, 1e-14},
    {"2048_ColMajor_NN", COL, 0, 0, 2048, 2048, 2048, {1.0, 0.0}, {0.0, 0.0}, 1e-14},
    {"2083x2069x2117_ColMajor_TN", COL, 1, 0, 2083, 2069, 2117, {-1.25, 0.0}, {0.75, 0.0}, 1e-14},
    {"2048_Fortran_dgemm_NN", FORTRAN, 0, 0, 2048, 2048, 2048, {1.0, 0.0}, {0.0, 0.0}, 1e-14},
    {"2083x2069x2117_Fortran_TN", FORTRAN, 1, 0, 2083, 2069, 2117, {-1.5, 0.0}, {0.25, 0.0}, 1e-14},
};
#endif

static void *matrix(size_t n, size_t top, int touch) {
    if (n > (SIZE_MAX - CLIENT_PAGE_BYTES) / sizeof(double)) return NULL;
    size_t bytes = n * sizeof(double);
    double *p = client_alloc(bytes);
    if (!p || !touch) return p;

    cpu_set_t orig;
    int pinned = sched_getaffinity(0, sizeof(orig), &orig) == 0 && CPU_ISSET(0, &orig);
    if (!pinned || !CPU_ISSET(32, &orig)) top = 0;
    cpu_set_t one;
    if (pinned) {
        CPU_ZERO(&one);
        CPU_SET(0, &one);
        (void)sched_setaffinity(0, sizeof(one), &one);
    }
    if (top) {
        memset(p, 0, top * sizeof(double));
        CPU_ZERO(&one);
        CPU_SET(32, &one);
        (void)sched_setaffinity(0, sizeof(one), &one);
    }
    memset(p + top, 0, client_aligned_size(bytes) - top * sizeof(double));
    if (pinned) (void)sched_setaffinity(0, sizeof(orig), &orig);
    return p;
}

static void multiply(const gemm_case_t *tc, const double *a, const double *b, double *c) {
    const MKL_INT m = tc->m, n = tc->n, k = tc->k;
    const int row = tc->api != COL && tc->api != FORTRAN;
    const MKL_INT lda = row ? (tc->ta ? m : k) : (tc->ta ? k : m);
    const MKL_INT ldb = row ? (tc->tb ? k : n) : (tc->tb ? n : k);
    const MKL_INT ldc = row ? n : m;
    if (tc->api == FORTRAN) {
        const char ta = "NTC"[tc->ta], tb = "NTC"[tc->tb];
        if (is_z)
            zgemm_(&ta, &tb, &m, &n, &k, &tc->alpha, a, &lda, b, &ldb, &tc->beta, c, &ldc);
        else
            dgemm_(&ta, &tb, &m, &n, &k, &tc->alpha.re, a, &lda, b, &ldb, &tc->beta.re, c, &ldc);
        return;
    }
    const CBLAS_TRANSPOSE trans[] = {CblasNoTrans, CblasTrans, CblasConjTrans};
    if (is_z && tc->api != NAN_REAL)
        cblas_zgemm(row ? CblasRowMajor : CblasColMajor, trans[tc->ta], trans[tc->tb],
                    m, n, k, &tc->alpha, a, lda, b, ldb, &tc->beta, c, ldc);
    else
        cblas_dgemm(row ? CblasRowMajor : CblasColMajor, trans[tc->ta], trans[tc->tb],
                    m, n, k, tc->alpha.re, a, lda, b, ldb, tc->beta.re, c, ldc);
}

static int reference(FILE *fp, int save, const double *got, size_t n,
                     double *diff, size_t *bits) {
    if (save) return client_write_ref(fp, got, n);
    uint64_t count;
    if (fread(&count, sizeof(count), 1, fp) != 1 || count != n) return 0;
    double *ref = malloc(n * sizeof(*ref));
    if (!ref) return 0;
    int ok = fread(ref, sizeof(*ref), n, fp) == n;
    if (ok) *diff = client_difference(got, ref, n, is_z ? bits : NULL);
    free(ref);
    return ok;
}

static int run_case(const gemm_case_t *tc, size_t index, int verify, int split,
                    int warmup, int iters, FILE **stream, const char *save) {
    const size_t width = is_z && tc->api != NAN_REAL ? 2 : 1;
    const size_t na = (size_t)tc->m * tc->k * width, nb = (size_t)tc->k * tc->n * width;
    const size_t nc = (size_t)tc->m * tc->n * width;
    const size_t top = split ? (size_t)(tc->m / 2) * tc->n * width : 0;
    double *a = matrix(na, top, !verify);
    double *b = matrix(nb, 0, !verify);
    double *c = matrix(nc, top, !verify);
    int rc = 1;
    if (!a || !b || !c) {
        fprintf(stderr, "Allocation failed for %s\n", tc->name);
        goto done;
    }
    audit_fill_rand_f64(a, na, verify ? 0x1001ULL + index * 17 : 0x123456789ABCDEF0ULL);
    audit_fill_rand_f64(b, nb, verify ? 0x2002ULL + index * 31 : 0xFEDCBA9876543210ULL);
    if (verify) audit_fill_rand_f64(c, nc, 0x3003ULL + index * 47);
    else memset(c, 0, nc * sizeof(double));
    if (tc->api == NAN_REAL || tc->api == NAN_COMPLEX)
        a[((size_t)(tc->m - 8) * tc->k + 17) * width + width - 1] = NAN;

    double times[32];
    for (int r = -warmup; r < iters; ++r) {
        double t0 = client_now_ms();
        multiply(tc, a, b, c);
        double dt = client_now_ms() - t0;
        if (r >= 0) times[r] = dt;
    }
    double ms = client_median(times, iters);
    double diff = 1.0;
    size_t bits = 0;
    /* Do not truncate an existing reference if setup or allocation fails. */
    if (save && !*stream) {
        *stream = fopen(save, "wb");
        if (!*stream) { perror(save); goto done; }
    }
    const int has_ref = *stream != NULL;
    if (has_ref) {
        FILE *fp = *stream;
        int ok = reference(fp, save != NULL, c, nc, &diff, &bits);
        if (save && fflush(fp)) ok = 0;
        if (!verify || index + 1 == sizeof(cases) / sizeof(*cases)) {
            if (!save && (fgetc(fp) != EOF || ferror(fp))) ok = 0;
            if (fclose(fp)) ok = 0;
            *stream = NULL;
        }
        if (!ok) {
            fprintf(stderr, "Reference I/O failed for %s\n", tc->name);
            goto done;
        }
    }
    int exact = tc->api == NAN_REAL || tc->api == NAN_COMPLEX;
    int pass = !has_ref || save || (exact ? bits == 0 : diff < tc->tol);
    const char *status = pass ? "PASS" : "FAIL";
    if (verify) {
        printf("  [%s] %-28s%s%7.2f ms", save ? "SAVE" : has_ref ? status : "RUN ",
               tc->name, is_z ? " " : "  ", ms);
        if (!has_ref) printf(is_z ? " C0=%.8g" : "  C[0]=%.12g", c[0]);
        else if (!save && is_z) printf(" FrobDiff=%.2e BitDiffs=%zu", diff, bits);
        else if (!save) printf("  FrobDiff=%.2e (tol %.1e)", diff, tc->tol);
    } else {
        double gf = (is_z ? 8.0 : 2.0) * tc->n * tc->n * tc->n / (ms * 1e6);
        printf("%s api=%s N=%d layout=%s %s=%.2f gflops=%.1f",
               is_z ? "PRELOAD_Z_RESULT" : "RESULT", tc->name, tc->n,
               split ? "numa_split" : "node0", is_z ? "med_ms" : "median_ms", ms, gf);
        if (is_z) printf(" tflops=%.3f", gf * 1e-3);
        if (save) printf(" ref=SAVED");
        else if (has_ref) printf(" frob_diff=%.2e status=%s", diff, status);
        else if (!is_z) printf(" C0=%.12g", c[0]);
    }
    putchar('\n');
    fflush(stdout);
    rc = !pass;
done:
    free(a);
    free(b);
    free(c);
    return rc;
}

static int count_arg(const char *s) {
    int n;
    return client_int(s, &n) && n >= 0 ? n : -1;
}

int main(int argc, char **argv) {
    const char *mode = "bench", *api = names[0], *save = NULL, *check = NULL;
    int n = 8192, warmup = 1, iters = 3, split = 0;
    double tol = 1e-14;
    for (int i = 1; i < argc; ++i) {
        const char *key = argv[i];
        if (!strcmp(key, "--numa-split")) { split = 1; continue; }
        if (++i == argc) return 2;
        if (!strcmp(key, "--mode")) mode = argv[i];
        else if (!strcmp(key, "--api")) api = argv[i];
        else if (!strcmp(key, "--n")) n = count_arg(argv[i]);
        else if (!strcmp(key, "--warmup")) warmup = count_arg(argv[i]);
        else if (!strcmp(key, "--iters")) iters = count_arg(argv[i]);
        else if (!strcmp(key, "--save-ref")) save = argv[i];
        else if (!strcmp(key, "--check-ref")) check = argv[i];
        else if (!strcmp(key, "--tol")) {
            char *end;
            errno = 0;
            tol = strtod(argv[i], &end);
            if (errno || end == argv[i] || *end) return 2;
        } else return 2;
    }
    int verify = !strcmp(mode, "verify");
    if ((!verify && strcmp(mode, "bench")) || n < 1 || iters < 1 || warmup < 0 ||
        (save && check) || !isfinite(tol) || tol < 0) return 2;
    if (iters > 32) iters = 32;
    api_t kind = ROW;
    if (!strcmp(api, names[COL])) kind = COL;
    else if (!strcmp(api, names[FORTRAN])) kind = FORTRAN;
    else if (strcmp(api, names[ROW])) return 2;
    gemm_case_t bench = {api, kind, 0, 0, n, n, n, {1,0}, {0,0}, tol};
    FILE *fp = check ? fopen(check, "rb") : NULL;
    if (check && !fp) { perror(check); return 1; }
    int rc = 0;
    if (verify) {
        for (size_t i = 0; i < sizeof(cases) / sizeof(*cases); ++i) {
            rc |= run_case(&cases[i], i, 1, 0, 0, 1, &fp, save);
            if (rc && save) break;
        }
    } else {
        rc = run_case(&bench, 0, 0, split, warmup, iters, &fp, save);
    }
    if (fp && fclose(fp)) { perror(save ? save : check); rc = 1; }
    return rc;
}
