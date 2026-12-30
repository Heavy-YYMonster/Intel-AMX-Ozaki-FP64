#ifndef AMX_HETERO_KERNELS_H
#define AMX_HETERO_KERNELS_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Pure AMX 2x2 (32x32 output, 16x64 tilecfg assumed loaded on thread) */
void amx_2x2_swpipe_sb1_asm(const int8_t *ap, const int8_t *bp, int32_t *c_inout,
                            int64_t k_tiles, int64_t c_stride_bytes, int64_t load_c);

void amx_2x2_swpipe_sb0_asm(const int8_t *ap, const int8_t *bp, int32_t *c_inout,
                            int64_t k_tiles, int64_t c_stride_bytes, int64_t load_c);

void amx_2x2_swpipe_sb1_pf_asm(const int8_t *ap, const int8_t *bp, int32_t *c_inout,
                               int64_t k_tiles, int64_t c_stride_bytes, int64_t load_c);

/* 3-tile-preloaded latency-hiding AMX 2x2 microkernels + L1d/L2 software prefetch */
typedef struct {
    const int8_t *ap;       /* +0  */
    const int8_t *bp;       /* +8  */
    int32_t *c_inout;       /* +16 */
    int64_t k_tiles;        /* +24 */
    int64_t c_stride_bytes; /* +32 */
    int64_t load_c;         /* +40 */
    int64_t stream_b;       /* +48 */
    const void *c_next;     /* +56: optional 4 KiB next C_panel -> prefetcht0 (L1d) */
    const void *pf_l2;      /* +64: optional next A/B chunk -> prefetcht1 (L2) */
    int64_t pf_l2_stride;   /* +72: bytes per k_tile to advance pf_l2 */
} amx_pf_args_t;

void amx_2x2_swpipe3_sb1_asm(const int8_t *ap, const int8_t *bp, int32_t *c_inout,
                             int64_t k_tiles, int64_t c_stride_bytes, int64_t load_c);
void amx_2x2_swpipe3_sb0_asm(const int8_t *ap, const int8_t *bp, int32_t *c_inout,
                             int64_t k_tiles, int64_t c_stride_bytes, int64_t load_c);
void amx_2x2_swpipe3_pf_asm(const amx_pf_args_t *args);

/* Same-core heterogeneous AMX 2x2 || AVX-512 FP64 6x32 packed microkernel */
typedef struct {
    const int8_t *ap;       /* +0  */
    const int8_t *bp;       /* +8  */
    int32_t *c_inout;       /* +16 */
    int64_t k_tiles;        /* +24 */
    int64_t c_stride_bytes; /* +32 */
    int64_t load_c;         /* +40 */
    int64_t stream_b;       /* +48 */
    const double *a_fp;     /* +56: packed [k_tiles*S][8], 64B stride per k-step */
    const double *b_fp;     /* +64: packed [k_tiles*S][32], 256B stride per k-step */
    double *c_fp;           /* +72: 6x32 C tile base */
    int64_t c_fp_stride_b;  /* +80: row stride of c_fp in bytes */
} hetero_6x32_args_t;

void amx_2x2_hetero_6x32_s1_asm(const hetero_6x32_args_t *args);
void amx_2x2_hetero_6x32_s2_asm(const hetero_6x32_args_t *args);
void amx_2x2_hetero_6x32_s3_asm(const hetero_6x32_args_t *args);
void amx_2x2_hetero_6x32_s4_asm(const hetero_6x32_args_t *args);

void avx512_6x32_standalone_asm(const double *a_fp, const double *b_fp,
                                double *c_fp, int64_t k_steps, int64_t c_fp_stride_b);

/* Same-core pipelined AMX 2x2 || Barrett Mod m_t of previous 32x32 int32 tile */
typedef struct {
    const int8_t *ap;       /* +0  */
    const int8_t *bp;       /* +8  */
    int32_t *c_inout;       /* +16: current AMX 32x32 tile (stored here on exit) */
    int64_t k_tiles;        /* +24 */
    int64_t c_stride_bytes; /* +32 */
    int64_t load_c;         /* +40 */
    int64_t stream_b;       /* +48 */
    const int32_t *prev_c;  /* +56: previous 32x32 tile (contiguous [32][32]), NULL to skip */
    uint8_t *prev_u8;       /* +64: destination 32x32 uint8 tile base */
    int64_t prev_u8_stride; /* +72: row stride of prev_u8 in bytes */
    int32_t mod_m;          /* +80: tbl->m[slice_idx] */
    int32_t mod_magic;      /* +84: tbl->magic_i32[slice_idx] */
    int64_t slice_idx;      /* +88: 0 => direct vpmovdb; >0 => Barrett mod */
    int64_t use_nt_u8;      /* +96: 1 => 64B vmovntdq 2-row streaming store (64B aligned prev_u8, stride==32); 0 => cached vpmovdb */
    const void *c_next;     /* +104: optional next 4 KiB c_i32_local tile -> prefetcht0 (NULL to skip) */
    const void *pf_l2;      /* +112: optional next A chunk -> prefetcht1 (NULL to skip) */
} amx_mod_pipe_args_t;

void amx_2x2_plus_mod_asm(const amx_mod_pipe_args_t *args);

/* Same-core pipelined AMX 2x2 || 0-ULP 156-bit AVX-512 IFMA-CRT on completed 32x32 tile */
typedef struct {
    const int8_t *ap;             /* +0   */
    const int8_t *bp;             /* +8   */
    int32_t *c_inout;             /* +16  */
    int64_t k_tiles;              /* +24  */
    int64_t c_stride_bytes;       /* +32  */
    int64_t load_c;               /* +40  */
    int64_t stream_b;             /* +48  */
    const uint8_t *crt_rem_base;  /* +56: [s][1024] tile base (1024B/slice); NULL => skip CRT */
    double *crt_c_out;            /* +64: 32x32 tile base in C_fp64 */
    int64_t crt_ldc_bytes;        /* +72: ldc * sizeof(double) */
    const int32_t *crt_mu_row;    /* +80: &mu[i0 + i_sub] (32 ints) */
    const int32_t *crt_nu_col;    /* +88: &nu[j0 + j_sub] (32 ints) */
    const uint64_t *crt_w156;     /* +96: &tbl->w156[0][0] (stride 24B/slice) */
    const uint64_t *crt_M_52;     /* +104: &tbl->M_52[0] (3 uint64s) */
    int64_t crt_s;                /* +112: s (2..16) */
    int64_t crt_chunk_start;      /* +120: start 8-elem chunk index in [0..127] */
    int64_t crt_chunks_todo;      /* +128: number of 8-elem chunks to run in this call */
    int64_t crt_chunks_per_k;     /* +136: 0 => 0.5 chk/k_tile, 1 => 1 chk/k_tile, 2 => 2 chk/k_tile */
    int64_t crt_use_nt_store;     /* +144: 1 => vmovntpd (caller checks 64B alignment), 0 => vmovupd */
} amx_crt_pipe_args_t;

void amx_2x2_plus_crt_asm(const amx_crt_pipe_args_t *args);

/* Macro-row fused 3-tile-preloaded AMX 2x2 microkernel (n_sub consecutive 32x32 tiles)
 *
 * Contract:
 *   - Keeps ap fixed while stepping bp += bp_step and c_inout += c_step (both signed
 *     byte strides, supporting forward and reverse ns zigzagging).
 *   - Overlaps tilestored of tile j with 3-tile A/B preload and tileloadd/tilezero C
 *     of tile j+1, plus prefetcht0 of next c_panel (final 16 k_tiles) and prefetcht1
 *     of pf_l2 (ap_next) spread across n_sub * k_tiles.
 *   - Handles k_tiles <= 0 or n_sub <= 0 as a safe no-op; handles k_tiles == 1, 2, >= 3.
 *   - Supports c_stride_bytes == 128 (contiguous 32x32 row-major) and c_stride_bytes == 64
 *     (4-tile contiguous [tmm0(1024B)][tmm2(1024B)][tmm1(1024B)][tmm3(1024B)]).
 *   - Uses zero AVX/ZMM state (no vzeroupper); 100% PIC-safe.
 */
typedef struct {
    const int8_t *ap;           /* +0   : fixed A panel [k_tiles][2048B] for this ms row */
    const int8_t *bp;           /* +8   : starting B panel [k_tiles][2048B] (ns=0 or ns=n_sub-1) */
    int32_t *c_inout;           /* +16  : starting 32x32 int32 C tile base */
    int64_t k_tiles;            /* +24  : K / 64 (>= 1; <= 0 returns immediately) */
    int64_t c_stride_bytes;     /* +32  : 128 (row-major 32x32) or 64 (4-tile contiguous [t0][t2][t1][t3]) */
    int64_t load_c;             /* +40  : 0 => tilezero C, != 0 => tileloadd C */
    int64_t stream_b;           /* +48  : 0 => tileloadd B, != 0 => tileloaddt1 B */
    int64_t n_sub;              /* +56  : number of 32x32 tiles in this macro-row (>= 1; <= 0 no-op) */
    int64_t bp_step;            /* +64  : signed byte stride added to bp per tile (e.g. +/- k_tiles*2048) */
    int64_t c_step;             /* +72  : signed byte stride added to c_inout per tile (e.g. +/- 4096) */
    const void *c_next_after;   /* +80  : optional 4 KiB C tile of next ms row -> prefetcht0 during last tile (NULL to skip) */
    const void *pf_l2;          /* +88  : optional next A panel (ap_next) -> prefetcht1 across n_sub (NULL to skip) */
    int64_t pf_l2_stride;       /* +96  : bytes to advance pf_l2 per k_tile (64=>1 line, 128=>2 lines, >=256=>4 lines; <=0 skips) */
    int64_t pf_l2_steps;        /* +104 : max k_tile steps to prefetch pf_l2 across the row (<= 0 skips) */
} amx_row_pf_args_t;

void amx_2x2_row_swpipe3_pf_asm(const amx_row_pf_args_t *args);

/* Extended macro-row AMX 2x2 microkernel adding B-panel L2 lookahead prefetch */
typedef struct {
    const int8_t *ap;           /* +0   : fixed A panel [k_tiles][2048B] for this ms row */
    const int8_t *bp;           /* +8   : starting B panel [k_tiles][2048B] */
    int32_t *c_inout;           /* +16  : starting 32x32 int32 C tile base */
    int64_t k_tiles;            /* +24  : K / 64 (>= 1; <= 0 returns immediately) */
    int64_t c_stride_bytes;     /* +32  : 128 (row-major) or 64 (4-tile contiguous [t0][t2][t1][t3]) */
    int64_t load_c;             /* +40  : 0 => tilezero C, != 0 => tileloadd C */
    int64_t stream_b;           /* +48  : 0 => tileloadd B, != 0 => tileloaddt1 B */
    int64_t n_sub;              /* +56  : number of 32x32 tiles in this macro-row (>= 1; <= 0 no-op) */
    int64_t bp_step;            /* +64  : signed byte stride added to bp per tile */
    int64_t c_step;             /* +72  : signed byte stride added to c_inout per tile */
    const void *c_next_after;   /* +80  : optional next ms C tile -> prefetcht0 during last tile (NULL to skip) */
    const void *pf_l2;          /* +88  : optional next A panel (ap_next) -> prefetcht1 across n_sub (NULL to skip) */
    int64_t pf_l2_stride;       /* +96  : bytes to advance pf_l2 per k_tile */
    int64_t pf_l2_steps;        /* +104 : max k_tile steps to prefetch pf_l2 across the row */
    const void *pf_b_l2;        /* +112 : optional next B panel/block -> prefetcht1 across n_sub (NULL to skip) */
    int64_t pf_b_stride;        /* +120 : bytes to advance pf_b_l2 per k_tile (0/64/128/256/512/1024; <=0 skips) */
    int64_t pf_b_steps;         /* +128 : max k_tile steps to prefetch pf_b_l2 across the row (<=0 skips) */
    int64_t pf_b_ahead_k;       /* +136 : optional intra-panel B lookahead in k_tiles (0 skips) */
} amx_row_pf_ab_args_t;

void amx_2x2_row_swpipe3_pf_ab_asm(const amx_row_pf_ab_args_t *args);

/* Macro-row fused AMX 2x2 || Barrett Mod m_t (n_sub consecutive 32x32 tiles, last_kb_blk pass)
 *
 * Contract:
 *   - Runs n_sub consecutive 32x32 AMX tiles with ap fixed, bp += bp_step, c_inout += c_step,
 *     and u8_out += u8_step (all signed byte strides).
 *   - Tile j = 0 pipelines AVX-512 Barrett mod m_t (or mod 256 if slice_idx == 0) of
 *     (prev_c_in -> prev_u8_in) when prev_c_in != NULL (allows zero-stall chaining from
 *     the previous ms row's last tile); if prev_c_in == NULL, no reduction runs during tile 0.
 *   - Tile j = 1 .. n_sub - 1 pipelines Barrett mod of tile j-1:
 *     (c_inout + (j-1)*c_step -> u8_out + (j-1)*u8_step).
 *   - All 32 rows of the previous tile are completely drained before tilestored writes tile j,
 *     so even c_step == 0 (single 4 KiB L1d scratch buffer when load_c == 0) is race-free.
 *   - Final tile j = n_sub - 1 is always stored as int32 to c_inout + (n_sub - 1) * c_step:
 *       * reduce_last == 0: final tile is NOT reduced to uint8; caller chains it into the next
 *         ms row as (prev_c_in = c_inout + (n_sub-1)*c_step, prev_u8_in = u8_out + (n_sub-1)*u8_step).
 *       * reduce_last != 0: final tile IS reduced into u8_out + (n_sub - 1) * u8_step before return.
 *   - use_nt_u8 != 0 uses 64B vmovntdq 2-row streaming stores when u8_row_stride == 32 and all
 *     used u8 destination pointers / u8_step are 64-byte aligned (otherwise safely falls back to
 *     cached vpmovdb). Caller must issue _mm_sfence() after slice NT stores complete.
 *   - Handles k_tiles <= 0 or n_sub <= 0 as a safe no-op; handles k_tiles == 1, 2, >= 3.
 */
typedef struct {
    const int8_t *ap;           /* +0   : fixed A panel [k_tiles][2048B] for this ms row */
    const int8_t *bp;           /* +8   : starting B panel [k_tiles][2048B] */
    int32_t *c_inout;           /* +16  : starting 32x32 int32 C tile base */
    int64_t k_tiles;            /* +24  : K / 64 (>= 1; <= 0 returns immediately) */
    int64_t c_stride_bytes;     /* +32  : row stride of each 32x32 int32 C tile in bytes (128 for contiguous) */
    int64_t load_c;             /* +40  : 0 => tilezero C, != 0 => tileloadd C */
    int64_t stream_b;           /* +48  : 0 => tileloadd B, != 0 => tileloaddt1 B */
    int64_t n_sub;              /* +56  : number of 32x32 tiles in this macro-row (>= 1; <= 0 no-op) */
    int64_t bp_step;            /* +64  : signed byte stride added to bp per tile (e.g. +/- k_tiles*2048) */
    int64_t c_step;             /* +72  : signed byte stride added to c_inout per tile (e.g. +/- 4096, or 0 for 4KiB scratch when load_c==0) */
    const int32_t *prev_c_in;   /* +80  : optional carried-in 32x32 int32 tile reduced during tile 0 (NULL to skip) */
    uint8_t *prev_u8_in;        /* +88  : destination 32x32 uint8 tile for prev_c_in (ignored when prev_c_in == NULL) */
    uint8_t *u8_out;            /* +96  : destination 32x32 uint8 tile base for tile 0 */
    int64_t u8_step;            /* +104 : signed byte stride added to u8_out per tile (e.g. +/- s*1024) */
    int64_t u8_row_stride;      /* +112 : row stride inside each 32x32 uint8 tile in bytes (32 for contiguous) */
    int32_t mod_m;              /* +120 : tbl->m[slice_idx] */
    int32_t mod_magic;          /* +124 : tbl->magic_i32[slice_idx] */
    int64_t slice_idx;          /* +128 : 0 => direct vpmovdb (mod 256); > 0 => Barrett mod m_t */
    int64_t use_nt_u8;          /* +136 : 1 => 64B vmovntdq (64B-aligned u8 & stride==32); 0 => cached vpmovdb */
    int64_t reduce_last;        /* +144 : 1 => reduce final tile n_sub-1 before return; 0 => leave for ms chaining */
    const void *c_next_after;   /* +152 : optional 4 KiB C tile of next ms row -> prefetcht0 during last tile when load_c!=0 */
    const void *pf_l2;          /* +160 : optional next A panel (ap_next) -> prefetcht1 across n_sub (NULL to skip) */
    int64_t pf_l2_stride;       /* +168 : bytes to advance pf_l2 per k_tile (64=>1 line, 128=>2 lines, >=256=>4 lines; <=0 skips) */
    int64_t pf_l2_steps;        /* +176 : max k_tile steps to prefetch pf_l2 across the row (<= 0 skips) */
} amx_row_mod_args_t;

void amx_2x2_row_mod_asm(const amx_row_mod_args_t *args);

/* Internal Profile B row, 1..16 K steps, 64-byte C stride, streaming B.
 * row.load_c = row.c_step = 0. The previous dot is consumed before
 * tilestored, so ping_alt may equal row.c_inout. The A prefetch cursor
 * advances as above, issuing one hint per 128 bytes (at least one).
 * A carried dot retains both its destination and old residue pointer.
 * Both old pointers are NULL on the first K pass, which always uses
 * cached stores. Each tile has 32 contiguous rows of 32 bytes.
 * The caller fences any aligned streaming writes before consuming them. */
typedef struct {
    amx_row_mod_args_t row;
    const uint8_t *old;
    int64_t old_step;
    const uint8_t *prev_old;
    int32_t *ping_alt;
} amx_row_kc_args_t;

void amx_2x2_row_kc_asm(const amx_row_kc_args_t *args);

/* Hand-scheduled 156-bit AVX-512 IFMA CRT microkernel for one 32x32 tiled1024 tile (s >= 11) */
typedef struct {
    const uint8_t  *tile_rem_base; /* +0   : [s][1024] contiguous uint8 tile residues */
    const uint8_t  *next_tile_rem; /* +8   : optional next tile_rem_base -> prefetcht1 (NULL to skip) */
    double         *c_tile;        /* +16  : C[i0 + i_sub, j0 + j_sub] tile base */
    const double   *next_c_tile;   /* +24  : optional next C tile -> prefetchw when beta != 0 (NULL to skip) */
    const int32_t  *mu_row;        /* +32  : &mu[i0 + i_sub] (r_lim ints) */
    const int32_t  *nu_col;        /* +40  : &nu[j0 + j_sub] (c_lim ints) */
    const uint64_t *w156;          /* +48  : &tbl->w156[0][0] (stride 24B/slice) */
    const uint64_t *m_52;          /* +56  : &tbl->M_52[0] (3 uint64s) */
    int64_t         s;             /* +64  : slice count (>= 11) */
    int64_t         r_lim;         /* +72  : active rows in tile (1..32) */
    int64_t         c_lim;         /* +80  : active cols in tile (1..32) */
    int64_t         ldc_bytes;     /* +88  : ldc * sizeof(double) */
    int64_t         use_nt;        /* +96  : 1 => vmovntpd when r_lim==32 && c_lim==32 && beta==0 && 64B-aligned */
    double          alpha;         /* +104 */
    double          beta;          /* +112 */
} ifma_crt_tile1024_args_t;

void ifma_crt_tile1024_asm(const ifma_crt_tile1024_args_t *args);

#if defined(__cplusplus)
#if __cplusplus >= 201103L
#define AMX_HK_STATIC_ASSERT(cond, msg) static_assert(cond, msg)
#endif
#elif defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
#define AMX_HK_STATIC_ASSERT(cond, msg) _Static_assert(cond, msg)
#endif

#ifdef AMX_HK_STATIC_ASSERT
AMX_HK_STATIC_ASSERT(offsetof(amx_row_pf_args_t, ap)             == 0,   "amx_row_pf_args_t.ap offset");
AMX_HK_STATIC_ASSERT(offsetof(amx_row_pf_args_t, bp)             == 8,   "amx_row_pf_args_t.bp offset");
AMX_HK_STATIC_ASSERT(offsetof(amx_row_pf_args_t, c_inout)        == 16,  "amx_row_pf_args_t.c_inout offset");
AMX_HK_STATIC_ASSERT(offsetof(amx_row_pf_args_t, k_tiles)        == 24,  "amx_row_pf_args_t.k_tiles offset");
AMX_HK_STATIC_ASSERT(offsetof(amx_row_pf_args_t, c_stride_bytes) == 32,  "amx_row_pf_args_t.c_stride_bytes offset");
AMX_HK_STATIC_ASSERT(offsetof(amx_row_pf_args_t, load_c)         == 40,  "amx_row_pf_args_t.load_c offset");
AMX_HK_STATIC_ASSERT(offsetof(amx_row_pf_args_t, stream_b)       == 48,  "amx_row_pf_args_t.stream_b offset");
AMX_HK_STATIC_ASSERT(offsetof(amx_row_pf_args_t, n_sub)          == 56,  "amx_row_pf_args_t.n_sub offset");
AMX_HK_STATIC_ASSERT(offsetof(amx_row_pf_args_t, bp_step)        == 64,  "amx_row_pf_args_t.bp_step offset");
AMX_HK_STATIC_ASSERT(offsetof(amx_row_pf_args_t, c_step)         == 72,  "amx_row_pf_args_t.c_step offset");
AMX_HK_STATIC_ASSERT(offsetof(amx_row_pf_args_t, c_next_after)   == 80,  "amx_row_pf_args_t.c_next_after offset");
AMX_HK_STATIC_ASSERT(offsetof(amx_row_pf_args_t, pf_l2)          == 88,  "amx_row_pf_args_t.pf_l2 offset");
AMX_HK_STATIC_ASSERT(offsetof(amx_row_pf_args_t, pf_l2_stride)   == 96,  "amx_row_pf_args_t.pf_l2_stride offset");
AMX_HK_STATIC_ASSERT(offsetof(amx_row_pf_args_t, pf_l2_steps)    == 104, "amx_row_pf_args_t.pf_l2_steps offset");
AMX_HK_STATIC_ASSERT(sizeof(amx_row_pf_args_t)                   == 112, "amx_row_pf_args_t size");

AMX_HK_STATIC_ASSERT(offsetof(amx_row_mod_args_t, ap)             == 0,   "amx_row_mod_args_t.ap offset");
AMX_HK_STATIC_ASSERT(offsetof(amx_row_mod_args_t, bp)             == 8,   "amx_row_mod_args_t.bp offset");
AMX_HK_STATIC_ASSERT(offsetof(amx_row_mod_args_t, c_inout)        == 16,  "amx_row_mod_args_t.c_inout offset");
AMX_HK_STATIC_ASSERT(offsetof(amx_row_mod_args_t, k_tiles)        == 24,  "amx_row_mod_args_t.k_tiles offset");
AMX_HK_STATIC_ASSERT(offsetof(amx_row_mod_args_t, c_stride_bytes) == 32,  "amx_row_mod_args_t.c_stride_bytes offset");
AMX_HK_STATIC_ASSERT(offsetof(amx_row_mod_args_t, load_c)         == 40,  "amx_row_mod_args_t.load_c offset");
AMX_HK_STATIC_ASSERT(offsetof(amx_row_mod_args_t, stream_b)       == 48,  "amx_row_mod_args_t.stream_b offset");
AMX_HK_STATIC_ASSERT(offsetof(amx_row_mod_args_t, n_sub)          == 56,  "amx_row_mod_args_t.n_sub offset");
AMX_HK_STATIC_ASSERT(offsetof(amx_row_mod_args_t, bp_step)        == 64,  "amx_row_mod_args_t.bp_step offset");
AMX_HK_STATIC_ASSERT(offsetof(amx_row_mod_args_t, c_step)         == 72,  "amx_row_mod_args_t.c_step offset");
AMX_HK_STATIC_ASSERT(offsetof(amx_row_mod_args_t, prev_c_in)      == 80,  "amx_row_mod_args_t.prev_c_in offset");
AMX_HK_STATIC_ASSERT(offsetof(amx_row_mod_args_t, prev_u8_in)     == 88,  "amx_row_mod_args_t.prev_u8_in offset");
AMX_HK_STATIC_ASSERT(offsetof(amx_row_mod_args_t, u8_out)         == 96,  "amx_row_mod_args_t.u8_out offset");
AMX_HK_STATIC_ASSERT(offsetof(amx_row_mod_args_t, u8_step)        == 104, "amx_row_mod_args_t.u8_step offset");
AMX_HK_STATIC_ASSERT(offsetof(amx_row_mod_args_t, u8_row_stride)  == 112, "amx_row_mod_args_t.u8_row_stride offset");
AMX_HK_STATIC_ASSERT(offsetof(amx_row_mod_args_t, mod_m)          == 120, "amx_row_mod_args_t.mod_m offset");
AMX_HK_STATIC_ASSERT(offsetof(amx_row_mod_args_t, mod_magic)      == 124, "amx_row_mod_args_t.mod_magic offset");
AMX_HK_STATIC_ASSERT(offsetof(amx_row_mod_args_t, slice_idx)      == 128, "amx_row_mod_args_t.slice_idx offset");
AMX_HK_STATIC_ASSERT(offsetof(amx_row_mod_args_t, use_nt_u8)      == 136, "amx_row_mod_args_t.use_nt_u8 offset");
AMX_HK_STATIC_ASSERT(offsetof(amx_row_mod_args_t, reduce_last)    == 144, "amx_row_mod_args_t.reduce_last offset");
AMX_HK_STATIC_ASSERT(offsetof(amx_row_mod_args_t, c_next_after)   == 152, "amx_row_mod_args_t.c_next_after offset");
AMX_HK_STATIC_ASSERT(offsetof(amx_row_mod_args_t, pf_l2)          == 160, "amx_row_mod_args_t.pf_l2 offset");
AMX_HK_STATIC_ASSERT(offsetof(amx_row_mod_args_t, pf_l2_stride)   == 168, "amx_row_mod_args_t.pf_l2_stride offset");
AMX_HK_STATIC_ASSERT(offsetof(amx_row_mod_args_t, pf_l2_steps)    == 176, "amx_row_mod_args_t.pf_l2_steps offset");
AMX_HK_STATIC_ASSERT(sizeof(amx_row_mod_args_t)                   == 184, "amx_row_mod_args_t size");
AMX_HK_STATIC_ASSERT(offsetof(amx_row_kc_args_t, old)       == 184, "kc.old");
AMX_HK_STATIC_ASSERT(offsetof(amx_row_kc_args_t, old_step)  == 192, "kc.old_step");
AMX_HK_STATIC_ASSERT(offsetof(amx_row_kc_args_t, prev_old)  == 200, "kc.prev_old");
AMX_HK_STATIC_ASSERT(offsetof(amx_row_kc_args_t, ping_alt)  == 208, "kc.ping_alt");
#endif

/* Pure AVX-512 FP64 8x24 Real & 6x16 Complex Microkernels */
typedef struct {
    const double *a_pack; /* +0:  [K][8], 64B stride per K */
    const double *b_pack; /* +8:  [K][24], 192B stride per K */
    double       *c;      /* +16: base of 8x24 C tile */
    int64_t       k;      /* +24: K >= 1 */
    int64_t       ldc_b;  /* +32: RowMajor: ldc*8; ColMajor: ldc*8 */
    double        alpha;  /* +40 */
    double        beta;   /* +48 */
    int64_t       flags;  /* +56: bit 0 = col_major, bit 1 = load_c (beta != 0) */
} avx512_f64_8x24_args_t;

typedef struct {
    const double *a_re_pack; /* +0:  [K][8], 64B stride per K */
    const double *a_im_pack; /* +8:  [K][8], 64B stride per K */
    const double *b_re_pack; /* +16: [K][16], 128B stride per K */
    const double *b_im_pack; /* +24: [K][16], 128B stride per K */
    double       *c_re_out;  /* +32: [6][16] contiguous output */
    double       *c_im_out;  /* +40: [6][16] contiguous output */
    int64_t       k;         /* +48: K >= 1 */
} avx512_c64_6x16_args_t;

void avx512_f64_8x24_asm(const avx512_f64_8x24_args_t *args);
void avx512_c64_6x16_asm(const avx512_c64_6x16_args_t *args);

#if defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
AMX_HK_STATIC_ASSERT(offsetof(avx512_f64_8x24_args_t, a_pack) == 0,   "avx512_f64_8x24_args_t.a_pack offset");
AMX_HK_STATIC_ASSERT(offsetof(avx512_f64_8x24_args_t, b_pack) == 8,   "avx512_f64_8x24_args_t.b_pack offset");
AMX_HK_STATIC_ASSERT(offsetof(avx512_f64_8x24_args_t, c)      == 16,  "avx512_f64_8x24_args_t.c offset");
AMX_HK_STATIC_ASSERT(offsetof(avx512_f64_8x24_args_t, k)      == 24,  "avx512_f64_8x24_args_t.k offset");
AMX_HK_STATIC_ASSERT(offsetof(avx512_f64_8x24_args_t, ldc_b)  == 32,  "avx512_f64_8x24_args_t.ldc_b offset");
AMX_HK_STATIC_ASSERT(offsetof(avx512_f64_8x24_args_t, alpha)  == 40,  "avx512_f64_8x24_args_t.alpha offset");
AMX_HK_STATIC_ASSERT(offsetof(avx512_f64_8x24_args_t, beta)   == 48,  "avx512_f64_8x24_args_t.beta offset");
AMX_HK_STATIC_ASSERT(offsetof(avx512_f64_8x24_args_t, flags)  == 56,  "avx512_f64_8x24_args_t.flags offset");
AMX_HK_STATIC_ASSERT(sizeof(avx512_f64_8x24_args_t)           == 64,  "avx512_f64_8x24_args_t size");

AMX_HK_STATIC_ASSERT(offsetof(avx512_c64_6x16_args_t, a_re_pack) == 0,  "avx512_c64_6x16_args_t.a_re_pack offset");
AMX_HK_STATIC_ASSERT(offsetof(avx512_c64_6x16_args_t, a_im_pack) == 8,  "avx512_c64_6x16_args_t.a_im_pack offset");
AMX_HK_STATIC_ASSERT(offsetof(avx512_c64_6x16_args_t, b_re_pack) == 16, "avx512_c64_6x16_args_t.b_re_pack offset");
AMX_HK_STATIC_ASSERT(offsetof(avx512_c64_6x16_args_t, b_im_pack) == 24, "avx512_c64_6x16_args_t.b_im_pack offset");
AMX_HK_STATIC_ASSERT(offsetof(avx512_c64_6x16_args_t, c_re_out)  == 32, "avx512_c64_6x16_args_t.c_re_out offset");
AMX_HK_STATIC_ASSERT(offsetof(avx512_c64_6x16_args_t, c_im_out)  == 40, "avx512_c64_6x16_args_t.c_im_out offset");
AMX_HK_STATIC_ASSERT(offsetof(avx512_c64_6x16_args_t, k)         == 48, "avx512_c64_6x16_args_t.k offset");
AMX_HK_STATIC_ASSERT(sizeof(avx512_c64_6x16_args_t)              == 56, "avx512_c64_6x16_args_t size");

AMX_HK_STATIC_ASSERT(offsetof(amx_row_pf_ab_args_t, ap)             == 0,   "amx_row_pf_ab_args_t.ap offset");
AMX_HK_STATIC_ASSERT(offsetof(amx_row_pf_ab_args_t, pf_l2_steps)    == 104, "amx_row_pf_ab_args_t.pf_l2_steps offset");
AMX_HK_STATIC_ASSERT(offsetof(amx_row_pf_ab_args_t, pf_b_l2)        == 112, "amx_row_pf_ab_args_t.pf_b_l2 offset");
AMX_HK_STATIC_ASSERT(offsetof(amx_row_pf_ab_args_t, pf_b_stride)    == 120, "amx_row_pf_ab_args_t.pf_b_stride offset");
AMX_HK_STATIC_ASSERT(offsetof(amx_row_pf_ab_args_t, pf_b_steps)     == 128, "amx_row_pf_ab_args_t.pf_b_steps offset");
AMX_HK_STATIC_ASSERT(offsetof(amx_row_pf_ab_args_t, pf_b_ahead_k)   == 136, "amx_row_pf_ab_args_t.pf_b_ahead_k offset");
AMX_HK_STATIC_ASSERT(sizeof(amx_row_pf_ab_args_t)                   == 144, "amx_row_pf_ab_args_t size");

AMX_HK_STATIC_ASSERT(offsetof(ifma_crt_tile1024_args_t, tile_rem_base) == 0,   "ifma_crt_tile1024_args_t.tile_rem_base");
AMX_HK_STATIC_ASSERT(offsetof(ifma_crt_tile1024_args_t, next_tile_rem) == 8,   "ifma_crt_tile1024_args_t.next_tile_rem");
AMX_HK_STATIC_ASSERT(offsetof(ifma_crt_tile1024_args_t, c_tile)        == 16,  "ifma_crt_tile1024_args_t.c_tile");
AMX_HK_STATIC_ASSERT(offsetof(ifma_crt_tile1024_args_t, next_c_tile)   == 24,  "ifma_crt_tile1024_args_t.next_c_tile");
AMX_HK_STATIC_ASSERT(offsetof(ifma_crt_tile1024_args_t, mu_row)        == 32,  "ifma_crt_tile1024_args_t.mu_row");
AMX_HK_STATIC_ASSERT(offsetof(ifma_crt_tile1024_args_t, nu_col)        == 40,  "ifma_crt_tile1024_args_t.nu_col");
AMX_HK_STATIC_ASSERT(offsetof(ifma_crt_tile1024_args_t, w156)          == 48,  "ifma_crt_tile1024_args_t.w156");
AMX_HK_STATIC_ASSERT(offsetof(ifma_crt_tile1024_args_t, m_52)          == 56,  "ifma_crt_tile1024_args_t.m_52");
AMX_HK_STATIC_ASSERT(offsetof(ifma_crt_tile1024_args_t, s)             == 64,  "ifma_crt_tile1024_args_t.s");
AMX_HK_STATIC_ASSERT(offsetof(ifma_crt_tile1024_args_t, r_lim)         == 72,  "ifma_crt_tile1024_args_t.r_lim");
AMX_HK_STATIC_ASSERT(offsetof(ifma_crt_tile1024_args_t, c_lim)         == 80,  "ifma_crt_tile1024_args_t.c_lim");
AMX_HK_STATIC_ASSERT(offsetof(ifma_crt_tile1024_args_t, ldc_bytes)     == 88,  "ifma_crt_tile1024_args_t.ldc_bytes");
AMX_HK_STATIC_ASSERT(offsetof(ifma_crt_tile1024_args_t, use_nt)        == 96,  "ifma_crt_tile1024_args_t.use_nt");
AMX_HK_STATIC_ASSERT(offsetof(ifma_crt_tile1024_args_t, alpha)         == 104, "ifma_crt_tile1024_args_t.alpha");
AMX_HK_STATIC_ASSERT(offsetof(ifma_crt_tile1024_args_t, beta)          == 112, "ifma_crt_tile1024_args_t.beta");
AMX_HK_STATIC_ASSERT(sizeof(ifma_crt_tile1024_args_t)                  == 120, "ifma_crt_tile1024_args_t size");
#undef AMX_HK_STATIC_ASSERT
#endif

#ifdef __cplusplus
}
#endif

#endif
