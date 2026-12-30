# Benchmarks

The six [measurement extracts](../../results/README.md) contain the fields needed to recompute selected results. They do not cover every point in the three figures. Run this command at the repository root with Python 3.9 or later.

```bash
python3 benchmarks/arxiv_v1/summarize.py
```

## Programs

| File | What it measures | Paper |
|---|---|---|
| `kc_1a.c` | Real `DGEMM`, this library or oneMKL (`-DUSE_MKL`) | Figures 1 (a), 6, and 7, Section 4.4, Table 4 |
| `zkc_1a.c` | Complex `ZGEMM`, this library or oneMKL | Figures 1 (b) and 6, Table 4 |
| `syrk_1a.c` | Lower `DSYRK`, this library or oneMKL | Figure 6 (a) |
| `ablation_1a.c` | Slab length and core-block height | Figure 8 |
| `bench_dgemm_row_probe_ext.c` | Cycles of the first and later rows inside a full call | Section 4.4 |
| `pmu_byte_micro.c`, `serial_pair.S` | Cycles and port counts of the fused loop, and the reduction on its own | Figure 3 (b), Section 3.2 |
| `tile_load/` | Tile loads from each cache level, and the fused loop with `TILELOADD` for `B` | Section 3.1, Figure 3 (b) |
| `mxp_1a.c`, `mkl_1a.c` | LU and Cholesky solvers, this library and oneMKL | Figure 1 (c), Table 5 |
| `pivot_ab/mxp_1a.c`, `pivot_ab/mkl_1a.c` | The same with `LU_ROWS=random`, which places the LU pivots at random | LU in Figure 1 (c) and Table 5 |
| `pivot_ab/lapack_inplace_1a.c` | In-place factorization, also with `LU_ROWS=random` | Section 4.5 |
| `supplement/z_accuracy.c` | Accuracy of complex products against quadruple precision | Section 4.2 |
| `supplement/fusion_b.patch`, `supplement/fusion_cd.patch` | Changes that build the comparison versions | Table 4 |

`measure_1a.h` and `solver_bench_common_1a.h` hold the shared timing and counter code.

## Build

You need Intel `icx` and, for the baselines, oneMKL. Run everything from the repository root:

```bash
source /opt/intel/oneapi/setvars.sh && make -j8 production phase35
```

Real `DGEMM` with this library, and the same program with oneMKL:

```bash
icx -std=gnu11 -O3 -fPIC -pie -march=sapphirerapids -Isrc -Ibenchmarks/arxiv_v1 \
    benchmarks/arxiv_v1/kc_1a.c -Lbuild -lozaki_core -ldl -lm -pthread -o build/d_oz
```

```bash
icx -std=gnu11 -O3 -fPIC -pie -march=sapphirerapids -DUSE_MKL -qopenmp -Isrc -Ibenchmarks/arxiv_v1 \
    -I"$MKLROOT/include" benchmarks/arxiv_v1/kc_1a.c -L"$MKLROOT/lib" -lmkl_rt -ldl -lm -pthread -o build/d_mkl
```

`zkc_1a.c` and `syrk_1a.c` build the same way. For the Stage 3 solver, add `-DNATIVE_ONLY` and link `-lozaki_mxp_native -lozaki_core`; for Stages 1 and 2, link `-lozaki_mxp -lozaki_core`.

Two programs include a file that is cut out of the library or the accuracy benchmark, so that no code is copied by hand. Create both files first, and add `-Ibuild` when you compile:

```bash
{ sed -n '/^\.macro KC_HALF /,/^\.endm/p; /^\.macro KC_PAIR /,/^\.endm/p' src/amx_hetero_kernels.S
  echo '.pushsection .rodata'; echo '.p2align 5'
  sed -n '/^\.Lkc_hi:/,/^[[:space:]]*\.popsection/p' src/amx_hetero_kernels.S
} > build/kc_pair.inc
```

```bash
sed -n '/^static inline uint64_t splitmix64_next/,/^static double now_sec/{ /^static double now_sec/!p; }' \
    src/bench_accuracy_boundary.c > build/distribution.inc
```

`supplement/z_accuracy.c` needs `distribution.inc`, and `serial_pair.S`, which is linked with `pmu_byte_micro.c`, needs `kc_pair.inc`.

### Additional measurement programs

The complex accuracy benchmark needs GCC's `libquadmath` for the binary128 reference. After generating `distribution.inc` above, build it from the repository root.

```bash
icx -std=gnu11 -O3 -march=sapphirerapids -DOZAKI_ASM_PROFILE=2 \
    -fp-model precise -ffp-contract=off -no-ftz -fPIC -pie -qopenmp \
    -Isrc -Ibuild -I"$MKLROOT/include" benchmarks/arxiv_v1/supplement/z_accuracy.c \
    -Lbuild -lozaki_core -L"$MKLROOT/lib" -lmkl_rt "$(gcc -print-file-name=libquadmath.so)" \
    -ldl -lm -pthread -o build/z_accuracy
```

The row timing probe requires an instrumented object. After building Profile B with `make production`, use separate output files so that instrumentation stays out of the production library. The following commands use Bash.

```bash
icx -std=gnu11 -O3 -fPIC -march=sapphirerapids -mamx-tile -mamx-int8 \
    -mavx512f -mavx512bw -mavx512dq -mavx512vl -mavx512cd -mavx512ifma \
    -mavx512vbmi -mavx512vbmi2 -pthread -Isrc -DOZAKI_ASM_PROFILE=2 \
    -fno-finite-math-only -fno-reciprocal-math -no-ftz -DOZAKI_ROW_TIMING_PROBE \
    -c src/ozaki_amx_kernels.c -o build/ozaki_amx_kernels_rowprobe.o
icx -std=gnu11 -O3 -ffp-contract=off -fPIC -pie -march=sapphirerapids \
    -DOZAKI_ASM_PROFILE=2 -Isrc benchmarks/arxiv_v1/bench_dgemm_row_probe_ext.c \
    build/{ozaki_moduli,text_p4k_amx,ozaki_amx_kernels_rowprobe,text_p4k_asm}.o \
    build/{amx_hetero_kernels,ozaki_avx512_fp64,ozaki_scaling,text_p4k_blas,ozaki_numa_blas}.o \
    -o build/bench_dgemm_row_probe_ext -lm -pthread
```

## Run

Settings are environment variables, read with `getenv` or `setting` in each source file. The arguments are the library that must be loaded, whether to save the result (`1`) or not (`0`), and a reference file. This times real `DGEMM` at order 16,384 on 64 cores for about 10 seconds:

```bash
LD_LIBRARY_PATH=build CORES=64 M=16384 N=16384 K=16384 S=16 WARM=2 SECS=10 \
    taskset -c 0-63 build/d_oz "$PWD/build/libozaki_core.so" 0 /dev/null
```

The programs read hardware counters. They stop with `PERF_ERROR` where `perf_event_open` cannot count them, as in most virtual machines, and reject a run when other programs use the CPUs.

The main throughput comparisons alternate this library and oneMKL over three rounds.
