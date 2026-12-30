# Benchmark data

The six extracts contain selected measurements from two Intel Xeon Gold 6548Y+ processors with 64 physical cores in total and a sustained 250 W limit per socket. They support the calculations in [summarize.py](../benchmarks/arxiv_v1/summarize.py) but omit some points in the three figures, including the workspace sweep and the rectangular products. The original environment dumps and batch logs are omitted.

From the repository root, run the following with Python 3.9 or later.

```bash
python3 benchmarks/arxiv_v1/summarize.py
```

| Extract | Measurement |
|---|---|
| [BLAS](arxiv_v1_blas_core.txt) | DGEMM, ZGEMM and lower DSYRK throughput |
| [Fusion](arxiv_v1_fusion_abcd.txt) | Fused and separate reduction with INT8 or INT32 intermediate results |
| [Cholesky](arxiv_v1_solvers_table8.txt) | Cholesky solves at four matrix orders |
| [LU](arxiv_v1_lu_random_pivots.txt) | LU solves with random pivot locations |
| [Larger products](arxiv_v1_24k_3round.txt) | Real and complex products at order 24,576 |
| [Complex accuracy](arxiv_v1_zgemm_accuracy.txt) | Relative Frobenius error and largest scaled entrywise error |

BLAS speedups use the ratio of median throughputs. The order-16,384 DGEMM comparison with 16 moduli pools six windows per method across three rounds. Fusion and solver speedups use paired ratios within rounds. Solver measurements start at the indicated stage. Cholesky at orders 16,384 and 32,768 uses one round.

For a fresh measurement, see the [benchmark programs](../benchmarks/arxiv_v1/README.md).
