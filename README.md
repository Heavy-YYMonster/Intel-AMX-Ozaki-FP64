# Intel-AMX-Ozaki-FP64

> [简体中文](README_ZH.md) · [日本語](README_JA.md) · [Quickstart](#quickstart) · [Python](#python) · [Jupyter](#jupyter-notebook) · [Performance](#performance) · [Settings](#settings) · [Limits](#limits) · [Recompute results](#recompute-results) · [Attribution](#algorithm-attribution) · [Citation](#citation) · [License](#license)

> **[Boosting FP64 Linear Algebra on Intel Xeon with AMX via the Ozaki-II Scheme](https://arxiv.org/abs/2612.49098)**<br>
> Huanyu Zhang · [arXiv:2612.49098v1](https://arxiv.org/abs/2612.49098v1) [cs.DC] · 30 December 2026 · [PDF](https://arxiv.org/pdf/2612.49098) · [Citation](#citation)

**Double-precision (FP64) matrix multiplication and linear solvers that run on Intel AMX.**

This library provides `DGEMM`, `ZGEMM`, `DSYRK`, LU and Cholesky solvers for **Linux on x86-64** with Intel AMX. Use `LD_PRELOAD` with an existing BLAS application, call the Python bindings, or link the C library directly.

The Ozaki-II scheme splits an FP64 matrix product into exact INT8 products. While AMX multiplies one block, AVX-512 on the same core reduces the previous block with Barrett arithmetic. Frequent reduction keeps each intermediate residue in one byte. More rows fit in L2, so the core can reuse each panel of the right operand across more rows.

[Benchmark data](results/README.md) · [Benchmark programs](benchmarks/arxiv_v1/README.md) · [Arithmetic notes](docs/numerical_principles_EN.md)

![Effective FP64 throughput compared with oneMKL](results/figures/xeon_headline_comparison.svg)

| Operation (64 cores) | oneMKL 2025.3 | This library | Speedup |
|---|---:|---:|---:|
| Real `DGEMM`, order 16,384, `s = 16` | 4.05 TFLOPS | **12.99 TFLOPS** | **3.21×** |
| Complex `ZGEMM`, order 16,384, `s = 18` | 4.53 TFLOPS | **22.86 TFLOPS** | **5.05×** |
| Lower `DSYRK`, 24,576 × 4,096, `s = 16` | 3.97 TFLOPS | **10.11 TFLOPS** | **2.55×** |
| LU solve, order 65,536, Stage 3 | 2.26 TFLOPS | **8.47 TFLOPS** | **3.75×** |
| Cholesky solve, order 65,536, Stage 3 | 2.77 TFLOPS | **8.57 TFLOPS** | **3.09×** |

We measured both libraries on two Intel Xeon Gold 6548Y+ processors (64 physical cores, 250 W per socket) using `icx` 2025.3. Effective TFLOPS use standard FP64 operation counts and end-to-end times, including encoding and reconstruction. The complex product uses 2M. Both solvers start directly at Stage 3 with one right-hand side. Their speedups are medians of paired ratios across three rounds.

The real and complex products above matched or improved on oneMKL accuracy on the well-scaled inputs tested. See [accuracy limits and fallback](#limits) for wider exponent ranges. At order 16,384, the `balanced` preset reduced DGEMM workspace from 16.13 to 7.13 GiB while retaining 95.2% of throughput.

---

## Quickstart

Use a terminal on the **x86-64 Linux machine with Intel AMX** that will run Python. From the directory containing `Makefile`, choose **one** path below. You need Bash, Make, GCC 11 or later, Python 3.9 or later with `venv`, and access to Python packages. For notebooks, [start with Jupyter](#jupyter-notebook).

### Python

```bash
bash examples/setup_python.sh
source .venv-ozaki/bin/activate
```

The [setup script](examples/setup_python.sh) checks the CPU, builds and tests the libraries with GCC, upgrades pip in `.venv-ozaki`, and installs NumPy and the editable bindings. It finishes with `PASS`. To return later, just run `source .venv-ozaki/bin/activate` from the project root.

Paste this entire block into the same terminal. It compares every entry of a 512 × 512 product with NumPy. Expect `PASS · (512, 512)` and a small relative error.

```bash
python - <<'PY'
import numpy as np
import ozaki_amx as oz

rng = np.random.default_rng(0)
A = rng.standard_normal((512, 512))
B = rng.standard_normal((512, 512))
C = oz.dgemm(A, B)
ref = A @ B
error = np.linalg.norm(C - ref) / np.linalg.norm(ref)
if not error < 1e-12:
    raise ArithmeticError(f"DGEMM relative error = {error:.3e}")
print(f"PASS · {C.shape} · relative error = {error:.3e}")
PY
```

<details>
<summary>Manual setup without the script</summary>

```bash
make CC=gcc -j8 production && make CC=gcc quickcheck
python3 -m venv .venv-ozaki
source .venv-ozaki/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[numpy]"
python examples/quickstart.py
```

</details>

<details>
<summary>More examples at order 4,096 · DGEMM, complex ZGEMM, DSYRK and LU</summary>

```python
import numpy as np
import ozaki_amx as oz

rng = np.random.default_rng(0)
n = 4096
A = rng.standard_normal((n, n))
B = rng.standard_normal((n, n))

C = oz.dgemm(A, B)                                     # A @ B with s = 16
Z = oz.zgemm(A + 1j * B, B - 1j * A, algo="2m", s=18)  # complex product
L = oz.dsyrk_lower(A)                                  # lower triangle of A @ A.T

S = np.asfortranarray(A + n * np.eye(n))
b = np.ones((n, 1), order="F")
x, info = oz.solve(S, b, return_info=True)  # LU solve with a backward-error check
print(info["stage_used"], info["final_hpl_err"])

oz.trim_workspace()                         # return cached memory
```

[`examples/quickstart.py`](examples/quickstart.py) runs every operation and checks each result:

```bash
python3 examples/quickstart.py
```

</details>

### Jupyter Notebook

Run this **instead of the Python setup above** on the machine hosting your kernel. It does the same checks and registers a kernel for your user account. You do not need `LD_PRELOAD`.

```bash
bash examples/setup_python.sh --jupyter
```

1. Refresh Jupyter and open [examples/first-product.ipynb](examples/first-product.ipynb).
2. Select **Python (Ozaki AMX 1.0.0)**. Choose **Restart Kernel and Run All Cells**.
3. Look for `PASS · both checks completed`. The notebook checks a matrix product and a linear solve.

Starting without JupyterLab? After setup, run these commands in the same directory.

```bash
source .venv-ozaki/bin/activate
python -m pip install jupyterlab
python -m jupyter lab examples/first-product.ipynb
```

**Wrong kernel?** Run `import sys; print(sys.executable)` in a cell. The path should point into `.venv-ozaki`. Keep the checkout and `build/` together. Restart the kernel after rebuilding. On an offline cluster, configure a package mirror or point `PIP_FIND_LINKS` at a local wheel directory with `PIP_NO_INDEX=1` before setup.

## Native build and existing BLAS applications

### 1. Check the processor

```bash
grep -o -w -E 'amx_int8|amx_tile|avx512ifma|avx512vbmi|avx512_vbmi2|avx512_vnni' /proc/cpuinfo | sort -u
```

Check for all six flags and for OS support for enabling AMX tile state. Stage 1 also needs `amx_bf16`. In a virtual machine, check whether the host exposes AMX to the guest.

### 2. Build

Use `make` with GCC (version 11 or later) or Intel `icx`. The default build requires no external BLAS library.

Run these commands from the repository root.

```bash
make -j8 && make quickcheck
```

`make` writes three libraries to `build/`. `make quickcheck` checks real and complex products and exercises the solvers.

`make` uses `icx` when it is on your `PATH` and `gcc` otherwise. For the reported results we used `icx`. Load it with `source /opt/intel/oneapi/setvars.sh`.

### 3. Speed up a program you already have

For the NumPy example below, activate a Python environment with NumPy installed first.

Set `LD_PRELOAD` when starting the program. This example uses NumPy and enables diagnostic output.

```bash
OZAKI_VERBOSE=1 LD_PRELOAD="$PWD/build/libozaki_dgemm.so" python3 -c "
import numpy as np
A = np.random.rand(4096, 4096)
print((A @ A).sum())"
```

With `OZAKI_VERBOSE=1`, the library reports each large product on `stderr`. Look for `-> AMX`:

```text
[ozaki-preload] scipy_cblas_dgemm64_ NN 4096x4096x4096 s=16 -> AMX ... ms (... GF) [EncA=... AMX=... CRT=...]
```

Preloading works when an application calls a supported symbol in a dynamically linked BLAS library. This includes many NumPy and SciPy builds. Check the log to confirm which path ran. Small products and systems without AMX normally use the original BLAS.

To compare with the original library, run the same command with `OZAKI_DISABLE=1`.

### 4. Call it from C

This function computes `C = A × B` for row-major `n × n` matrices with `s = 16` and returns 0 on success.

```c
#include "ozaki_blas.h"

int multiply(int n, const double *A, const double *B, double *C) {
    if (ozaki_amx_request_perm() != 0) return 1;
    ozaki_blas_ctx_t *ctx = ozaki_blas_ctx_create(0, OZAKI_NUMA_AUTO, 0, 0, 0, 16);
    if (!ctx) return 1;
    int rc = ozaki_numa_dgemm_ex(ctx, OZAKI_NO_TRANS, OZAKI_NO_TRANS, n, n, n,
                                 1.0, A, n, B, n, 0.0, C, n, 16, NULL, NULL);
    ozaki_blas_ctx_destroy(ctx);
    return rc;
}
```

For repeated calls, move context creation and destruction outside the loop to reuse the worker threads and workspace. [`examples/quickstart_c.c`](examples/quickstart_c.c) is a complete program.

```bash
make build/quickstart_c && ./build/quickstart_c
```

To link your own program:

```bash
gcc -O3 -Isrc your_program.c -Lbuild -lozaki_core -Wl,-rpath,"$PWD/build" -lm -pthread -o your_program
```

To multiply several matrices `A` by the same complex `B`, `ozaki_blas_zgemm_2m_fixed_b` in [`src/ozaki_zgemm.h`](src/ozaki_zgemm.h) keeps the encoded `B` between calls. None of the published numbers use it.

### If something goes wrong

| What you see | What to do |
|---|---|
| No `-> AMX` line, only `native BLAS (shape heuristic)` | The product is too small to gain. By default the library takes real products with every dimension at least 1,536 and `M·N·K` at least 2048³. |
| No `[ozaki-preload]` line at all | Set `OZAKI_VERBOSE=1` and check that the application dynamically links a supported BLAS symbol. |
| `ozaki_amx_request_perm()` fails | The kernel or the virtual machine does not allow AMX. Repeat step 1. |
| Python cannot find the library | Run `make` first, or set `OZAKI_LIB_DIR` to the `build` directory. |
| Too much memory | Choose a [memory preset](#memory). |

---

## Performance

### BLAS throughput and workspace

![BLAS throughput versus oneMKL, the effect of the modulus count, and the workspace trade-off](results/figures/blas_throughput.svg)

- **Library comparison.** Panel (a) compares each operation with oneMKL on the same number of cores. Single-socket runs use 32 cores, all others 64.
- **Modulus count.** At order 16,384, storing INT8 residues instead of INT32 partial sums raised DGEMM throughput by 20–21% at all nine tested values of `s`. Fewer moduli can reduce [accuracy](#accuracy).
- **Workspace.** Panel (c) uses a separate run of the uncapped `performance` preset as 100% for each operation. With `balanced`, DGEMM retained 95.2% of throughput and complex 2M retained 96.0%.

### Matrix sizes, shapes and layouts

![DGEMM with INT8 residues and INT32 partial sums across square, rectangular and transposed products and a Schur update](results/figures/generality.svg)

On 64 cores with `s = 16`, INT8 residues improved throughput by **4–52% over the INT32 design** across all 18 cases. The oneMKL markers cover only square products of orders 4,096, 8,192 and 16,384.

Square orders 4,096, 8,192, 16,384 and 24,576 use medians from three rounds. Each remaining case uses one timing window of at least 6 seconds. The [measurement extracts](results/README.md) cover a subset of the plotted results.

---

## Settings

### Accuracy

`s` counts moduli. A real product uses one INT8 product per modulus, and complex 2M uses two. Increasing `s` retains more bits at the cost of more work.

| `s` | When to use it | DGEMM, order 16,384 |
|---|---|---:|
| **16** (default) | FP64 accuracy when the entries have similar magnitudes | 12.99 TFLOPS |
| 18 to 25 | Entries that differ by many orders of magnitude | 11.64 to 8.36 TFLOPS |
| 14 | Solvers that correct the result with iterative refinement | 14.71 TFLOPS |

With automatic selection, complex multiplication uses 17 moduli for 2M and 16 for 4M. The library may choose 4M when real and imaginary parts differ greatly in magnitude. To use the 2M settings measured above, pass `algo="2m", s=18` in Python or set both `OZAKI_ZGEMM_ALGO=2m` and `OZAKI_ZGEMM_S=18` when preloading.

### Environment variables for `LD_PRELOAD`

| Variable | Default | Meaning |
|---|---|---|
| `OZAKI_S` | `16` | `2` to `25`, or `auto` |
| `OZAKI_ZGEMM_ALGO` | `auto` | Complex algorithm. Choose `auto`, `2m`, or `4m` |
| `OZAKI_ZGEMM_S` | `0` | Complex modulus count. Use `0` for the default, 2–18 for 2M or 2–25 for 4M |
| `OZAKI_THREADS` | automatic | Follows `MKL_NUM_THREADS`, `OMP_NUM_THREADS`, then CPU affinity |
| `OZAKI_NUMA` | `auto` | `auto`, `single`, or `dual` socket |
| `OZAKI_MIN_DIM` | `1536` | Minimum real GEMM dimension. Setting this explicitly also changes the volume threshold to its cube |
| `OZAKI_VERBOSE` | `0` | `1` prints every decision and stage time |
| `OZAKI_DISABLE` | `0` | `1` sends everything to the original BLAS library |

### Memory

At order 16,384, real DGEMM used 16.13 GiB of workspace by default, excluding the input and output matrices. The percentages below use the `performance` run in the same preset sweep as the baseline.

| Preset | Cap, real / complex | Workspace used, real | DGEMM speed kept |
|---|---:|---:|---:|
| `performance` (default) | none | 16.13 GiB | 100% |
| `balanced` | 8 / 18 GiB | 7.13 GiB | 95.2% |
| `compact` | 5 / 10 GiB | 4.63 GiB | 83.5% |
| `minimum` | 3 / 6 GiB | 2.63 GiB | 78.1% |

The caps are for two sockets and halve on one. In Python, pass `workspace="balanced"`. In C, call `ozaki_blas_ctx_set_workspace_budget(ctx, OZAKI_WS_BALANCED, 0)`. If no plan fits the cap, the call fails before it writes to `C`.

### Linear solvers

`oz.solve` (LU) and `oz.cholesky_solve` check the backward error of every solution. The default build runs Stage 3, which is full precision and needs no other library. With `icx` and oneMKL you can also build Stages 1 and 2, which factor in lower precision, refine in FP64, and move to the next stage when the error is too large:

```bash
source /opt/intel/oneapi/setvars.sh && make -j8 phase35
```

On the well-conditioned systems tested at order 65,536, Stage 1 used AMX-BF16 updates and FP64 iterative refinement to reach 23.97 TFLOPS for LU and 31.55 TFLOPS for Cholesky. The number of refinement steps depends on the matrix. An automatic solve also pays for any stages it tries before escalating.

---

## Limits

- **Small products.** On 64 cores the library roughly matches oneMKL at order 2,560 and is 1.86× as fast at order 4,096.
- **Exponent spread.** By default, real GEMM falls back to AVX-512 FP64 if the exponents of nonzero entries in any input row or column span at least 36 bits. A larger `s` can reduce truncation error. The separate `OZAKI_MAX_ROW_SPREAD` setting controls the guard. A direct call under a workspace cap returns an error if it needs this fallback. Solver tests at orders 32,768 and above used a 48-bit threshold.
- **`NaN` and `Inf` are not supported.** The call returns an error and leaves `C` unchanged. With `LD_PRELOAD`, the original BLAS library handles it.
- **Ill-conditioned LU with one right-hand side** can lose time in Stage 1. With the hybrid solver, use `stage1_prec="stage2"` to skip it.
- **Tested hardware.** All published numbers come from one dual-socket Xeon Gold 6548Y+ server.

---

## How it works

1. **Split.** Scale each row of `A` and column of `B`, cut the entries to integers, and store the remainders modulo `s` small integers as INT8.
2. **Multiply.** Run `s` exact INT8 matrix products on AMX. While AMX works on one tile block, AVX-512 reduces the previous block modulo the same integer, using execution ports that AMX leaves free.
3. **Rebuild.** Combine the `s` remainders with the Chinese Remainder Theorem in AVX-512 IFMA and round once to FP64.

At order 16,384 with `s = 16`, DGEMM reduces partial sums every 1,024 elements along K. Compared with tuned INT32 partial sums, estimated DRAM reads fell from 81.2 to 44.8 GB per call and throughput rose by about 20%. See the [arithmetic notes](docs/numerical_principles_EN.md).

## Recompute results

Use Python 3.9 or later on any machine to recompute throughput, speedups and complex accuracy from the [measurement extracts](results/README.md). To run the experiments on AMX hardware, follow the [benchmark build instructions](benchmarks/arxiv_v1/README.md).

```bash
python3 benchmarks/arxiv_v1/summarize.py
```

The arithmetic checks run without AMX. The moduli check uses `clang` to compile a small C helper.

```bash
python3 scripts/verify_v2_moduli.py && python3 scripts/verify_v2_crt_math.py
```

The full Python test needs AMX and at least 8 CPUs:

```bash
PYTHONPATH=python python3 python/ozaki_amx/tests/test_ozaki_python.py
```

## Source layout

| Path | Contents |
|---|---|
| `src/` | Library, tests, and benchmarks. `amx_hetero_kernels.S` holds the two assembly loops; the rest is C11 with AVX-512 intrinsics |
| `python/ozaki_amx/` | Python package |
| `examples/` | Python setup, Jupyter notebook, Python and C examples |
| `benchmarks/arxiv_v1/` | Performance and accuracy benchmarks |
| `results/` | Measurement extracts |
| `docs/` | Numerical principles in English and Chinese |

## Algorithm attribution

This library independently implements the **Ozaki-II scheme** for Intel AMX. Katsuhisa Ozaki, Yuki Uchino, and Toshiyuki Imamura proposed the original algorithm ([IJHPCA 2026](https://doi.org/10.1177/10943420261467787) · [arXiv:2504.08009](https://arxiv.org/abs/2504.08009)).

## Acknowledgments

The author gratefully acknowledges the support of the Google Antigravity Research Access Program.

## Citation

If you use this implementation, please cite the preprint and specify the software version you used. Cite the original article above when discussing the algorithm.

- **Preprint** — Huanyu Zhang. *[Boosting FP64 Linear Algebra on Intel Xeon with AMX via the Ozaki-II Scheme](https://arxiv.org/abs/2612.49098)*. [arXiv:2612.49098v1](https://arxiv.org/abs/2612.49098v1) [cs.DC], 2026.
- **Software** — [Intel-AMX-Ozaki-FP64 1.0.0](https://github.com/Heavy-YYMonster/Intel-AMX-Ozaki-FP64). See [CITATION.cff](CITATION.cff) for citation metadata.

<details>
<summary>BibTeX for the preprint, software and original algorithm</summary>

```bibtex
@misc{zhang2026amxozakifp64,
  author        = {Zhang, Huanyu},
  title         = {Boosting {FP64} Linear Algebra on {Intel Xeon} with {AMX} via the {Ozaki-II} Scheme},
  year          = {2026},
  month         = dec,
  howpublished  = {arXiv:2612.49098 [cs.DC]},
  eprint        = {2612.49098},
  archivePrefix = {arXiv},
  primaryClass  = {cs.DC},
  doi           = {10.48550/arXiv.2612.49098},
  url           = {https://arxiv.org/abs/2612.49098}
}

@misc{zhang2026amxozakifp64software,
  author       = {Zhang, Huanyu},
  title        = {{Intel-AMX-Ozaki-FP64}},
  year         = {2026},
  howpublished = {Software, version 1.0.0},
  url          = {https://github.com/Heavy-YYMonster/Intel-AMX-Ozaki-FP64}
}

@article{ozaki2026ozaki2,
  author        = {Ozaki, Katsuhisa and Uchino, Yuki and Imamura, Toshiyuki},
  title         = {{Ozaki} Scheme {II}: A {GEMM}-oriented emulation of floating-point matrix multiplication using an integer modular technique},
  journal       = {The International Journal of High Performance Computing Applications},
  year          = {2026},
  doi           = {10.1177/10943420261467787},
  eprint        = {2504.08009},
  archivePrefix = {arXiv},
  url           = {https://arxiv.org/abs/2504.08009}
}
```

</details>

## License

Copyright © 2026 Huanyu Zhang. This software is licensed under the [Apache License 2.0](LICENSE). [Version 1 of the preprint](https://arxiv.org/abs/2612.49098v1) incorrectly lists MIT as the software license.
