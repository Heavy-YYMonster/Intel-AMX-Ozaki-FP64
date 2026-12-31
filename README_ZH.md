# Intel-AMX-Ozaki-FP64

> [English](README.md) · [日本語](README_JA.md) · [快速上手](#快速上手) · [Python](#python) · [Jupyter](#jupyter-notebook) · [性能实测](#性能实测) · [设置](#设置) · [使用限制](#使用限制) · [复算结果](#复算结果) · [算法出处](#算法出处) · [引用](#引用) · [许可证](#许可证)

> **[Boosting FP64 Linear Algebra on Intel Xeon with AMX via the Ozaki-II Scheme](https://arxiv.org/abs/2612.49098)**<br>
> Huanyu Zhang · [arXiv:2612.49098v1](https://arxiv.org/abs/2612.49098v1) [cs.DC] · 2026 年 12 月 30 日 · [PDF](https://arxiv.org/pdf/2612.49098) · [引用](#引用)

**用 Intel AMX 加速双精度（FP64）矩阵乘法和线性求解。**

本库面向 **x86-64 Linux** 上支持 Intel AMX 的至强处理器，提供 `DGEMM`、`ZGEMM`、`DSYRK`、LU 和 Cholesky 求解器。可以通过 `LD_PRELOAD` 加速已有程序，也可以从 Python 或 C 直接调用。

Ozaki-II 将 FP64 矩阵乘法分解成多次精确的 INT8 矩阵乘法。AMX 计算当前微块时，同一核心的 AVX-512 对上一个微块做 Barrett 约简。频繁约简让每个中间余数只占 1 字节，L2 缓存可以容纳更多行，同一块输入数据也能被复用更多次。

[实测数据（英文）](results/README.md) · [基准程序（英文）](benchmarks/arxiv_v1/README.md) · [数值原理](docs/numerical_principles.md)

![与 oneMKL 的 FP64 吞吐对比](results/figures/xeon_headline_comparison.svg)

| 运算（64 核） | oneMKL 2025.3 | 本库 | 加速比 |
|---|---:|---:|---:|
| 实数 `DGEMM`，16,384 阶，`s = 16` | 4.05 TFLOPS | **12.99 TFLOPS** | **3.21×** |
| 复数 `ZGEMM`，16,384 阶，`s = 18` | 4.53 TFLOPS | **22.86 TFLOPS** | **5.05×** |
| 下三角 `DSYRK`，24,576 × 4,096，`s = 16` | 3.97 TFLOPS | **10.11 TFLOPS** | **2.55×** |
| LU 求解，65,536 阶，Stage 3 | 2.26 TFLOPS | **8.47 TFLOPS** | **3.75×** |
| Cholesky 求解，65,536 阶，Stage 3 | 2.77 TFLOPS | **8.57 TFLOPS** | **3.09×** |

数据来自两颗 Intel Xeon Gold 6548Y+，共 64 个物理核，每路功耗上限 250 W，编译器为 `icx` 2025.3。按标准 FP64 运算量和端到端耗时计算有效吞吐，包含编码和重构。复数一行采用 2M。两项求解器结果均为从 Stage 3 直接开始、单右端项的完整求解，倍数取三轮配对比值的中位数。

在元素量级相近的测试输入上，表中实数和复数矩阵乘法的精度达到或超过 oneMKL。对于量级相差很大的数据，请先阅读[精度和回退条件](#使用限制)。在 16,384 阶实数乘法中，`balanced` 将工作区从 16.13 GiB 减至 7.13 GiB，吞吐保留 95.2%。

---

## 快速上手

在**支持 Intel AMX 的 x86-64 Linux 主机**上打开终端，进入含有 `Makefile` 的项目目录。需要 Bash、Make、GCC 11 或更高版本、带 `venv` 的 Python 3.9 或更高版本，以及可用的 Python 软件源。下面选一条路线即可。用 Notebook 的读者可以[直接跳到 Jupyter](#jupyter-notebook)。

### Python

```bash
bash examples/setup_python.sh
source .venv-ozaki/bin/activate
```

[安装脚本](examples/setup_python.sh)会检查 CPU，用 GCC 编译并测试原生库，在项目的 `.venv-ozaki` 环境中升级 pip，再安装 NumPy 和可编辑的 Python 绑定。最后看到 `PASS` 就说明安装成功。以后重新打开终端，在项目目录执行 `source .venv-ozaki/bin/activate` 即可。

把下面整段复制到同一个终端。它会把 512 × 512 的矩阵乘积与 NumPy 的结果逐元素比较。看到 `PASS · (512, 512)` 和一个很小的相对误差就算通过。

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
<summary>手动安装步骤</summary>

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
<summary>进阶示例 · 4096 阶实数乘法、复数乘法、对称更新与 LU 求解</summary>

```python
import numpy as np
import ozaki_amx as oz

rng = np.random.default_rng(0)
n = 4096
A = rng.standard_normal((n, n))
B = rng.standard_normal((n, n))

C = oz.dgemm(A, B)                                     # A @ B，s = 16
Z = oz.zgemm(A + 1j * B, B - 1j * A, algo="2m", s=18)  # 复数乘法
L = oz.dsyrk_lower(A)                                  # A @ A.T 的下三角

S = np.asfortranarray(A + n * np.eye(n))
b = np.ones((n, 1), order="F")
x, info = oz.solve(S, b, return_info=True)  # LU 求解，并检查后向误差
print(info["stage_used"], info["final_hpl_err"])

oz.trim_workspace()                         # 归还缓存的内存
```

[`examples/quickstart.py`](examples/quickstart.py) 会把所有运算跑一遍并检查结果：

```bash
python3 examples/quickstart.py
```

</details>

### Jupyter Notebook

在**运行 Jupyter 内核的机器**上执行下面这条命令即可。它包含上面 Python 路线的安装和检查，还会为当前用户注册内核。无需设置 `LD_PRELOAD`。

```bash
bash examples/setup_python.sh --jupyter
```

1. 刷新 Jupyter，打开 [examples/first-product.ipynb](examples/first-product.ipynb)。
2. 选择 **Python (Ozaki AMX 1.0.0)** 内核，点击“重启内核并运行所有单元格”。
3. 看到 `PASS · both checks completed`，说明矩阵乘法和线性方程求解都通过了验算。

还没装 JupyterLab？上面的脚本运行成功后，在同一目录执行以下命令。

```bash
source .venv-ozaki/bin/activate
python -m pip install jupyterlab
python -m jupyter lab examples/first-product.ipynb
```

**选错内核时**，在单元格中执行 `import sys; print(sys.executable)`，确认路径指向 `.venv-ozaki`。请保留项目目录和其中的 `build/`，重新编译后重启内核。离线集群可在安装前配置软件镜像，或设置 `PIP_NO_INDEX=1` 并将 `PIP_FIND_LINKS` 指向本地 wheel 目录。

## 原生编译与已有 BLAS 程序

### 1. 检查处理器

```bash
grep -o -w -E 'amx_int8|amx_tile|avx512ifma|avx512vbmi|avx512_vbmi2|avx512_vnni' /proc/cpuinfo | sort -u
```

上述六项是运行本库的基础检查。还需要操作系统允许进程使用 AMX tile 状态。运行 Stage 1 还需要 `amx_bf16`。若虚拟机中看不到 AMX，请检查宿主机和虚拟机的 CPU 配置。

### 2. 编译

需要 `make` 和 C 编译器（GCC 11 或更高版本，或 Intel `icx`）。默认构建不依赖外部 BLAS。

从仓库根目录运行以下命令。

```bash
make -j8 && make quickcheck
```

`make` 会在 `build/` 下生成三个库。`make quickcheck` 会检查实数和复数乘法以及求解器。

如果 `PATH` 里有 `icx`，`make` 会用它，否则用 `gcc`。上表使用 `icx`，使用前先运行 `source /opt/intel/oneapi/setvars.sh`。

### 3. 加速已有的程序

先激活已安装 NumPy 的 Python 环境，再在启动程序时指定 `LD_PRELOAD`。下面的例子会打印诊断信息。

```bash
OZAKI_VERBOSE=1 LD_PRELOAD="$PWD/build/libozaki_dgemm.so" python3 -c "
import numpy as np
A = np.random.rand(4096, 4096)
print((A @ A).sum())"
```

设了 `OZAKI_VERBOSE=1`，每次大矩阵乘法都会在 `stderr` 打印一行。看到 `-> AMX` 就说明生效了：

```text
[ozaki-preload] scipy_cblas_dgemm64_ NN 4096x4096x4096 s=16 -> AMX ... ms (... GF) [EncA=... AMX=... CRT=...]
```

预加载适用于动态链接、调用本库支持的 BLAS 符号的程序，例如部分 NumPy 和 SciPy 构建。请用日志确认实际路径。小矩阵或不支持 AMX 的处理器通常会交给原有 BLAS。

想和原来的库比速度，加上 `OZAKI_DISABLE=1` 再运行一次。

### 4. 用 C 调用

下面的函数计算行主序 `n × n` 矩阵的乘积 `C = A × B`，使用 16 个模数，成功时返回 0。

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

反复计算时，把 `ctx` 的创建和销毁移到循环外，就能复用工作线程和工作区。完整程序见 [`examples/quickstart_c.c`](examples/quickstart_c.c)。

```bash
make build/quickstart_c && ./build/quickstart_c
```

链接自己的程序：

```bash
gcc -O3 -Isrc your_program.c -Lbuild -lozaki_core -Wl,-rpath,"$PWD/build" -lm -pthread -o your_program
```

如果要用同一个复数 `B` 连续乘多个 `A`，可以用 [`src/ozaki_zgemm.h`](src/ozaki_zgemm.h) 里的 `ozaki_blas_zgemm_2m_fixed_b`，它会在多次调用之间保留编码后的 `B`。公布的数字都没有使用这个接口。

### 遇到问题

| 现象 | 处理办法 |
|---|---|
| 没有 `-> AMX`，只有 `native BLAS (shape heuristic)` | 矩阵太小，用 AMX 不划算。默认只接管三个维度都不小于 1,536、且 `M·N·K` 不小于 2048³ 的实数乘法。 |
| 完全没有 `[ozaki-preload]` 开头的行 | 先设置 `OZAKI_VERBOSE=1`，再检查程序是否通过动态链接调用本库支持的 BLAS 函数。 |
| `ozaki_amx_request_perm()` 失败 | 内核或虚拟机不允许使用 AMX，重新做第 1 步。 |
| Python 找不到库 | 先运行 `make`，或者把 `OZAKI_LIB_DIR` 设为 `build` 目录。 |
| 内存占用太大 | 选一个[内存预设](#内存)。 |

---

## 性能实测

### BLAS 吞吐与工作区

![BLAS 吞吐与 oneMKL 的对比、模数个数的影响以及工作区与性能的权衡](results/figures/blas_throughput.svg)

- **库间对比。** 图 (a) 的每项运算都与相同核数下的 oneMKL 比较。标注单路的测试使用 32 核，其余使用 64 核。
- **模数个数。** 在 16,384 阶 DGEMM 上，将 INT32 部分和改为 INT8 余数后，测过的九个 `s` 值下吞吐都提高了 20–21%。减少模数可能降低[精度](#精度)。
- **工作区。** 图 (c) 将每种运算在本组测试中单独测量的 `performance` 档设为 100%。`balanced` 档保留了实数 DGEMM 吞吐的 95.2% 和复数 2M 吞吐的 96.0%。

### 矩阵规模、形状与布局

![方阵、矩形、转置乘法与 Schur 补更新中 INT8 余数和 INT32 部分和两种 DGEMM 方案的吞吐](results/figures/generality.svg)

在 64 核、`s = 16` 的 18 组测试中，INT8 余数方案的吞吐**比 INT32 部分和方案高 4–52%**。图中的 oneMKL 实测点仅覆盖 4,096、8,192 和 16,384 阶的方阵乘法。

4,096、8,192、16,384 和 24,576 阶的方阵乘法取三轮中位数，其余各测一个不少于 6 秒的窗口。[公开的测量数据](results/README.md)覆盖图中的部分结果。

---

## 设置

### 精度

`s` 是模数个数。实数乘法为每个模数做一次 INT8 矩阵乘法，复数 2M 则做两次。增加模数可以保留更多有效位，同时会增加计算量。

| `s` | 适用场景 | DGEMM，16,384 阶 |
|---|---|---:|
| **16**（默认） | 元素大小相近，需要 FP64 精度 | 12.99 TFLOPS |
| 18 到 25 | 元素相差很多个数量级 | 11.64 到 8.36 TFLOPS |
| 14 | 会用迭代精化修正结果的求解器 | 14.71 TFLOPS |

自动选择模数个数时，复数 2M 路径使用 17 个模数，4M 路径使用 16 个。实部与虚部量级相差很大时，库可能自动选择 4M。复现上表的 2M 设置时，在 Python 中传入 `algo="2m", s=18`，或在预加载时同时设置 `OZAKI_ZGEMM_ALGO=2m` 和 `OZAKI_ZGEMM_S=18`。

### `LD_PRELOAD` 的环境变量

| 变量 | 默认值 | 含义 |
|---|---|---|
| `OZAKI_S` | `16` | `2` 到 `25`，或 `auto` |
| `OZAKI_ZGEMM_ALGO` | `auto` | 复数算法，可选 `auto`、`2m` 或 `4m` |
| `OZAKI_ZGEMM_S` | `0` | 复数乘法的模数个数。选 `0` 使用默认值，2M 支持 2–18，4M 支持 2–25 |
| `OZAKI_THREADS` | 自动 | 依次参考 `MKL_NUM_THREADS`、`OMP_NUM_THREADS` 和 CPU 亲和性 |
| `OZAKI_NUMA` | `auto` | `auto`、`single`（单路）或 `dual`（双路） |
| `OZAKI_MIN_DIM` | `1536` | 接管实数乘法的最小维度。显式设置时，运算规模的门槛也改为该值的立方 |
| `OZAKI_VERBOSE` | `0` | `1` 会打印每次选择和各阶段耗时 |
| `OZAKI_DISABLE` | `0` | `1` 会把所有调用交还给原来的 BLAS 库 |

### 内存

16,384 阶的实数乘法默认占用 16.13 GiB 工作区，不含输入和输出矩阵。下表以同一组测试中的 `performance` 吞吐为基准。

| 预设 | 上限（实数 / 复数） | 实数实际占用 | 保留的 DGEMM 速度 |
|---|---:|---:|---:|
| `performance`（默认） | 无 | 16.13 GiB | 100% |
| `balanced` | 8 / 18 GiB | 7.13 GiB | 95.2% |
| `compact` | 5 / 10 GiB | 4.63 GiB | 83.5% |
| `minimum` | 3 / 6 GiB | 2.63 GiB | 78.1% |

表中是双路的上限，单路减半。Python 里传入 `workspace="balanced"`；C 里调用 `ozaki_blas_ctx_set_workspace_budget(ctx, OZAKI_WS_BALANCED, 0)`。如果上限内放不下，调用会直接报错，不会改动 `C`。

### 线性求解器

`oz.solve`（LU）和 `oz.cholesky_solve` 会检查每个解的后向误差。默认编译的是 Stage 3，全程完整精度，不依赖其他库。装了 `icx` 和 oneMKL，还可以编译 Stage 1 和 Stage 2：它们先用低精度分解，再用 FP64 精化，误差太大时自动进入下一阶段。

```bash
source /opt/intel/oneapi/setvars.sh && make -j8 phase35
```

在 65,536 阶、条件良好的测试系统上，Stage 1 通过 AMX-BF16 更新与 FP64 迭代精化，LU 和 Cholesky 分别达到 23.97 和 31.55 TFLOPS。精化步数取决于矩阵，若需要升级，自动求解还会计入此前尝试的时间。

---

## 使用限制

- **小矩阵。** 64 核时，2,560 阶与 oneMKL 基本持平，4,096 阶是它的 1.86 倍。
- **指数跨度。** 实数乘法中，若任一输入行或列的非零元素指数跨度达到 36 位，默认会回退到 AVX-512 FP64。增大 `s` 可以减小截断误差，回退阈值由 `OZAKI_MAX_ROW_SPREAD` 单独控制。设置工作区上限时，需要回退的直接调用会返回错误。32,768 阶及以上的求解器测试将阈值调至 48 位。
- **不支持 `NaN` 和 `Inf`。** 遇到时调用会报错，`C` 保持不变；用 `LD_PRELOAD` 时，会交给原来的 BLAS 库处理。
- **病态矩阵的单右端项 LU 求解** 可能在 Stage 1 耗时较长。混合精度版可用 `stage1_prec="stage2"` 跳过该阶段。
- **测试硬件。** 公布的数字都来自同一台双路 Xeon Gold 6548Y+ 服务器。

---

## 工作原理

1. **拆分。** 对 `A` 的每行、`B` 的每列做缩放并截断成整数，再对 `s` 个小整数取余，存成 INT8。
2. **相乘。** 用 AMX 做 `s` 次精确的 INT8 矩阵乘法。AMX 计算当前块时，AVX-512 用 AMX 空出来的执行端口，对上一块取余。
3. **还原。** 用 AVX-512 IFMA 按中国剩余定理合并 `s` 份余数，只舍入一次，得到 FP64 结果。

以 16,384 阶、`s = 16` 的实数乘法为例，内核沿 K 每 1,024 个元素约简一次。与调优后的 INT32 部分和方案相比，按核心计数器估算的每次调用 DRAM 读取量从 81.2 GB 降至 44.8 GB，吞吐提高约 20%。详见[数值原理](docs/numerical_principles.md)。

## 复算结果

从[已精简的测量数据](results/README.md)重算吞吐、加速比和复数误差，只需 Python 3.9 或更高版本。若要重新测量性能，请参考[基准程序与构建说明](benchmarks/arxiv_v1/README.md)。

```bash
python3 benchmarks/arxiv_v1/summarize.py
```

这两项算术检查可以在没有 AMX 的机器上运行。模数检查需要 `clang` 编译一个小型 C 辅助程序。

```bash
python3 scripts/verify_v2_moduli.py && python3 scripts/verify_v2_crt_math.py
```

完整的 Python 测试需要 AMX 和至少 8 个 CPU：

```bash
PYTHONPATH=python python3 python/ozaki_amx/tests/test_ozaki_python.py
```

## 目录结构

| 路径 | 内容 |
|---|---|
| `src/` | 库、测试和基准程序。`amx_hetero_kernels.S` 是两个汇编循环，其余用 C11 和 AVX-512 内建函数编写 |
| `python/ozaki_amx/` | Python 包 |
| `examples/` | Python 安装脚本、Jupyter Notebook、Python 和 C 示例 |
| `benchmarks/arxiv_v1/` | 性能与精度测试程序 |
| `results/` | 测量数据 |
| `docs/` | 中英文数值原理说明 |

## 算法出处

本库是 **Ozaki-II 方法**面向 Intel AMX 的独立实现。原始算法由 Katsuhisa Ozaki、Yuki Uchino 和 Toshiyuki Imamura 提出（[IJHPCA 2026](https://doi.org/10.1177/10943420261467787) · [arXiv:2504.08009](https://arxiv.org/abs/2504.08009)）。

## 致谢

作者诚挚感谢 Google Antigravity Research Access Program 的支持。

## 引用

使用本库时，请引用配套预印本并注明实际使用的软件版本。讨论算法时，也请引用上方的原始论文。

- **预印本**　Huanyu Zhang. *[Boosting FP64 Linear Algebra on Intel Xeon with AMX via the Ozaki-II Scheme](https://arxiv.org/abs/2612.49098)*. [arXiv:2612.49098v1](https://arxiv.org/abs/2612.49098v1) [cs.DC], 2026.
- **软件**　[Intel-AMX-Ozaki-FP64 1.0.0](https://github.com/Heavy-YYMonster/Intel-AMX-Ozaki-FP64)。引用信息见 [CITATION.cff](CITATION.cff)。

<details>
<summary>预印本、软件与原始算法的 BibTeX</summary>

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

## 许可证

Copyright © 2026 Huanyu Zhang。本库采用 [Apache License 2.0](LICENSE)。[预印本 v1](https://arxiv.org/abs/2612.49098v1) 将软件许可证误写为 MIT，特此更正。
