# Intel-AMX-Ozaki-FP64

> [English](README.md) · [简体中文](README_ZH.md) · [クイックスタート](#クイックスタート) · [Python](#python) · [Jupyter](#jupyter-notebook) · [性能測定](#性能測定) · [設定](#設定) · [適用範囲と制限](#適用範囲と制限) · [測定結果の再集計](#測定結果の再集計) · [アルゴリズムの出典](#アルゴリズムの出典) · [引用](#引用) · [ライセンス](#ライセンス)

> **[Boosting FP64 Linear Algebra on Intel Xeon with AMX via the Ozaki-II Scheme](https://arxiv.org/abs/2612.49098)**<br>
> Huanyu Zhang · [arXiv:2612.49098v1](https://arxiv.org/abs/2612.49098v1) [cs.DC] · 2026年12月30日 · [PDF](https://arxiv.org/pdf/2612.49098) · [引用](#引用)

この README の日本語訳は、主に GPT 6.3 Astra によるものです。

**Intel AMX を使って、倍精度（FP64）の行列積と連立一次方程式の求解を高速化するライブラリです。**

Intel AMX 対応の **x86-64 Linux** で、実行列の積 `DGEMM`、複素行列積 `ZGEMM`、対称ランク k 更新 `DSYRK`、LU 分解とコレスキー分解による求解を利用できます。既存の BLAS アプリケーションには `LD_PRELOAD` で組み込めます。Python と C から直接呼び出すこともできます。

Ozaki-II 法では、FP64 の行列積を複数の整数行列積に分解し、INT8 の入力から各積を正確に計算します。AMX が次のブロックを計算する間に、同じコアの AVX-512 が直前のブロックの剰余を求めます。計算の途中で部分和を繰り返し剰余に変換すると、各要素を 1 バイトで保持できます。L2 キャッシュに収まる行数が増え、右側の行列から読み込んだデータをより多くの行で再利用できます。

[測定データ（英語）](results/README.md) · [ベンチマーク（英語）](benchmarks/arxiv_v1/README.md) · 数値計算の原理（[英語](docs/numerical_principles_EN.md)・[中国語](docs/numerical_principles.md)）

![oneMKL と本ライブラリの実効 FP64 演算性能の比較](results/figures/xeon_headline_comparison.svg)

| 演算（64 コア） | oneMKL 2025.3 | 本ライブラリ | 高速化率 |
|---|---:|---:|---:|
| 実数 `DGEMM`、16,384 次、`s = 16` | 4.05 TFLOPS | **12.99 TFLOPS** | **3.21 倍** |
| 複素数 `ZGEMM`、16,384 次、`s = 18` | 4.53 TFLOPS | **22.86 TFLOPS** | **5.05 倍** |
| `DSYRK` の下三角部分、24,576 × 4,096、`s = 16` | 3.97 TFLOPS | **10.11 TFLOPS** | **2.55 倍** |
| LU 分解による求解、65,536 次、Stage 3 | 2.26 TFLOPS | **8.47 TFLOPS** | **3.75 倍** |
| コレスキー分解による求解、65,536 次、Stage 3 | 2.77 TFLOPS | **8.57 TFLOPS** | **3.09 倍** |

Intel Xeon Gold 6548Y+ を 2 基搭載したサーバー（物理 64 コア、電力上限はソケットごとに 250 W）で、Intel `icx` 2025.3 を使って両ライブラリを比較しました。実効 TFLOPS は、標準的な FP64 の演算回数を、入力の変換と結果の復元を含む全処理時間で割った値です。複素行列積には 2M 法を用いました。求解では右辺を 1 本とし、Stage 3 から直接開始しました。求解の高速化率には、各回の所要時間の比を 3 回分求め、その中央値を用いています。

要素の大きさが同程度の入力を使った精度試験では、上記の実数・複素数の行列積はいずれも oneMKL と同等以上の精度を示しました。指数のばらつきが大きい場合は[適用範囲と制限](#適用範囲と制限)をご覧ください。16,384 次の `DGEMM` では、`balanced` を選ぶと作業領域が 16.13 GiB から 7.13 GiB に減り、性能は既定設定の 95.2% を維持しました。

## クイックスタート

Python を実行する **Intel AMX 対応の x86-64 Linux マシン**で端末を開き、`Makefile` があるディレクトリに移動します。Bash、Make、GCC 11 以降、`venv` が使える Python 3.9 以降、Python パッケージの入手先が必要です。以下から使い方を一つ選んでください。ノートブックを使う場合は [Jupyter](#jupyter-notebook) に進みます。

### Python

```bash
bash examples/setup_python.sh
source .venv-ozaki/bin/activate
```

[セットアップスクリプト](examples/setup_python.sh)は CPU を確認し、GCC でライブラリをビルドしてテストします。次に `.venv-ozaki` 内の pip を更新し、NumPy と編集可能な Python バインディングをインストールします。最後に `PASS` と表示されれば成功です。次回からはプロジェクトのルートで `source .venv-ozaki/bin/activate` を実行してください。

次のブロック全体を同じ端末に貼り付けます。512 × 512 の行列積を NumPy の結果と全要素について比較します。`PASS · (512, 512)` と小さな相対誤差が表示されれば成功です。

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
<summary>手動でセットアップする場合</summary>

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
<summary>4,096 次の計算例 · 実行列積、複素行列積、対称更新、LU 求解</summary>

```python
import numpy as np
import ozaki_amx as oz

rng = np.random.default_rng(0)
n = 4096
A = rng.standard_normal((n, n))
B = rng.standard_normal((n, n))

C = oz.dgemm(A, B)                                    # 実行列の積 A @ B
Z = oz.zgemm(A + 1j * B, B - 1j * A, algo="2m", s=18)  # 複素行列積
L = oz.dsyrk_lower(A)                                 # A @ A.T の下三角部分

S = np.asfortranarray(A + n * np.eye(n))
b = np.ones((n, 1), order="F")
x, info = oz.solve(S, b, return_info=True)             # LU 分解で Sx = b を解く
print(info["stage_used"], info["final_hpl_err"])

oz.trim_workspace()                                   # 保持している作業領域を解放
```

[Python の実行例](examples/quickstart.py)では、各演算の結果も検証します。

```bash
python3 examples/quickstart.py
```

</details>

### Jupyter Notebook

**カーネルを実行するマシン**で次のコマンドを実行します。上の Python のセットアップと動作確認も含まれ、現在のユーザー用にカーネルが登録されます。`LD_PRELOAD` の設定は不要です。

```bash
bash examples/setup_python.sh --jupyter
```

1. Jupyter を更新し、[examples/first-product.ipynb](examples/first-product.ipynb) を開きます。
2. **Python (Ozaki AMX 1.0.0)** を選び、カーネルを再起動してすべてのセルを実行します。
3. `PASS · both checks completed` と表示されれば、行列積と連立一次方程式の求解の両方を検証できました。

JupyterLab がまだない場合は、セットアップ後に同じディレクトリで次のコマンドを実行します。

```bash
source .venv-ozaki/bin/activate
python -m pip install jupyterlab
python -m jupyter lab examples/first-product.ipynb
```

**カーネルの確認**　セルで `import sys; print(sys.executable)` を実行し、パスに `.venv-ozaki` が含まれることを確認します。ソースと `build/` はそのまま残し、再ビルド後はカーネルを再起動します。オフラインの環境では、事前にパッケージミラーを設定するか、`PIP_NO_INDEX=1` を設定して `PIP_FIND_LINKS` にローカルの wheel ディレクトリを指定してください。

## ネイティブビルドと既存の BLAS アプリケーション

### 1. CPU と OS の確認

```bash
grep -o -w -E 'amx_int8|amx_tile|avx512ifma|avx512vbmi|avx512_vbmi2|avx512_vnni' /proc/cpuinfo | sort -u
```

6 種類のフラグがすべて表示され、OS が AMX のタイルレジスタの使用を許可していることを確認してください。Stage 1 には `amx_bf16` も必要です。仮想マシンでは、ホスト側がゲストに AMX を公開していることを確認してください。

### 2. ビルドと動作確認

`make` と、GCC 11 以降または Intel `icx` が必要です。既定のビルドには外部 BLAS は不要です。

```bash
make -j8 && make quickcheck
```

`make` は `build/` に 3 個の共有ライブラリを生成します。`make quickcheck` で実数・複素数の行列積とソルバーの動作を確認できます。

`PATH` に `icx` があればそれを使い、なければ `gcc` を使います。上表の測定と同じく `icx` を使う場合は、ビルドの前に `source /opt/intel/oneapi/setvars.sh` を実行してください。

### 3. 既存プログラムでの利用

動的にリンクされた BLAS の対応関数を呼び出すプログラムでは、起動時に `LD_PRELOAD` を指定できます。次の例では、NumPy をインストールした Python 環境を有効にしてください。

```bash
OZAKI_VERBOSE=1 LD_PRELOAD="$PWD/build/libozaki_dgemm.so" python3 -c "
import numpy as np
A = np.random.rand(4096, 4096)
print((A @ A).sum())"
```

`OZAKI_VERBOSE=1` を指定すると、選択した処理経路が標準エラー出力に表示されます。AMX が使われた場合は `-> AMX` と表示されます。

```text
[ozaki-preload] scipy_cblas_dgemm64_ NN 4096x4096x4096 s=16 -> AMX ... ms (... GF) [EncA=... AMX=... CRT=...]
```

NumPy や SciPy のビルドによっては、呼び出しを置き換えられないことがあります。小さい行列積や AMX が使えない環境では、通常は元の BLAS を使います。比較するには、同じコマンドの先頭に `OZAKI_DISABLE=1` を追加してください。

### 4. C からの利用

次の関数は行優先で格納した `n × n` 行列の積 `C = A × B` を求め、成功時に 0 を返します。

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

積を繰り返し計算するときは、コンテキストの作成と破棄をループの外に移すと、ワーカースレッドと作業領域を再利用できます。[C の実行例](examples/quickstart_c.c)は次のコマンドでビルドして実行できます。

```bash
make build/quickstart_c && ./build/quickstart_c
```

自分のプログラムをリンクする場合は次のようにします。

```bash
gcc -O3 -Isrc your_program.c -Lbuild -lozaki_core -Wl,-rpath,"$PWD/build" -lm -pthread -o your_program
```

複数の複素行列 `A` に同じ `B` を右から掛ける場合、[`src/ozaki_zgemm.h`](src/ozaki_zgemm.h) の `ozaki_blas_zgemm_2m_fixed_b` で変換済みの `B` を再利用できます。上表の測定では、毎回両方の入力を変換しています。

### トラブルシューティング

| 症状 | 確認事項 |
|---|---|
| `native BLAS (shape heuristic)` と表示される | 実行列の積では、既定で各次元が 1,536 以上、かつ `M × N × K` が 2048³ 以上の場合に AMX を選びます。 |
| `[ozaki-preload]` が表示されない | `OZAKI_VERBOSE=1` を設定し、対応する BLAS 関数が動的リンクで呼び出されているか確認してください。 |
| `ozaki_amx_request_perm()` が失敗する | OS や仮想マシンの AMX 対応状況を確認してください。 |
| Python が共有ライブラリを見つけられない | 先に `make` を実行するか、`OZAKI_LIB_DIR` に `build` ディレクトリの絶対パスを指定してください。 |
| メモリ使用量が多い | [作業領域](#作業領域)のプリセットを切り替えてください。 |

## 性能測定

### BLAS のスループットと作業領域

![oneMKL との性能比較、法の個数による違い、作業領域とスループットの関係](results/figures/blas_throughput.svg)

- **ライブラリ間の比較**　図 (a) は各演算を同じコア数の oneMKL と比較したものです。1 ソケットの測定には 32 コア、それ以外には 64 コアを使いました。
- **法の個数**　16,384 次の DGEMM で INT32 の部分和を INT8 の剰余に置き換えると、測定した 9 通りの `s` のすべてでスループットが 20～21% 向上しました。法の個数を減らすと[精度](#精度)が下がる場合があります。
- **作業領域**　図 (c) では、各演算について、この比較用に別途測定した上限なしの `performance` を 100% としています。`balanced` では DGEMM のスループットを 95.2%、複素行列積の 2M 法では 96.0% 維持しました。

### 行列のサイズ、形状、配置

![正方行列、長方形行列、転置を伴う積、シューア補行列の更新での INT8 剰余方式と INT32 部分和方式の比較](results/figures/generality.svg)

64 コア、`s = 16` の 18 通りの測定で、INT8 の剰余を使う方式は **INT32 の部分和を使う方式に比べて 4～52%** 高いスループットを示しました。この図で oneMKL の測定値を示したのは、4,096 次、8,192 次、16,384 次の正方行列の積だけです。

4,096 次、8,192 次、16,384 次、24,576 次の正方行列の積には 3 回の測定の中央値を使いました。それ以外は各条件で 6 秒以上の測定を 1 回行いました。[公開の測定データ（英語）](results/README.md)には図中の結果の一部を収録しています。

## 設定

### 精度

`s` は剰余計算に使う法の個数です。法ごとに実行列の積では 1 回、複素行列積の 2M 法では 2 回、INT8 行列積を計算します。`s` を増やすと保持できるビット数と計算量が増えます。

| `s` | 用途 | 16,384 次の DGEMM |
|---|---|---:|
| **16**（実数の既定値） | 要素の大きさが同程度で FP64 相当の精度が必要な場合 | 12.99 TFLOPS |
| 18～25 | 要素の大きさに桁違いの差がある場合 | 11.64～8.36 TFLOPS |
| 14 | 反復改良で結果を補正するソルバー向け | 14.71 TFLOPS |

法の個数を自動で選ぶ場合、複素行列積の 2M 法では 17 個、4M 法では 16 個の法を使います。実部と虚部の大きさが著しく異なるとき、自動選択では 4M 法が使われることがあります。冒頭の測定と同じ 2M 法の設定を使うには、Python では `algo="2m", s=18`、プリロード時には `OZAKI_ZGEMM_ALGO=2m` と `OZAKI_ZGEMM_S=18` の両方を指定します。

### `LD_PRELOAD` 用の環境変数

| 変数 | 既定値 | 説明 |
|---|---|---|
| `OZAKI_S` | `16` | 実数用の法の個数。`2`～`25` または `auto` |
| `OZAKI_ZGEMM_ALGO` | `auto` | 複素行列積のアルゴリズム。`auto`、`2m`、`4m` から選択 |
| `OZAKI_ZGEMM_S` | `0` | 複素数用の法の個数。`0` で既定値、2M 法は 2～18、4M 法は 2～25 |
| `OZAKI_THREADS` | 自動 | `MKL_NUM_THREADS`、`OMP_NUM_THREADS`、CPU アフィニティの順で決定 |
| `OZAKI_NUMA` | `auto` | `auto`、`single`、`dual` |
| `OZAKI_MIN_DIM` | `1536` | 実数 GEMM の最小次元。明示的に指定すると、計算規模のしきい値も指定値の 3 乗に変わります |
| `OZAKI_VERBOSE` | `0` | `1` で処理経路と各段階の所要時間を表示 |
| `OZAKI_DISABLE` | `0` | `1` で元の BLAS を使用 |

### 作業領域

下表は 2 ソケットでの上限と、16,384 次の実行列の積で測定した作業領域および性能です。性能の基準は同じ測定での `performance` です。入力行列と出力行列のメモリは作業領域に含みません。

| プリセット | 上限（実数 / 複素数） | 実数の作業領域 | DGEMM の相対性能 |
|---|---:|---:|---:|
| `performance`（既定） | 上限なし | 16.13 GiB | 100% |
| `balanced` | 8 / 18 GiB | 7.13 GiB | 95.2% |
| `compact` | 5 / 10 GiB | 4.63 GiB | 83.5% |
| `minimum` | 3 / 6 GiB | 2.63 GiB | 78.1% |

1 ソケットの場合、上限は表の半分です。Python では `workspace="balanced"` を渡します。C では `ozaki_blas_ctx_set_workspace_budget(ctx, OZAKI_WS_BALANCED, 0)` を呼び出します。上限内で実行できる分割方法が見つからない場合、`C` に書き込む前にエラーを返します。

### 連立一次方程式のソルバー

`oz.solve`（LU 分解）と `oz.cholesky_solve`（コレスキー分解）は、解の後退誤差を検査します。既定のビルドでは、外部 BLAS を必要としない倍精度の Stage 3 を使用します。Intel `icx` と oneMKL があれば Stage 1 と Stage 2 もビルドできます。低精度で分解し、FP64 で反復改良を行い、必要に応じて次の段階に進みます。

```bash
source /opt/intel/oneapi/setvars.sh && make -j8 phase35
```

条件の良い 65,536 次のテスト問題では、AMX-BF16 による更新と FP64 の反復改良を使う Stage 1 で、LU 分解は 23.97 TFLOPS、コレスキー分解は 31.55 TFLOPS に達しました。必要な反復回数は行列に依存します。自動選択で次の段階に進む場合、それまでに試した段階の処理時間もかかります。

## 適用範囲と制限

- **小さい行列積**　64 コアの実測では、2,560 次付近で oneMKL とほぼ同じ性能になり、4,096 次では 1.86 倍の性能になりました。
- **指数のばらつき**　既定の実数 GEMM では、`A` のいずれかの行または `B` のいずれかの列で、非ゼロ要素の最大指数と最小指数の差が 36 ビット以上になると AVX-512 の FP64 演算に切り替わります。`s` を大きくすると切り捨て誤差を抑えられますが、切り替えのしきい値は別途 `OZAKI_MAX_ROW_SPREAD` で設定します。作業領域に上限を設けた直接呼び出しでこの切り替えが必要になると、エラーを返します。32,768 次以上のソルバーの測定では、しきい値を 48 ビットに設定しました。
- **非有限値**　入力に `NaN` または `Inf` が含まれる場合、直接呼び出しでは `C` を変更せずにエラーを返します。`LD_PRELOAD` では元の BLAS に処理を委ねます。
- **悪条件の連立一次方程式**　右辺が 1 本の LU 求解では Stage 1 に時間がかかることがあります。ハイブリッド版では `stage1_prec="stage2"` で Stage 1 を省略できます。
- **測定環境**　掲載した性能はすべて、Xeon Gold 6548Y+ を 2 基搭載した同一のサーバーで測定したものです。

## 計算の仕組み

1. `A` の各行と `B` の各列を 2 のべき乗でスケーリングし、小数部を切り捨てます。互いに素な `s` 個の整数を法として剰余を求め、INT8 で格納します。
2. 各法について AMX で整数行列積を計算します。同じコアの AVX-512 が並行して直前のブロックの部分和から剰余を求めます。
3. AVX-512 IFMA を使い、中国剰余定理に基づいて各要素の整数値を復元し、スケールを戻して最後に 1 回だけ FP64 に丸めます。

16,384 次、`s = 16` の `DGEMM` では、内積方向に 1,024 要素進むごとに剰余を求めます。INT32 で部分和を保持するよう調整した実装と比較すると、1 回の呼び出し当たりの DRAM 読み出し量の推定値は 81.2 GB から 44.8 GB に減り、スループットは約 20% 向上しました。詳細は[数値計算の原理（英語）](docs/numerical_principles_EN.md)をご覧ください。

## 測定結果の再集計

配布物には主な結果の再集計に必要な[測定データ（英語）](results/README.md)を収録しています。Python 3.9 以降があれば、AMX を搭載していないマシンでもスループット、高速化率、複素行列積の誤差を再計算できます。AMX 搭載機で測定をやり直す場合は、[ベンチマークのビルド手順（英語）](benchmarks/arxiv_v1/README.md)をご覧ください。

```bash
python3 benchmarks/arxiv_v1/summarize.py
```

次の算術検証にも AMX は不要です。法の検証では小さな C プログラムをコンパイルするため、`clang` が必要です。

```bash
python3 scripts/verify_v2_moduli.py && python3 scripts/verify_v2_crt_math.py
```

Python のテスト一式には AMX と 8 個以上の CPU が必要です。

```bash
PYTHONPATH=python python3 python/ozaki_amx/tests/test_ozaki_python.py
```

## ディレクトリ構成

| パス | 内容 |
|---|---|
| `src/` | ライブラリ、テスト、ベンチマーク。`amx_hetero_kernels.S` に 2 つのアセンブリループを実装 |
| `python/ozaki_amx/` | Python パッケージ |
| `examples/` | Python セットアップ、Jupyter Notebook、Python と C の実行例 |
| `benchmarks/arxiv_v1/` | 性能と精度のベンチマーク、集計スクリプト |
| `results/` | 再集計用の測定データと性能比較図 |
| `docs/` | 数値計算の原理（英語・中国語） |

## アルゴリズムの出典

本ライブラリは、Katsuhisa Ozaki、Yuki Uchino、Toshiyuki Imamura が提案した **Ozaki-II 法**（[IJHPCA 2026](https://doi.org/10.1177/10943420261467787) · [arXiv:2504.08009](https://arxiv.org/abs/2504.08009)）を Intel AMX 向けに独自に実装したものです。

## 謝辞

著者は Google Antigravity Research Access Program の支援に深く感謝いたします。

## 引用

本ライブラリを利用する際は、以下のプレプリントを引用し、使用したソフトウェアのバージョンを明記してください。アルゴリズムに言及する場合は、上記の原論文も引用してください。

- **プレプリント**　Huanyu Zhang. *[Boosting FP64 Linear Algebra on Intel Xeon with AMX via the Ozaki-II Scheme](https://arxiv.org/abs/2612.49098)*. [arXiv:2612.49098v1](https://arxiv.org/abs/2612.49098v1) [cs.DC], 2026.
- **ソフトウェア**　[Intel-AMX-Ozaki-FP64 1.0.0](https://github.com/Heavy-YYMonster/Intel-AMX-Ozaki-FP64)。引用情報は [CITATION.cff](CITATION.cff) をご覧ください。

<details>
<summary>プレプリント、ソフトウェア、原論文の BibTeX</summary>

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

## ライセンス

Copyright © 2026 Huanyu Zhang. 本ライブラリは [Apache License 2.0](LICENSE) の下で公開されています。[プレプリント v1](https://arxiv.org/abs/2612.49098v1) には、ソフトウェアのライセンスを誤って MIT と記載しています。
