# Numerical principles and error bounds for Ozaki-II

[简体中文](numerical_principles.md) · [Back to the project](../README.md)

The library scales the inputs by powers of two and truncates them to integers.
It encodes these integers as signed byte residues, multiplies the residue
matrices on AMX, and reconstructs the integer dot products using the Chinese
remainder theorem (CRT). For a row shift $\mu_i$ and column shift $\nu_j$, the
target of the final binary64 conversion is

$$
2^{-(\mu_i+\nu_j)} Z_{ij}, \qquad
Z_{ij}=\sum_k \operatorname{trunc}(2^{\mu_i} A_{ik})
              \operatorname{trunc}(2^{\nu_j} B_{kj}).
$$

The exactness statements below assume valid scaling, no overflow of the
integer accumulators, and $|Z_{ij}| < M/2$ for the modulus product $M$.
Correct rounding applies to the reconstructed, rescaled integer. Input
truncation can still change the result relative to the original real dot
product. Subsequent BLAS updates can also introduce rounding.

## Contents

1. [Moduli and fixed-point weights](#1-moduli-and-fixed-point-weights)
2. [Real and 4M encoding](#2-real-and-4m-encoding)
3. [Complex 2M encoding](#3-complex-2m-encoding)
4. [Wide encoding](#4-wide-encoding)
5. [CRT reconstruction with IFMA](#5-crt-reconstruction-with-ifma)
6. [Rounding to binary64](#6-rounding-to-binary64)
7. [Scaling and subnormal inputs](#7-scaling-and-subnormal-inputs)
8. [Solver residuals and recursion](#8-solver-residuals-and-recursion)
9. [Host checks and source map](#9-host-checks-and-source-map)

## 1. Moduli and fixed-point weights

### 1.1 Product bounds

The [standard table](../src/ozaki_moduli.c#L13-L17) uses the first $s$ entries
of the following sequence, with $2\le s\le25$.

$$
\begin{aligned}
 &256,255,253,251,247,239,233,229,227,223,217,211,199,\\
 &197,193,191,181,179,173,167,163,157,151,149,139.
\end{aligned}
$$

[Custom moduli](../src/ozaki_moduli.c#L199-L269) must be pairwise coprime
integers between 3 and 256. Write $M=\prod_{t=0}^{s-1} m_t$. The standard
table gives $\log_2 M\approx125.04$ for $s=16$ and $191.06$ for $s=25$.

At most six moduli can contain a factor from $\{2,3,5,7,11,13\}$. Every
remaining modulus is a distinct prime because $17^2>256$. For $s\ge6$,
bound the first six factors by 256 and take the largest $s-6$ primes below
256 for the rest. This gives $M<2^{142}$ for $s\le18$ and $M<2^{193}$
for $s\le25$. Thus

$$
M\sum_t(m_t-1)<2^{193}\cdot25\cdot255<2^{208},
\qquad |Z|\le M/2<2^{192}.
$$

Three unsigned 64-bit words suffice for the [magnitude](../src/amx/crt_wide.inc#L105-L118).
The [scalar CRT reference](../src/ozaki_moduli.c#L530-L542) chooses the
representative in $(-M/2,M/2]$, including the positive endpoint when $M$ is even.
The strict bound on dot products excludes this ambiguous endpoint.

### 1.2 Reciprocals independent of the rounding mode

[`init_reciprocals`](../src/ozaki_moduli.c#L145-L165) constructs the bits
of $1/m$ by integer arithmetic. Let $b=\lceil\log_2 m\rceil$. The unbiased
exponent is $-b$. For $p=23$ or $52$ fraction bits, form

$$
q=\left\lfloor 2^{p+b}/m\right\rfloor,\qquad r=2^{p+b}\bmod m.
$$

Increment $q$ if $2r>m$, or if $2r=m$ and $q$ is odd. This implements
round to nearest, ties to even (RNE). For exponent bias $B=127$ or $1023$,
the bit pattern is $(B-b)2^p+(q-2^p)$. Copying it into a float or double
with `memcpy` gives the same reciprocal in all four tested rounding modes.
The [host check](../scripts/verify_v2_moduli.py#L187-L198) compares
$254\times4\times2=2{,}032$ bit patterns against rational references.

### 1.3 Fixed-point CRT weights

For $M_t=M/m_t$, take $y_t=M_t^{-1}\bmod m_t$. With $W=104,156,208$,
[integer long division](../src/ozaki_moduli.c#L167-L184) constructs

$$
w_t=\left\lfloor \frac{2^W y_t}{m_t}+\frac12\right\rfloor\bmod 2^W.
$$

The weights occupy two, three, or four base-$2^{52}$ digits (limbs).
Each limb fits one input of an AVX-512 integer fused multiply-add (IFMA).

## 2. Real and 4M encoding

### 2.1 A signed digit sum

For a scaled input $|x|<2^{63}$, [`encode_digits16`](../src/ozaki_pack_internal.h#L97-L111)
truncates $x$ toward zero to obtain an integer $a$. Its low byte is already
the signed residue modulo 256. For the other moduli, the encoder splits
$a$ into four 16-bit words. XOR with `0x0000800080008000` maps each of
the three low words $u$ to the signed digit $u-32768$. The high word
already has a sign. Denote these four digits by $d_0,\ldots,d_3$.

Let $C_m$ denote the [coefficient convention](../src/ozaki_moduli.c#L139-L143)
with representatives in $(-m/2,m/2]$. The [coefficient table](../src/ozaki_moduli.c#L220-L228)
compensates for the three subtracted offsets.

$$
\begin{aligned}
c_j &= C_m(2^{16j}), \qquad
b_m = C_m\left(32768\sum_{j=0}^2 2^{16j}\right),\\
v &= b_m+\sum_{j=0}^3 c_j d_j\equiv a\pmod m.
\end{aligned}
$$

[`enc_digit_sum16`](../src/ozaki_pack_internal.h#L73-L76) evaluates
this sum using two `VPDPWSSD` instructions. The real and imaginary parts
in the four-product complex method (4M) use the same calculation.

### 2.2 Sufficient bounds for one reduction

Define $R_m=32768\sum_j |c_j|+|b_m|$ and let $u_m$ be the binary32
reciprocal from Section 1. For every $3\le m\le256$, the
[scalar checks](../scripts/verify_v2_moduli.py#L164-L184) bound the
integer entering reduction. For the real digit sum,

$$
|v|\le R_m\le9{,}601{,}089<2^{24},\quad
R_m u_m<2^{22},\quad R_m|m u_m-1|<3/8.
$$

The first inequality makes the conversion of $v$ to binary32 exact.
For $B=1.5\cdot2^{23}$, the second places $B+vu_m$ within the interval
of unit spacing $[2^{23},2^{24})$. A fused multiply-add with RNE therefore
produces $B+q$, where $q$ is the nearest integer to $vu_m$. Finally,

$$
\left|vu_m-v/m\right| < 3/(8m) < 1/(2m).
$$

Unless $v/m$ is exactly halfway between integers, its distance to the
nearest half-integer is at least $1/(2m)$. Hence the reciprocal error
cannot change the selected quotient. At a tie, either adjacent quotient
gives a remainder of magnitude $m/2$. The **input byte** convention is
$[-\lfloor m/2\rfloor,\lceil m/2\rceil-1]$, so the encoder replaces
$+m/2$ by $-m/2$ for even $m$.

### 2.3 Embedded rounding and byte extraction

[`residue_bytes16`](../src/ozaki_pack_internal.h#L54-L88) uses EVEX
`{rn-sae}` on the conversion and FMA. This selects RNE independently
of the caller's MXCSR rounding mode. Rounding the product before adding
$B$ would introduce a second rounding step outside the error bound above.

The low byte of the binary32 bit pattern of $B+q$ is $q\bmod256$.
A third `VPDPWSSD` uses the signed low word of that pattern and the
coefficient $-m$. Narrowing the result retains the low byte of $v-qm$.

For up to 16 moduli with 256 first, [`encode_fast64`](../src/amx/pack.inc#L261-L283)
writes the first byte directly. Coprimality makes the other moduli odd.
[General strips](../src/amx/pack.inc#L102-L113) handle other orderings and
larger tables, including [even-modulus ties](../src/amx/pack.inc#L172-L189).

## 3. Complex 2M encoding

For each odd modulus in the [2M table](../src/ozaki_zgemm.c#L24-L27),
the initializer [finds the first positive root](../src/ozaki_zgemm.c#L67-L104)
$r$ of $r^2\equiv-1\pmod m$. The two-product complex method maps
$a+ib$ to $a+rb$ and $a-rb$ modulo $m$. Multiplication respects both
maps. If the two product residues are $P_+$ and $P_-$, the real and
imaginary components are $(P_++P_-)/2$ and $(P_+-P_-)/(2r)$ modulo $m$.
Division here uses modular inverses.

In the [64-bit fast path](../src/complex/pack.inc#L93-L113), let $v_a,v_b$
be the two digit sums from Section 2. Multiplying $v_b$ directly by $r$
could exceed the exact binary32 integer range. The implementation folds
only $v_b$. Write $v_b=2^{16}h+u$ with $0\le u<2^{16}$. Then

$$
f=(u-32768)+c_1 h+C_m(32768)\equiv v_b\pmod m.
$$

The code folds the root into the integer coefficients and forms the two
projections $v_a\pm rf$ before centering each once. A bound for either is

$$
R_m+r\left(32768+\left\lceil R_m/65536\right\rceil |c_1|+
|C_m(32768)|\right).
$$

The [per-modulus check](../scripts/verify_v2_moduli.py#L164-L184) bounds
these projections by $11{,}179{,}022<2^{24}$ and verifies both reciprocal
inequalities of Section 2 with the larger bound. Odd moduli preclude
half-integer ties. A [separate test](../scripts/verify_v2_moduli.py#L224-L239)
bounds the errors of the modified 2M reconstruction weights.

## 4. Wide encoding

[`encode_strip`](../src/amx/pack.inc#L298-L333) can use signed 64-bit
encoding for a strip whenever the scaled values fit. For larger magnitudes,
[`encode_wide_split16`](../src/amx/pack.inc#L124-L146) checks $|x|<2^{104}$
and splits the scaled binary64 value using truncation toward zero.

$$
h=\operatorname{trunc}(2^{-52}x),\qquad
l=\operatorname{trunc}(x-2^{52}h),\qquad
\operatorname{trunc}(x)=2^{52}h+l.
$$

Both halves have magnitude below $2^{52}$ and are exactly representable.
Out-of-range shifts supplied by a caller enter the [scalar path](../src/amx/pack.inc#L229-L259).

[`radix13_pair`](../src/amx/pack.inc#L192-L206) represents each half
with four base-$2^{13}$ digits. The three low digits are offset by
4096 and the fourth is signed. The [plan](../src/amx/plan.inc#L629-L640)
precomputes $c_j=C_m(2^{13j})$ for $0\le j<8$ and a bias congruent to
$4096\sum_{j\in\{0,1,2,4,5,6\}}c_j$ modulo $m$.
[`radix13_bytes`](../src/amx/pack.inc#L208-L227) takes four signed
word dot products. Before reduction, the magnitude is at most

$$
(6\cdot4096+2\cdot8192)\cdot128+255 < 2^{24}.
$$

The same per-modulus checks validate the quotient bounds for this digit
sum. The [host split model](../scripts/verify_v2_crt_math.py#L134-L171)
also tests the identity by reducing the high half and combining it with the
low half using $16C_m(2^{48})\equiv2^{52}\pmod m$. The vector implementation
uses the eight integer digits above.

## 5. CRT reconstruction with IFMA

The [real tile path](../src/amx/crt.inc#L479-L491) uses $W=104$ for
$s\le10$, $W=156$ for $11\le s\le18$, and $W=208$ for $19\le s\le25$.
For each unsigned output residue $R_t=Z\bmod m_t$, the CRT identity and
its fixed-point implementation are

$$
\frac{Z}{M}\equiv\sum_t R_t\frac{y_t}{m_t}\pmod{1},\qquad
A=\left(\sum_t R_t w_t\right)\bmod 2^W.
$$

Thus $A/2^W$ approximates $Z/M$ modulo one. We analyze the four-limb
case below and indicate where the same bounds apply to shorter widths.

### 5.1 Carry propagation

[`crt208_accumulate`](../src/amx/crt_wide.inc#L40-L50) multiplies a byte
residue by each 52-bit weight limb. The low half contributes less than
$2^{52}$ and the high half less than $2^8$ to the next limb. Each
accumulator therefore stays below $25(2^{52}+2^8)<2^{57}$.
[`crt208_recover`](../src/amx/crt_wide.inc#L164-L174) propagates carries
after all moduli have contributed and discards bits above the fixed-point
width.

### 5.2 Recovering the sign at the midpoint

Rounding each weight introduces at most half a unit in the fixed-point
integer. The total displacement, measured modulo $2^W$, satisfies

$$
|\Delta|\le\frac12\sum_t(m_t-1)\le3187.5<2^{12}.
$$

An integer other than an exact midpoint lies at least $1/2$ from $M/2$,
even for odd $M$. In fixed-point units the corresponding distance is at
least $2^{W-1}/M$. This exceeds $2^{14}$ at $W=208$ and $2^{13}$ at
$W=156$ by Section 1. For $W=104$, the elementary bound $M\le256^{10}$
gives at least $2^{23}$. At every width the displacement in units of
the recovered integer satisfies $|\Delta|M/2^W<1/2$.
Consequently rounding the magnitude recovers the integer exactly.

Let $H=2^{W-1}$. If $A\ge H$, the implementation takes the magnitude
$a=2^W-A$ by two's complement. Otherwise it takes $a=A$. For even $M$,
an exact half must have positive sign, including when rounding moves it
slightly above $H$. Only that case can land in $[H,H+2^{12})$.
The [wide sign check](../src/amx/crt_wide.inc#L176-L196) clears the sign
there by testing whether the top limb equals $2^{51}$, the middle limbs
are zero, and the low limb is below $2^{12}$. The
[156-bit path](../src/amx/crt_wide.inc#L13-L24) uses the same convention.

### 5.3 Rounding the four-limb product

[`crt208_round_product`](../src/amx/crt_wide.inc#L52-L103) computes

$$
|Z|=\left\lfloor\frac{a M+2^{207}}{2^{208}}\right\rfloor.
$$

With radix $D=2^{52}$, split each partial product $a_i M_j$ into a low
piece in diagonal $i+j$ and a high piece in diagonal $i+j+1$. Diagonal
zero consists only of the low piece of $a_0M_0$, which is strictly below
$D$ and cannot carry. The code starts at diagonal one with the high piece
of that product. It adds $2^{51}$ to diagonal three because
$2^{207}=2^{51}D^3$. Each diagonal receives at most seven 52-bit
pieces, a carry from the preceding diagonal, and at most one rounding
constant. Its sum stays below $2^{56}$. After carry propagation, diagonals
four through seven give the magnitude.

## 6. Rounding to binary64

[`crt208_pack_words`](../src/amx/crt_wide.inc#L113-L118) repacks the
magnitude into three unsigned 64-bit words. For $Z\ne0$, let `high` be
the highest nonzero word and `next` the word below it, or zero if absent.
Let $t\in\{63,127,191\}$ be the position of the top bit of `high` in the
full word array and $l$ its leading-zero count. Shifting the pair left
by $l$ puts the leading one in bit 63 of `head`. The remaining bits of
`next` and any lower word contribute to the sticky bit.

For $S=\mu_i+\nu_j$, [`crt208_round_binary64`](../src/amx/crt_wide.inc#L120-L162)
computes the exponent $e$ and right shift $k$ as

$$
e=t-l-S,\qquad k=11+\max(0,-1022-e).
$$

The usual shift of 11 retains 53 significant bits. Subnormal results
require additional shifts. The guard bit is the first discarded bit.
The following pseudocode uses unsigned 64-bit vector shifts, which
return zero for counts of 64 or more.

```text
significand = head >> k
guard = (head >> (k - 1)) & 1
sticky = lower | (head << unsigned(65 - k))
if guard and (sticky or (significand & 1))
    significand += 1
bits = (max(0, e + 1022) << 52) + significand
```

At $e=-1075$, $k=64$ and the leading bit is the guard. A tie rounds
to zero. For $k\ge65$ the guard is zero. In the normal range the leading
bit of the significand supplies one unit of exponent bias. The integer
addition also handles carries into the smallest normal number, the next
binade, or infinity. Masks handle $e\ge1024$, exact zero, and the sign
of a nonzero magnitude, including signed underflow to zero.

The [host model](../scripts/verify_v2_crt_math.py#L46-L84) compares the
resulting bit pattern with a rational reference for 100,000 sampled
magnitudes of up to 192 bits and integer shifts $-1200\le S<1400$.

## 7. Scaling and subnormal inputs

### 7.1 Bounding absolute dot products with AMX

The `fast` mode uses the Cauchy–Schwarz bound
$\sum_k|A_{ik}B_{kj}|\le\|A_{i,:}\|_2\|B_{:,j}\|_2$.
When large entries occur at different positions, this bound can leave
many bits unused. The `accu` mode computes a more direct upper bound.

For each nonzero row or column, the [auxiliary scan](../src/ozaki_scaling.c#L43-L101)
selects $u=5-\lfloor\log_2\max |x|\rfloor$. A zero vector gets shift zero.
Integer operations on the binary64 representation compute
$\tilde{x}=\lceil2^u|x|\rceil\in[0,64]$. Even the smallest nonzero
subnormal contributes at least one.

Let $u_i,v_j$ be the initial shifts. AMX multiplies the quantized
magnitudes to obtain $\bar C_{ij}$. Each [depth chunk](../src/ozaki_scaling.c#L250-L291)
has at most 65,536 terms, so the partial dot is at most
$64^2\cdot65536=2^{28}$ and fits in signed INT32. The implementation
combines chunks in unsigned 64-bit arithmetic before computing row
maxima $P_i$ and column maxima $Q_j$. Thus

$$
2^{u_i+v_j}\sum_k|A_{ik}B_{kj}|
 \le\bar C_{ij}\le\sqrt{P_i Q_j}.
$$

Set $L=\lfloor(M-1)/2\rfloor$. For each positive maximum $D$,
[`scale_adjustment`](../src/ozaki_scaling.c#L215-L248) finds the largest
integer $d$ satisfying $D2^{2d}\le L$. It starts with half the difference
in bit lengths, rounded down. If the aligned lengths tie, the leading
64 bits decide whether to decrement $d$. This comparison is exact because
$D$ has at most 64 significant bits. For $D=0$, the adjustment is zero.

The [final shifts](../src/ozaki_scaling.c#L349-L360) are
$\mu_i=u_i+d(P_i)$ and $\nu_j=v_j+d(Q_j)$. The adjusted upper bound is

$$
\sqrt{P_i2^{2d(P_i)} Q_j2^{2d(Q_j)}}\le L.
$$

Truncation toward zero cannot increase a term's magnitude, so the same
bound holds for the absolute value of the encoded integer dot product.

### 7.2 The zero-row guard

With denormals-are-zero (DAZ) enabled, a floating-point maximum can
be zero while an integer scan of the same row still finds a nonzero
subnormal bit pattern. [The fast row scan](../src/amx/pack.inc#L11-L37)
computes the exponent spread only for a nonzero maximum and a valid
minimum. A zero maximum gives zero spread and zero shift. This guard
avoids a spurious fallback. It does not recover values suppressed by
DAZ or flush-to-zero (FTZ).

## 8. Solver residuals and recursion

### 8.1 Compensated residuals

The native Stage 3 solver can refine a solution by solving for a
correction using the residual $b-Ax$. The [residual dispatcher](../src/solver/prepare.inc#L2443-L2597)
chooses a kernel based on dimensions, scaling, rounding mode, and available
workspace. [Iterative refinement](../src/solver/refine.inc#L1187-L1196)
tracks unconverged right-hand sides.

The [compensated row kernel](../src/solver/prepare.inc#L987-L1071)
starts from $b$ and accumulates each subtraction in two parts. With
$p=\operatorname{fl}(a x)$, the high part becomes
$h'=\operatorname{fl}(h-p)$. A TwoSum correction for $h-p$ and the
FMA remainder $p-ax$ contribute to the low part. For symmetric matrices,
the kernel reads the reflected entries from the stored lower triangle.
It combines their partial sums using `long double` when that type has
a wider exponent range than `double`. This improves the residual
calculation without guaranteeing convergence for every matrix.

### 8.2 Termination of triangular solves

[`mxp_avx_leaf`](../src/solver/factor.inc#L274-L326) clamps the leaf
size to at least one for the [LU](../src/solver/factor.inc#L342-L343)
and [Cholesky](../src/solver/factor.inc#L505-L506) triangular solves.
The respective settings are `OZAKI_MXP_LU_AVX_LEAF` and
`OZAKI_MXP_CHOL_AVX_LEAF`. A one-column problem therefore reaches a
leaf even if the setting is zero or negative. Larger recursive calls
split into two strictly smaller positive widths.

## 9. Host checks and source map

Run the following commands from the repository root with Python assertions
enabled. The first script compiles a scalar C library using Clang.
The second needs an accessible C math library with `fma`. Both run
without AMX or AVX-512 hardware.

```bash
python3 scripts/verify_v2_moduli.py
python3 scripts/verify_v2_crt_math.py
```

| Quantity | Implementation | Check |
|---|---|---|
| Reciprocal bits and CRT weights | [Modulus tables](../src/ozaki_moduli.c#L145-L184) | [Rational comparisons](../scripts/verify_v2_moduli.py#L187-L221) and [weight checks](../scripts/verify_v2_moduli.py#L301-L333) |
| Real and 4M digit sums | [Byte reduction](../src/ozaki_pack_internal.h#L73-L88) | [Quotient bounds](../scripts/verify_v2_moduli.py#L164-L184) |
| Complex 2M projections | [Gaussian encoding](../src/complex/pack.inc#L93-L113) | [Fold bounds](../scripts/verify_v2_moduli.py#L173-L184) and [modified CRT weights](../scripts/verify_v2_moduli.py#L224-L239) |
| Wide inputs | [Encoding with 13-bit digits](../src/amx/pack.inc#L192-L227) | [Digit bounds](../scripts/verify_v2_moduli.py#L170-L184) and [split model](../scripts/verify_v2_crt_math.py#L134-L171) |
| CRT sign and magnitude | [Wide reconstruction](../src/amx/crt_wide.inc#L164-L197) | [Signed CRT and diagonals](../scripts/verify_v2_crt_math.py#L87-L131) |
| Conversion to binary64 | [Integer packing](../src/amx/crt_wide.inc#L113-L162) | [Bitwise comparison](../scripts/verify_v2_crt_math.py#L46-L84) |
| Scaling and exponent spread | [Scale limits](../src/ozaki_scaling.c#L215-L248) and [row guard](../src/amx/pack.inc#L11-L37) | [Adjustment model](../scripts/verify_v2_crt_math.py#L19-L36) |
| Solver residuals and recursion | [Residuals](../src/solver/prepare.inc#L987-L1071) and [triangular solves](../src/solver/factor.inc#L274-L326) | [Solver tests](../src/test_zgemm_mxp.c) require target hardware |

[`verify_fraction.py`](../scripts/verify_fraction.py) compares saved matrix
product samples with exact rational dot products. The host checks cover
scalar arithmetic and models of the vector algorithms. Instruction-level
behavior and solver convergence require separate tests on the target system.
