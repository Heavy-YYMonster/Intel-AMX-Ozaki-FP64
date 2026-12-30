#!/usr/bin/env python3
"""Verify WS1 modulus tables, scalar encoding, and Ref-B on the current host."""

from ctypes import (
    CDLL, POINTER, addressof, byref, c_double, c_int, c_int8, c_int32, c_size_t,
    c_uint8, c_uint16, c_uint32, c_uint64, c_void_p, create_string_buffer,
)
from fractions import Fraction
from itertools import combinations
from math import copysign, gcd, inf, ldexp, prod
from pathlib import Path
from random import Random
from struct import pack, unpack
from subprocess import run
from tempfile import TemporaryDirectory

REPO = Path(__file__).resolve().parents[1]
WRAPPER = r"""
#include "ozaki_amx.h"
#include <fenv.h>
#include <string.h>

#pragma STDC FENV_ACCESS ON

_Static_assert(sizeof(((ozaki_amx_moduli_t *)0)->w104[0]) == 2 * sizeof(uint64_t), "");
_Static_assert(sizeof(((ozaki_amx_moduli_t *)0)->w156[0]) == 3 * sizeof(uint64_t), "");
_Static_assert(sizeof(((ozaki_amx_moduli_t *)0)->w208[0]) == 4 * sizeof(uint64_t), "");

size_t table_size(void) {
    return sizeof(ozaki_amx_moduli_t);
}

size_t table_alignment(void) {
    return _Alignof(ozaki_amx_moduli_t);
}

void inspect_table(const ozaki_amx_moduli_t *table, uint16_t *moduli, uint16_t *inverses,
                   uint64_t weights[][9], uint64_t product[4],
                   uint64_t exact_product[4], uint64_t legacy[4]) {
    for (int i = 0; i < table->s; ++i) {
        moduli[i] = table->m[i];
        inverses[i] = table->y_inv[i];
        for (int j = 0; j < 2; ++j) weights[i][j] = table->w104[i][j];
        for (int j = 0; j < 3; ++j) weights[i][2 + j] = table->w156[i][j];
        for (int j = 0; j < 4; ++j) weights[i][5 + j] = table->w208[i][j];
    }
    for (int j = 0; j < 4; ++j) product[j] = table->M_52[j];
    legacy[0] = (uint64_t)table->M_u128;
    legacy[1] = (uint64_t)(table->M_u128 >> 64);
    legacy[2] = (uint64_t)table->M_half_u128;
    legacy[3] = (uint64_t)(table->M_half_u128 >> 64);
    for (int j = 0; j < table->M_nlimbs; ++j) {
        exact_product[j / 4] |= (uint64_t)table->M_limbs[j] << (16 * (j % 4));
    }
}

double table_log2_budget(const ozaki_amx_moduli_t *table) {
    return table->log2_budget;
}

int inspect_reciprocals(uint16_t m, int mode, uint64_t *pd, uint32_t *ps, int32_t *digits) {
    const int modes[] = {FE_TONEAREST, FE_UPWARD, FE_DOWNWARD, FE_TOWARDZERO};
    const uint16_t moduli[2] = {m, m == 251U ? 241U : 251U};
    fenv_t previous;
    if (mode < 0 || mode >= 4 || fegetenv(&previous) != 0) return -1;

    int rc = fesetround(modes[mode]);
    ozaki_amx_moduli_t table;
    if (rc == 0) rc = ozaki_amx_init_custom_moduli(2, moduli, &table);
    if (rc == 0 && fegetround() != modes[mode]) rc = -2;
    if (rc == 0) {
        memcpy(pd, &table.inv_m_pd[0], sizeof(*pd));
        memcpy(ps, &table.inv_m_ps[0], sizeof(*ps));
        uint32_t a = (uint32_t)table.enc_c01_i32[0], b = (uint32_t)table.enc_c23_i32[0];
        digits[0] = (int16_t)a;
        digits[1] = (int16_t)(a >> 16);
        digits[2] = (int16_t)b;
        digits[3] = (int16_t)(b >> 16);
        digits[4] = table.enc_bias_i32[0];
        digits[5] = table.magic_i32[0];
        if (mode == 0) {
            const double old_pd = 1.0 / (double)m;
            const float old_ps = (float)old_pd;
            if (memcmp(pd, &old_pd, sizeof(*pd)) != 0 ||
                memcmp(ps, &old_ps, sizeof(*ps)) != 0) rc = -3;
        }
    }
    return fesetenv(&previous) == 0 ? rc : -4;
}
"""


def load_scalar_library():
    with TemporaryDirectory(prefix="ozaki-moduli-") as tmp:
        wrapper = Path(tmp) / "inspect_table.c"
        library = Path(tmp) / "libmoduli.so"
        wrapper.write_text(WRAPPER, encoding="utf-8")
        run(
            ["clang", "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror", "-ffp-contract=off",
             "-fPIC", "-shared", "-Isrc", "src/ozaki_moduli.c", str(wrapper),
             "-lm", "-o", str(library)],
            cwd=REPO, check=True,
        )
        return CDLL(str(library))


def table_buffer(lib):
    size, alignment = lib.table_size(), lib.table_alignment()
    storage = create_string_buffer(size + alignment - 1)
    aligned = (addressof(storage) + alignment - 1) & -alignment
    return (c_uint8 * size).from_buffer(storage, aligned - addressof(storage))


def table(lib, ms, custom=False):
    t = table_buffer(lib)
    if custom:
        assert not lib.ozaki_amx_init_custom_moduli(len(ms), (c_uint16 * len(ms))(*ms), t)
    else:
        assert not lib.ozaki_amx_init_moduli(len(ms), t)
    return t


def combine(values, n):
    return sum(value << (n * j) for j, value in enumerate(values))


def exact_float(x, scale):
    if scale > 10000:
        return copysign(inf, x) if x else 0.
    if scale < -10000:
        return -0. if x < 0 else 0.
    q = Fraction(x)
    if scale < 0:
        q /= 1 << (-scale)
    else:
        q *= 1 << scale
    try:
        return float(q)
    except OverflowError:
        return copysign(inf, x)


def centered(x, m):
    x %= m
    return x - m if x > m // 2 else x


def quantize(x, shift):
    scale = Fraction(1 << shift) if shift >= 0 else Fraction(1, 1 << -shift)
    return int(Fraction(x) * scale)


def reciprocal_bits(m, fraction_bits, exponent_bias):
    normalized = Fraction(1, m)
    exponent = 0
    while normalized < 1:
        normalized *= 2
        exponent -= 1
    leading_bit = 1 << fraction_bits
    significand = round(normalized * leading_bit)
    return ((exponent + exponent_bias) << fraction_bits) | (significand - leading_bit)


def verify_digit_sum(m, bits, digits):
    # Bound all signed base-2^16 digit combinations, including INT16_MIN.
    coeff = [centered(1 << k, m) for k in (0, 16, 32, 48)]
    bias = centered(32768 * sum(coeff[:3]), m)
    assert list(digits) == coeff + [bias], m
    limit = 32768 * sum(map(abs, coeff)) + abs(bias)
    # Each signed 52-bit half has three centered digits and one sign digit.
    wide = [centered(1 << k, m) for k in range(0, 104, 13)]
    bound = sum(abs(c) * (8192 if i % 4 == 3 else 4096) for i, c in enumerate(wide)) + m - 1
    # Gaussian 2M picks the first square root of -1. Only the imaginary
    # sum is folded before projection. Its signed high word is at most
    # ceil(limit / 65536), and the centered low word has magnitude <= 32768.
    if m % 4 == 1:
        root = next((r for r in range(1, m) if r * r % m == m - 1), 0)
        folded = 32768 + ((limit + 65535) >> 16) * abs(coeff[1]) + abs(centered(32768, m))
        limit += root * folded
    limit = max(limit, bound)
    inv = Fraction(unpack("<f", pack("<I", bits))[0])
    assert limit <= 11179022 < 2**24, m  # exact integer conversion to binary32
    assert limit * inv < 2**22, m       # unit spacing around the 1.5 * 2^23 bias
    assert limit * abs(m * inv - 1) < Fraction(3, 8), m


def verify_reciprocals(lib):
    lib.inspect_reciprocals.argtypes = [c_uint16, c_int, POINTER(c_uint64), POINTER(c_uint32), POINTER(c_int32)]
    modes = ("FE_TONEAREST", "FE_UPWARD", "FE_DOWNWARD", "FE_TOWARDZERO")
    for m in range(3, 257):
        expected = (reciprocal_bits(m, 52, 1023), reciprocal_bits(m, 23, 127))
        for mode, name in enumerate(modes):
            pd, ps = c_uint64(), c_uint32()
            digits = (c_int32 * 6)()
            rc = lib.inspect_reciprocals(m, mode, byref(pd), byref(ps), digits)
            assert rc == 0, (m, name, rc)
            assert (pd.value, ps.value) == expected, (m, name, pd.value, ps.value, expected)
            verify_digit_sum(m, ps.value, digits[:5])
            # Byte partials use the high word of a wrapped reciprocal
            # product. Retain the stronger bound with an extra byte.
            mu = digits[5]
            assert mu == ((1 << 32) + m // 2) // m
            error = abs(m * mu - (1 << 32)) * (1024 * 128**2 + 255)
            bias = m * (mu >> 1)
            assert 0 <= bias - error - m * 65535 and bias + error < 1 << 32, m
        # KC_PAIR merges x in [0,m) with an arbitrary previous byte.
        # The comparison changes only at d, so check both interval ends.
        if m < 256:
            for old in range(256):
                d = (m - old) & 255
                while d > m:
                    d = (d + m) & 255
                assert 0 <= d <= m and (d + old) % m == 0
                for x in (0, d - 1, d, m - 1):
                    if 0 <= x < m:
                        merged = (x - d + (m if x < d else 0)) & 255
                        assert merged == (x + old) % m, (m, old, x)
    print("PASS: bounded 1024-term signed dots plus one byte for m=3..256")
    print("PASS: exact digit sums and fused quotient bounds for m=3..256")
    print("PASS: 254 moduli across FE_TONEAREST, FE_UPWARD, FE_DOWNWARD, and FE_TOWARDZERO")
    print("PASS: 2,032 bitwise reciprocal checks against Fraction and 508 legacy nearest-even matches")


def verify_z2m_weights(moduli):
    # The real and imaginary weights fold in 1/2 and 1/(2*r) respectively.
    # Measure each rounding error in units of the recovered integer.
    def error(product, m, divisor):
        y = pow((product // m) * divisor, -1, m)
        w = Fraction(y << 156, m)
        return abs(w - round(w)) * product / (1 << 156)

    for s in range(2, len(moduli) + 1):
        product = prod(moduli[:s])
        re = im = Fraction(0)
        for m in moduli[:s]:
            r = next(x for x in range(1, m) if x * x % m == m - 1)
            re += (2 * m - 2) * error(product, m, 2)      # plus + minus
            im += (2 * m - 1) * error(product, m, 2 * r)  # plus + m - minus
        assert max(re, im) < Fraction(3, 100000)


def main():
    if not __debug__:
        raise SystemExit("Run without Python optimization to enable the assertions.")
    lib = load_scalar_library()
    verify_reciprocals(lib)
    rng = Random(30201)
    lib.table_size.restype = c_size_t
    lib.table_alignment.restype = c_size_t
    lib.table_log2_budget.argtypes = [c_void_p]
    lib.table_log2_budget.restype = c_double
    lib.ozaki_ref_crt_exact_u128.argtypes = [c_void_p, POINTER(c_uint8), c_int]
    lib.ozaki_ref_crt_exact_u128.restype = c_double
    lib.ozaki_ref_encode_elem_f64.argtypes = [c_double, c_int, c_int, POINTER(c_uint16), POINTER(c_int8)]
    lib.ozaki_ref_fast_shift.argtypes = [c_int, POINTER(c_double), c_size_t, c_double]
    lib.ozaki_ref_fast_shift.restype = c_int32
    lib.ozaki_ref_dgemm.argtypes = [c_int, c_int, c_int, POINTER(c_double), POINTER(c_double), POINTER(c_double), c_int]

    standard = (
        256, 255, 253, 251, 247, 239, 233, 229, 227, 223, 217, 211, 199,
        197, 193, 191, 181, 179, 173, 167, 163, 157, 151, 149, 139,
    )
    odd = tuple(m for m in range(255, 2, -2) if all(m % p for p in range(3, int(m ** 0.5) + 1, 2)))[:25]
    large = (
        256, 243, 245, 253, 247, 239, 241, 251, 233, 229, 227, 223, 211,
        199, 197, 193, 191, 181, 179, 173, 167, 163, 157, 151, 149,
    )
    gaussian = (
        241, 233, 229, 221, 205, 197, 193, 181, 173,
        157, 149, 137, 113, 109, 101, 97, 89, 73,
    )
    assert len(odd) == len(large) == len(standard) == 25 and len(gaussian) == 18
    assert all(m % 4 == 1 for m in gaussian)
    assert all(gcd(x, y) == 1 for x, y in combinations(gaussian, 2))
    assert all(gcd(x, y) == 1 for x, y in combinations(large, 2))

    verify_z2m_weights(gaussian)

    crt_count = 0
    encoding_count = 0
    dgemm_count = 0
    weight_count = 0

    for ms, is_custom in [(standard[:s], False) for s in range(2, 26)] + [
        (odd[:16], True), (odd, True), (large, True), (large[:16], True),
        (gaussian, True), ((3, 4, 5, 7, 11), True),
    ]:
        s = len(ms)
        t = table(lib, ms, is_custom)
        got_moduli, inverses = (c_uint16 * s)(), (c_uint16 * s)()
        fixed_weights = ((c_uint64 * 9) * s)()
        product, exact_product, legacy = (c_uint64 * 4)(), (c_uint64 * 4)(), (c_uint64 * 4)()
        lib.inspect_table(t, got_moduli, inverses, fixed_weights, product, exact_product, legacy)
        m = prod(ms)
        assert tuple(got_moduli) == ms
        assert combine(product, 52) == m == combine(exact_product, 64)
        assert combine(legacy[:2], 64) == (m if s <= 16 else 0)
        assert combine(legacy[2:], 64) == (m // 2 if s <= 16 else 0)
        inv = [pow(m // q, -1, q) for q in ms]
        assert inv == list(inverses)
        factors = [y * (m // q) for y, q in zip(inv, ms)]
        for i, (y, q) in enumerate(zip(inv, ms)):
            at = 0
            for digits in (2, 3, 4):
                width = 52 * digits
                expected = ((2 * (y << width) + q) // (2 * q)) % (1 << width)
                weights = fixed_weights[i][at:at + digits]
                assert all(w < (1 << 52) for w in weights)
                assert combine(weights, 52) == expected
                weight_count += 1
                at += digits
        assert m * sum(q - 1 for q in ms) < 1 << 208
        rng_cases = [tuple(rng.randrange(q) for q in ms) for _ in range(2500)]
        directed = [0, 1, -1, 2, -2, m//2, m//2 - 1, m//2 + 1, m - 1, 2**53, 2**53+1, 2**53+3]
        cases = [(values, rng.choice((0, -1, 31, -1100, -1230, 870, 1023))) for values in rng_cases]
        cases.extend((tuple(x % q for q in ms), exponent) for x in directed
                     for exponent in (0, -1075, -1074, -1023, 1023, -2147483648, 2147483647))
        for values, shift in cases:
            true_value = centered(sum(r * c for r, c in zip(values, factors)), m)
            expected = exact_float(true_value, shift)
            got = lib.ozaki_ref_crt_exact_u128(t, (c_uint8 * s)(*values), shift)
            assert pack(">d", got) == pack(">d", expected), (s, values, shift, true_value, got, expected)
            crt_count += 1

        c_ms = (c_uint16 * s)(*ms)
        finite_x = [0., -0., 1.5, -1.5, 128., -128., ldexp(1., -1074), -ldexp(7., -1074),
                    float.fromhex("0x1.fffffffffffffp+1023")]
        finite_x.extend(ldexp(rng.uniform(-1, 1), rng.randrange(-1050, 999)) for _ in range(200))
        for x in finite_x:
            for shift in (-1100, -63, 0, 51, 94, 1100):
                got = (c_int8 * s)()
                assert lib.ozaki_ref_encode_elem_f64(x, shift, s, c_ms, got) == 0
                z = quantize(x, shift)
                expected = tuple((z + q//2) % q - q//2 for q in ms)
                assert tuple(got) == expected, (s, x, shift, z, tuple(got), expected)
                encoding_count += 1

        if is_custom:
            continue
        budget = lib.table_log2_budget(t)
        for shape in ((2, 3, 5), (3, 2, 9), (4, 4, 3)):
            rows, cols, depth = shape
            for wide in (False, True):
                a = [[ldexp(rng.uniform(-1., 1.), rng.randrange(-500, 500) if wide else 0) for _ in range(depth)]
                     for _ in range(rows)]
                b = [[ldexp(rng.uniform(-1., 1.), rng.randrange(-500, 500) if wide else 0) for _ in range(cols)]
                     for _ in range(depth)]
                flat_a = (c_double * (rows * depth))(*(x for row in a for x in row))
                flat_b = (c_double * (depth * cols))(*(x for row in b for x in row))
                c_result = (c_double * (rows * cols))()
                assert not lib.ozaki_ref_dgemm(rows, cols, depth, flat_a, flat_b, c_result, s)
                for i, row in enumerate(a):
                    row_shift = lib.ozaki_ref_fast_shift(depth, (c_double * depth)(*row), 1, budget)
                    for j in range(cols):
                        col = [b[k][j] for k in range(depth)]
                        col_shift = lib.ozaki_ref_fast_shift(depth, (c_double * depth)(*col), 1, budget)
                        scaled_dot = sum(quantize(ax, row_shift) * quantize(bx, col_shift) for ax, bx in zip(row, col))
                        expected = exact_float(centered(scaled_dot, m), -row_shift - col_shift)
                        got = c_result[i * cols + j]
                        assert pack(">d", got) == pack(">d", expected), (s, shape, wide, i, j, got, expected)
                        dgemm_count += 1

    buffer = table_buffer(lib)
    assert lib.ozaki_amx_init_moduli(1, buffer) == -1
    assert lib.ozaki_amx_init_moduli(26, buffer) == -1
    assert lib.ozaki_amx_init_custom_moduli(2, (c_uint16 * 2)(2, 251), buffer) == -1
    assert lib.ozaki_amx_init_custom_moduli(2, (c_uint16 * 2)(256, 244), buffer) == -3
    assert lib.ozaki_amx_init_custom_moduli(16, (c_uint16 * 16)(*[256]*16), buffer) == -3

    print("PASS: 24 standard tables (s=2..25), 6 custom tables, and 5 rejected inputs")
    print(f"PASS: {weight_count} exact fixed-point weights, {crt_count} bitwise Ref-B CRT checks, "
          f"{encoding_count} exact encoding checks, and {dgemm_count} bitwise scalar DGEMM outputs")
    print(f"M_25 bits={prod(standard).bit_length()}, max stress custom M bits={prod(large).bit_length()}")


if __name__ == "__main__":
    main()
