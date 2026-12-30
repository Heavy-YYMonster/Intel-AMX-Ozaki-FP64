#!/usr/bin/env python3
"""Check scalar models of WS1 arithmetic against Python integers and fractions."""
from ctypes import CDLL, c_double
from fractions import Fraction
from hashlib import sha256
from math import ldexp, prod, trunc
from pathlib import Path
from random import Random
from struct import pack, unpack

MODULI = (
    256, 255, 253, 251, 247, 239, 233, 229, 227, 223, 217, 211, 199,
    197, 193, 191, 181, 179, 173, 167, 163, 157, 151, 149, 139,
)
MASK64 = (1 << 64) - 1
MASK52 = (1 << 52) - 1


def scale_adjustments(rng):
    count = 0
    for s in range(2, 26):
        limit = (prod(MODULI[:s]) - 1) // 2
        width = limit.bit_length()
        leading = (limit << max(0, 64 - width)) >> max(0, width - 64)
        probes = [1, 2, 3, 4096, 2**28, 2**43 - 1, 2**64 - 1]
        probes.extend(rng.randrange(1, 2**64) for _ in range(20000))
        for dot in probes:
            dot_width = dot.bit_length()
            shift = (width - dot_width) // 2
            if dot_width + 2 * shift == width and (dot << (64 - dot_width)) > leading:
                shift -= 1
            value = Fraction(dot) * Fraction(2) ** (2 * shift)
            assert value <= limit < 4 * value, (s, dot, shift)
            count += 1
    return count


def shift_left(word, n):
    return ((word << n) & MASK64) if 0 <= n < 64 else 0


def shift_right(word, n):
    return (word >> n) if 0 <= n < 64 else 0


def pack_binary64(magnitude, scale, negative):
    words = [(magnitude >> shift) & MASK64 for shift in (0, 64, 128)]
    leading_word = 2 if words[2] else 1 if words[1] else 0
    high = words[leading_word]
    following = words[leading_word - 1] if leading_word else 0
    tail = words[0] if leading_word == 2 else 0
    lz = 64 - high.bit_length()
    normalized = ((high << lz) | (following >> (64 - lz) if lz else 0)) & MASK64
    tail |= shift_left(following, lz)
    exponent = 64 * leading_word + 63 - lz - scale
    exponent_field_base = exponent + 1022
    shift = 11 + max(0, -exponent_field_base)
    sig = shift_right(normalized, shift)
    guard = shift_right(normalized, shift - 1) & 1
    sticky = tail | shift_left(normalized, 65 - shift) | (sig & 1)
    if guard and sticky:
        sig += 1
    bits = (max(0, exponent_field_base) << 52) + sig
    if exponent >= 1024:
        bits = 0x7ff0000000000000
    if not high:
        bits = 0
    if negative and high:
        bits |= 1 << 63
    return bits


def binary64_rounding(rng):
    for _ in range(100000):
        z = rng.randrange(1 << rng.randrange(1, 193))
        negative = rng.randrange(2)
        scale = rng.randrange(-1200, 1400)
        value = Fraction(-z if negative else z) * Fraction(2) ** (-scale)
        try:
            expected = unpack(">Q", pack(">d", float(value)))[0]
        except OverflowError:
            expected = (negative << 63) | 0x7ff0000000000000
        assert pack_binary64(z, scale, negative) == expected, (z, scale, negative)
    return 100000


def weighted_crt(rng, widths, fraction_bits):
    count = 0
    for s in widths:
        moduli = MODULI[:s]
        modulus = prod(moduli)
        unit = 1 << fraction_bits
        weights = [(2 * unit * pow(modulus // m, -1, m) + m) // (2 * m) for m in moduli]
        half = modulus // 2
        probes = [0, 1, -1, half, half - 1, -half + 1]
        probes.extend(rng.randrange(-half + 1, half + 1) for _ in range(20000))
        for x in probes:
            fixed = sum((x % m) * w for m, w in zip(moduli, weights)) % unit
            negative = fixed >= unit // 2
            fraction = unit - fixed if negative else fixed
            z = (fraction * modulus + unit // 2) // unit
            exact_sign = negative and 2 * z != modulus
            window_sign = negative and fixed >= unit // 2 + 4096
            assert exact_sign == window_sign, (s, x, fixed, z)
            if window_sign:
                z = -z
            assert z == x, (s, x, z)
            count += 1
    return count


def product_diagonals():
    rng = Random(219)
    for _ in range(100000):
        a = rng.randrange(1 << 207)
        m = rng.randrange(1 << 193)
        x = [(a >> (52 * i)) & MASK52 for i in range(4)]
        y = [(m >> (52 * i)) & MASK52 for i in range(4)]
        diagonal = [0] * 8
        diagonal[3] = 1 << 51
        for i in range(4):
            for j in range(4):
                pair = x[i] * y[j]
                diagonal[i + j] += pair & MASK52
                diagonal[i + j + 1] += pair >> 52
        for i in range(7):
            diagonal[i + 1] += diagonal[i] >> 52
            diagonal[i] &= MASK52
        z = sum(word << (52 * i) for i, word in enumerate(diagonal[4:]))
        assert z == (a * m + (1 << 207)) >> 208
    return 100000


def wide_residues():
    rng = Random(219)
    fma = CDLL(None).fma
    fma.argtypes = [c_double, c_double, c_double]
    fma.restype = c_double

    def centered(x, m):
        q = fma(x, 1.0 / m, 1.5 * 2**52) - 1.5 * 2**52
        return fma(-q, m, x)

    def encoded(x, m):
        hi = float(trunc(x * 2**-52))
        lo = float(trunc(fma(-hi, 2**52, x)))
        if m == 256:
            return ((int(lo) + 128) % 256) - 128
        c48 = 2**48 % m
        if c48 > m // 2:
            c48 -= m
        r = centered(fma(centered(hi, m), 16.0 * c48, lo), m)
        if m % 2 == 0 and r >= m / 2:
            r -= m
        return int(r)

    count = 0
    for m in range(3, 257):
        probes = [
            0.0, 1.0, -1.0, float(m // 2), -float(m // 2),
            float(2**52 - 1), -float(2**52 - 1),
            float(2**104 - 2**51), -float(2**104 - 2**51),
        ]
        probes.extend(ldexp(rng.uniform(-1, 1), rng.randrange(-10, 105)) for _ in range(2000))
        for x in probes:
            assert abs(x) < 2**104
            expected = (trunc(x) + m // 2) % m - m // 2
            got = encoded(x, m)
            assert got == expected, (m, x, got, expected)
            count += 1
    return count


def main():
    if not __debug__:
        raise SystemExit("Assertions must be enabled")
    source = Path(__file__).resolve().parents[1] / "src" / "ozaki_amx_kernels.c"
    print("WS1 scalar arithmetic model on host, no AVX-512 or AMX execution")
    for path in [source, *sorted((source.parent / "amx").glob("*.inc"))]:
        print("SOURCE_CONTEXT", path.relative_to(source.parent.parent), "sha256=" + sha256(path.read_bytes()).hexdigest())
    rng = Random(734913)
    print("PASS accu exact shift bound:", scale_adjustments(rng))
    print("PASS CRT integer-to-binary64 rounding:", binary64_rounding(rng))
    print("PASS 156-bit signed CRT reconstruction above 128 bits:", weighted_crt(Random(9181), (17, 18), 156))
    print("PASS 208-bit signed CRT reconstruction:", weighted_crt(rng, range(19, 26), 208))
    print("PASS 208-bit rounded product diagonals:", product_diagonals())
    print("PASS wide encoding residues, m=3..256:", wide_residues())


if __name__ == "__main__":
    main()
