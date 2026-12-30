#!/usr/bin/env python3
"""Exact rational fractions.Fraction reference verification for dumped samples.

Supports both:
  1. Legacy uniform JSON (`seed_a`/`seed_b` deterministic regeneration).
  2. `bench_accuracy_boundary` JSON (`dist`, `phi`, optional exact
     IEEE-754 `a_rows_hex`/`b_cols_hex` for wide-exponent `phi > 0` inputs,
     and extended keys `mkl`, `s14`, `s15`, `s16`, `s18`, `s20`, `f128`).
"""
import argparse
import json
import math
import struct
from fractions import Fraction


def splitmix64_next(state: int) -> tuple[int, int]:
    state = (state + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    z = state
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    z = z ^ (z >> 31)
    return state, z


def fill_uniform_matrix_row_or_col(rows: int, cols: int, seed: int, target_rows=None, target_cols=None):
    """Regenerate deterministic uniform [-1, 1) entries identically to C splitmix64."""
    want_r = set(target_rows) if target_rows is not None else None
    want_c = set(target_cols) if target_cols is not None else None
    out_rows = {r: [0.0] * cols for r in want_r} if want_r is not None else {}
    out_cols = {c: [0.0] * rows for c in want_c} if want_c is not None else {}

    state = seed & 0xFFFFFFFFFFFFFFFF
    scale = 1.0 / 9007199254740992.0
    for i in range(rows):
        for j in range(cols):
            state, z = splitmix64_next(state)
            val = ((z >> 11) * scale) * 2.0 - 1.0
            if want_r is not None and i in want_r:
                out_rows[i][j] = val
            if want_c is not None and j in want_c:
                out_cols[j][i] = val
    return out_rows, out_cols


def ulp_diff(a: float, b: float) -> int:
    if math.isnan(a) or math.isnan(b):
        return (1 << 64) - 1
    if a == b:
        return 0
    ua = struct.unpack(">Q", struct.pack(">d", a))[0]
    ub = struct.unpack(">Q", struct.pack(">d", b))[0]
    oa = (0x8000000000000000 - (ua & 0x7FFFFFFFFFFFFFFF)) if (ua >> 63) else (0x8000000000000000 + ua)
    ob = (0x8000000000000000 - (ub & 0x7FFFFFFFFFFFFFFF)) if (ub >> 63) else (0x8000000000000000 + ub)
    return abs(oa - ob)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("samples_json", help="Path to dumped samples JSON")
    args = ap.parse_args()

    with open(args.samples_json, "r", encoding="utf-8") as f:
        data = json.load(f)

    failed = False
    for group in data["groups"]:
        M, N, K = group["M"], group["N"], group["K"]
        dist = group.get("dist", "uniform")
        phi = float(group.get("phi", 0.0))
        samples = group["samples"]
        if not samples:
            continue
        target_rows = {s["i"] for s in samples}
        target_cols = {s["j"] for s in samples}

        if "a_rows_hex" in group and "b_cols_hex" in group:
            frac_a = {
                int(r): [Fraction(float.fromhex(h)) for h in vec]
                for r, vec in group["a_rows_hex"].items()
            }
            frac_b = {
                int(c): [Fraction(float.fromhex(h)) for h in vec]
                for c, vec in group["b_cols_hex"].items()
            }
            src_mode = "exact_hex_inputs"
        else:
            seed_a, seed_b = group["seed_a"], group["seed_b"]
            rows_a, _ = fill_uniform_matrix_row_or_col(M, K, seed_a, target_rows=target_rows)
            _, cols_b = fill_uniform_matrix_row_or_col(K, N, seed_b, target_cols=target_cols)
            frac_a = {r: [Fraction(x) for x in vec] for r, vec in rows_a.items()}
            frac_b = {c: [Fraction(x) for x in vec] for c, vec in cols_b.items()}
            src_mode = "splitmix64_regen"

        exact_fracs = {}
        exact_refs = {}
        abs_refs = {}
        sample_pairs = {(s["i"], s["j"]) for s in samples}
        for r, c in sorted(sample_pairs):
            va = frac_a[r]
            vb = frac_b[c]
            exact = sum((a * b for a, b in zip(va, vb)), Fraction(0))
            abs_exact = sum((abs(a * b) for a, b in zip(va, vb)), Fraction(0))
            exact_fracs[(r, c)] = exact
            exact_refs[(r, c)] = float(exact)
            abs_refs[(r, c)] = float(abs_exact) if abs_exact > 0 else 1.0

        print(f"### Fraction Ref-A Verification (dist={dist}, shape={M}x{N}x{K}, {len(samples)} samples, inputs={src_mode})")
        for s_key in ("mkl", "s14", "s15", "s16", "s18", "s20", "f128"):
            if s_key not in samples[0] and (s_key + "_hex") not in samples[0]:
                continue
            max_ulp = 0
            max_ulp_wc = 0
            n_wc = 0
            n_zero_ulp = 0
            max_rel = 0.0
            esq = 0.0
            rsq = 0.0
            for item in samples:
                r, c = item["i"], item["j"]
                got = float.fromhex(item[s_key + "_hex"]) if (s_key + "_hex") in item else float(item[s_key])
                ref = exact_refs[(r, c)]
                ex_f = exact_fracs[(r, c)]
                u = ulp_diff(got, ref)
                if u == 0:
                    n_zero_ulp += 1
                diff_f = abs(float(Fraction(got) - ex_f))
                rel = abs(got - ref) / abs_refs[(r, c)]
                esq += diff_f * diff_f
                rsq += ref * ref
                if u > max_ulp:
                    max_ulp = u
                if rel > max_rel:
                    max_rel = rel
                if ref != 0.0 and (abs_refs[(r, c)] / abs(ref)) <= 32.0:
                    n_wc += 1
                    if u > max_ulp_wc:
                        max_ulp_wc = u
            frob_rel = math.sqrt(esq / rsq) if rsq > 0.0 else math.sqrt(esq)
            print(
                f"  - {s_key:<4s}: frob_rel={frob_rel:.3e}, max_rel_ab={max_rel:.3e}, "
                f"zero_ulp={n_zero_ulp}/{len(samples)}, max_ulp_wc(kappa<=32, n={n_wc})={max_ulp_wc}, max_ulp_all={max_ulp}"
            )
            if s_key == "f128" and max_ulp > 1:
                print(f"    ERROR: __float128 reference deviated from exact Fraction by {max_ulp} ULP!")
                failed = True
            if s_key == "s16":
                if phi <= 1.0 and (max_rel >= 1e-16 or max_ulp_wc > 1):
                    print(f"    ERROR: s=16 failed strict Fraction Ref-A gate on {dist} (max_rel_ab={max_rel:.3e}, max_ulp_wc={max_ulp_wc})")
                    failed = True
                elif phi <= 2.0 and max_rel >= 1e-14:
                    print(f"    ERROR: s=16 failed phi=2.0 Fraction Ref-A gate (max_rel_ab={max_rel:.3e})")
                    failed = True
                elif phi <= 3.0 and max_rel >= 1e-12:
                    print(f"    ERROR: s=16 failed phi=3.0 Fraction Ref-A gate (max_rel_ab={max_rel:.3e})")
                    failed = True
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
