"""Recompute the main numbers of the paper from results/arxiv_v1_*.txt.

Usage: python3 benchmarks/arxiv_v1/summarize.py [results]    (Python 3.9+, no packages needed)
"""
import re
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean, median


def fields(line):
    return dict(re.findall(r"(\w+)=(\S+)", line))


def windows(text):
    """Yield (label, {line type: fields}) for every timed run."""
    for block in text.split("\nWINDOW ")[1:]:
        lines = block.splitlines()
        yield fields(lines[0])["label"], {s.split(" ", 1)[0]: fields(s) for s in lines if " " in s}


def spread(values, digits=2):
    return f"{median(values):.{digits}f} [{min(values):.{digits}f}, {max(values):.{digits}f}]"


def figure6(text):
    speed = defaultdict(list)
    for label, rows in windows(text):
        if re.match(r"(d(4|8|16)k_|z16k_|syrk_)", label) and "ROW" in rows:
            group = re.sub(r"_r[123]_", "_", label)
            if label.startswith("d16k_s16_r"):          # two runs per method and round
                group = re.sub(r"(byte|mkl)[12]$", r"\1", group)
            speed[group].append(float(rows["ROW"]["tf"]))
    pairs = [
        ("DGEMM 16k s=14", "d16k_s14_byte", "d16k_ms_mkl"), ("DGEMM 16k s=16", "d16k_s16_byte", "d16k_s16_mkl"),
        ("DGEMM 16k s=18", "d16k_s18_byte", "d16k_ms_mkl"), ("DGEMM 16k s=23", "d16k_s23_byte", "d16k_ms_mkl"),
        ("DGEMM 16k s=25", "d16k_s25_byte", "d16k_ms_mkl"), ("DGEMM 8192 s=14", "d8k_s14_byte", "d8k_mkl"),
        ("DGEMM 8192 s=16", "d8k_s16_byte", "d8k_mkl"), ("DGEMM 4096 s=16", "d4k_s16_byte", "d4k_s16_mkl"),
        ("DGEMM 16k s=16, 32 cores", "d16k_32c_s16_byte", "d16k_32c_s16_mkl"),
        ("ZGEMM 2M 16k s=17", "z16k_64c_2m17", "z16k_64c_mkl"), ("ZGEMM 2M 16k s=18", "z16k_64c_2m18", "z16k_64c_mkl"),
        ("ZGEMM 4M 16k s=18", "z16k_64c_4m18", "z16k_64c_mkl"),
        ("ZGEMM 2M 16k s=18, 32 cores", "z16k_32c_2m18", "z16k_32c_mkl"),
        ("DSYRK 20k x 2048", "syrk_20k_oz", "syrk_20k_mkl"), ("DSYRK 24k x 4096", "syrk_24k_oz", "syrk_24k_mkl"),
    ]
    print("Figure 6 (a): TFLOPS, medians\n  operation                     oneMKL   ours  speedup")
    for name, ours, mkl in pairs:
        a, b = median(speed[ours]), median(speed[mkl])
        print(f"  {name:<28} {b:7.2f} {a:6.2f} {a / b:7.2f}x")


def table5(text):
    names = {"D": "INT32, separate", "C": "INT32, fused", "B": "INT8, separate", "A": "INT8, fused"}
    ms = defaultdict(list)
    for label, rows in windows(text):
        run = re.fullmatch(r"r([123])p\d_([ABCD])", label)
        if run:
            op = "DGEMM s=16" if rows["INPUT"]["s"] == "16" else "ZGEMM 2M s=18"
            ms[op, run[2], run[1]].append(int(rows["ROW"]["wall_ns"]) / int(rows["ROW"]["calls"]) / 1e6)
    print("\nTable 4: ms per call, median [min, max] of three rounds; speedup over the first row")
    for op in ("DGEMM s=16", "ZGEMM 2M s=18"):
        times = {v: [mean(ms[op, v, r]) for r in "123"] for v in "ABCD"}
        for v in "DCBA":
            gain = median(d / t for d, t in zip(times["D"], times[v]))
            print(f"  {op:<14} {names[v]:<16} {spread(times[v], 1):<24} {gain:.2f}x")


def table6(cholesky, lu):
    ms, flops, lookahead = defaultdict(list), {}, False
    for name, line in [("LU", s) for s in lu.splitlines()] + [("CHOL", s) for s in cholesky.splitlines()]:
        if line.startswith("WINDOW "):
            lookahead = "STAGE1_LOOKAHEAD=1" in line
        if lookahead or not line.startswith(("SOLVER_SUMMARY ", "MKL_SUMMARY ")):
            continue
        a = fields(line)
        n = int(a["n"])
        if a["solver"] != name or a["nrhs"] != "1" or a.get("ws_mode", "0") != "0" or (n > 16384 and a.get("spread_thr", "48") != "48"):
            continue
        ms[a["solver"], n, a["stage"]].append(float(a["warm_med_ms"]))
        flops[a["solver"], n] = n**3 * (2 if a["solver"] == "LU" else 1) / 3 / 1e9    # operations / 1e9, so ms gives TFLOPS
    print("\nTable 5: TFLOPS and speedup over oneMKL; [min, max] where three rounds were run")
    for (solver, n), work in flops.items():
        mkl = ms[solver, n, "0"]
        print(f"  {solver:<5} {n:>6}  oneMKL {work / median(mkl):.2f}")
        for stage in "123":
            own = ms[solver, n, stage]
            ratio = [m / t for m, t in zip(mkl, own)]
            print(f"      Stage {stage}: {work / median(own):6.2f}  " + (spread(ratio) if len(ratio) > 1 else f"{ratio[0]:.2f}") + "x")


def order24k(text):
    speed = defaultdict(list)
    for label, rows in windows(text):
        if re.match(r"r[123]_.*_byte$", label):
            speed[label[3:]].append(float(rows["ROW"]["tf"]))
    print("\nOrder 24,576: TFLOPS, median [min, max]")
    for label, name in (("sq_24576_s16_byte", "DGEMM s=16"), ("z24k_2m18_byte", "ZGEMM 2M s=18")):
        print(f"  {name:<14} {spread(speed[label])}")


def accuracy(text):
    print("\nComplex accuracy, K = 16,384: relative Frobenius error and worst scaled entry")
    for block in text.split("\nZACC_INPUT ")[1:]:
        lines = block.splitlines()
        note = " (spread guard off)" if fields(lines[0])["guard_bypassed"] == "1" else ""
        rows = [fields(s) for s in lines if s.startswith("ZACC_ROW ")]
        base = float(rows[0]["frob_rel_err"])
        for a in rows:
            name = a["method"] + (f" s={a['s']}" if a["s"] != "0" else "")
            err = float(a["frob_rel_err"])
            print(f"  phi={fields(lines[0])['phi']} {name:<8} {err:.2e} ({err / base:.2f}x oneMKL)  {float(a['max_rel_ab']):.1e}{note if a['s'] != '0' else ''}")


if __name__ == "__main__":
    root = Path(sys.argv[1] if len(sys.argv) > 1 else "results")
    for parts, report in ((["blas_core"], figure6), (["fusion_abcd"], table5), (["solvers_table8", "lu_random_pivots"], table6),
                          (["24k_3round"], order24k), (["zgemm_accuracy"], accuracy)):
        report(*[(root / f"arxiv_v1_{part}.txt").read_text() for part in parts])
