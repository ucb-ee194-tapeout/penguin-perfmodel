#!/usr/bin/env python3
"""Generate rtl-math/tests/data/golden.txt from the Python model (npu_model).

Run from this repository's root with the Python model's virtualenv:

    <npu_model>/.venv/bin/python -B rtl-math/scripts/gen_golden.py <npu_model> \\
        > rtl-math/tests/data/golden.txt

One case per line, values in hex, vectors comma-separated:

    fma <a> <w> <partial> <out>            one systolic multiply-accumulate
    sa  <a,...> <w,...> <partial> <out>    one systolic output (a row of A, a column of W^T)
    ipt <a,...> <w,...> <partial> <out>    one inner-product-tree output
    quant <x> <scale> <out>                BF16 -> FP8, MXU (vmatpop)
    pack <x> <scale> <out>                 BF16 -> FP8, VPU (vpack)
    unpack <x> <scale> <out>               FP8 -> BF16
    add|sub|mul|min|max <a> <b> <out>
    rowsum <x,...> <out>
    colsum <x,...> <out>
    unary <op> <x> <out>                   op as rtl-math's Unary, lowercase

The first 2048 lines are actual RTL outputs (tests/rtl/arithmetic.json): fma, ipt at K = 32,
quant, and unpack at scale 127. The rest come from the model's RtlNumerics, which its own tests
check against the RTL. Random inputs rarely land where rounding is decided, so mul, fma, ipt and
rowsum also get cases whose exact result sits on a BF16 rounding midpoint or just above one:
where round-to-even and sticky bits matter.
"""

import json
import random
import sys
from fractions import Fraction
from pathlib import Path

ROOT = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from npu_model.configs.numerics import RtlNumerics as rtl  # noqa: E402
from npu_model.configs.rtl_math import fma_bits, ipt_row  # noqa: E402

UNARY = ["rcp", "exp", "exp2", "relu", "sin", "cos", "tanh", "log2", "sqrt", "square", "cube"]
# zeros, infinities, NaNs (quiet, signaling, payloads), subnormals, extremes, and around one
SPECIAL = [0x0000, 0x8000, 0x7F80, 0xFF80, 0x7FC0, 0xFFC0, 0x7F81, 0xFFFF, 0x0001, 0x807F,
           0x0080, 0x8080, 0x7F7F, 0xFF7F, 0x3F80, 0xBF80, 0x3F81, 0x4000, 0x43E0, 0x43F0]
SCALES = [0, 1, 50, 100, 120, 126, 127, 128, 134, 150, 200, 254, 255]

rng = random.Random(0)


def bf16(values):
    return torch.tensor(values, dtype=torch.uint16).view(torch.bfloat16)


def fp8(values):
    return torch.tensor(values, dtype=torch.uint8).view(torch.float8_e4m3fn)


def bits(tensor):
    return [v & 0xFFFF for v in tensor.contiguous().view(torch.int16).flatten().tolist()]


def bytes_of(tensor):
    return tensor.contiguous().view(torch.uint8).flatten().tolist()


def moderate():
    """A BF16 value near one, where sums and products round rather than overflow."""
    return rng.getrandbits(1) << 15 | rng.randint(118, 136) << 7 | rng.getrandbits(7)


def some_bf16():
    roll = rng.random()
    return rng.choice(SPECIAL) if roll < 0.05 else moderate() if roll < 0.7 else rng.getrandbits(16)


def normal_bf16(lo, hi):
    return rng.getrandbits(1) << 15 | rng.randint(lo, hi) << 7 | rng.getrandbits(7)


def normal_fp8(lo, hi):
    return rng.getrandbits(1) << 7 | rng.randint(lo, hi) << 3 | rng.getrandbits(3)


def bf16_value(x):
    """A normal BF16 encoding's exact value."""
    v = Fraction(128 | x & 127, 128) * Fraction(2) ** ((x >> 7 & 255) - 127)
    return -v if x & 0x8000 else v


def fp8_value(x):
    """A normal E4M3 encoding's exact value; the MXUs treat exponent 0 as zero."""
    if not x & 0x78:
        return Fraction(0)
    v = Fraction(8 | x & 7, 8) * Fraction(2) ** ((x >> 3 & 15) - 7)
    return -v if x & 0x80 else v


def binade(v):
    """floor(log2 |v|) for nonzero v."""
    v = abs(v)
    e = v.numerator.bit_length() - v.denominator.bit_length()
    return e - 1 if Fraction(2) ** e > v else e


def ulps(v):
    """Where |v| sits between its BF16 neighbors, in ulps from the lower; None outside normals."""
    if v == 0 or not -126 <= binade(v) <= 127:
        return None
    r = abs(v) / Fraction(2) ** (binade(v) - 7)
    return r - r.numerator // r.denominator


def near_tie(v):
    """Whether |v| sits on a BF16 rounding midpoint, or less than an eighth of an ulp above one."""
    return ulps(v) is not None and Fraction(1, 2) <= ulps(v) < Fraction(5, 8)


def just_above_tie(v):
    """Above a midpoint, but by less than the three guard bits the systolic FMA keeps."""
    return ulps(v) is not None and Fraction(1, 2) < ulps(v) < Fraction(5, 8)


def select(count, candidate, keep):
    """Up to "count" candidates that "keep" accepts."""
    found = []
    for _ in range(2000 * count):
        case = candidate()
        if keep(case):
            found.append(case)
            if len(found) == count:
                break
    return found


def ties(count, candidate, value):
    """Up to "count" candidates whose exact value is near_tie."""
    return select(count, candidate, lambda case: near_tie(value(case)))


def h(values):
    return ",".join(f"{v:x}" for v in values)


def emit(*fields):
    print(" ".join(f if isinstance(f, str) else f"{f:x}" for f in fields))


def main():
    for case in json.loads((ROOT / "tests/rtl/arithmetic.json").read_text()):
        a, w, partial = case["a"], case["w"], case["partial"]
        emit("fma", a[0], w[0], partial, case["fma"])
        emit("ipt", h(a), h(w), partial, case["ipt"])
        emit("quant", partial, case["scale"], case["quant"])
        emit("unpack", a[0], 127, case["dequant"])

    for _ in range(500):
        a, w, partial = rng.getrandbits(8), rng.getrandbits(8), some_bf16()
        emit("fma", a, w, partial, fma_bits(a, w, partial))

    # an addend within a few binades of the product, so the alignment keeps some of its bits
    def fma_case():
        a, w = normal_fp8(1, 14), normal_fp8(1, 14)
        exp = (a >> 3 & 15) + (w >> 3 & 15) + 113 + rng.randint(-6, 6)
        return a, w, normal_bf16(exp, exp)
    fma_value = lambda c: fp8_value(c[0]) * fp8_value(c[1]) + bf16_value(c[2])  # noqa: E731
    for a, w, partial in ties(300, fma_case, fma_value):
        emit("fma", a, w, partial, fma_bits(a, w, partial))

    # the addend's low bits shift out and jam into the lowest bit; a sum that carries into the next
    # binade shifts that bit out too, into the sticky bit, which is then all that rounds the
    # result up. Same signs, so the terms add
    def carry_fma_case():
        a, w = normal_fp8(1, 14), normal_fp8(1, 14)
        exp = (a >> 3 & 15) + (w >> 3 & 15) + 113 + rng.choice([-1, 1]) * rng.randint(1, 3)
        return a, w, normal_bf16(exp, exp) & 0x7FFF | ((a ^ w) & 0x80) << 8

    def carries_just_above_tie(case):
        terms = fp8_value(case[0]) * fp8_value(case[1]), bf16_value(case[2])
        return just_above_tie(sum(terms)) and binade(sum(terms)) > max(map(binade, terms))
    for a, w, partial in select(100, carry_fma_case, carries_just_above_tie):
        emit("fma", a, w, partial, fma_bits(a, w, partial))

    # a few similar products and a similar partial sum: few enough bits to tie
    def ipt_case():
        a, w = [0] * 32, [0] * 32
        for i in rng.sample(range(32), rng.randint(1, 4)):
            a[i], w[i] = normal_fp8(6, 9), normal_fp8(6, 9)
        return a, w, normal_bf16(125, 130) if rng.random() < 0.7 else 0
    def ipt_value(case):
        a, w, partial = case
        products = sum(fp8_value(x) * fp8_value(y) for x, y in zip(a, w))
        return products + (bf16_value(partial) if partial else 0)
    for a, w, partial in ties(150, ipt_case, ipt_value):
        out = bits(ipt_row(fp8(a), fp8([w]), bf16([partial])))[0]
        emit("ipt", h(a), h(w), partial, out)

    # both MXUs over whole small matmuls, as the model runs them: c + a @ b, b = W^T
    for k in (16, 32):
        for _ in range(4):
            a = [[rng.getrandbits(8) for _ in range(k)] for _ in range(4)]
            w = [[rng.getrandbits(8) for _ in range(k)] for _ in range(4)]
            c = [[some_bf16() if rng.random() < 0.8 else 0 for _ in range(4)] for _ in range(4)]
            for tag, matmul in (("sa", rtl.systolic_matmul), ("ipt", rtl.inner_product_matmul)):
                out = bits(matmul(fp8(a), fp8(w).T, bf16(c)))
                for r in range(4):
                    for col in range(4):
                        emit(tag, h(a[r]), h(w[col]), c[r][col], out[4 * r + col])

    xs = SPECIAL + [some_bf16() for _ in range(60)]
    for scale in SCALES:
        for tag, convert in (("pack", rtl.to_fp8), ("quant", rtl.acc_to_fp8)):
            for x, y in zip(xs, bytes_of(convert(bf16(xs), scale))):
                emit(tag, x, scale, y)
        for x, y in zip(range(256), bits(rtl.from_fp8(fp8(list(range(256))), scale))):
            emit("unpack", x, scale, y)

    pairs = [(a, b) for a in SPECIAL for b in SPECIAL]
    pairs += [(some_bf16(), some_bf16()) for _ in range(400)]
    product = lambda c: bf16_value(c[0]) * bf16_value(c[1])  # noqa: E731
    pairs += ties(150, lambda: (normal_bf16(110, 140), normal_bf16(110, 140)), product)
    a, b = bf16([p[0] for p in pairs]), bf16([p[1] for p in pairs])
    ops = [("add", rtl.add), ("sub", rtl.sub), ("mul", rtl.mul), ("min", rtl.minimum),
           ("max", rtl.maximum)]
    for tag, op in ops:
        for (x, y), z in zip(pairs, bits(op(a, b))):
            emit(tag, x, y, z)

    for width in (16, 32):
        rows = [[moderate() for _ in range(width)] for _ in range(100)]
        rows += [[some_bf16() for _ in range(width)] for _ in range(20)]

        def sparse_row(width=width):
            row = [0] * width
            for i in rng.sample(range(width), rng.randint(2, 5)):
                row[i] = normal_bf16(125, 129)
            return row
        rows += ties(60, sparse_row, lambda row: sum(bf16_value(x) for x in row if x))

        # two values on a BF16 midpoint and many tiny ones: whether the tiny ones survive FP32
        # depends on the order they're added in, and they decide the tie
        def tie_and_dust(width=width):
            # dust under half an FP32 ulp at 1, and a positive value in [1, 2) with an even
            # fraction plus 2^-8 (0x3b80): a midpoint
            row = [normal_bf16(100, 102) & 0x7FFF for _ in range(width)]
            i, j = rng.sample(range(width), 2)
            row[i], row[j] = normal_bf16(127, 127) & 0x7FFE, 0x3B80
            return row

        def in_order(row):
            values = bf16(row).float()
            total = values[0]
            for x in values[1:]:
                total = total + x
            return bits(total.to(torch.bfloat16))[0]
        rows += select(20, tie_and_dust, lambda row: bits(rtl.row_sum(bf16([row])))[0]
                       != in_order(row))
        for row, out in zip(rows, bits(rtl.row_sum(bf16(rows)))):
            emit("rowsum", h(row), out)
    for depth in (32, 64):
        columns = [[moderate() for _ in range(depth)] for _ in range(60)]
        columns += [[some_bf16() for _ in range(depth)] for _ in range(10)]
        for column, out in zip(columns, bits(rtl.column_sum(bf16(columns).T))):
            emit("colsum", h(column), out)

    xs = SPECIAL + [rng.getrandbits(16) for _ in range(40)] + [moderate() for _ in range(40)]
    for op in UNARY:
        for x, y in zip(xs, bits(rtl.unary(op, bf16(xs)))):
            emit("unary", op, x, y)


if __name__ == "__main__":
    main()
