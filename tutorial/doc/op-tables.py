#!/usr/bin/env python3
# Determines the result types of the arithmetic operators for all
# combinations of literal and machine operand types, by compiling one small
# program per combination, and writes the tables of the document:
#
#   doc/out/optable-arith.tex   + - * (checked to be the same for all three)
#   doc/out/optable-other.tex   / // % ** where they differ from +
#
# The type of an expression is read from the error message of
#     var zz: Bool = <expression>
# and a second program that prints the expression shows whether it can be
# instantiated.  Run it in the pixi environment:
#
#   cd tutorial && pixi run python3 doc/op-tables.py

import itertools
import os
import re
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor

TYPES = ["IntLiteral", "FloatLiteral", "Int", "Float64", "Float32"]
LEFT = {"IntLiteral": "(-7)", "FloatLiteral": "(-7.0)", "Int": "a_i",
        "Float64": "a_f", "Float32": "a_s"}
RIGHT = {"IntLiteral": "2", "FloatLiteral": "2.0", "Int": "b_i",
         "Float64": "b_f", "Float32": "b_s"}
OPS = ["+", "-", "*", "/", "//", "%", "**"]
DECL = """    var a_i = -7
    var b_i = 2
    var a_f: Float64 = -7.0
    var b_f: Float64 = 2.0
    var a_s: Float32 = -7.0
    var b_s: Float32 = 2.0
    _ = a_i, b_i, a_f, b_f, a_s, b_s
"""

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "doc", "out")


def mojo(path):
    r = subprocess.run(["mojo", "run", path], capture_output=True, text=True)
    return r.stdout + r.stderr


def classify(work, left, op, right):
    """'T' (the result type), 'constraint: msg' or 'type error'."""
    expr = f"{LEFT[left]} {op} {RIGHT[right]}"
    base = os.path.join(work, f"{TYPES.index(left)}_{OPS.index(op)}_"
                              f"{TYPES.index(right)}")
    with open(base + "_ty.mojo", "w") as f:
        f.write(f"def main():\n{DECL}    var zz: Bool = {expr}\n")
    with open(base + "_val.mojo", "w") as f:
        f.write(f"def main():\n{DECL}    print({expr})\n")
    ty = mojo(base + "_ty.mojo")
    m = re.search(r"cannot implicitly convert '([^']*)' value to 'Bool'", ty)
    if not m:
        return "type error"
    t = re.sub(r"\[.*\]", "", m.group(1))
    val = mojo(base + "_val.mojo")
    c = re.search(r"constraint failed: (.*)", val)
    if c:
        return "constraint: " + c.group(1).strip()
    if "error:" in val:
        return "error: " + val.strip().splitlines()[0]
    return t


def cell(r):
    if r == "type error":
        return r"\emph{no}$^2$"
    if r.startswith("constraint"):
        return r"\emph{no}$^1$"
    return r"\origtexttt{" + r + "}"


def main():
    combos = list(itertools.product(TYPES, OPS, TYPES))
    with tempfile.TemporaryDirectory() as work, ThreadPoolExecutor(8) as ex:
        res = dict(zip(combos, ex.map(lambda c: classify(work, *c), combos)))
    for k, r in res.items():
        if r.startswith("error:"):
            raise SystemExit(f"unexpected result for {k}: {r}")
    for op in "-*":
        for l, r in itertools.product(TYPES, TYPES):
            if res[(l, op, r)] != res[(l, "+", r)]:
                raise SystemExit(f"{l} {op} {r} differs from +")

    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "optable-arith.tex"), "w") as f:
        f.write(r"\begin{tabular}{l" + "l" * len(TYPES) + "}\n\\toprule\n")
        f.write("left $\\backslash$ right & "
                + " & ".join(cell(t) for t in TYPES) + r" \\" + "\n\\midrule\n")
        for l in TYPES:
            f.write(cell(l) + " & "
                    + " & ".join(cell(res[(l, "+", r)]) for r in TYPES)
                    + r" \\" + "\n")
        f.write("\\bottomrule\n\\end{tabular}\n")

    with open(os.path.join(OUT, "optable-other.tex"), "w") as f:
        f.write("\\begin{tabular}{lllp{4.6cm}}\n\\toprule\n"
                "expression & with \\texttt{+} & result & message \\\\\n\\midrule\n")
        for op in ["/", "//", "%", "**"]:
            for l, r in itertools.product(TYPES, TYPES):
                new, old = res[(l, op, r)], res[(l, "+", r)]
                if cell(new) == cell(old):
                    continue
                msg = new.split(": ", 1)[1] if new.startswith("constraint") else ""
                f.write(" & ".join([
                    r"\origtexttt{" + f"{l} {op} {r}".replace("%", "\\%") + "}",
                    cell(old), cell(new), r"\footnotesize " + msg])
                    + r" \\" + "\n")
        f.write("\\bottomrule\n\\end{tabular}\n")


if __name__ == "__main__":
    main()
