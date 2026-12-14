# ldexp of the standard library against scalbn of the module fp.

import fp
from std.math import ldexp


def check(x: Float64, n: Int32):
    print(
        "x =", x, " n =", n, " ldexp:", ldexp(x, n), " scalbn:", fp.scalbn(x, n)
    )


def main():
    check(1.0, -1022)  # 2^-1022, the smallest normal number
    check(1.0, -1023)
    check(1.0, -1030)
    check(1.0, -1074)
    check(4e-320, 1060)
    check(1.5, 1023)
    check(1.0, 1024)
