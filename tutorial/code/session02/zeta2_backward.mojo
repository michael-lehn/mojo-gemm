# Partial sums of sum_{k=1}^infty 1/k^2 = pi^2/6, summed backwards
# (smallest terms first).
#
#   mojo run zeta2_backward.mojo N

from std.math import pi
from std.sys import argv
from std.time import perf_counter_ns


def zeta2(n: Int) -> Float64:
    var s = 0.0
    for k in range(n, 0, -1):
        var x = Float64(k)
        s += 1.0 / (x * x)
    return s


def main() raises:
    var args = argv()
    if len(args) != 2:
        print("usage:", args[0], "N")
        return
    var n = Int(args[1])

    var t0 = perf_counter_ns()
    var s = zeta2(n)
    var t1 = perf_counter_ns()

    var exact = pi * pi / 6
    print("n =", n)
    print("  partial sum:", s)
    print("  pi^2/6:     ", exact)
    print("  error:      ", exact - s)
    print("  time:       ", Float64(t1 - t0) / 1e9, "s")
