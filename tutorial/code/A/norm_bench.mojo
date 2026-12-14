# Time per element of norm(), hypot and fp.cabs on SIMD vectors.

import fp
from std.benchmark import black_box
from std.complex import ComplexSIMD
from std.math import hypot
from std.random import random_float64
from std.time import perf_counter_ns

comptime V = 8
comptime N = 1024
comptime REP = 100000


def main():
    var re = List[Float64](unsafe_uninit_length=N)
    var im = List[Float64](unsafe_uninit_length=N)
    for i in range(N):
        re[i] = random_float64(-1, 1)
        im[i] = random_float64(-1, 1)
    var pr = re.unsafe_ptr()
    var pi = im.unsafe_ptr()
    # the first round only warms up the core
    for variant in range(6):
        var s = SIMD[DType.float64, V](0)
        var t0 = perf_counter_ns()
        for _ in range(REP):
            var qr = black_box(pr)
            var qi = black_box(pi)
            for i in range(0, N, V):
                var z = ComplexSIMD[DType.float64, V](
                    qr.unsafe_load[width=V](i), qi.unsafe_load[width=V](i)
                )
                if variant % 3 == 0:
                    s += z.norm()
                elif variant % 3 == 1:
                    s += hypot(z.re, z.im)
                else:
                    s += fp.cabs(z)
        var t1 = perf_counter_ns()
        var ns = Float64(t1 - t0) / Float64(REP * N)
        if variant >= 3:
            var name = ["norm()  ", "hypot   ", "fp.cabs "][variant - 3]
            print(name, round(ns, 2), "ns per element, sum", s.reduce_add())
