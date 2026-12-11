# Benchmark of gemm_bf16 (gemm_bf16.mojo, one thread, SME2) against the
# bfloat16 matmul of MAX (Modular Accelerated Xecution, linalg.matmul of
# max-core 26.7, CPU, all cores): C = A B with A, B and C in bfloat16,
# square (n x n), row major.  G operations/s from 2 n^3, best of 3 samples
# of at least 0.2 s.  Both results are checked against a float64 product
# of the same inputs (64 random elements).
#
#   ./bench-bf16 [n ...]          (default 128 250 500 1000 2000 4000)

from std.random import random_float64, random_ui64, seed
from std.sys import argv
from std.time import perf_counter_ns

from layout import Coord, TileTensor
from layout.tile_layout import row_major
from linalg.matmul import matmul
from max.gpu.host import DeviceContext

from gemm_bf16 import Workspace, gemm_bf16


def check(n: Int, A: List[BFloat16], B: List[BFloat16],
          C: List[BFloat16]) -> Bool:
    for _ in range(64):
        var i = Int(random_ui64(0, UInt64(n - 1)))
        var j = Int(random_ui64(0, UInt64(n - 1)))
        var s = 0.0
        var sa = 0.0
        for l in range(n):
            var p = Float64(A[i * n + l]) * Float64(B[l * n + j])
            s += p
            sa += abs(p)
        if abs(Float64(C[i * n + j]) - s) > 2.0 ** -7 * abs(s) + 1e-5 * sa:
            return False
    return True


def main() raises:
    var args = argv()
    var sizes = List[Int]()
    for i in range(1, len(args)):
        sizes.append(Int(String(args[i])))
    if len(sizes) == 0:
        sizes = [128, 250, 500, 1000, 2000, 4000]
    seed(1)
    var ctx = DeviceContext(api="cpu")
    var ws = Workspace()
    print("# C = A B, bfloat16, square, row major; G operations/s")
    print("# n  gemm_bf16 (SME2, 1 thread)  MAX matmul (all cores)")
    for n in sizes:
        var A = List[BFloat16](length=n * n, fill=0)
        var B = List[BFloat16](length=n * n, fill=0)
        var C = List[BFloat16](length=n * n, fill=0)
        for i in range(n * n):
            A[i] = BFloat16(random_float64(-1, 1))
            B[i] = BFloat16(random_float64(-1, 1))
        var Ap = A.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()
        var Bp = B.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()
        var Cp = C.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()
        var At = TileTensor(Ap, row_major(Coord(n, n)))
        var Bt = TileTensor(Bp, row_major(Coord(n, n)))
        var Ct = TileTensor(Cp, row_major(Coord(n, n)))
        var gops = List[Float64]()
        var oks = List[Bool]()
        for impl in range(2):
            if impl == 0:
                gemm_bf16(n, n, n, 1.0, Ap, n, 1, Bp, n, 1, 0.0, Cp, n, 1, ws)
            else:
                matmul[target="cpu"](Ct, At, Bt, ctx)
            oks.append(check(n, A, B, C))
            var best = 1e30
            for _ in range(3):
                var calls = 0
                var t = 0.0
                while t < 0.2:
                    var t0 = perf_counter_ns()
                    if impl == 0:
                        gemm_bf16(n, n, n, 1.0, Ap, n, 1, Bp, n, 1, 0.0, Cp,
                                  n, 1, ws)
                    else:
                        matmul[target="cpu"](Ct, At, Bt, ctx)
                    t += Float64(perf_counter_ns() - t0) * 1e-9
                    calls += 1
                best = min(best, t / Float64(calls))
            gops.append(2.0 * Float64(n) ** 3 / best * 1e-9)
        print(n, Int(gops[0]), "ok" if oks[0] else "WRONG", " ", Int(gops[1]),
              "ok" if oks[1] else "WRONG")
        _ = A^
        _ = B^
        _ = C^
