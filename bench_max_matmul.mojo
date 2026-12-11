# The matrix product of MAX (Modular Accelerated Xecution) on the CPU
# (central processing unit), linalg.matmul of max-core 26.7, for several
# element types: C = A B with A, B and C square (n x n), dense, row major.
# C has the element type of A and B for floating-point types and is int32
# for int8.  Reported: G operations/s from 2 n^3 (one multiply-add = 2
# operations), best of 3 samples of at least 0.2 s each.  The check
# compares 64 random elements of C with a float64 dot product of the same
# inputs (exact for int8), relative to the sum of the absolute products
# with a tolerance for the element type of C.
#
#   ./bench-max-matmul f32|f64|bf16|f16|i8 [n ...]
#
# MAX runs on all cores (float32 through Accelerate, which threads on its
# own; VECLIB_MAXIMUM_THREADS=1 restricts that).

from std.random import random_float64, random_si64, random_ui64, seed
from std.sys import argv
from std.time import perf_counter_ns

from layout import Coord, TileTensor
from layout.tile_layout import row_major
from linalg.matmul import matmul
from max.gpu.host import DeviceContext


def bench[AT: DType, CT: DType](n: Int, tol: Float64) raises:
    var ctx = DeviceContext(api="cpu")
    var a = List[Scalar[AT]](capacity=n * n)
    var b = List[Scalar[AT]](capacity=n * n)
    for _ in range(n * n):
        comptime if AT.is_integral():
            a.append(Scalar[AT](random_si64(-128, 127)))
            b.append(Scalar[AT](random_si64(-128, 127)))
        else:
            a.append(Scalar[AT](random_float64(-1, 1)))
            b.append(Scalar[AT](random_float64(-1, 1)))
    var c = List[Scalar[CT]](length=n * n, fill=0)
    var ap = a.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var bp = b.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var cp = c.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var A = TileTensor(ap, row_major(Coord(n, n)))
    var B = TileTensor(bp, row_major(Coord(n, n)))
    var C = TileTensor(cp, row_major(Coord(n, n)))

    matmul[target="cpu"](C, A, B, ctx)
    var ok = True
    for _ in range(64):
        var i = Int(random_ui64(0, UInt64(n - 1)))
        var j = Int(random_ui64(0, UInt64(n - 1)))
        var s = 0.0
        var sa = 0.0
        for l in range(n):
            var p = Float64(a[i * n + l]) * Float64(b[l * n + j])
            s += p
            sa += abs(p)
        if abs(Float64(c[i * n + j]) - s) > tol * (sa + 1.0):
            ok = False

    var best = 1e30
    for _ in range(3):
        var calls = 0
        var t = 0.0
        while t < 0.2:
            var t0 = perf_counter_ns()
            matmul[target="cpu"](C, A, B, ctx)
            t += Float64(perf_counter_ns() - t0) * 1e-9
            calls += 1
        best = min(best, t / Float64(calls))
    print(n, best, 2.0 * Float64(n) ** 3 / best * 1e-9,
          "ok" if ok else "WRONG")
    _ = a^
    _ = b^
    _ = c^


def main() raises:
    var args = argv()
    if len(args) < 2:
        print("usage: bench-max-matmul f32|f64|bf16|f16|i8 [n ...]")
        return
    var t = String(args[1])
    var sizes = List[Int]()
    for i in range(2, len(args)):
        sizes.append(Int(String(args[i])))
    if len(sizes) == 0:
        sizes = [250, 500, 1000, 2000, 4000]
    seed(1)
    print("# MAX matmul (CPU), C = A B, A and B", t, ", square, row major")
    print("# n seconds Gop/s check")
    for n in sizes:
        if t == "f32":
            bench[DType.float32, DType.float32](n, 1e-5)
        elif t == "f64":
            bench[DType.float64, DType.float64](n, 1e-13)
        elif t == "bf16":
            bench[DType.bfloat16, DType.bfloat16](n, 1e-2)
        elif t == "f16":
            bench[DType.float16, DType.float16](n, 2e-3)
        elif t == "i8":
            bench[DType.int8, DType.int32](n, 0.0)
        else:
            print("unknown type", t)
            return
