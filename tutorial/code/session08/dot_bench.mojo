# Three versions of x^T y for unit strides, and their time.  black_box
# hides the pointer from the optimizer, so that the call cannot be moved
# out of the loop: the inputs do not change between the runs.
#
#   mojo build dot_bench.mojo && ./dot_bench

from std.benchmark import black_box
from std.time import perf_counter_ns
from ulmblas import ImmDataPtr, V


# one accumulator: each addition waits for the previous one
@no_inline
def dot1(
    n: Int, x: ImmDataPtr[DType.float64], y: ImmDataPtr[DType.float64]
) -> Float64:
    var s = 0.0
    for i in range(n):
        s += x[unsafe_offset=i] * y[unsafe_offset=i]
    return s


# four accumulators: four independent chains of additions
@no_inline
def dot4(
    n: Int, x: ImmDataPtr[DType.float64], y: ImmDataPtr[DType.float64]
) -> Float64:
    var s0 = 0.0
    var s1 = 0.0
    var s2 = 0.0
    var s3 = 0.0
    var i = 0
    while i + 4 <= n:
        s0 += x[unsafe_offset=i] * y[unsafe_offset=i]
        s1 += x[unsafe_offset=i + 1] * y[unsafe_offset=i + 1]
        s2 += x[unsafe_offset=i + 2] * y[unsafe_offset=i + 2]
        s3 += x[unsafe_offset=i + 3] * y[unsafe_offset=i + 3]
        i += 4
    var s = (s0 + s1) + (s2 + s3)
    while i < n:
        s += x[unsafe_offset=i] * y[unsafe_offset=i]
        i += 1
    return s


# two accumulators, each a SIMD vector of V elements
@no_inline
def dot_simd(
    n: Int, x: ImmDataPtr[DType.float64], y: ImmDataPtr[DType.float64]
) -> Float64:
    var s0 = SIMD[DType.float64, V](0)
    var s1 = SIMD[DType.float64, V](0)
    var i = 0
    while i + 2 * V <= n:
        s0 += x.unsafe_load[width=V](i) * y.unsafe_load[width=V](i)
        s1 += x.unsafe_load[width=V](i + V) * y.unsafe_load[width=V](i + V)
        i += 2 * V
    var s = (s0 + s1).reduce_add()
    while i < n:
        s += x[unsafe_offset=i] * y[unsafe_offset=i]
        i += 1
    return s


def report(name: String, n: Int, runs: Int, s: Float64, t0: Int, t1: Int):
    var seconds = Float64(t1 - t0) / 1e9
    var gflops = 2.0 * Float64(n) * Float64(runs) / seconds / 1e9
    print(name, " result =", s, " GFLOPS =", gflops)


def main():
    var n = 1000
    var runs = 1000000
    var x = List[Float64](length=n, fill=1.0)
    var y = List[Float64](length=n, fill=0.5)
    var px = x.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()
    var py = y.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()

    var s = 0.0
    var t0 = perf_counter_ns()
    for _ in range(runs):
        s += dot1(n, black_box(px), py)
    report("dot1    ", n, runs, s, t0, perf_counter_ns())

    s = 0.0
    t0 = perf_counter_ns()
    for _ in range(runs):
        s += dot4(n, black_box(px), py)
    report("dot4    ", n, runs, s, t0, perf_counter_ns())

    s = 0.0
    t0 = perf_counter_ns()
    for _ in range(runs):
        s += dot_simd(n, black_box(px), py)
    report("dot_simd", n, runs, s, t0, perf_counter_ns())
    _ = x
    _ = y
