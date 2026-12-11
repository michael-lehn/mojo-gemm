# Time for x^T y with vectors stored in a List[Float64].
#
#   mojo build dot_bench.mojo && ./dot_bench
#   mojo build -D ASSERT=none dot_bench.mojo && ./dot_bench

from std.time import perf_counter_ns


def dot(x: List[Float64], y: List[Float64]) -> Float64:
    var s = 0.0
    for i in range(len(x)):
        s += x[i] * y[i]
    return s


def main():
    var n = 1000
    var runs = 1000000
    var x = List[Float64](length=n, fill=1.0)
    var y = List[Float64](length=n, fill=0.5)

    var s = 0.0
    var t0 = perf_counter_ns()
    for _ in range(runs):
        s += dot(x, y)
    var t1 = perf_counter_ns()

    var seconds = Float64(t1 - t0) / 1e9
    print("n =", n, " runs =", runs, " result =", s)
    print("time per dot:", Float64(t1 - t0) / Float64(runs), "ns")
    print("GFLOPS:      ", 2.0 * Float64(n) * Float64(runs) / seconds / 1e9)
