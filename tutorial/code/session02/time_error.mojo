# Converting a time difference to seconds without Float64(...).

from std.time import perf_counter_ns


def main():
    var t0 = perf_counter_ns()
    var t1 = perf_counter_ns()
    print("time:", (t1 - t0) / 1e9, "s")
