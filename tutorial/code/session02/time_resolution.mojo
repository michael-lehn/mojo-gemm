# The smallest step of two clocks: perf_counter_ns from the standard
# library and the clock CLOCK_UPTIME_RAW of macOS.

from std.ffi import external_call
from std.time import perf_counter_ns

comptime CLOCK_UPTIME_RAW = UInt32(8)


def uptime_ns() -> UInt64:
    return external_call["clock_gettime_nsec_np", UInt64](CLOCK_UPTIME_RAW)


def main():
    var smallest = 1000000000
    var prev = perf_counter_ns()
    for _ in range(1000000):
        var t = perf_counter_ns()
        if t != prev and t - prev < smallest:
            smallest = t - prev
        prev = t
    print("perf_counter_ns: smallest step", smallest, "ns")

    var smallest_raw = UInt64(1000000000)
    var prev_raw = uptime_ns()
    for _ in range(1000000):
        var t = uptime_ns()
        if t != prev_raw and t - prev_raw < smallest_raw:
            smallest_raw = t - prev_raw
        prev_raw = t
    print("uptime_ns:       smallest step", smallest_raw, "ns")
