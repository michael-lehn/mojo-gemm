# Memory without a List: alloc and dealloc.

from std.memory.alloc import alloc, dealloc, Layout


def main():
    var n = 5
    var a = alloc(Layout[Float64](count=n))
    var p = a.unsafe_ptr()
    for i in range(n):
        p[unsafe_offset=i] = Float64(i)
    for i in range(n):
        print(p[unsafe_offset=i], end=" ")
    print()
    dealloc(a^)
