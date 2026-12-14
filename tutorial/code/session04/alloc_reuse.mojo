# alloc does not initialize: fresh memory from the operating system is
# zero, memory that was used before contains what was left there.

from std.memory.alloc import alloc, dealloc, Layout

comptime PtrFloat64 = MutPointer[Float64, MutUntrackedOrigin]


def show(name: String, p: PtrFloat64, n: Int):
    print(name, end="")
    for i in range(n):
        print(" ", p[unsafe_offset=i], end="")
    print()


def main():
    var a = alloc(Layout[Float64](count=6))
    var p = a.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()
    show("fresh: ", p, 6)
    for i in range(6):
        p[unsafe_offset=i] = Float64(i + 1)
    dealloc(a^)

    var b = alloc(Layout[Float64](count=6))
    var q = b.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()
    show("reused:", q, 6)
    dealloc(b^)
