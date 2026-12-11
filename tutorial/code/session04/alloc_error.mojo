# Forgetting dealloc.

from std.memory.alloc import alloc, Layout


def main():
    var a = alloc(Layout[Float64](count=5))
    var p = a.unsafe_ptr()
    p[] = 1.0
    print(p[])
