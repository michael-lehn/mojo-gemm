# The size of a pointer does not depend on its origin.
from std.sys import size_of
from blas import ImmPtrFloat64, ptr


def main():
    var x = List[Float64](unsafe_uninit_length=4)
    var p = x.unsafe_ptr()  # origin_of(x)
    var q = ptr(x)  # MutUntrackedOrigin
    var c: ImmPtrFloat64 = q  # ImmUntrackedOrigin
    print("size_of[Float64]():                 ", size_of[Float64]())
    print(
        "size_of[SIMD[DType.float64, 8]]():  ",
        size_of[SIMD[DType.float64, 8]](),
    )
    print("size_of(p), tracked origin:         ", size_of[type_of(p)]())
    print("size_of(q), MutUntracked:           ", size_of[type_of(q)]())
    print("size_of(c), ImmUntracked:           ", size_of[type_of(c)]())
    print("size_of[List[Float64]]():           ", size_of[List[Float64]]())
    print("same address:", Int(p) == Int(q) and Int(q) == Int(c))
