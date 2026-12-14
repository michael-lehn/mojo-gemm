# How complex numbers are stored.

from std.complex import ComplexFloat64, ComplexSIMD
from std.sys import size_of


def main():
    print("size of ComplexFloat64:", size_of[ComplexFloat64](), "bytes")

    # a list of complex numbers, seen as a list of Float64
    var z: List[ComplexFloat64] = [
        ComplexFloat64(1, 2),
        ComplexFloat64(3, 4),
        ComplexFloat64(5, 6),
    ]
    var p = z.unsafe_ptr().unsafe_bitcast[Float64]()
    for i in range(6):
        print(p[unsafe_offset=i], end=" ")
    print()

    # a SIMD vector of two complex numbers: (1 + 3i, 2 + 4i)
    var v = ComplexSIMD[DType.float64, 2](
        SIMD[DType.float64, 2](1, 2), SIMD[DType.float64, 2](3, 4)
    )
    var q = Pointer(to=v).unsafe_bitcast[Float64]()
    for i in range(4):
        print(q[unsafe_offset=i], end=" ")
    print()

    # from the interleaved order to real and imaginary parts
    var r = SIMD[DType.float64, 4](1, 2, 3, 4).deinterleave()
    print("real parts:", r[0], " imaginary parts:", r[1])
    _ = z
