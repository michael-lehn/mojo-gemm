# Our own Scalar and Float64, defined as in the standard library.

# the first parameter of SIMD stays open, the second is 1
comptime MyScalar = SIMD[_, 1]

# the same, with a named parameter: template <DType dt> using ...
comptime MyScalar2[dt: DType] = SIMD[dt, 1]

comptime MyFloat64 = MyScalar[DType.float64]


# Scalar with an open parameter: generic in the element type
def describe(x: Scalar):
    print(x.dtype, x)


def main():
    var a: MyFloat64 = 1.5
    var b: MyScalar2[DType.float32] = 2.5
    var c: Scalar[DType.int8] = 3
    describe(a)
    describe(b)
    describe(c)
    print(MyFloat64 == Float64)  # types are compile-time values
