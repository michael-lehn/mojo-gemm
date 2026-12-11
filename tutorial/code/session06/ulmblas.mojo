# Low-level BLAS: pointers, lengths and strides, as in Chapter 4.

comptime ConstPtr[T: DType] = ImmPointer[Scalar[T], ImmUntrackedOrigin]
comptime MutPtr[T: DType] = MutPointer[Scalar[T], MutUntrackedOrigin]


# y <- x
def copy[T: DType](n: Int, x: ConstPtr[T], incX: Int, y: MutPtr[T], incY: Int):
    for i in range(n):
        y[unsafe_offset=i * incY] = x[unsafe_offset=i * incX]


# x^T y
def dot[
    T: DType
](n: Int, x: ConstPtr[T], incX: Int, y: ConstPtr[T], incY: Int) -> Scalar[T]:
    var s: Scalar[T] = 0
    for i in range(n):
        s += x[unsafe_offset=i * incX] * y[unsafe_offset=i * incY]
    return s
