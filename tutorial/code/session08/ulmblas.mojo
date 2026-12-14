# Low-level BLAS Level 1: pointers, lengths and strides, as in Chapter 4.
# Element i of a vector x is x[unsafe_offset=i * incX].  Every function
# exists for real and for complex elements, with the names of ulmBLAS:
#
#   axpy   y <- y + alpha x         acxpy  y <- y + alpha conj(x)
#   dotu   x^T y                    dotc   conj(x)^T y
#
# For real elements, conj(x) = x: acxpy is axpy, dotc and dotu are dot.

from std.complex import ComplexScalar
from std.math import sqrt

comptime ImmDataPtr[T: DType] = ImmPointer[Scalar[T], ImmUntrackedOrigin]
comptime DataPtr[T: DType] = MutPointer[Scalar[T], MutUntrackedOrigin]
comptime ImmComplexDataPtr[T: DType] = ImmPointer[
    ComplexScalar[T], ImmUntrackedOrigin
]
comptime ComplexDataPtr[T: DType] = MutPointer[
    ComplexScalar[T], MutUntrackedOrigin
]

# number of elements in one SIMD vector of the unit-stride paths
comptime V = 8


# x <-> y
def swap[T: DType](n: Int, x: DataPtr[T], incX: Int, y: DataPtr[T], incY: Int):
    for i in range(n):
        var t = x[unsafe_offset=i * incX]
        x[unsafe_offset=i * incX] = y[unsafe_offset=i * incY]
        y[unsafe_offset=i * incY] = t


# x <- alpha x.  For alpha = 0, x is overwritten with zeros and not read.
def scal[T: DType](n: Int, alpha: Scalar[T], x: DataPtr[T], incX: Int):
    if alpha == 0:
        for i in range(n):
            x[unsafe_offset=i * incX] = 0
    else:
        for i in range(n):
            x[unsafe_offset=i * incX] *= alpha


# y <- x
def copy[
    T: DType
](n: Int, x: ImmDataPtr[T], incX: Int, y: DataPtr[T], incY: Int):
    for i in range(n):
        y[unsafe_offset=i * incY] = x[unsafe_offset=i * incX]


# y <- conj(x) if conjX, else y <- x
def copy[
    T: DType
](n: Int, conjX: Bool, x: ImmDataPtr[T], incX: Int, y: DataPtr[T], incY: Int):
    copy(n, x, incX, y, incY)


# y <- y + alpha x
def axpy[
    T: DType
](
    n: Int,
    alpha: Scalar[T],
    x: ImmDataPtr[T],
    incX: Int,
    y: DataPtr[T],
    incY: Int,
):
    if alpha == 0:
        return
    for i in range(n):
        y[unsafe_offset=i * incY] += alpha * x[unsafe_offset=i * incX]


# y <- y + alpha conj(x)
def acxpy[
    T: DType
](
    n: Int,
    alpha: Scalar[T],
    x: ImmDataPtr[T],
    incX: Int,
    y: DataPtr[T],
    incY: Int,
):
    axpy(n, alpha, x, incX, y, incY)


# x^T y: for unit strides with SIMD vectors and two accumulators
def dot[
    T: DType
](n: Int, x: ImmDataPtr[T], incX: Int, y: ImmDataPtr[T], incY: Int) -> Scalar[
    T
]:
    if incX == 1 and incY == 1:
        var s0 = SIMD[T, V](0)
        var s1 = SIMD[T, V](0)
        var i = 0
        while i + 2 * V <= n:
            s0 += x.unsafe_load[width=V](i) * y.unsafe_load[width=V](i)
            s1 += x.unsafe_load[width=V](i + V) * y.unsafe_load[width=V](i + V)
            i += 2 * V
        var s = (s0 + s1).reduce_add()
        while i < n:
            s += x[unsafe_offset=i] * y[unsafe_offset=i]
            i += 1
        return s
    var s: Scalar[T] = 0
    for i in range(n):
        s += x[unsafe_offset=i * incX] * y[unsafe_offset=i * incY]
    return s


# x^T y and conj(x)^T y
def dotu[
    T: DType
](n: Int, x: ImmDataPtr[T], incX: Int, y: ImmDataPtr[T], incY: Int) -> Scalar[
    T
]:
    return dot(n, x, incX, y, incY)


def dotc[
    T: DType
](n: Int, x: ImmDataPtr[T], incX: Int, y: ImmDataPtr[T], incY: Int) -> Scalar[
    T
]:
    return dot(n, x, incX, y, incY)


# |x_0| + ... + |x_{n-1}|
def asum[
    T: DType
](n: Int, x: ImmDataPtr[T], incX: Int) -> Scalar[T] where T.is_floating_point():
    var s: Scalar[T] = 0
    for i in range(n):
        s += abs(x[unsafe_offset=i * incX])
    return s


# sqrt(x^T x), without overflow or underflow in the squares: with
# scale = max |x_i| so far, ssq * scale^2 is the sum of squares so far
def nrm2[
    T: DType
](n: Int, x: ImmDataPtr[T], incX: Int) -> Scalar[T] where T.is_floating_point():
    var scale: Scalar[T] = 0
    var ssq: Scalar[T] = 1
    for i in range(n):
        _add_square(abs(x[unsafe_offset=i * incX]), scale, ssq)
    return scale * sqrt(ssq)


# adds a^2 to the sum of squares scale^2 ssq, for a >= 0
def _add_square[
    T: DType
](a: Scalar[T], mut scale: Scalar[T], mut ssq: Scalar[T]):
    if a == 0:
        return
    if scale < a:
        ssq = 1 + ssq * (scale / a) * (scale / a)
        scale = a
    else:
        ssq += (a / scale) * (a / scale)


# the index of the first element with the largest absolute value, -1 for
# n = 0
def iamax[T: DType](n: Int, x: ImmDataPtr[T], incX: Int) -> Int:
    if n == 0:
        return -1
    var imax = 0
    var amax = abs(x[unsafe_offset=0])
    for i in range(1, n):
        var a = abs(x[unsafe_offset=i * incX])
        if a > amax:
            imax = i
            amax = a
    return imax


# ===--- complex elements -------------------------------------------------=== #


# |Re z| + |Im z|: the absolute value that asum and iamax use in BLAS
def _abs1[T: DType](z: ComplexScalar[T]) -> Scalar[T]:
    return abs(z.re) + abs(z.im)


# x <-> y
def swap[
    T: DType
](n: Int, x: ComplexDataPtr[T], incX: Int, y: ComplexDataPtr[T], incY: Int):
    for i in range(n):
        var t = x[unsafe_offset=i * incX]
        x[unsafe_offset=i * incX] = y[unsafe_offset=i * incY]
        y[unsafe_offset=i * incY] = t


# x <- alpha x.  For alpha = 0, x is overwritten with zeros and not read.
def scal[
    T: DType
](n: Int, alpha: ComplexScalar[T], x: ComplexDataPtr[T], incX: Int):
    if alpha == ComplexScalar[T](0, 0):
        for i in range(n):
            x[unsafe_offset=i * incX] = ComplexScalar[T](0, 0)
    else:
        for i in range(n):
            x[unsafe_offset=i * incX] = alpha * x[unsafe_offset=i * incX]


# x <- alpha x with a real alpha (zdscal in BLAS)
def scal[T: DType](n: Int, alpha: Scalar[T], x: ComplexDataPtr[T], incX: Int):
    if alpha == 0:
        for i in range(n):
            x[unsafe_offset=i * incX] = ComplexScalar[T](0, 0)
    else:
        for i in range(n):
            x[unsafe_offset=i * incX] = alpha * x[unsafe_offset=i * incX]


# y <- x
def copy[
    T: DType
](n: Int, x: ImmComplexDataPtr[T], incX: Int, y: ComplexDataPtr[T], incY: Int,):
    for i in range(n):
        y[unsafe_offset=i * incY] = x[unsafe_offset=i * incX]


# y <- conj(x) if conjX, else y <- x
def copy[
    T: DType
](
    n: Int,
    conjX: Bool,
    x: ImmComplexDataPtr[T],
    incX: Int,
    y: ComplexDataPtr[T],
    incY: Int,
):
    if not conjX:
        copy(n, x, incX, y, incY)
        return
    for i in range(n):
        y[unsafe_offset=i * incY] = x[unsafe_offset=i * incX].conj()


# y <- y + alpha x
def axpy[
    T: DType
](
    n: Int,
    alpha: ComplexScalar[T],
    x: ImmComplexDataPtr[T],
    incX: Int,
    y: ComplexDataPtr[T],
    incY: Int,
):
    if alpha == ComplexScalar[T](0, 0):
        return
    for i in range(n):
        var yi = y[unsafe_offset=i * incY]
        y[unsafe_offset=i * incY] = yi + alpha * x[unsafe_offset=i * incX]


# y <- y + alpha conj(x)
def acxpy[
    T: DType
](
    n: Int,
    alpha: ComplexScalar[T],
    x: ImmComplexDataPtr[T],
    incX: Int,
    y: ComplexDataPtr[T],
    incY: Int,
):
    if alpha == ComplexScalar[T](0, 0):
        return
    for i in range(n):
        var xi = x[unsafe_offset=i * incX].conj()
        var yi = y[unsafe_offset=i * incY]
        y[unsafe_offset=i * incY] = yi + alpha * xi


# x^T y
def dotu[
    T: DType
](
    n: Int,
    x: ImmComplexDataPtr[T],
    incX: Int,
    y: ImmComplexDataPtr[T],
    incY: Int,
) -> ComplexScalar[T]:
    var s = ComplexScalar[T](0, 0)
    for i in range(n):
        s = s + x[unsafe_offset=i * incX] * y[unsafe_offset=i * incY]
    return s


# conj(x)^T y
def dotc[
    T: DType
](
    n: Int,
    x: ImmComplexDataPtr[T],
    incX: Int,
    y: ImmComplexDataPtr[T],
    incY: Int,
) -> ComplexScalar[T]:
    var s = ComplexScalar[T](0, 0)
    for i in range(n):
        s = s + x[unsafe_offset=i * incX].conj() * y[unsafe_offset=i * incY]
    return s


# |Re x_0| + |Im x_0| + ... + |Re x_{n-1}| + |Im x_{n-1}|
def asum[
    T: DType
](n: Int, x: ImmComplexDataPtr[T], incX: Int) -> Scalar[
    T
] where T.is_floating_point():
    var s: Scalar[T] = 0
    for i in range(n):
        s += _abs1(x[unsafe_offset=i * incX])
    return s


# sqrt(conj(x)^T x): the real and imaginary parts are 2n real numbers
def nrm2[
    T: DType
](n: Int, x: ImmComplexDataPtr[T], incX: Int) -> Scalar[
    T
] where T.is_floating_point():
    var scale: Scalar[T] = 0
    var ssq: Scalar[T] = 1
    for i in range(n):
        var z = x[unsafe_offset=i * incX]
        _add_square(abs(z.re), scale, ssq)
        _add_square(abs(z.im), scale, ssq)
    return scale * sqrt(ssq)


# the index of the first element with the largest |Re x_i| + |Im x_i|, -1
# for n = 0
def iamax[T: DType](n: Int, x: ImmComplexDataPtr[T], incX: Int) -> Int:
    if n == 0:
        return -1
    var imax = 0
    var amax = _abs1(x[unsafe_offset=0])
    for i in range(1, n):
        var a = _abs1(x[unsafe_offset=i * incX])
        if a > amax:
            imax = i
            amax = a
    return imax
