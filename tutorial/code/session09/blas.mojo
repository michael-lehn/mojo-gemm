# High-level BLAS Level 1: checks the dimensions and calls the low level.
#
# A DenseVectorConstView argument is only read, a DenseVectorView argument
# is written.  Through implicit conversions, both accept vectors as well.

from std.complex import ComplexScalar
import ulmblas
from densevector import DenseVectorConstView, DenseVectorView


# x <-> y
def swap[T: DType](x: DenseVectorView[T], y: DenseVectorView[T]):
    debug_assert[assert_mode="safe"](
        x.length == y.length, "swap: lengths differ"
    )
    ulmblas.swap(x.length, x.data, x.inc, y.data, y.inc)


# x <- alpha x.  alpha has a DType of its own, so that a literal such as 2
# does not decide T; it is converted to the element type of x.
def scal[A: DType, T: DType](alpha: Scalar[A], x: DenseVectorView[T]):
    ulmblas.scal(x.length, alpha.cast[T](), x.data, x.inc)


# y <- x
def copy[T: DType](x: DenseVectorConstView[T], y: DenseVectorView[T]):
    debug_assert[assert_mode="safe"](
        x.length == y.length, "copy: lengths differ"
    )
    ulmblas.copy(x.length, x.data, x.inc, y.data, y.inc)


# y <- y + alpha x
def axpy[
    A: DType, T: DType
](alpha: Scalar[A], x: DenseVectorConstView[T], y: DenseVectorView[T]):
    debug_assert[assert_mode="safe"](
        x.length == y.length, "axpy: lengths differ"
    )
    ulmblas.axpy(x.length, alpha.cast[T](), x.data, x.inc, y.data, y.inc)


# x^T y
def dot[
    T: DType
](x: DenseVectorConstView[T], y: DenseVectorConstView[T]) -> Scalar[T]:
    debug_assert[assert_mode="safe"](
        x.length == y.length, "dot: lengths differ"
    )
    return ulmblas.dot(x.length, x.data, x.inc, y.data, y.inc)


# |x_0| + ... + |x_{n-1}|
def asum[
    T: DType
](x: DenseVectorConstView[T]) -> Scalar[T] where T.is_floating_point():
    return ulmblas.asum(x.length, x.data, x.inc)


# the Euclidean norm of x
def nrm2[
    T: DType
](x: DenseVectorConstView[T]) -> Scalar[T] where T.is_floating_point():
    return ulmblas.nrm2(x.length, x.data, x.inc)


# the index of the first element with the largest absolute value
def iamax[T: DType](x: DenseVectorConstView[T]) -> Int:
    return ulmblas.iamax(x.length, x.data, x.inc)


# ===--- complex vectors ---------------------------------------------------=== #
#
# A conjugated view shows conj(x_i); the functions work on the elements as
# the views show them, and pass the flags on to the low level.


# x <-> y
def swap[
    T: DType
](x: DenseVectorView[T, complex=True], y: DenseVectorView[T, complex=True]):
    debug_assert[assert_mode="safe"](
        x.length == y.length, "swap: lengths differ"
    )
    ulmblas.swap(x.length, x.data, x.inc, y.data, y.inc)
    if x.conj() != y.conj():
        ulmblas.copy(x.length, True, x.data, x.inc, x.data, x.inc)
        ulmblas.copy(y.length, True, y.data, y.inc, y.data, y.inc)


# x <- alpha x
def scal[
    T: DType
](alpha: ComplexScalar[T], x: DenseVectorView[T, complex=True]):
    var a = alpha.conj() if x.conj() else alpha
    ulmblas.scal(x.length, a, x.data, x.inc)


# x <- alpha x with a real alpha
def scal[
    A: DType, T: DType
](alpha: Scalar[A], x: DenseVectorView[T, complex=True]):
    ulmblas.scal(x.length, alpha.cast[T](), x.data, x.inc)


# y <- x
def copy[
    T: DType
](
    x: DenseVectorConstView[T, complex=True],
    y: DenseVectorView[T, complex=True],
):
    debug_assert[assert_mode="safe"](
        x.length == y.length, "copy: lengths differ"
    )
    ulmblas.copy(x.length, x.conj() != y.conj(), x.data, x.inc, y.data, y.inc)


# y <- y + alpha x
def axpy[
    T: DType
](
    alpha: ComplexScalar[T],
    x: DenseVectorConstView[T, complex=True],
    y: DenseVectorView[T, complex=True],
):
    debug_assert[assert_mode="safe"](
        x.length == y.length, "axpy: lengths differ"
    )
    var a = alpha.conj() if y.conj() else alpha
    if x.conj() != y.conj():
        ulmblas.acxpy(x.length, a, x.data, x.inc, y.data, y.inc)
    else:
        ulmblas.axpy(x.length, a, x.data, x.inc, y.data, y.inc)


# x^T y for the elements as the views show them: dot(x.conjugate(), y) is
# conj(x)^T y
def dot[
    T: DType
](
    x: DenseVectorConstView[T, complex=True],
    y: DenseVectorConstView[T, complex=True],
) -> ComplexScalar[T]:
    debug_assert[assert_mode="safe"](
        x.length == y.length, "dot: lengths differ"
    )
    var n = x.length
    if not x.conj() and not y.conj():
        return ulmblas.dotu(n, x.data, x.inc, y.data, y.inc)
    if x.conj() and not y.conj():
        return ulmblas.dotc(n, x.data, x.inc, y.data, y.inc)
    if not x.conj() and y.conj():
        return ulmblas.dotc(n, y.data, y.inc, x.data, x.inc)
    return ulmblas.dotu(n, x.data, x.inc, y.data, y.inc).conj()


# |Re x_0| + |Im x_0| + ...: the flag does not matter
def asum[
    T: DType
](x: DenseVectorConstView[T, complex=True]) -> Scalar[
    T
] where T.is_floating_point():
    return ulmblas.asum(x.length, x.data, x.inc)


def nrm2[
    T: DType
](x: DenseVectorConstView[T, complex=True]) -> Scalar[
    T
] where T.is_floating_point():
    return ulmblas.nrm2(x.length, x.data, x.inc)


def iamax[T: DType](x: DenseVectorConstView[T, complex=True]) -> Int:
    return ulmblas.iamax(x.length, x.data, x.inc)
