# BLAS Level 1 with the rules of the reference implementation (netlib),
# on top of the low level of Chapter I.8 (ulmblas.mojo):
#
#   - n <= 0: nothing to do
#   - a negative stride stores the vector backwards: element 0 is at
#     x[(n - 1) * |incX|]; the low level wants a pointer to element 0
#   - scal, asum and iamax do nothing (or return 0) for incX <= 0;
#     nrm2 accepts any stride since the version of LAPACK 3.10
#
# Not exported: cblas.mojo and fblas.mojo export these functions with the
# names and calling conventions of C and Fortran.

import ulmblas
from ulmblas import DataPtr, ImmDataPtr, ComplexDataPtr, ImmComplexDataPtr
from std.complex import ComplexScalar


def _start[
    T: AnyType, o: Origin
](p: Pointer[T, o], n: Int, inc: Int) -> Pointer[T, o]:
    return p if inc >= 0 else p.unsafe_offset((1 - n) * inc)


# --- real ------------------------------------------------------------------


def swap[T: DType](n: Int, x: DataPtr[T], incX: Int, y: DataPtr[T], incY: Int):
    ulmblas.swap(n, _start(x, n, incX), incX, _start(y, n, incY), incY)


def scal[T: DType](n: Int, alpha: Scalar[T], x: DataPtr[T], incX: Int):
    if incX > 0:
        ulmblas.scal(n, alpha, x, incX)


def copy[
    T: DType
](n: Int, x: ImmDataPtr[T], incX: Int, y: DataPtr[T], incY: Int):
    ulmblas.copy(n, _start(x, n, incX), incX, _start(y, n, incY), incY)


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
    ulmblas.axpy(n, alpha, _start(x, n, incX), incX, _start(y, n, incY), incY)


def dot[
    T: DType
](n: Int, x: ImmDataPtr[T], incX: Int, y: ImmDataPtr[T], incY: Int) -> Scalar[
    T
]:
    return ulmblas.dot(n, _start(x, n, incX), incX, _start(y, n, incY), incY)


def nrm2[
    T: DType
](n: Int, x: ImmDataPtr[T], incX: Int) -> Scalar[T] where T.is_floating_point():
    return ulmblas.nrm2(n, _start(x, n, incX), incX)


def asum[
    T: DType
](n: Int, x: ImmDataPtr[T], incX: Int) -> Scalar[T] where T.is_floating_point():
    return ulmblas.asum(n, x, incX) if incX > 0 else 0


# index from 0, -1 if there is no element (n < 1 or incX <= 0)
def iamax[T: DType](n: Int, x: ImmDataPtr[T], incX: Int) -> Int:
    return ulmblas.iamax(n, x, incX) if incX > 0 else -1


# --- complex ---------------------------------------------------------------


def scal[
    T: DType
](n: Int, alpha: ComplexScalar[T], x: ComplexDataPtr[T], incX: Int):
    if incX > 0:
        ulmblas.scal(n, alpha, x, incX)


def scal[T: DType](n: Int, alpha: Scalar[T], x: ComplexDataPtr[T], incX: Int):
    if incX > 0:
        ulmblas.scal(n, alpha, x, incX)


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
    ulmblas.axpy(n, alpha, _start(x, n, incX), incX, _start(y, n, incY), incY)


def dotu[
    T: DType
](
    n: Int,
    x: ImmComplexDataPtr[T],
    incX: Int,
    y: ImmComplexDataPtr[T],
    incY: Int,
) -> ComplexScalar[T]:
    return ulmblas.dotu(n, _start(x, n, incX), incX, _start(y, n, incY), incY)


def dotc[
    T: DType
](
    n: Int,
    x: ImmComplexDataPtr[T],
    incX: Int,
    y: ImmComplexDataPtr[T],
    incY: Int,
) -> ComplexScalar[T]:
    return ulmblas.dotc(n, _start(x, n, incX), incX, _start(y, n, incY), incY)


def nrm2[
    T: DType
](n: Int, x: ImmComplexDataPtr[T], incX: Int) -> Scalar[
    T
] where T.is_floating_point():
    return ulmblas.nrm2(n, _start(x, n, incX), incX)


def asum[
    T: DType
](n: Int, x: ImmComplexDataPtr[T], incX: Int) -> Scalar[
    T
] where T.is_floating_point():
    return ulmblas.asum(n, x, incX) if incX > 0 else 0


def iamax[T: DType](n: Int, x: ImmComplexDataPtr[T], incX: Int) -> Int:
    return ulmblas.iamax(n, x, incX) if incX > 0 else -1
