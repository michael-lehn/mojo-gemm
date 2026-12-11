# High-level BLAS: checks the dimensions and calls the low level.
#
# A DenseVectorConstView argument is only read, a DenseVectorView argument
# is written.  Through implicit conversions, both accept vectors as well.

import ulmblas
from densevector import DenseVectorConstView, DenseVectorView


# y <- x
def copy[T: DType](x: DenseVectorConstView[T], y: DenseVectorView[T]):
    debug_assert[assert_mode="safe"](
        x.length == y.length, "copy: lengths differ"
    )
    ulmblas.copy(x.length, x.data, x.inc, y.data, y.inc)


# x^T y
def dot[
    T: DType
](x: DenseVectorConstView[T], y: DenseVectorConstView[T]) -> Scalar[T]:
    debug_assert[assert_mode="safe"](
        x.length == y.length, "dot: lengths differ"
    )
    return ulmblas.dot(x.length, x.data, x.inc, y.data, y.inc)
