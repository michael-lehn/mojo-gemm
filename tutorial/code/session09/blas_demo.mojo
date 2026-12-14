# The high-level functions on vectors and views.
#
#   mojo run -I ../session06 -I ../session06/step02 -I ../session08 \
#       blas_demo.mojo

import blas
from densevector import DenseVector, DenseVectorConstView, init_vector


def main():
    var x = DenseVector[DType.float64](5)
    var y = DenseVector[DType.float64](5)
    init_vector(x)
    init_vector(y)
    print("x^T y =", blas.dot(x, y))
    print("nrm2(x) =", blas.nrm2(x), " iamax(x) =", blas.iamax(x))

    blas.copy(x.block(2), y.dim(3))
    print("y =", y)
    blas.axpy(2, x.dim(2), y.block(3))
    blas.scal(0.5, y)
    print("y =", y)
    blas.swap(x.dim(2), y.dim(2))
    print("x =", x)
    print("x^T y =", blas.dot(x.dim(2), DenseVectorConstView(y).block(3)))

    blas.copy(x, y.block(1))
    print("y =", y)
    x^.free()
    y^.free()
