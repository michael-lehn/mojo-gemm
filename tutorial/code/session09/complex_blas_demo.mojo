# The high-level functions on complex vectors and conjugated views.
#
#   mojo run -I ../session06 -I ../session06/step02 -I ../session08 \
#       complex_blas_demo.mojo

from std.complex import ComplexFloat64
import blas
from densevector import DenseVector


def main():
    var x = DenseVector[DType.float64, complex=True](3)
    var y = DenseVector[DType.float64, complex=True](3)
    for i in range(3):
        x[i] = ComplexFloat64(Float64(i + 1), 1)
        y[i] = ComplexFloat64(1, Float64(i))
    print("x =", x)
    print("y =", y)
    print("x^T y       =", blas.dot(x, y))
    print("conj(x)^T y =", blas.dot(x.conjugate(), y))
    print("nrm2(x) =", blas.nrm2(x), " asum(x) =", blas.asum(x))

    # y <- y + i conj(x)
    blas.axpy(ComplexFloat64(0, 1), x.conjugate(), y)
    print("y =", y)
    # a real factor for a complex vector
    blas.scal(2, x)
    print("x =", x)
    x^.free()
    y^.free()
