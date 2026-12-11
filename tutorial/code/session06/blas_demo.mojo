import blas
from densevector import DenseVector, init_vector


def main():
    var x = DenseVector[DType.float64](5)
    var y = DenseVector[DType.float64](5)
    init_vector(x)
    init_vector(y)
    print("x^T y =", blas.dot(x, y))
    blas.copy(x.view().block(2), y.view().dim(3))
    print("y =", y)
    print("x^T y =", blas.dot(x.view().dim(2), y.const_view().block(3)))
    blas.copy(x, y.view().block(1))
    print("y =", y)
    _ = x
    _ = y
