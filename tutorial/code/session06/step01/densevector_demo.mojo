from std.sys import size_of
from densevector import *


def main():
    var x = DenseVector[DType.float64](5)
    init_vector(x)
    print("x =", x)
    print("block(1).dim(3):", x.block(1).dim(3))
    init_vector(x.block(3))
    print("x =", x)
    var v = x.block(3)
    var w = v
    w[0] = 0
    print("x =", DenseVectorConstView(x))

    var y = DenseVector[DType.float32](3)
    init_vector(y)
    y[2] = 1 / 3
    print("y =", y)
    x^.free()
    y^.free()

    print("size of a view:", size_of[DenseVectorView[DType.float64]](), "bytes")
