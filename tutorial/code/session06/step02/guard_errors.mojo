from densevector import *


def harmless(x: DenseVector[DType.float64]):
    x[0] = 42
    _ = x.view()
    init_vector(x)


def main():
    var x = DenseVector[DType.float64](3)
    var z = x
    var c = DenseVectorConstView(x)
    c[0] = 42
    _ = c.view()
    init_vector(c)
    var v: DenseVectorConstView[DType.float32] = x
    x^.free()
