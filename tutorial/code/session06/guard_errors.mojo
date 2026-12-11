from densevector import *


def harmless(x: DenseVector[DType.float64]):
    x[0] = 42
    _ = x.view()
    init_vector(x)


def main():
    var x = DenseVector[DType.float64](3)
    var z = x
    var c = x.const_view()
    c[0] = 42
    _ = c.view()
    _ = x.block(1)
    init_vector(c)
    var v: DenseVectorConstView[DType.float32] = x
    _ = x
