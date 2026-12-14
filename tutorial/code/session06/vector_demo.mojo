from vector import DenseVector, init_vector, print_vector


def main():
    var x = DenseVector[DType.float64](4)
    var y = DenseVector[DType.float32](4)
    var z = DenseVector[DType.int8](4)
    init_vector(x)
    init_vector(y)
    init_vector(z)
    x[3] = 1 / 3
    y[3] = 1 / 3
    z[3] = 127
    print_vector(x)
    print_vector[DType.float32](y)
    print_vector(z)
    x^.free()
    y^.free()
    z^.free()
