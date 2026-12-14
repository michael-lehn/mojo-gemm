# Views of a vector: they refer to the elements of x, nothing is copied.

from vector import DenseVector, init_vector, print_vector


def main():
    var x = DenseVector(10)
    init_vector(x)
    print_vector(x)

    print_vector(x.block(3))  # x(3), ..., x(9)

    init_vector(x.block(3).dim(3))  # x(3), x(4), x(5) = 1, 2, 3
    print_vector(x.view())
