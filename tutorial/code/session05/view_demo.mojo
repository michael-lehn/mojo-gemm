# Views of a vector: they refer to the elements of x, nothing is copied.

from view import DenseVector, init_vector, print_vector


def main():
    var x = DenseVector(8)
    init_vector(x.view())
    print_vector(x.view())
    print_vector(x.view().block(2).dim(3))  # x(2), x(3), x(4)
    init_vector(x.view().block(5))  # x(5), x(6), x(7) = 1, 2, 3
    print_vector(x.view())
