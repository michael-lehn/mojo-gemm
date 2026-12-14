# The vector lives until it is released explicitly.

from vector import DenseVector, init_vector, print_vector


def main():
    var x = DenseVector(4)
    init_vector(x)
    print_vector(x)  # the conversion to a view is not the last use of x
    x^.free()
