# A function that gets x read-only changes it anyway.

from vector import DenseVector, init_vector, print_vector


def harmless(x: DenseVector):
    init_vector(x.block(1))


def main():
    var x = DenseVector(4)
    init_vector(x)
    print_vector(x)
    harmless(x)
    print_vector(x)
    _ = x
