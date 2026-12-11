# A function that gets x read-only changes it anyway.

from view import DenseVector, init_vector, print_vector


def harmless(x: DenseVector):
    var v = x.view()
    v[0] = 42.0


def main():
    var x = DenseVector(3)
    init_vector(x.view())
    print_vector(x.view())
    harmless(x)
    print_vector(x.view())
    _ = x
