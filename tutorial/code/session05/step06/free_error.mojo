# Two ways to forget free().

from vector import DenseVector, init_vector, print_vector


def check(x: DenseVector) raises:
    if len(x) == 0:
        raise Error("empty vector")


def forgotten():
    var x = DenseVector(4)
    init_vector(x)
    print_vector(x)


def error_path() raises:
    var x = DenseVector(4)
    check(x)  # if check raises, x is not released
    x^.free()
