# A DenseVector cannot be copied implicitly.

from vector import DenseVector


def main():
    var x = DenseVector(5)
    var y = x
    y[0] = 1.0
    print(x[0], y[0])
