# Const-correctness: what a function with read-only access cannot do.

from densevector import DenseVector, DenseVectorConstView


def harmless(x: DenseVector):
    var v = x.view()
    v[0] = 42.0


def zero(x: DenseVectorConstView):
    x[0] = 0.0


def main():
    pass
