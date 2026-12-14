# Const-correctness: what a function with read-only access cannot do.

from vector import DenseVector, DenseVectorConstView, init_vector


def harmless(x: DenseVector):
    init_vector(x.block(1))
    init_vector(x)


def zero(x: DenseVectorConstView):
    x[0] = 0.0


def main():
    pass
