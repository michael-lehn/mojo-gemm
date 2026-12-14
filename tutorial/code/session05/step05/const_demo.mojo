# Writable and read-only views.

from vector import (
    DenseVector,
    DenseVectorConstView,
    init_vector,
    print_vector,
    dot,
)


# x is immutable: it can only be read
def show_norm2(x: DenseVector):
    print("||x||^2 =", dot(x, x))
    # a part of x: through an explicit conversion to a read-only view
    print_vector(DenseVectorConstView(x).block(1).dim(2))


def main():
    var x = DenseVector(4)
    init_vector(x)
    print_vector(x)
    print_vector(x.block(1).dim(2))  # x(1), x(2)
    show_norm2(x)
    _ = x
