# Writable and read-only views.

from densevector import DenseVector, init_vector, print_vector, dot


def show_norm2(x: DenseVector):
    print("||x||^2 =", dot(x.const_view(), x.const_view()))


def main():
    var x = DenseVector(4)
    init_vector(x.view())
    print_vector(x.view())
    print_vector(x.const_view().block(1).dim(2))
    show_norm2(x)
    _ = x
