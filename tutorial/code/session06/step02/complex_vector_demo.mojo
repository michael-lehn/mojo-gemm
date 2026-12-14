# Complex vectors and conjugated views.

from std.complex import ComplexFloat64
from std.sys import size_of
from densevector import DenseVector, DenseVectorConstView, DenseVectorView


def main():
    var x = DenseVector[DType.float64, complex=True](3)
    for i in range(len(x)):
        x[i] = ComplexFloat64(Float64(i + 1), 1)
    print("x =", x)

    # the same elements, conjugated
    var c = x.conjugate()
    print("conj(x) =", c, " conj:", c.conj())
    print("block(1) of conj(x) =", c.block(1))
    print("as a const view:", DenseVectorConstView(c))
    print("conj(conj(x)) =", c.conjugate())

    # writing through the conjugated view stores the conjugate
    c[0] = ComplexFloat64(7, 7)
    print("after c[0] = 7 + 7i:  c[0] =", c[0], " x[0] =", x[0])

    print(
        "size of a complex view:",
        size_of[DenseVectorView[DType.float64, complex=True]](),
        "bytes",
    )
    print(
        "size of a real view:   ",
        size_of[DenseVectorView[DType.float64]](),
        "bytes",
    )
    x^.free()
