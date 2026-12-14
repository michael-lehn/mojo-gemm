# The Level 1 functions for complex vectors.

from std.complex import ComplexFloat64, ComplexScalar
import ulmblas
from ulmblas import ComplexDataPtr


def ptr[T: DType](mut x: List[ComplexScalar[T]]) -> ComplexDataPtr[T]:
    return x.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()


def show(name: String, x: List[ComplexFloat64]):
    print(name, "=", end="")
    for z in x:
        print(" ", z, end="")
    print()


def main():
    var x: List[ComplexFloat64] = [
        ComplexFloat64(1, 2),
        ComplexFloat64(0, -1),
        ComplexFloat64(3, 1),
    ]
    var y: List[ComplexFloat64] = [
        ComplexFloat64(2, 0),
        ComplexFloat64(1, 1),
        ComplexFloat64(0, 1),
    ]
    var px = ptr(x)
    var py = ptr(y)
    show("x", x)
    show("y", y)
    print("dotu:", ulmblas.dotu(3, px, 1, py, 1))
    print("dotc:", ulmblas.dotc(3, px, 1, py, 1))

    var i = ComplexFloat64(0, 1)
    ulmblas.acxpy(3, i, px, 1, py, 1)
    show("y + i conj(x)", y)
    ulmblas.copy(3, True, px, 1, py, 1)
    show("conj(x)", y)
    ulmblas.scal(3, i, px, 1)
    show("i x", x)
    ulmblas.scal(3, 0.5, px, 1)
    show("0.5 i x", x)

    # |3 + 3i| < 5, but |Re| + |Im| = 6 > 5
    var z: List[ComplexFloat64] = [ComplexFloat64(5, 0), ComplexFloat64(3, 3)]
    var pz = ptr(z)
    show("z", z)
    print("asum:", ulmblas.asum(2, pz, 1), " iamax:", ulmblas.iamax(2, pz, 1))
    print("nrm2:", ulmblas.nrm2(2, pz, 1))
    _ = x
    _ = y
    _ = z
