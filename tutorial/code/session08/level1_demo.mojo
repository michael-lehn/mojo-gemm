# The Level 1 functions on lists, with strides.

import ulmblas
from ulmblas import DataPtr


# the pointer to the elements of a list
def ptr[T: DType](mut x: List[Scalar[T]]) -> DataPtr[T]:
    return x.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()


def main():
    var x: List[Float64] = [1.0, -6.0, 3.0, 2.0, 5.0, 6.0]
    var y = List[Float64](length=3, fill=0.0)
    var px = ptr(x)
    var py = ptr(y)
    print("x =", x)
    print("asum:", ulmblas.asum(6, px, 1))
    print("nrm2:", ulmblas.nrm2(6, px, 1))
    print("iamax:", ulmblas.iamax(6, px, 1))

    # x(0), x(2), x(4) as a vector of length 3 with stride 2
    ulmblas.copy(3, px, 2, py, 1)
    ulmblas.axpy(3, 2.0, px, 2, py, 1)
    print("y =", y)
    print("dot:", ulmblas.dot(3, px, 2, py, 1))
    ulmblas.scal(3, 0.5, py, 1)
    ulmblas.swap(3, px, 2, py, 1)
    print("x =", x)
    print("y =", y)
    _ = x
    _ = y
