# The Euclidean norm of (3, 4) * 1e200 and (3, 4) * 1e-200: the naive
# formula overflows and underflows, nrm2 does not.

from std.math import sqrt
import ulmblas
from ulmblas import DataPtr


def ptr[T: DType](mut x: List[Scalar[T]]) -> DataPtr[T]:
    return x.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()


def main():
    for scale in [1e200, 1e-200]:
        var x: List[Float64] = [3.0 * scale, 4.0 * scale]
        var px = ptr(x)
        print("x =", x)
        print("  sqrt(dot):", sqrt(ulmblas.dot(2, px, 1, px, 1)))
        print("  nrm2:     ", ulmblas.nrm2(2, px, 1))
        _ = x
