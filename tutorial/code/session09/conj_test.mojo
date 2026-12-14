# copy, swap, axpy and scal for all four combinations of conjugated and
# not conjugated views, compared with the same operation done element by
# element through x[i] and y[i].
#
#   mojo run -I ../session06 -I ../session06/step02 -I ../session08 \
#       conj_test.mojo

from std.complex import ComplexFloat64
import blas
from densevector import DenseVector, DenseVectorView

comptime CV = DenseVectorView[DType.float64, complex=True]


def setup(x: CV, y: CV):
    for i in range(3):
        x[i] = ComplexFloat64(Float64(i + 1), Float64(2 * i - 1))
        y[i] = ComplexFloat64(Float64(-i), Float64(i + 2))


# the elements of a view, as it shows them
def values(x: CV) -> List[ComplexFloat64]:
    var v = List[ComplexFloat64]()
    for i in range(len(x)):
        v.append(x[i])
    return v^


def same(x: CV, v: List[ComplexFloat64]) -> Bool:
    for i in range(len(x)):
        if x[i] != v[i]:
            return False
    return True


def main():
    var X = DenseVector[DType.float64, complex=True](3)
    var Y = DenseVector[DType.float64, complex=True](3)
    var alpha = ComplexFloat64(2, -3)
    for cx in [False, True]:
        for cy in [False, True]:
            var x = X.view().conjugate() if cx else X.view()
            var y = Y.view().conjugate() if cy else Y.view()

            setup(X.view(), Y.view())
            var vx = values(x)
            var vy = values(y)
            blas.copy(x, y)
            var ok_copy = same(y, vx)

            setup(X.view(), Y.view())
            blas.swap(x, y)
            var ok_swap = same(x, vy) and same(y, vx)

            setup(X.view(), Y.view())
            var r = List[ComplexFloat64]()
            for i in range(3):
                r.append(vy[i] + alpha * vx[i])
            blas.axpy(alpha, x, y)
            var ok_axpy = same(y, r)

            setup(X.view(), Y.view())
            var s = List[ComplexFloat64]()
            for i in range(3):
                s.append(alpha * vx[i])
            blas.scal(alpha, x)
            var ok_scal = same(x, s)

            print(
                "conj x:",
                cx,
                " conj y:",
                cy,
                "  copy",
                ok_copy,
                " swap",
                ok_swap,
                " axpy",
                ok_axpy,
                " scal",
                ok_scal,
            )
    X^.free()
    Y^.free()
