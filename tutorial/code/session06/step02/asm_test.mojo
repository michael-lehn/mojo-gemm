# Functions on real vectors whose assembly we compare between the steps.
#
#   sh ../../session05/asm.sh asm_test "block|fill|sum|get"

from densevector import (
    DenseVector,
    DenseVectorView,
    DenseVectorConstView,
)

comptime F64 = DType.float64


@no_inline
def block(mut x: DenseVector[F64], i: Int) -> DenseVectorView[F64]:
    return x.block(i)


@no_inline
def fill(x: DenseVectorView[F64], value: Float64):
    for i in range(len(x)):
        x[i] = value


@no_inline
def sum(x: DenseVectorConstView[F64]) -> Float64:
    var s = 0.0
    for i in range(len(x)):
        s += x[i]
    return s


@no_inline
def get(x: DenseVectorConstView[F64], i: Int) -> Float64:
    return x[i]


def main():
    var x = DenseVector[F64](1000)
    fill(x, 1.0)
    print(sum(x), get(x, 3), len(block(x, 10)))
    x^.free()
