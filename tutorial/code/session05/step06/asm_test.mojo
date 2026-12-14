# Functions whose assembly we compare between the steps.

from vector import DenseVector


@no_inline
def make(n: Int) -> DenseVector:
    return DenseVector(n)


@no_inline
def destroy(var x: DenseVector):
    x^.free()


@no_inline
def fill(mut x: DenseVector, value: Float64):
    for i in range(len(x)):
        x[i] = value


@no_inline
def sum(x: DenseVector) -> Float64:
    var s = 0.0
    for i in range(len(x)):
        s += x[i]
    return s


def main():
    var x = make(1000)
    fill(x, 1.0)
    print(sum(x))
    destroy(x^)
