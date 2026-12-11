# A function with a compile-time parameter: the element type.


def zeta2[T: DType](n: Int) -> Scalar[T]:
    var s: Scalar[T] = 0
    for k in range(1, n + 1):
        var x = Scalar[T](k)
        s += 1 / (x * x)
    return s


def main():
    comptime n = 10_000_000
    print(zeta2[DType.float32](n))
    print(zeta2[DType.float64](n))
