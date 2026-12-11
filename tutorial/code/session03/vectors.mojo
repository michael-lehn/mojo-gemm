# A tiny level 1 BLAS for vectors stored in a List[Float64].


def print_vector(name: String, x: List[Float64]):
    print(name, "=", x)


# x <- alpha x
def scal(alpha: Float64, mut x: List[Float64]):
    for i in range(len(x)):
        x[i] *= alpha


# y <- y + alpha x
def axpy(alpha: Float64, x: List[Float64], mut y: List[Float64]) raises:
    if len(x) != len(y):
        raise Error("axpy: lengths differ: ", len(x), " != ", len(y))
    for i in range(len(x)):
        y[i] += alpha * x[i]


# x^T y
def dot(x: List[Float64], y: List[Float64]) raises -> Float64:
    if len(x) != len(y):
        raise Error("dot: lengths differ: ", len(x), " != ", len(y))
    var s = 0.0
    for i in range(len(x)):
        s += x[i] * y[i]
    return s


# a new vector (0, 1, 2, ..., n-1)
def iota(n: Int) -> List[Float64]:
    var x = List[Float64](unsafe_uninit_length=n)
    for i in range(n):
        x[i] = Float64(i)
    return x^


def main() raises:
    var x = iota(5)
    var y: List[Float64] = [1.0, 1.0, 1.0, 1.0, 1.0]
    print_vector("x", x)
    print_vector("y", y)

    scal(2.0, x)
    print_vector("x", x)

    axpy(0.5, x, y)
    print_vector("y", y)

    print("x^T y =", dot(x, y))

    var z: List[Float64] = [1.0, 2.0]
    try:
        print("x^T z =", dot(x, z))
    except e:
        print("caught:", e)
