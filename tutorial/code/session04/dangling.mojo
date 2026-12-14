# Returning a pointer to a local list.

from blas import PtrFloat64, ptr


def make_vector(n: Int) -> PtrFloat64:
    var x = List[Float64](length=n, fill=1.0)
    return ptr(x)


def main():
    var p = make_vector(1000)
    var y = List[Float64](length=1000, fill=2.0)
    print("p[] =", p[], "  y[0] =", y[0])
