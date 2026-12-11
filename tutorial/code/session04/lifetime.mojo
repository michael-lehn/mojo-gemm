# An untracked pointer does not keep the list alive.

from blas import ptr


def main():
    var x = List[Float64](length=1000, fill=1.0)
    var p = ptr(x)
    var y = List[Float64](length=1000, fill=2.0)
    print("p[] =", p[], "  y[0] =", y[0])
