# Two views of the same vector in one call.

from tracked import view, axpy


def main():
    var x = List[Float64](length=8, fill=1.0)
    var v = view(x)
    axpy(2.0, v.dim(4), v.block(4))
    print(v[7])
