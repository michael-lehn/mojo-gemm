# One read-only and one mutable view of the same vector.

from tracked import view
from tracked_const import axpy


def main():
    var x = List[Float64](length=8, fill=1.0)
    var v = view(x)
    axpy(2.0, v.dim(4), v.block(4))
    print(v[7])
